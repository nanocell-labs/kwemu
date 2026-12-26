// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//! A64 JIT guest `memset` / `memcpy` / `memmove` + `strlen` / `memchr` / `memcmp` / `strcmp`
//! self-loop intrinsic recognizer and WebAssembly bulk-memory (`memory.fill 1` / `memory.copy 1 1`)
//! + `v128` 16-byte SIMD (`v128.load 1` / `i8x16.{eq,ne,splat,bitmask}`) emitter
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
    pub const i32_ctz = 0x68;
    pub const i32_and = 0x71;
    pub const i32_shr_u = 0x76;
    pub const i64_add = 0x7c;
    pub const i64_sub = 0x7d;
    pub const i64_mul = 0x7e;
    pub const i64_div_u = 0x80;
    pub const i64_rem_u = 0x82;
    pub const i64_and = 0x83;
    pub const i64_or = 0x84;
    pub const i64_shl = 0x86;
    pub const i64_shr_u = 0x88;
    pub const i32_wrap = 0xa7;
    pub const i64_ext_s = 0xac;
    pub const i64_ext_u = 0xad;
    pub const i32_reinterpret = 0xbc;
    pub const i64_reinterpret = 0xbd;
    pub const void_t = 0x40;
};

/// WebAssembly SIMD opcodes used for 128-bit fill uniformity checks & string scans (matching `common.S`).
const S = struct {
    pub const v128_load = 0x00;
    pub const i8x16_splat = 0x0f;
    pub const i8x16_extract_lane_u = 0x16;
    pub const i64x2_extract_lane = 0x1d;
    pub const i8x16_eq = 0x23;
    pub const i8x16_ne = 0x24;
    pub const i8x16_gt_u = 0x2a;
    pub const i8x16_le_u = 0x2c;
    pub const v128_or = 0x50;
    pub const v128_xor = 0x51;
    pub const v128_any_true = 0x53;
    pub const i8x16_bitmask = 0x64;
    pub const i8x16_sub = 0x71;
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
    aux: AuxStep = .{},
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
    aux: AuxStep = .{},
    n_ops: u16,
};

pub const Needle = struct {
    is_imm: bool = true,
    /// Compile-time byte immediate (`0..255`) when `is_imm == true`.
    imm: u8 = 0,
    /// Loop-invariant GPR (`0..31`) when `is_imm == false`.
    reg: u8 = 0,
    /// True if comparison masked `reg` to 8 bits (`UXTB`), ignoring upper bits.
    uxtb: bool = false,
    /// True if 32-bit `W` comparison, false if 64-bit `X` comparison.
    w32: bool = true,
    /// When `is_range == true`, tests membership in `[range_lo, range_lo + range_span]`
    /// with `range_lo + range_span < 256` (exact 8-bit modular subtraction equivalence).
    is_range: bool = false,
    range_lo: u8 = 0,
    range_span: u8 = 0,
};

pub const AuxStep = struct {
    present: bool = false,
    reg: u8 = 0,
    w32: bool = false,
    step: i64 = 0,
};

pub const EntryByteGuard = struct {
    present: bool = false,
    reg: u8 = 0,
    imm: u8 = 0,
    w32: bool = true,
    /// False: exit on `reg == imm`. True: exit on `reg != imm`.
    invert: bool = false,
};

pub const StrlenPattern = struct {
    addr_mode: AddrMode,
    /// Pointer register (`.ptr_step`) or invariant base register (`.indexed`).
    ptr_reg: u8,
    idx_reg: u8 = 0,
    /// Signed byte offset from `ptr_reg` (or `ptr_reg + idx_reg`) in iteration 0.
    off: i64,
    /// Primary stop needle (for `strlen`: `is_imm = true, imm = 0`).
    needle: Needle,
    /// False: stop on `byte == needle` (or in range).
    /// True: stop on `byte != needle` (or outside range, e.g. `isdigit`).
    invert: bool = false,
    /// Optional secondary & tertiary stop needles (only when `!invert` or range-stop).
    has_needle2: bool = false,
    needle2: Needle = .{},
    invert2: bool = false,
    has_needle3: bool = false,
    needle3: Needle = .{},
    invert3: bool = false,
    /// Optional op-0 entry byte check (`cmp w8, #0x25; b.eq exit; ldrb w8, [x25, #1]!`).
    entry_guard: EntryByteGuard = .{},
    /// Optional companion affine counter (e.g. `sub x8, x8, #1` in `strlen`).
    aux: AuxStep = .{},
    n_ops: u16,
};

pub const MemchrPattern = struct {
    addr_mode: AddrMode,
    ptr_reg: u8,
    idx_reg: u8 = 0,
    off: i64,
    needle: Needle,
    /// False: stop on `byte == needle` (or in range).
    /// True: stop on `byte != needle` (or outside range).
    invert: bool = false,
    /// Optional secondary & tertiary stop needles.
    has_needle2: bool = false,
    needle2: Needle = .{},
    invert2: bool = false,
    has_needle3: bool = false,
    needle3: Needle = .{},
    invert3: bool = false,
    entry_guard: EntryByteGuard = .{},
    ctrl: LoopCtrl,
    /// True when the bound check is a pre-load post-update side exit (`subs cnt, #1; b.eq exit; ldrb`)
    /// requiring `extra - 1` so at least 1 full load iteration runs before the bound exit.
    pre_bound_post_update: bool = false,
    aux: AuxStep = .{},
    n_ops: u16,
};

pub const MemcmpPattern = struct {
    addr_mode: AddrMode,
    p1_reg: u8,
    p2_reg: u8,
    idx_reg: u8 = 0,
    off1: i64,
    off2: i64,
    ctrl: LoopCtrl,
    pre_bound_post_update: bool = false,
    aux: AuxStep = .{},
    n_ops: u16,
};

pub const StrcmpPattern = struct {
    addr_mode: AddrMode,
    p1_reg: u8,
    p2_reg: u8,
    idx_reg: u8 = 0,
    off1: i64,
    off2: i64,
    /// True for SQLite-style entry `cbz wN, exit` before the first load:
    /// preheader verifies `entry_nul_reg != 0` before entering the SIMD loop.
    has_entry_nul: bool = false,
    entry_nul_reg: u8 = 0,
    entry_nul_w32: bool = true,
    /// True for bounded `strncmp` (stops on NUL, byte diff, OR bound expiry).
    has_ctrl: bool = false,
    ctrl: LoopCtrl = undefined,
    pre_bound_post_update: bool = false,
    aux: AuxStep = .{},
    n_ops: u16,
};

pub const StrcpyPattern = struct {
    addr_mode: AddrMode,
    dst_reg: u8,
    src_reg: u8,
    idx_reg: u8 = 0,
    dst_off: i64,
    src_off: i64,
    /// Optional bound control for NUL-or-bound `strncpy`-like loops.
    has_ctrl: bool = false,
    ctrl: LoopCtrl = undefined,
    pre_bound_post_update: bool = false,
    aux: AuxStep = .{},
    n_ops: u16,
};

pub const Intrinsic = union(enum) {
    memset: MemsetPattern,
    memcpy: MemcpyPattern,
    strlen: StrlenPattern,
    memchr: MemchrPattern,
    memcmp: MemcmpPattern,
    strcmp: StrcmpPattern,
    strcpy: StrcpyPattern,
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

    /// Invert condition (e.g. side-exit condition -> loop-continue condition).
    fn invert(self: Cond) ?Cond {
        return switch (self) {
            .eq => .ne,
            .ne => .eq,
            .hs => .lo,
            .lo => .hs,
            .mi => .pl,
            .pl => .mi,
            .vs => .vc,
            .vc => .vs,
            .hi => .ls,
            .ls => .hi,
            .ge => .lt,
            .lt => .ge,
            .gt => .le,
            .le => .gt,
            else => null,
        };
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
            .mov => {
                if (o.a >= 32 or o.b >= 32) return null;
                if (o.imm == std.math.maxInt(u64)) {
                    const sb = st.gpr[o.b];
                    if (sb.kind != .affine and sb.kind != .loaded) return null;
                    st.gpr[o.a] = sb;
                    st.gpr_written |= @as(u32, 1) << @intCast(o.a);
                } else if (o.imm == 0xffff_ffff) {
                    const sb = st.gpr[o.b];
                    if (sb.kind == .loaded and sb.load.width <= 4) {
                        st.gpr[o.a] = sb;
                        st.gpr_written |= @as(u32, 1) << @intCast(o.a);
                    } else if (sb.kind == .affine32) {
                        st.gpr[o.a] = sb;
                        st.gpr_written |= @as(u32, 1) << @intCast(o.a);
                    } else return null;
                } else return null;
            },
            .add_i => {
                if (o.a >= 32 or o.b >= 32) return null;
                const delta: i64 = @bitCast(o.imm);
                if (delta == 0 or delta > 4096 or delta < -4096) return null;
                const w32 = (o.d == 32);
                const src = st.gpr[o.b];
                if (w32) {
                    if (src.kind == .affine and src.delta == 0) {
                        st.gpr[o.a] = .{ .kind = .affine32, .root = src.root, .delta = delta };
                    } else if (src.kind == .affine32) {
                        st.gpr[o.a] = .{ .kind = .affine32, .root = src.root, .delta = src.delta + delta };
                    } else return null;
                } else {
                    if (src.kind != .affine) return null;
                    st.gpr[o.a] = .{ .kind = .affine, .root = src.root, .delta = src.delta + delta };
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
                    st.flag_setter = .{
                        .kind = .cmp_imm,
                        .reg = cur.root,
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
                const b_moved = (sb.kind == .affine or sb.kind == .affine32) and sb.delta != 0;
                const c_moved = (sc.kind == .affine or sc.kind == .affine32) and sc.delta != 0;
                if (b_moved and !c_moved and sc.kind == .affine and sc.delta == 0 and sc.root == o.c) {
                    st.flag_setter = .{
                        .kind = .cmp_reg,
                        .reg = sb.root,
                        .w32 = w32,
                        .lim_reg = o.c,
                        .swapped = false,
                        .delta_at_cmp = sb.delta,
                        .op_idx = op_idx,
                    };
                } else if (c_moved and !b_moved and sb.kind == .affine and sb.delta == 0 and sb.root == o.b) {
                    st.flag_setter = .{
                        .kind = .cmp_reg,
                        .reg = sc.root,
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
    if (sb.kind != .affine) return null;
    if (is_reg) {
        if (sb.root != base or idx_reg >= 32 or idx_reg == base) return null;
        const scale = addrOfRegOffset(s1, s2, imm) orelse return null;
        const si = st.gpr[idx_reg];
        if (si.kind != .affine) return null;
        if (sb.delta != 0) return null; // indexed base must be loop-invariant
        return .{
            .addr_mode = .indexed,
            .base = base,
            .idx_reg = si.root,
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
        if (sb.root != base or imm_s == 0) return null;
        st.gpr[base].delta += imm_s;
        st.gpr_written |= @as(u32, 1) << @intCast(base);
    }
    return .{
        .addr_mode = .ptr_step,
        .base = sb.root,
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
    if (sb.kind != .affine) return false;
    const val = classifyStoreVal(st, val_slot, width) orelse return false;
    if (is_reg) {
        if (sb.root != base or idx_reg >= 32 or idx_reg == base) return false;
        const scale = addrOfRegOffset(s1, s2, imm) orelse return false;
        const si = st.gpr[idx_reg];
        if (si.kind != .affine) return false;
        if (sb.delta != 0) return false;
        st.stores[st.n_stores] = .{
            .addr_mode = .indexed,
            .base = base,
            .idx_reg = si.root,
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
        if (sb.root != base or imm_s == 0) return false;
        st.gpr[base].delta += imm_s;
        st.gpr_written |= @as(u32, 1) << @intCast(base);
    }
    st.stores[st.n_stores] = .{
        .addr_mode = .ptr_step,
        .base = sb.root,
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
    var aux: AuxStep = .{};
    var extra = st.gpr_written & ~allowed_written;
    const forbidden: u32 = (if (val_kind == .gpr_byte or val_kind == .gpr_wide) (@as(u32, 1) << @intCast(val_reg)) else 0) |
        (if (!ctrl.lim_is_imm and (ctrl.kind == .cmp_up_lo or ctrl.kind == .cmp_up_ne or ctrl.kind == .cmp_up_lt or
            ctrl.kind == .cmp_down_hi or ctrl.kind == .cmp_down_ne)) (@as(u32, 1) << @intCast(ctrl.lim_reg)) else 0);
    while (extra != 0) {
        const r: u5 = @intCast(@ctz(extra));
        extra &= extra - 1;
        const rbit: u32 = @as(u32, 1) << r;
        if ((forbidden & rbit) != 0) return null;
        const sr = st.gpr[r];
        if ((sr.kind == .affine or sr.kind == .affine32) and sr.root != r) {
            // Unconditionally-written derived temp (e.g. `add xTmp, xIdx, #1; ...; mov xIdx, xTmp`):
            // trailing iteration recomputes it verbatim from its root!
            if ((allowed_written & (@as(u32, 1) << @intCast(sr.root))) == 0) return null;
        } else if ((sr.kind == .affine or sr.kind == .affine32) and sr.root == r and sr.delta != 0 and !aux.present) {
            aux = .{ .present = true, .reg = r, .w32 = (sr.kind == .affine32), .step = sr.delta };
        } else return null;
    }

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
        .aux = aux,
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

    // Any other written GPR must be a loaded temp, a derived temp of an induction reg,
    // or at most ONE independent companion affine counter (`aux`).
    var aux: AuxStep = .{};
    var extra_written = st.gpr_written & ~struct_written;
    const forbidden_mc: u32 = if (!ctrl.lim_is_imm and (ctrl.kind == .cmp_up_lo or ctrl.kind == .cmp_up_ne or
        ctrl.kind == .cmp_up_lt or ctrl.kind == .cmp_down_hi or ctrl.kind == .cmp_down_ne))
        (@as(u32, 1) << @intCast(ctrl.lim_reg))
    else
        0;
    while (extra_written != 0) {
        const r: u5 = @intCast(@ctz(extra_written));
        extra_written &= extra_written - 1;
        const rbit: u32 = @as(u32, 1) << r;
        if ((forbidden_mc & rbit) != 0) return null;
        const sr = st.gpr[r];
        switch (sr.kind) {
            .loaded => {},
            .affine, .affine32 => {
                if (sr.root != r) {
                    if ((struct_written & (@as(u32, 1) << @intCast(sr.root))) == 0) return null;
                } else if (sr.delta != 0 and !aux.present) {
                    aux = .{ .present = true, .reg = r, .w32 = (sr.kind == .affine32), .step = sr.delta };
                } else return null;
            },
            .unknown => return null,
        }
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
        .aux = aux,
        .n_ops = @intCast(block_ops.len),
    };
}

// ---- Read-only byte-scan & strcpy symbolic analyzer (`strlen`/`memchr`/`memcmp`/`strcmp`/`strncmp`/`strcpy`) ----

const ScanRegKind = enum(u8) {
    affine,
    affine32,
    loaded,
    /// Result of `sub wD, w_loaded, #sub_lo` (for range checks like `isdigit`).
    loaded_sub,
    byte_diff,
};

const ScanRegSym = struct {
    kind: ScanRegKind = .affine,
    root: u8 = 0,
    delta: i64 = 0,
    load_idx: u8 = 0,
    sub_lo: u8 = 0,
};

const ByteLoad = struct {
    addr_mode: AddrMode,
    base: u8,
    idx_reg: u8,
    off: i64,
    dst_reg: u8,
    op_idx: u8,
};

const ByteStore = struct {
    addr_mode: AddrMode,
    base: u8,
    idx_reg: u8,
    off: i64,
    src_load_idx: u8,
    op_idx: u8,
};

const ScanFlagKind = enum(u8) {
    none,
    ctrl_subs_imm,
    ctrl_adds_imm,
    ctrl_cmp_imm,
    ctrl_cmp_reg,
    cmp_byte,
    cmp_byte_sub,
    cmp_two_bytes,
};

const ScanFlag = struct {
    kind: ScanFlagKind = .none,
    // For ctrl_*:
    reg: u8 = 0,
    w32: bool = false,
    step: u64 = 0,
    lim_reg: u8 = 0,
    lim_imm: u64 = 0,
    swapped: bool = false,
    delta_at_cmp: i64 = 0,
    // For cmp_byte / cmp_byte_sub:
    load_idx: u8 = 0,
    sub_lo: u8 = 0,
    needle: Needle = .{},
    // For cmp_two_bytes:
    load0: u8 = 0,
    load1: u8 = 0,
};

const ByteCheck = struct {
    load_idx: u8,
    needle: Needle,
    /// False: stop on `byte == needle` (or byte in `[lo, lo+span]`).
    /// True: stop on `byte != needle` (or byte outside `[lo, lo+span]`).
    invert: bool,
};

const ScanAnalysis = struct {
    gpr: [32]ScanRegSym,
    gpr_written: u32 = 0,
    loads: [2]ByteLoad = undefined,
    n_loads: u8 = 0,
    byte_store: ByteStore = undefined,
    n_byte_stores: u8 = 0,
    last_flag: ScanFlag = .{},

    // Recognized byte-stop checks (from side exits & terminator; up to 3 e.g. JSON quote/ctrl/escape)
    byte_checks: [3]ByteCheck = undefined,
    n_byte_checks: u8 = 0,
    has_diff_check: bool = false,

    // Entry NUL side-exit (SQLite-style `cbz wN, exit` at op 0 before loads)
    has_entry_nul: bool = false,
    entry_nul_reg: u8 = 0,
    entry_nul_w32: bool = true,

    // Entry byte-compare side-exit (`printf_core`: `cmp w8, #0x25; b.eq exit; ldrb w8, [x25, #1]!`)
    entry_guard: EntryByteGuard = .{},

    // Bound control (from either pre-load side exit OR terminator)
    has_bound_flag: bool = false,
    bound_flag: ScanFlag = .{},
    bound_cont_cond: Cond = .al,
    bound_is_pre_load: bool = false,
    has_bound_cbz: bool = false,
    bound_cbz_reg: u8 = 0,
    bound_cbz_w32: bool = false,
    bound_cbz_pre_load: bool = false,
};

fn isUxtbXform(s1: u8, s2: u8, mask: u64) bool {
    return s1 == 56 and s2 == 56 and mask == 0xff;
}

fn isPlainXform(s1: u8, s2: u8, mask: u64, w32: bool) bool {
    return s1 == 0 and s2 == 0 and (mask == std.math.maxInt(u64) or (w32 and mask == 0xffff_ffff));
}

fn addByteCheck(st: *ScanAnalysis, chk: ByteCheck) bool {
    if (st.n_byte_checks >= 3) return false;
    st.byte_checks[st.n_byte_checks] = chk;
    st.n_byte_checks += 1;
    return true;
}

/// Convert a side-exit condition (`exit_cond`: branch taken => exit loop) on a
/// `cmp_byte` / `cmp_byte_sub` flag into a `ByteCheck`.
fn byteCheckFromExitCond(fl: ScanFlag, exit_cond: Cond) ?ByteCheck {
    switch (fl.kind) {
        .cmp_byte => {
            if (exit_cond == .eq or exit_cond == .ne) {
                return .{ .load_idx = fl.load_idx, .needle = fl.needle, .invert = (exit_cond == .ne) };
            }
            // Unsigned range against compile-time byte immediate (`cmp w, #imm; b.ls/b.lo/b.hi/b.hs`).
            if (!fl.needle.is_imm) return null;
            const imm = fl.needle.imm;
            return switch (exit_cond) {
                .ls => if (imm < 255) .{
                    .load_idx = fl.load_idx,
                    .needle = .{ .is_imm = true, .is_range = true, .range_lo = 0, .range_span = imm, .w32 = fl.needle.w32 },
                    .invert = false,
                } else null,
                .lo => if (imm >= 1) .{
                    .load_idx = fl.load_idx,
                    .needle = .{ .is_imm = true, .is_range = true, .range_lo = 0, .range_span = imm - 1, .w32 = fl.needle.w32 },
                    .invert = false,
                } else null,
                .hi => if (imm < 255) .{
                    .load_idx = fl.load_idx,
                    .needle = .{ .is_imm = true, .is_range = true, .range_lo = 0, .range_span = imm, .w32 = fl.needle.w32 },
                    .invert = true,
                } else null,
                .hs => if (imm >= 1) .{
                    .load_idx = fl.load_idx,
                    .needle = .{ .is_imm = true, .is_range = true, .range_lo = 0, .range_span = imm - 1, .w32 = fl.needle.w32 },
                    .invert = true,
                } else null,
                else => null,
            };
        },
        .cmp_byte_sub => {
            const lo = fl.sub_lo;
            if (fl.lim_imm > 255) return null;
            const lim: u8 = @intCast(fl.lim_imm);
            return switch (exit_cond) {
                .hi => if (@as(u16, lo) + @as(u16, lim) < 256) .{
                    .load_idx = fl.load_idx,
                    .needle = .{ .is_imm = true, .is_range = true, .range_lo = lo, .range_span = lim, .w32 = true },
                    .invert = true,
                } else null,
                .hs => if (lim >= 1 and @as(u16, lo) + @as(u16, lim - 1) < 256) .{
                    .load_idx = fl.load_idx,
                    .needle = .{ .is_imm = true, .is_range = true, .range_lo = lo, .range_span = lim - 1, .w32 = true },
                    .invert = true,
                } else null,
                .ls => if (@as(u16, lo) + @as(u16, lim) < 256) .{
                    .load_idx = fl.load_idx,
                    .needle = .{ .is_imm = true, .is_range = true, .range_lo = lo, .range_span = lim, .w32 = true },
                    .invert = false,
                } else null,
                .lo => if (lim >= 1 and @as(u16, lo) + @as(u16, lim - 1) < 256) .{
                    .load_idx = fl.load_idx,
                    .needle = .{ .is_imm = true, .is_range = true, .range_lo = lo, .range_span = lim - 1, .w32 = true },
                    .invert = false,
                } else null,
                else => null,
            };
        },
        else => return null,
    }
}

fn analyzeScanLoop(block_ops: anytype) ?ScanAnalysis {
    if (block_ops.len < 2 or block_ops.len > max_loop_ops) return null;

    var st: ScanAnalysis = .{ .gpr = undefined };
    for (0..32) |r| {
        st.gpr[r] = .{ .kind = .affine, .root = @intCast(r), .delta = 0 };
    }

    const last_idx = block_ops.len - 1;
    const last = block_ops[last_idx];
    if (last.h != .bcond and last.h != .cbz) return null;

    for (0..last_idx) |idx| {
        const o = block_ops[idx];
        const op_idx: u8 = @intCast(idx);
        switch (o.h) {
            .nop => {},
            .add_i => {
                if (o.a >= 32 or o.b >= 32) return null;
                const delta: i64 = @bitCast(o.imm);
                if (delta == 0 or delta > 4096 or delta < -4096) return null;
                const w32 = (o.d == 32);
                const cur = st.gpr[o.b];
                if (cur.kind == .loaded and w32 and delta < 0 and delta >= -255) {
                    // `sub wD, w_loaded, #lo` (e.g. `sub w12, w12, #0x30` for `isdigit`)!
                    if (o.a != o.b) {
                        const sa = st.gpr[o.a];
                        if ((sa.kind == .affine and sa.delta != 0) or sa.kind == .affine32) return null;
                    }
                    st.gpr[o.a] = .{ .kind = .loaded_sub, .load_idx = cur.load_idx, .sub_lo = @intCast(-delta) };
                    st.gpr_written |= @as(u32, 1) << @intCast(o.a);
                } else {
                    if (o.a != o.b) return null;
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
                }
            },
            .adds_i => {
                const w32 = (o.d == 32);
                const is_sub = (o.e != 0);
                const writes_rd = (o.f != 0);
                const raw_b: u64 = if (is_sub) ~o.imm else o.imm;
                const imm_val: u64 = if (w32) (raw_b >> 32) else raw_b;
                if (o.b >= 32) return null;
                const cur = st.gpr[o.b];
                if (writes_rd) {
                    if (o.a != o.b or imm_val == 0 or imm_val > 4096) return null;
                    const delta: i64 = if (is_sub) -@as(i64, @intCast(imm_val)) else @as(i64, @intCast(imm_val));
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
                    st.last_flag = .{
                        .kind = if (is_sub) .ctrl_subs_imm else .ctrl_adds_imm,
                        .reg = o.a,
                        .w32 = w32,
                        .step = imm_val,
                        .delta_at_cmp = st.gpr[o.a].delta,
                    };
                } else {
                    if (!is_sub) return null;
                    if (cur.kind == .loaded) {
                        // CMP w_loaded, #imm (must fit in a byte 0..255!)
                        if (imm_val > 255) return null;
                        st.last_flag = .{
                            .kind = .cmp_byte,
                            .load_idx = cur.load_idx,
                            .needle = .{ .is_imm = true, .imm = @intCast(imm_val), .w32 = w32 },
                        };
                    } else if (cur.kind == .loaded_sub and w32 and imm_val <= 255) {
                        st.last_flag = .{
                            .kind = .cmp_byte_sub,
                            .load_idx = cur.load_idx,
                            .sub_lo = cur.sub_lo,
                            .lim_imm = imm_val,
                        };
                    } else if ((cur.kind == .affine or cur.kind == .affine32) and cur.root == o.b) {
                        st.last_flag = .{
                            .kind = .ctrl_cmp_imm,
                            .reg = o.b,
                            .w32 = w32,
                            .lim_imm = imm_val,
                            .delta_at_cmp = cur.delta,
                        };
                    } else return null;
                }
            },
            .adds_rr, .addsubs_r => {
                const is_sub = (o.g & 1) != 0;
                const writes_rd = (o.g & 2) != 0;
                const w32 = (o.g & 8) != 0;
                if (!is_sub) return null;
                const is_uxtb = (o.h == .addsubs_r) and isUxtbXform(o.d, o.e, o.imm);
                const is_plain = (o.h == .adds_rr) or isPlainXform(o.d, o.e, o.imm, w32);
                if (!is_plain and !is_uxtb) return null;
                if (o.b >= 32 or o.c >= 32) return null;
                const sb = st.gpr[o.b];
                const sc = st.gpr[o.c];

                // Case 1: Comparing two loaded bytes (`cmp w8, w9` or `subs w8, w8, w9`!)
                if (sb.kind == .loaded and sc.kind == .loaded and sb.load_idx != sc.load_idx) {
                    if (writes_rd) {
                        if (o.a >= 32) return null;
                        // Only allow writing into a loaded scratch register or an untouched scratch reg
                        // (never clobbering an affine pointer/counter!).
                        const sa = st.gpr[o.a];
                        if (sa.kind == .affine and sa.delta != 0) return null;
                        if (sa.kind == .affine32) return null;
                        st.gpr[o.a] = .{ .kind = .byte_diff };
                        st.gpr_written |= @as(u32, 1) << @intCast(o.a);
                    }
                    st.last_flag = .{
                        .kind = .cmp_two_bytes,
                        .load0 = sb.load_idx,
                        .load1 = sc.load_idx,
                    };
                } else if (!writes_rd and sb.kind == .loaded and sc.kind == .affine and sc.root == o.c and sc.delta == 0) {
                    // Case 2a: `cmp w_loaded, w_needle [, uxtb]`
                    st.last_flag = .{
                        .kind = .cmp_byte,
                        .load_idx = sb.load_idx,
                        .needle = .{ .is_imm = false, .reg = o.c, .uxtb = is_uxtb, .w32 = w32 },
                    };
                } else if (!writes_rd and is_plain and sc.kind == .loaded and sb.kind == .affine and sb.root == o.b and sb.delta == 0) {
                    // Case 2b: `cmp w_needle, w_loaded` (only plain, since uxtb applies to Rm = o.c)
                    st.last_flag = .{
                        .kind = .cmp_byte,
                        .load_idx = sc.load_idx,
                        .needle = .{ .is_imm = false, .reg = o.b, .uxtb = false, .w32 = w32 },
                    };
                } else if (!writes_rd and is_plain and o.b != o.c) {
                    // Case 3: Loop control compare `cmp iv, lim` or `cmp lim, iv`
                    const b_ok = (sb.kind == .affine or sb.kind == .affine32) and sb.root == o.b;
                    const c_ok = (sc.kind == .affine or sc.kind == .affine32) and sc.root == o.c;
                    if (!b_ok or !c_ok) return null;
                    if (sb.delta != 0 and sc.delta == 0) {
                        st.last_flag = .{
                            .kind = .ctrl_cmp_reg,
                            .reg = o.b,
                            .w32 = w32,
                            .lim_reg = o.c,
                            .swapped = false,
                            .delta_at_cmp = sb.delta,
                        };
                    } else if (sc.delta != 0 and sb.delta == 0) {
                        st.last_flag = .{
                            .kind = .ctrl_cmp_reg,
                            .reg = o.c,
                            .w32 = w32,
                            .lim_reg = o.b,
                            .swapped = true,
                            .delta_at_cmp = sc.delta,
                        };
                    } else if (sb.delta == 0 and sc.delta == 0 and st.n_loads == 0) {
                        // Pre-update compare before any step (`cmp iv, lim; b.eq exit; ldrb; add iv, #1`):
                        // record both regs; we'll disambiguate which one stepped in `extractScanCtrl`!
                        st.last_flag = .{
                            .kind = .ctrl_cmp_reg,
                            .reg = o.b,
                            .w32 = w32,
                            .lim_reg = o.c,
                            .swapped = false,
                            .delta_at_cmp = 0,
                        };
                    } else return null;
                } else return null;
            },
            .ldr8_i, .ldr8_w, .ldr8_r => {
                // Strictly require zero-extending 1-byte load (`o.d == 0`).
                if (o.d != 0 or o.a >= 32 or o.b >= 32) return null;
                if (st.n_loads >= 2) return null;
                const sb = st.gpr[o.b];
                if (sb.kind != .affine or sb.root != o.b) return null;
                var bl: ByteLoad = undefined;
                switch (o.h) {
                    .ldr8_r => {
                        if (o.c >= 32 or o.c == o.b or o.a == o.b or o.a == o.c) return null;
                        // Require unit byte scale (scale == 0, unshifted 64-bit index).
                        const scale = addrOfRegOffset(o.e, o.f, o.imm) orelse return null;
                        if (scale != 0) return null;
                        if (sb.delta != 0) return null;
                        const si = st.gpr[o.c];
                        if (si.kind != .affine or si.root != o.c) return null;
                        bl = .{
                            .addr_mode = .indexed,
                            .base = o.b,
                            .idx_reg = o.c,
                            .off = si.delta,
                            .dst_reg = o.a,
                            .op_idx = op_idx,
                        };
                    },
                    .ldr8_w => {
                        if (o.a == o.b) return null;
                        const imm_s: i64 = @bitCast(o.imm);
                        if (imm_s == 0 or imm_s > 4096 or imm_s < -4096) return null;
                        const pre = (o.f != 0);
                        const access_off = sb.delta + (if (pre) imm_s else 0);
                        st.gpr[o.b].delta += imm_s;
                        st.gpr_written |= @as(u32, 1) << @intCast(o.b);
                        bl = .{
                            .addr_mode = .ptr_step,
                            .base = o.b,
                            .idx_reg = 0,
                            .off = access_off,
                            .dst_reg = o.a,
                            .op_idx = op_idx,
                        };
                    },
                    .ldr8_i => {
                        if (o.a == o.b) return null;
                        const imm_s: i64 = @bitCast(o.imm);
                        if (imm_s > 4096 or imm_s < -4096) return null;
                        bl = .{
                            .addr_mode = .ptr_step,
                            .base = o.b,
                            .idx_reg = 0,
                            .off = sb.delta + imm_s,
                            .dst_reg = o.a,
                            .op_idx = op_idx,
                        };
                    },
                    else => unreachable,
                }
                const li = st.n_loads;
                st.loads[li] = bl;
                st.n_loads += 1;
                st.gpr[o.a] = .{ .kind = .loaded, .load_idx = li };
                st.gpr_written |= @as(u32, 1) << @intCast(o.a);
            },
            .str8_i, .str8_w, .str8_r => {
                // Single byte store of a loaded byte (for `strcpy` / `stpcpy` / bounded `strncpy`).
                if (st.n_byte_stores >= 1 or o.a >= 32 or o.b >= 32) return null;
                const sv = st.gpr[o.a];
                if (sv.kind != .loaded) return null;
                const sb = st.gpr[o.b];
                if (sb.kind != .affine or sb.root != o.b) return null;
                var bs: ByteStore = undefined;
                switch (o.h) {
                    .str8_r => {
                        if (o.c >= 32 or o.c == o.b) return null;
                        const scale = addrOfRegOffset(o.e, o.f, o.imm) orelse return null;
                        if (scale != 0 or sb.delta != 0) return null;
                        const si = st.gpr[o.c];
                        if (si.kind != .affine or si.root != o.c) return null;
                        bs = .{
                            .addr_mode = .indexed,
                            .base = o.b,
                            .idx_reg = o.c,
                            .off = si.delta,
                            .src_load_idx = sv.load_idx,
                            .op_idx = op_idx,
                        };
                    },
                    .str8_w => {
                        const imm_s: i64 = @bitCast(o.imm);
                        if (imm_s == 0 or imm_s > 4096 or imm_s < -4096) return null;
                        const pre = (o.f != 0);
                        const access_off = sb.delta + (if (pre) imm_s else 0);
                        st.gpr[o.b].delta += imm_s;
                        st.gpr_written |= @as(u32, 1) << @intCast(o.b);
                        bs = .{
                            .addr_mode = .ptr_step,
                            .base = o.b,
                            .idx_reg = 0,
                            .off = access_off,
                            .src_load_idx = sv.load_idx,
                            .op_idx = op_idx,
                        };
                    },
                    .str8_i => {
                        const imm_s: i64 = @bitCast(o.imm);
                        if (imm_s > 4096 or imm_s < -4096) return null;
                        bs = .{
                            .addr_mode = .ptr_step,
                            .base = o.b,
                            .idx_reg = 0,
                            .off = sb.delta + imm_s,
                            .src_load_idx = sv.load_idx,
                            .op_idx = op_idx,
                        };
                    },
                    else => unreachable,
                }
                st.byte_store = bs;
                st.n_byte_stores = 1;
            },
            .cbz_x => {
                if (o.a >= 32) return null;
                const sr = st.gpr[o.a];
                if (sr.kind == .loaded) {
                    // Byte side exit: `cbz w_loaded` (stop on == 0) or `cbnz w_loaded` (stop on != 0)
                    if (!addByteCheck(&st, .{
                        .load_idx = sr.load_idx,
                        .needle = .{ .is_imm = true, .imm = 0, .w32 = (o.e == 32) },
                        .invert = (o.d != 0),
                    })) return null;
                } else if (op_idx == 0 and o.d == 0 and st.n_loads == 0 and st.gpr_written == 0) {
                    // Could be EITHER entry-NUL check (`strcmp` Shape 3: `cbz w10, exit` where w10 is later loaded)
                    // OR pre-load bound check (`cbz x2, exit; ... sub x2, #1`).
                    // Record provisionally as both candidates; matcher resolves cleanly!
                    st.has_entry_nul = true;
                    st.entry_nul_reg = o.a;
                    st.entry_nul_w32 = (o.e == 32);
                } else if (st.n_loads == 0 and o.d == 0 and !st.has_bound_cbz and !st.has_bound_flag and
                    (sr.kind == .affine or sr.kind == .affine32) and sr.root == o.a)
                {
                    st.has_bound_cbz = true;
                    st.bound_cbz_reg = o.a;
                    st.bound_cbz_w32 = (o.e == 32);
                    st.bound_cbz_pre_load = true;
                } else return null;
            },
            .bcond_x => {
                const m: u16 = @as(u16, o.d) | (@as(u16, o.e) << 8);
                const cond = Cond.fromMask(m) orelse return null;
                switch (st.last_flag.kind) {
                    .cmp_byte, .cmp_byte_sub => {
                        const chk = byteCheckFromExitCond(st.last_flag, cond) orelse return null;
                        if (!addByteCheck(&st, chk)) return null;
                    },
                    .cmp_two_bytes => {
                        if (cond != .ne or st.has_diff_check) return null;
                        st.has_diff_check = true;
                    },
                    .ctrl_subs_imm, .ctrl_adds_imm, .ctrl_cmp_imm, .ctrl_cmp_reg => {
                        if (st.n_loads != 0 or st.has_bound_flag or st.has_bound_cbz) return null;
                        const cont = cond.invert() orelse return null;
                        st.has_bound_flag = true;
                        st.bound_flag = st.last_flag;
                        st.bound_cont_cond = cont;
                        st.bound_is_pre_load = true;
                    },
                    .none => return null,
                }
            },
            else => return null,
        }
    }

    // Disambiguate op-0 `cbz_x` (entry NUL check vs pre-load bound counter).
    if (st.has_entry_nul) {
        const er = st.gpr[st.entry_nul_reg];
        if (er.kind == .loaded) {
            // Confirmed entry NUL check on loaded byte register!
        } else if ((er.kind == .affine or er.kind == .affine32) and er.root == st.entry_nul_reg and er.delta != 0 and
            !st.has_bound_cbz and !st.has_bound_flag)
        {
            // Actually a pre-load bound counter (`cbz x2, exit; ... sub x2, #1`)!
            st.has_entry_nul = false;
            st.has_bound_cbz = true;
            st.bound_cbz_reg = st.entry_nul_reg;
            st.bound_cbz_w32 = st.entry_nul_w32;
            st.bound_cbz_pre_load = true;
        } else return null;
    }

    // Disambiguate pre-load `cmp wR, #imm; b.eq/b.ne exit` (`printf_core` entry byte check)!
    if (st.has_bound_flag and st.bound_is_pre_load and st.bound_flag.kind == .ctrl_cmp_imm and
        st.bound_flag.delta_at_cmp == 0 and st.bound_flag.lim_imm <= 255 and
        (st.bound_cont_cond == .ne or st.bound_cont_cond == .eq))
    {
        const er = st.gpr[st.bound_flag.reg];
        if (er.kind == .loaded and !st.has_entry_nul) {
            const exit_invert = (st.bound_cont_cond == .eq); // cont==eq => exit==ne
            st.entry_guard = .{
                .present = true,
                .reg = st.bound_flag.reg,
                .imm = @intCast(st.bound_flag.lim_imm),
                .w32 = st.bound_flag.w32,
                .invert = exit_invert,
            };
            if (!addByteCheck(&st, .{
                .load_idx = er.load_idx,
                .needle = .{ .is_imm = true, .imm = @intCast(st.bound_flag.lim_imm), .w32 = st.bound_flag.w32 },
                .invert = exit_invert,
            })) return null;
            st.has_bound_flag = false;
        }
    }

    // Analyze terminator (last op).
    switch (last.h) {
        .cbz => {
            if (last.a >= 32) return null;
            const sr = st.gpr[last.a];
            if (sr.kind == .loaded) {
                // `cbnz w_loaded, loop` (d=1 -> stop on == 0) or `cbz w_loaded, loop` (d=0 -> stop on != 0)
                if (!addByteCheck(&st, .{
                    .load_idx = sr.load_idx,
                    .needle = .{ .is_imm = true, .imm = 0, .w32 = (last.e == 32) },
                    .invert = (last.d == 0),
                })) return null;
            } else if (last.d == 1 and !st.has_bound_flag and !st.has_bound_cbz and
                (sr.kind == .affine or sr.kind == .affine32) and sr.root == last.a and sr.delta != 0)
            {
                st.has_bound_cbz = true;
                st.bound_cbz_reg = last.a;
                st.bound_cbz_w32 = (last.e == 32);
                st.bound_cbz_pre_load = false;
            } else return null;
        },
        .bcond => {
            const m: u16 = @as(u16, last.d) | (@as(u16, last.e) << 8);
            const cond = Cond.fromMask(m) orelse return null;
            switch (st.last_flag.kind) {
                .cmp_byte, .cmp_byte_sub => {
                    const exit_cond = cond.invert() orelse return null;
                    const chk = byteCheckFromExitCond(st.last_flag, exit_cond) orelse return null;
                    if (!addByteCheck(&st, chk)) return null;
                },
                .cmp_two_bytes => {
                    // Loop continues while bytes are equal (`b.eq loop`).
                    if (cond != .eq or st.has_diff_check) return null;
                    st.has_diff_check = true;
                },
                .ctrl_subs_imm, .ctrl_adds_imm, .ctrl_cmp_imm, .ctrl_cmp_reg => {
                    if (st.has_bound_flag or st.has_bound_cbz) return null;
                    st.has_bound_flag = true;
                    st.bound_flag = st.last_flag;
                    st.bound_cont_cond = cond;
                    st.bound_is_pre_load = false;
                },
                .none => return null,
            }
        },
        else => return null,
    }

    return st;
}

const ScanCtrlResult = struct {
    ctrl: LoopCtrl,
    pre_bound_post_update: bool,
};

fn extractScanCtrl(st: *const ScanAnalysis) ?ScanCtrlResult {
    if (st.has_bound_cbz) {
        const reg = st.bound_cbz_reg;
        const sr = st.gpr[reg];
        if (sr.root != reg or sr.delta == 0) return null;
        if (st.bound_cbz_w32) {
            if (sr.kind != .affine32 and sr.kind != .affine) return null;
        } else {
            if (sr.kind != .affine) return null;
        }
        const step: u64 = @abs(sr.delta);
        if (step == 0 or step > 4096) return null;
        return .{
            .ctrl = .{
                .kind = if (sr.delta < 0) .sub_ne else .add_ne,
                .reg = reg,
                .w32 = st.bound_cbz_w32,
                .step = step,
            },
            .pre_bound_post_update = false,
        };
    }

    if (!st.has_bound_flag) return null;
    var fs = st.bound_flag;

    // Resolve pre-update `cmp_reg` where both operands had delta == 0 at compare time.
    if (fs.kind == .ctrl_cmp_reg and fs.delta_at_cmp == 0) {
        const sr0 = st.gpr[fs.reg];
        const sr1 = st.gpr[fs.lim_reg];
        const m0 = (sr0.kind == .affine or sr0.kind == .affine32) and sr0.root == fs.reg and sr0.delta != 0;
        const m1 = (sr1.kind == .affine or sr1.kind == .affine32) and sr1.root == fs.lim_reg and sr1.delta != 0;
        if (m0 and !m1) {
            // fs.reg is iv, fs.lim_reg is limit
        } else if (m1 and !m0) {
            const tmp = fs.reg;
            fs.reg = fs.lim_reg;
            fs.lim_reg = tmp;
            fs.swapped = !fs.swapped;
        } else return null;
    }

    const sr = st.gpr[fs.reg];
    if (sr.root != fs.reg or sr.delta == 0) return null;
    if (fs.w32 and sr.kind != .affine32) return null;
    if (!fs.w32 and sr.kind != .affine) return null;

    const is_pre_update = (fs.delta_at_cmp == 0);
    if (!is_pre_update and sr.delta != fs.delta_at_cmp) return null;
    if (is_pre_update and !st.bound_is_pre_load) return null;

    const total_step: u64 = @abs(sr.delta);
    if (total_step == 0 or total_step > 4096) return null;

    const pre_post = st.bound_is_pre_load and !is_pre_update;

    switch (fs.kind) {
        .ctrl_subs_imm => {
            if (sr.delta != -@as(i64, @intCast(fs.step))) return null;
            const tk: TermKind = switch (st.bound_cont_cond) {
                .ne => .sub_ne,
                .hi => .sub_hi,
                .hs => .sub_hs,
                .gt => .sub_gt,
                .pl => .sub_pl,
                else => return null,
            };
            return .{
                .ctrl = .{ .kind = tk, .reg = fs.reg, .w32 = fs.w32, .step = fs.step },
                .pre_bound_post_update = pre_post,
            };
        },
        .ctrl_adds_imm => {
            if (sr.delta != @as(i64, @intCast(fs.step))) return null;
            if (st.bound_cont_cond != .ne) return null;
            return .{
                .ctrl = .{ .kind = .add_ne, .reg = fs.reg, .w32 = fs.w32, .step = fs.step },
                .pre_bound_post_update = pre_post,
            };
        },
        .ctrl_cmp_imm, .ctrl_cmp_reg => {
            if (fs.kind == .ctrl_cmp_reg) {
                if ((st.gpr_written & (@as(u32, 1) << @intCast(fs.lim_reg))) != 0) return null;
            }
            const eff_cond = if (fs.swapped) (st.bound_cont_cond.swapOperands() orelse return null) else st.bound_cont_cond;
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
                .ctrl = .{
                    .kind = tk,
                    .reg = fs.reg,
                    .w32 = fs.w32,
                    .step = total_step,
                    .lim_is_imm = (fs.kind == .ctrl_cmp_imm),
                    .lim_reg = fs.lim_reg,
                    .lim_imm = fs.lim_imm,
                },
                .pre_bound_post_update = pre_post,
            };
        },
        else => return null,
    }
}

/// Validate extra written GPRs in a byte-scan loop: allow loaded/diff temps and at most
/// ONE independent companion affine counter (`aux`). Reject any other clobbered register!
fn extractScanAuxAndCheckWrites(st: *const ScanAnalysis, struct_written: u32, forbidden_mask: u32) ?AuxStep {
    var aux: AuxStep = .{};
    var extra = st.gpr_written & ~struct_written;
    while (extra != 0) {
        const r: u5 = @intCast(@ctz(extra));
        extra &= extra - 1;
        const rbit: u32 = @as(u32, 1) << r;
        if ((forbidden_mask & rbit) != 0) return null;
        const sr = st.gpr[r];
        switch (sr.kind) {
            .loaded, .loaded_sub, .byte_diff => {},
            .affine, .affine32 => {
                if (sr.root != r or sr.delta == 0 or aux.present) return null;
                aux = .{
                    .present = true,
                    .reg = r,
                    .w32 = (sr.kind == .affine32),
                    .step = sr.delta,
                };
            },
        }
    }
    return aux;
}

fn checkNeedleInvariant(st: *const ScanAnalysis, n: Needle) bool {
    if (n.is_imm) return true;
    return (st.gpr_written & (@as(u32, 1) << @intCast(n.reg))) == 0;
}

/// Match an unbounded forward unit-stride AArch64 `strlen` / `strchr` / range-scan / skip-byte self-loop.
pub fn matchStrlen(block_ops: anytype) ?StrlenPattern {
    const st = analyzeScanLoop(block_ops) orelse return null;
    if (st.n_loads != 1 or st.n_byte_stores != 0 or st.has_diff_check or st.has_entry_nul) return null;
    if (st.has_bound_flag or st.has_bound_cbz) return null;
    if (st.n_byte_checks == 0 or st.n_byte_checks > 3) return null;

    const ld = st.loads[0];
    const c0 = st.byte_checks[0];
    if (c0.load_idx != 0 or !checkNeedleInvariant(&st, c0.needle)) return null;
    var has_n2 = false;
    var n2: Needle = .{};
    var inv2 = false;
    var has_n3 = false;
    var n3: Needle = .{};
    var inv3 = false;
    if (st.n_byte_checks >= 2) {
        const c1 = st.byte_checks[1];
        if (c1.load_idx != 0 or !checkNeedleInvariant(&st, c1.needle)) return null;
        has_n2 = true;
        n2 = c1.needle;
        inv2 = c1.invert;
    }
    if (st.n_byte_checks >= 3) {
        const c2 = st.byte_checks[2];
        if (c2.load_idx != 0 or !checkNeedleInvariant(&st, c2.needle)) return null;
        has_n3 = true;
        n3 = c2.needle;
        inv3 = c2.invert;
    }

    var struct_written: u32 = 0;
    var forbidden: u32 = 0;
    if (!c0.needle.is_imm) forbidden |= @as(u32, 1) << @intCast(c0.needle.reg);
    if (has_n2 and !n2.is_imm) forbidden |= @as(u32, 1) << @intCast(n2.reg);
    if (has_n3 and !n3.is_imm) forbidden |= @as(u32, 1) << @intCast(n3.reg);

    switch (ld.addr_mode) {
        .ptr_step => {
            const sp_sym = st.gpr[ld.base];
            if (sp_sym.kind != .affine or sp_sym.root != ld.base or sp_sym.delta != 1) return null;
            struct_written |= @as(u32, 1) << @intCast(ld.base);
        },
        .indexed => {
            if ((st.gpr_written & (@as(u32, 1) << @intCast(ld.base))) != 0) return null;
            const si = st.gpr[ld.idx_reg];
            if (si.kind != .affine or si.root != ld.idx_reg or si.delta != 1) return null;
            struct_written |= @as(u32, 1) << @intCast(ld.idx_reg);
            forbidden |= @as(u32, 1) << @intCast(ld.base);
        },
    }

    const aux = extractScanAuxAndCheckWrites(&st, struct_written, forbidden) orelse return null;

    return .{
        .addr_mode = ld.addr_mode,
        .ptr_reg = ld.base,
        .idx_reg = ld.idx_reg,
        .off = ld.off,
        .needle = c0.needle,
        .invert = c0.invert,
        .has_needle2 = has_n2,
        .needle2 = n2,
        .invert2 = inv2,
        .has_needle3 = has_n3,
        .needle3 = n3,
        .invert3 = inv3,
        .entry_guard = st.entry_guard,
        .aux = aux,
        .n_ops = @intCast(block_ops.len),
    };
}

/// Match a bounded forward unit-stride AArch64 `memchr` / `strnlen` / range-scan self-loop.
pub fn matchMemchr(block_ops: anytype) ?MemchrPattern {
    const st = analyzeScanLoop(block_ops) orelse return null;
    if (st.n_loads != 1 or st.n_byte_stores != 0 or st.has_diff_check or st.has_entry_nul) return null;
    if (st.n_byte_checks == 0 or st.n_byte_checks > 3) return null;

    const ctrl_res = extractScanCtrl(&st) orelse return null;
    const ctrl = ctrl_res.ctrl;
    const ld = st.loads[0];
    const c0 = st.byte_checks[0];
    if (c0.load_idx != 0 or !checkNeedleInvariant(&st, c0.needle)) return null;
    var has_n2 = false;
    var n2: Needle = .{};
    var inv2 = false;
    var has_n3 = false;
    var n3: Needle = .{};
    var inv3 = false;
    if (st.n_byte_checks >= 2) {
        const c1 = st.byte_checks[1];
        if (c1.load_idx != 0 or !checkNeedleInvariant(&st, c1.needle)) return null;
        has_n2 = true;
        n2 = c1.needle;
        inv2 = c1.invert;
    }
    if (st.n_byte_checks >= 3) {
        const c2 = st.byte_checks[2];
        if (c2.load_idx != 0 or !checkNeedleInvariant(&st, c2.needle)) return null;
        has_n3 = true;
        n3 = c2.needle;
        inv3 = c2.invert;
    }

    var struct_written: u32 = @as(u32, 1) << @intCast(ctrl.reg);
    var forbidden: u32 = 0;
    if (!c0.needle.is_imm) forbidden |= @as(u32, 1) << @intCast(c0.needle.reg);
    if (has_n2 and !n2.is_imm) forbidden |= @as(u32, 1) << @intCast(n2.reg);
    if (has_n3 and !n3.is_imm) forbidden |= @as(u32, 1) << @intCast(n3.reg);
    if (!ctrl.lim_is_imm and (ctrl.kind == .cmp_up_lo or ctrl.kind == .cmp_up_ne or ctrl.kind == .cmp_up_lt or
        ctrl.kind == .cmp_down_hi or ctrl.kind == .cmp_down_ne))
    {
        forbidden |= @as(u32, 1) << @intCast(ctrl.lim_reg);
    }

    switch (ld.addr_mode) {
        .ptr_step => {
            const sp_sym = st.gpr[ld.base];
            if (sp_sym.kind != .affine or sp_sym.root != ld.base or sp_sym.delta != 1) return null;
            struct_written |= @as(u32, 1) << @intCast(ld.base);
            if (ctrl.reg == ld.base) {
                if (ctrl.w32 or ctrl.kind.isDecrement() or ctrl.step != 1) return null;
            }
        },
        .indexed => {
            if ((st.gpr_written & (@as(u32, 1) << @intCast(ld.base))) != 0) return null;
            const si = st.gpr[ld.idx_reg];
            if (si.kind != .affine or si.root != ld.idx_reg or si.delta != 1) return null;
            struct_written |= @as(u32, 1) << @intCast(ld.idx_reg);
            forbidden |= @as(u32, 1) << @intCast(ld.base);
            if (ctrl.reg == ld.idx_reg) {
                if (ctrl.w32 or ctrl.kind.isDecrement() or ctrl.step != 1) return null;
            }
        },
    }

    const aux = extractScanAuxAndCheckWrites(&st, struct_written, forbidden) orelse return null;

    return .{
        .addr_mode = ld.addr_mode,
        .ptr_reg = ld.base,
        .idx_reg = ld.idx_reg,
        .off = ld.off,
        .needle = c0.needle,
        .invert = c0.invert,
        .has_needle2 = has_n2,
        .needle2 = n2,
        .invert2 = inv2,
        .has_needle3 = has_n3,
        .needle3 = n3,
        .invert3 = inv3,
        .entry_guard = st.entry_guard,
        .ctrl = ctrl,
        .pre_bound_post_update = ctrl_res.pre_bound_post_update,
        .aux = aux,
        .n_ops = @intCast(block_ops.len),
    };
}

/// Match a bounded forward unit-stride AArch64 `memcmp` / `bcmp` self-loop.
pub fn matchMemcmp(block_ops: anytype) ?MemcmpPattern {
    const st = analyzeScanLoop(block_ops) orelse return null;
    if (st.n_loads != 2 or st.n_byte_stores != 0 or !st.has_diff_check or st.n_byte_checks != 0 or st.has_entry_nul or st.entry_guard.present) return null;

    const ctrl_res = extractScanCtrl(&st) orelse return null;
    const ctrl = ctrl_res.ctrl;
    const l0 = st.loads[0];
    const l1 = st.loads[1];
    if (l0.addr_mode != l1.addr_mode) return null;

    var struct_written: u32 = @as(u32, 1) << @intCast(ctrl.reg);
    var forbidden: u32 = 0;
    if (!ctrl.lim_is_imm and (ctrl.kind == .cmp_up_lo or ctrl.kind == .cmp_up_ne or ctrl.kind == .cmp_up_lt or
        ctrl.kind == .cmp_down_hi or ctrl.kind == .cmp_down_ne))
    {
        forbidden |= @as(u32, 1) << @intCast(ctrl.lim_reg);
    }

    switch (l0.addr_mode) {
        .ptr_step => {
            if (l0.base == l1.base) return null;
            const s0 = st.gpr[l0.base];
            const s1 = st.gpr[l1.base];
            if (s0.kind != .affine or s0.root != l0.base or s0.delta != 1) return null;
            if (s1.kind != .affine or s1.root != l1.base or s1.delta != 1) return null;
            struct_written |= (@as(u32, 1) << @intCast(l0.base)) | (@as(u32, 1) << @intCast(l1.base));
            if (ctrl.reg == l0.base or ctrl.reg == l1.base) {
                if (ctrl.w32 or ctrl.kind.isDecrement() or ctrl.step != 1) return null;
            }
        },
        .indexed => {
            if (l0.idx_reg != l1.idx_reg) return null;
            if ((st.gpr_written & ((@as(u32, 1) << @intCast(l0.base)) | (@as(u32, 1) << @intCast(l1.base)))) != 0) return null;
            const si = st.gpr[l0.idx_reg];
            if (si.kind != .affine or si.root != l0.idx_reg or si.delta != 1) return null;
            struct_written |= @as(u32, 1) << @intCast(l0.idx_reg);
            forbidden |= (@as(u32, 1) << @intCast(l0.base)) | (@as(u32, 1) << @intCast(l1.base));
            if (ctrl.reg == l0.idx_reg) {
                if (ctrl.w32 or ctrl.kind.isDecrement() or ctrl.step != 1) return null;
            }
        },
    }

    const aux = extractScanAuxAndCheckWrites(&st, struct_written, forbidden) orelse return null;

    return .{
        .addr_mode = l0.addr_mode,
        .p1_reg = l0.base,
        .p2_reg = l1.base,
        .idx_reg = l0.idx_reg,
        .off1 = l0.off,
        .off2 = l1.off,
        .ctrl = ctrl,
        .pre_bound_post_update = ctrl_res.pre_bound_post_update,
        .aux = aux,
        .n_ops = @intCast(block_ops.len),
    };
}

/// Match a NUL-terminated forward unit-stride AArch64 `strcmp` OR bounded `strncmp` self-loop.
pub fn matchStrcmp(block_ops: anytype) ?StrcmpPattern {
    const st = analyzeScanLoop(block_ops) orelse return null;
    if (st.n_loads != 2 or st.n_byte_stores != 0 or !st.has_diff_check or st.entry_guard.present) return null;

    // Require EXACTLY one NUL stop condition: either post-load (`n_byte_checks == 1`, needle == 0, !invert)
    // OR entry-NUL (`has_entry_nul == true` and `n_byte_checks == 0`, SQLite-style).
    if (st.has_entry_nul) {
        if (st.n_byte_checks != 0) return null;
        if (st.entry_nul_reg != st.loads[0].dst_reg and st.entry_nul_reg != st.loads[1].dst_reg) return null;
        // Entry NUL register must remain a clean loaded byte (not overwritten by `subs` diff).
        if (st.gpr[st.entry_nul_reg].kind != .loaded) return null;
    } else {
        if (st.n_byte_checks != 1) return null;
        const bc = st.byte_checks[0];
        if (bc.invert or !bc.needle.is_imm or bc.needle.is_range or bc.needle.imm != 0) return null;
    }

    var has_ctrl = false;
    var ctrl: LoopCtrl = undefined;
    var pre_bound = false;
    var struct_written: u32 = 0;
    var forbidden: u32 = 0;
    if (st.has_bound_flag or st.has_bound_cbz) {
        const ctrl_res = extractScanCtrl(&st) orelse return null;
        has_ctrl = true;
        ctrl = ctrl_res.ctrl;
        pre_bound = ctrl_res.pre_bound_post_update;
        struct_written |= @as(u32, 1) << @intCast(ctrl.reg);
        if (!ctrl.lim_is_imm and (ctrl.kind == .cmp_up_lo or ctrl.kind == .cmp_up_ne or ctrl.kind == .cmp_up_lt or
            ctrl.kind == .cmp_down_hi or ctrl.kind == .cmp_down_ne))
        {
            forbidden |= @as(u32, 1) << @intCast(ctrl.lim_reg);
        }
    }

    const l0 = st.loads[0];
    const l1 = st.loads[1];
    if (l0.addr_mode != l1.addr_mode) return null;

    switch (l0.addr_mode) {
        .ptr_step => {
            if (l0.base == l1.base) return null;
            const s0 = st.gpr[l0.base];
            const s1 = st.gpr[l1.base];
            if (s0.kind != .affine or s0.root != l0.base or s0.delta != 1) return null;
            if (s1.kind != .affine or s1.root != l1.base or s1.delta != 1) return null;
            struct_written |= (@as(u32, 1) << @intCast(l0.base)) | (@as(u32, 1) << @intCast(l1.base));
            if (has_ctrl and (ctrl.reg == l0.base or ctrl.reg == l1.base)) {
                if (ctrl.w32 or ctrl.kind.isDecrement() or ctrl.step != 1) return null;
            }
        },
        .indexed => {
            if (l0.idx_reg != l1.idx_reg) return null;
            if ((st.gpr_written & ((@as(u32, 1) << @intCast(l0.base)) | (@as(u32, 1) << @intCast(l1.base)))) != 0) return null;
            const si = st.gpr[l0.idx_reg];
            if (si.kind != .affine or si.root != l0.idx_reg or si.delta != 1) return null;
            struct_written |= @as(u32, 1) << @intCast(l0.idx_reg);
            forbidden |= (@as(u32, 1) << @intCast(l0.base)) | (@as(u32, 1) << @intCast(l1.base));
            if (has_ctrl and ctrl.reg == l0.idx_reg) {
                if (ctrl.w32 or ctrl.kind.isDecrement() or ctrl.step != 1) return null;
            }
        },
    }

    const aux = extractScanAuxAndCheckWrites(&st, struct_written, forbidden) orelse return null;

    return .{
        .addr_mode = l0.addr_mode,
        .p1_reg = l0.base,
        .p2_reg = l1.base,
        .idx_reg = l0.idx_reg,
        .off1 = l0.off,
        .off2 = l1.off,
        .has_entry_nul = st.has_entry_nul,
        .entry_nul_reg = st.entry_nul_reg,
        .entry_nul_w32 = st.entry_nul_w32,
        .has_ctrl = has_ctrl,
        .ctrl = ctrl,
        .pre_bound_post_update = pre_bound,
        .aux = aux,
        .n_ops = @intCast(block_ops.len),
    };
}

/// Match a NUL-terminated forward unit-stride AArch64 `strcpy` / `stpcpy` (or bounded `strncpy`) self-loop.
pub fn matchStrcpy(block_ops: anytype) ?StrcpyPattern {
    const st = analyzeScanLoop(block_ops) orelse return null;
    if (st.n_loads != 1 or st.n_byte_stores != 1 or st.has_diff_check or st.has_entry_nul or st.entry_guard.present) return null;
    if (st.n_byte_checks != 1) return null;
    const bc = st.byte_checks[0];
    if (bc.load_idx != 0 or bc.invert or !bc.needle.is_imm or bc.needle.is_range or bc.needle.imm != 0) return null;

    const ld = st.loads[0];
    const bs = st.byte_store;
    if (bs.src_load_idx != 0 or ld.addr_mode != bs.addr_mode) return null;

    var has_ctrl = false;
    var ctrl: LoopCtrl = undefined;
    var pre_bound = false;
    var struct_written: u32 = 0;
    var forbidden: u32 = 0;
    if (st.has_bound_flag or st.has_bound_cbz) {
        const ctrl_res = extractScanCtrl(&st) orelse return null;
        has_ctrl = true;
        ctrl = ctrl_res.ctrl;
        pre_bound = ctrl_res.pre_bound_post_update;
        struct_written |= @as(u32, 1) << @intCast(ctrl.reg);
        if (!ctrl.lim_is_imm and (ctrl.kind == .cmp_up_lo or ctrl.kind == .cmp_up_ne or ctrl.kind == .cmp_up_lt or
            ctrl.kind == .cmp_down_hi or ctrl.kind == .cmp_down_ne))
        {
            forbidden |= @as(u32, 1) << @intCast(ctrl.lim_reg);
        }
    }

    switch (ld.addr_mode) {
        .ptr_step => {
            if (ld.base == bs.base) return null;
            const ss = st.gpr[ld.base];
            const sd = st.gpr[bs.base];
            if (ss.kind != .affine or ss.root != ld.base or ss.delta != 1) return null;
            if (sd.kind != .affine or sd.root != bs.base or sd.delta != 1) return null;
            struct_written |= (@as(u32, 1) << @intCast(ld.base)) | (@as(u32, 1) << @intCast(bs.base));
            if (has_ctrl and (ctrl.reg == ld.base or ctrl.reg == bs.base)) {
                if (ctrl.w32 or ctrl.kind.isDecrement() or ctrl.step != 1) return null;
            }
        },
        .indexed => {
            if (ld.idx_reg != bs.idx_reg or ld.base == bs.base) return null;
            if ((st.gpr_written & ((@as(u32, 1) << @intCast(ld.base)) | (@as(u32, 1) << @intCast(bs.base)))) != 0) return null;
            const si = st.gpr[ld.idx_reg];
            if (si.kind != .affine or si.root != ld.idx_reg or si.delta != 1) return null;
            struct_written |= @as(u32, 1) << @intCast(ld.idx_reg);
            forbidden |= (@as(u32, 1) << @intCast(ld.base)) | (@as(u32, 1) << @intCast(bs.base));
            if (has_ctrl and ctrl.reg == ld.idx_reg) {
                if (ctrl.w32 or ctrl.kind.isDecrement() or ctrl.step != 1) return null;
            }
        },
    }

    const aux = extractScanAuxAndCheckWrites(&st, struct_written, forbidden) orelse return null;

    return .{
        .addr_mode = ld.addr_mode,
        .dst_reg = bs.base,
        .src_reg = ld.base,
        .idx_reg = ld.idx_reg,
        .dst_off = bs.off,
        .src_off = ld.off,
        .has_ctrl = has_ctrl,
        .ctrl = ctrl,
        .pre_bound_post_update = pre_bound,
        .aux = aux,
        .n_ops = @intCast(block_ops.len),
    };
}

/// Combined recognizer: tries `memset`, `memcpy`, `strlen`, `memchr`, `memcmp`, `strcmp`/`strncmp`, `strcpy`.
pub fn match(block_ops: anytype) ?Intrinsic {
    if (matchMemset(block_ops)) |ms| return .{ .memset = ms };
    if (matchMemcpy(block_ops)) |mc| return .{ .memcpy = mc };
    if (matchStrlen(block_ops)) |sl| return .{ .strlen = sl };
    if (matchMemchr(block_ops)) |mh| return .{ .memchr = mh };
    if (matchMemcmp(block_ops)) |mp| return .{ .memcmp = mp };
    if (matchStrcmp(block_ops)) |sc| return .{ .strcmp = sc };
    if (matchStrcpy(block_ops)) |cp| return .{ .strcpy = cp };
    return null;
}

// ---- Wasm bulk-memory / multi-memory / SIMD emitter helpers -------------------

/// Emit WebAssembly `v128.load` on memory 1 (`env.guest_va`, align=0, offset=0):
/// `0xfd 0x00 0x40 0x01 0x00`. Operand stack (memory32): `[addr: i32] -> [v128]`.
pub fn emitV128Load1(e: anytype) void {
    e.op(0xfd);
    e.uleb(S.v128_load);
    e.uleb(0x40); // align=0 | multi-memory flag 0x40
    e.uleb(guest_va_memidx);
    e.uleb(0);
}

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

/// Exact unsigned division `x / d` for ALL `0 <= x <= 0x7fff_ffff` (`2^31 - 1`)
/// and any compile-time constant `d` in `1..=4096` with ZERO `i64.div_u`:
///   - `d <= 1`: no-op
///   - power of 2: single `i64.shr_u`
///   - general `d`: single `i64.mul` + `i64.shr_u` using exact reciprocal
///     `M = ceil(2^(32 + floor(log2 d)) / d) < 2^32` (so `x * M < 2^63`, no overflow,
///     and `x * (M * d - 2^sh) < 2^31 * d < 2^sh`, 100% exact for all `x <= 2^31 - 1`).
fn emitDivConstU31(e: anytype, d: u64) void {
    if (d <= 1) return;
    if (std.math.isPowerOfTwo(d)) {
        e.k64(@as(u64, std.math.log2_int(u64, d)));
        e.op(W.i64_shr_u);
        return;
    }
    const k: u6 = @intCast(std.math.log2_int(u64, d));
    const sh: u6 = 32 + k;
    // `d <= 4096` in all patterns (holds for any `d < 2^30`), so `sh <= 61` and
    // `(1 << sh) + d - 1` fits in native `u64` (zero `u128` / `__udivti3` import!).
    const m: u64 = ((@as(u64, 1) << sh) + d - 1) / d;
    e.k64(m);
    e.op(W.i64_mul);
    e.k64(sh);
    e.op(W.i64_shr_u);
}

/// Exact unsigned division `x / d` for arbitrary `u64` `x` when the quotient
/// will be clamped to `<= max_chunk_bytes / d`:
///   - power of 2: exact 64-bit `i64.shr_u`
///   - general `d`: clamps `x = min(x, 0x7fff_ffff)` first, then `emitDivConstU31(e, d)`.
/// Uses `l_bytes` as temporary (caller guarantees `l_bytes` is dead).
fn emitDivConstUCapped(e: anytype, d: u64) void {
    if (d <= 1) return;
    if (std.math.isPowerOfTwo(d)) {
        e.k64(@as(u64, std.math.log2_int(u64, d)));
        e.op(W.i64_shr_u);
        return;
    }
    e.tee(l_bytes);
    e.k64(0x7fff_ffff);
    e.get(l_bytes);
    e.k64(0x7fff_ffff);
    e.op(W.i64_lt_u);
    e.op(W.select);
    emitDivConstU31(e, d);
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

/// Given `x >= s` in `l_k` (and dead `l_bytes`), verify exact divisibility `x % s == 0`
/// (branching to depth 0 `$skip` otherwise), store `l_k = x / s - 1`, and leave `l_k`
/// on the operand stack with ZERO `i64.div_u` and ZERO `i64.rem_u`!
fn emitDivExactSub1(e: anytype, s: u64) void {
    if (s == 1) {
        e.get(l_k);
        e.k64(1);
        e.op(W.i64_sub);
        e.tee(l_k);
        return;
    }
    if (std.math.isPowerOfTwo(s)) {
        e.get(l_k);
        e.k64(s - 1);
        e.op(W.i64_and);
        e.op(W.i64_eqz);
        e.op(W.i32_eqz);
        e.op(W.br_if);
        e.uleb(0);
        e.get(l_k);
        e.k64(@as(u64, std.math.log2_int(u64, s)));
        e.op(W.i64_shr_u);
        e.k64(1);
        e.op(W.i64_sub);
        e.tee(l_k);
        return;
    }
    // Non-power-of-2 `s`: reject `x > 0x7fff_ffff` conservatively (falls back to normal loop)
    // so 1-multiply `emitDivConstU31` + `q * s != x` is 100% exact with 0 div/rem instructions.
    e.get(l_k);
    e.k64(0x7fff_ffff);
    e.op(W.i64_gt_u);
    e.op(W.br_if);
    e.uleb(0);
    e.get(l_k);
    emitDivConstU31(e, s);
    e.tee(l_bytes);
    e.k64(s);
    e.op(W.i64_mul);
    e.get(l_k);
    e.op(W.i64_ne);
    e.op(W.br_if);
    e.uleb(0);
    e.get(l_bytes);
    e.k64(1);
    e.op(W.i64_sub);
    e.tee(l_k);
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

/// Emit exact `extra = N - 1` trip-count calculation into `l_k` AND leave `l_k` on top
/// of the operand stack; branches to `skip_depth` (`0` = enclosing `$skip` block) on
/// wraparound / non-divisibility / `extra == 0`.
fn emitTripCount(e: anytype, ctrl: LoopCtrl) void {
    const s = ctrl.step;
    const max_u: u64 = if (ctrl.w32) std.math.maxInt(u32) else std.math.maxInt(u64);
    const max_s: i64 = if (ctrl.w32) std.math.maxInt(i32) else std.math.maxInt(i64);

    switch (ctrl.kind) {
        .sub_ne => {
            emitPushCtrl(e, ctrl);
            e.tee(l_k);
            if (s == 1) {
                e.op(W.i64_eqz);
            } else {
                e.k64(s);
                e.op(W.i64_lt_u);
            }
            e.op(W.br_if);
            e.uleb(0);
            emitDivExactSub1(e, s);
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
            if (s == 1) {
                e.op(W.i64_eqz);
            } else {
                e.k64(s);
                e.op(W.i64_lt_u);
            }
            e.op(W.br_if);
            e.uleb(0);
            emitDivExactSub1(e, s);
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
            emitDivConstUCapped(e, s);
            e.tee(l_k);
        },
        .sub_hs => {
            emitPushCtrl(e, ctrl);
            emitDivConstUCapped(e, s);
            e.tee(l_k);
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
            emitDivConstUCapped(e, s);
            e.tee(l_k);
        },
        .sub_pl => {
            emitPushCtrlSigned(e, ctrl);
            e.tee(l_k);
            e.k64(0);
            e.op(W.i64_lt_s);
            e.op(W.br_if);
            e.uleb(0);
            e.get(l_k);
            emitDivConstUCapped(e, s);
            e.tee(l_k);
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
            emitDivConstUCapped(e, s);
            e.tee(l_k);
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
            if (s == 1) {
                // `lim > iv` already verified, so `lim - iv >= 1` is guaranteed.
                e.k64(1);
                e.op(W.i64_sub);
                e.tee(l_k);
            } else {
                e.tee(l_k);
                e.k64(s);
                e.op(W.i64_lt_u);
                e.op(W.br_if);
                e.uleb(0);
                emitDivExactSub1(e, s);
            }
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
            emitDivConstUCapped(e, s);
            e.tee(l_k);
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
            emitDivConstUCapped(e, s);
            e.tee(l_k);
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
            if (s == 1) {
                // `iv > lim` already verified, so `iv - lim >= 1` is guaranteed.
                e.k64(1);
                e.op(W.i64_sub);
                e.tee(l_k);
            } else {
                e.tee(l_k);
                e.k64(s);
                e.op(W.i64_lt_u);
                e.op(W.br_if);
                e.uleb(0);
                emitDivExactSub1(e, s);
            }
        },
    }
}

/// Expects `l_k` on top of the operand stack (left by `emitTripCount`).
/// Clamp `l_k` by `min(l_k, l_jl / ninsn, max_chunk_bytes / step)`, verify
/// `l_k >= min_iters`, and compute `l_bytes = l_k * step` (when `step > 1`;
/// when `step == 1`, callers alias `bytes_loc = l_k` directly with zero copy!).
/// - `CAP_NO_BUDGET` (`e.no_budget`): skips `l_jl` check/division/clamp completely.
/// - Budgeted (`!e.no_budget`): fast-checks `l_k * ninsn > l_jl` (unlikely cold path);
///   inside the cold path `l_jl < 2^31` is guaranteed, so `emitDivConstU31` computes
///   `l_jl / ninsn` with ZERO `i64.div_u` instructions!
fn emitBudgetAndChunkClamp(e: anytype, ninsn: u64, step: u64) void {
    const no_budget = isNoBudget(e);
    const min_iters = if (step >= 16) min_bulk_iters_wide else min_bulk_iters_narrow;
    const raw_max_iters = max_chunk_bytes / step;
    const max_iters: u64 = if (no_budget or ninsn <= 1 or std.math.isPowerOfTwo(ninsn))
        raw_max_iters
    else
        @min(raw_max_iters, 0x7fff_ffff / ninsn);

    // Fast exit for tiny micro-loops (`l_k < min_iters`, using `l_k` already on stack!).
    e.k64(min_iters);
    e.op(W.i64_lt_u);
    e.op(W.br_if);
    e.uleb(0);

    // l_k = min(l_k, max_iters)
    e.get(l_k);
    e.k64(max_iters);
    e.get(l_k);
    e.k64(max_iters);
    e.op(W.i64_lt_u);
    e.op(W.select);

    if (!no_budget) {
        e.tee(l_k);
        // Common case (99.9%): `l_k * ninsn <= l_jl` -> 0 divisions, 0 budget selects!
        emitMulConst(e, ninsn);
        e.get(l_jl);
        e.op(W.i64_gt_u);
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        // Cold budget-exhaustion path: `l_jl < l_k * ninsn <= 0x7fff_ffff` (for non-pow2 ninsn).
        e.get(l_jl);
        emitDivConstU31(e, ninsn);
        e.tee(l_k);
        e.k64(min_iters);
        e.op(W.i64_lt_u);
        e.op(W.br_if);
        e.uleb(1); // -> $skip (past if)
        e.close();
        if (step > 1) {
            e.get(l_k);
            emitMulConst(e, step);
            e.set(l_bytes);
        }
    } else {
        if (step > 1) {
            e.tee(l_k);
            emitMulConst(e, step);
            e.set(l_bytes);
        } else {
            e.set(l_k);
        }
    }
}

/// Compute effective address into `out_loc` (`start` if forward, `hi_end` if backward)
/// and verify the entire `[start, end)` lies inside `[0, 4 GiB]` without wraparound
/// in ONE single unsigned compare (exact because `1 <= bytes <= max_chunk_bytes < 4 GiB`).
fn emitRangeCheck(
    e: anytype,
    addr_mode: AddrMode,
    base_reg: u8,
    idx_reg: u8,
    idx_scale: u3,
    off: i64,
    stride: i64,
    out_loc: u32,
    bytes_loc: u32,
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
        // Forward: `start < 4 GiB && start + bytes <= 4 GiB` <=> `start <= 4 GiB - bytes`.
        e.k64(aperture_limit);
        e.get(bytes_loc);
        e.op(W.i64_sub);
        e.op(W.i64_gt_u);
        e.op(W.br_if);
        e.uleb(0);
    } else {
        // Backward: `bytes <= hi_end <= 4 GiB` <=> `(hi_end -% bytes) <= 4 GiB - bytes`.
        e.get(bytes_loc);
        e.op(W.i64_sub);
        e.k64(aperture_limit);
        e.get(bytes_loc);
        e.op(W.i64_sub);
        e.op(W.i64_gt_u);
        e.op(W.br_if);
        e.uleb(0);
    }
}

/// Scan `hw_perm[]` over all 4 KiB pages covering `[base, base + bytes)` (forward)
/// or `[hi_end - bytes, hi_end)` (backward) for `perm_bit` (`0x01` R or `0x02` W+D+!code).
/// Fast-paths single-page buffers (1 byte load, 0 loops, 0 realignment!), and uses
/// an 8-page-per-iteration `i64.load` loop + 1-page byte tail for multi-page ranges.
/// On encountering an unpermitted page, clamps `l_k` (and `bytes_loc` if `step > 1`)
/// inside the cold failure branch to `floor((safe_prefix - step) / step)` so at least
/// ONE full non-faulting iteration always executes in the normal loop before any fault
/// (keeping `NZCV` and `Rt`/`Qt` 100% exact at faults and ZERO hot-path realignment!).
fn emitPermScan(e: anytype, addr_loc: u32, bytes_loc: u32, is_write: bool, backward: bool, step: u64) void {
    const perm_bit: i32 = if (is_write) 2 else 1;
    const mask8: u64 = if (is_write) 0x0202_0202_0202_0202 else 0x0101_0101_0101_0101;
    const min_iters = if (step >= 16) min_bulk_iters_wide else min_bulk_iters_narrow;
    const min_safe_prefix = (min_iters + 1) * step;

    if (!backward) {
        // 1. Check first page immediately (single-page fast path + early fail exit!).
        // l_scan0 = first_vpn = addr >> 12 (addr < 4 GiB verified by emitRangeCheck).
        e.get(addr_loc);
        e.k64(12);
        e.op(W.i64_shr_u);
        e.tee(l_scan0);
        e.op(W.i32_wrap);
        e.ptrPerm32();
        e.op(W.i32_add);
        e.mem(W.i32_load8_u, 0, 0);
        e.k32(perm_bit);
        e.op(W.i32_and);
        e.op(W.i32_eqz);
        e.op(W.br_if);
        e.uleb(0); // first page failed -> br $skip

        // 2. l_scan1 = last_vpn = (addr + bytes - 1) >> 12
        e.get(addr_loc);
        e.get(bytes_loc);
        e.op(W.i64_add);
        e.k64(1);
        e.op(W.i64_sub);
        e.k64(12);
        e.op(W.i64_shr_u);
        e.tee(l_scan1);

        // 3. Multi-page scan only when `last_vpn != first_vpn` (skips both loops for <= 4 KiB buffers!).
        e.get(l_scan0);
        e.op(W.i64_ne);
        e.open(W.@"if", W.void_t); // depth 0 = if, 1 = $skip

        // First page already passed -> start scanning at `first_vpn + 1`.
        e.get(l_scan0);
        e.k64(1);
        e.op(W.i64_add);
        e.set(l_scan0);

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
        e.uleb(1); // -> $done1 (failed at l_scan0 > first_vpn)
        e.get(l_scan0);
        e.k64(1);
        e.op(W.i64_add);
        e.set(l_scan0);
        e.op(W.br);
        e.uleb(0); // -> $loop1
        e.close(); // end $loop1
        e.close(); // end $done1

        // Cold failure clamping: if `l_scan0 <= l_scan1`, page `l_scan0 > first_vpn` failed ->
        // `safe_prefix = (l_scan0 << 12) - addr_loc` (guaranteed > 0).
        // Require `safe_prefix >= (min_iters + 1) * step`, then set `l_k = (safe_prefix - step) / step`.
        e.get(l_scan0);
        e.get(l_scan1);
        e.op(W.i64_le_u);
        e.hintUnlikely();
        e.open(W.@"if", W.void_t); // depth 0 = inner if, 1 = outer if, 2 = $skip
        e.get(l_scan0);
        e.k64(12);
        e.op(W.i64_shl);
        e.get(addr_loc);
        e.op(W.i64_sub);
        e.tee(l_scan1); // safe_prefix
        e.k64(min_safe_prefix);
        e.op(W.i64_lt_u);
        e.op(W.br_if);
        e.uleb(2); // -> $skip
        e.get(l_scan1);
        e.k64(step);
        e.op(W.i64_sub);
        emitDivConstU31(e, step);
        if (step > 1) {
            e.tee(l_k);
            emitMulConst(e, step);
            e.set(bytes_loc);
        } else {
            e.set(l_k);
        }
        e.close(); // end inner if
        e.close(); // end outer if
    } else {
        // Backward scan from last_vpn down to first_vpn!
        // 1. Check last page immediately (single-page fast path + early fail exit!).
        e.get(addr_loc);
        e.k64(1);
        e.op(W.i64_sub);
        e.k64(12);
        e.op(W.i64_shr_u);
        e.tee(l_scan0);
        e.op(W.i32_wrap);
        e.ptrPerm32();
        e.op(W.i32_add);
        e.mem(W.i32_load8_u, 0, 0);
        e.k32(perm_bit);
        e.op(W.i32_and);
        e.op(W.i32_eqz);
        e.op(W.br_if);
        e.uleb(0); // last page failed -> br $skip

        // 2. l_scan1 = first_vpn = (hi_end - bytes) >> 12
        e.get(addr_loc);
        e.get(bytes_loc);
        e.op(W.i64_sub);
        e.k64(12);
        e.op(W.i64_shr_u);
        e.tee(l_scan1);

        // 3. Multi-page downward scan only when `first_vpn != last_vpn`.
        e.get(l_scan0);
        e.op(W.i64_ne);
        e.open(W.@"if", W.void_t); // depth 0 = if, 1 = $skip

        // Last page already passed -> `rem_pages = last_vpn - first_vpn`, `cur_vpn = last_vpn - 1`.
        e.get(l_scan0);
        e.get(l_scan1);
        e.op(W.i64_sub);
        e.set(l_scan1);
        e.get(l_scan0);
        e.k64(1);
        e.op(W.i64_sub);
        e.set(l_scan0);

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
        e.uleb(1); // -> $done1 (failed at cur_vpn = l_scan0 < last_vpn)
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

        // Cold failure clamping: if `rem_pages != 0`, page `l_scan0 < last_vpn` failed ->
        // `safe_prefix = hi_end - ((l_scan0 + 1) << 12)` (guaranteed > 0).
        e.get(l_scan1);
        e.k64(0);
        e.op(W.i64_ne);
        e.hintUnlikely();
        e.open(W.@"if", W.void_t); // depth 0 = inner if, 1 = outer if, 2 = $skip
        e.get(addr_loc);
        e.get(l_scan0);
        e.k64(1);
        e.op(W.i64_add);
        e.k64(12);
        e.op(W.i64_shl);
        e.op(W.i64_sub);
        e.tee(l_scan1); // safe_prefix
        e.k64(min_safe_prefix);
        e.op(W.i64_lt_u);
        e.op(W.br_if);
        e.uleb(2); // -> $skip
        e.get(l_scan1);
        e.k64(step);
        e.op(W.i64_sub);
        emitDivConstU31(e, step);
        if (step > 1) {
            e.tee(l_k);
            emitMulConst(e, step);
            e.set(bytes_loc);
        } else {
            e.set(l_k);
        }
        e.close(); // end inner if
        e.close(); // end outer if
    }
}

fn emitUpdateCtrlReg(e: anytype, ctrl: LoopCtrl) void {
    emitUpdateCtrlRegFrom(e, ctrl, l_k);
}

fn emitUpdateCtrlRegFrom(e: anytype, ctrl: LoopCtrl, count_loc: u32) void {
    getReg(e, ctrl.reg);
    e.get(count_loc);
    emitMulConst(e, ctrl.step);
    e.op(if (ctrl.kind.isDecrement()) W.i64_sub else W.i64_add);
    if (ctrl.w32) {
        e.k64(0xffff_ffff);
        e.op(W.i64_and);
    }
    setReg(e, ctrl.reg);
}

fn emitUpdateAuxFrom(e: anytype, aux: AuxStep, count_loc: u32) void {
    if (!aux.present) return;
    getReg(e, aux.reg);
    e.get(count_loc);
    emitMulConst(e, @abs(aux.step));
    e.op(if (aux.step < 0) W.i64_sub else W.i64_add);
    if (aux.w32) {
        e.k64(0xffff_ffff);
        e.op(W.i64_and);
    }
    setReg(e, aux.reg);
}

fn isNoBudget(e: anytype) bool {
    if (@hasField(@TypeOf(e.*), "no_budget")) return e.no_budget;
    return false;
}

fn emitBudgetDeduct(e: anytype, ninsn: u64) void {
    if (isNoBudget(e)) return;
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

pub noinline fn emitMemsetWith(comptime Hooks: type, e: anytype, b: anytype, pat: MemsetPattern) void {
    if (!e.hw_mmu) return;
    const step: u64 = @abs(pat.stride);
    const backward = pat.stride < 0;
    const bytes_loc: u32 = if (step == 1) l_k else l_bytes;

    e.open(W.block, W.void_t); // $skip

    // 1. Poll pending IRQ / SMP code epoch.
    emitPoll(Hooks, e);
    e.op(W.br_if);
    e.uleb(0);

    // 2. Verify byte uniformity for multi-byte fills (and extract into `l_fill`).
    //    For `.zero` and `.gpr_byte`, skip redundant `l_fill` copies completely!
    switch (pat.val_kind) {
        .zero, .gpr_byte => {},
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

    // 4. Budget & chunk clamp -> `l_k`, `bytes_loc = l_k * step`.
    emitBudgetAndChunkClamp(e, b.ninsn, step);

    // 5. Destination 4 GiB aperture range check -> `l_dst`.
    emitRangeCheck(e, pat.addr_mode, pat.dst_reg, pat.idx_reg, pat.idx_scale, pat.dst_off, pat.stride, l_dst, bytes_loc);

    // 6. 4 KiB `hw_perm[]` write+dirty+!code (`0x02`) scan with cold prefix clamping.
    emitPermScan(e, l_dst, bytes_loc, true, backward, step);

    // 7. Execute native hardware memset via `memory.fill 1` (`0xfc 0x0b 0x01`)!
    if (!backward) {
        e.get(l_dst);
        e.op(W.i32_wrap);
    } else {
        e.get(l_dst);
        e.get(bytes_loc);
        e.op(W.i64_sub);
        e.op(W.i32_wrap);
    }
    switch (pat.val_kind) {
        .zero => e.k32(0),
        .gpr_byte => {
            getReg(e, pat.val_reg);
            e.op(W.i32_wrap);
        },
        .gpr_wide, .vec_reg => {
            e.get(l_fill);
            e.op(W.i32_wrap);
        },
    }
    e.get(bytes_loc);
    e.op(W.i32_wrap);
    emitMemoryFill(e, guest_va_memidx);

    // 8. Deduct `l_k * b.ninsn` from `l_jl` (skipped under CAP_NO_BUDGET) and update induction regs.
    emitBudgetDeduct(e, b.ninsn);
    switch (pat.addr_mode) {
        .ptr_step => {
            getReg(e, pat.dst_reg);
            e.get(bytes_loc);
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
    emitUpdateAuxFrom(e, pat.aux, l_k);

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

pub noinline fn emitMemcpyWith(comptime Hooks: type, e: anytype, b: anytype, pat: MemcpyPattern) void {
    if (!e.hw_mmu) return;
    const step: u64 = @abs(pat.stride);
    const backward = pat.stride < 0;
    const bytes_loc: u32 = if (step == 1) l_k else l_bytes;

    e.open(W.block, W.void_t); // $skip

    // 1. Poll pending IRQ / SMP code epoch.
    emitPoll(Hooks, e);
    e.op(W.br_if);
    e.uleb(0);

    // 2. Exact trip count `extra = N - 1` into `l_k`.
    emitTripCount(e, pat.ctrl);

    // 3. Budget & chunk clamp -> `l_k`, `bytes_loc = l_k * step`.
    emitBudgetAndChunkClamp(e, b.ninsn, step);

    // 4. Destination & source 4 GiB aperture range checks -> `l_dst`, `l_src`.
    emitRangeCheck(e, pat.addr_mode, pat.dst_reg, pat.idx_reg, pat.idx_scale, pat.dst_off, pat.stride, l_dst, bytes_loc);
    emitRangeCheck(e, pat.addr_mode, pat.src_reg, pat.idx_reg, pat.idx_scale, pat.src_off, pat.stride, l_src, bytes_loc);

    // 5. Overlap safety check (`memmove` semantics vs repeating-pattern overlap).
    if (pat.overlap_safe_same_dir) {
        if (!backward) {
            // Forward: safe iff `(dst_start -% src_start) >= bytes`
            // (covers both disjoint ranges and `dst < src` left-shift memmove;
            // rejects `src < dst < src + len` repeating overlap and `dst == src`).
            e.get(l_dst);
            e.get(l_src);
            e.op(W.i64_sub);
            e.get(bytes_loc);
            e.op(W.i64_lt_u);
            e.op(W.br_if);
            e.uleb(0);
        } else {
            // Backward: safe iff `(hi_src -% hi_dst) >= bytes`
            // (covers both disjoint ranges and `dst > src` right-shift memmove;
            // rejects `dst < src < dst + len` repeating overlap and `dst == src`).
            e.get(l_src);
            e.get(l_dst);
            e.op(W.i64_sub);
            e.get(bytes_loc);
            e.op(W.i64_lt_u);
            e.op(W.br_if);
            e.uleb(0);
        }
    } else {
        // Strict disjointness: reject if `dst_lo < src_hi && src_lo < dst_hi`.
        if (!backward) {
            e.get(l_dst);
            e.get(l_src);
            e.get(bytes_loc);
            e.op(W.i64_add);
            e.op(W.i64_lt_u);
            e.get(l_src);
            e.get(l_dst);
            e.get(bytes_loc);
            e.op(W.i64_add);
            e.op(W.i64_lt_u);
            e.op(W.i32_and);
            e.op(W.br_if);
            e.uleb(0);
        } else {
            e.get(l_dst);
            e.get(bytes_loc);
            e.op(W.i64_sub);
            e.get(l_src);
            e.op(W.i64_lt_u);
            e.get(l_src);
            e.get(bytes_loc);
            e.op(W.i64_sub);
            e.get(l_dst);
            e.op(W.i64_lt_u);
            e.op(W.i32_and);
            e.op(W.br_if);
            e.uleb(0);
        }
    }

    // 6. 4 KiB `hw_perm[]` scans: `src` readable (`0x01`), `dst` writable+dirty+!code (`0x02`).
    // Both clamp `l_k` / `bytes_loc` monotonically downward inside their cold failure branch.
    emitPermScan(e, l_src, bytes_loc, false, backward, step);
    emitPermScan(e, l_dst, bytes_loc, true, backward, step);

    // 7. Execute native hardware memcpy/memmove via `memory.copy 1 1` (`0xfc 0x0a 0x01 0x01`)!
    if (!backward) {
        e.get(l_dst);
        e.op(W.i32_wrap);
        e.get(l_src);
        e.op(W.i32_wrap);
    } else {
        e.get(l_dst);
        e.get(bytes_loc);
        e.op(W.i64_sub);
        e.op(W.i32_wrap);
        e.get(l_src);
        e.get(bytes_loc);
        e.op(W.i64_sub);
        e.op(W.i32_wrap);
    }
    e.get(bytes_loc);
    e.op(W.i32_wrap);
    emitMemoryCopy(e, guest_va_memidx, guest_va_memidx);

    // 8. Deduct `l_k * b.ninsn` from `l_jl` (skipped under CAP_NO_BUDGET) and update induction regs.
    emitBudgetDeduct(e, b.ninsn);
    switch (pat.addr_mode) {
        .ptr_step => {
            getReg(e, pat.dst_reg);
            e.get(bytes_loc);
            e.op(if (backward) W.i64_sub else W.i64_add);
            setReg(e, pat.dst_reg);

            getReg(e, pat.src_reg);
            e.get(bytes_loc);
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
    emitUpdateAuxFrom(e, pat.aux, l_k);

    e.close(); // end $skip
}

// ---- Wasm `v128` SIMD String & Buffer Scan Emitters (0 New Locals!) -----------
//
// Uses ONLY the 6 guaranteed `i64` scratch locals:
//   Single-pointer (`strlen`/`memchr`):
//     l_rem (l_t+0), l_adv (l_t+1), l_p1 (l_va), l_safe1 (l_npc)
//   Dual-pointer (`memcmp`/`strcmp`):
//     l_rem (l_t+0), l_adv (l_t+1), l_p1 (l_va), l_p2 (l_e), l_safe1 (l_npc), l_safe2 (l_code)
// All `v128` intermediates live purely on the Wasm operand stack (0 `v128` locals!).
//
// Page-safety invariant (`>= 17` verified readable bytes before every 16-byte `v128.load 1`):
//   - Before entering `$simd_loop`: verifies `ptr < 0xffff_fff0` and `hw_perm[ptr >> 12] & 1 != 0`,
//     initializing `safe_end = ((ptr >> 12) + 1) << 12`.
//   - Inside `$simd_loop`: checks `ptr + 17 <= safe_end` (1 unsigned compare, 0 perm loads in the
//     99.6% fast path!); at a 4 KiB boundary, verifies `safe_end < 4 GiB` and `hw_perm[safe_end >> 12] & 1`
//     before advancing `safe_end += 4096`, otherwise exits `$done` immediately with ZERO speculative load!
//   - Leaving byte `ptr + 16` strictly inside verified readable memory guarantees the first trailing
//     scalar iteration NEVER faults and refreshes `Rt`/`Rt2`/`NZCV` 100% bit-exact before any exit or fault!

const l_s_rem: u32 = l_t;
const l_s_adv: u32 = l_t + 1;
const l_s_p1: u32 = l_va;
const l_s_p2: u32 = l_e;
const l_s_safe1: u32 = l_npc;
const l_s_safe2: u32 = l_code;

fn emitNeedleRangeGuard(e: anytype, n: Needle) void {
    if (n.is_imm or n.is_range or n.uxtb) return;
    // Plain `cmp w_loaded, w_needle` without `uxtb`: if `needle > 255`, byte equality
    // can never hold (skip SIMD so `i8x16.splat` truncation cannot diverge!).
    getReg(e, n.reg);
    e.k64(if (n.w32) 0xffff_ff00 else ~@as(u64, 0xff));
    e.op(W.i64_and);
    e.k64(0);
    e.op(W.i64_ne);
    e.op(W.br_if);
    e.uleb(0); // -> $skip
}

fn emitNeedleSplat(e: anytype, n: Needle) void {
    if (n.is_imm) {
        e.k32(@as(i32, n.imm));
    } else {
        getReg(e, n.reg);
        e.op(W.i32_wrap);
    }
    e.vop(S.i8x16_splat);
}

/// Emit a 16-byte SIMD stop-condition mask on `ptr_loc` (`v128` result on stack:
/// 0xff in lanes where the loop MUST stop, 0x00 in lanes where it continues).
fn emitByteCheckSimd(e: anytype, ptr_loc: u32, needle: Needle, invert: bool) void {
    e.get(ptr_loc);
    e.op(W.i32_wrap);
    emitV128Load1(e);
    if (needle.is_range) {
        if (needle.range_lo != 0) {
            e.k32(@as(i32, needle.range_lo));
            e.vop(S.i8x16_splat);
            e.vop(S.i8x16_sub);
        }
        e.k32(@as(i32, needle.range_span));
        e.vop(S.i8x16_splat);
        e.vop(if (invert) S.i8x16_gt_u else S.i8x16_le_u);
    } else {
        emitNeedleSplat(e, needle);
        e.vop(if (invert) S.i8x16_ne else S.i8x16_eq);
    }
}

/// Compute effective start address into `ptr_loc`, verify `ptr_loc < 0xffff_fff0`
/// and `hw_perm[ptr_loc >> 12] & 1 != 0`, and set `safe_loc = (((ptr_loc >> 12) + 1) << 12) - 17`
/// so the inner SIMD loop guard is a single `ptr_loc > safe_loc` compare (0 `+ 17` per iter!).
/// Branches to depth 0 (`$skip`) on failure.
fn emitEffAddrAndPageInit(
    e: anytype,
    mode: AddrMode,
    base_reg: u8,
    idx_reg: u8,
    off: i64,
    ptr_loc: u32,
    safe_loc: u32,
) void {
    getReg(e, base_reg);
    if (mode == .indexed) {
        getReg(e, idx_reg);
        e.op(W.i64_add);
    }
    if (off != 0) {
        e.k64(@bitCast(off));
        e.op(W.i64_add);
    }
    e.tee(ptr_loc);
    e.k64(0xffff_fff0);
    e.op(W.i64_ge_u);
    e.op(W.br_if);
    e.uleb(0);

    e.get(ptr_loc);
    e.k64(12);
    e.op(W.i64_shr_u);
    e.tee(safe_loc);
    e.op(W.i32_wrap);
    e.ptrPerm32();
    e.op(W.i32_add);
    e.mem(W.i32_load8_u, 0, 0);
    e.k32(1);
    e.op(W.i32_and);
    e.op(W.i32_eqz);
    e.op(W.br_if);
    e.uleb(0);

    e.get(safe_loc);
    e.k64(1);
    e.op(W.i64_add);
    e.k64(12);
    e.op(W.i64_shl);
    e.k64(17);
    e.op(W.i64_sub);
    e.set(safe_loc);
}

/// Inside `$simd_loop` (depth 0 = `$simd_loop`, depth 1 = `$done`):
/// ensure `[ptr_loc .. ptr_loc + 17)` lies within verified readable pages (`ptr_loc <= safe_loc`,
/// where `safe_loc = page_end - 17`).
/// On crossing a 4 KiB page boundary, verifies `next_page < 4 GiB` (`safe_loc < 0xffff_ffef`)
/// and `hw_perm[(safe_loc >> 12) + 1] & 1 != 0` before extending `safe_loc += 4096`;
/// branches to `$done` (depth 2 inside `if`) if unmapped!
fn emitScanPageGuard(e: anytype, ptr_loc: u32, safe_loc: u32) void {
    e.get(ptr_loc);
    e.get(safe_loc);
    e.op(W.i64_gt_u);
    e.hintUnlikely();
    e.open(W.@"if", W.void_t); // depth 0 = if, 1 = $simd_loop, 2 = $done

    e.get(safe_loc);
    e.k64(0xffff_ffef);
    e.op(W.i64_ge_u);
    e.op(W.br_if);
    e.uleb(2);

    // `safe_loc < 0xffff_ffef < 2^32`, so `(safe_loc >> 12) + 1` is the exact next VPN.
    e.ptrPerm32();
    e.get(safe_loc);
    e.op(W.i32_wrap);
    e.k32(12);
    e.op(W.i32_shr_u);
    e.op(W.i32_add);
    e.mem(W.i32_load8_u, 0, 1);
    e.k32(1);
    e.op(W.i32_and);
    e.op(W.i32_eqz);
    e.op(W.br_if);
    e.uleb(2);

    e.get(safe_loc);
    e.k64(4096);
    e.op(W.i64_add);
    e.set(safe_loc);
    e.close();
}

/// Minimum byte count before taking the SIMD byte-scan path (`i32.ctz` handles
/// short 4..15-byte buffers in ONE `v128.load 1` with zero scalar remainder!).
pub const min_scan_bytes: u64 = 4;

/// Emit `l_s_rem` setup (guaranteed `>= min_scan_bytes`, exact unrounded count!)
/// for bounded or unbounded byte-scan loops (inside `$skip`, depth 0 = `$skip`).
/// Fuses `l_jl` budget into `l_s_rem` up-front (using ZERO `i64.div_u`!) so the 16-byte
/// SIMD loop never checks or updates `l_jl` on every iteration!
fn emitScanBudgetInit(e: anytype, ninsn: u64, ctrl_opt: ?LoopCtrl, pre_bound_post_update: bool) void {
    const no_budget = isNoBudget(e);
    const min_insns: u64 = min_scan_bytes * ninsn;
    const max_rem: u64 = if (no_budget or ninsn <= 1 or std.math.isPowerOfTwo(ninsn))
        max_chunk_bytes
    else
        @min(max_chunk_bytes, 0x7fff_ffff / ninsn);

    if (ctrl_opt) |ctrl| {
        emitTripCount(e, ctrl); // sets `l_s_rem` (`l_k`) = extra AND leaves it on stack
        if (pre_bound_post_update) {
            e.k64(min_scan_bytes + 1);
            e.op(W.i64_lt_u);
            e.op(W.br_if);
            e.uleb(0);
            e.get(l_s_rem);
            e.k64(1);
            e.op(W.i64_sub);
            e.tee(l_s_rem);
        } else {
            e.k64(min_scan_bytes);
            e.op(W.i64_lt_u);
            e.op(W.br_if);
            e.uleb(0);
            e.get(l_s_rem);
        }
        // Clamp `l_s_rem = min(l_s_rem, max_rem)` (top of stack already holds `l_s_rem`).
        e.k64(max_rem);
        e.get(l_s_rem);
        e.k64(max_rem);
        e.op(W.i64_lt_u);
        e.op(W.select);
        if (!no_budget) {
            e.tee(l_s_rem);
            emitMulConst(e, ninsn);
            e.get(l_jl);
            e.op(W.i64_gt_u);
            e.hintUnlikely();
            e.open(W.@"if", W.void_t);
            e.get(l_jl);
            emitDivConstU31(e, ninsn);
            e.tee(l_s_rem);
            e.k64(min_scan_bytes);
            e.op(W.i64_lt_u);
            e.op(W.br_if);
            e.uleb(1); // -> $skip (past if)
            e.close();
        } else {
            e.set(l_s_rem);
        }
    } else if (no_budget) {
        e.k64(max_chunk_bytes);
        e.set(l_s_rem);
    } else {
        e.get(l_jl);
        e.k64(min_insns);
        e.op(W.i64_lt_u);
        e.op(W.br_if);
        e.uleb(0);
        // `l_s_rem = min(l_jl, max_rem * ninsn) / ninsn` (guaranteed >= min_scan_bytes, 0 i64.div_u!).
        const max_budget: u64 = max_rem * ninsn;
        e.get(l_jl);
        e.k64(max_budget);
        e.get(l_jl);
        e.k64(max_budget);
        e.op(W.i64_lt_u);
        e.op(W.select);
        emitDivConstU31(e, ninsn);
        e.set(l_s_rem);
    }
}

noinline fn emitStrScanWith(
    comptime Hooks: type,
    e: anytype,
    b: anytype,
    addr_mode: AddrMode,
    ptr_reg: u8,
    idx_reg: u8,
    off: i64,
    needle: Needle,
    invert: bool,
    has_needle2: bool,
    needle2: Needle,
    invert2: bool,
    has_needle3: bool,
    needle3: Needle,
    invert3: bool,
    entry_guard: EntryByteGuard,
    ctrl_opt: ?LoopCtrl,
    pre_bound_post_update: bool,
    aux: AuxStep,
) void {
    if (!e.hw_mmu or !e.simd) return;
    const no_budget = isNoBudget(e);

    e.open(W.block, W.void_t); // $skip

    // 1. Poll pending IRQ / SMP code epoch.
    emitPoll(Hooks, e);
    e.op(W.br_if);
    e.uleb(0);

    // 1b. Optional op-0 entry byte check (`printf_core`: skip if entry byte already stops!).
    if (entry_guard.present) {
        getReg(e, entry_guard.reg);
        if (entry_guard.w32) {
            e.k64(0xffff_ffff);
            e.op(W.i64_and);
        }
        e.k64(entry_guard.imm);
        e.op(if (entry_guard.invert) W.i64_ne else W.i64_eq);
        e.op(W.br_if);
        e.uleb(0);
    }

    // 2. Guard register needle(s) when comparison lacks `uxtb`.
    emitNeedleRangeGuard(e, needle);
    if (has_needle2) emitNeedleRangeGuard(e, needle2);
    if (has_needle3) emitNeedleRangeGuard(e, needle3);

    // 3. Budget & (optional) bound trip-count init -> `l_s_rem` (exact count >= min_scan_bytes).
    emitScanBudgetInit(e, b.ninsn, ctrl_opt, pre_bound_post_update);

    // 4. Effective start address -> `l_s_p1` and initial 4 KiB page check -> `l_s_safe1`.
    emitEffAddrAndPageInit(e, addr_mode, ptr_reg, idx_reg, off, l_s_p1, l_s_safe1);

    // 5. Save `start_p1` in unused `l_s_p2`, set loop-invariant `l_s_rem = start_p1 + rem`,
    //    and run 16-byte `v128` SIMD scan loop with `i32.ctz` partial-chunk tail advance!
    e.get(l_s_p1);
    e.tee(l_s_p2);
    e.get(l_s_rem);
    e.op(W.i64_add);
    e.set(l_s_rem);

    e.open(W.block, W.void_t); // $done
    e.open(W.loop, W.void_t); // $simd_loop

    // Verify 17 safe bytes `[l_s_p1 .. l_s_p1 + 17)` (1 compare, 0 perm loads in common case!).
    emitScanPageGuard(e, l_s_p1, l_s_safe1);

    // 16-byte SIMD probe on memory 1 (`env.guest_va`), strictly on operand stack (0 v128 locals!).
    emitByteCheckSimd(e, l_s_p1, needle, invert);
    if (has_needle2) {
        emitByteCheckSimd(e, l_s_p1, needle2, invert2);
        e.vop(S.v128_or);
    }
    if (has_needle3) {
        emitByteCheckSimd(e, l_s_p1, needle3, invert3);
        e.vop(S.v128_or);
    }
    e.vop(S.i8x16_bitmask);
    e.op(W.i64_ext_u);
    e.tee(l_s_adv);
    e.k64(0);
    e.op(W.i64_ne);
    e.hintUnlikely();
    e.open(W.@"if", W.void_t); // depth 0 = if, 1 = $simd_loop, 2 = $done
    // Exact partial-chunk advance: `step = min(i32.ctz(bitmask), l_s_rem - l_s_p1)` (`0..15`)!
    e.get(l_s_adv);
    e.op(W.i32_wrap);
    e.op(W.i32_ctz);
    e.op(W.i64_ext_u);
    e.tee(l_s_adv); // ctz (0..15)
    e.get(l_s_rem);
    e.get(l_s_p1);
    e.op(W.i64_sub);
    e.tee(l_s_safe1); // rem_left (dead on exit!)
    e.get(l_s_adv);
    e.get(l_s_safe1);
    e.op(W.i64_lt_u);
    e.op(W.select); // min(ctz, rem_left)
    e.get(l_s_p1);
    e.op(W.i64_add);
    e.set(l_s_p1);
    e.op(W.br);
    e.uleb(2); // -> $done
    e.close();

    // No match in all 16 bytes -> advance `l_s_p1` by 16 if `< l_s_rem`, else clamp to `l_s_rem`!
    e.get(l_s_p1);
    e.k64(16);
    e.op(W.i64_add);
    e.tee(l_s_p1);
    e.get(l_s_rem);
    e.op(W.i64_lt_u);
    e.op(W.br_if);
    e.uleb(0); // -> $simd_loop
    // Final partial chunk (1..16 bytes) had 0 matches -> clamp `l_s_p1 = l_s_rem`!
    e.get(l_s_rem);
    e.set(l_s_p1);
    e.close(); // end $simd_loop
    e.close(); // end $done

    // 6. Compute `l_s_adv = l_s_p1 - start_p1` and commit if non-zero.
    //    For bounded scans (`ctrl_opt != null`), leave 1 extra non-exiting scalar
    //    iteration before a match so any non-flag-setting side exit (e.g. `strnlen`
    //    `cbz w, exit` before `cmp/subs`) preserves exact NZCV from the prior iter!
    e.get(l_s_p1);
    e.get(l_s_p2);
    e.op(W.i64_sub);
    if (ctrl_opt != null) {
        e.tee(l_s_adv);
        e.k64(1);
        e.op(W.i64_gt_u);
        e.open(W.@"if", W.void_t);
        e.get(l_s_adv);
        e.k64(1);
        e.op(W.i64_sub);
        e.set(l_s_adv);
    } else {
        e.tee(l_s_adv);
        e.op(W.i64_eqz);
        e.op(W.i32_eqz);
        e.open(W.@"if", W.void_t);
    }
    if (!no_budget) {
        e.get(l_jl);
        e.get(l_s_adv);
        emitMulConst(e, b.ninsn);
        e.op(W.i64_sub);
        e.set(l_jl);
    }
    switch (addr_mode) {
        .ptr_step => {
            getReg(e, ptr_reg);
            e.get(l_s_adv);
            e.op(W.i64_add);
            setReg(e, ptr_reg);
            if (ctrl_opt) |ctrl| {
                if (ctrl.reg != ptr_reg) emitUpdateCtrlRegFrom(e, ctrl, l_s_adv);
            }
        },
        .indexed => {
            getReg(e, idx_reg);
            e.get(l_s_adv);
            e.op(W.i64_add);
            setReg(e, idx_reg);
            if (ctrl_opt) |ctrl| {
                if (ctrl.reg != idx_reg) emitUpdateCtrlRegFrom(e, ctrl, l_s_adv);
            }
        },
    }
    emitUpdateAuxFrom(e, aux, l_s_adv);
    e.close();

    e.close(); // end $skip
}

noinline fn emitStrCmpWith(
    comptime Hooks: type,
    e: anytype,
    b: anytype,
    addr_mode: AddrMode,
    p1_reg: u8,
    p2_reg: u8,
    idx_reg: u8,
    off1: i64,
    off2: i64,
    check_nul: bool,
    has_entry_nul: bool,
    entry_nul_reg: u8,
    entry_nul_w32: bool,
    ctrl_opt: ?LoopCtrl,
    pre_bound_post_update: bool,
    aux: AuxStep,
) void {
    if (!e.hw_mmu or !e.simd) return;
    const no_budget = isNoBudget(e);

    e.open(W.block, W.void_t); // $skip

    // 1. Poll pending IRQ / SMP code epoch.
    emitPoll(Hooks, e);
    e.op(W.br_if);
    e.uleb(0);

    // 2. For SQLite-style entry `cbz wN, exit` loops, skip if entry byte is already NUL!
    if (has_entry_nul) {
        getReg(e, entry_nul_reg);
        if (entry_nul_w32) {
            e.k64(0xffff_ffff);
            e.op(W.i64_and);
        }
        e.op(W.i64_eqz);
        e.op(W.br_if);
        e.uleb(0);
    }

    // 3. Budget & (optional) bound trip-count init -> `l_s_rem` (exact count >= min_scan_bytes).
    emitScanBudgetInit(e, b.ninsn, ctrl_opt, pre_bound_post_update);

    // 4. Effective start addresses -> `l_s_p1`, `l_s_p2` and initial 4 KiB page checks.
    emitEffAddrAndPageInit(e, addr_mode, p1_reg, idx_reg, off1, l_s_p1, l_s_safe1);
    emitEffAddrAndPageInit(e, addr_mode, p2_reg, idx_reg, off2, l_s_p2, l_s_safe2);

    // 5. `l_s_adv = 0`, then 16-byte `v128` SIMD dual-buffer compare loop with `i32.ctz` tail!
    //    `l_s_rem` is loop-invariant and `l_jl` is deducted ONCE after the loop.
    e.k64(0);
    e.set(l_s_adv);

    e.open(W.block, W.void_t); // $done
    e.open(W.loop, W.void_t); // $simd_loop

    // Independently verify 17 safe readable bytes for BOTH `p1` and `p2`!
    emitScanPageGuard(e, l_s_p1, l_s_safe1);
    emitScanPageGuard(e, l_s_p2, l_s_safe2);

    // 16-byte SIMD compare on memory 1 (`env.guest_va`), strictly on operand stack!
    if (check_nul) {
        // `strcmp`/`strncmp`: stop on `(v1 == 0) | (v1 != v2)`!
        e.get(l_s_p1);
        e.op(W.i32_wrap);
        emitV128Load1(e);
        e.k32(0);
        e.vop(S.i8x16_splat);
        e.vop(S.i8x16_eq);

        e.get(l_s_p1);
        e.op(W.i32_wrap);
        emitV128Load1(e);
        e.get(l_s_p2);
        e.op(W.i32_wrap);
        emitV128Load1(e);
        e.vop(S.i8x16_ne);

        e.vop(S.v128_or);
    } else {
        // `memcmp`: stop on `v1 != v2`!
        e.get(l_s_p1);
        e.op(W.i32_wrap);
        emitV128Load1(e);
        e.get(l_s_p2);
        e.op(W.i32_wrap);
        emitV128Load1(e);
        e.vop(S.i8x16_ne);
    }
    // Pack `bitmask` into upper 32 bits of `l_s_adv` (`l_s_adv <= max_chunk_bytes < 2^32`, 0 new locals!):
    // on the hot path (`bitmask == 0`), `l_s_adv` is unchanged and `i32.ctz` is skipped!
    e.vop(S.i8x16_bitmask);
    e.op(W.i64_ext_u);
    e.k64(32);
    e.op(W.i64_shl);
    e.get(l_s_adv);
    e.op(W.i64_or);
    e.tee(l_s_adv);
    e.k64(@as(u64, 1) << 32);
    e.op(W.i64_ge_u);
    e.hintUnlikely();
    e.open(W.@"if", W.void_t); // depth 0 = if, 1 = $simd_loop, 2 = $done
    // Match/diff found: `l_s_adv = base_adv + min(i32.ctz(bitmask), l_s_rem - base_adv)`!
    e.get(l_s_adv);
    e.k64(0xffff_ffff);
    e.op(W.i64_and);
    e.set(l_s_safe1); // base_adv (dead on exit!)
    e.get(l_s_adv);
    e.k64(32);
    e.op(W.i64_shr_u);
    e.op(W.i32_wrap);
    e.op(W.i32_ctz);
    e.op(W.i64_ext_u);
    e.tee(l_s_safe2); // ctz (0..15, dead on exit!)
    e.get(l_s_rem);
    e.get(l_s_safe1);
    e.op(W.i64_sub);
    e.tee(l_s_p1); // rem_left (dead on exit!)
    e.get(l_s_safe2);
    e.get(l_s_p1);
    e.op(W.i64_lt_u);
    e.op(W.select); // min(ctz, rem_left)
    e.get(l_s_safe1);
    e.op(W.i64_add);
    e.set(l_s_adv);
    e.op(W.br);
    e.uleb(2); // -> $done
    e.close();

    // All 16 bytes equal (and non-NUL for `strcmp`/`strncmp`) -> advance by 16 or clamp to `l_s_rem`!
    e.get(l_s_p1);
    e.k64(16);
    e.op(W.i64_add);
    e.set(l_s_p1);

    e.get(l_s_p2);
    e.k64(16);
    e.op(W.i64_add);
    e.set(l_s_p2);

    e.get(l_s_adv);
    e.k64(16);
    e.op(W.i64_add);
    e.tee(l_s_adv);
    e.get(l_s_rem);
    e.op(W.i64_lt_u);
    e.op(W.br_if);
    e.uleb(0); // -> $simd_loop
    // Final partial chunk (1..16 bytes) had 0 diffs/NULs -> clamp `l_s_adv = l_s_rem`!
    e.get(l_s_rem);
    e.set(l_s_adv);
    e.close(); // end $simd_loop
    e.close(); // end $done

    // 6. Commit `l_s_adv` to guest registers and deduct budget ONCE if non-zero.
    if (has_entry_nul and ctrl_opt != null) {
        e.get(l_s_adv);
        e.k64(1);
        e.op(W.i64_gt_u);
        e.open(W.@"if", W.void_t);
        e.get(l_s_adv);
        e.k64(1);
        e.op(W.i64_sub);
        e.set(l_s_adv);
    } else {
        e.get(l_s_adv);
        e.op(W.i64_eqz);
        e.op(W.i32_eqz);
        e.open(W.@"if", W.void_t);
    }
    if (!no_budget) {
        e.get(l_jl);
        e.get(l_s_adv);
        emitMulConst(e, b.ninsn);
        e.op(W.i64_sub);
        e.set(l_jl);
    }
    switch (addr_mode) {
        .ptr_step => {
            getReg(e, p1_reg);
            e.get(l_s_adv);
            e.op(W.i64_add);
            setReg(e, p1_reg);

            getReg(e, p2_reg);
            e.get(l_s_adv);
            e.op(W.i64_add);
            setReg(e, p2_reg);

            if (ctrl_opt) |ctrl| {
                if (ctrl.reg != p1_reg and ctrl.reg != p2_reg) emitUpdateCtrlRegFrom(e, ctrl, l_s_adv);
            }
        },
        .indexed => {
            getReg(e, idx_reg);
            e.get(l_s_adv);
            e.op(W.i64_add);
            setReg(e, idx_reg);

            if (ctrl_opt) |ctrl| {
                if (ctrl.reg != idx_reg) emitUpdateCtrlRegFrom(e, ctrl, l_s_adv);
            }
        },
    }
    emitUpdateAuxFrom(e, aux, l_s_adv);
    e.close();

    e.close(); // end $skip
}

/// Emit 128-bit Wasm SIMD NUL-scan + `memory.copy 1 1` preheader for `strcpy`/`stpcpy`/bounded `strncpy`.
/// Leaves at least 1 final iteration (the NUL byte or bound/fault byte) to the normal scalar loop!
pub fn emitStrcpy(e: anytype, b: anytype, pat: StrcpyPattern) void {
    emitStrcpyWith(DefaultHooks, e, b, pat);
}

pub noinline fn emitStrcpyWith(comptime Hooks: type, e: anytype, b: anytype, pat: StrcpyPattern) void {
    if (!e.hw_mmu or !e.simd) return;
    const ctrl_opt: ?LoopCtrl = if (pat.has_ctrl) pat.ctrl else null;

    e.open(W.block, W.void_t); // $skip

    // 1. Poll pending IRQ / SMP code epoch.
    emitPoll(Hooks, e);
    e.op(W.br_if);
    e.uleb(0);

    // 2. Budget & optional bound init -> `l_s_rem` (`>= min_scan_bytes`).
    emitScanBudgetInit(e, b.ninsn, ctrl_opt, pat.pre_bound_post_update);

    // 3. Effective `src` start -> `l_s_p1` and initial 4 KiB read-perm check -> `l_s_safe1`.
    emitEffAddrAndPageInit(e, pat.addr_mode, pat.src_reg, pat.idx_reg, pat.src_off, l_s_p1, l_s_safe1);

    // 4. Save `src_start` into `l_s_p2` (= `l_src`), set `l_s_rem = src_start + rem`,
    //    and scan `src` with 16-byte SIMD for the first NUL byte (`0x00`)!
    e.get(l_s_p1);
    e.tee(l_s_p2);
    e.get(l_s_rem);
    e.op(W.i64_add);
    e.set(l_s_rem);

    e.open(W.block, W.void_t); // $done
    e.open(W.loop, W.void_t); // $simd_loop

    emitScanPageGuard(e, l_s_p1, l_s_safe1);

    e.get(l_s_p1);
    e.op(W.i32_wrap);
    emitV128Load1(e);
    e.k32(0);
    e.vop(S.i8x16_splat);
    e.vop(S.i8x16_eq);
    e.vop(S.i8x16_bitmask);
    e.op(W.i64_ext_u);
    e.tee(l_s_adv);
    e.k64(0);
    e.op(W.i64_ne);
    e.hintUnlikely();
    e.open(W.@"if", W.void_t);
    e.get(l_s_adv);
    e.op(W.i32_wrap);
    e.op(W.i32_ctz);
    e.op(W.i64_ext_u);
    e.tee(l_s_adv);
    e.get(l_s_rem);
    e.get(l_s_p1);
    e.op(W.i64_sub);
    e.tee(l_s_safe1);
    e.get(l_s_adv);
    e.get(l_s_safe1);
    e.op(W.i64_lt_u);
    e.op(W.select);
    e.get(l_s_p1);
    e.op(W.i64_add);
    e.set(l_s_p1);
    e.op(W.br);
    e.uleb(2); // -> $done
    e.close();

    e.get(l_s_p1);
    e.k64(16);
    e.op(W.i64_add);
    e.tee(l_s_p1);
    e.get(l_s_rem);
    e.op(W.i64_lt_u);
    e.op(W.br_if);
    e.uleb(0); // -> $simd_loop
    e.get(l_s_rem);
    e.set(l_s_p1);
    e.close(); // end $simd_loop
    e.close(); // end $done

    // 5. `l_k` (= `l_s_rem`) = `l_s_p1 - src_start` (`l_src` = `l_s_p2` STILL holds `src_start`!).
    //    For bounded `strncpy` (`pat.has_ctrl`), subtract 1 so the scalar loop executes
    //    at least 1 non-NUL iteration (updating NZCV from `cmp`/`subs`) before `cbz` exit!
    e.get(l_s_p1);
    e.get(l_src);
    e.op(W.i64_sub);
    e.tee(l_k);
    e.k64(if (pat.has_ctrl) min_bulk_iters_narrow + 1 else min_bulk_iters_narrow);
    e.op(W.i64_lt_u);
    e.op(W.br_if);
    e.uleb(0); // -> $skip
    if (pat.has_ctrl) {
        e.get(l_k);
        e.k64(1);
        e.op(W.i64_sub);
        e.set(l_k);
    }

    // 6. Destination 4 GiB aperture range check -> `l_dst` (= `l_s_p1`, now free!).
    emitRangeCheck(e, pat.addr_mode, pat.dst_reg, pat.idx_reg, 0, pat.dst_off, 1, l_dst, l_k);

    // 7. Forward overlap safety check: `(dst_start -% src_start) >= l_k`
    //    (allows disjoint and `dst < src` left-shift; rejects `src <= dst < src + l_k`).
    e.get(l_dst);
    e.get(l_src);
    e.op(W.i64_sub);
    e.get(l_k);
    e.op(W.i64_lt_u);
    e.op(W.br_if);
    e.uleb(0);

    // 8. Destination 4 KiB write+dirty+!code (`0x02`) scan with cold prefix clamping on `l_k`.
    emitPermScan(e, l_dst, l_k, true, false, 1);

    // 9. Execute native bulk copy `memory.copy 1 1` (`dst`, `src`, `l_k`)!
    e.get(l_dst);
    e.op(W.i32_wrap);
    e.get(l_src);
    e.op(W.i32_wrap);
    e.get(l_k);
    e.op(W.i32_wrap);
    emitMemoryCopy(e, guest_va_memidx, guest_va_memidx);

    // 10. Deduct budget and advance guest pointers/index/ctrl/aux by `l_k`.
    emitBudgetDeduct(e, b.ninsn);
    switch (pat.addr_mode) {
        .ptr_step => {
            getReg(e, pat.dst_reg);
            e.get(l_k);
            e.op(W.i64_add);
            setReg(e, pat.dst_reg);

            getReg(e, pat.src_reg);
            e.get(l_k);
            e.op(W.i64_add);
            setReg(e, pat.src_reg);

            if (ctrl_opt) |ctrl| {
                if (ctrl.reg != pat.dst_reg and ctrl.reg != pat.src_reg) emitUpdateCtrlRegFrom(e, ctrl, l_k);
            }
        },
        .indexed => {
            getReg(e, pat.idx_reg);
            e.get(l_k);
            e.op(W.i64_add);
            setReg(e, pat.idx_reg);

            if (ctrl_opt) |ctrl| {
                if (ctrl.reg != pat.idx_reg) emitUpdateCtrlRegFrom(e, ctrl, l_k);
            }
        },
    }
    emitUpdateAuxFrom(e, pat.aux, l_k);

    e.close(); // end $skip
}

pub fn emitStrlen(e: anytype, b: anytype, pat: StrlenPattern) void {
    emitStrlenWith(DefaultHooks, e, b, pat);
}

pub fn emitStrlenWith(comptime Hooks: type, e: anytype, b: anytype, pat: StrlenPattern) void {
    emitStrScanWith(
        Hooks,
        e,
        b,
        pat.addr_mode,
        pat.ptr_reg,
        pat.idx_reg,
        pat.off,
        pat.needle,
        pat.invert,
        pat.has_needle2,
        pat.needle2,
        pat.invert2,
        pat.has_needle3,
        pat.needle3,
        pat.invert3,
        pat.entry_guard,
        null,
        false,
        pat.aux,
    );
}

pub fn emitMemchr(e: anytype, b: anytype, pat: MemchrPattern) void {
    emitMemchrWith(DefaultHooks, e, b, pat);
}

pub fn emitMemchrWith(comptime Hooks: type, e: anytype, b: anytype, pat: MemchrPattern) void {
    emitStrScanWith(
        Hooks,
        e,
        b,
        pat.addr_mode,
        pat.ptr_reg,
        pat.idx_reg,
        pat.off,
        pat.needle,
        pat.invert,
        pat.has_needle2,
        pat.needle2,
        pat.invert2,
        pat.has_needle3,
        pat.needle3,
        pat.invert3,
        pat.entry_guard,
        pat.ctrl,
        pat.pre_bound_post_update,
        pat.aux,
    );
}

pub fn emitMemcmp(e: anytype, b: anytype, pat: MemcmpPattern) void {
    emitMemcmpWith(DefaultHooks, e, b, pat);
}

pub fn emitMemcmpWith(comptime Hooks: type, e: anytype, b: anytype, pat: MemcmpPattern) void {
    emitStrCmpWith(
        Hooks,
        e,
        b,
        pat.addr_mode,
        pat.p1_reg,
        pat.p2_reg,
        pat.idx_reg,
        pat.off1,
        pat.off2,
        false,
        false,
        0,
        true,
        pat.ctrl,
        pat.pre_bound_post_update,
        pat.aux,
    );
}

pub fn emitStrcmp(e: anytype, b: anytype, pat: StrcmpPattern) void {
    emitStrcmpWith(DefaultHooks, e, b, pat);
}

pub fn emitStrcmpWith(comptime Hooks: type, e: anytype, b: anytype, pat: StrcmpPattern) void {
    emitStrCmpWith(
        Hooks,
        e,
        b,
        pat.addr_mode,
        pat.p1_reg,
        pat.p2_reg,
        pat.idx_reg,
        pat.off1,
        pat.off2,
        true,
        pat.has_entry_nul,
        pat.entry_nul_reg,
        pat.entry_nul_w32,
        if (pat.has_ctrl) pat.ctrl else null,
        pat.pre_bound_post_update,
        pat.aux,
    );
}

/// Top-level integration hook for `emit.zig:loopPreheader`:
/// returns `true` if a `memset`/`memcpy`/`memmove` or `strlen`/`memchr`/`memcmp`/`strcmp`/`strncmp`/`strcpy`
/// intrinsic preheader was emitted (caller skips `mem.loopPreheader`).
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
        .strlen => |sl| {
            if (!e.simd) return false;
            emitStrlenWith(Hooks, e, b, sl);
        },
        .memchr => |mh| {
            if (!e.simd) return false;
            emitMemchrWith(Hooks, e, b, mh);
        },
        .memcmp => |mp| {
            if (!e.simd) return false;
            emitMemcmpWith(Hooks, e, b, mp);
        },
        .strcmp => |sc| {
            if (!e.simd) return false;
            emitStrcmpWith(Hooks, e, b, sc);
        },
        .strcpy => |cp| {
            if (!e.simd) return false;
            emitStrcpyWith(Hooks, e, b, cp);
        },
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
    no_budget: bool = false,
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
fn opSubsR(rd: u8, rn: u8, rm: u8, w32: bool) Op {
    return .{ .h = .adds_rr, .a = rd, .b = rn, .c = rm, .g = 1 | 2 | (if (w32) @as(u8, 8) else 0), .imm = std.math.maxInt(u64) };
}
fn opCmpRUxtb(rn: u8, rm: u8) Op {
    return .{ .h = .addsubs_r, .a = zr, .b = rn, .c = rm, .d = 56, .e = 56, .g = 1 | 8, .imm = 0xff };
}
fn opBcond(cond: u4, target: u64) Op {
    const m = condMask(cond);
    return .{ .h = .bcond, .d = @truncate(m), .e = @truncate(m >> 8), .imm = target };
}
fn opBcondX(cond: u4, target: u64) Op {
    const m = condMask(cond);
    return .{ .h = .bcond_x, .d = @truncate(m), .e = @truncate(m >> 8), .imm = target };
}
fn opCbnz(rt: u8, w32: bool, target: u64) Op {
    return .{ .h = .cbz, .a = rt, .d = 1, .e = if (w32) 32 else 0, .imm = target };
}
fn opCbz(rt: u8, w32: bool, target: u64) Op {
    return .{ .h = .cbz, .a = rt, .d = 0, .e = if (w32) 32 else 0, .imm = target };
}
fn opCbzX(rt: u8, w32: bool, target: u64) Op {
    return .{ .h = .cbz_x, .a = rt, .d = 0, .e = if (w32) 32 else 0, .imm = target };
}
fn opCbnzX(rt: u8, w32: bool, target: u64) Op {
    return .{ .h = .cbz_x, .a = rt, .d = 1, .e = if (w32) 32 else 0, .imm = target };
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
        simd_loads: u32 = 0,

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
                        if (sub == S.v128_load) {
                            const fl = readUleb(code, &pc);
                            if ((fl & 0x40) != 0) _ = readUleb(code, &pc); // memidx
                            _ = readUleb(code, &pc); // offset
                        } else if (sub == S.i8x16_extract_lane_u or sub == S.i64x2_extract_lane) {
                            pc += 1;
                        }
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
                    W.i32_ctz => {
                        const a = stack[top - 1].i32;
                        stack[top - 1] = .{ .i32 = @ctz(a) };
                    },
                    W.i32_and => {
                        top -= 1;
                        const a = stack[top - 1].i32;
                        const b = stack[top].i32;
                        stack[top - 1] = .{ .i32 = a & b };
                    },
                    W.i32_shr_u => {
                        top -= 1;
                        const a = stack[top - 1].i32;
                        const b = stack[top].i32;
                        stack[top - 1] = .{ .i32 = a >> @truncate(b) };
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
                    W.i64_or => {
                        top -= 1;
                        const a = stack[top - 1].i64;
                        const b = stack[top].i64;
                        stack[top - 1] = .{ .i64 = a | b };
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
                            S.v128_load => {
                                const fl = readUleb(code, &pc);
                                const memidx = if ((fl & 0x40) != 0) readUleb(code, &pc) else 0;
                                const off: usize = @intCast(readUleb(code, &pc));
                                try tt.expectEqual(@as(u64, 1), memidx);
                                const addr: usize = @as(usize, stack[top - 1].i32) + off;
                                // STRICT guard-page check: EVERY byte in [addr, addr + 16) MUST be
                                // in bounds AND on a verified readable page (`perm & 1 != 0`)!
                                try tt.expect(addr + 16 <= self.mem1.len);
                                var vpn = addr >> 12;
                                const last_vpn = (addr + 15) >> 12;
                                while (vpn <= last_vpn) : (vpn += 1) {
                                    try tt.expect((self.mem0[self.perm_base + vpn] & 1) != 0);
                                }
                                var out: [16]u8 = undefined;
                                @memcpy(&out, self.mem1[addr..][0..16]);
                                stack[top - 1] = .{ .v128 = out };
                                self.simd_loads += 1;
                            },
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
                            S.i8x16_eq => {
                                top -= 1;
                                var out: [16]u8 = undefined;
                                for (0..16) |i| out[i] = if (stack[top - 1].v128[i] == stack[top].v128[i]) 0xff else 0x00;
                                stack[top - 1] = .{ .v128 = out };
                            },
                            S.i8x16_ne => {
                                top -= 1;
                                var out: [16]u8 = undefined;
                                for (0..16) |i| out[i] = if (stack[top - 1].v128[i] != stack[top].v128[i]) 0xff else 0x00;
                                stack[top - 1] = .{ .v128 = out };
                            },
                            S.i8x16_gt_u => {
                                top -= 1;
                                var out: [16]u8 = undefined;
                                for (0..16) |i| out[i] = if (stack[top - 1].v128[i] > stack[top].v128[i]) 0xff else 0x00;
                                stack[top - 1] = .{ .v128 = out };
                            },
                            S.i8x16_le_u => {
                                top -= 1;
                                var out: [16]u8 = undefined;
                                for (0..16) |i| out[i] = if (stack[top - 1].v128[i] <= stack[top].v128[i]) 0xff else 0x00;
                                stack[top - 1] = .{ .v128 = out };
                            },
                            S.i8x16_sub => {
                                top -= 1;
                                var out: [16]u8 = undefined;
                                for (0..16) |i| out[i] = stack[top - 1].v128[i] -% stack[top].v128[i];
                                stack[top - 1] = .{ .v128 = out };
                            },
                            S.v128_or => {
                                top -= 1;
                                var out: [16]u8 = undefined;
                                for (0..16) |i| out[i] = stack[top - 1].v128[i] | stack[top].v128[i];
                                stack[top - 1] = .{ .v128 = out };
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
                            S.i8x16_bitmask => {
                                var mask: u32 = 0;
                                for (0..16) |i| {
                                    if ((stack[top - 1].v128[i] & 0x80) != 0) mask |= @as(u32, 1) << @intCast(i);
                                }
                                stack[top - 1] = .{ .i32 = mask };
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
        stop_reason: enum { done, side_exit, budget, irq, fault } = .done,
        fault_addr: u64 = 0,
        exit_target: u64 = 0,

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
                        .mov => {
                            self.x[o.a] = self.x[o.b] & o.imm;
                        },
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
                        .addsubs_r => {
                            const sh: u6 = if ((o.g & 8) != 0) 32 else 0;
                            const is_sub = (o.g & 1) != 0;
                            const s1: u6 = @intCast(o.d);
                            const s2: u6 = @intCast(o.e);
                            const signed_shifted: u64 = @bitCast(@as(i64, @bitCast(self.x[o.c] << s1)) >> s2);
                            const op2 = (signed_shifted & o.imm) << sh;
                            const af = addFlags(self.x[o.b] << sh, if (is_sub) ~op2 else op2, @intFromBool(is_sub));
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
                        .bcond_x => {
                            const m: u16 = @as(u16, o.d) | (@as(u16, o.e) << 8);
                            const taken = ((m >> @intCast(self.nzcv >> 28)) & 1) != 0;
                            if (taken) {
                                self.stop_reason = .side_exit;
                                self.exit_target = o.imm;
                                return;
                            }
                        },
                        .cbz_x => {
                            const v = if (o.e == 32) (self.x[o.a] & 0xffff_ffff) else self.x[o.a];
                            const taken = if (o.d != 0) (v != 0) else (v == 0);
                            if (taken) {
                                self.stop_reason = .side_exit;
                                self.exit_target = o.imm;
                                return;
                            }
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
        simd_loads: u32,
    };

    /// Compare `emit + WasmVm preheader + fallback loop` against pure `RefState` loop
    /// using an explicit initial guest memory buffer `mem_init`.
    fn checkEquivalenceBuf(
        block_ops: []const Op,
        init_x: [32]u64,
        init_v: [32][16]u8,
        init_nzcv: u32,
        init_jl: u64,
        irq: u32,
        mem_init: []const u8,
        perm_init: []const u8,
    ) !RunResult {
        const mem_pages = perm_init.len;
        const mem_ref = try tt.allocator.alloc(u8, mem_init.len);
        defer tt.allocator.free(mem_ref);
        const mem_jit = try tt.allocator.alloc(u8, mem_init.len);
        defer tt.allocator.free(mem_jit);
        const mem0 = try tt.allocator.alloc(u8, 0x100 + mem_pages + 16);
        defer tt.allocator.free(mem0);
        @memset(mem0, 0);

        @memcpy(mem_ref, mem_init);
        @memcpy(mem_jit, mem_init);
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
        try tt.expectEqual(ref.exit_target, jit_state.exit_target);
        try tt.expectEqual(ref.fault_addr, jit_state.fault_addr);
        try tt.expectEqual(ref.jl, jit_state.jl);
        try tt.expectEqual(ref.nzcv, jit_state.nzcv);
        for (0..32) |r| try tt.expectEqual(ref.x[r], jit_state.x[r]);
        for (0..32) |vr| try tt.expectEqualSlices(u8, &ref.v[vr], &jit_state.v[vr]);
        try tt.expectEqualSlices(u8, mem_ref, mem_jit);

        return .{
            .bulk_fills = vm.bulk_fills,
            .bulk_copies = vm.bulk_copies,
            .bulk_bytes = vm.bulk_bytes,
            .simd_loads = vm.simd_loads,
        };
    }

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
        const mem_init = try tt.allocator.alloc(u8, mem_size);
        defer tt.allocator.free(mem_init);
        var prng = std.Random.DefaultPrng.init(seed);
        prng.random().bytes(mem_init);
        return checkEquivalenceBuf(block_ops, init_x, init_v, init_nzcv, init_jl, irq, mem_init, perm_init);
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

// ---- Tests for Wave 11 Track 2: Wasm v128 SIMD strlen/memchr/memcmp/strcmp ----

test "intrinsic: exact Wasm multi-memory v128.load 1 encoding & gating" {
    var e: MockEmit = .{};
    emitV128Load1(&e);
    try tt.expect(e.ok);
    try tt.expectEqualSlices(u8, &.{ 0xfd, 0x00, 0x40, 0x01, 0x00 }, e.bytes());

    // Without e.simd, string intrinsics MUST return false so mem.loopPreheader can run.
    const ops_strlen = [_]Op{
        opLdrR(.ldr8_r, 9, 0, 8, 0),
        opAddI(8, 8, 1, false),
        opCbnz(9, true, 0x10000),
    };
    var e_nosimd: MockEmit = .{ .hw_mmu = true, .simd = false };
    const blk: MockBlock = .{ .ninsn = 3 };
    try tt.expect(!tryEmitLoopPreheader(&e_nosimd, &blk, &ops_strlen));
    try tt.expectEqual(@as(usize, 0), e_nosimd.bytes().len);
}

test "intrinsic: match real ELF strlen, memchr, memcmp, strcmp patterns + negatives" {
    // 1. Real `<strlen>` (51x across corpus ELFs): ldrb w9,[x0,x8]; add x8,x8,#1; cbnz w9
    {
        const p = matchStrlen(&[_]Op{
            opLdrR(.ldr8_r, 9, 0, 8, 0),
            opAddI(8, 8, 1, false),
            opCbnz(9, true, 0x10000),
        }) orelse return error.TestUnexpectedResult;
        try tt.expectEqual(AddrMode.indexed, p.addr_mode);
        try tt.expectEqual(@as(u8, 0), p.ptr_reg);
        try tt.expectEqual(@as(u8, 8), p.idx_reg);
        try tt.expectEqual(@as(i64, 0), p.off);
        try tt.expect(p.needle.is_imm and p.needle.imm == 0 and !p.invert);
    }

    // 2. Real `e2e_sqlite` / `strsep` strlen + companion counter (18x): ldrb w10,[x9],#1; sub x8,x8,#1; cbnz w10
    {
        const p = matchStrlen(&[_]Op{
            opLdrW(.ldr8_w, 10, 9, 1, false),
            opAddI(8, 8, -1, false),
            opCbnz(10, true, 0x10000),
        }) orelse return error.TestUnexpectedResult;
        try tt.expectEqual(AddrMode.ptr_step, p.addr_mode);
        try tt.expectEqual(@as(u8, 9), p.ptr_reg);
        try tt.expect(p.aux.present and p.aux.reg == 8 and p.aux.step == -1);
    }

    // 3. Real `__init_libc` 2-needle strchr (39x): add x9,#1; ldurb w10,[x9,#-1]; cmp w10,#0x2f; b.eq; cbnz w10
    {
        const p = matchStrlen(&[_]Op{
            opAddI(9, 9, 1, false),
            opLdrI(.ldr8_i, 10, 9, -1),
            opCmpI(10, 0x2f, true),
            opBcondX(0, 0x20000),
            opCbnz(10, true, 0x10000),
        }) orelse return error.TestUnexpectedResult;
        try tt.expectEqual(@as(i64, 0), p.off);
        try tt.expect(p.needle.is_imm and p.needle.imm == 0x2f);
        try tt.expect(p.has_needle2 and p.needle2.is_imm and p.needle2.imm == 0);
    }

    // 4. Real `mem.findScalarPos` (65x across corpus ELFs): ldrb w9,[x1,x8]; cmp w9,w3,uxtb; b.eq; add x8,#1; cmp x2,x8; b.ne
    {
        const p = matchMemchr(&[_]Op{
            opLdrR(.ldr8_r, 9, 1, 8, 0),
            opCmpRUxtb(9, 3),
            opBcondX(0, 0x20000),
            opAddI(8, 8, 1, false),
            opCmpR(2, 8, false),
            opBcond(1, 0x10000),
        }) orelse return error.TestUnexpectedResult;
        try tt.expectEqual(AddrMode.indexed, p.addr_mode);
        try tt.expectEqual(@as(u8, 1), p.ptr_reg);
        try tt.expectEqual(@as(u8, 8), p.idx_reg);
        try tt.expect(!p.needle.is_imm and p.needle.reg == 3 and p.needle.uxtb);
        try tt.expectEqual(TermKind.cmp_up_ne, p.ctrl.kind);
        try tt.expectEqual(@as(u8, 2), p.ctrl.lim_reg);
    }

    // 5. Real `strnlen` (50x): ldrb w10,[x9],#1; cbz w10; subs x8,x8,#1; b.ne
    {
        const p = matchMemchr(&[_]Op{
            opLdrW(.ldr8_w, 10, 9, 1, false),
            opCbzX(10, true, 0x20000),
            opSubsI(8, 8, 1, false),
            opBcond(1, 0x10000),
        }) orelse return error.TestUnexpectedResult;
        try tt.expectEqual(AddrMode.ptr_step, p.addr_mode);
        try tt.expect(p.needle.is_imm and p.needle.imm == 0 and !p.invert);
        try tt.expectEqual(TermKind.sub_ne, p.ctrl.kind);
    }

    // 6. Real `e2e_quickjs` `memcmp` with `subs w8, w8, w9` (4x) & `compiler_rt.bcmp` (18x)
    {
        const p = matchMemcmp(&[_]Op{
            opLdrW(.ldr8_w, 8, 0, 1, false),
            opLdrW(.ldr8_w, 9, 1, 1, false),
            opSubsR(8, 8, 9, true),
            opBcondX(1, 0x20000),
            opSubsI(2, 2, 1, false),
            opBcond(1, 0x10000),
        }) orelse return error.TestUnexpectedResult;
        try tt.expectEqual(AddrMode.ptr_step, p.addr_mode);
        try tt.expectEqual(@as(u8, 0), p.p1_reg);
        try tt.expectEqual(@as(u8, 1), p.p2_reg);
        try tt.expectEqual(TermKind.sub_ne, p.ctrl.kind);
    }

    // 7. Real `e2e_sqlite` `strcmp` pointer-step (184x), indexed (34x), mixed (15x), and entry-cbz (36x!)
    {
        const p1 = matchStrcmp(&[_]Op{
            opAddI(11, 11, 1, false),
            opAddI(12, 12, 1, false),
            opLdrI(.ldr8_i, 13, 11, 0),
            opLdrI(.ldr8_i, 14, 12, 0),
            opCmpR(13, 14, true),
            opBcondX(1, 0x20000),
            opCbnz(13, true, 0x10000),
        }) orelse return error.TestUnexpectedResult;
        try tt.expectEqual(@as(i64, 1), p1.off1);
        try tt.expectEqual(@as(i64, 1), p1.off2);
        try tt.expect(!p1.has_entry_nul);

        const p2 = matchStrcmp(&[_]Op{
            opAddI(13, 13, 1, false),
            opLdrR(.ldr8_r, 14, 12, 13, 0),
            opLdrR(.ldr8_r, 15, 23, 13, 0),
            opCmpR(14, 15, true),
            opBcondX(1, 0x20000),
            opCbnz(14, true, 0x10000),
        }) orelse return error.TestUnexpectedResult;
        try tt.expectEqual(AddrMode.indexed, p2.addr_mode);
        try tt.expectEqual(@as(i64, 1), p2.off1);

        const p3 = matchStrcmp(&[_]Op{
            opCbzX(10, true, 0x20000),
            opAddI(2, 2, 1, false),
            opAddI(8, 8, 1, false),
            opLdrI(.ldr8_i, 10, 2, 0),
            opLdrI(.ldr8_i, 11, 8, 0),
            opCmpR(10, 11, true),
            opBcond(0, 0x10000),
        }) orelse return error.TestUnexpectedResult;
        try tt.expect(p3.has_entry_nul and p3.entry_nul_reg == 10 and p3.entry_nul_w32);
    }

    // 8. Negative tests: strictly reject sign-extending ldrsb, stride != 1, clobbered needle,
    //    hash loops, and stores!
    // (a) ldrsb (o.d != 0)
    try tt.expect(matchStrlen(&[_]Op{
        .{ .h = .ldr8_w, .a = 9, .b = 0, .d = 56, .imm = 1 },
        opCbnz(9, true, 0x10000),
    }) == null);
    // (b) stride == 2
    try tt.expect(matchStrlen(&[_]Op{
        opLdrW(.ldr8_w, 9, 0, 2, false),
        opCbnz(9, true, 0x10000),
    }) == null);
    // (c) needle > 255
    try tt.expect(matchStrlen(&[_]Op{
        opLdrW(.ldr8_w, 9, 0, 1, false),
        opCmpI(9, 0x100, true),
        opBcond(1, 0x10000),
    }) == null);
    // (d) needle register clobbered in loop
    try tt.expect(matchMemchr(&[_]Op{
        opLdrW(.ldr8_w, 9, 0, 1, false),
        opCmpR(9, 3, true),
        opBcondX(0, 0x20000),
        opAddI(3, 3, 1, false),
        opSubsI(2, 2, 1, false),
        opBcond(1, 0x10000),
    }) == null);
    // (e) hash loop with mul/eor
    try tt.expect(match(&[_]Op{
        opLdrW(.ldr8_w, 10, 9, 1, false),
        opSubsI(8, 8, 1, false),
        .{ .h = .madd, .a = 20, .b = 10, .c = 28, .d = zr },
        opBcond(1, 0x10000),
    }) == null);
    // (f) strcmp with `subs w8, w8, w9` clobbering the NUL-tested register `w8`!
    try tt.expect(matchStrcmp(&[_]Op{
        opLdrW(.ldr8_w, 8, 0, 1, false),
        opLdrW(.ldr8_w, 9, 1, 1, false),
        opSubsR(8, 8, 9, true),
        opBcondX(1, 0x20000),
        opCbnz(8, true, 0x10000), // BUG if matched: w8 is 0 after subs w8,w8,w9!
    }) == null);
}

test "intrinsic VM equivalence: strlen & memchr across offsets 0..64, guard pages, budget, IRQ" {
    const pages = 6;
    const mem_size = pages * 4096;
    const buf = try tt.allocator.alloc(u8, mem_size);
    defer tt.allocator.free(buf);
    var perm: [pages]u8 = @splat(1); // R-only pages (read-only string scans need ONLY perm & 1!)

    // A. `strlen` (indexed, real ELF `<strlen>`): NUL at EVERY offset 0..64!
    const ops_strlen = [_]Op{
        opLdrR(.ldr8_r, 9, 0, 8, 0),
        opAddI(8, 8, 1, false),
        opCbnz(9, true, 0x10000),
    };
    for (0..65) |nul_off| {
        @memset(buf, 'A');
        buf[0x1003 + nul_off] = 0;
        var x: [32]u64 = @splat(0);
        x[0] = 0x1003;
        x[8] = 0;
        const r = try VmTest.checkEquivalenceBuf(&ops_strlen, x, @splat(@splat(0)), 0, 1_000_000, 0, buf, &perm);
        if (nul_off >= 16) try tt.expect(r.simd_loads >= 2);
    }

    // B. Guard page right after string! String ends 1..35 bytes before unmapped page 2 (`0x2000`).
    //    `WasmVm` strictly asserts EVERY `v128.load 1` stays strictly inside mapped page 1!
    {
        var perm_guard = perm;
        perm_guard[2] = 0; // UNMAPPED GUARD PAGE at 0x2000!
        for (1..36) |dist_to_guard| {
            @memset(buf, 'X');
            const start = 0x2000 - dist_to_guard;
            buf[0x1fff] = 0; // NUL at very last byte before unmapped guard page!
            var x: [32]u64 = @splat(0);
            x[0] = start;
            x[8] = 0;
            _ = try VmTest.checkEquivalenceBuf(&ops_strlen, x, @splat(@splat(0)), 0, 1_000_000, 0, buf, &perm_guard);
        }
        // Unterminated string running INTO unmapped guard page -> exact SIGSEGV at 0x2000 with exact w9 & x8!
        @memset(buf, 'Z');
        var x: [32]u64 = @splat(0);
        x[0] = 0x1fc0; // 64 bytes before guard page
        x[8] = 0;
        const r = try VmTest.checkEquivalenceBuf(&ops_strlen, x, @splat(@splat(0)), 0, 1_000_000, 0, buf, &perm_guard);
        try tt.expect(r.simd_loads >= 3); // accelerated 48 bytes before safely handing off!
    }

    // C. Multi-page cross-boundary `strlen` (unaligned start, crosses 3 mapped pages!)
    {
        @memset(buf, 'M');
        buf[0x4123] = 0;
        var x: [32]u64 = @splat(0);
        x[0] = 0x1005;
        x[8] = 0;
        const r = try VmTest.checkEquivalenceBuf(&ops_strlen, x, @splat(@splat(0)), 0, 1_000_000, 0, buf, &perm);
        try tt.expect(r.simd_loads >= 700);
    }

    // D. `memchr` (`mem.findScalarPos` with `uxtb`, + plain `cmp` with needle > 255 guard!)
    const ops_find_uxtb = [_]Op{
        opLdrR(.ldr8_r, 9, 1, 8, 0),
        opCmpRUxtb(9, 3),
        opBcondX(0, 0x20000),
        opAddI(8, 8, 1, false),
        opCmpR(2, 8, false),
        opBcond(1, 0x10000),
    };
    for (0..65) |hit_off| {
        @memset(buf, 'a');
        buf[0x1007 + hit_off] = 0x7e;
        var x: [32]u64 = @splat(0);
        x[1] = 0x1007;
        x[2] = 100;
        x[3] = 0xdead_be7e; // upper garbage ignored by uxtb!
        x[8] = 0;
        _ = try VmTest.checkEquivalenceBuf(&ops_find_uxtb, x, @splat(@splat(0)), 0, 1_000_000, 0, buf, &perm);
    }
    // Plain `cmp w9, w3` (NO uxtb): needle = 0x100 (> 255) MUST skip SIMD and never falsely match 0x00!
    {
        const ops_plain_memchr = [_]Op{
            opLdrW(.ldr8_w, 9, 0, 1, false),
            opCmpR(9, 3, true),
            opBcondX(0, 0x20000),
            opSubsI(2, 2, 1, false),
            opBcond(1, 0x10000),
        };
        @memset(buf, 0x00);
        var x: [32]u64 = @splat(0);
        x[0] = 0x1000;
        x[2] = 64;
        x[3] = 0x100; // > 255: must never match 0x00!
        const r = try VmTest.checkEquivalenceBuf(&ops_plain_memchr, x, @splat(@splat(0)), 0, 1_000_000, 0, buf, &perm);
        try tt.expectEqual(@as(u32, 0), r.simd_loads);
    }

    // E. Pre-bound post-update `memchr` (`Io.Threaded.scanEnviron` & `huffman` shapes) across counts 1..40!
    {
        const ops_pre_bound = [_]Op{
            opSubsI(21, 21, 1, false),
            opBcondX(0, 0x20000),
            opLdrW(.ldr8_w, 2, 26, 1, false),
            opCmpI(2, 0x5f, true),
            opBcond(0, 0x10000),
        };
        @memset(buf, 0x5f);
        for ([_]u64{ 1, 2, 15, 16, 17, 18, 19, 32, 33, 34, 65 }) |cnt| {
            var x: [32]u64 = @splat(0);
            x[2] = 0x77; // sentinel pre-loop w2: proves exact preservation on cnt==1 and exact overwrite on cnt>=2!
            x[21] = cnt;
            x[26] = 0x1000;
            _ = try VmTest.checkEquivalenceBuf(&ops_pre_bound, x, @splat(@splat(0)), 0, 1_000_000, 0, buf, &perm);
        }
    }

    // F. Pending IRQ and tight budget exhaustion
    {
        @memset(buf, 'B');
        buf[0x1500] = 0;
        var x: [32]u64 = @splat(0);
        x[0] = 0x1000;
        const r_irq = try VmTest.checkEquivalenceBuf(&ops_strlen, x, @splat(@splat(0)), 0, 1_000_000, 1, buf, &perm);
        try tt.expectEqual(@as(u32, 0), r_irq.simd_loads);
        for ([_]u64{ 0, 3, 45, 48, 49, 96, 100 }) |jl| {
            _ = try VmTest.checkEquivalenceBuf(&ops_strlen, x, @splat(@splat(0)), 0, jl, 0, buf, &perm);
        }
    }
}

test "intrinsic VM equivalence: memcmp & strcmp (all SQLite/QuickJS shapes, offsets 0..64, guard pages)" {
    const pages = 8;
    const mem_size = pages * 4096;
    const buf = try tt.allocator.alloc(u8, mem_size);
    defer tt.allocator.free(buf);
    var perm: [pages]u8 = @splat(1);

    // A. `e2e_quickjs` `memcmp` with `subs w8, w8, w9`: diff at every offset 0..64 + full match!
    const ops_memcmp = [_]Op{
        opLdrW(.ldr8_w, 8, 0, 1, false),
        opLdrW(.ldr8_w, 9, 1, 1, false),
        opSubsR(8, 8, 9, true),
        opBcondX(1, 0x20000),
        opSubsI(2, 2, 1, false),
        opBcond(1, 0x10000),
    };
    for (0..66) |diff_off| {
        @memset(buf, 'K');
        if (diff_off < 65) buf[0x3005 + diff_off] = 'Q';
        var x: [32]u64 = @splat(0);
        x[0] = 0x1003;
        x[1] = 0x3005;
        x[2] = 65;
        const r = try VmTest.checkEquivalenceBuf(&ops_memcmp, x, @splat(@splat(0)), 0, 1_000_000, 0, buf, &perm);
        if (diff_off >= 16) try tt.expect(r.simd_loads >= 4);
    }

    // B. `e2e_sqlite` `strcmp` Shape 1 (184x: pre-add ptr step) & Shape 3 (36x: entry `cbz w10`)!
    const ops_sqlite_strcmp1 = [_]Op{
        opAddI(11, 11, 1, false),
        opAddI(12, 12, 1, false),
        opLdrI(.ldr8_i, 13, 11, 0),
        opLdrI(.ldr8_i, 14, 12, 0),
        opCmpR(13, 14, true),
        opBcondX(1, 0x20000),
        opCbnz(13, true, 0x10000),
    };
    const ops_sqlite_strcmp3 = [_]Op{
        opCbzX(10, true, 0x20000),
        opAddI(2, 2, 1, false),
        opAddI(8, 8, 1, false),
        opLdrI(.ldr8_i, 10, 2, 0),
        opLdrI(.ldr8_i, 11, 8, 0),
        opCmpR(10, 11, true),
        opBcond(0, 0x10000),
    };
    for (0..65) |stop_off| {
        // Equal strings terminating in NUL at `stop_off`
        @memset(buf, 's');
        buf[0x1001 + stop_off] = 0;
        buf[0x3004 + stop_off] = 0;
        {
            var x: [32]u64 = @splat(0);
            x[11] = 0x1000; // off1 = +1 -> 0x1001
            x[12] = 0x3003; // off2 = +1 -> 0x3004
            _ = try VmTest.checkEquivalenceBuf(&ops_sqlite_strcmp1, x, @splat(@splat(0)), 0, 1_000_000, 0, buf, &perm);
        }
        {
            var x: [32]u64 = @splat(0);
            x[2] = 0x1000;
            x[8] = 0x3003;
            x[10] = 's'; // non-zero entry w10
            _ = try VmTest.checkEquivalenceBuf(&ops_sqlite_strcmp3, x, @splat(@splat(0)), 0, 1_000_000, 0, buf, &perm);
        }
        // Entry w10 == 0 on Shape 3 MUST skip SIMD and exit immediately!
        if (stop_off == 40) {
            var x: [32]u64 = @splat(0);
            x[2] = 0x1000;
            x[8] = 0x3003;
            x[10] = 0;
            const r = try VmTest.checkEquivalenceBuf(&ops_sqlite_strcmp3, x, @splat(@splat(0)), 0, 1_000_000, 0, buf, &perm);
            try tt.expectEqual(@as(u32, 0), r.simd_loads);
        }
        // Strings differing at `stop_off` (before NUL)
        buf[0x3004 + stop_off] = 't';
        buf[0x1001 + stop_off] = 'a';
        buf[0x1001 + 66] = 0;
        buf[0x3004 + 66] = 0;
        {
            var x: [32]u64 = @splat(0);
            x[11] = 0x1000;
            x[12] = 0x3003;
            _ = try VmTest.checkEquivalenceBuf(&ops_sqlite_strcmp1, x, @splat(@splat(0)), 0, 1_000_000, 0, buf, &perm);
        }
        {
            var x: [32]u64 = @splat(0);
            x[2] = 0x1000;
            x[8] = 0x3003;
            x[10] = 's';
            _ = try VmTest.checkEquivalenceBuf(&ops_sqlite_strcmp3, x, @splat(@splat(0)), 0, 1_000_000, 0, buf, &perm);
        }
    }

    // C. Guard page right after p1 OR p2 in `strcmp` (0 spurious faults!)
    {
        var perm_g = perm;
        perm_g[2] = 0; // page 2 unmapped (right after p1 on page 1)
        perm_g[5] = 0; // page 5 unmapped (right after p2 on page 4)
        for (1..36) |d| {
            @memset(buf, 'g');
            buf[0x1fff] = 0;
            buf[0x4fff] = 0;
            var x: [32]u64 = @splat(0);
            x[11] = 0x2000 - d - 1;
            x[12] = 0x5000 - d - 1;
            _ = try VmTest.checkEquivalenceBuf(&ops_sqlite_strcmp1, x, @splat(@splat(0)), 0, 1_000_000, 0, buf, &perm_g);
        }
    }
}

test "intrinsic VM equivalence: randomized 256-round fuzz across strlen/memchr/memcmp/strcmp" {
    const pages = 8;
    const mem_size = pages * 4096;
    const buf = try tt.allocator.alloc(u8, mem_size);
    defer tt.allocator.free(buf);
    var prng = std.Random.DefaultPrng.init(0x2026_1102);
    const rng = prng.random();

    const ops_strlen = [_]Op{
        opLdrW(.ldr8_w, 10, 9, 1, false),
        opAddI(8, 8, -1, false),
        opCbnz(10, true, 0x10000),
    };
    const ops_memchr = [_]Op{
        opLdrR(.ldr8_r, 9, 1, 8, 0),
        opCmpRUxtb(9, 3),
        opBcondX(0, 0x20000),
        opAddI(8, 8, 1, false),
        opCmpR(2, 8, false),
        opBcond(1, 0x10000),
    };
    const ops_memcmp = [_]Op{
        opLdrW(.ldr8_w, 8, 0, 1, false),
        opLdrW(.ldr8_w, 9, 1, 1, false),
        opSubsR(8, 8, 9, true),
        opBcondX(1, 0x20000),
        opSubsI(2, 2, 1, false),
        opBcond(1, 0x10000),
    };
    const ops_strcmp = [_]Op{
        opAddI(13, 13, 1, false),
        opLdrR(.ldr8_r, 14, 12, 13, 0),
        opLdrR(.ldr8_r, 15, 23, 13, 0),
        opCmpR(14, 15, true),
        opBcondX(1, 0x20000),
        opCbnz(14, true, 0x10000),
    };

    for (0..64) |_| {
        var perm: [pages]u8 = @splat(1);
        if (rng.uintLessThan(u32, 2) == 0) perm[rng.uintLessThan(usize, pages)] = 0;
        if (rng.uintLessThan(u32, 3) == 0) perm[rng.uintLessThan(usize, pages)] = 0;
        const jl = rng.uintLessThan(u64, 4000);
        const irq: u32 = if (rng.uintLessThan(u32, 12) == 0) 1 else 0;

        // 1. Fuzz strlen
        {
            @memset(buf, 'a');
            const p = rng.uintLessThan(usize, (pages - 2) * 4096);
            const len = rng.uintLessThan(usize, 5000);
            if (p + len < mem_size) buf[p + len] = 0;
            var x: [32]u64 = @splat(0);
            x[9] = p;
            x[8] = rng.int(u64);
            _ = try VmTest.checkEquivalenceBuf(&ops_strlen, x, @splat(@splat(0)), 0, jl, irq, buf, &perm);
        }
        // 2. Fuzz memchr
        {
            @memset(buf, 'b');
            const p = rng.uintLessThan(usize, (pages - 2) * 4096);
            const n = 1 + rng.uintLessThan(usize, 4500);
            const needle: u8 = 0x42;
            const hit = rng.uintLessThan(usize, n + 100);
            if (p + hit < mem_size) buf[p + hit] = needle;
            var x: [32]u64 = @splat(0);
            x[1] = p;
            x[8] = 0;
            x[2] = @min(n, mem_size - p);
            x[3] = needle | (@as(u64, rng.int(u32)) << 8);
            _ = try VmTest.checkEquivalenceBuf(&ops_memchr, x, @splat(@splat(0)), 0, jl, irq, buf, &perm);
        }
        // 3. Fuzz memcmp
        {
            @memset(buf, 'c');
            const p1 = rng.uintLessThan(usize, (pages - 2) * 4096);
            const p2 = rng.uintLessThan(usize, (pages - 2) * 4096);
            const max_n = @min(mem_size - p1, mem_size - p2);
            const n = 1 + rng.uintLessThan(usize, @min(max_n, 4500));
            const diff = rng.uintLessThan(usize, n + 50);
            if (diff < n) buf[p2 + diff] = 'd';
            var x: [32]u64 = @splat(0);
            x[0] = p1;
            x[1] = p2;
            x[2] = n;
            _ = try VmTest.checkEquivalenceBuf(&ops_memcmp, x, @splat(@splat(0)), 0, jl, irq, buf, &perm);
        }
        // 4. Fuzz strcmp
        {
            @memset(buf, 'e');
            const p1 = rng.uintLessThan(usize, (pages - 2) * 4096);
            const p2 = rng.uintLessThan(usize, (pages - 2) * 4096);
            const max_n = @min(mem_size - p1, mem_size - p2) - 1;
            const len = rng.uintLessThan(usize, @min(max_n, 4500));
            buf[p1 + 1 + len] = 0;
            buf[p2 + 1 + len] = 0;
            if (rng.uintLessThan(u32, 2) == 0 and len > 0) {
                const d = rng.uintLessThan(usize, len);
                buf[p2 + 1 + d] = 'f';
            }
            var x: [32]u64 = @splat(0);
            x[12] = p1;
            x[23] = p2;
            x[13] = 0;
            _ = try VmTest.checkEquivalenceBuf(&ops_strcmp, x, @splat(@splat(0)), 0, jl, irq, buf, &perm);
        }
    }
}

test "intrinsic: emitted v128 SIMD string scan Wasm modules contain exact v128.load 1 & balanced frames" {
    const cases = [_][]const Op{
        &[_]Op{ opLdrR(.ldr8_r, 9, 0, 8, 0), opAddI(8, 8, 1, false), opCbnz(9, true, 0x10000) },
        &[_]Op{ opLdrR(.ldr8_r, 9, 1, 8, 0), opCmpRUxtb(9, 3), opBcondX(0, 0x20000), opAddI(8, 8, 1, false), opCmpR(2, 8, false), opBcond(1, 0x10000) },
        &[_]Op{ opLdrW(.ldr8_w, 8, 0, 1, false), opLdrW(.ldr8_w, 9, 1, 1, false), opSubsR(8, 8, 9, true), opBcondX(1, 0x20000), opSubsI(2, 2, 1, false), opBcond(1, 0x10000) },
        &[_]Op{ opAddI(11, 11, 1, false), opAddI(12, 12, 1, false), opLdrI(.ldr8_i, 13, 11, 0), opLdrI(.ldr8_i, 14, 12, 0), opCmpR(13, 14, true), opBcondX(1, 0x20000), opCbnz(13, true, 0x10000) },
        &[_]Op{ opCbzX(10, true, 0x20000), opAddI(2, 2, 1, false), opAddI(8, 8, 1, false), opLdrI(.ldr8_i, 10, 2, 0), opLdrI(.ldr8_i, 11, 8, 0), opCmpR(10, 11, true), opBcond(0, 0x10000) },
    };
    const v128_load1_seq = [_]u8{ 0xfd, 0x00, 0x40, 0x01, 0x00 };
    const bitmask_seq = [_]u8{ 0xfd, S.i8x16_bitmask };
    for (cases) |ops_case| {
        var e: MockEmit = .{ .hw_mmu = true, .simd = true };
        const blk: MockBlock = .{ .ninsn = @intCast(ops_case.len) };
        try tt.expect(tryEmitLoopPreheader(&e, &blk, ops_case));
        try tt.expect(e.ok);
        try tt.expectEqual(@as(u32, 0), e.nest);
        try tt.expect(std.mem.indexOf(u8, e.bytes(), &v128_load1_seq) != null);
        try tt.expect(std.mem.indexOf(u8, e.bytes(), &bitmask_seq) != null);
        const mod = try wrapTestWasmModule(tt.allocator, e.bytes());
        defer tt.allocator.free(mod);
        try tt.expect(mod.len > 64);
    }
}

// ---- Wave 14 Track 9 Tests: Zero i64.div_u / i64.rem_u, CAP_NO_BUDGET & Budget Parity ----

/// Walk a Wasm instruction stream emitted by `MockEmit` and count `i64.div_u` (0x80)
/// and `i64.rem_u` (0x82) opcodes accurately (skipping LEB128 immediates).
fn countDivRemOpcodes(code: []const u8) struct { div_u: u32, rem_u: u32 } {
    var pc: usize = 0;
    var div_u: u32 = 0;
    var rem_u: u32 = 0;
    while (pc < code.len) {
        const opc = code[pc];
        pc += 1;
        switch (opc) {
            W.i64_div_u => div_u += 1,
            W.i64_rem_u => rem_u += 1,
            W.block, W.loop, W.@"if" => pc += 1,
            W.br, W.br_if, W.local_get, W.local_set, W.local_tee => _ = VmTest.WasmVm.readUleb(code, &pc),
            W.i32_const, W.i64_const => _ = VmTest.WasmVm.readSleb(code, &pc),
            W.i32_load, W.i64_load, W.i32_load8_u => {
                _ = VmTest.WasmVm.readUleb(code, &pc);
                _ = VmTest.WasmVm.readUleb(code, &pc);
            },
            0xfc => {
                const sub = VmTest.WasmVm.readUleb(code, &pc);
                _ = VmTest.WasmVm.readUleb(code, &pc);
                if (sub == wasm_memory_copy) _ = VmTest.WasmVm.readUleb(code, &pc);
            },
            0xfd => {
                const sub = VmTest.WasmVm.readUleb(code, &pc);
                if (sub == S.v128_load) {
                    const fl = VmTest.WasmVm.readUleb(code, &pc);
                    if ((fl & 0x40) != 0) _ = VmTest.WasmVm.readUleb(code, &pc);
                    _ = VmTest.WasmVm.readUleb(code, &pc);
                } else if (sub == S.i8x16_extract_lane_u or sub == S.i64x2_extract_lane) {
                    pc += 1;
                }
            },
            else => {},
        }
    }
    return .{ .div_u = div_u, .rem_u = rem_u };
}

test "intrinsic: ZERO i64.div_u (0x80) and ZERO i64.rem_u (0x82) across all 6 intrinsics (budgeted & no_budget)" {
    // Include memset (fwd/bwd, odd step=3), memcpy (fwd/bwd, odd step=3), strlen, memchr, memcmp, strcmp!
    const cases = [_][]const Op{
        // memset stride 1 (ninsn=3, odd!)
        &[_]Op{ opSubsI(2, 2, 1, false), opStrW(.str8_w, 1, 8, 1, false), opBcond(1, 0x10000) },
        // memset backward stride -1
        &[_]Op{ opStrW(.str8_w, 13, 0, -1, true), opCmpR(0, 20, false), opBcond(8, 0x10000) },
        // memset odd step=3 (3x strb per iter, sub_ne)
        &[_]Op{
            opStrI(.str8_i, 1, 8, 0),
            opStrI(.str8_i, 1, 8, 1),
            opStrI(.str8_i, 1, 8, 2),
            opAddI(8, 8, 3, false),
            opSubsI(2, 2, 3, false),
            opBcond(1, 0x10000),
        },
        // memset odd step=3 with sub_hi
        &[_]Op{
            opStrI(.str8_i, 1, 8, 0),
            opStrI(.str8_i, 1, 8, 1),
            opStrI(.str8_i, 1, 8, 2),
            opAddI(8, 8, 3, false),
            opSubsI(2, 2, 3, false),
            opBcond(8, 0x10000),
        },
        // memcpy stride 16
        &[_]Op{ opLdrW(.ldr_q_w, vs(0), 10, 16, false), opSubsI(8, 8, 1, false), opStrW(.str_q_w, vs(0), 9, 16, false), opBcond(1, 0x10000) },
        // memcpy backward stride -16
        &[_]Op{ opLdrW(.ldr_q_w, vs(0), 11, -16, false), opSubsI(10, 10, 1, false), opStrW(.str_q_w, vs(0), 9, -16, false), opBcond(1, 0x10000) },
        // memcpy odd step=3 (3-byte RGB copy!)
        &[_]Op{
            opLdrI(.ldr8_i, 11, 10, 0),
            opLdrI(.ldr8_i, 12, 10, 1),
            opLdrI(.ldr8_i, 13, 10, 2),
            opStrI(.str8_i, 11, 9, 0),
            opStrI(.str8_i, 12, 9, 1),
            opStrI(.str8_i, 13, 9, 2),
            opAddI(10, 10, 3, false),
            opAddI(9, 9, 3, false),
            opSubsI(8, 8, 3, false),
            opBcond(1, 0x10000),
        },
        // strlen
        &[_]Op{ opLdrR(.ldr8_r, 9, 0, 8, 0), opAddI(8, 8, 1, false), opCbnz(9, true, 0x10000) },
        // memchr
        &[_]Op{ opLdrR(.ldr8_r, 9, 1, 8, 0), opCmpRUxtb(9, 3), opBcondX(0, 0x20000), opAddI(8, 8, 1, false), opCmpR(2, 8, false), opBcond(1, 0x10000) },
        // memcmp
        &[_]Op{ opLdrW(.ldr8_w, 8, 0, 1, false), opLdrW(.ldr8_w, 9, 1, 1, false), opSubsR(8, 8, 9, true), opBcondX(1, 0x20000), opSubsI(2, 2, 1, false), opBcond(1, 0x10000) },
        // strcmp
        &[_]Op{ opAddI(11, 11, 1, false), opAddI(12, 12, 1, false), opLdrI(.ldr8_i, 13, 11, 0), opLdrI(.ldr8_i, 14, 12, 0), opCmpR(13, 14, true), opBcondX(1, 0x20000), opCbnz(13, true, 0x10000) },
    };

    for ([_]bool{ false, true }) |no_budget| {
        for ([_]u32{ 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15 }) |ninsn| {
            for (cases) |ops_case| {
                var e: MockEmit = .{ .hw_mmu = true, .simd = true, .no_budget = no_budget };
                const blk: MockBlock = .{ .ninsn = ninsn };
                try tt.expect(tryEmitLoopPreheader(&e, &blk, ops_case));
                try tt.expect(e.ok);
                try tt.expectEqual(@as(u32, 0), e.nest);
                const cnt = countDivRemOpcodes(e.bytes());
                try tt.expectEqual(@as(u32, 0), cnt.div_u);
                try tt.expectEqual(@as(u32, 0), cnt.rem_u);
            }
        }
    }
}

test "intrinsic: emitDivConstU31 exact arithmetic across divisors 2..16 and boundary dividends" {
    const divisors = [_]u64{ 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 24, 48, 99, 4095 };
    const dividends = [_]u64{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 99, 100, 101, 4094, 4095, 4096, 65535, 1_000_000, 0x7fff_fffe, 0x7fff_ffff };
    var mem0: [64]u8 = @splat(0);
    var mem1: [64]u8 = @splat(0);
    for (divisors) |d| {
        var e: MockEmit = .{};
        e.get(l_k);
        emitDivConstU31(&e, d);
        e.set(l_bytes);
        try tt.expect(e.ok);
        const cnt = countDivRemOpcodes(e.bytes());
        try tt.expectEqual(@as(u32, 0), cnt.div_u);
        for (dividends) |x| {
            var vm: VmTest.WasmVm = .{ .mem0 = &mem0, .mem1 = &mem1 };
            vm.locals_i64[l_k] = x;
            try vm.exec(e.bytes());
            try tt.expectEqual(x / d, vm.locals_i64[l_bytes]);
        }
        // Also test exact multiples & multiple-1 near 0x7fff_ffff
        const q_max = 0x7fff_ffff / d;
        for ([_]u64{ q_max * d - 1, q_max * d, d - 1, d, d + 1 }) |x| {
            var vm: VmTest.WasmVm = .{ .mem0 = &mem0, .mem1 = &mem1 };
            vm.locals_i64[l_k] = x;
            try vm.exec(e.bytes());
            try tt.expectEqual(x / d, vm.locals_i64[l_bytes]);
        }
    }
}

test "intrinsic VM equivalence: exact budget boundary parity (0, 1, 2, 3, 4, 7, 100, 1<<40)" {
    const budgets = [_]u64{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 47, 48, 49, 95, 96, 97, 100, 1000, @as(u64, 1) << 40 };
    const pages = 8;
    const mem_size = pages * 4096;
    const buf = try tt.allocator.alloc(u8, mem_size);
    defer tt.allocator.free(buf);
    const perm: [pages]u8 = @splat(3);

    // 1. memset (ninsn=3, odd!)
    const ops_memset = [_]Op{
        opSubsI(2, 2, 1, false),
        opStrW(.str8_w, 1, 8, 1, false),
        opBcond(1, 0x10000),
    };
    // 2. memcpy (ninsn=5, odd! via nop)
    const ops_memcpy5 = [_]Op{
        .{ .h = .nop },
        opLdrW(.ldr_q_w, vs(0), 10, 16, false),
        opSubsI(8, 8, 1, false),
        opStrW(.str_q_w, vs(0), 9, 16, false),
        opBcond(1, 0x10000),
    };
    // 3. strlen (ninsn=3, odd!)
    const ops_strlen = [_]Op{
        opLdrR(.ldr8_r, 9, 0, 8, 0),
        opAddI(8, 8, 1, false),
        opCbnz(9, true, 0x10000),
    };
    // 4. memchr (ninsn=6, non-pow2!)
    const ops_memchr = [_]Op{
        opLdrR(.ldr8_r, 9, 1, 8, 0),
        opCmpRUxtb(9, 3),
        opBcondX(0, 0x20000),
        opAddI(8, 8, 1, false),
        opCmpR(2, 8, false),
        opBcond(1, 0x10000),
    };
    // 5. memcmp (ninsn=6, non-pow2!)
    const ops_memcmp = [_]Op{
        opLdrW(.ldr8_w, 8, 0, 1, false),
        opLdrW(.ldr8_w, 9, 1, 1, false),
        opSubsR(8, 8, 9, true),
        opBcondX(1, 0x20000),
        opSubsI(2, 2, 1, false),
        opBcond(1, 0x10000),
    };
    // 6. strcmp (ninsn=7, odd!)
    const ops_strcmp = [_]Op{
        opAddI(11, 11, 1, false),
        opAddI(12, 12, 1, false),
        opLdrI(.ldr8_i, 13, 11, 0),
        opLdrI(.ldr8_i, 14, 12, 0),
        opCmpR(13, 14, true),
        opBcondX(1, 0x20000),
        opCbnz(13, true, 0x10000),
    };

    for (budgets) |jl| {
        // memset
        {
            var x: [32]u64 = @splat(0);
            x[1] = 0x5a;
            x[2] = 200;
            x[8] = 0x1000;
            _ = try VmTest.checkEquivalence(&ops_memset, x, @splat(@splat(0)), 0, jl, 0, pages, &perm, 900 + (jl & 0xff));
        }
        // memcpy (ninsn=5)
        {
            var x: [32]u64 = @splat(0);
            x[10] = 0x1000;
            x[9] = 0x4000;
            x[8] = 100;
            _ = try VmTest.checkEquivalence(&ops_memcpy5, x, @splat(@splat(0)), 0, jl, 0, pages, &perm, 910 + (jl & 0xff));
        }
        // strlen
        {
            @memset(buf, 'A');
            buf[0x1000 + 200] = 0;
            var x: [32]u64 = @splat(0);
            x[0] = 0x1000;
            x[8] = 0;
            _ = try VmTest.checkEquivalenceBuf(&ops_strlen, x, @splat(@splat(0)), 0, jl, 0, buf, &perm);
        }
        // memchr
        {
            @memset(buf, 'B');
            buf[0x1000 + 180] = 'Z';
            var x: [32]u64 = @splat(0);
            x[1] = 0x1000;
            x[2] = 200;
            x[3] = 'Z';
            x[8] = 0;
            _ = try VmTest.checkEquivalenceBuf(&ops_memchr, x, @splat(@splat(0)), 0, jl, 0, buf, &perm);
        }
        // memcmp
        {
            @memset(buf, 'C');
            buf[0x3000 + 190] = 'D';
            var x: [32]u64 = @splat(0);
            x[0] = 0x1000;
            x[1] = 0x3000;
            x[2] = 200;
            _ = try VmTest.checkEquivalenceBuf(&ops_memcmp, x, @splat(@splat(0)), 0, jl, 0, buf, &perm);
        }
        // strcmp
        {
            @memset(buf, 'E');
            buf[0x1001 + 200] = 0;
            buf[0x3001 + 200] = 0;
            var x: [32]u64 = @splat(0);
            x[11] = 0x1000;
            x[12] = 0x3000;
            _ = try VmTest.checkEquivalenceBuf(&ops_strcmp, x, @splat(@splat(0)), 0, jl, 0, buf, &perm);
        }
    }
}

test "intrinsic VM equivalence: CAP_NO_BUDGET skips l_jl completely (even when l_jl == 0)" {
    const pages = 6;
    const mem_size = pages * 4096;
    const mem0 = try tt.allocator.alloc(u8, 0x100 + pages + 16);
    defer tt.allocator.free(mem0);
    @memset(mem0, 0);
    @memset(mem0[0x100 .. 0x100 + pages], 3);
    const mem_jit = try tt.allocator.alloc(u8, mem_size);
    defer tt.allocator.free(mem_jit);
    const mem_ref = try tt.allocator.alloc(u8, mem_size);
    defer tt.allocator.free(mem_ref);
    const perm: [pages]u8 = @splat(3);

    // 1. memset with no_budget=true and l_jl == 0 MUST still execute memory.fill 1 and leave l_jl == 0!
    {
        const ops_memset = [_]Op{ opSubsI(2, 2, 1, false), opStrW(.str8_w, 1, 8, 1, false), opBcond(1, 0x10000) };
        var e: MockEmit = .{ .hw_mmu = true, .simd = true, .no_budget = true };
        const blk: MockBlock = .{ .ninsn = 3 };
        try tt.expect(tryEmitLoopPreheader(&e, &blk, &ops_memset));
        try tt.expectEqual(@as(u32, 0), countDivRemOpcodes(e.bytes()).div_u);
        @memset(mem_jit, 0x11);
        @memset(mem_ref, 0x11);
        var vm: VmTest.WasmVm = .{ .mem0 = mem0, .mem1 = mem_jit };
        vm.locals_i64[l_irq] = 0x40;
        vm.locals_i64[l_jl] = 0; // simulates v2 cluster transfer under CAP_NO_BUDGET!
        vm.locals_i64[l_xbase + 1] = 0xab;
        vm.locals_i64[l_xbase + 2] = 5000;
        vm.locals_i64[l_xbase + 8] = 0x1000;
        try vm.exec(e.bytes());
        try tt.expectEqual(@as(u32, 1), vm.bulk_fills);
        try tt.expectEqual(@as(u64, 4999), vm.bulk_bytes);
        try tt.expectEqual(@as(u64, 0), vm.locals_i64[l_jl]); // untouched!

        var jit_state: VmTest.RefState = .{ .mem = mem_jit, .perm = &perm, .jl = 1_000_000 };
        for (0..32) |r| jit_state.x[r] = vm.locals_i64[l_xbase + r];
        jit_state.runLoop(&ops_memset);

        var ref: VmTest.RefState = .{ .mem = mem_ref, .perm = &perm, .jl = 1_000_000 };
        ref.x[1] = 0xab;
        ref.x[2] = 5000;
        ref.x[8] = 0x1000;
        ref.runLoop(&ops_memset);
        try tt.expectEqualSlices(u8, mem_ref, mem_jit);
        for (0..32) |r| try tt.expectEqual(ref.x[r], jit_state.x[r]);
        try tt.expectEqual(ref.nzcv, jit_state.nzcv);
    }

    // 2. memcpy with no_budget=true and l_jl == 0 MUST still execute memory.copy 1 1!
    {
        const ops_memcpy = [_]Op{ opLdrW(.ldr_q_w, vs(0), 10, 16, false), opSubsI(8, 8, 1, false), opStrW(.str_q_w, vs(0), 9, 16, false), opBcond(1, 0x10000) };
        var e: MockEmit = .{ .hw_mmu = true, .simd = true, .no_budget = true };
        const blk: MockBlock = .{ .ninsn = 4 };
        try tt.expect(tryEmitLoopPreheader(&e, &blk, &ops_memcpy));
        for (0..mem_size) |i| {
            mem_jit[i] = @truncate(i *% 37);
            mem_ref[i] = @truncate(i *% 37);
        }
        var vm: VmTest.WasmVm = .{ .mem0 = mem0, .mem1 = mem_jit };
        vm.locals_i64[l_irq] = 0x40;
        vm.locals_i64[l_jl] = 0;
        vm.locals_i64[l_xbase + 10] = 0x1000;
        vm.locals_i64[l_xbase + 9] = 0x3000;
        vm.locals_i64[l_xbase + 8] = 128;
        try vm.exec(e.bytes());
        try tt.expectEqual(@as(u32, 1), vm.bulk_copies);
        try tt.expectEqual(@as(u64, 127 * 16), vm.bulk_bytes);
        try tt.expectEqual(@as(u64, 0), vm.locals_i64[l_jl]);

        var jit_state: VmTest.RefState = .{ .mem = mem_jit, .perm = &perm, .jl = 1_000_000 };
        for (0..32) |r| jit_state.x[r] = vm.locals_i64[l_xbase + r];
        jit_state.runLoop(&ops_memcpy);

        var ref: VmTest.RefState = .{ .mem = mem_ref, .perm = &perm, .jl = 1_000_000 };
        ref.x[10] = 0x1000;
        ref.x[9] = 0x3000;
        ref.x[8] = 128;
        ref.runLoop(&ops_memcpy);
        try tt.expectEqualSlices(u8, mem_ref, mem_jit);
        for (0..32) |r| try tt.expectEqual(ref.x[r], jit_state.x[r]);
        try tt.expectEqual(ref.nzcv, jit_state.nzcv);
    }

    // 3. strlen with no_budget=true and l_jl == 0 MUST still execute v128.load 1!
    {
        const ops_strlen = [_]Op{ opLdrR(.ldr8_r, 9, 0, 8, 0), opAddI(8, 8, 1, false), opCbnz(9, true, 0x10000) };
        var e: MockEmit = .{ .hw_mmu = true, .simd = true, .no_budget = true };
        const blk: MockBlock = .{ .ninsn = 3 };
        try tt.expect(tryEmitLoopPreheader(&e, &blk, &ops_strlen));
        @memset(mem_jit, 'X');
        mem_jit[0x1000 + 250] = 0;
        var vm: VmTest.WasmVm = .{ .mem0 = mem0, .mem1 = mem_jit };
        vm.locals_i64[l_irq] = 0x40;
        vm.locals_i64[l_jl] = 0;
        vm.locals_i64[l_xbase + 0] = 0x1000;
        vm.locals_i64[l_xbase + 8] = 0;
        try vm.exec(e.bytes());
        try tt.expect(vm.simd_loads >= 15);
        try tt.expectEqual(@as(u64, 0), vm.locals_i64[l_jl]);
        try tt.expectEqual(@as(u64, 250), vm.locals_i64[l_xbase + 8]);
    }
}

test "intrinsic VM equivalence: non-power-of-2 step (3-byte RGB memset & memcpy) with zero div/rem" {
    const pages = 8;
    var perm: [pages]u8 = @splat(3);
    const ops_memset3 = [_]Op{
        opStrI(.str8_i, 1, 8, 0),
        opStrI(.str8_i, 1, 8, 1),
        opStrI(.str8_i, 1, 8, 2),
        opAddI(8, 8, 3, false),
        opSubsI(2, 2, 3, false),
        opBcond(1, 0x10000),
    };
    // Exact multiple of 3 (divisible -> accelerated!)
    {
        var x: [32]u64 = @splat(0);
        x[1] = 0x7e;
        x[2] = 3 * 2000;
        x[8] = 0x1001;
        const r = try VmTest.checkEquivalence(&ops_memset3, x, @splat(@splat(0)), 0, 1_000_000, 0, pages, &perm, 950);
        try tt.expectEqual(@as(u32, 1), r.bulk_fills);
        try tt.expectEqual(@as(u64, 3 * 1999), r.bulk_bytes);
    }
    // Non-multiple of 3 (not divisible -> rejected cleanly, 0 bulk fills!)
    {
        var x: [32]u64 = @splat(0);
        x[1] = 0x7e;
        x[2] = 3 * 20 + 1;
        x[8] = 0x1001;
        const r = try VmTest.checkEquivalence(&ops_memset3, x, @splat(@splat(0)), 0, 500, 0, pages, &perm, 951);
        try tt.expectEqual(@as(u32, 0), r.bulk_fills);
    }
    // Partial page failure on odd step=3 (tests cold perm clamping with emitDivConstU31(3)!)
    {
        perm[3] = 1; // R-only at 0x3000!
        var x: [32]u64 = @splat(0);
        x[1] = 0x7e;
        x[2] = 3 * 4000;
        x[8] = 0x1001; // safe_prefix = 0x3000 - 0x1001 = 0x1fff = 8191; (8191 - 3) / 3 = 2729 iters = 8187 bytes
        const r = try VmTest.checkEquivalence(&ops_memset3, x, @splat(@splat(0)), 0, 1_000_000, 0, pages, &perm, 952);
        try tt.expectEqual(@as(u32, 1), r.bulk_fills);
        try tt.expectEqual(@as(u64, 2729 * 3), r.bulk_bytes);
    }
}

// ---- Wave 16 Track 8 Tests: i32.ctz short strings, strncmp, strcpy, JSON range/3-needle, entry-cmp, AuxStep ----

test "intrinsic VM equivalence: i32.ctz short strings (0..20B) & page-boundary guard safety" {
    const pages = 4;
    const mem_size = pages * 4096;
    const buf = try tt.allocator.alloc(u8, mem_size);
    defer tt.allocator.free(buf);
    var perm: [pages]u8 = @splat(1);
    perm[2] = 0; // unmapped guard page at 0x2000!

    const ops_strlen = [_]Op{
        opLdrR(.ldr8_r, 9, 0, 8, 0),
        opAddI(8, 8, 1, false),
        opCbnz(9, true, 0x10000),
    };
    const ops_strcmp = [_]Op{
        opLdrW(.ldr8_w, 8, 0, 1, false),
        opLdrW(.ldr8_w, 9, 1, 1, false),
        opCmpR(8, 9, true),
        opBcondX(1, 0x20000),
        opCbnz(8, true, 0x10000),
    };

    // Short strings 0..20B in safe middle of page 1: len >= 4 must use v128.load + i32.ctz!
    for (0..21) |len| {
        @memset(buf, 'a');
        buf[0x1100 + len] = 0;
        var x: [32]u64 = @splat(0);
        x[0] = 0x1100;
        x[8] = 0;
        const r = try VmTest.checkEquivalenceBuf(&ops_strlen, x, @splat(@splat(0)), 0, 10_000, 0, buf, &perm);
        if (len >= 4) try tt.expect(r.simd_loads >= 1);

        // Also strcmp with match and with mismatch at every position 0..len
        @memset(buf, 'a');
        buf[0x1100 + len] = 0;
        buf[0x1400 + len] = 0;
        var xs: [32]u64 = @splat(0);
        xs[0] = 0x1100;
        xs[1] = 0x1400;
        const rs = try VmTest.checkEquivalenceBuf(&ops_strcmp, xs, @splat(@splat(0)), 0, 10_000, 0, buf, &perm);
        if (len >= 4) try tt.expect(rs.simd_loads >= 1);
        if (len > 0) {
            buf[0x1400 + len - 1] = 'z';
            _ = try VmTest.checkEquivalenceBuf(&ops_strcmp, xs, @splat(@splat(0)), 0, 10_000, 0, buf, &perm);
        }
    }

    // Page-boundary safety: start right before unmapped guard page 0x2000!
    // Must NEVER over-read past 0x2000 into unmapped page 2.
    const dists = [_]usize{ 1, 2, 3, 4, 5, 15, 16, 17, 18, 20, 32, 33 };
    for (dists) |dist| {
        @memset(buf, 'k');
        const start = 0x2000 - dist;
        buf[0x1fff] = 0; // NUL at very last valid byte before guard page!
        var x: [32]u64 = @splat(0);
        x[0] = start;
        x[8] = 0;
        _ = try VmTest.checkEquivalenceBuf(&ops_strlen, x, @splat(@splat(0)), 0, 10_000, 0, buf, &perm);
    }
}

test "intrinsic VM equivalence: strncmp (ptr_step & indexed) with NUL, bound, mismatch, guard page" {
    const pages = 6;
    const mem_size = pages * 4096;
    const buf = try tt.allocator.alloc(u8, mem_size);
    defer tt.allocator.free(buf);
    var perm: [pages]u8 = @splat(1);
    perm[4] = 0; // guard page at 0x4000

    // Bounded strncmp (ptr_step): ldrb w8,[x0],#1; ldrb w9,[x1],#1; cmp w8,w9; b.ne exit; cbz w8,exit; subs x2,x2,#1; b.ne loop
    const ops_strncmp = [_]Op{
        opLdrW(.ldr8_w, 8, 0, 1, false),
        opLdrW(.ldr8_w, 9, 1, 1, false),
        opCmpR(8, 9, true),
        opBcondX(1, 0x20000),
        opCbzX(8, true, 0x20000),
        opSubsI(2, 2, 1, false),
        opBcond(1, 0x10000),
    };
    const p = matchStrcmp(&ops_strncmp) orelse return error.TestUnexpectedResult;
    try tt.expect(p.has_ctrl);
    try tt.expectEqual(TermKind.sub_ne, p.ctrl.kind);

    // Zero div/rem check
    {
        var e: MockEmit = .{ .hw_mmu = true, .simd = true };
        const blk: MockBlock = .{ .ninsn = ops_strncmp.len };
        try tt.expect(tryEmitLoopPreheader(&e, &blk, &ops_strncmp));
        try tt.expectEqual(@as(u32, 0), countDivRemOpcodes(e.bytes()).div_u);
        try tt.expectEqual(@as(u32, 0), countDivRemOpcodes(e.bytes()).rem_u);
    }

    // 1. Equal strings, bound hits before NUL
    {
        @memset(buf, 'M');
        buf[0x1000 + 200] = 0;
        buf[0x2000 + 200] = 0;
        var x: [32]u64 = @splat(0);
        x[0] = 0x1000;
        x[1] = 0x2000;
        x[2] = 75;
        const r = try VmTest.checkEquivalenceBuf(&ops_strncmp, x, @splat(@splat(0)), 0, 100_000, 0, buf, &perm);
        try tt.expect(r.simd_loads >= 4);
    }
    // 2. NUL hits before bound
    {
        @memset(buf, 'M');
        buf[0x1000 + 37] = 0;
        buf[0x2000 + 37] = 0;
        var x: [32]u64 = @splat(0);
        x[0] = 0x1000;
        x[1] = 0x2000;
        x[2] = 200;
        const r = try VmTest.checkEquivalenceBuf(&ops_strncmp, x, @splat(@splat(0)), 0, 100_000, 0, buf, &perm);
        try tt.expect(r.simd_loads >= 2);
    }
    // 3. Mismatch at short offsets 0..20 & long offset 63
    for ([_]usize{ 0, 1, 3, 4, 5, 15, 16, 17, 63 }) |pos| {
        @memset(buf, 'M');
        buf[0x2000 + pos] = 'N';
        var x: [32]u64 = @splat(0);
        x[0] = 0x1000;
        x[1] = 0x2000;
        x[2] = 100;
        _ = try VmTest.checkEquivalenceBuf(&ops_strncmp, x, @splat(@splat(0)), 0, 100_000, 0, buf, &perm);
    }
    // 4. Guard page right after string
    {
        @memset(buf, 'Q');
        buf[0x3fff] = 0;
        buf[0x1fff] = 0;
        var x: [32]u64 = @splat(0);
        x[0] = 0x3fd0;
        x[1] = 0x1fd0;
        x[2] = 1000;
        _ = try VmTest.checkEquivalenceBuf(&ops_strncmp, x, @splat(@splat(0)), 0, 100_000, 0, buf, &perm);
    }
}

test "intrinsic VM equivalence: strcpy / stpcpy / bounded strncpy (normal, overlap, RO dst, guard src)" {
    const pages = 8;
    const mem_size = pages * 4096;
    const buf = try tt.allocator.alloc(u8, mem_size);
    defer tt.allocator.free(buf);
    var perm: [pages]u8 = @splat(3);
    perm[5] = 1; // RO page at 0x5000!
    perm[6] = 0; // Unmapped guard page at 0x6000!

    // Unbounded strcpy/stpcpy: ldrb w8,[x1],#1; strb w8,[x0],#1; cbnz w8,loop
    const ops_strcpy = [_]Op{
        opLdrW(.ldr8_w, 8, 1, 1, false),
        opStrW(.str8_w, 8, 0, 1, false),
        opCbnz(8, true, 0x10000),
    };
    // Bounded strncpy-like: ldrb w8,[x1,x2]; strb w8,[x0,x2]; cbz w8,exit; add x2,x2,#1; cmp x2,x3; b.lo loop
    const ops_strncpy = [_]Op{
        opLdrR(.ldr8_r, 8, 1, 2, 0),
        opStrR(.str8_r, 8, 0, 2, 0),
        opCbzX(8, true, 0x20000),
        opAddI(2, 2, 1, false),
        opCmpR(2, 3, false),
        opBcond(3, 0x10000),
    };
    try tt.expect(matchStrcpy(&ops_strcpy) != null);
    const p_n = matchStrcpy(&ops_strncpy) orelse return error.TestUnexpectedResult;
    try tt.expect(p_n.has_ctrl);

    // Zero div/rem check
    for ([_][]const Op{ &ops_strcpy, &ops_strncpy }) |ops_c| {
        var e: MockEmit = .{ .hw_mmu = true, .simd = true };
        const blk: MockBlock = .{ .ninsn = @intCast(ops_c.len) };
        try tt.expect(tryEmitLoopPreheader(&e, &blk, ops_c));
        try tt.expectEqual(@as(u32, 0), countDivRemOpcodes(e.bytes()).div_u);
        try tt.expectEqual(@as(u32, 0), countDivRemOpcodes(e.bytes()).rem_u);
    }

    // 1. Short & long non-overlapping strcpy (0..20, 64, 5000 across page boundary)
    for ([_]usize{ 0, 1, 3, 4, 5, 15, 16, 17, 64, 5000 }) |len| {
        for (0..mem_size) |i| buf[i] = @as(u8, @truncate((i % 251) + 1)); // all non-zero!
        buf[0x1000 + len] = 0;
        var x: [32]u64 = @splat(0);
        x[1] = 0x1000;
        x[0] = 0x2800;
        const r = try VmTest.checkEquivalenceBuf(&ops_strcpy, x, @splat(@splat(0)), 0, 1_000_000, 0, buf, &perm);
        if (len >= 4) {
            try tt.expect(r.simd_loads >= 1);
            try tt.expect(r.bulk_copies >= 1);
        }
    }

    // 2. Overlapping dst > src (dst = src + 3): must fall back with 0 bulk copies and exact byte parity!
    {
        for (0..mem_size) |i| buf[i] = @as(u8, @truncate((i % 200) + 1));
        buf[0x1000 + 120] = 0;
        var x: [32]u64 = @splat(0);
        x[1] = 0x1000;
        x[0] = 0x1003;
        const r = try VmTest.checkEquivalenceBuf(&ops_strcpy, x, @splat(@splat(0)), 0, 1000, 0, buf, &perm);
        try tt.expectEqual(@as(u32, 0), r.bulk_copies);
    }

    // 3. RO destination page at 0x5000: must stop cleanly at page boundary before writing RO page!
    {
        for (0..mem_size) |i| buf[i] = @as(u8, @truncate((i % 200) + 1));
        buf[0x1000 + 400] = 0;
        var x: [32]u64 = @splat(0);
        x[1] = 0x1000;
        x[0] = 0x4fc0; // 64 bytes writable before RO page 0x5000
        _ = try VmTest.checkEquivalenceBuf(&ops_strcpy, x, @splat(@splat(0)), 0, 100_000, 0, buf, &perm);
    }

    // 4. Bounded strncpy: both NUL-terminated and bound-terminated!
    {
        for (0..mem_size) |i| buf[i] = @as(u8, @truncate((i % 200) + 1));
        buf[0x1000 + 120] = 0;
        var x: [32]u64 = @splat(0);
        x[1] = 0x1000;
        x[0] = 0x3000;
        x[2] = 0;
        x[3] = 50; // hits bound before NUL
        const r = try VmTest.checkEquivalenceBuf(&ops_strncpy, x, @splat(@splat(0)), 0, 100_000, 0, buf, &perm);
        try tt.expect(r.bulk_copies >= 1);
        x[3] = 200; // hits NUL before bound
        _ = try VmTest.checkEquivalenceBuf(&ops_strncpy, x, @splat(@splat(0)), 0, 100_000, 0, buf, &perm);
    }
}

test "intrinsic VM equivalence: byte-range scans (isdigit, JSON 3-needle) & printf_core entry-cmp strchr" {
    const pages = 4;
    const mem_size = pages * 4096;
    const buf = try tt.allocator.alloc(u8, mem_size);
    defer tt.allocator.free(buf);
    var perm: [pages]u8 = @splat(1);
    perm[3] = 0; // guard page at 0x3000

    // 1. Bounded isdigit scan: ldrb w12,[x10,x11]; sub w12,w12,#0x30; cmp w12,#9; b.hi exit; add x11,x11,#1; cmp x11,x9; b.lo loop
    const ops_isdigit = [_]Op{
        opLdrR(.ldr8_r, 12, 10, 11, 0),
        opAddI(12, 12, -0x30, true),
        opCmpI(12, 9, true),
        opBcondX(8, 0x20000), // b.hi exit
        opAddI(11, 11, 1, false),
        opCmpR(11, 9, false),
        opBcond(3, 0x10000), // b.lo loop
    };
    try tt.expect(matchMemchr(&ops_isdigit) != null);
    for ([_]u8{ 0x00, 0x2f, '0', '5', '9', 0x3a, 0x7f, 0x80, 0xff }) |stop_byte| {
        @memset(buf, '7');
        buf[0x1000 + 45] = stop_byte;
        var x: [32]u64 = @splat(0);
        x[10] = 0x1000;
        x[11] = 0;
        x[9] = 100;
        const r = try VmTest.checkEquivalenceBuf(&ops_isdigit, x, @splat(@splat(0)), 0, 100_000, 0, buf, &perm);
        try tt.expect(r.simd_loads >= 2);
    }

    // 2. JSON 3-needle string scan: stop on '"'(0x22), <= 0x1f, or '\\'(0x5c)
    const ops_json_str = [_]Op{
        opLdrW(.ldr8_w, 14, 9, 1, false),
        opCmpI(14, 0x22, true),
        opBcondX(0, 0x20000), // b.eq exit
        opCmpI(14, 0x1f, true),
        opBcondX(9, 0x20000), // b.ls exit
        opCmpI(14, 0x5c, true),
        opBcond(1, 0x10000), // b.ne loop
    };
    const pj = matchStrlen(&ops_json_str) orelse return error.TestUnexpectedResult;
    try tt.expect(pj.has_needle2 and pj.has_needle3);
    for ([_]u8{ 0x00, 0x0a, 0x1f, '"', '\\' }) |stop_b| {
        @memset(buf, 'A');
        buf[0x1000 + 30] = 0x20; // space is NOT a stop char!
        buf[0x1000 + 31] = 0x80; // high UTF-8 byte is NOT a stop char!
        buf[0x1000 + 32] = 0xff; // 0xff is NOT a stop char!
        buf[0x1000 + 53] = stop_b;
        var x: [32]u64 = @splat(0);
        x[9] = 0x1000;
        const r = try VmTest.checkEquivalenceBuf(&ops_json_str, x, @splat(@splat(0)), 0, 100_000, 0, buf, &perm);
        try tt.expect(r.simd_loads >= 3);
    }

    // 3. printf_core entry-cmp strchr: cmp w8,#0x25; b.eq exit; ldrb w8,[x25,#1]!; cbnz w8,loop
    const ops_printf = [_]Op{
        opCmpI(8, 0x25, true),
        opBcondX(0, 0x20000), // b.eq exit
        opLdrW(.ldr8_w, 8, 25, 1, true),
        opCbnz(8, true, 0x10000),
    };
    const pp = matchStrlen(&ops_printf) orelse return error.TestUnexpectedResult;
    try tt.expect(pp.entry_guard.present);
    try tt.expectEqual(@as(u8, 0x25), pp.entry_guard.imm);

    // 3a. Initial w8 == '%' -> must skip SIMD (0 loads) and exit immediately!
    {
        @memset(buf, 'x');
        buf[0x1000 + 80] = 0;
        var x: [32]u64 = @splat(0);
        x[25] = 0x1000;
        x[8] = '%';
        const r = try VmTest.checkEquivalenceBuf(&ops_printf, x, @splat(@splat(0)), 0, 100_000, 0, buf, &perm);
        try tt.expectEqual(@as(u32, 0), r.simd_loads);
    }
    // 3b. Initial w8 == 'a', '%' at +67 -> SIMD scan accelerates!
    {
        @memset(buf, 'x');
        buf[0x1000 + 67] = '%';
        buf[0x1000 + 90] = 0;
        var x: [32]u64 = @splat(0);
        x[25] = 0x1000;
        x[8] = 'a';
        const r = try VmTest.checkEquivalenceBuf(&ops_printf, x, @splat(@splat(0)), 0, 100_000, 0, buf, &perm);
        try tt.expect(r.simd_loads >= 4);
    }
    // 3c. Initial w8 == 'a', NUL at +23 before '%' -> exact stop on NUL!
    {
        @memset(buf, 'x');
        buf[0x1000 + 23] = 0;
        buf[0x1000 + 40] = '%';
        var x: [32]u64 = @splat(0);
        x[25] = 0x1000;
        x[8] = 'a';
        const r = try VmTest.checkEquivalenceBuf(&ops_printf, x, @splat(@splat(0)), 0, 100_000, 0, buf, &perm);
        try tt.expect(r.simd_loads >= 1);
    }

    // Zero div/rem check across all 3 new scan patterns
    for ([_][]const Op{ &ops_isdigit, &ops_json_str, &ops_printf }) |ops_c| {
        var e: MockEmit = .{ .hw_mmu = true, .simd = true };
        const blk: MockBlock = .{ .ninsn = @intCast(ops_c.len) };
        try tt.expect(tryEmitLoopPreheader(&e, &blk, ops_c));
        try tt.expectEqual(@as(u32, 0), countDivRemOpcodes(e.bytes()).div_u);
        try tt.expectEqual(@as(u32, 0), countDivRemOpcodes(e.bytes()).rem_u);
    }
}

test "intrinsic VM equivalence: broadened memcpy/memset (.mov, non-in-place add_i, companion AuxStep)" {
    const pages = 6;
    const perm: [pages]u8 = @splat(3);

    // Non-in-place add + mov + companion AuxStep counter!
    const ops_mc_aux = [_]Op{
        opLdrI(.ldr8_i, 12, 10, 0),
        opAddI(14, 10, 1, false),
        .{ .h = .mov, .a = 10, .b = 14, .imm = std.math.maxInt(u64) },
        opStrW(.str8_w, 12, 9, 1, false),
        opAddI(15, 15, 1, false), // companion AuxStep!
        opSubsI(8, 8, 1, false),
        opBcond(1, 0x10000),
    };
    const p = matchMemcpy(&ops_mc_aux) orelse return error.TestUnexpectedResult;
    try tt.expect(p.aux.present);
    try tt.expectEqual(@as(u8, 15), p.aux.reg);
    try tt.expectEqual(@as(i64, 1), p.aux.step);

    var x: [32]u64 = @splat(0);
    x[10] = 0x1000;
    x[9] = 0x3000;
    x[8] = 250;
    x[15] = 1000;
    const r = try VmTest.checkEquivalence(&ops_mc_aux, x, @splat(@splat(0)), 0, 100_000, 0, pages, &perm, 980);
    try tt.expectEqual(@as(u32, 1), r.bulk_copies);
    try tt.expectEqual(@as(u64, 249), r.bulk_bytes);
}
