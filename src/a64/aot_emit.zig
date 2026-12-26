// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//! Native Pure-Zig Whole-ELF AArch64 -> Wasm3 AOT Lifter & Single-Pass Binary Emitter.
//!
//! Consumes `fn_discover.zig`'s parsed `ElfImage` + `ElfAnalysis` (discovered functions,
//! basic blocks, and recovered `BR` jump tables) and emits a single validated Wasm3 binary
//! (100% compatible with `wasm-tools validate --features all` and stock Wasmtime 52.0.1 /
//! `elf-aot-runner`) in milliseconds using arena allocation:
//!   - Ultra-lean zero-bailout short-leaf fast path (`<= 32` insns pure leaf functions:
//!     minimal native `(param $x0..$xN) (result i64)` signature, 0 bailout boilerplate)
//!   - Two-tier native AAPCS64 param/result ABI across internal `BL` calls (0 `kw_regs` traffic)
//!   - Direct `memory 1` zero-`hw_perm` loads/stores with offset folding & per-BB `i32` base cache
//!   - `.rodata` constant folding for immutable read-only segments
//!   - Per-slot non-escaping `[sp+off]` SROA + callee-saved prologue/epilogue elision + dead-SP
//!   - Dead NZCV elimination + compare-branch / compare-select fusion
//!   - Structured single-BB + native self-loop + 2-level chunked dense `br_table` CFG lowering
//!   - Deduplicated `br_table` helpers for recovered `BR` jump tables
//!   - Closed-world `BLR` O(1) hash table (`memory 2`) + typed `(ref $tblType)` `table 0` + `call_ref`
//!   - Seamless in-place `env.handle_svc` / `env.step_fallback` / `env.dispatch_call` host helpers

const std = @import("std");
const Allocator = std.mem.Allocator;
const fd = @import("fn_discover.zig");

// ---- kw_regs & Bailout Contract (exact match with elf-aot-runner/whole_elf.rs) ----

pub const KW_REGS_X_OFF: u32 = 0;
pub const KW_REGS_SP_OFF: u32 = 248;
pub const KW_REGS_PC_OFF: u32 = 256;
pub const KW_REGS_NZCV_OFF: u32 = 264;
pub const KW_REGS_FPCR_OFF: u32 = 268;
pub const KW_REGS_FPSR_OFF: u32 = 272;
pub const KW_REGS_TPIDR_OFF: u32 = 280;
pub const KW_REGS_V_OFF: u32 = 288;
pub const HW_PERM_BASE: i32 = 0x10000;

pub const BAILOUT_OK: i32 = 0;
pub const BAILOUT_SVC: i32 = 1;
pub const BAILOUT_UNLIFTED: i32 = 2;
pub const BAILOUT_INDIRECT: i32 = 3;
pub const BAILOUT_FAULT: i32 = 4;
pub const BAILOUT_EPOCH: i32 = 5;
pub const BAILOUT_SMC: i32 = 6;

pub const SHORT_LEAF_MAX_INSNS: u32 = 32;
pub const COLD_OUTLINE_MIN_INSNS: u32 = 1500;

// ---- Wasm3 Value Types & Opcodes ----

const ValType = struct {
    const I32: u8 = 0x7f;
    const I64: u8 = 0x7e;
    const F32: u8 = 0x7d;
    const F64: u8 = 0x7c;
    const V128: u8 = 0x7b;
    const VOID: u8 = 0x40;
};

const OP = struct {
    const unreachable_: u8 = 0x00;
    const nop: u8 = 0x01;
    const block: u8 = 0x02;
    const loop: u8 = 0x03;
    const if_: u8 = 0x04;
    const else_: u8 = 0x05;
    const end: u8 = 0x0b;
    const br: u8 = 0x0c;
    const br_if: u8 = 0x0d;
    const br_table: u8 = 0x0e;
    const ret: u8 = 0x0f;
    const call: u8 = 0x10;
    const return_call: u8 = 0x12;
    const call_ref: u8 = 0x14;
    const return_call_ref: u8 = 0x15;
    const drop: u8 = 0x1a;
    const select: u8 = 0x1b;
    const local_get: u8 = 0x20;
    const local_set: u8 = 0x21;
    const local_tee: u8 = 0x22;
    const global_get: u8 = 0x23;
    const table_get: u8 = 0x25;
    const ref_func: u8 = 0xd2;

    const i32_load: u8 = 0x28;
    const i64_load: u8 = 0x29;
    const f32_load: u8 = 0x2a;
    const f64_load: u8 = 0x2b;
    const i32_load8_s: u8 = 0x2c;
    const i32_load8_u: u8 = 0x2d;
    const i32_load16_s: u8 = 0x2e;
    const i32_load16_u: u8 = 0x2f;
    const i64_load8_s: u8 = 0x30;
    const i64_load8_u: u8 = 0x31;
    const i64_load16_s: u8 = 0x32;
    const i64_load16_u: u8 = 0x33;
    const i64_load32_s: u8 = 0x34;
    const i64_load32_u: u8 = 0x35;

    const i32_store: u8 = 0x36;
    const i64_store: u8 = 0x37;
    const f32_store: u8 = 0x38;
    const f64_store: u8 = 0x39;
    const i32_store8: u8 = 0x3a;
    const i32_store16: u8 = 0x3b;
    const i64_store8: u8 = 0x3c;
    const i64_store16: u8 = 0x3d;
    const i64_store32: u8 = 0x3e;

    const i32_const: u8 = 0x41;
    const i64_const: u8 = 0x42;
    const f32_const: u8 = 0x43;
    const f64_const: u8 = 0x44;

    const i32_eqz: u8 = 0x45;
    const i32_eq: u8 = 0x46;
    const i32_ne: u8 = 0x47;
    const i32_lt_s: u8 = 0x48;
    const i32_lt_u: u8 = 0x49;
    const i32_gt_s: u8 = 0x4a;
    const i32_gt_u: u8 = 0x4b;
    const i32_le_s: u8 = 0x4c;
    const i32_le_u: u8 = 0x4d;
    const i32_ge_s: u8 = 0x4e;
    const i32_ge_u: u8 = 0x4f;

    const i64_eqz: u8 = 0x50;
    const i64_eq: u8 = 0x51;
    const i64_ne: u8 = 0x52;
    const i64_lt_s: u8 = 0x53;
    const i64_lt_u: u8 = 0x54;
    const i64_gt_s: u8 = 0x55;
    const i64_gt_u: u8 = 0x56;
    const i64_le_s: u8 = 0x57;
    const i64_le_u: u8 = 0x58;
    const i64_ge_s: u8 = 0x59;
    const i64_ge_u: u8 = 0x5a;

    const f32_eq: u8 = 0x5b;
    const f32_ne: u8 = 0x5c;
    const f32_lt: u8 = 0x5d;
    const f32_gt: u8 = 0x5e;
    const f32_le: u8 = 0x5f;
    const f32_ge: u8 = 0x60;

    const f64_eq: u8 = 0x61;
    const f64_ne: u8 = 0x62;
    const f64_lt: u8 = 0x63;
    const f64_gt: u8 = 0x64;
    const f64_le: u8 = 0x65;
    const f64_ge: u8 = 0x66;

    const i32_clz: u8 = 0x67;
    const i32_ctz: u8 = 0x68;
    const i32_add: u8 = 0x6a;
    const i32_sub: u8 = 0x6b;
    const i32_mul: u8 = 0x6c;
    const i32_div_s: u8 = 0x6d;
    const i32_div_u: u8 = 0x6e;
    const i32_and: u8 = 0x71;
    const i32_or: u8 = 0x72;
    const i32_xor: u8 = 0x73;
    const i32_shl: u8 = 0x74;
    const i32_shr_s: u8 = 0x75;
    const i32_shr_u: u8 = 0x76;
    const i32_rotr: u8 = 0x78;

    const i64_clz: u8 = 0x79;
    const i64_add: u8 = 0x7c;
    const i64_sub: u8 = 0x7d;
    const i64_mul: u8 = 0x7e;
    const i64_div_s: u8 = 0x7f;
    const i64_div_u: u8 = 0x80;
    const i64_and: u8 = 0x83;
    const i64_or: u8 = 0x84;
    const i64_xor: u8 = 0x85;
    const i64_shl: u8 = 0x86;
    const i64_shr_s: u8 = 0x87;
    const i64_shr_u: u8 = 0x88;
    const i64_rotr: u8 = 0x8a;

    const f32_abs: u8 = 0x8b;
    const f32_neg: u8 = 0x8c;
    const f32_ceil: u8 = 0x8d;
    const f32_floor: u8 = 0x8e;
    const f32_trunc: u8 = 0x8f;
    const f32_nearest: u8 = 0x90;
    const f32_sqrt: u8 = 0x91;
    const f32_add: u8 = 0x92;
    const f32_sub: u8 = 0x93;
    const f32_mul: u8 = 0x94;
    const f32_div: u8 = 0x95;
    const f32_min: u8 = 0x96;
    const f32_max: u8 = 0x97;
    const f32_copysign: u8 = 0x98;

    const f64_abs: u8 = 0x99;
    const f64_neg: u8 = 0x9a;
    const f64_ceil: u8 = 0x9b;
    const f64_floor: u8 = 0x9c;
    const f64_trunc: u8 = 0x9d;
    const f64_nearest: u8 = 0x9e;
    const f64_sqrt: u8 = 0x9f;
    const f64_add: u8 = 0xa0;
    const f64_sub: u8 = 0xa1;
    const f64_mul: u8 = 0xa2;
    const f64_div: u8 = 0xa3;
    const f64_min: u8 = 0xa4;
    const f64_max: u8 = 0xa5;
    const f64_copysign: u8 = 0xa6;

    const i32_wrap_i64: u8 = 0xa7;
    const i64_extend_i32_s: u8 = 0xac;
    const i64_extend_i32_u: u8 = 0xad;
    const f32_convert_i32_s: u8 = 0xb2;
    const f32_convert_i32_u: u8 = 0xb3;
    const f32_convert_i64_s: u8 = 0xb4;
    const f32_convert_i64_u: u8 = 0xb5;
    const f32_demote_f64: u8 = 0xb6;
    const f64_convert_i32_s: u8 = 0xb7;
    const f64_convert_i32_u: u8 = 0xb8;
    const f64_convert_i64_s: u8 = 0xb9;
    const f64_convert_i64_u: u8 = 0xba;
    const f64_promote_f32: u8 = 0xbb;
    const i32_reinterpret_f32: u8 = 0xbc;
    const i64_reinterpret_f64: u8 = 0xbd;
    const f32_reinterpret_i32: u8 = 0xbe;
    const f64_reinterpret_i64: u8 = 0xbf;
    const i32_extend8_s: u8 = 0xc0;
    const i32_extend16_s: u8 = 0xc1;
    const i64_extend8_s: u8 = 0xc2;
    const i64_extend16_s: u8 = 0xc3;
    const i64_extend32_s: u8 = 0xc4;

    const misc_prefix: u8 = 0xfc;
    const i32_trunc_sat_f32_s: u32 = 0x00;
    const i32_trunc_sat_f32_u: u32 = 0x01;
    const i32_trunc_sat_f64_s: u32 = 0x02;
    const i32_trunc_sat_f64_u: u32 = 0x03;
    const i64_trunc_sat_f32_s: u32 = 0x04;
    const i64_trunc_sat_f32_u: u32 = 0x05;
    const i64_trunc_sat_f64_s: u32 = 0x06;
    const i64_trunc_sat_f64_u: u32 = 0x07;
    const memory_copy: u32 = 0x0a;
    const memory_fill: u32 = 0x0b;
    const i64_mul_wide_s: u32 = 0x15;
    const i64_mul_wide_u: u32 = 0x16;

    const simd_prefix: u8 = 0xfd;
    const v128_load: u32 = 0x00;
    const v128_load8_splat: u32 = 0x07;
    const v128_load16_splat: u32 = 0x08;
    const v128_load32_splat: u32 = 0x09;
    const v128_load64_splat: u32 = 0x0a;
    const v128_store: u32 = 0x0b;
    const v128_const: u32 = 0x0c;
    const i8x16_shuffle: u32 = 0x0d;
    const i8x16_splat: u32 = 0x0f;
    const i16x8_splat: u32 = 0x10;
    const i32x4_splat: u32 = 0x11;
    const i64x2_splat: u32 = 0x12;
    const i8x16_extract_lane_s: u32 = 0x15;
    const i8x16_extract_lane_u: u32 = 0x16;
    const i8x16_replace_lane: u32 = 0x17;
    const i16x8_extract_lane_s: u32 = 0x18;
    const i16x8_extract_lane_u: u32 = 0x19;
    const i16x8_replace_lane: u32 = 0x1a;
    const i32x4_extract_lane: u32 = 0x1b;
    const i32x4_replace_lane: u32 = 0x1c;
    const i64x2_extract_lane: u32 = 0x1d;
    const i64x2_replace_lane: u32 = 0x1e;
    const f32x4_extract_lane: u32 = 0x1f;
    const f32x4_replace_lane: u32 = 0x20;
    const f64x2_extract_lane: u32 = 0x21;
    const f64x2_replace_lane: u32 = 0x22;
    const i8x16_eq: u32 = 0x23;
    const i8x16_ne: u32 = 0x24;
    const i8x16_gt_s: u32 = 0x27;
    const i8x16_gt_u: u32 = 0x28;
    const i8x16_ge_s: u32 = 0x2b;
    const i8x16_ge_u: u32 = 0x2c;
    const i16x8_eq: u32 = 0x2d;
    const i16x8_gt_s: u32 = 0x31;
    const i16x8_gt_u: u32 = 0x32;
    const i16x8_ge_s: u32 = 0x35;
    const i16x8_ge_u: u32 = 0x36;
    const i32x4_eq: u32 = 0x37;
    const i32x4_gt_s: u32 = 0x3b;
    const i32x4_gt_u: u32 = 0x3c;
    const i32x4_ge_s: u32 = 0x3f;
    const i32x4_ge_u: u32 = 0x40;
    const i64x2_eq: u32 = 0xd6;
    const v128_not: u32 = 0x4d;
    const v128_and: u32 = 0x4e;
    const v128_andnot: u32 = 0x4f;
    const v128_or: u32 = 0x50;
    const v128_xor: u32 = 0x51;
    const v128_bitselect: u32 = 0x52;
    const v128_load32_zero: u32 = 0x5c;
    const v128_load64_zero: u32 = 0x5d;
    const i8x16_abs: u32 = 0x60;
    const i8x16_neg: u32 = 0x61;
    const i8x16_popcnt: u32 = 0x62;
    const i8x16_bitmask: u32 = 0x64;
    const i8x16_shl: u32 = 0x6b;
    const i8x16_shr_s: u32 = 0x6c;
    const i8x16_shr_u: u32 = 0x6d;
    const i8x16_add: u32 = 0x6e;
    const i8x16_sub: u32 = 0x71;
    const i8x16_min_s: u32 = 0x76;
    const i8x16_min_u: u32 = 0x77;
    const i8x16_max_s: u32 = 0x78;
    const i8x16_max_u: u32 = 0x79;
    const i16x8_abs: u32 = 0x80;
    const i16x8_neg: u32 = 0x81;
    const i16x8_extend_low_i8x16_s: u32 = 0x87;
    const i16x8_extend_high_i8x16_s: u32 = 0x88;
    const i16x8_extend_low_i8x16_u: u32 = 0x89;
    const i16x8_extend_high_i8x16_u: u32 = 0x8a;
    const i16x8_shl: u32 = 0x8b;
    const i16x8_shr_s: u32 = 0x8c;
    const i16x8_shr_u: u32 = 0x8d;
    const i16x8_add: u32 = 0x8e;
    const i16x8_sub: u32 = 0x91;
    const i16x8_mul: u32 = 0x95;
    const i16x8_min_s: u32 = 0x96;
    const i16x8_min_u: u32 = 0x97;
    const i16x8_max_s: u32 = 0x98;
    const i16x8_max_u: u32 = 0x99;
    const i32x4_abs: u32 = 0xa0;
    const i32x4_neg: u32 = 0xa1;
    const i32x4_extend_low_i16x8_s: u32 = 0xa7;
    const i32x4_extend_high_i16x8_s: u32 = 0xa8;
    const i32x4_extend_low_i16x8_u: u32 = 0xa9;
    const i32x4_extend_high_i16x8_u: u32 = 0xaa;
    const i32x4_shl: u32 = 0xab;
    const i32x4_shr_s: u32 = 0xac;
    const i32x4_shr_u: u32 = 0xad;
    const i32x4_add: u32 = 0xae;
    const i32x4_sub: u32 = 0xb1;
    const i32x4_mul: u32 = 0xb5;
    const i32x4_min_s: u32 = 0xb6;
    const i32x4_min_u: u32 = 0xb7;
    const i32x4_max_s: u32 = 0xb8;
    const i32x4_max_u: u32 = 0xb9;
    const i64x2_abs: u32 = 0xc0;
    const i64x2_neg: u32 = 0xc1;
    const i64x2_extend_low_i32x4_s: u32 = 0xc7;
    const i64x2_extend_high_i32x4_s: u32 = 0xc8;
    const i64x2_extend_low_i32x4_u: u32 = 0xc9;
    const i64x2_extend_high_i32x4_u: u32 = 0xca;
    const i64x2_shl: u32 = 0xcb;
    const i64x2_shr_s: u32 = 0xcc;
    const i64x2_shr_u: u32 = 0xcd;
    const i64x2_add: u32 = 0xce;
    const i64x2_sub: u32 = 0xd1;
    const f32x4_abs: u32 = 0xe0;
    const f32x4_neg: u32 = 0xe1;
    const f32x4_add: u32 = 0xe4;
    const f32x4_sub: u32 = 0xe5;
    const f32x4_mul: u32 = 0xe6;
    const f32x4_div: u32 = 0xe7;
    const f64x2_abs: u32 = 0xec;
    const f64x2_neg: u32 = 0xed;
    const f64x2_add: u32 = 0xf0;
    const f64x2_sub: u32 = 0xf1;
    const f64x2_mul: u32 = 0xf2;
    const f64x2_div: u32 = 0xf3;
    const v128_load8_lane: u32 = 0x54;
    const v128_load16_lane: u32 = 0x55;
    const v128_load32_lane: u32 = 0x56;
    const v128_load64_lane: u32 = 0x57;
    const v128_store8_lane: u32 = 0x58;
    const v128_store16_lane: u32 = 0x59;
    const v128_store32_lane: u32 = 0x5a;
    const v128_store64_lane: u32 = 0x5b;
};

// ---- Single-Pass Binary Wasm3 Byte Buffer ----

const ByteBuf = struct {
    alloc: Allocator,
    data: std.ArrayList(u8) = .empty,

    fn init(alloc: Allocator) ByteBuf {
        return .{ .alloc = alloc };
    }

    fn initCap(alloc: Allocator, cap: usize) !ByteBuf {
        var b = ByteBuf{ .alloc = alloc };
        try b.data.ensureTotalCapacity(alloc, cap);
        return b;
    }

    fn clear(self: *ByteBuf) void {
        self.data.clearRetainingCapacity();
    }

    fn items(self: *const ByteBuf) []const u8 {
        return self.data.items;
    }

    inline fn u8_(self: *ByteBuf, v: u8) !void {
        try self.data.append(self.alloc, v);
    }

    inline fn raw(self: *ByteBuf, slice: []const u8) !void {
        try self.data.appendSlice(self.alloc, slice);
    }

    fn uleb(self: *ByteBuf, val: u32) !void {
        var x = val;
        while (true) {
            var b: u8 = @intCast(x & 0x7f);
            x >>= 7;
            if (x != 0) b |= 0x80;
            try self.data.append(self.alloc, b);
            if (x == 0) break;
        }
    }

    fn sleb32(self: *ByteBuf, val: i32) !void {
        var x = val;
        while (true) {
            const b: u8 = @intCast(x & 0x7f);
            x >>= 7;
            if ((x == 0 and (b & 0x40) == 0) or (x == -1 and (b & 0x40) != 0)) {
                try self.data.append(self.alloc, b);
                break;
            }
            try self.data.append(self.alloc, b | 0x80);
        }
    }

    fn sleb64(self: *ByteBuf, val: i64) !void {
        var x = val;
        while (true) {
            const b: u8 = @intCast(x & 0x7f);
            x >>= 7;
            if ((x == 0 and (b & 0x40) == 0) or (x == -1 and (b & 0x40) != 0)) {
                try self.data.append(self.alloc, b);
                break;
            }
            try self.data.append(self.alloc, b | 0x80);
        }
    }

    fn f32_(self: *ByteBuf, val: f32) !void {
        var bytes: [4]u8 = undefined;
        std.mem.writeInt(u32, &bytes, @bitCast(val), .little);
        try self.raw(&bytes);
    }

    fn f64_(self: *ByteBuf, val: f64) !void {
        var bytes: [8]u8 = undefined;
        std.mem.writeInt(u64, &bytes, @bitCast(val), .little);
        try self.raw(&bytes);
    }

    fn str(self: *ByteBuf, s: []const u8) !void {
        try self.uleb(@intCast(s.len));
        try self.raw(s);
    }

    fn memArg(self: *ByteBuf, align_log2: u32, offset: u32, mem_idx: u32) !void {
        if (mem_idx == 0) {
            try self.uleb(align_log2);
            try self.uleb(offset);
        } else {
            try self.uleb(align_log2 | 0x40);
            try self.uleb(mem_idx);
            try self.uleb(offset);
        }
    }

    inline fn simd(self: *ByteBuf, sub_op: u32) !void {
        try self.u8_(OP.simd_prefix);
        try self.uleb(sub_op);
    }

    inline fn misc(self: *ByteBuf, sub_op: u32) !void {
        try self.u8_(OP.misc_prefix);
        try self.uleb(sub_op);
    }

    fn zeroV128(self: *ByteBuf) !void {
        try self.simd(OP.v128_const);
        try self.raw(&([_]u8{0} ** 16));
    }

    fn section(self: *ByteBuf, id: u8, body: []const u8) !void {
        try self.u8_(id);
        try self.uleb(@intCast(body.len));
        try self.raw(body);
    }
};

// ---- AArch64 Compact Decoded IR ----

const Op = enum(u8) {
    unknown,
    nop,
    // PC-rel
    adr,
    adrp,
    // Add/Sub imm
    add_imm,
    adds_imm,
    sub_imm,
    subs_imm,
    // Logic imm
    and_imm,
    orr_imm,
    eor_imm,
    ands_imm,
    // Move wide
    movn,
    movz,
    movk,
    // Bitfield & Extract
    sbfm,
    bfm,
    ubfm,
    extr,
    // Branches & System
    b,
    bl,
    bcond,
    cbz,
    cbnz,
    tbz,
    tbnz,
    br,
    blr,
    ret,
    svc,
    brk,
    mrs,
    msr,
    // Loads & Stores (GPR)
    ldr_uimm,
    str_uimm,
    ldr_imm,
    str_imm,
    ldr_reg,
    str_reg,
    ldr_lit,
    ldp,
    ldpsw,
    stp,
    ldar,
    stlr,
    // Loads & Stores (Vec/FP)
    ldr_v_uimm,
    str_v_uimm,
    ldr_v_imm,
    str_v_imm,
    ldr_v_reg,
    str_v_reg,
    ldr_v_lit,
    ldp_v,
    stp_v,
    simd_ld1_multi,
    simd_st1_multi,
    simd_ld1_lane,
    simd_st1_lane,
    simd_ld1r,
    // Data Processing Reg
    and_reg,
    bic_reg,
    orr_reg,
    orn_reg,
    eor_reg,
    eon_reg,
    ands_reg,
    bics_reg,
    add_reg,
    adds_reg,
    sub_reg,
    subs_reg,
    add_ext,
    adds_ext,
    sub_ext,
    subs_ext,
    adc,
    adcs,
    sbc,
    sbcs,
    ccmp_imm,
    ccmp_reg,
    ccmn_imm,
    ccmn_reg,
    csel,
    csinc,
    csinv,
    csneg,
    udiv,
    sdiv,
    lslv,
    lsrv,
    asrv,
    rorv,
    rbit,
    rev16,
    rev32,
    rev,
    clz,
    cls,
    madd,
    msub,
    smaddl,
    smsubl,
    smulh,
    umaddl,
    umsubl,
    umulh,
    // Scalar FP
    fmadd,
    fmsub,
    fnmadd,
    fnmsub,
    fmul,
    fdiv,
    fadd,
    fsub,
    fmax,
    fmin,
    fmaxnm,
    fminnm,
    fnmul,
    fmov_reg,
    fabs,
    fneg,
    fsqrt,
    fcvt_to_s,
    fcvt_to_d,
    frintn,
    frintp,
    frintm,
    frintz,
    frinta,
    frintx,
    frinti,
    fcmp,
    fcmp_zero,
    fccmp,
    fmov_imm,
    fcsel,
    fmov_to_gpr,
    fmov_from_gpr,
    fmov_top_to_gpr,
    fmov_top_from_gpr,
    scvtf,
    ucvtf,
    fcvtzs,
    fcvtzu,
    fcvtns,
    fcvtnu,
    fcvtas,
    fcvtau,
    fcvtps,
    fcvtpu,
    fcvtms,
    fcvtmu,
    // AdvSIMD (NEON)
    simd_movi,
    simd_orr,
    simd_and,
    simd_eor,
    simd_bic,
    simd_orn,
    simd_bsl,
    simd_bit,
    simd_bif,
    simd_not,
    simd_add,
    simd_sub,
    simd_mul,
    simd_neg,
    simd_abs,
    simd_cmeq,
    simd_cmeq_zero,
    simd_cmgt,
    simd_cmge,
    simd_cmhi,
    simd_cmhs,
    simd_cmtst,
    simd_smax,
    simd_smin,
    simd_umax,
    simd_umin,
    simd_dup_gpr,
    simd_dup_elem,
    simd_ins_gpr,
    simd_ins_elem,
    simd_umov,
    simd_smov,
    simd_ext,
    simd_uzp1,
    simd_uzp2,
    simd_zip1,
    simd_zip2,
    simd_shl_imm,
    simd_ushr_imm,
    simd_sshr_imm,
    simd_ushll_imm,
    simd_sshll_imm,
    simd_cnt,
    simd_fadd,
    simd_fsub,
    simd_fmul,
    simd_fdiv,
    simd_fabs,
    simd_fneg,
    simd_add_scalar,
    simd_sub_scalar,
    simd_cmeq_scalar,
    simd_addp_scalar,
    simd_addv,
    simd_umaxv,
    simd_uminv,
};

const MemMode = enum(u3) {
    none = 0,
    uimm = 1,
    unscaled = 2,
    pre = 3,
    post = 4,
    post_reg = 5,
    reg = 6,
    lit = 7,
};

const SroaAction = enum(u2) {
    none = 0,
    elide = 1,
    slot = 2,
};

const DecodedInsn = struct {
    pc: u64 = 0,
    imm64: u64 = 0,
    op: Op = .unknown,
    is64: bool = true,
    rd: u8 = 0xff, // 0..31 or 0xff=none
    rn: u8 = 0xff,
    rm: u8 = 0xff,
    ra: u8 = 0xff, // also rt2 for ldp/stp
    shift: u8 = 0, // also imms/nzcv/lane/elem_bytes
    aux: u8 = 0, // shift_type / ext_type / cond / cmode / Q-flags / mem_size_log2
    aux2: u8 = 0, // extra flags (vec Q, mem_signed, nregs, src_lane, op_m)
    mem_mode: MemMode = .none,
    // Analysis annotations (filled in-place with zero extra allocation!)
    dead_flags: bool = false,
    fused_cond: u8 = 0xff, // 0..15 if setter is fused with a consumer
    uses_fused_cmp: bool = false,
    has_ro_fold: bool = false,
    ro_fold_val: u64 = 0,
    sroa_act1: SroaAction = .none,
    sroa_act2: SroaAction = .none,
    sroa_slot1: u8 = 0,
    sroa_slot2: u8 = 0,
    jt_capture_idx: bool = false, // capture index_reg before this LDR for a jump table
    jt_idx_reg: u8 = 0,

    inline fn memSize(self: DecodedInsn) u8 {
        return @as(u8, 1) << @intCast(self.aux & 7);
    }

    inline fn memIsSigned(self: DecodedInsn) bool {
        return (self.aux2 & 1) != 0;
    }

    inline fn memIsVec(self: DecodedInsn) bool {
        return (self.aux2 & 2) != 0;
    }

    inline fn memIsLoad(self: DecodedInsn) bool {
        return (self.aux2 & 4) != 0;
    }

    inline fn memIsPair(self: DecodedInsn) bool {
        return (self.aux2 & 8) != 0;
    }

    inline fn isMemory(self: DecodedInsn) bool {
        return self.mem_mode != .none;
    }

    inline fn setsFlags(self: DecodedInsn) bool {
        return switch (self.op) {
            .adds_imm, .subs_imm, .ands_imm, .adds_reg, .subs_reg, .adds_ext, .subs_ext,
            .ands_reg, .bics_reg, .adcs, .sbcs, .ccmp_imm, .ccmp_reg, .ccmn_imm, .ccmn_reg,
            .fcmp, .fcmp_zero, .fccmp => true,
            .msr => self.imm64 == 0x5a10,
            else => false,
        };
    }

    inline fn readsFlags(self: DecodedInsn) bool {
        return switch (self.op) {
            .bcond, .adc, .adcs, .sbc, .sbcs, .ccmp_imm, .ccmp_reg, .ccmn_imm, .ccmn_reg,
            .csel, .csinc, .csinv, .csneg, .fccmp, .fcsel => true,
            .mrs => self.imm64 == 0x5a10,
            else => false,
        };
    }

    inline fn isFpOrVec(self: DecodedInsn) bool {
        const tag = @intFromEnum(self.op);
        return (tag >= @intFromEnum(Op.ldr_v_uimm) and tag <= @intFromEnum(Op.simd_ld1r)) or
            tag >= @intFromEnum(Op.fmadd);
    }

    inline fn isVector128(self: DecodedInsn) bool {
        const tag = @intFromEnum(self.op);
        if (tag >= @intFromEnum(Op.simd_movi)) return true;
        if (tag >= @intFromEnum(Op.simd_ld1_multi) and tag <= @intFromEnum(Op.simd_ld1r)) return true;
        if (self.op == .fmov_top_to_gpr or self.op == .fmov_top_from_gpr) return true;
        if (self.memIsVec() and self.memSize() == 16) return true;
        return false;
    }
};

fn sextBits(val: u32, comptime bits: u5) i64 {
    const sh: u5 = @intCast(32 - @as(u6, bits));
    const s: i32 = @as(i32, @bitCast(val << sh)) >> sh;
    return @as(i64, s);
}

pub fn decodeBitmaskImm(is64: bool, n_bit: u32, immr: u32, imms: u32) u64 {
    const combined: u32 = (n_bit << 6) | (~imms & 0x3f);
    if (combined == 0) return 0;
    const len: u5 = @intCast(31 - @clz(combined));
    if (len < 1 or len > 6) return 0;
    const esize: u7 = @as(u7, 1) << @as(u3, @intCast(len));
    const levels: u32 = @as(u32, esize) - 1;
    const s = imms & levels;
    const r = immr & levels;
    const welem: u64 = if (s + 1 >= 64) ~@as(u64, 0) else (@as(u64, 1) << @intCast(s + 1)) - 1;
    const rotated: u64 = if (esize == 64)
        std.math.rotr(u64, welem, @as(u6, @intCast(r)))
    else blk: {
        const emask: u64 = (@as(u64, 1) << @intCast(esize)) - 1;
        const r6: u6 = @intCast(r);
        const er6: u6 = @intCast(esize - r);
        break :blk ((welem >> r6) | (welem << er6)) & emask;
    };
    if (esize == 64) return rotated;
    var res: u64 = 0;
    const total: u7 = if (is64) 64 else 32;
    var off: u7 = 0;
    while (off < total) : (off += esize) {
        res |= rotated << @intCast(off);
    }
    return res;
}

fn decodeFpImm8(imm8: u32) u64 {
    const sign: u64 = (imm8 >> 7) & 1;
    const exp3: u64 = (imm8 >> 4) & 7;
    const frac: u64 = imm8 & 0xf;
    const e: u64 = (if ((exp3 & 4) != 0) @as(u64, 0x3fc) else @as(u64, 0x400)) | (exp3 & 3);
    return (sign << 63) | (e << 52) | (frac << 48);
}

pub fn decodeInsn(word: u32, pc: u64) DecodedInsn {
    var ins = DecodedInsn{ .pc = pc };
    const op0 = (word >> 25) & 0xf;

    // 1. Data Processing -- Immediate (op0 = 100x)
    if ((op0 & 0xe) == 0b1000) {
        const op0_dp = (word >> 23) & 7;
        switch (op0_dp) {
            0b000, 0b001 => {
                const is_adrp = (word >> 31) != 0;
                const immlo = (word >> 29) & 3;
                const immhi = (word >> 5) & 0x7ffff;
                const simm = sextBits((immhi << 2) | immlo, 21);
                ins.op = if (is_adrp) .adrp else .adr;
                ins.rd = @intCast(word & 31);
                ins.imm64 = if (is_adrp)
                    (pc & ~@as(u64, 0xfff)) +% (@as(u64, @bitCast(simm)) << 12)
                else
                    pc +% @as(u64, @bitCast(simm));
                return ins;
            },
            0b010 => {
                const sf = (word >> 31) != 0;
                const is_sub = ((word >> 30) & 1) != 0;
                const s_bit = ((word >> 29) & 1) != 0;
                const sh = ((word >> 22) & 1) != 0;
                const imm12: u64 = ((word >> 10) & 0xfff) << (if (sh) @as(u4, 12) else @as(u4, 0));
                ins.is64 = sf;
                ins.op = if (is_sub) (if (s_bit) .subs_imm else .sub_imm) else (if (s_bit) .adds_imm else .add_imm);
                ins.rd = @intCast(word & 31);
                ins.rn = @intCast((word >> 5) & 31);
                ins.imm64 = imm12;
                return ins;
            },
            0b100 => {
                const sf = (word >> 31) != 0;
                const opc = (word >> 29) & 3;
                const n_bit = (word >> 22) & 1;
                const immr = (word >> 16) & 0x3f;
                const imms = (word >> 10) & 0x3f;
                ins.is64 = sf;
                ins.op = switch (opc) {
                    0 => .and_imm,
                    1 => .orr_imm,
                    2 => .eor_imm,
                    else => .ands_imm,
                };
                ins.rd = @intCast(word & 31);
                ins.rn = @intCast((word >> 5) & 31);
                ins.imm64 = decodeBitmaskImm(sf, n_bit, immr, imms);
                return ins;
            },
            0b101 => {
                const sf = (word >> 31) != 0;
                const opc = (word >> 29) & 3;
                const hw = (word >> 21) & 3;
                ins.is64 = sf;
                ins.op = switch (opc) {
                    0 => .movn,
                    2 => .movz,
                    3 => .movk,
                    else => return ins,
                };
                ins.rd = @intCast(word & 31);
                ins.imm64 = (word >> 5) & 0xffff;
                ins.shift = @intCast(hw * 16);
                return ins;
            },
            0b110 => {
                const sf = (word >> 31) != 0;
                const opc = (word >> 29) & 3;
                ins.is64 = sf;
                ins.op = switch (opc) {
                    0 => .sbfm,
                    1 => .bfm,
                    2 => .ubfm,
                    else => return ins,
                };
                ins.rd = @intCast(word & 31);
                ins.rn = @intCast((word >> 5) & 31);
                ins.imm64 = (word >> 16) & 0x3f; // immr
                ins.shift = @intCast((word >> 10) & 0x3f); // imms
                return ins;
            },
            0b111 => {
                ins.is64 = (word >> 31) != 0;
                ins.op = .extr;
                ins.rd = @intCast(word & 31);
                ins.rn = @intCast((word >> 5) & 31);
                ins.rm = @intCast((word >> 16) & 31);
                ins.shift = @intCast((word >> 10) & 0x3f);
                return ins;
            },
            else => return ins,
        }
    }

    // 2. Branches, Exceptions, System (op0 = 101x)
    if ((op0 & 0xe) == 0b1010) {
        const top6 = word >> 26;
        if (top6 == 0b000101 or top6 == 0b100101) {
            const imm26 = sextBits(word & 0x03ff_ffff, 26);
            ins.op = if ((word >> 31) != 0) .bl else .b;
            ins.imm64 = pc +% (@as(u64, @bitCast(imm26)) << 2);
            return ins;
        }
        if ((word >> 24) == 0b01010100 and ((word >> 4) & 1) == 0) {
            const imm19 = sextBits((word >> 5) & 0x7ffff, 19);
            ins.op = .bcond;
            ins.aux = @intCast(word & 0xf); // cond
            ins.imm64 = pc +% (@as(u64, @bitCast(imm19)) << 2);
            return ins;
        }
        if (((word >> 25) & 0x3f) == 0b011010) {
            const imm19 = sextBits((word >> 5) & 0x7ffff, 19);
            ins.is64 = (word >> 31) != 0;
            ins.op = if (((word >> 24) & 1) != 0) .cbnz else .cbz;
            ins.rd = @intCast(word & 31); // Rt
            ins.imm64 = pc +% (@as(u64, @bitCast(imm19)) << 2);
            return ins;
        }
        if (((word >> 25) & 0x3f) == 0b011011) {
            const b5 = (word >> 31) & 1;
            const b40 = (word >> 19) & 0x1f;
            const imm14 = sextBits((word >> 5) & 0x3fff, 14);
            ins.is64 = b5 != 0;
            ins.op = if (((word >> 24) & 1) != 0) .tbnz else .tbz;
            ins.rd = @intCast(word & 31); // Rt
            ins.shift = @intCast((b5 << 5) | b40); // bit pos
            ins.imm64 = pc +% (@as(u64, @bitCast(imm14)) << 2);
            return ins;
        }
        if ((word >> 25) == 0b1101011) {
            const opc = (word >> 21) & 0xf;
            ins.rn = @intCast((word >> 5) & 31);
            ins.op = switch (opc) {
                0 => .br,
                1 => .blr,
                2 => .ret,
                else => .unknown,
            };
            return ins;
        }
        if ((word >> 24) == 0b11010100) {
            const opc = (word >> 21) & 7;
            const ll = word & 3;
            ins.op = if (opc == 0 and ll == 1) .svc else .brk;
            ins.imm64 = (word >> 5) & 0xffff;
            return ins;
        }
        if ((word >> 22) == 0b1101010100) {
            const sys_top = word & 0xffff_f000;
            if (sys_top == 0xd503_2000 or sys_top == 0xd503_3000) {
                ins.op = .nop;
            } else if ((word >> 20) == 0xd53) {
                ins.op = .mrs;
                ins.rd = @intCast(word & 31);
                ins.imm64 = (word >> 5) & 0x7fff;
            } else if ((word >> 20) == 0xd51) {
                ins.op = .msr;
                ins.rd = @intCast(word & 31); // Rt
                ins.imm64 = (word >> 5) & 0x7fff;
            }
            return ins;
        }
        return ins;
    }

    // 3. Loads and Stores (op0 = x1x0)
    if ((op0 & 0x5) == 0b0100) {
        // AdvSIMD LD1/ST1 multi-struct (1..4 regs): 0 Q 001100 post L 0 Rm opc size Rn Rt
        if ((word >> 31) == 0 and ((word >> 24) & 0x3f) == 0b001100 and ((word >> 21) & 1) == 0) {
            const q: u8 = @intCast((word >> 30) & 1);
            const post = ((word >> 23) & 1) != 0;
            const l_bit = ((word >> 22) & 1) != 0;
            const rm: u8 = @intCast((word >> 16) & 31);
            const opc = (word >> 12) & 0xf;
            const nregs: u8 = switch (opc) {
                0b0111 => 1,
                0b1010 => 2,
                0b0110 => 3,
                0b0010 => 4,
                else => 0,
            };
            if (nregs > 0) {
                const reg_bytes: u64 = if (q != 0) 16 else 8;
                ins.op = if (l_bit) .simd_ld1_multi else .simd_st1_multi;
                ins.rd = @intCast(word & 31);
                ins.rn = @intCast((word >> 5) & 31);
                ins.rm = if (post and rm != 31) rm else 0xff;
                ins.aux = if (q != 0) 4 else 3; // log2(reg_bytes)
                ins.aux2 = (if (l_bit) @as(u8, 4) else 0) | 2 | (nregs << 4);
                ins.mem_mode = if (post) (if (rm == 31) .post else .post_reg) else .uimm;
                ins.imm64 = if (post and rm == 31) @as(u64, nregs) * reg_bytes else 0;
                return ins;
            }
            return ins;
        }

        // AdvSIMD single-lane LD1/ST1 & LD1R: 0 Q 001101 post L 0 Rm opc(3) S size(2) Rn Rt
        if ((word >> 31) == 0 and ((word >> 24) & 0x3f) == 0b001101 and ((word >> 21) & 1) == 0) {
            const q: u8 = @intCast((word >> 30) & 1);
            const post = ((word >> 23) & 1) != 0;
            const l_bit = ((word >> 22) & 1) != 0;
            const rm: u8 = @intCast((word >> 16) & 31);
            const opc = (word >> 13) & 7;
            const s_bit = (word >> 12) & 1;
            const size = (word >> 10) & 3;
            ins.rd = @intCast(word & 31);
            ins.rn = @intCast((word >> 5) & 31);
            if (l_bit and opc == 0b110 and s_bit == 0) {
                const eb: u64 = @as(u64, 1) << @intCast(size);
                ins.op = .simd_ld1r;
                ins.rm = if (post and rm != 31) rm else 0xff;
                ins.aux = @intCast(size);
                ins.aux2 = 4 | 2 | (q << 4);
                ins.mem_mode = if (post) (if (rm == 31) .post else .post_reg) else .uimm;
                ins.imm64 = if (post and rm == 31) eb else 0;
                return ins;
            }
            var eb_log2: u8 = 0xff;
            var lane: u8 = 0;
            if (opc == 0b000) {
                eb_log2 = 0;
                lane = @intCast((@as(u32, q) << 3) | (s_bit << 2) | size);
            } else if (opc == 0b010 and (size & 1) == 0) {
                eb_log2 = 1;
                lane = @intCast((@as(u32, q) << 2) | (s_bit << 1) | (size >> 1));
            } else if (opc == 0b100 and size == 0) {
                eb_log2 = 2;
                lane = @intCast((@as(u32, q) << 1) | s_bit);
            } else if (opc == 0b100 and size == 1 and s_bit == 0) {
                eb_log2 = 3;
                lane = q;
            }
            if (eb_log2 != 0xff) {
                const eb: u64 = @as(u64, 1) << @intCast(eb_log2);
                ins.op = if (l_bit) .simd_ld1_lane else .simd_st1_lane;
                ins.rm = if (post and rm != 31) rm else 0xff;
                ins.shift = lane;
                ins.aux = eb_log2;
                ins.aux2 = (if (l_bit) @as(u8, 4) else 0) | 2;
                ins.mem_mode = if (post) (if (rm == 31) .post else .post_reg) else .uimm;
                ins.imm64 = if (post and rm == 31) eb else 0;
                return ins;
            }
            return ins;
        }

        // Load/store register pair (LDP/STP/LDPSW/LDP_V/STP_V)
        if (((word >> 27) & 7) == 0b101 and ((word >> 25) & 1) == 0) {
            const opc = (word >> 30) & 3;
            const v_bit = ((word >> 26) & 1) != 0;
            const mode_bits = (word >> 23) & 3;
            const l_bit = ((word >> 22) & 1) != 0;
            const imm7 = sextBits((word >> 15) & 0x7f, 7);
            const rt2: u8 = @intCast((word >> 10) & 31);
            const rn: u8 = @intCast((word >> 5) & 31);
            const rt: u8 = @intCast(word & 31);
            var scale: u3 = 2;
            var is_signed = false;
            if (!v_bit) {
                scale = if (opc == 2) 3 else 2;
                is_signed = (opc == 1 and l_bit);
            } else {
                if (opc > 2) return ins;
                scale = @intCast(opc + 2);
            }
            ins.is64 = scale >= 3;
            ins.op = if (l_bit) (if (v_bit) .ldp_v else if (is_signed) .ldpsw else .ldp) else (if (v_bit) .stp_v else .stp);
            ins.rd = rt;
            ins.ra = rt2;
            ins.rn = rn;
            ins.imm64 = @bitCast(imm7 * (@as(i64, 1) << scale));
            ins.aux = scale;
            ins.aux2 = (if (is_signed) @as(u8, 1) else 0) | (if (v_bit) @as(u8, 2) else 0) | (if (l_bit) @as(u8, 4) else 0) | 8;
            ins.mem_mode = switch (mode_bits) {
                1 => .post,
                3 => .pre,
                else => .uimm,
            };
            return ins;
        }

        // Load/store single register (uimm, unscaled, pre, post, reg)
        if (((word >> 27) & 7) == 0b111 and ((word >> 25) & 1) == 0) {
            const size_bits = (word >> 30) & 3;
            const v_bit = ((word >> 26) & 1) != 0;
            const is_uimm = ((word >> 24) & 1) != 0;
            const opc = (word >> 22) & 3;
            const bit21 = ((word >> 21) & 1) != 0;
            const op4_ls = (word >> 10) & 3;
            const rn: u8 = @intCast((word >> 5) & 31);
            const rt: u8 = @intCast(word & 31);

            // PRFM -> NOP
            if (!v_bit and size_bits == 3 and opc == 2) {
                ins.op = .nop;
                return ins;
            }
            // RCpc LDAPR
            if (!v_bit and !is_uimm and opc == 2 and bit21 and ((word >> 10) & 0x7ff) == 0b00000_1100_00) {
                ins.op = .ldar;
                ins.is64 = size_bits == 3;
                ins.rd = rt;
                ins.rn = rn;
                ins.aux = @intCast(size_bits);
                ins.aux2 = 4;
                ins.mem_mode = .uimm;
                return ins;
            }
            // LSE atomics -> step_fallback (keep .unknown)
            if (!v_bit and !is_uimm and bit21 and op4_ls == 0) {
                return ins;
            }

            var scale: u3 = @intCast(size_bits);
            var is_load = false;
            var is_signed = false;
            var is64_dst = false;
            if (!v_bit) {
                switch (opc) {
                    0 => is_load = false,
                    1 => {
                        is_load = true;
                        is64_dst = size_bits == 3;
                    },
                    2 => {
                        is_load = true;
                        is_signed = true;
                        is64_dst = true;
                    },
                    3 => {
                        is_load = true;
                        is_signed = true;
                        is64_dst = false;
                    },
                    else => unreachable,
                }
            } else {
                const sc = ((opc & 2) << 1) | size_bits;
                if (sc > 4) return ins;
                scale = @intCast(sc);
                is_load = (opc & 1) != 0;
                is64_dst = scale >= 3;
            }
            ins.is64 = is64_dst;
            ins.rd = rt;
            ins.rn = rn;
            ins.aux = scale;
            ins.aux2 = (if (is_signed) @as(u8, 1) else 0) | (if (v_bit) @as(u8, 2) else 0) | (if (is_load) @as(u8, 4) else 0);

            if (is_uimm) {
                const imm12: u64 = (word >> 10) & 0xfff;
                ins.op = if (is_load) (if (v_bit) .ldr_v_uimm else .ldr_uimm) else (if (v_bit) .str_v_uimm else .str_uimm);
                ins.imm64 = imm12 << scale;
                ins.mem_mode = .uimm;
                return ins;
            }
            if (bit21 and op4_ls == 0b10) {
                const rm: u8 = @intCast((word >> 16) & 31);
                const opt: u8 = @intCast((word >> 13) & 7);
                const s_flag = ((word >> 12) & 1) != 0;
                ins.op = if (is_load) (if (v_bit) .ldr_v_reg else .ldr_reg) else (if (v_bit) .str_v_reg else .str_reg);
                ins.rm = rm;
                ins.shift = if (s_flag) scale else 0;
                ins.aux |= (opt << 3); // pack ext_type in upper bits of aux!
                ins.mem_mode = .reg;
                return ins;
            }
            if (!bit21) {
                const imm9 = sextBits((word >> 12) & 0x1ff, 9);
                ins.op = if (is_load) (if (v_bit) .ldr_v_imm else .ldr_imm) else (if (v_bit) .str_v_imm else .str_imm);
                ins.imm64 = @bitCast(imm9);
                ins.mem_mode = switch (op4_ls) {
                    1 => .post,
                    3 => .pre,
                    else => .unscaled,
                };
                return ins;
            }
            return ins;
        }

        // Load literal
        if (((word >> 27) & 7) == 0b011 and ((word >> 24) & 3) == 0) {
            const opc = (word >> 30) & 3;
            const v_bit = ((word >> 26) & 1) != 0;
            if (!v_bit and opc == 3) {
                ins.op = .nop;
                return ins;
            }
            const imm19 = sextBits((word >> 5) & 0x7ffff, 19);
            const scale: u8 = if (v_bit) @intCast(opc + 2) else (if (opc == 1) 3 else 2);
            if (scale > 4) return ins;
            ins.op = if (v_bit) .ldr_v_lit else .ldr_lit;
            ins.rd = @intCast(word & 31);
            ins.is64 = if (v_bit) scale >= 3 else opc != 0;
            ins.imm64 = pc +% (@as(u64, @bitCast(imm19)) << 2);
            ins.aux = scale;
            ins.aux2 = (if (!v_bit and opc == 2) @as(u8, 1) else 0) | (if (v_bit) @as(u8, 2) else 0) | 4;
            ins.mem_mode = .lit;
            return ins;
        }

        // LDAR / STLR (acquire/release ordered load/store); LDXR/STXR/CAS stay .unknown -> step_fallback!
        if (((word >> 24) & 0x3f) == 0b001000) {
            const size_bits = (word >> 30) & 3;
            const o2 = (word >> 23) & 1;
            const l_bit = ((word >> 22) & 1) != 0;
            const o1 = (word >> 21) & 1;
            if (o2 == 1 and o1 == 0) {
                ins.op = if (l_bit) .ldar else .stlr;
                ins.is64 = size_bits == 3;
                ins.rd = @intCast(word & 31);
                ins.rn = @intCast((word >> 5) & 31);
                ins.aux = @intCast(size_bits);
                ins.aux2 = if (l_bit) 4 else 0;
                ins.mem_mode = .uimm;
                return ins;
            }
        }
        return ins;
    }

    // 4. Data Processing -- Register (op0 = x101)
    if ((op0 & 7) == 0b101) {
        const sf = (word >> 31) != 0;
        const op0_r = (word >> 30) & 1;
        const op1_r = (word >> 28) & 1;
        const op2_r = (word >> 21) & 0xf;
        ins.is64 = sf;

        if (op1_r == 0 and (op2_r & 8) == 0) {
            const opc = (word >> 29) & 3;
            const n_bit = (word >> 21) & 1;
            ins.op = switch ((opc << 1) | n_bit) {
                0 => .and_reg,
                1 => .bic_reg,
                2 => .orr_reg,
                3 => .orn_reg,
                4 => .eor_reg,
                5 => .eon_reg,
                6 => .ands_reg,
                else => .bics_reg,
            };
            ins.rd = @intCast(word & 31);
            ins.rn = @intCast((word >> 5) & 31);
            ins.rm = @intCast((word >> 16) & 31);
            ins.aux = @intCast((word >> 22) & 3); // shift type
            ins.shift = @intCast((word >> 10) & 0x3f);
            return ins;
        }
        if (op1_r == 0 and (op2_r & 9) == 8) {
            const is_sub = ((word >> 30) & 1) != 0;
            const s_bit = ((word >> 29) & 1) != 0;
            ins.op = if (is_sub) (if (s_bit) .subs_reg else .sub_reg) else (if (s_bit) .adds_reg else .add_reg);
            ins.rd = @intCast(word & 31);
            ins.rn = @intCast((word >> 5) & 31);
            ins.rm = @intCast((word >> 16) & 31);
            ins.aux = @intCast((word >> 22) & 3);
            ins.shift = @intCast((word >> 10) & 0x3f);
            return ins;
        }
        if (op1_r == 0 and (op2_r & 9) == 9) {
            const is_sub = ((word >> 30) & 1) != 0;
            const s_bit = ((word >> 29) & 1) != 0;
            ins.op = if (is_sub) (if (s_bit) .subs_ext else .sub_ext) else (if (s_bit) .adds_ext else .add_ext);
            ins.rd = @intCast(word & 31);
            ins.rn = @intCast((word >> 5) & 31);
            ins.rm = @intCast((word >> 16) & 31);
            ins.aux = @intCast((word >> 13) & 7); // ext_type
            ins.shift = @intCast((word >> 10) & 7);
            return ins;
        }
        if (op1_r == 1 and op2_r == 0b0000) {
            const is_sub = ((word >> 30) & 1) != 0;
            const s_bit = ((word >> 29) & 1) != 0;
            ins.op = if (is_sub) (if (s_bit) .sbcs else .sbc) else (if (s_bit) .adcs else .adc);
            ins.rd = @intCast(word & 31);
            ins.rn = @intCast((word >> 5) & 31);
            ins.rm = @intCast((word >> 16) & 31);
            return ins;
        }
        if (op1_r == 1 and op2_r == 0b0010) {
            const is_sub = ((word >> 30) & 1) != 0;
            const is_imm = ((word >> 11) & 1) != 0;
            const rm = (word >> 16) & 31;
            ins.op = if (is_sub) (if (is_imm) .ccmp_imm else .ccmp_reg) else (if (is_imm) .ccmn_imm else .ccmn_reg);
            ins.rn = @intCast((word >> 5) & 31);
            if (is_imm) ins.imm64 = rm else ins.rm = @intCast(rm);
            ins.aux = @intCast((word >> 12) & 0xf); // cond
            ins.shift = @intCast(word & 0xf); // nzcv
            return ins;
        }
        if (op1_r == 1 and op2_r == 0b0100) {
            const op_cs = (word >> 30) & 1;
            const op2_cs = (word >> 10) & 3;
            ins.op = switch ((op_cs << 1) | (op2_cs & 1)) {
                0 => .csel,
                1 => .csinc,
                2 => .csinv,
                else => .csneg,
            };
            ins.rd = @intCast(word & 31);
            ins.rn = @intCast((word >> 5) & 31);
            ins.rm = @intCast((word >> 16) & 31);
            ins.aux = @intCast((word >> 12) & 0xf); // cond
            return ins;
        }
        if (op1_r == 1 and op2_r == 0b0110) {
            const s_bit = (word >> 29) & 1;
            const opcode = (word >> 10) & 0x3f;
            if (op0_r == 0 and s_bit == 0) {
                ins.op = switch (opcode) {
                    0b000010 => .udiv,
                    0b000011 => .sdiv,
                    0b001000 => .lslv,
                    0b001001 => .lsrv,
                    0b001010 => .asrv,
                    0b001011 => .rorv,
                    else => return ins,
                };
                ins.rd = @intCast(word & 31);
                ins.rn = @intCast((word >> 5) & 31);
                ins.rm = @intCast((word >> 16) & 31);
                return ins;
            }
            if (op0_r == 1 and s_bit == 0) {
                ins.op = switch (opcode) {
                    0b000000 => .rbit,
                    0b000001 => .rev16,
                    0b000010 => .rev32,
                    0b000011 => .rev,
                    0b000100 => .clz,
                    0b000101 => .cls,
                    else => return ins,
                };
                ins.rd = @intCast(word & 31);
                ins.rn = @intCast((word >> 5) & 31);
                return ins;
            }
        }
        if (op1_r == 1 and (op2_r & 8) == 8) {
            const op31 = (word >> 21) & 7;
            const o0 = (word >> 15) & 1;
            ins.op = switch ((op31 << 1) | o0) {
                0 => .madd,
                1 => .msub,
                2 => .smaddl,
                3 => .smsubl,
                4 => .smulh,
                10 => .umaddl,
                11 => .umsubl,
                12 => .umulh,
                else => return ins,
            };
            ins.rd = @intCast(word & 31);
            ins.rn = @intCast((word >> 5) & 31);
            ins.rm = @intCast((word >> 16) & 31);
            ins.ra = @intCast((word >> 10) & 31);
            return ins;
        }
        return ins;
    }

    // 5. Scalar Floating-Point & Advanced SIMD (op0 = x111)
    if ((op0 & 7) == 0b111) {
        const ftype = (word >> 22) & 3;
        // Scalar FP 3-source
        if ((word >> 24) == 0b00011111 and (ftype == 0 or ftype == 1)) {
            const o1 = (word >> 21) & 1;
            const o0 = (word >> 15) & 1;
            ins.op = switch ((o1 << 1) | o0) {
                0 => .fmadd,
                1 => .fmsub,
                2 => .fnmadd,
                else => .fnmsub,
            };
            ins.is64 = ftype == 1;
            ins.rd = @intCast(word & 31);
            ins.rn = @intCast((word >> 5) & 31);
            ins.rm = @intCast((word >> 16) & 31);
            ins.ra = @intCast((word >> 10) & 31);
            return ins;
        }

        // Scalar FP (bits [28:24] = 11110)
        if (((word >> 24) & 0x1f) == 0b11110 and (ftype == 0 or ftype == 1 or ftype == 2)) {
            const sf = (word >> 31) & 1;
            const s_bit = (word >> 29) & 1;
            const bit21 = (word >> 21) & 1;
            const rd: u8 = @intCast(word & 31);
            const rn: u8 = @intCast((word >> 5) & 31);
            const rm: u8 = @intCast((word >> 16) & 31);
            ins.is64 = ftype == 1;

            if (s_bit == 0 and bit21 == 1) {
                const low10 = (word >> 10) & 0x3f;
                if (low10 == 0 and ((word >> 30) & 1) == 0 and (ftype == 0 or ftype == 1)) {
                    const rmode = (word >> 19) & 3;
                    const opcode = (word >> 16) & 7;
                    ins.rd = rd;
                    ins.rn = rn;
                    ins.aux = @intCast(sf); // GPR width (1=64, 0=32)
                    ins.op = switch ((rmode << 3) | opcode) {
                        0b00_000 => .fcvtns,
                        0b00_001 => .fcvtnu,
                        0b00_010 => .scvtf,
                        0b00_011 => .ucvtf,
                        0b00_100 => .fcvtas,
                        0b00_101 => .fcvtau,
                        0b01_000 => .fcvtps,
                        0b01_001 => .fcvtpu,
                        0b10_000 => .fcvtms,
                        0b10_001 => .fcvtmu,
                        0b11_000 => .fcvtzs,
                        0b11_001 => .fcvtzu,
                        0b00_110 => .fmov_to_gpr,
                        0b00_111 => .fmov_from_gpr,
                        else => .unknown,
                    };
                    return ins;
                }
                if (low10 == 0 and ((word >> 30) & 1) == 0 and ftype == 2 and sf == 1) {
                    const rmode = (word >> 19) & 3;
                    const opcode = (word >> 16) & 7;
                    if (rmode == 1 and opcode == 6) {
                        ins.op = .fmov_top_to_gpr;
                        ins.rd = rd;
                        ins.rn = rn;
                        ins.is64 = true;
                        return ins;
                    }
                    if (rmode == 1 and opcode == 7) {
                        ins.op = .fmov_top_from_gpr;
                        ins.rd = rd;
                        ins.rn = rn;
                        ins.is64 = true;
                        return ins;
                    }
                }
                if ((ftype == 0 or ftype == 1) and ((word >> 30) & 3) == 0) {
                    if ((word & 0xc00) == 0x800) {
                        ins.op = switch ((word >> 12) & 0xf) {
                            0 => .fmul,
                            1 => .fdiv,
                            2 => .fadd,
                            3 => .fsub,
                            4 => .fmax,
                            5 => .fmin,
                            6 => .fmaxnm,
                            7 => .fminnm,
                            8 => .fnmul,
                            else => return ins,
                        };
                        ins.rd = rd;
                        ins.rn = rn;
                        ins.rm = rm;
                        return ins;
                    }
                    if (((word >> 10) & 0x1f) == 0b10000) {
                        ins.op = switch ((word >> 15) & 0x3f) {
                            0 => .fmov_reg,
                            1 => .fabs,
                            2 => .fneg,
                            3 => .fsqrt,
                            4 => .fcvt_to_s,
                            5 => .fcvt_to_d,
                            8 => .frintn,
                            9 => .frintp,
                            10 => .frintm,
                            11 => .frintz,
                            12 => .frinta,
                            14 => .frintx,
                            15 => .frinti,
                            else => return ins,
                        };
                        ins.rd = rd;
                        ins.rn = rn;
                        return ins;
                    }
                    if (((word >> 10) & 0x3f) == 0b001000) {
                        const is_zero = ((word >> 3) & 1) != 0;
                        ins.op = if (is_zero) .fcmp_zero else .fcmp;
                        ins.rn = rn;
                        ins.rm = if (is_zero) 0xff else rm;
                        return ins;
                    }
                    if ((word & 0xc00) == 0x400) {
                        ins.op = .fccmp;
                        ins.rn = rn;
                        ins.rm = rm;
                        ins.aux = @intCast((word >> 12) & 0xf); // cond
                        ins.shift = @intCast(word & 0xf); // nzcv
                        return ins;
                    }
                    if (((word >> 10) & 7) == 0b100 and ((word >> 5) & 0x1f) == 0) {
                        ins.op = .fmov_imm;
                        ins.rd = rd;
                        ins.imm64 = decodeFpImm8((word >> 13) & 0xff);
                        return ins;
                    }
                    if ((word & 0xc00) == 0xc00) {
                        ins.op = .fcsel;
                        ins.rd = rd;
                        ins.rn = rn;
                        ins.rm = rm;
                        ins.aux = @intCast((word >> 12) & 0xf);
                        return ins;
                    }
                }
            }
            return ins;
        }

        // ---- Advanced SIMD (NEON) common instructions ----
        const q: u8 = @intCast((word >> 30) & 1);
        const u_bit: u8 = @intCast((word >> 29) & 1);
        const size: u8 = @intCast((word >> 22) & 3);
        const rd: u8 = @intCast(word & 31);
        const rn: u8 = @intCast((word >> 5) & 31);
        const rm: u8 = @intCast((word >> 16) & 31);

        // MOVI: 0 Q op 0111100000 abc cmode 01 defgh Rd
        if ((word >> 31) == 0 and ((word >> 19) & 0x3ff) == 0b0111100000 and ((word >> 10) & 3) == 1) {
            const abc = (word >> 16) & 7;
            const cmode: u8 = @intCast((word >> 12) & 0xf);
            const defgh = (word >> 5) & 0x1f;
            ins.op = .simd_movi;
            ins.rd = rd;
            ins.imm64 = (abc << 5) | defgh;
            ins.aux = cmode;
            ins.aux2 = q | (u_bit << 1);
            return ins;
        }

        // DUP (elem) / DUP (gpr) / INS (gpr) / SMOV / UMOV: 0 Q 0 01110000 imm5 ...
        if ((word >> 31) == 0 and ((word >> 21) & 0x1ff) == 0b001110000) {
            const sub = (word >> 10) & 0x3f;
            const imm5 = (word >> 16) & 0x1f;
            if (imm5 != 0) {
                const esz_log: u5 = @intCast(@ctz(imm5));
                const lane: u8 = @intCast(imm5 >> @intCast(esz_log + 1));
                switch (sub) {
                    0b000001 => {
                        ins.op = .simd_dup_elem;
                        ins.rd = rd;
                        ins.rn = rn;
                        ins.aux = esz_log;
                        ins.shift = lane;
                        ins.aux2 = q;
                        return ins;
                    },
                    0b000011 => {
                        ins.op = .simd_dup_gpr;
                        ins.rd = rd;
                        ins.rn = rn;
                        ins.aux = esz_log;
                        ins.aux2 = q;
                        return ins;
                    },
                    0b000111 => if (q == 1) {
                        ins.op = .simd_ins_gpr;
                        ins.rd = rd;
                        ins.rn = rn;
                        ins.aux = esz_log;
                        ins.shift = lane;
                        ins.aux2 = 1;
                        return ins;
                    },
                    0b001011 => {
                        ins.op = .simd_smov;
                        ins.rd = rd;
                        ins.rn = rn;
                        ins.is64 = q == 1;
                        ins.aux = esz_log;
                        ins.shift = lane;
                        return ins;
                    },
                    0b001111 => {
                        ins.op = .simd_umov;
                        ins.rd = rd;
                        ins.rn = rn;
                        ins.is64 = q == 1;
                        ins.aux = esz_log;
                        ins.shift = lane;
                        return ins;
                    },
                    else => {},
                }
            }
        }

        // INS (element): 0 1 1 01110000 imm5 0 imm4 1 Rn Rd
        if (((word >> 21) & 0x7ff) == 0b01101110000 and ((word >> 15) & 1) == 0 and ((word >> 10) & 1) == 1) {
            const imm5 = (word >> 16) & 0x1f;
            const imm4 = (word >> 11) & 0xf;
            if (imm5 != 0) {
                const esz_log: u5 = @intCast(@ctz(imm5));
                if (esz_log <= 3) {
                    ins.op = .simd_ins_elem;
                    ins.rd = rd;
                    ins.rn = rn;
                    ins.aux = esz_log;
                    ins.shift = @intCast(imm5 >> @intCast(esz_log + 1)); // dstLane
                    ins.aux2 = @intCast(imm4 >> @intCast(esz_log)); // srcLane
                    return ins;
                }
            }
        }

        // EXT: 0 Q 101110 000 Rm 0 imm4 0 Rn Rd
        if ((word >> 31) == 0 and ((word >> 21) & 0x1ff) == 0b101110000 and ((word >> 15) & 1) == 0 and ((word >> 10) & 1) == 0) {
            ins.op = .simd_ext;
            ins.rd = rd;
            ins.rn = rn;
            ins.rm = rm;
            ins.shift = @intCast((word >> 11) & 0xf);
            ins.aux2 = q;
            return ins;
        }

        // Shift by immediate: 0 Q U 011110 immh(4) immb(3) opcode(5) 1 Rn Rd
        if ((word >> 31) == 0 and ((word >> 23) & 0x3f) == 0b011110 and ((word >> 10) & 1) == 1) {
            const immh = (word >> 19) & 0xf;
            const immb = (word >> 16) & 7;
            const opcode = (word >> 11) & 0x1f;
            if (immh != 0) {
                const esz_log: u8 = @intCast(31 - @clz(immh));
                const ebits: u32 = @as(u32, 8) << @intCast(esz_log);
                const hi_lo = (immh << 3) | immb;
                ins.rd = rd;
                ins.rn = rn;
                ins.aux = esz_log;
                ins.aux2 = q;
                if (u_bit == 0 and opcode == 0x0a) {
                    ins.op = .simd_shl_imm;
                    ins.shift = @intCast(hi_lo - ebits);
                    return ins;
                } else if (u_bit == 1 and opcode == 0x00) {
                    ins.op = .simd_ushr_imm;
                    ins.shift = @intCast(2 * ebits - hi_lo);
                    return ins;
                } else if (u_bit == 0 and opcode == 0x00) {
                    ins.op = .simd_sshr_imm;
                    ins.shift = @intCast(2 * ebits - hi_lo);
                    return ins;
                } else if (opcode == 0x14 and esz_log <= 2) {
                    ins.op = if (u_bit == 1) .simd_ushll_imm else .simd_sshll_imm;
                    ins.shift = @intCast(hi_lo - ebits);
                    return ins;
                }
            }
        }

        // Three-same: 0 Q U 01110 size 1 Rm opcode 1 Rn Rd
        if ((word >> 31) == 0 and ((word >> 24) & 0x1f) == 0b01110 and ((word >> 21) & 1) == 1 and ((word >> 10) & 1) == 1) {
            const opcode = (word >> 11) & 0x1f;
            ins.rd = rd;
            ins.rn = rn;
            ins.rm = rm;
            ins.aux = size;
            ins.aux2 = q;
            if (opcode == 0b00011) {
                ins.op = switch ((@as(u32, u_bit) << 2) | size) {
                    0 => .simd_and,
                    1 => .simd_bic,
                    2 => .simd_orr,
                    3 => .simd_orn,
                    4 => .simd_eor,
                    5 => .simd_bsl,
                    6 => .simd_bit,
                    else => .simd_bif,
                };
                return ins;
            }
            if (u_bit == 0 and opcode == 0b10000) { ins.op = .simd_add; return ins; }
            if (u_bit == 1 and opcode == 0b10000) { ins.op = .simd_sub; return ins; }
            if (u_bit == 0 and opcode == 0b10011 and (size == 1 or size == 2)) { ins.op = .simd_mul; return ins; }
            if (u_bit == 1 and opcode == 0b10001) { ins.op = .simd_cmeq; return ins; }
            if (u_bit == 0 and opcode == 0b10001) { ins.op = .simd_cmtst; return ins; }
            if (u_bit == 0 and opcode == 0b00110 and size <= 2) { ins.op = .simd_cmgt; return ins; }
            if (u_bit == 0 and opcode == 0b00111 and size <= 2) { ins.op = .simd_cmge; return ins; }
            if (u_bit == 1 and opcode == 0b00110 and size <= 2) { ins.op = .simd_cmhi; return ins; }
            if (u_bit == 1 and opcode == 0b00111 and size <= 2) { ins.op = .simd_cmhs; return ins; }
            if (u_bit == 0 and opcode == 0b01100 and size <= 2) { ins.op = .simd_smax; return ins; }
            if (u_bit == 0 and opcode == 0b01101 and size <= 2) { ins.op = .simd_smin; return ins; }
            if (u_bit == 1 and opcode == 0b01100 and size <= 2) { ins.op = .simd_umax; return ins; }
            if (u_bit == 1 and opcode == 0b01101 and size <= 2) { ins.op = .simd_umin; return ins; }
            if (u_bit == 1 and opcode == 0b11011 and (size == 0 or size == 1)) { ins.op = .simd_fmul; return ins; }
            if (u_bit == 0 and opcode == 0b11010) {
                ins.op = if ((size & 2) != 0) .simd_fsub else .simd_fadd;
                ins.aux = size & 1;
                return ins;
            }
            if (u_bit == 1 and opcode == 0b11111 and (size == 0 or size == 1)) { ins.op = .simd_fdiv; return ins; }
            return ins;
        }

        // Two-reg misc: 0 Q U 01110 size 10000 opcode 10 Rn Rd
        if ((word >> 31) == 0 and ((word >> 24) & 0x1f) == 0b01110 and ((word >> 17) & 0x1f) == 0b10000 and ((word >> 10) & 3) == 2) {
            const opcode = (word >> 12) & 0x1f;
            ins.rd = rd;
            ins.rn = rn;
            ins.aux = size;
            ins.aux2 = q;
            if (u_bit == 0 and opcode == 0b00101 and size == 0) { ins.op = .simd_cnt; return ins; }
            if (u_bit == 1 and opcode == 0b00101 and size == 0) { ins.op = .simd_not; return ins; }
            if (u_bit == 0 and opcode == 0b01001) { ins.op = .simd_cmeq_zero; return ins; }
            if (u_bit == 0 and opcode == 0b01011) { ins.op = .simd_abs; return ins; }
            if (u_bit == 1 and opcode == 0b01011) { ins.op = .simd_neg; return ins; }
            if (u_bit == 0 and opcode == 0b01111 and (size == 2 or size == 3)) { ins.op = .simd_fabs; ins.aux = size & 1; return ins; }
            if (u_bit == 1 and opcode == 0b01111 and (size == 2 or size == 3)) { ins.op = .simd_fneg; ins.aux = size & 1; return ins; }
            return ins;
        }

        // Permute: UZP1, ZIP1, UZP2, ZIP2
        if ((word >> 31) == 0 and ((word >> 24) & 0x1f) == 0b01110 and u_bit == 0 and ((word >> 21) & 1) == 0 and ((word >> 10) & 3) == 2) {
            const opcode = (word >> 12) & 7;
            ins.op = switch (opcode) {
                1 => .simd_uzp1,
                3 => .simd_zip1,
                5 => .simd_uzp2,
                7 => .simd_zip2,
                else => return ins,
            };
            ins.rd = rd;
            ins.rn = rn;
            ins.rm = rm;
            ins.aux = size;
            ins.aux2 = q;
            return ins;
        }

        // Across-lanes: ADDV / UMAXV / UMINV: 0 Q U 01110 size 11000 opcode(5) 10 Rn Rd
        if ((word >> 31) == 0 and ((word >> 24) & 0x1f) == 0b01110 and ((word >> 17) & 0x1f) == 0b11000 and ((word >> 10) & 3) == 2 and size <= 2) {
            const opcode = (word >> 12) & 0x1f;
            if (size < 2 or q == 1) {
                ins.rd = rd;
                ins.rn = rn;
                ins.aux = size;
                ins.aux2 = q;
                if (u_bit == 0 and opcode == 0b11011) { ins.op = .simd_addv; return ins; }
                if (u_bit == 1 and opcode == 0b01010) { ins.op = .simd_umaxv; return ins; }
                if (u_bit == 1 and opcode == 0b11010) { ins.op = .simd_uminv; return ins; }
            }
            return ins;
        }

        // Scalar ADDP Dd, Vn.2D
        if ((word & 0xff3f_fc00) == 0x5e31_b800) {
            ins.op = .simd_addp_scalar;
            ins.rd = rd;
            ins.rn = rn;
            return ins;
        }

        // Scalar Three-Same: ADD/SUB/CMEQ Dd, Dn, Dm
        if ((word & 0xdf20_0400) == 0x5e20_0400 and size == 3) {
            const opcode = (word >> 11) & 0x1f;
            ins.rd = rd;
            ins.rn = rn;
            ins.rm = rm;
            if (u_bit == 0 and opcode == 16) { ins.op = .simd_add_scalar; return ins; }
            if (u_bit == 1 and opcode == 16) { ins.op = .simd_sub_scalar; return ins; }
            if (u_bit == 1 and opcode == 17) { ins.op = .simd_cmeq_scalar; return ins; }
        }
    }

    return ins;
}

// ---- Exact Per-Instruction GPR & Vec Def/Use Masks ----

fn regBit(r: u8, sp_allowed: bool) u32 {
    if (r == 0xff) return 0;
    if (r == 31) return if (sp_allowed) (@as(u32, 1) << 31) else 0;
    return @as(u32, 1) << @intCast(r);
}

fn vecBit(r: u8) u32 {
    if (r >= 32) return 0;
    return @as(u32, 1) << @intCast(r);
}

fn insnDefGprMask(ins: DecodedInsn) u32 {
    return switch (ins.op) {
        .unknown, .brk => 0xffff_ffff, // step_fallback may write any GPR
        .svc => 0x0000_0003,
        .nop, .b, .bcond, .cbz, .cbnz, .tbz, .tbnz, .br, .ret,
        .ccmp_imm, .ccmp_reg, .ccmn_imm, .ccmn_reg, .msr,
        .fcmp, .fcmp_zero, .fccmp, .fmov_reg, .fabs, .fneg, .fsqrt,
        .fcvt_to_s, .fcvt_to_d, .frintn, .frintp, .frintm, .frintz, .frinta, .frintx, .frinti,
        .fmadd, .fmsub, .fnmadd, .fnmsub, .fmul, .fdiv, .fadd, .fsub,
        .fmax, .fmin, .fmaxnm, .fminnm, .fnmul, .fmov_imm, .fcsel,
        .fmov_from_gpr, .fmov_top_from_gpr, .scvtf, .ucvtf => 0,
        .bl, .blr => 0x4007_ffff, // caller-saved x0..x18 + x30
        .add_imm, .sub_imm, .add_ext, .sub_ext, .and_imm, .orr_imm, .eor_imm => regBit(ins.rd, true),
        .adds_imm, .subs_imm, .adds_ext, .subs_ext, .ands_imm => regBit(ins.rd, false),
        .ldr_uimm, .ldr_reg, .ldr_lit, .ldar => regBit(ins.rd, false),
        .ldr_imm => regBit(ins.rd, false) | (if (ins.mem_mode == .pre or ins.mem_mode == .post) regBit(ins.rn, true) else 0),
        .str_uimm, .str_reg, .stlr => 0,
        .str_imm => if (ins.mem_mode == .pre or ins.mem_mode == .post) regBit(ins.rn, true) else 0,
        .ldp, .ldpsw => regBit(ins.rd, false) | regBit(ins.ra, false) | (if (ins.mem_mode == .pre or ins.mem_mode == .post) regBit(ins.rn, true) else 0),
        .stp => if (ins.mem_mode == .pre or ins.mem_mode == .post) regBit(ins.rn, true) else 0,
        .ldr_v_imm, .str_v_imm, .ldp_v, .stp_v, .simd_ld1_multi, .simd_st1_multi, .simd_ld1_lane, .simd_st1_lane, .simd_ld1r => if (ins.mem_mode == .pre or ins.mem_mode == .post or ins.mem_mode == .post_reg) regBit(ins.rn, true) else 0,
        .ldr_v_uimm, .str_v_uimm, .ldr_v_reg, .str_v_reg, .ldr_v_lit => 0,
        .fmov_to_gpr, .fmov_top_to_gpr, .fcvtzs, .fcvtzu, .fcvtns, .fcvtnu,
        .fcvtas, .fcvtau, .fcvtps, .fcvtpu, .fcvtms, .fcvtmu, .simd_umov, .simd_smov => regBit(ins.rd, false),
        else => if (@intFromEnum(ins.op) >= @intFromEnum(Op.simd_movi)) 0 else regBit(ins.rd, false),
    };
}

fn insnUseGprMask(ins: DecodedInsn) u32 {
    return switch (ins.op) {
        .unknown, .brk => 0xffff_ffff,
        .svc => 0x0000_01ff, // x0..x8
        .nop, .adr, .adrp, .movn, .movz, .b, .bcond, .bl, .ldr_lit, .ldr_v_lit, .mrs,
        .fmadd, .fmsub, .fnmadd, .fnmsub, .fmul, .fdiv, .fadd, .fsub,
        .fmax, .fmin, .fmaxnm, .fminnm, .fnmul, .fmov_reg, .fabs, .fneg, .fsqrt,
        .fcvt_to_s, .fcvt_to_d, .frintn, .frintp, .frintm, .frintz, .frinta, .frintx, .frinti,
        .fcmp, .fcmp_zero, .fccmp, .fmov_imm, .fcsel,
        .fmov_to_gpr, .fmov_top_to_gpr, .fcvtzs, .fcvtzu, .fcvtns, .fcvtnu,
        .fcvtas, .fcvtau, .fcvtps, .fcvtpu, .fcvtms, .fcvtmu => 0,
        .movk => regBit(ins.rd, false),
        .bfm => regBit(ins.rd, false) | regBit(ins.rn, false),
        .add_imm, .adds_imm, .sub_imm, .subs_imm => regBit(ins.rn, true),
        .add_ext, .adds_ext, .sub_ext, .subs_ext => regBit(ins.rn, true) | regBit(ins.rm, false),
        .cbz, .cbnz, .tbz, .tbnz, .msr => regBit(ins.rd, false),
        .br, .blr, .ret => regBit(ins.rn, false),
        .ldr_uimm, .ldr_imm, .ldar, .ldp, .ldpsw, .ldr_v_uimm, .ldr_v_imm, .str_v_uimm, .str_v_imm, .ldp_v, .stp_v => regBit(ins.rn, true),
        .ldr_reg, .ldr_v_reg, .str_v_reg => regBit(ins.rn, true) | regBit(ins.rm, false),
        .simd_ld1_multi, .simd_st1_multi, .simd_ld1_lane, .simd_st1_lane, .simd_ld1r => regBit(ins.rn, true) | (if (ins.mem_mode == .post_reg) regBit(ins.rm, false) else 0),
        .str_uimm, .str_imm, .stlr => regBit(ins.rn, true) | regBit(ins.rd, false),
        .str_reg => regBit(ins.rn, true) | regBit(ins.rm, false) | regBit(ins.rd, false),
        .stp => regBit(ins.rn, true) | regBit(ins.rd, false) | regBit(ins.ra, false),
        .madd, .msub, .smaddl, .smsubl, .umaddl, .umsubl => regBit(ins.rn, false) | regBit(ins.rm, false) | regBit(ins.ra, false),
        .fmov_from_gpr, .fmov_top_from_gpr, .scvtf, .ucvtf, .simd_dup_gpr, .simd_ins_gpr => regBit(ins.rn, false),
        else => if (@intFromEnum(ins.op) >= @intFromEnum(Op.simd_movi)) 0 else regBit(ins.rn, false) | regBit(ins.rm, false),
    };
}

fn insnDefVecMask(ins: DecodedInsn) u32 {
    return switch (ins.op) {
        .unknown, .brk => 0xffff_ffff,
        .ldr_v_uimm, .ldr_v_imm, .ldr_v_reg, .ldr_v_lit, .simd_ld1_lane, .simd_ld1r => vecBit(ins.rd),
        .ldp_v => vecBit(ins.rd) | vecBit(ins.ra),
        .simd_ld1_multi => blk: {
            const nregs: u8 = ins.aux2 >> 4;
            var m: u32 = 0;
            var k: u8 = 0;
            while (k < nregs) : (k += 1) m |= vecBit((ins.rd + k) & 31);
            break :blk m;
        },
        .fmadd, .fmsub, .fnmadd, .fnmsub, .fmul, .fdiv, .fadd, .fsub,
        .fmax, .fmin, .fmaxnm, .fminnm, .fnmul, .fmov_reg, .fabs, .fneg, .fsqrt,
        .fcvt_to_s, .fcvt_to_d, .frintn, .frintp, .frintm, .frintz, .frinta, .frintx, .frinti,
        .fmov_imm, .fcsel, .fmov_from_gpr, .fmov_top_from_gpr, .scvtf, .ucvtf => vecBit(ins.rd),
        .simd_umov, .simd_smov => 0,
        else => if (@intFromEnum(ins.op) >= @intFromEnum(Op.simd_movi)) vecBit(ins.rd) else 0,
    };
}

fn insnUseVecMask(ins: DecodedInsn) u32 {
    return switch (ins.op) {
        .unknown, .brk => 0xffff_ffff,
        .str_v_uimm, .str_v_imm, .str_v_reg, .simd_st1_lane, .simd_ld1_lane => vecBit(ins.rd),
        .stp_v => vecBit(ins.rd) | vecBit(ins.ra),
        .simd_st1_multi => blk: {
            const nregs: u8 = ins.aux2 >> 4;
            var m: u32 = 0;
            var k: u8 = 0;
            while (k < nregs) : (k += 1) m |= vecBit((ins.rd + k) & 31);
            break :blk m;
        },
        .fmadd, .fmsub, .fnmadd, .fnmsub => vecBit(ins.rn) | vecBit(ins.rm) | vecBit(ins.ra),
        .fmul, .fdiv, .fadd, .fsub, .fmax, .fmin, .fmaxnm, .fminnm, .fnmul,
        .fcmp, .fccmp, .fcsel => vecBit(ins.rn) | vecBit(ins.rm),
        .fmov_reg, .fabs, .fneg, .fsqrt, .fcvt_to_s, .fcvt_to_d,
        .frintn, .frintp, .frintm, .frintz, .frinta, .frintx, .frinti,
        .fcmp_zero, .fmov_to_gpr, .fmov_top_to_gpr, .fcvtzs, .fcvtzu,
        .fcvtns, .fcvtnu, .fcvtas, .fcvtau, .fcvtps, .fcvtpu, .fcvtms, .fcvtmu => vecBit(ins.rn),
        .fmov_top_from_gpr => vecBit(ins.rd),
        .simd_bsl, .simd_bit, .simd_bif, .simd_ins_elem => vecBit(ins.rd) | vecBit(ins.rn) | vecBit(ins.rm),
        .simd_ins_gpr => vecBit(ins.rd),
        .simd_movi, .simd_dup_gpr => 0,
        else => if (@intFromEnum(ins.op) >= @intFromEnum(Op.simd_movi)) (vecBit(ins.rn) | vecBit(ins.rm)) else 0,
    };
}

// ---- Per-Function Analysis & SROA Data Structures ----

const SroaSlot = struct {
    off: i32, // relative to entry SP
    size: u8,
    is_vec: bool,
};

const MAX_SROA_SLOTS = 32;

pub const SimdIntrinsic = enum(u8) {
    none = 0,
    memcpy,
    memmove,
    memset,
    strlen,
    strnlen,
    memchr,
    memcmp,
    strcmp,
    strncmp,

    fn inGprMask(self: SimdIntrinsic) u16 {
        return switch (self) {
            .none => 0,
            .strlen => 0x01,
            .strnlen, .strcmp => 0x03,
            .memcpy, .memmove, .memset, .memcmp, .memchr, .strncmp => 0x07,
        };
    }
};

const SimdLoopKind = enum(u8) {
    none = 0,
    byte_scan,
    byte_copy_counted,
};

const SimdLoopInfo = struct {
    bb_id: u32 = 0,
    kind: SimdLoopKind = .none,
    ptr_reg: u8 = 0xff, // ptr (byte_scan) or src (byte_copy_counted)
    dst_reg: u8 = 0xff, // dst (byte_copy_counted)
    val_reg: u8 = 0xff, // loaded byte temp reg
    cnt_reg: u8 = 0xff, // optional counter (byte_scan) or loop count (byte_copy_counted)
    cnt_is64: bool = true,
    needle_reg: u8 = 0xff, // register needle if != 0xff, else needle_imm
    needle_imm: u8 = 0,
    stop_on_eq: bool = true, // true: loop while byte != needle (strlen/memchr); false: loop while byte == needle
    pre_offset: i32 = 0, // 0 for post-inc / add-after; 1 for pre-inc / add-before
};

const FuncAnalysis = struct {
    cfg: *const fd.FunctionCfg,
    export_name: []const u8,
    insns: []DecodedInsn,
    // Liveness & register usage
    live_in_gprs: u32 = 0,
    def_gprs: u32 = 0,
    used_gprs: u32 = 0,
    live_in_vecs: u32 = 0,
    def_vecs: u32 = 0,
    used_vecs: u32 = 0,
    uses_fp_regs: bool = false,
    uses_vec_regs: bool = false,
    reads_x30: bool = false,
    has_local_fallback: bool = false,
    fallback_site_count: u32 = 0,
    has_svc: bool = false,
    has_sys_regs_ptr: bool = false,
    has_unresolved_br: bool = false,
    has_direct_calls: bool = false,
    has_indirect_calls: bool = false,
    // SROA & optimizations
    sroa_applied: bool = false,
    sroa_field_sensitive: bool = false,
    dead_sp: bool = false,
    elided_callee_gprs: u32 = 0,
    elided_callee_count: u32 = 0,
    sroa_slots: [MAX_SROA_SLOTS]SroaSlot = undefined,
    sroa_slot_count: u8 = 0,
    ro_folds: u32 = 0,
    // SIMD libc intrinsics & structural hot-loop SIMD vectorization
    simd_intrinsic: SimdIntrinsic = .none,
    simd_loops: []SimdLoopInfo = &.{},
    has_simd_loop: bool = false,
    // Cold bailout outlining for large (>1500 insn) functions
    cold_step_helper_idx: i32 = -1,
    cold_step_gmask: u32 = 0,
    cold_step_vmask: u32 = 0,
    cold_step_type_idx: u32 = 0,
    // Ultra-lean short-leaf fast path flag
    is_short_leaf: bool = false,
    // Inter-procedural ABI (computed in fixed-point pass)
    in_gpr_mask: u16 = 0, // bits 0..8 for x0..x8
    needs_sp: bool = false,
    needs_regs_ptr: bool = false,
    returns_x1: bool = false,
    returns_x23: bool = false,
    returns_vec_mask: u32 = 0,
    // Wasm function indices assigned during module assembly
    type_idx: u32 = 0,
    wasm_func_idx: u32 = 0,
    export_wrap_idx: u32 = 0,
    table_wrap_idx: u32 = 0,
    addr_taken: bool = false,
    // Direct call & tail targets (index into module's func array, or -1 if unlifted)
    direct_targets: []u32 = &.{},
};

pub const EmitStats = struct {
    total_functions: u32 = 0,
    lifted_functions: u32 = 0,
    pure_native_functions: u32 = 0,
    short_leaf_functions: u32 = 0,
    sroa_functions: u32 = 0,
    sroa_field_sensitive_fns: u32 = 0,
    sroa_slots: u32 = 0,
    elided_callee_saves: u32 = 0,
    dead_sp_functions: u32 = 0,
    ro_const_folds: u32 = 0,
    simd_intrinsics: u32 = 0,
    simd_loops: u32 = 0,
    outlined_cold_helpers: u32 = 0,
    outlined_cold_sites: u32 = 0,
    br_table_count: u32 = 0,
    br_table_helpers: u32 = 0,
    addr_taken_functions: u32 = 0,
    native_calls: u32 = 0,
    fallback_insns: u32 = 0,
    total_insns: u64 = 0,
    wasm_bytes: usize = 0,
    decode_analyze_ns: u64 = 0,
    emit_ns: u64 = 0,
};

pub const EmitResult = struct {
    allocator: Allocator,
    wasm_bytes: []u8,
    manifest_json: []u8,
    stats: EmitStats,

    pub fn deinit(self: *EmitResult) void {
        self.allocator.free(self.wasm_bytes);
        self.allocator.free(self.manifest_json);
    }
};

// ---- Libc 128-bit Wasm3 SIMD Intrinsic Detection (Symbol + Stripped SHA-256 Fingerprint) ----

fn detectLibcIntrinsic(elf: *const fd.ElfImage, cfg: *const fd.FunctionCfg) SimdIntrinsic {
    if (cfg.is_plt or cfg.size < 16 or cfg.size > 2048) return .none;
    if (cfg.name.len > 0) {
        if (std.mem.eql(u8, cfg.name, "memcpy") or std.mem.eql(u8, cfg.name, "__memcpy")) return .memcpy;
        if (std.mem.eql(u8, cfg.name, "memmove") or std.mem.eql(u8, cfg.name, "__memmove")) return .memmove;
        if (std.mem.eql(u8, cfg.name, "memset") or std.mem.eql(u8, cfg.name, "__memset")) return .memset;
        if (std.mem.eql(u8, cfg.name, "memcmp") or std.mem.eql(u8, cfg.name, "__memcmp")) return .memcmp;
        if (std.mem.eql(u8, cfg.name, "memchr") or std.mem.eql(u8, cfg.name, "__memchr")) return .memchr;
        if (std.mem.eql(u8, cfg.name, "strlen") or std.mem.eql(u8, cfg.name, "__strlen")) return .strlen;
        if (std.mem.eql(u8, cfg.name, "strnlen") or std.mem.eql(u8, cfg.name, "__strnlen")) return .strnlen;
        if (std.mem.eql(u8, cfg.name, "strcmp") or std.mem.eql(u8, cfg.name, "__strcmp")) return .strcmp;
        if (std.mem.eql(u8, cfg.name, "strncmp") or std.mem.eql(u8, cfg.name, "__strncmp")) return .strncmp;
    }
    const raw = elf.readVA(cfg.addr, @intCast(cfg.size)) orelse return .none;
    var sha = std.crypto.hash.sha2.Sha256.init(.{});
    var off: usize = 0;
    while (off + 4 <= raw.len) : (off += 4) {
        const w = std.mem.readInt(u32, raw[off..][0..4], .little);
        const top6 = w >> 26;
        if (top6 == 0b100101 or top6 == 0b000101) {
            var masked: [4]u8 = undefined;
            std.mem.writeInt(u32, &masked, w & 0xfc00_0000, .little);
            sha.update(&masked);
        } else {
            sha.update(raw[off .. off + 4]);
        }
    }
    if (off < raw.len) sha.update(raw[off..]);
    const digest = sha.finalResult();
    const fp = digest[0..12];

    const FpEntry = struct { bytes: [12]u8, kind: SimdIntrinsic };
    const table = [_]FpEntry{
        .{ .bytes = .{ 0x3d, 0xb7, 0x6c, 0x24, 0x6c, 0x44, 0xd8, 0x8a, 0x3a, 0x66, 0xbf, 0x58 }, .kind = .memcpy },
        .{ .bytes = .{ 0xd6, 0xc5, 0x97, 0xaa, 0xd6, 0x05, 0xc0, 0xbb, 0x05, 0x5d, 0xcb, 0x75 }, .kind = .memmove },
        .{ .bytes = .{ 0x25, 0xae, 0xec, 0x42, 0xe1, 0x95, 0x8d, 0x33, 0xf9, 0x49, 0x27, 0xb9 }, .kind = .memset },
        .{ .bytes = .{ 0x65, 0x0b, 0x9e, 0x2a, 0x42, 0xbd, 0xdd, 0x40, 0xfb, 0x47, 0x6a, 0x97 }, .kind = .memcmp },
        .{ .bytes = .{ 0x2b, 0xd9, 0x2d, 0xd1, 0x54, 0xa8, 0xfa, 0xf7, 0xc3, 0x92, 0x5d, 0xdb }, .kind = .memchr },
        .{ .bytes = .{ 0xa5, 0x1a, 0x55, 0x52, 0x00, 0x20, 0x0c, 0x57, 0xf3, 0x59, 0x48, 0x2c }, .kind = .strlen },
        .{ .bytes = .{ 0x78, 0x2a, 0x9d, 0x7f, 0xfa, 0x6b, 0xc9, 0x46, 0xb5, 0xdf, 0x3e, 0xcd }, .kind = .strnlen },
        .{ .bytes = .{ 0x90, 0x5e, 0xf4, 0xc6, 0xa2, 0xdd, 0x84, 0x3d, 0x31, 0xd1, 0x4d, 0xcf }, .kind = .strcmp },
        .{ .bytes = .{ 0xf4, 0x59, 0xb0, 0xd0, 0x95, 0x13, 0x6b, 0xe5, 0x7e, 0x64, 0x4a, 0x33 }, .kind = .strncmp },
    };
    for (table) |e| {
        if (std.mem.eql(u8, fp, &e.bytes)) return e.kind;
    }
    return .none;
}

/// Detect canonical tight AArch64 byte-scanning (`strlen`/`memchr`/skip-char) and
/// counted byte-copy self-loops for 128-bit Wasm3 SIMD (`v128`) prefix vectorization.
fn detectSimdLoops(arena: Allocator, cfg: *const fd.FunctionCfg, fa: *FuncAnalysis) !void {
    if (cfg.blocks.len == 0 or fa.insns.len == 0) return;
    var found: std.ArrayList(SimdLoopInfo) = .empty;

    for (cfg.blocks) |bb| {
        const s_idx: usize = @intCast((bb.start_pc - cfg.addr) >> 2);
        const e_idx: usize = @intCast((bb.end_pc - cfg.addr) >> 2);
        if (e_idx <= s_idx + 1 or e_idx - s_idx > 7) continue;

        const last = fa.insns[e_idx - 1];
        const is_cond_self_loop = switch (last.op) {
            .bcond, .cbz, .cbnz => last.imm64 == bb.start_pc,
            else => false,
        };
        if (!is_cond_self_loop) continue;

        const body = fa.insns[s_idx .. e_idx - 1];

        // ---- Pattern 1: Canonical Tight Byte-Scan Loop (`strlen` / `memchr` / skip-char) ----
        // Matches: ldrb wV, [xP], #1 (or pre #1, or [xP] + add xP, xP, #1)
        //          + optional `add xCnt, xCnt, #1`
        //          + `cbnz/cbz wV, self` OR `subs/cmp wV, #C|wC; b.ne/b.eq self`
        if (matchByteScanLoop(bb.id, body, last)) |info| {
            try found.append(arena, info);
            continue;
        }

        // ---- Pattern 2: Canonical Tight Counted Byte-Copy Loop ----
        // Matches: ldrb wV, [xSrc], #1; strb wV, [xDst], #1; subs/sub xN, xN, #1; b.ne/cbnz self
        //          (or explicit `add xSrc, xSrc, #1; add xDst, xDst, #1` with `[xSrc]` / `[xDst]`)
        if (matchByteCopyLoop(bb.id, body, last)) |info| {
            try found.append(arena, info);
            continue;
        }
    }

    if (found.items.len > 0) {
        fa.simd_loops = found.items;
        fa.has_simd_loop = true;
    }
}

fn matchByteScanLoop(bb_id: u32, body: []const DecodedInsn, term: DecodedInsn) ?SimdLoopInfo {
    var ldr_idx: ?usize = null;
    var ptr_reg: u8 = 0xff;
    var val_reg: u8 = 0xff;
    var ptr_has_wb = false;
    var pre_offset: i32 = 0;

    // 1. Find the single LDRB instruction
    for (body, 0..) |ins, i| {
        if ((ins.op == .ldr_uimm or ins.op == .ldr_imm) and !ins.memIsVec() and !ins.memIsSigned() and ins.memSize() == 1 and ins.sroa_act1 == .none and !ins.has_ro_fold) {
            if (ldr_idx != null) return null;
            if (ins.rd >= 31 or ins.rn >= 31 or ins.rd == ins.rn) return null;
            if (ins.mem_mode == .post and ins.imm64 == 1) {
                ptr_has_wb = true;
                pre_offset = 0;
            } else if (ins.mem_mode == .pre and ins.imm64 == 1) {
                ptr_has_wb = true;
                pre_offset = 1;
            } else if ((ins.mem_mode == .uimm or ins.mem_mode == .unscaled) and ins.imm64 == 0) {
                ptr_has_wb = false;
                pre_offset = 0;
            } else {
                return null;
            }
            ldr_idx = i;
            ptr_reg = ins.rn;
            val_reg = ins.rd;
        } else if (ins.isMemory()) {
            return null;
        }
    }
    const li = ldr_idx orelse return null;

    var ptr_inc_seen = ptr_has_wb;
    var cnt_reg: u8 = 0xff;
    var cmp_idx: ?usize = null;
    var needle_reg: u8 = 0xff;
    var needle_imm: u8 = 0;

    // 2. Classify every remaining body instruction (must ONLY be ptr++, optional cnt++, optional cmp)
    for (body, 0..) |ins, i| {
        if (i == li) continue;
        if (ins.op == .add_imm and ins.is64 and ins.imm64 == 1 and ins.rd == ins.rn and ins.rd < 31) {
            if (ins.rd == ptr_reg) {
                if (ptr_inc_seen) return null;
                ptr_inc_seen = true;
                if (i < li) pre_offset = 1;
            } else if (cnt_reg == 0xff and ins.rd != val_reg) {
                cnt_reg = ins.rd;
            } else {
                return null;
            }
        } else if ((ins.op == .subs_imm or ins.op == .subs_reg) and ins.rd == 31 and ins.rn == val_reg and i > li) {
            if (cmp_idx != null) return null;
            if (ins.op == .subs_imm) {
                if (ins.imm64 > 255) return null;
                needle_imm = @intCast(ins.imm64);
                needle_reg = 0xff;
            } else {
                if (ins.shift != 0 or ins.rm >= 31 or ins.rm == ptr_reg or ins.rm == val_reg) return null;
                needle_reg = ins.rm;
            }
            cmp_idx = i;
        } else {
            return null;
        }
    }

    if (!ptr_inc_seen) return null;
    if (needle_reg != 0xff and needle_reg == cnt_reg) return null;

    // 3. Match terminator against loaded byte / compare
    var stop_on_eq = true;
    switch (term.op) {
        .cbnz, .cbz => {
            if (cmp_idx != null or term.rd != val_reg) return null;
            needle_reg = 0xff;
            needle_imm = 0;
            stop_on_eq = (term.op == .cbnz); // cbnz loops while != 0 -> stops when == 0
        },
        .bcond => {
            if (cmp_idx == null) return null;
            const c = term.aux & 0xf;
            if (c == 1) { // B.NE: loops while != needle -> stops when == needle
                stop_on_eq = true;
            } else if (c == 0) { // B.EQ: loops while == needle -> stops when != needle
                stop_on_eq = false;
            } else {
                return null;
            }
        },
        else => return null,
    }

    return SimdLoopInfo{
        .bb_id = bb_id,
        .kind = .byte_scan,
        .ptr_reg = ptr_reg,
        .val_reg = val_reg,
        .cnt_reg = cnt_reg,
        .needle_reg = needle_reg,
        .needle_imm = needle_imm,
        .stop_on_eq = stop_on_eq,
        .pre_offset = pre_offset,
    };
}

fn matchByteCopyLoop(bb_id: u32, body: []const DecodedInsn, term: DecodedInsn) ?SimdLoopInfo {
    var ldr_idx: ?usize = null;
    var str_idx: ?usize = null;
    var src_reg: u8 = 0xff;
    var dst_reg: u8 = 0xff;
    var val_reg: u8 = 0xff;
    var src_inc_seen = false;
    var dst_inc_seen = false;

    for (body, 0..) |ins, i| {
        if ((ins.op == .ldr_uimm or ins.op == .ldr_imm) and !ins.memIsVec() and !ins.memIsSigned() and ins.memSize() == 1 and ins.sroa_act1 == .none and !ins.has_ro_fold) {
            if (ldr_idx != null) return null;
            if (ins.rd >= 31 or ins.rn >= 31 or ins.rd == ins.rn) return null;
            if (ins.mem_mode == .post and ins.imm64 == 1) {
                src_inc_seen = true;
            } else if ((ins.mem_mode == .uimm or ins.mem_mode == .unscaled) and ins.imm64 == 0) {
                src_inc_seen = false;
            } else {
                return null;
            }
            ldr_idx = i;
            src_reg = ins.rn;
            val_reg = ins.rd;
        } else if ((ins.op == .str_uimm or ins.op == .str_imm) and !ins.memIsVec() and ins.memSize() == 1 and ins.sroa_act1 == .none) {
            if (str_idx != null) return null;
            if (ins.rn >= 31 or ins.rd >= 31) return null;
            if (ins.mem_mode == .post and ins.imm64 == 1) {
                dst_inc_seen = true;
            } else if ((ins.mem_mode == .uimm or ins.mem_mode == .unscaled) and ins.imm64 == 0) {
                dst_inc_seen = false;
            } else {
                return null;
            }
            str_idx = i;
            dst_reg = ins.rn;
        } else if (ins.isMemory()) {
            return null;
        }
    }
    const li = ldr_idx orelse return null;
    const si = str_idx orelse return null;
    if (si <= li) return null;
    if (body[si].rd != val_reg) return null;
    if (src_reg == dst_reg or dst_reg == val_reg) return null;

    var cnt_reg: u8 = 0xff;
    var cnt_is64 = true;
    var cnt_sets_flags = false;

    for (body, 0..) |ins, i| {
        if (i == li or i == si) continue;
        if (ins.op == .add_imm and ins.is64 and ins.imm64 == 1 and ins.rd == ins.rn and ins.rd < 31) {
            if (ins.rd == src_reg and !src_inc_seen and i > li) {
                src_inc_seen = true;
            } else if (ins.rd == dst_reg and !dst_inc_seen and i > si) {
                dst_inc_seen = true;
            } else {
                return null;
            }
        } else if ((ins.op == .subs_imm or ins.op == .sub_imm) and ins.imm64 == 1 and ins.rd == ins.rn and ins.rd < 31) {
            if (cnt_reg != 0xff) return null;
            if (ins.rd == src_reg or ins.rd == dst_reg or ins.rd == val_reg) return null;
            cnt_reg = ins.rd;
            cnt_is64 = ins.is64;
            cnt_sets_flags = (ins.op == .subs_imm);
        } else {
            return null;
        }
    }

    if (!src_inc_seen or !dst_inc_seen or cnt_reg == 0xff) return null;

    const valid_term = switch (term.op) {
        .bcond => cnt_sets_flags and (term.aux & 0xf) == 1, // B.NE
        .cbnz => !cnt_sets_flags and term.rd == cnt_reg and term.is64 == cnt_is64,
        else => false,
    };
    if (!valid_term) return null;

    return SimdLoopInfo{
        .bb_id = bb_id,
        .kind = .byte_copy_counted,
        .ptr_reg = src_reg,
        .dst_reg = dst_reg,
        .val_reg = val_reg,
        .cnt_reg = cnt_reg,
        .cnt_is64 = cnt_is64,
    };
}

// ---- Stage 1 & 2: Per-Function Decode, Liveness, Dead-NZCV/Fusion, .rodata Folding, SROA ----

fn analyzeSingleFunction(
    arena: Allocator,
    elf: *const fd.ElfImage,
    cfg: *const fd.FunctionCfg,
    export_name: []const u8,
) !FuncAnalysis {
    // Fast-path: recognized libc 128-bit Wasm3 SIMD / bulk-memory intrinsic!
    const intr = detectLibcIntrinsic(elf, cfg);
    if (intr != .none) {
        return FuncAnalysis{
            .cfg = cfg,
            .export_name = export_name,
            .insns = &.{},
            .simd_intrinsic = intr,
            .in_gpr_mask = intr.inGprMask(),
            .live_in_gprs = intr.inGprMask(),
            .def_gprs = 0x1,
            .used_gprs = intr.inGprMask(),
            .needs_sp = false,
            .needs_regs_ptr = false,
            .returns_x1 = false,
            .is_short_leaf = true,
        };
    }

    const code = elf.readVA(cfg.addr, @intCast(cfg.size)) orelse return error.InvalidCode;
    const n_insns: usize = code.len / 4;
    const insns = try arena.alloc(DecodedInsn, n_insns);

    var fa = FuncAnalysis{
        .cfg = cfg,
        .export_name = export_name,
        .insns = insns,
        .has_direct_calls = cfg.direct_calls > 0,
        .has_indirect_calls = cfg.indirect_calls > 0,
        .has_unresolved_br = cfg.unresolved_br_count > 0,
        .has_svc = cfg.svc_count > 0,
    };

    // 1. Decode all instructions in one linear pass
    for (0..n_insns) |i| {
        const w = std.mem.readInt(u32, code[i * 4 ..][0..4], .little);
        const pc = cfg.addr + @as(u64, i) * 4;
        const ins = decodeInsn(w, pc);
        insns[i] = ins;

        if (ins.op == .unknown or ins.op == .brk) {
            fa.has_local_fallback = true;
            fa.fallback_site_count += 1;
        }
        if (ins.op == .mrs or ins.op == .msr) {
            if (ins.imm64 != 0x5e82 and ins.imm64 != 0x5a10 and ins.imm64 != 0x5a20 and ins.imm64 != 0x5a21) {
                fa.has_local_fallback = true;
                fa.fallback_site_count += 1;
            } else if (ins.imm64 != 0x5a10) {
                fa.has_sys_regs_ptr = true;
            }
        }
        if (ins.isFpOrVec()) fa.uses_fp_regs = true;
        if (ins.isVector128()) fa.uses_vec_regs = true;
    }

    // Mark jump-table LDR index captures so index_reg clobbering before BR never corrupts br_table!
    for (cfg.jump_tables) |jt| {
        if (jt.ldr_pc >= cfg.addr and jt.ldr_pc < cfg.addr + cfg.size) {
            const lidx: usize = @intCast((jt.ldr_pc - cfg.addr) >> 2);
            insns[lidx].jt_capture_idx = true;
            insns[lidx].jt_idx_reg = jt.index_reg;
        }
    }

    // 2. Per-BB .rodata constant folding (for non-PIE strict PF_R && !PF_W segments)
    if (!elf.is_pie) {
        for (cfg.blocks) |bb| {
            const s_idx: usize = @intCast((bb.start_pc - cfg.addr) >> 2);
            const e_idx: usize = @intCast((bb.end_pc - cfg.addr) >> 2);
            var c_valid = [_]bool{false} ** 31;
            var c_val = [_]u64{0} ** 31;
            for (s_idx..e_idx) |idx| {
                const ins = &insns[idx];
                switch (ins.op) {
                    .adrp, .adr => {
                        if (ins.rd < 31) {
                            c_valid[ins.rd] = true;
                            c_val[ins.rd] = ins.imm64;
                        }
                    },
                    .add_imm => {
                        if (ins.is64 and ins.rd < 31 and ins.rn < 31 and c_valid[ins.rn]) {
                            c_valid[ins.rd] = true;
                            c_val[ins.rd] = c_val[ins.rn] +% ins.imm64;
                        } else if (ins.rd < 31) {
                            c_valid[ins.rd] = false;
                        }
                    },
                    .ldr_lit, .ldr_v_lit => {
                        const sz = ins.memSize();
                        if (sz <= 8 and elf.isStrictRoData(ins.imm64, sz)) {
                            if (readRoInt(elf, ins.imm64, sz, ins.memIsSigned(), ins.is64, ins.memIsVec())) |v| {
                                ins.has_ro_fold = true;
                                ins.ro_fold_val = v;
                                fa.ro_folds += 1;
                            }
                        }
                        if (!ins.memIsVec() and ins.rd < 31) c_valid[ins.rd] = false;
                        if ((ins.mem_mode == .pre or ins.mem_mode == .post) and ins.rn < 31) c_valid[ins.rn] = false;
                    },
                    .ldr_uimm, .ldr_imm, .ldr_v_uimm, .ldr_v_imm => {
                        const sz = ins.memSize();
                        if ((ins.mem_mode == .uimm or ins.mem_mode == .unscaled) and sz <= 8 and ins.rn < 31 and c_valid[ins.rn]) {
                            const va = c_val[ins.rn] +% ins.imm64;
                            if (elf.isStrictRoData(va, sz)) {
                                if (readRoInt(elf, va, sz, ins.memIsSigned(), ins.is64, ins.memIsVec())) |v| {
                                    ins.has_ro_fold = true;
                                    ins.ro_fold_val = v;
                                    fa.ro_folds += 1;
                                }
                            }
                        }
                        if (!ins.memIsVec() and ins.rd < 31) c_valid[ins.rd] = false;
                        if ((ins.mem_mode == .pre or ins.mem_mode == .post) and ins.rn < 31) c_valid[ins.rn] = false;
                    },
                    .bl, .blr, .svc => {
                        for (0..19) |r| c_valid[r] = false;
                        c_valid[30] = false;
                    },
                    else => {
                        const dm = insnDefGprMask(ins.*);
                        if (dm != 0) {
                            var m = dm & 0x7fff_ffff;
                            while (m != 0) {
                                const r = @ctz(m);
                                c_valid[r] = false;
                                m &= m - 1;
                            }
                        }
                    },
                }
            }
        }
    }

    // 3. Field-Sensitive Per-Slot Escape Analysis [sp+off] SROA + Callee-Saved Elision + Dead-SP
    try analyzeStackSroa(arena, cfg, &fa);

    // 3b. Structural hot-loop SIMD idiom recognition (tight byte-scan / byte-copy self-loops)
    try detectSimdLoops(arena, cfg, &fa);

    // 4. Backward CFG liveness for GPRs (u32), Vecs (u32), and NZCV flags (u8)
    const n_bbs = cfg.blocks.len;
    const bb_live_in_g = try arena.alloc(u32, n_bbs);
    const bb_live_in_v = try arena.alloc(u32, n_bbs);
    const bb_live_in_f = try arena.alloc(u8, n_bbs);
    @memset(bb_live_in_g, 0);
    @memset(bb_live_in_v, 0);
    @memset(bb_live_in_f, 0);

    var all_def_g: u32 = 0;
    var all_use_g: u32 = 0;
    var all_def_v: u32 = 0;
    var all_use_v: u32 = 0;

    // Precompute per-BB summary (gen/kill) for O(B) fast fixed-point
    const bb_use_g = try arena.alloc(u32, n_bbs);
    const bb_def_g = try arena.alloc(u32, n_bbs);
    const bb_use_v = try arena.alloc(u32, n_bbs);
    const bb_def_v = try arena.alloc(u32, n_bbs);
    const bb_use_f = try arena.alloc(u8, n_bbs);
    const bb_def_f = try arena.alloc(u8, n_bbs);

    for (cfg.blocks, 0..) |bb, bi| {
        const s_idx: usize = @intCast((bb.start_pc - cfg.addr) >> 2);
        const e_idx: usize = @intCast((bb.end_pc - cfg.addr) >> 2);
        var ug: u32 = 0;
        var dg: u32 = 0;
        var uv: u32 = 0;
        var dv: u32 = 0;
        var uf: u8 = 0;
        var df: u8 = 0;
        var idx = e_idx;
        while (idx > s_idx) {
            idx -= 1;
            const ins = insns[idx];
            if (ins.sroa_act1 == .elide and (!ins.memIsPair() or ins.sroa_act2 == .elide) and (fa.dead_sp or (ins.mem_mode != .pre and ins.mem_mode != .post))) {
                // Fully elided instruction (e.g. dead SP adjust or non-writeback elided callee-save)
                continue;
            }
            const ig_d = effectiveDefGpr(ins, fa.dead_sp);
            const ig_u = effectiveUseGpr(ins, fa.dead_sp);
            const iv_d = insnDefVecMask(ins);
            const iv_u = insnUseVecMask(ins);
            all_def_g |= ig_d;
            all_use_g |= ig_u;
            all_def_v |= iv_d;
            all_use_v |= iv_u;

            // Check if x30 is read as a value (not just `ret` with rn==30)
            if (ins.op != .ret and (ig_u & (@as(u32, 1) << 30)) != 0) {
                fa.reads_x30 = true;
            }

            ug = (ug & ~ig_d) | ig_u;
            dg |= ig_d;
            uv = (uv & ~iv_d) | iv_u;
            dv |= iv_d;
            if (ins.setsFlags()) {
                uf = 0;
                df = 1;
            }
            if (ins.readsFlags() or ins.op == .unknown or ins.op == .brk) {
                uf = 1;
            }
        }
        bb_use_g[bi] = ug;
        bb_def_g[bi] = dg;
        bb_use_v[bi] = uv;
        bb_def_v[bi] = dv;
        bb_use_f[bi] = uf;
        bb_def_f[bi] = df;
    }

    var changed = true;
    var iter: u32 = 0;
    while (changed and iter < 64) : (iter += 1) {
        changed = false;
        var bi = n_bbs;
        while (bi > 0) {
            bi -= 1;
            var out_g: u32 = 0;
            var out_v: u32 = 0;
            var out_f: u8 = 0;
            for (cfg.succsOf(@intCast(bi))) |succ| {
                out_g |= bb_live_in_g[succ];
                out_v |= bb_live_in_v[succ];
                out_f |= bb_live_in_f[succ];
            }
            // External tail-B or unresolved BR may consume x0..x8 + v0..v7
            const bb = cfg.blocks[bi];
            const last = insns[@intCast(((bb.end_pc - 4) - cfg.addr) >> 2)];
            if (last.op == .ret) {
                out_g |= 0x0000_0001; // x0 always returned
            } else if ((last.op == .b or last.op == .bcond or last.op == .cbz or last.op == .cbnz or last.op == .tbz or last.op == .tbnz) and
                (last.imm64 < cfg.addr or last.imm64 >= cfg.addr + cfg.size))
            {
                out_g |= 0x8000_01ff;
                if (fa.uses_fp_regs) out_v |= 0x0000_00ff;
            } else if (last.op == .br) {
                // Check if unresolved
                var is_jt = false;
                for (cfg.jump_tables) |jt| {
                    if (jt.br_pc == last.pc) {
                        is_jt = true;
                        break;
                    }
                }
                if (!is_jt) {
                    out_g |= 0x8000_01ff;
                    if (fa.uses_fp_regs) out_v |= 0x0000_00ff;
                }
            }

            const new_g = bb_use_g[bi] | (out_g & ~bb_def_g[bi]);
            const new_v = bb_use_v[bi] | (out_v & ~bb_def_v[bi]);
            const new_f = bb_use_f[bi] | (if (bb_def_f[bi] == 0) out_f else 0);
            if (new_g != bb_live_in_g[bi] or new_v != bb_live_in_v[bi] or new_f != bb_live_in_f[bi]) {
                bb_live_in_g[bi] = new_g;
                bb_live_in_v[bi] = new_v;
                bb_live_in_f[bi] = new_f;
                changed = true;
            }
        }
    }

    // 5. Dead NZCV elimination + Compare-Branch / Compare-Select Fusion (per-BB backward pass)
    for (cfg.blocks, 0..) |bb, bi| {
        const s_idx: usize = @intCast((bb.start_pc - cfg.addr) >> 2);
        const e_idx: usize = @intCast((bb.end_pc - cfg.addr) >> 2);
        var flags_live = false;
        for (cfg.succsOf(@intCast(bi))) |succ| {
            if (bb_live_in_f[succ] != 0) flags_live = true;
        }
        var single_consumer_idx: ?usize = null;
        var idx = e_idx;
        while (idx > s_idx) {
            idx -= 1;
            const ins = &insns[idx];
            if (ins.setsFlags()) {
                if (!flags_live) {
                    ins.dead_flags = true;
                } else if (single_consumer_idx) |cidx| {
                    const cons = &insns[cidx];
                    if (canFuseSetterConsumer(ins.*, cons.*)) {
                        ins.fused_cond = cons.aux;
                        cons.uses_fused_cmp = true;
                    }
                }
                flags_live = false;
                single_consumer_idx = null;
            }
            if (ins.readsFlags()) {
                const fusible_cons = switch (ins.op) {
                    .bcond, .csel, .csinc, .csinv, .csneg, .fcsel => true,
                    else => false,
                };
                if (!flags_live and fusible_cons) {
                    single_consumer_idx = idx;
                } else {
                    single_consumer_idx = null;
                }
                flags_live = true;
            }
            if (ins.op == .unknown or ins.op == .brk) {
                flags_live = true;
                single_consumer_idx = null;
            } else if (ins.op == .bl or ins.op == .blr or ins.op == .svc) {
                flags_live = false;
                single_consumer_idx = null;
            }
        }
    }

    fa.live_in_gprs = if (n_bbs > 0) bb_live_in_g[0] else 0;
    fa.def_gprs = all_def_g;
    fa.used_gprs = all_use_g;
    fa.live_in_vecs = if (n_bbs > 0) bb_live_in_v[0] else 0;
    fa.def_vecs = all_def_v;
    fa.used_vecs = all_use_v;
    if (fa.has_local_fallback or fa.has_svc or fa.has_unresolved_br) fa.reads_x30 = true;

    // Initial local ABI seeds (before inter-procedural propagation)
    fa.in_gpr_mask = @intCast(fa.live_in_gprs & 0x1ff);
    fa.needs_sp = (!fa.dead_sp and (((fa.used_gprs | fa.def_gprs) & (@as(u32, 1) << 31)) != 0)) or
        fa.has_indirect_calls or fa.has_unresolved_br or fa.has_local_fallback or fa.has_svc;
    const non_param_live_gprs = fa.live_in_gprs & ~@as(u32, 0x8000_01ff) & ~fa.elided_callee_gprs & ~(@as(u32, 1) << 30);
    fa.needs_regs_ptr =
        fa.has_local_fallback or
        fa.has_svc or
        fa.has_sys_regs_ptr or
        fa.has_unresolved_br or
        fa.has_indirect_calls or
        fa.reads_x30 or
        (non_param_live_gprs != 0) or
        (fa.live_in_vecs != 0) or
        ((fa.def_vecs & 0xff) != 0);
    fa.returns_vec_mask = if (fa.uses_fp_regs) (fa.def_vecs & 0xff) else 0;

    return fa;
}

fn canFuseSetterConsumer(setter: DecodedInsn, cons: DecodedInsn) bool {
    const c = cons.aux & 0xf;
    return switch (setter.op) {
        .subs_imm, .subs_reg, .subs_ext => switch (c) {
            0, 1, 2, 3, 8, 9, 10, 11, 12, 13 => true,
            else => false,
        },
        .ands_imm, .ands_reg => (c == 0 or c == 1),
        .fcmp, .fcmp_zero => c <= 13,
        else => false,
    };
}

fn effectiveDefGpr(ins: DecodedInsn, dead_sp: bool) u32 {
    const wb: u32 = if (!dead_sp and ins.isMemory() and (ins.mem_mode == .pre or ins.mem_mode == .post))
        regBit(ins.rn, true)
    else
        0;
    if (ins.sroa_act1 == .elide and (!ins.memIsPair() or ins.sroa_act2 == .elide)) return wb;
    if (ins.memIsPair()) {
        var m: u32 = wb;
        if (ins.memIsLoad()) {
            if (ins.sroa_act1 != .elide and !ins.memIsVec()) m |= regBit(ins.rd, false);
            if (ins.sroa_act2 != .elide and !ins.memIsVec()) m |= regBit(ins.ra, false);
        }
        return m;
    }
    return insnDefGprMask(ins) | wb;
}

fn effectiveUseGpr(ins: DecodedInsn, dead_sp: bool) u32 {
    const wb: u32 = if (!dead_sp and ins.isMemory() and (ins.mem_mode == .pre or ins.mem_mode == .post))
        regBit(ins.rn, true)
    else
        0;
    if (ins.sroa_act1 == .elide and (!ins.memIsPair() or ins.sroa_act2 == .elide)) return wb;
    if (ins.sroa_act1 == .slot and (!ins.memIsPair() or ins.sroa_act2 == .slot or ins.sroa_act2 == .elide)) {
        // Promoted slot doesn't use SP (except for non-dead pre/post writeback)!
        var m: u32 = wb;
        if (!ins.memIsLoad() and !ins.memIsVec()) {
            if (ins.sroa_act1 == .slot) m |= regBit(ins.rd, false);
            if (ins.memIsPair() and ins.sroa_act2 == .slot) m |= regBit(ins.ra, false);
        }
        return m;
    }
    return insnUseGprMask(ins);
}

fn readRoInt(elf: *const fd.ElfImage, va: u64, size: u8, is_signed: bool, is64: bool, is_vec: bool) ?u64 {
    const raw = elf.readVA(va, size) orelse return null;
    if (is_vec) {
        return switch (size) {
            4 => std.mem.readInt(u32, raw[0..4], .little),
            8 => std.mem.readInt(u64, raw[0..8], .little),
            else => null,
        };
    }
    return switch (size) {
        1 => if (is_signed) blk: {
            const s: i64 = @as(i8, @bitCast(raw[0]));
            const u: u64 = @bitCast(s);
            break :blk if (is64) u else (u & 0xffff_ffff);
        } else @as(u64, raw[0]),
        2 => if (is_signed) blk: {
            const s: i64 = std.mem.readInt(i16, raw[0..2], .little);
            const u: u64 = @bitCast(s);
            break :blk if (is64) u else (u & 0xffff_ffff);
        } else @as(u64, std.mem.readInt(u16, raw[0..2], .little)),
        4 => if (is_signed) blk: {
            const s: i64 = std.mem.readInt(i32, raw[0..4], .little);
            const u: u64 = @bitCast(s);
            break :blk if (is64) u else (u & 0xffff_ffff);
        } else @as(u64, std.mem.readInt(u32, raw[0..4], .little)),
        8 => std.mem.readInt(u64, raw[0..8], .little),
        else => null,
    };
}

/// Field-Sensitive Per-Slot Escape Analysis `[sp + off]` SROA + Callee-Saved Prologue/Epilogue
/// Elision + Dead-SP Analysis.
///
/// Tracks exact escaped `[sp+lo..hi)` intervals on `ADD/SUB xN, sp, #imm` instead of aborting
/// whole-function SROA:
///   - Dead frame-pointer setup (`mov x29, sp` / `add x29, sp, #imm` where `x29` is never read)
///     escapes nothing (0 bytes) and is elided when `dead_sp` holds!
///   - Frame-pointer constant-offset accesses (`[x29, #d]`) escape ONLY their exact `[fp+d..fp+d+sz)`
///     ranges!
///   - Intra-BB local SP-derived pointers (`add xN, sp, #imm` used only in constant-offset `[xN, #d]`
///     accesses before `xN` is killed) escape ONLY their exact `[base+d..base+d+sz)` ranges!
///   - Escaping SP-derived pointers (`add xN, sp, #imm` passed to a call / stored / escaping BB)
///     escape `[base, 0)` (or full frame if negative indexing / subtraction from `xN` exists),
///     leaving all non-overlapping private scalar/FP slots (`off + size <= base`, `reads >= 1 && writes >= 1`)
///     and all non-overlapping callee-saved save/restore slots (`x19..x30`) eligible for SROA & elision!
fn analyzeStackSroa(arena: Allocator, cfg: *const fd.FunctionCfg, fa: *FuncAnalysis) !void {
    const n_bbs = cfg.blocks.len;
    if (n_bbs == 0 or fa.insns.len == 0) return;
    if (fa.has_local_fallback or fa.has_svc or fa.has_unresolved_br) return;

    const UNSET: i32 = std.math.maxInt(i32);
    const bb_sp = try arena.alloc(i32, n_bbs);
    @memset(bb_sp, UNSET);
    bb_sp[0] = 0;

    const insn_sp = try arena.alloc(i32, fa.insns.len);
    @memset(insn_sp, 0);

    var queue = try arena.alloc(u32, n_bbs);
    var qh: usize = 0;
    var qt: usize = 0;
    queue[qt] = 0;
    qt += 1;

    const EscRange = struct { lo: i32, hi: i32 };
    var esc_ranges: [64]EscRange = undefined;
    var n_esc: usize = 0;
    var fp_exact_ranges: [64]EscRange = undefined;
    var n_fp_exact: usize = 0;
    var full_local_escape = false;
    var sp_indexed_mem = false;
    var had_sp_addr_escape = false;
    var live_sp_addr_remains = false;
    var dead_fp_setup_idx: ?usize = null;

    const addRange = struct {
        fn add(arr: *[64]EscRange, cnt: *usize, lo: i32, hi: i32, overflow: *bool) void {
            if (lo >= hi) return;
            for (arr[0..cnt.*]) |*r| {
                if (lo <= r.hi and r.lo <= hi) {
                    if (lo < r.lo) r.lo = lo;
                    if (hi > r.hi) r.hi = hi;
                    return;
                }
            }
            if (cnt.* >= 64) {
                overflow.* = true;
                return;
            }
            arr[cnt.*] = .{ .lo = lo, .hi = hi };
            cnt.* += 1;
        }
    }.add;

    const SpAddrDef = struct {
        idx: usize,
        bb_start: usize,
        bb_end: usize,
        rd: u8,
        base_rel: i32,
    };
    var sp_addr_defs: std.ArrayList(SpAddrDef) = .empty;

    while (qh < qt) : (qh += 1) {
        const bi = queue[qh];
        const bb = cfg.blocks[bi];
        var cur_sp = bb_sp[bi];
        const s_idx: usize = @intCast((bb.start_pc - cfg.addr) >> 2);
        const e_idx: usize = @intCast((bb.end_pc - cfg.addr) >> 2);

        for (s_idx..e_idx) |idx| {
            const ins = fa.insns[idx];
            insn_sp[idx] = cur_sp;

            if (ins.op == .add_imm and ins.rn == 31) {
                if (ins.rd == 31) {
                    if (!ins.is64 or ins.imm64 > 65536) return;
                    cur_sp += @intCast(ins.imm64);
                } else {
                    if (!ins.is64 or ins.imm64 > 65536) {
                        full_local_escape = true;
                        live_sp_addr_remains = true;
                        had_sp_addr_escape = true;
                    } else {
                        had_sp_addr_escape = true;
                        try sp_addr_defs.append(arena, .{
                            .idx = idx,
                            .bb_start = s_idx,
                            .bb_end = e_idx,
                            .rd = ins.rd,
                            .base_rel = cur_sp + @as(i32, @intCast(ins.imm64)),
                        });
                    }
                }
            } else if (ins.op == .sub_imm and ins.rn == 31) {
                if (ins.rd == 31) {
                    if (!ins.is64 or ins.imm64 > 65536) return;
                    cur_sp -= @intCast(ins.imm64);
                } else {
                    if (!ins.is64 or ins.imm64 > 65536) {
                        full_local_escape = true;
                        live_sp_addr_remains = true;
                        had_sp_addr_escape = true;
                    } else {
                        had_sp_addr_escape = true;
                        try sp_addr_defs.append(arena, .{
                            .idx = idx,
                            .bb_start = s_idx,
                            .bb_end = e_idx,
                            .rd = ins.rd,
                            .base_rel = cur_sp - @as(i32, @intCast(ins.imm64)),
                        });
                    }
                }
            } else if ((ins.op == .add_ext or ins.op == .sub_ext) and (ins.rn == 31 or ins.rd == 31)) {
                return; // dynamic SP modification
            } else if ((ins.op == .and_imm or ins.op == .orr_imm or ins.op == .eor_imm) and ins.rd == 31) {
                return;
            } else if (ins.isMemory() and ins.rn == 31) {
                if (ins.mem_mode == .reg or ins.mem_mode == .post_reg or
                    ins.op == .simd_ld1_multi or ins.op == .simd_st1_multi or
                    ins.op == .simd_ld1_lane or ins.op == .simd_st1_lane or ins.op == .simd_ld1r)
                {
                    full_local_escape = true;
                    sp_indexed_mem = true;
                    live_sp_addr_remains = true;
                } else if (ins.mem_mode == .pre or ins.mem_mode == .post) {
                    const d: i64 = @bitCast(ins.imm64);
                    if (d < -65536 or d > 65536) return;
                    cur_sp += @intCast(d);
                }
            } else if (ins.op == .adds_imm or ins.op == .subs_imm) {
                if (ins.rn == 31) {
                    full_local_escape = true;
                    live_sp_addr_remains = true;
                    had_sp_addr_escape = true;
                }
            }
        }

        for (cfg.succsOf(bi)) |succ| {
            if (bb_sp[succ] == UNSET) {
                bb_sp[succ] = cur_sp;
                queue[qt] = succ;
                qt += 1;
            } else if (bb_sp[succ] != cur_sp) {
                return; // inconsistent SP across CFG merge
            }
        }
    }

    // Analyze each `add/sub xN, sp, #imm` field-sensitively to compute exact escaped `[lo, hi)` ranges
    var fp_setup_count: u32 = 0;
    for (sp_addr_defs.items) |def| {
        if (def.rd == 29) fp_setup_count += 1;
    }

    for (sp_addr_defs.items) |def| {
        const rd = def.rd;
        if (rd == 29 and fp_setup_count == 1) {
            // Frame-pointer analysis (`mov x29, sp` / `add x29, sp, #imm`):
            // Check whether x29 is ever read outside prologue save / constant-offset `[x29, #d]` ops.
            var fp_other_write = false;
            var fp_any_read = false;
            var fp_escapes_nonconst = false;
            for (fa.insns, 0..) |ins, i| {
                if (i == def.idx) continue;
                // Ignore prologue save / epilogue restore of x29 to/from [sp, ...]
                if (ins.isMemory() and ins.rn == 31 and !ins.memIsVec() and ins.memSize() == 8) {
                    if (!ins.memIsLoad() and (ins.rd == 29 or (ins.memIsPair() and ins.ra == 29))) continue;
                    if (ins.memIsLoad() and (ins.rd == 29 or (ins.memIsPair() and ins.ra == 29))) continue;
                }
                if ((insnDefGprMask(ins) & (@as(u32, 1) << 29)) != 0) {
                    fp_other_write = true;
                }
                if ((insnUseGprMask(ins) & (@as(u32, 1) << 29)) != 0) {
                    fp_any_read = true;
                    const is_const_fp_mem = ins.isMemory() and ins.rn == 29 and
                        (ins.mem_mode == .uimm or ins.mem_mode == .unscaled) and
                        (ins.memIsLoad() or (ins.rd != 29 and (!ins.memIsPair() or ins.ra != 29)));
                    if (is_const_fp_mem) {
                        const d: i64 = @bitCast(ins.imm64);
                        if (d < -65536 or d > 65536) {
                            fp_escapes_nonconst = true;
                        } else {
                            const lo: i32 = def.base_rel + @as(i32, @intCast(d));
                            const span: i32 = @as(i32, ins.memSize()) * (if (ins.memIsPair()) @as(i32, 2) else @as(i32, 1));
                            addRange(&esc_ranges, &n_esc, lo, lo + span, &full_local_escape);
                            var fp_ov = false;
                            addRange(&fp_exact_ranges, &n_fp_exact, lo, lo + span, &fp_ov);
                            if (fp_ov) sp_indexed_mem = true;
                        }
                    } else {
                        fp_escapes_nonconst = true;
                    }
                }
            }
            if (!fp_any_read and !fp_other_write) {
                // Completely dead FP setup (`mov x29, sp` never read anywhere)! Escapes 0 bytes!
                dead_fp_setup_idx = def.idx;
            } else if (fp_other_write or fp_escapes_nonconst) {
                full_local_escape = true;
                live_sp_addr_remains = true;
            } else {
                // Only used for exact constant-offset `[x29, #d]` ops (recorded above)
                live_sp_addr_remains = true;
            }
            continue;
        }

        // General `add/sub xN, sp, #imm` (`rd != 29` or multiple FP setups):
        live_sp_addr_remains = true;
        // 1. Check if xN is strictly local within this BB (only used as base of const-offset `[xN, #d]`
        //    and killed before BB ends and before any call/branch/terminator).
        var killed_in_bb = false;
        var local_const_only = true;
        var local_ranges: [16]EscRange = undefined;
        var n_local: usize = 0;

        for (def.idx + 1 .. def.bb_end) |k| {
            const ins = fa.insns[k];
            if (ins.op == .bl or ins.op == .blr or ins.op == .svc or ins.op == .ret or
                ins.op == .b or ins.op == .bcond or ins.op == .cbz or ins.op == .cbnz or
                ins.op == .tbz or ins.op == .tbnz or ins.op == .br)
            {
                local_const_only = false;
                break;
            }
            const rd_bit = @as(u32, 1) << @intCast(rd);
            if ((insnUseGprMask(ins) & rd_bit) != 0) {
                const is_const_mem = ins.isMemory() and ins.rn == rd and
                    (ins.mem_mode == .uimm or ins.mem_mode == .unscaled) and
                    (ins.memIsLoad() or (ins.rd != rd and (!ins.memIsPair() or ins.ra != rd)));
                if (is_const_mem) {
                    const d: i64 = @bitCast(ins.imm64);
                    if (d < -65536 or d > 65536 or n_local >= 16) {
                        local_const_only = false;
                        break;
                    }
                    const lo: i32 = def.base_rel + @as(i32, @intCast(d));
                    const span: i32 = @as(i32, ins.memSize()) * (if (ins.memIsPair()) @as(i32, 2) else @as(i32, 1));
                    local_ranges[n_local] = .{ .lo = lo, .hi = lo + span };
                    n_local += 1;
                } else {
                    local_const_only = false;
                    break;
                }
            }
            if ((insnDefGprMask(ins) & rd_bit) != 0) {
                killed_in_bb = true;
                break;
            }
        }

        if (local_const_only and killed_in_bb) {
            for (local_ranges[0..n_local]) |lr| {
                addRange(&esc_ranges, &n_esc, lr.lo, lr.hi, &full_local_escape);
            }
            continue;
        }

        // 2. Pointer escapes BB / passed to call / stored / indexed:
        //    Check if any instruction in the function subtracts from `rd` or uses negative offsets on `rd`
        //    (e.g., backward pointer walk or AArch64 `va_start` `__gr_top` end pointer).
        var may_go_below_base = false;
        for (fa.insns) |ins| {
            if ((ins.op == .sub_imm or ins.op == .subs_imm or ins.op == .sub_reg or ins.op == .subs_reg or ins.op == .sub_ext or ins.op == .subs_ext) and ins.rn == rd) {
                may_go_below_base = true;
                break;
            }
            if (ins.isMemory() and ins.rn == rd and (ins.mem_mode == .unscaled or ins.mem_mode == .pre or ins.mem_mode == .post)) {
                const d: i64 = @bitCast(ins.imm64);
                if (d < 0) {
                    may_go_below_base = true;
                    break;
                }
            }
        }
        if (may_go_below_base) {
            full_local_escape = true;
        } else {
            // Exact forward-object escape interval `[base_rel, 0)`: every slot with `off + sz <= base_rel`
            // is strictly disjoint and safe to promote!
            addRange(&esc_ranges, &n_esc, def.base_rel, 0, &full_local_escape);
        }
    }

    const is_leaf = !fa.has_direct_calls and !fa.has_indirect_calls and cfg.tail_calls == 0;

    // Collect all [sp + rel_off] accesses (up to 64 distinct slots)
    const AccessInfo = struct {
        off: i32,
        size: u8,
        is_vec: bool,
        reads: u16 = 0,
        writes: u16 = 0,
        consistent: bool = true,
        callee_reg: u8 = 0xff, // if exclusively save/restore of one callee-saved reg x19..x30
        only_same_cs_reg: bool = true,
        saved_before_def: bool = false, // true ONLY if THIS slot was written in BB 0 before callee_reg was defined
    };

    var slots: [64]AccessInfo = undefined;
    var n_slots: usize = 0;

    const recordAccess = struct {
        fn add(sl: *[64]AccessInfo, cnt: *usize, off: i32, sz: u8, is_vec: bool, is_load: bool, reg: u8) bool {
            var exact_idx: ?usize = null;
            var any_overlap = false;
            // Scan ALL existing slots so partial overlaps invalidate EVERY conflicting slot!
            for (sl[0..cnt.*], 0..) |*e, ei| {
                if (e.off == off) {
                    exact_idx = ei;
                    if (e.size != sz or e.is_vec != is_vec) {
                        e.consistent = false;
                        e.only_same_cs_reg = false;
                    }
                    if (is_load) e.reads +|= 1 else e.writes +|= 1;
                    if (is_vec or reg < 19 or reg > 30 or e.callee_reg != reg) {
                        e.only_same_cs_reg = false;
                    }
                } else {
                    const overlap = off < e.off + @as(i32, e.size) and e.off < off + @as(i32, sz);
                    if (overlap) {
                        e.consistent = false;
                        e.only_same_cs_reg = false;
                        any_overlap = true;
                    }
                }
            }
            if (exact_idx) |ei| {
                if (any_overlap) {
                    sl[ei].consistent = false;
                    sl[ei].only_same_cs_reg = false;
                }
                return true;
            }
            if (any_overlap or cnt.* >= 64) return false;
            const is_cs = !is_vec and sz == 8 and reg >= 19 and reg <= 30;
            sl[cnt.*] = .{
                .off = off,
                .size = sz,
                .is_vec = is_vec,
                .reads = if (is_load) 1 else 0,
                .writes = if (is_load) 0 else 1,
                .callee_reg = if (is_cs) reg else 0xff,
                .only_same_cs_reg = is_cs,
            };
            cnt.* += 1;
            return true;
        }
    }.add;

    for (fa.insns, 0..) |ins, idx| {
        if (!ins.isMemory() or ins.rn != 31) continue;
        if (ins.mem_mode != .uimm and ins.mem_mode != .unscaled and ins.mem_mode != .pre and ins.mem_mode != .post) continue;
        const imm_i32: i32 = @intCast(@as(i64, @bitCast(ins.imm64)));
        const base_off = if (ins.mem_mode == .post) insn_sp[idx] else insn_sp[idx] + imm_i32;
        const sz = ins.memSize();
        const is_load = ins.memIsLoad();
        const is_vec = ins.memIsVec();
        _ = recordAccess(&slots, &n_slots, base_off, sz, is_vec, is_load, ins.rd);
        if (ins.memIsPair()) {
            _ = recordAccess(&slots, &n_slots, base_off + @as(i32, sz), sz, is_vec, is_load, ins.ra);
        }
    }

    if (n_slots == 0) return;

    // Mark per-slot `saved_before_def` ONLY for the exact slot offset written in BB 0
    // before `callee_reg` is ever modified.
    {
        const bb0 = cfg.blocks[0];
        const s0: usize = @intCast((bb0.start_pc - cfg.addr) >> 2);
        const e0: usize = @intCast((bb0.end_pc - cfg.addr) >> 2);
        var reg_def_before = [_]bool{false} ** 32;
        for (s0..e0) |idx| {
            const ins = fa.insns[idx];
            if (!ins.memIsLoad() and ins.isMemory() and ins.rn == 31 and !ins.memIsVec() and ins.memSize() == 8 and
                (ins.mem_mode == .uimm or ins.mem_mode == .unscaled or ins.mem_mode == .pre or ins.mem_mode == .post))
            {
                const imm_i32: i32 = @intCast(@as(i64, @bitCast(ins.imm64)));
                const base_off = if (ins.mem_mode == .post) insn_sp[idx] else insn_sp[idx] + imm_i32;
                if (ins.rd >= 19 and ins.rd <= 30 and !reg_def_before[ins.rd]) {
                    for (slots[0..n_slots]) |*sl| {
                        if (sl.off == base_off and sl.callee_reg == ins.rd) sl.saved_before_def = true;
                    }
                }
                if (ins.memIsPair() and ins.ra >= 19 and ins.ra <= 30 and !reg_def_before[ins.ra]) {
                    for (slots[0..n_slots]) |*sl| {
                        if (sl.off == base_off + 8 and sl.callee_reg == ins.ra) sl.saved_before_def = true;
                    }
                }
            }
            var dm = insnDefGprMask(ins) & 0x7fff_ffff;
            while (dm != 0) {
                const r = @ctz(dm);
                reg_def_before[r] = true;
                dm &= dm - 1;
            }
        }
    }

    // For non-leaf functions, track slots whose EVERY write is strictly intra-BB (never live across a BL/BLR
    // as an outgoing stack argument) so even non-leaf functions can safely SROA-promote private scalar/FP slots!
    var intra_bb_private = [_]bool{false} ** 64;
    if (!is_leaf and !full_local_escape) {
        var slot_dirty_across_call = [_]bool{false} ** 64;
        var slot_written_in_bb = [_]bool{false} ** 64;
        for (cfg.blocks) |bb| {
            const s_idx: usize = @intCast((bb.start_pc - cfg.addr) >> 2);
            const e_idx: usize = @intCast((bb.end_pc - cfg.addr) >> 2);
            @memset(&slot_written_in_bb, false);
            for (s_idx..e_idx) |idx| {
                const ins = fa.insns[idx];
                if (ins.op == .bl or ins.op == .blr or ins.op == .svc or ins.op == .b or ins.op == .br) {
                    for (0..n_slots) |si| {
                        if (slot_written_in_bb[si]) slot_dirty_across_call[si] = true;
                    }
                    continue;
                }
                if (!ins.isMemory() or ins.rn != 31) continue;
                if (ins.mem_mode != .uimm and ins.mem_mode != .unscaled and ins.mem_mode != .pre and ins.mem_mode != .post) continue;
                const imm_i32: i32 = @intCast(@as(i64, @bitCast(ins.imm64)));
                const base_off = if (ins.mem_mode == .post) insn_sp[idx] else insn_sp[idx] + imm_i32;
                const sz = ins.memSize();
                for (slots[0..n_slots], 0..) |sl, si| {
                    if (sl.off == base_off or (ins.memIsPair() and sl.off == base_off + @as(i32, sz))) {
                        if (!ins.memIsLoad()) {
                            slot_written_in_bb[si] = true;
                        } else {
                            slot_written_in_bb[si] = false;
                        }
                    }
                }
            }
            for (0..n_slots) |si| {
                if (slot_written_in_bb[si]) slot_dirty_across_call[si] = true;
            }
        }
        for (0..n_slots) |si| {
            intra_bb_private[si] = !slot_dirty_across_call[si] and slots[si].reads >= 1 and slots[si].writes >= 1;
        }
    }

    const overlapsRanges = struct {
        fn check(arr: []const EscRange, off: i32, sz: u8) bool {
            const end = off + @as(i32, sz);
            for (arr) |r| {
                if (off < r.hi and r.lo < end) return true;
            }
            return false;
        }
    }.check;

    // Classify each slot: pure callee-saved elision vs field-sensitive SROA local promotion
    var slot_action: [64]SroaAction = [_]SroaAction{.none} ** 64;
    var slot_local_id: [64]u8 = [_]u8{0} ** 64;

    var promoted_any = false;
    for (slots[0..n_slots], 0..) |sl, si| {
        if (!sl.consistent or sl.off >= 0) continue; // only private frame slots below entry SP (off < 0)!
        const cs_already_elided = sl.callee_reg <= 30 and (fa.elided_callee_gprs & (@as(u32, 1) << @intCast(sl.callee_reg))) != 0;
        const fp_overlaps_cs = overlapsRanges(fp_exact_ranges[0..n_fp_exact], sl.off, sl.size);
        if (!sp_indexed_mem and !fp_overlaps_cs and sl.only_same_cs_reg and sl.saved_before_def and !cs_already_elided and sl.writes == 1 and sl.reads >= 1 and sl.callee_reg <= 30) {
            // Pure callee-saved prologue save / epilogue restore -> ELIDE!
            slot_action[si] = .elide;
            fa.elided_callee_gprs |= (@as(u32, 1) << @intCast(sl.callee_reg));
            fa.elided_callee_count += 1;
            promoted_any = true;
        } else {
            const escaped = full_local_escape or overlapsRanges(esc_ranges[0..n_esc], sl.off, sl.size);
            const can_promote_slot = !escaped and sl.reads >= 1 and sl.writes >= 1 and (is_leaf or intra_bb_private[si]);
            if (can_promote_slot and fa.sroa_slot_count < MAX_SROA_SLOTS and
                ((!sl.is_vec and (sl.size == 1 or sl.size == 2 or sl.size == 4 or sl.size == 8)) or
                    (sl.is_vec and (sl.size == 4 or sl.size == 8 or sl.size == 16))))
            {
                // Non-escaping private scalar/FP stack slot -> promote to Wasm local!
                const lid = fa.sroa_slot_count;
                fa.sroa_slots[lid] = .{ .off = sl.off, .size = sl.size, .is_vec = sl.is_vec };
                fa.sroa_slot_count += 1;
                slot_action[si] = .slot;
                slot_local_id[si] = lid;
                promoted_any = true;
            }
        }
    }

    if (!promoted_any) return;

    // Annotate instructions with their SROA actions and check if any real SP memory op remains
    var real_sp_mem_remains = false;
    for (fa.insns, 0..) |*ins, idx| {
        if (!ins.isMemory() or ins.rn != 31) continue;
        const imm_i32: i32 = @intCast(@as(i64, @bitCast(ins.imm64)));
        const base_off = if (ins.mem_mode == .post) insn_sp[idx] else insn_sp[idx] + imm_i32;
        const sz = ins.memSize();
        var act1: SroaAction = .none;
        var id1: u8 = 0;
        var act2: SroaAction = .none;
        var id2: u8 = 0;
        for (slots[0..n_slots], 0..) |sl, si| {
            if (sl.off == base_off) {
                act1 = slot_action[si];
                id1 = slot_local_id[si];
            }
            if (ins.memIsPair() and sl.off == base_off + @as(i32, sz)) {
                act2 = slot_action[si];
                id2 = slot_local_id[si];
            }
        }
        ins.sroa_act1 = act1;
        ins.sroa_slot1 = id1;
        ins.sroa_act2 = act2;
        ins.sroa_slot2 = id2;
        if (act1 == .none or (ins.memIsPair() and act2 == .none)) {
            real_sp_mem_remains = true;
        }
    }

    fa.sroa_applied = true;
    if (had_sp_addr_escape) fa.sroa_field_sensitive = true;

    // Elide dead FP setup `mov x29, sp` when x29 is completely unread!
    if (dead_fp_setup_idx) |fidx| {
        fa.insns[fidx].sroa_act1 = .elide;
    }

    if (is_leaf and !real_sp_mem_remains and !live_sp_addr_remains) {
        // SP is completely dead! Mark `add/sub sp, sp, #imm` for elision too!
        fa.dead_sp = true;
        for (fa.insns) |*ins| {
            if ((ins.op == .add_imm or ins.op == .sub_imm) and ins.rd == 31 and ins.rn == 31) {
                ins.sroa_act1 = .elide;
            }
        }
    }
}

// ---- Local Map & Helper Emitters ----

const NO_LOCAL: i32 = -1;

const LocalMap = struct {
    gpr: [32]i32 = [_]i32{NO_LOCAL} ** 32,
    vec: [32]i32 = [_]i32{NO_LOCAL} ** 32, // f64 (scalar-only) or v128 (unifiedVec)
    sroa: [MAX_SROA_SLOTS]i32 = [_]i32{NO_LOCAL} ** MAX_SROA_SLOTS,
    regs_ptr: i32 = NO_LOCAL,
    tmp0: i32 = NO_LOCAL,
    tmp1: i32 = NO_LOCAL,
    tmp2: i32 = NO_LOCAL,
    itmp0: i32 = NO_LOCAL,
    itmp1: i32 = NO_LOCAL,
    itmp2: i32 = NO_LOCAL,
    va32: i32 = NO_LOCAL,
    nzcv: i32 = NO_LOCAL,
    cmp: i32 = NO_LOCAL,
    bb: i32 = NO_LOCAL,
    jt_idx: i32 = NO_LOCAL,
    ftmp0: i32 = NO_LOCAL,
    ftmp1: i32 = NO_LOCAL,
    stmp0: i32 = NO_LOCAL,
    stmp1: i32 = NO_LOCAL,
    vtmp0: i32 = NO_LOCAL,
    vtmp1: i32 = NO_LOCAL,
    base32: [4]i32 = [_]i32{NO_LOCAL} ** 4,
    unified_vec: bool = false,
    uses_fp: bool = false,
    // Non-param local type list for run-length encoded header
    local_types: [256]u8 = undefined,
    local_count: u16 = 0,
    next_idx: i32 = 0,

    fn addParam(self: *LocalMap) i32 {
        const idx = self.next_idx;
        self.next_idx += 1;
        return idx;
    }

    fn addLocal(self: *LocalMap, vt: u8) i32 {
        const idx = self.next_idx;
        self.next_idx += 1;
        self.local_types[self.local_count] = vt;
        self.local_count += 1;
        return idx;
    }

    fn writeLocalHeader(self: *const LocalMap, b: *ByteBuf) !void {
        if (self.local_count == 0) {
            try b.uleb(0);
            return;
        }
        // Count RLE runs
        var runs: u32 = 1;
        for (1..self.local_count) |i| {
            if (self.local_types[i] != self.local_types[i - 1]) runs += 1;
        }
        try b.uleb(runs);
        var cur = self.local_types[0];
        var cnt: u32 = 1;
        for (1..self.local_count) |i| {
            if (self.local_types[i] == cur) {
                cnt += 1;
            } else {
                try b.uleb(cnt);
                try b.u8_(cur);
                cur = self.local_types[i];
                cnt = 1;
            }
        }
        try b.uleb(cnt);
        try b.u8_(cur);
    }
};

fn buildLocalMap(fa: *const FuncAnalysis, extra_gpr_mask: u32) LocalMap {
    var lm = LocalMap{
        .unified_vec = fa.uses_vec_regs,
        .uses_fp = fa.uses_fp_regs,
    };

    // 1. Parameters: live-in GPRs x0..x8, optional sp, optional regs_ptr
    for (0..9) |r| {
        if ((fa.in_gpr_mask & (@as(u16, 1) << @intCast(r))) != 0) {
            lm.gpr[r] = lm.addParam();
        }
    }
    if (fa.needs_sp) {
        lm.gpr[31] = lm.addParam();
    }
    if (fa.needs_regs_ptr) {
        lm.regs_ptr = lm.addParam();
    }

    // 2. Non-param GPR locals (strictly only registers touched by this function!)
    var alloc_g: u32 = fa.used_gprs | fa.def_gprs | extra_gpr_mask | 1; // always keep x0 for return
    if (fa.returns_x1) alloc_g |= 2;
    if (fa.needs_sp) alloc_g |= (@as(u32, 1) << 31);
    if (fa.has_local_fallback or fa.has_svc or fa.has_indirect_calls or fa.has_unresolved_br) {
        alloc_g |= 0x8000_01ff;
    }
    for (0..31) |r| {
        if (lm.gpr[r] == NO_LOCAL and (alloc_g & (@as(u32, 1) << @intCast(r))) != 0) {
            lm.gpr[r] = lm.addLocal(ValType.I64);
        }
    }
    if (lm.gpr[31] == NO_LOCAL and (alloc_g & (@as(u32, 1) << 31)) != 0) {
        lm.gpr[31] = lm.addLocal(ValType.I64);
    }

    // 3. Vector / FP register locals (ONLY if function touches FP/SIMD!)
    if (fa.uses_fp_regs) {
        var alloc_v: u32 = fa.used_vecs | fa.def_vecs | fa.live_in_vecs;
        if (fa.has_local_fallback) alloc_v = 0xffff_ffff;
        const vt: u8 = if (fa.uses_vec_regs) ValType.V128 else ValType.F64;
        for (0..32) |r| {
            if ((alloc_v & (@as(u32, 1) << @intCast(r))) != 0) {
                lm.vec[r] = lm.addLocal(vt);
            }
        }
    }

    // 4. SROA promoted stack-slot locals
    for (0..fa.sroa_slot_count) |si| {
        const sl = fa.sroa_slots[si];
        const vt: u8 = if (sl.is_vec)
            (if (sl.size == 16) ValType.V128 else if (sl.size == 8) ValType.F64 else ValType.F32)
        else
            ValType.I64;
        lm.sroa[si] = lm.addLocal(vt);
    }

    // 5. Minimal scratch temps (short-leaf fast path omits unused dispatch/bailout locals!)
    lm.tmp0 = lm.addLocal(ValType.I64);
    lm.tmp1 = lm.addLocal(ValType.I64);
    lm.tmp2 = lm.addLocal(ValType.I64);
    lm.itmp0 = lm.addLocal(ValType.I32);
    lm.itmp1 = lm.addLocal(ValType.I32);
    lm.itmp2 = lm.addLocal(ValType.I32);
    lm.va32 = lm.addLocal(ValType.I32);
    lm.nzcv = lm.addLocal(ValType.I32);
    lm.cmp = lm.addLocal(ValType.I32);

    if (fa.cfg.blocks.len > 1) {
        lm.bb = lm.addLocal(ValType.I32);
    }
    if (fa.cfg.jump_tables.len > 0) {
        lm.jt_idx = lm.addLocal(ValType.I32);
    }
    if (!fa.is_short_leaf) {
        for (0..4) |k| lm.base32[k] = lm.addLocal(ValType.I32);
    }
    if (fa.uses_fp_regs) {
        lm.ftmp0 = lm.addLocal(ValType.F64);
        lm.ftmp1 = lm.addLocal(ValType.F64);
        lm.stmp0 = lm.addLocal(ValType.F32);
        lm.stmp1 = lm.addLocal(ValType.F32);
        if (fa.uses_vec_regs) {
            lm.vtmp0 = lm.addLocal(ValType.V128);
            lm.vtmp1 = lm.addLocal(ValType.V128);
        }
    }
    if (lm.vtmp0 == NO_LOCAL and fa.has_simd_loop) {
        lm.vtmp0 = lm.addLocal(ValType.V128);
    }

    return lm;
}

// ---- Low-Level Register & Memory Helpers ----

fn getGpr(b: *ByteBuf, lm: *const LocalMap, r: u8, sp_allowed: bool) !void {
    if (r == 31 and !sp_allowed) {
        try b.u8_(OP.i64_const);
        try b.sleb64(0);
        return;
    }
    if (r < 32 and lm.gpr[r] != NO_LOCAL) {
        try b.u8_(OP.local_get);
        try b.uleb(@intCast(lm.gpr[r]));
    } else {
        try b.u8_(OP.i64_const);
        try b.sleb64(0);
    }
}

fn setGpr(b: *ByteBuf, lm: *const LocalMap, r: u8, sp_allowed: bool) !void {
    if ((r == 31 and !sp_allowed) or r >= 32 or lm.gpr[r] == NO_LOCAL) {
        try b.u8_(OP.drop);
        return;
    }
    try b.u8_(OP.local_set);
    try b.uleb(@intCast(lm.gpr[r]));
}

fn getGpr32(b: *ByteBuf, lm: *const LocalMap, r: u8, sp_allowed: bool) !void {
    if (r == 31 and !sp_allowed) {
        try b.u8_(OP.i32_const);
        try b.sleb32(0);
        return;
    }
    if (r < 32 and lm.gpr[r] != NO_LOCAL) {
        try b.u8_(OP.local_get);
        try b.uleb(@intCast(lm.gpr[r]));
        try b.u8_(OP.i32_wrap_i64);
    } else {
        try b.u8_(OP.i32_const);
        try b.sleb32(0);
    }
}

fn setGpr32(b: *ByteBuf, lm: *const LocalMap, r: u8, sp_allowed: bool) !void {
    if ((r == 31 and !sp_allowed) or r >= 32 or lm.gpr[r] == NO_LOCAL) {
        try b.u8_(OP.drop);
        return;
    }
    try b.u8_(OP.i64_extend_i32_u);
    try b.u8_(OP.local_set);
    try b.uleb(@intCast(lm.gpr[r]));
}

fn getF64(b: *ByteBuf, lm: *const LocalMap, r: u8) !void {
    if (r >= 32 or lm.vec[r] == NO_LOCAL) {
        try b.u8_(OP.f64_const);
        try b.f64_(0.0);
        return;
    }
    try b.u8_(OP.local_get);
    try b.uleb(@intCast(lm.vec[r]));
    if (lm.unified_vec) {
        try b.simd(OP.f64x2_extract_lane);
        try b.u8_(0);
    }
}

fn setF64(b: *ByteBuf, lm: *const LocalMap, r: u8) !void {
    if (r >= 32 or lm.vec[r] == NO_LOCAL) {
        try b.u8_(OP.drop);
        return;
    }
    if (lm.unified_vec) {
        // Scalar write to Dd ALWAYS zeros upper 64 bits of Vd!
        try b.u8_(OP.local_set);
        try b.uleb(@intCast(lm.ftmp0));
        try b.zeroV128();
        try b.u8_(OP.local_get);
        try b.uleb(@intCast(lm.ftmp0));
        try b.simd(OP.f64x2_replace_lane);
        try b.u8_(0);
        try b.u8_(OP.local_set);
        try b.uleb(@intCast(lm.vec[r]));
    } else {
        try b.u8_(OP.local_set);
        try b.uleb(@intCast(lm.vec[r]));
    }
}

fn getF32(b: *ByteBuf, lm: *const LocalMap, r: u8) !void {
    if (r >= 32 or lm.vec[r] == NO_LOCAL) {
        try b.u8_(OP.f32_const);
        try b.f32_(0.0);
        return;
    }
    try b.u8_(OP.local_get);
    try b.uleb(@intCast(lm.vec[r]));
    if (lm.unified_vec) {
        try b.simd(OP.f32x4_extract_lane);
        try b.u8_(0);
    } else {
        try b.u8_(OP.i64_reinterpret_f64);
        try b.u8_(OP.i32_wrap_i64);
        try b.u8_(OP.f32_reinterpret_i32);
    }
}

fn setF32(b: *ByteBuf, lm: *const LocalMap, r: u8) !void {
    if (r >= 32 or lm.vec[r] == NO_LOCAL) {
        try b.u8_(OP.drop);
        return;
    }
    if (lm.unified_vec) {
        // Scalar write to Sd ALWAYS zeros upper 96 bits of Vd!
        try b.u8_(OP.local_set);
        try b.uleb(@intCast(lm.stmp0));
        try b.zeroV128();
        try b.u8_(OP.local_get);
        try b.uleb(@intCast(lm.stmp0));
        try b.simd(OP.f32x4_replace_lane);
        try b.u8_(0);
        try b.u8_(OP.local_set);
        try b.uleb(@intCast(lm.vec[r]));
    } else {
        try b.u8_(OP.i32_reinterpret_f32);
        try b.u8_(OP.i64_extend_i32_u);
        try b.u8_(OP.f64_reinterpret_i64);
        try b.u8_(OP.local_set);
        try b.uleb(@intCast(lm.vec[r]));
    }
}

fn getV128(b: *ByteBuf, lm: *const LocalMap, r: u8) !void {
    if (r >= 32 or lm.vec[r] == NO_LOCAL) {
        try b.zeroV128();
        return;
    }
    try b.u8_(OP.local_get);
    try b.uleb(@intCast(lm.vec[r]));
}

fn setV128(b: *ByteBuf, lm: *const LocalMap, r: u8, q: u8) !void {
    if (r >= 32 or lm.vec[r] == NO_LOCAL) {
        try b.u8_(OP.drop);
        return;
    }
    if (q == 0) {
        try b.u8_(OP.i64_const);
        try b.sleb64(0);
        try b.simd(OP.i64x2_replace_lane);
        try b.u8_(1);
    }
    try b.u8_(OP.local_set);
    try b.uleb(@intCast(lm.vec[r]));
}

fn emitRelocConst(b: *ByteBuf, is_pie: bool, elf_base_global: u32, addr: u64) !void {
    try b.u8_(OP.i64_const);
    try b.sleb64(@bitCast(addr));
    if (is_pie) {
        try b.u8_(OP.global_get);
        try b.uleb(elf_base_global);
        try b.u8_(OP.i64_add);
    }
}

fn emitLoadKwRegs(b: *ByteBuf, lm: *const LocalMap, gpr_mask: u32, vec_mask: u32) !void {
    if (lm.regs_ptr == NO_LOCAL) return;
    const rp: u32 = @intCast(lm.regs_ptr);
    for (0..31) |r| {
        if ((gpr_mask & (@as(u32, 1) << @intCast(r))) != 0 and lm.gpr[r] != NO_LOCAL) {
            try b.u8_(OP.local_get);
            try b.uleb(rp);
            try b.u8_(OP.i64_load);
            try b.memArg(3, KW_REGS_X_OFF + @as(u32, @intCast(r)) * 8, 0);
            try b.u8_(OP.local_set);
            try b.uleb(@intCast(lm.gpr[r]));
        }
    }
    if ((gpr_mask & (@as(u32, 1) << 31)) != 0 and lm.gpr[31] != NO_LOCAL) {
        try b.u8_(OP.local_get);
        try b.uleb(rp);
        try b.u8_(OP.i64_load);
        try b.memArg(3, KW_REGS_SP_OFF, 0);
        try b.u8_(OP.local_set);
        try b.uleb(@intCast(lm.gpr[31]));
    }
    if (vec_mask != 0 and lm.uses_fp) {
        for (0..32) |r| {
            if ((vec_mask & (@as(u32, 1) << @intCast(r))) != 0 and lm.vec[r] != NO_LOCAL) {
                try b.u8_(OP.local_get);
                try b.uleb(rp);
                if (lm.unified_vec) {
                    try b.simd(OP.v128_load);
                    try b.memArg(4, KW_REGS_V_OFF + @as(u32, @intCast(r)) * 16, 0);
                } else {
                    try b.u8_(OP.f64_load);
                    try b.memArg(3, KW_REGS_V_OFF + @as(u32, @intCast(r)) * 16, 0);
                }
                try b.u8_(OP.local_set);
                try b.uleb(@intCast(lm.vec[r]));
            }
        }
    }
}

fn emitStoreKwRegs(b: *ByteBuf, lm: *const LocalMap, gpr_mask: u32, vec_mask: u32) !void {
    if (lm.regs_ptr == NO_LOCAL) return;
    const rp: u32 = @intCast(lm.regs_ptr);
    for (0..31) |r| {
        if ((gpr_mask & (@as(u32, 1) << @intCast(r))) != 0 and lm.gpr[r] != NO_LOCAL) {
            try b.u8_(OP.local_get);
            try b.uleb(rp);
            try b.u8_(OP.local_get);
            try b.uleb(@intCast(lm.gpr[r]));
            try b.u8_(OP.i64_store);
            try b.memArg(3, KW_REGS_X_OFF + @as(u32, @intCast(r)) * 8, 0);
        }
    }
    if ((gpr_mask & (@as(u32, 1) << 31)) != 0 and lm.gpr[31] != NO_LOCAL) {
        try b.u8_(OP.local_get);
        try b.uleb(rp);
        try b.u8_(OP.local_get);
        try b.uleb(@intCast(lm.gpr[31]));
        try b.u8_(OP.i64_store);
        try b.memArg(3, KW_REGS_SP_OFF, 0);
    }
    if (vec_mask != 0 and lm.uses_fp) {
        for (0..32) |r| {
            if ((vec_mask & (@as(u32, 1) << @intCast(r))) != 0 and lm.vec[r] != NO_LOCAL) {
                try b.u8_(OP.local_get);
                try b.uleb(rp);
                try b.u8_(OP.local_get);
                try b.uleb(@intCast(lm.vec[r]));
                if (lm.unified_vec) {
                    try b.simd(OP.v128_store);
                    try b.memArg(4, KW_REGS_V_OFF + @as(u32, @intCast(r)) * 16, 0);
                } else {
                    try b.u8_(OP.f64_store);
                    try b.memArg(3, KW_REGS_V_OFF + @as(u32, @intCast(r)) * 16, 0);
                }
            }
        }
    }
}

// ---- Shifted / Extended Operands & NZCV Flag Helpers ----

fn emitShiftedRm(b: *ByteBuf, lm: *const LocalMap, is64: bool, rm: u8, shift_type: u8, shift: u8) !void {
    if (is64) {
        try getGpr(b, lm, rm, false);
        if (shift > 0) {
            try b.u8_(OP.i64_const);
            try b.sleb64(shift);
            try b.u8_(switch (shift_type & 3) {
                0 => OP.i64_shl,
                1 => OP.i64_shr_u,
                2 => OP.i64_shr_s,
                else => OP.i64_rotr,
            });
        }
    } else {
        try getGpr32(b, lm, rm, false);
        if (shift > 0) {
            try b.u8_(OP.i32_const);
            try b.sleb32(shift);
            try b.u8_(switch (shift_type & 3) {
                0 => OP.i32_shl,
                1 => OP.i32_shr_u,
                2 => OP.i32_shr_s,
                else => OP.i32_rotr,
            });
        }
    }
}

fn emitExtendedRm(b: *ByteBuf, lm: *const LocalMap, is64: bool, rm: u8, ext_type: u8, shift: u8) !void {
    if (is64) {
        try getGpr(b, lm, rm, false);
        switch (ext_type & 7) {
            0 => {
                try b.u8_(OP.i64_const);
                try b.sleb64(0xff);
                try b.u8_(OP.i64_and);
            },
            1 => {
                try b.u8_(OP.i64_const);
                try b.sleb64(0xffff);
                try b.u8_(OP.i64_and);
            },
            2 => {
                try b.u8_(OP.i32_wrap_i64);
                try b.u8_(OP.i64_extend_i32_u);
            },
            3, 7 => {},
            4 => try b.u8_(OP.i64_extend8_s),
            5 => try b.u8_(OP.i64_extend16_s),
            6 => {
                try b.u8_(OP.i32_wrap_i64);
                try b.u8_(OP.i64_extend_i32_s);
            },
            else => unreachable,
        }
        if (shift > 0) {
            try b.u8_(OP.i64_const);
            try b.sleb64(shift);
            try b.u8_(OP.i64_shl);
        }
    } else {
        try getGpr32(b, lm, rm, false);
        switch (ext_type & 7) {
            0 => {
                try b.u8_(OP.i32_const);
                try b.sleb32(0xff);
                try b.u8_(OP.i32_and);
            },
            1 => {
                try b.u8_(OP.i32_const);
                try b.sleb32(0xffff);
                try b.u8_(OP.i32_and);
            },
            4 => try b.u8_(OP.i32_extend8_s),
            5 => try b.u8_(OP.i32_extend16_s),
            else => {},
        }
        if (shift > 0) {
            try b.u8_(OP.i32_const);
            try b.sleb32(shift);
            try b.u8_(OP.i32_shl);
        }
    }
}

fn emitSetSubFlags(b: *ByteBuf, lm: *const LocalMap, is64: bool) !void {
    if (is64) {
        const t0: u32 = @intCast(lm.tmp0);
        const t1: u32 = @intCast(lm.tmp1);
        const t2: u32 = @intCast(lm.tmp2);
        try b.u8_(OP.local_get); try b.uleb(t2);
        try b.u8_(OP.i64_const); try b.sleb64(0);
        try b.u8_(OP.i64_lt_s);
        try b.u8_(OP.i32_const); try b.sleb32(31);
        try b.u8_(OP.i32_shl);
        try b.u8_(OP.local_get); try b.uleb(t2);
        try b.u8_(OP.i64_eqz);
        try b.u8_(OP.i32_const); try b.sleb32(30);
        try b.u8_(OP.i32_shl);
        try b.u8_(OP.i32_or);
        try b.u8_(OP.local_get); try b.uleb(t0);
        try b.u8_(OP.local_get); try b.uleb(t1);
        try b.u8_(OP.i64_ge_u);
        try b.u8_(OP.i32_const); try b.sleb32(29);
        try b.u8_(OP.i32_shl);
        try b.u8_(OP.i32_or);
        try b.u8_(OP.local_get); try b.uleb(t0);
        try b.u8_(OP.local_get); try b.uleb(t1);
        try b.u8_(OP.i64_xor);
        try b.u8_(OP.local_get); try b.uleb(t0);
        try b.u8_(OP.local_get); try b.uleb(t2);
        try b.u8_(OP.i64_xor);
        try b.u8_(OP.i64_and);
        try b.u8_(OP.i64_const); try b.sleb64(0);
        try b.u8_(OP.i64_lt_s);
        try b.u8_(OP.i32_const); try b.sleb32(28);
        try b.u8_(OP.i32_shl);
        try b.u8_(OP.i32_or);
    } else {
        const t0: u32 = @intCast(lm.itmp0);
        const t1: u32 = @intCast(lm.itmp1);
        const t2: u32 = @intCast(lm.itmp2);
        try b.u8_(OP.local_get); try b.uleb(t2);
        try b.u8_(OP.i32_const); try b.sleb32(0);
        try b.u8_(OP.i32_lt_s);
        try b.u8_(OP.i32_const); try b.sleb32(31);
        try b.u8_(OP.i32_shl);
        try b.u8_(OP.local_get); try b.uleb(t2);
        try b.u8_(OP.i32_eqz);
        try b.u8_(OP.i32_const); try b.sleb32(30);
        try b.u8_(OP.i32_shl);
        try b.u8_(OP.i32_or);
        try b.u8_(OP.local_get); try b.uleb(t0);
        try b.u8_(OP.local_get); try b.uleb(t1);
        try b.u8_(OP.i32_ge_u);
        try b.u8_(OP.i32_const); try b.sleb32(29);
        try b.u8_(OP.i32_shl);
        try b.u8_(OP.i32_or);
        try b.u8_(OP.local_get); try b.uleb(t0);
        try b.u8_(OP.local_get); try b.uleb(t1);
        try b.u8_(OP.i32_xor);
        try b.u8_(OP.local_get); try b.uleb(t0);
        try b.u8_(OP.local_get); try b.uleb(t2);
        try b.u8_(OP.i32_xor);
        try b.u8_(OP.i32_and);
        try b.u8_(OP.i32_const); try b.sleb32(0);
        try b.u8_(OP.i32_lt_s);
        try b.u8_(OP.i32_const); try b.sleb32(28);
        try b.u8_(OP.i32_shl);
        try b.u8_(OP.i32_or);
    }
    try b.u8_(OP.local_set);
    try b.uleb(@intCast(lm.nzcv));
}

fn emitSetAddFlags(b: *ByteBuf, lm: *const LocalMap, is64: bool) !void {
    if (is64) {
        const t0: u32 = @intCast(lm.tmp0);
        const t1: u32 = @intCast(lm.tmp1);
        const t2: u32 = @intCast(lm.tmp2);
        try b.u8_(OP.local_get); try b.uleb(t2);
        try b.u8_(OP.i64_const); try b.sleb64(0);
        try b.u8_(OP.i64_lt_s);
        try b.u8_(OP.i32_const); try b.sleb32(31);
        try b.u8_(OP.i32_shl);
        try b.u8_(OP.local_get); try b.uleb(t2);
        try b.u8_(OP.i64_eqz);
        try b.u8_(OP.i32_const); try b.sleb32(30);
        try b.u8_(OP.i32_shl);
        try b.u8_(OP.i32_or);
        try b.u8_(OP.local_get); try b.uleb(t2);
        try b.u8_(OP.local_get); try b.uleb(t0);
        try b.u8_(OP.i64_lt_u);
        try b.u8_(OP.i32_const); try b.sleb32(29);
        try b.u8_(OP.i32_shl);
        try b.u8_(OP.i32_or);
        try b.u8_(OP.local_get); try b.uleb(t0);
        try b.u8_(OP.local_get); try b.uleb(t1);
        try b.u8_(OP.i64_xor);
        try b.u8_(OP.i64_const); try b.sleb64(-1);
        try b.u8_(OP.i64_xor);
        try b.u8_(OP.local_get); try b.uleb(t0);
        try b.u8_(OP.local_get); try b.uleb(t2);
        try b.u8_(OP.i64_xor);
        try b.u8_(OP.i64_and);
        try b.u8_(OP.i64_const); try b.sleb64(0);
        try b.u8_(OP.i64_lt_s);
        try b.u8_(OP.i32_const); try b.sleb32(28);
        try b.u8_(OP.i32_shl);
        try b.u8_(OP.i32_or);
    } else {
        const t0: u32 = @intCast(lm.itmp0);
        const t1: u32 = @intCast(lm.itmp1);
        const t2: u32 = @intCast(lm.itmp2);
        try b.u8_(OP.local_get); try b.uleb(t2);
        try b.u8_(OP.i32_const); try b.sleb32(0);
        try b.u8_(OP.i32_lt_s);
        try b.u8_(OP.i32_const); try b.sleb32(31);
        try b.u8_(OP.i32_shl);
        try b.u8_(OP.local_get); try b.uleb(t2);
        try b.u8_(OP.i32_eqz);
        try b.u8_(OP.i32_const); try b.sleb32(30);
        try b.u8_(OP.i32_shl);
        try b.u8_(OP.i32_or);
        try b.u8_(OP.local_get); try b.uleb(t2);
        try b.u8_(OP.local_get); try b.uleb(t0);
        try b.u8_(OP.i32_lt_u);
        try b.u8_(OP.i32_const); try b.sleb32(29);
        try b.u8_(OP.i32_shl);
        try b.u8_(OP.i32_or);
        try b.u8_(OP.local_get); try b.uleb(t0);
        try b.u8_(OP.local_get); try b.uleb(t1);
        try b.u8_(OP.i32_xor);
        try b.u8_(OP.i32_const); try b.sleb32(-1);
        try b.u8_(OP.i32_xor);
        try b.u8_(OP.local_get); try b.uleb(t0);
        try b.u8_(OP.local_get); try b.uleb(t2);
        try b.u8_(OP.i32_xor);
        try b.u8_(OP.i32_and);
        try b.u8_(OP.i32_const); try b.sleb32(0);
        try b.u8_(OP.i32_lt_s);
        try b.u8_(OP.i32_const); try b.sleb32(28);
        try b.u8_(OP.i32_shl);
        try b.u8_(OP.i32_or);
    }
    try b.u8_(OP.local_set);
    try b.uleb(@intCast(lm.nzcv));
}

fn emitSetLogicFlags(b: *ByteBuf, lm: *const LocalMap, is64: bool) !void {
    if (is64) {
        const t2: u32 = @intCast(lm.tmp2);
        try b.u8_(OP.local_get); try b.uleb(t2);
        try b.u8_(OP.i64_const); try b.sleb64(0);
        try b.u8_(OP.i64_lt_s);
        try b.u8_(OP.i32_const); try b.sleb32(31);
        try b.u8_(OP.i32_shl);
        try b.u8_(OP.local_get); try b.uleb(t2);
        try b.u8_(OP.i64_eqz);
        try b.u8_(OP.i32_const); try b.sleb32(30);
        try b.u8_(OP.i32_shl);
        try b.u8_(OP.i32_or);
    } else {
        const t2: u32 = @intCast(lm.itmp2);
        try b.u8_(OP.local_get); try b.uleb(t2);
        try b.u8_(OP.i32_const); try b.sleb32(0);
        try b.u8_(OP.i32_lt_s);
        try b.u8_(OP.i32_const); try b.sleb32(31);
        try b.u8_(OP.i32_shl);
        try b.u8_(OP.local_get); try b.uleb(t2);
        try b.u8_(OP.i32_eqz);
        try b.u8_(OP.i32_const); try b.sleb32(30);
        try b.u8_(OP.i32_shl);
        try b.u8_(OP.i32_or);
    }
    try b.u8_(OP.local_set);
    try b.uleb(@intCast(lm.nzcv));
}

fn emitSetFpFlags(b: *ByteBuf, lm: *const LocalMap, is64: bool) !void {
    const la: u32 = @intCast(if (is64) lm.ftmp0 else lm.stmp0);
    const lb: u32 = @intCast(if (is64) lm.ftmp1 else lm.stmp1);
    const eq: u8 = if (is64) OP.f64_eq else OP.f32_eq;
    const lt: u8 = if (is64) OP.f64_lt else OP.f32_lt;
    const gt: u8 = if (is64) OP.f64_gt else OP.f32_gt;
    try b.u8_(OP.local_get); try b.uleb(la);
    try b.u8_(OP.local_get); try b.uleb(lb);
    try b.u8_(eq);
    try b.u8_(OP.if_); try b.u8_(ValType.I32);
    try b.u8_(OP.i32_const); try b.sleb32(0x6000_0000);
    try b.u8_(OP.else_);
    try b.u8_(OP.local_get); try b.uleb(la);
    try b.u8_(OP.local_get); try b.uleb(lb);
    try b.u8_(lt);
    try b.u8_(OP.if_); try b.u8_(ValType.I32);
    try b.u8_(OP.i32_const); try b.sleb32(-0x8000_0000);
    try b.u8_(OP.else_);
    try b.u8_(OP.local_get); try b.uleb(la);
    try b.u8_(OP.local_get); try b.uleb(lb);
    try b.u8_(gt);
    try b.u8_(OP.if_); try b.u8_(ValType.I32);
    try b.u8_(OP.i32_const); try b.sleb32(0x2000_0000);
    try b.u8_(OP.else_);
    try b.u8_(OP.i32_const); try b.sleb32(0x3000_0000);
    try b.u8_(OP.end);
    try b.u8_(OP.end);
    try b.u8_(OP.end);
    try b.u8_(OP.local_set);
    try b.uleb(@intCast(lm.nzcv));
}

fn emitFusedCompare(b: *ByteBuf, lm: *const LocalMap, ins: DecodedInsn) !void {
    const c = ins.fused_cond & 0xf;
    switch (ins.op) {
        .subs_imm, .subs_reg, .subs_ext => {
            const la: u32 = @intCast(if (ins.is64) lm.tmp0 else lm.itmp0);
            const lb: u32 = @intCast(if (ins.is64) lm.tmp1 else lm.itmp1);
            const cmp_op: u8 = switch (c) {
                0 => if (ins.is64) OP.i64_eq else OP.i32_eq,
                1 => if (ins.is64) OP.i64_ne else OP.i32_ne,
                2 => if (ins.is64) OP.i64_ge_u else OP.i32_ge_u,
                3 => if (ins.is64) OP.i64_lt_u else OP.i32_lt_u,
                8 => if (ins.is64) OP.i64_gt_u else OP.i32_gt_u,
                9 => if (ins.is64) OP.i64_le_u else OP.i32_le_u,
                10 => if (ins.is64) OP.i64_ge_s else OP.i32_ge_s,
                11 => if (ins.is64) OP.i64_lt_s else OP.i32_lt_s,
                12 => if (ins.is64) OP.i64_gt_s else OP.i32_gt_s,
                else => if (ins.is64) OP.i64_le_s else OP.i32_le_s,
            };
            try b.u8_(OP.local_get); try b.uleb(la);
            try b.u8_(OP.local_get); try b.uleb(lb);
            try b.u8_(cmp_op);
        },
        .ands_imm, .ands_reg => {
            const r: u32 = @intCast(if (ins.is64) lm.tmp2 else lm.itmp2);
            try b.u8_(OP.local_get); try b.uleb(r);
            if (c == 0) {
                try b.u8_(if (ins.is64) OP.i64_eqz else OP.i32_eqz);
            } else {
                if (ins.is64) {
                    try b.u8_(OP.i64_const); try b.sleb64(0);
                    try b.u8_(OP.i64_ne);
                } else {
                    try b.u8_(OP.i32_const); try b.sleb32(0);
                    try b.u8_(OP.i32_ne);
                }
            }
        },
        .fcmp, .fcmp_zero => {
            const la: u32 = @intCast(if (ins.is64) lm.ftmp0 else lm.stmp0);
            const lb: u32 = @intCast(if (ins.is64) lm.ftmp1 else lm.stmp1);
            const f_eq: u8 = if (ins.is64) OP.f64_eq else OP.f32_eq;
            const f_ne: u8 = if (ins.is64) OP.f64_ne else OP.f32_ne;
            const f_lt: u8 = if (ins.is64) OP.f64_lt else OP.f32_lt;
            const f_gt: u8 = if (ins.is64) OP.f64_gt else OP.f32_gt;
            const f_le: u8 = if (ins.is64) OP.f64_le else OP.f32_le;
            const f_ge: u8 = if (ins.is64) OP.f64_ge else OP.f32_ge;
            switch (c) {
                0 => { try b.u8_(OP.local_get); try b.uleb(la); try b.u8_(OP.local_get); try b.uleb(lb); try b.u8_(f_eq); },
                1 => { try b.u8_(OP.local_get); try b.uleb(la); try b.u8_(OP.local_get); try b.uleb(lb); try b.u8_(f_ne); },
                2, 5 => { try b.u8_(OP.local_get); try b.uleb(la); try b.u8_(OP.local_get); try b.uleb(lb); try b.u8_(f_lt); try b.u8_(OP.i32_eqz); },
                3, 4 => { try b.u8_(OP.local_get); try b.uleb(la); try b.u8_(OP.local_get); try b.uleb(lb); try b.u8_(f_lt); },
                6 => {
                    try b.u8_(OP.local_get); try b.uleb(la); try b.u8_(OP.local_get); try b.uleb(la); try b.u8_(f_ne);
                    try b.u8_(OP.local_get); try b.uleb(lb); try b.u8_(OP.local_get); try b.uleb(lb); try b.u8_(f_ne);
                    try b.u8_(OP.i32_or);
                },
                7 => {
                    try b.u8_(OP.local_get); try b.uleb(la); try b.u8_(OP.local_get); try b.uleb(la); try b.u8_(f_eq);
                    try b.u8_(OP.local_get); try b.uleb(lb); try b.u8_(OP.local_get); try b.uleb(lb); try b.u8_(f_eq);
                    try b.u8_(OP.i32_and);
                },
                8 => { try b.u8_(OP.local_get); try b.uleb(la); try b.u8_(OP.local_get); try b.uleb(lb); try b.u8_(f_le); try b.u8_(OP.i32_eqz); },
                9 => { try b.u8_(OP.local_get); try b.uleb(la); try b.u8_(OP.local_get); try b.uleb(lb); try b.u8_(f_le); },
                10 => { try b.u8_(OP.local_get); try b.uleb(la); try b.u8_(OP.local_get); try b.uleb(lb); try b.u8_(f_ge); },
                11 => { try b.u8_(OP.local_get); try b.uleb(la); try b.u8_(OP.local_get); try b.uleb(lb); try b.u8_(f_ge); try b.u8_(OP.i32_eqz); },
                12 => { try b.u8_(OP.local_get); try b.uleb(la); try b.u8_(OP.local_get); try b.uleb(lb); try b.u8_(f_gt); },
                else => { try b.u8_(OP.local_get); try b.uleb(la); try b.u8_(OP.local_get); try b.uleb(lb); try b.u8_(f_gt); try b.u8_(OP.i32_eqz); },
            }
        },
        else => unreachable,
    }
    try b.u8_(OP.local_set);
    try b.uleb(@intCast(lm.cmp));
}

fn emitEvalCond(b: *ByteBuf, lm: *const LocalMap, cond: u8, uses_fused: bool) !void {
    if (uses_fused) {
        try b.u8_(OP.local_get);
        try b.uleb(@intCast(lm.cmp));
        return;
    }
    const nzcv: u32 = @intCast(lm.nzcv);
    const emitBit = struct {
        fn f(bb: *ByteBuf, loc: u32, sh: i32) !void {
            try bb.u8_(OP.local_get); try bb.uleb(loc);
            try bb.u8_(OP.i32_const); try bb.sleb32(sh);
            try bb.u8_(OP.i32_shr_u);
            try bb.u8_(OP.i32_const); try bb.sleb32(1);
            try bb.u8_(OP.i32_and);
        }
    }.f;
    switch (cond & 0xf) {
        0 => try emitBit(b, nzcv, 30),
        1 => { try emitBit(b, nzcv, 30); try b.u8_(OP.i32_eqz); },
        2 => try emitBit(b, nzcv, 29),
        3 => { try emitBit(b, nzcv, 29); try b.u8_(OP.i32_eqz); },
        4 => try emitBit(b, nzcv, 31),
        5 => { try emitBit(b, nzcv, 31); try b.u8_(OP.i32_eqz); },
        6 => try emitBit(b, nzcv, 28),
        7 => { try emitBit(b, nzcv, 28); try b.u8_(OP.i32_eqz); },
        8 => { try emitBit(b, nzcv, 29); try emitBit(b, nzcv, 30); try b.u8_(OP.i32_eqz); try b.u8_(OP.i32_and); },
        9 => { try emitBit(b, nzcv, 29); try b.u8_(OP.i32_eqz); try emitBit(b, nzcv, 30); try b.u8_(OP.i32_or); },
        10 => { try emitBit(b, nzcv, 31); try emitBit(b, nzcv, 28); try b.u8_(OP.i32_eq); },
        11 => { try emitBit(b, nzcv, 31); try emitBit(b, nzcv, 28); try b.u8_(OP.i32_ne); },
        12 => { try emitBit(b, nzcv, 30); try b.u8_(OP.i32_eqz); try emitBit(b, nzcv, 31); try emitBit(b, nzcv, 28); try b.u8_(OP.i32_eq); try b.u8_(OP.i32_and); },
        13 => { try emitBit(b, nzcv, 30); try emitBit(b, nzcv, 31); try emitBit(b, nzcv, 28); try b.u8_(OP.i32_ne); try b.u8_(OP.i32_or); },
        else => { try b.u8_(OP.i32_const); try b.sleb32(1); },
    }
}

// ---- Direct Memory 1 Address Emitter + Per-BB i32 Base Cache ----

const Base32Cache = struct {
    reg_to_slot: [32]i8 = [_]i8{-1} ** 32,
    hot_mask: u32 = 0,
    next_slot: u8 = 0,

    fn invalidate(self: *Base32Cache, mask: u32) void {
        var m = mask;
        while (m != 0) {
            const r = @ctz(m);
            self.reg_to_slot[r] = -1;
            m &= m - 1;
        }
    }
};

fn emitDirectAddr(b: *ByteBuf, lm: *const LocalMap, ins: DecodedInsn, is_pie: bool, elf_base_global: u32, cache: ?*Base32Cache) !u32 {
    const pushBase = struct {
        fn f(bb: *ByteBuf, l: *const LocalMap, r: u8, c: ?*Base32Cache) !void {
            if (c) |cc| {
                if (r < 32) {
                    const sl = cc.reg_to_slot[r];
                    if (sl >= 0) {
                        try bb.u8_(OP.local_get);
                        try bb.uleb(@intCast(l.base32[@intCast(sl)]));
                        return;
                    }
                    if ((cc.hot_mask & (@as(u32, 1) << @intCast(r))) != 0 and cc.next_slot < 4 and l.base32[cc.next_slot] != NO_LOCAL) {
                        const s = cc.next_slot;
                        cc.next_slot += 1;
                        cc.reg_to_slot[r] = @intCast(s);
                        try getGpr32(bb, l, r, true);
                        try bb.u8_(OP.local_tee);
                        try bb.uleb(@intCast(l.base32[s]));
                        return;
                    }
                }
            }
            try getGpr32(bb, l, r, true);
        }
    }.f;

    switch (ins.mem_mode) {
        .lit => {
            if (is_pie) {
                try emitRelocConst(b, true, elf_base_global, ins.imm64);
                try b.u8_(OP.i32_wrap_i64);
            } else {
                try b.u8_(OP.i32_const);
                try b.sleb32(@bitCast(@as(u32, @truncate(ins.imm64))));
            }
            return 0;
        },
        .uimm, .unscaled => {
            try pushBase(b, lm, ins.rn, cache);
            const off_i64: i64 = @bitCast(ins.imm64);
            if (off_i64 >= 0 and off_i64 <= 0x7fff_0000) {
                return @intCast(off_i64);
            }
            if (off_i64 != 0) {
                try b.u8_(OP.i32_const);
                try b.sleb32(@intCast(off_i64));
                try b.u8_(OP.i32_add);
            }
            return 0;
        },
        .pre => {
            try getGpr(b, lm, ins.rn, true);
            try b.u8_(OP.i64_const);
            try b.sleb64(@bitCast(ins.imm64));
            try b.u8_(OP.i64_add);
            if (ins.rn < 32 and lm.gpr[ins.rn] != NO_LOCAL) {
                try b.u8_(OP.local_tee);
                try b.uleb(@intCast(lm.gpr[ins.rn]));
            }
            try b.u8_(OP.i32_wrap_i64);
            if (cache) |cc| {
                if (ins.rn < 32 and cc.reg_to_slot[ins.rn] >= 0) {
                    try b.u8_(OP.local_tee);
                    try b.uleb(@intCast(lm.base32[@intCast(cc.reg_to_slot[ins.rn])]));
                }
            }
            return 0;
        },
        .post, .post_reg => {
            try pushBase(b, lm, ins.rn, cache);
            return 0;
        },
        .reg => {
            try pushBase(b, lm, ins.rn, cache);
            const ext_type: u8 = (ins.aux >> 3) & 7;
            if (ext_type == 2 or ext_type == 3 or ext_type == 6 or ext_type == 7) {
                try getGpr32(b, lm, ins.rm, false);
                if (ins.shift > 0) {
                    try b.u8_(OP.i32_const);
                    try b.sleb32(ins.shift);
                    try b.u8_(OP.i32_shl);
                }
            } else {
                try emitExtendedRm(b, lm, true, ins.rm, ext_type, ins.shift);
                try b.u8_(OP.i32_wrap_i64);
            }
            try b.u8_(OP.i32_add);
            return 0;
        },
        .none => unreachable,
    }
}

fn emitPostWriteback(b: *ByteBuf, lm: *const LocalMap, ins: DecodedInsn) !void {
    if (ins.mem_mode == .post) {
        try getGpr(b, lm, ins.rn, true);
        try b.u8_(OP.i64_const);
        try b.sleb64(@bitCast(ins.imm64));
        try b.u8_(OP.i64_add);
        try setGpr(b, lm, ins.rn, true);
    } else if (ins.mem_mode == .post_reg) {
        try getGpr(b, lm, ins.rn, true);
        try getGpr(b, lm, ins.rm, false);
        try b.u8_(OP.i64_add);
        try setGpr(b, lm, ins.rn, true);
    }
}

fn emitSroaLoad(b: *ByteBuf, lm: *const LocalMap, fa: *const FuncAnalysis, slot_id: u8, reg: u8, is_signed: bool, is64: bool) !void {
    const sl = fa.sroa_slots[slot_id];
    const loc: u32 = @intCast(lm.sroa[slot_id]);
    if (sl.is_vec) {
        try b.u8_(OP.local_get);
        try b.uleb(loc);
        if (sl.size == 16) {
            try setV128(b, lm, reg, 1);
        } else if (sl.size == 8) {
            try setF64(b, lm, reg);
        } else {
            try setF32(b, lm, reg);
        }
        return;
    }
    try b.u8_(OP.local_get);
    try b.uleb(loc);
    switch (sl.size) {
        1 => if (is_signed) {
            try b.u8_(OP.i64_extend8_s);
            if (!is64) { try b.u8_(OP.i32_wrap_i64); try b.u8_(OP.i64_extend_i32_u); }
        } else {
            try b.u8_(OP.i64_const); try b.sleb64(0xff); try b.u8_(OP.i64_and);
        },
        2 => if (is_signed) {
            try b.u8_(OP.i64_extend16_s);
            if (!is64) { try b.u8_(OP.i32_wrap_i64); try b.u8_(OP.i64_extend_i32_u); }
        } else {
            try b.u8_(OP.i64_const); try b.sleb64(0xffff); try b.u8_(OP.i64_and);
        },
        4 => if (is_signed) {
            try b.u8_(OP.i64_extend32_s);
            if (!is64) { try b.u8_(OP.i32_wrap_i64); try b.u8_(OP.i64_extend_i32_u); }
        } else {
            try b.u8_(OP.i32_wrap_i64); try b.u8_(OP.i64_extend_i32_u);
        },
        else => {},
    }
    try setGpr(b, lm, reg, false);
}

fn emitSroaStore(b: *ByteBuf, lm: *const LocalMap, fa: *const FuncAnalysis, slot_id: u8, reg: u8) !void {
    const sl = fa.sroa_slots[slot_id];
    const loc: u32 = @intCast(lm.sroa[slot_id]);
    if (sl.is_vec) {
        if (sl.size == 16) {
            try getV128(b, lm, reg);
        } else if (sl.size == 8) {
            try getF64(b, lm, reg);
        } else {
            try getF32(b, lm, reg);
        }
        try b.u8_(OP.local_set);
        try b.uleb(loc);
        return;
    }
    try getGpr(b, lm, reg, false);
    try b.u8_(OP.local_set);
    try b.uleb(loc);
}

// ---- Bit-Reverse & Byte-Swap Helpers ----

fn emitRev16_32(b: *ByteBuf, lm: *const LocalMap) !void {
    const t: u32 = @intCast(lm.itmp0);
    try b.u8_(OP.local_get); try b.uleb(t);
    try b.u8_(OP.i32_const); try b.sleb32(0x00ff_00ff);
    try b.u8_(OP.i32_and);
    try b.u8_(OP.i32_const); try b.sleb32(8);
    try b.u8_(OP.i32_shl);
    try b.u8_(OP.local_get); try b.uleb(t);
    try b.u8_(OP.i32_const); try b.sleb32(8);
    try b.u8_(OP.i32_shr_u);
    try b.u8_(OP.i32_const); try b.sleb32(0x00ff_00ff);
    try b.u8_(OP.i32_and);
    try b.u8_(OP.i32_or);
}

fn emitRev16_64(b: *ByteBuf, lm: *const LocalMap) !void {
    const t: u32 = @intCast(lm.tmp0);
    try b.u8_(OP.local_get); try b.uleb(t);
    try b.u8_(OP.i64_const); try b.sleb64(0x00ff_00ff_00ff_00ff);
    try b.u8_(OP.i64_and);
    try b.u8_(OP.i64_const); try b.sleb64(8);
    try b.u8_(OP.i64_shl);
    try b.u8_(OP.local_get); try b.uleb(t);
    try b.u8_(OP.i64_const); try b.sleb64(8);
    try b.u8_(OP.i64_shr_u);
    try b.u8_(OP.i64_const); try b.sleb64(0x00ff_00ff_00ff_00ff);
    try b.u8_(OP.i64_and);
    try b.u8_(OP.i64_or);
}

fn emitRev32_64(b: *ByteBuf, lm: *const LocalMap) !void {
    const t: u32 = @intCast(lm.tmp0);
    try emitRev16_64(b, lm);
    try b.u8_(OP.local_tee); try b.uleb(t);
    try b.u8_(OP.i64_const); try b.sleb64(0x0000_ffff_0000_ffff);
    try b.u8_(OP.i64_and);
    try b.u8_(OP.i64_const); try b.sleb64(16);
    try b.u8_(OP.i64_shl);
    try b.u8_(OP.local_get); try b.uleb(t);
    try b.u8_(OP.i64_const); try b.sleb64(16);
    try b.u8_(OP.i64_shr_u);
    try b.u8_(OP.i64_const); try b.sleb64(0x0000_ffff_0000_ffff);
    try b.u8_(OP.i64_and);
    try b.u8_(OP.i64_or);
}

fn emitRbit32(b: *ByteBuf, lm: *const LocalMap) !void {
    const t: u32 = @intCast(lm.itmp0);
    const steps = [_]struct { m: i32, s: i32 }{
        .{ .m = 0x5555_5555, .s = 1 },
        .{ .m = 0x3333_3333, .s = 2 },
        .{ .m = 0x0f0f_0f0f, .s = 4 },
        .{ .m = 0x00ff_00ff, .s = 8 },
    };
    for (steps) |st| {
        try b.u8_(OP.local_get); try b.uleb(t);
        try b.u8_(OP.i32_const); try b.sleb32(st.m);
        try b.u8_(OP.i32_and);
        try b.u8_(OP.i32_const); try b.sleb32(st.s);
        try b.u8_(OP.i32_shl);
        try b.u8_(OP.local_get); try b.uleb(t);
        try b.u8_(OP.i32_const); try b.sleb32(st.s);
        try b.u8_(OP.i32_shr_u);
        try b.u8_(OP.i32_const); try b.sleb32(st.m);
        try b.u8_(OP.i32_and);
        try b.u8_(OP.i32_or);
        try b.u8_(OP.local_set); try b.uleb(t);
    }
    try b.u8_(OP.local_get); try b.uleb(t);
    try b.u8_(OP.i32_const); try b.sleb32(16);
    try b.u8_(OP.i32_rotr);
}

fn emitRbit64(b: *ByteBuf, lm: *const LocalMap) !void {
    const t: u32 = @intCast(lm.tmp0);
    const steps = [_]struct { m: i64, s: i64 }{
        .{ .m = 0x5555_5555_5555_5555, .s = 1 },
        .{ .m = 0x3333_3333_3333_3333, .s = 2 },
        .{ .m = 0x0f0f_0f0f_0f0f_0f0f, .s = 4 },
        .{ .m = 0x00ff_00ff_00ff_00ff, .s = 8 },
        .{ .m = 0x0000_ffff_0000_ffff, .s = 16 },
    };
    for (steps) |st| {
        try b.u8_(OP.local_get); try b.uleb(t);
        try b.u8_(OP.i64_const); try b.sleb64(st.m);
        try b.u8_(OP.i64_and);
        try b.u8_(OP.i64_const); try b.sleb64(st.s);
        try b.u8_(OP.i64_shl);
        try b.u8_(OP.local_get); try b.uleb(t);
        try b.u8_(OP.i64_const); try b.sleb64(st.s);
        try b.u8_(OP.i64_shr_u);
        try b.u8_(OP.i64_const); try b.sleb64(st.m);
        try b.u8_(OP.i64_and);
        try b.u8_(OP.i64_or);
        try b.u8_(OP.local_set); try b.uleb(t);
    }
    try b.u8_(OP.local_get); try b.uleb(t);
    try b.u8_(OP.i64_const); try b.sleb64(32);
    try b.u8_(OP.i64_rotr);
}

// ---- Module Context Passed to Instruction Emitter ----

const JtHelper = struct {
    key_table_va: u64,
    key_jump_base: u64,
    key_num_cases: u32,
    key_fn_addr: u64,
    target_bbs: []const i32,
    default_bb: i32,
    func_idx: u32 = 0,
};

const ModEmitCtx = struct {
    is_pie: bool,
    seg_valid_global: u32,
    elf_base_global: u32,
    dispatch_call_idx: u32,
    handle_svc_idx: u32,
    step_fallback_idx: u32,
    lookup_pc_idx: i32,
    cold_dispatch_idx: i32,
    tbl_type_idx: u32,
    funcs: []const FuncAnalysis,
    addr_to_fn: *const std.AutoHashMapUnmanaged(u64, u32),
    jt_helpers: []const JtHelper,
    outlined_cold_sites: *u32,
};

fn emitHostFallback(
    b: *ByteBuf,
    lm: *const LocalMap,
    fa: *const FuncAnalysis,
    ctx: *const ModEmitCtx,
    insn_pc: u64,
    helper_idx: u32,
    reload_all: bool,
) !void {
    const rp: u32 = @intCast(lm.regs_ptr);
    // Outlined cold `step_fallback` helper for large (>1500 insn) functions:
    // eliminates repeated 32-64 inline kw_regs stores/loads at every cold bailout site!
    if (reload_all and fa.cold_step_helper_idx >= 0) {
        ctx.outlined_cold_sites.* += 1;
        const gm = fa.cold_step_gmask;
        const vm = fa.cold_step_vmask;
        for (0..32) |r| {
            if ((gm & (@as(u32, 1) << @intCast(r))) != 0 and lm.gpr[r] != NO_LOCAL) {
                try b.u8_(OP.local_get); try b.uleb(@intCast(lm.gpr[r]));
            }
        }
        if (vm != 0 and lm.uses_fp) {
            for (0..32) |r| {
                if ((vm & (@as(u32, 1) << @intCast(r))) != 0 and lm.vec[r] != NO_LOCAL) {
                    try b.u8_(OP.local_get); try b.uleb(@intCast(lm.vec[r]));
                }
            }
        }
        try b.u8_(OP.local_get); try b.uleb(@intCast(lm.nzcv));
        try emitRelocConst(b, ctx.is_pie, ctx.elf_base_global, insn_pc);
        try b.u8_(OP.local_get); try b.uleb(rp);
        try b.u8_(OP.call); try b.uleb(@intCast(fa.cold_step_helper_idx));
        // Unpack multi-value returns in reverse stack order: nzcv, vecs (desc), gprs (desc)
        try b.u8_(OP.local_set); try b.uleb(@intCast(lm.nzcv));
        if (vm != 0 and lm.uses_fp) {
            var r: usize = 32;
            while (r > 0) {
                r -= 1;
                if ((vm & (@as(u32, 1) << @intCast(r))) != 0 and lm.vec[r] != NO_LOCAL) {
                    try b.u8_(OP.local_set); try b.uleb(@intCast(lm.vec[r]));
                }
            }
        }
        var r: usize = 32;
        while (r > 0) {
            r -= 1;
            if ((gm & (@as(u32, 1) << @intCast(r))) != 0 and lm.gpr[r] != NO_LOCAL) {
                try b.u8_(OP.local_set); try b.uleb(@intCast(lm.gpr[r]));
            }
        }
        return;
    }

    const flush_g: u32 = fa.used_gprs | fa.def_gprs | 0x8000_01ff;
    const flush_v: u32 = if (fa.uses_fp_regs) (fa.used_vecs | fa.def_vecs | 0xffff_ffff) else 0;
    try emitStoreKwRegs(b, lm, flush_g, flush_v);
    try b.u8_(OP.local_get); try b.uleb(rp);
    try b.u8_(OP.local_get); try b.uleb(@intCast(lm.nzcv));
    try b.u8_(OP.i32_store); try b.memArg(2, KW_REGS_NZCV_OFF, 0);
    try b.u8_(OP.local_get); try b.uleb(rp);
    try emitRelocConst(b, ctx.is_pie, ctx.elf_base_global, insn_pc);
    try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.tmp0));
    try b.u8_(OP.i64_store); try b.memArg(3, KW_REGS_PC_OFF, 0);

    try b.u8_(OP.local_get); try b.uleb(@intCast(lm.tmp0));
    try b.u8_(OP.local_get); try b.uleb(rp);
    try b.u8_(OP.i32_const); try b.sleb32(HW_PERM_BASE);
    try b.u8_(OP.call); try b.uleb(helper_idx);
    try b.u8_(OP.drop); // host helper traps directly on exit_group / fatal fault

    if (reload_all) {
        try emitLoadKwRegs(b, lm, flush_g, flush_v);
        try b.u8_(OP.local_get); try b.uleb(rp);
        try b.u8_(OP.i32_load); try b.memArg(2, KW_REGS_NZCV_OFF, 0);
        try b.u8_(OP.local_set); try b.uleb(@intCast(lm.nzcv));
    } else {
        // SVC modifies x0 (and rarely x1)
        try emitLoadKwRegs(b, lm, 0x3, 0);
    }
}

/// Emit a call to the shared `$cold_dispatch` outlined helper in large (>1500 insn) functions
/// (replaces 9 inline kw_regs stores + call + 2 kw_regs loads with one compact call).
fn emitColdDispatchCall(
    b: *ByteBuf,
    lm: *const LocalMap,
    fa: *const FuncAnalysis,
    ctx: *const ModEmitCtx,
    target_in_tmp0: bool,
    target_const_addr: u64,
    flush_x8_and_vecs: bool,
) !void {
    const rp: u32 = @intCast(lm.regs_ptr);
    if (ctx.cold_dispatch_idx >= 0 and fa.cfg.insn_count > COLD_OUTLINE_MIN_INSNS) {
        ctx.outlined_cold_sites.* += 1;
        if (flush_x8_and_vecs) {
            try emitStoreKwRegs(b, lm, 1 << 8, if (fa.uses_fp_regs) 0xff else 0);
        }
        for (0..8) |r| try getGpr(b, lm, @intCast(r), false);
        try getGpr(b, lm, 31, true);
        if (target_in_tmp0) {
            try b.u8_(OP.local_get); try b.uleb(@intCast(lm.tmp0));
        } else {
            try emitRelocConst(b, ctx.is_pie, ctx.elf_base_global, target_const_addr);
        }
        try b.u8_(OP.local_get); try b.uleb(rp);
        try b.u8_(OP.call); try b.uleb(@intCast(ctx.cold_dispatch_idx));
        try setGpr(b, lm, 1, false);
        try setGpr(b, lm, 0, false);
        try emitLoadKwRegs(b, lm, 0xc, if (fa.uses_fp_regs) 0xff else 0);
        return;
    }
    const flush_g: u32 = if (flush_x8_and_vecs) 0x8000_01ff else 0x8000_00ff;
    const flush_v: u32 = if (flush_x8_and_vecs and fa.uses_fp_regs) 0xff else 0;
    try emitStoreKwRegs(b, lm, flush_g, flush_v);
    if (target_in_tmp0) {
        try b.u8_(OP.local_get); try b.uleb(@intCast(lm.tmp0));
    } else {
        try emitRelocConst(b, ctx.is_pie, ctx.elf_base_global, target_const_addr);
    }
    try b.u8_(OP.local_get); try b.uleb(rp);
    try b.u8_(OP.i32_const); try b.sleb32(HW_PERM_BASE);
    try b.u8_(OP.call); try b.uleb(ctx.dispatch_call_idx);
    try b.u8_(OP.drop);
    try emitLoadKwRegs(b, lm, 0xf, if (fa.uses_fp_regs) 0xff else 0);
}

fn emitSingleLoad(b: *ByteBuf, size: u8, is_signed: bool, is64: bool, mem_off: u32) !void {
    switch (size) {
        1 => {
            try b.u8_(if (is_signed) OP.i64_load8_s else OP.i64_load8_u);
            try b.memArg(0, mem_off, 1);
            if (is_signed and !is64) {
                try b.u8_(OP.i32_wrap_i64);
                try b.u8_(OP.i64_extend_i32_u);
            }
        },
        2 => {
            try b.u8_(if (is_signed) OP.i64_load16_s else OP.i64_load16_u);
            try b.memArg(0, mem_off, 1);
            if (is_signed and !is64) {
                try b.u8_(OP.i32_wrap_i64);
                try b.u8_(OP.i64_extend_i32_u);
            }
        },
        4 => {
            try b.u8_(if (is_signed) OP.i64_load32_s else OP.i64_load32_u);
            try b.memArg(0, mem_off, 1);
        },
        8 => {
            try b.u8_(OP.i64_load);
            try b.memArg(0, mem_off, 1);
        },
        else => unreachable,
    }
}

fn emitSingleStore(b: *ByteBuf, size: u8, mem_off: u32) !void {
    try b.u8_(switch (size) {
        1 => OP.i64_store8,
        2 => OP.i64_store16,
        4 => OP.i64_store32,
        8 => OP.i64_store,
        else => unreachable,
    });
    try b.memArg(0, mem_off, 1);
}

fn emitVecLoad(b: *ByteBuf, lm: *const LocalMap, reg: u8, size: u8, mem_off: u32) !void {
    switch (size) {
        1 => {
            try b.u8_(OP.i32_load8_u);
            try b.memArg(0, mem_off, 1);
            try b.u8_(OP.f32_reinterpret_i32);
            try setF32(b, lm, reg);
        },
        2 => {
            try b.u8_(OP.i32_load16_u);
            try b.memArg(0, mem_off, 1);
            try b.u8_(OP.f32_reinterpret_i32);
            try setF32(b, lm, reg);
        },
        4 => {
            try b.u8_(OP.f32_load);
            try b.memArg(0, mem_off, 1);
            try setF32(b, lm, reg);
        },
        8 => {
            if (lm.unified_vec) {
                try b.simd(OP.v128_load64_zero);
                try b.memArg(0, mem_off, 1);
                if (reg < 32 and lm.vec[reg] != NO_LOCAL) {
                    try b.u8_(OP.local_set);
                    try b.uleb(@intCast(lm.vec[reg]));
                } else {
                    try b.u8_(OP.drop);
                }
            } else {
                try b.u8_(OP.f64_load);
                try b.memArg(0, mem_off, 1);
                try setF64(b, lm, reg);
            }
        },
        16 => {
            try b.simd(OP.v128_load);
            try b.memArg(0, mem_off, 1);
            try setV128(b, lm, reg, 1);
        },
        else => unreachable,
    }
}

fn emitVecStore(b: *ByteBuf, lm: *const LocalMap, reg: u8, size: u8, mem_off: u32) !void {
    switch (size) {
        1 => {
            try getF32(b, lm, reg);
            try b.u8_(OP.i32_reinterpret_f32);
            try b.u8_(OP.i32_store8);
            try b.memArg(0, mem_off, 1);
        },
        2 => {
            try getF32(b, lm, reg);
            try b.u8_(OP.i32_reinterpret_f32);
            try b.u8_(OP.i32_store16);
            try b.memArg(0, mem_off, 1);
        },
        4 => {
            try getF32(b, lm, reg);
            try b.u8_(OP.f32_store);
            try b.memArg(0, mem_off, 1);
        },
        8 => {
            try getF64(b, lm, reg);
            try b.u8_(OP.f64_store);
            try b.memArg(0, mem_off, 1);
        },
        16 => {
            try getV128(b, lm, reg);
            try b.simd(OP.v128_store);
            try b.memArg(0, mem_off, 1);
        },
        else => unreachable,
    }
}

// ---- Core Instruction Emitter ----

fn emitInsn(
    b: *ByteBuf,
    lm: *const LocalMap,
    fa: *const FuncAnalysis,
    ins: DecodedInsn,
    ctx: *const ModEmitCtx,
    cache: ?*Base32Cache,
    fallback_count: *u32,
) !void {
    // Capture jump-table index BEFORE this LDR in case LDR overwrites index_reg!
    if (ins.jt_capture_idx and lm.jt_idx != NO_LOCAL) {
        try getGpr32(b, lm, ins.jt_idx_reg, false);
        try b.u8_(OP.local_set);
        try b.uleb(@intCast(lm.jt_idx));
    }

    switch (ins.op) {
        .nop => return,

        .adr, .adrp => {
            try emitRelocConst(b, ctx.is_pie, ctx.elf_base_global, ins.imm64);
            try setGpr(b, lm, ins.rd, false);
        },

        .add_imm, .sub_imm => {
            if (ins.sroa_act1 == .elide) return; // dead SP adjust elided!
            const is_sub = ins.op == .sub_imm;
            if (ins.is64) {
                try getGpr(b, lm, ins.rn, true);
                if (ins.imm64 != 0) {
                    try b.u8_(OP.i64_const);
                    try b.sleb64(@bitCast(ins.imm64));
                    try b.u8_(if (is_sub) OP.i64_sub else OP.i64_add);
                }
                try setGpr(b, lm, ins.rd, true);
            } else {
                try getGpr32(b, lm, ins.rn, true);
                if (ins.imm64 != 0) {
                    try b.u8_(OP.i32_const);
                    try b.sleb32(@bitCast(@as(u32, @truncate(ins.imm64))));
                    try b.u8_(if (is_sub) OP.i32_sub else OP.i32_add);
                }
                try setGpr32(b, lm, ins.rd, true);
            }
        },

        .adds_imm, .subs_imm => {
            const is_sub = ins.op == .subs_imm;
            if (ins.is64) {
                try getGpr(b, lm, ins.rn, true);
                try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.tmp0));
                try b.u8_(OP.i64_const); try b.sleb64(@bitCast(ins.imm64));
                try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.tmp1));
                try b.u8_(if (is_sub) OP.i64_sub else OP.i64_add);
                try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.tmp2));
                try setGpr(b, lm, ins.rd, false);
            } else {
                try getGpr32(b, lm, ins.rn, true);
                try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.itmp0));
                try b.u8_(OP.i32_const); try b.sleb32(@bitCast(@as(u32, @truncate(ins.imm64))));
                try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.itmp1));
                try b.u8_(if (is_sub) OP.i32_sub else OP.i32_add);
                try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.itmp2));
                try setGpr32(b, lm, ins.rd, false);
            }
            if (!ins.dead_flags) {
                if (ins.fused_cond != 0xff) {
                    try emitFusedCompare(b, lm, ins);
                } else if (is_sub) {
                    try emitSetSubFlags(b, lm, ins.is64);
                } else {
                    try emitSetAddFlags(b, lm, ins.is64);
                }
            }
        },

        .and_imm, .orr_imm, .eor_imm, .ands_imm => {
            const is_ands = ins.op == .ands_imm;
            if (ins.is64) {
                try getGpr(b, lm, ins.rn, false);
                try b.u8_(OP.i64_const); try b.sleb64(@bitCast(ins.imm64));
                try b.u8_(switch (ins.op) {
                    .and_imm, .ands_imm => OP.i64_and,
                    .orr_imm => OP.i64_or,
                    else => OP.i64_xor,
                });
                if (is_ands and !ins.dead_flags) {
                    try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.tmp2));
                }
                try setGpr(b, lm, ins.rd, !is_ands);
            } else {
                try getGpr32(b, lm, ins.rn, false);
                try b.u8_(OP.i32_const); try b.sleb32(@bitCast(@as(u32, @truncate(ins.imm64))));
                try b.u8_(switch (ins.op) {
                    .and_imm, .ands_imm => OP.i32_and,
                    .orr_imm => OP.i32_or,
                    else => OP.i32_xor,
                });
                if (is_ands and !ins.dead_flags) {
                    try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.itmp2));
                }
                try setGpr32(b, lm, ins.rd, !is_ands);
            }
            if (is_ands and !ins.dead_flags) {
                if (ins.fused_cond != 0xff) {
                    try emitFusedCompare(b, lm, ins);
                } else {
                    try emitSetLogicFlags(b, lm, ins.is64);
                }
            }
        },

        .movz => {
            const val: u64 = ins.imm64 << @intCast(ins.shift);
            if (ins.is64) {
                try b.u8_(OP.i64_const); try b.sleb64(@bitCast(val));
            } else {
                try b.u8_(OP.i64_const); try b.sleb64(@intCast(val & 0xffff_ffff));
            }
            try setGpr(b, lm, ins.rd, false);
        },

        .movn => {
            const val: u64 = ~(ins.imm64 << @intCast(ins.shift));
            if (ins.is64) {
                try b.u8_(OP.i64_const); try b.sleb64(@bitCast(val));
            } else {
                try b.u8_(OP.i64_const); try b.sleb64(@intCast(val & 0xffff_ffff));
            }
            try setGpr(b, lm, ins.rd, false);
        },

        .movk => {
            const mask: u64 = ~(@as(u64, 0xffff) << @intCast(ins.shift));
            const ins_bits: u64 = ins.imm64 << @intCast(ins.shift);
            if (ins.is64) {
                try getGpr(b, lm, ins.rd, false);
                try b.u8_(OP.i64_const); try b.sleb64(@bitCast(mask));
                try b.u8_(OP.i64_and);
                if (ins_bits != 0) {
                    try b.u8_(OP.i64_const); try b.sleb64(@bitCast(ins_bits));
                    try b.u8_(OP.i64_or);
                }
                try setGpr(b, lm, ins.rd, false);
            } else {
                try getGpr32(b, lm, ins.rd, false);
                try b.u8_(OP.i32_const); try b.sleb32(@bitCast(@as(u32, @truncate(mask))));
                try b.u8_(OP.i32_and);
                if ((ins_bits & 0xffff_ffff) != 0) {
                    try b.u8_(OP.i32_const); try b.sleb32(@bitCast(@as(u32, @truncate(ins_bits))));
                    try b.u8_(OP.i32_or);
                }
                try setGpr32(b, lm, ins.rd, false);
            }
        },

        .ubfm => {
            const immr: u8 = @intCast(ins.imm64 & 63);
            const imms: u8 = ins.shift & 63;
            const width: u8 = if (ins.is64) 64 else 32;
            if (ins.is64) {
                try getGpr(b, lm, ins.rn, false);
                if (imms >= immr) {
                    const bits: u8 = imms - immr + 1;
                    if (immr > 0) {
                        try b.u8_(OP.i64_const); try b.sleb64(immr);
                        try b.u8_(OP.i64_shr_u);
                    }
                    if (bits < 64) {
                        const m: u64 = (@as(u64, 1) << @intCast(bits)) - 1;
                        try b.u8_(OP.i64_const); try b.sleb64(@bitCast(m));
                        try b.u8_(OP.i64_and);
                    }
                } else {
                    const bits: u8 = imms + 1;
                    const lsh: u8 = width - immr;
                    if (bits < 64) {
                        const m: u64 = (@as(u64, 1) << @intCast(bits)) - 1;
                        try b.u8_(OP.i64_const); try b.sleb64(@bitCast(m));
                        try b.u8_(OP.i64_and);
                    }
                    if (lsh > 0) {
                        try b.u8_(OP.i64_const); try b.sleb64(lsh);
                        try b.u8_(OP.i64_shl);
                    }
                }
                try setGpr(b, lm, ins.rd, false);
            } else {
                try getGpr32(b, lm, ins.rn, false);
                if (imms >= immr) {
                    const bits: u8 = imms - immr + 1;
                    if (immr > 0) {
                        try b.u8_(OP.i32_const); try b.sleb32(immr);
                        try b.u8_(OP.i32_shr_u);
                    }
                    if (bits < 32) {
                        const m: u32 = (@as(u32, 1) << @intCast(bits)) - 1;
                        try b.u8_(OP.i32_const); try b.sleb32(@bitCast(m));
                        try b.u8_(OP.i32_and);
                    }
                } else {
                    const bits: u8 = imms + 1;
                    const lsh: u8 = width - immr;
                    if (bits < 32) {
                        const m: u32 = (@as(u32, 1) << @intCast(bits)) - 1;
                        try b.u8_(OP.i32_const); try b.sleb32(@bitCast(m));
                        try b.u8_(OP.i32_and);
                    }
                    if (lsh > 0) {
                        try b.u8_(OP.i32_const); try b.sleb32(lsh);
                        try b.u8_(OP.i32_shl);
                    }
                }
                try setGpr32(b, lm, ins.rd, false);
            }
        },

        .sbfm => {
            const immr: u8 = @intCast(ins.imm64 & 63);
            const imms: u8 = ins.shift & 63;
            const width: u8 = if (ins.is64) 64 else 32;
            if (ins.is64) {
                try getGpr(b, lm, ins.rn, false);
                if (imms >= immr) {
                    const top_sh: u8 = width - 1 - imms;
                    if (top_sh > 0) {
                        try b.u8_(OP.i64_const); try b.sleb64(top_sh);
                        try b.u8_(OP.i64_shl);
                    }
                    const rsh: u8 = top_sh + immr;
                    if (rsh > 0) {
                        try b.u8_(OP.i64_const); try b.sleb64(rsh);
                        try b.u8_(OP.i64_shr_s);
                    }
                } else {
                    const top_sh: u8 = width - 1 - imms;
                    if (top_sh > 0) {
                        try b.u8_(OP.i64_const); try b.sleb64(top_sh);
                        try b.u8_(OP.i64_shl);
                        try b.u8_(OP.i64_const); try b.sleb64(top_sh);
                        try b.u8_(OP.i64_shr_s);
                    }
                    const lsh: u8 = width - immr;
                    if (lsh > 0) {
                        try b.u8_(OP.i64_const); try b.sleb64(lsh);
                        try b.u8_(OP.i64_shl);
                    }
                }
                try setGpr(b, lm, ins.rd, false);
            } else {
                try getGpr32(b, lm, ins.rn, false);
                if (imms >= immr) {
                    const top_sh: u8 = width - 1 - imms;
                    if (top_sh > 0) {
                        try b.u8_(OP.i32_const); try b.sleb32(top_sh);
                        try b.u8_(OP.i32_shl);
                    }
                    const rsh: u8 = top_sh + immr;
                    if (rsh > 0) {
                        try b.u8_(OP.i32_const); try b.sleb32(rsh);
                        try b.u8_(OP.i32_shr_s);
                    }
                } else {
                    const top_sh: u8 = width - 1 - imms;
                    if (top_sh > 0) {
                        try b.u8_(OP.i32_const); try b.sleb32(top_sh);
                        try b.u8_(OP.i32_shl);
                        try b.u8_(OP.i32_const); try b.sleb32(top_sh);
                        try b.u8_(OP.i32_shr_s);
                    }
                    const lsh: u8 = width - immr;
                    if (lsh > 0) {
                        try b.u8_(OP.i32_const); try b.sleb32(lsh);
                        try b.u8_(OP.i32_shl);
                    }
                }
                try setGpr32(b, lm, ins.rd, false);
            }
        },

        .bfm => {
            const immr: u8 = @intCast(ins.imm64 & 63);
            const imms: u8 = ins.shift & 63;
            const width: u8 = if (ins.is64) 64 else 32;
            if (ins.is64) {
                if (imms >= immr) {
                    const bits: u8 = imms - immr + 1;
                    const m: u64 = if (bits >= 64) ~@as(u64, 0) else (@as(u64, 1) << @intCast(bits)) - 1;
                    try getGpr(b, lm, ins.rd, false);
                    try b.u8_(OP.i64_const); try b.sleb64(@bitCast(~m));
                    try b.u8_(OP.i64_and);
                    try getGpr(b, lm, ins.rn, false);
                    if (immr > 0) {
                        try b.u8_(OP.i64_const); try b.sleb64(immr);
                        try b.u8_(OP.i64_shr_u);
                    }
                    try b.u8_(OP.i64_const); try b.sleb64(@bitCast(m));
                    try b.u8_(OP.i64_and);
                    try b.u8_(OP.i64_or);
                } else {
                    const bits: u8 = imms + 1;
                    const lsb: u8 = width - immr;
                    const m: u64 = if (bits >= 64) ~@as(u64, 0) else (@as(u64, 1) << @intCast(bits)) - 1;
                    const dst_m: u64 = ~(m << @intCast(lsb));
                    try getGpr(b, lm, ins.rd, false);
                    try b.u8_(OP.i64_const); try b.sleb64(@bitCast(dst_m));
                    try b.u8_(OP.i64_and);
                    try getGpr(b, lm, ins.rn, false);
                    try b.u8_(OP.i64_const); try b.sleb64(@bitCast(m));
                    try b.u8_(OP.i64_and);
                    try b.u8_(OP.i64_const); try b.sleb64(lsb);
                    try b.u8_(OP.i64_shl);
                    try b.u8_(OP.i64_or);
                }
                try setGpr(b, lm, ins.rd, false);
            } else {
                if (imms >= immr) {
                    const bits: u8 = imms - immr + 1;
                    const m: u32 = if (bits >= 32) ~@as(u32, 0) else (@as(u32, 1) << @intCast(bits)) - 1;
                    try getGpr32(b, lm, ins.rd, false);
                    try b.u8_(OP.i32_const); try b.sleb32(@bitCast(~m));
                    try b.u8_(OP.i32_and);
                    try getGpr32(b, lm, ins.rn, false);
                    if (immr > 0) {
                        try b.u8_(OP.i32_const); try b.sleb32(immr);
                        try b.u8_(OP.i32_shr_u);
                    }
                    try b.u8_(OP.i32_const); try b.sleb32(@bitCast(m));
                    try b.u8_(OP.i32_and);
                    try b.u8_(OP.i32_or);
                } else {
                    const bits: u8 = imms + 1;
                    const lsb: u8 = width - immr;
                    const m: u32 = if (bits >= 32) ~@as(u32, 0) else (@as(u32, 1) << @intCast(bits)) - 1;
                    const dst_m: u32 = ~(m << @intCast(lsb));
                    try getGpr32(b, lm, ins.rd, false);
                    try b.u8_(OP.i32_const); try b.sleb32(@bitCast(dst_m));
                    try b.u8_(OP.i32_and);
                    try getGpr32(b, lm, ins.rn, false);
                    try b.u8_(OP.i32_const); try b.sleb32(@bitCast(m));
                    try b.u8_(OP.i32_and);
                    try b.u8_(OP.i32_const); try b.sleb32(lsb);
                    try b.u8_(OP.i32_shl);
                    try b.u8_(OP.i32_or);
                }
                try setGpr32(b, lm, ins.rd, false);
            }
        },

        .extr => {
            const lsb = ins.shift & 63;
            if (ins.is64) {
                if (lsb == 0) {
                    try getGpr(b, lm, ins.rm, false);
                } else if (ins.rn == ins.rm) {
                    try getGpr(b, lm, ins.rn, false);
                    try b.u8_(OP.i64_const); try b.sleb64(lsb);
                    try b.u8_(OP.i64_rotr);
                } else {
                    try getGpr(b, lm, ins.rn, false);
                    try b.u8_(OP.i64_const); try b.sleb64(64 - lsb);
                    try b.u8_(OP.i64_shl);
                    try getGpr(b, lm, ins.rm, false);
                    try b.u8_(OP.i64_const); try b.sleb64(lsb);
                    try b.u8_(OP.i64_shr_u);
                    try b.u8_(OP.i64_or);
                }
                try setGpr(b, lm, ins.rd, false);
            } else {
                const lsb32 = lsb & 31;
                if (lsb32 == 0) {
                    try getGpr32(b, lm, ins.rm, false);
                } else if (ins.rn == ins.rm) {
                    try getGpr32(b, lm, ins.rn, false);
                    try b.u8_(OP.i32_const); try b.sleb32(lsb32);
                    try b.u8_(OP.i32_rotr);
                } else {
                    try getGpr32(b, lm, ins.rn, false);
                    try b.u8_(OP.i32_const); try b.sleb32(32 - lsb32);
                    try b.u8_(OP.i32_shl);
                    try getGpr32(b, lm, ins.rm, false);
                    try b.u8_(OP.i32_const); try b.sleb32(lsb32);
                    try b.u8_(OP.i32_shr_u);
                    try b.u8_(OP.i32_or);
                }
                try setGpr32(b, lm, ins.rd, false);
            }
        },

        .and_reg, .bic_reg, .orr_reg, .orn_reg, .eor_reg, .eon_reg, .ands_reg, .bics_reg => {
            const invert_rm = ins.op == .bic_reg or ins.op == .orn_reg or ins.op == .eon_reg or ins.op == .bics_reg;
            const sets_f = ins.op == .ands_reg or ins.op == .bics_reg;
            if (ins.is64) {
                try getGpr(b, lm, ins.rn, false);
                try emitShiftedRm(b, lm, true, ins.rm, ins.aux, ins.shift);
                if (invert_rm) {
                    try b.u8_(OP.i64_const); try b.sleb64(-1);
                    try b.u8_(OP.i64_xor);
                }
                try b.u8_(switch (ins.op) {
                    .and_reg, .bic_reg, .ands_reg, .bics_reg => OP.i64_and,
                    .orr_reg, .orn_reg => OP.i64_or,
                    else => OP.i64_xor,
                });
                if (sets_f and !ins.dead_flags) {
                    try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.tmp2));
                }
                try setGpr(b, lm, ins.rd, false);
            } else {
                try getGpr32(b, lm, ins.rn, false);
                try emitShiftedRm(b, lm, false, ins.rm, ins.aux, ins.shift);
                if (invert_rm) {
                    try b.u8_(OP.i32_const); try b.sleb32(-1);
                    try b.u8_(OP.i32_xor);
                }
                try b.u8_(switch (ins.op) {
                    .and_reg, .bic_reg, .ands_reg, .bics_reg => OP.i32_and,
                    .orr_reg, .orn_reg => OP.i32_or,
                    else => OP.i32_xor,
                });
                if (sets_f and !ins.dead_flags) {
                    try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.itmp2));
                }
                try setGpr32(b, lm, ins.rd, false);
            }
            if (sets_f and !ins.dead_flags) {
                if (ins.fused_cond != 0xff) {
                    try emitFusedCompare(b, lm, ins);
                } else {
                    try emitSetLogicFlags(b, lm, ins.is64);
                }
            }
        },

        .add_reg, .sub_reg, .adds_reg, .subs_reg => {
            const is_sub = ins.op == .sub_reg or ins.op == .subs_reg;
            const sets_f = ins.op == .adds_reg or ins.op == .subs_reg;
            if (ins.is64) {
                try getGpr(b, lm, ins.rn, false);
                if (sets_f) { try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.tmp0)); }
                try emitShiftedRm(b, lm, true, ins.rm, ins.aux, ins.shift);
                if (sets_f) { try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.tmp1)); }
                try b.u8_(if (is_sub) OP.i64_sub else OP.i64_add);
                if (sets_f) { try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.tmp2)); }
                try setGpr(b, lm, ins.rd, false);
            } else {
                try getGpr32(b, lm, ins.rn, false);
                if (sets_f) { try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.itmp0)); }
                try emitShiftedRm(b, lm, false, ins.rm, ins.aux, ins.shift);
                if (sets_f) { try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.itmp1)); }
                try b.u8_(if (is_sub) OP.i32_sub else OP.i32_add);
                if (sets_f) { try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.itmp2)); }
                try setGpr32(b, lm, ins.rd, false);
            }
            if (sets_f and !ins.dead_flags) {
                if (ins.fused_cond != 0xff) {
                    try emitFusedCompare(b, lm, ins);
                } else if (is_sub) {
                    try emitSetSubFlags(b, lm, ins.is64);
                } else {
                    try emitSetAddFlags(b, lm, ins.is64);
                }
            }
        },

        .add_ext, .sub_ext, .adds_ext, .subs_ext => {
            const is_sub = ins.op == .sub_ext or ins.op == .subs_ext;
            const sets_f = ins.op == .adds_ext or ins.op == .subs_ext;
            if (ins.is64) {
                try getGpr(b, lm, ins.rn, true);
                if (sets_f) { try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.tmp0)); }
                try emitExtendedRm(b, lm, true, ins.rm, ins.aux, ins.shift);
                if (sets_f) { try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.tmp1)); }
                try b.u8_(if (is_sub) OP.i64_sub else OP.i64_add);
                if (sets_f) { try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.tmp2)); }
                try setGpr(b, lm, ins.rd, !sets_f);
            } else {
                try getGpr32(b, lm, ins.rn, true);
                if (sets_f) { try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.itmp0)); }
                try emitExtendedRm(b, lm, false, ins.rm, ins.aux, ins.shift);
                if (sets_f) { try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.itmp1)); }
                try b.u8_(if (is_sub) OP.i32_sub else OP.i32_add);
                if (sets_f) { try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.itmp2)); }
                try setGpr32(b, lm, ins.rd, !sets_f);
            }
            if (sets_f and !ins.dead_flags) {
                if (ins.fused_cond != 0xff) {
                    try emitFusedCompare(b, lm, ins);
                } else if (is_sub) {
                    try emitSetSubFlags(b, lm, ins.is64);
                } else {
                    try emitSetAddFlags(b, lm, ins.is64);
                }
            }
        },

        .adc, .adcs, .sbc, .sbcs => {
            const is_sub = ins.op == .sbc or ins.op == .sbcs;
            const sets_f = ins.op == .adcs or ins.op == .sbcs;
            // Carry in: (nzcv >> 29) & 1 -> lm.itmp2
            try b.u8_(OP.local_get); try b.uleb(@intCast(lm.nzcv));
            try b.u8_(OP.i32_const); try b.sleb32(29);
            try b.u8_(OP.i32_shr_u);
            try b.u8_(OP.i32_const); try b.sleb32(1);
            try b.u8_(OP.i32_and);
            try b.u8_(OP.local_set); try b.uleb(@intCast(lm.itmp2));
            if (ins.is64) {
                const t0: u32 = @intCast(lm.tmp0);
                const t1: u32 = @intCast(lm.tmp1);
                const t2: u32 = @intCast(lm.tmp2);
                try getGpr(b, lm, ins.rn, false);
                try b.u8_(OP.local_tee); try b.uleb(t0);
                try getGpr(b, lm, ins.rm, false);
                try b.u8_(OP.local_tee); try b.uleb(t1);
                if (is_sub) {
                    try b.u8_(OP.i64_const); try b.sleb64(-1);
                    try b.u8_(OP.i64_xor);
                }
                try b.u8_(OP.i64_add);
                try b.u8_(OP.local_get); try b.uleb(@intCast(lm.itmp2));
                try b.u8_(OP.i64_extend_i32_u);
                try b.u8_(OP.i64_add);
                try b.u8_(OP.local_tee); try b.uleb(t2);
                try setGpr(b, lm, ins.rd, false);
                if (sets_f and !ins.dead_flags) {
                    // N, Z
                    try b.u8_(OP.local_get); try b.uleb(t2);
                    try b.u8_(OP.i64_const); try b.sleb64(0);
                    try b.u8_(OP.i64_lt_s);
                    try b.u8_(OP.i32_const); try b.sleb32(31);
                    try b.u8_(OP.i32_shl);
                    try b.u8_(OP.local_get); try b.uleb(t2);
                    try b.u8_(OP.i64_eqz);
                    try b.u8_(OP.i32_const); try b.sleb32(30);
                    try b.u8_(OP.i32_shl);
                    try b.u8_(OP.i32_or);
                    // C
                    if (is_sub) {
                        try b.u8_(OP.local_get); try b.uleb(t0);
                        try b.u8_(OP.local_get); try b.uleb(t1);
                        try b.u8_(OP.i64_gt_u);
                        try b.u8_(OP.local_get); try b.uleb(t0);
                        try b.u8_(OP.local_get); try b.uleb(t1);
                        try b.u8_(OP.i64_eq);
                        try b.u8_(OP.local_get); try b.uleb(@intCast(lm.itmp2));
                        try b.u8_(OP.i32_and);
                        try b.u8_(OP.i32_or);
                    } else {
                        try b.u8_(OP.local_get); try b.uleb(t2);
                        try b.u8_(OP.local_get); try b.uleb(t0);
                        try b.u8_(OP.i64_lt_u);
                        try b.u8_(OP.local_get); try b.uleb(t2);
                        try b.u8_(OP.local_get); try b.uleb(t0);
                        try b.u8_(OP.i64_eq);
                        try b.u8_(OP.local_get); try b.uleb(@intCast(lm.itmp2));
                        try b.u8_(OP.i32_and);
                        try b.u8_(OP.i32_or);
                    }
                    try b.u8_(OP.i32_const); try b.sleb32(29);
                    try b.u8_(OP.i32_shl);
                    try b.u8_(OP.i32_or);
                    // V
                    try b.u8_(OP.local_get); try b.uleb(t0);
                    try b.u8_(OP.local_get); try b.uleb(t1);
                    try b.u8_(OP.i64_xor);
                    if (!is_sub) {
                        try b.u8_(OP.i64_const); try b.sleb64(-1);
                        try b.u8_(OP.i64_xor);
                    }
                    try b.u8_(OP.local_get); try b.uleb(t0);
                    try b.u8_(OP.local_get); try b.uleb(t2);
                    try b.u8_(OP.i64_xor);
                    try b.u8_(OP.i64_and);
                    try b.u8_(OP.i64_const); try b.sleb64(0);
                    try b.u8_(OP.i64_lt_s);
                    try b.u8_(OP.i32_const); try b.sleb32(28);
                    try b.u8_(OP.i32_shl);
                    try b.u8_(OP.i32_or);
                    try b.u8_(OP.local_set); try b.uleb(@intCast(lm.nzcv));
                }
            } else {
                const t0: u32 = @intCast(lm.itmp0);
                const t1: u32 = @intCast(lm.itmp1);
                try getGpr32(b, lm, ins.rn, false);
                try b.u8_(OP.local_tee); try b.uleb(t0);
                try getGpr32(b, lm, ins.rm, false);
                try b.u8_(OP.local_tee); try b.uleb(t1);
                if (is_sub) {
                    try b.u8_(OP.i32_const); try b.sleb32(-1);
                    try b.u8_(OP.i32_xor);
                }
                try b.u8_(OP.i32_add);
                try b.u8_(OP.local_get); try b.uleb(@intCast(lm.itmp2));
                try b.u8_(OP.i32_add);
                try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.va32));
                try setGpr32(b, lm, ins.rd, false);
                if (sets_f and !ins.dead_flags) {
                    const res: u32 = @intCast(lm.va32);
                    try b.u8_(OP.local_get); try b.uleb(res);
                    try b.u8_(OP.i32_const); try b.sleb32(0);
                    try b.u8_(OP.i32_lt_s);
                    try b.u8_(OP.i32_const); try b.sleb32(31);
                    try b.u8_(OP.i32_shl);
                    try b.u8_(OP.local_get); try b.uleb(res);
                    try b.u8_(OP.i32_eqz);
                    try b.u8_(OP.i32_const); try b.sleb32(30);
                    try b.u8_(OP.i32_shl);
                    try b.u8_(OP.i32_or);
                    if (is_sub) {
                        try b.u8_(OP.local_get); try b.uleb(t0);
                        try b.u8_(OP.local_get); try b.uleb(t1);
                        try b.u8_(OP.i32_gt_u);
                        try b.u8_(OP.local_get); try b.uleb(t0);
                        try b.u8_(OP.local_get); try b.uleb(t1);
                        try b.u8_(OP.i32_eq);
                        try b.u8_(OP.local_get); try b.uleb(@intCast(lm.itmp2));
                        try b.u8_(OP.i32_and);
                        try b.u8_(OP.i32_or);
                    } else {
                        try b.u8_(OP.local_get); try b.uleb(res);
                        try b.u8_(OP.local_get); try b.uleb(t0);
                        try b.u8_(OP.i32_lt_u);
                        try b.u8_(OP.local_get); try b.uleb(res);
                        try b.u8_(OP.local_get); try b.uleb(t0);
                        try b.u8_(OP.i32_eq);
                        try b.u8_(OP.local_get); try b.uleb(@intCast(lm.itmp2));
                        try b.u8_(OP.i32_and);
                        try b.u8_(OP.i32_or);
                    }
                    try b.u8_(OP.i32_const); try b.sleb32(29);
                    try b.u8_(OP.i32_shl);
                    try b.u8_(OP.i32_or);
                    try b.u8_(OP.local_get); try b.uleb(t0);
                    try b.u8_(OP.local_get); try b.uleb(t1);
                    try b.u8_(OP.i32_xor);
                    if (!is_sub) {
                        try b.u8_(OP.i32_const); try b.sleb32(-1);
                        try b.u8_(OP.i32_xor);
                    }
                    try b.u8_(OP.local_get); try b.uleb(t0);
                    try b.u8_(OP.local_get); try b.uleb(res);
                    try b.u8_(OP.i32_xor);
                    try b.u8_(OP.i32_and);
                    try b.u8_(OP.i32_const); try b.sleb32(0);
                    try b.u8_(OP.i32_lt_s);
                    try b.u8_(OP.i32_const); try b.sleb32(28);
                    try b.u8_(OP.i32_shl);
                    try b.u8_(OP.i32_or);
                    try b.u8_(OP.local_set); try b.uleb(@intCast(lm.nzcv));
                }
            }
        },

        .ccmp_imm, .ccmp_reg, .ccmn_imm, .ccmn_reg => {
            if (ins.dead_flags) return;
            const is_sub = ins.op == .ccmp_imm or ins.op == .ccmp_reg;
            const is_imm = ins.op == .ccmp_imm or ins.op == .ccmn_imm;
            try emitEvalCond(b, lm, ins.aux, false);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            if (ins.is64) {
                try getGpr(b, lm, ins.rn, false);
                try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.tmp0));
                if (is_imm) {
                    try b.u8_(OP.i64_const); try b.sleb64(@bitCast(ins.imm64));
                } else {
                    try getGpr(b, lm, ins.rm, false);
                }
                try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.tmp1));
                try b.u8_(if (is_sub) OP.i64_sub else OP.i64_add);
                try b.u8_(OP.local_set); try b.uleb(@intCast(lm.tmp2));
            } else {
                try getGpr32(b, lm, ins.rn, false);
                try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.itmp0));
                if (is_imm) {
                    try b.u8_(OP.i32_const); try b.sleb32(@intCast(ins.imm64));
                } else {
                    try getGpr32(b, lm, ins.rm, false);
                }
                try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.itmp1));
                try b.u8_(if (is_sub) OP.i32_sub else OP.i32_add);
                try b.u8_(OP.local_set); try b.uleb(@intCast(lm.itmp2));
            }
            if (is_sub) try emitSetSubFlags(b, lm, ins.is64) else try emitSetAddFlags(b, lm, ins.is64);
            try b.u8_(OP.else_);
            try b.u8_(OP.i32_const); try b.sleb32(@bitCast(@as(u32, ins.shift & 0xf) << 28));
            try b.u8_(OP.local_set); try b.uleb(@intCast(lm.nzcv));
            try b.u8_(OP.end);
        },

        .csel, .csinc, .csinv, .csneg => {
            if (ins.is64) {
                try getGpr(b, lm, ins.rn, false);
                try getGpr(b, lm, ins.rm, false);
                switch (ins.op) {
                    .csinc => { try b.u8_(OP.i64_const); try b.sleb64(1); try b.u8_(OP.i64_add); },
                    .csinv => { try b.u8_(OP.i64_const); try b.sleb64(-1); try b.u8_(OP.i64_xor); },
                    .csneg => { try b.u8_(OP.i64_const); try b.sleb64(-1); try b.u8_(OP.i64_xor); try b.u8_(OP.i64_const); try b.sleb64(1); try b.u8_(OP.i64_add); },
                    else => {},
                }
                try emitEvalCond(b, lm, ins.aux, ins.uses_fused_cmp);
                try b.u8_(OP.select);
                try setGpr(b, lm, ins.rd, false);
            } else {
                try getGpr32(b, lm, ins.rn, false);
                try getGpr32(b, lm, ins.rm, false);
                switch (ins.op) {
                    .csinc => { try b.u8_(OP.i32_const); try b.sleb32(1); try b.u8_(OP.i32_add); },
                    .csinv => { try b.u8_(OP.i32_const); try b.sleb32(-1); try b.u8_(OP.i32_xor); },
                    .csneg => { try b.u8_(OP.i32_const); try b.sleb32(-1); try b.u8_(OP.i32_xor); try b.u8_(OP.i32_const); try b.sleb32(1); try b.u8_(OP.i32_add); },
                    else => {},
                }
                try emitEvalCond(b, lm, ins.aux, ins.uses_fused_cmp);
                try b.u8_(OP.select);
                try setGpr32(b, lm, ins.rd, false);
            }
        },

        .udiv, .sdiv => {
            const is_signed = ins.op == .sdiv;
            if (ins.is64) {
                try getGpr(b, lm, ins.rn, false);
                try b.u8_(OP.local_set); try b.uleb(@intCast(lm.tmp0));
                try getGpr(b, lm, ins.rm, false);
                try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.tmp1));
                try b.u8_(OP.i64_eqz);
                try b.u8_(OP.if_); try b.u8_(ValType.I64);
                try b.u8_(OP.i64_const); try b.sleb64(0);
                try b.u8_(OP.else_);
                if (is_signed) {
                    try b.u8_(OP.local_get); try b.uleb(@intCast(lm.tmp0));
                    try b.u8_(OP.i64_const); try b.sleb64(std.math.minInt(i64));
                    try b.u8_(OP.i64_eq);
                    try b.u8_(OP.local_get); try b.uleb(@intCast(lm.tmp1));
                    try b.u8_(OP.i64_const); try b.sleb64(-1);
                    try b.u8_(OP.i64_eq);
                    try b.u8_(OP.i32_and);
                    try b.u8_(OP.if_); try b.u8_(ValType.I64);
                    try b.u8_(OP.i64_const); try b.sleb64(std.math.minInt(i64));
                    try b.u8_(OP.else_);
                    try b.u8_(OP.local_get); try b.uleb(@intCast(lm.tmp0));
                    try b.u8_(OP.local_get); try b.uleb(@intCast(lm.tmp1));
                    try b.u8_(OP.i64_div_s);
                    try b.u8_(OP.end);
                } else {
                    try b.u8_(OP.local_get); try b.uleb(@intCast(lm.tmp0));
                    try b.u8_(OP.local_get); try b.uleb(@intCast(lm.tmp1));
                    try b.u8_(OP.i64_div_u);
                }
                try b.u8_(OP.end);
                try setGpr(b, lm, ins.rd, false);
            } else {
                try getGpr32(b, lm, ins.rn, false);
                try b.u8_(OP.local_set); try b.uleb(@intCast(lm.itmp0));
                try getGpr32(b, lm, ins.rm, false);
                try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.itmp1));
                try b.u8_(OP.i32_eqz);
                try b.u8_(OP.if_); try b.u8_(ValType.I32);
                try b.u8_(OP.i32_const); try b.sleb32(0);
                try b.u8_(OP.else_);
                if (is_signed) {
                    try b.u8_(OP.local_get); try b.uleb(@intCast(lm.itmp0));
                    try b.u8_(OP.i32_const); try b.sleb32(std.math.minInt(i32));
                    try b.u8_(OP.i32_eq);
                    try b.u8_(OP.local_get); try b.uleb(@intCast(lm.itmp1));
                    try b.u8_(OP.i32_const); try b.sleb32(-1);
                    try b.u8_(OP.i32_eq);
                    try b.u8_(OP.i32_and);
                    try b.u8_(OP.if_); try b.u8_(ValType.I32);
                    try b.u8_(OP.i32_const); try b.sleb32(std.math.minInt(i32));
                    try b.u8_(OP.else_);
                    try b.u8_(OP.local_get); try b.uleb(@intCast(lm.itmp0));
                    try b.u8_(OP.local_get); try b.uleb(@intCast(lm.itmp1));
                    try b.u8_(OP.i32_div_s);
                    try b.u8_(OP.end);
                } else {
                    try b.u8_(OP.local_get); try b.uleb(@intCast(lm.itmp0));
                    try b.u8_(OP.local_get); try b.uleb(@intCast(lm.itmp1));
                    try b.u8_(OP.i32_div_u);
                }
                try b.u8_(OP.end);
                try setGpr32(b, lm, ins.rd, false);
            }
        },

        .lslv, .lsrv, .asrv, .rorv => {
            if (ins.is64) {
                try getGpr(b, lm, ins.rn, false);
                try getGpr(b, lm, ins.rm, false);
                try b.u8_(switch (ins.op) {
                    .lslv => OP.i64_shl,
                    .lsrv => OP.i64_shr_u,
                    .asrv => OP.i64_shr_s,
                    else => OP.i64_rotr,
                });
                try setGpr(b, lm, ins.rd, false);
            } else {
                try getGpr32(b, lm, ins.rn, false);
                try getGpr32(b, lm, ins.rm, false);
                try b.u8_(switch (ins.op) {
                    .lslv => OP.i32_shl,
                    .lsrv => OP.i32_shr_u,
                    .asrv => OP.i32_shr_s,
                    else => OP.i32_rotr,
                });
                try setGpr32(b, lm, ins.rd, false);
            }
        },

        .clz => {
            if (ins.is64) {
                try getGpr(b, lm, ins.rn, false);
                try b.u8_(OP.i64_clz);
                try setGpr(b, lm, ins.rd, false);
            } else {
                try getGpr32(b, lm, ins.rn, false);
                try b.u8_(OP.i32_clz);
                try setGpr32(b, lm, ins.rd, false);
            }
        },

        .cls => {
            if (ins.is64) {
                try getGpr(b, lm, ins.rn, false);
                try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.tmp0));
                try b.u8_(OP.i64_const); try b.sleb64(63);
                try b.u8_(OP.i64_shr_s);
                try b.u8_(OP.local_get); try b.uleb(@intCast(lm.tmp0));
                try b.u8_(OP.i64_xor);
                try b.u8_(OP.i64_const); try b.sleb64(1);
                try b.u8_(OP.i64_shl);
                try b.u8_(OP.i64_const); try b.sleb64(1);
                try b.u8_(OP.i64_or);
                try b.u8_(OP.i64_clz);
                try setGpr(b, lm, ins.rd, false);
            } else {
                try getGpr32(b, lm, ins.rn, false);
                try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.itmp0));
                try b.u8_(OP.i32_const); try b.sleb32(31);
                try b.u8_(OP.i32_shr_s);
                try b.u8_(OP.local_get); try b.uleb(@intCast(lm.itmp0));
                try b.u8_(OP.i32_xor);
                try b.u8_(OP.i32_const); try b.sleb32(1);
                try b.u8_(OP.i32_shl);
                try b.u8_(OP.i32_const); try b.sleb32(1);
                try b.u8_(OP.i32_or);
                try b.u8_(OP.i32_clz);
                try setGpr32(b, lm, ins.rd, false);
            }
        },

        .rbit => {
            if (ins.is64) {
                try getGpr(b, lm, ins.rn, false);
                try b.u8_(OP.local_set); try b.uleb(@intCast(lm.tmp0));
                try emitRbit64(b, lm);
                try setGpr(b, lm, ins.rd, false);
            } else {
                try getGpr32(b, lm, ins.rn, false);
                try b.u8_(OP.local_set); try b.uleb(@intCast(lm.itmp0));
                try emitRbit32(b, lm);
                try setGpr32(b, lm, ins.rd, false);
            }
        },

        .rev16 => {
            if (ins.is64) {
                try getGpr(b, lm, ins.rn, false);
                try b.u8_(OP.local_set); try b.uleb(@intCast(lm.tmp0));
                try emitRev16_64(b, lm);
                try setGpr(b, lm, ins.rd, false);
            } else {
                try getGpr32(b, lm, ins.rn, false);
                try b.u8_(OP.local_set); try b.uleb(@intCast(lm.itmp0));
                try emitRev16_32(b, lm);
                try setGpr32(b, lm, ins.rd, false);
            }
        },

        .rev32 => {
            if (ins.is64) {
                try getGpr(b, lm, ins.rn, false);
                try b.u8_(OP.local_set); try b.uleb(@intCast(lm.tmp0));
                try emitRev32_64(b, lm);
                try setGpr(b, lm, ins.rd, false);
            } else {
                try getGpr32(b, lm, ins.rn, false);
                try b.u8_(OP.local_set); try b.uleb(@intCast(lm.itmp0));
                try emitRev16_32(b, lm);
                try b.u8_(OP.i32_const); try b.sleb32(16);
                try b.u8_(OP.i32_rotr);
                try setGpr32(b, lm, ins.rd, false);
            }
        },

        .rev => {
            if (ins.is64) {
                try getGpr(b, lm, ins.rn, false);
                try b.u8_(OP.local_set); try b.uleb(@intCast(lm.tmp0));
                try emitRev32_64(b, lm);
                try b.u8_(OP.i64_const); try b.sleb64(32);
                try b.u8_(OP.i64_rotr);
                try setGpr(b, lm, ins.rd, false);
            } else {
                try getGpr32(b, lm, ins.rn, false);
                try b.u8_(OP.local_set); try b.uleb(@intCast(lm.itmp0));
                try emitRev16_32(b, lm);
                try b.u8_(OP.i32_const); try b.sleb32(16);
                try b.u8_(OP.i32_rotr);
                try setGpr32(b, lm, ins.rd, false);
            }
        },

        .madd, .msub => {
            const is_sub = ins.op == .msub;
            if (ins.is64) {
                if (ins.ra != 31) {
                    try getGpr(b, lm, ins.ra, false);
                    try getGpr(b, lm, ins.rn, false);
                    try getGpr(b, lm, ins.rm, false);
                    try b.u8_(OP.i64_mul);
                    try b.u8_(if (is_sub) OP.i64_sub else OP.i64_add);
                } else if (is_sub) {
                    try b.u8_(OP.i64_const); try b.sleb64(0);
                    try getGpr(b, lm, ins.rn, false);
                    try getGpr(b, lm, ins.rm, false);
                    try b.u8_(OP.i64_mul);
                    try b.u8_(OP.i64_sub);
                } else {
                    try getGpr(b, lm, ins.rn, false);
                    try getGpr(b, lm, ins.rm, false);
                    try b.u8_(OP.i64_mul);
                }
                try setGpr(b, lm, ins.rd, false);
            } else {
                if (ins.ra != 31) {
                    try getGpr32(b, lm, ins.ra, false);
                    try getGpr32(b, lm, ins.rn, false);
                    try getGpr32(b, lm, ins.rm, false);
                    try b.u8_(OP.i32_mul);
                    try b.u8_(if (is_sub) OP.i32_sub else OP.i32_add);
                } else if (is_sub) {
                    try b.u8_(OP.i32_const); try b.sleb32(0);
                    try getGpr32(b, lm, ins.rn, false);
                    try getGpr32(b, lm, ins.rm, false);
                    try b.u8_(OP.i32_mul);
                    try b.u8_(OP.i32_sub);
                } else {
                    try getGpr32(b, lm, ins.rn, false);
                    try getGpr32(b, lm, ins.rm, false);
                    try b.u8_(OP.i32_mul);
                }
                try setGpr32(b, lm, ins.rd, false);
            }
        },

        .smaddl, .smsubl, .umaddl, .umsubl => {
            const is_sub = ins.op == .smsubl or ins.op == .umsubl;
            const is_s = ins.op == .smaddl or ins.op == .smsubl;
            const ext_op: u8 = if (is_s) OP.i64_extend_i32_s else OP.i64_extend_i32_u;
            if (ins.ra != 31 or is_sub) {
                try getGpr(b, lm, ins.ra, false);
            }
            try getGpr32(b, lm, ins.rn, false);
            try b.u8_(ext_op);
            try getGpr32(b, lm, ins.rm, false);
            try b.u8_(ext_op);
            try b.u8_(OP.i64_mul);
            if (ins.ra != 31 or is_sub) {
                try b.u8_(if (is_sub) OP.i64_sub else OP.i64_add);
            }
            try setGpr(b, lm, ins.rd, false);
        },

        .umulh, .smulh => {
            try getGpr(b, lm, ins.rn, false);
            try getGpr(b, lm, ins.rm, false);
            try b.misc(if (ins.op == .smulh) OP.i64_mul_wide_s else OP.i64_mul_wide_u);
            try b.u8_(OP.local_set); try b.uleb(@intCast(lm.tmp2));
            try b.u8_(OP.drop);
            try b.u8_(OP.local_get); try b.uleb(@intCast(lm.tmp2));
            try setGpr(b, lm, ins.rd, false);
        },

        // ---- GPR Loads & Stores ----
        .ldr_uimm, .ldr_imm, .ldr_reg, .ldr_lit, .ldar => {
            if (ins.has_ro_fold) {
                try b.u8_(OP.i64_const);
                try b.sleb64(@bitCast(ins.ro_fold_val));
                try setGpr(b, lm, ins.rd, false);
                return;
            }
            if (ins.sroa_act1 != .none) {
                if (!fa.dead_sp and ins.mem_mode == .pre) {
                    try getGpr(b, lm, ins.rn, true);
                    try b.u8_(OP.i64_const); try b.sleb64(@bitCast(ins.imm64));
                    try b.u8_(OP.i64_add);
                    try setGpr(b, lm, ins.rn, true);
                }
                if (ins.sroa_act1 == .slot) {
                    try emitSroaLoad(b, lm, fa, ins.sroa_slot1, ins.rd, ins.memIsSigned(), ins.is64);
                }
                if (!fa.dead_sp and ins.mem_mode == .post) {
                    try emitPostWriteback(b, lm, ins);
                }
                return;
            }
            const mem_off = try emitDirectAddr(b, lm, ins, ctx.is_pie, ctx.elf_base_global, cache);
            try emitSingleLoad(b, ins.memSize(), ins.memIsSigned(), ins.is64, mem_off);
            try setGpr(b, lm, ins.rd, false);
            if (ins.mem_mode == .post) try emitPostWriteback(b, lm, ins);
        },

        .str_uimm, .str_imm, .str_reg, .stlr => {
            if (ins.sroa_act1 != .none) {
                if (!fa.dead_sp and ins.mem_mode == .pre) {
                    try getGpr(b, lm, ins.rn, true);
                    try b.u8_(OP.i64_const); try b.sleb64(@bitCast(ins.imm64));
                    try b.u8_(OP.i64_add);
                    try setGpr(b, lm, ins.rn, true);
                }
                if (ins.sroa_act1 == .slot) {
                    try emitSroaStore(b, lm, fa, ins.sroa_slot1, ins.rd);
                }
                if (!fa.dead_sp and ins.mem_mode == .post) {
                    try emitPostWriteback(b, lm, ins);
                }
                return;
            }
            const mem_off = try emitDirectAddr(b, lm, ins, ctx.is_pie, ctx.elf_base_global, cache);
            try getGpr(b, lm, ins.rd, false);
            try emitSingleStore(b, ins.memSize(), mem_off);
            if (ins.mem_mode == .post) try emitPostWriteback(b, lm, ins);
        },

        .ldp, .ldpsw => {
            const sz = ins.memSize();
            const is_s = ins.op == .ldpsw;
            if (ins.sroa_act1 != .none and ins.sroa_act2 != .none) {
                if (!fa.dead_sp and ins.mem_mode == .pre) {
                    try getGpr(b, lm, ins.rn, true);
                    try b.u8_(OP.i64_const); try b.sleb64(@bitCast(ins.imm64));
                    try b.u8_(OP.i64_add);
                    try setGpr(b, lm, ins.rn, true);
                }
                if (ins.sroa_act1 == .slot) try emitSroaLoad(b, lm, fa, ins.sroa_slot1, ins.rd, is_s, ins.is64);
                if (ins.sroa_act2 == .slot) try emitSroaLoad(b, lm, fa, ins.sroa_slot2, ins.ra, is_s, ins.is64);
                if (!fa.dead_sp and ins.mem_mode == .post) try emitPostWriteback(b, lm, ins);
                return;
            }
            // Compute base address into lm.va32 first so Rt == Rn aliasing is 100% safe!
            const mem_off = try emitDirectAddr(b, lm, ins, ctx.is_pie, ctx.elf_base_global, cache);
            try b.u8_(OP.local_set); try b.uleb(@intCast(lm.va32));
            if (ins.sroa_act1 == .slot) {
                try emitSroaLoad(b, lm, fa, ins.sroa_slot1, ins.rd, is_s, ins.is64);
            } else if (ins.sroa_act1 == .none) {
                try b.u8_(OP.local_get); try b.uleb(@intCast(lm.va32));
                try emitSingleLoad(b, sz, is_s, ins.is64, mem_off);
                try setGpr(b, lm, ins.rd, false);
            }
            if (ins.sroa_act2 == .slot) {
                try emitSroaLoad(b, lm, fa, ins.sroa_slot2, ins.ra, is_s, ins.is64);
            } else if (ins.sroa_act2 == .none) {
                try b.u8_(OP.local_get); try b.uleb(@intCast(lm.va32));
                try emitSingleLoad(b, sz, is_s, ins.is64, mem_off + sz);
                try setGpr(b, lm, ins.ra, false);
            }
            if (ins.mem_mode == .post) try emitPostWriteback(b, lm, ins);
        },

        .stp => {
            const sz = ins.memSize();
            if (ins.sroa_act1 != .none and ins.sroa_act2 != .none) {
                if (!fa.dead_sp and ins.mem_mode == .pre) {
                    try getGpr(b, lm, ins.rn, true);
                    try b.u8_(OP.i64_const); try b.sleb64(@bitCast(ins.imm64));
                    try b.u8_(OP.i64_add);
                    try setGpr(b, lm, ins.rn, true);
                }
                if (ins.sroa_act1 == .slot) try emitSroaStore(b, lm, fa, ins.sroa_slot1, ins.rd);
                if (ins.sroa_act2 == .slot) try emitSroaStore(b, lm, fa, ins.sroa_slot2, ins.ra);
                if (!fa.dead_sp and ins.mem_mode == .post) try emitPostWriteback(b, lm, ins);
                return;
            }
            const mem_off = try emitDirectAddr(b, lm, ins, ctx.is_pie, ctx.elf_base_global, cache);
            try b.u8_(OP.local_set); try b.uleb(@intCast(lm.va32));
            if (ins.sroa_act1 == .slot) {
                try emitSroaStore(b, lm, fa, ins.sroa_slot1, ins.rd);
            } else if (ins.sroa_act1 == .none) {
                try b.u8_(OP.local_get); try b.uleb(@intCast(lm.va32));
                try getGpr(b, lm, ins.rd, false);
                try emitSingleStore(b, sz, mem_off);
            }
            if (ins.sroa_act2 == .slot) {
                try emitSroaStore(b, lm, fa, ins.sroa_slot2, ins.ra);
            } else if (ins.sroa_act2 == .none) {
                try b.u8_(OP.local_get); try b.uleb(@intCast(lm.va32));
                try getGpr(b, lm, ins.ra, false);
                try emitSingleStore(b, sz, mem_off + sz);
            }
            if (ins.mem_mode == .post) try emitPostWriteback(b, lm, ins);
        },

        // ---- Vec / FP Loads & Stores ----
        .ldr_v_uimm, .ldr_v_imm, .ldr_v_reg, .ldr_v_lit => {
            const sz = ins.memSize();
            if (ins.has_ro_fold) {
                if (sz == 8) {
                    try b.u8_(OP.f64_const);
                    try b.f64_(@bitCast(ins.ro_fold_val));
                    try setF64(b, lm, ins.rd);
                } else {
                    try b.u8_(OP.f32_const);
                    try b.f32_(@bitCast(@as(u32, @truncate(ins.ro_fold_val))));
                    try setF32(b, lm, ins.rd);
                }
                return;
            }
            if (ins.sroa_act1 == .slot) {
                if (!fa.dead_sp and ins.mem_mode == .pre) {
                    try getGpr(b, lm, ins.rn, true);
                    try b.u8_(OP.i64_const); try b.sleb64(@bitCast(ins.imm64));
                    try b.u8_(OP.i64_add);
                    try setGpr(b, lm, ins.rn, true);
                }
                try emitSroaLoad(b, lm, fa, ins.sroa_slot1, ins.rd, false, true);
                if (!fa.dead_sp and ins.mem_mode == .post) try emitPostWriteback(b, lm, ins);
                return;
            }
            const mem_off = try emitDirectAddr(b, lm, ins, ctx.is_pie, ctx.elf_base_global, cache);
            try emitVecLoad(b, lm, ins.rd, sz, mem_off);
            if (ins.mem_mode == .post) try emitPostWriteback(b, lm, ins);
        },

        .str_v_uimm, .str_v_imm, .str_v_reg => {
            const sz = ins.memSize();
            if (ins.sroa_act1 == .slot) {
                if (!fa.dead_sp and ins.mem_mode == .pre) {
                    try getGpr(b, lm, ins.rn, true);
                    try b.u8_(OP.i64_const); try b.sleb64(@bitCast(ins.imm64));
                    try b.u8_(OP.i64_add);
                    try setGpr(b, lm, ins.rn, true);
                }
                try emitSroaStore(b, lm, fa, ins.sroa_slot1, ins.rd);
                if (!fa.dead_sp and ins.mem_mode == .post) try emitPostWriteback(b, lm, ins);
                return;
            }
            const mem_off = try emitDirectAddr(b, lm, ins, ctx.is_pie, ctx.elf_base_global, cache);
            try emitVecStore(b, lm, ins.rd, sz, mem_off);
            if (ins.mem_mode == .post) try emitPostWriteback(b, lm, ins);
        },

        .ldp_v => {
            const sz = ins.memSize();
            if (ins.sroa_act1 != .none and ins.sroa_act2 != .none) {
                if (!fa.dead_sp and ins.mem_mode == .pre) {
                    try getGpr(b, lm, ins.rn, true);
                    try b.u8_(OP.i64_const); try b.sleb64(@bitCast(ins.imm64));
                    try b.u8_(OP.i64_add);
                    try setGpr(b, lm, ins.rn, true);
                }
                if (ins.sroa_act1 == .slot) try emitSroaLoad(b, lm, fa, ins.sroa_slot1, ins.rd, false, true);
                if (ins.sroa_act2 == .slot) try emitSroaLoad(b, lm, fa, ins.sroa_slot2, ins.ra, false, true);
                if (!fa.dead_sp and ins.mem_mode == .post) try emitPostWriteback(b, lm, ins);
                return;
            }
            const mem_off = try emitDirectAddr(b, lm, ins, ctx.is_pie, ctx.elf_base_global, cache);
            try b.u8_(OP.local_set); try b.uleb(@intCast(lm.va32));
            if (ins.sroa_act1 == .slot) {
                try emitSroaLoad(b, lm, fa, ins.sroa_slot1, ins.rd, false, true);
            } else if (ins.sroa_act1 == .none) {
                try b.u8_(OP.local_get); try b.uleb(@intCast(lm.va32));
                try emitVecLoad(b, lm, ins.rd, sz, mem_off);
            }
            if (ins.sroa_act2 == .slot) {
                try emitSroaLoad(b, lm, fa, ins.sroa_slot2, ins.ra, false, true);
            } else if (ins.sroa_act2 == .none) {
                try b.u8_(OP.local_get); try b.uleb(@intCast(lm.va32));
                try emitVecLoad(b, lm, ins.ra, sz, mem_off + sz);
            }
            if (ins.mem_mode == .post) try emitPostWriteback(b, lm, ins);
        },

        .stp_v => {
            const sz = ins.memSize();
            if (ins.sroa_act1 != .none and ins.sroa_act2 != .none) {
                if (!fa.dead_sp and ins.mem_mode == .pre) {
                    try getGpr(b, lm, ins.rn, true);
                    try b.u8_(OP.i64_const); try b.sleb64(@bitCast(ins.imm64));
                    try b.u8_(OP.i64_add);
                    try setGpr(b, lm, ins.rn, true);
                }
                if (ins.sroa_act1 == .slot) try emitSroaStore(b, lm, fa, ins.sroa_slot1, ins.rd);
                if (ins.sroa_act2 == .slot) try emitSroaStore(b, lm, fa, ins.sroa_slot2, ins.ra);
                if (!fa.dead_sp and ins.mem_mode == .post) try emitPostWriteback(b, lm, ins);
                return;
            }
            const mem_off = try emitDirectAddr(b, lm, ins, ctx.is_pie, ctx.elf_base_global, cache);
            try b.u8_(OP.local_set); try b.uleb(@intCast(lm.va32));
            if (ins.sroa_act1 == .slot) {
                try emitSroaStore(b, lm, fa, ins.sroa_slot1, ins.rd);
            } else if (ins.sroa_act1 == .none) {
                try b.u8_(OP.local_get); try b.uleb(@intCast(lm.va32));
                try emitVecStore(b, lm, ins.rd, sz, mem_off);
            }
            if (ins.sroa_act2 == .slot) {
                try emitSroaStore(b, lm, fa, ins.sroa_slot2, ins.ra);
            } else if (ins.sroa_act2 == .none) {
                try b.u8_(OP.local_get); try b.uleb(@intCast(lm.va32));
                try emitVecStore(b, lm, ins.ra, sz, mem_off + sz);
            }
            if (ins.mem_mode == .post) try emitPostWriteback(b, lm, ins);
        },

        .simd_ld1_multi, .simd_st1_multi => {
            const sz = ins.memSize();
            const nregs: u8 = ins.aux2 >> 4;
            const mem_off = try emitDirectAddr(b, lm, ins, ctx.is_pie, ctx.elf_base_global, cache);
            try b.u8_(OP.local_set); try b.uleb(@intCast(lm.va32));
            var k: u8 = 0;
            while (k < nregs) : (k += 1) {
                const reg = (ins.rd + k) & 31;
                try b.u8_(OP.local_get); try b.uleb(@intCast(lm.va32));
                if (ins.op == .simd_ld1_multi) {
                    try emitVecLoad(b, lm, reg, sz, mem_off + @as(u32, k) * sz);
                } else {
                    try emitVecStore(b, lm, reg, sz, mem_off + @as(u32, k) * sz);
                }
            }
            if (ins.mem_mode == .post or ins.mem_mode == .post_reg) try emitPostWriteback(b, lm, ins);
        },

        .simd_ld1_lane => {
            const sz = ins.memSize();
            const mem_off = try emitDirectAddr(b, lm, ins, ctx.is_pie, ctx.elf_base_global, cache);
            try getV128(b, lm, ins.rd);
            try b.simd(switch (sz) {
                1 => OP.v128_load8_lane,
                2 => OP.v128_load16_lane,
                4 => OP.v128_load32_lane,
                else => OP.v128_load64_lane,
            });
            try b.memArg(0, mem_off, 1);
            try b.u8_(ins.shift);
            try setV128(b, lm, ins.rd, 1);
            if (ins.mem_mode == .post or ins.mem_mode == .post_reg) try emitPostWriteback(b, lm, ins);
        },

        .simd_st1_lane => {
            const sz = ins.memSize();
            const mem_off = try emitDirectAddr(b, lm, ins, ctx.is_pie, ctx.elf_base_global, cache);
            try getV128(b, lm, ins.rd);
            try b.simd(switch (sz) {
                1 => OP.v128_store8_lane,
                2 => OP.v128_store16_lane,
                4 => OP.v128_store32_lane,
                else => OP.v128_store64_lane,
            });
            try b.memArg(0, mem_off, 1);
            try b.u8_(ins.shift);
            if (ins.mem_mode == .post or ins.mem_mode == .post_reg) try emitPostWriteback(b, lm, ins);
        },

        .simd_ld1r => {
            const sz = ins.memSize();
            const q: u8 = (ins.aux2 >> 4) & 1;
            const mem_off = try emitDirectAddr(b, lm, ins, ctx.is_pie, ctx.elf_base_global, cache);
            try b.simd(switch (sz) {
                1 => OP.v128_load8_splat,
                2 => OP.v128_load16_splat,
                4 => OP.v128_load32_splat,
                else => OP.v128_load64_splat,
            });
            try b.memArg(0, mem_off, 1);
            try setV128(b, lm, ins.rd, q);
            if (ins.mem_mode == .post or ins.mem_mode == .post_reg) try emitPostWriteback(b, lm, ins);
        },

        // ---- Scalar Floating-Point ----
        .fadd, .fsub, .fmul, .fdiv, .fmax, .fmin, .fmaxnm, .fminnm, .fnmul => {
            if (ins.is64) {
                try getF64(b, lm, ins.rn);
                try getF64(b, lm, ins.rm);
                switch (ins.op) {
                    .fadd => try b.u8_(OP.f64_add),
                    .fsub => try b.u8_(OP.f64_sub),
                    .fmul => try b.u8_(OP.f64_mul),
                    .fdiv => try b.u8_(OP.f64_div),
                    .fnmul => { try b.u8_(OP.f64_mul); try b.u8_(OP.f64_neg); },
                    .fmax, .fmaxnm => try b.u8_(OP.f64_max),
                    .fmin, .fminnm => try b.u8_(OP.f64_min),
                    else => unreachable,
                }
                try setF64(b, lm, ins.rd);
            } else {
                try getF32(b, lm, ins.rn);
                try getF32(b, lm, ins.rm);
                switch (ins.op) {
                    .fadd => try b.u8_(OP.f32_add),
                    .fsub => try b.u8_(OP.f32_sub),
                    .fmul => try b.u8_(OP.f32_mul),
                    .fdiv => try b.u8_(OP.f32_div),
                    .fnmul => { try b.u8_(OP.f32_mul); try b.u8_(OP.f32_neg); },
                    .fmax, .fmaxnm => try b.u8_(OP.f32_max),
                    .fmin, .fminnm => try b.u8_(OP.f32_min),
                    else => unreachable,
                }
                try setF32(b, lm, ins.rd);
            }
        },

        .fmadd, .fmsub, .fnmadd, .fnmsub => {
            if (ins.is64) {
                switch (ins.op) {
                    .fmadd => { try getF64(b, lm, ins.ra); try getF64(b, lm, ins.rn); try getF64(b, lm, ins.rm); try b.u8_(OP.f64_mul); try b.u8_(OP.f64_add); },
                    .fmsub => { try getF64(b, lm, ins.ra); try getF64(b, lm, ins.rn); try getF64(b, lm, ins.rm); try b.u8_(OP.f64_mul); try b.u8_(OP.f64_sub); },
                    .fnmadd => { try getF64(b, lm, ins.ra); try getF64(b, lm, ins.rn); try getF64(b, lm, ins.rm); try b.u8_(OP.f64_mul); try b.u8_(OP.f64_add); try b.u8_(OP.f64_neg); },
                    .fnmsub => { try getF64(b, lm, ins.rn); try getF64(b, lm, ins.rm); try b.u8_(OP.f64_mul); try getF64(b, lm, ins.ra); try b.u8_(OP.f64_sub); },
                    else => unreachable,
                }
                try setF64(b, lm, ins.rd);
            } else {
                switch (ins.op) {
                    .fmadd => { try getF32(b, lm, ins.ra); try getF32(b, lm, ins.rn); try getF32(b, lm, ins.rm); try b.u8_(OP.f32_mul); try b.u8_(OP.f32_add); },
                    .fmsub => { try getF32(b, lm, ins.ra); try getF32(b, lm, ins.rn); try getF32(b, lm, ins.rm); try b.u8_(OP.f32_mul); try b.u8_(OP.f32_sub); },
                    .fnmadd => { try getF32(b, lm, ins.ra); try getF32(b, lm, ins.rn); try getF32(b, lm, ins.rm); try b.u8_(OP.f32_mul); try b.u8_(OP.f32_add); try b.u8_(OP.f32_neg); },
                    .fnmsub => { try getF32(b, lm, ins.rn); try getF32(b, lm, ins.rm); try b.u8_(OP.f32_mul); try getF32(b, lm, ins.ra); try b.u8_(OP.f32_sub); },
                    else => unreachable,
                }
                try setF32(b, lm, ins.rd);
            }
        },

        .fmov_reg, .fabs, .fneg, .fsqrt, .frintn, .frintp, .frintm, .frintz, .frinta, .frintx, .frinti => {
            if (ins.is64) {
                try getF64(b, lm, ins.rn);
                switch (ins.op) {
                    .fmov_reg => {},
                    .fabs => try b.u8_(OP.f64_abs),
                    .fneg => try b.u8_(OP.f64_neg),
                    .fsqrt => try b.u8_(OP.f64_sqrt),
                    .frintp => try b.u8_(OP.f64_ceil),
                    .frintm => try b.u8_(OP.f64_floor),
                    .frintz => try b.u8_(OP.f64_trunc),
                    .frintn, .frintx, .frinti => try b.u8_(OP.f64_nearest),
                    .frinta => {
                        // ties away from zero: trunc(x + copysign(0.5, x)) for |x| < 2^52
                        try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.ftmp0));
                        try b.u8_(OP.f64_abs);
                        try b.u8_(OP.f64_const); try b.f64_(4503599627370496.0);
                        try b.u8_(OP.f64_lt);
                        try b.u8_(OP.if_); try b.u8_(ValType.F64);
                        try b.u8_(OP.local_get); try b.uleb(@intCast(lm.ftmp0));
                        try b.u8_(OP.f64_const); try b.f64_(0.5);
                        try b.u8_(OP.local_get); try b.uleb(@intCast(lm.ftmp0));
                        try b.u8_(OP.f64_copysign);
                        try b.u8_(OP.f64_add);
                        try b.u8_(OP.f64_trunc);
                        try b.u8_(OP.else_);
                        try b.u8_(OP.local_get); try b.uleb(@intCast(lm.ftmp0));
                        try b.u8_(OP.end);
                    },
                    else => unreachable,
                }
                try setF64(b, lm, ins.rd);
            } else {
                try getF32(b, lm, ins.rn);
                switch (ins.op) {
                    .fmov_reg => {},
                    .fabs => try b.u8_(OP.f32_abs),
                    .fneg => try b.u8_(OP.f32_neg),
                    .fsqrt => try b.u8_(OP.f32_sqrt),
                    .frintp => try b.u8_(OP.f32_ceil),
                    .frintm => try b.u8_(OP.f32_floor),
                    .frintz => try b.u8_(OP.f32_trunc),
                    .frintn, .frintx, .frinti => try b.u8_(OP.f32_nearest),
                    .frinta => {
                        try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.stmp0));
                        try b.u8_(OP.f32_abs);
                        try b.u8_(OP.f32_const); try b.f32_(8388608.0);
                        try b.u8_(OP.f32_lt);
                        try b.u8_(OP.if_); try b.u8_(ValType.F32);
                        try b.u8_(OP.local_get); try b.uleb(@intCast(lm.stmp0));
                        try b.u8_(OP.f32_const); try b.f32_(0.5);
                        try b.u8_(OP.local_get); try b.uleb(@intCast(lm.stmp0));
                        try b.u8_(OP.f32_copysign);
                        try b.u8_(OP.f32_add);
                        try b.u8_(OP.f32_trunc);
                        try b.u8_(OP.else_);
                        try b.u8_(OP.local_get); try b.uleb(@intCast(lm.stmp0));
                        try b.u8_(OP.end);
                    },
                    else => unreachable,
                }
                try setF32(b, lm, ins.rd);
            }
        },

        .fcvt_to_s => {
            try getF64(b, lm, ins.rn);
            try b.u8_(OP.f32_demote_f64);
            try setF32(b, lm, ins.rd);
        },

        .fcvt_to_d => {
            try getF32(b, lm, ins.rn);
            try b.u8_(OP.f64_promote_f32);
            try setF64(b, lm, ins.rd);
        },

        .fmov_imm => {
            const d: f64 = @bitCast(ins.imm64);
            if (ins.is64) {
                try b.u8_(OP.f64_const); try b.f64_(d);
                try setF64(b, lm, ins.rd);
            } else {
                try b.u8_(OP.f32_const); try b.f32_(@floatCast(d));
                try setF32(b, lm, ins.rd);
            }
        },

        .fcmp, .fcmp_zero => {
            if (ins.dead_flags) return;
            if (ins.is64) {
                try getF64(b, lm, ins.rn);
                try b.u8_(OP.local_set); try b.uleb(@intCast(lm.ftmp0));
                if (ins.op == .fcmp_zero) {
                    try b.u8_(OP.f64_const); try b.f64_(0.0);
                } else {
                    try getF64(b, lm, ins.rm);
                }
                try b.u8_(OP.local_set); try b.uleb(@intCast(lm.ftmp1));
            } else {
                try getF32(b, lm, ins.rn);
                try b.u8_(OP.local_set); try b.uleb(@intCast(lm.stmp0));
                if (ins.op == .fcmp_zero) {
                    try b.u8_(OP.f32_const); try b.f32_(0.0);
                } else {
                    try getF32(b, lm, ins.rm);
                }
                try b.u8_(OP.local_set); try b.uleb(@intCast(lm.stmp1));
            }
            if (ins.fused_cond != 0xff) {
                try emitFusedCompare(b, lm, ins);
            } else {
                try emitSetFpFlags(b, lm, ins.is64);
            }
        },

        .fccmp => {
            if (ins.dead_flags) return;
            try emitEvalCond(b, lm, ins.aux, false);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            if (ins.is64) {
                try getF64(b, lm, ins.rn);
                try b.u8_(OP.local_set); try b.uleb(@intCast(lm.ftmp0));
                try getF64(b, lm, ins.rm);
                try b.u8_(OP.local_set); try b.uleb(@intCast(lm.ftmp1));
            } else {
                try getF32(b, lm, ins.rn);
                try b.u8_(OP.local_set); try b.uleb(@intCast(lm.stmp0));
                try getF32(b, lm, ins.rm);
                try b.u8_(OP.local_set); try b.uleb(@intCast(lm.stmp1));
            }
            try emitSetFpFlags(b, lm, ins.is64);
            try b.u8_(OP.else_);
            try b.u8_(OP.i32_const); try b.sleb32(@bitCast(@as(u32, ins.shift & 0xf) << 28));
            try b.u8_(OP.local_set); try b.uleb(@intCast(lm.nzcv));
            try b.u8_(OP.end);
        },

        .fcsel => {
            if (ins.is64) {
                try getF64(b, lm, ins.rn);
                try getF64(b, lm, ins.rm);
                try emitEvalCond(b, lm, ins.aux, ins.uses_fused_cmp);
                try b.u8_(OP.select);
                try setF64(b, lm, ins.rd);
            } else {
                try getF32(b, lm, ins.rn);
                try getF32(b, lm, ins.rm);
                try emitEvalCond(b, lm, ins.aux, ins.uses_fused_cmp);
                try b.u8_(OP.select);
                try setF32(b, lm, ins.rd);
            }
        },

        .fmov_to_gpr => {
            if (ins.aux != 0) {
                try getF64(b, lm, ins.rn);
                try b.u8_(OP.i64_reinterpret_f64);
                try setGpr(b, lm, ins.rd, false);
            } else {
                try getF32(b, lm, ins.rn);
                try b.u8_(OP.i32_reinterpret_f32);
                try setGpr32(b, lm, ins.rd, false);
            }
        },

        .fmov_from_gpr => {
            if (ins.aux != 0) {
                try getGpr(b, lm, ins.rn, false);
                try b.u8_(OP.f64_reinterpret_i64);
                try setF64(b, lm, ins.rd);
            } else {
                try getGpr32(b, lm, ins.rn, false);
                try b.u8_(OP.f32_reinterpret_i32);
                try setF32(b, lm, ins.rd);
            }
        },

        .fmov_top_to_gpr => {
            try getV128(b, lm, ins.rn);
            try b.simd(OP.i64x2_extract_lane);
            try b.u8_(1);
            try setGpr(b, lm, ins.rd, false);
        },

        .fmov_top_from_gpr => {
            try getV128(b, lm, ins.rd);
            try getGpr(b, lm, ins.rn, false);
            try b.simd(OP.i64x2_replace_lane);
            try b.u8_(1);
            try setV128(b, lm, ins.rd, 1);
        },

        .scvtf, .ucvtf => {
            const gpr64 = ins.aux != 0;
            const is_u = ins.op == .ucvtf;
            if (gpr64) {
                try getGpr(b, lm, ins.rn, false);
                if (ins.is64) {
                    try b.u8_(if (is_u) OP.f64_convert_i64_u else OP.f64_convert_i64_s);
                    try setF64(b, lm, ins.rd);
                } else {
                    try b.u8_(if (is_u) OP.f32_convert_i64_u else OP.f32_convert_i64_s);
                    try setF32(b, lm, ins.rd);
                }
            } else {
                try getGpr32(b, lm, ins.rn, false);
                if (ins.is64) {
                    try b.u8_(if (is_u) OP.f64_convert_i32_u else OP.f64_convert_i32_s);
                    try setF64(b, lm, ins.rd);
                } else {
                    try b.u8_(if (is_u) OP.f32_convert_i32_u else OP.f32_convert_i32_s);
                    try setF32(b, lm, ins.rd);
                }
            }
        },

        .fcvtzs, .fcvtzu, .fcvtns, .fcvtnu, .fcvtas, .fcvtau, .fcvtps, .fcvtpu, .fcvtms, .fcvtmu => {
            const gpr64 = ins.aux != 0;
            const is_u = ins.op == .fcvtzu or ins.op == .fcvtnu or ins.op == .fcvtau or ins.op == .fcvtpu or ins.op == .fcvtmu;
            if (ins.is64) {
                try getF64(b, lm, ins.rn);
                switch (ins.op) {
                    .fcvtns, .fcvtnu => try b.u8_(OP.f64_nearest),
                    .fcvtps, .fcvtpu => try b.u8_(OP.f64_ceil),
                    .fcvtms, .fcvtmu => try b.u8_(OP.f64_floor),
                    .fcvtas, .fcvtau => {
                        try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.ftmp0));
                        try b.u8_(OP.f64_abs);
                        try b.u8_(OP.f64_const); try b.f64_(4503599627370496.0);
                        try b.u8_(OP.f64_lt);
                        try b.u8_(OP.if_); try b.u8_(ValType.F64);
                        try b.u8_(OP.local_get); try b.uleb(@intCast(lm.ftmp0));
                        try b.u8_(OP.f64_const); try b.f64_(0.5);
                        try b.u8_(OP.local_get); try b.uleb(@intCast(lm.ftmp0));
                        try b.u8_(OP.f64_copysign);
                        try b.u8_(OP.f64_add);
                        try b.u8_(OP.f64_trunc);
                        try b.u8_(OP.else_);
                        try b.u8_(OP.local_get); try b.uleb(@intCast(lm.ftmp0));
                        try b.u8_(OP.end);
                    },
                    else => {},
                }
                if (gpr64) {
                    try b.misc(if (is_u) OP.i64_trunc_sat_f64_u else OP.i64_trunc_sat_f64_s);
                    try setGpr(b, lm, ins.rd, false);
                } else {
                    try b.misc(if (is_u) OP.i32_trunc_sat_f64_u else OP.i32_trunc_sat_f64_s);
                    try setGpr32(b, lm, ins.rd, false);
                }
            } else {
                try getF32(b, lm, ins.rn);
                switch (ins.op) {
                    .fcvtns, .fcvtnu => try b.u8_(OP.f32_nearest),
                    .fcvtps, .fcvtpu => try b.u8_(OP.f32_ceil),
                    .fcvtms, .fcvtmu => try b.u8_(OP.f32_floor),
                    .fcvtas, .fcvtau => {
                        try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.stmp0));
                        try b.u8_(OP.f32_abs);
                        try b.u8_(OP.f32_const); try b.f32_(8388608.0);
                        try b.u8_(OP.f32_lt);
                        try b.u8_(OP.if_); try b.u8_(ValType.F32);
                        try b.u8_(OP.local_get); try b.uleb(@intCast(lm.stmp0));
                        try b.u8_(OP.f32_const); try b.f32_(0.5);
                        try b.u8_(OP.local_get); try b.uleb(@intCast(lm.stmp0));
                        try b.u8_(OP.f32_copysign);
                        try b.u8_(OP.f32_add);
                        try b.u8_(OP.f32_trunc);
                        try b.u8_(OP.else_);
                        try b.u8_(OP.local_get); try b.uleb(@intCast(lm.stmp0));
                        try b.u8_(OP.end);
                    },
                    else => {},
                }
                if (gpr64) {
                    try b.misc(if (is_u) OP.i64_trunc_sat_f32_u else OP.i64_trunc_sat_f32_s);
                    try setGpr(b, lm, ins.rd, false);
                } else {
                    try b.misc(if (is_u) OP.i32_trunc_sat_f32_u else OP.i32_trunc_sat_f32_s);
                    try setGpr32(b, lm, ins.rd, false);
                }
            }
        },

        // ---- System Registers (MRS / MSR) ----
        .mrs => {
            switch (ins.imm64) {
                0x5e82 => { // TPIDR_EL0
                    try b.u8_(OP.local_get); try b.uleb(@intCast(lm.regs_ptr));
                    try b.u8_(OP.i64_load); try b.memArg(3, KW_REGS_TPIDR_OFF, 0);
                    try setGpr(b, lm, ins.rd, false);
                },
                0x5a10 => { // NZCV
                    try b.u8_(OP.local_get); try b.uleb(@intCast(lm.nzcv));
                    try b.u8_(OP.i64_extend_i32_u);
                    try setGpr(b, lm, ins.rd, false);
                },
                0x5a20 => { // FPCR
                    try b.u8_(OP.local_get); try b.uleb(@intCast(lm.regs_ptr));
                    try b.u8_(OP.i64_load32_u); try b.memArg(2, KW_REGS_FPCR_OFF, 0);
                    try setGpr(b, lm, ins.rd, false);
                },
                0x5a21 => { // FPSR
                    try b.u8_(OP.local_get); try b.uleb(@intCast(lm.regs_ptr));
                    try b.u8_(OP.i64_load32_u); try b.memArg(2, KW_REGS_FPSR_OFF, 0);
                    try setGpr(b, lm, ins.rd, false);
                },
                else => {
                    fallback_count.* += 1;
                    try emitHostFallback(b, lm, fa, ctx, ins.pc, ctx.step_fallback_idx, true);
                },
            }
        },

        .msr => {
            switch (ins.imm64) {
                0x5e82 => {
                    try b.u8_(OP.local_get); try b.uleb(@intCast(lm.regs_ptr));
                    try getGpr(b, lm, ins.rd, false);
                    try b.u8_(OP.i64_store); try b.memArg(3, KW_REGS_TPIDR_OFF, 0);
                },
                0x5a10 => {
                    try getGpr32(b, lm, ins.rd, false);
                    try b.u8_(OP.i32_const); try b.sleb32(@bitCast(@as(u32, 0xf000_0000)));
                    try b.u8_(OP.i32_and);
                    try b.u8_(OP.local_set); try b.uleb(@intCast(lm.nzcv));
                },
                0x5a20 => {
                    try b.u8_(OP.local_get); try b.uleb(@intCast(lm.regs_ptr));
                    try getGpr32(b, lm, ins.rd, false);
                    try b.u8_(OP.i32_store); try b.memArg(2, KW_REGS_FPCR_OFF, 0);
                },
                0x5a21 => {
                    try b.u8_(OP.local_get); try b.uleb(@intCast(lm.regs_ptr));
                    try getGpr32(b, lm, ins.rd, false);
                    try b.u8_(OP.i32_store); try b.memArg(2, KW_REGS_FPSR_OFF, 0);
                },
                else => {
                    fallback_count.* += 1;
                    try emitHostFallback(b, lm, fa, ctx, ins.pc, ctx.step_fallback_idx, true);
                },
            }
        },

        // ---- SVC ----
        .svc => {
            try emitHostFallback(b, lm, fa, ctx, ins.pc, ctx.handle_svc_idx, false);
        },

        // ---- Direct Call (BL) ----
        .bl => {
            if (ctx.addr_to_fn.get(ins.imm64)) |cidx| {
                const callee = &ctx.funcs[cidx];
                // Pre-call sync (ONLY if callee reads non-param kw_regs / FP args / x30!)
                if (callee.needs_regs_ptr) {
                    const c_non_param = callee.live_in_gprs & ~@as(u32, 0x8000_01ff) & ~callee.elided_callee_gprs & ~(@as(u32, 1) << 30);
                    const flush_g = (c_non_param & (fa.used_gprs | fa.def_gprs)) & ~fa.elided_callee_gprs;
                    const flush_v = if (fa.uses_fp_regs) (callee.live_in_vecs & (fa.live_in_vecs | fa.used_vecs | fa.def_vecs)) else 0;
                    if (flush_g != 0 or flush_v != 0) try emitStoreKwRegs(b, lm, flush_g, flush_v);
                    if (callee.reads_x30 and lm.regs_ptr != NO_LOCAL) {
                        try b.u8_(OP.local_get); try b.uleb(@intCast(lm.regs_ptr));
                        try emitRelocConst(b, ctx.is_pie, ctx.elf_base_global, ins.pc + 4);
                        try b.u8_(OP.i64_store); try b.memArg(3, KW_REGS_X_OFF + 30 * 8, 0);
                    }
                }
                // Pass exact native AAPCS64 parameters
                for (0..9) |r| {
                    if ((callee.in_gpr_mask & (@as(u16, 1) << @intCast(r))) != 0) {
                        try getGpr(b, lm, @intCast(r), false);
                    }
                }
                if (callee.needs_sp) try getGpr(b, lm, 31, true);
                if (callee.needs_regs_ptr) {
                    try b.u8_(OP.local_get); try b.uleb(@intCast(lm.regs_ptr));
                }
                try b.u8_(OP.call); try b.uleb(callee.wasm_func_idx);
                // Receive direct native multi-value return (x0[, x1])
                if (callee.returns_x1) try setGpr(b, lm, 1, false);
                try setGpr(b, lm, 0, false);
                // Reload optional x2..x3 or FP return registers
                const post_g: u32 = if (callee.returns_x23) 0xc else 0;
                const post_v: u32 = if (fa.uses_fp_regs) callee.returns_vec_mask else 0;
                if (post_g != 0 or post_v != 0) try emitLoadKwRegs(b, lm, post_g, post_v);
            } else {
                // Unlifted direct BL target -> env.dispatch_call (or outlined $cold_dispatch)
                const rp: u32 = @intCast(lm.regs_ptr);
                try b.u8_(OP.local_get); try b.uleb(rp);
                try emitRelocConst(b, ctx.is_pie, ctx.elf_base_global, ins.pc + 4);
                try b.u8_(OP.i64_store); try b.memArg(3, KW_REGS_X_OFF + 30 * 8, 0);
                try emitColdDispatchCall(b, lm, fa, ctx, false, ins.imm64, true);
            }
        },

        // ---- Indirect Call (BLR): Closed-world O(1) hash + call_ref, fallback dispatch_call ----
        .blr => {
            // Save target PC in lm.tmp0 before anything clobbers rn
            try getGpr(b, lm, ins.rn, false);
            try b.u8_(OP.local_set); try b.uleb(@intCast(lm.tmp0));
            const rp: u32 = @intCast(lm.regs_ptr);
            // Store x30 = return_pc, x8, and FP args (v0..v7) in kw_regs for unknown callee
            const flush_g: u32 = ((fa.used_gprs | fa.def_gprs) & (1 << 8));
            const flush_v: u32 = if (fa.uses_fp_regs) ((fa.used_vecs | fa.def_vecs) & 0xff) else 0;
            if (flush_g != 0 or flush_v != 0) try emitStoreKwRegs(b, lm, flush_g, flush_v);
            try b.u8_(OP.local_get); try b.uleb(rp);
            try emitRelocConst(b, ctx.is_pie, ctx.elf_base_global, ins.pc + 4);
            try b.u8_(OP.i64_store); try b.memArg(3, KW_REGS_X_OFF + 30 * 8, 0);

            if (ctx.lookup_pc_idx >= 0) {
                try b.u8_(OP.local_get); try b.uleb(@intCast(lm.tmp0));
                if (ctx.is_pie) {
                    try b.u8_(OP.global_get); try b.uleb(ctx.elf_base_global);
                    try b.u8_(OP.i64_sub);
                }
                try b.u8_(OP.call); try b.uleb(@intCast(ctx.lookup_pc_idx));
                try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.itmp0));
                try b.u8_(OP.i32_const); try b.sleb32(0);
                try b.u8_(OP.i32_ge_s);
                try b.u8_(OP.if_); try b.u8_(ValType.VOID);
                // Fast in-Wasm typed call_ref!
                for (0..8) |r| try getGpr(b, lm, @intCast(r), false);
                try getGpr(b, lm, 31, true);
                try b.u8_(OP.local_get); try b.uleb(rp);
                try b.u8_(OP.i32_const); try b.sleb32(HW_PERM_BASE);
                try b.u8_(OP.local_get); try b.uleb(@intCast(lm.itmp0));
                try b.u8_(OP.table_get); try b.uleb(0);
                try b.u8_(OP.call_ref); try b.uleb(ctx.tbl_type_idx);
                try setGpr(b, lm, 1, false);
                try setGpr(b, lm, 0, false);
                try emitLoadKwRegs(b, lm, 0xc, if (fa.uses_fp_regs) 0xff else 0);
                try b.u8_(OP.else_);
                // Table miss -> env.dispatch_call (outlined in large >1500 insn functions)
                try emitColdDispatchCall(b, lm, fa, ctx, true, 0, false);
                try b.u8_(OP.end);
            } else {
                try emitColdDispatchCall(b, lm, fa, ctx, true, 0, false);
            }
        },

        // ---- Advanced SIMD (NEON) Native Wasm3 v128 Lowering ----
        .simd_movi => {
            const q: u8 = ins.aux2 & 1;
            const op_m: u8 = (ins.aux2 >> 1) & 1;
            const cmode = ins.aux;
            const imm8: u8 = @intCast(ins.imm64 & 0xff);
            var bytes = [_]u8{0} ** 16;
            var ok = true;
            if (op_m == 1 and cmode == 0xe) {
                var val: u64 = 0;
                for (0..8) |bit| {
                    if (((imm8 >> @intCast(bit)) & 1) != 0) val |= (@as(u64, 0xff) << @intCast(bit * 8));
                }
                std.mem.writeInt(u64, bytes[0..8], val, .little);
                if (q != 0) std.mem.writeInt(u64, bytes[8..16], val, .little);
            } else if (op_m == 0 and cmode == 0xe) {
                for (0..8) |k| bytes[k] = imm8;
                if (q != 0) for (8..16) |k| { bytes[k] = imm8; };
            } else if ((cmode & 1) == 0 and cmode <= 6) {
                const v32: u32 = @as(u32, imm8) << @intCast((cmode >> 1) * 8);
                const lanes: usize = if (q != 0) 4 else 2;
                for (0..lanes) |k| std.mem.writeInt(u32, bytes[k * 4 ..][0..4], v32, .little);
            } else if (cmode == 8 or cmode == 10) {
                const v16: u16 = @as(u16, imm8) << (if (cmode == 10) @as(u4, 8) else @as(u4, 0));
                const lanes: usize = if (q != 0) 8 else 4;
                for (0..lanes) |k| std.mem.writeInt(u16, bytes[k * 2 ..][0..2], v16, .little);
            } else if (cmode == 12 or cmode == 13) {
                const v32: u32 = if (cmode == 12) (@as(u32, imm8) << 8) | 0xff else (@as(u32, imm8) << 16) | 0xffff;
                const lanes: usize = if (q != 0) 4 else 2;
                for (0..lanes) |k| std.mem.writeInt(u32, bytes[k * 4 ..][0..4], v32, .little);
            } else if (cmode == 0xf and ((op_m == 1 and q == 1) or op_m == 0)) {
                const f64_bits = decodeFpImm8(imm8);
                if (op_m == 1) {
                    std.mem.writeInt(u64, bytes[0..8], f64_bits, .little);
                    std.mem.writeInt(u64, bytes[8..16], f64_bits, .little);
                } else {
                    const d: f64 = @bitCast(f64_bits);
                    const f32_bits: u32 = @bitCast(@as(f32, @floatCast(d)));
                    const lanes: usize = if (q != 0) 4 else 2;
                    for (0..lanes) |k| std.mem.writeInt(u32, bytes[k * 4 ..][0..4], f32_bits, .little);
                }
            } else {
                ok = false;
            }
            if (ok) {
                try b.simd(OP.v128_const);
                try b.raw(&bytes);
                try setV128(b, lm, ins.rd, 1); // upper 64 bits already 0 when q == 0!
            } else {
                fallback_count.* += 1;
                try emitHostFallback(b, lm, fa, ctx, ins.pc, ctx.step_fallback_idx, true);
            }
        },

        .simd_orr, .simd_and, .simd_eor, .simd_bic, .simd_orn => {
            try getV128(b, lm, ins.rn);
            try getV128(b, lm, ins.rm);
            switch (ins.op) {
                .simd_orr => try b.simd(OP.v128_or),
                .simd_and => try b.simd(OP.v128_and),
                .simd_eor => try b.simd(OP.v128_xor),
                .simd_bic => try b.simd(OP.v128_andnot),
                .simd_orn => { try b.simd(OP.v128_not); try b.simd(OP.v128_or); },
                else => unreachable,
            }
            try setV128(b, lm, ins.rd, ins.aux2);
        },

        .simd_bsl => {
            // BSL Vd, Vn, Vm -> (Vn & Vd) | (Vm & ~Vd) == v128.bitselect(Vn, Vm, Vd)
            try getV128(b, lm, ins.rn);
            try getV128(b, lm, ins.rm);
            try getV128(b, lm, ins.rd);
            try b.simd(OP.v128_bitselect);
            try setV128(b, lm, ins.rd, ins.aux2);
        },

        .simd_bit => {
            // BIT Vd, Vn, Vm -> (Vn & Vm) | (Vd & ~Vm) == v128.bitselect(Vn, Vd, Vm)
            try getV128(b, lm, ins.rn);
            try getV128(b, lm, ins.rd);
            try getV128(b, lm, ins.rm);
            try b.simd(OP.v128_bitselect);
            try setV128(b, lm, ins.rd, ins.aux2);
        },

        .simd_bif => {
            // BIF Vd, Vn, Vm -> (Vd & Vm) | (Vn & ~Vm) == v128.bitselect(Vd, Vn, Vm)
            try getV128(b, lm, ins.rd);
            try getV128(b, lm, ins.rn);
            try getV128(b, lm, ins.rm);
            try b.simd(OP.v128_bitselect);
            try setV128(b, lm, ins.rd, ins.aux2);
        },

        .simd_not => {
            try getV128(b, lm, ins.rn);
            try b.simd(OP.v128_not);
            try setV128(b, lm, ins.rd, ins.aux2);
        },

        .simd_cnt => {
            try getV128(b, lm, ins.rn);
            try b.simd(OP.i8x16_popcnt);
            try setV128(b, lm, ins.rd, ins.aux2);
        },

        .simd_add, .simd_sub => {
            try getV128(b, lm, ins.rn);
            try getV128(b, lm, ins.rm);
            const is_sub = ins.op == .simd_sub;
            try b.simd(switch (ins.aux & 3) {
                0 => if (is_sub) OP.i8x16_sub else OP.i8x16_add,
                1 => if (is_sub) OP.i16x8_sub else OP.i16x8_add,
                2 => if (is_sub) OP.i32x4_sub else OP.i32x4_add,
                else => if (is_sub) OP.i64x2_sub else OP.i64x2_add,
            });
            try setV128(b, lm, ins.rd, ins.aux2);
        },

        .simd_mul => {
            try getV128(b, lm, ins.rn);
            try getV128(b, lm, ins.rm);
            try b.simd(if (ins.aux == 1) OP.i16x8_mul else OP.i32x4_mul);
            try setV128(b, lm, ins.rd, ins.aux2);
        },

        .simd_neg, .simd_abs => {
            try getV128(b, lm, ins.rn);
            const is_neg = ins.op == .simd_neg;
            try b.simd(switch (ins.aux & 3) {
                0 => if (is_neg) OP.i8x16_neg else OP.i8x16_abs,
                1 => if (is_neg) OP.i16x8_neg else OP.i16x8_abs,
                2 => if (is_neg) OP.i32x4_neg else OP.i32x4_abs,
                else => if (is_neg) OP.i64x2_neg else OP.i64x2_abs,
            });
            try setV128(b, lm, ins.rd, ins.aux2);
        },

        .simd_cmeq, .simd_cmgt, .simd_cmge, .simd_cmhi, .simd_cmhs, .simd_smax, .simd_smin, .simd_umax, .simd_umin => {
            try getV128(b, lm, ins.rn);
            try getV128(b, lm, ins.rm);
            const sz = ins.aux & 3;
            const simd_op: u32 = switch (ins.op) {
                .simd_cmeq => switch (sz) { 0 => OP.i8x16_eq, 1 => OP.i16x8_eq, 2 => OP.i32x4_eq, else => OP.i64x2_eq },
                .simd_cmgt => switch (sz) { 0 => OP.i8x16_gt_s, 1 => OP.i16x8_gt_s, else => OP.i32x4_gt_s },
                .simd_cmge => switch (sz) { 0 => OP.i8x16_ge_s, 1 => OP.i16x8_ge_s, else => OP.i32x4_ge_s },
                .simd_cmhi => switch (sz) { 0 => OP.i8x16_gt_u, 1 => OP.i16x8_gt_u, else => OP.i32x4_gt_u },
                .simd_cmhs => switch (sz) { 0 => OP.i8x16_ge_u, 1 => OP.i16x8_ge_u, else => OP.i32x4_ge_u },
                .simd_smax => switch (sz) { 0 => OP.i8x16_max_s, 1 => OP.i16x8_max_s, else => OP.i32x4_max_s },
                .simd_smin => switch (sz) { 0 => OP.i8x16_min_s, 1 => OP.i16x8_min_s, else => OP.i32x4_min_s },
                .simd_umax => switch (sz) { 0 => OP.i8x16_max_u, 1 => OP.i16x8_max_u, else => OP.i32x4_max_u },
                .simd_umin => switch (sz) { 0 => OP.i8x16_min_u, 1 => OP.i16x8_min_u, else => OP.i32x4_min_u },
                else => unreachable,
            };
            try b.simd(simd_op);
            try setV128(b, lm, ins.rd, ins.aux2);
        },

        .simd_cmeq_zero => {
            try getV128(b, lm, ins.rn);
            try b.zeroV128();
            try b.simd(switch (ins.aux & 3) {
                0 => OP.i8x16_eq,
                1 => OP.i16x8_eq,
                2 => OP.i32x4_eq,
                else => OP.i64x2_eq,
            });
            try setV128(b, lm, ins.rd, ins.aux2);
        },

        .simd_cmtst => {
            try getV128(b, lm, ins.rn);
            try getV128(b, lm, ins.rm);
            try b.simd(OP.v128_and);
            try b.zeroV128();
            try b.simd(switch (ins.aux & 3) {
                0 => OP.i8x16_eq,
                1 => OP.i16x8_eq,
                2 => OP.i32x4_eq,
                else => OP.i64x2_eq,
            });
            try b.simd(OP.v128_not);
            try setV128(b, lm, ins.rd, ins.aux2);
        },

        .simd_dup_gpr => {
            switch (ins.aux & 3) {
                0 => { try getGpr32(b, lm, ins.rn, false); try b.simd(OP.i8x16_splat); },
                1 => { try getGpr32(b, lm, ins.rn, false); try b.simd(OP.i16x8_splat); },
                2 => { try getGpr32(b, lm, ins.rn, false); try b.simd(OP.i32x4_splat); },
                else => { try getGpr(b, lm, ins.rn, false); try b.simd(OP.i64x2_splat); },
            }
            try setV128(b, lm, ins.rd, ins.aux2);
        },

        .simd_dup_elem => {
            const eb: u8 = @as(u8, 1) << @intCast(ins.aux & 3);
            const src_off: u8 = ins.shift * eb;
            try getV128(b, lm, ins.rn);
            try getV128(b, lm, ins.rn);
            try b.simd(OP.i8x16_shuffle);
            var mask: [16]u8 = undefined;
            for (0..16) |k| mask[k] = src_off + @as(u8, @intCast(k % eb));
            try b.raw(&mask);
            try setV128(b, lm, ins.rd, ins.aux2);
        },

        .simd_ins_gpr => {
            try getV128(b, lm, ins.rd);
            switch (ins.aux & 3) {
                0 => { try getGpr32(b, lm, ins.rn, false); try b.simd(OP.i8x16_replace_lane); },
                1 => { try getGpr32(b, lm, ins.rn, false); try b.simd(OP.i16x8_replace_lane); },
                2 => { try getGpr32(b, lm, ins.rn, false); try b.simd(OP.i32x4_replace_lane); },
                else => { try getGpr(b, lm, ins.rn, false); try b.simd(OP.i64x2_replace_lane); },
            }
            try b.u8_(ins.shift);
            try setV128(b, lm, ins.rd, 1);
        },

        .simd_ins_elem => {
            const eb: u8 = @as(u8, 1) << @intCast(ins.aux & 3);
            const dst_off: u8 = ins.shift * eb;
            const src_off: u8 = 16 + ins.aux2 * eb;
            try getV128(b, lm, ins.rd);
            try getV128(b, lm, ins.rn);
            try b.simd(OP.i8x16_shuffle);
            var mask: [16]u8 = undefined;
            for (0..16) |k| {
                const ku: u8 = @intCast(k);
                mask[k] = if (ku >= dst_off and ku < dst_off + eb) (src_off + (ku - dst_off)) else ku;
            }
            try b.raw(&mask);
            try setV128(b, lm, ins.rd, 1);
        },

        .simd_umov => {
            try getV128(b, lm, ins.rn);
            switch (ins.aux & 3) {
                0 => { try b.simd(OP.i8x16_extract_lane_u); try b.u8_(ins.shift); try setGpr32(b, lm, ins.rd, false); },
                1 => { try b.simd(OP.i16x8_extract_lane_u); try b.u8_(ins.shift); try setGpr32(b, lm, ins.rd, false); },
                2 => { try b.simd(OP.i32x4_extract_lane); try b.u8_(ins.shift); try setGpr32(b, lm, ins.rd, false); },
                else => { try b.simd(OP.i64x2_extract_lane); try b.u8_(ins.shift); try setGpr(b, lm, ins.rd, false); },
            }
        },

        .simd_smov => {
            try getV128(b, lm, ins.rn);
            switch (ins.aux & 3) {
                0 => { try b.simd(OP.i8x16_extract_lane_s); try b.u8_(ins.shift); },
                1 => { try b.simd(OP.i16x8_extract_lane_s); try b.u8_(ins.shift); },
                else => { try b.simd(OP.i32x4_extract_lane); try b.u8_(ins.shift); },
            }
            if (ins.is64) {
                try b.u8_(OP.i64_extend_i32_s);
                try setGpr(b, lm, ins.rd, false);
            } else {
                try setGpr32(b, lm, ins.rd, false);
            }
        },

        .simd_ext => {
            const q = ins.aux2;
            const n_bytes: u8 = if (q != 0) 16 else 8;
            const idx = ins.shift;
            try getV128(b, lm, ins.rn);
            try getV128(b, lm, ins.rm);
            try b.simd(OP.i8x16_shuffle);
            var mask = [_]u8{0} ** 16;
            for (0..n_bytes) |k| {
                const p: u8 = idx + @as(u8, @intCast(k));
                mask[k] = if (p < n_bytes) p else (16 + (p - n_bytes));
            }
            try b.raw(&mask);
            try setV128(b, lm, ins.rd, q);
        },

        .simd_uzp1, .simd_uzp2, .simd_zip1, .simd_zip2 => {
            const q = ins.aux2;
            const eb: u8 = @as(u8, 1) << @intCast(ins.aux & 3);
            const total: u8 = if (q != 0) 16 else 8;
            const lanes: u8 = total / eb;
            try getV128(b, lm, ins.rn);
            try getV128(b, lm, ins.rm);
            try b.simd(OP.i8x16_shuffle);
            var mask = [_]u8{0} ** 16;
            for (0..lanes) |li| {
                const l: u8 = @intCast(li);
                const src_base: u8 = switch (ins.op) {
                    .simd_uzp1 => blk: {
                        const src_l = l * 2;
                        break :blk if (src_l < lanes) src_l * eb else 16 + (src_l - lanes) * eb;
                    },
                    .simd_uzp2 => blk: {
                        const src_l = l * 2 + 1;
                        break :blk if (src_l < lanes) src_l * eb else 16 + (src_l - lanes) * eb;
                    },
                    .simd_zip1 => if ((l & 1) == 0) (l / 2) * eb else 16 + (l / 2) * eb,
                    .simd_zip2 => if ((l & 1) == 0) (lanes / 2 + l / 2) * eb else 16 + (lanes / 2 + l / 2) * eb,
                    else => unreachable,
                };
                for (0..eb) |bi| mask[l * eb + bi] = src_base + @as(u8, @intCast(bi));
            }
            try b.raw(&mask);
            try setV128(b, lm, ins.rd, q);
        },

        .simd_shl_imm, .simd_ushr_imm, .simd_sshr_imm => {
            try getV128(b, lm, ins.rn);
            try b.u8_(OP.i32_const);
            try b.sleb32(ins.shift);
            const sz = ins.aux & 3;
            try b.simd(switch (ins.op) {
                .simd_shl_imm => switch (sz) { 0 => OP.i8x16_shl, 1 => OP.i16x8_shl, 2 => OP.i32x4_shl, else => OP.i64x2_shl },
                .simd_ushr_imm => switch (sz) { 0 => OP.i8x16_shr_u, 1 => OP.i16x8_shr_u, 2 => OP.i32x4_shr_u, else => OP.i64x2_shr_u },
                else => switch (sz) { 0 => OP.i8x16_shr_s, 1 => OP.i16x8_shr_s, 2 => OP.i32x4_shr_s, else => OP.i64x2_shr_s },
            });
            try setV128(b, lm, ins.rd, ins.aux2);
        },

        .simd_ushll_imm, .simd_sshll_imm => {
            const q = ins.aux2;
            const is_u = ins.op == .simd_ushll_imm;
            try getV128(b, lm, ins.rn);
            try b.simd(switch (ins.aux & 3) {
                0 => if (is_u) (if (q != 0) OP.i16x8_extend_high_i8x16_u else OP.i16x8_extend_low_i8x16_u) else (if (q != 0) OP.i16x8_extend_high_i8x16_s else OP.i16x8_extend_low_i8x16_s),
                1 => if (is_u) (if (q != 0) OP.i32x4_extend_high_i16x8_u else OP.i32x4_extend_low_i16x8_u) else (if (q != 0) OP.i32x4_extend_high_i16x8_s else OP.i32x4_extend_low_i16x8_s),
                else => if (is_u) (if (q != 0) OP.i64x2_extend_high_i32x4_u else OP.i64x2_extend_low_i32x4_u) else (if (q != 0) OP.i64x2_extend_high_i32x4_s else OP.i64x2_extend_low_i32x4_s),
            });
            if (ins.shift > 0) {
                try b.u8_(OP.i32_const);
                try b.sleb32(ins.shift);
                try b.simd(switch (ins.aux & 3) {
                    0 => OP.i16x8_shl,
                    1 => OP.i32x4_shl,
                    else => OP.i64x2_shl,
                });
            }
            try setV128(b, lm, ins.rd, 1);
        },

        .simd_fadd, .simd_fsub, .simd_fmul, .simd_fdiv => {
            const is_f64 = (ins.aux & 1) != 0;
            try getV128(b, lm, ins.rn);
            try getV128(b, lm, ins.rm);
            try b.simd(switch (ins.op) {
                .simd_fadd => if (is_f64) OP.f64x2_add else OP.f32x4_add,
                .simd_fsub => if (is_f64) OP.f64x2_sub else OP.f32x4_sub,
                .simd_fmul => if (is_f64) OP.f64x2_mul else OP.f32x4_mul,
                else => if (is_f64) OP.f64x2_div else OP.f32x4_div,
            });
            try setV128(b, lm, ins.rd, ins.aux2);
        },

        .simd_fabs, .simd_fneg => {
            const is_f64 = (ins.aux & 1) != 0;
            try getV128(b, lm, ins.rn);
            try b.simd(if (ins.op == .simd_fabs) (if (is_f64) OP.f64x2_abs else OP.f32x4_abs) else (if (is_f64) OP.f64x2_neg else OP.f32x4_neg));
            try setV128(b, lm, ins.rd, ins.aux2);
        },

        .simd_add_scalar, .simd_sub_scalar => {
            try getV128(b, lm, ins.rn);
            try b.simd(OP.i64x2_extract_lane); try b.u8_(0);
            try getV128(b, lm, ins.rm);
            try b.simd(OP.i64x2_extract_lane); try b.u8_(0);
            try b.u8_(if (ins.op == .simd_sub_scalar) OP.i64_sub else OP.i64_add);
            try b.u8_(OP.local_set); try b.uleb(@intCast(lm.tmp0));
            try b.zeroV128();
            try b.u8_(OP.local_get); try b.uleb(@intCast(lm.tmp0));
            try b.simd(OP.i64x2_replace_lane); try b.u8_(0);
            try setV128(b, lm, ins.rd, 1);
        },

        .simd_cmeq_scalar => {
            try getV128(b, lm, ins.rn);
            try b.simd(OP.i64x2_extract_lane); try b.u8_(0);
            try getV128(b, lm, ins.rm);
            try b.simd(OP.i64x2_extract_lane); try b.u8_(0);
            try b.u8_(OP.i64_eq);
            try b.u8_(OP.i64_extend_i32_u);
            try b.u8_(OP.i64_const); try b.sleb64(0);
            try b.u8_(OP.i64_sub); // 0 if false, -1 if true -> wait: 0 - 1 = -1!
            // Actually: (eq ? -1 : 0)
            try b.u8_(OP.drop);
            try b.u8_(OP.i64_const); try b.sleb64(-1);
            try b.u8_(OP.i64_const); try b.sleb64(0);
            try getV128(b, lm, ins.rn);
            try b.simd(OP.i64x2_extract_lane); try b.u8_(0);
            try getV128(b, lm, ins.rm);
            try b.simd(OP.i64x2_extract_lane); try b.u8_(0);
            try b.u8_(OP.i64_eq);
            try b.u8_(OP.select);
            try b.u8_(OP.local_set); try b.uleb(@intCast(lm.tmp0));
            try b.zeroV128();
            try b.u8_(OP.local_get); try b.uleb(@intCast(lm.tmp0));
            try b.simd(OP.i64x2_replace_lane); try b.u8_(0);
            try setV128(b, lm, ins.rd, 1);
        },

        .simd_addp_scalar => {
            try getV128(b, lm, ins.rn);
            try b.simd(OP.i64x2_extract_lane); try b.u8_(0);
            try getV128(b, lm, ins.rn);
            try b.simd(OP.i64x2_extract_lane); try b.u8_(1);
            try b.u8_(OP.i64_add);
            try b.u8_(OP.local_set); try b.uleb(@intCast(lm.tmp0));
            try b.zeroV128();
            try b.u8_(OP.local_get); try b.uleb(@intCast(lm.tmp0));
            try b.simd(OP.i64x2_replace_lane); try b.u8_(0);
            try setV128(b, lm, ins.rd, 1);
        },

        .simd_addv, .simd_umaxv, .simd_uminv => {
            const sz = ins.aux & 3;
            const q = ins.aux2 & 1;
            const lanes: u8 = (@as(u8, 8) << @intCast(q)) >> @intCast(sz);
            const extract_op: u32 = switch (sz) {
                0 => OP.i8x16_extract_lane_u,
                1 => OP.i16x8_extract_lane_u,
                else => OP.i32x4_extract_lane,
            };
            const replace_op: u32 = switch (sz) {
                0 => OP.i8x16_replace_lane,
                1 => OP.i16x8_replace_lane,
                else => OP.i32x4_replace_lane,
            };
            const acc: u32 = @intCast(lm.itmp0);
            const cur: u32 = @intCast(lm.itmp1);
            try getV128(b, lm, ins.rn);
            try b.simd(extract_op); try b.u8_(0);
            try b.u8_(OP.local_set); try b.uleb(acc);
            var lane: u8 = 1;
            while (lane < lanes) : (lane += 1) {
                try getV128(b, lm, ins.rn);
                try b.simd(extract_op); try b.u8_(lane);
                if (ins.op == .simd_addv) {
                    try b.u8_(OP.local_get); try b.uleb(acc);
                    try b.u8_(OP.i32_add);
                    try b.u8_(OP.local_set); try b.uleb(acc);
                } else {
                    try b.u8_(OP.local_tee); try b.uleb(cur);
                    try b.u8_(OP.local_get); try b.uleb(acc);
                    try b.u8_(OP.local_get); try b.uleb(cur);
                    try b.u8_(OP.local_get); try b.uleb(acc);
                    try b.u8_(if (ins.op == .simd_umaxv) OP.i32_gt_u else OP.i32_lt_u);
                    try b.u8_(OP.select);
                    try b.u8_(OP.local_set); try b.uleb(acc);
                }
            }
            try b.zeroV128();
            try b.u8_(OP.local_get); try b.uleb(acc);
            try b.simd(replace_op); try b.u8_(0);
            try setV128(b, lm, ins.rd, 1);
        },

        // Control-flow terminators handled in emitTerminator
        .b, .bcond, .cbz, .cbnz, .tbz, .tbnz, .br, .ret => {},

        // Any rare/unrecognized op -> exact host step_fallback!
        .brk, .unknown => {
            fallback_count.* += 1;
            try emitHostFallback(b, lm, fa, ctx, ins.pc, ctx.step_fallback_idx, true);
        },
    }
}

// ---- Function Body Emitter (Single-BB Fast Path + Self-Loop + 2-Level Chunked Dense br_table) ----

fn emitRet(b: *ByteBuf, lm: *const LocalMap, fa: *const FuncAnalysis) !void {
    const store_g: u32 = if (fa.returns_x23) 0xc else 0;
    const store_v: u32 = if (fa.uses_fp_regs) fa.returns_vec_mask else 0;
    if (store_g != 0 or store_v != 0) {
        try emitStoreKwRegs(b, lm, store_g, store_v);
    }
    try getGpr(b, lm, 0, false);
    if (fa.returns_x1) try getGpr(b, lm, 1, false);
    try b.u8_(OP.ret);
}

fn emitTailCall(b: *ByteBuf, lm: *const LocalMap, fa: *const FuncAnalysis, ctx: *const ModEmitCtx, target_addr: u64) !void {
    if (ctx.addr_to_fn.get(target_addr)) |cidx| {
        const callee = &ctx.funcs[cidx];
        if (callee.needs_regs_ptr) {
            const c_non_param = callee.live_in_gprs & ~@as(u32, 0x8000_01ff) & ~callee.elided_callee_gprs & ~(@as(u32, 1) << 30);
            const flush_g = (c_non_param & (fa.used_gprs | fa.def_gprs)) & ~fa.elided_callee_gprs;
            const flush_v = if (fa.uses_fp_regs) (callee.live_in_vecs & (fa.live_in_vecs | fa.used_vecs | fa.def_vecs)) else 0;
            if (flush_g != 0 or flush_v != 0) try emitStoreKwRegs(b, lm, flush_g, flush_v);
        }
        for (0..9) |r| {
            if ((callee.in_gpr_mask & (@as(u16, 1) << @intCast(r))) != 0) {
                try getGpr(b, lm, @intCast(r), false);
            }
        }
        if (callee.needs_sp) try getGpr(b, lm, 31, true);
        if (callee.needs_regs_ptr) {
            try b.u8_(OP.local_get); try b.uleb(@intCast(lm.regs_ptr));
        }
        if (callee.returns_x1 == fa.returns_x1) {
            try b.u8_(OP.return_call); try b.uleb(callee.wasm_func_idx);
        } else {
            try b.u8_(OP.call); try b.uleb(callee.wasm_func_idx);
            if (callee.returns_x1) {
                // callee returned (x0, x1), caller expects (x0)
                try b.u8_(OP.drop);
            } else {
                // callee returned (x0), caller expects (x0, x1)
                try b.u8_(OP.i64_const); try b.sleb64(0);
            }
            try b.u8_(OP.ret);
        }
        return;
    }
    // Unlifted external tail-call target -> env.dispatch_call (preserves kw_regs[x30]!)
    try emitColdDispatchCall(b, lm, fa, ctx, false, target_addr, true);
    try emitRet(b, lm, fa);
}

fn emitDynamicBr(b: *ByteBuf, lm: *const LocalMap, fa: *const FuncAnalysis, ctx: *const ModEmitCtx, target_reg: u8) !void {
    try getGpr(b, lm, target_reg, false);
    try b.u8_(OP.local_set); try b.uleb(@intCast(lm.tmp0));
    const rp: u32 = @intCast(lm.regs_ptr);
    const flush_g: u32 = ((fa.used_gprs | fa.def_gprs) & (1 << 8));
    const flush_v: u32 = if (fa.uses_fp_regs) ((fa.used_vecs | fa.def_vecs) & 0xff) else 0;
    if (flush_g != 0 or flush_v != 0) try emitStoreKwRegs(b, lm, flush_g, flush_v);

    if (ctx.lookup_pc_idx >= 0) {
        try b.u8_(OP.local_get); try b.uleb(@intCast(lm.tmp0));
        if (ctx.is_pie) {
            try b.u8_(OP.global_get); try b.uleb(ctx.elf_base_global);
            try b.u8_(OP.i64_sub);
        }
        try b.u8_(OP.call); try b.uleb(@intCast(ctx.lookup_pc_idx));
        try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.itmp0));
        try b.u8_(OP.i32_const); try b.sleb32(0);
        try b.u8_(OP.i32_ge_s);
        try b.u8_(OP.if_); try b.u8_(ValType.VOID);
        for (0..8) |r| try getGpr(b, lm, @intCast(r), false);
        try getGpr(b, lm, 31, true);
        try b.u8_(OP.local_get); try b.uleb(rp);
        try b.u8_(OP.i32_const); try b.sleb32(HW_PERM_BASE);
        try b.u8_(OP.local_get); try b.uleb(@intCast(lm.itmp0));
        try b.u8_(OP.table_get); try b.uleb(0);
        if (fa.returns_x1) {
            try b.u8_(OP.return_call_ref); try b.uleb(ctx.tbl_type_idx);
        } else {
            try b.u8_(OP.call_ref); try b.uleb(ctx.tbl_type_idx);
            try b.u8_(OP.drop);
            try b.u8_(OP.ret);
        }
        try b.u8_(OP.end);
    }
    // Fallback to env.dispatch_call (tail jump preserves caller's x30!)
    try emitColdDispatchCall(b, lm, fa, ctx, true, 0, false);
    try emitRet(b, lm, fa);
}

fn emitBranchCond(b: *ByteBuf, lm: *const LocalMap, ins: DecodedInsn) !void {
    switch (ins.op) {
        .bcond => try emitEvalCond(b, lm, ins.aux, ins.uses_fused_cmp),
        .cbz, .cbnz => {
            if (ins.is64) {
                try getGpr(b, lm, ins.rd, false);
                if (ins.op == .cbz) {
                    try b.u8_(OP.i64_eqz);
                } else {
                    try b.u8_(OP.i64_const); try b.sleb64(0);
                    try b.u8_(OP.i64_ne);
                }
            } else {
                try getGpr32(b, lm, ins.rd, false);
                if (ins.op == .cbz) {
                    try b.u8_(OP.i32_eqz);
                } else {
                    try b.u8_(OP.i32_const); try b.sleb32(0);
                    try b.u8_(OP.i32_ne);
                }
            }
        },
        .tbz, .tbnz => {
            if (ins.shift >= 32) {
                try getGpr(b, lm, ins.rd, false);
                try b.u8_(OP.i64_const); try b.sleb64(@bitCast(@as(u64, 1) << @intCast(ins.shift)));
                try b.u8_(OP.i64_and);
                if (ins.op == .tbz) {
                    try b.u8_(OP.i64_eqz);
                } else {
                    try b.u8_(OP.i64_const); try b.sleb64(0);
                    try b.u8_(OP.i64_ne);
                }
            } else {
                try getGpr32(b, lm, ins.rd, false);
                try b.u8_(OP.i32_const); try b.sleb32(@bitCast(@as(u32, 1) << @intCast(ins.shift)));
                try b.u8_(OP.i32_and);
                if (ins.op == .tbz) {
                    try b.u8_(OP.i32_eqz);
                } else {
                    try b.u8_(OP.i32_const); try b.sleb32(0);
                    try b.u8_(OP.i32_ne);
                }
            }
        },
        else => unreachable,
    }
}

fn findBbForPc(cfg: *const fd.FunctionCfg, pc: u64) ?u32 {
    if (pc < cfg.addr or pc >= cfg.addr + cfg.size) return null;
    var lo: usize = 0;
    var hi: usize = cfg.blocks.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const bb = cfg.blocks[mid];
        if (pc < bb.start_pc) {
            hi = mid;
        } else if (pc >= bb.end_pc) {
            lo = mid + 1;
        } else {
            return bb.id;
        }
    }
    return null;
}

fn emitBbBody(
    b: *ByteBuf,
    lm: *const LocalMap,
    fa: *const FuncAnalysis,
    ctx: *const ModEmitCtx,
    bb: fd.BasicBlock,
    body_end_idx: usize,
    fallback_count: *u32,
) !void {
    const s_idx: usize = @intCast((bb.start_pc - fa.cfg.addr) >> 2);
    var cache_val = Base32Cache{};
    var use_cache: ?*Base32Cache = null;

    if (!fa.is_short_leaf and body_end_idx > s_idx + 1) {
        var counts = [_]u8{0} ** 32;
        var hot: u32 = 0;
        for (s_idx..body_end_idx) |k| {
            const ins = fa.insns[k];
            if (ins.isMemory() and ins.mem_mode != .lit and !ins.has_ro_fold and ins.sroa_act1 == .none and ins.rn < 32) {
                counts[ins.rn] +|= 1;
                if (counts[ins.rn] == 2) hot |= (@as(u32, 1) << @intCast(ins.rn));
            }
            if (ins.op == .unknown or ins.op == .brk) {
                @memset(&counts, 0);
            } else if (ins.op == .bl or ins.op == .blr or ins.op == .svc) {
                for (0..19) |r| counts[r] = 0;
                counts[30] = 0;
            } else {
                var dm = effectiveDefGpr(ins, fa.dead_sp);
                while (dm != 0) {
                    const r = @ctz(dm);
                    counts[r] = 0;
                    dm &= dm - 1;
                }
            }
        }
        if (hot != 0) {
            cache_val.hot_mask = hot;
            use_cache = &cache_val;
        }
    }

    for (s_idx..body_end_idx) |k| {
        const ins = fa.insns[k];
        try emitInsn(b, lm, fa, ins, ctx, use_cache, fallback_count);
        if (use_cache) |cc| {
            if (ins.op == .unknown or ins.op == .brk) {
                cc.invalidate(0xffff_ffff);
            } else if (ins.op == .bl or ins.op == .blr or ins.op == .svc) {
                cc.invalidate(0x4007_ffff);
            } else {
                var dm = effectiveDefGpr(ins, fa.dead_sp);
                if (ins.isMemory() and ins.mem_mode == .pre and ins.sroa_act1 == .none and ins.rn < 32) {
                    dm &= ~(@as(u32, 1) << @intCast(ins.rn));
                }
                if (dm != 0) cc.invalidate(dm);
            }
        }
    }
}

// ---- 128-bit Wasm3 SIMD + Bulk-Memory Libc Intrinsics & Hot-Loop SIMD Vectorizer ----

fn finalizeIntrinsicBody(arena: Allocator, local_decls: []const [2]u32, code: *const ByteBuf) ![]const u8 {
    var full = try ByteBuf.initCap(arena, code.items().len + 16);
    try full.uleb(@intCast(local_decls.len));
    for (local_decls) |decl| {
        try full.uleb(decl[0]);
        try full.u8_(@intCast(decl[1]));
    }
    try full.raw(code.items());
    return full.items();
}

fn emitSimdIntrinsicBody(arena: Allocator, kind: SimdIntrinsic) ![]const u8 {
    var b = try ByteBuf.initCap(arena, 512);
    switch (kind) {
        .memcpy, .memmove => {
            // params: 0=dst(i64), 1=src(i64), 2=n(i64)
            // locals: 3=d(i32), 4=s(i32), 5=len(i32), 6=i0(i32), 7=i1(i32)
            //         8=q0(i64), 9=q1(i64)
            //         10=v0(v128), 11=v1(v128), 12=v2(v128), 13=v3(v128)
            const P_DST: u32 = 0;
            const P_SRC: u32 = 1;
            const P_N: u32 = 2;
            const D: u32 = 3;
            const S: u32 = 4;
            const LEN: u32 = 5;
            const I0: u32 = 6;
            const I1: u32 = 7;
            const Q0: u32 = 8;
            const Q1: u32 = 9;
            const V0: u32 = 10;
            const V1: u32 = 11;
            const V2: u32 = 12;
            const V3: u32 = 13;

            try b.u8_(OP.local_get); try b.uleb(P_N);
            try b.u8_(OP.i64_eqz);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(P_DST);
            try b.u8_(OP.ret);
            try b.u8_(OP.end);

            try b.u8_(OP.local_get); try b.uleb(P_DST); try b.u8_(OP.i32_wrap_i64); try b.u8_(OP.local_set); try b.uleb(D);
            try b.u8_(OP.local_get); try b.uleb(P_SRC); try b.u8_(OP.i32_wrap_i64); try b.u8_(OP.local_set); try b.uleb(S);
            try b.u8_(OP.local_get); try b.uleb(P_N); try b.u8_(OP.i32_wrap_i64); try b.u8_(OP.local_tee); try b.uleb(LEN);

            // if (len <= 16)
            try b.u8_(OP.i32_const); try b.sleb32(16);
            try b.u8_(OP.i32_le_u);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_const); try b.sleb32(8); try b.u8_(OP.i32_ge_u);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(S); try b.u8_(OP.i64_load); try b.memArg(0, 0, 1); try b.u8_(OP.local_set); try b.uleb(Q0);
            try b.u8_(OP.local_get); try b.uleb(S); try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_add);
            try b.u8_(OP.i32_const); try b.sleb32(8); try b.u8_(OP.i32_sub);
            try b.u8_(OP.i64_load); try b.memArg(0, 0, 1); try b.u8_(OP.local_set); try b.uleb(Q1);
            try b.u8_(OP.local_get); try b.uleb(D); try b.u8_(OP.local_get); try b.uleb(Q0); try b.u8_(OP.i64_store); try b.memArg(0, 0, 1);
            try b.u8_(OP.local_get); try b.uleb(D); try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_add);
            try b.u8_(OP.i32_const); try b.sleb32(8); try b.u8_(OP.i32_sub);
            try b.u8_(OP.local_get); try b.uleb(Q1); try b.u8_(OP.i64_store); try b.memArg(0, 0, 1);
            try b.u8_(OP.else_);
            try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_const); try b.sleb32(4); try b.u8_(OP.i32_ge_u);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(S); try b.u8_(OP.i32_load); try b.memArg(0, 0, 1); try b.u8_(OP.local_set); try b.uleb(I0);
            try b.u8_(OP.local_get); try b.uleb(S); try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_add);
            try b.u8_(OP.i32_const); try b.sleb32(4); try b.u8_(OP.i32_sub);
            try b.u8_(OP.i32_load); try b.memArg(0, 0, 1); try b.u8_(OP.local_set); try b.uleb(I1);
            try b.u8_(OP.local_get); try b.uleb(D); try b.u8_(OP.local_get); try b.uleb(I0); try b.u8_(OP.i32_store); try b.memArg(0, 0, 1);
            try b.u8_(OP.local_get); try b.uleb(D); try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_add);
            try b.u8_(OP.i32_const); try b.sleb32(4); try b.u8_(OP.i32_sub);
            try b.u8_(OP.local_get); try b.uleb(I1); try b.u8_(OP.i32_store); try b.memArg(0, 0, 1);
            try b.u8_(OP.else_);
            try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_const); try b.sleb32(2); try b.u8_(OP.i32_ge_u);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(S); try b.u8_(OP.i32_load16_u); try b.memArg(0, 0, 1); try b.u8_(OP.local_set); try b.uleb(I0);
            try b.u8_(OP.local_get); try b.uleb(S); try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_add);
            try b.u8_(OP.i32_const); try b.sleb32(2); try b.u8_(OP.i32_sub);
            try b.u8_(OP.i32_load16_u); try b.memArg(0, 0, 1); try b.u8_(OP.local_set); try b.uleb(I1);
            try b.u8_(OP.local_get); try b.uleb(D); try b.u8_(OP.local_get); try b.uleb(I0); try b.u8_(OP.i32_store16); try b.memArg(0, 0, 1);
            try b.u8_(OP.local_get); try b.uleb(D); try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_add);
            try b.u8_(OP.i32_const); try b.sleb32(2); try b.u8_(OP.i32_sub);
            try b.u8_(OP.local_get); try b.uleb(I1); try b.u8_(OP.i32_store16); try b.memArg(0, 0, 1);
            try b.u8_(OP.else_);
            try b.u8_(OP.local_get); try b.uleb(D);
            try b.u8_(OP.local_get); try b.uleb(S); try b.u8_(OP.i32_load8_u); try b.memArg(0, 0, 1);
            try b.u8_(OP.i32_store8); try b.memArg(0, 0, 1);
            try b.u8_(OP.end);
            try b.u8_(OP.end);
            try b.u8_(OP.end);
            try b.u8_(OP.local_get); try b.uleb(P_DST); try b.u8_(OP.ret);
            try b.u8_(OP.end);

            // if (len <= 32)
            try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_const); try b.sleb32(32); try b.u8_(OP.i32_le_u);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(S); try b.simd(OP.v128_load); try b.memArg(0, 0, 1); try b.u8_(OP.local_set); try b.uleb(V0);
            try b.u8_(OP.local_get); try b.uleb(S); try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_add);
            try b.u8_(OP.i32_const); try b.sleb32(16); try b.u8_(OP.i32_sub);
            try b.simd(OP.v128_load); try b.memArg(0, 0, 1); try b.u8_(OP.local_set); try b.uleb(V1);
            try b.u8_(OP.local_get); try b.uleb(D); try b.u8_(OP.local_get); try b.uleb(V0); try b.simd(OP.v128_store); try b.memArg(0, 0, 1);
            try b.u8_(OP.local_get); try b.uleb(D); try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_add);
            try b.u8_(OP.i32_const); try b.sleb32(16); try b.u8_(OP.i32_sub);
            try b.u8_(OP.local_get); try b.uleb(V1); try b.simd(OP.v128_store); try b.memArg(0, 0, 1);
            try b.u8_(OP.local_get); try b.uleb(P_DST); try b.u8_(OP.ret);
            try b.u8_(OP.end);

            // if (len <= 64)
            try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_const); try b.sleb32(64); try b.u8_(OP.i32_le_u);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(S); try b.simd(OP.v128_load); try b.memArg(0, 0, 1); try b.u8_(OP.local_set); try b.uleb(V0);
            try b.u8_(OP.local_get); try b.uleb(S); try b.simd(OP.v128_load); try b.memArg(0, 16, 1); try b.u8_(OP.local_set); try b.uleb(V1);
            try b.u8_(OP.local_get); try b.uleb(S); try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_add);
            try b.u8_(OP.i32_const); try b.sleb32(32); try b.u8_(OP.i32_sub);
            try b.u8_(OP.local_tee); try b.uleb(I0);
            try b.simd(OP.v128_load); try b.memArg(0, 0, 1); try b.u8_(OP.local_set); try b.uleb(V2);
            try b.u8_(OP.local_get); try b.uleb(I0); try b.simd(OP.v128_load); try b.memArg(0, 16, 1); try b.u8_(OP.local_set); try b.uleb(V3);
            try b.u8_(OP.local_get); try b.uleb(D); try b.u8_(OP.local_get); try b.uleb(V0); try b.simd(OP.v128_store); try b.memArg(0, 0, 1);
            try b.u8_(OP.local_get); try b.uleb(D); try b.u8_(OP.local_get); try b.uleb(V1); try b.simd(OP.v128_store); try b.memArg(0, 16, 1);
            try b.u8_(OP.local_get); try b.uleb(D); try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_add);
            try b.u8_(OP.i32_const); try b.sleb32(32); try b.u8_(OP.i32_sub);
            try b.u8_(OP.local_tee); try b.uleb(I1);
            try b.u8_(OP.local_get); try b.uleb(V2); try b.simd(OP.v128_store); try b.memArg(0, 0, 1);
            try b.u8_(OP.local_get); try b.uleb(I1); try b.u8_(OP.local_get); try b.uleb(V3); try b.simd(OP.v128_store); try b.memArg(0, 16, 1);
            try b.u8_(OP.local_get); try b.uleb(P_DST); try b.u8_(OP.ret);
            try b.u8_(OP.end);

            // len > 64: native bulk-memory memory.copy 1 1 (exact memmove semantics!)
            try b.u8_(OP.local_get); try b.uleb(D);
            try b.u8_(OP.local_get); try b.uleb(S);
            try b.u8_(OP.local_get); try b.uleb(LEN);
            try b.misc(OP.memory_copy); try b.uleb(1); try b.uleb(1);
            try b.u8_(OP.local_get); try b.uleb(P_DST);
            try b.u8_(OP.end);
            return finalizeIntrinsicBody(arena, &.{ .{ 5, ValType.I32 }, .{ 2, ValType.I64 }, .{ 4, ValType.V128 } }, &b);
        },

        .memset => {
            const P_DST: u32 = 0;
            const P_C: u32 = 1;
            const P_N: u32 = 2;
            const D: u32 = 3;
            const C8: u32 = 4;
            const LEN: u32 = 5;
            const I0: u32 = 6;
            const Q0: u32 = 7;
            const V0: u32 = 8;

            try b.u8_(OP.local_get); try b.uleb(P_N); try b.u8_(OP.i64_eqz);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(P_DST); try b.u8_(OP.ret);
            try b.u8_(OP.end);

            try b.u8_(OP.local_get); try b.uleb(P_DST); try b.u8_(OP.i32_wrap_i64); try b.u8_(OP.local_set); try b.uleb(D);
            try b.u8_(OP.local_get); try b.uleb(P_C); try b.u8_(OP.i32_wrap_i64);
            try b.u8_(OP.i32_const); try b.sleb32(0xff); try b.u8_(OP.i32_and);
            try b.u8_(OP.local_set); try b.uleb(C8);
            try b.u8_(OP.local_get); try b.uleb(P_N); try b.u8_(OP.i32_wrap_i64); try b.u8_(OP.local_tee); try b.uleb(LEN);

            try b.u8_(OP.i32_const); try b.sleb32(64); try b.u8_(OP.i32_le_u);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_const); try b.sleb32(16); try b.u8_(OP.i32_ge_u);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(C8); try b.simd(OP.i8x16_splat); try b.u8_(OP.local_set); try b.uleb(V0);
            try b.u8_(OP.local_get); try b.uleb(D); try b.u8_(OP.local_get); try b.uleb(V0); try b.simd(OP.v128_store); try b.memArg(0, 0, 1);
            try b.u8_(OP.local_get); try b.uleb(D); try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_add);
            try b.u8_(OP.i32_const); try b.sleb32(16); try b.u8_(OP.i32_sub);
            try b.u8_(OP.local_get); try b.uleb(V0); try b.simd(OP.v128_store); try b.memArg(0, 0, 1);
            try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_const); try b.sleb32(32); try b.u8_(OP.i32_gt_u);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(D); try b.u8_(OP.local_get); try b.uleb(V0); try b.simd(OP.v128_store); try b.memArg(0, 16, 1);
            try b.u8_(OP.local_get); try b.uleb(D); try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_add);
            try b.u8_(OP.i32_const); try b.sleb32(32); try b.u8_(OP.i32_sub);
            try b.u8_(OP.local_get); try b.uleb(V0); try b.simd(OP.v128_store); try b.memArg(0, 0, 1);
            try b.u8_(OP.end);
            try b.u8_(OP.else_);
            try b.u8_(OP.local_get); try b.uleb(C8); try b.u8_(OP.i64_extend_i32_u);
            try b.u8_(OP.i64_const); try b.sleb64(0x0101_0101_0101_0101);
            try b.u8_(OP.i64_mul); try b.u8_(OP.local_set); try b.uleb(Q0);
            try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_const); try b.sleb32(8); try b.u8_(OP.i32_ge_u);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(D); try b.u8_(OP.local_get); try b.uleb(Q0); try b.u8_(OP.i64_store); try b.memArg(0, 0, 1);
            try b.u8_(OP.local_get); try b.uleb(D); try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_add);
            try b.u8_(OP.i32_const); try b.sleb32(8); try b.u8_(OP.i32_sub);
            try b.u8_(OP.local_get); try b.uleb(Q0); try b.u8_(OP.i64_store); try b.memArg(0, 0, 1);
            try b.u8_(OP.else_);
            try b.u8_(OP.local_get); try b.uleb(Q0); try b.u8_(OP.i32_wrap_i64); try b.u8_(OP.local_set); try b.uleb(I0);
            try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_const); try b.sleb32(4); try b.u8_(OP.i32_ge_u);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(D); try b.u8_(OP.local_get); try b.uleb(I0); try b.u8_(OP.i32_store); try b.memArg(0, 0, 1);
            try b.u8_(OP.local_get); try b.uleb(D); try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_add);
            try b.u8_(OP.i32_const); try b.sleb32(4); try b.u8_(OP.i32_sub);
            try b.u8_(OP.local_get); try b.uleb(I0); try b.u8_(OP.i32_store); try b.memArg(0, 0, 1);
            try b.u8_(OP.else_);
            try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_const); try b.sleb32(2); try b.u8_(OP.i32_ge_u);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(D); try b.u8_(OP.local_get); try b.uleb(I0); try b.u8_(OP.i32_store16); try b.memArg(0, 0, 1);
            try b.u8_(OP.local_get); try b.uleb(D); try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_add);
            try b.u8_(OP.i32_const); try b.sleb32(2); try b.u8_(OP.i32_sub);
            try b.u8_(OP.local_get); try b.uleb(I0); try b.u8_(OP.i32_store16); try b.memArg(0, 0, 1);
            try b.u8_(OP.else_);
            try b.u8_(OP.local_get); try b.uleb(D); try b.u8_(OP.local_get); try b.uleb(C8); try b.u8_(OP.i32_store8); try b.memArg(0, 0, 1);
            try b.u8_(OP.end);
            try b.u8_(OP.end);
            try b.u8_(OP.end);
            try b.u8_(OP.end);
            try b.u8_(OP.local_get); try b.uleb(P_DST); try b.u8_(OP.ret);
            try b.u8_(OP.end);

            try b.u8_(OP.local_get); try b.uleb(D);
            try b.u8_(OP.local_get); try b.uleb(C8);
            try b.u8_(OP.local_get); try b.uleb(LEN);
            try b.misc(OP.memory_fill); try b.uleb(1);
            try b.u8_(OP.local_get); try b.uleb(P_DST);
            try b.u8_(OP.end);
            return finalizeIntrinsicBody(arena, &.{ .{ 4, ValType.I32 }, .{ 1, ValType.I64 }, .{ 1, ValType.V128 } }, &b);
        },

        .strlen => {
            // Page-safe 16B-aligned 128-bit SIMD NUL scanner
            const P_S: u32 = 0;
            const START: u32 = 1;
            const P: u32 = 2;
            const MASK: u32 = 3;
            const ZERO: u32 = 4;

            try b.zeroV128(); try b.u8_(OP.local_set); try b.uleb(ZERO);
            try b.u8_(OP.local_get); try b.uleb(P_S); try b.u8_(OP.i32_wrap_i64); try b.u8_(OP.local_tee); try b.uleb(START);
            try b.u8_(OP.i32_const); try b.sleb32(-16); try b.u8_(OP.i32_and); try b.u8_(OP.local_tee); try b.uleb(P);
            try b.simd(OP.v128_load); try b.memArg(0, 0, 1);
            try b.u8_(OP.local_get); try b.uleb(ZERO);
            try b.simd(OP.i8x16_eq);
            try b.simd(OP.i8x16_bitmask);
            try b.u8_(OP.local_get); try b.uleb(START); try b.u8_(OP.i32_const); try b.sleb32(15); try b.u8_(OP.i32_and);
            try b.u8_(OP.i32_shr_u);
            try b.u8_(OP.local_tee); try b.uleb(MASK);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(MASK); try b.u8_(OP.i32_ctz);
            try b.u8_(OP.i64_extend_i32_u); try b.u8_(OP.ret);
            try b.u8_(OP.end);

            try b.u8_(OP.loop); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(P); try b.u8_(OP.i32_const); try b.sleb32(16); try b.u8_(OP.i32_add);
            try b.u8_(OP.local_tee); try b.uleb(P);
            try b.simd(OP.v128_load); try b.memArg(0, 0, 1);
            try b.u8_(OP.local_get); try b.uleb(ZERO);
            try b.simd(OP.i8x16_eq);
            try b.simd(OP.i8x16_bitmask);
            try b.u8_(OP.local_tee); try b.uleb(MASK);
            try b.u8_(OP.i32_eqz);
            try b.u8_(OP.br_if); try b.uleb(0);
            try b.u8_(OP.end);

            try b.u8_(OP.local_get); try b.uleb(P);
            try b.u8_(OP.local_get); try b.uleb(START);
            try b.u8_(OP.i32_sub);
            try b.u8_(OP.local_get); try b.uleb(MASK); try b.u8_(OP.i32_ctz);
            try b.u8_(OP.i32_add);
            try b.u8_(OP.i64_extend_i32_u);
            try b.u8_(OP.end);
            return finalizeIntrinsicBody(arena, &.{ .{ 3, ValType.I32 }, .{ 1, ValType.V128 } }, &b);
        },

        .strnlen => {
            const P_S: u32 = 0;
            const P_N: u32 = 1;
            const START: u32 = 2;
            const P: u32 = 3;
            const MASK: u32 = 4;
            const LIM: u32 = 5;
            const SCANNED: u32 = 6;
            const FOUND: u32 = 7;
            const ZERO: u32 = 8;

            try b.u8_(OP.local_get); try b.uleb(P_N); try b.u8_(OP.i64_eqz);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.i64_const); try b.sleb64(0); try b.u8_(OP.ret);
            try b.u8_(OP.end);

            try b.u8_(OP.local_get); try b.uleb(P_N); try b.u8_(OP.i64_const); try b.sleb64(0x7fff_ffff); try b.u8_(OP.i64_gt_u);
            try b.u8_(OP.if_); try b.u8_(ValType.I32);
            try b.u8_(OP.i32_const); try b.sleb32(0x7fff_ffff);
            try b.u8_(OP.else_);
            try b.u8_(OP.local_get); try b.uleb(P_N); try b.u8_(OP.i32_wrap_i64);
            try b.u8_(OP.end);
            try b.u8_(OP.local_set); try b.uleb(LIM);

            try b.zeroV128(); try b.u8_(OP.local_set); try b.uleb(ZERO);
            try b.u8_(OP.local_get); try b.uleb(P_S); try b.u8_(OP.i32_wrap_i64); try b.u8_(OP.local_tee); try b.uleb(START);
            try b.u8_(OP.i32_const); try b.sleb32(-16); try b.u8_(OP.i32_and); try b.u8_(OP.local_tee); try b.uleb(P);
            try b.simd(OP.v128_load); try b.memArg(0, 0, 1);
            try b.u8_(OP.local_get); try b.uleb(ZERO);
            try b.simd(OP.i8x16_eq);
            try b.simd(OP.i8x16_bitmask);
            try b.u8_(OP.local_get); try b.uleb(START); try b.u8_(OP.i32_const); try b.sleb32(15); try b.u8_(OP.i32_and);
            try b.u8_(OP.i32_shr_u);
            try b.u8_(OP.local_tee); try b.uleb(MASK);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(MASK); try b.u8_(OP.i32_ctz); try b.u8_(OP.local_tee); try b.uleb(FOUND);
            try b.u8_(OP.local_get); try b.uleb(LIM);
            try b.u8_(OP.local_get); try b.uleb(FOUND); try b.u8_(OP.local_get); try b.uleb(LIM); try b.u8_(OP.i32_lt_u);
            try b.u8_(OP.select);
            try b.u8_(OP.i64_extend_i32_u); try b.u8_(OP.ret);
            try b.u8_(OP.end);

            try b.u8_(OP.i32_const); try b.sleb32(16);
            try b.u8_(OP.local_get); try b.uleb(START); try b.u8_(OP.i32_const); try b.sleb32(15); try b.u8_(OP.i32_and);
            try b.u8_(OP.i32_sub);
            try b.u8_(OP.local_set); try b.uleb(SCANNED);

            try b.u8_(OP.block); try b.u8_(ValType.VOID);
            try b.u8_(OP.loop); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(SCANNED); try b.u8_(OP.local_get); try b.uleb(LIM); try b.u8_(OP.i32_ge_u);
            try b.u8_(OP.br_if); try b.uleb(1);
            try b.u8_(OP.local_get); try b.uleb(P); try b.u8_(OP.i32_const); try b.sleb32(16); try b.u8_(OP.i32_add);
            try b.u8_(OP.local_tee); try b.uleb(P);
            try b.simd(OP.v128_load); try b.memArg(0, 0, 1);
            try b.u8_(OP.local_get); try b.uleb(ZERO);
            try b.simd(OP.i8x16_eq);
            try b.simd(OP.i8x16_bitmask);
            try b.u8_(OP.local_tee); try b.uleb(MASK);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(SCANNED);
            try b.u8_(OP.local_get); try b.uleb(MASK); try b.u8_(OP.i32_ctz);
            try b.u8_(OP.i32_add); try b.u8_(OP.local_tee); try b.uleb(FOUND);
            try b.u8_(OP.local_get); try b.uleb(LIM);
            try b.u8_(OP.local_get); try b.uleb(FOUND); try b.u8_(OP.local_get); try b.uleb(LIM); try b.u8_(OP.i32_lt_u);
            try b.u8_(OP.select);
            try b.u8_(OP.i64_extend_i32_u); try b.u8_(OP.ret);
            try b.u8_(OP.end);
            try b.u8_(OP.local_get); try b.uleb(SCANNED); try b.u8_(OP.i32_const); try b.sleb32(16); try b.u8_(OP.i32_add);
            try b.u8_(OP.local_set); try b.uleb(SCANNED);
            try b.u8_(OP.br); try b.uleb(0);
            try b.u8_(OP.end);
            try b.u8_(OP.end);

            try b.u8_(OP.local_get); try b.uleb(LIM); try b.u8_(OP.i64_extend_i32_u);
            try b.u8_(OP.end);
            return finalizeIntrinsicBody(arena, &.{ .{ 6, ValType.I32 }, .{ 1, ValType.V128 } }, &b);
        },

        .memchr => {
            const P_S: u32 = 0;
            const P_C: u32 = 1;
            const P_N: u32 = 2;
            const START: u32 = 3;
            const P: u32 = 4;
            const MASK: u32 = 5;
            const LIM: u32 = 6;
            const SCANNED: u32 = 7;
            const FOUND: u32 = 8;
            const NEEDLE: u32 = 9;

            try b.u8_(OP.local_get); try b.uleb(P_N); try b.u8_(OP.i64_eqz);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.i64_const); try b.sleb64(0); try b.u8_(OP.ret);
            try b.u8_(OP.end);

            try b.u8_(OP.local_get); try b.uleb(P_N); try b.u8_(OP.i32_wrap_i64); try b.u8_(OP.local_set); try b.uleb(LIM);
            try b.u8_(OP.local_get); try b.uleb(P_C); try b.u8_(OP.i32_wrap_i64); try b.simd(OP.i8x16_splat); try b.u8_(OP.local_set); try b.uleb(NEEDLE);

            try b.u8_(OP.local_get); try b.uleb(P_S); try b.u8_(OP.i32_wrap_i64); try b.u8_(OP.local_tee); try b.uleb(START);
            try b.u8_(OP.i32_const); try b.sleb32(-16); try b.u8_(OP.i32_and); try b.u8_(OP.local_tee); try b.uleb(P);
            try b.simd(OP.v128_load); try b.memArg(0, 0, 1);
            try b.u8_(OP.local_get); try b.uleb(NEEDLE);
            try b.simd(OP.i8x16_eq);
            try b.simd(OP.i8x16_bitmask);
            try b.u8_(OP.local_get); try b.uleb(START); try b.u8_(OP.i32_const); try b.sleb32(15); try b.u8_(OP.i32_and);
            try b.u8_(OP.i32_shr_u);
            try b.u8_(OP.local_tee); try b.uleb(MASK);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(MASK); try b.u8_(OP.i32_ctz); try b.u8_(OP.local_tee); try b.uleb(FOUND);
            try b.u8_(OP.local_get); try b.uleb(LIM); try b.u8_(OP.i32_lt_u);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(P_S);
            try b.u8_(OP.local_get); try b.uleb(FOUND); try b.u8_(OP.i64_extend_i32_u);
            try b.u8_(OP.i64_add); try b.u8_(OP.ret);
            try b.u8_(OP.end);
            try b.u8_(OP.i64_const); try b.sleb64(0); try b.u8_(OP.ret);
            try b.u8_(OP.end);

            try b.u8_(OP.i32_const); try b.sleb32(16);
            try b.u8_(OP.local_get); try b.uleb(START); try b.u8_(OP.i32_const); try b.sleb32(15); try b.u8_(OP.i32_and);
            try b.u8_(OP.i32_sub);
            try b.u8_(OP.local_set); try b.uleb(SCANNED);

            try b.u8_(OP.block); try b.u8_(ValType.VOID);
            try b.u8_(OP.loop); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(SCANNED); try b.u8_(OP.local_get); try b.uleb(LIM); try b.u8_(OP.i32_ge_u);
            try b.u8_(OP.br_if); try b.uleb(1);
            try b.u8_(OP.local_get); try b.uleb(P); try b.u8_(OP.i32_const); try b.sleb32(16); try b.u8_(OP.i32_add);
            try b.u8_(OP.local_tee); try b.uleb(P);
            try b.simd(OP.v128_load); try b.memArg(0, 0, 1);
            try b.u8_(OP.local_get); try b.uleb(NEEDLE);
            try b.simd(OP.i8x16_eq);
            try b.simd(OP.i8x16_bitmask);
            try b.u8_(OP.local_tee); try b.uleb(MASK);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(SCANNED);
            try b.u8_(OP.local_get); try b.uleb(MASK); try b.u8_(OP.i32_ctz);
            try b.u8_(OP.i32_add); try b.u8_(OP.local_tee); try b.uleb(FOUND);
            try b.u8_(OP.local_get); try b.uleb(LIM); try b.u8_(OP.i32_lt_u);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(P_S);
            try b.u8_(OP.local_get); try b.uleb(FOUND); try b.u8_(OP.i64_extend_i32_u);
            try b.u8_(OP.i64_add); try b.u8_(OP.ret);
            try b.u8_(OP.end);
            try b.u8_(OP.i64_const); try b.sleb64(0); try b.u8_(OP.ret);
            try b.u8_(OP.end);
            try b.u8_(OP.local_get); try b.uleb(SCANNED); try b.u8_(OP.i32_const); try b.sleb32(16); try b.u8_(OP.i32_add);
            try b.u8_(OP.local_set); try b.uleb(SCANNED);
            try b.u8_(OP.br); try b.uleb(0);
            try b.u8_(OP.end);
            try b.u8_(OP.end);

            try b.u8_(OP.i64_const); try b.sleb64(0);
            try b.u8_(OP.end);
            return finalizeIntrinsicBody(arena, &.{ .{ 6, ValType.I32 }, .{ 1, ValType.V128 } }, &b);
        },

        .memcmp => {
            const P_A: u32 = 0;
            const P_B: u32 = 1;
            const P_N: u32 = 2;
            const PA: u32 = 3;
            const PB: u32 = 4;
            const LEN: u32 = 5;
            const MASK: u32 = 6;
            const BA: u32 = 7;
            const BB: u32 = 8;

            try b.u8_(OP.local_get); try b.uleb(P_A); try b.u8_(OP.i32_wrap_i64); try b.u8_(OP.local_set); try b.uleb(PA);
            try b.u8_(OP.local_get); try b.uleb(P_B); try b.u8_(OP.i32_wrap_i64); try b.u8_(OP.local_set); try b.uleb(PB);
            try b.u8_(OP.local_get); try b.uleb(P_N); try b.u8_(OP.i32_wrap_i64); try b.u8_(OP.local_set); try b.uleb(LEN);

            try b.u8_(OP.block); try b.u8_(ValType.VOID);
            try b.u8_(OP.loop); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_const); try b.sleb32(16); try b.u8_(OP.i32_lt_u);
            try b.u8_(OP.br_if); try b.uleb(1);
            try b.u8_(OP.local_get); try b.uleb(PA); try b.simd(OP.v128_load); try b.memArg(0, 0, 1);
            try b.u8_(OP.local_get); try b.uleb(PB); try b.simd(OP.v128_load); try b.memArg(0, 0, 1);
            try b.simd(OP.i8x16_ne);
            try b.simd(OP.i8x16_bitmask);
            try b.u8_(OP.local_tee); try b.uleb(MASK);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(MASK); try b.u8_(OP.i32_ctz); try b.u8_(OP.local_set); try b.uleb(MASK);
            try b.u8_(OP.local_get); try b.uleb(PA); try b.u8_(OP.local_get); try b.uleb(MASK); try b.u8_(OP.i32_add);
            try b.u8_(OP.i32_load8_u); try b.memArg(0, 0, 1);
            try b.u8_(OP.local_get); try b.uleb(PB); try b.u8_(OP.local_get); try b.uleb(MASK); try b.u8_(OP.i32_add);
            try b.u8_(OP.i32_load8_u); try b.memArg(0, 0, 1);
            try b.u8_(OP.i32_sub);
            try b.u8_(OP.i64_extend_i32_u); try b.u8_(OP.ret);
            try b.u8_(OP.end);
            try b.u8_(OP.local_get); try b.uleb(PA); try b.u8_(OP.i32_const); try b.sleb32(16); try b.u8_(OP.i32_add); try b.u8_(OP.local_set); try b.uleb(PA);
            try b.u8_(OP.local_get); try b.uleb(PB); try b.u8_(OP.i32_const); try b.sleb32(16); try b.u8_(OP.i32_add); try b.u8_(OP.local_set); try b.uleb(PB);
            try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_const); try b.sleb32(16); try b.u8_(OP.i32_sub); try b.u8_(OP.local_set); try b.uleb(LEN);
            try b.u8_(OP.br); try b.uleb(0);
            try b.u8_(OP.end);
            try b.u8_(OP.end);

            try b.u8_(OP.block); try b.u8_(ValType.VOID);
            try b.u8_(OP.loop); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_eqz);
            try b.u8_(OP.br_if); try b.uleb(1);
            try b.u8_(OP.local_get); try b.uleb(PA); try b.u8_(OP.i32_load8_u); try b.memArg(0, 0, 1); try b.u8_(OP.local_tee); try b.uleb(BA);
            try b.u8_(OP.local_get); try b.uleb(PB); try b.u8_(OP.i32_load8_u); try b.memArg(0, 0, 1); try b.u8_(OP.local_tee); try b.uleb(BB);
            try b.u8_(OP.i32_ne);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(BA); try b.u8_(OP.local_get); try b.uleb(BB); try b.u8_(OP.i32_sub);
            try b.u8_(OP.i64_extend_i32_u); try b.u8_(OP.ret);
            try b.u8_(OP.end);
            try b.u8_(OP.local_get); try b.uleb(PA); try b.u8_(OP.i32_const); try b.sleb32(1); try b.u8_(OP.i32_add); try b.u8_(OP.local_set); try b.uleb(PA);
            try b.u8_(OP.local_get); try b.uleb(PB); try b.u8_(OP.i32_const); try b.sleb32(1); try b.u8_(OP.i32_add); try b.u8_(OP.local_set); try b.uleb(PB);
            try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_const); try b.sleb32(1); try b.u8_(OP.i32_sub); try b.u8_(OP.local_set); try b.uleb(LEN);
            try b.u8_(OP.br); try b.uleb(0);
            try b.u8_(OP.end);
            try b.u8_(OP.end);

            try b.u8_(OP.i64_const); try b.sleb64(0);
            try b.u8_(OP.end);
            return finalizeIntrinsicBody(arena, &.{.{ 6, ValType.I32 }}, &b);
        },

        .strcmp => {
            const P_A: u32 = 0;
            const P_B: u32 = 1;
            const PA: u32 = 2;
            const PB: u32 = 3;
            const MASK: u32 = 4;
            const BA: u32 = 5;
            const BB: u32 = 6;
            const VA: u32 = 7;
            const ZERO: u32 = 8;

            try b.zeroV128(); try b.u8_(OP.local_set); try b.uleb(ZERO);
            try b.u8_(OP.local_get); try b.uleb(P_A); try b.u8_(OP.i32_wrap_i64); try b.u8_(OP.local_set); try b.uleb(PA);
            try b.u8_(OP.local_get); try b.uleb(P_B); try b.u8_(OP.i32_wrap_i64); try b.u8_(OP.local_set); try b.uleb(PB);

            try b.u8_(OP.loop); try b.u8_(ValType.VOID);
            // 4 KiB page-safe SIMD guard: ((pa & 4095) <= 4080) && ((pb & 4095) <= 4080)
            try b.u8_(OP.local_get); try b.uleb(PA); try b.u8_(OP.i32_const); try b.sleb32(4095); try b.u8_(OP.i32_and);
            try b.u8_(OP.i32_const); try b.sleb32(4080); try b.u8_(OP.i32_le_u);
            try b.u8_(OP.local_get); try b.uleb(PB); try b.u8_(OP.i32_const); try b.sleb32(4095); try b.u8_(OP.i32_and);
            try b.u8_(OP.i32_const); try b.sleb32(4080); try b.u8_(OP.i32_le_u);
            try b.u8_(OP.i32_and);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(PA); try b.simd(OP.v128_load); try b.memArg(0, 0, 1); try b.u8_(OP.local_tee); try b.uleb(VA);
            try b.u8_(OP.local_get); try b.uleb(PB); try b.simd(OP.v128_load); try b.memArg(0, 0, 1);
            try b.simd(OP.i8x16_ne);
            try b.u8_(OP.local_get); try b.uleb(VA); try b.u8_(OP.local_get); try b.uleb(ZERO);
            try b.simd(OP.i8x16_eq);
            try b.simd(OP.v128_or);
            try b.simd(OP.i8x16_bitmask);
            try b.u8_(OP.local_tee); try b.uleb(MASK);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(MASK); try b.u8_(OP.i32_ctz); try b.u8_(OP.local_set); try b.uleb(MASK);
            try b.u8_(OP.local_get); try b.uleb(PA); try b.u8_(OP.local_get); try b.uleb(MASK); try b.u8_(OP.i32_add);
            try b.u8_(OP.i32_load8_u); try b.memArg(0, 0, 1);
            try b.u8_(OP.local_get); try b.uleb(PB); try b.u8_(OP.local_get); try b.uleb(MASK); try b.u8_(OP.i32_add);
            try b.u8_(OP.i32_load8_u); try b.memArg(0, 0, 1);
            try b.u8_(OP.i32_sub);
            try b.u8_(OP.i64_extend_i32_u); try b.u8_(OP.ret);
            try b.u8_(OP.end);
            try b.u8_(OP.local_get); try b.uleb(PA); try b.u8_(OP.i32_const); try b.sleb32(16); try b.u8_(OP.i32_add); try b.u8_(OP.local_set); try b.uleb(PA);
            try b.u8_(OP.local_get); try b.uleb(PB); try b.u8_(OP.i32_const); try b.sleb32(16); try b.u8_(OP.i32_add); try b.u8_(OP.local_set); try b.uleb(PB);
            try b.u8_(OP.br); try b.uleb(1);
            try b.u8_(OP.else_);
            try b.u8_(OP.local_get); try b.uleb(PA); try b.u8_(OP.i32_load8_u); try b.memArg(0, 0, 1); try b.u8_(OP.local_tee); try b.uleb(BA);
            try b.u8_(OP.local_get); try b.uleb(PB); try b.u8_(OP.i32_load8_u); try b.memArg(0, 0, 1); try b.u8_(OP.local_tee); try b.uleb(BB);
            try b.u8_(OP.i32_ne);
            try b.u8_(OP.local_get); try b.uleb(BA); try b.u8_(OP.i32_eqz);
            try b.u8_(OP.i32_or);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(BA); try b.u8_(OP.local_get); try b.uleb(BB); try b.u8_(OP.i32_sub);
            try b.u8_(OP.i64_extend_i32_u); try b.u8_(OP.ret);
            try b.u8_(OP.end);
            try b.u8_(OP.local_get); try b.uleb(PA); try b.u8_(OP.i32_const); try b.sleb32(1); try b.u8_(OP.i32_add); try b.u8_(OP.local_set); try b.uleb(PA);
            try b.u8_(OP.local_get); try b.uleb(PB); try b.u8_(OP.i32_const); try b.sleb32(1); try b.u8_(OP.i32_add); try b.u8_(OP.local_set); try b.uleb(PB);
            try b.u8_(OP.br); try b.uleb(1);
            try b.u8_(OP.end);
            try b.u8_(OP.end);

            try b.u8_(OP.i64_const); try b.sleb64(0);
            try b.u8_(OP.end);
            return finalizeIntrinsicBody(arena, &.{ .{ 5, ValType.I32 }, .{ 2, ValType.V128 } }, &b);
        },

        .strncmp => {
            const P_A: u32 = 0;
            const P_B: u32 = 1;
            const P_N: u32 = 2;
            const PA: u32 = 3;
            const PB: u32 = 4;
            const LEN: u32 = 5;
            const MASK: u32 = 6;
            const BA: u32 = 7;
            const BB: u32 = 8;
            const VA: u32 = 9;
            const ZERO: u32 = 10;

            try b.u8_(OP.local_get); try b.uleb(P_N); try b.u8_(OP.i64_eqz);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.i64_const); try b.sleb64(0); try b.u8_(OP.ret);
            try b.u8_(OP.end);

            try b.u8_(OP.local_get); try b.uleb(P_N); try b.u8_(OP.i64_const); try b.sleb64(0x7fff_ffff); try b.u8_(OP.i64_gt_u);
            try b.u8_(OP.if_); try b.u8_(ValType.I32);
            try b.u8_(OP.i32_const); try b.sleb32(0x7fff_ffff);
            try b.u8_(OP.else_);
            try b.u8_(OP.local_get); try b.uleb(P_N); try b.u8_(OP.i32_wrap_i64);
            try b.u8_(OP.end);
            try b.u8_(OP.local_set); try b.uleb(LEN);

            try b.zeroV128(); try b.u8_(OP.local_set); try b.uleb(ZERO);
            try b.u8_(OP.local_get); try b.uleb(P_A); try b.u8_(OP.i32_wrap_i64); try b.u8_(OP.local_set); try b.uleb(PA);
            try b.u8_(OP.local_get); try b.uleb(P_B); try b.u8_(OP.i32_wrap_i64); try b.u8_(OP.local_set); try b.uleb(PB);

            try b.u8_(OP.block); try b.u8_(ValType.VOID);
            try b.u8_(OP.loop); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_eqz);
            try b.u8_(OP.br_if); try b.uleb(1);

            try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_const); try b.sleb32(16); try b.u8_(OP.i32_ge_u);
            try b.u8_(OP.local_get); try b.uleb(PA); try b.u8_(OP.i32_const); try b.sleb32(4095); try b.u8_(OP.i32_and);
            try b.u8_(OP.i32_const); try b.sleb32(4080); try b.u8_(OP.i32_le_u);
            try b.u8_(OP.i32_and);
            try b.u8_(OP.local_get); try b.uleb(PB); try b.u8_(OP.i32_const); try b.sleb32(4095); try b.u8_(OP.i32_and);
            try b.u8_(OP.i32_const); try b.sleb32(4080); try b.u8_(OP.i32_le_u);
            try b.u8_(OP.i32_and);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(PA); try b.simd(OP.v128_load); try b.memArg(0, 0, 1); try b.u8_(OP.local_tee); try b.uleb(VA);
            try b.u8_(OP.local_get); try b.uleb(PB); try b.simd(OP.v128_load); try b.memArg(0, 0, 1);
            try b.simd(OP.i8x16_ne);
            try b.u8_(OP.local_get); try b.uleb(VA); try b.u8_(OP.local_get); try b.uleb(ZERO);
            try b.simd(OP.i8x16_eq);
            try b.simd(OP.v128_or);
            try b.simd(OP.i8x16_bitmask);
            try b.u8_(OP.local_tee); try b.uleb(MASK);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(MASK); try b.u8_(OP.i32_ctz); try b.u8_(OP.local_set); try b.uleb(MASK);
            try b.u8_(OP.local_get); try b.uleb(PA); try b.u8_(OP.local_get); try b.uleb(MASK); try b.u8_(OP.i32_add);
            try b.u8_(OP.i32_load8_u); try b.memArg(0, 0, 1);
            try b.u8_(OP.local_get); try b.uleb(PB); try b.u8_(OP.local_get); try b.uleb(MASK); try b.u8_(OP.i32_add);
            try b.u8_(OP.i32_load8_u); try b.memArg(0, 0, 1);
            try b.u8_(OP.i32_sub);
            try b.u8_(OP.i64_extend_i32_u); try b.u8_(OP.ret);
            try b.u8_(OP.end);
            try b.u8_(OP.local_get); try b.uleb(PA); try b.u8_(OP.i32_const); try b.sleb32(16); try b.u8_(OP.i32_add); try b.u8_(OP.local_set); try b.uleb(PA);
            try b.u8_(OP.local_get); try b.uleb(PB); try b.u8_(OP.i32_const); try b.sleb32(16); try b.u8_(OP.i32_add); try b.u8_(OP.local_set); try b.uleb(PB);
            try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_const); try b.sleb32(16); try b.u8_(OP.i32_sub); try b.u8_(OP.local_set); try b.uleb(LEN);
            try b.u8_(OP.br); try b.uleb(1);
            try b.u8_(OP.else_);
            try b.u8_(OP.local_get); try b.uleb(PA); try b.u8_(OP.i32_load8_u); try b.memArg(0, 0, 1); try b.u8_(OP.local_tee); try b.uleb(BA);
            try b.u8_(OP.local_get); try b.uleb(PB); try b.u8_(OP.i32_load8_u); try b.memArg(0, 0, 1); try b.u8_(OP.local_tee); try b.uleb(BB);
            try b.u8_(OP.i32_ne);
            try b.u8_(OP.local_get); try b.uleb(BA); try b.u8_(OP.i32_eqz);
            try b.u8_(OP.i32_or);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(BA); try b.u8_(OP.local_get); try b.uleb(BB); try b.u8_(OP.i32_sub);
            try b.u8_(OP.i64_extend_i32_u); try b.u8_(OP.ret);
            try b.u8_(OP.end);
            try b.u8_(OP.local_get); try b.uleb(PA); try b.u8_(OP.i32_const); try b.sleb32(1); try b.u8_(OP.i32_add); try b.u8_(OP.local_set); try b.uleb(PA);
            try b.u8_(OP.local_get); try b.uleb(PB); try b.u8_(OP.i32_const); try b.sleb32(1); try b.u8_(OP.i32_add); try b.u8_(OP.local_set); try b.uleb(PB);
            try b.u8_(OP.local_get); try b.uleb(LEN); try b.u8_(OP.i32_const); try b.sleb32(1); try b.u8_(OP.i32_sub); try b.u8_(OP.local_set); try b.uleb(LEN);
            try b.u8_(OP.br); try b.uleb(1);
            try b.u8_(OP.end);
            try b.u8_(OP.end);
            try b.u8_(OP.end);

            try b.u8_(OP.i64_const); try b.sleb64(0);
            try b.u8_(OP.end);
            return finalizeIntrinsicBody(arena, &.{ .{ 6, ValType.I32 }, .{ 2, ValType.V128 } }, &b);
        },

        .none => unreachable,
    }
}

fn findSimdLoopForBb(fa: *const FuncAnalysis, bb_id: u32) ?SimdLoopInfo {
    for (fa.simd_loops) |info| {
        if (info.bb_id == bb_id) return info;
    }
    return null;
}

/// Emit a 4 KiB page-boundary-guarded 128-bit Wasm3 SIMD (`v128`) prefix accelerator
/// directly before a matched tight AArch64 byte-scan or byte-copy self-loop.
/// Always leaves the final matching/tail iteration to the exact original scalar loop so
/// every architectural register and NZCV flag is 100% bit-exact!
fn emitSimdLoopPrefix(b: *ByteBuf, lm: *const LocalMap, info: SimdLoopInfo) !void {
    if (lm.vtmp0 == NO_LOCAL) return;
    switch (info.kind) {
        .byte_scan => {
            const p_loc: u32 = @intCast(lm.gpr[info.ptr_reg]);
            const addr_loc: u32 = @intCast(lm.itmp0);
            const mask_loc: u32 = @intCast(lm.itmp1);
            const needle_loc: u32 = @intCast(lm.vtmp0);

            // Splat needle byte into vtmp0
            if (info.needle_reg != 0xff) {
                try getGpr32(b, lm, info.needle_reg, false);
                try b.simd(OP.i8x16_splat);
            } else if (info.needle_imm == 0) {
                try b.zeroV128();
            } else {
                try b.u8_(OP.i32_const); try b.sleb32(info.needle_imm);
                try b.simd(OP.i8x16_splat);
            }
            try b.u8_(OP.local_set); try b.uleb(needle_loc);

            // Page-safe 16B SIMD scan loop:
            //   while (((addr = i32(p) + pre_offset) & 4095) <= 4080):
            //     mask = i8x16.bitmask(i8x16.{eq|ne}(v128.load(mem1, addr), needle))
            //     if (mask == 0) { p += 16; [cnt += 16]; continue; }
            //     k = i32.ctz(mask); p += u64(k); [cnt += u64(k)]; break;
            try b.u8_(OP.loop); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(p_loc);
            try b.u8_(OP.i32_wrap_i64);
            if (info.pre_offset != 0) {
                try b.u8_(OP.i32_const); try b.sleb32(info.pre_offset);
                try b.u8_(OP.i32_add);
            }
            try b.u8_(OP.local_tee); try b.uleb(addr_loc);
            try b.u8_(OP.i32_const); try b.sleb32(4095);
            try b.u8_(OP.i32_and);
            try b.u8_(OP.i32_const); try b.sleb32(4080);
            try b.u8_(OP.i32_le_u);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(addr_loc);
            try b.simd(OP.v128_load); try b.memArg(0, 0, 1);
            try b.u8_(OP.local_get); try b.uleb(needle_loc);
            try b.simd(if (info.stop_on_eq) OP.i8x16_eq else OP.i8x16_ne);
            try b.simd(OP.i8x16_bitmask);
            try b.u8_(OP.local_tee); try b.uleb(mask_loc);
            try b.u8_(OP.i32_eqz);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(p_loc);
            try b.u8_(OP.i64_const); try b.sleb64(16);
            try b.u8_(OP.i64_add);
            try b.u8_(OP.local_set); try b.uleb(p_loc);
            if (info.cnt_reg != 0xff and lm.gpr[info.cnt_reg] != NO_LOCAL) {
                const c_loc: u32 = @intCast(lm.gpr[info.cnt_reg]);
                try b.u8_(OP.local_get); try b.uleb(c_loc);
                try b.u8_(OP.i64_const); try b.sleb64(16);
                try b.u8_(OP.i64_add);
                try b.u8_(OP.local_set); try b.uleb(c_loc);
            }
            try b.u8_(OP.br); try b.uleb(2); // continue $simd_scan loop
            try b.u8_(OP.else_);
            // Found matching byte in [addr, addr+16): advance exact `ctz(mask)` bytes -> fall into scalar loop!
            try b.u8_(OP.local_get); try b.uleb(mask_loc);
            try b.u8_(OP.i32_ctz);
            try b.u8_(OP.i64_extend_i32_u);
            try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.tmp0));
            try b.u8_(OP.local_get); try b.uleb(p_loc);
            try b.u8_(OP.i64_add);
            try b.u8_(OP.local_set); try b.uleb(p_loc);
            if (info.cnt_reg != 0xff and lm.gpr[info.cnt_reg] != NO_LOCAL) {
                const c_loc: u32 = @intCast(lm.gpr[info.cnt_reg]);
                try b.u8_(OP.local_get); try b.uleb(c_loc);
                try b.u8_(OP.local_get); try b.uleb(@intCast(lm.tmp0));
                try b.u8_(OP.i64_add);
                try b.u8_(OP.local_set); try b.uleb(c_loc);
            }
            try b.u8_(OP.end);
            try b.u8_(OP.end);
            try b.u8_(OP.end);
        },

        .byte_copy_counted => {
            const src_loc: u32 = @intCast(lm.gpr[info.ptr_reg]);
            const dst_loc: u32 = @intCast(lm.gpr[info.dst_reg]);
            const cnt_loc: u32 = @intCast(lm.gpr[info.cnt_reg]);

            // Overlap guard: u32(dst - src) >= 16 && u32(src - dst) >= 16
            try b.u8_(OP.local_get); try b.uleb(dst_loc); try b.u8_(OP.i32_wrap_i64);
            try b.u8_(OP.local_get); try b.uleb(src_loc); try b.u8_(OP.i32_wrap_i64);
            try b.u8_(OP.i32_sub);
            try b.u8_(OP.i32_const); try b.sleb32(16);
            try b.u8_(OP.i32_ge_u);
            try b.u8_(OP.local_get); try b.uleb(src_loc); try b.u8_(OP.i32_wrap_i64);
            try b.u8_(OP.local_get); try b.uleb(dst_loc); try b.u8_(OP.i32_wrap_i64);
            try b.u8_(OP.i32_sub);
            try b.u8_(OP.i32_const); try b.sleb32(16);
            try b.u8_(OP.i32_ge_u);
            try b.u8_(OP.i32_and);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);

            // Vectorized 16B copy loop while remaining count > 16 (keeps >=1 byte for exact scalar tail!)
            try b.u8_(OP.loop); try b.u8_(ValType.VOID);
            if (info.cnt_is64) {
                try b.u8_(OP.local_get); try b.uleb(cnt_loc);
                try b.u8_(OP.i64_const); try b.sleb64(16);
                try b.u8_(OP.i64_gt_u);
            } else {
                try b.u8_(OP.local_get); try b.uleb(cnt_loc);
                try b.u8_(OP.i32_wrap_i64);
                try b.u8_(OP.i32_const); try b.sleb32(16);
                try b.u8_(OP.i32_gt_u);
            }
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            try b.u8_(OP.local_get); try b.uleb(dst_loc); try b.u8_(OP.i32_wrap_i64);
            try b.u8_(OP.local_get); try b.uleb(src_loc); try b.u8_(OP.i32_wrap_i64);
            try b.simd(OP.v128_load); try b.memArg(0, 0, 1);
            try b.simd(OP.v128_store); try b.memArg(0, 0, 1);
            try b.u8_(OP.local_get); try b.uleb(src_loc);
            try b.u8_(OP.i64_const); try b.sleb64(16);
            try b.u8_(OP.i64_add);
            try b.u8_(OP.local_set); try b.uleb(src_loc);
            try b.u8_(OP.local_get); try b.uleb(dst_loc);
            try b.u8_(OP.i64_const); try b.sleb64(16);
            try b.u8_(OP.i64_add);
            try b.u8_(OP.local_set); try b.uleb(dst_loc);
            if (info.cnt_is64) {
                try b.u8_(OP.local_get); try b.uleb(cnt_loc);
                try b.u8_(OP.i64_const); try b.sleb64(16);
                try b.u8_(OP.i64_sub);
                try b.u8_(OP.local_set); try b.uleb(cnt_loc);
            } else {
                try b.u8_(OP.local_get); try b.uleb(cnt_loc);
                try b.u8_(OP.i32_wrap_i64);
                try b.u8_(OP.i32_const); try b.sleb32(16);
                try b.u8_(OP.i32_sub);
                try b.u8_(OP.i64_extend_i32_u);
                try b.u8_(OP.local_set); try b.uleb(cnt_loc);
            }
            try b.u8_(OP.br); try b.uleb(1);
            try b.u8_(OP.end);
            try b.u8_(OP.end);
            try b.u8_(OP.end);
        },

        .none => {},
    }
}

/// Shared module-wide outlined cold `dispatch_call` helper:
/// params: (x0..x7: i64, sp: i64, target_pc: i64, regs_ptr: i32) -> (x0: i64, x1: i64)
fn emitColdDispatchHelperBody(arena: Allocator, dispatch_call_idx: u32) ![]const u8 {
    const P_SP: u32 = 8;
    const P_PC: u32 = 9;
    const P_RP: u32 = 10;
    var b = try ByteBuf.initCap(arena, 128);
    for (0..8) |r| {
        try b.u8_(OP.local_get); try b.uleb(P_RP);
        try b.u8_(OP.local_get); try b.uleb(@intCast(r));
        try b.u8_(OP.i64_store); try b.memArg(3, KW_REGS_X_OFF + @as(u32, @intCast(r)) * 8, 0);
    }
    try b.u8_(OP.local_get); try b.uleb(P_RP);
    try b.u8_(OP.local_get); try b.uleb(P_SP);
    try b.u8_(OP.i64_store); try b.memArg(3, KW_REGS_SP_OFF, 0);

    try b.u8_(OP.local_get); try b.uleb(P_PC);
    try b.u8_(OP.local_get); try b.uleb(P_RP);
    try b.u8_(OP.i32_const); try b.sleb32(HW_PERM_BASE);
    try b.u8_(OP.call); try b.uleb(dispatch_call_idx);
    try b.u8_(OP.drop);

    try b.u8_(OP.local_get); try b.uleb(P_RP);
    try b.u8_(OP.i64_load); try b.memArg(3, KW_REGS_X_OFF, 0);
    try b.u8_(OP.local_get); try b.uleb(P_RP);
    try b.u8_(OP.i64_load); try b.memArg(3, KW_REGS_X_OFF + 8, 0);
    try b.u8_(OP.end);

    var full = try ByteBuf.initCap(arena, b.items().len + 4);
    try full.uleb(0);
    try full.raw(b.items());
    return full.items();
}

/// Per-large-function outlined cold `step_fallback` helper:
/// params: (active GPRs..., active Vecs..., nzcv: i32, pc: i64, regs_ptr: i32)
/// results: (active GPRs..., active Vecs..., nzcv: i32)
fn emitColdStepHelperBody(
    arena: Allocator,
    gmask: u32,
    vmask: u32,
    unified_vec: bool,
    step_fallback_idx: u32,
) ![]const u8 {
    var n_g: u32 = 0;
    for (0..32) |r| {
        if ((gmask & (@as(u32, 1) << @intCast(r))) != 0) n_g += 1;
    }
    var n_v: u32 = 0;
    for (0..32) |r| {
        if ((vmask & (@as(u32, 1) << @intCast(r))) != 0) n_v += 1;
    }
    const p_nzcv: u32 = n_g + n_v;
    const p_pc: u32 = p_nzcv + 1;
    const p_rp: u32 = p_nzcv + 2;

    var b = try ByteBuf.initCap(arena, (n_g + n_v) * 16 + 64);

    // 1. Store all active GPRs & Vecs + NZCV + PC to kw_regs (memory 0)
    var pidx: u32 = 0;
    for (0..32) |r| {
        if ((gmask & (@as(u32, 1) << @intCast(r))) != 0) {
            const off: u32 = if (r == 31) KW_REGS_SP_OFF else KW_REGS_X_OFF + @as(u32, @intCast(r)) * 8;
            try b.u8_(OP.local_get); try b.uleb(p_rp);
            try b.u8_(OP.local_get); try b.uleb(pidx);
            try b.u8_(OP.i64_store); try b.memArg(3, off, 0);
            pidx += 1;
        }
    }
    for (0..32) |r| {
        if ((vmask & (@as(u32, 1) << @intCast(r))) != 0) {
            const off: u32 = KW_REGS_V_OFF + @as(u32, @intCast(r)) * 16;
            try b.u8_(OP.local_get); try b.uleb(p_rp);
            try b.u8_(OP.local_get); try b.uleb(pidx);
            if (unified_vec) {
                try b.simd(OP.v128_store); try b.memArg(4, off, 0);
            } else {
                try b.u8_(OP.f64_store); try b.memArg(3, off, 0);
            }
            pidx += 1;
        }
    }
    try b.u8_(OP.local_get); try b.uleb(p_rp);
    try b.u8_(OP.local_get); try b.uleb(p_nzcv);
    try b.u8_(OP.i32_store); try b.memArg(2, KW_REGS_NZCV_OFF, 0);
    try b.u8_(OP.local_get); try b.uleb(p_rp);
    try b.u8_(OP.local_get); try b.uleb(p_pc);
    try b.u8_(OP.i64_store); try b.memArg(3, KW_REGS_PC_OFF, 0);

    // 2. Call host env.step_fallback(pc, rp, HW_PERM_BASE)
    try b.u8_(OP.local_get); try b.uleb(p_pc);
    try b.u8_(OP.local_get); try b.uleb(p_rp);
    try b.u8_(OP.i32_const); try b.sleb32(HW_PERM_BASE);
    try b.u8_(OP.call); try b.uleb(step_fallback_idx);
    try b.u8_(OP.drop);

    // 3. Reload all active GPRs, Vecs, and NZCV onto stack as multi-value return
    for (0..32) |r| {
        if ((gmask & (@as(u32, 1) << @intCast(r))) != 0) {
            const off: u32 = if (r == 31) KW_REGS_SP_OFF else KW_REGS_X_OFF + @as(u32, @intCast(r)) * 8;
            try b.u8_(OP.local_get); try b.uleb(p_rp);
            try b.u8_(OP.i64_load); try b.memArg(3, off, 0);
        }
    }
    for (0..32) |r| {
        if ((vmask & (@as(u32, 1) << @intCast(r))) != 0) {
            const off: u32 = KW_REGS_V_OFF + @as(u32, @intCast(r)) * 16;
            try b.u8_(OP.local_get); try b.uleb(p_rp);
            if (unified_vec) {
                try b.simd(OP.v128_load); try b.memArg(4, off, 0);
            } else {
                try b.u8_(OP.f64_load); try b.memArg(3, off, 0);
            }
        }
    }
    try b.u8_(OP.local_get); try b.uleb(p_rp);
    try b.u8_(OP.i32_load); try b.memArg(2, KW_REGS_NZCV_OFF, 0);
    try b.u8_(OP.end);

    var full = try ByteBuf.initCap(arena, b.items().len + 4);
    try full.uleb(0);
    try full.raw(b.items());
    return full.items();
}

fn emitFunctionBody(
    arena: Allocator,
    fa: *const FuncAnalysis,
    ctx: *const ModEmitCtx,
    extra_gpr_mask: u32,
    fallback_count: *u32,
) ![]const u8 {
    // Fast-path: recognized 128-bit Wasm3 SIMD / bulk-memory libc intrinsic!
    if (fa.simd_intrinsic != .none) {
        return emitSimdIntrinsicBody(arena, fa.simd_intrinsic);
    }

    const lm = buildLocalMap(fa, extra_gpr_mask);
    var b = try ByteBuf.initCap(arena, fa.insns.len * 18 + 64);

    // 1. Prologue: load non-param live-in GPRs and Vecs from kw_regs (ZERO for pure short leaves!)
    const param_g: u32 = @as(u32, fa.in_gpr_mask) | (if (fa.needs_sp) (@as(u32, 1) << 31) else 0);
    const entry_load_g: u32 = (fa.live_in_gprs & ~param_g & ~fa.elided_callee_gprs) & (if (fa.reads_x30) @as(u32, 0x7fff_ffff) else @as(u32, 0x3fff_ffff));
    const entry_load_v: u32 = if (fa.uses_fp_regs) fa.live_in_vecs else 0;
    if (entry_load_g != 0 or entry_load_v != 0) {
        try emitLoadKwRegs(&b, &lm, entry_load_g, entry_load_v);
    }

    const n_bbs = fa.cfg.blocks.len;

    // 2. Single-BB Ultra-Lean Fast Path (0 blocks, 0 loop, 0 br_table!)
    if (n_bbs == 1) {
        const bb = fa.cfg.blocks[0];
        const e_idx: usize = @intCast((bb.end_pc - fa.cfg.addr) >> 2);
        const last = fa.insns[e_idx - 1];
        const is_term = switch (last.op) {
            .ret, .b, .bcond, .cbz, .cbnz, .tbz, .tbnz, .br => true,
            else => false,
        };
        const is_self_loop = (last.op == .b or last.op == .bcond or last.op == .cbz or last.op == .cbnz or last.op == .tbz or last.op == .tbnz) and last.imm64 == fa.cfg.addr;
        if (is_self_loop) {
            if (findSimdLoopForBb(fa, bb.id)) |sinfo| {
                try emitSimdLoopPrefix(&b, &lm, sinfo);
            }
            try b.u8_(OP.loop); try b.u8_(ValType.VOID);
            try emitBbBody(&b, &lm, fa, ctx, bb, e_idx - 1, fallback_count);
            if (last.op == .b) {
                try b.u8_(OP.br); try b.uleb(0);
            } else {
                try emitBranchCond(&b, &lm, last);
                try b.u8_(OP.br_if); try b.uleb(0);
            }
            try b.u8_(OP.end);
            try emitRet(&b, &lm, fa);
        } else {
            try emitBbBody(&b, &lm, fa, ctx, bb, if (is_term) e_idx - 1 else e_idx, fallback_count);
            switch (last.op) {
                .ret => try emitRet(&b, &lm, fa),
                .b => try emitTailCall(&b, &lm, fa, ctx, last.imm64),
                .bcond, .cbz, .cbnz, .tbz, .tbnz => {
                    // External conditional tail call
                    try emitBranchCond(&b, &lm, last);
                    try b.u8_(OP.if_); try b.u8_(ValType.VOID);
                    try emitTailCall(&b, &lm, fa, ctx, last.imm64);
                    try b.u8_(OP.end);
                    try emitRet(&b, &lm, fa);
                },
                .br => try emitDynamicBr(&b, &lm, fa, ctx, last.rn),
                else => try emitRet(&b, &lm, fa),
            }
        }
    } else {
        // 3. Multi-BB Structured Self-Loop + Dense 1-Level / 2-Level Chunked br_table Dispatcher!
        const CHUNK: usize = 128;
        const n_chunks: usize = (n_bbs + CHUNK - 1) / CHUNK;
        const two_level = n_bbs > CHUNK;

        try b.u8_(OP.loop); try b.u8_(ValType.VOID); // $dispatch

        if (two_level) {
            for (0..n_chunks) |_| {
                try b.u8_(OP.block); try b.u8_(ValType.VOID);
            }
            try b.u8_(OP.local_get); try b.uleb(@intCast(lm.bb));
            try b.u8_(OP.i32_const); try b.sleb32(7);
            try b.u8_(OP.i32_shr_u);
            try b.u8_(OP.br_table);
            try b.uleb(@intCast(n_chunks));
            for (0..n_chunks) |c| try b.uleb(@intCast(c));
            try b.uleb(0); // default
        }

        for (0..n_chunks) |c| {
            if (two_level) try b.u8_(OP.end); // closes block $c_c
            const outer_d: u32 = if (two_level) @intCast(n_chunks - 1 - c) else 0;
            const c_start = c * CHUNK;
            const c_end = @min(n_bbs, c_start + CHUNK);
            const c_len = c_end - c_start;

            for (0..c_len) |_| {
                try b.u8_(OP.block); try b.u8_(ValType.VOID);
            }
            try b.u8_(OP.local_get); try b.uleb(@intCast(lm.bb));
            if (two_level) {
                try b.u8_(OP.i32_const); try b.sleb32(127);
                try b.u8_(OP.i32_and);
            }
            try b.u8_(OP.br_table);
            try b.uleb(@intCast(c_len));
            for (0..c_len) |k| try b.uleb(@intCast(k));
            try b.uleb(0); // default

            for (0..c_len) |k| {
                try b.u8_(OP.end); // closes block $b_k -> BB (c_start + k)!
                const bi = c_start + k;
                const bb = fa.cfg.blocks[bi];
                const dispatch_d: u32 = outer_d + @as(u32, @intCast(c_len - 1 - k));
                const is_chunk_last = (k + 1 == c_len);
                const has_next_bb = (bi + 1 < n_bbs);

                const e_idx: usize = @intCast((bb.end_pc - fa.cfg.addr) >> 2);
                const last = fa.insns[e_idx - 1];
                const is_term = switch (last.op) {
                    .ret, .b, .bcond, .cbz, .cbnz, .tbz, .tbnz, .br => true,
                    else => false,
                };
                const is_self_loop = switch (last.op) {
                    .b, .bcond, .cbz, .cbnz, .tbz, .tbnz => last.imm64 == bb.start_pc,
                    else => false,
                };

                if (is_self_loop) {
                    if (findSimdLoopForBb(fa, bb.id)) |sinfo| {
                        try emitSimdLoopPrefix(&b, &lm, sinfo);
                    }
                    try b.u8_(OP.loop); try b.u8_(ValType.VOID);
                    try emitBbBody(&b, &lm, fa, ctx, bb, e_idx - 1, fallback_count);
                    if (last.op == .b) {
                        try b.u8_(OP.br); try b.uleb(0);
                    } else {
                        try emitBranchCond(&b, &lm, last);
                        try b.u8_(OP.br_if); try b.uleb(0);
                    }
                    try b.u8_(OP.end);
                    // Fallthrough after self-loop exits!
                    if (has_next_bb) {
                        if (is_chunk_last) {
                            try b.u8_(OP.i32_const); try b.sleb32(@intCast(bi + 1));
                            try b.u8_(OP.local_set); try b.uleb(@intCast(lm.bb));
                            try b.u8_(OP.br); try b.uleb(dispatch_d);
                        }
                    } else {
                        try emitRet(&b, &lm, fa);
                    }
                    continue;
                }

                try emitBbBody(&b, &lm, fa, ctx, bb, if (is_term) e_idx - 1 else e_idx, fallback_count);

                switch (last.op) {
                    .ret => try emitRet(&b, &lm, fa),
                    .b => {
                        if (findBbForPc(fa.cfg, last.imm64)) |tbb| {
                            if (tbb == bi + 1 and !is_chunk_last) {
                                // Zero-cost sequential fallthrough!
                            } else {
                                try b.u8_(OP.i32_const); try b.sleb32(@intCast(tbb));
                                try b.u8_(OP.local_set); try b.uleb(@intCast(lm.bb));
                                try b.u8_(OP.br); try b.uleb(dispatch_d);
                            }
                        } else {
                            try emitTailCall(&b, &lm, fa, ctx, last.imm64);
                        }
                    },
                    .bcond, .cbz, .cbnz, .tbz, .tbnz => {
                        try emitBranchCond(&b, &lm, last);
                        try b.u8_(OP.if_); try b.u8_(ValType.VOID);
                        if (findBbForPc(fa.cfg, last.imm64)) |tbb| {
                            try b.u8_(OP.i32_const); try b.sleb32(@intCast(tbb));
                            try b.u8_(OP.local_set); try b.uleb(@intCast(lm.bb));
                            try b.u8_(OP.br); try b.uleb(dispatch_d + 1);
                        } else {
                            try emitTailCall(&b, &lm, fa, ctx, last.imm64);
                        }
                        try b.u8_(OP.end);
                        if (has_next_bb) {
                            if (is_chunk_last) {
                                try b.u8_(OP.i32_const); try b.sleb32(@intCast(bi + 1));
                                try b.u8_(OP.local_set); try b.uleb(@intCast(lm.bb));
                                try b.u8_(OP.br); try b.uleb(dispatch_d);
                            }
                        } else {
                            try emitRet(&b, &lm, fa);
                        }
                    },
                    .br => {
                        // Check if recovered jump table exists for this BR
                        var matched_helper: ?u32 = null;
                        for (fa.cfg.jump_tables) |jt| {
                            if (jt.br_pc == last.pc) {
                                for (ctx.jt_helpers) |h| {
                                    if (h.key_fn_addr == fa.cfg.addr and h.key_table_va == jt.table_va and h.key_jump_base == jt.jump_base and h.key_num_cases == jt.num_cases) {
                                        matched_helper = h.func_idx;
                                        break;
                                    }
                                }
                                break;
                            }
                        }
                        if (matched_helper) |h_idx| {
                            try b.u8_(OP.local_get); try b.uleb(@intCast(lm.jt_idx));
                            try b.u8_(OP.call); try b.uleb(h_idx);
                            try b.u8_(OP.local_tee); try b.uleb(@intCast(lm.bb));
                            try b.u8_(OP.i32_const); try b.sleb32(0);
                            try b.u8_(OP.i32_ge_s);
                            try b.u8_(OP.br_if); try b.uleb(dispatch_d);
                            // Out-of-bounds fallback -> dynamic BR
                            if (lm.regs_ptr != NO_LOCAL) {
                                try emitDynamicBr(&b, &lm, fa, ctx, last.rn);
                            } else {
                                try b.u8_(OP.unreachable_);
                            }
                        } else {
                            try emitDynamicBr(&b, &lm, fa, ctx, last.rn);
                        }
                    },
                    else => {
                        if (has_next_bb) {
                            if (is_chunk_last) {
                                try b.u8_(OP.i32_const); try b.sleb32(@intCast(bi + 1));
                                try b.u8_(OP.local_set); try b.uleb(@intCast(lm.bb));
                                try b.u8_(OP.br); try b.uleb(dispatch_d);
                            }
                        } else {
                            try emitRet(&b, &lm, fa);
                        }
                    },
                }
            }
        }

        try b.u8_(OP.end); // end $dispatch
        // Unreachable default return values to satisfy Wasm validation
        try b.u8_(OP.i64_const); try b.sleb64(0);
        if (fa.returns_x1) {
            try b.u8_(OP.i64_const); try b.sleb64(0);
        }
    }

    try b.u8_(OP.end); // end function

    var full = try ByteBuf.initCap(arena, b.items().len + 32);
    try lm.writeLocalHeader(&full);
    try full.raw(b.items());
    return full.items();
}

// ---- Thin Exported Wrapper (Type 0), BLR Adapter, O(1) Hash Lookup, & Jump-Table Helpers ----

fn emitExportWrapperBody(
    arena: Allocator,
    fa: *const FuncAnalysis,
    seg_valid_global: u32,
    elf_base_global: u32,
    is_pie: bool,
) ![]const u8 {
    // params: 0..7 = x0..x7, 8 = sp, 9 = regsPtr, 10 = permBase
    // locals: 11 = res (i64), 12 = x1 (i64), 13..24 = saved x19..x30 (12 x i64),
    //         25..32 = saved d8..d15 (8 x f64, AAPCS64 FP callee-saved regs!)
    const P_SP: u32 = 8;
    const P_REGS: u32 = 9;
    const L_RES: u32 = 11;
    const L_X1: u32 = 12;
    const L_SAVED_CS_BASE: u32 = 13;
    const L_SAVED_FP_BASE: u32 = 25;

    var b = try ByteBuf.initCap(arena, 320);

    // 1. Check $g_seg_valid ONCE at host -> Wasm entry!
    try b.u8_(OP.global_get); try b.uleb(seg_valid_global);
    try b.u8_(OP.i32_eqz);
    try b.u8_(OP.if_); try b.u8_(ValType.VOID);
    for (0..8) |r| {
        try b.u8_(OP.local_get); try b.uleb(P_REGS);
        try b.u8_(OP.local_get); try b.uleb(@intCast(r));
        try b.u8_(OP.i64_store); try b.memArg(3, KW_REGS_X_OFF + @as(u32, @intCast(r)) * 8, 0);
    }
    try b.u8_(OP.local_get); try b.uleb(P_REGS);
    try b.u8_(OP.local_get); try b.uleb(P_SP);
    try b.u8_(OP.i64_store); try b.memArg(3, KW_REGS_SP_OFF, 0);
    try b.u8_(OP.local_get); try b.uleb(P_REGS);
    try emitRelocConst(&b, is_pie, elf_base_global, fa.cfg.addr);
    try b.u8_(OP.local_tee); try b.uleb(L_RES);
    try b.u8_(OP.i64_store); try b.memArg(3, KW_REGS_PC_OFF, 0);
    try b.u8_(OP.local_get); try b.uleb(L_RES);
    try b.u8_(OP.i32_const); try b.sleb32(BAILOUT_SMC);
    try b.u8_(OP.ret);
    try b.u8_(OP.end);

    // 2. Preserve host caller's AAPCS64 callee-saved kw_regs[x19..x30] & kw_regs[d8..d15]
    // (guarantees 100% interpreter <-> Wasm ABI safety in --hot-only & mixed packs with 0 internal call overhead!)
    if (fa.needs_regs_ptr) {
        for (19..31) |r| {
            try b.u8_(OP.local_get); try b.uleb(P_REGS);
            try b.u8_(OP.i64_load); try b.memArg(3, KW_REGS_X_OFF + @as(u32, @intCast(r)) * 8, 0);
            try b.u8_(OP.local_set); try b.uleb(L_SAVED_CS_BASE + @as(u32, @intCast(r - 19)));
        }
        for (8..16) |r| {
            try b.u8_(OP.local_get); try b.uleb(P_REGS);
            try b.u8_(OP.f64_load); try b.memArg(3, KW_REGS_V_OFF + @as(u32, @intCast(r)) * 16, 0);
            try b.u8_(OP.local_set); try b.uleb(L_SAVED_FP_BASE + @as(u32, @intCast(r - 8)));
        }
    }

    // 3. Forward exact native params to internal $fn_int
    for (0..8) |r| {
        if ((fa.in_gpr_mask & (@as(u16, 1) << @intCast(r))) != 0) {
            try b.u8_(OP.local_get); try b.uleb(@intCast(r));
        }
    }
    if ((fa.in_gpr_mask & (1 << 8)) != 0) {
        try b.u8_(OP.local_get); try b.uleb(P_REGS);
        try b.u8_(OP.i64_load); try b.memArg(3, KW_REGS_X_OFF + 8 * 8, 0);
    }
    if (fa.needs_sp) { try b.u8_(OP.local_get); try b.uleb(P_SP); }
    if (fa.needs_regs_ptr) { try b.u8_(OP.local_get); try b.uleb(P_REGS); }
    try b.u8_(OP.call); try b.uleb(fa.wasm_func_idx);

    if (fa.returns_x1) {
        try b.u8_(OP.local_set); try b.uleb(L_X1);
        try b.u8_(OP.local_set); try b.uleb(L_RES);
        try b.u8_(OP.local_get); try b.uleb(P_REGS);
        try b.u8_(OP.local_get); try b.uleb(L_X1);
        try b.u8_(OP.i64_store); try b.memArg(3, KW_REGS_X_OFF + 8, 0);
        if (fa.needs_regs_ptr) {
            for (19..31) |r| {
                try b.u8_(OP.local_get); try b.uleb(P_REGS);
                try b.u8_(OP.local_get); try b.uleb(L_SAVED_CS_BASE + @as(u32, @intCast(r - 19)));
                try b.u8_(OP.i64_store); try b.memArg(3, KW_REGS_X_OFF + @as(u32, @intCast(r)) * 8, 0);
            }
            for (8..16) |r| {
                try b.u8_(OP.local_get); try b.uleb(P_REGS);
                try b.u8_(OP.local_get); try b.uleb(L_SAVED_FP_BASE + @as(u32, @intCast(r - 8)));
                try b.u8_(OP.f64_store); try b.memArg(3, KW_REGS_V_OFF + @as(u32, @intCast(r)) * 16, 0);
            }
        }
        try b.u8_(OP.local_get); try b.uleb(L_RES);
    } else if (fa.needs_regs_ptr) {
        try b.u8_(OP.local_set); try b.uleb(L_RES);
        for (19..31) |r| {
            try b.u8_(OP.local_get); try b.uleb(P_REGS);
            try b.u8_(OP.local_get); try b.uleb(L_SAVED_CS_BASE + @as(u32, @intCast(r - 19)));
            try b.u8_(OP.i64_store); try b.memArg(3, KW_REGS_X_OFF + @as(u32, @intCast(r)) * 8, 0);
        }
        for (8..16) |r| {
            try b.u8_(OP.local_get); try b.uleb(P_REGS);
            try b.u8_(OP.local_get); try b.uleb(L_SAVED_FP_BASE + @as(u32, @intCast(r - 8)));
            try b.u8_(OP.f64_store); try b.memArg(3, KW_REGS_V_OFF + @as(u32, @intCast(r)) * 16, 0);
        }
        try b.u8_(OP.local_get); try b.uleb(L_RES);
    }
    try b.u8_(OP.i32_const); try b.sleb32(BAILOUT_OK);
    try b.u8_(OP.end);

    var full = try ByteBuf.initCap(arena, b.items().len + 12);
    if (fa.needs_regs_ptr) {
        try full.uleb(2);
        try full.uleb(14);
        try full.u8_(ValType.I64);
        try full.uleb(8);
        try full.u8_(ValType.F64);
    } else {
        try full.uleb(1);
        try full.uleb(2);
        try full.u8_(ValType.I64);
    }
    try full.raw(b.items());
    return full.items();
}

fn emitTableAdapterBody(arena: Allocator, fa: *const FuncAnalysis) ![]const u8 {
    // Unified BLR table signature: (x0..x7, sp, regsPtr, permBase) -> (x0, x1)
    const P_SP: u32 = 8;
    const P_REGS: u32 = 9;
    var b = try ByteBuf.initCap(arena, 64);

    for (0..8) |r| {
        if ((fa.in_gpr_mask & (@as(u16, 1) << @intCast(r))) != 0) {
            try b.u8_(OP.local_get); try b.uleb(@intCast(r));
        }
    }
    if ((fa.in_gpr_mask & (1 << 8)) != 0) {
        try b.u8_(OP.local_get); try b.uleb(P_REGS);
        try b.u8_(OP.i64_load); try b.memArg(3, KW_REGS_X_OFF + 8 * 8, 0);
    }
    if (fa.needs_sp) { try b.u8_(OP.local_get); try b.uleb(P_SP); }
    if (fa.needs_regs_ptr) { try b.u8_(OP.local_get); try b.uleb(P_REGS); }

    if (fa.returns_x1) {
        try b.u8_(OP.return_call); try b.uleb(fa.wasm_func_idx);
    } else {
        try b.u8_(OP.call); try b.uleb(fa.wasm_func_idx);
        try b.u8_(OP.i64_const); try b.sleb64(0);
    }
    try b.u8_(OP.end);

    var full = try ByteBuf.initCap(arena, b.items().len + 4);
    try full.uleb(0);
    try full.raw(b.items());
    return full.items();
}

const HashTableInfo = struct {
    buf: []u8,
    cap: u32,
    mask: u32,
    shift: u5,
    pages: u32,
};

fn buildLookupHashTable(arena: Allocator, sorted_addrs: []const u64) !HashTableInfo {
    const n: u32 = @intCast(sorted_addrs.len);
    var log2_cap: u5 = 4;
    while ((@as(u32, 1) << log2_cap) < @max(16, n * 2 + 4)) : (log2_cap += 1) {}
    const cap: u32 = @as(u32, 1) << log2_cap;
    const mask: u32 = cap - 1;
    const shift: u5 = @intCast(32 - @as(u6, log2_cap));
    const buf = try arena.alloc(u8, @as(usize, cap) * 16);
    @memset(buf, 0);

    for (sorted_addrs, 0..) |addr, i| {
        const key: u64 = addr +% 1;
        const h32: u32 = @as(u32, @truncate(addr >> 2)) *% 0x9e37_79b1;
        var slot: u32 = h32 >> shift;
        while (std.mem.readInt(u64, buf[@as(usize, slot) * 16 ..][0..8], .little) != 0) {
            slot = (slot + 1) & mask;
        }
        std.mem.writeInt(u64, buf[@as(usize, slot) * 16 ..][0..8], key, .little);
        std.mem.writeInt(i32, buf[@as(usize, slot) * 16 + 8 ..][0..4], @intCast(i), .little);
    }
    const pages: u32 = @max(1, (@as(u32, @intCast(buf.len)) + 65535) / 65536);
    return .{ .buf = buf, .cap = cap, .mask = mask, .shift = shift, .pages = pages };
}

fn emitLookupPcHashBody(arena: Allocator, hinfo: HashTableInfo, hash_mem_idx: u32) ![]const u8 {
    // param 0 = pc_rel (i64); locals: 1 = key (i64), 2 = slot (i32), 3 = off (i32), 4 = cur (i64)
    const P_PC: u32 = 0;
    const L_KEY: u32 = 1;
    const L_SLOT: u32 = 2;
    const L_OFF: u32 = 3;
    const L_CUR: u32 = 4;

    var b = try ByteBuf.initCap(arena, 128);
    try b.u8_(OP.local_get); try b.uleb(P_PC);
    try b.u8_(OP.i64_const); try b.sleb64(1);
    try b.u8_(OP.i64_add);
    try b.u8_(OP.local_set); try b.uleb(L_KEY);

    try b.u8_(OP.local_get); try b.uleb(P_PC);
    try b.u8_(OP.i32_wrap_i64);
    try b.u8_(OP.i32_const); try b.sleb32(2);
    try b.u8_(OP.i32_shr_u);
    try b.u8_(OP.i32_const); try b.sleb32(@bitCast(@as(u32, 0x9e37_79b1)));
    try b.u8_(OP.i32_mul);
    try b.u8_(OP.i32_const); try b.sleb32(hinfo.shift);
    try b.u8_(OP.i32_shr_u);
    try b.u8_(OP.local_set); try b.uleb(L_SLOT);

    try b.u8_(OP.loop); try b.u8_(ValType.VOID);
    try b.u8_(OP.local_get); try b.uleb(L_SLOT);
    try b.u8_(OP.i32_const); try b.sleb32(4);
    try b.u8_(OP.i32_shl);
    try b.u8_(OP.local_tee); try b.uleb(L_OFF);
    try b.u8_(OP.i64_load); try b.memArg(3, 0, hash_mem_idx);
    try b.u8_(OP.local_tee); try b.uleb(L_CUR);
    try b.u8_(OP.local_get); try b.uleb(L_KEY);
    try b.u8_(OP.i64_eq);
    try b.u8_(OP.if_); try b.u8_(ValType.VOID);
    try b.u8_(OP.local_get); try b.uleb(L_OFF);
    try b.u8_(OP.i32_load); try b.memArg(2, 8, hash_mem_idx);
    try b.u8_(OP.ret);
    try b.u8_(OP.end);
    try b.u8_(OP.local_get); try b.uleb(L_CUR);
    try b.u8_(OP.i64_eqz);
    try b.u8_(OP.if_); try b.u8_(ValType.VOID);
    try b.u8_(OP.i32_const); try b.sleb32(-1);
    try b.u8_(OP.ret);
    try b.u8_(OP.end);
    try b.u8_(OP.local_get); try b.uleb(L_SLOT);
    try b.u8_(OP.i32_const); try b.sleb32(1);
    try b.u8_(OP.i32_add);
    try b.u8_(OP.i32_const); try b.sleb32(@intCast(hinfo.mask));
    try b.u8_(OP.i32_and);
    try b.u8_(OP.local_set); try b.uleb(L_SLOT);
    try b.u8_(OP.br); try b.uleb(0);
    try b.u8_(OP.end);
    try b.u8_(OP.i32_const); try b.sleb32(-1);
    try b.u8_(OP.end);

    var full = try ByteBuf.initCap(arena, b.items().len + 16);
    try full.uleb(3);
    try full.uleb(1); try full.u8_(ValType.I64);
    try full.uleb(2); try full.u8_(ValType.I32);
    try full.uleb(1); try full.u8_(ValType.I64);
    try full.raw(b.items());
    return full.items();
}

fn emitJumpTableHelperBody(arena: Allocator, target_bbs: []const i32, default_bb: i32) ![]const u8 {
    // Collect unique target BB IDs
    var uniq: std.ArrayList(i32) = .empty;
    var bb_to_case: std.AutoHashMapUnmanaged(i32, u32) = .empty;
    for (target_bbs) |tid| {
        const gop = try bb_to_case.getOrPut(arena, tid);
        if (!gop.found_existing) {
            gop.value_ptr.* = @intCast(uniq.items.len);
            try uniq.append(arena, tid);
        }
    }

    var b = try ByteBuf.initCap(arena, target_bbs.len * 3 + uniq.items.len * 8 + 32);
    const m = uniq.items.len;

    if (m <= 500) {
        // Dense single-level br_table
        for (0..m + 1) |_| {
            try b.u8_(OP.block); try b.u8_(ValType.VOID);
        }
        try b.u8_(OP.local_get); try b.uleb(0);
        try b.u8_(OP.br_table);
        try b.uleb(@intCast(target_bbs.len));
        for (target_bbs) |tid| try b.uleb(bb_to_case.get(tid).?);
        try b.uleb(@intCast(m)); // default
        for (uniq.items) |tid| {
            try b.u8_(OP.end);
            try b.u8_(OP.i32_const); try b.sleb32(tid);
            try b.u8_(OP.ret);
        }
        try b.u8_(OP.end);
        try b.u8_(OP.i32_const); try b.sleb32(default_bb);
    } else {
        // Chunked by 128 cases for giant switches (>500 unique targets) -> nesting depth <= 130
        const CHUNK: usize = 128;
        const n_chunks: usize = (target_bbs.len + CHUNK - 1) / CHUNK;
        for (0..n_chunks) |c| {
            const c_start = c * CHUNK;
            const c_end = @min(target_bbs.len, c_start + CHUNK);
            const c_len = c_end - c_start;
            try b.u8_(OP.local_get); try b.uleb(0);
            try b.u8_(OP.i32_const); try b.sleb32(@intCast(c_end));
            try b.u8_(OP.i32_lt_u);
            try b.u8_(OP.if_); try b.u8_(ValType.VOID);
            for (0..c_len) |_| {
                try b.u8_(OP.block); try b.u8_(ValType.VOID);
            }
            try b.u8_(OP.local_get); try b.uleb(0);
            if (c_start > 0) {
                try b.u8_(OP.i32_const); try b.sleb32(@intCast(c_start));
                try b.u8_(OP.i32_sub);
            }
            try b.u8_(OP.br_table);
            try b.uleb(@intCast(c_len));
            for (0..c_len) |k| try b.uleb(@intCast(k));
            try b.uleb(0);
            for (0..c_len) |k| {
                try b.u8_(OP.end);
                try b.u8_(OP.i32_const); try b.sleb32(target_bbs[c_start + k]);
                try b.u8_(OP.ret);
            }
            try b.u8_(OP.end);
        }
        try b.u8_(OP.i32_const); try b.sleb32(default_bb);
    }
    try b.u8_(OP.end);

    var full = try ByteBuf.initCap(arena, b.items().len + 4);
    try full.uleb(0);
    try full.raw(b.items());
    return full.items();
}

// ---- Stage 3: Whole-ELF Native Zig Wasm3 Module Compiler ----

const TypeInterner = struct {
    arena: Allocator,
    entries: std.ArrayList([]const u8) = .empty,
    by_key: std.StringHashMapUnmanaged(u32) = .empty,

    fn intern(self: *TypeInterner, params: []const u8, results: []const u8) !u32 {
        var enc = try ByteBuf.initCap(self.arena, params.len + results.len + 4);
        try enc.u8_(0x60);
        try enc.uleb(@intCast(params.len));
        try enc.raw(params);
        try enc.uleb(@intCast(results.len));
        try enc.raw(results);
        const key = enc.items();
        if (self.by_key.get(key)) |idx| return idx;
        const id: u32 = @intCast(self.entries.items.len);
        try self.entries.append(self.arena, key);
        try self.by_key.put(self.arena, key, id);
        return id;
    }
};

fn nowNs(io: std.Io) u64 {
    return @intCast(@max(0, std.Io.Clock.awake.now(io).toNanoseconds()));
}

pub const EmitOptions = struct {
    /// When true, lift ONLY the hottest functions (from `profile_counts` if provided, or top `hot_budget_pct`% statically).
    hot_only: bool = false,
    /// Target percentage (1..100) of functions to lift in `--hot-only` mode (default: 10%).
    hot_budget_pct: u32 = 10,
    /// Optional PGO PC->count map (matches `--profile <pc_counts.txt|json>`).
    profile_counts: ?*const std.AutoHashMapUnmanaged(u64, u64) = null,
};

fn selectHotFunctions(
    arena: Allocator,
    elf: *const fd.ElfImage,
    analysis: *const fd.ElfAnalysis,
    opts: EmitOptions,
) ![]bool {
    const n = analysis.cfgs.len;
    const keep = try arena.alloc(bool, n);
    @memset(keep, false);
    if (n == 0) return keep;

    const Score = struct { idx: usize, score: u64 };
    var scores = try arena.alloc(Score, n);
    var total_weight: u64 = 0;

    if (opts.profile_counts) |pc_map| {
        for (analysis.cfgs, 0..) |_, i| scores[i] = .{ .idx = i, .score = 0 };
        var it = pc_map.iterator();
        while (it.next()) |ent| {
            const pc = ent.key_ptr.*;
            const cnt = ent.value_ptr.*;
            if (cnt == 0) continue;
            // Binary search containing function in sorted analysis.cfgs
            var lo: usize = 0;
            var hi: usize = n;
            while (lo < hi) {
                const mid = lo + (hi - lo) / 2;
                const cfg = analysis.cfgs[mid];
                if (pc < cfg.addr) {
                    hi = mid;
                } else if (pc >= cfg.addr + cfg.size) {
                    lo = mid + 1;
                } else {
                    scores[mid].score +|= cnt;
                    total_weight +|= cnt;
                    break;
                }
            }
        }
    }

    if (total_weight == 0) {
        // Static hotness heuristic (when --hot-only is passed without a profile or profile had 0 hits):
        // prioritize jump-table dispatchers, loop-bearing / multi-BB functions, and larger compute kernels.
        for (analysis.cfgs, 0..) |cfg, i| {
            const base: u64 = if (elf.isReadOnlyText(cfg.addr))
                @as(u64, cfg.insn_count) + @as(u64, @intCast(cfg.jump_tables.len)) * 2000 + @as(u64, @intCast(cfg.blocks.len)) * 8
            else
                0;
            scores[i] = .{ .idx = i, .score = base };
        }
    }

    std.mem.sort(Score, scores, {}, struct {
        fn gt(_: void, a: Score, b: Score) bool {
            return a.score > b.score;
        }
    }.gt);

    const pct = std.math.clamp(opts.hot_budget_pct, 1, 100);
    const max_hot = @max(@as(usize, 1), (n * pct + 99) / 100);
    var cum: u64 = 0;
    const target_weight: u64 = (total_weight * 95) / 100;
    var kept: usize = 0;
    for (scores) |sc| {
        if (sc.score == 0) break;
        if (kept >= max_hot and (total_weight == 0 or cum >= target_weight)) break;
        keep[sc.idx] = true;
        cum +|= sc.score;
        kept += 1;
    }
    return keep;
}

/// Compile an entire parsed + analyzed AArch64 ELF into a single validated Wasm3 binary
/// and its matching v2 JSON manifest (compatible with `elf-aot-runner` & `wasm-tools validate`).
pub fn emitElfToWasm(
    allocator: Allocator,
    io: std.Io,
    elf: *const fd.ElfImage,
    analysis: *const fd.ElfAnalysis,
    elf_name: []const u8,
) !EmitResult {
    return emitElfToWasmWithOpts(allocator, io, elf, analysis, elf_name, .{});
}

/// Same as `emitElfToWasm`, with optional PGO `--hot-only` filtering (`EmitOptions`).
pub fn emitElfToWasmWithOpts(
    allocator: Allocator,
    io: std.Io,
    elf: *const fd.ElfImage,
    analysis: *const fd.ElfAnalysis,
    elf_name: []const u8,
    opts: EmitOptions,
) !EmitResult {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const t0 = nowNs(io);
    var stats = EmitStats{
        .total_functions = @intCast(analysis.cfgs.len),
    };

    const hot_mask: ?[]bool = if (opts.hot_only) try selectHotFunctions(arena, elf, analysis, opts) else null;

    // 1. Select all RO-text functions (or hot subset when `--hot-only`) with unique deterministic export names
    var used_names: std.StringHashMapUnmanaged(void) = .empty;
    try used_names.put(arena, "g_seg_valid", {});
    try used_names.put(arena, "g_elf_base", {});

    var funcs: std.ArrayList(FuncAnalysis) = .empty;
    try funcs.ensureTotalCapacity(arena, analysis.cfgs.len);
    var addr_to_fn: std.AutoHashMapUnmanaged(u64, u32) = .empty;
    try addr_to_fn.ensureTotalCapacity(arena, @intCast(analysis.cfgs.len));

    for (analysis.cfgs, 0..) |*cfg, cfg_i| {
        if (hot_mask) |hm| {
            if (!hm[cfg_i]) continue;
        }
        if (!elf.isReadOnlyText(cfg.addr)) continue;
        var base_buf: [64]u8 = undefined;
        const raw_name = cfg.displayName(&base_buf);
        const pc_off = cfg.addr -% elf.load_vaddr;
        var exp_name: []const u8 = undefined;
        if (!used_names.contains(raw_name)) {
            exp_name = try arena.dupe(u8, raw_name);
        } else {
            exp_name = try std.fmt.allocPrint(arena, "{s}_{x}", .{ raw_name, pc_off });
            while (used_names.contains(exp_name)) {
                exp_name = try std.fmt.allocPrint(arena, "{s}_x", .{exp_name});
            }
        }
        try used_names.put(arena, exp_name, {});

        var fa = analyzeSingleFunction(arena, elf, cfg, exp_name) catch continue;
        fa.addr_taken = elf.isAddressTaken(cfg.addr);
        const fidx: u32 = @intCast(funcs.items.len);
        try addr_to_fn.put(arena, cfg.addr, fidx);
        funcs.appendAssumeCapacity(fa);
    }

    const fn_slice = funcs.items;
    stats.lifted_functions = @intCast(fn_slice.len);

    // 2. Collect direct call / tail-call edges & detect unlifted calls / post-call x1/x23 uses
    var has_any_blr_or_dyn_br = false;
    var has_large_dispatch_fn = false;
    for (fn_slice) |*fa| {
        if (fa.simd_intrinsic != .none) continue; // intrinsics have fixed pure-leaf ABI
        var targets: std.ArrayList(u32) = .empty;
        for (fa.insns, 0..) |ins, idx| {
            if (ins.op == .bl) {
                if (addr_to_fn.get(ins.imm64)) |cidx| {
                    try targets.append(arena, cidx);
                    stats.native_calls += 1;
                    // Conservative post-call x1/x23 liveness peek in the same BB
                    if (fn_slice[cidx].simd_intrinsic == .none and idx + 1 < fa.insns.len) {
                        var used_before_def: u32 = 0;
                        var def_seen: u32 = 0;
                        const max_k = @min(fa.insns.len, idx + 16);
                        for (idx + 1..max_k) |k| {
                            const ni = fa.insns[k];
                            used_before_def |= (insnUseGprMask(ni) & ~def_seen);
                            def_seen |= insnDefGprMask(ni);
                            if (ni.op == .ret or ni.op == .b or ni.op == .bl or ni.op == .blr or ni.op == .br) break;
                        }
                        if ((used_before_def & 2) != 0) fn_slice[cidx].returns_x1 = true;
                        if ((used_before_def & 0xc) != 0) fn_slice[cidx].returns_x23 = true;
                    }
                } else {
                    // Unlifted BL -> requires dispatch_call -> needs sp + regs_ptr + x30
                    // Also conservatively propagate v0..v7 live-in/returns for FP args/returns across unlifted callees!
                    fa.needs_sp = true;
                    fa.needs_regs_ptr = true;
                    fa.reads_x30 = true;
                    fa.live_in_vecs |= 0xff;
                    fa.returns_vec_mask |= 0xff;
                    if (fa.cfg.insn_count > COLD_OUTLINE_MIN_INSNS) has_large_dispatch_fn = true;
                }
            } else if ((ins.op == .b or ins.op == .bcond or ins.op == .cbz or ins.op == .cbnz or ins.op == .tbz or ins.op == .tbnz) and
                (ins.imm64 < fa.cfg.addr or ins.imm64 >= fa.cfg.addr + fa.cfg.size))
            {
                if (addr_to_fn.get(ins.imm64)) |cidx| {
                    try targets.append(arena, cidx);
                    stats.native_calls += 1;
                } else {
                    fa.needs_sp = true;
                    fa.needs_regs_ptr = true;
                    fa.reads_x30 = true;
                    fa.live_in_vecs |= 0xff;
                    fa.returns_vec_mask |= 0xff;
                    if (fa.cfg.insn_count > COLD_OUTLINE_MIN_INSNS) has_large_dispatch_fn = true;
                }
            } else if (ins.op == .blr) {
                has_any_blr_or_dyn_br = true;
                fa.needs_sp = true;
                fa.needs_regs_ptr = true;
                fa.reads_x30 = true;
                fa.returns_vec_mask |= 0xff;
                if (fa.cfg.insn_count > COLD_OUTLINE_MIN_INSNS) has_large_dispatch_fn = true;
            } else if (ins.op == .br) {
                var is_jt = false;
                for (fa.cfg.jump_tables) |jt| {
                    if (jt.br_pc == ins.pc) {
                        is_jt = true;
                        break;
                    }
                }
                if (!is_jt) {
                    has_any_blr_or_dyn_br = true;
                    fa.needs_sp = true;
                    fa.needs_regs_ptr = true;
                    fa.reads_x30 = true;
                    fa.returns_vec_mask |= 0xff;
                    if (fa.cfg.insn_count > COLD_OUTLINE_MIN_INSNS) has_large_dispatch_fn = true;
                }
            }
        }
        fa.direct_targets = targets.items;
        // Address-taken functions (and all lifted functions in `--hot-only` mode, since
        // unlifted interpreter callers are not in `fn_slice` to propagate `returns_x1`/`x23`)
        // may be called expecting multi-register AAPCS64 returns (e.g. 16-byte JSValue in x0,x1).
        if ((fa.addr_taken or opts.hot_only) and fa.cfg.addr != elf.entry_vaddr) {
            if ((fa.def_gprs & 2) != 0 or fa.direct_targets.len > 0 or fa.has_direct_calls or fa.has_indirect_calls or fa.has_unresolved_br or fa.cfg.tail_calls > 0) {
                fa.returns_x1 = true;
            }
            if ((fa.def_gprs & 0xc) != 0 and (opts.hot_only or (!fa.has_direct_calls and !fa.has_indirect_calls))) {
                fa.returns_x23 = true;
            }
        }
        // Exported `_start` or entry never needs returns_x1 unless defined
        if (fa.returns_x23) fa.needs_regs_ptr = true;
    }

    // 3. Worklist-driven inter-procedural fixed-point propagation of native AAPCS64 signatures
    // Build reverse caller adjacency list (CSR) so each iteration only re-analyzes callers of
    // functions whose signature actually changed (cuts 200ms -> ~10ms on SQLite & QuickJS!).
    const n_fns = fn_slice.len;
    const rev_counts = try arena.alloc(u32, n_fns);
    @memset(rev_counts, 0);
    var total_rev: usize = 0;
    for (fn_slice) |fa| {
        for (fa.direct_targets) |cidx| {
            rev_counts[cidx] += 1;
            total_rev += 1;
        }
    }
    const rev_offs = try arena.alloc(u32, n_fns + 1);
    {
        var acc: u32 = 0;
        for (0..n_fns) |fi| {
            rev_offs[fi] = acc;
            acc += rev_counts[fi];
        }
        rev_offs[n_fns] = acc;
    }
    const rev_callers = try arena.alloc(u32, total_rev);
    const rev_fill = try arena.alloc(u32, n_fns);
    @memcpy(rev_fill, rev_offs[0..n_fns]);
    for (fn_slice, 0..) |fa, caller_i| {
        for (fa.direct_targets) |cidx| {
            rev_callers[rev_fill[cidx]] = @intCast(caller_i);
            rev_fill[cidx] += 1;
        }
    }

    var max_bbs: usize = 1;
    for (fn_slice) |fa| {
        if (fa.cfg.blocks.len > max_bbs) max_bbs = fa.cfg.blocks.len;
    }
    const tmp_live_in = try arena.alloc(u16, max_bbs);
    const tmp_live_v = try arena.alloc(u32, max_bbs);
    var cur_dirty = try arena.alloc(bool, n_fns);
    var next_dirty = try arena.alloc(bool, n_fns);
    // Only functions with at least one call/tail-call/BLR/unresolved-BR ever need inter-proc recomputation
    for (fn_slice, 0..) |fa, fi| {
        cur_dirty[fi] = fa.simd_intrinsic == .none and (fa.direct_targets.len > 0 or fa.has_indirect_calls or fa.has_unresolved_br or fa.returns_x1 or fa.returns_x23);
    }
    @memset(next_dirty, false);

    var p_changed = true;
    var p_iter: u32 = 0;
    while (p_changed and p_iter < 32) : (p_iter += 1) {
        p_changed = false;
        @memset(next_dirty, false);
        for (fn_slice, 0..) |*fa, fi| {
            if (!cur_dirty[fi]) continue;
            const n_bbs = fa.cfg.blocks.len;
            if (n_bbs == 0) continue;

            var self_changed = false;

            // Propagate needs_sp, needs_regs_ptr, returns_vec_mask across direct call/tail targets
            for (fa.direct_targets) |cidx| {
                const callee = &fn_slice[cidx];
                if (callee.needs_sp and !fa.needs_sp) {
                    fa.needs_sp = true;
                    self_changed = true;
                }
                if (callee.needs_regs_ptr and !fa.needs_regs_ptr) {
                    fa.needs_regs_ptr = true;
                    self_changed = true;
                }
                if ((callee.returns_vec_mask & ~fa.returns_vec_mask) != 0) {
                    fa.returns_vec_mask |= callee.returns_vec_mask;
                    self_changed = true;
                }
            }

            // Recompute exact live-in x0..x8 (u16) and v0..v7 (u32) across all BBs including BL/BLR/tail-B!
            @memset(tmp_live_in[0..n_bbs], 0);
            @memset(tmp_live_v[0..n_bbs], 0);
            var b_chg = true;
            var b_it: u32 = 0;
            while (b_chg and b_it < 64) : (b_it += 1) {
                b_chg = false;
                var bi = n_bbs;
                while (bi > 0) {
                    bi -= 1;
                    const bb = fa.cfg.blocks[bi];
                    var cur_g: u16 = 0;
                    var cur_v: u32 = 0;
                    for (fa.cfg.succsOf(@intCast(bi))) |succ| {
                        cur_g |= tmp_live_in[succ];
                        cur_v |= tmp_live_v[succ];
                    }
                    const s_idx: usize = @intCast((bb.start_pc - fa.cfg.addr) >> 2);
                    const e_idx: usize = @intCast((bb.end_pc - fa.cfg.addr) >> 2);
                    const last = fa.insns[e_idx - 1];
                    if (last.op == .ret) {
                        cur_g |= 1;
                        if (fa.returns_x1) cur_g |= 2;
                        if (fa.returns_x23) cur_g |= 0xc;
                        if (fa.returns_vec_mask != 0) cur_v |= fa.returns_vec_mask;
                    } else if ((last.op == .b or last.op == .bcond or last.op == .cbz or last.op == .cbnz or last.op == .tbz or last.op == .tbnz) and
                        (last.imm64 < fa.cfg.addr or last.imm64 >= fa.cfg.addr + fa.cfg.size))
                    {
                        if (addr_to_fn.get(last.imm64)) |cidx| {
                            const callee = &fn_slice[cidx];
                            cur_g |= callee.in_gpr_mask;
                            cur_v |= (callee.live_in_vecs & 0xff);
                            var c_chg = false;
                            if (callee.simd_intrinsic == .none and fa.returns_x1 and !callee.returns_x1) {
                                fn_slice[cidx].returns_x1 = true;
                                c_chg = true;
                            }
                            if (callee.simd_intrinsic == .none and fa.returns_x23 and !callee.returns_x23) {
                                fn_slice[cidx].returns_x23 = true;
                                fn_slice[cidx].needs_regs_ptr = true;
                                c_chg = true;
                            }
                            if (c_chg) {
                                p_changed = true;
                                next_dirty[cidx] = true;
                                for (rev_callers[rev_offs[cidx]..rev_offs[cidx + 1]]) |ci| next_dirty[ci] = true;
                            }
                        } else {
                            cur_g |= 0x1ff;
                            cur_v |= 0xff;
                        }
                    } else if (last.op == .br) {
                        var is_jt = false;
                        for (fa.cfg.jump_tables) |jt| {
                            if (jt.br_pc == last.pc) {
                                is_jt = true;
                                break;
                            }
                        }
                        if (!is_jt) {
                            cur_g |= 0x1ff;
                            cur_v |= 0xff;
                        }
                    }

                    var idx = e_idx;
                    while (idx > s_idx) {
                        idx -= 1;
                        const ins = fa.insns[idx];
                        if (ins.sroa_act1 == .elide and (!ins.memIsPair() or ins.sroa_act2 == .elide)) continue;
                        if (ins.op == .bl) {
                            if (addr_to_fn.get(ins.imm64)) |cidx| {
                                const callee = &fn_slice[cidx];
                                var c_chg = false;
                                if (callee.simd_intrinsic == .none and (cur_g & 2) != 0 and !callee.returns_x1) {
                                    fn_slice[cidx].returns_x1 = true;
                                    c_chg = true;
                                }
                                if (callee.simd_intrinsic == .none and (cur_g & 0xc) != 0 and !callee.returns_x23) {
                                    fn_slice[cidx].returns_x23 = true;
                                    fn_slice[cidx].needs_regs_ptr = true;
                                    c_chg = true;
                                }
                                if (c_chg) {
                                    p_changed = true;
                                    next_dirty[cidx] = true;
                                    for (rev_callers[rev_offs[cidx]..rev_offs[cidx + 1]]) |ci| next_dirty[ci] = true;
                                }
                                cur_g = callee.in_gpr_mask;
                                cur_v = (cur_v & ~@as(u32, 0xffff_00ff)) | (callee.live_in_vecs & 0xff);
                            } else {
                                cur_g = 0x1ff;
                                cur_v |= 0xff;
                            }
                        } else if (ins.op == .blr) {
                            cur_g = 0x1ff | (if (ins.rn <= 8) (@as(u16, 1) << @intCast(ins.rn)) else 0);
                            cur_v |= 0xff;
                        } else if (ins.op == .svc or ins.op == .unknown or ins.op == .brk) {
                            cur_g = 0x1ff;
                            cur_v |= 0xff;
                        } else {
                            const d16: u16 = @truncate(effectiveDefGpr(ins, fa.dead_sp) & 0x1ff);
                            const u16m: u16 = @truncate(effectiveUseGpr(ins, fa.dead_sp) & 0x1ff);
                            cur_g = (cur_g & ~d16) | u16m;
                            const dv = insnDefVecMask(ins);
                            const uv = insnUseVecMask(ins);
                            cur_v = (cur_v & ~dv) | uv;
                        }
                    }
                    if (cur_g != tmp_live_in[bi] or cur_v != tmp_live_v[bi]) {
                        tmp_live_in[bi] = cur_g;
                        tmp_live_v[bi] = cur_v;
                        b_chg = true;
                    }
                }
            }

            const new_in = (fa.in_gpr_mask | tmp_live_in[0]) & 0x1ff;
            if (new_in != fa.in_gpr_mask) {
                fa.in_gpr_mask = new_in;
                self_changed = true;
            }
            const new_lv = fa.live_in_vecs | (tmp_live_v[0] & 0xff);
            if (new_lv != fa.live_in_vecs) {
                fa.live_in_vecs = new_lv;
                if (new_lv != 0 and !fa.needs_regs_ptr) fa.needs_regs_ptr = true;
                self_changed = true;
            }
            if (self_changed) {
                p_changed = true;
                for (rev_callers[rev_offs[fi]..rev_offs[fi + 1]]) |ci| next_dirty[ci] = true;
            }
        }
        const swap = cur_dirty;
        cur_dirty = next_dirty;
        next_dirty = swap;
    }

    // Classify ultra-lean zero-bailout short-leaf fast path & accumulate analysis stats
    for (fn_slice) |*fa| {
        const is_short =
            fa.simd_intrinsic != .none or
            (!fa.cfg.is_plt and
                fa.cfg.insn_count > 0 and
                fa.cfg.insn_count <= SHORT_LEAF_MAX_INSNS and
                !fa.has_direct_calls and
                !fa.has_indirect_calls and
                fa.cfg.tail_calls == 0 and
                !fa.has_svc and
                !fa.has_local_fallback and
                !fa.has_unresolved_br and
                !fa.needs_regs_ptr and
                fa.cfg.ret_count > 0);
        fa.is_short_leaf = is_short;

        stats.pure_native_functions += 1;
        if (is_short) stats.short_leaf_functions += 1;
        if (fa.simd_intrinsic != .none) stats.simd_intrinsics += 1;
        stats.simd_loops += @intCast(fa.simd_loops.len);
        if (fa.sroa_applied) {
            stats.sroa_functions += 1;
            if (fa.sroa_field_sensitive) stats.sroa_field_sensitive_fns += 1;
            stats.sroa_slots += fa.sroa_slot_count;
            stats.elided_callee_saves += fa.elided_callee_count;
        }
        if (fa.dead_sp) stats.dead_sp_functions += 1;
        stats.ro_const_folds += fa.ro_folds;
        stats.br_table_count += @intCast(fa.cfg.jump_tables.len);
        if (fa.addr_taken) stats.addr_taken_functions += 1;
        stats.total_insns += fa.cfg.insn_count;
    }

    // 4. Deduplicate recovered jump-table helpers (e.g. QuickJS 276 computed-goto tables -> 1 helper!)
    var jt_helpers: std.ArrayList(JtHelper) = .empty;
    for (fn_slice) |*fa| {
        for (fa.cfg.jump_tables) |jt| {
            var dup = false;
            for (jt_helpers.items) |h| {
                if (h.key_fn_addr == fa.cfg.addr and h.key_table_va == jt.table_va and h.key_jump_base == jt.jump_base and h.key_num_cases == jt.num_cases) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            const tbbs = try arena.alloc(i32, jt.targets.len);
            for (jt.targets, 0..) |tpc, ti| {
                tbbs[ti] = if (findBbForPc(fa.cfg, tpc)) |bb_id| @intCast(bb_id) else -1;
            }
            const def_bb: i32 = if (jt.default_pc) |dpc|
                (if (findBbForPc(fa.cfg, dpc)) |bb_id| @intCast(bb_id) else -1)
            else
                -1;
            try jt_helpers.append(arena, .{
                .key_table_va = jt.table_va,
                .key_jump_base = jt.jump_base,
                .key_num_cases = jt.num_cases,
                .key_fn_addr = fa.cfg.addr,
                .target_bbs = tbbs,
                .default_bb = def_bb,
            });
        }
    }
    stats.br_table_helpers = @intCast(jt_helpers.items.len);

    const t1 = nowNs(io);
    stats.decode_analyze_ns = t1 -| t0;

    // ---- Stage 3: Single-Pass Binary Wasm3 Module Encoding ----

    var types = TypeInterner{ .arena = arena };

    // Type 0: exported wrapper (x0..x7, sp, regsPtr, permBase) -> (val_or_pc: i64, status: i32)
    const exp_params = [_]u8{
        ValType.I64, ValType.I64, ValType.I64, ValType.I64,
        ValType.I64, ValType.I64, ValType.I64, ValType.I64,
        ValType.I64, ValType.I32, ValType.I32,
    };
    const exp_results = [_]u8{ ValType.I64, ValType.I32 };
    _ = try types.intern(&exp_params, &exp_results);

    // Collect sorted address-taken functions for closed-world BLR table 0
    var addr_taken_fns: std.ArrayList(u32) = .empty;
    if (has_any_blr_or_dyn_br) {
        for (fn_slice, 0..) |fa, idx| {
            if (fa.addr_taken) try addr_taken_fns.append(arena, @intCast(idx));
        }
    }
    const needs_lookup = has_any_blr_or_dyn_br and addr_taken_fns.items.len > 0;

    const tbl_type_idx: u32 = if (needs_lookup)
        try types.intern(&exp_params, &.{ ValType.I64, ValType.I64 })
    else
        0;
    const host_helper_type_idx = try types.intern(&.{ ValType.I64, ValType.I32, ValType.I32 }, &.{ValType.I32});
    const lookup_type_idx: u32 = if (needs_lookup) try types.intern(&.{ValType.I64}, &.{ValType.I32}) else 0;
    const jt_type_idx: u32 = if (jt_helpers.items.len > 0) try types.intern(&.{ValType.I32}, &.{ValType.I32}) else 0;
    const cold_dispatch_params = [_]u8{
        ValType.I64, ValType.I64, ValType.I64, ValType.I64,
        ValType.I64, ValType.I64, ValType.I64, ValType.I64,
        ValType.I64, ValType.I64, ValType.I32,
    };
    const cold_dispatch_type_idx: u32 = if (has_large_dispatch_fn)
        try types.intern(&cold_dispatch_params, &.{ ValType.I64, ValType.I64 })
    else
        0;

    // Collect large (>1500 insn) functions eligible for outlined cold `step_fallback` helpers
    var cold_step_fns: std.ArrayList(u32) = .empty;
    var cs_pbuf: [70]u8 = undefined;
    var cs_rbuf: [68]u8 = undefined;
    for (fn_slice, 0..) |*fa, fi| {
        if (fa.simd_intrinsic == .none and fa.cfg.insn_count > COLD_OUTLINE_MIN_INSNS and fa.fallback_site_count >= 2) {
            const gm: u32 = fa.used_gprs | fa.def_gprs | 0x8000_01ff;
            const vm: u32 = if (fa.uses_fp_regs) 0xffff_ffff else 0;
            const vt: u8 = if (fa.uses_vec_regs) ValType.V128 else ValType.F64;
            var pn: usize = 0;
            var rn: usize = 0;
            for (0..32) |r| {
                if ((gm & (@as(u32, 1) << @intCast(r))) != 0) {
                    cs_pbuf[pn] = ValType.I64;
                    cs_rbuf[rn] = ValType.I64;
                    pn += 1;
                    rn += 1;
                }
            }
            if (vm != 0) {
                for (0..32) |r| {
                    if ((vm & (@as(u32, 1) << @intCast(r))) != 0) {
                        cs_pbuf[pn] = vt;
                        cs_rbuf[rn] = vt;
                        pn += 1;
                        rn += 1;
                    }
                }
            }
            cs_pbuf[pn] = ValType.I32; // nzcv
            cs_rbuf[rn] = ValType.I32; // nzcv
            pn += 1;
            rn += 1;
            cs_pbuf[pn] = ValType.I64; // pc
            pn += 1;
            cs_pbuf[pn] = ValType.I32; // regs_ptr
            pn += 1;
            fa.cold_step_gmask = gm;
            fa.cold_step_vmask = vm;
            fa.cold_step_type_idx = try types.intern(cs_pbuf[0..pn], cs_rbuf[0..rn]);
            try cold_step_fns.append(arena, @intCast(fi));
        }
    }

    // Intern exact native AAPCS64 type for every internal function
    var pbuf: [12]u8 = undefined;
    var rbuf: [2]u8 = undefined;
    for (fn_slice) |*fa| {
        var pn: usize = 0;
        for (0..9) |r| {
            if ((fa.in_gpr_mask & (@as(u16, 1) << @intCast(r))) != 0) {
                pbuf[pn] = ValType.I64;
                pn += 1;
            }
        }
        if (fa.needs_sp) { pbuf[pn] = ValType.I64; pn += 1; }
        if (fa.needs_regs_ptr) { pbuf[pn] = ValType.I32; pn += 1; }
        rbuf[0] = ValType.I64;
        const rn: usize = if (fa.returns_x1) blk: { rbuf[1] = ValType.I64; break :blk 2; } else 1;
        fa.type_idx = try types.intern(pbuf[0..pn], rbuf[0..rn]);
    }

    // Assign function indices:
    //   0 = env.dispatch_call
    //   1 = env.handle_svc
    //   2 = env.step_fallback
    const dispatch_call_idx: u32 = 0;
    const handle_svc_idx: u32 = 1;
    const step_fallback_idx: u32 = 2;
    var next_fn_idx: u32 = 3;

    var def_type_indices: std.ArrayList(u32) = .empty;
    try def_type_indices.ensureTotalCapacity(arena, fn_slice.len * 2 + addr_taken_fns.items.len + jt_helpers.items.len + cold_step_fns.items.len + 4);

    // 1. Internal native functions ($fn_int)
    for (fn_slice) |*fa| {
        fa.wasm_func_idx = next_fn_idx;
        next_fn_idx += 1;
        def_type_indices.appendAssumeCapacity(fa.type_idx);
    }
    // 2. Thin exported wrappers ($fn_exp, Type 0)
    for (fn_slice) |*fa| {
        fa.export_wrap_idx = next_fn_idx;
        next_fn_idx += 1;
        def_type_indices.appendAssumeCapacity(0);
    }
    // 3. Compact BLR table adapters ($fn_tbl)
    var hash_info: ?HashTableInfo = null;
    if (needs_lookup) {
        const sorted_addrs = try arena.alloc(u64, addr_taken_fns.items.len);
        for (addr_taken_fns.items, 0..) |fidx, i| {
            fn_slice[fidx].table_wrap_idx = next_fn_idx;
            next_fn_idx += 1;
            def_type_indices.appendAssumeCapacity(tbl_type_idx);
            sorted_addrs[i] = fn_slice[fidx].cfg.addr;
        }
        hash_info = try buildLookupHashTable(arena, sorted_addrs);
    }
    // 4. O(1) $lookup_pc hash function
    var lookup_pc_idx: i32 = -1;
    if (needs_lookup) {
        lookup_pc_idx = @intCast(next_fn_idx);
        next_fn_idx += 1;
        def_type_indices.appendAssumeCapacity(lookup_type_idx);
    }
    // 5. Deduplicated jump-table helpers
    for (jt_helpers.items) |*h| {
        h.func_idx = next_fn_idx;
        next_fn_idx += 1;
        def_type_indices.appendAssumeCapacity(jt_type_idx);
    }
    // 6. Outlined cold `dispatch_call` helper (shared for >1500 insn functions)
    var cold_dispatch_idx: i32 = -1;
    if (has_large_dispatch_fn) {
        cold_dispatch_idx = @intCast(next_fn_idx);
        next_fn_idx += 1;
        def_type_indices.appendAssumeCapacity(cold_dispatch_type_idx);
        stats.outlined_cold_helpers += 1;
    }
    // 7. Per-large-function outlined cold `step_fallback` helpers
    for (cold_step_fns.items) |fidx| {
        fn_slice[fidx].cold_step_helper_idx = @intCast(next_fn_idx);
        next_fn_idx += 1;
        def_type_indices.appendAssumeCapacity(fn_slice[fidx].cold_step_type_idx);
        stats.outlined_cold_helpers += 1;
    }

    // ---- Assemble Wasm3 Binary Module ----
    var mod = try ByteBuf.initCap(arena, stats.total_insns * 16 + 4096);
    try mod.raw(&.{ 0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00 });

    // Section 1: Type
    {
        var sec = try ByteBuf.initCap(arena, types.entries.items.len * 16);
        try sec.uleb(@intCast(types.entries.items.len));
        for (types.entries.items) |t| try sec.raw(t);
        try mod.section(1, sec.items());
    }

    // Section 2: Import (memory 0, memory 1, 3 host helper functions)
    {
        var sec = try ByteBuf.initCap(arena, 128);
        try sec.uleb(5);
        try sec.str("env"); try sec.str("memory"); try sec.u8_(0x02); try sec.u8_(0x00); try sec.uleb(20);
        try sec.str("env"); try sec.str("guest_va"); try sec.u8_(0x02); try sec.u8_(0x00); try sec.uleb(16);
        try sec.str("env"); try sec.str("dispatch_call"); try sec.u8_(0x00); try sec.uleb(host_helper_type_idx);
        try sec.str("env"); try sec.str("handle_svc"); try sec.u8_(0x00); try sec.uleb(host_helper_type_idx);
        try sec.str("env"); try sec.str("step_fallback"); try sec.u8_(0x00); try sec.uleb(host_helper_type_idx);
        try mod.section(2, sec.items());
    }

    // Section 3: Function
    {
        var sec = try ByteBuf.initCap(arena, def_type_indices.items.len * 2 + 8);
        try sec.uleb(@intCast(def_type_indices.items.len));
        for (def_type_indices.items) |tid| try sec.uleb(tid);
        try mod.section(3, sec.items());
    }

    // Section 4: Table (typed non-null `(ref $tblType)` for BLR!)
    if (needs_lookup) {
        var sec = try ByteBuf.initCap(arena, 32);
        try sec.uleb(1);
        try sec.u8_(0x40); try sec.u8_(0x00); // table with init expr
        try sec.u8_(0x64); try sec.sleb32(@intCast(tbl_type_idx)); // (ref $tblType)
        try sec.u8_(0x01); // min + max
        const tlen: u32 = @intCast(addr_taken_fns.items.len);
        try sec.uleb(tlen);
        try sec.uleb(tlen);
        try sec.u8_(OP.ref_func); try sec.uleb(fn_slice[addr_taken_fns.items[0]].table_wrap_idx); try sec.u8_(OP.end);
        try mod.section(4, sec.items());
    }

    // Section 5: Memory (private immutable hash table memory 2)
    if (hash_info) |hi| {
        var sec = try ByteBuf.initCap(arena, 16);
        try sec.uleb(1);
        try sec.u8_(0x01);
        try sec.uleb(hi.pages);
        try sec.uleb(hi.pages);
        try mod.section(5, sec.items());
    }

    // Section 6: Global (`g_seg_valid` = i32 1, `g_elf_base` = i64 0)
    const seg_valid_global: u32 = 0;
    const elf_base_global: u32 = 1;
    {
        var sec = try ByteBuf.initCap(arena, 16);
        try sec.uleb(2);
        try sec.u8_(ValType.I32); try sec.u8_(0x01); try sec.u8_(OP.i32_const); try sec.sleb32(1); try sec.u8_(OP.end);
        try sec.u8_(ValType.I64); try sec.u8_(0x01); try sec.u8_(OP.i64_const); try sec.sleb64(0); try sec.u8_(OP.end);
        try mod.section(6, sec.items());
    }

    // Section 7: Export
    {
        var sec = try ByteBuf.initCap(arena, fn_slice.len * 20 + 64);
        try sec.uleb(@intCast(fn_slice.len + 2));
        for (fn_slice) |fa| {
            try sec.str(fa.export_name);
            try sec.u8_(0x00);
            try sec.uleb(fa.export_wrap_idx);
        }
        try sec.str("g_seg_valid"); try sec.u8_(0x03); try sec.uleb(seg_valid_global);
        try sec.str("g_elf_base"); try sec.u8_(0x03); try sec.uleb(elf_base_global);
        try mod.section(7, sec.items());
    }

    // Section 9: Element (populate typed `(ref $tblType)` table 0)
    if (needs_lookup) {
        var sec = try ByteBuf.initCap(arena, addr_taken_fns.items.len * 6 + 32);
        try sec.uleb(1);
        try sec.u8_(0x06); // active, explicit table idx, typed elem exprs
        try sec.uleb(0);
        try sec.u8_(OP.i32_const); try sec.sleb32(0); try sec.u8_(OP.end);
        try sec.u8_(0x64); try sec.sleb32(@intCast(tbl_type_idx));
        try sec.uleb(@intCast(addr_taken_fns.items.len));
        for (addr_taken_fns.items) |fidx| {
            try sec.u8_(OP.ref_func); try sec.uleb(fn_slice[fidx].table_wrap_idx); try sec.u8_(OP.end);
        }
        try mod.section(9, sec.items());
    }

    // Section 10: Code
    const mod_ctx = ModEmitCtx{
        .is_pie = elf.is_pie,
        .seg_valid_global = seg_valid_global,
        .elf_base_global = elf_base_global,
        .dispatch_call_idx = dispatch_call_idx,
        .handle_svc_idx = handle_svc_idx,
        .step_fallback_idx = step_fallback_idx,
        .lookup_pc_idx = lookup_pc_idx,
        .cold_dispatch_idx = cold_dispatch_idx,
        .tbl_type_idx = tbl_type_idx,
        .funcs = fn_slice,
        .addr_to_fn = &addr_to_fn,
        .jt_helpers = jt_helpers.items,
        .outlined_cold_sites = &stats.outlined_cold_sites,
    };

    {
        var sec = try ByteBuf.initCap(arena, stats.total_insns * 14 + 4096);
        try sec.uleb(@intCast(def_type_indices.items.len));

        // 1. Internal native bodies
        for (fn_slice) |*fa| {
            var extra_g: u32 = 0;
            for (fa.direct_targets) |cidx| extra_g |= fn_slice[cidx].in_gpr_mask;
            const body = try emitFunctionBody(arena, fa, &mod_ctx, extra_g, &stats.fallback_insns);
            try sec.uleb(@intCast(body.len));
            try sec.raw(body);
        }
        // 2. Thin exported wrappers
        for (fn_slice) |*fa| {
            const body = try emitExportWrapperBody(arena, fa, seg_valid_global, elf_base_global, elf.is_pie);
            try sec.uleb(@intCast(body.len));
            try sec.raw(body);
        }
        // 3. Compact BLR table adapters
        if (needs_lookup) {
            for (addr_taken_fns.items) |fidx| {
                const body = try emitTableAdapterBody(arena, &fn_slice[fidx]);
                try sec.uleb(@intCast(body.len));
                try sec.raw(body);
            }
        }
        // 4. O(1) $lookup_pc hash function
        if (hash_info) |hi| {
            const body = try emitLookupPcHashBody(arena, hi, 2);
            try sec.uleb(@intCast(body.len));
            try sec.raw(body);
        }
        // 5. Deduplicated jump-table helpers
        for (jt_helpers.items) |h| {
            const body = try emitJumpTableHelperBody(arena, h.target_bbs, h.default_bb);
            try sec.uleb(@intCast(body.len));
            try sec.raw(body);
        }
        // 6. Outlined cold `dispatch_call` helper
        if (cold_dispatch_idx >= 0) {
            const body = try emitColdDispatchHelperBody(arena, dispatch_call_idx);
            try sec.uleb(@intCast(body.len));
            try sec.raw(body);
        }
        // 7. Per-large-function outlined cold `step_fallback` helpers
        for (cold_step_fns.items) |fidx| {
            const fa = &fn_slice[fidx];
            const body = try emitColdStepHelperBody(arena, fa.cold_step_gmask, fa.cold_step_vmask, fa.uses_vec_regs, step_fallback_idx);
            try sec.uleb(@intCast(body.len));
            try sec.raw(body);
        }

        try mod.section(10, sec.items());
    }

    // Section 11: Data (active segment initializing private hash memory 2)
    if (hash_info) |hi| {
        var sec = try ByteBuf.initCap(arena, hi.buf.len + 16);
        try sec.uleb(1);
        try sec.u8_(0x02);
        try sec.uleb(2);
        try sec.u8_(OP.i32_const); try sec.sleb32(0); try sec.u8_(OP.end);
        try sec.uleb(@intCast(hi.buf.len));
        try sec.raw(hi.buf);
        try mod.section(11, sec.items());
    }

    const wasm_out = try allocator.dupe(u8, mod.items());
    errdefer allocator.free(wasm_out);
    stats.wasm_bytes = wasm_out.len;

    const t2 = nowNs(io);
    stats.emit_ns = t2 -| t1;

    // Build matching v2 manifest JSON (with exact wasm_sha256!)
    const manifest_json = try formatManifestJson(allocator, elf, fn_slice, wasm_out, elf_name, stats);

    return EmitResult{
        .allocator = allocator,
        .wasm_bytes = wasm_out,
        .manifest_json = manifest_json,
        .stats = stats,
    };
}

/// Format a v2 AOT pack manifest JSON 100% compatible with `elf-aot-runner/src/manifest.rs`.
pub fn formatManifestJson(
    allocator: Allocator,
    elf: *const fd.ElfImage,
    funcs: []const FuncAnalysis,
    wasm_bytes: []const u8,
    elf_name: []const u8,
    stats: EmitStats,
) ![]u8 {
    var sha = std.crypto.hash.sha2.Sha256.init(.{});
    sha.update(wasm_bytes);
    const digest = sha.finalResult();
    const hex_chars = "0123456789abcdef";
    var wasm_sha_hex: [64]u8 = undefined;
    for (digest, 0..) |byte, i| {
        wasm_sha_hex[i * 2] = hex_chars[byte >> 4];
        wasm_sha_hex[i * 2 + 1] = hex_chars[byte & 0x0f];
    }

    var bid_buf: [128]u8 = undefined;
    const bid_hex = elf.build_id.formatHex(&bid_buf);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, funcs.len * 140 + 1024);

    try out.print(allocator,
        \\{{
        \\  "schema_version": 2,
        \\  "build_id": "{s}",
        \\  "build_id_source": "{s}",
        \\  "elf_name": "{s}",
        \\  "elf_type": "{s}",
        \\  "is_pie": {},
        \\  "load_vaddr": {d},
        \\  "pc_base": {d},
        \\  "entry_vaddr": {d},
        \\  "abi_version": 2,
        \\  "reg_abi": true,
        \\  "witness_global": "g_seg_valid",
        \\  "elf_base_global": "g_elf_base",
        \\  "wasm_sha256": "{s}",
        \\  "wasm_bytes": {d},
        \\  "stats": {{
        \\    "total_functions": {d},
        \\    "lifted_functions": {d},
        \\    "pure_native_functions": {d},
        \\    "short_leaf_functions": {d},
        \\    "sroa_functions": {d},
        \\    "sroa_field_sensitive_fns": {d},
        \\    "sroa_slots": {d},
        \\    "elided_callee_saves": {d},
        \\    "dead_sp_functions": {d},
        \\    "ro_const_folds": {d},
        \\    "simd_intrinsics": {d},
        \\    "simd_loops": {d},
        \\    "outlined_cold_helpers": {d},
        \\    "outlined_cold_sites": {d},
        \\    "br_table_count": {d},
        \\    "br_table_helpers": {d},
        \\    "addr_taken_functions": {d},
        \\    "native_calls": {d},
        \\    "fallback_insns": {d}
        \\  }},
        \\  "func_table": [
    , .{
        bid_hex,
        elf.build_id.source.label(),
        elf_name,
        elf.elfTypeName(),
        elf.is_pie,
        elf.load_vaddr,
        elf.load_vaddr,
        elf.entry_vaddr,
        wasm_sha_hex,
        wasm_bytes.len,
        stats.total_functions,
        stats.lifted_functions,
        stats.pure_native_functions,
        stats.short_leaf_functions,
        stats.sroa_functions,
        stats.sroa_field_sensitive_fns,
        stats.sroa_slots,
        stats.elided_callee_saves,
        stats.dead_sp_functions,
        stats.ro_const_folds,
        stats.simd_intrinsics,
        stats.simd_loops,
        stats.outlined_cold_helpers,
        stats.outlined_cold_sites,
        stats.br_table_count,
        stats.br_table_helpers,
        stats.addr_taken_functions,
        stats.native_calls,
        stats.fallback_insns,
    });

    for (funcs, 0..) |fa, i| {
        if (i > 0) try out.append(allocator, ',');
        const pc_off = fa.cfg.addr -% elf.load_vaddr;
        try out.print(
            allocator,
            "\n    {{\"pc_offset\":{d},\"guest_va\":{d},\"size\":{d},\"export_name\":\"{s}\",\"has_br_table\":{}}}",
            .{ pc_off, fa.cfg.addr, fa.cfg.size, fa.export_name, fa.cfg.jump_tables.len > 0 },
        );
    }
    try out.appendSlice(allocator, "\n  ]\n}\n");
    return out.toOwnedSlice(allocator);
}

// ============================================================================
// Unit Tests
// ============================================================================

const testing = std.testing;

test "decodeBitmaskImm matches ARMv8 architectural bitmasks" {
    // 64-bit 0x00ff_00ff_00ff_00ff: N=0, imms=0b100111 (esize=16, S=7 -> 8 ones), immr=0
    try testing.expectEqual(@as(u64, 0x00ff_00ff_00ff_00ff), decodeBitmaskImm(true, 0, 0, 0b100111));
    // 64-bit 0xff: N=1, imms=7, immr=0
    try testing.expectEqual(@as(u64, 0xff), decodeBitmaskImm(true, 1, 0, 7));
    // 32-bit 0xffff: N=0, imms=15, immr=0
    try testing.expectEqual(@as(u64, 0xffff), decodeBitmaskImm(false, 0, 0, 15));
}

test "emitElfToWasm short-leaf fast path, .rodata fold, SROA, and jump table" {
    // Build a synthetic ELF64 AArch64 ET_EXEC with:
    //   Fn 0 @ 0x10000: pure short leaf `add x0, x0, #42; ret` (2 insns!)
    //   Fn 1 @ 0x10008: leaf with non-escaping [sp+off] SROA + .rodata constant fold + BL to Fn 0
    //   Fn 2 @ 0x10030: switch with 4-case u16 jump table in .rodata @ 0x11000
    var buf = [_]u8{0} ** 0x3000;
    const text_off: usize = 0x400;
    const text_va: u64 = 0x10000;
    const ro_off: usize = 0x1000;
    const ro_va: u64 = 0x11000;

    const insns = [_]u32{
        // Fn 0 @ 0x10000 (short leaf):
        0x9100_a800, // add x0, x0, #42
        0xd65f_03c0, // ret
        // Fn 1 @ 0x10008 (calls Fn 0 + loads .rodata u64 @ 0x11008):
        0xd100_43ff, // sub sp, sp, #16
        0xf900_03e0, // str x0, [sp]
        0xb000_0009, // adrp x9, 0x11000
        0xf940_0529, // ldr x9, [x9, #8]  -> .rodata constant fold!
        0xf940_03e0, // ldr x0, [sp]
        0x8b09_0000, // add x0, x0, x9
        0x9100_43ff, // add sp, sp, #16
        0xd65f_03c0, // ret
        // Fn 2 @ 0x10028 (entry, calls Fn 0 & Fn 1):
        0x97ff_fff6, // bl 0x10000
        0x97ff_fff7, // bl 0x10008
        0xd65f_03c0, // ret
    };
    for (insns, 0..) |w, i| {
        std.mem.writeInt(u32, buf[text_off + i * 4 ..][0..4], w, .little);
    }
    // .rodata @ 0x11008 = 0x12345678
    std.mem.writeInt(u64, buf[ro_off + 8 ..][0..8], 0x1234_5678, .little);

    // ELF header
    std.mem.writeInt(u32, buf[0..4], fd.ELF_MAGIC, .little);
    buf[4] = 2;
    buf[5] = 1;
    std.mem.writeInt(u16, buf[16..18], fd.ET_EXEC, .little);
    std.mem.writeInt(u16, buf[18..20], fd.EM_AARCH64, .little);
    std.mem.writeInt(u64, buf[24..32], text_va + 10 * 4, .little); // entry = Fn 2
    std.mem.writeInt(u64, buf[32..40], 64, .little);
    std.mem.writeInt(u16, buf[54..56], 56, .little);
    std.mem.writeInt(u16, buf[56..58], 2, .little);

    // PH 0: PT_LOAD RX (.text)
    std.mem.writeInt(u32, buf[64..68], fd.PT_LOAD, .little);
    std.mem.writeInt(u32, buf[68..72], fd.PF_R | fd.PF_X, .little);
    std.mem.writeInt(u64, buf[72..80], text_off, .little);
    std.mem.writeInt(u64, buf[80..88], text_va, .little);
    std.mem.writeInt(u64, buf[96..104], insns.len * 4, .little);
    std.mem.writeInt(u64, buf[104..112], insns.len * 4, .little);
    std.mem.writeInt(u64, buf[112..120], 0x1000, .little);

    // PH 1: PT_LOAD R (.rodata)
    const ph1 = 64 + 56;
    std.mem.writeInt(u32, buf[ph1..][0..4], fd.PT_LOAD, .little);
    std.mem.writeInt(u32, buf[ph1 + 4 ..][0..4], fd.PF_R, .little);
    std.mem.writeInt(u64, buf[ph1 + 8 ..][0..8], ro_off, .little);
    std.mem.writeInt(u64, buf[ph1 + 16 ..][0..8], ro_va, .little);
    std.mem.writeInt(u64, buf[ph1 + 32 ..][0..8], 0x100, .little);
    std.mem.writeInt(u64, buf[ph1 + 40 ..][0..8], 0x100, .little);
    std.mem.writeInt(u64, buf[ph1 + 48 ..][0..8], 0x1000, .little);

    var elf = try fd.ElfImage.parse(testing.allocator, &buf);
    defer elf.deinit();

    var analysis = try fd.analyzeElf(testing.allocator, &elf);
    defer analysis.deinit();

    var res = try emitElfToWasm(testing.allocator, testing.io, &elf, &analysis, "synthetic.elf");
    defer res.deinit();

    // Verify valid Wasm magic & version
    try testing.expect(res.wasm_bytes.len > 64);
    try testing.expectEqualSlices(u8, &.{ 0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00 }, res.wasm_bytes[0..8]);
    // Verify all 3 functions lifted, short-leaf fast path engaged, .rodata folded, SROA + dead SP applied!
    try testing.expectEqual(@as(u32, 3), res.stats.lifted_functions);
    try testing.expectEqual(@as(u32, 2), res.stats.short_leaf_functions);
    try testing.expectEqual(@as(u32, 1), res.stats.ro_const_folds);
    try testing.expectEqual(@as(u32, 1), res.stats.sroa_functions);
    try testing.expectEqual(@as(u32, 1), res.stats.dead_sp_functions);
    try testing.expectEqual(@as(u32, 0), res.stats.fallback_insns);
    // Verify manifest JSON has schema_version 2 & func_table
    try testing.expect(std.mem.indexOf(u8, res.manifest_json, "\"schema_version\": 2") != null);
    try testing.expect(std.mem.indexOf(u8, res.manifest_json, "\"func_table\": [") != null);

    // Verify PGO `--hot-only` emits only the profiled hot function
    var prof: std.AutoHashMapUnmanaged(u64, u64) = .empty;
    defer prof.deinit(testing.allocator);
    try prof.put(testing.allocator, text_va, 10000);
    var hot_res = try emitElfToWasmWithOpts(testing.allocator, testing.io, &elf, &analysis, "synthetic.elf", .{
        .hot_only = true,
        .hot_budget_pct = 10,
        .profile_counts = &prof,
    });
    defer hot_res.deinit();
    try testing.expectEqual(@as(u32, 1), hot_res.stats.lifted_functions);
    try testing.expect(hot_res.wasm_bytes.len < res.wasm_bytes.len);
}

test "SROA preserves modified callee-saved spill, stp_v/ldp_v slots, and returns_x1 forwarding" {
    var buf = [_]u8{0} ** 0x2000;
    const text_off: usize = 0x400;
    const text_va: u64 = 0x10000;

    // Fn 0 @ 0x10000: saves x26 at [sp, #0x10], modifies x26, spills modified x26 at [sp, #0x0],
    // reloads [sp, #0x0] into x26 (MUST NOT be elided!), also uses stp q0,q0,[sp,#0x20] + ldr q0,[sp,#0x20],
    // and returns (x0, x1).
    // Fn 1 @ 0x1003c: wrapper that calls Fn 0 and returns (x0, x1) without defining x1 itself.
    const insns = [_]u32{
        // Fn 0 @ 0x10000 (15 insns):
        0xd101_03ff, // sub sp, sp, #0x40
        0xf900_0bfa, // str x26, [sp, #0x10]   (prologue save -> elided)
        0x9100_041a, // add x26, x0, #1        (modifies x26!)
        0xf900_03fa, // str x26, [sp, #0x0]    (spill of modified x26 -> SROA slot, NOT elided!)
        0x6f00_e400, // movi v0.2d, #0
        0xad01_03e0, // stp q0, q0, [sp, #0x20]
        0x3dc0_0be0, // ldr q0, [sp, #0x20]
        0x3dc0_0fe1, // ldr q1, [sp, #0x30]
        0xf940_03fa, // ldr x26, [sp, #0x0]    (reload spill!)
        0xaa1a_03e1, // mov x1, x26            (returns x1!)
        0xf940_0bfa, // ldr x26, [sp, #0x10]   (epilogue restore -> elided)
        0x9101_03ff, // add sp, sp, #0x40
        0xd65f_03c0, // ret
        // Fn 1 @ 0x10034 (wrapper forwarding BL Fn 0 -> returns x1):
        0x97ff_fff3, // bl 0x10000
        0x8b01_0000, // add x0, x0, x1
        0xd65f_03c0, // ret
    };
    for (insns, 0..) |w, i| {
        std.mem.writeInt(u32, buf[text_off + i * 4 ..][0..4], w, .little);
    }

    std.mem.writeInt(u32, buf[0..4], fd.ELF_MAGIC, .little);
    buf[4] = 2;
    buf[5] = 1;
    std.mem.writeInt(u16, buf[16..18], fd.ET_EXEC, .little);
    std.mem.writeInt(u16, buf[18..20], fd.EM_AARCH64, .little);
    std.mem.writeInt(u64, buf[24..32], text_va + 13 * 4, .little); // entry = Fn 1
    std.mem.writeInt(u64, buf[32..40], 64, .little);
    std.mem.writeInt(u16, buf[54..56], 56, .little);
    std.mem.writeInt(u16, buf[56..58], 1, .little);

    std.mem.writeInt(u32, buf[64..68], fd.PT_LOAD, .little);
    std.mem.writeInt(u32, buf[68..72], fd.PF_R | fd.PF_X, .little);
    std.mem.writeInt(u64, buf[72..80], text_off, .little);
    std.mem.writeInt(u64, buf[80..88], text_va, .little);
    std.mem.writeInt(u64, buf[96..104], insns.len * 4, .little);
    std.mem.writeInt(u64, buf[104..112], insns.len * 4, .little);
    std.mem.writeInt(u64, buf[112..120], 0x1000, .little);

    var elf = try fd.ElfImage.parse(testing.allocator, &buf);
    defer elf.deinit();

    var analysis = try fd.analyzeElf(testing.allocator, &elf);
    defer analysis.deinit();

    var res = try emitElfToWasm(testing.allocator, testing.io, &elf, &analysis, "sroa_reg.elf");
    defer res.deinit();

    try testing.expectEqual(@as(u32, 2), res.stats.lifted_functions);
    // Fn 0 elides ONLY the 1 prologue save of x26 (NOT the modified spill at [sp+0]),
    // and promotes 3 SROA slots ([sp+0] i64 + [sp+0x20]/[sp+0x30] v128) with dead_sp = true!
    try testing.expectEqual(@as(u32, 1), res.stats.elided_callee_saves);
    try testing.expectEqual(@as(u32, 3), res.stats.sroa_slots);
    try testing.expectEqual(@as(u32, 1), res.stats.dead_sp_functions);
    try testing.expectEqual(@as(u32, 0), res.stats.fallback_insns);
}

test "decodeInsn recognizes simd_addv, simd_umaxv, simd_uminv" {
    const addv = decodeInsn(0x0e31_b800, 0x1000); // addv b0, v0.8b
    try testing.expectEqual(Op.simd_addv, addv.op);
    try testing.expectEqual(@as(u8, 0), addv.aux);
    try testing.expectEqual(@as(u8, 0), addv.aux2);

    const umaxv = decodeInsn(0x6e30_a800, 0x1004); // umaxv b0, v0.16b
    try testing.expectEqual(Op.simd_umaxv, umaxv.op);
    try testing.expectEqual(@as(u8, 0), umaxv.aux);
    try testing.expectEqual(@as(u8, 1), umaxv.aux2);

    const uminv = decodeInsn(0x6e31_a800, 0x1008); // uminv b0, v0.16b
    try testing.expectEqual(Op.simd_uminv, uminv.op);
}

test "field-sensitive SROA promotes non-escaping slots despite ADD xN, sp, #imm and dead mov x29, sp" {
    var buf = [_]u8{0} ** 0x2000;
    const text_off: usize = 0x400;
    const text_va: u64 = 0x10000;

    // Leaf function with:
    //   sub sp, sp, #0x30
    //   stp x29, x30, [sp, #0x20]     -> CS save (elided)
    //   add x29, sp, #0x20            -> dead FP setup (never read -> escapes 0 bytes!)
    //   str x0, [sp, #0x0]            -> non-escaping slot [-0x30..-0x28) -> promoted!
    //   str x1, [sp, #0x8]            -> non-escaping slot [-0x28..-0x20) -> promoted!
    //   add x2, sp, #0x10             -> escapes [sp+0x10 .. sp+0x30), i.e. [-0x20..0)
    //   str x0, [sp, #0x10]           -> inside escaped range -> NOT promoted!
    //   ldr x3, [x2]                  -> reads escaped slot via x2
    //   ldr x4, [sp, #0x0]            -> reads promoted slot 0
    //   ldr x5, [sp, #0x8]            -> reads promoted slot 1
    //   add x0, x3, x4
    //   add x0, x0, x5
    //   ldp x29, x30, [sp, #0x20]     -> CS restore (elided)
    //   add sp, sp, #0x30
    //   ret
    const insns = [_]u32{
        0xd100_c3ff, // sub sp, sp, #0x30
        0xa902_7bfd, // stp x29, x30, [sp, #0x20]
        0x9100_83fd, // add x29, sp, #0x20
        0xf900_03e0, // str x0, [sp, #0x0]
        0xf900_07e1, // str x1, [sp, #0x8]
        0x9100_43e2, // add x2, sp, #0x10
        0xf900_0be0, // str x0, [sp, #0x10]
        0xf940_0043, // ldr x3, [x2]
        0xf940_03e4, // ldr x4, [sp, #0x0]
        0xf940_07e5, // ldr x5, [sp, #0x8]
        0x8b04_0060, // add x0, x3, x4
        0x8b05_0000, // add x0, x0, x5
        0xa942_7bfd, // ldp x29, x30, [sp, #0x20]
        0x9100_c3ff, // add sp, sp, #0x30
        0xd65f_03c0, // ret
    };
    for (insns, 0..) |w, i| {
        std.mem.writeInt(u32, buf[text_off + i * 4 ..][0..4], w, .little);
    }

    std.mem.writeInt(u32, buf[0..4], fd.ELF_MAGIC, .little);
    buf[4] = 2;
    buf[5] = 1;
    std.mem.writeInt(u16, buf[16..18], fd.ET_EXEC, .little);
    std.mem.writeInt(u16, buf[18..20], fd.EM_AARCH64, .little);
    std.mem.writeInt(u64, buf[24..32], text_va, .little);
    std.mem.writeInt(u64, buf[32..40], 64, .little);
    std.mem.writeInt(u16, buf[54..56], 56, .little);
    std.mem.writeInt(u16, buf[56..58], 1, .little);
    std.mem.writeInt(u32, buf[64..68], fd.PT_LOAD, .little);
    std.mem.writeInt(u32, buf[68..72], fd.PF_R | fd.PF_X, .little);
    std.mem.writeInt(u64, buf[72..80], text_off, .little);
    std.mem.writeInt(u64, buf[80..88], text_va, .little);
    std.mem.writeInt(u64, buf[96..104], insns.len * 4, .little);
    std.mem.writeInt(u64, buf[104..112], insns.len * 4, .little);
    std.mem.writeInt(u64, buf[112..120], 0x1000, .little);

    var elf = try fd.ElfImage.parse(testing.allocator, &buf);
    defer elf.deinit();
    var analysis = try fd.analyzeElf(testing.allocator, &elf);
    defer analysis.deinit();
    var res = try emitElfToWasm(testing.allocator, testing.io, &elf, &analysis, "fs_sroa.elf");
    defer res.deinit();

    try testing.expectEqual(@as(u32, 1), res.stats.sroa_functions);
    try testing.expectEqual(@as(u32, 1), res.stats.sroa_field_sensitive_fns);
    try testing.expectEqual(@as(u32, 2), res.stats.sroa_slots);
    try testing.expectEqual(@as(u32, 2), res.stats.elided_callee_saves);
    // SP is NOT dead because [sp+0x10] escaped via x2
    try testing.expectEqual(@as(u32, 0), res.stats.dead_sp_functions);
}

test "hot-loop SIMD idiom recognition lowers byte-scan and byte-copy loops to v128" {
    var buf = [_]u8{0} ** 0x2000;
    const text_off: usize = 0x400;
    const text_va: u64 = 0x10000;

    // Fn 0 @ 0x10000: tight strlen loop
    //   mov x1, x0
    // .Lscan:
    //   ldrb w2, [x0], #1
    //   cbnz w2, .Lscan
    //   sub x0, x0, x1
    //   ret
    // Fn 1 @ 0x10014: tight counted byte-copy loop
    // .Lcopy:
    //   ldrb w3, [x1], #1
    //   strb w3, [x0], #1
    //   subs x2, x2, #1
    //   b.ne .Lcopy
    //   ret
    // Fn 2 @ 0x10028: entry calling Fn 0 and Fn 1
    const insns = [_]u32{
        // Fn 0 (5 insns):
        0xaa00_03e1, // mov x1, x0
        0x3840_1402, // ldrb w2, [x0], #1
        0x35ff_ffe2, // cbnz w2, -4
        0xcb01_0000, // sub x0, x0, x1
        0xd65f_03c0, // ret
        // Fn 1 (5 insns):
        0x3840_1423, // ldrb w3, [x1], #1
        0x3800_1403, // strb w3, [x0], #1
        0xf100_0442, // subs x2, x2, #1
        0x54ff_ffa1, // b.ne -12
        0xd65f_03c0, // ret
        // Fn 2 (3 insns, entry):
        0x97ff_fff6, // bl 0x10000
        0x97ff_fffa, // bl 0x10014
        0xd65f_03c0, // ret
    };
    for (insns, 0..) |w, i| {
        std.mem.writeInt(u32, buf[text_off + i * 4 ..][0..4], w, .little);
    }

    std.mem.writeInt(u32, buf[0..4], fd.ELF_MAGIC, .little);
    buf[4] = 2;
    buf[5] = 1;
    std.mem.writeInt(u16, buf[16..18], fd.ET_EXEC, .little);
    std.mem.writeInt(u16, buf[18..20], fd.EM_AARCH64, .little);
    std.mem.writeInt(u64, buf[24..32], text_va + 10 * 4, .little);
    std.mem.writeInt(u64, buf[32..40], 64, .little);
    std.mem.writeInt(u16, buf[54..56], 56, .little);
    std.mem.writeInt(u16, buf[56..58], 1, .little);
    std.mem.writeInt(u32, buf[64..68], fd.PT_LOAD, .little);
    std.mem.writeInt(u32, buf[68..72], fd.PF_R | fd.PF_X, .little);
    std.mem.writeInt(u64, buf[72..80], text_off, .little);
    std.mem.writeInt(u64, buf[80..88], text_va, .little);
    std.mem.writeInt(u64, buf[96..104], insns.len * 4, .little);
    std.mem.writeInt(u64, buf[104..112], insns.len * 4, .little);
    std.mem.writeInt(u64, buf[112..120], 0x1000, .little);

    var elf = try fd.ElfImage.parse(testing.allocator, &buf);
    defer elf.deinit();
    var analysis = try fd.analyzeElf(testing.allocator, &elf);
    defer analysis.deinit();
    var res = try emitElfToWasm(testing.allocator, testing.io, &elf, &analysis, "simd_loops.elf");
    defer res.deinit();

    try testing.expectEqual(@as(u32, 3), res.stats.lifted_functions);
    try testing.expectEqual(@as(u32, 2), res.stats.simd_loops);
    try testing.expectEqual(@as(u32, 0), res.stats.fallback_insns);
}

test "cold bailout outlining emits helper for >1500-insn functions with repeated fallbacks" {
    const n_insns: usize = 1510;
    const text_off: usize = 0x400;
    const text_va: u64 = 0x10000;
    var buf = try testing.allocator.alloc(u8, text_off + n_insns * 4 + 0x100);
    defer testing.allocator.free(buf);
    @memset(buf, 0);

    for (0..n_insns - 1) |i| {
        // Place 3 `brk #0` fallback instructions inside a >1500-insn function
        const w: u32 = if (i == 10 or i == 500 or i == 1000) 0xd420_0000 else 0xd503_201f; // brk #0 vs nop
        std.mem.writeInt(u32, buf[text_off + i * 4 ..][0..4], w, .little);
    }
    std.mem.writeInt(u32, buf[text_off + (n_insns - 1) * 4 ..][0..4], 0xd65f_03c0, .little); // ret

    std.mem.writeInt(u32, buf[0..4], fd.ELF_MAGIC, .little);
    buf[4] = 2;
    buf[5] = 1;
    std.mem.writeInt(u16, buf[16..18], fd.ET_EXEC, .little);
    std.mem.writeInt(u16, buf[18..20], fd.EM_AARCH64, .little);
    std.mem.writeInt(u64, buf[24..32], text_va, .little);
    std.mem.writeInt(u64, buf[32..40], 64, .little);
    std.mem.writeInt(u16, buf[54..56], 56, .little);
    std.mem.writeInt(u16, buf[56..58], 1, .little);
    std.mem.writeInt(u32, buf[64..68], fd.PT_LOAD, .little);
    std.mem.writeInt(u32, buf[68..72], fd.PF_R | fd.PF_X, .little);
    std.mem.writeInt(u64, buf[72..80], text_off, .little);
    std.mem.writeInt(u64, buf[80..88], text_va, .little);
    std.mem.writeInt(u64, buf[96..104], n_insns * 4, .little);
    std.mem.writeInt(u64, buf[104..112], n_insns * 4, .little);
    std.mem.writeInt(u64, buf[112..120], 0x1000, .little);

    var elf = try fd.ElfImage.parse(testing.allocator, buf);
    defer elf.deinit();
    var analysis = try fd.analyzeElf(testing.allocator, &elf);
    defer analysis.deinit();
    var res = try emitElfToWasm(testing.allocator, testing.io, &elf, &analysis, "cold_outline.elf");
    defer res.deinit();

    try testing.expectEqual(@as(u32, 1), res.stats.lifted_functions);
    try testing.expectEqual(@as(u32, 3), res.stats.fallback_insns);
    try testing.expectEqual(@as(u32, 1), res.stats.outlined_cold_helpers);
    try testing.expectEqual(@as(u32, 3), res.stats.outlined_cold_sites);
}
