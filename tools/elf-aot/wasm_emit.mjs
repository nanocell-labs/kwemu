// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//
// Zero-Dependency Wasm 3.0 Binary Emitter for Whole-Function AArch64 ELF -> Wasm AOT.
// Supports 4 ablation modes on identical decoded AArch64 IR:
//   - "bb-emu"         : Basic-block style (per-BB kw_regs reload/spill, full NZCV, per-load hw_perm, kw_regs call ABI)
//   - "whole-fn"       : + Whole-function CFG + SSA register locals + cross-BB dead NZCV / compare fusion + native loops
//   - "whole-fn-abi"   : + Native Wasm `call` / `return` / `return_call` (M5 hardware RAS) + Register-Passing ABI
//   - "whole-fn-hoist" : + Loop-Invariant & [sp] Stack-Frame `hw_perm[]` Hoisting (0 redundant perm checks!)
//
// Supports two ABI versions:
//   - abiVersion = 1 (default, backward-compatible):
//       regABI: (param x0..x7 sp regs_ptr perm_base) (result i64)
//       memABI: (param regs_ptr perm_base) (result)
//   - abiVersion = 2 (Whole-Program v2 with PIE $g_elf_base, $g_seg_valid, BR br_table, in-Wasm BLR call_indirect,
//                     seamless per-PC bailout / optional hostHelpers in-place re-entry):
//       regABI: (param x0..x7 sp regs_ptr perm_base) (result i64 i32) -> (val_or_pc, status)
//       memABI: (param regs_ptr perm_base) (result i64 i32)           -> (val_or_pc, status)
//
// Memory contract (100% compatible with kwemu CAP_HW_MMU / stock Wasmtime 52.0.1):
//   - memory 0 (`env.memory`)   : host/emulator memory (kw_regs at 0x0, hw_perm[(1<<20)+2] at PERM_BASE = 0x10000)
//   - memory 1 (`env.guest_va`) : 4 GiB memory32 hardware-aliased guest VA aperture

import { readFileSync } from "node:fs";
import { insnDefGprs, insnUseGprs, insnDefVecs, insnUseVecs, refineSroaInterprocedural } from "./cfg_analyze.mjs";
import { emitLibcIntrinsicBody, INTRINSIC_ABI } from "./simd_intrinsics.mjs";

export const KW_REGS_X_OFF = 0;
export const KW_REGS_SP_OFF = 248;
export const KW_REGS_PC_OFF = 256;
export const KW_REGS_NZCV_OFF = 264;
export const KW_REGS_FPCR_OFF = 268;
export const KW_REGS_FPSR_OFF = 272;
export const KW_REGS_TPIDR_OFF = 280;
export const KW_REGS_V_OFF = 288;
export const HW_PERM_BASE = 0x10000;

// v2 Multi-Value status codes (exact match with aot_pack.rs BailoutReason)
export const BAILOUT_OK = 0;
export const BAILOUT_SVC = 1;
export const BAILOUT_UNLIFTED = 2;
export const BAILOUT_INDIRECT = 3;
export const BAILOUT_FAULT = 4;
export const BAILOUT_EPOCH = 5;
export const BAILOUT_SMC = 6;

// Wasm value types
const I32 = 0x7f;
const I64 = 0x7e;
const F32 = 0x7d;
const F64 = 0x7c;
const V128 = 0x7b;
const FUNCREF = 0x70;
const VOID = 0x40;

// ---- Binary encoding helpers ----
class ByteBuf {
  constructor() {
    this.bytes = [];
  }
  u8(v) {
    this.bytes.push(v & 0xff);
  }
  raw(arr) {
    for (let i = 0; i < arr.length; i++) this.bytes.push(arr[i] & 0xff);
  }
  uleb(v) {
    let x = v >>> 0;
    do {
      let b = x & 0x7f;
      x >>>= 7;
      if (x !== 0) b |= 0x80;
      this.bytes.push(b);
    } while (x !== 0);
  }
  sleb32(v) {
    let x = v | 0;
    while (true) {
      const b = x & 0x7f;
      x >>= 7;
      if ((x === 0 && (b & 0x40) === 0) || (x === -1 && (b & 0x40) !== 0)) {
        this.bytes.push(b);
        break;
      }
      this.bytes.push(b | 0x80);
    }
  }
  sleb64(v) {
    let x = BigInt.asIntN(64, BigInt(v));
    while (true) {
      const b = Number(x & 0x7fn);
      x >>= 7n;
      if ((x === 0n && (b & 0x40) === 0) || (x === -1n && (b & 0x40) !== 0)) {
        this.bytes.push(b);
        break;
      }
      this.bytes.push(b | 0x80);
    }
  }
  f32(val) {
    const ab = new ArrayBuffer(4);
    new DataView(ab).setFloat32(0, val, true);
    this.raw(new Uint8Array(ab));
  }
  f64(val) {
    const ab = new ArrayBuffer(8);
    new DataView(ab).setFloat64(0, val, true);
    this.raw(new Uint8Array(ab));
  }
  str(s) {
    const enc = Buffer.from(s, "utf8");
    this.uleb(enc.length);
    this.raw(enc);
  }
  section(id, body) {
    this.u8(id);
    this.uleb(body.bytes.length);
    this.raw(body.bytes);
  }
  toUint8Array() {
    return Uint8Array.from(this.bytes);
  }
}

// Wasm opcodes
const OP = {
  unreachable: 0x00,
  nop: 0x01,
  block: 0x02,
  loop: 0x03,
  if_: 0x04,
  else_: 0x05,
  end: 0x0b,
  br: 0x0c,
  br_if: 0x0d,
  br_table: 0x0e,
  ret: 0x0f,
  call: 0x10,
  call_indirect: 0x11,
  return_call: 0x12,
  return_call_indirect: 0x13,
  call_ref: 0x14,
  return_call_ref: 0x15,
  drop: 0x1a,
  select: 0x1b,
  local_get: 0x20,
  local_set: 0x21,
  local_tee: 0x22,
  global_get: 0x23,
  global_set: 0x24,
  table_get: 0x25,
  ref_func: 0xd2,
  i32_load: 0x28,
  i64_load: 0x29,
  f32_load: 0x2a,
  f64_load: 0x2b,
  i32_load8_s: 0x2c,
  i32_load8_u: 0x2d,
  i32_load16_s: 0x2e,
  i32_load16_u: 0x2f,
  i64_load8_s: 0x30,
  i64_load8_u: 0x31,
  i64_load16_s: 0x32,
  i64_load16_u: 0x33,
  i64_load32_s: 0x34,
  i64_load32_u: 0x35,
  i32_store: 0x36,
  i64_store: 0x37,
  f32_store: 0x38,
  f64_store: 0x39,
  i32_store8: 0x3a,
  i32_store16: 0x3b,
  i64_store8: 0x3c,
  i64_store16: 0x3d,
  i64_store32: 0x3e,
  i32_const: 0x41,
  i64_const: 0x42,
  f32_const: 0x43,
  f64_const: 0x44,
  i32_eqz: 0x45,
  i32_eq: 0x46,
  i32_ne: 0x47,
  i32_lt_s: 0x48,
  i32_lt_u: 0x49,
  i32_gt_s: 0x4a,
  i32_gt_u: 0x4b,
  i32_le_s: 0x4c,
  i32_le_u: 0x4d,
  i32_ge_s: 0x4e,
  i32_ge_u: 0x4f,
  i64_eqz: 0x50,
  i64_eq: 0x51,
  i64_ne: 0x52,
  i64_lt_s: 0x53,
  i64_lt_u: 0x54,
  i64_gt_s: 0x55,
  i64_gt_u: 0x56,
  i64_le_s: 0x57,
  i64_le_u: 0x58,
  i64_ge_s: 0x59,
  i64_ge_u: 0x5a,
  f32_eq: 0x5b,
  f32_ne: 0x5c,
  f32_lt: 0x5d,
  f32_gt: 0x5e,
  f32_le: 0x5f,
  f32_ge: 0x60,
  f64_eq: 0x61,
  f64_ne: 0x62,
  f64_lt: 0x63,
  f64_gt: 0x64,
  f64_le: 0x65,
  f64_ge: 0x66,
  i32_clz: 0x67,
  i32_add: 0x6a,
  i32_sub: 0x6b,
  i32_mul: 0x6c,
  i32_div_s: 0x6d,
  i32_div_u: 0x6e,
  i32_and: 0x71,
  i32_or: 0x72,
  i32_xor: 0x73,
  i32_shl: 0x74,
  i32_shr_s: 0x75,
  i32_shr_u: 0x76,
  i32_rotr: 0x78,
  i64_clz: 0x79,
  i64_add: 0x7c,
  i64_sub: 0x7d,
  i64_mul: 0x7e,
  i64_div_s: 0x7f,
  i64_div_u: 0x80,
  i64_and: 0x83,
  i64_or: 0x84,
  i64_xor: 0x85,
  i64_shl: 0x86,
  i64_shr_s: 0x87,
  i64_shr_u: 0x88,
  i64_rotr: 0x8a,
  f32_abs: 0x8b,
  f32_neg: 0x8c,
  f32_ceil: 0x8d,
  f32_floor: 0x8e,
  f32_trunc: 0x8f,
  f32_nearest: 0x90,
  f32_sqrt: 0x91,
  f32_add: 0x92,
  f32_sub: 0x93,
  f32_mul: 0x94,
  f32_div: 0x95,
  f32_min: 0x96,
  f32_max: 0x97,
  f64_abs: 0x99,
  f64_neg: 0x9a,
  f64_ceil: 0x9b,
  f64_floor: 0x9c,
  f64_trunc: 0x9d,
  f64_nearest: 0x9e,
  f64_sqrt: 0x9f,
  f64_add: 0xa0,
  f64_sub: 0xa1,
  f64_mul: 0xa2,
  f64_div: 0xa3,
  f64_min: 0xa4,
  f64_max: 0xa5,
  i32_wrap_i64: 0xa7,
  i32_trunc_f32_s: 0xa8,
  i32_trunc_f32_u: 0xa9,
  i32_trunc_f64_s: 0xaa,
  i32_trunc_f64_u: 0xab,
  i64_extend_i32_s: 0xac,
  i64_extend_i32_u: 0xad,
  i64_trunc_f32_s: 0xae,
  i64_trunc_f32_u: 0xaf,
  i64_trunc_f64_s: 0xb0,
  i64_trunc_f64_u: 0xb1,
  f32_convert_i32_s: 0xb2,
  f32_convert_i32_u: 0xb3,
  f32_convert_i64_s: 0xb4,
  f32_convert_i64_u: 0xb5,
  f32_demote_f64: 0xb6,
  f64_convert_i32_s: 0xb7,
  f64_convert_i32_u: 0xb8,
  f64_convert_i64_s: 0xb9,
  f64_convert_i64_u: 0xba,
  f64_promote_f32: 0xbb,
  i32_reinterpret_f32: 0xbc,
  i64_reinterpret_f64: 0xbd,
  f32_reinterpret_i32: 0xbe,
  f64_reinterpret_i64: 0xbf,
  i32_extend8_s: 0xc0,
  i32_extend16_s: 0xc1,
  i64_extend8_s: 0xc2,
  i64_extend16_s: 0xc3,
  i64_extend32_s: 0xc4,
  misc_prefix: 0xfc,
  // Saturating float-to-int truncations (under 0xfc)
  i32_trunc_sat_f32_s: 0x00,
  i32_trunc_sat_f32_u: 0x01,
  i32_trunc_sat_f64_s: 0x02,
  i32_trunc_sat_f64_u: 0x03,
  i64_trunc_sat_f32_s: 0x04,
  i64_trunc_sat_f32_u: 0x05,
  i64_trunc_sat_f64_s: 0x06,
  i64_trunc_sat_f64_u: 0x07,
  memory_copy: 0x0a,
  memory_fill: 0x0b,
  // Wasm3 wide-arithmetic (under 0xfc)
  i64_add128: 0x13,
  i64_sub128: 0x14,
  i64_mul_wide_s: 0x15,
  i64_mul_wide_u: 0x16,
  simd_prefix: 0xfd,
  // SIMD opcodes (under 0xfd)
  v128_load: 0x00,
  v128_store: 0x0b,
  v128_const: 0x0c,
  i8x16_shuffle: 0x0d,
  i8x16_swizzle: 0x0e,
  i8x16_splat: 0x0f,
  i16x8_splat: 0x10,
  i32x4_splat: 0x11,
  i64x2_splat: 0x12,
  f32x4_splat: 0x13,
  f64x2_splat: 0x14,
  i8x16_extract_lane_s: 0x15,
  i8x16_extract_lane_u: 0x16,
  i8x16_replace_lane: 0x17,
  i16x8_extract_lane_s: 0x18,
  i16x8_extract_lane_u: 0x19,
  i16x8_replace_lane: 0x1a,
  i32x4_extract_lane: 0x1b,
  i32x4_replace_lane: 0x1c,
  i64x2_extract_lane: 0x1d,
  i64x2_replace_lane: 0x1e,
  f32x4_extract_lane: 0x1f,
  f32x4_replace_lane: 0x20,
  f64x2_extract_lane: 0x21,
  f64x2_replace_lane: 0x22,
  i8x16_eq: 0x23,
  i8x16_ne: 0x24,
  i8x16_lt_s: 0x25,
  i8x16_lt_u: 0x26,
  i8x16_gt_s: 0x27,
  i8x16_gt_u: 0x28,
  i8x16_le_s: 0x29,
  i8x16_le_u: 0x2a,
  i8x16_ge_s: 0x2b,
  i8x16_ge_u: 0x2c,
  i16x8_eq: 0x2d,
  i16x8_ne: 0x2e,
  i16x8_lt_s: 0x2f,
  i16x8_lt_u: 0x30,
  i16x8_gt_s: 0x31,
  i16x8_gt_u: 0x32,
  i16x8_le_s: 0x33,
  i16x8_le_u: 0x34,
  i16x8_ge_s: 0x35,
  i16x8_ge_u: 0x36,
  i32x4_eq: 0x37,
  i32x4_ne: 0x38,
  i32x4_lt_s: 0x39,
  i32x4_lt_u: 0x3a,
  i32x4_gt_s: 0x3b,
  i32x4_gt_u: 0x3c,
  i32x4_le_s: 0x3d,
  i32x4_le_u: 0x3e,
  i32x4_ge_s: 0x3f,
  i32x4_ge_u: 0x40,
  v128_not: 0x4d,
  v128_and: 0x4e,
  v128_andnot: 0x4f,
  v128_or: 0x50,
  v128_xor: 0x51,
  v128_bitselect: 0x52,
  v128_any_true: 0x53,
  v128_store8_lane: 0x58,
  v128_store16_lane: 0x59,
  v128_store32_lane: 0x5a,
  v128_store64_lane: 0x5b,
  v128_load32_zero: 0x5c,
  v128_load64_zero: 0x5d,
  i8x16_abs: 0x60,
  i8x16_neg: 0x61,
  i8x16_popcnt: 0x62,
  i8x16_bitmask: 0x64,
  i8x16_shl: 0x6b,
  i8x16_shr_s: 0x6c,
  i8x16_shr_u: 0x6d,
  i8x16_add: 0x6e,
  i8x16_sub: 0x71,
  i8x16_min_s: 0x76,
  i8x16_min_u: 0x77,
  i8x16_max_s: 0x78,
  i8x16_max_u: 0x79,
  i16x8_abs: 0x80,
  i16x8_neg: 0x81,
  i16x8_extend_low_i8x16_s: 0x87,
  i16x8_extend_high_i8x16_s: 0x88,
  i16x8_extend_low_i8x16_u: 0x89,
  i16x8_extend_high_i8x16_u: 0x8a,
  i16x8_shl: 0x8b,
  i16x8_shr_s: 0x8c,
  i16x8_shr_u: 0x8d,
  i16x8_add: 0x8e,
  i16x8_sub: 0x91,
  i16x8_mul: 0x95,
  i16x8_min_s: 0x96,
  i16x8_min_u: 0x97,
  i16x8_max_s: 0x98,
  i16x8_max_u: 0x99,
  i16x8_extmul_low_i8x16_s: 0x9c,
  i16x8_extmul_high_i8x16_s: 0x9d,
  i16x8_extmul_low_i8x16_u: 0x9e,
  i16x8_extmul_high_i8x16_u: 0x9f,
  i32x4_abs: 0xa0,
  i32x4_neg: 0xa1,
  i32x4_extend_low_i16x8_s: 0xa7,
  i32x4_extend_high_i16x8_s: 0xa8,
  i32x4_extend_low_i16x8_u: 0xa9,
  i32x4_extend_high_i16x8_u: 0xaa,
  i32x4_shl: 0xab,
  i32x4_shr_s: 0xac,
  i32x4_shr_u: 0xad,
  i32x4_add: 0xae,
  i32x4_dot_i16x8_s: 0xba,
  i32x4_sub: 0xb1,
  i32x4_mul: 0xb5,
  i32x4_min_s: 0xb6,
  i32x4_min_u: 0xb7,
  i32x4_max_s: 0xb8,
  i32x4_max_u: 0xb9,
  i32x4_extmul_low_i16x8_s: 0xbc,
  i32x4_extmul_high_i16x8_s: 0xbd,
  i32x4_extmul_low_i16x8_u: 0xbe,
  i32x4_extmul_high_i16x8_u: 0xbf,
  i64x2_abs: 0xc0,
  i64x2_neg: 0xc1,
  i64x2_extend_low_i32x4_s: 0xc7,
  i64x2_extend_high_i32x4_s: 0xc8,
  i64x2_extend_low_i32x4_u: 0xc9,
  i64x2_extend_high_i32x4_u: 0xca,
  i64x2_shl: 0xcb,
  i64x2_shr_s: 0xcc,
  i64x2_shr_u: 0xcd,
  i64x2_add: 0xce,
  i64x2_sub: 0xd1,
  i64x2_mul: 0xd5,
  i64x2_eq: 0xd6,
  i64x2_ne: 0xd7,
  i64x2_lt_s: 0xd8,
  i64x2_gt_s: 0xd9,
  i64x2_le_s: 0xda,
  i64x2_ge_s: 0xdb,
  i64x2_extmul_low_i32x4_s: 0xdc,
  i64x2_extmul_high_i32x4_s: 0xdd,
  i64x2_extmul_low_i32x4_u: 0xde,
  i64x2_extmul_high_i32x4_u: 0xdf,
  f32x4_abs: 0xe0,
  f32x4_neg: 0xe1,
  f32x4_add: 0xe4,
  f32x4_sub: 0xe5,
  f32x4_mul: 0xe6,
  f32x4_div: 0xe7,
  f64x2_abs: 0xec,
  f64x2_neg: 0xed,
  f64x2_add: 0xf0,
  f64x2_sub: 0xf1,
  f64x2_mul: 0xf2,
  f64x2_div: 0xf3,
  i32x4_trunc_sat_f32x4_s: 0xf8,
  i32x4_trunc_sat_f32x4_u: 0xf9,
  f32x4_convert_i32x4_s: 0xfa,
  f32x4_convert_i32x4_u: 0xfb,
  i32x4_trunc_sat_f64x2_s_zero: 0xfc,
  i32x4_trunc_sat_f64x2_u_zero: 0xfd,
  f64x2_convert_low_i32x4_s: 0xfe,
  f64x2_convert_low_i32x4_u: 0xff,
};

// Emit multi-memory memarg (memIdx=0 standard, memIdx=1 sets bit 6 of align)
function emitMemArg(b, alignLog2, offset, memIdx = 0) {
  if (memIdx === 0) {
    b.uleb(alignLog2);
    b.uleb(offset >>> 0);
  } else {
    b.uleb(alignLog2 | 0x40);
    b.uleb(memIdx);
    b.uleb(offset >>> 0);
  }
}

function emitSimd(b, simdOp) {
  b.u8(OP.simd_prefix);
  b.uleb(simdOp);
}

function emitMisc(b, miscOp) {
  b.u8(OP.misc_prefix);
  b.uleb(miscOp);
}

function emitZeroV128(b) {
  emitSimd(b, OP.v128_const);
  for (let i = 0; i < 16; i++) b.u8(0);
}

// Allocate Wasm local indices for a lifted function (supports compact native AAPCS64 param lists + SROA slots!)
function makeLocalMap(regABI, unifiedVec, usesFpRegs, fnSig = null, sroaSlots = null) {
  const map = {
    regABI,
    unifiedVec,
    usesFpRegs,
    gpr: new Array(32).fill(-1),
    d: new Array(32).fill(-1),
    v: new Array(32).fill(-1),
    sroaSlot: [],
    regsPtr: -1,
    permBase: -1,
  };
  let idx = 0;
  map.localDecls = [];
  const addLocals = (count, type) => {
    const start = idx;
    if (count > 0) {
      map.localDecls.push([count, type]);
      idx += count;
    }
    return start;
  };

  if (fnSig) {
    // Native AAPCS64 exact parameter list: only live-in GPRs from x0..x8 + optional sp + optional regsPtr + optional permBase!
    for (let r = 0; r <= 8; r++) {
      if (fnSig.inGprMask & (1 << r)) map.gpr[r] = idx++;
    }
    if (fnSig.needsSp) map.gpr[31] = idx++;
    if (fnSig.needsRegsPtr) map.regsPtr = idx++;
    if (fnSig.needsPermBase) map.permBase = idx++;
    map.paramCount = idx;
    // Allocate non-param GPR locals ONLY for registers actually needed (or all 32 if compactMask not set)
    const allocMask = fnSig.allocGprMask != null ? (fnSig.allocGprMask >>> 0) : 0xffffffff;
    const missingGprs = [];
    for (let r = 0; r < 32; r++) {
      if (map.gpr[r] < 0 && (allocMask & (1 << r))) missingGprs.push(r);
    }
    if (missingGprs.length > 0) {
      const start = addLocals(missingGprs.length, I64);
      for (let i = 0; i < missingGprs.length; i++) map.gpr[missingGprs[i]] = start + i;
    }
  } else if (regABI) {
    for (let r = 0; r < 8; r++) map.gpr[r] = idx++;
    map.gpr[31] = idx++; // sp
    map.regsPtr = idx++;
    map.permBase = idx++;
    map.paramCount = idx;
    const gStart = addLocals(23, I64); // x8..x30
    for (let r = 8; r <= 30; r++) map.gpr[r] = gStart + (r - 8);
  } else {
    map.regsPtr = idx++;
    map.permBase = idx++;
    map.paramCount = idx;
    const gStart = addLocals(32, I64);
    for (let r = 0; r < 32; r++) map.gpr[r] = gStart + r;
  }

  // Only allocate FP / SIMD locals if the function actually touches them (and only used lanes when compact!)
  if (usesFpRegs) {
    const allocVecMask = fnSig?.allocVecMask != null ? (fnSig.allocVecMask >>> 0) : 0xffffffff;
    const usedVecs = [];
    for (let r = 0; r < 32; r++) {
      if (allocVecMask & (1 << r)) usedVecs.push(r);
    }
    if (!unifiedVec) {
      const dStart = addLocals(usedVecs.length, F64);
      for (let i = 0; i < usedVecs.length; i++) map.d[usedVecs[i]] = dStart + i;
    } else {
      const vStart = addLocals(usedVecs.length, V128);
      for (let i = 0; i < usedVecs.length; i++) map.v[usedVecs[i]] = vStart + i;
      const vtStart = addLocals(4, V128);
      map.vtmp0 = vtStart;
      map.vtmp1 = vtStart + 1;
      map.vtmp2 = vtStart + 2;
      map.vtmp3 = vtStart + 3;
    }
  }

  // Allocate promoted non-escaping stack-slot SROA locals
  if (sroaSlots && sroaSlots.length > 0) {
    const byType = { i64: [], f64: [], f32: [], v128: [] };
    for (const sl of sroaSlots) byType[sl.wasmType].push(sl);
    for (const [tyName, wasmTy] of [["i64", I64], ["f64", F64], ["f32", F32], ["v128", V128]]) {
      const arr = byType[tyName];
      if (arr.length > 0) {
        const st = addLocals(arr.length, wasmTy);
        for (let i = 0; i < arr.length; i++) map.sroaSlot[arr[i].slotId] = st + i;
      }
    }
  }

  const i64TmpStart = addLocals(11, I64);
  map.va = i64TmpStart;
  map.tmp0 = i64TmpStart + 1;
  map.tmp1 = i64TmpStart + 2;
  map.tmp2 = i64TmpStart + 3;
  map.tmp3 = i64TmpStart + 4;
  map.tmp4 = i64TmpStart + 5;
  map.jtTable = i64TmpStart + 6;
  map.callRes = i64TmpStart + 7;
  map.bailPc = i64TmpStart + 8;
  map.selOld0 = i64TmpStart + 9;
  map.selOld1 = i64TmpStart + 10;

  const i32TmpStart = addLocals(18, I32);
  map.bb = i32TmpStart;
  map.nzcv = i32TmpStart + 1;
  map.cmp = i32TmpStart + 2;
  map.va32 = i32TmpStart + 3;
  map.itmp0 = i32TmpStart + 4;
  map.itmp1 = i32TmpStart + 5;
  map.itmp2 = i32TmpStart + 6;
  map.hoistOk = i32TmpStart + 7;
  map.vpn = i32TmpStart + 8;
  map.vpnEnd = i32TmpStart + 9;
  map.jtIdx = i32TmpStart + 10;
  map.callStatus = i32TmpStart + 11;
  map.bailReason = i32TmpStart + 12;
  map.selCond = i32TmpStart + 13;
  map.base32 = [i32TmpStart + 14, i32TmpStart + 15, i32TmpStart + 16, i32TmpStart + 17];

  const f64TmpStart = addLocals(2, F64);
  map.ftmp0 = f64TmpStart;
  map.ftmp1 = f64TmpStart + 1;

  const f32TmpStart = addLocals(2, F32);
  map.stmp0 = f32TmpStart;
  map.stmp1 = f32TmpStart + 1;

  return map;
}

// ---- GPR / FP / Vec helpers ----
function getGpr(b, L, r, spAllowed = false) {
  if ((r === 31 && !spAllowed) || L.gpr[r] < 0) {
    b.u8(OP.i64_const);
    b.sleb64(0);
  } else {
    b.u8(OP.local_get);
    b.uleb(L.gpr[r]);
  }
}

function setGpr(b, L, r, spAllowed = false) {
  if ((r === 31 && !spAllowed) || L.gpr[r] < 0) {
    b.u8(OP.drop);
  } else {
    b.u8(OP.local_set);
    b.uleb(L.gpr[r]);
  }
}

function getGpr32(b, L, r, spAllowed = false) {
  if ((r === 31 && !spAllowed) || L.gpr[r] < 0) {
    b.u8(OP.i32_const);
    b.sleb32(0);
  } else {
    b.u8(OP.local_get);
    b.uleb(L.gpr[r]);
    b.u8(OP.i32_wrap_i64);
  }
}

function setGpr32(b, L, r, spAllowed = false) {
  if ((r === 31 && !spAllowed) || L.gpr[r] < 0) {
    b.u8(OP.drop);
  } else {
    b.u8(OP.i64_extend_i32_u);
    b.u8(OP.local_set);
    b.uleb(L.gpr[r]);
  }
}

function getF64(b, L, r) {
  if (!L.unifiedVec) {
    b.u8(OP.local_get); b.uleb(L.d[r]);
  } else {
    b.u8(OP.local_get); b.uleb(L.v[r]);
    emitSimd(b, OP.f64x2_extract_lane); b.u8(0);
  }
}

function setF64(b, L, r) {
  if (!L.unifiedVec) {
    b.u8(OP.local_set); b.uleb(L.d[r]);
  } else {
    // ARM64 scalar D writes zero upper 64 bits of V[r]
    b.u8(OP.local_set); b.uleb(L.ftmp0);
    emitZeroV128(b);
    b.u8(OP.local_get); b.uleb(L.ftmp0);
    emitSimd(b, OP.f64x2_replace_lane); b.u8(0);
    b.u8(OP.local_set); b.uleb(L.v[r]);
  }
}

function getF32(b, L, r) {
  b.u8(OP.local_get); b.uleb(L.v[r]);
  emitSimd(b, OP.f32x4_extract_lane); b.u8(0);
}

function setF32(b, L, r) {
  // ARM64 scalar S writes zero upper 96 bits of V[r]
  b.u8(OP.local_set); b.uleb(L.stmp0);
  emitZeroV128(b);
  b.u8(OP.local_get); b.uleb(L.stmp0);
  emitSimd(b, OP.f32x4_replace_lane); b.u8(0);
  b.u8(OP.local_set); b.uleb(L.v[r]);
}

function maskQ0(b, Q) {
  if (Q === 0) {
    // 64-bit NEON D-reg result clears upper 64 bits
    b.u8(OP.i64_const); b.sleb64(0);
    emitSimd(b, OP.i64x2_replace_lane); b.u8(1);
  }
}

// Emit PC-relative constant relocated by $g_elf_base (in v2)
function emitRelocConst(b, ctx, addr) {
  b.u8(OP.i64_const); b.sleb64(addr);
  if (ctx.abiVersion >= 2 && ctx.elfBaseGlobalIdx >= 0) {
    b.u8(OP.global_get); b.uleb(ctx.elfBaseGlobalIdx);
    b.u8(OP.i64_add);
  }
}

// Emit hardware-MMU permission check for [L.va, L.va + size) on memory 0 hw_perm[]
// Leaves i32 va32 on stack!
function emitHwPermCheck(b, L, isWrite, size) {
  const bit = isWrite ? 2 : 1;
  b.u8(OP.local_get); b.uleb(L.va);
  b.u8(OP.i32_wrap_i64);
  b.u8(OP.local_tee); b.uleb(L.va32);
  b.u8(OP.i32_const); b.sleb32(12);
  b.u8(OP.i32_shr_u);
  b.u8(OP.local_get); b.uleb(L.permBase);
  b.u8(OP.i32_add);
  b.u8(OP.i32_load8_u); emitMemArg(b, 0, 0, 0);
  b.u8(OP.i32_const); b.sleb32(bit);
  b.u8(OP.i32_and);
  b.u8(OP.i32_const); b.sleb32(bit);
  b.u8(OP.i32_xor);
  b.u8(OP.local_get); b.uleb(L.va);
  b.u8(OP.i64_const); b.sleb64(32);
  b.u8(OP.i64_shr_u);
  b.u8(OP.i32_wrap_i64);
  b.u8(OP.i32_or);
  if (size > 1) {
    b.u8(OP.local_get); b.uleb(L.va32);
    b.u8(OP.i32_const); b.sleb32(4095);
    b.u8(OP.i32_and);
    b.u8(OP.i32_const); b.sleb32(4096 - size);
    b.u8(OP.i32_gt_u);
    b.u8(OP.i32_or);
  }
  b.u8(OP.if_); b.u8(VOID);
  if (size > 1) {
    const both = isWrite ? 0x0202 : 0x0101;
    b.u8(OP.local_get); b.uleb(L.va32);
    b.u8(OP.i32_const); b.sleb32(12);
    b.u8(OP.i32_shr_u);
    b.u8(OP.local_get); b.uleb(L.permBase);
    b.u8(OP.i32_add);
    b.u8(OP.i32_load16_u); emitMemArg(b, 0, 0, 0);
    b.u8(OP.i32_const); b.sleb32(both);
    b.u8(OP.i32_and);
    b.u8(OP.i32_const); b.sleb32(both);
    b.u8(OP.i32_xor);
    b.u8(OP.local_get); b.uleb(L.va);
    b.u8(OP.i64_const); b.sleb64(32);
    b.u8(OP.i64_shr_u);
    b.u8(OP.i32_wrap_i64);
    b.u8(OP.i32_or);
    b.u8(OP.if_); b.u8(VOID);
    b.u8(OP.unreachable);
    b.u8(OP.end);
  } else {
    b.u8(OP.unreachable);
  }
  b.u8(OP.end);
  b.u8(OP.local_get); b.uleb(L.va32);
}

function emitUncheckedVa32(b, L) {
  b.u8(OP.local_get); b.uleb(L.va);
  b.u8(OP.i32_wrap_i64);
}

// Checks [L.tmp0, L.tmp1) in 4 KiB pages; sets L.hoistOk = 0 if ANY page lacks permBits or >= 2^32.
function emitRangePermCheck(b, L, permBits) {
  b.u8(OP.local_get); b.uleb(L.hoistOk);
  b.u8(OP.if_); b.u8(VOID);
  b.u8(OP.local_get); b.uleb(L.tmp0);
  b.u8(OP.local_get); b.uleb(L.tmp1);
  b.u8(OP.i64_gt_u);
  b.u8(OP.local_get); b.uleb(L.tmp1);
  b.u8(OP.i64_const); b.sleb64(0x100000000n);
  b.u8(OP.i64_gt_u);
  b.u8(OP.i32_or);
  b.u8(OP.if_); b.u8(VOID);
  b.u8(OP.i32_const); b.sleb32(0);
  b.u8(OP.local_set); b.uleb(L.hoistOk);
  b.u8(OP.else_);
  b.u8(OP.local_get); b.uleb(L.tmp0);
  b.u8(OP.local_get); b.uleb(L.tmp1);
  b.u8(OP.i64_lt_u);
  b.u8(OP.if_); b.u8(VOID);
  b.u8(OP.local_get); b.uleb(L.tmp0);
  b.u8(OP.i64_const); b.sleb64(12);
  b.u8(OP.i64_shr_u);
  b.u8(OP.i32_wrap_i64);
  b.u8(OP.local_set); b.uleb(L.vpn);
  b.u8(OP.local_get); b.uleb(L.tmp1);
  b.u8(OP.i64_const); b.sleb64(1);
  b.u8(OP.i64_sub);
  b.u8(OP.i64_const); b.sleb64(12);
  b.u8(OP.i64_shr_u);
  b.u8(OP.i32_wrap_i64);
  b.u8(OP.local_set); b.uleb(L.vpnEnd);
  b.u8(OP.block); b.u8(VOID);
  b.u8(OP.loop); b.u8(VOID);
  b.u8(OP.local_get); b.uleb(L.permBase);
  b.u8(OP.local_get); b.uleb(L.vpn);
  b.u8(OP.i32_add);
  b.u8(OP.i32_load8_u); emitMemArg(b, 0, 0, 0);
  b.u8(OP.i32_const); b.sleb32(permBits);
  b.u8(OP.i32_and);
  b.u8(OP.i32_const); b.sleb32(permBits);
  b.u8(OP.i32_ne);
  b.u8(OP.if_); b.u8(VOID);
  b.u8(OP.i32_const); b.sleb32(0);
  b.u8(OP.local_set); b.uleb(L.hoistOk);
  b.u8(OP.br); b.uleb(2);
  b.u8(OP.end);
  b.u8(OP.local_get); b.uleb(L.vpn);
  b.u8(OP.i32_const); b.sleb32(1);
  b.u8(OP.i32_add);
  b.u8(OP.local_tee); b.uleb(L.vpn);
  b.u8(OP.local_get); b.uleb(L.vpnEnd);
  b.u8(OP.i32_le_u);
  b.u8(OP.br_if); b.uleb(0);
  b.u8(OP.end);
  b.u8(OP.end);
  b.u8(OP.end);
  b.u8(OP.end);
  b.u8(OP.end);
}

// Fast 1-time function-entry [sp] stack-frame hw_perm[] check!
// Checks [sp_entry + minRelOff, sp_entry + maxRelEndOff) once at function entry.
function emitSpFrameEntryCheck(b, L, spFrame, ctx, fnAddr) {
  b.u8(OP.i32_const); b.sleb32(1);
  b.u8(OP.local_set); b.uleb(L.hoistOk);
  getGpr(b, L, 31, true);
  b.u8(OP.i64_const); b.sleb64(spFrame.minRelOff);
  b.u8(OP.i64_add);
  b.u8(OP.local_set); b.uleb(L.tmp0);
  getGpr(b, L, 31, true);
  if (spFrame.maxRelEndOff !== 0) {
    b.u8(OP.i64_const); b.sleb64(spFrame.maxRelEndOff);
    b.u8(OP.i64_add);
  }
  b.u8(OP.local_set); b.uleb(L.tmp1);
  emitRangePermCheck(b, L, spFrame.permBits);
  b.u8(OP.local_get); b.uleb(L.hoistOk);
  b.u8(OP.i32_eqz);
  b.u8(OP.if_); b.u8(VOID);
  if (ctx.abiVersion >= 2) {
    emitStoreKwRegs(b, L, ctx.flushGprMask, ctx.flushVecMask);
    b.u8(OP.local_get); b.uleb(L.regsPtr);
    emitRelocConst(b, ctx, fnAddr);
    b.u8(OP.local_tee); b.uleb(L.bailPc);
    b.u8(OP.i64_store); emitMemArg(b, 3, KW_REGS_PC_OFF, 0);
    emitBailoutRet(
      b, L, ctx,
      () => { b.u8(OP.local_get); b.uleb(L.bailPc); },
      () => { b.u8(OP.i32_const); b.sleb32(BAILOUT_FAULT); }
    );
  } else {
    b.u8(OP.unreachable);
  }
  b.u8(OP.end);
}

// Compute trip count (in L.tmp2) and range [L.tmp0, L.tmp1) for a hoisted loop
function emitLoopPreheaderHoistCheck(b, L, loop) {
  b.u8(OP.i32_const); b.sleb32(1);
  b.u8(OP.local_set); b.uleb(L.hoistOk);
  const tc = loop.tripCount;
  if (!tc || loop.hoistedRanges.length === 0) {
    b.u8(OP.i32_const); b.sleb32(0);
    b.u8(OP.local_set); b.uleb(L.hoistOk);
    return;
  }

  if (tc.kind === "countdown") {
    getGpr(b, L, tc.reg);
    if (tc.step > 1) {
      b.u8(OP.i64_const); b.sleb64(tc.step);
      b.u8(OP.i64_div_u);
    }
    b.u8(OP.local_set); b.uleb(L.tmp2);
  } else if (tc.kind === "const_bound") {
    b.u8(OP.i64_const); b.sleb64(tc.limit);
    getGpr(b, L, tc.reg);
    b.u8(OP.i64_sub);
    b.u8(OP.i64_const); b.sleb64(tc.step - 1);
    b.u8(OP.i64_add);
    if (tc.step > 1) {
      b.u8(OP.i64_const); b.sleb64(tc.step);
      b.u8(OP.i64_div_u);
    }
    b.u8(OP.local_set); b.uleb(L.tmp2);
  } else if (tc.kind === "reg_bound") {
    getGpr(b, L, tc.limitReg);
    getGpr(b, L, tc.reg);
    b.u8(OP.i64_sub);
    if (tc.step > 1) {
      b.u8(OP.i64_const); b.sleb64(tc.step);
      b.u8(OP.i64_div_u);
    }
    b.u8(OP.i64_const); b.sleb64(1);
    b.u8(OP.i64_add);
    b.u8(OP.local_set); b.uleb(L.tmp2);
  } else {
    b.u8(OP.i32_const); b.sleb32(0);
    b.u8(OP.local_set); b.uleb(L.hoistOk);
    return;
  }

  b.u8(OP.local_get); b.uleb(L.tmp2);
  b.u8(OP.i64_eqz);
  b.u8(OP.local_get); b.uleb(L.tmp2);
  b.u8(OP.i64_const); b.sleb64(1 << 28);
  b.u8(OP.i64_ge_u);
  b.u8(OP.i32_or);
  b.u8(OP.if_); b.u8(VOID);
  b.u8(OP.i32_const); b.sleb32(0);
  b.u8(OP.local_set); b.uleb(L.hoistOk);
  b.u8(OP.end);

  b.u8(OP.local_get); b.uleb(L.tmp2);
  b.u8(OP.i64_const); b.sleb64(1);
  b.u8(OP.i64_sub);
  b.u8(OP.local_set); b.uleb(L.tmp2);

  for (const r of loop.hoistedRanges) {
    if (r.kind === "affine_base_iv") {
      getGpr(b, L, r.baseReg, true);
      getGpr(b, L, r.ivReg);
      if (r.idxShift > 0) {
        b.u8(OP.i64_const); b.sleb64(r.idxShift);
        b.u8(OP.i64_shl);
      }
      b.u8(OP.i64_add);
      if (r.minOff !== 0) {
        b.u8(OP.i64_const); b.sleb64(r.minOff);
        b.u8(OP.i64_add);
      }
      b.u8(OP.local_tee); b.uleb(L.tmp0);
      b.u8(OP.local_get); b.uleb(L.tmp2);
      b.u8(OP.i64_const); b.sleb64(r.byteStride);
      b.u8(OP.i64_mul);
      b.u8(OP.i64_const); b.sleb64(r.maxEndOff - r.minOff);
      b.u8(OP.i64_add);
      b.u8(OP.i64_add);
      b.u8(OP.local_set); b.uleb(L.tmp1);
      emitRangePermCheck(b, L, r.permBits);
    } else if (r.kind === "affine_ptr_iv") {
      getGpr(b, L, r.ptrReg, true);
      if (r.minOff !== 0) {
        b.u8(OP.i64_const); b.sleb64(r.minOff);
        b.u8(OP.i64_add);
      }
      b.u8(OP.local_tee); b.uleb(L.tmp0);
      b.u8(OP.local_get); b.uleb(L.tmp2);
      b.u8(OP.i64_const); b.sleb64(r.byteStride);
      b.u8(OP.i64_mul);
      b.u8(OP.i64_const); b.sleb64(r.maxEndOff - r.minOff);
      b.u8(OP.i64_add);
      b.u8(OP.i64_add);
      b.u8(OP.local_set); b.uleb(L.tmp1);
      emitRangePermCheck(b, L, r.permBits);
    }
  }
}

// Emit shifted/extended register operand
function emitShiftedRm(b, L, insn) {
  if (insn.is64) {
    getGpr(b, L, insn.rm);
    if (insn.shift > 0) {
      b.u8(OP.i64_const); b.sleb64(insn.shift);
      if (insn.shiftType === 0) b.u8(OP.i64_shl);
      else if (insn.shiftType === 1) b.u8(OP.i64_shr_u);
      else if (insn.shiftType === 2) b.u8(OP.i64_shr_s);
      else b.u8(OP.i64_rotr);
    }
  } else {
    getGpr32(b, L, insn.rm);
    if (insn.shift > 0) {
      b.u8(OP.i32_const); b.sleb32(insn.shift);
      if (insn.shiftType === 0) b.u8(OP.i32_shl);
      else if (insn.shiftType === 1) b.u8(OP.i32_shr_u);
      else if (insn.shiftType === 2) b.u8(OP.i32_shr_s);
      else b.u8(OP.i32_rotr);
    }
  }
}

function emitExtendedRm(b, L, is64, rm, extType, shift) {
  if (is64) {
    getGpr(b, L, rm);
    switch (extType) {
      case 0: b.u8(OP.i64_const); b.sleb64(0xff); b.u8(OP.i64_and); break;
      case 1: b.u8(OP.i64_const); b.sleb64(0xffff); b.u8(OP.i64_and); break;
      case 2: b.u8(OP.i32_wrap_i64); b.u8(OP.i64_extend_i32_u); break;
      case 3: break;
      case 4: b.u8(OP.i64_extend8_s); break;
      case 5: b.u8(OP.i64_extend16_s); break;
      case 6: b.u8(OP.i32_wrap_i64); b.u8(OP.i64_extend_i32_s); break;
      case 7: break;
    }
    if (shift > 0) {
      b.u8(OP.i64_const); b.sleb64(shift); b.u8(OP.i64_shl);
    }
  } else {
    getGpr32(b, L, rm);
    switch (extType) {
      case 0: b.u8(OP.i32_const); b.sleb32(0xff); b.u8(OP.i32_and); break;
      case 1: b.u8(OP.i32_const); b.sleb32(0xffff); b.u8(OP.i32_and); break;
      case 4: b.u8(OP.i32_extend8_s); break;
      case 5: b.u8(OP.i32_extend16_s); break;
    }
    if (shift > 0) {
      b.u8(OP.i32_const); b.sleb32(shift); b.u8(OP.i32_shl);
    }
  }
}

// ---- NZCV flag helpers ----
function emitSpillNzcvIfNeeded(b, L, spillToMem) {
  if (spillToMem) {
    b.u8(OP.local_get); b.uleb(L.regsPtr);
    b.u8(OP.local_get); b.uleb(L.nzcv);
    b.u8(OP.i32_store); emitMemArg(b, 2, KW_REGS_NZCV_OFF, 0);
  }
}

function emitSetSubFlags(b, L, is64, spillToMem) {
  if (is64) {
    b.u8(OP.local_get); b.uleb(L.tmp2);
    b.u8(OP.i64_const); b.sleb64(0);
    b.u8(OP.i64_lt_s);
    b.u8(OP.i32_const); b.sleb32(31);
    b.u8(OP.i32_shl);
    b.u8(OP.local_get); b.uleb(L.tmp2);
    b.u8(OP.i64_eqz);
    b.u8(OP.i32_const); b.sleb32(30);
    b.u8(OP.i32_shl);
    b.u8(OP.i32_or);
    b.u8(OP.local_get); b.uleb(L.tmp0);
    b.u8(OP.local_get); b.uleb(L.tmp1);
    b.u8(OP.i64_ge_u);
    b.u8(OP.i32_const); b.sleb32(29);
    b.u8(OP.i32_shl);
    b.u8(OP.i32_or);
    b.u8(OP.local_get); b.uleb(L.tmp0);
    b.u8(OP.local_get); b.uleb(L.tmp1);
    b.u8(OP.i64_xor);
    b.u8(OP.local_get); b.uleb(L.tmp0);
    b.u8(OP.local_get); b.uleb(L.tmp2);
    b.u8(OP.i64_xor);
    b.u8(OP.i64_and);
    b.u8(OP.i64_const); b.sleb64(0);
    b.u8(OP.i64_lt_s);
    b.u8(OP.i32_const); b.sleb32(28);
    b.u8(OP.i32_shl);
    b.u8(OP.i32_or);
  } else {
    b.u8(OP.local_get); b.uleb(L.itmp2);
    b.u8(OP.i32_const); b.sleb32(0);
    b.u8(OP.i32_lt_s);
    b.u8(OP.i32_const); b.sleb32(31);
    b.u8(OP.i32_shl);
    b.u8(OP.local_get); b.uleb(L.itmp2);
    b.u8(OP.i32_eqz);
    b.u8(OP.i32_const); b.sleb32(30);
    b.u8(OP.i32_shl);
    b.u8(OP.i32_or);
    b.u8(OP.local_get); b.uleb(L.itmp0);
    b.u8(OP.local_get); b.uleb(L.itmp1);
    b.u8(OP.i32_ge_u);
    b.u8(OP.i32_const); b.sleb32(29);
    b.u8(OP.i32_shl);
    b.u8(OP.i32_or);
    b.u8(OP.local_get); b.uleb(L.itmp0);
    b.u8(OP.local_get); b.uleb(L.itmp1);
    b.u8(OP.i32_xor);
    b.u8(OP.local_get); b.uleb(L.itmp0);
    b.u8(OP.local_get); b.uleb(L.itmp2);
    b.u8(OP.i32_xor);
    b.u8(OP.i32_and);
    b.u8(OP.i32_const); b.sleb32(0);
    b.u8(OP.i32_lt_s);
    b.u8(OP.i32_const); b.sleb32(28);
    b.u8(OP.i32_shl);
    b.u8(OP.i32_or);
  }
  b.u8(OP.local_set); b.uleb(L.nzcv);
  emitSpillNzcvIfNeeded(b, L, spillToMem);
}

function emitSetAddFlags(b, L, is64, spillToMem) {
  if (is64) {
    b.u8(OP.local_get); b.uleb(L.tmp2);
    b.u8(OP.i64_const); b.sleb64(0);
    b.u8(OP.i64_lt_s);
    b.u8(OP.i32_const); b.sleb32(31);
    b.u8(OP.i32_shl);
    b.u8(OP.local_get); b.uleb(L.tmp2);
    b.u8(OP.i64_eqz);
    b.u8(OP.i32_const); b.sleb32(30);
    b.u8(OP.i32_shl);
    b.u8(OP.i32_or);
    b.u8(OP.local_get); b.uleb(L.tmp2);
    b.u8(OP.local_get); b.uleb(L.tmp0);
    b.u8(OP.i64_lt_u);
    b.u8(OP.i32_const); b.sleb32(29);
    b.u8(OP.i32_shl);
    b.u8(OP.i32_or);
    b.u8(OP.local_get); b.uleb(L.tmp0);
    b.u8(OP.local_get); b.uleb(L.tmp1);
    b.u8(OP.i64_xor);
    b.u8(OP.i64_const); b.sleb64(-1);
    b.u8(OP.i64_xor);
    b.u8(OP.local_get); b.uleb(L.tmp0);
    b.u8(OP.local_get); b.uleb(L.tmp2);
    b.u8(OP.i64_xor);
    b.u8(OP.i64_and);
    b.u8(OP.i64_const); b.sleb64(0);
    b.u8(OP.i64_lt_s);
    b.u8(OP.i32_const); b.sleb32(28);
    b.u8(OP.i32_shl);
    b.u8(OP.i32_or);
  } else {
    b.u8(OP.local_get); b.uleb(L.itmp2);
    b.u8(OP.i32_const); b.sleb32(0);
    b.u8(OP.i32_lt_s);
    b.u8(OP.i32_const); b.sleb32(31);
    b.u8(OP.i32_shl);
    b.u8(OP.local_get); b.uleb(L.itmp2);
    b.u8(OP.i32_eqz);
    b.u8(OP.i32_const); b.sleb32(30);
    b.u8(OP.i32_shl);
    b.u8(OP.i32_or);
    b.u8(OP.local_get); b.uleb(L.itmp2);
    b.u8(OP.local_get); b.uleb(L.itmp0);
    b.u8(OP.i32_lt_u);
    b.u8(OP.i32_const); b.sleb32(29);
    b.u8(OP.i32_shl);
    b.u8(OP.i32_or);
    b.u8(OP.local_get); b.uleb(L.itmp0);
    b.u8(OP.local_get); b.uleb(L.itmp1);
    b.u8(OP.i32_xor);
    b.u8(OP.i32_const); b.sleb32(-1);
    b.u8(OP.i32_xor);
    b.u8(OP.local_get); b.uleb(L.itmp0);
    b.u8(OP.local_get); b.uleb(L.itmp2);
    b.u8(OP.i32_xor);
    b.u8(OP.i32_and);
    b.u8(OP.i32_const); b.sleb32(0);
    b.u8(OP.i32_lt_s);
    b.u8(OP.i32_const); b.sleb32(28);
    b.u8(OP.i32_shl);
    b.u8(OP.i32_or);
  }
  b.u8(OP.local_set); b.uleb(L.nzcv);
  emitSpillNzcvIfNeeded(b, L, spillToMem);
}

function emitSetLogicFlags(b, L, is64, spillToMem) {
  if (is64) {
    b.u8(OP.local_get); b.uleb(L.tmp2);
    b.u8(OP.i64_const); b.sleb64(0);
    b.u8(OP.i64_lt_s);
    b.u8(OP.i32_const); b.sleb32(31);
    b.u8(OP.i32_shl);
    b.u8(OP.local_get); b.uleb(L.tmp2);
    b.u8(OP.i64_eqz);
    b.u8(OP.i32_const); b.sleb32(30);
    b.u8(OP.i32_shl);
    b.u8(OP.i32_or);
  } else {
    b.u8(OP.local_get); b.uleb(L.itmp2);
    b.u8(OP.i32_const); b.sleb32(0);
    b.u8(OP.i32_lt_s);
    b.u8(OP.i32_const); b.sleb32(31);
    b.u8(OP.i32_shl);
    b.u8(OP.local_get); b.uleb(L.itmp2);
    b.u8(OP.i32_eqz);
    b.u8(OP.i32_const); b.sleb32(30);
    b.u8(OP.i32_shl);
    b.u8(OP.i32_or);
  }
  b.u8(OP.local_set); b.uleb(L.nzcv);
  emitSpillNzcvIfNeeded(b, L, spillToMem);
}

// Compute ARM64 FP comparison NZCV flags from (L.ftmp0, L.ftmp1) or (L.stmp0, L.stmp1)
// NaN -> 0x30000000 (C=1,V=1), == -> 0x60000000 (Z=1,C=1), < -> 0x80000000 (N=1), > -> 0x20000000 (C=1)
function emitSetFpFlags(b, L, is64, spillToMem) {
  const la = is64 ? L.ftmp0 : L.stmp0;
  const lb = is64 ? L.ftmp1 : L.stmp1;
  const eq = is64 ? OP.f64_eq : OP.f32_eq;
  const lt = is64 ? OP.f64_lt : OP.f32_lt;
  const gt = is64 ? OP.f64_gt : OP.f32_gt;
  // if (a == b) 0x60000000 else if (a < b) 0x80000000 else if (a > b) 0x20000000 else 0x30000000
  b.u8(OP.local_get); b.uleb(la);
  b.u8(OP.local_get); b.uleb(lb);
  b.u8(eq);
  b.u8(OP.if_); b.u8(I32);
  b.u8(OP.i32_const); b.sleb32(0x60000000);
  b.u8(OP.else_);
  b.u8(OP.local_get); b.uleb(la);
  b.u8(OP.local_get); b.uleb(lb);
  b.u8(lt);
  b.u8(OP.if_); b.u8(I32);
  b.u8(OP.i32_const); b.sleb32(-0x80000000);
  b.u8(OP.else_);
  b.u8(OP.local_get); b.uleb(la);
  b.u8(OP.local_get); b.uleb(lb);
  b.u8(gt);
  b.u8(OP.if_); b.u8(I32);
  b.u8(OP.i32_const); b.sleb32(0x20000000);
  b.u8(OP.else_);
  b.u8(OP.i32_const); b.sleb32(0x30000000);
  b.u8(OP.end);
  b.u8(OP.end);
  b.u8(OP.end);
  b.u8(OP.local_set); b.uleb(L.nzcv);
  emitSpillNzcvIfNeeded(b, L, spillToMem);
}

function emitEvalCondFromNzcv(b, L, cond, reloadFromMem) {
  if (reloadFromMem) {
    b.u8(OP.local_get); b.uleb(L.regsPtr);
    b.u8(OP.i32_load); emitMemArg(b, 2, KW_REGS_NZCV_OFF, 0);
    b.u8(OP.local_set); b.uleb(L.nzcv);
  }
  const bit = (sh) => {
    b.u8(OP.local_get); b.uleb(L.nzcv);
    b.u8(OP.i32_const); b.sleb32(sh);
    b.u8(OP.i32_shr_u);
    b.u8(OP.i32_const); b.sleb32(1);
    b.u8(OP.i32_and);
  };
  switch (cond & 0xf) {
    case 0: bit(30); break;
    case 1: bit(30); b.u8(OP.i32_eqz); break;
    case 2: bit(29); break;
    case 3: bit(29); b.u8(OP.i32_eqz); break;
    case 4: bit(31); break;
    case 5: bit(31); b.u8(OP.i32_eqz); break;
    case 6: bit(28); break;
    case 7: bit(28); b.u8(OP.i32_eqz); break;
    case 8: bit(29); bit(30); b.u8(OP.i32_eqz); b.u8(OP.i32_and); break;
    case 9: bit(29); b.u8(OP.i32_eqz); bit(30); b.u8(OP.i32_or); break;
    case 10: bit(31); bit(28); b.u8(OP.i32_eq); break;
    case 11: bit(31); bit(28); b.u8(OP.i32_ne); break;
    case 12: bit(30); b.u8(OP.i32_eqz); bit(31); bit(28); b.u8(OP.i32_eq); b.u8(OP.i32_and); break;
    case 13: bit(30); bit(31); bit(28); b.u8(OP.i32_ne); b.u8(OP.i32_or); break;
    default: b.u8(OP.i32_const); b.sleb32(1); break;
  }
}

// Emit direct fused Wasm compare -> stores boolean i32 in L.cmp!
function emitFusedCompare(b, L, setter, cond) {
  const is64 = setter.is64;
  const op = setter.op;
  const c = cond & 0xf;

  if (op === "subs_imm" || op === "subs_reg" || op === "subs_ext") {
    const getL = () => { b.u8(OP.local_get); b.uleb(is64 ? L.tmp0 : L.itmp0); };
    const getR = () => { b.u8(OP.local_get); b.uleb(is64 ? L.tmp1 : L.itmp1); };
    let co = -1;
    switch (c) {
      case 0: co = is64 ? OP.i64_eq : OP.i32_eq; break;
      case 1: co = is64 ? OP.i64_ne : OP.i32_ne; break;
      case 2: co = is64 ? OP.i64_ge_u : OP.i32_ge_u; break;
      case 3: co = is64 ? OP.i64_lt_u : OP.i32_lt_u; break;
      case 8: co = is64 ? OP.i64_gt_u : OP.i32_gt_u; break;
      case 9: co = is64 ? OP.i64_le_u : OP.i32_le_u; break;
      case 10: co = is64 ? OP.i64_ge_s : OP.i32_ge_s; break;
      case 11: co = is64 ? OP.i64_lt_s : OP.i32_lt_s; break;
      case 12: co = is64 ? OP.i64_gt_s : OP.i32_gt_s; break;
      case 13: co = is64 ? OP.i64_le_s : OP.i32_le_s; break;
    }
    if (co >= 0) {
      getL(); getR(); b.u8(co);
      b.u8(OP.local_set); b.uleb(L.cmp);
      return true;
    }
  } else if (op === "ands_imm" || op === "ands_reg") {
    if (c === 0 || c === 1) {
      b.u8(OP.local_get); b.uleb(is64 ? L.tmp2 : L.itmp2);
      if (c === 0) {
        b.u8(is64 ? OP.i64_eqz : OP.i32_eqz);
      } else {
        b.u8(is64 ? OP.i64_const : OP.i32_const);
        if (is64) b.sleb64(0); else b.sleb32(0);
        b.u8(is64 ? OP.i64_ne : OP.i32_ne);
      }
      b.u8(OP.local_set); b.uleb(L.cmp);
      return true;
    }
  } else if (op === "fcmp" || op === "fcmp_zero") {
    const la = is64 ? L.ftmp0 : L.stmp0;
    const lb = is64 ? L.ftmp1 : L.stmp1;
    const fEq = is64 ? OP.f64_eq : OP.f32_eq;
    const fNe = is64 ? OP.f64_ne : OP.f32_ne;
    const fLt = is64 ? OP.f64_lt : OP.f32_lt;
    const fGt = is64 ? OP.f64_gt : OP.f32_gt;
    const fLe = is64 ? OP.f64_le : OP.f32_le;
    const fGe = is64 ? OP.f64_ge : OP.f32_ge;
    // Exact IEEE-754 ARM64 FP condition code mapping (handling NaN accurately!)
    //   EQ(0): a == b             NE(1): a != b (true on NaN!)
    //   CS(2): !(a < b) (ge or NaN) CC(3): a < b
    //   MI(4): a < b              PL(5): !(a < b) (ge or NaN)
    //   VS(6): NaN (a!=a || b!=b) VC(7): !NaN (a==a && b==b)
    //   HI(8): !(a <= b) (gt or NaN) LS(9): a <= b
    //   GE(10): a >= b            LT(11): !(a >= b) (lt or NaN)
    //   GT(12): a > b             LE(13): !(a > b) (le or NaN)
    const pushAB = () => { b.u8(OP.local_get); b.uleb(la); b.u8(OP.local_get); b.uleb(lb); };
    switch (c) {
      case 0: pushAB(); b.u8(fEq); break;
      case 1: pushAB(); b.u8(fNe); break;
      case 2: case 5: pushAB(); b.u8(fLt); b.u8(OP.i32_eqz); break;
      case 3: case 4: pushAB(); b.u8(fLt); break;
      case 6:
        b.u8(OP.local_get); b.uleb(la); b.u8(OP.local_get); b.uleb(la); b.u8(fNe);
        b.u8(OP.local_get); b.uleb(lb); b.u8(OP.local_get); b.uleb(lb); b.u8(fNe);
        b.u8(OP.i32_or);
        break;
      case 7:
        b.u8(OP.local_get); b.uleb(la); b.u8(OP.local_get); b.uleb(la); b.u8(fEq);
        b.u8(OP.local_get); b.uleb(lb); b.u8(OP.local_get); b.uleb(lb); b.u8(fEq);
        b.u8(OP.i32_and);
        break;
      case 8: pushAB(); b.u8(fLe); b.u8(OP.i32_eqz); break;
      case 9: pushAB(); b.u8(fLe); break;
      case 10: pushAB(); b.u8(fGe); break;
      case 11: pushAB(); b.u8(fGe); b.u8(OP.i32_eqz); break;
      case 12: pushAB(); b.u8(fGt); break;
      case 13: pushAB(); b.u8(fGt); b.u8(OP.i32_eqz); break;
      default: return false;
    }
    b.u8(OP.local_set); b.uleb(L.cmp);
    return true;
  }
  return false;
}

// ---- Spill / reload struct kw_regs in memory 0 ----
function emitLoadKwRegs(b, L, gprMask, vecMask = 0) {
  if (L.regsPtr < 0) return;
  const gm = gprMask >>> 0;
  for (let r = 0; r < 31; r++) {
    if ((gm & (1 << r)) && L.gpr[r] >= 0) {
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      b.u8(OP.i64_load); emitMemArg(b, 3, KW_REGS_X_OFF + r * 8, 0);
      b.u8(OP.local_set); b.uleb(L.gpr[r]);
    }
  }
  if ((gm & 0x80000000) && L.gpr[31] >= 0) {
    b.u8(OP.local_get); b.uleb(L.regsPtr);
    b.u8(OP.i64_load); emitMemArg(b, 3, KW_REGS_SP_OFF, 0);
    b.u8(OP.local_set); b.uleb(L.gpr[31]);
  }
  const vm = vecMask >>> 0;
  if (vm !== 0 && L.usesFpRegs) {
    for (let r = 0; r < 32; r++) {
      if (vm & (1 << r)) {
        if (!L.unifiedVec) {
          if (L.d[r] < 0) continue;
          b.u8(OP.local_get); b.uleb(L.regsPtr);
          b.u8(OP.f64_load); emitMemArg(b, 3, KW_REGS_V_OFF + r * 16, 0);
          b.u8(OP.local_set); b.uleb(L.d[r]);
        } else {
          if (L.v[r] < 0) continue;
          b.u8(OP.local_get); b.uleb(L.regsPtr);
          emitSimd(b, OP.v128_load); emitMemArg(b, 4, KW_REGS_V_OFF + r * 16, 0);
          b.u8(OP.local_set); b.uleb(L.v[r]);
        }
      }
    }
  }
}

function emitStoreKwRegs(b, L, gprMask, vecMask = 0) {
  if (L.regsPtr < 0) return;
  const gm = gprMask >>> 0;
  for (let r = 0; r < 31; r++) {
    if ((gm & (1 << r)) && L.gpr[r] >= 0) {
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      b.u8(OP.local_get); b.uleb(L.gpr[r]);
      b.u8(OP.i64_store); emitMemArg(b, 3, KW_REGS_X_OFF + r * 8, 0);
    }
  }
  if ((gm & 0x80000000) && L.gpr[31] >= 0) {
    b.u8(OP.local_get); b.uleb(L.regsPtr);
    b.u8(OP.local_get); b.uleb(L.gpr[31]);
    b.u8(OP.i64_store); emitMemArg(b, 3, KW_REGS_SP_OFF, 0);
  }
  const vm = vecMask >>> 0;
  if (vm !== 0 && L.usesFpRegs) {
    for (let r = 0; r < 32; r++) {
      if (vm & (1 << r)) {
        if (!L.unifiedVec) {
          if (L.d[r] < 0) continue;
          b.u8(OP.local_get); b.uleb(L.regsPtr);
          b.u8(OP.local_get); b.uleb(L.d[r]);
          b.u8(OP.f64_store); emitMemArg(b, 3, KW_REGS_V_OFF + r * 16, 0);
        } else {
          if (L.v[r] < 0) continue;
          b.u8(OP.local_get); b.uleb(L.regsPtr);
          b.u8(OP.local_get); b.uleb(L.v[r]);
          emitSimd(b, OP.v128_store); emitMemArg(b, 4, KW_REGS_V_OFF + r * 16, 0);
        }
      }
    }
  }
}

// Emit 64x64 -> upper 64 bits multiply (umulh / smulh) using Wasm3 wide-arithmetic!
// Inputs in L.tmp0 (a) and L.tmp1 (b); leaves hi64 on stack.
function emitMulh64(b, L, isSigned) {
  b.u8(OP.local_get); b.uleb(L.tmp0);
  b.u8(OP.local_get); b.uleb(L.tmp1);
  emitMisc(b, isSigned ? OP.i64_mul_wide_s : OP.i64_mul_wide_u);
  // Stack has [lo, hi]; store hi into L.tmp2, drop lo, push hi!
  b.u8(OP.local_set); b.uleb(L.tmp2);
  b.u8(OP.drop);
  b.u8(OP.local_get); b.uleb(L.tmp2);
}

// Emit byte-swap / bit-reverse helpers
function emitRev16_32(b, L) {
  // Swap bytes inside each 16-bit half of L.itmp0 -> leaves i32 on stack
  b.u8(OP.local_get); b.uleb(L.itmp0);
  b.u8(OP.i32_const); b.sleb32(0x00ff00ff);
  b.u8(OP.i32_and);
  b.u8(OP.i32_const); b.sleb32(8);
  b.u8(OP.i32_shl);
  b.u8(OP.local_get); b.uleb(L.itmp0);
  b.u8(OP.i32_const); b.sleb32(8);
  b.u8(OP.i32_shr_u);
  b.u8(OP.i32_const); b.sleb32(0x00ff00ff);
  b.u8(OP.i32_and);
  b.u8(OP.i32_or);
}

function emitRev32_32(b, L) {
  // Byte-swap 32-bit value in L.itmp0 -> leaves i32 on stack
  emitRev16_32(b, L);
  b.u8(OP.i32_const); b.sleb32(16);
  b.u8(OP.i32_rotr);
}

function emitRev16_64(b, L) {
  b.u8(OP.local_get); b.uleb(L.tmp0);
  b.u8(OP.i64_const); b.sleb64(0x00ff00ff00ff00ffn);
  b.u8(OP.i64_and);
  b.u8(OP.i64_const); b.sleb64(8);
  b.u8(OP.i64_shl);
  b.u8(OP.local_get); b.uleb(L.tmp0);
  b.u8(OP.i64_const); b.sleb64(8);
  b.u8(OP.i64_shr_u);
  b.u8(OP.i64_const); b.sleb64(0x00ff00ff00ff00ffn);
  b.u8(OP.i64_and);
  b.u8(OP.i64_or);
}

function emitRev32_64(b, L) {
  // Byte-swap each 32-bit word of 64-bit L.tmp0
  emitRev16_64(b, L);
  b.u8(OP.local_tee); b.uleb(L.tmp0);
  b.u8(OP.i64_const); b.sleb64(0x0000ffff0000ffffn);
  b.u8(OP.i64_and);
  b.u8(OP.i64_const); b.sleb64(16);
  b.u8(OP.i64_shl);
  b.u8(OP.local_get); b.uleb(L.tmp0);
  b.u8(OP.i64_const); b.sleb64(16);
  b.u8(OP.i64_shr_u);
  b.u8(OP.i64_const); b.sleb64(0x0000ffff0000ffffn);
  b.u8(OP.i64_and);
  b.u8(OP.i64_or);
}

function emitRbit32(b, L) {
  // Bit-reverse 32-bit L.itmp0
  const steps = [
    [0x55555555, 1],
    [0x33333333, 2],
    [0x0f0f0f0f, 4],
    [0x00ff00ff, 8],
  ];
  for (const [mask, sh] of steps) {
    b.u8(OP.local_get); b.uleb(L.itmp0);
    b.u8(OP.i32_const); b.sleb32(mask);
    b.u8(OP.i32_and);
    b.u8(OP.i32_const); b.sleb32(sh);
    b.u8(OP.i32_shl);
    b.u8(OP.local_get); b.uleb(L.itmp0);
    b.u8(OP.i32_const); b.sleb32(sh);
    b.u8(OP.i32_shr_u);
    b.u8(OP.i32_const); b.sleb32(mask);
    b.u8(OP.i32_and);
    b.u8(OP.i32_or);
    b.u8(OP.local_set); b.uleb(L.itmp0);
  }
  b.u8(OP.local_get); b.uleb(L.itmp0);
  b.u8(OP.i32_const); b.sleb32(16);
  b.u8(OP.i32_rotr);
}

function emitRbit64(b, L) {
  const steps = [
    [0x5555555555555555n, 1],
    [0x3333333333333333n, 2],
    [0x0f0f0f0f0f0f0f0fn, 4],
    [0x00ff00ff00ff00ffn, 8],
    [0x0000ffff0000ffffn, 16],
  ];
  for (const [mask, sh] of steps) {
    b.u8(OP.local_get); b.uleb(L.tmp0);
    b.u8(OP.i64_const); b.sleb64(mask);
    b.u8(OP.i64_and);
    b.u8(OP.i64_const); b.sleb64(sh);
    b.u8(OP.i64_shl);
    b.u8(OP.local_get); b.uleb(L.tmp0);
    b.u8(OP.i64_const); b.sleb64(sh);
    b.u8(OP.i64_shr_u);
    b.u8(OP.i64_const); b.sleb64(mask);
    b.u8(OP.i64_and);
    b.u8(OP.i64_or);
    b.u8(OP.local_set); b.uleb(L.tmp0);
  }
  b.u8(OP.local_get); b.uleb(L.tmp0);
  b.u8(OP.i64_const); b.sleb64(32);
  b.u8(OP.i64_rotr);
}

// Helper: emit bailout `return` matching this function's exact multi-value return signature!
function emitBailoutRet(b, L, ctx, pushPc, pushStatus) {
  pushPc();
  if (ctx.returnsX1) {
    b.u8(OP.i64_const); b.sleb64(0);
  }
  pushStatus();
  b.u8(OP.ret);
}

// Compute effective address into L.va (and perform pre-index writeback if mode === "pre")
function emitMemAddrPre(b, L, insn, ctx) {
  const m = insn.mem;
  if (m.mode === "lit") {
    emitRelocConst(b, ctx, m.imm);
    b.u8(OP.local_set); b.uleb(L.va);
    return;
  }
  getGpr(b, L, insn.rn, true);
  if (m.mode === "uimm" || m.mode === "unscaled" || m.mode === "off" || m.mode === "excl" || m.mode === "atomic") {
    if (m.imm !== 0) {
      b.u8(OP.i64_const); b.sleb64(m.imm);
      b.u8(OP.i64_add);
    }
    b.u8(OP.local_set); b.uleb(L.va);
  } else if (m.mode === "pre") {
    b.u8(OP.i64_const); b.sleb64(m.imm);
    b.u8(OP.i64_add);
    b.u8(OP.local_tee); b.uleb(L.va);
    setGpr(b, L, insn.rn, true);
  } else if (m.mode === "post" || m.mode === "post_reg") {
    b.u8(OP.local_set); b.uleb(L.va);
  } else if (m.mode === "reg") {
    emitExtendedRm(b, L, true, m.idxReg, m.extType, m.idxShift);
    b.u8(OP.i64_add);
    b.u8(OP.local_set); b.uleb(L.va);
  }
}

// Fast hardware-MMU direct `memory 1` / `memory 2` address emitter with constant positive offset folding
// AND `<4 GiB` `i32` pointer narrowing (per-BB `i32` base shadow cache + direct `i32` reg-index arithmetic)!
// Pushes i32 base address on stack and returns `memOff` to fold straight into `emitMemArg(b, 0, memOff, memIdx)`!
function emitDirectMemAddr(b, L, insn, ctx) {
  const m = insn.mem;
  const pushBase32 = (r) => {
    const cache = ctx.bbBase32;
    if (cache && cache.cached.has(r)) {
      b.u8(OP.local_get); b.uleb(cache.cached.get(r));
      return;
    }
    if (cache && cache.hotRegs.has(r) && cache.nextSlot < L.base32.length) {
      const sl = L.base32[cache.nextSlot++];
      cache.cached.set(r, sl);
      getGpr32(b, L, r, true);
      b.u8(OP.local_tee); b.uleb(sl);
      return;
    }
    getGpr32(b, L, r, true);
  };

  if (m.mode === "lit") {
    if (ctx.abiVersion >= 2 && ctx.elfBaseGlobalIdx >= 0 && ctx.isPie) {
      emitRelocConst(b, ctx, m.imm);
      b.u8(OP.i32_wrap_i64);
    } else {
      b.u8(OP.i32_const); b.sleb32(m.imm | 0);
    }
    return 0;
  }
  if (m.mode === "uimm" || m.mode === "unscaled" || m.mode === "off" || m.mode === "excl" || m.mode === "atomic") {
    pushBase32(insn.rn);
    if (m.imm >= 0 && m.imm <= 0x7fff0000) {
      return m.imm;
    }
    if (m.imm !== 0) {
      b.u8(OP.i32_const); b.sleb32(m.imm | 0);
      b.u8(OP.i32_add);
    }
    return 0;
  }
  if (m.mode === "pre") {
    getGpr(b, L, insn.rn, true);
    b.u8(OP.i64_const); b.sleb64(m.imm);
    b.u8(OP.i64_add);
    if (insn.rn === 31 || L.gpr[insn.rn] >= 0) {
      b.u8(OP.local_tee); b.uleb(L.gpr[insn.rn]);
    }
    b.u8(OP.i32_wrap_i64);
    if (ctx.bbBase32 && ctx.bbBase32.cached.has(insn.rn)) {
      b.u8(OP.local_tee); b.uleb(ctx.bbBase32.cached.get(insn.rn));
    }
    return 0;
  }
  if (m.mode === "post" || m.mode === "post_reg") {
    pushBase32(insn.rn);
    return 0;
  }
  if (m.mode === "reg") {
    pushBase32(insn.rn);
    // Direct `<4 GiB` `i32` index computation: avoids `i64.extend_i32_u -> i64.shl -> i32.wrap_i64`!
    // Valid for uxtw(2), lsl(3), sxtw(6), sxtx(7) because low 32 bits of (idx << shift) depend only on low 32 bits!
    if (m.extType === 2 || m.extType === 3 || m.extType === 6 || m.extType === 7) {
      getGpr32(b, L, m.idxReg);
      if (m.idxShift > 0) {
        b.u8(OP.i32_const); b.sleb32(m.idxShift);
        b.u8(OP.i32_shl);
      }
    } else {
      emitExtendedRm(b, L, true, m.idxReg, m.extType, m.idxShift);
      b.u8(OP.i32_wrap_i64);
    }
    b.u8(OP.i32_add);
    return 0;
  }
  emitMemAddrPre(b, L, insn, ctx);
  emitUncheckedVa32(b, L);
  return 0;
}

// Helper: emit SROA stack-slot load into target register
function emitSroaLoad(b, L, act, reg, isSigned, is64) {
  const slotLocal = L.sroaSlot[act.slotId];
  if (act.isVec) {
    if (act.size === 16) {
      b.u8(OP.local_get); b.uleb(slotLocal);
      b.u8(OP.local_set); b.uleb(L.v[reg]);
    } else if (act.size === 8) {
      b.u8(OP.local_get); b.uleb(slotLocal);
      setF64(b, L, reg);
    } else if (act.size === 4) {
      b.u8(OP.local_get); b.uleb(slotLocal);
      setF32(b, L, reg);
    }
    return;
  }
  b.u8(OP.local_get); b.uleb(slotLocal);
  if (act.size === 1) {
    if (isSigned) {
      b.u8(OP.i64_extend8_s);
      if (!is64) { b.u8(OP.i32_wrap_i64); b.u8(OP.i64_extend_i32_u); }
    } else {
      b.u8(OP.i64_const); b.sleb64(0xff); b.u8(OP.i64_and);
    }
  } else if (act.size === 2) {
    if (isSigned) {
      b.u8(OP.i64_extend16_s);
      if (!is64) { b.u8(OP.i32_wrap_i64); b.u8(OP.i64_extend_i32_u); }
    } else {
      b.u8(OP.i64_const); b.sleb64(0xffff); b.u8(OP.i64_and);
    }
  } else if (act.size === 4) {
    if (isSigned) {
      b.u8(OP.i64_extend32_s);
      if (!is64) { b.u8(OP.i32_wrap_i64); b.u8(OP.i64_extend_i32_u); }
    } else {
      b.u8(OP.i32_wrap_i64); b.u8(OP.i64_extend_i32_u);
    }
  }
  setGpr(b, L, reg);
}

// Helper: emit SROA stack-slot store from source register
function emitSroaStore(b, L, act, reg) {
  const slotLocal = L.sroaSlot[act.slotId];
  if (act.isVec) {
    if (act.size === 16) {
      b.u8(OP.local_get); b.uleb(L.v[reg]);
      b.u8(OP.local_set); b.uleb(slotLocal);
    } else if (act.size === 8) {
      getF64(b, L, reg);
      b.u8(OP.local_set); b.uleb(slotLocal);
    } else if (act.size === 4) {
      getF32(b, L, reg);
      b.u8(OP.local_set); b.uleb(slotLocal);
    }
    return;
  }
  getGpr(b, L, reg);
  b.u8(OP.local_set); b.uleb(slotLocal);
}

function emitMemAddrPost(b, L, insn) {
  if (insn.mem.mode === "post") {
    getGpr(b, L, insn.rn, true);
    b.u8(OP.i64_const); b.sleb64(insn.mem.imm);
    b.u8(OP.i64_add);
    setGpr(b, L, insn.rn, true);
  } else if (insn.mem.mode === "post_reg") {
    getGpr(b, L, insn.rn, true);
    getGpr(b, L, insn.mem.idxReg);
    b.u8(OP.i64_add);
    setGpr(b, L, insn.rn, true);
  }
}

// Emit v2 structured bailout OR in-place host helper call!
// Returns normally (reloading regs) if hostHelpers succeeds, or executes `return (pc, [0], status)`.
function emitV2FallbackOrBailout(b, L, ctx, insnPc, helperIdx, bailoutReason, reloadAllAfter) {
  ctx.bailoutSites++;
  // Flush live registers + nzcv + pc to kw_regs
  emitStoreKwRegs(b, L, ctx.flushGprMask, ctx.flushVecMask);
  b.u8(OP.local_get); b.uleb(L.regsPtr);
  b.u8(OP.local_get); b.uleb(L.nzcv);
  b.u8(OP.i32_store); emitMemArg(b, 2, KW_REGS_NZCV_OFF, 0);
  b.u8(OP.local_get); b.uleb(L.regsPtr);
  emitRelocConst(b, ctx, insnPc);
  b.u8(OP.local_tee); b.uleb(L.bailPc);
  b.u8(OP.i64_store); emitMemArg(b, 3, KW_REGS_PC_OFF, 0);

  if (ctx.hostHelpers && helperIdx >= 0) {
    b.u8(OP.local_get); b.uleb(L.bailPc);
    b.u8(OP.local_get); b.uleb(L.regsPtr);
    if (L.permBase >= 0) { b.u8(OP.local_get); b.uleb(L.permBase); }
    else { b.u8(OP.i32_const); b.sleb32(HW_PERM_BASE); }
    b.u8(OP.call); b.uleb(helperIdx);
    if (ctx.canBailout) {
      b.u8(OP.local_tee); b.uleb(L.callStatus);
      b.u8(OP.if_); b.u8(VOID);
      emitBailoutRet(
        b, L, ctx,
        () => { b.u8(OP.local_get); b.uleb(L.regsPtr); b.u8(OP.i64_load); emitMemArg(b, 3, KW_REGS_PC_OFF, 0); },
        () => { b.u8(OP.local_get); b.uleb(L.callStatus); }
      );
      b.u8(OP.end);
    } else {
      // Host helper traps directly back to `invoke_lifted` on exit_group / fatal fault!
      b.u8(OP.drop);
    }
    // Reload modified regs after in-place host helper
    if (reloadAllAfter) {
      emitLoadKwRegs(b, L, ctx.flushGprMask, ctx.flushVecMask);
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      b.u8(OP.i32_load); emitMemArg(b, 2, KW_REGS_NZCV_OFF, 0);
      b.u8(OP.local_set); b.uleb(L.nzcv);
    } else {
      // SVC only updates x0 (and rarely x1)
      emitLoadKwRegs(b, L, 0x3, 0);
    }
  } else {
    emitBailoutRet(
      b, L, ctx,
      () => { b.u8(OP.local_get); b.uleb(L.bailPc); },
      () => { b.u8(OP.i32_const); b.sleb32(bailoutReason); }
    );
  }
}

// Flush caller-state to kw_regs before an internal v2 call / call_indirect
function emitPreCallSync(b, L, ctx, insn, callee) {
  if (ctx.abiVersion < 2) return;
  const isUnknown = !callee;
  // Pure no-bailout direct callee with native params and no mem0 side-channel args: ZERO kw_regs traffic!
  if (!isUnknown && !callee.canBailout && !callee.needsRegsPtr) return;
  const csFlush = ctx.calleeSavedWrittenMask;
  let flushMask = 0;
  if (isUnknown) {
    flushMask = ((ctx.canBailout ? csFlush : 0) | (ctx.touchedGprMask & (1 << 8))) >>> 0;
  } else {
    const cLive = callee.liveInGprs ?? 0x3ff80100;
    const cDirect = callee.directLiveInGprs ?? 0;
    const neededCs = (callee.canBailout || callee.callsSetjmp) ? csFlush : ((csFlush & cLive) >>> 0);
    // x8 is passed directly as a Wasm param if in callee.inGprMask, so only flush if NOT in inGprMask!
    const x8InParam = ((callee.inGprMask ?? 0) & (1 << 8)) !== 0;
    const neededX8 = x8InParam ? 0 : (((ctx.touchedGprMask & cLive) & (1 << 8)) >>> 0);
    // Scratch x9..x18 ONLY if directly read before def by the immediate callee (0 for normal C fns!)
    const neededScratch = ((ctx.touchedGprMask & cDirect) & 0x0007fe00) >>> 0;
    const neededSetjmpCs = callee.callsSetjmp ? (ctx.touchedGprMask & 0x3ff80000) : 0;
    flushMask = (neededCs | neededX8 | neededScratch | neededSetjmpCs) >>> 0;
  }
  let vecFlush = 0;
  if (L.usesFpRegs) {
    if (isUnknown) {
      vecFlush = ((ctx.touchedVecMask & 0x00ff) | (ctx.canBailout ? (ctx.defVecs & 0xff00) : 0)) >>> 0;
    } else if (callee.callsSetjmp) {
      vecFlush = (ctx.touchedVecMask & 0xff00) >>> 0;
    } else if (callee.nativeSig) {
      const cInVec = callee.inVecMask ?? (callee.usesFpRegs ? 0xff : 0);
      vecFlush = ((ctx.touchedVecMask & cInVec) | (callee.canBailout ? (ctx.defVecs & 0xff00) : 0)) >>> 0;
    } else if (callee.usesFpRegs) {
      vecFlush = ((ctx.touchedVecMask & 0x00ff) | (ctx.defVecs & 0xff00)) >>> 0;
    } else if (callee.canBailout) {
      vecFlush = (ctx.defVecs & 0xff00) >>> 0;
    }
  }
  if (flushMask !== 0 || vecFlush !== 0) {
    emitStoreKwRegs(b, L, flushMask, vecFlush);
  }
  // Store x30 = return_pc + $g_elf_base ONLY if callee can bail out, needs x30 for unresolved BR/tail dispatch_call, or reads x30 as a value!
  if ((isUnknown && (ctx.canBailout || ctx.anyTblReadsX30)) || (!isUnknown && (callee.canBailout || callee.readsX30 || ((callee.valueLiveInGprs ?? 0) & (1 << 30))))) {
    if (L.regsPtr >= 0) {
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      emitRelocConst(b, ctx, insn.pc + 4);
      b.u8(OP.i64_store); emitMemArg(b, 3, KW_REGS_X_OFF + 30 * 8, 0);
    }
  }
}

// Reload caller post-call returns (x2..x3 if live & callee writes them, v0..v7 ONLY if live & callee returns them!
// x0 and x1 are returned DIRECTLY as native Wasm3 multi-value results — ZERO kw_regs traffic!)
function emitPostCallReload(b, L, ctx, insn, callee, gotX1Directly = false) {
  if (ctx.abiVersion < 2) return;
  const gprMask = gotX1Directly ? 0xc : 0xe; // x2..x3 only when x1 came via multi-value!
  const callerRetGpr = (ctx.returnsX1 ? 0x2 : 0) | (ctx.returnsX23 ? 0xc : 0);
  const effGprLive = ((insn.directPostCallGprLive ?? insn.postCallGprLive ?? gprMask) | ((insn.retPassthroughPostCallGpr ?? 0) & callerRetGpr)) >>> 0;
  let postGpr = effGprLive & gprMask;
  if (callee && !callee.returnsX23) postGpr &= ~0xc;
  if (postGpr !== 0) {
    emitLoadKwRegs(b, L, postGpr, 0);
  }
  if (L.usesFpRegs) {
    const cRetVec = !callee ? 0xff : (callee.nativeSig ? (callee.returnsVecMask ?? 0) : (callee.usesFpRegs ? 0xff : 0));
    if (cRetVec !== 0) {
      const effVecLive = ((insn.directPostCallVecLive ?? insn.postCallVecLive ?? 0xff) | ((insn.retPassthroughPostCallVec ?? 0) & (ctx.returnsVecMask ?? 0))) >>> 0;
      const postVec = effVecLive & cRetVec;
      if (postVec !== 0) {
        emitLoadKwRegs(b, L, 0, postVec);
      }
    }
  }
}

// Emit one non-branch AArch64 instruction
function emitInsn(b, L, insn, ctx, uncheckedMem) {
  const op = insn.op;
  const is64 = insn.is64;
  const fuseNzcv = ctx.mode !== "bb-emu";
  const spillNzcv = ctx.mode === "bb-emu";
  const consumer = fuseNzcv && insn.fusedWith != null ? ctx.insnByIdx.get(insn.fusedWith) : null;

  // Dead stack-pointer adjustment / dead frame-pointer setup elision (when SP is 100% unused!)
  if (ctx.deadSpAdjust && ctx.sroa?.spAdjustInsns.has(insn.idx)) {
    return;
  }
  if (ctx.enableSroa && ctx.sroa && (insn.idx === ctx.sroa.deadFpSetIdx || ctx.sroa.deadFpSetIdxs?.has(insn.idx))) {
    return;
  }

  // Capture jump-table index (and table pointer) AT the ldr_reg instruction BEFORE any
  // subsequent instruction between ldr_reg and br can clobber idxReg!
  if (insn.jtCapture) {
    const jt = insn.jtCapture;
    getGpr32(b, L, jt.idxReg);
    b.u8(OP.local_set); b.uleb(L.jtIdx);
    if (jt.needsTableGuard) {
      getGpr(b, L, jt.tableReg);
      b.u8(OP.local_set); b.uleb(L.jtTable);
    }
    // For ptr_table (computed-goto), defer the memory load to the slow path only if guard fails!
    if (jt.kind === "ptr_table") {
      return;
    }
  }

  // ---- PC-relative Addressing ----
  if (op === "adr" || op === "adrp") {
    emitRelocConst(b, ctx, insn.imm);
    setGpr(b, L, insn.rd, false);
    return;
  }

  // ---- Arithmetic & Logical Immediate ----
  if (op === "add_imm" || op === "sub_imm" || op === "adds_imm" || op === "subs_imm") {
    const isSub = op === "sub_imm" || op === "subs_imm";
    const isS = op === "adds_imm" || op === "subs_imm";
    if (is64) {
      getGpr(b, L, insn.rn, true);
      if (isS) { b.u8(OP.local_tee); b.uleb(L.tmp0); }
      b.u8(OP.i64_const); b.sleb64(insn.imm);
      if (isS) { b.u8(OP.local_tee); b.uleb(L.tmp1); }
      b.u8(isSub ? OP.i64_sub : OP.i64_add);
      if (isS) {
        b.u8(OP.local_tee); b.uleb(L.tmp2);
        setGpr(b, L, insn.rd, false);
      } else {
        setGpr(b, L, insn.rd, true);
      }
    } else {
      getGpr32(b, L, insn.rn, true);
      if (isS) { b.u8(OP.local_tee); b.uleb(L.itmp0); }
      b.u8(OP.i32_const); b.sleb32(insn.imm);
      if (isS) { b.u8(OP.local_tee); b.uleb(L.itmp1); }
      b.u8(isSub ? OP.i32_sub : OP.i32_add);
      if (isS) {
        b.u8(OP.local_tee); b.uleb(L.itmp2);
        setGpr32(b, L, insn.rd, false);
      } else {
        setGpr32(b, L, insn.rd, true);
      }
    }
    if (isS) {
      if (fuseNzcv && insn.liveFlagsAfter === 0) return;
      if (consumer && emitFusedCompare(b, L, insn, consumer.cond)) return;
      if (isSub) emitSetSubFlags(b, L, is64, spillNzcv);
      else emitSetAddFlags(b, L, is64, spillNzcv);
    }
    return;
  }

  if (op === "and_imm" || op === "orr_imm" || op === "eor_imm" || op === "ands_imm") {
    const isS = op === "ands_imm";
    if (is64) {
      getGpr(b, L, insn.rn, false);
      b.u8(OP.i64_const); b.sleb64(insn.imm64);
      b.u8(op === "orr_imm" ? OP.i64_or : op === "eor_imm" ? OP.i64_xor : OP.i64_and);
      if (isS) { b.u8(OP.local_tee); b.uleb(L.tmp2); setGpr(b, L, insn.rd, false); }
      else setGpr(b, L, insn.rd, true);
    } else {
      getGpr32(b, L, insn.rn);
      b.u8(OP.i32_const); b.sleb32(Number(insn.imm64 & 0xffffffffn));
      b.u8(op === "orr_imm" ? OP.i32_or : op === "eor_imm" ? OP.i32_xor : OP.i32_and);
      if (isS) { b.u8(OP.local_tee); b.uleb(L.itmp2); setGpr32(b, L, insn.rd, false); }
      else setGpr32(b, L, insn.rd, true);
    }
    if (isS) {
      if (fuseNzcv && insn.liveFlagsAfter === 0) return;
      if (consumer && emitFusedCompare(b, L, insn, consumer.cond)) return;
      emitSetLogicFlags(b, L, is64, spillNzcv);
    }
    return;
  }

  if (op === "movz" || op === "movn" || op === "movk") {
    const val = BigInt(insn.imm) << BigInt(insn.shift);
    if (op === "movz") {
      b.u8(OP.i64_const); b.sleb64(val);
      setGpr(b, L, insn.rd, false);
    } else if (op === "movn") {
      const mask = is64 ? 0xffffffffffffffffn : 0xffffffffn;
      b.u8(OP.i64_const); b.sleb64((~val) & mask);
      setGpr(b, L, insn.rd, false);
    } else {
      const clearMask = ~(0xffffn << BigInt(insn.shift)) & (is64 ? 0xffffffffffffffffn : 0xffffffffn);
      getGpr(b, L, insn.rd, false);
      b.u8(OP.i64_const); b.sleb64(clearMask);
      b.u8(OP.i64_and);
      b.u8(OP.i64_const); b.sleb64(val);
      b.u8(OP.i64_or);
      setGpr(b, L, insn.rd, false);
    }
    return;
  }

  // ---- Bitfield: UBFM, SBFM, BFM (BFI/BFXIL), EXTR ----
  if (op === "ubfm" || op === "sbfm" || op === "bfm") {
    const immr = insn.imm;
    const imms = insn.shift;
    const bits = is64 ? 64 : 32;
    const maxS = bits - 1;
    if (op === "ubfm") {
      if (imms === maxS) {
        if (is64) {
          getGpr(b, L, insn.rn); b.u8(OP.i64_const); b.sleb64(immr); b.u8(OP.i64_shr_u); setGpr(b, L, insn.rd);
        } else {
          getGpr32(b, L, insn.rn); b.u8(OP.i32_const); b.sleb32(immr); b.u8(OP.i32_shr_u); setGpr32(b, L, insn.rd);
        }
        return;
      }
      if (imms + 1 === immr) {
        const sh = bits - immr;
        if (is64) {
          getGpr(b, L, insn.rn); b.u8(OP.i64_const); b.sleb64(sh); b.u8(OP.i64_shl); setGpr(b, L, insn.rd);
        } else {
          getGpr32(b, L, insn.rn); b.u8(OP.i32_const); b.sleb32(sh); b.u8(OP.i32_shl); setGpr32(b, L, insn.rd);
        }
        return;
      }
      if (imms >= immr) {
        const width = imms - immr + 1;
        const mask = (1n << BigInt(width)) - 1n;
        if (is64) {
          getGpr(b, L, insn.rn);
          if (immr > 0) { b.u8(OP.i64_const); b.sleb64(immr); b.u8(OP.i64_shr_u); }
          b.u8(OP.i64_const); b.sleb64(mask); b.u8(OP.i64_and);
          setGpr(b, L, insn.rd);
        } else {
          getGpr32(b, L, insn.rn);
          if (immr > 0) { b.u8(OP.i32_const); b.sleb32(immr); b.u8(OP.i32_shr_u); }
          b.u8(OP.i32_const); b.sleb32(Number(mask)); b.u8(OP.i32_and);
          setGpr32(b, L, insn.rd);
        }
      } else {
        const mask = (1n << BigInt(imms + 1)) - 1n;
        const sh = bits - immr;
        if (is64) {
          getGpr(b, L, insn.rn);
          b.u8(OP.i64_const); b.sleb64(mask); b.u8(OP.i64_and);
          b.u8(OP.i64_const); b.sleb64(sh); b.u8(OP.i64_shl);
          setGpr(b, L, insn.rd);
        } else {
          getGpr32(b, L, insn.rn);
          b.u8(OP.i32_const); b.sleb32(Number(mask)); b.u8(OP.i32_and);
          b.u8(OP.i32_const); b.sleb32(sh); b.u8(OP.i32_shl);
          setGpr32(b, L, insn.rd);
        }
      }
      return;
    }
    if (op === "sbfm") {
      if (imms === maxS) {
        if (is64) {
          getGpr(b, L, insn.rn); b.u8(OP.i64_const); b.sleb64(immr); b.u8(OP.i64_shr_s); setGpr(b, L, insn.rd);
        } else {
          getGpr32(b, L, insn.rn); b.u8(OP.i32_const); b.sleb32(immr); b.u8(OP.i32_shr_s); setGpr32(b, L, insn.rd);
        }
      } else if (imms >= immr) {
        // SBFX: sign-extend bits [immr..imms]
        const shL = maxS - imms;
        const shR = bits - (imms - immr + 1);
        if (is64) {
          getGpr(b, L, insn.rn);
          if (shL > 0) { b.u8(OP.i64_const); b.sleb64(shL); b.u8(OP.i64_shl); }
          b.u8(OP.i64_const); b.sleb64(shR); b.u8(OP.i64_shr_s);
          setGpr(b, L, insn.rd);
        } else {
          getGpr32(b, L, insn.rn);
          if (shL > 0) { b.u8(OP.i32_const); b.sleb32(shL); b.u8(OP.i32_shl); }
          b.u8(OP.i32_const); b.sleb32(shR); b.u8(OP.i32_shr_s);
          setGpr32(b, L, insn.rd);
        }
      } else {
        // SBFIZ: sign-extend low (imms+1) bits, then shift left by (bits - immr)
        const w = imms + 1;
        const extSh = bits - w;
        const lsb = bits - immr;
        if (is64) {
          getGpr(b, L, insn.rn);
          if (extSh > 0) {
            b.u8(OP.i64_const); b.sleb64(extSh); b.u8(OP.i64_shl);
            b.u8(OP.i64_const); b.sleb64(extSh); b.u8(OP.i64_shr_s);
          }
          b.u8(OP.i64_const); b.sleb64(lsb); b.u8(OP.i64_shl);
          setGpr(b, L, insn.rd);
        } else {
          getGpr32(b, L, insn.rn);
          if (extSh > 0) {
            b.u8(OP.i32_const); b.sleb32(extSh); b.u8(OP.i32_shl);
            b.u8(OP.i32_const); b.sleb32(extSh); b.u8(OP.i32_shr_s);
          }
          b.u8(OP.i32_const); b.sleb32(lsb); b.u8(OP.i32_shl);
          setGpr32(b, L, insn.rd);
        }
      }
      return;
    }
    // BFM (BFI / BFXIL)
    const fullMask = is64 ? 0xffffffffffffffffn : 0xffffffffn;
    if (imms >= immr) {
      // BFXIL: Rd = (Rd & ~mask) | ((Rn >>> immr) & mask)
      const width = imms - immr + 1;
      const mask = width >= bits ? fullMask : ((1n << BigInt(width)) - 1n);
      const invMask = (~mask) & fullMask;
      if (is64) {
        getGpr(b, L, insn.rd);
        b.u8(OP.i64_const); b.sleb64(invMask); b.u8(OP.i64_and);
        getGpr(b, L, insn.rn);
        if (immr > 0) { b.u8(OP.i64_const); b.sleb64(immr); b.u8(OP.i64_shr_u); }
        b.u8(OP.i64_const); b.sleb64(mask); b.u8(OP.i64_and);
        b.u8(OP.i64_or);
        setGpr(b, L, insn.rd);
      } else {
        getGpr32(b, L, insn.rd);
        b.u8(OP.i32_const); b.sleb32(Number(invMask)); b.u8(OP.i32_and);
        getGpr32(b, L, insn.rn);
        if (immr > 0) { b.u8(OP.i32_const); b.sleb32(immr); b.u8(OP.i32_shr_u); }
        b.u8(OP.i32_const); b.sleb32(Number(mask)); b.u8(OP.i32_and);
        b.u8(OP.i32_or);
        setGpr32(b, L, insn.rd);
      }
    } else {
      // BFI: lsb = bits - immr, width = imms + 1, mask = ((1<<w)-1) << lsb
      const lsb = bits - immr;
      const w = imms + 1;
      const mask = (((1n << BigInt(w)) - 1n) << BigInt(lsb)) & fullMask;
      const invMask = (~mask) & fullMask;
      if (is64) {
        getGpr(b, L, insn.rd);
        b.u8(OP.i64_const); b.sleb64(invMask); b.u8(OP.i64_and);
        getGpr(b, L, insn.rn);
        b.u8(OP.i64_const); b.sleb64(lsb); b.u8(OP.i64_shl);
        b.u8(OP.i64_const); b.sleb64(mask); b.u8(OP.i64_and);
        b.u8(OP.i64_or);
        setGpr(b, L, insn.rd);
      } else {
        getGpr32(b, L, insn.rd);
        b.u8(OP.i32_const); b.sleb32(Number(invMask)); b.u8(OP.i32_and);
        getGpr32(b, L, insn.rn);
        b.u8(OP.i32_const); b.sleb32(lsb); b.u8(OP.i32_shl);
        b.u8(OP.i32_const); b.sleb32(Number(mask)); b.u8(OP.i32_and);
        b.u8(OP.i32_or);
        setGpr32(b, L, insn.rd);
      }
    }
    return;
  }

  if (op === "extr") {
    const lsb = insn.imm;
    const bits = is64 ? 64 : 32;
    if (lsb === 0) {
      if (is64) { getGpr(b, L, insn.rm); setGpr(b, L, insn.rd); }
      else { getGpr32(b, L, insn.rm); setGpr32(b, L, insn.rd); }
    } else if (insn.rn === insn.rm) {
      if (is64) {
        getGpr(b, L, insn.rn); b.u8(OP.i64_const); b.sleb64(lsb); b.u8(OP.i64_rotr); setGpr(b, L, insn.rd);
      } else {
        getGpr32(b, L, insn.rn); b.u8(OP.i32_const); b.sleb32(lsb); b.u8(OP.i32_rotr); setGpr32(b, L, insn.rd);
      }
    } else {
      if (is64) {
        getGpr(b, L, insn.rm); b.u8(OP.i64_const); b.sleb64(lsb); b.u8(OP.i64_shr_u);
        getGpr(b, L, insn.rn); b.u8(OP.i64_const); b.sleb64(bits - lsb); b.u8(OP.i64_shl);
        b.u8(OP.i64_or);
        setGpr(b, L, insn.rd);
      } else {
        getGpr32(b, L, insn.rm); b.u8(OP.i32_const); b.sleb32(lsb); b.u8(OP.i32_shr_u);
        getGpr32(b, L, insn.rn); b.u8(OP.i32_const); b.sleb32(bits - lsb); b.u8(OP.i32_shl);
        b.u8(OP.i32_or);
        setGpr32(b, L, insn.rd);
      }
    }
    return;
  }

  // ---- Logical & Arithmetic Register ----
  if (
    op === "and_reg" || op === "bic_reg" || op === "orr_reg" || op === "orn_reg" ||
    op === "eor_reg" || op === "eon_reg" || op === "ands_reg" || op === "bics_reg"
  ) {
    const isS = op === "ands_reg" || op === "bics_reg";
    const invert = op === "bic_reg" || op === "orn_reg" || op === "eon_reg" || op === "bics_reg";
    if (is64) {
      getGpr(b, L, insn.rn);
      emitShiftedRm(b, L, insn);
      if (invert) { b.u8(OP.i64_const); b.sleb64(-1); b.u8(OP.i64_xor); }
      b.u8(
        op.startsWith("orr") || op.startsWith("orn") ? OP.i64_or
        : op.startsWith("eor") || op.startsWith("eon") ? OP.i64_xor
        : OP.i64_and
      );
      if (isS) { b.u8(OP.local_tee); b.uleb(L.tmp2); }
      setGpr(b, L, insn.rd);
    } else {
      getGpr32(b, L, insn.rn);
      emitShiftedRm(b, L, insn);
      if (invert) { b.u8(OP.i32_const); b.sleb32(-1); b.u8(OP.i32_xor); }
      b.u8(
        op.startsWith("orr") || op.startsWith("orn") ? OP.i32_or
        : op.startsWith("eor") || op.startsWith("eon") ? OP.i32_xor
        : OP.i32_and
      );
      if (isS) { b.u8(OP.local_tee); b.uleb(L.itmp2); }
      setGpr32(b, L, insn.rd);
    }
    if (isS) {
      if (fuseNzcv && insn.liveFlagsAfter === 0) return;
      if (consumer && emitFusedCompare(b, L, insn, consumer.cond)) return;
      emitSetLogicFlags(b, L, is64, spillNzcv);
    }
    return;
  }

  if (
    op === "add_reg" || op === "sub_reg" || op === "adds_reg" || op === "subs_reg" ||
    op === "add_ext" || op === "sub_ext" || op === "adds_ext" || op === "subs_ext"
  ) {
    const isSub = op.startsWith("sub");
    const isS = op.includes("s_");
    const isExt = op.endsWith("_ext");
    if (is64) {
      getGpr(b, L, insn.rn, isExt);
      if (isS) { b.u8(OP.local_tee); b.uleb(L.tmp0); }
      if (isExt) emitExtendedRm(b, L, true, insn.rm, insn.extType, insn.shift);
      else emitShiftedRm(b, L, insn);
      if (isS) { b.u8(OP.local_tee); b.uleb(L.tmp1); }
      b.u8(isSub ? OP.i64_sub : OP.i64_add);
      if (isS) { b.u8(OP.local_tee); b.uleb(L.tmp2); setGpr(b, L, insn.rd, false); }
      else setGpr(b, L, insn.rd, isExt);
    } else {
      getGpr32(b, L, insn.rn, isExt);
      if (isS) { b.u8(OP.local_tee); b.uleb(L.itmp0); }
      if (isExt) emitExtendedRm(b, L, false, insn.rm, insn.extType, insn.shift);
      else emitShiftedRm(b, L, insn);
      if (isS) { b.u8(OP.local_tee); b.uleb(L.itmp1); }
      b.u8(isSub ? OP.i32_sub : OP.i32_add);
      if (isS) { b.u8(OP.local_tee); b.uleb(L.itmp2); setGpr32(b, L, insn.rd, false); }
      else setGpr32(b, L, insn.rd, isExt);
    }
    if (isS) {
      if (fuseNzcv && insn.liveFlagsAfter === 0) return;
      if (consumer && emitFusedCompare(b, L, insn, consumer.cond)) return;
      if (isSub) emitSetSubFlags(b, L, is64, spillNzcv);
      else emitSetAddFlags(b, L, is64, spillNzcv);
    }
    return;
  }

  // ---- Add/Sub with Carry: ADC, ADCS, SBC, SBCS ----
  if (op === "adc" || op === "adcs" || op === "sbc" || op === "sbcs") {
    const isSub = op === "sbc" || op === "sbcs";
    const isS = op === "adcs" || op === "sbcs";
    if (spillNzcv) {
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      b.u8(OP.i32_load); emitMemArg(b, 2, KW_REGS_NZCV_OFF, 0);
      b.u8(OP.local_set); b.uleb(L.nzcv);
    }
    // Extract carry bit (0 or 1) into L.itmp2 (temporarily) -> use L.cmp
    b.u8(OP.local_get); b.uleb(L.nzcv);
    b.u8(OP.i32_const); b.sleb32(29);
    b.u8(OP.i32_shr_u);
    b.u8(OP.i32_const); b.sleb32(1);
    b.u8(OP.i32_and);
    b.u8(OP.local_set); b.uleb(L.cmp);

    // Exact ARM64 AddWithCarry(a, isSub ? ~b : b, C)
    if (is64) {
      getGpr(b, L, insn.rn);
      b.u8(OP.local_set); b.uleb(L.tmp0); // a
      getGpr(b, L, insn.rm);
      if (isSub) { b.u8(OP.i64_const); b.sleb64(-1); b.u8(OP.i64_xor); }
      b.u8(OP.local_set); b.uleb(L.tmp1); // b'
      // sum1 = a + b'
      b.u8(OP.local_get); b.uleb(L.tmp0);
      b.u8(OP.local_get); b.uleb(L.tmp1);
      b.u8(OP.i64_add);
      b.u8(OP.local_tee); b.uleb(L.tmp3);
      // res = sum1 + C
      b.u8(OP.local_get); b.uleb(L.cmp);
      b.u8(OP.i64_extend_i32_u);
      b.u8(OP.i64_add);
      b.u8(OP.local_tee); b.uleb(L.tmp2);
      setGpr(b, L, insn.rd);
      if (isS && (!fuseNzcv || insn.liveFlagsAfter !== 0)) {
        // N, Z, C = (sum1 <u a) | (res <u sum1), V = (~(a ^ b') & (a ^ res)) <s 0
        b.u8(OP.local_get); b.uleb(L.tmp2);
        b.u8(OP.i64_const); b.sleb64(0);
        b.u8(OP.i64_lt_s);
        b.u8(OP.i32_const); b.sleb32(31);
        b.u8(OP.i32_shl);
        b.u8(OP.local_get); b.uleb(L.tmp2);
        b.u8(OP.i64_eqz);
        b.u8(OP.i32_const); b.sleb32(30);
        b.u8(OP.i32_shl);
        b.u8(OP.i32_or);
        b.u8(OP.local_get); b.uleb(L.tmp3);
        b.u8(OP.local_get); b.uleb(L.tmp0);
        b.u8(OP.i64_lt_u);
        b.u8(OP.local_get); b.uleb(L.tmp2);
        b.u8(OP.local_get); b.uleb(L.tmp3);
        b.u8(OP.i64_lt_u);
        b.u8(OP.i32_or);
        b.u8(OP.i32_const); b.sleb32(29);
        b.u8(OP.i32_shl);
        b.u8(OP.i32_or);
        b.u8(OP.local_get); b.uleb(L.tmp0);
        b.u8(OP.local_get); b.uleb(L.tmp1);
        b.u8(OP.i64_xor);
        b.u8(OP.i64_const); b.sleb64(-1);
        b.u8(OP.i64_xor);
        b.u8(OP.local_get); b.uleb(L.tmp0);
        b.u8(OP.local_get); b.uleb(L.tmp2);
        b.u8(OP.i64_xor);
        b.u8(OP.i64_and);
        b.u8(OP.i64_const); b.sleb64(0);
        b.u8(OP.i64_lt_s);
        b.u8(OP.i32_const); b.sleb32(28);
        b.u8(OP.i32_shl);
        b.u8(OP.i32_or);
        b.u8(OP.local_set); b.uleb(L.nzcv);
        emitSpillNzcvIfNeeded(b, L, spillNzcv);
      }
    } else {
      getGpr32(b, L, insn.rn);
      b.u8(OP.local_set); b.uleb(L.itmp0); // a
      getGpr32(b, L, insn.rm);
      if (isSub) { b.u8(OP.i32_const); b.sleb32(-1); b.u8(OP.i32_xor); }
      b.u8(OP.local_set); b.uleb(L.itmp1); // b'
      b.u8(OP.local_get); b.uleb(L.itmp0);
      b.u8(OP.local_get); b.uleb(L.itmp1);
      b.u8(OP.i32_add);
      b.u8(OP.local_tee); b.uleb(L.va32); // sum1
      b.u8(OP.local_get); b.uleb(L.cmp);
      b.u8(OP.i32_add);
      b.u8(OP.local_tee); b.uleb(L.itmp2); // res
      setGpr32(b, L, insn.rd);
      if (isS && (!fuseNzcv || insn.liveFlagsAfter !== 0)) {
        b.u8(OP.local_get); b.uleb(L.itmp2);
        b.u8(OP.i32_const); b.sleb32(0);
        b.u8(OP.i32_lt_s);
        b.u8(OP.i32_const); b.sleb32(31);
        b.u8(OP.i32_shl);
        b.u8(OP.local_get); b.uleb(L.itmp2);
        b.u8(OP.i32_eqz);
        b.u8(OP.i32_const); b.sleb32(30);
        b.u8(OP.i32_shl);
        b.u8(OP.i32_or);
        b.u8(OP.local_get); b.uleb(L.va32);
        b.u8(OP.local_get); b.uleb(L.itmp0);
        b.u8(OP.i32_lt_u);
        b.u8(OP.local_get); b.uleb(L.itmp2);
        b.u8(OP.local_get); b.uleb(L.va32);
        b.u8(OP.i32_lt_u);
        b.u8(OP.i32_or);
        b.u8(OP.i32_const); b.sleb32(29);
        b.u8(OP.i32_shl);
        b.u8(OP.i32_or);
        b.u8(OP.local_get); b.uleb(L.itmp0);
        b.u8(OP.local_get); b.uleb(L.itmp1);
        b.u8(OP.i32_xor);
        b.u8(OP.i32_const); b.sleb32(-1);
        b.u8(OP.i32_xor);
        b.u8(OP.local_get); b.uleb(L.itmp0);
        b.u8(OP.local_get); b.uleb(L.itmp2);
        b.u8(OP.i32_xor);
        b.u8(OP.i32_and);
        b.u8(OP.i32_const); b.sleb32(0);
        b.u8(OP.i32_lt_s);
        b.u8(OP.i32_const); b.sleb32(28);
        b.u8(OP.i32_shl);
        b.u8(OP.i32_or);
        b.u8(OP.local_set); b.uleb(L.nzcv);
        emitSpillNzcvIfNeeded(b, L, spillNzcv);
      }
    }
    return;
  }

  // ---- Conditional compare: CCMP / CCMN ----
  if (op === "ccmp_imm" || op === "ccmp_reg" || op === "ccmn_imm" || op === "ccmn_reg") {
    const isSub = op === "ccmp_imm" || op === "ccmp_reg";
    const isImm = op === "ccmp_imm" || op === "ccmn_imm";
    emitEvalCondFromNzcv(b, L, insn.cond, spillNzcv);
    b.u8(OP.if_); b.u8(VOID);
    if (is64) {
      getGpr(b, L, insn.rn);
      b.u8(OP.local_tee); b.uleb(L.tmp0);
      if (isImm) { b.u8(OP.i64_const); b.sleb64(insn.imm); }
      else getGpr(b, L, insn.rm);
      b.u8(OP.local_tee); b.uleb(L.tmp1);
      b.u8(isSub ? OP.i64_sub : OP.i64_add);
      b.u8(OP.local_set); b.uleb(L.tmp2);
    } else {
      getGpr32(b, L, insn.rn);
      b.u8(OP.local_tee); b.uleb(L.itmp0);
      if (isImm) { b.u8(OP.i32_const); b.sleb32(insn.imm); }
      else getGpr32(b, L, insn.rm);
      b.u8(OP.local_tee); b.uleb(L.itmp1);
      b.u8(isSub ? OP.i32_sub : OP.i32_add);
      b.u8(OP.local_set); b.uleb(L.itmp2);
    }
    if (isSub) emitSetSubFlags(b, L, is64, spillNzcv);
    else emitSetAddFlags(b, L, is64, spillNzcv);
    b.u8(OP.else_);
    b.u8(OP.i32_const); b.sleb32((insn.shift & 0xf) << 28);
    b.u8(OP.local_set); b.uleb(L.nzcv);
    emitSpillNzcvIfNeeded(b, L, spillNzcv);
    b.u8(OP.end);
    return;
  }

  // ---- Conditional select: CSEL / CSINC / CSINV / CSNEG ----
  if (op === "csel" || op === "csinc" || op === "csinv" || op === "csneg") {
    if (is64) {
      getGpr(b, L, insn.rn);
      getGpr(b, L, insn.rm);
      if (op === "csinc") { b.u8(OP.i64_const); b.sleb64(1); b.u8(OP.i64_add); }
      else if (op === "csinv") { b.u8(OP.i64_const); b.sleb64(-1); b.u8(OP.i64_xor); }
      else if (op === "csneg") {
        b.u8(OP.local_set); b.uleb(L.tmp0);
        b.u8(OP.i64_const); b.sleb64(0);
        b.u8(OP.local_get); b.uleb(L.tmp0);
        b.u8(OP.i64_sub);
      }
      if (fuseNzcv && insn.fusedFrom != null) { b.u8(OP.local_get); b.uleb(L.cmp); }
      else emitEvalCondFromNzcv(b, L, insn.cond, spillNzcv);
      b.u8(OP.select);
      setGpr(b, L, insn.rd);
    } else {
      getGpr32(b, L, insn.rn);
      getGpr32(b, L, insn.rm);
      if (op === "csinc") { b.u8(OP.i32_const); b.sleb32(1); b.u8(OP.i32_add); }
      else if (op === "csinv") { b.u8(OP.i32_const); b.sleb32(-1); b.u8(OP.i32_xor); }
      else if (op === "csneg") {
        b.u8(OP.local_set); b.uleb(L.itmp0);
        b.u8(OP.i32_const); b.sleb32(0);
        b.u8(OP.local_get); b.uleb(L.itmp0);
        b.u8(OP.i32_sub);
      }
      if (fuseNzcv && insn.fusedFrom != null) { b.u8(OP.local_get); b.uleb(L.cmp); }
      else emitEvalCondFromNzcv(b, L, insn.cond, spillNzcv);
      b.u8(OP.select);
      setGpr32(b, L, insn.rd);
    }
    return;
  }

  // ---- Multiply / Divide / Variable Shifts / Bit Manipulation ----
  if (op === "madd" || op === "msub") {
    if (is64) {
      if (insn.ra !== 31) getGpr(b, L, insn.ra);
      getGpr(b, L, insn.rn);
      getGpr(b, L, insn.rm);
      b.u8(OP.i64_mul);
      if (insn.ra !== 31) b.u8(op === "msub" ? OP.i64_sub : OP.i64_add);
      else if (op === "msub") {
        b.u8(OP.local_set); b.uleb(L.tmp0);
        b.u8(OP.i64_const); b.sleb64(0);
        b.u8(OP.local_get); b.uleb(L.tmp0);
        b.u8(OP.i64_sub);
      }
      setGpr(b, L, insn.rd);
    } else {
      if (insn.ra !== 31) getGpr32(b, L, insn.ra);
      getGpr32(b, L, insn.rn);
      getGpr32(b, L, insn.rm);
      b.u8(OP.i32_mul);
      if (insn.ra !== 31) b.u8(op === "msub" ? OP.i32_sub : OP.i32_add);
      else if (op === "msub") {
        b.u8(OP.local_set); b.uleb(L.itmp0);
        b.u8(OP.i32_const); b.sleb32(0);
        b.u8(OP.local_get); b.uleb(L.itmp0);
        b.u8(OP.i32_sub);
      }
      setGpr32(b, L, insn.rd);
    }
    return;
  }

  if (op === "smaddl" || op === "smsubl" || op === "umaddl" || op === "umsubl") {
    const isSigned = op === "smaddl" || op === "smsubl";
    const isSub = op === "smsubl" || op === "umsubl";
    if (insn.ra !== 31) getGpr(b, L, insn.ra);
    getGpr32(b, L, insn.rn);
    b.u8(isSigned ? OP.i64_extend_i32_s : OP.i64_extend_i32_u);
    getGpr32(b, L, insn.rm);
    b.u8(isSigned ? OP.i64_extend_i32_s : OP.i64_extend_i32_u);
    b.u8(OP.i64_mul);
    if (insn.ra !== 31) b.u8(isSub ? OP.i64_sub : OP.i64_add);
    else if (isSub) {
      b.u8(OP.local_set); b.uleb(L.tmp0);
      b.u8(OP.i64_const); b.sleb64(0);
      b.u8(OP.local_get); b.uleb(L.tmp0);
      b.u8(OP.i64_sub);
    }
    setGpr(b, L, insn.rd);
    return;
  }

  if (op === "umulh" || op === "smulh") {
    getGpr(b, L, insn.rn);
    b.u8(OP.local_set); b.uleb(L.tmp0);
    getGpr(b, L, insn.rm);
    b.u8(OP.local_set); b.uleb(L.tmp1);
    emitMulh64(b, L, op === "smulh");
    setGpr(b, L, insn.rd);
    return;
  }

  if (op === "udiv" || op === "sdiv") {
    const isSigned = op === "sdiv";
    if (is64) {
      getGpr(b, L, insn.rn); b.u8(OP.local_set); b.uleb(L.tmp0);
      getGpr(b, L, insn.rm); b.u8(OP.local_tee); b.uleb(L.tmp1);
      b.u8(OP.i64_eqz);
      b.u8(OP.if_); b.u8(I64);
      b.u8(OP.i64_const); b.sleb64(0);
      b.u8(OP.else_);
      if (isSigned) {
        // Guard INT64_MIN / -1 -> INT64_MIN
        b.u8(OP.local_get); b.uleb(L.tmp0);
        b.u8(OP.i64_const); b.sleb64(-0x8000000000000000n);
        b.u8(OP.i64_eq);
        b.u8(OP.local_get); b.uleb(L.tmp1);
        b.u8(OP.i64_const); b.sleb64(-1);
        b.u8(OP.i64_eq);
        b.u8(OP.i32_and);
        b.u8(OP.if_); b.u8(I64);
        b.u8(OP.i64_const); b.sleb64(-0x8000000000000000n);
        b.u8(OP.else_);
        b.u8(OP.local_get); b.uleb(L.tmp0);
        b.u8(OP.local_get); b.uleb(L.tmp1);
        b.u8(OP.i64_div_s);
        b.u8(OP.end);
      } else {
        b.u8(OP.local_get); b.uleb(L.tmp0);
        b.u8(OP.local_get); b.uleb(L.tmp1);
        b.u8(OP.i64_div_u);
      }
      b.u8(OP.end);
      setGpr(b, L, insn.rd);
    } else {
      getGpr32(b, L, insn.rn); b.u8(OP.local_set); b.uleb(L.itmp0);
      getGpr32(b, L, insn.rm); b.u8(OP.local_tee); b.uleb(L.itmp1);
      b.u8(OP.i32_eqz);
      b.u8(OP.if_); b.u8(I32);
      b.u8(OP.i32_const); b.sleb32(0);
      b.u8(OP.else_);
      if (isSigned) {
        b.u8(OP.local_get); b.uleb(L.itmp0);
        b.u8(OP.i32_const); b.sleb32(-0x80000000);
        b.u8(OP.i32_eq);
        b.u8(OP.local_get); b.uleb(L.itmp1);
        b.u8(OP.i32_const); b.sleb32(-1);
        b.u8(OP.i32_eq);
        b.u8(OP.i32_and);
        b.u8(OP.if_); b.u8(I32);
        b.u8(OP.i32_const); b.sleb32(-0x80000000);
        b.u8(OP.else_);
        b.u8(OP.local_get); b.uleb(L.itmp0);
        b.u8(OP.local_get); b.uleb(L.itmp1);
        b.u8(OP.i32_div_s);
        b.u8(OP.end);
      } else {
        b.u8(OP.local_get); b.uleb(L.itmp0);
        b.u8(OP.local_get); b.uleb(L.itmp1);
        b.u8(OP.i32_div_u);
      }
      b.u8(OP.end);
      setGpr32(b, L, insn.rd);
    }
    return;
  }

  if (op === "lslv" || op === "lsrv" || op === "asrv" || op === "rorv") {
    if (is64) {
      getGpr(b, L, insn.rn);
      getGpr(b, L, insn.rm);
      b.u8(op === "lslv" ? OP.i64_shl : op === "lsrv" ? OP.i64_shr_u : op === "asrv" ? OP.i64_shr_s : OP.i64_rotr);
      setGpr(b, L, insn.rd);
    } else {
      getGpr32(b, L, insn.rn);
      getGpr32(b, L, insn.rm);
      b.u8(op === "lslv" ? OP.i32_shl : op === "lsrv" ? OP.i32_shr_u : op === "asrv" ? OP.i32_shr_s : OP.i32_rotr);
      setGpr32(b, L, insn.rd);
    }
    return;
  }

  if (op === "clz") {
    if (is64) { getGpr(b, L, insn.rn); b.u8(OP.i64_clz); setGpr(b, L, insn.rd); }
    else { getGpr32(b, L, insn.rn); b.u8(OP.i32_clz); setGpr32(b, L, insn.rd); }
    return;
  }

  if (op === "cls") {
    if (is64) {
      getGpr(b, L, insn.rn);
      b.u8(OP.local_tee); b.uleb(L.tmp0);
      b.u8(OP.local_get); b.uleb(L.tmp0);
      b.u8(OP.i64_const); b.sleb64(63);
      b.u8(OP.i64_shr_s);
      b.u8(OP.i64_xor);
      b.u8(OP.i64_clz);
      b.u8(OP.i64_const); b.sleb64(1);
      b.u8(OP.i64_sub);
      setGpr(b, L, insn.rd);
    } else {
      getGpr32(b, L, insn.rn);
      b.u8(OP.local_tee); b.uleb(L.itmp0);
      b.u8(OP.local_get); b.uleb(L.itmp0);
      b.u8(OP.i32_const); b.sleb32(31);
      b.u8(OP.i32_shr_s);
      b.u8(OP.i32_xor);
      b.u8(OP.i32_clz);
      b.u8(OP.i32_const); b.sleb32(1);
      b.u8(OP.i32_sub);
      setGpr32(b, L, insn.rd);
    }
    return;
  }

  if (op === "rev16") {
    if (is64) { getGpr(b, L, insn.rn); b.u8(OP.local_set); b.uleb(L.tmp0); emitRev16_64(b, L); setGpr(b, L, insn.rd); }
    else { getGpr32(b, L, insn.rn); b.u8(OP.local_set); b.uleb(L.itmp0); emitRev16_32(b, L); setGpr32(b, L, insn.rd); }
    return;
  }

  if (op === "rev32") {
    if (is64) { getGpr(b, L, insn.rn); b.u8(OP.local_set); b.uleb(L.tmp0); emitRev32_64(b, L); setGpr(b, L, insn.rd); }
    else { getGpr32(b, L, insn.rn); b.u8(OP.local_set); b.uleb(L.itmp0); emitRev32_32(b, L); setGpr32(b, L, insn.rd); }
    return;
  }

  if (op === "rev") {
    if (is64) {
      getGpr(b, L, insn.rn); b.u8(OP.local_set); b.uleb(L.tmp0);
      emitRev32_64(b, L);
      b.u8(OP.i64_const); b.sleb64(32); b.u8(OP.i64_rotr);
      setGpr(b, L, insn.rd);
    } else {
      getGpr32(b, L, insn.rn); b.u8(OP.local_set); b.uleb(L.itmp0);
      emitRev32_32(b, L);
      setGpr32(b, L, insn.rd);
    }
    return;
  }

  if (op === "rbit") {
    if (is64) { getGpr(b, L, insn.rn); b.u8(OP.local_set); b.uleb(L.tmp0); emitRbit64(b, L); setGpr(b, L, insn.rd); }
    else { getGpr32(b, L, insn.rn); b.u8(OP.local_set); b.uleb(L.itmp0); emitRbit32(b, L); setGpr32(b, L, insn.rd); }
    return;
  }

  if (op === "nop") return;
  if (op === "clrex") {
    if (ctx.exclSizeGlobalIdx >= 0) {
      b.u8(OP.i32_const); b.sleb32(0);
      b.u8(OP.global_set); b.uleb(ctx.exclSizeGlobalIdx);
    }
    return;
  }

  // ---- MRS / MSR (TPIDR_EL0, NZCV, FPCR, FPSR) ----
  if (op === "mrs") {
    if (insn.imm === 0x5e82) { // TPIDR_EL0
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      b.u8(OP.i64_load); emitMemArg(b, 3, KW_REGS_TPIDR_OFF, 0);
      setGpr(b, L, insn.rd);
      return;
    }
    if (insn.imm === 0x5a10) { // NZCV
      if (spillNzcv) {
        b.u8(OP.local_get); b.uleb(L.regsPtr);
        b.u8(OP.i32_load); emitMemArg(b, 2, KW_REGS_NZCV_OFF, 0);
        b.u8(OP.local_set); b.uleb(L.nzcv);
      }
      b.u8(OP.local_get); b.uleb(L.nzcv);
      b.u8(OP.i64_extend_i32_u);
      setGpr(b, L, insn.rd);
      return;
    }
    if (insn.imm === 0x5a20) { // FPCR
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      b.u8(OP.i64_load32_u); emitMemArg(b, 2, KW_REGS_FPCR_OFF, 0);
      setGpr(b, L, insn.rd);
      return;
    }
    if (insn.imm === 0x5a21) { // FPSR
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      b.u8(OP.i64_load32_u); emitMemArg(b, 2, KW_REGS_FPSR_OFF, 0);
      setGpr(b, L, insn.rd);
      return;
    }
    if (ctx.abiVersion >= 2) {
      emitV2FallbackOrBailout(b, L, ctx, insn.pc, ctx.stepFallbackIdx, BAILOUT_UNLIFTED, true);
      return;
    }
  }

  if (op === "msr") {
    if (insn.imm === 0x5e82) { // TPIDR_EL0
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      getGpr(b, L, insn.rt);
      b.u8(OP.i64_store); emitMemArg(b, 3, KW_REGS_TPIDR_OFF, 0);
      return;
    }
    if (insn.imm === 0x5a10) { // NZCV
      getGpr32(b, L, insn.rt);
      b.u8(OP.i32_const); b.sleb32(-0x10000000);
      b.u8(OP.i32_and);
      b.u8(OP.local_set); b.uleb(L.nzcv);
      emitSpillNzcvIfNeeded(b, L, spillNzcv);
      return;
    }
    if (insn.imm === 0x5a20) { // FPCR
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      getGpr32(b, L, insn.rt);
      b.u8(OP.i32_store); emitMemArg(b, 2, KW_REGS_FPCR_OFF, 0);
      return;
    }
    if (insn.imm === 0x5a21) { // FPSR
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      getGpr32(b, L, insn.rt);
      b.u8(OP.i32_store); emitMemArg(b, 2, KW_REGS_FPSR_OFF, 0);
      return;
    }
    if (ctx.abiVersion >= 2) {
      emitV2FallbackOrBailout(b, L, ctx, insn.pc, ctx.stepFallbackIdx, BAILOUT_UNLIFTED, true);
      return;
    }
  }

  // ---- Atomic CAS & LSE RMW (single-threaded Wasm atomic semantics) ----
  if (op === "cas") {
    const sz = insn.mem.size;
    if (ctx.hwMemDirect) {
      const mo = emitDirectMemAddr(b, L, insn, ctx);
      b.u8(OP.local_tee); b.uleb(L.va32);
      b.u8(sz === 1 ? OP.i64_load8_u : sz === 2 ? OP.i64_load16_u : sz === 4 ? OP.i64_load32_u : OP.i64_load);
      emitMemArg(b, 0, mo, 1);
      b.u8(OP.local_tee); b.uleb(L.tmp0);
      getGpr(b, L, insn.rm);
      if (sz === 1) { b.u8(OP.i64_const); b.sleb64(0xff); b.u8(OP.i64_and); }
      else if (sz === 2) { b.u8(OP.i64_const); b.sleb64(0xffff); b.u8(OP.i64_and); }
      else if (sz === 4) { b.u8(OP.i64_const); b.sleb64(0xffffffffn); b.u8(OP.i64_and); }
      b.u8(OP.i64_eq);
      b.u8(OP.if_); b.u8(VOID);
      b.u8(OP.local_get); b.uleb(L.va32);
      getGpr(b, L, insn.rt);
      b.u8(sz === 1 ? OP.i64_store8 : sz === 2 ? OP.i64_store16 : sz === 4 ? OP.i64_store32 : OP.i64_store);
      emitMemArg(b, 0, mo, 1);
      b.u8(OP.end);
      b.u8(OP.local_get); b.uleb(L.tmp0);
      setGpr(b, L, insn.rm);
      return;
    }
    emitMemAddrPre(b, L, insn, ctx);
    emitHwPermCheck(b, L, true, sz);
    b.u8(OP.local_tee); b.uleb(L.va32);
    // old = load(va32)
    b.u8(sz === 1 ? OP.i64_load8_u : sz === 2 ? OP.i64_load16_u : sz === 4 ? OP.i64_load32_u : OP.i64_load);
    emitMemArg(b, 0, 0, 1);
    b.u8(OP.local_tee); b.uleb(L.tmp0); // old
    // expected = mask(Rs)
    getGpr(b, L, insn.rm);
    if (sz === 1) { b.u8(OP.i64_const); b.sleb64(0xff); b.u8(OP.i64_and); }
    else if (sz === 2) { b.u8(OP.i64_const); b.sleb64(0xffff); b.u8(OP.i64_and); }
    else if (sz === 4) { b.u8(OP.i64_const); b.sleb64(0xffffffffn); b.u8(OP.i64_and); }
    b.u8(OP.i64_eq);
    b.u8(OP.if_); b.u8(VOID);
    b.u8(OP.local_get); b.uleb(L.va32);
    getGpr(b, L, insn.rt);
    b.u8(sz === 1 ? OP.i64_store8 : sz === 2 ? OP.i64_store16 : sz === 4 ? OP.i64_store32 : OP.i64_store);
    emitMemArg(b, 0, 0, 1);
    b.u8(OP.end);
    b.u8(OP.local_get); b.uleb(L.tmp0);
    setGpr(b, L, insn.rm);
    return;
  }

  if (
    op === "ldadd" || op === "ldclr" || op === "ldeor" || op === "ldset" ||
    op === "ldsmax" || op === "ldsmin" || op === "ldumax" || op === "ldumin" || op === "swp"
  ) {
    const sz = insn.mem.size;
    emitMemAddrPre(b, L, insn, ctx);
    if (ctx.hwMemDirect) emitUncheckedVa32(b, L);
    else emitHwPermCheck(b, L, true, sz);
    b.u8(OP.local_tee); b.uleb(L.va32);
    b.u8(sz === 1 ? OP.i64_load8_u : sz === 2 ? OP.i64_load16_u : sz === 4 ? OP.i64_load32_u : OP.i64_load);
    emitMemArg(b, 0, 0, 1);
    b.u8(OP.local_set); b.uleb(L.tmp0); // old

    b.u8(OP.local_get); b.uleb(L.va32);
    if (op === "swp") {
      getGpr(b, L, insn.rm);
    } else if (op === "ldadd" || op === "ldclr" || op === "ldeor" || op === "ldset") {
      b.u8(OP.local_get); b.uleb(L.tmp0);
      getGpr(b, L, insn.rm);
      if (op === "ldclr") { b.u8(OP.i64_const); b.sleb64(-1); b.u8(OP.i64_xor); b.u8(OP.i64_and); }
      else if (op === "ldadd") b.u8(OP.i64_add);
      else if (op === "ldeor") b.u8(OP.i64_xor);
      else b.u8(OP.i64_or);
    } else {
      // ldsmax/ldsmin/ldumax/ldumin
      const isSigned = op === "ldsmax" || op === "ldsmin";
      const isMax = op === "ldsmax" || op === "ldumax";
      const extVal = (push) => {
        push();
        if (isSigned) {
          if (sz === 1) b.u8(OP.i64_extend8_s);
          else if (sz === 2) b.u8(OP.i64_extend16_s);
          else if (sz === 4) b.u8(OP.i64_extend32_s);
        } else if (sz < 8) {
          b.u8(OP.i64_const); b.sleb64((1n << BigInt(sz * 8)) - 1n); b.u8(OP.i64_and);
        }
      };
      extVal(() => { b.u8(OP.local_get); b.uleb(L.tmp0); });
      b.u8(OP.local_set); b.uleb(L.tmp1);
      extVal(() => getGpr(b, L, insn.rm));
      b.u8(OP.local_set); b.uleb(L.tmp2);
      b.u8(OP.local_get); b.uleb(L.tmp1);
      b.u8(OP.local_get); b.uleb(L.tmp2);
      b.u8(OP.local_get); b.uleb(L.tmp1);
      b.u8(OP.local_get); b.uleb(L.tmp2);
      b.u8(isSigned ? (isMax ? OP.i64_gt_s : OP.i64_lt_s) : (isMax ? OP.i64_gt_u : OP.i64_lt_u));
      b.u8(OP.select);
    }
    b.u8(sz === 1 ? OP.i64_store8 : sz === 2 ? OP.i64_store16 : sz === 4 ? OP.i64_store32 : OP.i64_store);
    emitMemArg(b, 0, 0, 1);
    b.u8(OP.local_get); b.uleb(L.tmp0);
    setGpr(b, L, insn.rt);
    return;
  }

  // ---- NEON De-Interleaving / Interleaving Structure Loads/Stores: LD2/ST2, LD4/ST4 ----
  if (op === "simd_ld2" || op === "simd_st2") {
    const { Q, elemBytes: eb } = insn.vec;
    const r0 = insn.rt & 31;
    const r1 = (insn.rt + 1) & 31;
    emitMemAddrPre(b, L, insn, ctx);
    if (ctx.hwMemDirect) emitUncheckedVa32(b, L);
    else emitHwPermCheck(b, L, op === "simd_st2", Q === 1 ? 32 : 16);
    b.u8(OP.local_set); b.uleb(L.va32);
    if (op === "simd_ld2") {
      const lanes = (Q === 1 ? 16 : 8) / eb;
      b.u8(OP.local_get); b.uleb(L.va32);
      emitSimd(b, OP.v128_load); emitMemArg(b, 0, 0, 1);
      b.u8(OP.local_set); b.uleb(L.vtmp0);
      if (Q === 1) {
        b.u8(OP.local_get); b.uleb(L.va32);
        emitSimd(b, OP.v128_load); emitMemArg(b, 0, 16, 1);
        b.u8(OP.local_set); b.uleb(L.vtmp1);
      } else {
        emitZeroV128(b);
        b.u8(OP.local_set); b.uleb(L.vtmp1);
      }
      // r0 = even elements, r1 = odd elements
      for (let c = 0; c < 2; c++) {
        b.u8(OP.local_get); b.uleb(L.vtmp0);
        b.u8(OP.local_get); b.uleb(L.vtmp1);
        emitSimd(b, OP.i8x16_shuffle);
        for (let i = 0; i < lanes; i++) {
          const base = (2 * i + c) * eb;
          for (let k = 0; k < eb; k++) b.u8(base + k);
        }
        if (Q === 0) {
          for (let k = 0; k < 8; k++) b.u8(16); // byte from zero vtmp1
        }
        b.u8(OP.local_set); b.uleb(L.v[c === 0 ? r0 : r1]);
      }
    } else {
      // ST2: interleave r0 and r1
      const lanes = (Q === 1 ? 16 : 8) / eb;
      const halfLanes = Q === 1 ? (lanes >> 1) : lanes;
      // Low 16 bytes
      b.u8(OP.local_get); b.uleb(L.va32);
      b.u8(OP.local_get); b.uleb(L.v[r0]);
      b.u8(OP.local_get); b.uleb(L.v[r1]);
      emitSimd(b, OP.i8x16_shuffle);
      for (let i = 0; i < halfLanes; i++) {
        for (let k = 0; k < eb; k++) b.u8(i * eb + k);
        for (let k = 0; k < eb; k++) b.u8(16 + i * eb + k);
      }
      emitSimd(b, OP.v128_store); emitMemArg(b, 0, 0, 1);
      if (Q === 1) {
        // High 16 bytes
        b.u8(OP.local_get); b.uleb(L.va32);
        b.u8(OP.local_get); b.uleb(L.v[r0]);
        b.u8(OP.local_get); b.uleb(L.v[r1]);
        emitSimd(b, OP.i8x16_shuffle);
        for (let i = 0; i < halfLanes; i++) {
          const idx = halfLanes + i;
          for (let k = 0; k < eb; k++) b.u8(idx * eb + k);
          for (let k = 0; k < eb; k++) b.u8(16 + idx * eb + k);
        }
        emitSimd(b, OP.v128_store); emitMemArg(b, 0, 16, 1);
      }
    }
    emitMemAddrPost(b, L, insn);
    return;
  }

  if (op === "simd_ld4" || op === "simd_st4") {
    const { Q, elemBytes: eb } = insn.vec;
    const regs = [insn.rt & 31, (insn.rt + 1) & 31, (insn.rt + 2) & 31, (insn.rt + 3) & 31];
    emitMemAddrPre(b, L, insn, ctx);
    if (ctx.hwMemDirect) emitUncheckedVa32(b, L);
    else emitHwPermCheck(b, L, op === "simd_st4", Q === 1 ? 64 : 32);
    b.u8(OP.local_set); b.uleb(L.va32);
    if (op === "simd_ld4") {
      if (Q === 1 && eb === 8) {
        // LD4 {v0.2d..v3.2d}: r0=[a0,b0], r1=[c0,d0], r2=[a1,b1], r3=[c1,d1]
        for (let k = 0; k < 4; k++) {
          b.u8(OP.local_get); b.uleb(L.va32);
          emitSimd(b, OP.v128_load); emitMemArg(b, 0, k * 16, 1);
          b.u8(OP.local_set); b.uleb(L[`vtmp${k}`]);
        }
        const pairs = [[0, 2, 0], [0, 2, 8], [1, 3, 0], [1, 3, 8]];
        for (let c = 0; c < 4; c++) {
          const [aIdx, bIdx, off] = pairs[c];
          b.u8(OP.local_get); b.uleb(L[`vtmp${aIdx}`]);
          b.u8(OP.local_get); b.uleb(L[`vtmp${bIdx}`]);
          emitSimd(b, OP.i8x16_shuffle);
          for (let k = 0; k < 8; k++) b.u8(off + k);
          for (let k = 0; k < 8; k++) b.u8(16 + off + k);
          b.u8(OP.local_set); b.uleb(L.v[regs[c]]);
        }
      } else if (Q === 1) {
        // Q=1, eb in {1, 2, 4}: 4 loads into vtmp0..vtmp3; each register gets 4 elements from each raw vec
        for (let k = 0; k < 4; k++) {
          b.u8(OP.local_get); b.uleb(L.va32);
          emitSimd(b, OP.v128_load); emitMemArg(b, 0, k * 16, 1);
          b.u8(OP.local_set); b.uleb(L[`vtmp${k}`]);
        }
        const perVec = 4 / eb; // number of 4-element tuples per 16B raw vector (4 for B, 2 for H, 1 for S)
        for (let c = 0; c < 4; c++) {
          // lo8 = elements from (vtmp0, vtmp1)
          b.u8(OP.local_get); b.uleb(L.vtmp0);
          b.u8(OP.local_get); b.uleb(L.vtmp1);
          emitSimd(b, OP.i8x16_shuffle);
          for (let t = 0; t < perVec; t++) for (let k = 0; k < eb; k++) b.u8((4 * t + c) * eb + k);
          for (let t = 0; t < perVec; t++) for (let k = 0; k < eb; k++) b.u8(16 + (4 * t + c) * eb + k);
          for (let k = 0; k < 8; k++) b.u8(0);
          // hi8 = elements from (vtmp2, vtmp3)
          b.u8(OP.local_get); b.uleb(L.vtmp2);
          b.u8(OP.local_get); b.uleb(L.vtmp3);
          emitSimd(b, OP.i8x16_shuffle);
          for (let t = 0; t < perVec; t++) for (let k = 0; k < eb; k++) b.u8((4 * t + c) * eb + k);
          for (let t = 0; t < perVec; t++) for (let k = 0; k < eb; k++) b.u8(16 + (4 * t + c) * eb + k);
          for (let k = 0; k < 8; k++) b.u8(0);
          // combine low 8B of lo8 + low 8B of hi8
          emitSimd(b, OP.i8x16_shuffle);
          for (let k = 0; k < 8; k++) b.u8(k);
          for (let k = 0; k < 8; k++) b.u8(16 + k);
          b.u8(OP.local_set); b.uleb(L.v[regs[c]]);
        }
      } else {
        // Q=0, eb in {1, 2, 4}: 32 bytes total = vtmp0, vtmp1
        b.u8(OP.local_get); b.uleb(L.va32);
        emitSimd(b, OP.v128_load); emitMemArg(b, 0, 0, 1);
        b.u8(OP.local_set); b.uleb(L.vtmp0);
        b.u8(OP.local_get); b.uleb(L.va32);
        emitSimd(b, OP.v128_load); emitMemArg(b, 0, 16, 1);
        b.u8(OP.local_set); b.uleb(L.vtmp1);
        const perVec = 4 / eb;
        for (let c = 0; c < 4; c++) {
          b.u8(OP.local_get); b.uleb(L.vtmp0);
          b.u8(OP.local_get); b.uleb(L.vtmp1);
          emitSimd(b, OP.i8x16_shuffle);
          for (let t = 0; t < perVec; t++) for (let k = 0; k < eb; k++) b.u8((4 * t + c) * eb + k);
          for (let t = 0; t < perVec; t++) for (let k = 0; k < eb; k++) b.u8(16 + (4 * t + c) * eb + k);
          for (let k = 0; k < 8; k++) b.u8(0);
          maskQ0(b, 0);
          b.u8(OP.local_set); b.uleb(L.v[regs[c]]);
        }
      }
    } else {
      // ST4
      if (Q === 1 && eb === 8) {
        const stores = [
          [regs[0], regs[1], 0, 0],
          [regs[2], regs[3], 0, 16],
          [regs[0], regs[1], 8, 32],
          [regs[2], regs[3], 8, 48],
        ];
        for (const [ra, rb, off, memOff] of stores) {
          b.u8(OP.local_get); b.uleb(L.va32);
          b.u8(OP.local_get); b.uleb(L.v[ra]);
          b.u8(OP.local_get); b.uleb(L.v[rb]);
          emitSimd(b, OP.i8x16_shuffle);
          for (let k = 0; k < 8; k++) b.u8(off + k);
          for (let k = 0; k < 8; k++) b.u8(16 + off + k);
          emitSimd(b, OP.v128_store); emitMemArg(b, 0, memOff, 1);
        }
      } else if (Q === 1) {
        // Interleave (r0, r1) -> vtmp0 (lo), vtmp1 (hi); (r2, r3) -> vtmp2 (lo), vtmp3 (hi)
        const halfLanes = 8 / eb;
        const emitZip2 = (ra, rb, dstLo, dstHi) => {
          b.u8(OP.local_get); b.uleb(L.v[ra]);
          b.u8(OP.local_get); b.uleb(L.v[rb]);
          emitSimd(b, OP.i8x16_shuffle);
          for (let i = 0; i < halfLanes; i++) {
            for (let k = 0; k < eb; k++) b.u8(i * eb + k);
            for (let k = 0; k < eb; k++) b.u8(16 + i * eb + k);
          }
          b.u8(OP.local_set); b.uleb(dstLo);
          b.u8(OP.local_get); b.uleb(L.v[ra]);
          b.u8(OP.local_get); b.uleb(L.v[rb]);
          emitSimd(b, OP.i8x16_shuffle);
          for (let i = 0; i < halfLanes; i++) {
            const idx = halfLanes + i;
            for (let k = 0; k < eb; k++) b.u8(idx * eb + k);
            for (let k = 0; k < eb; k++) b.u8(16 + idx * eb + k);
          }
          b.u8(OP.local_set); b.uleb(dstHi);
        };
        emitZip2(regs[0], regs[1], L.vtmp0, L.vtmp1);
        emitZip2(regs[2], regs[3], L.vtmp2, L.vtmp3);
        const eb2 = eb * 2;
        const chunks = 8 / eb2; // chunks of size 2*eb per 16B output half
        const emitStoreZip2 = (srcA, srcB, baseMemOff) => {
          b.u8(OP.local_get); b.uleb(L.va32);
          b.u8(OP.local_get); b.uleb(srcA);
          b.u8(OP.local_get); b.uleb(srcB);
          emitSimd(b, OP.i8x16_shuffle);
          for (let i = 0; i < chunks; i++) {
            for (let k = 0; k < eb2; k++) b.u8(i * eb2 + k);
            for (let k = 0; k < eb2; k++) b.u8(16 + i * eb2 + k);
          }
          emitSimd(b, OP.v128_store); emitMemArg(b, 0, baseMemOff, 1);
          b.u8(OP.local_get); b.uleb(L.va32);
          b.u8(OP.local_get); b.uleb(srcA);
          b.u8(OP.local_get); b.uleb(srcB);
          emitSimd(b, OP.i8x16_shuffle);
          for (let i = 0; i < chunks; i++) {
            const idx = chunks + i;
            for (let k = 0; k < eb2; k++) b.u8(idx * eb2 + k);
            for (let k = 0; k < eb2; k++) b.u8(16 + idx * eb2 + k);
          }
          emitSimd(b, OP.v128_store); emitMemArg(b, 0, baseMemOff + 16, 1);
        };
        emitStoreZip2(L.vtmp0, L.vtmp2, 0);
        emitStoreZip2(L.vtmp1, L.vtmp3, 32);
      } else {
        // Q=0, eb in {1, 2, 4}: 32 bytes total
        const lanes = 8 / eb;
        b.u8(OP.local_get); b.uleb(L.v[regs[0]]);
        b.u8(OP.local_get); b.uleb(L.v[regs[1]]);
        emitSimd(b, OP.i8x16_shuffle);
        for (let i = 0; i < lanes; i++) {
          for (let k = 0; k < eb; k++) b.u8(i * eb + k);
          for (let k = 0; k < eb; k++) b.u8(16 + i * eb + k);
        }
        b.u8(OP.local_set); b.uleb(L.vtmp0);
        b.u8(OP.local_get); b.uleb(L.v[regs[2]]);
        b.u8(OP.local_get); b.uleb(L.v[regs[3]]);
        emitSimd(b, OP.i8x16_shuffle);
        for (let i = 0; i < lanes; i++) {
          for (let k = 0; k < eb; k++) b.u8(i * eb + k);
          for (let k = 0; k < eb; k++) b.u8(16 + i * eb + k);
        }
        b.u8(OP.local_set); b.uleb(L.vtmp1);
        const eb2 = eb * 2;
        const chunks = 8 / eb2;
        b.u8(OP.local_get); b.uleb(L.va32);
        b.u8(OP.local_get); b.uleb(L.vtmp0);
        b.u8(OP.local_get); b.uleb(L.vtmp1);
        emitSimd(b, OP.i8x16_shuffle);
        for (let i = 0; i < chunks; i++) {
          for (let k = 0; k < eb2; k++) b.u8(i * eb2 + k);
          for (let k = 0; k < eb2; k++) b.u8(16 + i * eb2 + k);
        }
        emitSimd(b, OP.v128_store); emitMemArg(b, 0, 0, 1);
        b.u8(OP.local_get); b.uleb(L.va32);
        b.u8(OP.local_get); b.uleb(L.vtmp0);
        b.u8(OP.local_get); b.uleb(L.vtmp1);
        emitSimd(b, OP.i8x16_shuffle);
        for (let i = 0; i < chunks; i++) {
          const idx = chunks + i;
          for (let k = 0; k < eb2; k++) b.u8(idx * eb2 + k);
          for (let k = 0; k < eb2; k++) b.u8(16 + idx * eb2 + k);
        }
        emitSimd(b, OP.v128_store); emitMemArg(b, 0, 16, 1);
      }
    }
    emitMemAddrPost(b, L, insn);
    return;
  }

  // ---- NEON Structure Loads/Stores: LD1/ST1 multi-reg, LD1R, LD1/ST1 single-lane ----
  if (op === "simd_ld1_multi" || op === "simd_st1_multi") {
    const { Q, nregs, regBytes } = insn.vec;
    emitMemAddrPre(b, L, insn, ctx);
    if (ctx.hwMemDirect) emitUncheckedVa32(b, L);
    else emitHwPermCheck(b, L, op === "simd_st1_multi", nregs * regBytes);
    b.u8(OP.local_set); b.uleb(L.va32);
    for (let k = 0; k < nregs; k++) {
      const reg = (insn.rt + k) & 31;
      const off = k * regBytes;
      b.u8(OP.local_get); b.uleb(L.va32);
      if (op === "simd_ld1_multi") {
        if (Q === 1) {
          emitSimd(b, OP.v128_load); emitMemArg(b, 0, off, 1);
        } else {
          emitSimd(b, OP.v128_load64_zero); emitMemArg(b, 0, off, 1);
        }
        b.u8(OP.local_set); b.uleb(L.v[reg]);
      } else {
        b.u8(OP.local_get); b.uleb(L.v[reg]);
        if (Q === 1) {
          emitSimd(b, OP.v128_store); emitMemArg(b, 0, off, 1);
        } else {
          emitSimd(b, OP.v128_store64_lane); emitMemArg(b, 0, off, 1); b.u8(0);
        }
      }
    }
    emitMemAddrPost(b, L, insn);
    return;
  }

  if (op === "simd_ld1r") {
    const { Q, elemBytes: eb } = insn.vec;
    emitMemAddrPre(b, L, insn, ctx);
    if (ctx.hwMemDirect) emitUncheckedVa32(b, L);
    else emitHwPermCheck(b, L, false, eb);
    if (eb === 1) { b.u8(OP.i32_load8_u); emitMemArg(b, 0, 0, 1); emitSimd(b, OP.i8x16_splat); }
    else if (eb === 2) { b.u8(OP.i32_load16_u); emitMemArg(b, 0, 0, 1); emitSimd(b, OP.i16x8_splat); }
    else if (eb === 4) { b.u8(OP.i32_load); emitMemArg(b, 0, 0, 1); emitSimd(b, OP.i32x4_splat); }
    else { b.u8(OP.i64_load); emitMemArg(b, 0, 0, 1); emitSimd(b, OP.i64x2_splat); }
    maskQ0(b, Q);
    b.u8(OP.local_set); b.uleb(L.v[insn.rt]);
    emitMemAddrPost(b, L, insn);
    return;
  }

  if (op === "simd_ld1_lane" || op === "simd_st1_lane") {
    const { elemBytes: eb, lane } = insn.vec;
    emitMemAddrPre(b, L, insn, ctx);
    if (ctx.hwMemDirect) emitUncheckedVa32(b, L);
    else emitHwPermCheck(b, L, op === "simd_st1_lane", eb);
    if (op === "simd_ld1_lane") {
      b.u8(OP.local_set); b.uleb(L.va32);
      b.u8(OP.local_get); b.uleb(L.v[insn.rt]);
      b.u8(OP.local_get); b.uleb(L.va32);
      if (eb === 1) { b.u8(OP.i32_load8_u); emitMemArg(b, 0, 0, 1); emitSimd(b, OP.i8x16_replace_lane); b.u8(lane); }
      else if (eb === 2) { b.u8(OP.i32_load16_u); emitMemArg(b, 0, 0, 1); emitSimd(b, OP.i16x8_replace_lane); b.u8(lane); }
      else if (eb === 4) { b.u8(OP.i32_load); emitMemArg(b, 0, 0, 1); emitSimd(b, OP.i32x4_replace_lane); b.u8(lane); }
      else { b.u8(OP.i64_load); emitMemArg(b, 0, 0, 1); emitSimd(b, OP.i64x2_replace_lane); b.u8(lane); }
      b.u8(OP.local_set); b.uleb(L.v[insn.rt]);
    } else {
      b.u8(OP.local_get); b.uleb(L.v[insn.rt]);
      if (eb === 1) { emitSimd(b, OP.v128_store8_lane); emitMemArg(b, 0, 0, 1); b.u8(lane); }
      else if (eb === 2) { emitSimd(b, OP.v128_store16_lane); emitMemArg(b, 0, 0, 1); b.u8(lane); }
      else if (eb === 4) { emitSimd(b, OP.v128_store32_lane); emitMemArg(b, 0, 0, 1); b.u8(lane); }
      else { emitSimd(b, OP.v128_store64_lane); emitMemArg(b, 0, 0, 1); b.u8(lane); }
    }
    emitMemAddrPost(b, L, insn);
    return;
  }

  // ---- Memory Loads & Stores (SROA + Callee-Save Elision + Zero-hw_perm Direct memory 1!) ----
  if (insn.mem) {
    const m = insn.mem;
    const sroaAct = ctx.enableSroa ? ctx.sroa?.accessActionByInsn.get(insn.idx) : null;
    const isActiveAct = (act) => {
      if (!act) return false;
      if (act.kind === "sroa_local" && (ctx.disableSroaLocals || (act.requiresNoStackArgCallees && !ctx.enableNonLeafSroa))) return false;
      return true;
    };
    const a0 = isActiveAct(sroaAct?.h0) ? sroaAct.h0 : null;
    const a1 = isActiveAct(sroaAct?.h1) ? sroaAct.h1 : null;

    // Fast path: ENTIRE memory op handled by SROA / Callee-Saved Elision (ZERO memory 1 traffic!)
    if (!m.isPair && a0) {
      if (m.mode === "pre" && !ctx.deadSpAdjust) {
        getGpr(b, L, insn.rn, true); b.u8(OP.i64_const); b.sleb64(m.imm); b.u8(OP.i64_add); setGpr(b, L, insn.rn, true);
      }
      if (a0.kind === "sroa_local") {
        if (m.isLoad) emitSroaLoad(b, L, a0, insn.rt, m.isSigned, insn.is64);
        else emitSroaStore(b, L, a0, insn.rt);
      }
      if (m.mode === "post" && !ctx.deadSpAdjust) emitMemAddrPost(b, L, insn);
      return;
    }
    if (m.isPair && a0 && a1) {
      if (m.mode === "pre" && !ctx.deadSpAdjust) {
        getGpr(b, L, insn.rn, true); b.u8(OP.i64_const); b.sleb64(m.imm); b.u8(OP.i64_add); setGpr(b, L, insn.rn, true);
      }
      if (a0.kind === "sroa_local") {
        if (m.isLoad) emitSroaLoad(b, L, a0, insn.rt, m.isSigned, insn.is64);
        else emitSroaStore(b, L, a0, insn.rt);
      }
      if (a1.kind === "sroa_local") {
        if (m.isLoad) emitSroaLoad(b, L, a1, insn.rt2, m.isSigned, insn.is64);
        else emitSroaStore(b, L, a1, insn.rt2);
      }
      if (m.mode === "post" && !ctx.deadSpAdjust) emitMemAddrPost(b, L, insn);
      return;
    }

    const isUnchecked = ctx.hwMemDirect || uncheckedMem || (ctx.spHoisted && insn.spHoisted);
    let memOff = 0;
    const pushVa32 = () => {
      if (ctx.hwMemDirect) {
        memOff = emitDirectMemAddr(b, L, insn, ctx);
      } else {
        emitMemAddrPre(b, L, insn, ctx);
        if (isUnchecked) emitUncheckedVa32(b, L);
        else emitHwPermCheck(b, L, m.isStore, m.totalSize);
      }
    };

    if (m.isPair) {
      if (!m.isLoad && op === "stxp" && ctx.exclSizeGlobalIdx >= 0 && ctx.exclAddrGlobalIdx >= 0) {
        pushVa32();
        b.u8(OP.local_set); b.uleb(L.va32);
        // Check exclusive reservation: (exclSize == totalSize && exclAddr == va), always clear exclSize!
        b.u8(OP.global_get); b.uleb(ctx.exclSizeGlobalIdx);
        b.u8(OP.i32_const); b.sleb32(m.totalSize);
        b.u8(OP.i32_eq);
        b.u8(OP.global_get); b.uleb(ctx.exclAddrGlobalIdx);
        b.u8(OP.local_get); b.uleb(L.va32);
        b.u8(OP.i64_extend_i32_u);
        b.u8(OP.i64_eq);
        b.u8(OP.i32_and);
        b.u8(OP.i32_const); b.sleb32(0);
        b.u8(OP.global_set); b.uleb(ctx.exclSizeGlobalIdx);
        b.u8(OP.if_); b.u8(VOID);
          b.u8(OP.local_get); b.uleb(L.va32);
          if (m.size === 8) { getGpr(b, L, insn.rt); b.u8(OP.i64_store); emitMemArg(b, 0, memOff, 1); }
          else { getGpr32(b, L, insn.rt); b.u8(OP.i32_store); emitMemArg(b, 0, memOff, 1); }
          b.u8(OP.local_get); b.uleb(L.va32);
          if (m.size === 8) { getGpr(b, L, insn.rt2); b.u8(OP.i64_store); emitMemArg(b, 0, memOff + m.size, 1); }
          else { getGpr32(b, L, insn.rt2); b.u8(OP.i32_store); emitMemArg(b, 0, memOff + m.size, 1); }
          if (insn.rm >= 0) { b.u8(OP.i64_const); b.sleb64(0); setGpr(b, L, insn.rm); }
        b.u8(OP.else_);
          if (insn.rm >= 0) { b.u8(OP.i64_const); b.sleb64(1); setGpr(b, L, insn.rm); }
        b.u8(OP.end);
        emitMemAddrPost(b, L, insn);
        return;
      }
      pushVa32();
      b.u8(OP.local_tee); b.uleb(L.va32);
      if (m.isLoad && op === "ldxp" && ctx.exclSizeGlobalIdx >= 0 && ctx.exclAddrGlobalIdx >= 0) {
        b.u8(OP.local_get); b.uleb(L.va32);
        b.u8(OP.i64_extend_i32_u);
        b.u8(OP.global_set); b.uleb(ctx.exclAddrGlobalIdx);
        b.u8(OP.i32_const); b.sleb32(m.totalSize);
        b.u8(OP.global_set); b.uleb(ctx.exclSizeGlobalIdx);
      }
      const emitHalf = (half, reg, act, offDelta) => {
        if (act) {
          if (half === 0) b.u8(OP.drop);
          if (act.kind === "sroa_local") {
            if (m.isLoad) emitSroaLoad(b, L, act, reg, m.isSigned, insn.is64);
            else emitSroaStore(b, L, act, reg);
          }
          return;
        }
        if (half === 1) { b.u8(OP.local_get); b.uleb(L.va32); }
        const off = memOff + offDelta;
        if (m.isLoad) {
          if (m.isVec && m.size === 16) { emitSimd(b, OP.v128_load); emitMemArg(b, 0, off, 1); b.u8(OP.local_set); b.uleb(L.v[reg]); }
          else if (m.isVec && m.size === 8) { b.u8(OP.f64_load); emitMemArg(b, 0, off, 1); setF64(b, L, reg); }
          else if (m.isVec && m.size === 4) { b.u8(OP.f32_load); emitMemArg(b, 0, off, 1); setF32(b, L, reg); }
          else if (m.size === 8) { b.u8(OP.i64_load); emitMemArg(b, 0, off, 1); setGpr(b, L, reg); }
          else { b.u8(m.isSigned ? OP.i64_load32_s : OP.i64_load32_u); emitMemArg(b, 0, off, 1); setGpr(b, L, reg); }
        } else {
          if (m.isVec && m.size === 16) { b.u8(OP.local_get); b.uleb(L.v[reg]); emitSimd(b, OP.v128_store); emitMemArg(b, 0, off, 1); }
          else if (m.isVec && m.size === 8) { getF64(b, L, reg); b.u8(OP.f64_store); emitMemArg(b, 0, off, 1); }
          else if (m.isVec && m.size === 4) { getF32(b, L, reg); b.u8(OP.f32_store); emitMemArg(b, 0, off, 1); }
          else if (m.size === 8) { getGpr(b, L, reg); b.u8(OP.i64_store); emitMemArg(b, 0, off, 1); }
          else { getGpr32(b, L, reg); b.u8(OP.i32_store); emitMemArg(b, 0, off, 1); }
        }
      };
      emitHalf(0, insn.rt, a0, 0);
      emitHalf(1, insn.rt2, a1, m.size);
      if (!m.isLoad && op === "stxp" && insn.rm >= 0) {
        b.u8(OP.i64_const); b.sleb64(0);
        setGpr(b, L, insn.rm);
      }
      emitMemAddrPost(b, L, insn);
      return;
    }

    // Wave 17: Compile-time .rodata Constant Folding (0 memory ops!)
    if (!m.isPair && m.isLoad && insn.roConstFold && (ctx.hwMemDirect || uncheckedMem)) {
      const cf = insn.roConstFold;
      const dv = new DataView(cf.bytes.buffer, cf.bytes.byteOffset, cf.bytes.byteLength);
      if (m.isVec) {
        if (cf.size === 16) {
          emitSimd(b, OP.v128_const);
          b.raw(cf.bytes);
          b.u8(OP.local_set); b.uleb(L.v[insn.rt]);
        } else if (cf.size === 8) {
          b.u8(OP.f64_const); b.f64(dv.getFloat64(0, true));
          setF64(b, L, insn.rt);
        } else if (cf.size === 4) {
          b.u8(OP.f32_const); b.f32(dv.getFloat32(0, true));
          setF32(b, L, insn.rt);
        } else if (cf.size === 2) {
          emitZeroV128(b);
          b.u8(OP.i32_const); b.sleb32(dv.getUint16(0, true));
          emitSimd(b, OP.i16x8_replace_lane); b.u8(0);
          b.u8(OP.local_set); b.uleb(L.v[insn.rt]);
        } else {
          emitZeroV128(b);
          b.u8(OP.i32_const); b.sleb32(dv.getUint8(0));
          emitSimd(b, OP.i8x16_replace_lane); b.u8(0);
          b.u8(OP.local_set); b.uleb(L.v[insn.rt]);
        }
      } else {
        let val64;
        if (cf.size === 1) val64 = BigInt(cf.isSigned ? dv.getInt8(0) : dv.getUint8(0));
        else if (cf.size === 2) val64 = BigInt(cf.isSigned ? dv.getInt16(0, true) : dv.getUint16(0, true));
        else if (cf.size === 4) val64 = BigInt(cf.isSigned ? dv.getInt32(0, true) : dv.getUint32(0, true));
        else val64 = dv.getBigInt64(0, true);
        if (!insn.is64 && cf.isSigned) val64 = val64 & 0xffffffffn;
        b.u8(OP.i64_const); b.sleb64(val64);
        setGpr(b, L, insn.rt);
      }
      return;
    }

    // Single register load/store (with constant positive offset folded straight into memarg.offset
    // AND immutable `.rodata` indexed/table loads routed to 0-store `memory 2`!)
    if (!m.isLoad && op === "stxr" && ctx.exclSizeGlobalIdx >= 0 && ctx.exclAddrGlobalIdx >= 0) {
      pushVa32();
      b.u8(OP.local_set); b.uleb(L.va32);
      b.u8(OP.global_get); b.uleb(ctx.exclSizeGlobalIdx);
      b.u8(OP.i32_const); b.sleb32(m.size);
      b.u8(OP.i32_eq);
      b.u8(OP.global_get); b.uleb(ctx.exclAddrGlobalIdx);
      b.u8(OP.local_get); b.uleb(L.va32);
      b.u8(OP.i64_extend_i32_u);
      b.u8(OP.i64_eq);
      b.u8(OP.i32_and);
      b.u8(OP.i32_const); b.sleb32(0);
      b.u8(OP.global_set); b.uleb(ctx.exclSizeGlobalIdx);
      b.u8(OP.if_); b.u8(VOID);
        b.u8(OP.local_get); b.uleb(L.va32);
        getGpr(b, L, insn.rt);
        if (m.size === 1) b.u8(OP.i64_store8);
        else if (m.size === 2) b.u8(OP.i64_store16);
        else if (m.size === 4) b.u8(OP.i64_store32);
        else b.u8(OP.i64_store);
        emitMemArg(b, 0, memOff, 1);
        if (insn.rm >= 0) { b.u8(OP.i64_const); b.sleb64(0); setGpr(b, L, insn.rm); }
      b.u8(OP.else_);
        if (insn.rm >= 0) { b.u8(OP.i64_const); b.sleb64(1); setGpr(b, L, insn.rm); }
      b.u8(OP.end);
      emitMemAddrPost(b, L, insn);
      return;
    }
    const loadMemIdx = (m.isLoad && ctx.hwMemDirect && ctx.hasRoMem2 && insn.useRoMem2) ? 2 : 1;
    pushVa32();
    if (m.isLoad && op === "ldxr" && ctx.exclSizeGlobalIdx >= 0 && ctx.exclAddrGlobalIdx >= 0) {
      b.u8(OP.local_tee); b.uleb(L.va32);
      b.u8(OP.local_get); b.uleb(L.va32);
      b.u8(OP.i64_extend_i32_u);
      b.u8(OP.global_set); b.uleb(ctx.exclAddrGlobalIdx);
      b.u8(OP.i32_const); b.sleb32(m.size);
      b.u8(OP.global_set); b.uleb(ctx.exclSizeGlobalIdx);
    }
    if (m.isLoad) {
      if (m.isVec) {
        if (m.size === 16) {
          emitSimd(b, OP.v128_load); emitMemArg(b, 0, memOff, loadMemIdx);
          b.u8(OP.local_set); b.uleb(L.v[insn.rt]);
        } else if (m.size === 8) {
          b.u8(OP.f64_load); emitMemArg(b, 0, memOff, loadMemIdx);
          setF64(b, L, insn.rt);
        } else if (m.size === 4) {
          b.u8(OP.f32_load); emitMemArg(b, 0, memOff, loadMemIdx);
          setF32(b, L, insn.rt);
        } else if (m.size === 2) {
          b.u8(OP.i32_load16_u); emitMemArg(b, 0, memOff, loadMemIdx);
          b.u8(OP.local_set); b.uleb(L.itmp0);
          emitZeroV128(b);
          b.u8(OP.local_get); b.uleb(L.itmp0);
          emitSimd(b, OP.i16x8_replace_lane); b.u8(0);
          b.u8(OP.local_set); b.uleb(L.v[insn.rt]);
        } else {
          b.u8(OP.i32_load8_u); emitMemArg(b, 0, memOff, loadMemIdx);
          b.u8(OP.local_set); b.uleb(L.itmp0);
          emitZeroV128(b);
          b.u8(OP.local_get); b.uleb(L.itmp0);
          emitSimd(b, OP.i8x16_replace_lane); b.u8(0);
          b.u8(OP.local_set); b.uleb(L.v[insn.rt]);
        }
      } else {
        if (m.size === 1) b.u8(m.isSigned ? OP.i64_load8_s : OP.i64_load8_u);
        else if (m.size === 2) b.u8(m.isSigned ? OP.i64_load16_s : OP.i64_load16_u);
        else if (m.size === 4) b.u8(m.isSigned ? OP.i64_load32_s : OP.i64_load32_u);
        else b.u8(OP.i64_load);
        emitMemArg(b, 0, memOff, loadMemIdx);
        if (!insn.is64 && m.isSigned) {
          b.u8(OP.i32_wrap_i64);
          b.u8(OP.i64_extend_i32_u);
        }
        setGpr(b, L, insn.rt);
      }
    } else {
      if (m.isVec) {
        if (m.size === 16) {
          b.u8(OP.local_get); b.uleb(L.v[insn.rt]);
          emitSimd(b, OP.v128_store); emitMemArg(b, 0, memOff, 1);
        } else if (m.size === 8) {
          getF64(b, L, insn.rt);
          b.u8(OP.f64_store); emitMemArg(b, 0, memOff, 1);
        } else if (m.size === 4) {
          getF32(b, L, insn.rt);
          b.u8(OP.f32_store); emitMemArg(b, 0, memOff, 1);
        } else if (m.size === 2) {
          b.u8(OP.local_get); b.uleb(L.v[insn.rt]);
          emitSimd(b, OP.v128_store16_lane); emitMemArg(b, 0, memOff, 1); b.u8(0);
        } else {
          b.u8(OP.local_get); b.uleb(L.v[insn.rt]);
          emitSimd(b, OP.v128_store8_lane); emitMemArg(b, 0, memOff, 1); b.u8(0);
        }
      } else {
        getGpr(b, L, insn.rt);
        if (m.size === 1) b.u8(OP.i64_store8);
        else if (m.size === 2) b.u8(OP.i64_store16);
        else if (m.size === 4) b.u8(OP.i64_store32);
        else b.u8(OP.i64_store);
        emitMemArg(b, 0, memOff, 1);
        if (op === "stxr" && insn.rm >= 0) {
          b.u8(OP.i64_const); b.sleb64(0);
          setGpr(b, L, insn.rm);
        }
      }
    }
    emitMemAddrPost(b, L, insn);
    return;
  }

  // ---- Scalar FP Operations (f32 AND f64!) ----
  if (op === "fmov_reg") {
    if (is64) { getF64(b, L, insn.rn); setF64(b, L, insn.rd); }
    else { getF32(b, L, insn.rn); setF32(b, L, insn.rd); }
    return;
  }
  if (op === "fmov_imm") {
    if (is64) { b.u8(OP.f64_const); b.f64(insn.imm); setF64(b, L, insn.rd); }
    else { b.u8(OP.f32_const); b.f32(insn.imm); setF32(b, L, insn.rd); }
    return;
  }
  if (op === "fmov_from_gpr") {
    if (is64) {
      getGpr(b, L, insn.rn);
      b.u8(OP.f64_reinterpret_i64);
      setF64(b, L, insn.rd);
    } else {
      getGpr32(b, L, insn.rn);
      b.u8(OP.f32_reinterpret_i32);
      setF32(b, L, insn.rd);
    }
    return;
  }
  if (op === "fmov_to_gpr") {
    if (is64) {
      getF64(b, L, insn.rn);
      b.u8(OP.i64_reinterpret_f64);
      setGpr(b, L, insn.rd);
    } else {
      b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
      emitSimd(b, OP.i32x4_extract_lane); b.u8(0);
      setGpr32(b, L, insn.rd);
    }
    return;
  }
  if (op === "fmov_top_to_gpr") {
    b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
    emitSimd(b, OP.i64x2_extract_lane); b.u8(1);
    setGpr(b, L, insn.rd);
    return;
  }
  if (op === "fmov_top_from_gpr") {
    b.u8(OP.local_get); b.uleb(L.v[insn.rd]);
    getGpr(b, L, insn.rn);
    emitSimd(b, OP.i64x2_replace_lane); b.u8(1);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (op === "fcvt_to_s") {
    getF64(b, L, insn.rn);
    b.u8(OP.f32_demote_f64);
    setF32(b, L, insn.rd);
    return;
  }
  if (op === "fcvt_to_d") {
    getF32(b, L, insn.rn);
    b.u8(OP.f64_promote_f32);
    setF64(b, L, insn.rd);
    return;
  }
  if (op === "scvtf_fix" || op === "ucvtf_fix") {
    const src64 = insn.imm === 1;
    const isU = op === "ucvtf_fix";
    const scale = Math.pow(2, -insn.shift);
    if (src64) {
      getGpr(b, L, insn.rn);
      if (is64) b.u8(isU ? OP.f64_convert_i64_u : OP.f64_convert_i64_s);
      else b.u8(isU ? OP.f32_convert_i64_u : OP.f32_convert_i64_s);
    } else {
      getGpr32(b, L, insn.rn);
      if (is64) b.u8(isU ? OP.f64_convert_i32_u : OP.f64_convert_i32_s);
      else b.u8(isU ? OP.f32_convert_i32_u : OP.f32_convert_i32_s);
    }
    if (is64) {
      b.u8(OP.f64_const); b.f64(scale); b.u8(OP.f64_mul);
      setF64(b, L, insn.rd);
    } else {
      b.u8(OP.f32_const); b.f32(scale); b.u8(OP.f32_mul);
      setF32(b, L, insn.rd);
    }
    return;
  }
  if (op === "fcvtzs_fix" || op === "fcvtzu_fix") {
    const dst64 = insn.imm === 1;
    const isU = op === "fcvtzu_fix";
    const scale = Math.pow(2, insn.shift);
    if (is64) {
      getF64(b, L, insn.rn);
      b.u8(OP.f64_const); b.f64(scale); b.u8(OP.f64_mul);
    } else {
      getF32(b, L, insn.rn);
      b.u8(OP.f32_const); b.f32(scale); b.u8(OP.f32_mul);
    }
    if (dst64) {
      emitMisc(b, is64 ? (isU ? OP.i64_trunc_sat_f64_u : OP.i64_trunc_sat_f64_s)
                       : (isU ? OP.i64_trunc_sat_f32_u : OP.i64_trunc_sat_f32_s));
      setGpr(b, L, insn.rd);
    } else {
      emitMisc(b, is64 ? (isU ? OP.i32_trunc_sat_f64_u : OP.i32_trunc_sat_f64_s)
                       : (isU ? OP.i32_trunc_sat_f32_u : OP.i32_trunc_sat_f32_s));
      setGpr32(b, L, insn.rd);
    }
    return;
  }
  if (op === "ucvtf" || op === "scvtf") {
    const src64 = insn.imm === 1;
    if (src64) {
      getGpr(b, L, insn.rn);
      if (is64) b.u8(op === "ucvtf" ? OP.f64_convert_i64_u : OP.f64_convert_i64_s);
      else b.u8(op === "ucvtf" ? OP.f32_convert_i64_u : OP.f32_convert_i64_s);
    } else {
      getGpr32(b, L, insn.rn);
      if (is64) b.u8(op === "ucvtf" ? OP.f64_convert_i32_u : OP.f64_convert_i32_s);
      else b.u8(op === "ucvtf" ? OP.f32_convert_i32_u : OP.f32_convert_i32_s);
    }
    if (is64) setF64(b, L, insn.rd); else setF32(b, L, insn.rd);
    return;
  }
  if (
    op === "fcvtzs" || op === "fcvtzu" || op === "fcvtas" || op === "fcvtau" ||
    op === "fcvtns" || op === "fcvtnu" || op === "fcvtps" || op === "fcvtpu" ||
    op === "fcvtms" || op === "fcvtmu"
  ) {
    const dst64 = insn.imm === 1;
    const isUnsigned = op.endsWith("u");
    if (is64) getF64(b, L, insn.rn); else getF32(b, L, insn.rn);
    // Apply rounding before saturating truncation
    if (op === "fcvtns" || op === "fcvtnu") {
      b.u8(is64 ? OP.f64_nearest : OP.f32_nearest);
    } else if (op === "fcvtps" || op === "fcvtpu") {
      b.u8(is64 ? OP.f64_ceil : OP.f32_ceil);
    } else if (op === "fcvtms" || op === "fcvtmu") {
      b.u8(is64 ? OP.f64_floor : OP.f32_floor);
    } else if (op === "fcvtas" || op === "fcvtau") {
      // Round ties away from zero: trunc(x + copysign(0.5, x))
      if (is64) {
        b.u8(OP.local_tee); b.uleb(L.ftmp0);
        b.u8(OP.f64_const); b.f64(0.5);
        b.u8(OP.f64_const); b.f64(-0.5);
        b.u8(OP.local_get); b.uleb(L.ftmp0);
        b.u8(OP.f64_const); b.f64(0.0);
        b.u8(OP.f64_ge);
        b.u8(OP.select);
        b.u8(OP.f64_add);
      } else {
        b.u8(OP.local_tee); b.uleb(L.stmp0);
        b.u8(OP.f32_const); b.f32(0.5);
        b.u8(OP.f32_const); b.f32(-0.5);
        b.u8(OP.local_get); b.uleb(L.stmp0);
        b.u8(OP.f32_const); b.f32(0.0);
        b.u8(OP.f32_ge);
        b.u8(OP.select);
        b.u8(OP.f32_add);
      }
    }
    // Use saturating truncation (exact ARM64 NaN->0 / overflow->MIN/MAX semantics, never traps!)
    if (dst64) {
      emitMisc(b, is64 ? (isUnsigned ? OP.i64_trunc_sat_f64_u : OP.i64_trunc_sat_f64_s)
                       : (isUnsigned ? OP.i64_trunc_sat_f32_u : OP.i64_trunc_sat_f32_s));
      setGpr(b, L, insn.rd);
    } else {
      emitMisc(b, is64 ? (isUnsigned ? OP.i32_trunc_sat_f64_u : OP.i32_trunc_sat_f64_s)
                       : (isUnsigned ? OP.i32_trunc_sat_f32_u : OP.i32_trunc_sat_f32_s));
      setGpr32(b, L, insn.rd);
    }
    return;
  }
  if (
    op === "fneg" || op === "fabs" || op === "fsqrt" ||
    op === "frintn" || op === "frintp" || op === "frintm" || op === "frintz" ||
    op === "frinta" || op === "frintx" || op === "frinti"
  ) {
    if (is64) getF64(b, L, insn.rn); else getF32(b, L, insn.rn);
    if (op === "frinta") {
      if (is64) {
        b.u8(OP.local_tee); b.uleb(L.ftmp0);
        b.u8(OP.f64_const); b.f64(0.5);
        b.u8(OP.f64_const); b.f64(-0.5);
        b.u8(OP.local_get); b.uleb(L.ftmp0);
        b.u8(OP.f64_const); b.f64(0.0);
        b.u8(OP.f64_ge);
        b.u8(OP.select);
        b.u8(OP.f64_add);
        b.u8(OP.f64_trunc);
      } else {
        b.u8(OP.local_tee); b.uleb(L.stmp0);
        b.u8(OP.f32_const); b.f32(0.5);
        b.u8(OP.f32_const); b.f32(-0.5);
        b.u8(OP.local_get); b.uleb(L.stmp0);
        b.u8(OP.f32_const); b.f32(0.0);
        b.u8(OP.f32_ge);
        b.u8(OP.select);
        b.u8(OP.f32_add);
        b.u8(OP.f32_trunc);
      }
    } else {
      const m64 = {
        fneg: OP.f64_neg, fabs: OP.f64_abs, fsqrt: OP.f64_sqrt,
        frintn: OP.f64_nearest, frintx: OP.f64_nearest, frinti: OP.f64_nearest,
        frintp: OP.f64_ceil, frintm: OP.f64_floor, frintz: OP.f64_trunc,
      };
      const m32 = {
        fneg: OP.f32_neg, fabs: OP.f32_abs, fsqrt: OP.f32_sqrt,
        frintn: OP.f32_nearest, frintx: OP.f32_nearest, frinti: OP.f32_nearest,
        frintp: OP.f32_ceil, frintm: OP.f32_floor, frintz: OP.f32_trunc,
      };
      b.u8(is64 ? m64[op] : m32[op]);
    }
    if (is64) setF64(b, L, insn.rd); else setF32(b, L, insn.rd);
    return;
  }
  if (
    op === "fadd" || op === "fsub" || op === "fmul" || op === "fdiv" || op === "fnmul" ||
    op === "fmax" || op === "fmin" || op === "fmaxnm" || op === "fminnm"
  ) {
    if (is64) { getF64(b, L, insn.rn); getF64(b, L, insn.rm); }
    else { getF32(b, L, insn.rn); getF32(b, L, insn.rm); }
    if (op === "fmaxnm" || op === "fminnm") {
      // ARMv8 FMAXNM/FMINNM (IEEE-754-2008): if one operand is qNaN and the other is NOT sNaN,
      // return the other; if either is sNaN, propagate quiet NaN (via f64.min/max)!
      const isMax = op === "fmaxnm";
      const la = is64 ? L.ftmp0 : L.stmp0;
      const lb = is64 ? L.ftmp1 : L.stmp1;
      b.u8(OP.local_set); b.uleb(lb);
      b.u8(OP.local_set); b.uleb(la);
      const emitIsQNaN = (loc) => {
        b.u8(OP.local_get); b.uleb(loc);
        if (is64) {
          b.u8(OP.i64_reinterpret_f64);
          b.u8(OP.i64_const); b.sleb64(0x7ff8000000000000n);
          b.u8(OP.i64_and);
          b.u8(OP.i64_const); b.sleb64(0x7ff8000000000000n);
          b.u8(OP.i64_eq);
        } else {
          b.u8(OP.i32_reinterpret_f32);
          b.u8(OP.i32_const); b.sleb32(0x7fc00000);
          b.u8(OP.i32_and);
          b.u8(OP.i32_const); b.sleb32(0x7fc00000);
          b.u8(OP.i32_eq);
        }
      };
      const emitIsNotSNaN = (loc) => {
        // !sNaN == (loc == loc) || isQNaN(loc)
        b.u8(OP.local_get); b.uleb(loc); b.u8(OP.local_get); b.uleb(loc); b.u8(is64 ? OP.f64_eq : OP.f32_eq);
        emitIsQNaN(loc);
        b.u8(OP.i32_or);
      };
      emitIsQNaN(la); emitIsNotSNaN(lb); b.u8(OP.i32_and);
      b.u8(OP.if_); b.u8(is64 ? F64 : F32);
      b.u8(OP.local_get); b.uleb(lb);
      b.u8(OP.else_);
      emitIsQNaN(lb); emitIsNotSNaN(la); b.u8(OP.i32_and);
      b.u8(OP.if_); b.u8(is64 ? F64 : F32);
      b.u8(OP.local_get); b.uleb(la);
      b.u8(OP.else_);
      b.u8(OP.local_get); b.uleb(la); b.u8(OP.local_get); b.uleb(lb);
      b.u8(is64 ? (isMax ? OP.f64_max : OP.f64_min) : (isMax ? OP.f32_max : OP.f32_min));
      b.u8(OP.end);
      b.u8(OP.end);
    } else {
      const m64 = { fadd: OP.f64_add, fsub: OP.f64_sub, fmul: OP.f64_mul, fnmul: OP.f64_mul, fdiv: OP.f64_div, fmax: OP.f64_max, fmin: OP.f64_min };
      const m32 = { fadd: OP.f32_add, fsub: OP.f32_sub, fmul: OP.f32_mul, fnmul: OP.f32_mul, fdiv: OP.f32_div, fmax: OP.f32_max, fmin: OP.f32_min };
      b.u8(is64 ? m64[op] : m32[op]);
      if (op === "fnmul") b.u8(is64 ? OP.f64_neg : OP.f32_neg);
    }
    if (is64) setF64(b, L, insn.rd); else setF32(b, L, insn.rd);
    return;
  }
  if (op === "fmadd" || op === "fmsub" || op === "fnmadd" || op === "fnmsub") {
    if (is64) {
      getF64(b, L, insn.ra);
      if (op === "fnmadd" || op === "fnmsub") b.u8(OP.f64_neg);
      getF64(b, L, insn.rn);
      getF64(b, L, insn.rm);
      b.u8(OP.f64_mul);
      b.u8(op === "fmadd" || op === "fnmsub" ? OP.f64_add : OP.f64_sub);
      setF64(b, L, insn.rd);
    } else {
      getF32(b, L, insn.ra);
      if (op === "fnmadd" || op === "fnmsub") b.u8(OP.f32_neg);
      getF32(b, L, insn.rn);
      getF32(b, L, insn.rm);
      b.u8(OP.f32_mul);
      b.u8(op === "fmadd" || op === "fnmsub" ? OP.f32_add : OP.f32_sub);
      setF32(b, L, insn.rd);
    }
    return;
  }
  if (op === "fcmp" || op === "fcmp_zero") {
    if (is64) {
      getF64(b, L, insn.rn);
      b.u8(OP.local_set); b.uleb(L.ftmp0);
      if (op === "fcmp_zero") { b.u8(OP.f64_const); b.f64(0.0); }
      else getF64(b, L, insn.rm);
      b.u8(OP.local_set); b.uleb(L.ftmp1);
    } else {
      getF32(b, L, insn.rn);
      b.u8(OP.local_set); b.uleb(L.stmp0);
      if (op === "fcmp_zero") { b.u8(OP.f32_const); b.f32(0.0); }
      else getF32(b, L, insn.rm);
      b.u8(OP.local_set); b.uleb(L.stmp1);
    }
    if (fuseNzcv && insn.liveFlagsAfter === 0) return;
    if (consumer && emitFusedCompare(b, L, insn, consumer.cond)) return;
    emitSetFpFlags(b, L, is64, spillNzcv);
    return;
  }
  if (op === "fccmp") {
    emitEvalCondFromNzcv(b, L, insn.cond, spillNzcv);
    b.u8(OP.if_); b.u8(VOID);
    if (is64) {
      getF64(b, L, insn.rn); b.u8(OP.local_set); b.uleb(L.ftmp0);
      getF64(b, L, insn.rm); b.u8(OP.local_set); b.uleb(L.ftmp1);
    } else {
      getF32(b, L, insn.rn); b.u8(OP.local_set); b.uleb(L.stmp0);
      getF32(b, L, insn.rm); b.u8(OP.local_set); b.uleb(L.stmp1);
    }
    emitSetFpFlags(b, L, is64, spillNzcv);
    b.u8(OP.else_);
    b.u8(OP.i32_const); b.sleb32((insn.shift & 0xf) << 28);
    b.u8(OP.local_set); b.uleb(L.nzcv);
    emitSpillNzcvIfNeeded(b, L, spillNzcv);
    b.u8(OP.end);
    return;
  }
  if (op === "fcsel") {
    if (is64) { getF64(b, L, insn.rn); getF64(b, L, insn.rm); }
    else { getF32(b, L, insn.rn); getF32(b, L, insn.rm); }
    if (fuseNzcv && insn.fusedFrom != null) { b.u8(OP.local_get); b.uleb(L.cmp); }
    else emitEvalCondFromNzcv(b, L, insn.cond, spillNzcv);
    b.u8(OP.select);
    if (is64) setF64(b, L, insn.rd); else setF32(b, L, insn.rd);
    return;
  }

  // ---- AdvSIMD (NEON) Native Operations ----
  if (op === "simd_movi") {
    const { Q, op_m, cmode } = insn.vec;
    const imm8 = insn.imm & 0xff;
    const bytes16 = new Uint8Array(16);
    const dv = new DataView(bytes16.buffer);
    let supported = true;
    if (op_m === 1 && cmode === 0xe) {
      // MOVI d, #imm8 (or 2d): each bit of imm8 expands to 0x00 or 0xff byte!
      const fill = (off) => {
        for (let bit = 0; bit < 8; bit++) bytes16[off + bit] = ((imm8 >> bit) & 1) ? 0xff : 0x00;
      };
      fill(0);
      if (Q === 1) fill(8);
    } else if (op_m === 0 && cmode === 0xe) {
      // MOVI vD.8b / 16b, #imm8
      const len = Q === 1 ? 16 : 8;
      for (let i = 0; i < len; i++) bytes16[i] = imm8;
    } else if ((cmode & 1) === 0 && cmode <= 6) {
      // 32-bit shifted imm8 << (cmode * 4): op_m=0 MOVI, op_m=1 MVNI
      let val = (imm8 << (cmode * 4)) >>> 0;
      if (op_m === 1) val = (~val) >>> 0;
      const count = Q === 1 ? 4 : 2;
      for (let i = 0; i < count; i++) dv.setUint32(i * 4, val, true);
    } else if (cmode === 8 || cmode === 10) {
      // 16-bit shifted imm8 << ((cmode-8)*4): op_m=0 MOVI, op_m=1 MVNI
      let val = (imm8 << ((cmode - 8) * 4)) & 0xffff;
      if (op_m === 1) val = (~val) & 0xffff;
      const count = Q === 1 ? 8 : 4;
      for (let i = 0; i < count; i++) dv.setUint16(i * 2, val, true);
    } else if (cmode === 12 || cmode === 13) {
      // MSL (ones shifted in): op_m=0 MOVI, op_m=1 MVNI
      const sh = cmode === 12 ? 8 : 16;
      let val = ((imm8 << sh) | ((1 << sh) - 1)) >>> 0;
      if (op_m === 1) val = (~val) >>> 0;
      const count = Q === 1 ? 4 : 2;
      for (let i = 0; i < count; i++) dv.setUint32(i * 4, val, true);
    } else if (cmode === 0xf) {
      // FMOV vector immediate (op_m=0: f32x2/4, op_m=1 && Q=1: f64x2)
      const sign = (imm8 >> 7) & 1;
      const exp3 = (imm8 >> 4) & 7;
      const frac = imm8 & 0xf;
      const e = ((exp3 & 4) ? 0x3fc : 0x400) | (exp3 & 3);
      const bits = (BigInt(sign) << 63n) | (BigInt(e) << 52n) | (BigInt(frac) << 48n);
      const tmpDv = new DataView(new ArrayBuffer(8));
      tmpDv.setBigUint64(0, bits, true);
      const fval = tmpDv.getFloat64(0, true);
      if (op_m === 1 && Q === 1) {
        dv.setFloat64(0, fval, true);
        dv.setFloat64(8, fval, true);
      } else if (op_m === 0) {
        const count = Q === 1 ? 4 : 2;
        for (let i = 0; i < count; i++) dv.setFloat32(i * 4, fval, true);
      } else {
        supported = false;
      }
    } else {
      supported = false;
    }
    if (supported) {
      emitSimd(b, OP.v128_const);
      b.raw(bytes16);
      b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
      return;
    }
  }
  if (op === "simd_dup_gpr") {
    const eb = insn.vec.elemBytes || 8;
    if (eb === 1) { getGpr32(b, L, insn.rn); emitSimd(b, OP.i8x16_splat); }
    else if (eb === 2) { getGpr32(b, L, insn.rn); emitSimd(b, OP.i16x8_splat); }
    else if (eb === 4) { getGpr32(b, L, insn.rn); emitSimd(b, OP.i32x4_splat); }
    else { getGpr(b, L, insn.rn); emitSimd(b, OP.i64x2_splat); }
    maskQ0(b, insn.vec.Q);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (op === "simd_dup_elem") {
    const { Q, elemBytes: eb, lane } = insn.vec;
    b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
    if (eb === 1) { emitSimd(b, OP.i8x16_extract_lane_u); b.u8(lane); emitSimd(b, OP.i8x16_splat); }
    else if (eb === 2) { emitSimd(b, OP.i16x8_extract_lane_u); b.u8(lane); emitSimd(b, OP.i16x8_splat); }
    else if (eb === 4) { emitSimd(b, OP.i32x4_extract_lane); b.u8(lane); emitSimd(b, OP.i32x4_splat); }
    else { emitSimd(b, OP.i64x2_extract_lane); b.u8(lane); emitSimd(b, OP.i64x2_splat); }
    maskQ0(b, Q);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (op === "simd_ins_gpr") {
    const { elemBytes: eb, lane } = insn.vec;
    b.u8(OP.local_get); b.uleb(L.v[insn.rd]);
    if (eb === 8) { getGpr(b, L, insn.rn); emitSimd(b, OP.i64x2_replace_lane); b.u8(lane); }
    else if (eb === 4) { getGpr32(b, L, insn.rn); emitSimd(b, OP.i32x4_replace_lane); b.u8(lane); }
    else if (eb === 2) { getGpr32(b, L, insn.rn); emitSimd(b, OP.i16x8_replace_lane); b.u8(lane); }
    else { getGpr32(b, L, insn.rn); emitSimd(b, OP.i8x16_replace_lane); b.u8(lane); }
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (op === "simd_umov" || op === "simd_smov") {
    const isSigned = op === "simd_smov";
    const { elemBytes: eb, lane } = insn.vec;
    b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
    if (eb === 1) {
      emitSimd(b, isSigned ? OP.i8x16_extract_lane_s : OP.i8x16_extract_lane_u); b.u8(lane);
      if (isSigned && insn.is64) { b.u8(OP.i64_extend_i32_s); setGpr(b, L, insn.rd); }
      else setGpr32(b, L, insn.rd);
    } else if (eb === 2) {
      emitSimd(b, isSigned ? OP.i16x8_extract_lane_s : OP.i16x8_extract_lane_u); b.u8(lane);
      if (isSigned && insn.is64) { b.u8(OP.i64_extend_i32_s); setGpr(b, L, insn.rd); }
      else setGpr32(b, L, insn.rd);
    } else if (eb === 4) {
      emitSimd(b, OP.i32x4_extract_lane); b.u8(lane);
      if (isSigned && insn.is64) { b.u8(OP.i64_extend_i32_s); setGpr(b, L, insn.rd); }
      else setGpr32(b, L, insn.rd);
    } else {
      emitSimd(b, OP.i64x2_extract_lane); b.u8(lane);
      setGpr(b, L, insn.rd);
    }
    return;
  }
  if (op === "simd_ext") {
    const { Q } = insn.vec;
    const imm4 = insn.imm & 0xf;
    b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
    b.u8(OP.local_get); b.uleb(L.v[insn.rm]);
    emitSimd(b, OP.i8x16_shuffle);
    if (Q === 1) {
      for (let i = 0; i < 16; i++) b.u8(imm4 + i);
    } else {
      const idx = imm4 & 7;
      for (let i = 0; i < 8; i++) b.u8(idx + i < 8 ? idx + i : 16 + (idx + i - 8));
      for (let i = 8; i < 16; i++) b.u8(0);
    }
    maskQ0(b, Q);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (
    op === "simd_eor" || op === "simd_and" || op === "simd_orr" ||
    op === "simd_bic" || op === "simd_orn" || op === "simd_bsl" || op === "simd_bit" || op === "simd_bif"
  ) {
    if (op === "simd_bsl") {
      // BSL vD, vN, vM: (vN & vD) | (vM & ~vD) = v128.bitselect(vN, vM, vD)
      b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
      b.u8(OP.local_get); b.uleb(L.v[insn.rm]);
      b.u8(OP.local_get); b.uleb(L.v[insn.rd]);
      emitSimd(b, OP.v128_bitselect);
    } else if (op === "simd_bit") {
      // BIT vD, vN, vM: bitselect(vN, vD, vM)
      b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
      b.u8(OP.local_get); b.uleb(L.v[insn.rd]);
      b.u8(OP.local_get); b.uleb(L.v[insn.rm]);
      emitSimd(b, OP.v128_bitselect);
    } else if (op === "simd_bif") {
      // BIF vD, vN, vM: bitselect(vD, vN, vM)
      b.u8(OP.local_get); b.uleb(L.v[insn.rd]);
      b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
      b.u8(OP.local_get); b.uleb(L.v[insn.rm]);
      emitSimd(b, OP.v128_bitselect);
    } else if (op === "simd_orn") {
      b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
      b.u8(OP.local_get); b.uleb(L.v[insn.rm]);
      emitSimd(b, OP.v128_not);
      emitSimd(b, OP.v128_or);
    } else {
      b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
      b.u8(OP.local_get); b.uleb(L.v[insn.rm]);
      emitSimd(b, op === "simd_eor" ? OP.v128_xor : op === "simd_and" ? OP.v128_and : op === "simd_bic" ? OP.v128_andnot : OP.v128_or);
    }
    maskQ0(b, insn.vec.Q);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (op === "simd_not" || op === "simd_cnt" || op === "simd_rev64") {
    b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
    if (op === "simd_not") emitSimd(b, OP.v128_not);
    else if (op === "simd_cnt") emitSimd(b, OP.i8x16_popcnt);
    else {
      // rev64: reverse elements of size (1<<sz) inside each 64-bit half
      b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
      emitSimd(b, OP.i8x16_shuffle);
      const eb = 1 << insn.vec.size;
      for (let half = 0; half < 2; half++) {
        const base = half * 8;
        const elems = 8 / eb;
        for (let e = 0; e < elems; e++) {
          const srcElem = elems - 1 - e;
          for (let k = 0; k < eb; k++) b.u8(base + srcElem * eb + k);
        }
      }
    }
    maskQ0(b, insn.vec.Q);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (
    op === "simd_add" || op === "simd_sub" || op === "simd_mul" ||
    op === "simd_cmeq" || op === "simd_cmgt" || op === "simd_cmge" || op === "simd_cmhi" || op === "simd_cmhs" ||
    op === "simd_smax" || op === "simd_smin" || op === "simd_umax" || op === "simd_umin"
  ) {
    const { Q, size } = insn.vec;
    const table = {
      simd_add: [OP.i8x16_add, OP.i16x8_add, OP.i32x4_add, OP.i64x2_add],
      simd_sub: [OP.i8x16_sub, OP.i16x8_sub, OP.i32x4_sub, OP.i64x2_sub],
      simd_mul: [null, OP.i16x8_mul, OP.i32x4_mul, null],
      simd_cmeq: [OP.i8x16_eq, OP.i16x8_eq, OP.i32x4_eq, OP.i64x2_eq],
      simd_cmgt: [OP.i8x16_gt_s, OP.i16x8_gt_s, OP.i32x4_gt_s, null],
      simd_cmge: [OP.i8x16_ge_s, OP.i16x8_ge_s, OP.i32x4_ge_s, null],
      simd_cmhi: [OP.i8x16_gt_u, OP.i16x8_gt_u, OP.i32x4_gt_u, null],
      simd_cmhs: [OP.i8x16_ge_u, OP.i16x8_ge_u, OP.i32x4_ge_u, null],
      simd_smax: [OP.i8x16_max_s, OP.i16x8_max_s, OP.i32x4_max_s, null],
      simd_smin: [OP.i8x16_min_s, OP.i16x8_min_s, OP.i32x4_min_s, null],
      simd_umax: [OP.i8x16_max_u, OP.i16x8_max_u, OP.i32x4_max_u, null],
      simd_umin: [OP.i8x16_min_u, OP.i16x8_min_u, OP.i32x4_min_u, null],
    };
    const sop = table[op]?.[size];
    if (sop != null) {
      b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
      b.u8(OP.local_get); b.uleb(L.v[insn.rm]);
      emitSimd(b, sop);
      maskQ0(b, Q);
      b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
      return;
    }
  }
  if (op === "simd_fmul" || op === "simd_fadd" || op === "simd_fsub" || op === "simd_fdiv") {
    const { Q, size } = insn.vec;
    const isF64v = size === 1;
    b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
    b.u8(OP.local_get); b.uleb(L.v[insn.rm]);
    emitSimd(b, isF64v
      ? (op === "simd_fmul" ? OP.f64x2_mul : op === "simd_fadd" ? OP.f64x2_add : op === "simd_fsub" ? OP.f64x2_sub : OP.f64x2_div)
      : (op === "simd_fmul" ? OP.f32x4_mul : op === "simd_fadd" ? OP.f32x4_add : op === "simd_fsub" ? OP.f32x4_sub : OP.f32x4_div));
    maskQ0(b, Q);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (op === "simd_uzp1" || op === "simd_uzp2" || op === "simd_zip1" || op === "simd_zip2" || op === "simd_trn1" || op === "simd_trn2") {
    const { Q, size } = insn.vec;
    const eb = 1 << size;
    const totalBytes = Q === 1 ? 16 : 8;
    const lanes = totalBytes / eb;
    b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
    b.u8(OP.local_get); b.uleb(L.v[insn.rm]);
    emitSimd(b, OP.i8x16_shuffle);
    const shuf = new Uint8Array(16);
    for (let i = 0; i < lanes; i++) {
      let srcVec, srcLane;
      if (op === "simd_uzp1") {
        const idx = i * 2;
        srcVec = idx < lanes ? 0 : 16;
        srcLane = idx < lanes ? idx : idx - lanes;
      } else if (op === "simd_uzp2") {
        const idx = i * 2 + 1;
        srcVec = idx < lanes ? 0 : 16;
        srcLane = idx < lanes ? idx : idx - lanes;
      } else if (op === "simd_zip1") {
        srcVec = (i & 1) ? 16 : 0;
        srcLane = i >> 1;
      } else if (op === "simd_zip2") {
        srcVec = (i & 1) ? 16 : 0;
        srcLane = (lanes >> 1) + (i >> 1);
      } else if (op === "simd_trn1") {
        srcVec = (i & 1) ? 16 : 0;
        srcLane = i & ~1;
      } else {
        srcVec = (i & 1) ? 16 : 0;
        srcLane = (i & ~1) + 1;
      }
      for (let k = 0; k < eb; k++) shuf[i * eb + k] = srcVec + srcLane * eb + k;
    }
    b.raw(shuf);
    maskQ0(b, Q);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }

  // ---- Newly Lifted Wave 16/17 NEON Ops (drives step_fallback to 0!) ----
  if (op === "simd_fabs" || op === "simd_fneg") {
    const { Q, size } = insn.vec;
    b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
    emitSimd(b, op === "simd_fabs" ? (size === 1 ? OP.f64x2_abs : OP.f32x4_abs)
                                   : (size === 1 ? OP.f64x2_neg : OP.f32x4_neg));
    maskQ0(b, Q);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (op === "simd_fmul_elem_scalar" || op === "simd_fmla_elem_scalar" || op === "simd_fmls_elem_scalar") {
    const { isF64, lane } = insn.vec;
    if (isF64) {
      if (op !== "simd_fmul_elem_scalar") getF64(b, L, insn.rd);
      getF64(b, L, insn.rn);
      b.u8(OP.local_get); b.uleb(L.v[insn.rm]);
      emitSimd(b, OP.f64x2_extract_lane); b.u8(lane);
      b.u8(OP.f64_mul);
      if (op === "simd_fmla_elem_scalar") b.u8(OP.f64_add);
      else if (op === "simd_fmls_elem_scalar") b.u8(OP.f64_sub);
      setF64(b, L, insn.rd);
    } else {
      if (op !== "simd_fmul_elem_scalar") getF32(b, L, insn.rd);
      getF32(b, L, insn.rn);
      b.u8(OP.local_get); b.uleb(L.v[insn.rm]);
      emitSimd(b, OP.f32x4_extract_lane); b.u8(lane);
      b.u8(OP.f32_mul);
      if (op === "simd_fmla_elem_scalar") b.u8(OP.f32_add);
      else if (op === "simd_fmls_elem_scalar") b.u8(OP.f32_sub);
      setF32(b, L, insn.rd);
    }
    return;
  }
  if (op === "simd_ins_elem") {
    const { elemBytes: eb, dstLane, srcLane } = insn.vec;
    b.u8(OP.local_get); b.uleb(L.v[insn.rd]);
    b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
    emitSimd(b, OP.i8x16_shuffle);
    for (let i = 0; i < 16; i++) {
      if (i >= dstLane * eb && i < (dstLane + 1) * eb) {
        b.u8(16 + srcLane * eb + (i - dstLane * eb));
      } else {
        b.u8(i);
      }
    }
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (op === "simd_dup_scalar") {
    const { elemBytes: eb, lane } = insn.vec;
    b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
    emitZeroV128(b);
    emitSimd(b, OP.i8x16_shuffle);
    for (let i = 0; i < 16; i++) b.u8(i < eb ? (lane * eb + i) : 16);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (op === "simd_tbl" || op === "simd_tbx") {
    const { Q, len } = insn.vec;
    for (let k = 0; k < len; k++) {
      b.u8(OP.local_get); b.uleb(L.v[(insn.rn + k) & 31]);
      b.u8(OP.local_get); b.uleb(L.v[insn.rm]);
      if (k > 0) {
        b.u8(OP.i32_const); b.sleb32(k * 16);
        emitSimd(b, OP.i8x16_splat);
        emitSimd(b, OP.i8x16_sub);
      }
      emitSimd(b, OP.i8x16_swizzle);
      if (k > 0) emitSimd(b, OP.v128_or);
    }
    if (op === "simd_tbx") {
      b.u8(OP.local_set); b.uleb(L.vtmp0);
      b.u8(OP.local_get); b.uleb(L.vtmp0);
      b.u8(OP.local_get); b.uleb(L.v[insn.rd]);
      b.u8(OP.local_get); b.uleb(L.v[insn.rm]);
      b.u8(OP.i32_const); b.sleb32(len * 16);
      emitSimd(b, OP.i8x16_splat);
      emitSimd(b, OP.i8x16_lt_u);
      emitSimd(b, OP.v128_bitselect);
    }
    maskQ0(b, Q);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (op === "simd_shl_imm" || op === "simd_ushr_imm" || op === "simd_sshr_imm") {
    const { Q, elemBytes: eb, shift } = insn.vec;
    const ebits = eb * 8;
    const szIdx = eb === 1 ? 0 : eb === 2 ? 1 : eb === 4 ? 2 : 3;
    if (shift >= ebits && op !== "simd_sshr_imm") {
      emitZeroV128(b);
    } else {
      const sh = shift >= ebits ? (ebits - 1) : shift;
      const ops = op === "simd_shl_imm"
        ? [OP.i8x16_shl, OP.i16x8_shl, OP.i32x4_shl, OP.i64x2_shl]
        : op === "simd_ushr_imm"
        ? [OP.i8x16_shr_u, OP.i16x8_shr_u, OP.i32x4_shr_u, OP.i64x2_shr_u]
        : [OP.i8x16_shr_s, OP.i16x8_shr_s, OP.i32x4_shr_s, OP.i64x2_shr_s];
      b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
      b.u8(OP.i32_const); b.sleb32(sh);
      emitSimd(b, ops[szIdx]);
    }
    maskQ0(b, Q);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (op === "simd_sri_imm" || op === "simd_sli_imm") {
    const { Q, elemBytes: eb, shift } = insn.vec;
    const ebits = eb * 8;
    const szIdx = eb === 1 ? 0 : eb === 2 ? 1 : eb === 4 ? 2 : 3;
    const isRight = op === "simd_sri_imm";
    if (shift >= ebits) {
      emitZeroV128(b);
    } else {
      b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
      b.u8(OP.i32_const); b.sleb32(shift);
      emitSimd(b, isRight
        ? [OP.i8x16_shr_u, OP.i16x8_shr_u, OP.i32x4_shr_u, OP.i64x2_shr_u][szIdx]
        : [OP.i8x16_shl, OP.i16x8_shl, OP.i32x4_shl, OP.i64x2_shl][szIdx]);
    }
    const full = (1n << BigInt(ebits)) - 1n;
    const keepMask = isRight
      ? (shift >= ebits ? full : (full ^ ((1n << BigInt(ebits - shift)) - 1n)))
      : (shift === 0 ? 0n : ((1n << BigInt(shift)) - 1n));
    const maskBytes = new Uint8Array(16);
    const dv = new DataView(maskBytes.buffer);
    for (let off = 0; off < 16; off += eb) {
      if (eb === 1) dv.setUint8(off, Number(keepMask));
      else if (eb === 2) dv.setUint16(off, Number(keepMask), true);
      else if (eb === 4) dv.setUint32(off, Number(keepMask), true);
      else dv.setBigUint64(off, keepMask, true);
    }
    b.u8(OP.local_get); b.uleb(L.v[insn.rd]);
    emitSimd(b, OP.v128_const); b.raw(maskBytes);
    emitSimd(b, OP.v128_and);
    emitSimd(b, OP.v128_or);
    maskQ0(b, Q);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (op === "simd_ushll_imm" || op === "simd_sshll_imm") {
    const { Q, elemBytes: eb, shift } = insn.vec;
    const isU = op === "simd_ushll_imm";
    b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
    if (eb === 1) {
      emitSimd(b, isU ? (Q ? OP.i16x8_extend_high_i8x16_u : OP.i16x8_extend_low_i8x16_u)
                      : (Q ? OP.i16x8_extend_high_i8x16_s : OP.i16x8_extend_low_i8x16_s));
      if (shift > 0) { b.u8(OP.i32_const); b.sleb32(shift); emitSimd(b, OP.i16x8_shl); }
    } else if (eb === 2) {
      emitSimd(b, isU ? (Q ? OP.i32x4_extend_high_i16x8_u : OP.i32x4_extend_low_i16x8_u)
                      : (Q ? OP.i32x4_extend_high_i16x8_s : OP.i32x4_extend_low_i16x8_s));
      if (shift > 0) { b.u8(OP.i32_const); b.sleb32(shift); emitSimd(b, OP.i32x4_shl); }
    } else {
      emitSimd(b, isU ? (Q ? OP.i64x2_extend_high_i32x4_u : OP.i64x2_extend_low_i32x4_u)
                      : (Q ? OP.i64x2_extend_high_i32x4_s : OP.i64x2_extend_low_i32x4_s));
      if (shift > 0) { b.u8(OP.i32_const); b.sleb32(shift); emitSimd(b, OP.i64x2_shl); }
    }
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (op === "simd_shrn_imm" || op === "simd_xtn") {
    const Q = insn.vec.Q;
    const eb = op === "simd_shrn_imm" ? insn.vec.elemBytes : (1 << insn.vec.size);
    const shift = op === "simd_shrn_imm" ? insn.vec.shift : 0;
    const srcEb = eb * 2;
    b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
    if (shift > 0) {
      b.u8(OP.i32_const); b.sleb32(shift);
      emitSimd(b, srcEb === 2 ? OP.i16x8_shr_u : srcEb === 4 ? OP.i32x4_shr_u : OP.i64x2_shr_u);
    }
    if (Q === 1) {
      b.u8(OP.local_set); b.uleb(L.vtmp0);
      b.u8(OP.local_get); b.uleb(L.v[insn.rd]);
      b.u8(OP.local_get); b.uleb(L.vtmp0);
      emitSimd(b, OP.i8x16_shuffle);
      for (let i = 0; i < 8; i++) b.u8(i);
      const nElems = 8 / eb;
      for (let k = 0; k < nElems; k++) for (let j = 0; j < eb; j++) b.u8(16 + k * srcEb + j);
    } else {
      emitZeroV128(b);
      emitSimd(b, OP.i8x16_shuffle);
      const nElems = 8 / eb;
      for (let k = 0; k < nElems; k++) for (let j = 0; j < eb; j++) b.u8(k * srcEb + j);
      for (let i = 0; i < 8; i++) b.u8(16);
    }
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (op === "simd_shll") {
    const { Q, size } = insn.vec;
    const eb = 1 << size;
    b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
    if (eb === 1) {
      emitSimd(b, Q ? OP.i16x8_extend_high_i8x16_u : OP.i16x8_extend_low_i8x16_u);
      b.u8(OP.i32_const); b.sleb32(8); emitSimd(b, OP.i16x8_shl);
    } else if (eb === 2) {
      emitSimd(b, Q ? OP.i32x4_extend_high_i16x8_u : OP.i32x4_extend_low_i16x8_u);
      b.u8(OP.i32_const); b.sleb32(16); emitSimd(b, OP.i32x4_shl);
    } else {
      emitSimd(b, Q ? OP.i64x2_extend_high_i32x4_u : OP.i64x2_extend_low_i32x4_u);
      b.u8(OP.i32_const); b.sleb32(32); emitSimd(b, OP.i64x2_shl);
    }
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (op === "simd_rev32" || op === "simd_rev16") {
    const { Q, size } = insn.vec;
    const eb = 1 << size;
    const blkSz = op === "simd_rev32" ? 4 : 2;
    b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
    b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
    emitSimd(b, OP.i8x16_shuffle);
    for (let blk = 0; blk < 16; blk += blkSz) {
      const nE = blkSz / eb;
      for (let e = 0; e < nE; e++) {
        const src = nE - 1 - e;
        for (let k = 0; k < eb; k++) b.u8(blk + src * eb + k);
      }
    }
    maskQ0(b, Q);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (op === "simd_cmeq_zero" || op === "simd_cmgt_zero" || op === "simd_cmge_zero" || op === "simd_cmle_zero" || op === "simd_cmlt_zero") {
    const { Q, size } = insn.vec;
    const cmap = {
      simd_cmeq_zero: [OP.i8x16_eq, OP.i16x8_eq, OP.i32x4_eq, OP.i64x2_eq],
      simd_cmgt_zero: [OP.i8x16_gt_s, OP.i16x8_gt_s, OP.i32x4_gt_s, OP.i64x2_gt_s],
      simd_cmge_zero: [OP.i8x16_ge_s, OP.i16x8_ge_s, OP.i32x4_ge_s, OP.i64x2_ge_s],
      simd_cmle_zero: [OP.i8x16_le_s, OP.i16x8_le_s, OP.i32x4_le_s, OP.i64x2_le_s],
      simd_cmlt_zero: [OP.i8x16_lt_s, OP.i16x8_lt_s, OP.i32x4_lt_s, OP.i64x2_lt_s],
    };
    b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
    emitZeroV128(b);
    emitSimd(b, cmap[op][size]);
    maskQ0(b, Q);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (op === "simd_abs" || op === "simd_neg") {
    const { Q, size } = insn.vec;
    const omap = op === "simd_abs"
      ? [OP.i8x16_abs, OP.i16x8_abs, OP.i32x4_abs, OP.i64x2_abs]
      : [OP.i8x16_neg, OP.i16x8_neg, OP.i32x4_neg, OP.i64x2_neg];
    b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
    emitSimd(b, omap[size]);
    maskQ0(b, Q);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (op === "simd_cmtst") {
    const { Q, size } = insn.vec;
    const neOps = [OP.i8x16_ne, OP.i16x8_ne, OP.i32x4_ne, OP.i64x2_ne];
    b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
    b.u8(OP.local_get); b.uleb(L.v[insn.rm]);
    emitSimd(b, OP.v128_and);
    emitZeroV128(b);
    emitSimd(b, neOps[size]);
    maskQ0(b, Q);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if ((op === "simd_mla" || op === "simd_mls") && (insn.vec.size === 1 || insn.vec.size === 2)) {
    const { Q, size } = insn.vec;
    b.u8(OP.local_get); b.uleb(L.v[insn.rd]);
    b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
    b.u8(OP.local_get); b.uleb(L.v[insn.rm]);
    emitSimd(b, size === 1 ? OP.i16x8_mul : OP.i32x4_mul);
    emitSimd(b, op === "simd_mla" ? (size === 1 ? OP.i16x8_add : OP.i32x4_add) : (size === 1 ? OP.i16x8_sub : OP.i32x4_sub));
    maskQ0(b, Q);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (op === "simd_fmla" || op === "simd_fmls") {
    const { Q, size } = insn.vec;
    const isF64v = size === 1;
    b.u8(OP.local_get); b.uleb(L.v[insn.rd]);
    b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
    b.u8(OP.local_get); b.uleb(L.v[insn.rm]);
    emitSimd(b, isF64v ? OP.f64x2_mul : OP.f32x4_mul);
    emitSimd(b, op === "simd_fmla" ? (isF64v ? OP.f64x2_add : OP.f32x4_add) : (isF64v ? OP.f64x2_sub : OP.f32x4_sub));
    maskQ0(b, Q);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (op === "simd_sdot" || op === "simd_udot" || op === "simd_sdot_elem" || op === "simd_udot_elem") {
    const { Q, U } = insn.vec;
    const extLo = U ? OP.i16x8_extend_low_i8x16_u : OP.i16x8_extend_low_i8x16_s;
    const extHi = U ? OP.i16x8_extend_high_i8x16_u : OP.i16x8_extend_high_i8x16_s;
    if (op === "simd_sdot_elem" || op === "simd_udot_elem") {
      const base = insn.vec.lane * 4;
      b.u8(OP.local_get); b.uleb(L.v[insn.rm]);
      b.u8(OP.local_get); b.uleb(L.v[insn.rm]);
      emitSimd(b, OP.i8x16_shuffle);
      for (let i = 0; i < 4; i++) for (let k = 0; k < 4; k++) b.u8(base + k);
      b.u8(OP.local_set); b.uleb(L.vtmp3);
    } else {
      b.u8(OP.local_get); b.uleb(L.v[insn.rm]);
      b.u8(OP.local_set); b.uleb(L.vtmp3);
    }
    b.u8(OP.local_get); b.uleb(L.v[insn.rn]); emitSimd(b, extLo);
    b.u8(OP.local_get); b.uleb(L.vtmp3); emitSimd(b, extLo);
    emitSimd(b, OP.i32x4_dot_i16x8_s);
    b.u8(OP.local_set); b.uleb(L.vtmp0);
    if (Q === 1) {
      b.u8(OP.local_get); b.uleb(L.v[insn.rn]); emitSimd(b, extHi);
      b.u8(OP.local_get); b.uleb(L.vtmp3); emitSimd(b, extHi);
      emitSimd(b, OP.i32x4_dot_i16x8_s);
      b.u8(OP.local_set); b.uleb(L.vtmp1);
    } else {
      emitZeroV128(b);
      b.u8(OP.local_set); b.uleb(L.vtmp1);
    }
    b.u8(OP.local_get); b.uleb(L.v[insn.rd]);
    b.u8(OP.local_get); b.uleb(L.vtmp0);
    b.u8(OP.local_get); b.uleb(L.vtmp1);
    emitSimd(b, OP.i8x16_shuffle);
    for (const off of [0, 8, 16, 24]) for (let k = 0; k < 4; k++) b.u8(off + k);
    b.u8(OP.local_get); b.uleb(L.vtmp0);
    b.u8(OP.local_get); b.uleb(L.vtmp1);
    emitSimd(b, OP.i8x16_shuffle);
    for (const off of [4, 12, 20, 28]) for (let k = 0; k < 4; k++) b.u8(off + k);
    emitSimd(b, OP.i32x4_add);
    emitSimd(b, OP.i32x4_add);
    maskQ0(b, Q);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }

  if (op === "simd_fmul_elem" || op === "simd_fmla_elem" || op === "simd_fmls_elem") {
    const { Q, isF64, lane } = insn.vec;
    b.u8(OP.local_get); b.uleb(L.v[insn.rm]);
    if (isF64) { emitSimd(b, OP.f64x2_extract_lane); b.u8(lane); emitSimd(b, OP.f64x2_splat); }
    else { emitSimd(b, OP.f32x4_extract_lane); b.u8(lane); emitSimd(b, OP.f32x4_splat); }
    b.u8(OP.local_set); b.uleb(L.vtmp0);
    if (op !== "simd_fmul_elem") { b.u8(OP.local_get); b.uleb(L.v[insn.rd]); }
    b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
    b.u8(OP.local_get); b.uleb(L.vtmp0);
    emitSimd(b, isF64 ? OP.f64x2_mul : OP.f32x4_mul);
    if (op === "simd_fmla_elem") emitSimd(b, isF64 ? OP.f64x2_add : OP.f32x4_add);
    else if (op === "simd_fmls_elem") emitSimd(b, isF64 ? OP.f64x2_sub : OP.f32x4_sub);
    maskQ0(b, Q);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (op === "simd_mul_elem" || op === "simd_mla_elem" || op === "simd_mls_elem") {
    const { Q, size, lane } = insn.vec;
    b.u8(OP.local_get); b.uleb(L.v[insn.rm]);
    if (size === 1) { emitSimd(b, OP.i16x8_extract_lane_u); b.u8(lane); emitSimd(b, OP.i16x8_splat); }
    else { emitSimd(b, OP.i32x4_extract_lane); b.u8(lane); emitSimd(b, OP.i32x4_splat); }
    b.u8(OP.local_set); b.uleb(L.vtmp0);
    if (op !== "simd_mul_elem") { b.u8(OP.local_get); b.uleb(L.v[insn.rd]); }
    b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
    b.u8(OP.local_get); b.uleb(L.vtmp0);
    emitSimd(b, size === 1 ? OP.i16x8_mul : OP.i32x4_mul);
    if (op === "simd_mla_elem") emitSimd(b, size === 1 ? OP.i16x8_add : OP.i32x4_add);
    else if (op === "simd_mls_elem") emitSimd(b, size === 1 ? OP.i16x8_sub : OP.i32x4_sub);
    maskQ0(b, Q);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (
    op === "simd_uaddl" || op === "simd_saddl" || op === "simd_uaddw" || op === "simd_saddw" ||
    op === "simd_usubl" || op === "simd_ssubl" || op === "simd_usubw" || op === "simd_ssubw" ||
    op === "simd_umull" || op === "simd_smull" || op === "simd_umlal" || op === "simd_smlal" ||
    op === "simd_umlsl" || op === "simd_smlsl"
  ) {
    const { Q, U, size } = insn.vec;
    const isWide = op.endsWith("w");
    const isMul = op.includes("mul") || op.includes("mlal") || op.includes("mlsl");
    const isAcc = op.includes("mlal") || op.includes("mlsl");
    const isSub = op.includes("sub") || op.includes("mlsl");
    const extOp = (s) => {
      if (s === 0) return U ? (Q ? OP.i16x8_extend_high_i8x16_u : OP.i16x8_extend_low_i8x16_u)
                            : (Q ? OP.i16x8_extend_high_i8x16_s : OP.i16x8_extend_low_i8x16_s);
      if (s === 1) return U ? (Q ? OP.i32x4_extend_high_i16x8_u : OP.i32x4_extend_low_i16x8_u)
                            : (Q ? OP.i32x4_extend_high_i16x8_s : OP.i32x4_extend_low_i16x8_s);
      return U ? (Q ? OP.i64x2_extend_high_i32x4_u : OP.i64x2_extend_low_i32x4_u)
               : (Q ? OP.i64x2_extend_high_i32x4_s : OP.i64x2_extend_low_i32x4_s);
    };
    const extMulOp = (s) => {
      if (s === 0) return U ? (Q ? OP.i16x8_extmul_high_i8x16_u : OP.i16x8_extmul_low_i8x16_u)
                            : (Q ? OP.i16x8_extmul_high_i8x16_s : OP.i16x8_extmul_low_i8x16_s);
      if (s === 1) return U ? (Q ? OP.i32x4_extmul_high_i16x8_u : OP.i32x4_extmul_low_i16x8_u)
                            : (Q ? OP.i32x4_extmul_high_i16x8_s : OP.i32x4_extmul_low_i16x8_s);
      return U ? (Q ? OP.i64x2_extmul_high_i32x4_u : OP.i64x2_extmul_low_i32x4_u)
               : (Q ? OP.i64x2_extmul_high_i32x4_s : OP.i64x2_extmul_low_i32x4_s);
    };
    const addOp = [OP.i16x8_add, OP.i32x4_add, OP.i64x2_add][size];
    const subOp = [OP.i16x8_sub, OP.i32x4_sub, OP.i64x2_sub][size];
    if (isMul) {
      if (isAcc) { b.u8(OP.local_get); b.uleb(L.v[insn.rd]); }
      b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
      b.u8(OP.local_get); b.uleb(L.v[insn.rm]);
      emitSimd(b, extMulOp(size));
      if (isAcc) emitSimd(b, isSub ? subOp : addOp);
    } else {
      b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
      if (!isWide) emitSimd(b, extOp(size));
      b.u8(OP.local_get); b.uleb(L.v[insn.rm]);
      emitSimd(b, extOp(size));
      emitSimd(b, isSub ? subOp : addOp);
    }
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if ((op === "simd_ushl" || op === "simd_sshl") && (insn.vec.size === 2 || insn.vec.size === 3)) {
    const { Q, size } = insn.vec;
    const isSigned = op === "simd_sshl";
    if (size === 3) {
      emitZeroV128(b); b.u8(OP.local_set); b.uleb(L.vtmp0);
      const lanes = Q ? 2 : 1;
      for (let i = 0; i < lanes; i++) {
        b.u8(OP.local_get); b.uleb(L.v[insn.rn]); emitSimd(b, OP.i64x2_extract_lane); b.u8(i); b.u8(OP.local_set); b.uleb(L.tmp0);
        b.u8(OP.local_get); b.uleb(L.v[insn.rm]); emitSimd(b, OP.i8x16_extract_lane_s); b.u8(i * 8); b.u8(OP.local_tee); b.uleb(L.itmp0);
        b.u8(OP.i32_const); b.sleb32(0); b.u8(OP.i32_ge_s);
        b.u8(OP.if_); b.u8(I64);
          b.u8(OP.local_get); b.uleb(L.itmp0); b.u8(OP.i32_const); b.sleb32(64); b.u8(OP.i32_ge_s);
          b.u8(OP.if_); b.u8(I64);
            b.u8(OP.i64_const); b.sleb64(0);
          b.u8(OP.else_);
            b.u8(OP.local_get); b.uleb(L.tmp0); b.u8(OP.local_get); b.uleb(L.itmp0); b.u8(OP.i64_extend_i32_u); b.u8(OP.i64_shl);
          b.u8(OP.end);
        b.u8(OP.else_);
          b.u8(OP.i32_const); b.sleb32(0); b.u8(OP.local_get); b.uleb(L.itmp0); b.u8(OP.i32_sub); b.u8(OP.local_tee); b.uleb(L.itmp1);
          b.u8(OP.i32_const); b.sleb32(64); b.u8(OP.i32_ge_s);
          b.u8(OP.if_); b.u8(I64);
            if (isSigned) { b.u8(OP.local_get); b.uleb(L.tmp0); b.u8(OP.i64_const); b.sleb64(63); b.u8(OP.i64_shr_s); }
            else { b.u8(OP.i64_const); b.sleb64(0); }
          b.u8(OP.else_);
            b.u8(OP.local_get); b.uleb(L.tmp0); b.u8(OP.local_get); b.uleb(L.itmp1); b.u8(OP.i64_extend_i32_u);
            b.u8(isSigned ? OP.i64_shr_s : OP.i64_shr_u);
          b.u8(OP.end);
        b.u8(OP.end);
        b.u8(OP.local_set); b.uleb(L.tmp1);
        b.u8(OP.local_get); b.uleb(L.vtmp0); b.u8(OP.local_get); b.uleb(L.tmp1);
        emitSimd(b, OP.i64x2_replace_lane); b.u8(i); b.u8(OP.local_set); b.uleb(L.vtmp0);
      }
      b.u8(OP.local_get); b.uleb(L.vtmp0); b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
      return;
    } else {
      emitZeroV128(b); b.u8(OP.local_set); b.uleb(L.vtmp0);
      const lanes = Q ? 4 : 2;
      for (let i = 0; i < lanes; i++) {
        b.u8(OP.local_get); b.uleb(L.v[insn.rn]); emitSimd(b, OP.i32x4_extract_lane); b.u8(i); b.u8(OP.local_set); b.uleb(L.itmp2);
        b.u8(OP.local_get); b.uleb(L.v[insn.rm]); emitSimd(b, OP.i8x16_extract_lane_s); b.u8(i * 4); b.u8(OP.local_tee); b.uleb(L.itmp0);
        b.u8(OP.i32_const); b.sleb32(0); b.u8(OP.i32_ge_s);
        b.u8(OP.if_); b.u8(I32);
          b.u8(OP.local_get); b.uleb(L.itmp0); b.u8(OP.i32_const); b.sleb32(32); b.u8(OP.i32_ge_s);
          b.u8(OP.if_); b.u8(I32);
            b.u8(OP.i32_const); b.sleb32(0);
          b.u8(OP.else_);
            b.u8(OP.local_get); b.uleb(L.itmp2); b.u8(OP.local_get); b.uleb(L.itmp0); b.u8(OP.i32_shl);
          b.u8(OP.end);
        b.u8(OP.else_);
          b.u8(OP.i32_const); b.sleb32(0); b.u8(OP.local_get); b.uleb(L.itmp0); b.u8(OP.i32_sub); b.u8(OP.local_tee); b.uleb(L.itmp1);
          b.u8(OP.i32_const); b.sleb32(32); b.u8(OP.i32_ge_s);
          b.u8(OP.if_); b.u8(I32);
            if (isSigned) { b.u8(OP.local_get); b.uleb(L.itmp2); b.u8(OP.i32_const); b.sleb32(31); b.u8(OP.i32_shr_s); }
            else { b.u8(OP.i32_const); b.sleb32(0); }
          b.u8(OP.else_);
            b.u8(OP.local_get); b.uleb(L.itmp2); b.u8(OP.local_get); b.uleb(L.itmp1);
            b.u8(isSigned ? OP.i32_shr_s : OP.i32_shr_u);
          b.u8(OP.end);
        b.u8(OP.end);
        b.u8(OP.local_set); b.uleb(L.itmp2);
        b.u8(OP.local_get); b.uleb(L.vtmp0); b.u8(OP.local_get); b.uleb(L.itmp2);
        emitSimd(b, OP.i32x4_replace_lane); b.u8(i); b.u8(OP.local_set); b.uleb(L.vtmp0);
      }
      b.u8(OP.local_get); b.uleb(L.vtmp0); b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
      return;
    }
  }
  if (op === "simd_addp") {
    const { Q, size } = insn.vec;
    const eb = 1 << size;
    const lanes = (Q ? 16 : 8) / eb;
    b.u8(OP.local_get); b.uleb(L.v[insn.rn]); b.u8(OP.local_get); b.uleb(L.v[insn.rm]);
    emitSimd(b, OP.i8x16_shuffle);
    const shufE = new Uint8Array(16), shufO = new Uint8Array(16);
    for (let i = 0; i < lanes; i++) {
      const idxE = i * 2, idxO = i * 2 + 1;
      const vE = idxE < lanes ? 0 : 16, lE = idxE < lanes ? idxE : idxE - lanes;
      const vO = idxO < lanes ? 0 : 16, lO = idxO < lanes ? idxO : idxO - lanes;
      for (let k = 0; k < eb; k++) { shufE[i * eb + k] = vE + lE * eb + k; shufO[i * eb + k] = vO + lO * eb + k; }
    }
    b.raw(shufE);
    b.u8(OP.local_get); b.uleb(L.v[insn.rn]); b.u8(OP.local_get); b.uleb(L.v[insn.rm]);
    emitSimd(b, OP.i8x16_shuffle); b.raw(shufO);
    emitSimd(b, [OP.i8x16_add, OP.i16x8_add, OP.i32x4_add, OP.i64x2_add][size]);
    maskQ0(b, Q);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (op === "simd_addp_scalar") {
    b.u8(OP.local_get); b.uleb(L.v[insn.rn]); emitSimd(b, OP.i64x2_extract_lane); b.u8(0);
    b.u8(OP.local_get); b.uleb(L.v[insn.rn]); emitSimd(b, OP.i64x2_extract_lane); b.u8(1);
    b.u8(OP.i64_add);
    b.u8(OP.local_set); b.uleb(L.tmp0);
    emitZeroV128(b); b.u8(OP.local_get); b.uleb(L.tmp0); emitSimd(b, OP.i64x2_replace_lane); b.u8(0);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (op === "simd_faddp_scalar") {
    if (insn.is64) {
      b.u8(OP.local_get); b.uleb(L.v[insn.rn]); emitSimd(b, OP.f64x2_extract_lane); b.u8(0);
      b.u8(OP.local_get); b.uleb(L.v[insn.rn]); emitSimd(b, OP.f64x2_extract_lane); b.u8(1);
      b.u8(OP.f64_add); setF64(b, L, insn.rd);
    } else {
      b.u8(OP.local_get); b.uleb(L.v[insn.rn]); emitSimd(b, OP.f32x4_extract_lane); b.u8(0);
      b.u8(OP.local_get); b.uleb(L.v[insn.rn]); emitSimd(b, OP.f32x4_extract_lane); b.u8(1);
      b.u8(OP.f32_add); setF32(b, L, insn.rd);
    }
    return;
  }
  if (op === "simd_add_scalar" || op === "simd_sub_scalar" || op === "simd_cmeq_scalar") {
    if (op === "simd_cmeq_scalar") {
      b.u8(OP.i64_const); b.sleb64(0);
      b.u8(OP.local_get); b.uleb(L.v[insn.rn]); emitSimd(b, OP.i64x2_extract_lane); b.u8(0);
      b.u8(OP.local_get); b.uleb(L.v[insn.rm]); emitSimd(b, OP.i64x2_extract_lane); b.u8(0);
      b.u8(OP.i64_eq);
      b.u8(OP.i64_extend_i32_u);
      b.u8(OP.i64_sub); // 0 - 1 = -1 (0xffff..ffff) if eq, else 0
    } else {
      b.u8(OP.local_get); b.uleb(L.v[insn.rn]); emitSimd(b, OP.i64x2_extract_lane); b.u8(0);
      b.u8(OP.local_get); b.uleb(L.v[insn.rm]); emitSimd(b, OP.i64x2_extract_lane); b.u8(0);
      b.u8(op === "simd_add_scalar" ? OP.i64_add : OP.i64_sub);
    }
    b.u8(OP.local_set); b.uleb(L.tmp0);
    emitZeroV128(b); b.u8(OP.local_get); b.uleb(L.tmp0); emitSimd(b, OP.i64x2_replace_lane); b.u8(0);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (op === "simd_scvtf_scalar" || op === "simd_ucvtf_scalar" || op === "simd_fcvtzs_scalar" || op === "simd_fcvtzu_scalar") {
    const isF64 = (insn.vec.size & 1) === 1;
    const isU = op.includes("u");
    const isToFloat = op.includes("cvtf");
    if (isToFloat) {
      if (isF64) {
        b.u8(OP.local_get); b.uleb(L.v[insn.rn]); emitSimd(b, OP.i64x2_extract_lane); b.u8(0);
        b.u8(isU ? OP.f64_convert_i64_u : OP.f64_convert_i64_s);
        setF64(b, L, insn.rd);
      } else {
        b.u8(OP.local_get); b.uleb(L.v[insn.rn]); emitSimd(b, OP.i32x4_extract_lane); b.u8(0);
        b.u8(isU ? OP.f32_convert_i32_u : OP.f32_convert_i32_s);
        setF32(b, L, insn.rd);
      }
    } else {
      if (isF64) {
        getF64(b, L, insn.rn);
        emitMisc(b, isU ? OP.i64_trunc_sat_f64_u : OP.i64_trunc_sat_f64_s);
        b.u8(OP.local_set); b.uleb(L.tmp0);
        emitZeroV128(b); b.u8(OP.local_get); b.uleb(L.tmp0); emitSimd(b, OP.i64x2_replace_lane); b.u8(0);
        b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
      } else {
        getF32(b, L, insn.rn);
        emitMisc(b, isU ? OP.i32_trunc_sat_f32_u : OP.i32_trunc_sat_f32_s);
        b.u8(OP.local_set); b.uleb(L.itmp0);
        emitZeroV128(b); b.u8(OP.local_get); b.uleb(L.itmp0); emitSimd(b, OP.i32x4_replace_lane); b.u8(0);
        b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
      }
    }
    return;
  }
  if (op === "simd_abs_scalar" || op === "simd_neg_scalar") {
    b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
    emitSimd(b, op === "simd_abs_scalar" ? OP.i64x2_abs : OP.i64x2_neg);
    maskQ0(b, 0);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (op === "simd_scvtf" || op === "simd_ucvtf" || op === "simd_fcvtzs" || op === "simd_fcvtzu") {
    const { Q, size } = insn.vec;
    const isF64 = (size & 1) === 1;
    const isU = op.includes("u");
    const isToFloat = op.includes("cvtf");
    if (!isF64) {
      b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
      emitSimd(b, isToFloat ? (isU ? OP.f32x4_convert_i32x4_u : OP.f32x4_convert_i32x4_s)
                            : (isU ? OP.i32x4_trunc_sat_f32x4_u : OP.i32x4_trunc_sat_f32x4_s));
      maskQ0(b, Q);
      b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
      return;
    } else if (Q === 1) {
      emitZeroV128(b); b.u8(OP.local_set); b.uleb(L.vtmp0);
      for (let i = 0; i < 2; i++) {
        b.u8(OP.local_get); b.uleb(L.vtmp0);
        b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
        if (isToFloat) {
          emitSimd(b, OP.i64x2_extract_lane); b.u8(i);
          b.u8(isU ? OP.f64_convert_i64_u : OP.f64_convert_i64_s);
          emitSimd(b, OP.f64x2_replace_lane); b.u8(i);
        } else {
          emitSimd(b, OP.f64x2_extract_lane); b.u8(i);
          emitMisc(b, isU ? OP.i64_trunc_sat_f64_u : OP.i64_trunc_sat_f64_s);
          emitSimd(b, OP.i64x2_replace_lane); b.u8(i);
        }
        b.u8(OP.local_set); b.uleb(L.vtmp0);
      }
      b.u8(OP.local_get); b.uleb(L.vtmp0); b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
      return;
    }
  }
  if (
    (op === "simd_umaxv" || op === "simd_uminv" || op === "simd_smaxv" || op === "simd_sminv") &&
    (insn.vec.elemBytes === 1 || insn.vec.elemBytes === 2 || insn.vec.elemBytes === 4)
  ) {
    const { Q, elemBytes: eb } = insn.vec;
    if (op === "simd_umaxv" && eb === 1 && Q === 1 && ctx.mode !== "bb-emu" && ctx.umaxvAnyTrueSet.has(insn.idx)) {
      emitZeroV128(b);
      b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
      emitSimd(b, OP.v128_any_true);
      emitSimd(b, OP.i32x4_replace_lane); b.u8(0);
      b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
      return;
    }
    const szIdx = eb === 1 ? 0 : eb === 2 ? 1 : 2;
    const redOp = op === "simd_umaxv" ? [OP.i8x16_max_u, OP.i16x8_max_u, OP.i32x4_max_u][szIdx]
                : op === "simd_uminv" ? [OP.i8x16_min_u, OP.i16x8_min_u, OP.i32x4_min_u][szIdx]
                : op === "simd_smaxv" ? [OP.i8x16_max_s, OP.i16x8_max_s, OP.i32x4_max_s][szIdx]
                : [OP.i8x16_min_s, OP.i16x8_min_s, OP.i32x4_min_s][szIdx];
    const totalBytes = Q ? 16 : 8;
    const lanes = totalBytes / eb;
    b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
    b.u8(OP.local_set); b.uleb(L.vtmp0);
    for (let s = lanes >> 1; s >= 1; s >>= 1) {
      b.u8(OP.local_get); b.uleb(L.vtmp0);
      b.u8(OP.local_get); b.uleb(L.vtmp0);
      b.u8(OP.local_get); b.uleb(L.vtmp0);
      emitSimd(b, OP.i8x16_shuffle);
      for (let i = 0; i < 16; i++) b.u8((i + s * eb) & 15);
      emitSimd(b, redOp);
      b.u8(OP.local_set); b.uleb(L.vtmp0);
    }
    b.u8(OP.local_get); b.uleb(L.vtmp0);
    if (eb === 1) { emitSimd(b, OP.i8x16_extract_lane_u); b.u8(0); }
    else if (eb === 2) { emitSimd(b, OP.i16x8_extract_lane_u); b.u8(0); }
    else { emitSimd(b, OP.i32x4_extract_lane); b.u8(0); }
    b.u8(OP.local_set); b.uleb(L.itmp0);
    emitZeroV128(b);
    b.u8(OP.local_get); b.uleb(L.itmp0);
    emitSimd(b, OP.i32x4_replace_lane); b.u8(0);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if ((op === "simd_addv" || op === "simd_uaddlv") && (insn.vec.elemBytes === 1 || insn.vec.elemBytes === 2 || insn.vec.elemBytes === 4)) {
    const eb = insn.vec.elemBytes;
    const totalBytes = insn.vec.Q === 1 ? 16 : 8;
    const lanes = totalBytes / eb;
    if (op === "simd_uaddlv" && eb === 4) {
      // 4x u32 -> u64 sum into lane 0 of i64x2
      b.u8(OP.i64_const); b.sleb64(0);
      for (let i = 0; i < lanes; i++) {
        b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
        emitSimd(b, OP.i32x4_extract_lane); b.u8(i);
        b.u8(OP.i64_extend_i32_u);
        b.u8(OP.i64_add);
      }
      b.u8(OP.local_set); b.uleb(L.tmp0);
      emitZeroV128(b);
      b.u8(OP.local_get); b.uleb(L.tmp0);
      emitSimd(b, OP.i64x2_replace_lane); b.u8(0);
      b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
      return;
    }
    b.u8(OP.i32_const); b.sleb32(0);
    for (let i = 0; i < lanes; i++) {
      b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
      if (eb === 1) { emitSimd(b, OP.i8x16_extract_lane_u); b.u8(i); }
      else if (eb === 2) { emitSimd(b, OP.i16x8_extract_lane_u); b.u8(i); }
      else { emitSimd(b, OP.i32x4_extract_lane); b.u8(i); }
      b.u8(OP.i32_add);
    }
    if (op === "simd_addv") {
      if (eb === 1) { b.u8(OP.i32_const); b.sleb32(0xff); b.u8(OP.i32_and); }
      else if (eb === 2) { b.u8(OP.i32_const); b.sleb32(0xffff); b.u8(OP.i32_and); }
    }
    b.u8(OP.local_set); b.uleb(L.itmp0);
    emitZeroV128(b);
    b.u8(OP.local_get); b.uleb(L.itmp0);
    emitSimd(b, OP.i32x4_replace_lane); b.u8(0);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }

  // ---- Direct Function Call (BL) ----
  if (op === "bl") {
    const callee = (ctx.specCallByPc && ctx.specCallByPc.get(insn.pc)) || ctx.calleeMap.get(insn.target);
    if (!callee) {
      if (ctx.abiVersion >= 2) {
        ctx.bailoutSites++;
        emitStoreKwRegs(b, L, ctx.flushGprMask, ctx.flushVecMask);
        b.u8(OP.local_get); b.uleb(L.regsPtr);
        emitRelocConst(b, ctx, insn.pc + 4);
        b.u8(OP.i64_store); emitMemArg(b, 3, KW_REGS_X_OFF + 30 * 8, 0);
        b.u8(OP.local_get); b.uleb(L.regsPtr);
        emitRelocConst(b, ctx, insn.target);
        b.u8(OP.local_tee); b.uleb(L.bailPc);
        b.u8(OP.i64_store); emitMemArg(b, 3, KW_REGS_PC_OFF, 0);
        if (ctx.hostHelpers && ctx.dispatchCallIdx >= 0) {
          b.u8(OP.local_get); b.uleb(L.bailPc);
          b.u8(OP.local_get); b.uleb(L.regsPtr);
          if (L.permBase >= 0) { b.u8(OP.local_get); b.uleb(L.permBase); }
          else { b.u8(OP.i32_const); b.sleb32(HW_PERM_BASE); }
          b.u8(OP.call); b.uleb(ctx.dispatchCallIdx);
          if (ctx.canBailout) {
            b.u8(OP.local_tee); b.uleb(L.callStatus);
            b.u8(OP.if_); b.u8(VOID);
            emitBailoutRet(
              b, L, ctx,
              () => { b.u8(OP.local_get); b.uleb(L.regsPtr); b.u8(OP.i64_load); emitMemArg(b, 3, KW_REGS_PC_OFF, 0); },
              () => { b.u8(OP.local_get); b.uleb(L.callStatus); }
            );
            b.u8(OP.end);
          } else {
            b.u8(OP.drop);
          }
          emitLoadKwRegs(b, L, 0x0007ffff, ctx.flushVecMask);
          return;
        }
        emitBailoutRet(
          b, L, ctx,
          () => { b.u8(OP.local_get); b.uleb(L.bailPc); },
          () => { b.u8(OP.i32_const); b.sleb32(BAILOUT_INDIRECT); }
        );
        return;
      }
      throw new Error(`Unresolved BL target 0x${insn.target.toString(16)} at 0x${insn.pc.toString(16)}`);
    }
    if (callee.kind === "math_f64") {
      if (ctx.mode === "bb-emu" || ctx.mode === "whole-fn") {
        b.u8(OP.local_get); b.uleb(L.regsPtr);
        getF64(b, L, 0);
        b.u8(OP.f64_store); emitMemArg(b, 3, KW_REGS_V_OFF, 0);
        b.u8(OP.local_get); b.uleb(L.regsPtr);
        b.u8(OP.f64_load); emitMemArg(b, 3, KW_REGS_V_OFF, 0);
        b.u8(OP.call); b.uleb(callee.wasmFuncIdx);
        setF64(b, L, 0);
        b.u8(OP.local_get); b.uleb(L.regsPtr);
        getF64(b, L, 0);
        b.u8(OP.f64_store); emitMemArg(b, 3, KW_REGS_V_OFF, 0);
      } else {
        getF64(b, L, 0);
        b.u8(OP.call); b.uleb(callee.wasmFuncIdx);
        setF64(b, L, 0);
      }
      return;
    }
    // Internal AOT function call (Wave 16 Native Multi-Value AAPCS64 Direct Signature!)
    if (L.regABI) {
      emitPreCallSync(b, L, ctx, insn, callee);
      if (callee.nativeSig) {
        for (let r = 0; r <= 8; r++) {
          if (callee.inGprMask & (1 << r)) getGpr(b, L, r);
        }
        if (callee.needsSp) getGpr(b, L, 31, true);
        if (callee.needsRegsPtr) { b.u8(OP.local_get); b.uleb(L.regsPtr); }
        if (callee.needsPermBase) { b.u8(OP.local_get); b.uleb(L.permBase); }
        b.u8(OP.call); b.uleb(callee.wasmFuncIdx);
        if (!callee.canBailout) {
          if (callee.returnsX1) {
            setGpr(b, L, 1);
            setGpr(b, L, 0);
          } else {
            setGpr(b, L, 0);
          }
          emitPostCallReload(b, L, ctx, insn, callee, true);
        } else {
          b.u8(OP.local_set); b.uleb(L.callStatus);
          if (callee.returnsX1) { b.u8(OP.local_set); b.uleb(L.tmp0); }
          b.u8(OP.local_set); b.uleb(L.callRes);
          b.u8(OP.local_get); b.uleb(L.callStatus);
          b.u8(OP.if_); b.u8(VOID);
          emitBailoutRet(
            b, L, ctx,
            () => { b.u8(OP.local_get); b.uleb(L.callRes); },
            () => { b.u8(OP.local_get); b.uleb(L.callStatus); }
          );
          b.u8(OP.end);
          b.u8(OP.local_get); b.uleb(L.callRes);
          setGpr(b, L, 0);
          if (callee.returnsX1) {
            b.u8(OP.local_get); b.uleb(L.tmp0);
            setGpr(b, L, 1);
          }
          emitPostCallReload(b, L, ctx, insn, callee, callee.returnsX1);
        }
      } else {
        for (let r = 0; r < 8; r++) getGpr(b, L, r);
        getGpr(b, L, 31, true);
        b.u8(OP.local_get); b.uleb(L.regsPtr);
        b.u8(OP.local_get); b.uleb(L.permBase);
        b.u8(OP.call); b.uleb(callee.wasmFuncIdx);
        if (ctx.abiVersion >= 2) {
          b.u8(OP.local_set); b.uleb(L.callStatus);
          b.u8(OP.local_set); b.uleb(L.callRes);
          b.u8(OP.local_get); b.uleb(L.callStatus);
          b.u8(OP.if_); b.u8(VOID);
          emitBailoutRet(
            b, L, ctx,
            () => { b.u8(OP.local_get); b.uleb(L.callRes); },
            () => { b.u8(OP.local_get); b.uleb(L.callStatus); }
          );
          b.u8(OP.end);
          b.u8(OP.local_get); b.uleb(L.callRes);
          setGpr(b, L, 0);
          emitPostCallReload(b, L, ctx, insn, callee, false);
        } else {
          setGpr(b, L, 0);
        }
      }
    } else {
      emitStoreKwRegs(b, L, 0xffffffff, L.usesFpRegs ? 0xffffffff : 0);
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      b.u8(OP.local_get); b.uleb(L.permBase);
      b.u8(OP.call); b.uleb(callee.wasmFuncIdx);
      if (ctx.abiVersion >= 2) {
        b.u8(OP.local_set); b.uleb(L.callStatus);
        b.u8(OP.local_set); b.uleb(L.callRes);
        b.u8(OP.local_get); b.uleb(L.callStatus);
        b.u8(OP.if_); b.u8(VOID);
        emitBailoutRet(
          b, L, ctx,
          () => { b.u8(OP.local_get); b.uleb(L.callRes); },
          () => { b.u8(OP.local_get); b.uleb(L.callStatus); }
        );
        b.u8(OP.end);
      }
      emitLoadKwRegs(b, L, 0xffffffff, L.usesFpRegs ? 0xffffffff : 0);
    }
    return;
  }

  // ---- Indirect Call (BLR xN): Static Monomorphic Devirt + Const-Callback Spec + PGO PIC Guard + Closed-World O(1) Hash + call_ref ----
  if (op === "blr") {
    if (ctx.abiVersion >= 2) {
      const emitDirectCalleeCall = (sCallee) => {
        emitPreCallSync(b, L, ctx, insn, sCallee);
        for (let r = 0; r <= 8; r++) {
          if (sCallee.inGprMask & (1 << r)) getGpr(b, L, r);
        }
        if (sCallee.needsSp) getGpr(b, L, 31, true);
        if (sCallee.needsRegsPtr) { b.u8(OP.local_get); b.uleb(L.regsPtr); }
        if (sCallee.needsPermBase) { b.u8(OP.local_get); b.uleb(L.permBase); }
        b.u8(OP.call); b.uleb(sCallee.wasmFuncIdx);
        if (!sCallee.canBailout) {
          if (sCallee.returnsX1) { setGpr(b, L, 1); setGpr(b, L, 0); }
          else setGpr(b, L, 0);
          emitPostCallReload(b, L, ctx, insn, sCallee, true);
        } else {
          b.u8(OP.local_set); b.uleb(L.callStatus);
          if (sCallee.returnsX1) { b.u8(OP.local_set); b.uleb(L.tmp0); }
          b.u8(OP.local_set); b.uleb(L.callRes);
          b.u8(OP.local_get); b.uleb(L.callStatus);
          b.u8(OP.if_); b.u8(VOID);
          emitBailoutRet(
            b, L, ctx,
            () => { b.u8(OP.local_get); b.uleb(L.callRes); },
            () => { b.u8(OP.local_get); b.uleb(L.callStatus); }
          );
          b.u8(OP.end);
          b.u8(OP.local_get); b.uleb(L.callRes); setGpr(b, L, 0);
          if (sCallee.returnsX1) { b.u8(OP.local_get); b.uleb(L.tmp0); setGpr(b, L, 1); }
          emitPostCallReload(b, L, ctx, insn, sCallee, sCallee.returnsX1);
        }
      };

      const staticTarget = insn.staticBlrTarget ?? (ctx.constFnPtrRegs && ctx.constFnPtrRegs.get(insn.rn)) ?? null;
      if (L.regABI && staticTarget != null) {
        const sCallee = ctx.calleeMap.get(staticTarget);
        if (sCallee && sCallee.kind === "aot_fn" && sCallee.nativeSig) {
          emitDirectCalleeCall(sCallee);
          return;
        }
      }

      getGpr(b, L, insn.rn);
      b.u8(OP.local_set); b.uleb(L.bailPc);

      // Wave 18: Optional lightweight BLR target frequency profiling hook (`--profile-blr`)
      if (ctx.recordBlrIdx >= 0) {
        b.u8(OP.i64_const); b.sleb64(insn.pc);
        b.u8(OP.local_get); b.uleb(L.bailPc);
        if (ctx.elfBaseGlobalIdx >= 0 && ctx.isPie) {
          b.u8(OP.global_get); b.uleb(ctx.elfBaseGlobalIdx);
          b.u8(OP.i64_sub);
        }
        b.u8(OP.call); b.uleb(ctx.recordBlrIdx);
      }

      const emitDynamicBlrSlow = () => {
        if (ctx.lookupPcFuncIdx >= 0) {
          b.u8(OP.local_get); b.uleb(L.bailPc);
          if (ctx.elfBaseGlobalIdx >= 0 && ctx.isPie) {
            b.u8(OP.global_get); b.uleb(ctx.elfBaseGlobalIdx);
            b.u8(OP.i64_sub);
          }
          b.u8(OP.call); b.uleb(ctx.lookupPcFuncIdx);
          b.u8(OP.local_tee); b.uleb(L.itmp0);
          b.u8(OP.i32_const); b.sleb32(0);
          b.u8(OP.i32_ge_s);
          if (ctx.branchHints) ctx.branchHints.push({ off: b.bytes.length, taken: 1 });
          b.u8(OP.if_); b.u8(VOID);
          if (L.regABI) {
            emitPreCallSync(b, L, ctx, insn, null);
            for (let r = 0; r < 8; r++) getGpr(b, L, r);
            getGpr(b, L, 31, true);
            b.u8(OP.local_get); b.uleb(L.regsPtr);
            if (L.permBase >= 0) { b.u8(OP.local_get); b.uleb(L.permBase); }
            else { b.u8(OP.i32_const); b.sleb32(HW_PERM_BASE); }
            b.u8(OP.local_get); b.uleb(L.itmp0);
            if (ctx.useTypedFuncRefs) {
              b.u8(OP.table_get); b.uleb(0);
              b.u8(OP.call_ref); b.uleb(ctx.tblTypeIdx);
            } else {
              b.u8(OP.call_indirect); b.uleb(ctx.tblTypeIdx); b.uleb(0);
            }
            if (ctx.tblHasStatus) {
              b.u8(OP.local_set); b.uleb(L.callStatus);
              if (ctx.tblReturnsX1) { b.u8(OP.local_set); b.uleb(L.tmp0); }
              b.u8(OP.local_set); b.uleb(L.callRes);
              b.u8(OP.local_get); b.uleb(L.callStatus);
              b.u8(OP.if_); b.u8(VOID);
              emitBailoutRet(
                b, L, ctx,
                () => { b.u8(OP.local_get); b.uleb(L.callRes); },
                () => { b.u8(OP.local_get); b.uleb(L.callStatus); }
              );
              b.u8(OP.end);
              b.u8(OP.local_get); b.uleb(L.callRes);
              setGpr(b, L, 0);
              if (ctx.tblReturnsX1) {
                b.u8(OP.local_get); b.uleb(L.tmp0);
                setGpr(b, L, 1);
              }
            } else {
              if (ctx.tblReturnsX1) {
                setGpr(b, L, 1);
                setGpr(b, L, 0);
              } else {
                setGpr(b, L, 0);
              }
            }
            emitPostCallReload(b, L, ctx, insn, null, ctx.tblReturnsX1);
          } else {
            emitStoreKwRegs(b, L, 0xffffffff, L.usesFpRegs ? 0xffffffff : 0);
            b.u8(OP.local_get); b.uleb(L.regsPtr);
            b.u8(OP.local_get); b.uleb(L.permBase);
            b.u8(OP.local_get); b.uleb(L.itmp0);
            if (ctx.useTypedFuncRefs) {
              b.u8(OP.table_get); b.uleb(0);
              b.u8(OP.call_ref); b.uleb(ctx.tblTypeIdx);
            } else {
              b.u8(OP.call_indirect); b.uleb(ctx.tblTypeIdx); b.uleb(0);
            }
            b.u8(OP.local_set); b.uleb(L.callStatus);
            b.u8(OP.local_set); b.uleb(L.callRes);
            b.u8(OP.local_get); b.uleb(L.callStatus);
            b.u8(OP.if_); b.u8(VOID);
            emitBailoutRet(
              b, L, ctx,
              () => { b.u8(OP.local_get); b.uleb(L.callRes); },
              () => { b.u8(OP.local_get); b.uleb(L.callStatus); }
            );
            b.u8(OP.end);
            emitLoadKwRegs(b, L, 0xffffffff, L.usesFpRegs ? 0xffffffff : 0);
          }
          b.u8(OP.else_);
        }
        ctx.bailoutSites++;
        if (L.regABI && ctx.coldBlrDispatchIdx >= 0 && !ctx.canBailout) {
          emitPreCallSync(b, L, ctx, insn, null);
          b.u8(OP.local_get); b.uleb(L.bailPc);
          emitRelocConst(b, ctx, insn.pc + 4);
          for (let r = 0; r < 8; r++) getGpr(b, L, r);
          getGpr(b, L, 31, true);
          b.u8(OP.local_get); b.uleb(L.regsPtr);
          if (L.permBase >= 0) { b.u8(OP.local_get); b.uleb(L.permBase); }
          else { b.u8(OP.i32_const); b.sleb32(HW_PERM_BASE); }
          b.u8(OP.call); b.uleb(ctx.coldBlrDispatchIdx);
          setGpr(b, L, 1);
          setGpr(b, L, 0);
          emitPostCallReload(b, L, ctx, insn, null, true);
          if (ctx.lookupPcFuncIdx >= 0) {
            b.u8(OP.end);
          }
          return;
        }
        emitStoreKwRegs(b, L, ctx.flushGprMask, ctx.flushVecMask);
        b.u8(OP.local_get); b.uleb(L.regsPtr);
        emitRelocConst(b, ctx, insn.pc + 4);
        b.u8(OP.i64_store); emitMemArg(b, 3, KW_REGS_X_OFF + 30 * 8, 0);
        b.u8(OP.local_get); b.uleb(L.regsPtr);
        b.u8(OP.local_get); b.uleb(L.bailPc);
        b.u8(OP.i64_store); emitMemArg(b, 3, KW_REGS_PC_OFF, 0);
        if (ctx.hostHelpers && ctx.dispatchCallIdx >= 0) {
          b.u8(OP.local_get); b.uleb(L.bailPc);
          b.u8(OP.local_get); b.uleb(L.regsPtr);
          if (L.permBase >= 0) { b.u8(OP.local_get); b.uleb(L.permBase); }
          else { b.u8(OP.i32_const); b.sleb32(HW_PERM_BASE); }
          b.u8(OP.call); b.uleb(ctx.dispatchCallIdx);
          if (ctx.canBailout) {
            b.u8(OP.local_tee); b.uleb(L.callStatus);
            b.u8(OP.if_); b.u8(VOID);
            emitBailoutRet(
              b, L, ctx,
              () => { b.u8(OP.local_get); b.uleb(L.regsPtr); b.u8(OP.i64_load); emitMemArg(b, 3, KW_REGS_PC_OFF, 0); },
              () => { b.u8(OP.local_get); b.uleb(L.callStatus); }
            );
            b.u8(OP.end);
          } else {
            b.u8(OP.drop);
          }
          emitLoadKwRegs(b, L, 0x0007ffff, ctx.flushVecMask);
        } else {
          emitBailoutRet(
            b, L, ctx,
            () => { b.u8(OP.local_get); b.uleb(L.bailPc); },
            () => { b.u8(OP.i32_const); b.sleb32(BAILOUT_INDIRECT); }
          );
        }
        if (ctx.lookupPcFuncIdx >= 0) {
          b.u8(OP.end);
        }
      };

      // Wave 18: PGO Monomorphic / Bimorphic BLR Devirtualization (PIC Guard)!
      // Emits direct `call $hot_fn1` (and optional `else if call $hot_fn2`) unlocking Cranelift inlining!
      const picTargets = L.regABI && ctx.blrProfileMap ? ctx.blrProfileMap.get(insn.pc) : null;
      if (picTargets && picTargets.length > 0) {
        const c0 = ctx.calleeMap.get(picTargets[0]);
        if (c0 && c0.kind === "aot_fn" && c0.nativeSig) {
          b.u8(OP.local_get); b.uleb(L.bailPc);
          emitRelocConst(b, ctx, picTargets[0]);
          b.u8(OP.i64_eq);
          if (ctx.branchHints) ctx.branchHints.push({ off: b.bytes.length, taken: 1 });
          b.u8(OP.if_); b.u8(VOID);
          emitDirectCalleeCall(c0);
          b.u8(OP.else_);
          const c1 = picTargets.length >= 2 ? ctx.calleeMap.get(picTargets[1]) : null;
          if (c1 && c1.kind === "aot_fn" && c1.nativeSig) {
            b.u8(OP.local_get); b.uleb(L.bailPc);
            emitRelocConst(b, ctx, picTargets[1]);
            b.u8(OP.i64_eq);
            if (ctx.branchHints) ctx.branchHints.push({ off: b.bytes.length, taken: 1 });
            b.u8(OP.if_); b.u8(VOID);
            emitDirectCalleeCall(c1);
            b.u8(OP.else_);
            emitDynamicBlrSlow();
            b.u8(OP.end);
          } else {
            emitDynamicBlrSlow();
          }
          b.u8(OP.end);
          return;
        }
      }

      emitDynamicBlrSlow();
      return;
    }
  }

  // ---- Linux Syscall (SVC #imm) ----
  if (op === "svc") {
    if (ctx.abiVersion >= 2) {
      emitV2FallbackOrBailout(b, L, ctx, insn.pc, ctx.handleSvcIdx, BAILOUT_SVC, false);
      return;
    }
  }

  // ---- Fallback for ANY remaining rare instruction in v2 (DO NOT reject function!) ----
  if (ctx.abiVersion >= 2) {
    emitV2FallbackOrBailout(b, L, ctx, insn.pc, ctx.stepFallbackIdx, BAILOUT_UNLIFTED, true);
    return;
  }

  throw new Error(`Unsupported AArch64 op '${op}' (word=0x${insn.word.toString(16)}) at 0x${insn.pc.toString(16)}`);
}

// Emit branch condition (pushes i32: 1 if taken, 0 if not taken)
function emitBranchCond(b, L, last, ctx) {
  const fuseNzcv = ctx.mode !== "bb-emu";
  const spillNzcv = ctx.mode === "bb-emu";
  if (last.op === "bcond") {
    if (fuseNzcv && last.fusedFrom != null) {
      b.u8(OP.local_get); b.uleb(L.cmp);
    } else {
      emitEvalCondFromNzcv(b, L, last.cond, spillNzcv);
    }
  } else if (last.op === "cbz" || last.op === "cbnz") {
    if (last.is64) {
      getGpr(b, L, last.rt);
      if (last.op === "cbz") b.u8(OP.i64_eqz);
      else { b.u8(OP.i64_const); b.sleb64(0); b.u8(OP.i64_ne); }
    } else {
      getGpr32(b, L, last.rt);
      if (last.op === "cbz") b.u8(OP.i32_eqz);
      else { b.u8(OP.i32_const); b.sleb32(0); b.u8(OP.i32_ne); }
    }
  } else if (last.op === "tbz" || last.op === "tbnz") {
    getGpr(b, L, last.rt);
    b.u8(OP.i64_const); b.sleb64(1n << BigInt(last.imm));
    b.u8(OP.i64_and);
    if (last.op === "tbz") b.u8(OP.i64_eqz);
    else { b.u8(OP.i64_const); b.sleb64(0); b.u8(OP.i64_ne); }
  }
}

// Emit a standalone Wasm helper function mapping jump-table idx (i32) -> targetBbId (i32)
// using a real native Wasm `br_table`!
function emitJumpTableHelperBody(targetBbIds, defaultBbId) {
  const b = new ByteBuf();
  const uniqueBbs = [];
  const bbToCase = new Map();
  for (const tid of targetBbIds) {
    if (!bbToCase.has(tid)) {
      bbToCase.set(tid, uniqueBbs.length);
      uniqueBbs.push(tid);
    }
  }
  const m = uniqueBbs.length;
  // Open m + 1 nested blocks (default is outermost, depth m)
  // If m > 512, split by (idx >> 8) — in practice switch tables have <= 256 unique targets.
  for (let u = 0; u <= m; u++) {
    b.u8(OP.block); b.u8(VOID);
  }
  b.u8(OP.local_get); b.uleb(0); // idx
  b.u8(OP.br_table);
  b.uleb(targetBbIds.length);
  for (const tid of targetBbIds) b.uleb(bbToCase.get(tid));
  b.uleb(m); // default case
  for (let u = 0; u < m; u++) {
    b.u8(OP.end);
    b.u8(OP.i32_const); b.sleb32(uniqueBbs[u]);
    b.u8(OP.ret);
  }
  b.u8(OP.end); // default
  b.u8(OP.i32_const); b.sleb32(defaultBbId);
  b.u8(OP.end);

  const body = new ByteBuf();
  body.uleb(0); // 0 non-param locals
  body.raw(b.bytes);
  return body;
}

// Build O(1) power-of-2 open-addressed hash table bytes for private immutable `memory 2`
// Entry layout (16 bytes each): [0..8] = key (pc_rel + 1, 0 = empty), [8..12] = table_idx (i32), [12..16] = 0
function buildLookupHashTable(sortedEntries) {
  const n = sortedEntries.length;
  let log2Cap = 4; // min 16 slots
  while ((1 << log2Cap) < Math.max(16, n * 2 + 4)) log2Cap++;
  const cap = 1 << log2Cap;
  const mask = cap - 1;
  const shift = 32 - log2Cap;
  const buf = new Uint8Array(cap * 16);
  const dv = new DataView(buf.buffer);

  for (let i = 0; i < n; i++) {
    const addr = sortedEntries[i].addr;
    const key = BigInt(addr) + 1n;
    const h32 = Math.imul((addr >>> 2) | 0, 0x9e3779b1 | 0) >>> 0;
    let slot = h32 >>> shift;
    while (dv.getBigUint64(slot * 16, true) !== 0n) {
      slot = (slot + 1) & mask;
    }
    dv.setBigUint64(slot * 16, key, true);
    dv.setInt32(slot * 16 + 8, i, true);
  }
  const pages = Math.max(1, Math.ceil((cap * 16) / 65536));
  return { buf, cap, mask, shift, pages };
}

// Emit O(1) hash-table Wasm function `$lookup_pc(pc_rel: i64) -> i32` reading private hash memory (`hashMemIdx`)!
function emitLookupPcHashBody(hashInfo, hashMemIdx = 2) {
  const b = new ByteBuf();
  // param 0 = pc_rel (i64)
  // local 1 = key (i64), local 2 = slot (i32), local 3 = off (i32), local 4 = cur (i64)
  const P_PC = 0, L_KEY = 1, L_SLOT = 2, L_OFF = 3, L_CUR = 4;

  // key = pc_rel + 1
  b.u8(OP.local_get); b.uleb(P_PC);
  b.u8(OP.i64_const); b.sleb64(1);
  b.u8(OP.i64_add);
  b.u8(OP.local_set); b.uleb(L_KEY);

  // slot = ((i32.wrap_i64(pc_rel) >>> 2) * 0x9e3779b1) >>> shift
  b.u8(OP.local_get); b.uleb(P_PC);
  b.u8(OP.i32_wrap_i64);
  b.u8(OP.i32_const); b.sleb32(2);
  b.u8(OP.i32_shr_u);
  b.u8(OP.i32_const); b.sleb32(0x9e3779b1 | 0);
  b.u8(OP.i32_mul);
  b.u8(OP.i32_const); b.sleb32(hashInfo.shift);
  b.u8(OP.i32_shr_u);
  b.u8(OP.local_set); b.uleb(L_SLOT);

  b.u8(OP.loop); b.u8(VOID);
    // off = slot << 4
    b.u8(OP.local_get); b.uleb(L_SLOT);
    b.u8(OP.i32_const); b.sleb32(4);
    b.u8(OP.i32_shl);
    b.u8(OP.local_tee); b.uleb(L_OFF);
    // cur = i64.load hashMemIdx (off)
    b.u8(OP.i64_load); emitMemArg(b, 3, 0, hashMemIdx);
    b.u8(OP.local_tee); b.uleb(L_CUR);
    b.u8(OP.local_get); b.uleb(L_KEY);
    b.u8(OP.i64_eq);
    b.u8(OP.if_); b.u8(VOID);
      b.u8(OP.local_get); b.uleb(L_OFF);
      b.u8(OP.i32_load); emitMemArg(b, 2, 8, hashMemIdx);
      b.u8(OP.ret);
    b.u8(OP.end);
    b.u8(OP.local_get); b.uleb(L_CUR);
    b.u8(OP.i64_eqz);
    b.u8(OP.if_); b.u8(VOID);
      b.u8(OP.i32_const); b.sleb32(-1);
      b.u8(OP.ret);
    b.u8(OP.end);
    b.u8(OP.local_get); b.uleb(L_SLOT);
    b.u8(OP.i32_const); b.sleb32(1);
    b.u8(OP.i32_add);
    b.u8(OP.i32_const); b.sleb32(hashInfo.mask);
    b.u8(OP.i32_and);
    b.u8(OP.local_set); b.uleb(L_SLOT);
    b.u8(OP.br); b.uleb(0);
  b.u8(OP.end);

  b.u8(OP.i32_const); b.sleb32(-1);
  b.u8(OP.end);

  const body = new ByteBuf();
  body.uleb(3);
  body.uleb(1); body.u8(I64); // L_KEY
  body.uleb(2); body.u8(I32); // L_SLOT, L_OFF
  body.uleb(1); body.u8(I64); // L_CUR
  body.raw(b.bytes);
  return body;
}

// Conservative exact check: could `emitInsn` emit `step_fallback` or `handle_svc` for this instruction?
function insnMayBailoutLocally(insn) {
  const op = insn.op;
  if (op === "svc" || op === "brk" || op === "hlt" || op === "unknown" || op === "simd_other" || op === "simd_3same" || op === "simd_2misc" ||
      op === "dp1src" || op === "dp2src" || op === "dp3src" || op === "fp1src" || op === "fp2src") {
    return true;
  }
  if (op === "mrs" || op === "msr") {
    return insn.imm !== 0x5e82 && insn.imm !== 0x5a10 && insn.imm !== 0x5a20 && insn.imm !== 0x5a21;
  }
  if (op === "simd_movi") {
    const { Q, op_m, cmode } = insn.vec;
    if (op_m === 1 && cmode === 0xe) return false;
    if (op_m === 0 && cmode === 0xe) return false;
    if ((cmode & 1) === 0 && cmode <= 6) return false;
    if (cmode === 8 || cmode === 10 || cmode === 12 || cmode === 13) return false;
    if (cmode === 0xf && ((op_m === 1 && Q === 1) || op_m === 0)) return false;
    return true;
  }
  if (op === "simd_mul" || op === "simd_mla" || op === "simd_mls") {
    return insn.vec.size !== 1 && insn.vec.size !== 2;
  }
  if (op === "simd_cmgt" || op === "simd_cmge" || op === "simd_cmhi" || op === "simd_cmhs" ||
      op === "simd_smax" || op === "simd_smin" || op === "simd_umax" || op === "simd_umin") {
    return insn.vec.size > 2;
  }
  if (op === "simd_ushl" || op === "simd_sshl") {
    return insn.vec.size !== 2 && insn.vec.size !== 3;
  }
  if (op === "simd_scvtf" || op === "simd_ucvtf" || op === "simd_fcvtzs" || op === "simd_fcvtzu") {
    return (insn.vec.size & 1) === 1 && insn.vec.Q === 0;
  }
  if (op === "simd_umaxv" || op === "simd_uminv" || op === "simd_smaxv" || op === "simd_sminv") {
    return insn.vec.elemBytes > 4;
  }
  if (op === "simd_addv" || op === "simd_uaddlv") {
    return insn.vec.elemBytes > 4;
  }
  return false;
}

// Emit thin exported wrapper: Type 0 (x0..x7, sp, regsPtr, permBase) -> (val_or_pc, status)
// Checks $g_seg_valid ONCE at host->Wasm entry, forwards exact native params to $fn_int!
function emitExportWrapperBody(fnInfo, fnAddr, segValidGlobalIdx, elfBaseGlobalIdx, isPie) {
  const b = new ByteBuf();
  // params: 0..7 = x0..x7, 8 = sp, 9 = regsPtr, 10 = permBase
  const P_SP = 8, P_REGS = 9, P_PERM = 10;
  const L_RES = 11, L_X1 = 12, L_STAT = 13;

  // SMC witness guard ($g_seg_valid) ONCE at module entry!
  let smcIfOff = -1;
  if (segValidGlobalIdx >= 0) {
    b.u8(OP.global_get); b.uleb(segValidGlobalIdx);
    b.u8(OP.i32_eqz);
    smcIfOff = b.bytes.length;
    b.u8(OP.if_); b.u8(VOID);
    for (let r = 0; r < 8; r++) {
      b.u8(OP.local_get); b.uleb(P_REGS);
      b.u8(OP.local_get); b.uleb(r);
      b.u8(OP.i64_store); emitMemArg(b, 3, KW_REGS_X_OFF + r * 8, 0);
    }
    b.u8(OP.local_get); b.uleb(P_REGS);
    b.u8(OP.local_get); b.uleb(P_SP);
    b.u8(OP.i64_store); emitMemArg(b, 3, KW_REGS_SP_OFF, 0);
    b.u8(OP.local_get); b.uleb(P_REGS);
    b.u8(OP.i64_const); b.sleb64(fnAddr);
    if (elfBaseGlobalIdx >= 0 && isPie) {
      b.u8(OP.global_get); b.uleb(elfBaseGlobalIdx);
      b.u8(OP.i64_add);
    }
    b.u8(OP.local_tee); b.uleb(L_RES);
    b.u8(OP.i64_store); emitMemArg(b, 3, KW_REGS_PC_OFF, 0);
    b.u8(OP.local_get); b.uleb(L_RES);
    b.u8(OP.i32_const); b.sleb32(BAILOUT_SMC);
    b.u8(OP.ret);
    b.u8(OP.end);
  }

  // Forward exact native params to $fn_int
  for (let r = 0; r <= 7; r++) {
    if (fnInfo.inGprMask & (1 << r)) { b.u8(OP.local_get); b.uleb(r); }
  }
  if (fnInfo.inGprMask & (1 << 8)) {
    b.u8(OP.local_get); b.uleb(P_REGS);
    b.u8(OP.i64_load); emitMemArg(b, 3, KW_REGS_X_OFF + 8 * 8, 0);
  }
  if (fnInfo.needsSp) { b.u8(OP.local_get); b.uleb(P_SP); }
  if (fnInfo.needsRegsPtr) { b.u8(OP.local_get); b.uleb(P_REGS); }
  if (fnInfo.needsPermBase) { b.u8(OP.local_get); b.uleb(P_PERM); }
  b.u8(OP.call); b.uleb(fnInfo.wasmFuncIdx);

  if (!fnInfo.canBailout) {
    if (fnInfo.returnsX1) {
      b.u8(OP.local_set); b.uleb(L_X1);
      b.u8(OP.local_set); b.uleb(L_RES);
      b.u8(OP.local_get); b.uleb(P_REGS);
      b.u8(OP.local_get); b.uleb(L_X1);
      b.u8(OP.i64_store); emitMemArg(b, 3, KW_REGS_X_OFF + 8, 0);
      b.u8(OP.local_get); b.uleb(L_RES);
    }
    b.u8(OP.i32_const); b.sleb32(BAILOUT_OK);
  } else if (fnInfo.returnsX1) {
    b.u8(OP.local_set); b.uleb(L_STAT);
    b.u8(OP.local_set); b.uleb(L_X1);
    b.u8(OP.local_set); b.uleb(L_RES);
    b.u8(OP.local_get); b.uleb(L_STAT);
    b.u8(OP.i32_eqz);
    b.u8(OP.if_); b.u8(VOID);
      b.u8(OP.local_get); b.uleb(P_REGS);
      b.u8(OP.local_get); b.uleb(L_X1);
      b.u8(OP.i64_store); emitMemArg(b, 3, KW_REGS_X_OFF + 8, 0);
    b.u8(OP.end);
    b.u8(OP.local_get); b.uleb(L_RES);
    b.u8(OP.local_get); b.uleb(L_STAT);
  }
  b.u8(OP.end);

  const body = new ByteBuf();
  body.uleb(2);
  body.uleb(2); body.u8(I64); // L_RES, L_X1
  body.uleb(1); body.u8(I32); // L_STAT
  const hdrLen = body.bytes.length;
  body.raw(b.bytes);
  if (smcIfOff >= 0) {
    body.branchHints = [{ off: hdrLen + smcIfOff, taken: 0 }];
  }
  return body;
}

// Emit compact BLR `table 0` adapter: (x0..x7, sp, regsPtr, permBase) -> (x0, x1[, status])
// NO $g_seg_valid check inside (already checked at module entry!), returns (x0, x1[, status]) directly in registers!
function emitTableAdapterBody(fnInfo, tblHasStatus = true) {
  const b = new ByteBuf();
  const P_SP = 8, P_REGS = 9, P_PERM = 10;
  const L_RES = 11, L_STAT = 12;

  for (let r = 0; r <= 7; r++) {
    if (fnInfo.inGprMask & (1 << r)) { b.u8(OP.local_get); b.uleb(r); }
  }
  if (fnInfo.inGprMask & (1 << 8)) {
    b.u8(OP.local_get); b.uleb(P_REGS);
    b.u8(OP.i64_load); emitMemArg(b, 3, KW_REGS_X_OFF + 8 * 8, 0);
  }
  if (fnInfo.needsSp) { b.u8(OP.local_get); b.uleb(P_SP); }
  if (fnInfo.needsRegsPtr) { b.u8(OP.local_get); b.uleb(P_REGS); }
  if (fnInfo.needsPermBase) { b.u8(OP.local_get); b.uleb(P_PERM); }

  if (!tblHasStatus) {
    if (fnInfo.returnsX1) {
      b.u8(OP.return_call); b.uleb(fnInfo.wasmFuncIdx);
    } else {
      b.u8(OP.call); b.uleb(fnInfo.wasmFuncIdx);
      b.u8(OP.i64_const); b.sleb64(0);
    }
  } else if (fnInfo.canBailout && fnInfo.returnsX1) {
    // Exact result match (i64, i64, i32) -> native tail-call `return_call`!
    b.u8(OP.return_call); b.uleb(fnInfo.wasmFuncIdx);
  } else {
    b.u8(OP.call); b.uleb(fnInfo.wasmFuncIdx);
    if (!fnInfo.canBailout) {
      if (!fnInfo.returnsX1) { b.u8(OP.i64_const); b.sleb64(0); }
      b.u8(OP.i32_const); b.sleb32(BAILOUT_OK);
    } else {
      // Returned (x0, status) -> insert x1 = 0
      b.u8(OP.local_set); b.uleb(L_STAT);
      b.u8(OP.local_set); b.uleb(L_RES);
      b.u8(OP.local_get); b.uleb(L_RES);
      b.u8(OP.i64_const); b.sleb64(0);
      b.u8(OP.local_get); b.uleb(L_STAT);
    }
  }
  b.u8(OP.end);

  const body = new ByteBuf();
  if (!tblHasStatus) {
    body.uleb(0);
  } else {
    body.uleb(2);
    body.uleb(1); body.u8(I64);
    body.uleb(1); body.u8(I32);
  }
  body.raw(b.bytes);
  return body;
}

// Build a verified RPO + Loop-Contiguous Wasm Stackifier plan for reducible functions.
// Returns null if irreducible, overlapping loops, or nesting depth > 350 (falls back cleanly to dispatcher).
function buildStackifierPlan(blocks, loops, diamonds, ifConvertedBbs, outlinePlan = null) {
  const n = blocks.length;
  if (n <= 1) return null;

  const skippedBb = (i) => ifConvertedBbs.has(i) || Boolean(outlinePlan && outlinePlan.bodyBbs.has(i));
  const effSuccs = new Array(n);
  for (let i = 0; i < n; i++) {
    if (skippedBb(i)) { effSuccs[i] = []; continue; }
    const outReg = outlinePlan ? outlinePlan.byRoot.get(i) : null;
    if (outReg) {
      effSuccs[i] = outReg.exits.filter((s) => !skippedBb(s));
      continue;
    }
    const dm = diamonds.get(i);
    if (dm) effSuccs[i] = [dm.mergeBbId];
    else effSuccs[i] = blocks[i].succs.filter((s) => !skippedBb(s));
  }

  // Merge natural loops by header and compute loop nesting depth per block
  const loopBodyByHeader = new Map();
  const blockLoopDepth = new Int32Array(n);
  for (const l of loops) {
    if (skippedBb(l.header)) continue;
    let set = loopBodyByHeader.get(l.header);
    if (!set) { set = new Set(); loopBodyByHeader.set(l.header, set); }
    for (const b of l.body) {
      if (!skippedBb(b)) set.add(b);
    }
  }
  for (const set of loopBodyByHeader.values()) {
    for (const b of set) blockLoopDepth[b]++;
  }

  // Wave 18: Try Exact Kahn Loop-Contiguous Topological Order FIRST (100% exact for ALL reducible CFGs,
  // eliminating fake overlaps/multi-entry cycles from DFS interleaving sibling loops & merge blocks!).
  // Falls back cleanly to DFS RPO if the CFG contains a genuine irreducible cycle.
  const buildKahnOrder = () => {
    const reach = new Uint8Array(n);
    const rq = [0];
    reach[0] = 1;
    let reachCnt = 1;
    while (rq.length > 0) {
      const u = rq.pop();
      for (const v of effSuccs[u]) {
        if (!reach[v]) { reach[v] = 1; reachCnt++; rq.push(v); }
      }
    }
    const validLoops = [];
    const backedges = new Set();
    for (const l of loops) {
      if (skippedBb(l.header) || !reach[l.header]) continue;
      const bodySet = new Set();
      for (const b of l.body) if (!skippedBb(b) && reach[b]) bodySet.add(b);
      if (bodySet.size === 0) continue;
      validLoops.push({ header: l.header, bodySet, size: bodySet.size });
      for (const latch of l.latches) {
        if (!skippedBb(latch) && reach[latch] && effSuccs[latch].includes(l.header)) {
          backedges.add(`${latch}_${l.header}`);
        }
      }
    }
    const indeg = new Int32Array(n);
    for (let u = 0; u < n; u++) {
      if (!reach[u]) continue;
      for (const v of effSuccs[u]) {
        if (!reach[v] || backedges.has(`${u}_${v}`)) continue;
        indeg[v]++;
      }
    }
    const ready = [];
    for (let b = 0; b < n; b++) if (reach[b] && indeg[b] === 0) ready.push(b);
    const kOrder = [];
    const placed = new Uint8Array(n);
    const activeLoopStack = [];
    const remInLoop = new Map();
    const loopsByMember = Array.from({ length: n }, () => []);
    const loopsByHeader = new Map();
    for (const lp of validLoops) {
      remInLoop.set(lp, lp.size);
      for (const b of lp.bodySet) loopsByMember[b].push(lp);
      let hl = loopsByHeader.get(lp.header);
      if (!hl) { hl = []; loopsByHeader.set(lp.header, hl); }
      hl.push(lp);
    }
    for (const hl of loopsByHeader.values()) hl.sort((x, y) => y.size - x.size);

    while (kOrder.length < reachCnt) {
      while (activeLoopStack.length > 0 && remInLoop.get(activeLoopStack[activeLoopStack.length - 1]) === 0) {
        activeLoopStack.pop();
      }
      if (ready.length === 0) return null; // Irreducible cycle
      const curLp = activeLoopStack.length > 0 ? activeLoopStack[activeLoopStack.length - 1] : null;
      const prevBb = kOrder.length > 0 ? kOrder[kOrder.length - 1] : -1;
      let pickIdx = 0;
      let bestScore = -1e12;
      for (let i = 0; i < ready.length; i++) {
        const b = ready[i];
        const inCur = curLp ? (curLp.bodySet.has(b) ? 10_000_000 : 0) : 0;
        const isFall = b === prevBb + 1 ? 500_000 : 0;
        const score = inCur + isFall + blockLoopDepth[b] * 1000 - b;
        if (score > bestScore) { bestScore = score; pickIdx = i; }
      }
      const u = ready.splice(pickIdx, 1)[0];
      placed[u] = 1;
      kOrder.push(u);
      for (const lp of loopsByMember[u]) remInLoop.set(lp, remInLoop.get(lp) - 1);
      const hl = loopsByHeader.get(u);
      if (hl) for (const lp of hl) activeLoopStack.push(lp);
      for (const v of effSuccs[u]) {
        if (!reach[v] || placed[v] || backedges.has(`${u}_${v}`)) continue;
        indeg[v]--;
        if (indeg[v] === 0) ready.push(v);
      }
    }
    return kOrder;
  };

  let order = loops.length > 0 ? buildKahnOrder() : null;
  if (!order) {
    // Fallback: Loop-contiguous Reverse Postorder DFS
    const visited = new Uint8Array(n);
    const postOrder = [];
    const stack = [[0, 0, null]];
    visited[0] = 1;

    const getOrderedChildren = (u) => {
      const ch = effSuccs[u];
      if (ch.length <= 1) return ch;
      const uDepth = blockLoopDepth[u];
      const uLoop = loopBodyByHeader.get(u) || null;
      return [...ch].sort((a, b) => {
        const aIn = (uLoop ? (uLoop.has(a) ? 1 : 0) : (blockLoopDepth[a] >= uDepth ? 1 : 0));
        const bIn = (uLoop ? (uLoop.has(b) ? 1 : 0) : (blockLoopDepth[b] >= uDepth ? 1 : 0));
        if (aIn !== bIn) return aIn - bIn;
        const aFall = a === u + 1 ? 1 : 0;
        const bFall = b === u + 1 ? 1 : 0;
        if (aFall !== bFall) return aFall - bFall;
        return b - a;
      });
    };

    while (stack.length > 0) {
      const frame = stack[stack.length - 1];
      const u = frame[0];
      if (frame[2] === null) frame[2] = getOrderedChildren(u);
      const ch = frame[2];
      if (frame[1] < ch.length) {
        const v = ch[frame[1]++];
        if (!visited[v]) {
          visited[v] = 1;
          stack.push([v, 0, null]);
        }
      } else {
        stack.pop();
        postOrder.push(u);
      }
    }

    order = postOrder.reverse();
  }
  const m = order.length;
  if (m === 0 || order[0] !== 0) return null;
  const pos = new Map();
  for (let p = 0; p < m; p++) pos.set(order[p], p);

  // Identify active loop spans [startPos .. endPos] for every backedge u -> h (pos[h] <= pos[u])
  const loopEndByStart = new Map(); // startPos -> maxEndPos
  for (let p = 0; p < m; p++) {
    const u = order[p];
    for (const v of effSuccs[u]) {
      const q = pos.get(v);
      if (q === undefined) continue;
      if (q <= p) {
        const prev = loopEndByStart.get(q);
        if (prev === undefined || p > prev) loopEndByStart.set(q, p);
      }
    }
  }

  // Expand each loop span to include all loop-body blocks if natural loop had nested exits,
  // and verify EVERY pair of loops is properly nested (disjoint or strictly nested) AND single-entry!
  const activeLoops = [...loopEndByStart.entries()]
    .map(([start, end]) => ({ start, end }))
    .sort((a, b) => a.start - b.start || b.end - a.end);

  // Check pairwise loop nesting (no partial overlap: a.start < b.start <= a.end < b.end)
  for (let i = 0; i < activeLoops.length; i++) {
    for (let j = i + 1; j < activeLoops.length; j++) {
      const a = activeLoops[i], b = activeLoops[j];
      if (a.start < b.start && b.start <= a.end && a.end < b.end) {
        return null; // Overlapping / irreducible loops -> fallback cleanly
      }
    }
  }

  // Verify single-entry property: no edge from outside [L.start, L.end] into (L.start, L.end]!
  for (let p = 0; p < m; p++) {
    const u = order[p];
    for (const v of effSuccs[u]) {
      const q = pos.get(v);
      if (q === undefined) continue;
      for (const L of activeLoops) {
        const pIn = p >= L.start && p <= L.end;
        if (!pIn && q > L.start && q <= L.end) {
          return null; // Multi-entry loop (irreducible) -> fallback cleanly
        }
      }
    }
  }

  // Collect forward targets requiring a `block` ending at `q`
  const blockOpenByClose = new Map(); // closePos -> minOpenPos
  const needBlock = (srcPos, dstPos) => {
    if (dstPos <= srcPos) return;
    const prev = blockOpenByClose.get(dstPos);
    if (prev === undefined || srcPos < prev) blockOpenByClose.set(dstPos, srcPos);
  };

  for (let p = 0; p < m; p++) {
    const u = order[p];
    const bb = blocks[u];
    const outReg = outlinePlan ? outlinePlan.byRoot.get(u) : null;
    if (outReg) {
      if (outReg.exits.length === 1) {
        const q = pos.get(outReg.exits[0]);
        if (q !== undefined && q > p + 1) needBlock(p, q);
      } else if (outReg.exits.length > 1) {
        // Multi-exit stub uses `if` (extraDepth = 1) for exits 0..M-2, so even q == p+1 needs a block!
        for (let e = 0; e < outReg.exits.length; e++) {
          const q = pos.get(outReg.exits[e]);
          if (q !== undefined && (q > p + 1 || (e < outReg.exits.length - 1 && q === p + 1))) needBlock(p, q);
        }
      }
      continue;
    }
    const dm = diamonds.get(u);
    if (dm) {
      const q = pos.get(dm.mergeBbId);
      if (q !== undefined && q > p + 1) needBlock(p, q);
      continue;
    }
    const last = bb.insns[bb.insns.length - 1];
    const hasTerm = last && (last.flow === "b" || last.flow === "bcond" || last.flow === "cbz" || last.flow === "tbz" || last.flow === "ret" || last.flow === "br");
    const fallOrig = bb.fallSucc !== undefined ? bb.fallSucc : (u + 1 < n ? u + 1 : -1);
    if (!hasTerm) {
      const q = fallOrig >= 0 ? pos.get(fallOrig) : undefined;
      if (q !== undefined && q > p + 1) needBlock(p, q);
    } else if (last.flow === "b") {
      const succs = effSuccs[u];
      if (succs.length === 1) {
        const q = pos.get(succs[0]);
        if (q !== undefined && q > p + 1) needBlock(p, q);
      }
    } else if (last.flow === "br" && bb.jumpTable) {
      const jt = bb.jumpTable;
      const guarded = jt.needsTableGuard || jt.kind === "ptr_table";
      for (const tid of jt.targetBbIds) {
        const q = pos.get(tid);
        if (q !== undefined && (q > p + 1 || (guarded && q === p + 1))) needBlock(p, q);
      }
      if (jt.defaultBbId >= 0) {
        const q = pos.get(jt.defaultBbId);
        if (q !== undefined && (q > p + 1 || (guarded && q === p + 1))) needBlock(p, q);
      }
    } else if (last.flow === "bcond" || last.flow === "cbz" || last.flow === "tbz") {
      // If either arm goes to an external tail call or ret (missing from pos), the other arm is emitted inside `if/else` (extraDepth = 1) -> needs block even if q == p + 1!
      const succs = effSuccs[u];
      const bothInternal = succs.length === 2 || (succs.length === 1 && fallOrig >= 0 && pos.has(fallOrig) && blocks[u].succs.includes(fallOrig) && bb.insns[bb.insns.length - 1].target === blocks[succs[0]].startPc);
      for (const s of succs) {
        const q = pos.get(s);
        if (q === undefined) continue;
        if (q > p + 1 || (!bothInternal && q === p + 1)) needBlock(p, q);
      }
    }
  }

  const activeBlocks = [...blockOpenByClose.entries()]
    .map(([close, open]) => ({ open, close }))
    .sort((a, b) => a.close - b.close);

  // Fixed-point interval widening to guarantee 100% proper nesting with all loops & other blocks!
  let changed = true;
  let guard = 0;
  while (changed && guard < 128) {
    changed = false;
    guard++;
    for (const B of activeBlocks) {
      for (const L of activeLoops) {
        // If B opens strictly inside L and closes after L, widen B.open to L.start (so B encloses L)
        if (L.start < B.open && B.open <= L.end && B.close > L.end) {
          B.open = L.start;
          changed = true;
        }
        // If B opens before L and closes strictly inside L (impossible if single-entry) -> abort safely
        if (B.open < L.start && L.start < B.close && B.close <= L.end) {
          return null;
        }
      }
    }
    for (let i = 0; i < activeBlocks.length; i++) {
      const A = activeBlocks[i];
      for (let j = i + 1; j < activeBlocks.length; j++) {
        const B = activeBlocks[j];
        if (A.open < B.open && B.open < A.close && A.close < B.close) {
          B.open = A.open;
          changed = true;
        }
      }
    }
  }
  if (changed) return null;

  // Organize opening and closing events per RPO position
  const openAt = new Array(m).fill(null);
  const closeBlocksAt = new Array(m).fill(null);
  const closeLoopsAt = new Array(m).fill(null);

  for (const B of activeBlocks) {
    if (!openAt[B.open]) openAt[B.open] = [];
    openAt[B.open].push({ kind: "block", targetPos: B.close, effClose: B.close, id: B });
    if (!closeBlocksAt[B.close]) closeBlocksAt[B.close] = [];
    closeBlocksAt[B.close].push(B);
  }
  for (const L of activeLoops) {
    if (!openAt[L.start]) openAt[L.start] = [];
    openAt[L.start].push({ kind: "loop", targetPos: L.start, effClose: L.end + 0.5, id: L });
    if (!closeLoopsAt[L.end]) closeLoopsAt[L.end] = [];
    closeLoopsAt[L.end].push(L);
  }

  for (let p = 0; p < m; p++) {
    if (openAt[p]) {
      // Outermost opens FIRST -> descending effClose!
      openAt[p].sort((a, b) => b.effClose - a.effClose);
    }
    if (closeBlocksAt[p]) {
      // Innermost closes FIRST -> descending open!
      closeBlocksAt[p].sort((a, b) => b.open - a.open);
    }
    if (closeLoopsAt[p]) {
      // Innermost closes FIRST -> descending start!
      closeLoopsAt[p].sort((a, b) => b.start - a.start);
    }
  }

  // Exact LIFO dry-run verification + maxDepth <= 350 guard!
  const dryStack = [];
  let maxDepth = 0;
  for (let p = 0; p < m; p++) {
    if (closeBlocksAt[p]) {
      for (const B of closeBlocksAt[p]) {
        const top = dryStack.pop();
        if (!top || top.id !== B) return null;
      }
    }
    if (openAt[p]) {
      for (const ev of openAt[p]) {
        dryStack.push(ev);
        if (dryStack.length > maxDepth) maxDepth = dryStack.length;
        if (maxDepth > 450) return null;
      }
    }
    if (closeLoopsAt[p]) {
      for (const L of closeLoopsAt[p]) {
        const top = dryStack.pop();
        if (!top || top.id !== L) return null;
      }
    }
  }
  if (dryStack.length !== 0) return null;

  return { order, pos, openAt, closeBlocksAt, closeLoopsAt, maxDepth };
}

// Build a verified Sparse 1-Level Dispatcher plan for giant unstackified functions (`n > 256`).
// Only BBs targeted by backedges, jump tables, or cross-segment forward edges become outer segments;
// all forward edges (even cross-segment!) compile to direct `br`/`br_if` or 0-insn fallthrough,
// eliminating the 2nd-level `br_table` (`L.bb >>> 6` / `L.bb & 63`) completely!
function buildSparseDispatchPlan(analysis, outlinePlan = null) {
  const blocks = analysis.blocks;
  const n = blocks.length;
  if (n <= 256) return null;
  const skipped = (b) => Boolean(outlinePlan && outlinePlan.bodyBbs.has(b));
  const succsOf = (i) => {
    if (skipped(i)) return [];
    const r = outlinePlan ? outlinePlan.byRoot.get(i) : null;
    return r ? r.exits : blocks[i].succs;
  };
  const targets = new Set([0]);
  for (const jt of analysis.jumpTables || []) {
    for (const t of jt.targetBbIds) if (!skipped(t)) targets.add(t);
    if (jt.defaultBbId >= 0 && !skipped(jt.defaultBbId)) targets.add(jt.defaultBbId);
  }
  for (let i = 0; i < n; i++) {
    for (const s of succsOf(i)) {
      if (s <= i && !skipped(s)) targets.add(s);
    }
  }
  let changed = true;
  let guard = 0;
  while (changed && guard < 32) {
    changed = false;
    guard++;
    const sorted = [...targets].sort((a, b) => a - b);
    const segOf = new Int32Array(n);
    for (let k = 0; k < sorted.length; k++) {
      const end = k + 1 < sorted.length ? sorted[k + 1] : n;
      for (let b = sorted[k]; b < end; b++) segOf[b] = k;
    }
    for (let i = 0; i < n; i++) {
      for (const s of succsOf(i)) {
        if (s > i && !skipped(s) && segOf[s] !== segOf[i] && !targets.has(s)) {
          targets.add(s);
          changed = true;
        }
      }
    }
  }
  const segStarts = [...targets].sort((a, b) => a - b);
  const segIdByBb = new Int32Array(n).fill(-1);
  let maxSeg = 0;
  for (let k = 0; k < segStarts.length; k++) {
    segIdByBb[segStarts[k]] = k;
    const end = k + 1 < segStarts.length ? segStarts[k + 1] : n;
    let activeCnt = 0;
    for (let b = segStarts[k]; b < end; b++) if (!skipped(b)) activeCnt++;
    if (activeCnt > maxSeg) maxSeg = activeCnt;
  }
  if (segStarts.length + maxSeg > 1250) return null;
  return { segStarts, segIdByBb, maxSeg };
}

// Emit a complete Wasm function body for an analyzed AArch64 function
function emitFunctionBody(analysis, mode, calleeMap, modCtx, fnInfo = null) {
  const abiVersion = modCtx.abiVersion;
  const regABI = mode === "whole-fn-abi" || mode === "whole-fn-hoist";
  const hwMemDirect = Boolean(modCtx.hwMemDirect);
  const enableHoist = !hwMemDirect && mode === "whole-fn-hoist";
  const useStructuredLoops = mode !== "bb-emu";
  const unifiedVec = Boolean(analysis.abi.unifiedVec);
  const usesFpRegs = Boolean(analysis.abi.usesFpRegs);
  const nativeSig = Boolean(fnInfo && fnInfo.nativeSig);
  const enableSroa = Boolean(fnInfo && fnInfo.enableSroa);
  const enableNonLeafSroa = Boolean(fnInfo && fnInfo.enableNonLeafSroa);
  const deadSpAdjust = Boolean(fnInfo && fnInfo.deadSpAdjust);
  const canBailout = fnInfo ? Boolean(fnInfo.canBailout) : (abiVersion >= 2);
  const returnsX1 = fnInfo ? Boolean(fnInfo.returnsX1) : false;
  const returnsX23 = fnInfo ? Boolean(fnInfo.returnsX23) : false;

  const activeSroaSlots = enableSroa && analysis.sroa
    ? analysis.sroa.promotedSlots.filter((sl) => !sl.requiresNoStackArgCallees || enableNonLeafSroa)
    : null;

  const L = makeLocalMap(regABI, unifiedVec, usesFpRegs, nativeSig ? fnInfo : null, activeSroaSlots);
  const b = new ByteBuf();

  const insnByIdx = new Map();
  for (const insn of analysis.insns) insnByIdx.set(insn.idx, insn);

  // Detect umaxv + fmov w, s + cbz/cbnz peephole (exact v128.any_true)
  const umaxvAnyTrueSet = new Set();
  for (const bb of analysis.blocks) {
    for (let i = 0; i + 2 < bb.insns.length; i++) {
      const a = bb.insns[i];
      const m = bb.insns[i + 1];
      const c = bb.insns[i + 2];
      if (
        a.op === "simd_umaxv" &&
        m.op === "fmov_to_gpr" && !m.is64 && m.rn === a.rd &&
        (c.op === "cbz" || c.op === "cbnz") && !c.is64 && c.rt === m.rd
      ) {
        umaxvAnyTrueSet.add(a.idx);
      }
    }
  }

  // Register liveness masks for v2 entry/exit/bailout sync
  const lv = analysis.liveness || {
    liveInGprs: 0xffffffff,
    defGprs: 0xffffffff,
    usedGprs: 0xffffffff,
    liveInVecs: 0xffffffff,
    defVecs: 0xffffffff,
    usedVecs: 0xffffffff,
  };
  const constParamMask = (fnInfo && fnInfo.constParamMask) ? (fnInfo.constParamMask >>> 0) : 0;
  const paramGprMask = nativeSig ? ((fnInfo.inGprMask | constParamMask | (fnInfo.needsSp ? 0x80000000 : 0)) >>> 0) : 0x800000ff;
  const elidedCsGpr = enableSroa && analysis.sroa ? (analysis.sroa.elidedCalleeGprMask >>> 0) : 0;
  const elidedCsVec = enableSroa && analysis.sroa ? (analysis.sroa.elidedCalleeVecMask >>> 0) : 0;
  const hasUnresolvedBr = (analysis.stats.unresolvedIndirectBranches || 0) > 0;
  const opaqueGpr = (!canBailout && !hasUnresolvedBr && !(fnInfo && (fnInfo.hasLocalStepFallback || fnInfo.callsSetjmp))) ? ((lv.opaqueCalleeGprMask ?? 0) >>> 0) : 0;
  const opaqueVec = (!canBailout && !hasUnresolvedBr && !(fnInfo && (fnInfo.hasLocalStepFallback || fnInfo.callsSetjmp))) ? ((lv.opaqueCalleeVecMask ?? 0) >>> 0) : 0;
  const returnsVecMask = nativeSig ? ((fnInfo.returnsVecMask ?? 0) >>> 0) : 0x0f;
  const needsX30Entry = canBailout || Boolean(fnInfo && fnInfo.readsX30);
  // In pure native functions (!canBailout), elided AND opaque callee-saved registers & x30 are NEVER loaded from kw_regs!
  const entryLoadGprMask = regABI
    ? (((lv.liveInGprs & ~paramGprMask & 0x7fffffff & ~elidedCsGpr & ~opaqueGpr) & (needsX30Entry ? 0x7fffffff : 0x3fffffff)) >>> 0)
    : 0xffffffff;
  const passthroughVecLoad = ((lv.retPassthroughVecs ?? 0) & returnsVecMask) >>> 0;
  const entryLoadVecMask = usesFpRegs
    ? (regABI ? ((((lv.liveInVecs | passthroughVecLoad) & ~elidedCsVec & ~opaqueVec)) >>> 0) : 0xffffffff)
    : 0;
  const touchedGprMask = (entryLoadGprMask | lv.defGprs | paramGprMask) >>> 0;
  const touchedVecMask = usesFpRegs ? ((entryLoadVecMask | lv.defVecs) >>> 0) : 0;
  const calleeSavedWrittenMask = ((lv.defGprs & 0x3ff80000) & ~elidedCsGpr & ~opaqueGpr) >>> 0;
  const hasCalls = analysis.stats.directCalls > 0 || analysis.stats.indirectCalls > 0;
  const retRestoreCalleeMask = (hasCalls && canBailout)
    ? ((calleeSavedWrittenMask | (entryLoadGprMask & 0x40000000)) >>> 0)
    : 0;
  const spHoisted = enableHoist && Boolean(analysis.spFrame?.hoistable && analysis.spFrame.hoistedOps > 0);

  const ctx = {
    mode,
    abiVersion,
    hwMemDirect,
    hasRoMem2: Boolean(modCtx.hasRoMem2),
    useTypedFuncRefs: Boolean(modCtx.useTypedFuncRefs),
    isPie: Boolean(modCtx.isPie),
    hostHelpers: modCtx.hostHelpers,
    segValidGlobalIdx: modCtx.segValidGlobalIdx,
    elfBaseGlobalIdx: modCtx.elfBaseGlobalIdx,
    exclAddrGlobalIdx: modCtx.exclAddrGlobalIdx ?? -1,
    exclSizeGlobalIdx: modCtx.exclSizeGlobalIdx ?? -1,
    hasLocalExcl: analysis.insns.some((i) => i.op === "stxr" || i.op === "stxp"),
    lookupPcFuncIdx: modCtx.lookupPcFuncIdx,
    tblTypeIdx: modCtx.tblTypeIdx ?? 0,
    tblReturnsX1: Boolean(modCtx.tblReturnsX1),
    tblHasStatus: modCtx.tblHasStatus !== false,
    anyTblReadsX30: Boolean(modCtx.anyTblReadsX30),
    dispatchCallIdx: modCtx.dispatchCallIdx,
    coldBlrDispatchIdx: modCtx.coldBlrDispatchIdx ?? -1,
    handleSvcIdx: modCtx.handleSvcIdx,
    stepFallbackIdx: modCtx.stepFallbackIdx,
    recordBlrIdx: modCtx.recordBlrIdx ?? -1,
    blrProfileMap: modCtx.blrProfileMap || null,
    jtHelperByKey: modCtx.jtHelperByKey,
    jtLutByKey: modCtx.jtLutByKey || null,
    insnByIdx,
    calleeMap,
    specCallByPc: modCtx.specCallByPc || null,
    constFnPtrRegs: (fnInfo && fnInfo.constFnPtrRegs) ? fnInfo.constFnPtrRegs : null,
    umaxvAnyTrueSet,
    flushGprMask: touchedGprMask,
    flushVecMask: touchedVecMask,
    touchedGprMask,
    touchedVecMask,
    defVecs: usesFpRegs ? (lv.defVecs >>> 0) : 0,
    calleeSavedWrittenMask,
    spHoisted,
    sroa: analysis.sroa,
    enableSroa,
    enableNonLeafSroa,
    deadSpAdjust,
    canBailout,
    readsX30: Boolean(fnInfo && fnInfo.readsX30),
    returnsX1,
    returnsX23,
    returnsVecMask,
    bbBase32: null,
    branchHints: [],
    bailoutSites: 0,
  };

  // Helper: emit a basic block's instructions with `<4 GiB` `i32` base-pointer narrowing cache!
  const emitBbInsns = (bb, bodyEnd, unchecked) => {
    if (!hwMemDirect || bodyEnd <= 1) {
      ctx.bbBase32 = null;
      for (let k = 0; k < bodyEnd; k++) emitInsn(b, L, bb.insns[k], ctx, unchecked);
      return;
    }
    // Count how many direct memory ops in this BB use each base GPR (without intervening redef)
    const baseCounts = new Int32Array(32);
    const hotRegs = new Set();
    for (let k = 0; k < bodyEnd; k++) {
      const ins = bb.insns[k];
      if (ins.mem && ins.mem.mode !== "lit" && !ins.roConstFold && ins.rn >= 0 && ins.rn < 32) {
        baseCounts[ins.rn]++;
        if (baseCounts[ins.rn] === 2) hotRegs.add(ins.rn);
      }
      if (ins.flow === "bl" || ins.flow === "blr" || ins.flow === "svc") {
        for (let r = 0; r <= 18; r++) baseCounts[r] = 0;
        baseCounts[30] = 0;
      } else {
        for (const r of insnDefGprs(ins)) if (r >= 0 && r < 32) baseCounts[r] = 0;
      }
    }
    ctx.bbBase32 = hotRegs.size > 0 ? { hotRegs, cached: new Map(), nextSlot: 0 } : null;
    for (let k = 0; k < bodyEnd; k++) {
      const ins = bb.insns[k];
      emitInsn(b, L, ins, ctx, unchecked);
      if (ctx.bbBase32 && ctx.bbBase32.cached.size > 0) {
        if (ins.flow === "bl" || ins.flow === "blr" || ins.flow === "svc") {
          for (let r = 0; r <= 18; r++) ctx.bbBase32.cached.delete(r);
          ctx.bbBase32.cached.delete(30);
        } else {
          // Pre-index already updated cached[rn] in emitDirectMemAddr; invalidate all other GPR defs!
          const isPreSelf = ins.mem && ins.mem.mode === "pre";
          for (const r of insnDefGprs(ins)) {
            if (isPreSelf && r === ins.rn) continue;
            ctx.bbBase32.cached.delete(r);
          }
        }
      }
    }
    ctx.bbBase32 = null;
  };

  // ---- v2 SMC witness check ($g_seg_valid): ONLY for non-wrapper (v1/memABI) functions! ----
  // In two-tier native mode, the thin exported wrapper checks $g_seg_valid ONCE at entry!
  if (!nativeSig && abiVersion >= 2 && modCtx.segValidGlobalIdx >= 0) {
    b.u8(OP.global_get); b.uleb(modCtx.segValidGlobalIdx);
    b.u8(OP.i32_eqz);
    b.u8(OP.if_); b.u8(VOID);
    if (regABI) emitStoreKwRegs(b, L, 0x800000ff, 0);
    b.u8(OP.local_get); b.uleb(L.regsPtr);
    emitRelocConst(b, ctx, analysis.fn.addr);
    b.u8(OP.local_tee); b.uleb(L.bailPc);
    b.u8(OP.i64_store); emitMemArg(b, 3, KW_REGS_PC_OFF, 0);
    emitBailoutRet(b, L, ctx, () => { b.u8(OP.local_get); b.uleb(L.bailPc); }, () => { b.u8(OP.i32_const); b.sleb32(BAILOUT_SMC); });
    b.u8(OP.end);
  }

  // ---- Prologue: Load live-in non-param registers from kw_regs (ZERO for pure native fns!) ----
  if (!regABI) {
    emitLoadKwRegs(b, L, 0xffffffff, usesFpRegs ? 0xffffffff : 0);
  } else if (abiVersion >= 2) {
    if (entryLoadGprMask !== 0 || entryLoadVecMask !== 0) {
      emitLoadKwRegs(b, L, entryLoadGprMask, entryLoadVecMask);
    }
  }
  if (fnInfo && fnInfo.constParamValues) {
    for (const [r, cv] of fnInfo.constParamValues.entries()) {
      if (L.gpr[r] >= 0) {
        if (cv.isAddr) emitRelocConst(b, ctx, cv.symAddr);
        else { b.u8(OP.i64_const); b.sleb64(cv.val); }
        b.u8(OP.local_set); b.uleb(L.gpr[r]);
      }
    }
  }

  // ---- [sp] Stack-Frame Entry hw_perm[] Hoisting Check (only in --safe-mem mode!) ----
  if (spHoisted) {
    emitSpFrameEntryCheck(b, L, analysis.spFrame, ctx, analysis.fn.addr);
  }

  const blocks = analysis.blocks;
  const n = blocks.length;
  const outlinePlan = modCtx.outlinePlanByAddr ? (modCtx.outlinePlanByAddr.get(analysis.fn.addr) || null) : null;

  // Build map of single-block self-loops & tight 2-block loops for native Wasm loop lowering
  const selfLoopByHeader = new Map();
  const twoBlockLoopByHeader = new Map();
  const mergedLatchSet = new Set();

  const sparsePlan = (!useStructuredLoops || n <= 256)
    ? null
    : (modCtx.sparsePlanByAddr ? (modCtx.sparsePlanByAddr.get(analysis.fn.addr) || null) : null);
  const sparseExitsOk = (hExit, lExit) =>
    !sparsePlan ||
    ((hExit == null || hExit < 0 || sparsePlan.segIdByBb[hExit] >= 0) &&
     (lExit == null || lExit < 0 || sparsePlan.segIdByBb[lExit] >= 0));
  const isOutlinedBb = (id) => Boolean(outlinePlan && (outlinePlan.byRoot.has(id) || outlinePlan.bodyBbs.has(id)));

  if (useStructuredLoops) {
    const isCondBranch = (ins) => ins && (ins.flow === "bcond" || ins.flow === "cbz" || ins.flow === "tbz");
    const isAnyBranch = (ins) => ins && (ins.flow === "b" || ins.flow === "bcond" || ins.flow === "cbz" || ins.flow === "tbz");
    for (const loop of analysis.loops) {
      if (isOutlinedBb(loop.header)) continue;
      if (loop.body.length === 1) {
        const hBb = blocks[loop.header];
        const last = hBb.insns[hBb.insns.length - 1];
        if (isAnyBranch(last)) selfLoopByHeader.set(loop.header, loop);
      } else if (loop.body.length === 2 && loop.latches.length === 1) {
        const h = loop.header;
        const l = loop.latches[0];
        if (isOutlinedBb(l)) continue;
        const lBb = blocks[l];
        const hBb = blocks[h];
        const lLast = lBb.insns[lBb.insns.length - 1];
        const hLast = hBb.insns[hBb.insns.length - 1];
        const hExit = hBb.succs.find((s) => s !== l);
        const lExit = lBb.succs.find((s) => s !== h);
        if (
          hBb.succs.includes(l) && lBb.succs.includes(h) &&
          hBb.succs.length === 2 && lBb.succs.length === 2 &&
          lBb.preds.length === 1 && lBb.preds[0] === h &&
          isCondBranch(hLast) && isCondBranch(lLast) &&
          sparseExitsOk(hExit, lExit)
        ) {
          twoBlockLoopByHeader.set(h, { loop, latch: l, hExit, lExit });
          mergedLatchSet.add(l);
        }
      }
    }
    for (const loop of analysis.loops) {
      if (isOutlinedBb(loop.header)) continue;
      if (selfLoopByHeader.has(loop.header) || twoBlockLoopByHeader.has(loop.header)) continue;
      const h = loop.header;
      const hBb = blocks[h];
      if (hBb.succs.length !== 2) continue;
      const hLast = hBb.insns[hBb.insns.length - 1];
      if (!isCondBranch(hLast)) continue;
      for (const candL of hBb.succs) {
        if (candL === h || isOutlinedBb(candL)) continue;
        const lBb = blocks[candL];
        const lLast = lBb.insns[lBb.insns.length - 1];
        if (!isCondBranch(lLast) || lBb.succs.length !== 2) continue;
        if (lBb.succs.includes(h)) {
          const hExit = hBb.succs.find((s) => s !== candL);
          const lExit = lBb.succs.find((s) => s !== h);
          if (!sparseExitsOk(hExit, lExit)) continue;
          twoBlockLoopByHeader.set(h, { loop, latch: candL, hExit, lExit });
          if (lBb.preds.length === 1 && lBb.preds[0] === h) mergedLatchSet.add(candL);
          break;
        }
      }
    }
  }

  const bbUsedMask = mode === "bb-emu" ? blocks.map((bb) => {
    let m = 0;
    for (const insn of bb.insns) for (const r of insnUseGprs(insn)) m |= 1 << r;
    return m >>> 0;
  }) : null;
  const bbDefMask = mode === "bb-emu" ? blocks.map((bb) => {
    let m = 0;
    for (const insn of bb.insns) for (const r of insnDefGprs(insn)) m |= 1 << r;
    return m >>> 0;
  }) : null;

  const emitDefaultReturnVals = () => {
    if (nativeSig) {
      b.u8(OP.i64_const); b.sleb64(0);
      if (returnsX1) { b.u8(OP.i64_const); b.sleb64(0); }
      if (canBailout) { b.u8(OP.i32_const); b.sleb32(BAILOUT_OK); }
    } else if (abiVersion >= 2) {
      b.u8(OP.i64_const); b.sleb64(0);
      b.u8(OP.i32_const); b.sleb32(BAILOUT_OK);
    } else if (regABI) {
      b.u8(OP.i64_const); b.sleb64(0);
    }
  };

  const emitRet = () => {
    if (regABI) {
      if (nativeSig) {
        // ZERO kw_regs writes for pure integer single/dual-return functions!
        let storeGpr = retRestoreCalleeMask;
        if (returnsX23) storeGpr = (storeGpr | (lv.defGprs & 0xc)) >>> 0;
        const storeVec = usesFpRegs
          ? (((lv.defVecs & returnsVecMask) | (hasCalls && canBailout ? (lv.defVecs & 0xff00) : 0)) >>> 0)
          : 0;
        if (storeGpr !== 0 || storeVec !== 0) {
          emitStoreKwRegs(b, L, storeGpr, storeVec);
        }
        getGpr(b, L, 0);
        if (returnsX1) getGpr(b, L, 1);
        if (canBailout) { b.u8(OP.i32_const); b.sleb32(BAILOUT_OK); }
        b.u8(OP.ret);
      } else if (abiVersion >= 2) {
        let storeGpr = retRestoreCalleeMask;
        storeGpr = (storeGpr | 0x2 | (lv.defGprs & 0xc)) >>> 0;
        const storeVec = usesFpRegs ? ((lv.defVecs & 0x0f) | (hasCalls ? (lv.defVecs & 0xff00) : 0)) >>> 0 : 0;
        if (storeGpr !== 0 || storeVec !== 0) emitStoreKwRegs(b, L, storeGpr, storeVec);
        getGpr(b, L, 0);
        b.u8(OP.i32_const); b.sleb32(BAILOUT_OK);
        b.u8(OP.ret);
      } else {
        getGpr(b, L, 0);
        b.u8(OP.ret);
      }
    } else {
      emitStoreKwRegs(b, L, 0xffffffff, usesFpRegs ? 0xffffffff : 0);
      if (abiVersion >= 2) {
        getGpr(b, L, 0);
        b.u8(OP.i32_const); b.sleb32(BAILOUT_OK);
      }
      b.u8(OP.ret);
    }
  };

  // Emit external tail-call `B target` -> native Wasm `return_call` (when result types match) or `call` + adapt + `ret`!
  const emitTailCallTarget = (targetAddr, insnPc) => {
    const callee = calleeMap.get(targetAddr);
    if (callee && callee.kind === "aot_fn") {
      if (regABI) {
        if (nativeSig && callee.nativeSig) {
          if (abiVersion >= 2) {
            const x8InParam = ((callee.inGprMask ?? 0) & (1 << 8)) !== 0;
            const storeGpr = (retRestoreCalleeMask | (x8InParam ? 0 : (touchedGprMask & (1 << 8)))) >>> 0;
            const cInVec = callee.inVecMask ?? (callee.usesFpRegs ? 0xff : 0);
            const storeVec = usesFpRegs ? ((touchedVecMask & cInVec) >>> 0) : 0;
            if (storeGpr !== 0 || storeVec !== 0) emitStoreKwRegs(b, L, storeGpr, storeVec);
          }
          for (let r = 0; r <= 8; r++) {
            if (callee.inGprMask & (1 << r)) getGpr(b, L, r);
          }
          if (callee.needsSp) getGpr(b, L, 31, true);
          if (callee.needsRegsPtr) { b.u8(OP.local_get); b.uleb(L.regsPtr); }
          if (callee.needsPermBase) { b.u8(OP.local_get); b.uleb(L.permBase); }
          // Direct Wasm `return_call` whenever caller & callee have identical result types!
          if (canBailout === callee.canBailout && returnsX1 === callee.returnsX1) {
            b.u8(OP.return_call); b.uleb(callee.wasmFuncIdx);
          } else {
            b.u8(OP.call); b.uleb(callee.wasmFuncIdx);
            if (callee.canBailout) {
              b.u8(OP.local_set); b.uleb(L.callStatus);
              if (callee.returnsX1) { b.u8(OP.local_set); b.uleb(L.tmp0); }
              b.u8(OP.local_set); b.uleb(L.callRes);
              b.u8(OP.local_get); b.uleb(L.callRes);
              if (returnsX1) {
                if (callee.returnsX1) { b.u8(OP.local_get); b.uleb(L.tmp0); }
                else { b.u8(OP.i64_const); b.sleb64(0); }
              }
              b.u8(OP.local_get); b.uleb(L.callStatus);
              b.u8(OP.ret);
            } else {
              // callee cannot bail out: stack has [x0] or [x0, x1]
              if (callee.returnsX1 && !returnsX1) b.u8(OP.drop);
              else if (!callee.returnsX1 && returnsX1) { b.u8(OP.i64_const); b.sleb64(0); }
              if (canBailout) { b.u8(OP.i32_const); b.sleb32(BAILOUT_OK); }
              b.u8(OP.ret);
            }
          }
          return;
        }
        if (abiVersion >= 2) {
          const storeGpr = (retRestoreCalleeMask | (touchedGprMask & (1 << 8))) >>> 0;
          const storeVec = usesFpRegs && callee.usesFpRegs ? touchedVecMask : 0;
          if (storeGpr !== 0 || storeVec !== 0) emitStoreKwRegs(b, L, storeGpr, storeVec);
        }
        for (let r = 0; r < 8; r++) getGpr(b, L, r);
        getGpr(b, L, 31, true);
        b.u8(OP.local_get); b.uleb(L.regsPtr);
        b.u8(OP.local_get); b.uleb(L.permBase);
        b.u8(OP.return_call); b.uleb(callee.wasmFuncIdx);
      } else {
        emitStoreKwRegs(b, L, 0xffffffff, usesFpRegs ? 0xffffffff : 0);
        b.u8(OP.local_get); b.uleb(L.regsPtr);
        b.u8(OP.local_get); b.uleb(L.permBase);
        b.u8(OP.return_call); b.uleb(callee.wasmFuncIdx);
      }
      return;
    }
    if (abiVersion >= 2) {
      ctx.bailoutSites++;
      emitStoreKwRegs(b, L, ctx.flushGprMask, ctx.flushVecMask);
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      emitRelocConst(b, ctx, targetAddr);
      b.u8(OP.local_tee); b.uleb(L.bailPc);
      b.u8(OP.i64_store); emitMemArg(b, 3, KW_REGS_PC_OFF, 0);
      if (ctx.hostHelpers && ctx.dispatchCallIdx >= 0) {
        b.u8(OP.local_get); b.uleb(L.bailPc);
        b.u8(OP.local_get); b.uleb(L.regsPtr);
        if (L.permBase >= 0) { b.u8(OP.local_get); b.uleb(L.permBase); }
        else { b.u8(OP.i32_const); b.sleb32(HW_PERM_BASE); }
        b.u8(OP.call); b.uleb(ctx.dispatchCallIdx);
        if (canBailout) {
          b.u8(OP.local_tee); b.uleb(L.callStatus);
          b.u8(OP.if_); b.u8(VOID);
          emitBailoutRet(
            b, L, ctx,
            () => { b.u8(OP.local_get); b.uleb(L.regsPtr); b.u8(OP.i64_load); emitMemArg(b, 3, KW_REGS_PC_OFF, 0); },
            () => { b.u8(OP.local_get); b.uleb(L.callStatus); }
          );
          b.u8(OP.end);
        } else {
          b.u8(OP.drop);
        }
        b.u8(OP.local_get); b.uleb(L.regsPtr);
        b.u8(OP.i64_load); emitMemArg(b, 3, KW_REGS_X_OFF, 0);
        if (returnsX1) {
          b.u8(OP.local_get); b.uleb(L.regsPtr);
          b.u8(OP.i64_load); emitMemArg(b, 3, KW_REGS_X_OFF + 8, 0);
        }
        if (canBailout) { b.u8(OP.i32_const); b.sleb32(BAILOUT_OK); }
        b.u8(OP.ret);
      } else {
        emitBailoutRet(b, L, ctx, () => { b.u8(OP.local_get); b.uleb(L.bailPc); }, () => { b.u8(OP.i32_const); b.sleb32(BAILOUT_INDIRECT); });
      }
      return;
    }
    b.u8(OP.unreachable);
  };

  // Emit indirect tail-call `BR xN` (not a recovered jump table) -> O(1) hash + call_indirect/return_call_indirect!
  const emitIndirectBrTailCall = (targetInLocal) => {
    if (abiVersion < 2) {
      throw new Error(`Unsupported AArch64 op 'br' in v1 mode`);
    }
    if (ctx.lookupPcFuncIdx >= 0) {
      b.u8(OP.local_get); b.uleb(targetInLocal);
      if (ctx.elfBaseGlobalIdx >= 0 && ctx.isPie) {
        b.u8(OP.global_get); b.uleb(ctx.elfBaseGlobalIdx);
        b.u8(OP.i64_sub);
      }
      b.u8(OP.call); b.uleb(ctx.lookupPcFuncIdx);
      b.u8(OP.local_tee); b.uleb(L.itmp0);
      b.u8(OP.i32_const); b.sleb32(0);
      b.u8(OP.i32_ge_s);
      if (ctx.branchHints) ctx.branchHints.push({ off: b.bytes.length, taken: 1 });
      b.u8(OP.if_); b.u8(VOID);
      if (regABI) {
        const storeGpr = (retRestoreCalleeMask | (touchedGprMask & (1 << 8))) >>> 0;
        const storeVec = usesFpRegs ? touchedVecMask : 0;
        if (storeGpr !== 0 || storeVec !== 0) emitStoreKwRegs(b, L, storeGpr, storeVec);
        for (let r = 0; r < 8; r++) getGpr(b, L, r);
        getGpr(b, L, 31, true);
        b.u8(OP.local_get); b.uleb(L.regsPtr);
        if (L.permBase >= 0) { b.u8(OP.local_get); b.uleb(L.permBase); }
        else { b.u8(OP.i32_const); b.sleb32(HW_PERM_BASE); }
        b.u8(OP.local_get); b.uleb(L.itmp0);
        if (canBailout === ctx.tblHasStatus && returnsX1 === ctx.tblReturnsX1) {
          if (ctx.useTypedFuncRefs) {
            b.u8(OP.table_get); b.uleb(0);
            b.u8(OP.return_call_ref); b.uleb(ctx.tblTypeIdx);
          } else {
            b.u8(OP.return_call_indirect); b.uleb(ctx.tblTypeIdx); b.uleb(0);
          }
        } else {
          if (ctx.useTypedFuncRefs) {
            b.u8(OP.table_get); b.uleb(0);
            b.u8(OP.call_ref); b.uleb(ctx.tblTypeIdx);
          } else {
            b.u8(OP.call_indirect); b.uleb(ctx.tblTypeIdx); b.uleb(0);
          }
          if (ctx.tblHasStatus) {
            b.u8(OP.local_set); b.uleb(L.callStatus);
            if (ctx.tblReturnsX1) { b.u8(OP.local_set); b.uleb(L.tmp0); }
            b.u8(OP.local_set); b.uleb(L.callRes);
            b.u8(OP.local_get); b.uleb(L.callRes);
            if (returnsX1) {
              if (ctx.tblReturnsX1) { b.u8(OP.local_get); b.uleb(L.tmp0); }
              else { b.u8(OP.i64_const); b.sleb64(0); }
            }
            if (canBailout) { b.u8(OP.local_get); b.uleb(L.callStatus); }
            b.u8(OP.ret);
          } else {
            if (ctx.tblReturnsX1 && !returnsX1) b.u8(OP.drop);
            else if (!ctx.tblReturnsX1 && returnsX1) { b.u8(OP.i64_const); b.sleb64(0); }
            if (canBailout) { b.u8(OP.i32_const); b.sleb32(BAILOUT_OK); }
            b.u8(OP.ret);
          }
        }
      } else {
        emitStoreKwRegs(b, L, 0xffffffff, usesFpRegs ? 0xffffffff : 0);
        b.u8(OP.local_get); b.uleb(L.regsPtr);
        b.u8(OP.local_get); b.uleb(L.permBase);
        b.u8(OP.local_get); b.uleb(L.itmp0);
        b.u8(OP.return_call_indirect); b.uleb(ctx.tblTypeIdx); b.uleb(0);
      }
      b.u8(OP.end);
    }
    // MISS: shared cold `$cold_blr_dispatch` helper (0 inline kw_regs store bloat!) or host dispatch_call
    ctx.bailoutSites++;
    if (regABI && ctx.coldBlrDispatchIdx >= 0 && !canBailout) {
      const extraGpr = (ctx.flushGprMask & ~0x800000ff) >>> 0;
      if (extraGpr !== 0 || ctx.flushVecMask !== 0) emitStoreKwRegs(b, L, extraGpr, ctx.flushVecMask);
      b.u8(OP.local_get); b.uleb(targetInLocal);
      b.u8(OP.i64_const); b.sleb64(0); // sentinel 0 -> preserve kw_regs.x[30] for tail-call BR!
      for (let r = 0; r < 8; r++) getGpr(b, L, r);
      getGpr(b, L, 31, true);
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      if (L.permBase >= 0) { b.u8(OP.local_get); b.uleb(L.permBase); }
      else { b.u8(OP.i32_const); b.sleb32(HW_PERM_BASE); }
      if (returnsX1) {
        b.u8(OP.return_call); b.uleb(ctx.coldBlrDispatchIdx);
      } else {
        b.u8(OP.call); b.uleb(ctx.coldBlrDispatchIdx);
        b.u8(OP.drop);
        b.u8(OP.ret);
      }
      return;
    }
    emitStoreKwRegs(b, L, ctx.flushGprMask, ctx.flushVecMask);
    b.u8(OP.local_get); b.uleb(L.regsPtr);
    b.u8(OP.local_get); b.uleb(targetInLocal);
    b.u8(OP.i64_store); emitMemArg(b, 3, KW_REGS_PC_OFF, 0);
    if (ctx.hostHelpers && ctx.dispatchCallIdx >= 0) {
      b.u8(OP.local_get); b.uleb(targetInLocal);
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      if (L.permBase >= 0) { b.u8(OP.local_get); b.uleb(L.permBase); }
      else { b.u8(OP.i32_const); b.sleb32(HW_PERM_BASE); }
      b.u8(OP.call); b.uleb(ctx.dispatchCallIdx);
      if (canBailout) {
        b.u8(OP.local_tee); b.uleb(L.callStatus);
        b.u8(OP.if_); b.u8(VOID);
        emitBailoutRet(
          b, L, ctx,
          () => { b.u8(OP.local_get); b.uleb(L.regsPtr); b.u8(OP.i64_load); emitMemArg(b, 3, KW_REGS_PC_OFF, 0); },
          () => { b.u8(OP.local_get); b.uleb(L.callStatus); }
        );
        b.u8(OP.end);
      } else {
        b.u8(OP.drop);
      }
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      b.u8(OP.i64_load); emitMemArg(b, 3, KW_REGS_X_OFF, 0);
      if (returnsX1) {
        b.u8(OP.local_get); b.uleb(L.regsPtr);
        b.u8(OP.i64_load); emitMemArg(b, 3, KW_REGS_X_OFF + 8, 0);
      }
      if (canBailout) { b.u8(OP.i32_const); b.sleb32(BAILOUT_OK); }
      b.u8(OP.ret);
    } else {
      emitBailoutRet(b, L, ctx, () => { b.u8(OP.local_get); b.uleb(targetInLocal); }, () => { b.u8(OP.i32_const); b.sleb32(BAILOUT_INDIRECT); });
    }
  };

  // Emit recovered jump-table `BR` -> Zero-Call u16 Memory-LUT (0 call clobbers!) or native Wasm `br_table`!
  const emitJumpTableDispatch = (bb, jt, bbIdx, dispDepth, isFlatDispatcher, dispIdFn = (t) => t) => {
    const helperKey = `${analysis.fn.addr}_${jt.tableAddr}_${jt.basePc}_${jt.numEntries}`;
    const helperFuncIdx = ctx.jtHelperByKey.get(helperKey);
    const jtLut = ctx.jtLutByKey ? ctx.jtLutByKey.get(helperKey) : undefined;

    const emitLutOrHelperJump = (exDepth) => {
      if (jtLut !== undefined) {
        b.u8(OP.local_get); b.uleb(L.jtIdx);
        b.u8(OP.i32_const); b.sleb32(1);
        b.u8(OP.i32_shl);
        b.u8(OP.i32_load16_u); emitMemArg(b, 1, jtLut.off, jtLut.memIdx);
        b.u8(OP.local_set); b.uleb(L.bb);
        b.u8(OP.br); b.uleb(dispDepth + exDepth);
        return true;
      }
      if (helperFuncIdx !== undefined) {
        b.u8(OP.local_get); b.uleb(L.jtIdx);
        b.u8(OP.call); b.uleb(helperFuncIdx);
        b.u8(OP.local_set); b.uleb(L.bb);
        b.u8(OP.br); b.uleb(dispDepth + exDepth);
        return true;
      }
      return false;
    };

    const emitFastBrTable = () => {
      if (isFlatDispatcher && helperFuncIdx === undefined && jtLut === undefined) {
        const allForward = jt.targetBbIds.every((tid) => tid > bbIdx) &&
          (jt.defaultBbId < 0 || jt.defaultBbId > bbIdx);
        if (allForward) {
          const defDepth = jt.defaultBbId >= 0 ? (jt.defaultBbId - bbIdx - 1) : (jt.targetBbIds[0] - bbIdx - 1);
          b.u8(OP.local_get); b.uleb(L.jtIdx);
          b.u8(OP.br_table);
          b.uleb(jt.targetBbIds.length);
          for (const tid of jt.targetBbIds) b.uleb(tid - bbIdx - 1);
          b.uleb(defDepth);
          return;
        }
      }
      if (emitLutOrHelperJump(0)) return;
      const uniqueBbs = [];
      const bbToCase = new Map();
      for (const tid of jt.targetBbIds) {
        if (!bbToCase.has(tid)) {
          bbToCase.set(tid, uniqueBbs.length);
          uniqueBbs.push(tid);
        }
      }
      const m = uniqueBbs.length;
      const defBb = jt.defaultBbId >= 0 ? jt.defaultBbId : uniqueBbs[0];
      for (let u = 0; u <= m; u++) { b.u8(OP.block); b.u8(VOID); }
      b.u8(OP.local_get); b.uleb(L.jtIdx);
      b.u8(OP.br_table);
      b.uleb(jt.targetBbIds.length);
      for (const tid of jt.targetBbIds) b.uleb(bbToCase.get(tid));
      b.uleb(m);
      for (let u = 0; u < m; u++) {
        b.u8(OP.end);
        b.u8(OP.i32_const); b.sleb32(dispIdFn(uniqueBbs[u]));
        b.u8(OP.local_set); b.uleb(L.bb);
        b.u8(OP.br); b.uleb(dispDepth + (m - u));
      }
      b.u8(OP.end);
      b.u8(OP.i32_const); b.sleb32(dispIdFn(defBb));
      b.u8(OP.local_set); b.uleb(L.bb);
      b.u8(OP.br); b.uleb(dispDepth);
    };

    const needsSlowFallback = jt.needsTableGuard || jt.kind === "ptr_table";
    if (!needsSlowFallback) {
      if (jt.defaultBbId >= 0) {
        b.u8(OP.local_get); b.uleb(L.jtIdx);
        b.u8(OP.i32_const); b.sleb32(jt.numEntries);
        b.u8(OP.i32_ge_u);
        ctx.branchHints.push({ off: b.bytes.length, taken: 0 });
        b.u8(OP.if_); b.u8(VOID);
        b.u8(OP.i32_const); b.sleb32(dispIdFn(jt.defaultBbId));
        b.u8(OP.local_set); b.uleb(L.bb);
        b.u8(OP.br); b.uleb(dispDepth + 1);
        b.u8(OP.end);
      }
      emitFastBrTable();
      return;
    }

    b.u8(OP.local_get); b.uleb(L.jtIdx);
    b.u8(OP.i32_const); b.sleb32(jt.numEntries);
    b.u8(OP.i32_lt_u);
    if (jt.needsTableGuard) {
      b.u8(OP.local_get); b.uleb(L.jtTable);
      emitRelocConst(b, ctx, jt.tableAddr);
      b.u8(OP.i64_eq);
      b.u8(OP.i32_and);
    }
    ctx.branchHints.push({ off: b.bytes.length, taken: 1 });
    b.u8(OP.if_); b.u8(VOID);
    if (!emitLutOrHelperJump(1)) {
      const uniqueBbs = [];
      const bbToCase = new Map();
      for (const tid of jt.targetBbIds) {
        if (!bbToCase.has(tid)) {
          bbToCase.set(tid, uniqueBbs.length);
          uniqueBbs.push(tid);
        }
      }
      const m = uniqueBbs.length;
      const defBb = jt.defaultBbId >= 0 ? jt.defaultBbId : uniqueBbs[0];
      for (let u = 0; u <= m; u++) { b.u8(OP.block); b.u8(VOID); }
      b.u8(OP.local_get); b.uleb(L.jtIdx);
      b.u8(OP.br_table);
      b.uleb(jt.targetBbIds.length);
      for (const tid of jt.targetBbIds) b.uleb(bbToCase.get(tid));
      b.uleb(m);
      for (let u = 0; u < m; u++) {
        b.u8(OP.end);
        b.u8(OP.i32_const); b.sleb32(dispIdFn(uniqueBbs[u]));
        b.u8(OP.local_set); b.uleb(L.bb);
        b.u8(OP.br); b.uleb(dispDepth + 1 + (m - u));
      }
      b.u8(OP.end);
      b.u8(OP.i32_const); b.sleb32(dispIdFn(defBb));
      b.u8(OP.local_set); b.uleb(L.bb);
      b.u8(OP.br); b.uleb(dispDepth + 1);
    }
    b.u8(OP.else_);
    if (jt.kind === "ptr_table") {
      b.u8(OP.local_get); b.uleb(L.jtTable);
      b.u8(OP.local_get); b.uleb(L.jtIdx);
      b.u8(OP.i64_extend_i32_u);
      b.u8(OP.i64_const); b.sleb64(3);
      b.u8(OP.i64_shl);
      b.u8(OP.i64_add);
      b.u8(OP.local_set); b.uleb(L.va);
      if (ctx.hwMemDirect) emitUncheckedVa32(b, L);
      else emitHwPermCheck(b, L, false, 8);
      b.u8(OP.i64_load); emitMemArg(b, 0, 0, 1);
      b.u8(OP.local_set); b.uleb(L.bailPc);
    } else {
      getGpr(b, L, jt.dstReg);
      b.u8(OP.local_set); b.uleb(L.bailPc);
    }
    if (abiVersion >= 2) emitIndirectBrTailCall(L.bailPc);
    else b.u8(OP.unreachable);
    b.u8(OP.end);
  };

  // Helper to emit branchless short-diamond `select` (`ARM64 csel`) body
  const diamonds = useStructuredLoops && analysis.diamonds ? analysis.diamonds : new Map();
  const ifConvertedBbs = useStructuredLoops && analysis.ifConvertedBbs ? analysis.ifConvertedBbs : new Set();
  const emitDiamondSelect = (bbId, last, dm) => {
    emitBranchCond(b, L, last, ctx);
    if (dm.kind === "one_arm") {
      if (!dm.armRunsWhenTaken) b.u8(OP.i32_eqz);
      b.u8(OP.local_set); b.uleb(L.selCond);
      const r0 = dm.defs[0];
      getGpr(b, L, r0); b.u8(OP.local_set); b.uleb(L.selOld0);
      if (dm.defs.length > 1) {
        getGpr(b, L, dm.defs[1]); b.u8(OP.local_set); b.uleb(L.selOld1);
      }
      const armBb = blocks[dm.armBbId];
      for (let k = 0; k < dm.bodyEnd; k++) emitInsn(b, L, armBb.insns[k], ctx, hwMemDirect);
      getGpr(b, L, r0);
      b.u8(OP.local_get); b.uleb(L.selOld0);
      b.u8(OP.local_get); b.uleb(L.selCond);
      b.u8(OP.select);
      setGpr(b, L, r0);
      if (dm.defs.length > 1) {
        const r1 = dm.defs[1];
        getGpr(b, L, r1);
        b.u8(OP.local_get); b.uleb(L.selOld1);
        b.u8(OP.local_get); b.uleb(L.selCond);
        b.u8(OP.select);
        setGpr(b, L, r1);
      }
    } else {
      // two_arm: selCond = 1 if taken runs, 0 if fall runs
      b.u8(OP.local_set); b.uleb(L.selCond);
      const r0 = dm.defReg;
      getGpr(b, L, r0); b.u8(OP.local_set); b.uleb(L.selOld0);
      const tBb = blocks[dm.takenBbId];
      for (let k = 0; k < dm.takenBodyEnd; k++) emitInsn(b, L, tBb.insns[k], ctx, hwMemDirect);
      getGpr(b, L, r0); b.u8(OP.local_set); b.uleb(L.selOld1);
      b.u8(OP.local_get); b.uleb(L.selOld0); setGpr(b, L, r0);
      const fBb = blocks[dm.fallBbId];
      for (let k = 0; k < dm.fallBodyEnd; k++) emitInsn(b, L, fBb.insns[k], ctx, hwMemDirect);
      b.u8(OP.local_get); b.uleb(L.selOld1);
      getGpr(b, L, r0);
      b.u8(OP.local_get); b.uleb(L.selCond);
      b.u8(OP.select);
      setGpr(b, L, r0);
    }
  };

  // Wave 18: Emit compact call stub to an outlined cold/heavy region helper (`table $coldTbl`)!
  // Uses `(coldTblIdx + 1) - $g_seg_valid` + `call_indirect` so neither `wasm-opt -O3` nor
  // Cranelift `Inlining::Yes` can re-inline the cold region back into the hot parent function!
  const emitOutlineStubCall = (outReg) => {
    for (const r of outReg.inGprList) getGpr(b, L, r, true);
    for (const v of outReg.inVecList) {
      b.u8(OP.local_get); b.uleb(unifiedVec ? L.v[v] : L.d[v]);
    }
    if (outReg.needsRegsPtr) { b.u8(OP.local_get); b.uleb(L.regsPtr); }
    b.u8(OP.i32_const); b.sleb32(outReg.coldTblIdx + 1);
    b.u8(OP.global_get); b.uleb(modCtx.segValidGlobalIdx);
    b.u8(OP.i32_sub);
    if (outReg.kind === "exit_only") {
      b.u8(OP.return_call_indirect); b.uleb(outReg.typeIdx); b.uleb(modCtx.coldTblTableIdx);
      return;
    }
    b.u8(OP.call_indirect); b.uleb(outReg.typeIdx); b.uleb(modCtx.coldTblTableIdx);
    for (let k = outReg.modOutVecList.length - 1; k >= 0; k--) {
      const v = outReg.modOutVecList[k];
      b.u8(OP.local_set); b.uleb(unifiedVec ? L.v[v] : L.d[v]);
    }
    for (let k = outReg.modOutGprList.length - 1; k >= 0; k--) {
      setGpr(b, L, outReg.modOutGprList[k], true);
    }
    if (outReg.exits.length === 1) {
      b.u8(OP.drop);
    } else {
      b.u8(OP.local_set); b.uleb(L.itmp0);
    }
  };

  // Helper to emit one general basic block (shared by 1-level, Sparse 1-level & 2-level dispatchers!)
  // Wave 17: Direct Forward-Branch Bypass skips `L.bb = target; br $loop; br_table` for all
  // intra-scope AND cross-segment forward edges, emitting 0-insn fallthrough or direct `br`/`br_if`!
  const emitGeneralBb = (i, dispDepth, isFlatDispatcher, scopeEnd = n, sparseCtx = null) => {
    const bb = blocks[i];

    if (mergedLatchSet.has(i) || ifConvertedBbs.has(i) || (outlinePlan && outlinePlan.bodyBbs.has(i))) {
      b.u8(OP.unreachable);
      return;
    }

    const dispIdFor = (tid) => (sparseCtx ? sparseCtx.segIdByBb[tid] : tid);
    const fwdDepth = (tid) => {
      if (sparseCtx) {
        if (sparseCtx.localSlotByBb && sparseCtx.localSlotByBb.has(tid)) {
          const dstSlot = sparseCtx.localSlotByBb.get(tid);
          if (dstSlot > sparseCtx.curSlot) return dstSlot - sparseCtx.curSlot - 1;
        }
        if (tid >= 0 && !mergedLatchSet.has(tid) && !ifConvertedBbs.has(tid) && !(outlinePlan && outlinePlan.bodyBbs.has(tid))) {
          const dstK = sparseCtx.segIdByBb[tid];
          if (dstK > sparseCtx.k) return sparseCtx.innerRem + (dstK - sparseCtx.k - 1);
        }
        return -1;
      }
      if (tid > i && tid < scopeEnd && !mergedLatchSet.has(tid) && !ifConvertedBbs.has(tid) && !(outlinePlan && outlinePlan.bodyBbs.has(tid))) {
        return tid - i - 1;
      }
      return -1;
    };
    const emitJumpToBb = (tid, extraDepth = 0) => {
      const fd = fwdDepth(tid);
      if (fd >= 0) {
        if (fd === 0 && extraDepth === 0) return; // 0-insn fallthrough!
        b.u8(OP.br); b.uleb(fd + extraDepth);
      } else {
        b.u8(OP.i32_const); b.sleb32(dispIdFor(tid));
        b.u8(OP.local_set); b.uleb(L.bb);
        b.u8(OP.br); b.uleb(dispDepth + extraDepth);
      }
    };

    // Wave 18: Outlined Cold/Heavy Region Stub!
    const outReg = outlinePlan ? outlinePlan.byRoot.get(i) : null;
    if (outReg) {
      emitOutlineStubCall(outReg);
      if (outReg.kind === "exit_only") return;
      if (outReg.exits.length === 1) {
        emitJumpToBb(outReg.exits[0]);
      } else {
        for (let e = 0; e < outReg.exits.length - 1; e++) {
          b.u8(OP.local_get); b.uleb(L.itmp0);
          b.u8(OP.i32_const); b.sleb32(e);
          b.u8(OP.i32_eq);
          b.u8(OP.if_); b.u8(VOID);
          emitJumpToBb(outReg.exits[e], 1);
          b.u8(OP.end);
        }
        emitJumpToBb(outReg.exits[outReg.exits.length - 1]);
      }
      return;
    }

    // ---- Fast-Path A: Native Structured Single-Block Loop ----
    if (selfLoopByHeader.has(i)) {
      const loop = selfLoopByHeader.get(i);
      const last = bb.insns[bb.insns.length - 1];
      const fallthroughId = i + 1 < n ? i + 1 : -1;
      const targetBb = analysis.bbByPc.get(last.target);
      const targetId = targetBb ? targetBb.id : -1;
      const takenIsLoop = targetId === i;
      const exitId = takenIsLoop ? fallthroughId : targetId;

      const emitInnerLoopBody = (unchecked) => {
        b.u8(OP.loop); b.u8(VOID);
        for (let k = 0; k < bb.insns.length - 1; k++) {
          emitInsn(b, L, bb.insns[k], ctx, unchecked && Boolean(bb.insns[k].hoistablePerm));
        }
        if (last.flow === "b") {
          b.u8(OP.br); b.uleb(0);
        } else {
          emitBranchCond(b, L, last, ctx);
          if (!takenIsLoop) b.u8(OP.i32_eqz);
          b.u8(OP.br_if); b.uleb(0);
        }
        b.u8(OP.end);
      };

      if (enableHoist && loop.hoistedRanges.length > 0 && loop.tripCount) {
        emitLoopPreheaderHoistCheck(b, L, loop);
        b.u8(OP.local_get); b.uleb(L.hoistOk);
        b.u8(OP.if_); b.u8(VOID);
        emitInnerLoopBody(true);
        b.u8(OP.else_);
        emitInnerLoopBody(false);
        b.u8(OP.end);
      } else {
        emitInnerLoopBody(hwMemDirect);
      }

      if (exitId >= 0) {
        emitJumpToBb(exitId);
      } else if (!takenIsLoop && last.target >= 0 && !targetBb) {
        emitTailCallTarget(last.target, last.pc);
      } else {
        emitRet();
      }
      return;
    }

    // ---- Fast-Path B: Native Structured 2-Block Hot Loop ----
    if (twoBlockLoopByHeader.has(i)) {
      const info = twoBlockLoopByHeader.get(i);
      const hBb = blocks[i];
      const lBb = blocks[info.latch];
      const hLast = hBb.insns[hBb.insns.length - 1];
      const lLast = lBb.insns[lBb.insns.length - 1];
      const hTargetId = analysis.bbByPc.get(hLast.target)?.id ?? -1;
      const lTargetId = analysis.bbByPc.get(lLast.target)?.id ?? -1;
      const hTakenIsLatch = hTargetId === info.latch;
      const lTakenIsHeader = lTargetId === i;

      const emitTwoBlockLoop = (unchecked) => {
        b.u8(OP.block); b.u8(VOID);
        b.u8(OP.loop); b.u8(VOID);
        for (let k = 0; k < hBb.insns.length - 1; k++) {
          emitInsn(b, L, hBb.insns[k], ctx, unchecked && Boolean(hBb.insns[k].hoistablePerm));
        }
        emitBranchCond(b, L, hLast, ctx);
        if (hTakenIsLatch) b.u8(OP.i32_eqz);
        b.u8(OP.if_); b.u8(VOID);
        if (info.hExit != null && info.hExit >= 0) {
          b.u8(OP.i32_const); b.sleb32(dispIdFor(info.hExit));
          b.u8(OP.local_set); b.uleb(L.bb);
          b.u8(OP.br); b.uleb(2);
        } else {
          emitTailCallTarget(hLast.target, hLast.pc);
        }
        b.u8(OP.end);

        for (let k = 0; k < lBb.insns.length - 1; k++) {
          emitInsn(b, L, lBb.insns[k], ctx, unchecked && Boolean(lBb.insns[k].hoistablePerm));
        }
        emitBranchCond(b, L, lLast, ctx);
        if (!lTakenIsHeader) b.u8(OP.i32_eqz);
        b.u8(OP.br_if); b.uleb(0);
        if (info.lExit != null && info.lExit >= 0) {
          b.u8(OP.i32_const); b.sleb32(dispIdFor(info.lExit));
          b.u8(OP.local_set); b.uleb(L.bb);
        } else {
          emitTailCallTarget(lLast.target, lLast.pc);
        }
        b.u8(OP.end);
        b.u8(OP.end);
      };

      if (enableHoist && info.loop.hoistedRanges.length > 0 && info.loop.tripCount) {
        emitLoopPreheaderHoistCheck(b, L, info.loop);
        b.u8(OP.local_get); b.uleb(L.hoistOk);
        b.u8(OP.if_); b.u8(VOID);
        emitTwoBlockLoop(true);
        b.u8(OP.else_);
        emitTwoBlockLoop(false);
        b.u8(OP.end);
      } else {
        emitTwoBlockLoop(hwMemDirect);
      }

      b.u8(OP.br); b.uleb(dispDepth);
      return;
    }

    // ---- General Basic Block ----
    if (mode === "bb-emu") emitLoadKwRegs(b, L, bbUsedMask[i], 0);

    const last = bb.insns[bb.insns.length - 1];
    const hasTerminator =
      last && (last.flow === "b" || last.flow === "bcond" || last.flow === "cbz" || last.flow === "tbz" || last.flow === "ret" || last.flow === "br");
    const bodyEnd = hasTerminator ? bb.insns.length - 1 : bb.insns.length;

    emitBbInsns(bb, bodyEnd, hwMemDirect);

    if (mode === "bb-emu") emitStoreKwRegs(b, L, bbDefMask[i], 0);

    // Short Diamond If-Conversion (`select` / ARM64 `csel`)!
    const dm = diamonds.get(i);
    if (dm && hasTerminator) {
      emitDiamondSelect(i, last, dm);
      emitJumpToBb(dm.mergeBbId);
      return;
    }

    const fallthroughId = i + 1 < n ? i + 1 : -1;
    if (!hasTerminator) {
      if (fallthroughId >= 0) emitJumpToBb(fallthroughId);
      else emitRet();
    } else if (last.flow === "ret") {
      emitRet();
    } else if (last.flow === "br") {
      if (bb.jumpTable) {
        emitJumpTableDispatch(bb, bb.jumpTable, i, dispDepth, isFlatDispatcher, dispIdFor);
      } else {
        getGpr(b, L, last.rn);
        b.u8(OP.local_set); b.uleb(L.bailPc);
        emitIndirectBrTailCall(L.bailPc);
      }
    } else if (last.flow === "b") {
      const tBb = analysis.bbByPc.get(last.target);
      if (tBb) emitJumpToBb(tBb.id);
      else emitTailCallTarget(last.target, last.pc);
    } else {
      const tBb = analysis.bbByPc.get(last.target);
      const tId = tBb ? tBb.id : -1;
      const tFd = tId >= 0 ? fwdDepth(tId) : -1;
      const fFd = fallthroughId >= 0 ? fwdDepth(fallthroughId) : -1;
      emitBranchCond(b, L, last, ctx);
      if (tFd >= 0 && fFd === 0) {
        // Direct forward `br_if` + 0-insn fallthrough!
        if (tFd === 0) b.u8(OP.drop);
        else { b.u8(OP.br_if); b.uleb(tFd); }
      } else if (fFd >= 0 && tFd === 0) {
        b.u8(OP.i32_eqz);
        b.u8(OP.br_if); b.uleb(fFd);
      } else if (tFd > 0 && fallthroughId >= 0) {
        b.u8(OP.br_if); b.uleb(tFd);
        emitJumpToBb(fallthroughId);
      } else if (fFd === 0 && tId >= 0) {
        b.u8(OP.if_); b.u8(VOID);
        emitJumpToBb(tId, 1);
        b.u8(OP.end);
      } else {
        b.u8(OP.if_); b.u8(VOID);
        if (tId >= 0) emitJumpToBb(tId, 1);
        else emitTailCallTarget(last.target, last.pc);
        b.u8(OP.else_);
        if (fallthroughId >= 0) emitJumpToBb(fallthroughId, 1);
        else emitRet();
        b.u8(OP.end);
      }
    }
  };

  // ---- Fast-Path: Single-Block Function (ZERO dispatcher loop, ZERO $bb local!) ----
  if (useStructuredLoops && n === 1 && !selfLoopByHeader.has(0) && analysis.jumpTables.length === 0) {
    const bb = blocks[0];
    const last = bb.insns[bb.insns.length - 1];
    const hasTerminator =
      last && (last.flow === "b" || last.flow === "bcond" || last.flow === "cbz" || last.flow === "tbz" || last.flow === "ret" || last.flow === "br");
    const bodyEnd = hasTerminator ? bb.insns.length - 1 : bb.insns.length;
    emitBbInsns(bb, bodyEnd, hwMemDirect);
    if (!hasTerminator || last.flow === "ret") {
      emitRet();
    } else if (last.flow === "br") {
      getGpr(b, L, last.rn);
      b.u8(OP.local_set); b.uleb(L.bailPc);
      emitIndirectBrTailCall(L.bailPc);
    } else if (last.flow === "b") {
      emitTailCallTarget(last.target, last.pc);
    } else {
      emitBranchCond(b, L, last, ctx);
      b.u8(OP.if_); b.u8(VOID);
      emitTailCallTarget(last.target, last.pc);
      b.u8(OP.else_);
      emitRet();
      b.u8(OP.end);
    }
    emitDefaultReturnVals();
    b.u8(OP.end);
    analysis.stats.bailoutSites = ctx.bailoutSites;
    const body = new ByteBuf();
    body.uleb(L.localDecls.length);
    for (const [cnt, ty] of L.localDecls) { body.uleb(cnt); body.u8(ty); }
    body.raw(b.bytes);
    return body;
  }

  // ---- Fast-Path: Wave 17 Full RPO + Loop-Contiguous Wasm Stackifier (with native `br_table` support!) ----
  // Eliminates the `$bb` loop + `br_table` state machine completely on ALL reducible functions
  // (including giant Zstd loops, JSON parse_value, Chess search, and reducible SQLite/QuickJS switches)!
  const hasHoistedSafeLoop = enableHoist && analysis.loops.some((l) => l.hoistedRanges.length > 0 && l.tripCount);
  const stackPlan = (useStructuredLoops && n > 1 && n <= 2600 && !hasHoistedSafeLoop)
    ? buildStackifierPlan(blocks, analysis.loops, diamonds, ifConvertedBbs, outlinePlan)
    : null;

  if (stackPlan) {
    const { order, pos, openAt, closeBlocksAt, closeLoopsAt } = stackPlan;
    const m = order.length;
    const labelStack = []; // { kind: "block" | "loop", targetPos }

    const findDepth = (targetPos, extra = 0) => {
      for (let k = labelStack.length - 1; k >= 0; k--) {
        if (labelStack[k].targetPos === targetPos) return (labelStack.length - 1 - k) + extra;
      }
      throw new Error(`Stackifier missing label for targetPos=${targetPos}`);
    };

    for (let p = 0; p < m; p++) {
      // 1. Close blocks ending at p
      const toClose = closeBlocksAt[p];
      if (toClose) {
        for (let k = 0; k < toClose.length; k++) {
          b.u8(OP.end);
          labelStack.pop();
        }
      }
      // 2. Open blocks and loops starting at p (sorted descending by effective close)
      const toOpen = openAt[p];
      if (toOpen) {
        for (const ev of toOpen) {
          b.u8(ev.kind === "loop" ? OP.loop : OP.block);
          b.u8(VOID);
          labelStack.push({ kind: ev.kind, targetPos: ev.targetPos });
        }
      }

      const origId = order[p];
      const bb = blocks[origId];
      const fallOrigId = origId + 1 < n ? origId + 1 : -1;

      const emitJumpToOrig = (targetOrigId, extraDepth = 0) => {
        if (targetOrigId < 0 || !pos.has(targetOrigId)) {
          emitRet();
          return;
        }
        const q = pos.get(targetOrigId);
        if (q === p + 1 && extraDepth === 0) return; // 0-insn fallthrough!
        b.u8(OP.br); b.uleb(findDepth(q, extraDepth));
      };

      const outReg = outlinePlan ? outlinePlan.byRoot.get(origId) : null;
      if (outReg) {
        emitOutlineStubCall(outReg);
        if (outReg.kind === "returning") {
          if (outReg.exits.length === 1) {
            emitJumpToOrig(outReg.exits[0]);
          } else {
            for (let e = 0; e < outReg.exits.length - 1; e++) {
              b.u8(OP.local_get); b.uleb(L.itmp0);
              b.u8(OP.i32_const); b.sleb32(e);
              b.u8(OP.i32_eq);
              b.u8(OP.if_); b.u8(VOID);
              emitJumpToOrig(outReg.exits[e], 1);
              b.u8(OP.end);
            }
            emitJumpToOrig(outReg.exits[outReg.exits.length - 1]);
          }
        }
        const loopsEnd = closeLoopsAt[p];
        if (loopsEnd) {
          for (let k = 0; k < loopsEnd.length; k++) { b.u8(OP.end); labelStack.pop(); }
        }
        continue;
      }

      const last = bb.insns[bb.insns.length - 1];
      const hasTerminator =
        last && (last.flow === "b" || last.flow === "bcond" || last.flow === "cbz" || last.flow === "tbz" || last.flow === "ret" || last.flow === "br");
      const bodyEnd = hasTerminator ? bb.insns.length - 1 : bb.insns.length;

      emitBbInsns(bb, bodyEnd, hwMemDirect);

      const dm = diamonds.get(origId);
      if (dm && hasTerminator) {
        emitDiamondSelect(origId, last, dm);
        emitJumpToOrig(dm.mergeBbId);
      } else if (!hasTerminator) {
        emitJumpToOrig(fallOrigId);
      } else if (last.flow === "ret") {
        emitRet();
      } else if (last.flow === "br") {
        if (bb.jumpTable) {
          const jt = bb.jumpTable;
          const guarded = jt.needsTableGuard || jt.kind === "ptr_table";
          const emitStackBrTable = (exDepth) => {
            const defOrig = jt.defaultBbId >= 0 ? jt.defaultBbId : jt.targetBbIds[0];
            const defPos = pos.get(defOrig);
            const depthFor = (tid) => {
              const q = pos.get(tid);
              if (q === p + 1 && exDepth === 0) return -1;
              return findDepth(q, exDepth);
            };
            // Note: if any entry targets p+1 with exDepth=0, we cannot represent fallthrough inside br_table without a block!
            // If all entries have a valid label (guaranteed when exDepth >= 1, or when no entry == p+1), emit direct br_table!
            const anyFall = exDepth === 0 && (defPos === p + 1 || jt.targetBbIds.some((tid) => pos.get(tid) === p + 1));
            if (anyFall) {
              b.u8(OP.block); b.u8(VOID);
              b.u8(OP.local_get); b.uleb(L.jtIdx);
              b.u8(OP.br_table);
              b.uleb(jt.targetBbIds.length);
              for (const tid of jt.targetBbIds) {
                const q = pos.get(tid);
                b.uleb(q === p + 1 ? 0 : findDepth(q, 1));
              }
              b.uleb(defPos === p + 1 ? 0 : findDepth(defPos, 1));
              b.u8(OP.end);
            } else {
              b.u8(OP.local_get); b.uleb(L.jtIdx);
              b.u8(OP.br_table);
              b.uleb(jt.targetBbIds.length);
              for (const tid of jt.targetBbIds) b.uleb(findDepth(pos.get(tid), exDepth));
              b.uleb(findDepth(defPos, exDepth));
            }
          };
          if (!guarded) {
            emitStackBrTable(0);
          } else {
            b.u8(OP.local_get); b.uleb(L.jtIdx);
            b.u8(OP.i32_const); b.sleb32(jt.numEntries);
            b.u8(OP.i32_lt_u);
            if (jt.needsTableGuard) {
              b.u8(OP.local_get); b.uleb(L.jtTable);
              emitRelocConst(b, ctx, jt.tableAddr);
              b.u8(OP.i64_eq);
              b.u8(OP.i32_and);
            }
            ctx.branchHints.push({ off: b.bytes.length, taken: 1 });
            b.u8(OP.if_); b.u8(VOID);
            emitStackBrTable(1);
            b.u8(OP.else_);
            if (jt.kind === "ptr_table") {
              b.u8(OP.local_get); b.uleb(L.jtTable);
              b.u8(OP.local_get); b.uleb(L.jtIdx);
              b.u8(OP.i64_extend_i32_u);
              b.u8(OP.i64_const); b.sleb64(3);
              b.u8(OP.i64_shl);
              b.u8(OP.i64_add);
              b.u8(OP.i32_wrap_i64);
              b.u8(OP.i64_load); emitMemArg(b, 0, 0, 1);
              b.u8(OP.local_set); b.uleb(L.bailPc);
            } else {
              getGpr(b, L, jt.dstReg);
              b.u8(OP.local_set); b.uleb(L.bailPc);
            }
            emitIndirectBrTailCall(L.bailPc);
            b.u8(OP.end);
          }
        } else {
          getGpr(b, L, last.rn);
          b.u8(OP.local_set); b.uleb(L.bailPc);
          emitIndirectBrTailCall(L.bailPc);
        }
      } else if (last.flow === "b") {
        const tBb = analysis.bbByPc.get(last.target);
        if (tBb) emitJumpToOrig(tBb.id);
        else emitTailCallTarget(last.target, last.pc);
      } else {
        const tBb = analysis.bbByPc.get(last.target);
        const tPos = tBb && pos.has(tBb.id) ? pos.get(tBb.id) : -1;
        const fPos = fallOrigId >= 0 && pos.has(fallOrigId) ? pos.get(fallOrigId) : -1;
        emitBranchCond(b, L, last, ctx);
        if (tPos >= 0 && fPos === p + 1) {
          if (tPos !== p + 1) {
            if (tPos <= p) ctx.branchHints.push({ off: b.bytes.length, taken: 1 });
            b.u8(OP.br_if); b.uleb(findDepth(tPos));
          } else b.u8(OP.drop);
        } else if (fPos >= 0 && tPos === p + 1) {
          b.u8(OP.i32_eqz);
          if (fPos <= p) ctx.branchHints.push({ off: b.bytes.length, taken: 1 });
          b.u8(OP.br_if); b.uleb(findDepth(fPos));
        } else if (tPos >= 0 && fPos >= 0) {
          if (tPos <= p) ctx.branchHints.push({ off: b.bytes.length, taken: 1 });
          b.u8(OP.br_if); b.uleb(findDepth(tPos));
          b.u8(OP.br); b.uleb(findDepth(fPos));
        } else {
          b.u8(OP.if_); b.u8(VOID);
          if (tBb) emitJumpToOrig(tBb.id, 1);
          else emitTailCallTarget(last.target, last.pc);
          b.u8(OP.else_);
          emitJumpToOrig(fallOrigId, 1);
          b.u8(OP.end);
        }
      }

      // 3. Close loops ending at p (after body!)
      const loopsEnd = closeLoopsAt[p];
      if (loopsEnd) {
        for (let k = 0; k < loopsEnd.length; k++) {
          b.u8(OP.end);
          labelStack.pop();
        }
      }
    }
    emitDefaultReturnVals();
    b.u8(OP.end);

    analysis.stats.bailoutSites = ctx.bailoutSites;
    analysis.stats.stackified = true;
    const body = new ByteBuf();
    body.uleb(L.localDecls.length);
    for (const [cnt, ty] of L.localDecls) { body.uleb(cnt); body.u8(ty); }
    const hdrLen = body.bytes.length;
    body.raw(b.bytes);
    if (ctx.branchHints.length > 0) {
      body.branchHints = ctx.branchHints.map((h) => ({ off: hdrLen + h.off, taken: h.taken }));
    }
    return body;
  }

  // ---- CFG Dispatcher: 1-Level Flat (n <= 256), Sparse 1-Level (zero 2nd-level br_table!), OR 2-Level ----
  b.u8(OP.i32_const); b.sleb32(0);
  b.u8(OP.local_set); b.uleb(L.bb);

  if (n <= 256) {
    b.u8(OP.loop); b.u8(VOID);
    for (let i = 0; i < n; i++) { b.u8(OP.block); b.u8(VOID); }
    b.u8(OP.local_get); b.uleb(L.bb);
    b.u8(OP.br_table);
    b.uleb(n);
    for (let i = 0; i < n; i++) b.uleb(i);
    b.uleb(0);

    for (let i = 0; i < n; i++) {
      b.u8(OP.end);
      const dispDepth = n - 1 - i;
      emitGeneralBb(i, dispDepth, true);
    }
    b.u8(OP.end);
  } else if (sparsePlan) {
    const { segStarts, segIdByBb } = sparsePlan;
    const K = segStarts.length;
    b.u8(OP.loop); b.u8(VOID);
    for (let k = 0; k < K; k++) { b.u8(OP.block); b.u8(VOID); }
    b.u8(OP.local_get); b.uleb(L.bb);
    b.u8(OP.br_table);
    b.uleb(K);
    for (let k = 0; k < K; k++) b.uleb(k);
    b.uleb(0);

    for (let k = 0; k < K; k++) {
      b.u8(OP.end);
      const outerDepth = K - 1 - k;
      const segStart = segStarts[k];
      const segEnd = k + 1 < K ? segStarts[k + 1] : n;
      const activeBbs = [];
      const localSlotByBb = new Map();
      for (let bbId = segStart; bbId < segEnd; bbId++) {
        if (outlinePlan && outlinePlan.bodyBbs.has(bbId)) continue;
        localSlotByBb.set(bbId, activeBbs.length);
        activeBbs.push(bbId);
      }
      const segLen = activeBbs.length;
      // Open segLen - 1 inner blocks (ZERO inner br_table! Direct br / fallthrough inside segment!)
      for (let j = 1; j < segLen; j++) { b.u8(OP.block); b.u8(VOID); }
      for (let j = 0; j < segLen; j++) {
        if (j > 0) b.u8(OP.end);
        const innerRem = segLen - 1 - j;
        const dispDepth = outerDepth + innerRem;
        emitGeneralBb(activeBbs[j], dispDepth, false, segEnd, { k, curSlot: j, innerRem, segIdByBb, localSlotByBb });
      }
    }
    b.u8(OP.end);
  } else {
    let shift = 6; // 64
    while ((1 << shift) * (1 << shift) < n) shift++;
    const chunkSize = 1 << shift;
    const chunkMask = chunkSize - 1;
    const numGroups = Math.ceil(n / chunkSize);

    b.u8(OP.loop); b.u8(VOID);
    for (let g = 0; g < numGroups; g++) { b.u8(OP.block); b.u8(VOID); }
    b.u8(OP.local_get); b.uleb(L.bb);
    b.u8(OP.i32_const); b.sleb32(shift);
    b.u8(OP.i32_shr_u);
    b.u8(OP.br_table);
    b.uleb(numGroups);
    for (let g = 0; g < numGroups; g++) b.uleb(g);
    b.uleb(0);

    for (let g = 0; g < numGroups; g++) {
      b.u8(OP.end);
      const outerDepth = numGroups - 1 - g;
      const startBb = g * chunkSize;
      const count = Math.min(chunkSize, n - startBb);
      for (let j = 0; j < count; j++) { b.u8(OP.block); b.u8(VOID); }
      b.u8(OP.local_get); b.uleb(L.bb);
      b.u8(OP.i32_const); b.sleb32(chunkMask);
      b.u8(OP.i32_and);
      b.u8(OP.br_table);
      b.uleb(count);
      for (let j = 0; j < count; j++) b.uleb(j);
      b.uleb(0);

      for (let j = 0; j < count; j++) {
        b.u8(OP.end);
        const dispDepth = outerDepth + (count - 1 - j);
        emitGeneralBb(startBb + j, dispDepth, false, startBb + count);
      }
    }
    b.u8(OP.end);
  }

  emitDefaultReturnVals();
  b.u8(OP.end);

  analysis.stats.bailoutSites = ctx.bailoutSites;
  const body = new ByteBuf();
  body.uleb(L.localDecls.length);
  for (const [cnt, ty] of L.localDecls) {
    body.uleb(cnt);
    body.u8(ty);
  }
  const hdrLen = body.bytes.length;
  body.raw(b.bytes);
  if (ctx.branchHints.length > 0) {
    body.branchHints = ctx.branchHints.map((h) => ({ off: hdrLen + h.off, taken: h.taken }));
  }
  return body;
}

// ---- Wave 17: CPython-3.14-Style Wasm3 Tail-Call Threaded Switch Splitting (`return_call_ref` / `return_call`) ----
// Splits giant switch/interpreter functions (>= 1500 insns, >= 16 unique jump-table cases — e.g.
// `sqlite3VdbeExec` 185c/9991i and `JS_CallInternal` 277jt/12177i!) into compact per-opcode Wasm
// tail-call handlers passing the 5 hottest loop-carried VM regs + `framePtr` directly in Cranelift's
// ARM64 `tail` CC 6-register window (`x2..x7`, 0 stack args!) and ending in per-opcode `return_call_ref`!

function buildTailSplitPlan(info, analysis, calleeMap) {
  if (info.isIntrinsic || info.canBailout) return null;
  if (analysis.insns.length < 1500) return null;
  if (!analysis.jumpTables || analysis.jumpTables.length === 0) return null;
  if ((analysis.stats.unresolvedIndirectBranches || 0) > 0) return null;

  const blocks = analysis.blocks;
  const n = blocks.length;

  // Pick primary jump table (most unique target BBs, >= 16)
  let mainJt = null;
  let mainJtUnique = 0;
  for (const jt of analysis.jumpTables) {
    const u = new Set(jt.targetBbIds).size;
    if (u > mainJtUnique) {
      mainJtUnique = u;
      mainJt = jt;
    }
  }
  if (!mainJt || mainJtUnique < 16) return null;

  // 1. Seed chunk roots: entry BB 0 + ALL jump-table targets + defaults
  const roots = new Set([0]);
  for (const jt of analysis.jumpTables) {
    for (const t of jt.targetBbIds) roots.add(t);
    if (jt.defaultBbId >= 0) roots.add(jt.defaultBbId);
  }

  // Detect inlineable centralized switch-dispatch tail (e.g. SQLite `BB 30 -> BB 31 -> BB 32`)!
  // Every opcode handler jumping to p0/p1/brBb gets the tiny 4-9 insn dispatch inlined so it ends
  // directly in its OWN `table.get $tcTbl; return_call_ref $tcSig` (per-opcode M5 BTB prediction!).
  const inlineTail = new Map(); // rootBb -> Array<bbId> ending at mainJtBrBb
  const mainJtBrBb = analysis.insns[mainJt.brIdx].bbId;
  const isPureDispatchBb = (bbId, maxInsns) => {
    const bb = blocks[bbId];
    if (!bb || bb.insns.length === 0 || bb.insns.length > maxInsns) return false;
    for (const ins of bb.insns) {
      if (ins.flow === "bl" || ins.flow === "blr" || ins.flow === "svc") return false;
      if (ins.mem && ins.mem.isStore) return false;
      if (insnMayBailoutLocally(ins)) return false;
    }
    return true;
  };
  if (
    mainJt.kind === "rel_table" &&
    analysis.jumpTables.length === 1 &&
    mainJtBrBb !== 0 &&
    isPureDispatchBb(mainJtBrBb, 8)
  ) {
    roots.add(mainJtBrBb);
    inlineTail.set(mainJtBrBb, [mainJtBrBb]);
    if (blocks[mainJtBrBb].preds.length === 1) {
      const p1 = blocks[mainJtBrBb].preds[0];
      if (p1 !== 0 && p1 !== mainJtBrBb && isPureDispatchBb(p1, 8)) {
        const p1Succs = blocks[p1].succs;
        if (p1Succs.includes(mainJtBrBb) && p1Succs.length <= 2) {
          roots.add(p1);
          inlineTail.set(p1, [p1, mainJtBrBb]);
          const otherSucc = p1Succs.find((s) => s !== mainJtBrBb);
          if (
            otherSucc !== undefined && otherSucc !== 0 && otherSucc !== p1 &&
            blocks[otherSucc].succs.length === 1 && blocks[otherSucc].succs[0] === p1 &&
            isPureDispatchBb(otherSucc, 4)
          ) {
            roots.add(otherSucc);
            inlineTail.set(otherSucc, [otherSucc, p1, mainJtBrBb]);
          }
        }
      }
    }
  }

  // 2. Iteratively promote shared merge BBs (reachable from >= 2 roots without crossing a root)
  let owners;
  let changed = true;
  let guard = 0;
  while (changed && guard < 64) {
    changed = false;
    guard++;
    owners = Array.from({ length: n }, () => new Set());
    for (const r of roots) {
      const stk = [r];
      owners[r].add(r);
      while (stk.length > 0) {
        const u = stk.pop();
        for (const s of blocks[u].succs) {
          if (roots.has(s)) continue;
          if (!owners[s].has(r)) {
            owners[s].add(r);
            stk.push(s);
          }
        }
      }
    }
    for (let b = 0; b < n; b++) {
      if (!roots.has(b) && owners[b].size > 1) {
        roots.add(b);
        changed = true;
      }
    }
    // Goldilocks size cap: split any oversized chunk (> 120 BBs) at midpoint internal BB
    if (!changed) {
      const bbsByRoot = new Map();
      for (const r of roots) bbsByRoot.set(r, []);
      for (let b = 0; b < n; b++) {
        if (owners[b].size === 1) bbsByRoot.get([...owners[b]][0]).push(b);
      }
      for (const [r, list] of bbsByRoot.entries()) {
        if (list.length > 120) {
          const mid = list[list.length >> 1];
          if (mid !== r && !roots.has(mid)) {
            roots.add(mid);
            changed = true;
          }
        }
      }
    }
  }

  // Build final chunk list (sorted by rootBb, with rootBb === 0 first!)
  const sortedRoots = [...roots].sort((a, b) => a - b);
  const bbsByRoot = new Map();
  for (const r of sortedRoots) bbsByRoot.set(r, []);
  for (let b = 0; b < n; b++) {
    if (owners[b].size === 1) {
      const r = [...owners[b]][0];
      bbsByRoot.get(r).push(b);
    }
  }

  // 3. Exact whole-function per-BB GPR + Vec liveness (including BL/BLR/tail-call uses, excluding elided CS!)
  const elideAct = (ins) => {
    if (!info.enableSroa || !analysis.sroa) return null;
    const e = analysis.sroa.accessActionByInsn.get(ins.idx);
    if (!e) return null;
    return {
      h0: e.h0?.kind === "elide_cs" ? e.h0 : null,
      h1: e.h1?.kind === "elide_cs" ? e.h1 : null,
    };
  };
  const gprGen = new Uint32Array(n);
  const gprKill = new Uint32Array(n);
  const vecGen = new Uint32Array(n);
  const vecKill = new Uint32Array(n);
  const gprUseFreq = new Int32Array(32);
  const gprDefFreq = new Int32Array(32);

  const insnEffUseGprMask = (ins) => {
    if (ins.flow === "bl") {
      const cm = calleeMap.get(ins.target);
      return cm ? (((cm.inGprMask ?? 0xff) | (cm.needsSp ? 0x80000000 : 0)) >>> 0) : 0x800001ff;
    }
    if (ins.op === "blr") {
      const cm = ins.staticBlrTarget != null ? calleeMap.get(ins.staticBlrTarget) : null;
      const base = cm ? (((cm.inGprMask ?? 0xff) | (cm.needsSp ? 0x80000000 : 0)) >>> 0) : 0x800001ff;
      return (base | (1 << ins.rn)) >>> 0;
    }
    if (ins.op === "svc" || insnMayBailoutLocally(ins)) return 0xffffffff;
    const el = elideAct(ins);
    let m = 0;
    for (const r of insnUseGprs(ins)) {
      if (el && ins.mem && ins.mem.isStore && !ins.mem.isVec) {
        if (el.h0 && r === ins.rt && (!ins.mem.isPair || r !== ins.rt2 || el.h1)) continue;
        if (el.h1 && ins.mem.isPair && r === ins.rt2 && r !== ins.rt) continue;
      }
      m = (m | (1 << r)) >>> 0;
    }
    return m;
  };
  const insnEffDefGprMask = (ins) => {
    const el = elideAct(ins);
    let m = 0;
    for (const r of insnDefGprs(ins)) {
      if (el && ins.mem && ins.mem.isLoad && !ins.mem.isVec) {
        if (el.h0 && r === ins.rt && (!ins.mem.isPair || r !== ins.rt2 || el.h1)) continue;
        if (el.h1 && ins.mem.isPair && r === ins.rt2 && r !== ins.rt) continue;
      }
      m = (m | (1 << r)) >>> 0;
    }
    return m;
  };
  const insnEffUseVecMask = (ins) => {
    if (ins.flow === "bl") {
      const cm = calleeMap.get(ins.target);
      return cm ? ((cm.inVecMask ?? (cm.usesFpRegs ? 0xff : 0)) >>> 0) : 0xff;
    }
    if (ins.op === "blr") {
      const cm = ins.staticBlrTarget != null ? calleeMap.get(ins.staticBlrTarget) : null;
      return cm ? ((cm.inVecMask ?? (cm.usesFpRegs ? 0xff : 0)) >>> 0) : 0xff;
    }
    if (ins.op === "svc" || insnMayBailoutLocally(ins)) return analysis.abi.usesFpRegs ? 0xffffffff : 0;
    const el = elideAct(ins);
    let m = 0;
    for (const r of insnUseVecs(ins)) {
      if (el && ins.mem && ins.mem.isStore && ins.mem.isVec) {
        if (el.h0 && r === ins.rt && (!ins.mem.isPair || r !== ins.rt2 || el.h1)) continue;
        if (el.h1 && ins.mem.isPair && r === ins.rt2 && r !== ins.rt) continue;
      }
      m = (m | (1 << r)) >>> 0;
    }
    return m;
  };
  const insnEffDefVecMask = (ins) => {
    const el = elideAct(ins);
    let m = 0;
    for (const r of insnDefVecs(ins)) {
      if (el && ins.mem && ins.mem.isLoad && ins.mem.isVec) {
        if (el.h0 && r === ins.rt && (!ins.mem.isPair || r !== ins.rt2 || el.h1)) continue;
        if (el.h1 && ins.mem.isPair && r === ins.rt2 && r !== ins.rt) continue;
      }
      m = (m | (1 << r)) >>> 0;
    }
    if (ins.flow === "bl" || ins.op === "blr") {
      // Caller-clobbered v0..v7, v16..v31
      m = (m | 0xffff00ff) >>> 0;
    }
    return m;
  };

  const retGprSeed = (1 | (info.returnsX1 ? 2 : 0) | (info.returnsX23 ? 0xc : 0)) >>> 0;
  const retVecSeed = (info.returnsVecMask ?? 0) >>> 0;
  const exitGprSeed = new Uint32Array(n);
  const exitVecSeed = new Uint32Array(n);

  for (let i = 0; i < n; i++) {
    let gg = 0, gk = 0, vg = 0, vk = 0;
    const bb = blocks[i];
    for (const ins of bb.insns) {
      const um = insnEffUseGprMask(ins);
      const dm = insnEffDefGprMask(ins);
      gg = (gg | (um & ~gk)) >>> 0;
      gk = (gk | dm) >>> 0;
      for (let r = 0; r < 32; r++) {
        if (um & (1 << r)) gprUseFreq[r]++;
        if (dm & (1 << r)) gprDefFreq[r]++;
      }
      if (analysis.abi.usesFpRegs) {
        const vu = insnEffUseVecMask(ins);
        const vd = insnEffDefVecMask(ins);
        vg = (vg | (vu & ~vk)) >>> 0;
        vk = (vk | vd) >>> 0;
      }
    }
    gprGen[i] = gg; gprKill[i] = gk;
    vecGen[i] = vg; vecKill[i] = vk;

    const last = bb.insns[bb.insns.length - 1];
    if (last) {
      if (last.flow === "ret") {
        exitGprSeed[i] = retGprSeed;
        exitVecSeed[i] = retVecSeed;
      } else if ((last.flow === "b" || last.flow === "bcond" || last.flow === "cbz" || last.flow === "tbz") && last.target >= 0 && !analysis.bbByPc.has(last.target)) {
        const cm = calleeMap.get(last.target);
        exitGprSeed[i] = cm ? (((cm.inGprMask ?? 0xff) | (cm.needsSp ? 0x80000000 : 0)) >>> 0) : 0x800001ff;
        exitVecSeed[i] = cm ? ((cm.inVecMask ?? (cm.usesFpRegs ? 0xff : 0)) >>> 0) : (analysis.abi.usesFpRegs ? 0xff : 0);
      } else if (last.flow === "br" && !bb.jumpTable) {
        exitGprSeed[i] = 0x800001ff;
        exitVecSeed[i] = analysis.abi.usesFpRegs ? 0xff : 0;
      }
    }
  }

  const bbLiveInGpr = new Uint32Array(n);
  const bbLiveInVec = new Uint32Array(n);
  let lChg = true;
  let lGuard = 0;
  while (lChg && lGuard < 128) {
    lChg = false;
    lGuard++;
    for (let i = n - 1; i >= 0; i--) {
      let outG = exitGprSeed[i];
      let outV = exitVecSeed[i];
      for (const s of blocks[i].succs) {
        outG = (outG | bbLiveInGpr[s]) >>> 0;
        outV = (outV | bbLiveInVec[s]) >>> 0;
      }
      const inG = (gprGen[i] | (outG & ~gprKill[i])) >>> 0;
      const inV = (vecGen[i] | (outV & ~vecKill[i])) >>> 0;
      if (inG !== bbLiveInGpr[i] || inV !== bbLiveInVec[i]) {
        bbLiveInGpr[i] = inG;
        bbLiveInVec[i] = inV;
        lChg = true;
      }
    }
  }

  // 4. Select the 5 hottest cross-chunk VM state GPRs for Cranelift ARM64 `tail` CC (`x2..x6`, `framePtr` in `x7`)!
  const rootLiveCount = new Int32Array(32);
  let allRootLiveGpr = 0;
  let allRootLiveVec = 0;
  let anyRootFlagLive = false;
  for (const r of sortedRoots) {
    allRootLiveGpr = (allRootLiveGpr | bbLiveInGpr[r]) >>> 0;
    allRootLiveVec = (allRootLiveVec | bbLiveInVec[r]) >>> 0;
    if (blocks[r].flagLiveIn !== 0) anyRootFlagLive = true;
    for (let g = 0; g < 32; g++) {
      if (bbLiveInGpr[r] & (1 << g)) rootLiveCount[g]++;
    }
  }

  const hotGprs = [];
  if (info.needsSp && (allRootLiveGpr & 0x80000000)) hotGprs.push(31);
  const cands = [];
  for (let g = 0; g < 31; g++) {
    if (!(allRootLiveGpr & (1 << g))) continue;
    // Prefer registers that are BOTH live across many chunks AND frequently read/mutated!
    // (Read-only prologue constants like x19/x29 have defFreq <= 2 -> cheap in framePtr, 0 stores on exit!)
    const isMutated = gprDefFreq[g] > 3 ? 2 : 1;
    const score = (gprUseFreq[g] + 2 * gprDefFreq[g]) * isMutated * (rootLiveCount[g] > 2 ? 4 : 1);
    cands.push({ g, score });
  }
  cands.sort((a, b) => b.score - a.score);
  for (const c of cands) {
    if (hotGprs.length >= 5) break;
    hotGprs.push(c.g);
  }
  // Pad to 5 hotGprs (if fewer than 5 live regs exist)
  for (let g = 0; hotGprs.length < 5 && g < 31; g++) {
    if (!hotGprs.includes(g)) hotGprs.push(g);
  }
  let hotGprMask = 0;
  for (const g of hotGprs) hotGprMask = (hotGprMask | (1 << g)) >>> 0;

  // 5. Assign exact memory 0 `[framePtr + off]` layout for cold cross-chunk GPRs & Vecs
  const coldRootLiveGpr = (allRootLiveGpr & ~hotGprMask) >>> 0;
  const gprOff = new Int32Array(32).fill(-1);
  const vecOff = new Int32Array(32).fill(-1);
  let off = 8; // [0..4] = regsPtr, [4..8] = nzcv
  for (let g = 0; g < 32; g++) {
    if (coldRootLiveGpr & (1 << g)) {
      gprOff[g] = off;
      off += 8;
    }
  }
  off = (off + 15) & ~15;
  for (let v = 0; v < 32; v++) {
    if (allRootLiveVec & (1 << v)) {
      vecOff[v] = off;
      off += 16;
    }
  }
  const frameBytes = Math.max(16, (off + 15) & ~15);

  // Union of live-in regs across all mainJt targets (for direct `return_call_ref`)
  let mainJtUnionGpr = 0;
  let mainJtUnionVec = 0;
  let mainJtAnyFlagLive = false;
  for (const t of new Set(mainJt.targetBbIds)) {
    mainJtUnionGpr = (mainJtUnionGpr | bbLiveInGpr[t]) >>> 0;
    mainJtUnionVec = (mainJtUnionVec | bbLiveInVec[t]) >>> 0;
    if (blocks[t].flagLiveIn !== 0) mainJtAnyFlagLive = true;
  }

  // Build chunk descriptors
  const chunks = sortedRoots.map((rootBb, idx) => {
    const bbs = bbsByRoot.get(rootBb);
    // Ensure rootBb is at index 0 of bbs!
    const orderedBbs = [rootBb, ...bbs.filter((b) => b !== rootBb)];
    // Determine which inline tails this chunk will emit
    const extraTailBbs = new Set();
    for (const bId of orderedBbs) {
      for (const s of blocks[bId].succs) {
        if (s !== rootBb && inlineTail.has(s)) {
          for (const tb of inlineTail.get(s)) extraTailBbs.add(tb);
        }
      }
    }
    let usedG = 0, defG = 0, usedV = 0, defV = 0;
    let usesFp = false, needsRegsPtr = false, usesUnifiedVec = false;
    const allChunkBbs = [...orderedBbs, ...extraTailBbs];
    for (const bId of allChunkBbs) {
      const bb = blocks[bId];
      if (bb.jumpTable && (bb.jumpTable.needsTableGuard || bb.jumpTable.kind === "ptr_table")) {
        needsRegsPtr = true;
      }
      for (const ins of bb.insns) {
        usedG = (usedG | insnEffUseGprMask(ins)) >>> 0;
        defG = (defG | insnEffDefGprMask(ins)) >>> 0;
        if (analysis.abi.usesFpRegs) {
          const vu = insnEffUseVecMask(ins);
          const vd = insnEffDefVecMask(ins);
          usedV = (usedV | vu) >>> 0;
          defV = (defV | vd) >>> 0;
          if (vu || vd) usesFp = true;
        }
        if (ins.flow === "bl") {
          const cm = calleeMap.get(ins.target);
          if (!cm || cm.needsRegsPtr || cm.returnsX23 || cm.returnsVecMask) needsRegsPtr = true;
        } else if (ins.op === "blr") {
          const cm = ins.staticBlrTarget != null ? calleeMap.get(ins.staticBlrTarget) : null;
          if (!cm || cm.needsRegsPtr || cm.returnsX23 || cm.returnsVecMask) needsRegsPtr = true;
        } else if (ins.op === "svc" || ins.op === "mrs" || ins.op === "msr" || insnMayBailoutLocally(ins)) {
          needsRegsPtr = true;
        } else if (ins.flow === "ret") {
          if (info.returnsX23 || info.returnsVecMask) needsRegsPtr = true;
        } else if (ins.flow === "b" && ins.target >= 0 && !analysis.bbByPc.has(ins.target)) {
          const cm = calleeMap.get(ins.target);
          if (!cm || cm.needsRegsPtr) needsRegsPtr = true;
        }
      }
    }
    if (usesFp && analysis.abi.unifiedVec) usesUnifiedVec = true;
    // Include hotGprs in allocGprMask (they're params anyway); include all used/def GPRs + x0/x1
    const touchedG = (usedG | defG) >>> 0;
    const touchedV = (usedV | defV) >>> 0;
    const entryLoadColdGpr = (touchedG & bbLiveInGpr[rootBb] & ~hotGprMask) >>> 0;
    const entryLoadColdVec = (touchedV & bbLiveInVec[rootBb]) >>> 0;
    const allocGprMask = (hotGprMask | touchedG | 0x3) >>> 0;
    const allocVecMask = usesFp ? touchedV : 0;

    return {
      idx,
      rootBb,
      bbs: orderedBbs,
      bbSet: new Set(orderedBbs),
      funcIdx: -1,
      usedGprMask: usedG,
      defGprMask: defG,
      touchedGprMask: touchedG,
      usedVecMask: usedV,
      defVecMask: defV,
      touchedVecMask: touchedV,
      entryLoadColdGpr,
      entryLoadColdVec,
      allocGprMask,
      allocVecMask,
      usesFpRegs: usesFp,
      unifiedVec: usesUnifiedVec,
      needsRegsPtr: needsRegsPtr && info.needsRegsPtr,
      flagLiveIn: blocks[rootBb].flagLiveIn !== 0,
    };
  });

  const chunkByRoot = new Map(chunks.map((c) => [c.rootBb, c]));
  return {
    info,
    analysis,
    mainJt,
    mainJtBrBb,
    inlineTail,
    chunks,
    chunkByRoot,
    hotGprs,
    hotGprMask,
    coldRootLiveGpr,
    allRootLiveVec,
    anyRootFlagLive,
    gprOff,
    vecOff,
    frameBytes,
    bbLiveInGpr,
    bbLiveInVec,
    mainJtUnionGpr,
    mainJtUnionVec,
    mainJtAnyFlagLive,
    tcTypeIdx: -1,
    tcTableIdx: -1,
  };
}

// Emit entry wrapper `$fn_int` for a tail-call split function:
// allocates scratch frame on `$g_tc_sp`, stores cold live-in regs, and `return_call`s `$chunk_0`!
function emitTailSplitEntryBody(info, plan, modCtx) {
  const analysis = info.analysis;
  const L = makeLocalMap(true, Boolean(analysis.abi.unifiedVec), Boolean(analysis.abi.usesFpRegs), info, null);
  const b = new ByteBuf();
  const lv = analysis.liveness;
  const paramGprMask = ((info.inGprMask | (info.needsSp ? 0x80000000 : 0)) >>> 0);
  const elidedCsGpr = info.enableSroa && analysis.sroa ? (analysis.sroa.elidedCalleeGprMask >>> 0) : 0;
  const elidedCsVec = info.enableSroa && analysis.sroa ? (analysis.sroa.elidedCalleeVecMask >>> 0) : 0;
  const opaqueGpr = (!info.hasLocalStepFallback) ? ((lv.opaqueCalleeGprMask ?? 0) >>> 0) : 0;
  const opaqueVec = (!info.hasLocalStepFallback) ? ((lv.opaqueCalleeVecMask ?? 0) >>> 0) : 0;
  const needsX30Entry = Boolean(info.readsX30);
  const entryLoadGprMask = (((lv.liveInGprs & ~paramGprMask & 0x7fffffff & ~elidedCsGpr & ~opaqueGpr) & (needsX30Entry ? 0x7fffffff : 0x3fffffff)) >>> 0);
  const passthroughVecLoad = ((lv.retPassthroughVecs ?? 0) & (info.returnsVecMask ?? 0)) >>> 0;
  const entryLoadVecMask = analysis.abi.usesFpRegs
    ? ((((lv.liveInVecs | passthroughVecLoad) & ~elidedCsVec & ~opaqueVec)) >>> 0)
    : 0;

  if (entryLoadGprMask !== 0 || entryLoadVecMask !== 0) {
    emitLoadKwRegs(b, L, entryLoadGprMask, entryLoadVecMask);
  }

  // framePtr = global.get $g_tc_sp; global.set $g_tc_sp (framePtr + frameBytes)
  const F_PTR = L.va32;
  b.u8(OP.global_get); b.uleb(modCtx.tcSpGlobalIdx);
  b.u8(OP.local_tee); b.uleb(F_PTR);
  b.u8(OP.i32_const); b.sleb32(plan.frameBytes);
  b.u8(OP.i32_add);
  b.u8(OP.global_set); b.uleb(modCtx.tcSpGlobalIdx);

  // Store regsPtr at [framePtr + 0]
  if (info.needsRegsPtr && L.regsPtr >= 0) {
    b.u8(OP.local_get); b.uleb(F_PTR);
    b.u8(OP.local_get); b.uleb(L.regsPtr);
    b.u8(OP.i32_store); emitMemArg(b, 2, 0, 0);
  }

  // Store cold entry GPRs live into chunk 0
  const initGprs = ((paramGprMask | entryLoadGprMask) & plan.bbLiveInGpr[0] & ~plan.hotGprMask) >>> 0;
  for (let g = 0; g < 32; g++) {
    if ((initGprs & (1 << g)) && plan.gprOff[g] >= 0) {
      b.u8(OP.local_get); b.uleb(F_PTR);
      getGpr(b, L, g, true);
      b.u8(OP.i64_store); emitMemArg(b, 3, plan.gprOff[g], 0);
    }
  }
  // Store cold entry Vecs live into chunk 0
  const initVecs = (entryLoadVecMask & plan.bbLiveInVec[0]) >>> 0;
  if (initVecs !== 0 && L.usesFpRegs) {
    for (let v = 0; v < 32; v++) {
      if ((initVecs & (1 << v)) && plan.vecOff[v] >= 0) {
        if (!L.unifiedVec) {
          if (L.d[v] < 0) continue;
          b.u8(OP.local_get); b.uleb(F_PTR);
          b.u8(OP.local_get); b.uleb(L.d[v]);
          b.u8(OP.f64_store); emitMemArg(b, 3, plan.vecOff[v], 0);
        } else {
          if (L.v[v] < 0) continue;
          b.u8(OP.local_get); b.uleb(F_PTR);
          b.u8(OP.local_get); b.uleb(L.v[v]);
          emitSimd(b, OP.v128_store); emitMemArg(b, 4, plan.vecOff[v], 0);
        }
      }
    }
  }

  // Tail-call chunk 0 passing the 5 hottest VM regs + framePtr in x2..x7!
  for (const g of plan.hotGprs) {
    if ((paramGprMask | entryLoadGprMask) & (1 << g)) getGpr(b, L, g, true);
    else { b.u8(OP.i64_const); b.sleb64(0); }
  }
  b.u8(OP.local_get); b.uleb(F_PTR);
  b.u8(OP.return_call); b.uleb(plan.chunkByRoot.get(0).funcIdx);
  b.u8(OP.end);

  const body = new ByteBuf();
  body.uleb(L.localDecls.length);
  for (const [cnt, ty] of L.localDecls) { body.uleb(cnt); body.u8(ty); }
  body.raw(b.bytes);
  return body;
}

// Emit one compact tail-call chunk `$chunk_k(h0, h1, h2, h3, h4, framePtr) -> result(fn)`!
function emitTailSplitChunkBody(info, plan, chunk, calleeMap, modCtx) {
  const analysis = info.analysis;
  const blocks = analysis.blocks;
  const nTotal = blocks.length;

  // Build compact per-chunk local map: params 0..4 = hotGprs[0..4], param 5 = framePtr
  const L = {
    regABI: true,
    unifiedVec: chunk.unifiedVec,
    usesFpRegs: chunk.usesFpRegs,
    gpr: new Array(32).fill(-1),
    d: new Array(32).fill(-1),
    v: new Array(32).fill(-1),
    sroaSlot: [],
    regsPtr: -1,
    permBase: -1,
    framePtr: 5,
    localDecls: [],
  };
  for (let i = 0; i < 5; i++) L.gpr[plan.hotGprs[i]] = i;
  let idx = 6;
  const addLocals = (count, type) => {
    const start = idx;
    if (count > 0) { L.localDecls.push([count, type]); idx += count; }
    return start;
  };
  const missingGprs = [];
  for (let r = 0; r < 32; r++) {
    if (L.gpr[r] < 0 && (chunk.allocGprMask & (1 << r))) missingGprs.push(r);
  }
  if (missingGprs.length > 0) {
    const st = addLocals(missingGprs.length, I64);
    for (let i = 0; i < missingGprs.length; i++) L.gpr[missingGprs[i]] = st + i;
  }
  if (chunk.usesFpRegs) {
    const usedVecs = [];
    for (let r = 0; r < 32; r++) if (chunk.allocVecMask & (1 << r)) usedVecs.push(r);
    if (!chunk.unifiedVec) {
      const st = addLocals(usedVecs.length, F64);
      for (let i = 0; i < usedVecs.length; i++) L.d[usedVecs[i]] = st + i;
    } else {
      const st = addLocals(usedVecs.length, V128);
      for (let i = 0; i < usedVecs.length; i++) L.v[usedVecs[i]] = st + i;
      const vt = addLocals(4, V128);
      L.vtmp0 = vt; L.vtmp1 = vt + 1; L.vtmp2 = vt + 2; L.vtmp3 = vt + 3;
    }
  }
  const i64Tmp = addLocals(11, I64);
  L.va = i64Tmp; L.tmp0 = i64Tmp + 1; L.tmp1 = i64Tmp + 2; L.tmp2 = i64Tmp + 3;
  L.tmp3 = i64Tmp + 4; L.tmp4 = i64Tmp + 5; L.jtTable = i64Tmp + 6;
  L.callRes = i64Tmp + 7; L.bailPc = i64Tmp + 8; L.selOld0 = i64Tmp + 9; L.selOld1 = i64Tmp + 10;

  const i32Tmp = addLocals(19, I32);
  L.bb = i32Tmp; L.nzcv = i32Tmp + 1; L.cmp = i32Tmp + 2; L.va32 = i32Tmp + 3;
  L.itmp0 = i32Tmp + 4; L.itmp1 = i32Tmp + 5; L.itmp2 = i32Tmp + 6; L.hoistOk = i32Tmp + 7;
  L.vpn = i32Tmp + 8; L.vpnEnd = i32Tmp + 9; L.jtIdx = i32Tmp + 10; L.callStatus = i32Tmp + 11;
  L.bailReason = i32Tmp + 12; L.selCond = i32Tmp + 13;
  L.base32 = [i32Tmp + 14, i32Tmp + 15, i32Tmp + 16, i32Tmp + 17];
  L.regsPtr = chunk.needsRegsPtr ? (i32Tmp + 18) : -1;

  if (chunk.usesFpRegs) {
    const f64Tmp = addLocals(2, F64);
    L.ftmp0 = f64Tmp; L.ftmp1 = f64Tmp + 1;
    const f32Tmp = addLocals(2, F32);
    L.stmp0 = f32Tmp; L.stmp1 = f32Tmp + 1;
  }

  const b = new ByteBuf();
  const insnByIdx = new Map();
  for (const insn of analysis.insns) insnByIdx.set(insn.idx, insn);

  const ctx = {
    mode: "whole-fn-hoist",
    abiVersion: 2,
    hwMemDirect: true,
    hasRoMem2: Boolean(modCtx.hasRoMem2),
    useTypedFuncRefs: Boolean(modCtx.useTypedFuncRefs),
    isPie: Boolean(modCtx.isPie),
    hostHelpers: modCtx.hostHelpers,
    segValidGlobalIdx: modCtx.segValidGlobalIdx,
    elfBaseGlobalIdx: modCtx.elfBaseGlobalIdx,
    exclAddrGlobalIdx: modCtx.exclAddrGlobalIdx ?? -1,
    exclSizeGlobalIdx: modCtx.exclSizeGlobalIdx ?? -1,
    hasLocalExcl: analysis.insns.some((i) => i.op === "stxr" || i.op === "stxp"),
    lookupPcFuncIdx: modCtx.lookupPcFuncIdx,
    tblTypeIdx: modCtx.tblTypeIdx ?? 0,
    tblReturnsX1: Boolean(modCtx.tblReturnsX1),
    tblHasStatus: modCtx.tblHasStatus !== false,
    anyTblReadsX30: Boolean(modCtx.anyTblReadsX30),
    dispatchCallIdx: modCtx.dispatchCallIdx,
    coldBlrDispatchIdx: modCtx.coldBlrDispatchIdx ?? -1,
    handleSvcIdx: modCtx.handleSvcIdx,
    stepFallbackIdx: modCtx.stepFallbackIdx,
    recordBlrIdx: modCtx.recordBlrIdx ?? -1,
    blrProfileMap: modCtx.blrProfileMap || null,
    jtHelperByKey: modCtx.jtHelperByKey,
    jtLutByKey: modCtx.jtLutByKey || null,
    insnByIdx,
    calleeMap,
    umaxvAnyTrueSet: new Set(),
    flushGprMask: chunk.touchedGprMask,
    flushVecMask: chunk.touchedVecMask,
    touchedGprMask: chunk.touchedGprMask,
    touchedVecMask: chunk.touchedVecMask,
    defVecs: chunk.defVecMask,
    calleeSavedWrittenMask: (chunk.defGprMask & 0x3ff80000) >>> 0,
    spHoisted: false,
    sroa: analysis.sroa,
    enableSroa: info.enableSroa,
    enableNonLeafSroa: false,
    disableSroaLocals: true, // keep Rule A elide_cs, keep Rule B stack locals on guest stack across chunks
    deadSpAdjust: false,
    canBailout: false,
    readsX30: Boolean(info.readsX30),
    returnsX1: Boolean(info.returnsX1),
    returnsX23: Boolean(info.returnsX23),
    returnsVecMask: info.returnsVecMask ?? 0,
    bbBase32: null,
    branchHints: [],
    bailoutSites: 0,
  };

  // ---- Chunk Entry: Load ONLY needed regsPtr + cold live-in regs from [framePtr + off] ----
  if (chunk.needsRegsPtr && L.regsPtr >= 0) {
    b.u8(OP.local_get); b.uleb(L.framePtr);
    b.u8(OP.i32_load); emitMemArg(b, 2, 0, 0);
    b.u8(OP.local_set); b.uleb(L.regsPtr);
  }
  if (chunk.flagLiveIn) {
    b.u8(OP.local_get); b.uleb(L.framePtr);
    b.u8(OP.i32_load); emitMemArg(b, 2, 4, 0);
    b.u8(OP.local_set); b.uleb(L.nzcv);
  }
  for (let g = 0; g < 32; g++) {
    if ((chunk.entryLoadColdGpr & (1 << g)) && plan.gprOff[g] >= 0) {
      b.u8(OP.local_get); b.uleb(L.framePtr);
      b.u8(OP.i64_load); emitMemArg(b, 3, plan.gprOff[g], 0);
      b.u8(OP.local_set); b.uleb(L.gpr[g]);
    }
  }
  if (chunk.entryLoadColdVec !== 0 && L.usesFpRegs) {
    for (let v = 0; v < 32; v++) {
      if ((chunk.entryLoadColdVec & (1 << v)) && plan.vecOff[v] >= 0) {
        b.u8(OP.local_get); b.uleb(L.framePtr);
        if (!L.unifiedVec) {
          b.u8(OP.f64_load); emitMemArg(b, 3, plan.vecOff[v], 0);
          b.u8(OP.local_set); b.uleb(L.d[v]);
        } else {
          emitSimd(b, OP.v128_load); emitMemArg(b, 4, plan.vecOff[v], 0);
          b.u8(OP.local_set); b.uleb(L.v[v]);
        }
      }
    }
  }

  const emitBbInsns = (bb, bodyEnd) => {
    if (bodyEnd <= 1) {
      ctx.bbBase32 = null;
      for (let k = 0; k < bodyEnd; k++) emitInsn(b, L, bb.insns[k], ctx, true);
      return;
    }
    const baseCounts = new Int32Array(32);
    const hotRegs = new Set();
    for (let k = 0; k < bodyEnd; k++) {
      const ins = bb.insns[k];
      if (ins.mem && ins.mem.mode !== "lit" && !ins.roConstFold && ins.rn >= 0 && ins.rn < 32) {
        baseCounts[ins.rn]++;
        if (baseCounts[ins.rn] === 2) hotRegs.add(ins.rn);
      }
      if (ins.flow === "bl" || ins.flow === "blr" || ins.flow === "svc") {
        for (let r = 0; r <= 18; r++) baseCounts[r] = 0;
        baseCounts[30] = 0;
      } else {
        for (const r of insnDefGprs(ins)) if (r >= 0 && r < 32) baseCounts[r] = 0;
      }
    }
    ctx.bbBase32 = hotRegs.size > 0 ? { hotRegs, cached: new Map(), nextSlot: 0 } : null;
    for (let k = 0; k < bodyEnd; k++) {
      const ins = bb.insns[k];
      emitInsn(b, L, ins, ctx, true);
      if (ctx.bbBase32 && ctx.bbBase32.cached.size > 0) {
        if (ins.flow === "bl" || ins.flow === "blr" || ins.flow === "svc") {
          for (let r = 0; r <= 18; r++) ctx.bbBase32.cached.delete(r);
          ctx.bbBase32.cached.delete(30);
        } else {
          const isPreSelf = ins.mem && ins.mem.mode === "pre";
          for (const r of insnDefGprs(ins)) {
            if (isPreSelf && r === ins.rn) continue;
            ctx.bbBase32.cached.delete(r);
          }
        }
      }
    }
    ctx.bbBase32 = null;
  };

  // Flush ONLY cold regs modified by this chunk that are live-in at the target!
  const emitFlushColdToFrame = (targetLiveGpr, targetLiveVec, targetFlagLive) => {
    const storeG = (chunk.defGprMask & targetLiveGpr & ~plan.hotGprMask) >>> 0;
    for (let g = 0; g < 32; g++) {
      if ((storeG & (1 << g)) && plan.gprOff[g] >= 0 && L.gpr[g] >= 0) {
        b.u8(OP.local_get); b.uleb(L.framePtr);
        b.u8(OP.local_get); b.uleb(L.gpr[g]);
        b.u8(OP.i64_store); emitMemArg(b, 3, plan.gprOff[g], 0);
      }
    }
    if (L.usesFpRegs) {
      const storeV = (chunk.defVecMask & targetLiveVec) >>> 0;
      for (let v = 0; v < 32; v++) {
        if ((storeV & (1 << v)) && plan.vecOff[v] >= 0) {
          b.u8(OP.local_get); b.uleb(L.framePtr);
          if (!L.unifiedVec) {
            if (L.d[v] < 0) continue;
            b.u8(OP.local_get); b.uleb(L.d[v]);
            b.u8(OP.f64_store); emitMemArg(b, 3, plan.vecOff[v], 0);
          } else {
            if (L.v[v] < 0) continue;
            b.u8(OP.local_get); b.uleb(L.v[v]);
            emitSimd(b, OP.v128_store); emitMemArg(b, 4, plan.vecOff[v], 0);
          }
        }
      }
    }
    if (targetFlagLive) {
      b.u8(OP.local_get); b.uleb(L.framePtr);
      b.u8(OP.local_get); b.uleb(L.nzcv);
      b.u8(OP.i32_store); emitMemArg(b, 2, 4, 0);
    }
  };

  const emitPushTailArgs = () => {
    for (const g of plan.hotGprs) getGpr(b, L, g, true);
    b.u8(OP.local_get); b.uleb(L.framePtr);
  };

  const emitPopTcSp = () => {
    b.u8(OP.local_get); b.uleb(L.framePtr);
    b.u8(OP.global_set); b.uleb(modCtx.tcSpGlobalIdx);
  };

  const emitChunkRet = () => {
    emitPopTcSp();
    let storeGpr = 0;
    if (info.returnsX23) storeGpr = (chunk.defGprMask & 0xc) >>> 0;
    const storeVec = L.usesFpRegs ? ((chunk.defVecMask & (info.returnsVecMask ?? 0)) >>> 0) : 0;
    if ((storeGpr !== 0 || storeVec !== 0) && L.regsPtr >= 0) {
      emitStoreKwRegs(b, L, storeGpr, storeVec);
    }
    getGpr(b, L, 0);
    if (info.returnsX1) getGpr(b, L, 1);
    b.u8(OP.ret);
  };

  const emitChunkExtTailCall = (targetAddr) => {
    emitPopTcSp();
    const callee = calleeMap.get(targetAddr);
    if (callee && callee.kind === "aot_fn" && callee.nativeSig) {
      const x8InParam = ((callee.inGprMask ?? 0) & (1 << 8)) !== 0;
      const storeGpr = x8InParam ? 0 : ((chunk.touchedGprMask & (1 << 8)) >>> 0);
      const cInVec = callee.inVecMask ?? (callee.usesFpRegs ? 0xff : 0);
      const storeVec = L.usesFpRegs ? ((chunk.touchedVecMask & cInVec) >>> 0) : 0;
      if ((storeGpr !== 0 || storeVec !== 0) && L.regsPtr >= 0) emitStoreKwRegs(b, L, storeGpr, storeVec);
      for (let r = 0; r <= 8; r++) if (callee.inGprMask & (1 << r)) getGpr(b, L, r);
      if (callee.needsSp) getGpr(b, L, 31, true);
      if (callee.needsRegsPtr) { b.u8(OP.local_get); b.uleb(L.regsPtr); }
      if (!callee.canBailout && Boolean(info.returnsX1) === Boolean(callee.returnsX1)) {
        b.u8(OP.return_call); b.uleb(callee.wasmFuncIdx);
      } else {
        b.u8(OP.call); b.uleb(callee.wasmFuncIdx);
        if (callee.returnsX1 && !info.returnsX1) b.u8(OP.drop);
        else if (!callee.returnsX1 && info.returnsX1) { b.u8(OP.i64_const); b.sleb64(0); }
        b.u8(OP.ret);
      }
      return;
    }
    // Unlifted external tail call -> host dispatch_call
    emitStoreKwRegs(b, L, chunk.touchedGprMask, chunk.touchedVecMask);
    b.u8(OP.local_get); b.uleb(L.regsPtr);
    emitRelocConst(b, ctx, targetAddr);
    b.u8(OP.local_tee); b.uleb(L.bailPc);
    b.u8(OP.i64_store); emitMemArg(b, 3, KW_REGS_PC_OFF, 0);
    b.u8(OP.local_get); b.uleb(L.bailPc);
    b.u8(OP.local_get); b.uleb(L.regsPtr);
    b.u8(OP.i32_const); b.sleb32(HW_PERM_BASE);
    b.u8(OP.call); b.uleb(ctx.dispatchCallIdx);
    b.u8(OP.drop);
    b.u8(OP.local_get); b.uleb(L.regsPtr);
    b.u8(OP.i64_load); emitMemArg(b, 3, KW_REGS_X_OFF, 0);
    if (info.returnsX1) {
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      b.u8(OP.i64_load); emitMemArg(b, 3, KW_REGS_X_OFF + 8, 0);
    }
    b.u8(OP.ret);
  };

  const emitChunkIndirectBrSlow = (targetLocal) => {
    emitPopTcSp();
    if (ctx.lookupPcFuncIdx >= 0) {
      b.u8(OP.local_get); b.uleb(targetLocal);
      if (ctx.elfBaseGlobalIdx >= 0 && ctx.isPie) {
        b.u8(OP.global_get); b.uleb(ctx.elfBaseGlobalIdx);
        b.u8(OP.i64_sub);
      }
      b.u8(OP.call); b.uleb(ctx.lookupPcFuncIdx);
      b.u8(OP.local_tee); b.uleb(L.itmp0);
      b.u8(OP.i32_const); b.sleb32(0);
      b.u8(OP.i32_ge_s);
      if (ctx.branchHints) ctx.branchHints.push({ off: b.bytes.length, taken: 1 });
      b.u8(OP.if_); b.u8(VOID);
      for (let r = 0; r < 8; r++) getGpr(b, L, r);
      getGpr(b, L, 31, true);
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      b.u8(OP.i32_const); b.sleb32(HW_PERM_BASE);
      b.u8(OP.local_get); b.uleb(L.itmp0);
      if (ctx.useTypedFuncRefs) {
        b.u8(OP.table_get); b.uleb(0);
        if (!ctx.tblHasStatus && Boolean(info.returnsX1) === ctx.tblReturnsX1) {
          b.u8(OP.return_call_ref); b.uleb(ctx.tblTypeIdx);
        } else {
          b.u8(OP.call_ref); b.uleb(ctx.tblTypeIdx);
          if (ctx.tblReturnsX1 && !info.returnsX1) b.u8(OP.drop);
          else if (!ctx.tblReturnsX1 && info.returnsX1) { b.u8(OP.i64_const); b.sleb64(0); }
          b.u8(OP.ret);
        }
      } else {
        b.u8(OP.call_indirect); b.uleb(ctx.tblTypeIdx); b.uleb(0);
        if (ctx.tblReturnsX1 && !info.returnsX1) b.u8(OP.drop);
        else if (!ctx.tblReturnsX1 && info.returnsX1) { b.u8(OP.i64_const); b.sleb64(0); }
        b.u8(OP.ret);
      }
      b.u8(OP.end);
    }
    emitStoreKwRegs(b, L, chunk.touchedGprMask, chunk.touchedVecMask);
    b.u8(OP.local_get); b.uleb(L.regsPtr);
    b.u8(OP.local_get); b.uleb(targetLocal);
    b.u8(OP.i64_store); emitMemArg(b, 3, KW_REGS_PC_OFF, 0);
    b.u8(OP.local_get); b.uleb(targetLocal);
    b.u8(OP.local_get); b.uleb(L.regsPtr);
    b.u8(OP.i32_const); b.sleb32(HW_PERM_BASE);
    b.u8(OP.call); b.uleb(ctx.dispatchCallIdx);
    b.u8(OP.drop);
    b.u8(OP.local_get); b.uleb(L.regsPtr);
    b.u8(OP.i64_load); emitMemArg(b, 3, KW_REGS_X_OFF, 0);
    if (info.returnsX1) {
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      b.u8(OP.i64_load); emitMemArg(b, 3, KW_REGS_X_OFF + 8, 0);
    }
    b.u8(OP.ret);
  };

  const emitDirectTailToRoot = (targetRoot) => {
    const tc = plan.chunkByRoot.get(targetRoot);
    emitFlushColdToFrame(plan.bbLiveInGpr[targetRoot], plan.bbLiveInVec[targetRoot], blocks[targetRoot].flagLiveIn !== 0);
    emitPushTailArgs();
    b.u8(OP.return_call); b.uleb(tc.funcIdx);
  };

  // Emit per-opcode Wasm3 tail-call dispatch (`table.get $tcTbl; return_call_ref $tcSig`)!
  const emitTailJtDispatch = (jt) => {
    const isMain = jt.tableAddr === plan.mainJt.tableAddr && jt.numEntries === plan.mainJt.numEntries;
    const emitFastDispatch = () => {
      if (isMain) {
        emitFlushColdToFrame(plan.mainJtUnionGpr, plan.mainJtUnionVec, plan.mainJtAnyFlagLive);
        emitPushTailArgs();
        b.u8(OP.local_get); b.uleb(L.jtIdx);
        b.u8(OP.table_get); b.uleb(plan.tcTableIdx);
        b.u8(OP.return_call_ref); b.uleb(plan.tcTypeIdx);
        return;
      }
      // Secondary jump table inside tail-split fn: compact `br_table` of `return_call $chunk_t`
      const uniqueTargets = [];
      const tToCase = new Map();
      for (const tid of jt.targetBbIds) {
        if (!tToCase.has(tid)) { tToCase.set(tid, uniqueTargets.length); uniqueTargets.push(tid); }
      }
      const m = uniqueTargets.length;
      const defTid = jt.defaultBbId >= 0 ? jt.defaultBbId : uniqueTargets[0];
      for (let u = 0; u <= m; u++) { b.u8(OP.block); b.u8(VOID); }
      b.u8(OP.local_get); b.uleb(L.jtIdx);
      b.u8(OP.br_table);
      b.uleb(jt.targetBbIds.length);
      for (const tid of jt.targetBbIds) b.uleb(tToCase.get(tid));
      b.uleb(m);
      for (let u = 0; u < m; u++) {
        b.u8(OP.end);
        emitDirectTailToRoot(uniqueTargets[u]);
      }
      b.u8(OP.end);
      emitDirectTailToRoot(defTid);
    };

    const needsSlowFallback = jt.needsTableGuard || jt.kind === "ptr_table";
    if (!needsSlowFallback) {
      if (jt.defaultBbId >= 0) {
        b.u8(OP.local_get); b.uleb(L.jtIdx);
        b.u8(OP.i32_const); b.sleb32(jt.numEntries);
        b.u8(OP.i32_ge_u);
        ctx.branchHints.push({ off: b.bytes.length, taken: 0 });
        b.u8(OP.if_); b.u8(VOID);
        emitDirectTailToRoot(jt.defaultBbId);
        b.u8(OP.end);
      }
      emitFastDispatch();
      return;
    }

    b.u8(OP.local_get); b.uleb(L.jtIdx);
    b.u8(OP.i32_const); b.sleb32(jt.numEntries);
    b.u8(OP.i32_lt_u);
    if (jt.needsTableGuard) {
      b.u8(OP.local_get); b.uleb(L.jtTable);
      emitRelocConst(b, ctx, jt.tableAddr);
      b.u8(OP.i64_eq);
      b.u8(OP.i32_and);
    }
    ctx.branchHints.push({ off: b.bytes.length, taken: 1 });
    b.u8(OP.if_); b.u8(VOID);
    emitFastDispatch();
    b.u8(OP.else_);
    if (jt.kind === "ptr_table") {
      b.u8(OP.local_get); b.uleb(L.jtTable);
      b.u8(OP.local_get); b.uleb(L.jtIdx);
      b.u8(OP.i64_extend_i32_u);
      b.u8(OP.i64_const); b.sleb64(3);
      b.u8(OP.i64_shl);
      b.u8(OP.i64_add);
      b.u8(OP.i32_wrap_i64);
      b.u8(OP.i64_load); emitMemArg(b, 0, 0, 1);
      b.u8(OP.local_set); b.uleb(L.bailPc);
    } else {
      getGpr(b, L, jt.dstReg);
      b.u8(OP.local_set); b.uleb(L.bailPc);
    }
    emitChunkIndirectBrSlow(L.bailPc);
    b.u8(OP.end);
  };

  // Emit transition to another chunk root — inlining tiny switch-dispatch tails for per-opcode BTB!
  const emitJumpToChunkRoot = (targetRoot, allowInlineTail = true) => {
    if (allowInlineTail && targetRoot !== chunk.rootBb && plan.inlineTail.has(targetRoot)) {
      const chain = plan.inlineTail.get(targetRoot);
      for (let ci = 0; ci < chain.length; ci++) {
        const tbId = chain[ci];
        const tbb = blocks[tbId];
        const last = tbb.insns[tbb.insns.length - 1];
        const isLast = ci === chain.length - 1;
        const hasTerm = last && (last.flow === "b" || last.flow === "bcond" || last.flow === "cbz" || last.flow === "tbz" || last.flow === "ret" || last.flow === "br");
        const bodyEnd = hasTerm ? tbb.insns.length - 1 : tbb.insns.length;
        emitBbInsns(tbb, bodyEnd);
        if (isLast) {
          emitTailJtDispatch(tbb.jumpTable);
          return;
        }
        const nextInChain = chain[ci + 1];
        if (hasTerm && (last.flow === "bcond" || last.flow === "cbz" || last.flow === "tbz")) {
          const takenId = analysis.bbByPc.get(last.target)?.id ?? -1;
          const fallId = tbId + 1 < nTotal ? tbId + 1 : -1;
          emitBranchCond(b, L, last, ctx);
          if (takenId === nextInChain) {
            b.u8(OP.i32_eqz);
            ctx.branchHints.push({ off: b.bytes.length, taken: 0 });
            b.u8(OP.if_); b.u8(VOID);
            emitDirectTailToRoot(fallId);
            b.u8(OP.end);
          } else {
            ctx.branchHints.push({ off: b.bytes.length, taken: 0 });
            b.u8(OP.if_); b.u8(VOID);
            emitDirectTailToRoot(takenId);
            b.u8(OP.end);
          }
        }
      }
      return;
    }
    emitDirectTailToRoot(targetRoot);
  };

  // ---- Emit Chunk Body (Single-BB fast path OR Mini-CFG Stackifier / Flat Dispatcher!) ----
  const m = chunk.bbs.length;
  const localIdxByOrig = new Map();
  for (let i = 0; i < m; i++) localIdxByOrig.set(chunk.bbs[i], i);

  const emitChunkBbTerminator = (origId, bb, emitIntraJump, extraIfDepth = 0) => {
    const last = bb.insns[bb.insns.length - 1];
    const hasTerm = last && (last.flow === "b" || last.flow === "bcond" || last.flow === "cbz" || last.flow === "tbz" || last.flow === "ret" || last.flow === "br");
    const fallOrig = origId + 1 < nTotal ? origId + 1 : -1;

    const emitTarget = (tOrig, exDepth) => {
      if (tOrig < 0) { emitChunkRet(); return; }
      if (localIdxByOrig.has(tOrig)) emitIntraJump(localIdxByOrig.get(tOrig), exDepth);
      else emitJumpToChunkRoot(tOrig);
    };

    if (!hasTerm) {
      emitTarget(fallOrig, extraIfDepth);
    } else if (last.flow === "ret") {
      emitChunkRet();
    } else if (last.flow === "br") {
      if (bb.jumpTable) emitTailJtDispatch(bb.jumpTable);
      else {
        getGpr(b, L, last.rn);
        b.u8(OP.local_set); b.uleb(L.bailPc);
        emitChunkIndirectBrSlow(L.bailPc);
      }
    } else if (last.flow === "b") {
      const tBb = analysis.bbByPc.get(last.target);
      if (tBb) emitTarget(tBb.id, extraIfDepth);
      else emitChunkExtTailCall(last.target);
    } else {
      const tBb = analysis.bbByPc.get(last.target);
      emitBranchCond(b, L, last, ctx);
      b.u8(OP.if_); b.u8(VOID);
      if (tBb) emitTarget(tBb.id, extraIfDepth + 1);
      else emitChunkExtTailCall(last.target);
      b.u8(OP.else_);
      emitTarget(fallOrig, extraIfDepth + 1);
      b.u8(OP.end);
    }
  };

  if (m === 1) {
    const origId = chunk.bbs[0];
    const bb = blocks[origId];
    const last = bb.insns[bb.insns.length - 1];
    const hasTerm = last && (last.flow === "b" || last.flow === "bcond" || last.flow === "cbz" || last.flow === "tbz" || last.flow === "ret" || last.flow === "br");
    const bodyEnd = hasTerm ? bb.insns.length - 1 : bb.insns.length;
    const isSelfLoop = bb.succs.includes(origId);
    if (isSelfLoop) {
      b.u8(OP.loop); b.u8(VOID);
      emitBbInsns(bb, bodyEnd);
      emitChunkBbTerminator(origId, bb, (_locIdx, exDepth) => { b.u8(OP.br); b.uleb(exDepth); }, 0);
      b.u8(OP.end);
    } else {
      emitBbInsns(bb, bodyEnd);
      emitChunkBbTerminator(origId, bb, () => { b.u8(OP.unreachable); }, 0);
    }
  } else {
    // Mini-CFG flat dispatcher with Direct Forward-Branch Bypass (chunks are compact: median 6-17 insns, <= 120 BBs!)
    b.u8(OP.i32_const); b.sleb32(0);
    b.u8(OP.local_set); b.uleb(L.bb);
    b.u8(OP.loop); b.u8(VOID);
    for (let i = 0; i < m; i++) { b.u8(OP.block); b.u8(VOID); }
    b.u8(OP.local_get); b.uleb(L.bb);
    b.u8(OP.br_table);
    b.uleb(m);
    for (let i = 0; i < m; i++) b.uleb(i);
    b.uleb(0);

    for (let i = 0; i < m; i++) {
      b.u8(OP.end);
      const dispDepth = m - 1 - i;
      const origId = chunk.bbs[i];
      const bb = blocks[origId];
      const last = bb.insns[bb.insns.length - 1];
      const hasTerm = last && (last.flow === "b" || last.flow === "bcond" || last.flow === "cbz" || last.flow === "tbz" || last.flow === "ret" || last.flow === "br");
      const bodyEnd = hasTerm ? bb.insns.length - 1 : bb.insns.length;
      emitBbInsns(bb, bodyEnd);
      const emitIntra = (locTarget, exDepth) => {
        if (locTarget > i) {
          if (locTarget === i + 1 && exDepth === 0) return; // 0-insn fallthrough!
          b.u8(OP.br); b.uleb(locTarget - i - 1 + exDepth);
        } else {
          b.u8(OP.i32_const); b.sleb32(locTarget);
          b.u8(OP.local_set); b.uleb(L.bb);
          b.u8(OP.br); b.uleb(dispDepth + exDepth);
        }
      };
      // Fast conditional direct forward `br_if` when both arms are intra-chunk!
      if (hasTerm && (last.flow === "bcond" || last.flow === "cbz" || last.flow === "tbz")) {
        const tBb = analysis.bbByPc.get(last.target);
        const fallOrig = origId + 1 < nTotal ? origId + 1 : -1;
        const tLoc = tBb && localIdxByOrig.has(tBb.id) ? localIdxByOrig.get(tBb.id) : -1;
        const fLoc = fallOrig >= 0 && localIdxByOrig.has(fallOrig) ? localIdxByOrig.get(fallOrig) : -1;
        if (tLoc > i && fLoc === i + 1) {
          emitBranchCond(b, L, last, ctx);
          b.u8(OP.br_if); b.uleb(tLoc - i - 1);
        } else if (fLoc > i && tLoc === i + 1) {
          emitBranchCond(b, L, last, ctx);
          b.u8(OP.i32_eqz);
          b.u8(OP.br_if); b.uleb(fLoc - i - 1);
        } else {
          emitChunkBbTerminator(origId, bb, emitIntra, 0);
        }
      } else {
        emitChunkBbTerminator(origId, bb, emitIntra, 0);
      }
    }
    b.u8(OP.end);
  }

  // Default unreachable / fallback return values
  b.u8(OP.i64_const); b.sleb64(0);
  if (info.returnsX1) { b.u8(OP.i64_const); b.sleb64(0); }
  b.u8(OP.end);

  const body = new ByteBuf();
  body.uleb(L.localDecls.length);
  for (const [cnt, ty] of L.localDecls) { body.uleb(cnt); body.u8(ty); }
  const hdrLen = body.bytes.length;
  body.raw(b.bytes);
  if (ctx.branchHints.length > 0) {
    body.branchHints = ctx.branchHints.map((h) => ({ off: hdrLen + h.off, taken: h.taken }));
  }
  return body;
}

// ---- Wave 18: Dominator-Based Cold / Heavy Region Outlining (`buildOutlinePlan` + `emitOutlinedRegionBody`) ----
// Outlines cold exit/error tails and heavy call/FP single-entry subgraphs out of giant functions
// (`>= 900` insns, e.g. `sqlite3VdbeExec`, `JS_CallInternal`, `sub_10a0dd4`, `sub_1094394`, `sub_10cbb3c`)
// into compact, 100%-recursion-safe Stackified Wasm helpers invoked via `table $coldTbl` (`call_indirect`
// with `(idx + 1) - $g_seg_valid` so neither `wasm-opt -O3` nor Cranelift `Inlining::Yes` re-inlines them!).
function computeDomTree(blocks) {
  const n = blocks.length;
  const reach = new Uint8Array(n);
  const rpo = [];
  const stk = [[0, 0]];
  reach[0] = 1;
  while (stk.length > 0) {
    const f = stk[stk.length - 1];
    const s = blocks[f[0]].succs;
    if (f[1] < s.length) {
      const v = s[f[1]++];
      if (!reach[v]) { reach[v] = 1; stk.push([v, 0]); }
    } else {
      stk.pop();
      rpo.push(f[0]);
    }
  }
  rpo.reverse();
  const rpoIdx = new Int32Array(n).fill(-1);
  for (let i = 0; i < rpo.length; i++) rpoIdx[rpo[i]] = i;
  const idom = new Int32Array(n).fill(-1);
  idom[0] = 0;
  const intersect = (a, b) => {
    while (a !== b) {
      while (rpoIdx[a] > rpoIdx[b]) a = idom[a];
      while (rpoIdx[b] > rpoIdx[a]) b = idom[b];
    }
    return a;
  };
  let chg = true;
  let guard = 0;
  while (chg && guard < 64) {
    chg = false;
    guard++;
    for (let i = 1; i < rpo.length; i++) {
      const b = rpo[i];
      let newIdom = -1;
      for (const p of blocks[b].preds) {
        if (idom[p] !== -1) newIdom = newIdom === -1 ? p : intersect(p, newIdom);
      }
      if (newIdom !== -1 && idom[b] !== newIdom) {
        idom[b] = newIdom;
        chg = true;
      }
    }
  }
  const children = Array.from({ length: n }, () => []);
  for (let b = 1; b < n; b++) {
    if (idom[b] >= 0) children[idom[b]].push(b);
  }
  return { idom, children, reach };
}

function maskToRegList(mask) {
  const out = [];
  for (let r = 0; r < 32; r++) {
    if ((mask & (1 << r)) !== 0) out.push(r);
  }
  return out;
}

function buildOutlinePlan(info, analysis, calleeMap) {
  if (process.env.KW_COLD_OUTLINE === "0") return null;
  if (!info.nativeSig || info.isIntrinsic || info.canBailout || info.callsSetjmp) return null;
  if ((analysis.stats.unresolvedIndirectBranches || 0) > 0) return null;
  const blocks = analysis.blocks;
  const n = blocks.length;
  if (analysis.insns.length < 900 || n < 60) return null;

  const { children, reach } = computeDomTree(blocks);

  // Exact per-BB GPR & Vec gen/kill (excluding elided callee-saved loads/stores, using exact callee ABI!)
  const elideAct = (ins) => {
    if (!info.enableSroa || !analysis.sroa) return null;
    const e = analysis.sroa.accessActionByInsn.get(ins.idx);
    if (!e) return null;
    return {
      h0: e.h0?.kind === "elide_cs" ? e.h0 : null,
      h1: e.h1?.kind === "elide_cs" ? e.h1 : null,
    };
  };
  const gGen = new Uint32Array(n), gKill = new Uint32Array(n), gUseAny = new Uint32Array(n);
  const vGen = new Uint32Array(n), vKill = new Uint32Array(n), vUseAny = new Uint32Array(n);
  const bbHasCall = new Uint8Array(n);
  const bbHasFp = new Uint8Array(n);
  const bbHasFuncRet = new Uint8Array(n);
  const bbNeedsRegsPtr = new Uint8Array(n);

  for (let b = 0; b < n; b++) {
    let gg = 0, gk = 0, gu = 0;
    let vg = 0, vk = 0, vu = 0;
    const bb = blocks[b];
    for (const ins of bb.insns) {
      if (ins.flow === "bl") {
        bbHasCall[b] = 1;
        const c = calleeMap.get(ins.target);
        const cInG = c ? ((c.inGprMask ?? 0xff) | (c.needsSp ? 0x80000000 : 0) | ((c.liveInGprs ?? 0) & 0x3ff80100)) >>> 0 : 0x800001ff;
        const cInV = c ? ((c.inVecMask ?? (c.usesFpRegs ? 0xff : 0)) >>> 0) : 0xff;
        if (!c || c.needsRegsPtr || c.returnsX23 || c.returnsVecMask || c.inVecMask || c.readsX30 || c.callsSetjmp) bbNeedsRegsPtr[b] = 1;
        gu = (gu | cInG) >>> 0;
        gg = (gg | (cInG & ~gk)) >>> 0;
        gk = (gk | 0x4007ffff) >>> 0;
        vu = (vu | cInV) >>> 0;
        vg = (vg | (cInV & ~vk)) >>> 0;
        if (!c || c.transUsesFp || c.usesFpRegs) vk = (vk | 0xffff00ff) >>> 0;
        continue;
      }
      if (ins.op === "blr") {
        bbHasCall[b] = 1;
        bbNeedsRegsPtr[b] = 1;
        const c = ins.staticBlrTarget != null ? calleeMap.get(ins.staticBlrTarget) : null;
        const cInG = (c ? ((c.inGprMask ?? 0xff) | (c.needsSp ? 0x80000000 : 0)) : 0x800001ff) | (ins.rn < 31 ? (1 << ins.rn) : 0);
        const cInV = c ? ((c.inVecMask ?? (c.usesFpRegs ? 0xff : 0)) >>> 0) : 0xff;
        gu = (gu | cInG) >>> 0;
        gg = (gg | (cInG & ~gk)) >>> 0;
        gk = (gk | 0x4007ffff) >>> 0;
        vu = (vu | cInV) >>> 0;
        vg = (vg | (cInV & ~vk)) >>> 0;
        if (!c || c.transUsesFp || c.usesFpRegs) vk = (vk | 0xffff00ff) >>> 0;
        continue;
      }
      if (ins.op === "svc" || insnMayBailoutLocally(ins) || ins.op === "mrs" || ins.op === "msr") {
        bbNeedsRegsPtr[b] = 1;
      }
      const el = elideAct(ins);
      if (el && el.h0 && (!ins.mem?.isPair || el.h1)) continue;
      if (ins.mem?.isVec || ins.op.startsWith("simd_") || (ins.op.startsWith("f") && ins.op !== "fp1src" && ins.op !== "fp2src")) {
        bbHasFp[b] = 1;
      }
      for (const r of insnUseGprs(ins)) {
        if (el && ins.mem?.isStore && !ins.mem.isVec && ((el.h0 && r === ins.rt) || (el.h1 && r === ins.rt2))) continue;
        const bit = (1 << r) >>> 0;
        gu = (gu | bit) >>> 0;
        gg = (gg | (bit & ~gk)) >>> 0;
      }
      for (const r of insnDefGprs(ins)) {
        if (el && ins.mem?.isLoad && !ins.mem.isVec && ((el.h0 && r === ins.rt) || (el.h1 && r === ins.rt2))) continue;
        gk = (gk | (1 << r)) >>> 0;
      }
      for (const r of insnUseVecs(ins)) {
        if (el && ins.mem?.isStore && ins.mem.isVec && ((el.h0 && r === ins.rt) || (el.h1 && r === ins.rt2))) continue;
        const bit = (1 << r) >>> 0;
        vu = (vu | bit) >>> 0;
        vg = (vg | (bit & ~vk)) >>> 0;
      }
      for (const r of insnDefVecs(ins)) {
        if (el && ins.mem?.isLoad && ins.mem.isVec && ((el.h0 && r === ins.rt) || (el.h1 && r === ins.rt2))) continue;
        vk = (vk | (1 << r)) >>> 0;
      }
    }
    const last = bb.insns[bb.insns.length - 1];
    if (last) {
      if (last.flow === "ret") {
        bbHasFuncRet[b] = 1;
        const retG = 1 | (info.returnsX1 ? 2 : 0) | (info.returnsX23 ? 0xc : 0);
        const retV = info.returnsVecMask ?? 0;
        gu = (gu | retG) >>> 0; gg = (gg | (retG & ~gk)) >>> 0;
        vu = (vu | retV) >>> 0; vg = (vg | (retV & ~vk)) >>> 0;
        if (info.returnsX23 || retV !== 0) bbNeedsRegsPtr[b] = 1;
      } else if ((last.flow === "b" || last.flow === "bcond" || last.flow === "cbz" || last.flow === "tbz") &&
                 last.target >= 0 && !analysis.bbByPc.has(last.target)) {
        bbHasFuncRet[b] = 1;
        const c = calleeMap.get(last.target);
        const cInG = c ? ((c.inGprMask ?? 0xff) | (c.needsSp ? 0x80000000 : 0)) >>> 0 : 0x800001ff;
        const cInV = c ? ((c.inVecMask ?? (c.usesFpRegs ? 0xff : 0)) >>> 0) : 0xff;
        if (!c || c.needsRegsPtr) bbNeedsRegsPtr[b] = 1;
        gu = (gu | cInG) >>> 0; gg = (gg | (cInG & ~gk)) >>> 0;
        vu = (vu | cInV) >>> 0; vg = (vg | (cInV & ~vk)) >>> 0;
      } else if (last.flow === "br" && !bb.jumpTable) {
        bbHasFuncRet[b] = 1;
        bbNeedsRegsPtr[b] = 1;
        gu = (gu | 0x800001ff) >>> 0; gg = (gg | (0x800001ff & ~gk)) >>> 0;
        vu = (vu | 0xff) >>> 0; vg = (vg | (0xff & ~vk)) >>> 0;
      }
    }
    if ((!last || (last.flow !== "b" && last.flow !== "ret" && last.flow !== "br")) && b + 1 >= n) {
      bbHasFuncRet[b] = 1;
      const retG = 1 | (info.returnsX1 ? 2 : 0) | (info.returnsX23 ? 0xc : 0);
      const retV = info.returnsVecMask ?? 0;
      gu = (gu | retG) >>> 0; gg = (gg | (retG & ~gk)) >>> 0;
      vu = (vu | retV) >>> 0; vg = (vg | (retV & ~vk)) >>> 0;
      if (info.returnsX23 || retV !== 0) bbNeedsRegsPtr[b] = 1;
    }
    gGen[b] = gg; gKill[b] = gk; gUseAny[b] = gu;
    vGen[b] = vg; vKill[b] = vk; vUseAny[b] = vu;
  }

  const gIn = new Uint32Array(n), vIn = new Uint32Array(n);
  for (let it = 0; it < 64; it++) {
    let c = false;
    for (let b = n - 1; b >= 0; b--) {
      if (!reach[b]) continue;
      let go = 0, vo = 0;
      for (const s of blocks[b].succs) { go = (go | gIn[s]) >>> 0; vo = (vo | vIn[s]) >>> 0; }
      const gi = (gGen[b] | (go & ~gKill[b])) >>> 0;
      const vi = (vGen[b] | (vo & ~vKill[b])) >>> 0;
      if (gi !== gIn[b] || vi !== vIn[b]) { gIn[b] = gi; vIn[b] = vi; c = true; }
    }
    if (!c) break;
  }

  // Track which active SROA slots each BB touches (never split an SROA slot across an outline boundary!)
  const sroaSlotsInBb = new Array(n).fill(null);
  const sroaTotalBbs = new Map();
  if (info.enableSroa && analysis.sroa && analysis.sroa.promotedSlots.length > 0) {
    for (let b = 0; b < n; b++) {
      let set = null;
      for (const ins of blocks[b].insns) {
        const e = analysis.sroa.accessActionByInsn.get(ins.idx);
        if (!e) continue;
        for (const act of [e.h0, e.h1]) {
          if (act && act.kind === "sroa_local" && (!act.requiresNoStackArgCallees || info.enableNonLeafSroa)) {
            if (!set) set = new Set();
            set.add(act.slotId);
          }
        }
      }
      if (set) {
        sroaSlotsInBb[b] = set;
        for (const sid of set) sroaTotalBbs.set(sid, (sroaTotalBbs.get(sid) || 0) + 1);
      }
    }
  }

  // Protected BBs: BB 0, jump-table ldr/br BBs
  const protectedBbs = new Set([0]);
  for (const jt of analysis.jumpTables || []) {
    protectedBbs.add(analysis.insns[jt.brIdx].bbId);
    protectedBbs.add(analysis.insns[jt.ldrIdx].bbId);
  }
  const canReachLoop = new Uint8Array(n);
  const lwk = [];
  for (const lp of analysis.loops || []) {
    for (const b of lp.body) if (!canReachLoop[b]) { canReachLoop[b] = 1; lwk.push(b); }
  }
  while (lwk.length > 0) {
    const u = lwk.pop();
    for (const p of blocks[u].preds) if (!canReachLoop[p]) { canReachLoop[p] = 1; lwk.push(p); }
  }

  const getSubtree = (root) => {
    const list = [];
    const q = [root];
    while (q.length > 0) {
      const u = q.pop();
      list.push(u);
      for (const c of children[u]) q.push(c);
    }
    return list;
  };

  const regions = [];
  const byRoot = new Map();
  const bodyBbs = new Set();

  const visit = (u) => {
    if (u !== 0 && !protectedBbs.has(u) && blocks[u].flagLiveIn === 0) {
      const sub = getSubtree(u);
      const subSet = new Set(sub);
      let insCnt = 0, hasCall = false, hasFp = false, hasProt = false, hasRet = false, needsRegs = false;
      let regDefG = 0, regUseG = 0, regDefV = 0, regUseV = 0;
      const localSroaCnt = new Map();
      let sroaCrosses = false;

      for (const b of sub) {
        if (protectedBbs.has(b) || blocks[b].jumpTable) { hasProt = true; break; }
        if (analysis.ifConvertedBbs?.has(b) && blocks[b].preds.some((p) => !subSet.has(p))) { hasProt = true; break; }
        insCnt += blocks[b].insns.length;
        if (bbHasCall[b]) hasCall = true;
        if (bbHasFp[b]) hasFp = true;
        if (bbHasFuncRet[b]) hasRet = true;
        if (bbNeedsRegsPtr[b]) needsRegs = true;
        regDefG = (regDefG | gKill[b]) >>> 0;
        regUseG = (regUseG | gUseAny[b]) >>> 0;
        regDefV = (regDefV | vKill[b]) >>> 0;
        regUseV = (regUseV | vUseAny[b]) >>> 0;
        const ss = sroaSlotsInBb[b];
        if (ss) {
          for (const sid of ss) localSroaCnt.set(sid, (localSroaCnt.get(sid) || 0) + 1);
        }
      }
      if (!hasProt) {
        for (const [sid, cnt] of localSroaCnt.entries()) {
          if (cnt !== sroaTotalBbs.get(sid)) { sroaCrosses = true; break; }
        }
      }

      const isExitOnly = !canReachLoop[u];
      const minInsns = isExitOnly ? 16 : 36;
      const maxInsns = 550;
      // Only outline genuinely cold exit tails OR compact-signature call/FP subgraphs (avoiding high-arity
      // stack-marshaling on hot interpreter opcodes!)
      const heavyEnough = isExitOnly || hasCall || hasFp || (insCnt >= 65 && sub.length >= 4);

      if (!hasProt && !sroaCrosses && sub.length <= 200 && insCnt >= minInsns && insCnt <= maxInsns && heavyEnough) {
        const exitSet = new Set();
        let badExit = false;
        let exitG = 0, exitV = 0;
        for (const b of sub) {
          for (const s of blocks[b].succs) {
            if (!subSet.has(s)) {
              if (blocks[s].flagLiveIn !== 0) { badExit = true; break; }
              exitSet.add(s);
              exitG = (exitG | gIn[s]) >>> 0;
              exitV = (exitV | vIn[s]) >>> 0;
            }
          }
          if (badExit) break;
        }
        const exits = [...exitSet].sort((a, b) => a - b);
        const kind = exits.length === 0 ? "exit_only" : (!hasRet && exits.length <= 8 ? "returning" : null);

        if (!badExit && kind) {
          const modOutG = kind === "returning" ? (((regDefG & exitG) & info.allocGprMask) >>> 0) : 0;
          const modOutV = kind === "returning" ? (((regDefV & exitV) & info.allocVecMask) >>> 0) : 0;

          const locGIn = new Map();
          const locVIn = new Map();
          for (const b of sub) { locGIn.set(b, 0); locVIn.set(b, 0); }
          for (let it = 0; it < 32; it++) {
            let cc = false;
            for (let k = sub.length - 1; k >= 0; k--) {
              const b = sub[k];
              let go = 0, vo = 0;
              for (const s of blocks[b].succs) {
                if (subSet.has(s)) {
                  go = (go | locGIn.get(s)) >>> 0;
                  vo = (vo | locVIn.get(s)) >>> 0;
                } else {
                  go = (go | modOutG) >>> 0;
                  vo = (vo | modOutV) >>> 0;
                }
              }
              const gi = (gGen[b] | (go & ~gKill[b])) >>> 0;
              const vi = (vGen[b] | (vo & ~vKill[b])) >>> 0;
              if (gi !== locGIn.get(b) || vi !== locVIn.get(b)) {
                locGIn.set(b, gi); locVIn.set(b, vi); cc = true;
              }
            }
            if (!cc) break;
          }

          const inG = ((locGIn.get(u) | modOutG) & info.allocGprMask) >>> 0;
          const inV = ((locVIn.get(u) | modOutV) & info.allocVecMask) >>> 0;
          const inGprList = maskToRegList(inG);
          const modOutGprList = maskToRegList(modOutG);
          const inVecList = maskToRegList(inV);
          const modOutVecList = maskToRegList(modOutV);

          const maxInG = kind === "exit_only" ? 18 : 12;
          const maxOutG = kind === "exit_only" ? 0 : 6;
          const maxInV = kind === "exit_only" ? 4 : 0;
          const maxOutV = 0;
          if (inGprList.length <= maxInG && modOutGprList.length <= maxOutG && inVecList.length <= maxInV && modOutVecList.length <= maxOutV) {
            const orderedBbs = [u, ...sub.filter((b) => b !== u).sort((a, b) => a - b)];
            const exitIdxByBb = new Map();
            for (let i = 0; i < exits.length; i++) exitIdxByBb.set(exits[i], i);
            const region = {
              parentInfo: info,
              parentAnalysis: analysis,
              root: u,
              bbs: orderedBbs,
              bbSet: subSet,
              exits,
              exitIdxByBb,
              kind,
              insCnt,
              inG,
              inV,
              modOutG,
              modOutV,
              inGprList,
              modOutGprList,
              inVecList,
              modOutVecList,
              allocGprMask: ((inG | regUseG | regDefG | modOutG | 0x3) & info.allocGprMask) >>> 0,
              allocVecMask: ((inV | regUseV | regDefV | modOutV | (hasFp ? 0xff : 0)) & info.allocVecMask) >>> 0,
              usesFpRegs: Boolean(inV !== 0 || modOutV !== 0 || hasFp),
              needsRegsPtr: Boolean(needsRegs && info.needsRegsPtr),
              sroaSlotIds: localSroaCnt.size > 0 ? new Set(localSroaCnt.keys()) : null,
              typeIdx: -1,
              wasmFuncIdx: -1,
              coldTblIdx: -1,
            };
            regions.push(region);
            byRoot.set(u, region);
            for (const b of sub) if (b !== u) bodyBbs.add(b);
            return;
          }
        }
      }
    }
    for (const c of children[u]) visit(c);
  };

  visit(0);
  if (regions.length === 0) return null;
  const totalOutInsns = regions.reduce((s, r) => s + r.insCnt, 0);
  if (totalOutInsns < 40) return null;

  return { regions, byRoot, bodyBbs, totalOutInsns };
}

// Emit standalone Stackified Wasm helper body for one outlined cold/heavy region!
function emitOutlinedRegionBody(region, mode, calleeMap, modCtx) {
  const info = region.parentInfo;
  const analysis = region.parentAnalysis;
  const blocks = analysis.blocks;
  const unifiedVec = Boolean(analysis.abi.unifiedVec);
  const usesFpRegs = region.usesFpRegs;
  const vecTy = unifiedVec ? V128 : F64;

  const L = {
    regABI: true,
    unifiedVec,
    usesFpRegs,
    gpr: new Array(32).fill(-1),
    d: new Array(32).fill(-1),
    v: new Array(32).fill(-1),
    sroaSlot: [],
    regsPtr: -1,
    permBase: -1,
    localDecls: [],
  };
  let idx = 0;
  const addLocals = (cnt, ty) => {
    const st = idx;
    if (cnt > 0) { L.localDecls.push([cnt, ty]); idx += cnt; }
    return st;
  };
  for (const r of region.inGprList) L.gpr[r] = idx++;
  for (const v of region.inVecList) {
    if (unifiedVec) L.v[v] = idx++;
    else L.d[v] = idx++;
  }
  if (region.needsRegsPtr) L.regsPtr = idx++;
  L.paramCount = idx;

  const missingGprs = [];
  for (let r = 0; r < 32; r++) {
    if (L.gpr[r] < 0 && (region.allocGprMask & (1 << r))) missingGprs.push(r);
  }
  if (missingGprs.length > 0) {
    const st = addLocals(missingGprs.length, I64);
    for (let i = 0; i < missingGprs.length; i++) L.gpr[missingGprs[i]] = st + i;
  }
  if (usesFpRegs) {
    const missingVecs = [];
    for (let v = 0; v < 32; v++) {
      const cur = unifiedVec ? L.v[v] : L.d[v];
      if (cur < 0 && (region.allocVecMask & (1 << v))) missingVecs.push(v);
    }
    if (missingVecs.length > 0) {
      const st = addLocals(missingVecs.length, vecTy);
      for (let i = 0; i < missingVecs.length; i++) {
        if (unifiedVec) L.v[missingVecs[i]] = st + i;
        else L.d[missingVecs[i]] = st + i;
      }
    }
    if (unifiedVec) {
      const vt = addLocals(4, V128);
      L.vtmp0 = vt; L.vtmp1 = vt + 1; L.vtmp2 = vt + 2; L.vtmp3 = vt + 3;
    }
  }
  if (region.sroaSlotIds && analysis.sroa) {
    const byType = { i64: [], f64: [], f32: [], v128: [] };
    for (const sl of analysis.sroa.promotedSlots) {
      if (region.sroaSlotIds.has(sl.slotId) && (!sl.requiresNoStackArgCallees || info.enableNonLeafSroa)) {
        byType[sl.wasmType].push(sl);
      }
    }
    for (const [tyName, wasmTy] of [["i64", I64], ["f64", F64], ["f32", F32], ["v128", V128]]) {
      const arr = byType[tyName];
      if (arr.length > 0) {
        const st = addLocals(arr.length, wasmTy);
        for (let i = 0; i < arr.length; i++) L.sroaSlot[arr[i].slotId] = st + i;
      }
    }
  }

  const i64Tmp = addLocals(11, I64);
  L.va = i64Tmp; L.tmp0 = i64Tmp + 1; L.tmp1 = i64Tmp + 2; L.tmp2 = i64Tmp + 3; L.tmp3 = i64Tmp + 4; L.tmp4 = i64Tmp + 5;
  L.jtTable = i64Tmp + 6; L.callRes = i64Tmp + 7; L.bailPc = i64Tmp + 8; L.selOld0 = i64Tmp + 9; L.selOld1 = i64Tmp + 10;
  const i32Tmp = addLocals(18, I32);
  L.bb = i32Tmp; L.nzcv = i32Tmp + 1; L.cmp = i32Tmp + 2; L.va32 = i32Tmp + 3;
  L.itmp0 = i32Tmp + 4; L.itmp1 = i32Tmp + 5; L.itmp2 = i32Tmp + 6; L.hoistOk = i32Tmp + 7;
  L.vpn = i32Tmp + 8; L.vpnEnd = i32Tmp + 9; L.jtIdx = i32Tmp + 10; L.callStatus = i32Tmp + 11;
  L.bailReason = i32Tmp + 12; L.selCond = i32Tmp + 13;
  L.base32 = [i32Tmp + 14, i32Tmp + 15, i32Tmp + 16, i32Tmp + 17];
  const f64Tmp = addLocals(2, F64); L.ftmp0 = f64Tmp; L.ftmp1 = f64Tmp + 1;
  const f32Tmp = addLocals(2, F32); L.stmp0 = f32Tmp; L.stmp1 = f32Tmp + 1;

  const insnByIdx = new Map();
  for (const insn of analysis.insns) insnByIdx.set(insn.idx, insn);

  const umaxvAnyTrueSet = new Set();
  for (const bId of region.bbs) {
    const bb = blocks[bId];
    for (let i = 0; i + 2 < bb.insns.length; i++) {
      const a = bb.insns[i], m = bb.insns[i + 1], c = bb.insns[i + 2];
      if (a.op === "simd_umaxv" && m.op === "fmov_to_gpr" && !m.is64 && m.rn === a.rd &&
          (c.op === "cbz" || c.op === "cbnz") && !c.is64 && c.rt === m.rd) {
        umaxvAnyTrueSet.add(a.idx);
      }
    }
  }

  const lv = analysis.liveness;
  const elidedCsGpr = info.enableSroa && analysis.sroa ? (analysis.sroa.elidedCalleeGprMask >>> 0) : 0;
  const opaqueGpr = (!info.canBailout && !info.hasLocalStepFallback && !info.callsSetjmp) ? ((lv.opaqueCalleeGprMask ?? 0) >>> 0) : 0;
  const calleeSavedWrittenMask = ((lv.defGprs & 0x3ff80000) & ~elidedCsGpr & ~opaqueGpr) >>> 0;

  const ctx = {
    mode,
    abiVersion: modCtx.abiVersion,
    hwMemDirect: true,
    hasRoMem2: Boolean(modCtx.hasRoMem2),
    useTypedFuncRefs: Boolean(modCtx.useTypedFuncRefs),
    isPie: Boolean(modCtx.isPie),
    hostHelpers: modCtx.hostHelpers,
    segValidGlobalIdx: modCtx.segValidGlobalIdx,
    elfBaseGlobalIdx: modCtx.elfBaseGlobalIdx,
    exclAddrGlobalIdx: modCtx.exclAddrGlobalIdx ?? -1,
    exclSizeGlobalIdx: modCtx.exclSizeGlobalIdx ?? -1,
    hasLocalExcl: region.bbs.some((id) => blocks[id].insns.some((i) => i.op === "stxr" || i.op === "stxp")),
    lookupPcFuncIdx: modCtx.lookupPcFuncIdx,
    tblTypeIdx: modCtx.tblTypeIdx ?? 0,
    tblReturnsX1: Boolean(modCtx.tblReturnsX1),
    tblHasStatus: modCtx.tblHasStatus !== false,
    anyTblReadsX30: Boolean(modCtx.anyTblReadsX30),
    dispatchCallIdx: modCtx.dispatchCallIdx,
    coldBlrDispatchIdx: modCtx.coldBlrDispatchIdx ?? -1,
    handleSvcIdx: modCtx.handleSvcIdx,
    stepFallbackIdx: modCtx.stepFallbackIdx,
    recordBlrIdx: modCtx.recordBlrIdx ?? -1,
    blrProfileMap: modCtx.blrProfileMap || null,
    jtHelperByKey: modCtx.jtHelperByKey,
    jtLutByKey: modCtx.jtLutByKey || null,
    insnByIdx,
    calleeMap,
    specCallByPc: modCtx.specCallByPc || null,
    constFnPtrRegs: null,
    umaxvAnyTrueSet,
    flushGprMask: region.allocGprMask,
    flushVecMask: region.allocVecMask,
    touchedGprMask: region.allocGprMask,
    touchedVecMask: region.allocVecMask,
    defVecs: usesFpRegs ? (region.allocVecMask >>> 0) : 0,
    calleeSavedWrittenMask,
    spHoisted: false,
    sroa: analysis.sroa,
    enableSroa: Boolean(info.enableSroa),
    enableNonLeafSroa: Boolean(info.enableNonLeafSroa),
    deadSpAdjust: Boolean(info.deadSpAdjust),
    canBailout: false,
    readsX30: Boolean(info.readsX30),
    returnsX1: Boolean(info.returnsX1),
    returnsX23: Boolean(info.returnsX23),
    returnsVecMask: info.returnsVecMask ?? 0,
    bbBase32: null,
    branchHints: [],
    bailoutSites: 0,
  };

  const b = new ByteBuf();
  const emitBbInsns = (bb, bodyEnd) => {
    if (bodyEnd <= 1) {
      ctx.bbBase32 = null;
      for (let k = 0; k < bodyEnd; k++) emitInsn(b, L, bb.insns[k], ctx, true);
      return;
    }
    const baseCounts = new Int32Array(32);
    const hotRegs = new Set();
    for (let k = 0; k < bodyEnd; k++) {
      const ins = bb.insns[k];
      if (ins.mem && ins.mem.mode !== "lit" && !ins.roConstFold && ins.rn >= 0 && ins.rn < 32) {
        baseCounts[ins.rn]++;
        if (baseCounts[ins.rn] === 2) hotRegs.add(ins.rn);
      }
      if (ins.flow === "bl" || ins.flow === "blr" || ins.flow === "svc") {
        for (let r = 0; r <= 18; r++) baseCounts[r] = 0;
        baseCounts[30] = 0;
      } else {
        for (const r of insnDefGprs(ins)) if (r >= 0 && r < 32) baseCounts[r] = 0;
      }
    }
    ctx.bbBase32 = hotRegs.size > 0 ? { hotRegs, cached: new Map(), nextSlot: 0 } : null;
    for (let k = 0; k < bodyEnd; k++) {
      const ins = bb.insns[k];
      emitInsn(b, L, ins, ctx, true);
      if (ctx.bbBase32 && ctx.bbBase32.cached.size > 0) {
        if (ins.flow === "bl" || ins.flow === "blr" || ins.flow === "svc") {
          for (let r = 0; r <= 18; r++) ctx.bbBase32.cached.delete(r);
          ctx.bbBase32.cached.delete(30);
        } else {
          const isPreSelf = ins.mem && ins.mem.mode === "pre";
          for (const r of insnDefGprs(ins)) {
            if (isPreSelf && r === ins.rn) continue;
            ctx.bbBase32.cached.delete(r);
          }
        }
      }
    }
    ctx.bbBase32 = null;
  };

  const emitRegionExit = (origTarget) => {
    const exitIdx = region.exitIdxByBb.get(origTarget);
    b.u8(OP.i32_const); b.sleb32(exitIdx);
    for (const r of region.modOutGprList) getGpr(b, L, r, true);
    for (const v of region.modOutVecList) {
      b.u8(OP.local_get); b.uleb(unifiedVec ? L.v[v] : L.d[v]);
    }
    b.u8(OP.ret);
  };

  const emitFuncRet = () => {
    let storeGpr = info.returnsX23 ? (lv.defGprs & 0xc) : 0;
    const storeVec = usesFpRegs ? ((lv.defVecs & (info.returnsVecMask ?? 0)) >>> 0) : 0;
    if (storeGpr !== 0 || storeVec !== 0) emitStoreKwRegs(b, L, storeGpr, storeVec);
    getGpr(b, L, 0);
    if (info.returnsX1) getGpr(b, L, 1);
    b.u8(OP.ret);
  };

  const emitFuncTailCall = (targetAddr) => {
    const callee = calleeMap.get(targetAddr);
    if (callee && callee.kind === "aot_fn" && callee.nativeSig) {
      const x8InParam = ((callee.inGprMask ?? 0) & (1 << 8)) !== 0;
      const storeGpr = x8InParam ? 0 : ((region.allocGprMask & (1 << 8)) >>> 0);
      const cInVec = callee.inVecMask ?? (callee.usesFpRegs ? 0xff : 0);
      const storeVec = usesFpRegs ? ((region.allocVecMask & cInVec) >>> 0) : 0;
      if (storeGpr !== 0 || storeVec !== 0) emitStoreKwRegs(b, L, storeGpr, storeVec);
      for (let r = 0; r <= 8; r++) if (callee.inGprMask & (1 << r)) getGpr(b, L, r);
      if (callee.needsSp) getGpr(b, L, 31, true);
      if (callee.needsRegsPtr) { b.u8(OP.local_get); b.uleb(L.regsPtr); }
      if (callee.needsPermBase) { b.u8(OP.i32_const); b.sleb32(HW_PERM_BASE); }
      if (!callee.canBailout && Boolean(info.returnsX1) === Boolean(callee.returnsX1)) {
        b.u8(OP.return_call); b.uleb(callee.wasmFuncIdx);
      } else {
        b.u8(OP.call); b.uleb(callee.wasmFuncIdx);
        if (callee.returnsX1 && !info.returnsX1) b.u8(OP.drop);
        else if (!callee.returnsX1 && info.returnsX1) { b.u8(OP.i64_const); b.sleb64(0); }
        b.u8(OP.ret);
      }
      return;
    }
    emitStoreKwRegs(b, L, ctx.flushGprMask, ctx.flushVecMask);
    b.u8(OP.local_get); b.uleb(L.regsPtr);
    emitRelocConst(b, ctx, targetAddr);
    b.u8(OP.local_tee); b.uleb(L.bailPc);
    b.u8(OP.i64_store); emitMemArg(b, 3, KW_REGS_PC_OFF, 0);
    b.u8(OP.local_get); b.uleb(L.bailPc);
    b.u8(OP.local_get); b.uleb(L.regsPtr);
    b.u8(OP.i32_const); b.sleb32(HW_PERM_BASE);
    b.u8(OP.call); b.uleb(ctx.dispatchCallIdx);
    b.u8(OP.drop);
    b.u8(OP.local_get); b.uleb(L.regsPtr);
    b.u8(OP.i64_load); emitMemArg(b, 3, KW_REGS_X_OFF, 0);
    if (info.returnsX1) {
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      b.u8(OP.i64_load); emitMemArg(b, 3, KW_REGS_X_OFF + 8, 0);
    }
    b.u8(OP.ret);
  };

  const M = region.bbs.length;
  const localIdByOrig = new Map();
  for (let i = 0; i < M; i++) localIdByOrig.set(region.bbs[i], i);
  const subBlocks = region.bbs.map((origId, lid) => {
    const ob = blocks[origId];
    const succs = [];
    for (const s of ob.succs) if (localIdByOrig.has(s)) succs.push(localIdByOrig.get(s));
    const fallSucc = localIdByOrig.has(origId + 1) ? localIdByOrig.get(origId + 1) : -1;
    return { id: lid, origId, startPc: ob.startPc, fallSucc, insns: ob.insns, succs, preds: [], jumpTable: null };
  });
  for (const sb of subBlocks) for (const s of sb.succs) subBlocks[s].preds.push(sb.id);

  const emitDefaultVals = () => {
    if (region.kind === "exit_only") {
      b.u8(OP.i64_const); b.sleb64(0);
      if (info.returnsX1) { b.u8(OP.i64_const); b.sleb64(0); }
    } else {
      b.u8(OP.i32_const); b.sleb32(0);
      for (let i = 0; i < region.modOutGprList.length; i++) { b.u8(OP.i64_const); b.sleb64(0); }
      for (let i = 0; i < region.modOutVecList.length; i++) {
        if (unifiedVec) emitZeroV128(b);
        else { b.u8(OP.f64_const); b.f64(0); }
      }
    }
  };

  const emptyMap = new Map();
  const emptySet = new Set();
  const stackPlan = M > 1 ? buildStackifierPlan(subBlocks, [], emptyMap, emptySet) : null;

  const emitMiniBbTerminator = (sb, jumpLocalFn, stackCtx = null) => {
    const origId = sb.origId;
    const bb = blocks[origId];
    const last = bb.insns[bb.insns.length - 1];
    const hasTerm = last && (last.flow === "b" || last.flow === "bcond" || last.flow === "cbz" || last.flow === "tbz" || last.flow === "ret" || last.flow === "br");
    const fallOrig = origId + 1 < blocks.length ? origId + 1 : -1;

    const emitTarget = (targetOrig, extraDepth = 0) => {
      if (targetOrig < 0) { emitFuncRet(); return; }
      const lid = localIdByOrig.get(targetOrig);
      if (lid !== undefined) jumpLocalFn(lid, extraDepth);
      else emitRegionExit(targetOrig);
    };

    if (!hasTerm) {
      emitTarget(fallOrig);
    } else if (last.flow === "ret") {
      emitFuncRet();
    } else if (last.flow === "b") {
      const tBb = analysis.bbByPc.get(last.target);
      if (tBb) emitTarget(tBb.id);
      else emitFuncTailCall(last.target);
    } else if (last.flow === "br") {
      getGpr(b, L, last.rn);
      b.u8(OP.local_set); b.uleb(L.bailPc);
      emitFuncTailCall(0);
    } else {
      const tBb = analysis.bbByPc.get(last.target);
      const tLid = tBb ? localIdByOrig.get(tBb.id) : undefined;
      const fLid = fallOrig >= 0 ? localIdByOrig.get(fallOrig) : undefined;
      emitBranchCond(b, L, last, ctx);
      if (stackCtx && tLid !== undefined && fLid !== undefined) {
        const tPos = stackCtx.pos.get(tLid);
        const fPos = stackCtx.pos.get(fLid);
        const p = stackCtx.p;
        if (tPos !== undefined && fPos === p + 1) {
          if (tPos !== p + 1) { b.u8(OP.br_if); b.uleb(stackCtx.findDepth(tPos)); }
          else b.u8(OP.drop);
          return;
        }
        if (fPos !== undefined && tPos === p + 1) {
          b.u8(OP.i32_eqz);
          b.u8(OP.br_if); b.uleb(stackCtx.findDepth(fPos));
          return;
        }
        if (tPos !== undefined && fPos !== undefined) {
          b.u8(OP.br_if); b.uleb(stackCtx.findDepth(tPos));
          b.u8(OP.br); b.uleb(stackCtx.findDepth(fPos));
          return;
        }
      }
      b.u8(OP.if_); b.u8(VOID);
      if (tBb) emitTarget(tBb.id, 1);
      else emitFuncTailCall(last.target);
      b.u8(OP.else_);
      emitTarget(fallOrig, 1);
      b.u8(OP.end);
    }
  };

  if (M === 1) {
    const sb = subBlocks[0];
    const last = sb.insns[sb.insns.length - 1];
    const hasTerm = last && (last.flow === "b" || last.flow === "bcond" || last.flow === "cbz" || last.flow === "tbz" || last.flow === "ret" || last.flow === "br");
    emitBbInsns(sb, hasTerm ? sb.insns.length - 1 : sb.insns.length);
    emitMiniBbTerminator(sb, () => { b.u8(OP.unreachable); });
  } else if (stackPlan) {
    const { order, pos, openAt, closeBlocksAt, closeLoopsAt } = stackPlan;
    const labelStack = [];
    const findDepth = (targetPos, extra = 0) => {
      for (let k = labelStack.length - 1; k >= 0; k--) {
        if (labelStack[k].targetPos === targetPos) return (labelStack.length - 1 - k) + extra;
      }
      throw new Error(`Outline stackifier missing label targetPos=${targetPos}`);
    };
    for (let p = 0; p < order.length; p++) {
      if (closeBlocksAt[p]) for (let k = 0; k < closeBlocksAt[p].length; k++) { b.u8(OP.end); labelStack.pop(); }
      if (openAt[p]) for (const ev of openAt[p]) { b.u8(ev.kind === "loop" ? OP.loop : OP.block); b.u8(VOID); labelStack.push({ kind: ev.kind, targetPos: ev.targetPos }); }
      const sb = subBlocks[order[p]];
      const last = sb.insns[sb.insns.length - 1];
      const hasTerm = last && (last.flow === "b" || last.flow === "bcond" || last.flow === "cbz" || last.flow === "tbz" || last.flow === "ret" || last.flow === "br");
      emitBbInsns(sb, hasTerm ? sb.insns.length - 1 : sb.insns.length);
      emitMiniBbTerminator(sb, (dstLid, extraDepth) => {
        const q = pos.get(dstLid);
        if (q === p + 1 && extraDepth === 0) return;
        b.u8(OP.br); b.uleb(findDepth(q, extraDepth));
      }, { pos, p, findDepth });
      if (closeLoopsAt[p]) for (let k = 0; k < closeLoopsAt[p].length; k++) { b.u8(OP.end); labelStack.pop(); }
    }
  } else {
    b.u8(OP.i32_const); b.sleb32(0); b.u8(OP.local_set); b.uleb(L.bb);
    b.u8(OP.loop); b.u8(VOID);
    for (let i = 0; i < M; i++) { b.u8(OP.block); b.u8(VOID); }
    b.u8(OP.local_get); b.uleb(L.bb);
    b.u8(OP.br_table); b.uleb(M);
    for (let i = 0; i < M; i++) b.uleb(i);
    b.uleb(0);
    for (let i = 0; i < M; i++) {
      b.u8(OP.end);
      const dispDepth = M - 1 - i;
      const sb = subBlocks[i];
      const last = sb.insns[sb.insns.length - 1];
      const hasTerm = last && (last.flow === "b" || last.flow === "bcond" || last.flow === "cbz" || last.flow === "tbz" || last.flow === "ret" || last.flow === "br");
      emitBbInsns(sb, hasTerm ? sb.insns.length - 1 : sb.insns.length);
      emitMiniBbTerminator(sb, (dstLid, extraDepth) => {
        if (dstLid > i) {
          const fd = dstLid - i - 1;
          if (fd === 0 && extraDepth === 0) return;
          b.u8(OP.br); b.uleb(fd + extraDepth);
        } else {
          b.u8(OP.i32_const); b.sleb32(dstLid);
          b.u8(OP.local_set); b.uleb(L.bb);
          b.u8(OP.br); b.uleb(dispDepth + extraDepth);
        }
      });
    }
    b.u8(OP.end);
  }

  emitDefaultVals();
  b.u8(OP.end);

  const body = new ByteBuf();
  body.uleb(L.localDecls.length);
  for (const [cnt, ty] of L.localDecls) { body.uleb(cnt); body.u8(ty); }
  const hdrLen = body.bytes.length;
  body.raw(b.bytes);
  if (ctx.branchHints.length > 0) {
    body.branchHints = ctx.branchHints.map((h) => ({ off: hdrLen + h.off, taken: h.taken }));
  }
  return body;
}

/**
 * Compile one or more analyzed AArch64 functions into a single valid Wasm 3.0 module!
 *
 * Wave 16 Wasm3-Native Decompiled Lifter upgrades (active when `abiVersion >= 2 && regABI`):
 *   1. Two-tier AAPCS64 Native Multi-Value Param/Result ABI (private `$fn_int` with exact
 *      live-in params + `(i64)` / `(i64, i64)` returns, ZERO `kw_regs` traffic on pure BL/RET,
 *      thin exported Type-0 wrappers checking `$g_seg_valid` once at module entry!).
 *   2. Zero-`hw_perm` direct `memory 1` loads/stores with constant offset folding (`hwMemDirect = true`,
 *      keep `hwMemDirect = false` / `--safe-mem` fallback!).
 *   3. Non-escaping stack-slot SROA (`[sp + off]` -> Wasm local) + callee-saved prologue/epilogue elision!
 *   4. Closed-world `BLR` devirtualization (compact address-taken `table 0` + O(1) private `memory 2`
 *      hash table + static monomorphic direct-call devirt!).
 *   5. 128-bit Wasm3 SIMD + bulk-memory libc intrinsic replacement (`memcpy`/`memmove`/`memset`/`memcmp`/`memchr`/`strlen`/`strnlen`/`strcmp`/`strncmp`).
 */
export function emitWasmModule({
  analyses,
  mode,
  mathImports = [],
  stubImports = [],
  abiVersion = 1,
  hostHelpers = undefined,
  loadVaddr = 0,
  isPie = false,
  hwMemDirect = undefined,
  addressTakenAddrs = null,
  enableLibcSimd = undefined,
  profileBlr = undefined,
  blrProfile = undefined,
}) {
  const isV2 = abiVersion >= 2;
  const useHostHelpers = isV2 ? (hostHelpers !== false) : false;
  const regABI = mode === "whole-fn-abi" || mode === "whole-fn-hoist";
  const useHwMemDirect = hwMemDirect !== undefined ? Boolean(hwMemDirect) : (isV2 && regABI);
  const useNativeTwoTier = isV2 && regABI;
  const useLibcSimd = enableLibcSimd !== undefined ? Boolean(enableLibcSimd) : (useNativeTwoTier && useHwMemDirect);
  const mod = new ByteBuf();

  // Magic + version
  mod.raw([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);

  // Discover jump-table helpers needed (shared tables OR tables inside huge >256-BB functions!)
  const jtHelpers = [];
  const jtHelperByKey = new Map();
  for (const a of analyses) {
    if (useLibcSimd && a.libcIntrinsic) continue;
    if (!a.jumpTables || a.jumpTables.length === 0) continue;
    const keyUseCount = new Map();
    for (const jt of a.jumpTables) {
      const k = `${a.fn.addr}_${jt.tableAddr}_${jt.basePc}_${jt.numEntries}`;
      keyUseCount.set(k, (keyUseCount.get(k) || 0) + 1);
    }
    for (const jt of a.jumpTables) {
      const k = `${a.fn.addr}_${jt.tableAddr}_${jt.basePc}_${jt.numEntries}`;
      if (!jtHelperByKey.has(k) && (keyUseCount.get(k) > 1 || a.blocks.length > 256 || jt.targetBbIds.length > 64)) {
        jtHelperByKey.set(k, -1);
        jtHelpers.push({ key: k, targetBbIds: jt.targetBbIds, defaultBbId: jt.defaultBbId });
      }
    }
  }

  // Does any v2 function use dynamic BLR or unresolved BR?
  const analysisByAddr = new Map(analyses.map((a) => [a.fn.addr, a]));
  const hasDynamicBlr = (a) => {
    if (useLibcSimd && a.libcIntrinsic) return false;
    for (const ins of a.insns) {
      if (ins.op === "blr" && !(ins.staticBlrTarget != null && analysisByAddr.has(ins.staticBlrTarget))) return true;
    }
    return a.stats.unresolvedIndirectBranches > 0 || Boolean(a.jumpTables?.some((j) => j.kind === "ptr_table"));
  };
  const needsLookupTable = isV2 && analyses.length > 0 && analyses.some(hasDynamicBlr);

  // Build closed-world address-taken function set for compact `table 0`!
  const addrTakenSet = new Set();
  if (needsLookupTable) {
    if (addressTakenAddrs && addressTakenAddrs.size > 0) {
      for (const a of analyses) {
        if (addressTakenAddrs.has(a.fn.addr)) addrTakenSet.add(a.fn.addr);
      }
    }
    // Fallback if caller didn't pass addressTakenAddrs (e.g. unit test): include all lifted functions
    if (addrTakenSet.size === 0) {
      for (const a of analyses) addrTakenSet.add(a.fn.addr);
    }
  }

  // Wave 18: Load optional PGO BLR Profile (`--blr-profile <json>` or `KW_BLR_PROFILE=<json>`)
  // Format: { "<blr_pc>": [[target_va, count], ...] } -> monomorphic / bimorphic direct-call PIC guards!
  const blrProfileMap = new Map();
  let picBlrSites = 0;
  const blrProfSrc = blrProfile ?? (process.env.KW_BLR_PROFILE || null);
  if (useNativeTwoTier && blrProfSrc && analyses.length > 0) {
    let parsed = null;
    if (typeof blrProfSrc === "string") {
      try { parsed = JSON.parse(readFileSync(blrProfSrc, "utf8")); } catch { parsed = null; }
    } else if (typeof blrProfSrc === "object") {
      parsed = blrProfSrc;
    }
    if (parsed && typeof parsed === "object") {
      for (const [k, rawEntries] of Object.entries(parsed)) {
        const blrPc = Number(k);
        if (!Number.isFinite(blrPc) || !Array.isArray(rawEntries) || rawEntries.length === 0) continue;
        const sorted = rawEntries
          .filter((e) => Array.isArray(e) && e.length >= 2 && Number(e[1]) > 0)
          .map((e) => [Number(e[0]), Number(e[1])])
          .sort((a, b) => b[1] - a[1]);
        const total = sorted.reduce((s, e) => s + e[1], 0);
        if (total < 10) continue;
        const liftedTop = sorted.filter(([va]) => analysisByAddr.has(va));
        if (liftedTop.length === 0) continue;
        const [t0, c0] = liftedTop[0];
        const picked = [];
        if (c0 / total >= 0.50) {
          picked.push(t0);
          if (liftedTop.length >= 2) {
            const [t1, c1] = liftedTop[1];
            if (c1 / total >= 0.12 && (c0 + c1) / total >= 0.70) picked.push(t1);
          }
        } else if (liftedTop.length >= 2) {
          const [t1, c1] = liftedTop[1];
          if (c0 / total >= 0.25 && c1 / total >= 0.15 && (c0 + c1) / total >= 0.60) {
            picked.push(t0, t1);
          }
        }
        if (picked.length > 0) {
          blrProfileMap.set(blrPc, picked);
          picBlrSites++;
          for (const va of picked) addrTakenSet.add(va);
        }
      }
    }
  }
  const enableProfileBlr = Boolean(
    needsLookupTable && useHostHelpers && (profileBlr || process.env.KW_PROFILE_BLR_EMIT === "1")
  );

  // Wave 18: Interprocedural Field-Sensitive Per-Slot Escape Analysis SROA (when emitting multi-fn module)
  if (useNativeTwoTier && analyses.length > 1 && process.env.KW_FIELD_SROA !== "0") {
    refineSroaInterprocedural(analyses, addrTakenSet);
  }

  // ---- Closed-World Interprocedural Analysis (Wave 16 Native Multi-Value ABI + SROA) ----
  const CALLEE_TRANS_GPR_MASK = 0x3ff80100;
  const calleeMap = new Map();
  let nextImportFuncIdx = 0;

  for (const m of mathImports) {
    calleeMap.set(m.addr, { kind: "math_f64", wasmFuncIdx: nextImportFuncIdx++, usesFpRegs: true, canBailout: false });
  }
  for (const s of stubImports) {
    calleeMap.set(s.addr, { kind: "aot_fn", wasmFuncIdx: nextImportFuncIdx++, usesFpRegs: true, canBailout: true, liveInGprs: 0xffffffff, nativeSig: false });
  }
  let dispatchCallIdx = -1;
  let handleSvcIdx = -1;
  let stepFallbackIdx = -1;
  let recordBlrIdx = -1;
  if (useHostHelpers) {
    dispatchCallIdx = nextImportFuncIdx++;
    handleSvcIdx = nextImportFuncIdx++;
    stepFallbackIdx = nextImportFuncIdx++;
    if (enableProfileBlr) recordBlrIdx = nextImportFuncIdx++;
  }

  const hostBailoutTrap = useHostHelpers && useHwMemDirect && useNativeTwoTier;
  const fnInfos = [];
  for (const a of analyses) {
    const isIntrinsic = useLibcSimd && Boolean(a.libcIntrinsic);
    const localDynBlr = hasDynamicBlr(a);
    const localSvc = !isIntrinsic && a.insns.some((ins) => ins.op === "svc");
    const localStepFallback = !isIntrinsic && a.insns.some((ins) => ins.op !== "svc" && insnMayBailoutLocally(ins));
    const localFallback = localSvc || localStepFallback;
    const hasSpHoistFault = !isIntrinsic && !useHwMemDirect && mode === "whole-fn-hoist" && Boolean(a.spFrame?.hoistable && a.spFrame.hoistedOps > 0);
    // When hostBailoutTrap is enabled (hwMemDirect + hostHelpers), host helpers trap directly back
    // to `invoke_lifted` on exit_group/fatal error and ALWAYS return BAILOUT_OK inline otherwise!
    const localBailout = hostBailoutTrap ? false : (localDynBlr || localFallback || hasSpHoistFault);
    const directLive = isIntrinsic ? INTRINSIC_ABI[a.libcIntrinsic].inGprMask : ((a.liveness?.liveInGprs ?? 0xffffffff) >>> 0);
    const hasUnresBr = (a.stats.unresolvedIndirectBranches || 0) > 0;
    const isSetjmpLike = !isIntrinsic && (
      /^_*sig?setjmp$/.test(a.fn.name) ||
      (((directLive & 0x40000000) !== 0) &&
        a.insns.some((ins) => ins.mem && ins.mem.isStore && ins.rn !== 31 && (ins.rt === 30 || (ins.mem.isPair && ins.rt2 === 30))))
    );
    const opaqueGpr = (!localBailout && !localStepFallback && !hasUnresBr && !isIntrinsic && !isSetjmpLike) ? ((a.liveness?.opaqueCalleeGprMask ?? 0) >>> 0) : 0;
    const valueLiveGpr = (directLive & ~opaqueGpr) >>> 0;
    const isAddrTaken = addrTakenSet.has(a.fn.addr);
    const localInVec = isIntrinsic ? 0 : (((a.liveness?.liveInVecs ?? 0) & (isSetjmpLike ? 0xffff : 0xff)) >>> 0);
    const localDefVecRet = isIntrinsic ? 0 : (((a.liveness?.defVecs ?? 0) & 0x0f) >>> 0);
    const info = {
      kind: "aot_fn",
      analysis: a,
      addr: a.fn.addr,
      isIntrinsic,
      intrinsicKind: isIntrinsic ? a.libcIntrinsic : null,
      nativeSig: useNativeTwoTier,
      wasmFuncIdx: -1,
      exportWrapIdx: -1,
      tableWrapIdx: -1,
      typeIdx: 0,
      directLiveInGprs: directLive,
      valueLiveInGprs: valueLiveGpr,
      liveInGprs: (((valueLiveGpr & CALLEE_TRANS_GPR_MASK) | ((localBailout || localStepFallback || isSetjmpLike) ? CALLEE_TRANS_GPR_MASK : 0))) >>> 0,
      hasLocalStepFallback: localStepFallback,
      isSetjmpLike,
      callsSetjmp: isSetjmpLike,
      usesFpRegs: isIntrinsic ? false : Boolean(a.abi.usesFpRegs),
      transUsesFp: isIntrinsic ? false : (Boolean(a.abi.usesFpRegs) || localDynBlr || localStepFallback),
      inVecMask: localInVec,
      returnsVecMask: isAddrTaken ? localDefVecRet : 0,
      canBailout: localBailout,
      readsX30: !isIntrinsic && (isSetjmpLike || hasUnresBr || Boolean(a.jumpTables?.some((j) => j.needsTableGuard || j.kind === "ptr_table"))),
      anyCalleeReadsStackArgs: localDynBlr,
      readsCallerStackArgs: isIntrinsic ? false : Boolean(a.abi.readsCallerStackArgs),
      enableSroa: false,
      enableNonLeafSroa: false,
      deadSpAdjust: false,
      inGprMask: isIntrinsic ? INTRINSIC_ABI[a.libcIntrinsic].inGprMask : (directLive & 0x1ff),
      needsSp: isIntrinsic ? false : (isSetjmpLike || Boolean(a.abi.touchesSp) || localDynBlr || localFallback),
      needsRegsPtr: isIntrinsic ? false : (isSetjmpLike || localBailout || localDynBlr || localFallback || Boolean(a.abi.readsSysReg) || localInVec !== 0 || (isAddrTaken && localDefVecRet !== 0) || !useHwMemDirect),
      needsPermBase: isIntrinsic ? false : (!useHwMemDirect),
      returnsX1: false,
      returnsX23: false,
      allocGprMask: 0xffffffff,
      allocVecMask: 0xffffffff,
    };
    fnInfos.push(info);
    calleeMap.set(a.fn.addr, info);
  }

  // Extract direct call/tail-call edges for every function
  const directEdges = fnInfos.map((info) => {
    const a = info.analysis;
    if (info.isIntrinsic) return { info, targets: [], tailTargets: [], hasUnliftedTarget: false, readsX1OnCall: new Set(), readsX23OnCall: new Set(), readsVecOnCall: new Map(), passGprOnCall: new Map(), passVecOnCall: new Map(), hasBlrReadingX1: false, hasBlrPassX1: false };
    const targets = new Set();
    const tailTargets = new Set();
    const readsX1OnCall = new Set();
    const readsX23OnCall = new Set();
    const readsVecOnCall = new Map();
    const passGprOnCall = new Map();
    const passVecOnCall = new Map();
    let hasUnliftedTarget = false;
    let hasBlrReadingX1 = false;
    let hasBlrPassX1 = false;
    for (const ins of a.insns) {
      if (ins.flow === "bl") {
        if (calleeMap.has(ins.target)) {
          targets.add(ins.target);
          const dirG = ins.directPostCallGprLive ?? ins.postCallGprLive ?? 0;
          const dirV = ins.directPostCallVecLive ?? ins.postCallVecLive ?? 0;
          const pasG = ins.retPassthroughPostCallGpr ?? 0;
          const pasV = ins.retPassthroughPostCallVec ?? 0;
          if (dirG & 0x2) readsX1OnCall.add(ins.target);
          if (dirG & 0xc) readsX23OnCall.add(ins.target);
          if (dirV & 0x0f) readsVecOnCall.set(ins.target, (readsVecOnCall.get(ins.target) || 0) | (dirV & 0x0f));
          if (pasG & 0x0e) passGprOnCall.set(ins.target, (passGprOnCall.get(ins.target) || 0) | (pasG & 0x0e));
          if (pasV & 0x0f) passVecOnCall.set(ins.target, (passVecOnCall.get(ins.target) || 0) | (pasV & 0x0f));
        } else {
          hasUnliftedTarget = true;
        }
      } else if (ins.op === "blr") {
        const dirG = ins.directPostCallGprLive ?? ins.postCallGprLive ?? 0;
        const dirV = ins.directPostCallVecLive ?? ins.postCallVecLive ?? 0;
        const pasG = ins.retPassthroughPostCallGpr ?? 0;
        const pasV = ins.retPassthroughPostCallVec ?? 0;
        if (ins.staticBlrTarget != null && calleeMap.has(ins.staticBlrTarget)) {
          targets.add(ins.staticBlrTarget);
          if (dirG & 0x2) readsX1OnCall.add(ins.staticBlrTarget);
          if (dirG & 0xc) readsX23OnCall.add(ins.staticBlrTarget);
          if (dirV & 0x0f) readsVecOnCall.set(ins.staticBlrTarget, (readsVecOnCall.get(ins.staticBlrTarget) || 0) | (dirV & 0x0f));
          if (pasG & 0x0e) passGprOnCall.set(ins.staticBlrTarget, (passGprOnCall.get(ins.staticBlrTarget) || 0) | (pasG & 0x0e));
          if (pasV & 0x0f) passVecOnCall.set(ins.staticBlrTarget, (passVecOnCall.get(ins.staticBlrTarget) || 0) | (pasV & 0x0f));
        } else {
          if (dirG & 0x2) hasBlrReadingX1 = true;
          if (pasG & 0x2) hasBlrPassX1 = true;
        }
      } else if (ins.flow === "b" || ins.flow === "bcond" || ins.flow === "cbz" || ins.flow === "tbz") {
        if (ins.target >= 0 && !a.bbByPc.has(ins.target)) {
          if (calleeMap.has(ins.target)) {
            targets.add(ins.target);
            tailTargets.add(ins.target);
          } else {
            hasUnliftedTarget = true;
          }
        }
      }
    }
    return { info, targets: [...targets], tailTargets: [...tailTargets], hasUnliftedTarget, readsX1OnCall, readsX23OnCall, readsVecOnCall, passGprOnCall, passVecOnCall, hasBlrReadingX1, hasBlrPassX1 };
  });

  if (isV2 && analyses.length > 0) {
    // 0. Propagate transitive FP/Vec usage (`transUsesFp`) without bloating integer callers with FP locals!
    for (const edge of directEdges) {
      if (edge.hasUnliftedTarget) edge.info.transUsesFp = true;
    }
    let fpChanged = true;
    let fpGuard = 0;
    while (fpChanged && fpGuard < 128) {
      fpChanged = false;
      fpGuard++;
      for (const edge of directEdges) {
        const caller = edge.info;
        if (caller.transUsesFp) continue;
        for (const tAddr of edge.targets) {
          const callee = calleeMap.get(tAddr);
          if (callee && (callee.transUsesFp || callee.usesFpRegs)) {
            caller.transUsesFp = true;
            fpChanged = true;
            break;
          }
        }
      }
    }

    // 1. Seed unlifted targets + caller X1/X23/Vec return demand
    let anyBlrReadsX1 = false;
    for (const edge of directEdges) {
      if (edge.hasBlrReadingX1) anyBlrReadsX1 = true;
      if (edge.hasUnliftedTarget) {
        if (!hostBailoutTrap) {
          edge.info.canBailout = true;
          edge.info.liveInGprs = (edge.info.liveInGprs | CALLEE_TRANS_GPR_MASK) >>> 0;
        }
        edge.info.readsX30 = true;
        edge.info.anyCalleeReadsStackArgs = true;
        edge.info.needsSp = true;
        edge.info.needsRegsPtr = true;
      }
      for (const t of edge.readsX1OnCall) {
        const ci = calleeMap.get(t);
        if (ci && ci.kind === "aot_fn" && !ci.isIntrinsic) ci.returnsX1 = true;
      }
      for (const t of edge.readsX23OnCall) {
        const ci = calleeMap.get(t);
        if (ci && ci.kind === "aot_fn" && !ci.isIntrinsic) ci.returnsX23 = true;
      }
      for (const [t, vMask] of edge.readsVecOnCall) {
        const ci = calleeMap.get(t);
        if (ci && ci.kind === "aot_fn" && !ci.isIntrinsic && ci.transUsesFp) {
          ci.returnsVecMask = (ci.returnsVecMask | (vMask & 0x0f)) >>> 0;
        }
      }
    }
    for (const addr of addrTakenSet) {
      const ci = calleeMap.get(addr);
      if (ci && ci.kind === "aot_fn" && !ci.isIntrinsic && ci.transUsesFp) {
        ci.returnsVecMask = (ci.returnsVecMask | 0x0f) >>> 0;
      }
    }
    if (anyBlrReadsX1) {
      for (const addr of addrTakenSet) {
        const ci = calleeMap.get(addr);
        if (ci && ci.kind === "aot_fn" && !ci.isIntrinsic && ((ci.analysis.liveness.defGprs & 2) !== 0 || ci.analysis.stats.tailCalls > 0)) {
          ci.returnsX1 = true;
        }
      }
    }

    // 2. Fixed-point propagation of `canBailout`, `inVecMask`, `returnsVecMask`, `anyCalleeReadsStackArgs`, `returnsX1`, `returnsX23`, `liveInGprs`
    let changed = true;
    let guard = 0;
    while (changed && guard < 128) {
      changed = false;
      guard++;
      for (const edge of directEdges) {
        const caller = edge.info;
        for (const tAddr of edge.targets) {
          const callee = calleeMap.get(tAddr);
          if (!callee) continue;
          if (callee.canBailout && !caller.canBailout) { caller.canBailout = true; changed = true; }
          if (callee.readsCallerStackArgs && !caller.anyCalleeReadsStackArgs) {
            caller.anyCalleeReadsStackArgs = true; changed = true;
          }
          const mergedLive = (caller.liveInGprs | (callee.liveInGprs & CALLEE_TRANS_GPR_MASK)) >>> 0;
          if (mergedLive !== caller.liveInGprs) { caller.liveInGprs = mergedLive; changed = true; }
          // Propagate FP arg pass-through if caller didn't define the v0..v7 arg that callee reads!
          if (callee.inVecMask) {
            const passIn = (callee.inVecMask & ~(caller.analysis.liveness.defVecs & 0xff)) >>> 0;
            const nv = (caller.inVecMask | passIn) >>> 0;
            if (nv !== caller.inVecMask) { caller.inVecMask = nv; changed = true; }
          }
        }
        // Propagate callsSetjmp up the call graph so every ancestor of setjmp keeps its guest stack
        // frame & x19..x30/d8..d15 intact for longjmp unwinding into the host interpreter!
        for (const tAddr of edge.targets) {
          const callee = calleeMap.get(tAddr);
          if (callee && callee.callsSetjmp && !caller.callsSetjmp) {
            caller.callsSetjmp = true;
            caller.readsX30 = true;
            caller.needsRegsPtr = true;
            caller.needsSp = true;
            caller.liveInGprs = (caller.liveInGprs | 0x7ff80000) >>> 0;
            caller.inVecMask = (caller.inVecMask | 0xff00) >>> 0;
            changed = true;
          }
        }
        // Propagate returnsX1 / returnsX23 / returnsVecMask along non-tail return-passthrough BL edges!
        for (const [tAddr, pasG] of edge.passGprOnCall) {
          const callee = calleeMap.get(tAddr);
          if (!callee || callee.kind !== "aot_fn" || callee.isIntrinsic) continue;
          if (caller.returnsX1 && (pasG & 0x2) && !callee.returnsX1) { callee.returnsX1 = true; changed = true; }
          if (caller.returnsX23 && (pasG & 0xc) && !callee.returnsX23) { callee.returnsX23 = true; changed = true; }
        }
        for (const [tAddr, pasV] of edge.passVecOnCall) {
          const callee = calleeMap.get(tAddr);
          if (!callee || callee.kind !== "aot_fn" || callee.isIntrinsic || !callee.transUsesFp) continue;
          const req = caller.returnsVecMask & pasV;
          if (req) {
            const nv = (callee.returnsVecMask | req) >>> 0;
            if (nv !== callee.returnsVecMask) { callee.returnsVecMask = nv; changed = true; }
          }
        }
        if (edge.hasBlrPassX1 && caller.returnsX1 && !anyBlrReadsX1) {
          anyBlrReadsX1 = true;
          for (const addr of addrTakenSet) {
            const ci = calleeMap.get(addr);
            if (ci && ci.kind === "aot_fn" && !ci.isIntrinsic && ((ci.analysis.liveness.defGprs & 2) !== 0 || ci.analysis.stats.tailCalls > 0) && !ci.returnsX1) {
              ci.returnsX1 = true; changed = true;
            }
          }
        }
        // Propagate returnsX1 / returnsX23 / returnsVecMask / readsX30 along tail-call edges
        for (const tAddr of edge.tailTargets) {
          const callee = calleeMap.get(tAddr);
          if (!callee || callee.kind !== "aot_fn" || callee.isIntrinsic) continue;
          if (callee.readsX30 && !caller.readsX30) { caller.readsX30 = true; caller.needsRegsPtr = true; changed = true; }
          if (caller.returnsX1 && !callee.returnsX1) { callee.returnsX1 = true; changed = true; }
          if (caller.returnsX23 && !callee.returnsX23) { callee.returnsX23 = true; changed = true; }
          if (caller.returnsVecMask && callee.transUsesFp) {
            const nv = (callee.returnsVecMask | caller.returnsVecMask) >>> 0;
            if (nv !== callee.returnsVecMask) { callee.returnsVecMask = nv; changed = true; }
          }
        }
      }
    }

    // 3. Finalize per-function SROA & dead-SP eligibility (on `!canBailout` functions -> 100% sound!)
    for (let i = 0; i < fnInfos.length; i++) {
      const info = fnInfos[i];
      const a = info.analysis;
      if (info.returnsX1 && ((a.liveness.retPassthroughGprs ?? 0) & 2)) {
        info.inGprMask = (info.inGprMask | 2) & 0x1ff;
      }
      if (info.returnsX23 && ((a.liveness.retPassthroughGprs ?? 0) & 0xc)) {
        info.inGprMask = (info.inGprMask | (a.liveness.retPassthroughGprs & 0xc)) & 0x1ff;
      }
      if (useNativeTwoTier && !info.isIntrinsic && !info.canBailout && !info.callsSetjmp && a.sroa && (a.stats.unresolvedIndirectBranches || 0) === 0) {
        info.enableSroa = true;
        info.enableNonLeafSroa = !info.anyCalleeReadsStackArgs;
        if (a.sroa.spUnusedLocally && (!a.sroa.promotedSlots.some((sl) => sl.requiresNoStackArgCallees) || info.enableNonLeafSroa)) {
          // Only drop SP if no unlifted target / local fallback / dynBlr needs SP in regs!
          if (!directEdges[i].hasUnliftedTarget && !hasDynamicBlr(a) && !a.insns.some((ins) => ins.op === "svc" || insnMayBailoutLocally(ins))) {
            info.needsSp = false;
          }
        }
        // Recompute non-param entry load mask after callee-saved elision & opaque callee-saved mask
        const elidedCs = a.sroa.elidedCalleeGprMask >>> 0;
        const opaqueGpr = info.hasLocalStepFallback ? 0 : ((a.liveness.opaqueCalleeGprMask ?? 0) >>> 0);
        const remNonParamLive = ((a.liveness.liveInGprs & 0x3ffffe00 & ~elidedCs & ~opaqueGpr) >>> 0);
        const opaqueVec = info.hasLocalStepFallback ? 0 : ((a.liveness.opaqueCalleeVecMask ?? 0) >>> 0);
        const remVecEntry = a.abi.usesFpRegs ? (((a.liveness.liveInVecs | ((a.liveness.retPassthroughVecs ?? 0) & info.returnsVecMask)) & ~a.sroa.elidedCalleeVecMask & ~opaqueVec) >>> 0) : 0;
        const remVecExit = a.abi.usesFpRegs ? ((a.liveness.defVecs & info.returnsVecMask) >>> 0) : 0;
        if (info.readsX30) info.needsRegsPtr = true;
        if (remNonParamLive !== 0 || remVecEntry !== 0 || remVecExit !== 0 || info.returnsX23) {
          info.needsRegsPtr = true;
        }
      } else if (!info.isIntrinsic) {
        if (info.canBailout || info.returnsX23 || info.inVecMask !== 0 || info.returnsVecMask !== 0) {
          info.needsRegsPtr = true;
        }
        const hasUnresBr = (a.stats.unresolvedIndirectBranches || 0) > 0;
        const opaqueGpr = (info.canBailout || info.hasLocalStepFallback || hasUnresBr) ? 0 : ((a.liveness.opaqueCalleeGprMask ?? 0) >>> 0);
        if ((a.liveness.liveInGprs & 0x3ffffe00 & ~opaqueGpr) !== 0) {
          info.needsRegsPtr = true;
        }
        const opaqueVec = (info.canBailout || info.hasLocalStepFallback || hasUnresBr) ? 0 : ((a.liveness.opaqueCalleeVecMask ?? 0) >>> 0);
        if (a.abi.usesFpRegs && ((a.liveness.liveInVecs & ~opaqueVec) !== 0)) {
          info.needsRegsPtr = true;
        }
      }
    }

    // 4. Exact interprocedural propagation of `inGprMask` (x0..x8), `needsSp`, `needsRegsPtr`, `needsPermBase`!
    if (useNativeTwoTier) {
      // Precompute per-BB gen/kill for x0..x8 (excluding BL/tail-B which depend on callee.inGprMask)
      const fnBbInfo = fnInfos.map((info) => {
        if (info.isIntrinsic) return null;
        const a = info.analysis;
        const n = a.blocks.length;
        const bbData = [];
        for (let b = 0; b < n; b++) {
          const insns = a.blocks[b].insns;
          const items = [];
          for (const ins of insns) {
            let u = 0, d = 0;
            if (ins.flow === "bl") {
              items.push({ kind: "call", target: ins.target });
              continue;
            }
            if (ins.op === "blr") {
              items.push({ kind: "blr", rn: ins.rn, staticTarget: ins.staticBlrTarget ?? -1 });
              continue;
            }
            if (ins.op === "svc" || insnMayBailoutLocally(ins)) {
              items.push({ kind: "all" });
              continue;
            }
            for (const r of insnUseGprs(ins)) if (r <= 8) u |= 1 << r;
            for (const r of insnDefGprs(ins)) if (r <= 8) d |= 1 << r;
            if (u || d) items.push({ kind: "op", u, d });
          }
          const last = insns[insns.length - 1];
          let tailTarget = -1;
          let tailUnknown = false;
          if (last) {
            if ((last.flow === "b" || last.flow === "bcond" || last.flow === "cbz" || last.flow === "tbz") &&
                last.target >= 0 && !a.bbByPc.has(last.target)) {
              if (calleeMap.has(last.target)) tailTarget = last.target;
              else tailUnknown = true;
            } else if (last.flow === "br" && !a.blocks[b].jumpTable) {
              tailUnknown = true;
            }
          }
          bbData.push({ items, succs: a.blocks[b].succs, tailTarget, tailUnknown });
        }
        return bbData;
      });

      let pChanged = true;
      let pGuard = 0;
      while (pChanged && pGuard < 64) {
        pChanged = false;
        pGuard++;
        for (let idx = 0; idx < fnInfos.length; idx++) {
          const info = fnInfos[idx];
          if (info.isIntrinsic) continue;
          const bbData = fnBbInfo[idx];
          const n = bbData.length;
          const liveIn = new Uint16Array(n);
          const liveOut = new Uint16Array(n);
          let bChg = true;
          let bG = 0;
          while (bChg && bG < 64) {
            bChg = false;
            bG++;
            for (let b = n - 1; b >= 0; b--) {
              const bd = bbData[b];
              let cur = 0;
              for (const s of bd.succs) cur |= liveIn[s];
              if (bd.tailUnknown) cur |= 0x1ff;
              else if (bd.tailTarget >= 0) cur |= (calleeMap.get(bd.tailTarget)?.inGprMask ?? 0x1ff);
              liveOut[b] = cur;
              for (let k = bd.items.length - 1; k >= 0; k--) {
                const it = bd.items[k];
                if (it.kind === "op") {
                  cur = (cur & ~it.d) | it.u;
                } else if (it.kind === "call") {
                  const cm = calleeMap.get(it.target);
                  const cUse = cm ? (cm.inGprMask ?? 0xff) : 0x1ff;
                  cur = cUse; // BL clobbers x0..x8 (caller-saved!)
                } else if (it.kind === "blr") {
                  const cm = it.staticTarget >= 0 ? calleeMap.get(it.staticTarget) : null;
                  const cUse = cm ? (cm.inGprMask ?? 0xff) : 0x1ff;
                  cur = cUse | (it.rn <= 8 ? (1 << it.rn) : 0);
                } else {
                  cur = 0x1ff;
                }
              }
              if (cur !== liveIn[b]) {
                liveIn[b] = cur;
                bChg = true;
              }
            }
          }
          const newMask = (info.inGprMask | (liveIn[0] & 0x1ff)) & 0x1ff;
          if (newMask !== info.inGprMask) {
            info.inGprMask = newMask;
            pChanged = true;
          }
        }
        // Propagate needsSp, needsRegsPtr, needsPermBase across direct edges
        for (const edge of directEdges) {
          const caller = edge.info;
          for (const tAddr of edge.targets) {
            const callee = calleeMap.get(tAddr);
            if (!callee || callee.kind !== "aot_fn") continue;
            if (callee.needsSp && !caller.needsSp) { caller.needsSp = true; pChanged = true; }
            if (callee.needsRegsPtr && !caller.needsRegsPtr) { caller.needsRegsPtr = true; pChanged = true; }
            if (callee.needsPermBase && !caller.needsPermBase) { caller.needsPermBase = true; pChanged = true; }
          }
        }
      }

      // Set deadSpAdjust + compact local allocation masks!
      for (let i = 0; i < fnInfos.length; i++) {
        const info = fnInfos[i];
        if (info.isIntrinsic) continue;
        const a = info.analysis;
        info.deadSpAdjust = info.enableSroa && !info.needsSp;
        let allocG = (info.inGprMask | a.liveness.usedGprs | a.liveness.defGprs | 0x3 | (info.needsSp ? 0x80000000 : 0)) >>> 0;
        for (const tAddr of directEdges[i].targets) {
          const ci = calleeMap.get(tAddr);
          if (ci && ci.inGprMask) allocG = (allocG | ci.inGprMask) >>> 0;
        }
        if (info.canBailout) allocG = (allocG | 0x800000ff) >>> 0;
        info.allocGprMask = allocG;
        info.allocVecMask = a.abi.usesFpRegs
          ? ((a.liveness.usedVecs | a.liveness.defVecs | (info.returnsVecMask ?? 0) | (info.canBailout ? 0xffffffff : 0)) >>> 0)
          : 0;
      }
    }
  }

  // ---- Wave 17: Constant-Arg & Constant-Callback Specialization (`$fn_spec_k`) ----
  // Detects hot/dominant `BL` call sites passing constant function pointers (devirtualizing `BLR`!)
  // or constant branch-controlling integer flags (e.g. `biasRight=0`), clones up to 24 compact
  // specialized callees with constants baked in so `wasm-opt -O3` folds dead branches & inlines callbacks!
  const specFnInfos = [];
  const specCallByPc = new Map(); // caller BL insn.pc -> specInfo
  if (useNativeTwoTier && useHwMemDirect && analyses.length > 0 && process.env.KW_CONST_SPEC !== "0") {
    // Pre-scan which param regs (0..5) each compact pureNative callee tests in branches/compares or uses in BLR
    const calleeTestMask = new Map();
    const calleeBlrMask = new Map();
    const calleeHasBlr = new Set();
    for (const info of fnInfos) {
      if (info.isIntrinsic || info.canBailout) continue;
      const a = info.analysis;
      if (a.insns.length < 12 || a.insns.length > 450) continue;
      let tMask = 0;
      let bMask = 0;
      let anyBlr = false;
      // Track single-def copies of param regs (`mov x19, x2` -> `x19` holds param 2)
      const defCnt = new Int32Array(32);
      const copySrc = new Int32Array(32).fill(-1);
      for (const ins of a.insns) {
        if (ins.op === "blr") anyBlr = true;
        for (const r of insnDefGprs(ins)) if (r < 31) defCnt[r]++;
        if (ins.op === "orr_reg" && ins.is64 && ins.rn === 31 && ins.shift === 0 && ins.rd < 31 && ins.rm <= 5) {
          copySrc[ins.rd] = ins.rm;
        }
      }
      const rootParam = (r) => {
        if (r <= 5 && defCnt[r] === 0) return r;
        if (r < 31 && defCnt[r] === 1 && copySrc[r] >= 0 && defCnt[copySrc[r]] === 0) return copySrc[r];
        return -1;
      };
      for (const ins of a.insns) {
        if (ins.op === "cbz" || ins.op === "cbnz" || ins.op === "tbz" || ins.op === "tbnz") {
          const rp = rootParam(ins.rt);
          if (rp >= 0) tMask |= (1 << rp);
        } else if (ins.op === "subs_imm" || ins.op === "ands_imm") {
          const rp = rootParam(ins.rn);
          if (rp >= 0) tMask |= (1 << rp);
        } else if (ins.op === "blr") {
          const rp = rootParam(ins.rn);
          if (rp >= 0) bMask |= (1 << rp);
        }
      }
      if (tMask !== 0) calleeTestMask.set(info.addr, tMask);
      if (bMask !== 0) calleeBlrMask.set(info.addr, bMask);
      if (anyBlr) calleeHasBlr.add(info.addr);
    }

    // Collect constant-arg BL call sites across all functions
    const specCandMap = new Map(); // key -> { calleeInfo, constArgs: Map<r, cv>, sites: [], score: number }
    for (const caller of fnInfos) {
      if (caller.isIntrinsic) continue;
      const a = caller.analysis;
      const inLoopBb = new Uint8Array(a.blocks.length);
      for (const lp of a.loops) for (const bId of lp.body) inLoopBb[bId] = 1;
      for (const bb of a.blocks) {
        const regVal = new Map(); // reg 0..30 -> { val: BigInt, isAddr: boolean, symAddr: number }
        const adrpPage = new Map();
        for (const ins of bb.insns) {
          const op = ins.op;
          if (op === "bl") {
            const callee = calleeMap.get(ins.target);
            if (callee && callee.kind === "aot_fn" && callee.nativeSig && !callee.isIntrinsic && !callee.canBailout) {
              const tMask = calleeTestMask.get(callee.addr) || 0;
              const bMask = calleeBlrMask.get(callee.addr) || 0;
              if (tMask !== 0 || bMask !== 0) {
                const picked = [];
                let isCallback = false;
                for (let r = 0; r <= 5; r++) {
                  if (!(callee.inGprMask & (1 << r))) continue;
                  const cv = regVal.get(r);
                  if (!cv) continue;
                  if (cv.isAddr && (bMask & (1 << r)) && calleeMap.has(cv.symAddr)) {
                    picked.push([r, cv]);
                    isCallback = true;
                  } else if (!cv.isAddr && (tMask & (1 << r))) {
                    picked.push([r, cv]);
                  }
                }
                if (picked.length > 0) {
                  const key = `${callee.addr}|${picked.map(([r, cv]) => `${r}=${cv.isAddr ? `@${cv.symAddr}` : cv.val}`).join(",")}`;
                  let cand = specCandMap.get(key);
                  if (!cand) {
                    cand = { calleeInfo: callee, constArgs: new Map(picked), sites: [], isCallback, inLoop: false };
                    specCandMap.set(key, cand);
                  }
                  cand.sites.push(ins.pc);
                  if (inLoopBb[bb.id]) cand.inLoop = true;
                }
              }
            }
            for (let r = 0; r <= 18; r++) { regVal.delete(r); adrpPage.delete(r); }
            regVal.delete(30); adrpPage.delete(30);
            continue;
          }
          if (op === "blr" || op === "svc") {
            for (let r = 0; r <= 18; r++) { regVal.delete(r); adrpPage.delete(r); }
            regVal.delete(30); adrpPage.delete(30);
            continue;
          }
          if (op === "movz" && ins.rd < 31) {
            const v = BigInt(ins.imm >>> 0) << BigInt(ins.shift || 0);
            regVal.set(ins.rd, { val: v, isAddr: false, symAddr: 0 });
            adrpPage.delete(ins.rd);
          } else if (op === "movn" && ins.rd < 31) {
            const v = (~(BigInt(ins.imm >>> 0) << BigInt(ins.shift || 0))) & (ins.is64 ? 0xffffffffffffffffn : 0xffffffffn);
            regVal.set(ins.rd, { val: v, isAddr: false, symAddr: 0 });
            adrpPage.delete(ins.rd);
          } else if (op === "movk" && ins.rd < 31 && regVal.has(ins.rd) && !regVal.get(ins.rd).isAddr) {
            const sh = BigInt(ins.shift || 0);
            const cur = regVal.get(ins.rd).val;
            const cleared = cur & ~(0xffffn << sh);
            const nv = cleared | (BigInt(ins.imm & 0xffff) << sh);
            regVal.set(ins.rd, { val: ins.is64 ? nv : (nv & 0xffffffffn), isAddr: false, symAddr: 0 });
          } else if (op === "orr_reg" && ins.rd < 31 && ins.rn === 31 && ins.shift === 0) {
            if (ins.rm === 31) regVal.set(ins.rd, { val: 0n, isAddr: false, symAddr: 0 });
            else if (regVal.has(ins.rm)) regVal.set(ins.rd, regVal.get(ins.rm));
            else regVal.delete(ins.rd);
            adrpPage.delete(ins.rd);
          } else if (op === "adr" && ins.rd < 31) {
            regVal.set(ins.rd, { val: BigInt(ins.imm), isAddr: true, symAddr: ins.imm });
            adrpPage.delete(ins.rd);
          } else if (op === "adrp" && ins.rd < 31) {
            adrpPage.set(ins.rd, ins.imm);
            regVal.delete(ins.rd);
          } else if (op === "add_imm" && ins.is64 && ins.rd < 31 && adrpPage.has(ins.rn)) {
            const symAddr = adrpPage.get(ins.rn) + ins.imm;
            regVal.set(ins.rd, { val: BigInt(symAddr), isAddr: true, symAddr });
            if (ins.rd !== ins.rn) adrpPage.delete(ins.rd);
          } else {
            for (const r of insnDefGprs(ins)) {
              if (r < 31) { regVal.delete(r); adrpPage.delete(r); }
            }
          }
        }
      }
    }

    // Score & pick top 24 highest-value specializations (callback devirt first, then multi-site / loop branch folding!)
    const pickedCands = [...specCandMap.values()]
      .filter((c) => c.isCallback || c.sites.length >= 2 || c.inLoop)
      .sort((a, b) => {
        const sa = (a.isCallback ? 1000 : 0) + (a.inLoop ? 50 : 0) + a.sites.length * 10 + a.constArgs.size * 5;
        const sb = (b.isCallback ? 1000 : 0) + (b.inLoop ? 50 : 0) + b.sites.length * 10 + b.constArgs.size * 5;
        return sb - sa;
      })
      .slice(0, 24);

    for (const cand of pickedCands) {
      const base = cand.calleeInfo;
      let cMask = 0;
      for (const r of cand.constArgs.keys()) cMask |= (1 << r);
      // Build constFnPtrRegs map (param r + single-def copies of r!) for direct callback devirt inside the clone!
      const constFnPtrRegs = new Map();
      const defCnt = new Int32Array(32);
      const copySrc = new Int32Array(32).fill(-1);
      for (const ins of base.analysis.insns) {
        for (const r of insnDefGprs(ins)) if (r < 31) defCnt[r]++;
        if (ins.op === "orr_reg" && ins.is64 && ins.rn === 31 && ins.shift === 0 && ins.rd < 31 && ins.rm <= 5) {
          copySrc[ins.rd] = ins.rm;
        }
      }
      for (const [r, cv] of cand.constArgs.entries()) {
        if (cv.isAddr && calleeMap.has(cv.symAddr) && defCnt[r] === 0) {
          constFnPtrRegs.set(r, cv.symAddr);
          for (let d = 0; d < 31; d++) {
            if (defCnt[d] === 1 && copySrc[d] === r) constFnPtrRegs.set(d, cv.symAddr);
          }
        }
      }
      const specInfo = {
        ...base,
        inGprMask: (base.inGprMask & ~cMask) >>> 0,
        constParamMask: cMask >>> 0,
        constParamValues: cand.constArgs,
        constFnPtrRegs: constFnPtrRegs.size > 0 ? constFnPtrRegs : null,
        isSpecClone: true,
        wasmFuncIdx: -1,
        typeIdx: -1,
      };
      specFnInfos.push(specInfo);
      for (const pc of cand.sites) specCallByPc.set(pc, specInfo);
    }
  }

  // ---- Wave 17: Build CPython-3.14-Style Wasm3 Tail-Call Threaded Switch Split Plans ----
  // Note: Full per-opcode `return_call_ref` splitting is gated on `KW_TAIL_SPLIT=1` because Cranelift's
  // ARM64 `tail` CC passes only 4 user GPRs (`x4..x7`, `x2..x3` = vmctx) and emits `x19..x30` save/restore
  // + stack-limit check on every chunk; cold-case outlining & Stackifier `br_table` run by default!
  const tailSplitByAddr = new Map();
  const tailSplitPlans = [];
  if (useNativeTwoTier && useHwMemDirect && analyses.length > 0 && process.env.KW_TAIL_SPLIT === "1") {
    for (const info of fnInfos) {
      const plan = buildTailSplitPlan(info, info.analysis, calleeMap);
      if (plan) {
        tailSplitByAddr.set(info.addr, plan);
        tailSplitPlans.push(plan);
      }
    }
  }
  // Remove unused jtHelpers for functions that are tail-call split!
  if (tailSplitPlans.length > 0) {
    const splitAddrs = new Set(tailSplitByAddr.keys());
    for (let i = jtHelpers.length - 1; i >= 0; i--) {
      const fnAddr = Number(jtHelpers[i].key.split("_")[0]);
      if (splitAddrs.has(fnAddr)) {
        jtHelperByKey.delete(jtHelpers[i].key);
        jtHelpers.splice(i, 1);
      }
    }
  }

  // ---- Wave 18: Build Dominator-Based Cold / Heavy Region Outlining Plans ----
  const outlinePlanByAddr = new Map();
  const allOutlinedRegions = [];
  if (useNativeTwoTier && useHwMemDirect && analyses.length > 0 && process.env.KW_COLD_OUTLINE !== "0") {
    for (const info of fnInfos) {
      if (info.isIntrinsic || tailSplitByAddr.has(info.addr)) continue;
      const plan = buildOutlinePlan(info, info.analysis, calleeMap);
      if (plan) {
        outlinePlanByAddr.set(info.addr, plan);
        for (const reg of plan.regions) {
          reg.coldTblIdx = allOutlinedRegions.length;
          allOutlinedRegions.push(reg);
        }
      }
    }
  }

  // ---- Wave 17: Build Sparse 1-Level Dispatcher Plans & Zero-Call u16 Memory-LUT Jump Tables ----
  const sparsePlanByAddr = new Map();
  if (mode !== "bb-emu" && analyses.length > 0) {
    for (const info of fnInfos) {
      if (info.isIntrinsic || tailSplitByAddr.has(info.addr)) continue;
      if (info.analysis.blocks.length > 256) {
        const sp = buildSparseDispatchPlan(info.analysis, outlinePlanByAddr.get(info.addr) || null);
        if (sp) sparsePlanByAddr.set(info.addr, sp);
      }
    }
  }

  // ---- Type section (Section 1) with deduplicated native multi-value signatures! ----
  const types = [];
  const typeIdxByKey = new Map();
  const internType = (params, results) => {
    const key = `${params.join(",")}=>${results.join(",")}`;
    if (typeIdxByKey.has(key)) return typeIdxByKey.get(key);
    const id = types.length;
    typeIdxByKey.set(key, id);
    types.push(() => {
      const t = new ByteBuf();
      t.u8(0x60);
      t.uleb(params.length);
      for (const p of params) t.u8(p);
      t.uleb(results.length);
      for (const r of results) t.u8(r);
      return t;
    });
    return id;
  };

  // type 0: uniform exported wrapper / v1 lifted fn type
  const expParams = regABI ? [...Array(9).fill(I64), I32, I32] : [I32, I32];
  const expResults = isV2 ? [I64, I32] : (regABI ? [I64] : []);
  internType(expParams, expResults);

  // table 0 unified signature: (x0..x7, sp, regsPtr, permBase) -> (x0, x1[, status]) in native two-tier mode!
  let tblTypeIdx = 0;
  let tblReturnsX1 = false;
  const tblHasStatus = fnInfos.some((f) => f.canBailout);
  if (needsLookupTable && useNativeTwoTier) {
    tblReturnsX1 = true;
    tblTypeIdx = internType([...Array(9).fill(I64), I32, I32], tblHasStatus ? [I64, I64, I32] : [I64, I64]);
  }

  const mathTypeIdx = mathImports.length > 0 ? internType([F64], [F64]) : -1;
  const hostHelperTypeIdx = useHostHelpers ? internType([I64, I32, I32], [I32]) : -1;
  const recordBlrTypeIdx = enableProfileBlr ? internType([I64, I64], []) : -1;
  const lookupTypeIdx = needsLookupTable ? internType([I64], [I32]) : -1;
  const useColdBlrHelper = Boolean(useNativeTwoTier && useHostHelpers && !tblHasStatus && needsLookupTable);
  const coldBlrTypeIdx = useColdBlrHelper
    ? internType([...Array(11).fill(I64), I32, I32], [I64, I64])
    : -1;
  const jtMapTypeIdx = jtHelpers.length > 0 ? internType([I32], [I32]) : -1;

  // Intern exact native multi-value type for every internal `$fn_int` and specialized clone `$fn_spec_k`
  for (const info of [...fnInfos, ...specFnInfos]) {
    if (useNativeTwoTier) {
      const p = [];
      for (let r = 0; r <= 8; r++) if (info.inGprMask & (1 << r)) p.push(I64);
      if (info.needsSp) p.push(I64);
      if (info.needsRegsPtr) p.push(I32);
      if (info.needsPermBase) p.push(I32);
      const res = [I64];
      if (info.returnsX1) res.push(I64);
      if (info.canBailout) res.push(I32);
      info.typeIdx = internType(p, res);
    } else {
      info.typeIdx = 0;
    }
  }

  // Intern 6-register ARM64 tail-CC signature `(i64, i64, i64, i64, i64, i32) -> (i64[, i64])` for tail-split plans!
  for (const plan of tailSplitPlans) {
    plan.tcTypeIdx = internType([I64, I64, I64, I64, I64, I32], plan.info.returnsX1 ? [I64, I64] : [I64]);
  }

  // Intern exact signatures for Wave 18 outlined cold/heavy regions!
  for (const reg of allOutlinedRegions) {
    const vecTy = reg.parentAnalysis.abi.unifiedVec ? V128 : F64;
    const p = [];
    for (let i = 0; i < reg.inGprList.length; i++) p.push(I64);
    for (let i = 0; i < reg.inVecList.length; i++) p.push(vecTy);
    if (reg.needsRegsPtr) p.push(I32);
    let res;
    if (reg.kind === "exit_only") {
      res = reg.parentInfo.returnsX1 ? [I64, I64] : [I64];
    } else {
      res = [I32];
      for (let i = 0; i < reg.modOutGprList.length; i++) res.push(I64);
      for (let i = 0; i < reg.modOutVecList.length; i++) res.push(vecTy);
    }
    reg.typeIdx = internType(p, res);
  }

  const typeSec = new ByteBuf();
  typeSec.uleb(types.length);
  for (const fn of types) typeSec.raw(fn().bytes);
  mod.section(1, typeSec);

  // ---- Import section (Section 2) ----
  const hasRoMem2 = useHwMemDirect && analyses.some(
    (a) => !(useLibcSimd && a.libcIntrinsic) && (a.stats?.roMem2Loads || 0) > 0
  );
  const hashMemIdx = hasRoMem2 ? 3 : 2;
  const impSec = new ByteBuf();
  const impCount = 2 + (hasRoMem2 ? 1 : 0) + mathImports.length + stubImports.length + (useHostHelpers ? 3 : 0) + (enableProfileBlr ? 1 : 0);
  impSec.uleb(impCount);
  // memory 0: env.memory
  impSec.str("env"); impSec.str("memory");
  impSec.u8(0x02); impSec.u8(0x00); impSec.uleb(20);
  // memory 1: env.guest_va
  impSec.str("env"); impSec.str("guest_va");
  impSec.u8(0x02); impSec.u8(0x00); impSec.uleb(16);
  // memory 2 (optional): env.rodata — ZERO-STORE immutable .rodata / .data.rel.ro!
  if (hasRoMem2) {
    impSec.str("env"); impSec.str("rodata");
    impSec.u8(0x02); impSec.u8(0x00); impSec.uleb(16);
  }

  for (const m of mathImports) {
    impSec.str("env"); impSec.str(m.name);
    impSec.u8(0x00); impSec.uleb(mathTypeIdx);
  }
  for (const s of stubImports) {
    impSec.str("env"); impSec.str(s.name);
    impSec.u8(0x00); impSec.uleb(0);
  }
  if (useHostHelpers) {
    impSec.str("env"); impSec.str("dispatch_call"); impSec.u8(0x00); impSec.uleb(hostHelperTypeIdx);
    impSec.str("env"); impSec.str("handle_svc"); impSec.u8(0x00); impSec.uleb(hostHelperTypeIdx);
    impSec.str("env"); impSec.str("step_fallback"); impSec.u8(0x00); impSec.uleb(hostHelperTypeIdx);
    if (enableProfileBlr) {
      impSec.str("env"); impSec.str("record_blr"); impSec.u8(0x00); impSec.uleb(recordBlrTypeIdx);
    }
  }
  mod.section(2, impSec);

  // ---- Wave 17 PGO / Hot-Function Front-of-`.text` Reordering ----
  // Pack the hottest call-graph cluster (tail-split interpreters, SIMD libc intrinsics,
  // loop-heavy high-in-degree helpers) contiguously at front-of-`.text` for Apple M5's 192 KiB L1i!
  const callInDegree = new Map();
  for (const edge of directEdges) {
    for (const t of edge.targets) callInDegree.set(t, (callInDegree.get(t) || 0) + 1);
  }
  const fnHotScore = (info) => {
    const a = info.analysis;
    if (tailSplitByAddr.has(info.addr)) return 1_000_000 + a.stats.insnCount;
    if (info.isIntrinsic) return 500_000;
    const inDeg = callInDegree.get(info.addr) || 0;
    const loops = a.stats.loopCount || 0;
    const jts = a.stats.brTableCount || 0;
    return (inDeg + 1) * (1 + loops * 6 + jts * 8) * 10 + Math.min(a.stats.insnCount, 800);
  };
  const orderedFnInfos = useNativeTwoTier
    ? [...fnInfos].sort((x, y) => fnHotScore(y) - fnHotScore(x) || x.addr - y.addr)
    : fnInfos;

  // ---- Assign defined function indices (Hot-First PGO Order!) ----
  let nextFuncIdx = nextImportFuncIdx;
  const definedTypeIndices = [];

  // 1. Internal native functions (`$fn_int`) + their tail-call split chunks + specialized clones contiguously!
  for (const info of orderedFnInfos) {
    info.wasmFuncIdx = nextFuncIdx++;
    definedTypeIndices.push(info.typeIdx);
    const plan = tailSplitByAddr.get(info.addr);
    if (plan) {
      for (const ch of plan.chunks) {
        ch.funcIdx = nextFuncIdx++;
        definedTypeIndices.push(plan.tcTypeIdx);
      }
    }
  }
  for (const sinfo of specFnInfos) {
    sinfo.wasmFuncIdx = nextFuncIdx++;
    definedTypeIndices.push(sinfo.typeIdx);
  }

  // 2. Thin exported wrappers (`$fn_exp`, Type 0) in two-tier mode
  if (useNativeTwoTier) {
    for (const info of orderedFnInfos) {
      info.exportWrapIdx = nextFuncIdx++;
      definedTypeIndices.push(0);
    }
  } else {
    for (const info of orderedFnInfos) info.exportWrapIdx = info.wasmFuncIdx;
  }

  // 3. Compact closed-world `BLR` table adapters (`$fn_tbl`, tblTypeIdx) ONLY for address-taken functions!
  let sortedForTable = null;
  let hashTableInfo = null;
  const jtLutByKey = new Map();
  if (needsLookupTable) {
    sortedForTable = fnInfos
      .filter((info) => addrTakenSet.has(info.addr))
      .sort((x, y) => x.addr - y.addr);
    if (useNativeTwoTier) {
      for (const info of sortedForTable) {
        info.tableWrapIdx = nextFuncIdx++;
        definedTypeIndices.push(tblTypeIdx);
      }
    } else {
      for (const info of sortedForTable) info.tableWrapIdx = info.wasmFuncIdx;
    }
    hashTableInfo = buildLookupHashTable(sortedForTable);

    // Pack ALL jump-table LUTs as read-only u16 arrays directly after the BLR hash table in `hashMemIdx`!
    // Eliminates ALL `$jt_map` function calls and 277+ `call` register clobbers in JS_CallInternal & sqlite3VdbeExec!
    if (jtHelpers.length > 0) {
      const lutChunks = [hashTableInfo.buf];
      let curOff = hashTableInfo.buf.length;
      for (const h of jtHelpers) {
        const fnAddr = Number(h.key.split("_")[0]);
        const sp = sparsePlanByAddr.get(fnAddr);
        const aligned = (curOff + 1) & ~1;
        if (aligned > curOff) { lutChunks.push(new Uint8Array(aligned - curOff)); curOff = aligned; }
        const arr = new Uint8Array(h.targetBbIds.length * 2);
        const dv = new DataView(arr.buffer);
        for (let i = 0; i < h.targetBbIds.length; i++) {
          const tid = h.targetBbIds[i];
          const val = sp ? sp.segIdByBb[tid] : tid;
          dv.setUint16(i * 2, val, true);
        }
        jtLutByKey.set(h.key, { off: curOff, memIdx: hashMemIdx });
        lutChunks.push(arr);
        curOff += arr.length;
      }
      const merged = new Uint8Array(curOff);
      let pos = 0;
      for (const c of lutChunks) { merged.set(c, pos); pos += c.length; }
      hashTableInfo.buf = merged;
      hashTableInfo.pages = Math.max(1, Math.ceil(curOff / 65536));
      jtHelpers.length = 0;
      jtHelperByKey.clear();
    }
  }

  // 4. O(1) `$lookup_pc` hash function & shared cold `$cold_blr_dispatch` helper
  let lookupPcFuncIdx = -1;
  if (needsLookupTable) {
    lookupPcFuncIdx = nextFuncIdx++;
    definedTypeIndices.push(lookupTypeIdx);
  }
  let coldBlrDispatchIdx = -1;
  if (useColdBlrHelper) {
    coldBlrDispatchIdx = nextFuncIdx++;
    definedTypeIndices.push(coldBlrTypeIdx);
  }

  // 5. Jump-table helpers
  for (const h of jtHelpers) {
    h.funcIdx = nextFuncIdx++;
    jtHelperByKey.set(h.key, h.funcIdx);
    definedTypeIndices.push(jtMapTypeIdx);
  }

  // 6. Wave 18 Outlined Cold/Heavy Region Helpers (placed in cold tail of `.text`!)
  for (const reg of allOutlinedRegions) {
    reg.wasmFuncIdx = nextFuncIdx++;
    definedTypeIndices.push(reg.typeIdx);
  }

  // ---- Function section (Section 3) ----
  const fnSec = new ByteBuf();
  fnSec.uleb(definedTypeIndices.length);
  for (const tid of definedTypeIndices) fnSec.uleb(tid);
  mod.section(3, fnSec);

  // ---- Table section (Section 4): Wasm3 typed non-null tables (table 0 = BLR, tables 1..K = tail-call, last = coldTbl) ----
  const useTypedFuncRefs = Boolean(useNativeTwoTier && needsLookupTable && sortedForTable && sortedForTable.length > 0);
  const hasBlrTable = Boolean(needsLookupTable && sortedForTable);
  const hasColdTbl = allOutlinedRegions.length > 0;
  let totalTables = (hasBlrTable ? 1 : 0) + tailSplitPlans.length;
  let nextTableIdx = hasBlrTable ? 1 : 0;
  for (const plan of tailSplitPlans) plan.tcTableIdx = nextTableIdx++;
  const coldTblTableIdx = hasColdTbl ? totalTables++ : -1;

  if (totalTables > 0) {
    const tblSec = new ByteBuf();
    tblSec.uleb(totalTables);
    if (hasBlrTable) {
      if (useTypedFuncRefs) {
        tblSec.u8(0x40); tblSec.u8(0x00); // table with init expr
        tblSec.u8(0x64); tblSec.sleb32(tblTypeIdx); // (ref $tblType) non-null!
        tblSec.u8(0x01);
        tblSec.uleb(sortedForTable.length);
        tblSec.uleb(sortedForTable.length);
        tblSec.u8(OP.ref_func); tblSec.uleb(sortedForTable[0].tableWrapIdx); tblSec.u8(OP.end);
      } else {
        tblSec.u8(FUNCREF);
        tblSec.u8(0x01);
        tblSec.uleb(sortedForTable.length);
        tblSec.uleb(sortedForTable.length);
      }
    }
    for (const plan of tailSplitPlans) {
      const entries = plan.mainJt.targetBbIds;
      const initFn = plan.chunkByRoot.get(entries[0]).funcIdx;
      tblSec.u8(0x40); tblSec.u8(0x00); // table with init expr
      tblSec.u8(0x64); tblSec.sleb32(plan.tcTypeIdx); // (ref $tcTypeIdx) non-null!
      tblSec.u8(0x01);
      tblSec.uleb(entries.length);
      tblSec.uleb(entries.length);
      tblSec.u8(OP.ref_func); tblSec.uleb(initFn); tblSec.u8(OP.end);
    }
    if (hasColdTbl) {
      tblSec.u8(FUNCREF);
      tblSec.u8(0x01);
      tblSec.uleb(allOutlinedRegions.length);
      tblSec.uleb(allOutlinedRegions.length);
    }
    mod.section(4, tblSec);
  }

  // ---- Memory section (Section 5): private immutable memory (`hashMemIdx`) for O(1) BLR hash table! ----
  if (needsLookupTable && hashTableInfo) {
    const memSec = new ByteBuf();
    memSec.uleb(1);
    memSec.u8(0x01); // min + max
    memSec.uleb(hashTableInfo.pages);
    memSec.uleb(hashTableInfo.pages);
    mod.section(5, memSec);
  }

  // ---- Global section (Section 6): $g_seg_valid (i32 = 1), $g_elf_base (i64 = 0), optional $g_tc_sp, optional excl monitor ----
  let segValidGlobalIdx = -1;
  let elfBaseGlobalIdx = -1;
  let tcSpGlobalIdx = -1;
  let exclAddrGlobalIdx = -1;
  let exclSizeGlobalIdx = -1;
  const hasExclusiveOps = analyses.some((a) => a.insns.some((i) => i.op === "ldxr" || i.op === "stxr" || i.op === "ldxp" || i.op === "stxp"));
  if (isV2 || hasExclusiveOps) {
    const globs = [];
    if (isV2) {
      segValidGlobalIdx = globs.length;
      globs.push([I32, 1]);
      elfBaseGlobalIdx = globs.length;
      globs.push([I64, 0]);
      if (tailSplitPlans.length > 0) {
        tcSpGlobalIdx = globs.length;
        globs.push([I32, 0x400]);
      }
    }
    if (hasExclusiveOps) {
      exclAddrGlobalIdx = globs.length;
      globs.push([I64, 0]);
      exclSizeGlobalIdx = globs.length;
      globs.push([I32, 0]);
    }
    const globSec = new ByteBuf();
    globSec.uleb(globs.length);
    for (const [ty, initVal] of globs) {
      globSec.u8(ty); globSec.u8(0x01);
      if (ty === I32) { globSec.u8(OP.i32_const); globSec.sleb32(initVal); }
      else { globSec.u8(OP.i64_const); globSec.sleb64(initVal); }
      globSec.u8(OP.end);
    }
    mod.section(6, globSec);
  }

  // ---- Export section (Section 7): export thin Type-0 wrappers + globals ----
  const expSec = new ByteBuf();
  const globExpCount = isV2 ? (tcSpGlobalIdx >= 0 ? 3 : 2) : 0;
  expSec.uleb(fnInfos.length + globExpCount);
  for (const info of fnInfos) {
    expSec.str(info.analysis.fn.name);
    expSec.u8(0x00);
    expSec.uleb(info.exportWrapIdx);
  }
  if (isV2) {
    expSec.str("g_seg_valid"); expSec.u8(0x03); expSec.uleb(segValidGlobalIdx);
    expSec.str("g_elf_base"); expSec.u8(0x03); expSec.uleb(elfBaseGlobalIdx);
    if (tcSpGlobalIdx >= 0) {
      expSec.str("g_tc_sp"); expSec.u8(0x03); expSec.uleb(tcSpGlobalIdx);
    }
  }
  mod.section(7, expSec);

  // ---- Element section (Section 9): populate BLR table 0 + tail-call switch tables 1..K ----
  if (totalTables > 0) {
    const elemSec = new ByteBuf();
    elemSec.uleb(totalTables);
    if (hasBlrTable) {
      if (useTypedFuncRefs) {
        elemSec.u8(0x06); // active, explicit table idx, typed elem exprs
        elemSec.uleb(0); // table 0
        elemSec.u8(OP.i32_const); elemSec.sleb32(0); elemSec.u8(OP.end);
        elemSec.u8(0x64); elemSec.sleb32(tblTypeIdx); // (ref $tblType)
        elemSec.uleb(sortedForTable.length);
        for (const info of sortedForTable) {
          elemSec.u8(OP.ref_func); elemSec.uleb(info.tableWrapIdx); elemSec.u8(OP.end);
        }
      } else {
        elemSec.u8(0x00);
        elemSec.u8(OP.i32_const); elemSec.sleb32(0); elemSec.u8(OP.end);
        elemSec.uleb(sortedForTable.length);
        for (const info of sortedForTable) elemSec.uleb(info.tableWrapIdx);
      }
    }
    for (const plan of tailSplitPlans) {
      const entries = plan.mainJt.targetBbIds;
      elemSec.u8(0x06);
      elemSec.uleb(plan.tcTableIdx);
      elemSec.u8(OP.i32_const); elemSec.sleb32(0); elemSec.u8(OP.end);
      elemSec.u8(0x64); elemSec.sleb32(plan.tcTypeIdx);
      elemSec.uleb(entries.length);
      for (const tid of entries) {
        elemSec.u8(OP.ref_func); elemSec.uleb(plan.chunkByRoot.get(tid).funcIdx); elemSec.u8(OP.end);
      }
    }
    if (hasColdTbl) {
      elemSec.u8(0x02);
      elemSec.uleb(coldTblTableIdx);
      elemSec.u8(OP.i32_const); elemSec.sleb32(0); elemSec.u8(OP.end);
      elemSec.u8(0x00);
      elemSec.uleb(allOutlinedRegions.length);
      for (const reg of allOutlinedRegions) elemSec.uleb(reg.wasmFuncIdx);
    }
    mod.section(9, elemSec);
  }

  // ---- Code section (Section 10) + preceding `metadata.code.branch_hint` custom section ----
  const modCtx = {
    abiVersion,
    hwMemDirect: useHwMemDirect,
    hasRoMem2,
    useTypedFuncRefs,
    isPie,
    hostHelpers: useHostHelpers,
    segValidGlobalIdx,
    elfBaseGlobalIdx,
    tcSpGlobalIdx,
    exclAddrGlobalIdx,
    exclSizeGlobalIdx,
    lookupPcFuncIdx,
    tblTypeIdx,
    tblReturnsX1,
    tblHasStatus,
    anyTblReadsX30: Boolean(sortedForTable && sortedForTable.some((f) => f.readsX30)),
    dispatchCallIdx,
    coldBlrDispatchIdx,
    handleSvcIdx,
    stepFallbackIdx,
    recordBlrIdx,
    blrProfileMap: picBlrSites > 0 ? blrProfileMap : null,
    jtHelperByKey,
    jtLutByKey,
    sparsePlanByAddr,
    outlinePlanByAddr,
    coldTblTableIdx,
    specCallByPc,
    loadVaddr,
  };

  const codeSec = new ByteBuf();
  codeSec.uleb(definedTypeIndices.length);
  const branchHintEntries = [];
  let curDefFuncIdx = nextImportFuncIdx;
  const pushBody = (body) => {
    const fidx = curDefFuncIdx++;
    if (body.branchHints && body.branchHints.length > 0) {
      const sorted = [...body.branchHints].sort((x, y) => x.off - y.off);
      // Deduplicate offsets
      const uniq = [];
      for (const h of sorted) {
        if (uniq.length === 0 || uniq[uniq.length - 1].off !== h.off) uniq.push(h);
      }
      branchHintEntries.push({ funcIdx: fidx, hints: uniq });
    }
    codeSec.uleb(body.bytes.length);
    codeSec.raw(body.bytes);
  };

  // 1. Internal native bodies (Hot-First PGO order, with tail-split chunks immediately following entry!)
  for (const info of orderedFnInfos) {
    const a = info.analysis;
    a.stats.pureNative = useNativeTwoTier && !info.canBailout;
    a.stats.sroaApplied = info.enableSroa;
    a.stats.deadSpApplied = info.deadSpAdjust;
    a.stats.libcSimdApplied = info.isIntrinsic;
    a.stats.addrTaken = addrTakenSet.has(info.addr);
    const plan = tailSplitByAddr.get(info.addr);
    if (plan) {
      a.stats.tailSplitChunks = plan.chunks.length;
      a.stats.bailoutSites = 0;
      const entryBody = emitTailSplitEntryBody(info, plan, modCtx);
      pushBody(entryBody);
      for (const ch of plan.chunks) {
        const chBody = emitTailSplitChunkBody(info, plan, ch, calleeMap, modCtx);
        pushBody(chBody);
      }
    } else if (info.isIntrinsic) {
      const body = emitLibcIntrinsicBody(info.intrinsicKind);
      a.stats.bailoutSites = 0;
      pushBody(body);
    } else {
      const body = emitFunctionBody(a, mode, calleeMap, modCtx, info);
      pushBody(body);
    }
  }
  for (const sinfo of specFnInfos) {
    const body = emitFunctionBody(sinfo.analysis, mode, calleeMap, modCtx, sinfo);
    pushBody(body);
  }

  // 2. Thin exported wrappers
  if (useNativeTwoTier) {
    for (const info of orderedFnInfos) {
      const body = emitExportWrapperBody(info, info.addr, segValidGlobalIdx, elfBaseGlobalIdx, isPie);
      pushBody(body);
    }
  }

  // 3. Compact closed-world `BLR` table adapters
  if (needsLookupTable && useNativeTwoTier && sortedForTable) {
    for (const info of sortedForTable) {
      const body = emitTableAdapterBody(info, tblHasStatus);
      pushBody(body);
    }
  }

  // 4. O(1) `$lookup_pc` hash function & shared cold `$cold_blr_dispatch` helper
  if (needsLookupTable && hashTableInfo) {
    const lookupBody = emitLookupPcHashBody(hashTableInfo, hashMemIdx);
    pushBody(lookupBody);
  }
  if (useColdBlrHelper) {
    // params: 0=targetPc, 1=retPc, 2..9=x0..x7, 10=sp, 11=regsPtr, 12=permBase -> returns (x0, x1)
    const cb = new ByteBuf();
    const P_TPC = 0, P_RPC = 1, P_SP = 10, P_REGS = 11, P_PERM = 12;
    for (let r = 0; r < 8; r++) {
      cb.u8(OP.local_get); cb.uleb(P_REGS);
      cb.u8(OP.local_get); cb.uleb(2 + r);
      cb.u8(OP.i64_store); emitMemArg(cb, 3, KW_REGS_X_OFF + r * 8, 0);
    }
    cb.u8(OP.local_get); cb.uleb(P_REGS);
    cb.u8(OP.local_get); cb.uleb(P_SP);
    cb.u8(OP.i64_store); emitMemArg(cb, 3, KW_REGS_SP_OFF, 0);
    // Only overwrite x30 when retPc != 0 (BLR passes retPc; tail-call BR passes 0 to preserve caller x30!)
    cb.u8(OP.local_get); cb.uleb(P_RPC);
    cb.u8(OP.i64_const); cb.sleb64(0);
    cb.u8(OP.i64_ne);
    cb.u8(OP.if_); cb.u8(VOID);
    cb.u8(OP.local_get); cb.uleb(P_REGS);
    cb.u8(OP.local_get); cb.uleb(P_RPC);
    cb.u8(OP.i64_store); emitMemArg(cb, 3, KW_REGS_X_OFF + 30 * 8, 0);
    cb.u8(OP.end);
    cb.u8(OP.local_get); cb.uleb(P_REGS);
    cb.u8(OP.local_get); cb.uleb(P_TPC);
    cb.u8(OP.i64_store); emitMemArg(cb, 3, KW_REGS_PC_OFF, 0);
    cb.u8(OP.local_get); cb.uleb(P_TPC);
    cb.u8(OP.local_get); cb.uleb(P_REGS);
    cb.u8(OP.local_get); cb.uleb(P_PERM);
    cb.u8(OP.call); cb.uleb(dispatchCallIdx);
    cb.u8(OP.drop);
    cb.u8(OP.local_get); cb.uleb(P_REGS);
    cb.u8(OP.i64_load); emitMemArg(cb, 3, KW_REGS_X_OFF, 0);
    cb.u8(OP.local_get); cb.uleb(P_REGS);
    cb.u8(OP.i64_load); emitMemArg(cb, 3, KW_REGS_X_OFF + 8, 0);
    cb.u8(OP.end);
    const coldBody = new ByteBuf();
    coldBody.uleb(0);
    coldBody.raw(cb.bytes);
    pushBody(coldBody);
  }

  // 5. Jump-table helpers
  for (const h of jtHelpers) {
    const jtBody = emitJumpTableHelperBody(h.targetBbIds, h.defaultBbId);
    pushBody(jtBody);
  }

  // 6. Wave 18 Outlined Cold/Heavy Region Helpers
  for (const reg of allOutlinedRegions) {
    const regBody = emitOutlinedRegionBody(reg, mode, calleeMap, modCtx);
    pushBody(regBody);
  }

  // Custom section `metadata.code.branch_hint` MUST appear immediately before Code section (Section 10)
  if (branchHintEntries.length > 0) {
    const bhSec = new ByteBuf();
    bhSec.str("metadata.code.branch_hint");
    bhSec.uleb(branchHintEntries.length);
    for (const entry of branchHintEntries) {
      bhSec.uleb(entry.funcIdx);
      bhSec.uleb(entry.hints.length);
      for (const h of entry.hints) {
        bhSec.uleb(h.off);
        bhSec.uleb(1); // 1-byte payload
        bhSec.u8(h.taken ? 1 : 0);
      }
    }
    mod.section(0, bhSec);
  }

  mod.section(10, codeSec);

  // ---- Data section (Section 11): active segment initializing `hashMemIdx` hash table! ----
  if (needsLookupTable && hashTableInfo) {
    const dataSec = new ByteBuf();
    dataSec.uleb(1); // 1 active data segment
    dataSec.u8(0x02); // active segment with explicit memidx
    dataSec.uleb(hashMemIdx);
    dataSec.u8(OP.i32_const); dataSec.sleb32(0); dataSec.u8(OP.end);
    dataSec.uleb(hashTableInfo.buf.length);
    dataSec.raw(hashTableInfo.buf);
    mod.section(11, dataSec);
  }

  return mod.toUint8Array();
}
