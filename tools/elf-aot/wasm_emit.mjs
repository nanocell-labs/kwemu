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

import { insnDefGprs, insnUseGprs } from "./cfg_analyze.mjs";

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
  drop: 0x1a,
  select: 0x1b,
  local_get: 0x20,
  local_set: 0x21,
  local_tee: 0x22,
  global_get: 0x23,
  global_set: 0x24,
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
  simd_prefix: 0xfd,
  // SIMD opcodes (under 0xfd)
  v128_load: 0x00,
  v128_store: 0x0b,
  v128_const: 0x0c,
  i8x16_shuffle: 0x0d,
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
  i8x16_gt_s: 0x27,
  i8x16_gt_u: 0x28,
  i8x16_ge_s: 0x2b,
  i8x16_ge_u: 0x2c,
  i16x8_eq: 0x2d,
  i16x8_gt_s: 0x31,
  i16x8_gt_u: 0x32,
  i16x8_ge_s: 0x35,
  i16x8_ge_u: 0x36,
  i32x4_eq: 0x37,
  i32x4_gt_s: 0x3b,
  i32x4_gt_u: 0x3c,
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
  i8x16_popcnt: 0x62,
  i8x16_add: 0x6e,
  i8x16_sub: 0x71,
  i8x16_min_s: 0x76,
  i8x16_min_u: 0x77,
  i8x16_max_s: 0x78,
  i8x16_max_u: 0x79,
  i16x8_add: 0x8e,
  i16x8_sub: 0x91,
  i16x8_mul: 0x95,
  i16x8_min_s: 0x96,
  i16x8_min_u: 0x97,
  i16x8_max_s: 0x98,
  i16x8_max_u: 0x99,
  i32x4_add: 0xae,
  i32x4_sub: 0xb1,
  i32x4_mul: 0xb5,
  i32x4_min_s: 0xb6,
  i32x4_min_u: 0xb7,
  i32x4_max_s: 0xb8,
  i32x4_max_u: 0xb9,
  i64x2_add: 0xce,
  i64x2_sub: 0xd1,
  i64x2_eq: 0xd6,
  f32x4_add: 0xe4,
  f32x4_sub: 0xe5,
  f32x4_mul: 0xe6,
  f32x4_div: 0xe7,
  f64x2_add: 0xf0,
  f64x2_sub: 0xf1,
  f64x2_mul: 0xf2,
  f64x2_div: 0xf3,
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

// Allocate Wasm local indices for a lifted function
function makeLocalMap(regABI, unifiedVec, usesFpRegs) {
  const map = { regABI, unifiedVec, usesFpRegs, gpr: new Array(32), d: new Array(32), v: new Array(32) };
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

  if (regABI) {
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

  // Only allocate FP / SIMD locals if the function actually touches them (shrinks frames & speeds Cranelift!)
  if (usesFpRegs) {
    if (!unifiedVec) {
      const dStart = addLocals(32, F64);
      for (let r = 0; r < 32; r++) map.d[r] = dStart + r;
    } else {
      const vStart = addLocals(32, V128);
      for (let r = 0; r < 32; r++) map.v[r] = vStart + r;
      const vtStart = addLocals(4, V128);
      map.vtmp0 = vtStart;
      map.vtmp1 = vtStart + 1;
      map.vtmp2 = vtStart + 2;
      map.vtmp3 = vtStart + 3;
    }
  }

  const i64TmpStart = addLocals(9, I64);
  map.va = i64TmpStart;
  map.tmp0 = i64TmpStart + 1;
  map.tmp1 = i64TmpStart + 2;
  map.tmp2 = i64TmpStart + 3;
  map.tmp3 = i64TmpStart + 4;
  map.tmp4 = i64TmpStart + 5;
  map.jtTable = i64TmpStart + 6;
  map.callRes = i64TmpStart + 7;
  map.bailPc = i64TmpStart + 8;

  const i32TmpStart = addLocals(13, I32);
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
  if (r === 31 && !spAllowed) {
    b.u8(OP.i64_const);
    b.sleb64(0);
  } else {
    b.u8(OP.local_get);
    b.uleb(L.gpr[r]);
  }
}

function setGpr(b, L, r, spAllowed = false) {
  if (r === 31 && !spAllowed) {
    b.u8(OP.drop);
  } else {
    b.u8(OP.local_set);
    b.uleb(L.gpr[r]);
  }
}

function getGpr32(b, L, r, spAllowed = false) {
  if (r === 31 && !spAllowed) {
    b.u8(OP.i32_const);
    b.sleb32(0);
  } else {
    b.u8(OP.local_get);
    b.uleb(L.gpr[r]);
    b.u8(OP.i32_wrap_i64);
  }
}

function setGpr32(b, L, r, spAllowed = false) {
  if (r === 31 && !spAllowed) {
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
    b.u8(OP.local_get); b.uleb(L.bailPc);
    b.u8(OP.i32_const); b.sleb32(BAILOUT_FAULT);
    b.u8(OP.ret);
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
  const gm = gprMask >>> 0;
  for (let r = 0; r < 31; r++) {
    if (gm & (1 << r)) {
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      b.u8(OP.i64_load); emitMemArg(b, 3, KW_REGS_X_OFF + r * 8, 0);
      b.u8(OP.local_set); b.uleb(L.gpr[r]);
    }
  }
  if (gm & 0x80000000) {
    b.u8(OP.local_get); b.uleb(L.regsPtr);
    b.u8(OP.i64_load); emitMemArg(b, 3, KW_REGS_SP_OFF, 0);
    b.u8(OP.local_set); b.uleb(L.gpr[31]);
  }
  const vm = vecMask >>> 0;
  if (vm !== 0 && L.usesFpRegs) {
    for (let r = 0; r < 32; r++) {
      if (vm & (1 << r)) {
        b.u8(OP.local_get); b.uleb(L.regsPtr);
        if (!L.unifiedVec) {
          b.u8(OP.f64_load); emitMemArg(b, 3, KW_REGS_V_OFF + r * 16, 0);
          b.u8(OP.local_set); b.uleb(L.d[r]);
        } else {
          emitSimd(b, OP.v128_load); emitMemArg(b, 4, KW_REGS_V_OFF + r * 16, 0);
          b.u8(OP.local_set); b.uleb(L.v[r]);
        }
      }
    }
  }
}

function emitStoreKwRegs(b, L, gprMask, vecMask = 0) {
  const gm = gprMask >>> 0;
  for (let r = 0; r < 31; r++) {
    if (gm & (1 << r)) {
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      b.u8(OP.local_get); b.uleb(L.gpr[r]);
      b.u8(OP.i64_store); emitMemArg(b, 3, KW_REGS_X_OFF + r * 8, 0);
    }
  }
  if (gm & 0x80000000) {
    b.u8(OP.local_get); b.uleb(L.regsPtr);
    b.u8(OP.local_get); b.uleb(L.gpr[31]);
    b.u8(OP.i64_store); emitMemArg(b, 3, KW_REGS_SP_OFF, 0);
  }
  const vm = vecMask >>> 0;
  if (vm !== 0 && L.usesFpRegs) {
    for (let r = 0; r < 32; r++) {
      if (vm & (1 << r)) {
        b.u8(OP.local_get); b.uleb(L.regsPtr);
        if (!L.unifiedVec) {
          b.u8(OP.local_get); b.uleb(L.d[r]);
          b.u8(OP.f64_store); emitMemArg(b, 3, KW_REGS_V_OFF + r * 16, 0);
        } else {
          b.u8(OP.local_get); b.uleb(L.v[r]);
          emitSimd(b, OP.v128_store); emitMemArg(b, 4, KW_REGS_V_OFF + r * 16, 0);
        }
      }
    }
  }
}

// Emit 64x64 -> upper 64 bits multiply (umulh / smulh) using 32-bit partial products
// Inputs in L.tmp0 (a) and L.tmp1 (b); leaves hi64 on stack.
function emitMulh64(b, L, isSigned) {
  // aLo = a & 0xffffffff, aHi = a >>> 32
  // bLo = b & 0xffffffff, bHi = b >>> 32
  // p0 = aLo * bLo
  // t = aHi * bLo + (p0 >>> 32)
  // w1 = t & 0xffffffff, w2 = t >>> 32
  // w1 += aLo * bHi
  // hi = aHi * bHi + w2 + (w1 >>> 32)
  // Using L.tmp2 = aLo, L.tmp3 = aHi, L.tmp4 = bLo (and bHi recomputed)
  b.u8(OP.local_get); b.uleb(L.tmp0);
  b.u8(OP.i64_const); b.sleb64(0xffffffffn);
  b.u8(OP.i64_and);
  b.u8(OP.local_set); b.uleb(L.tmp2); // aLo

  b.u8(OP.local_get); b.uleb(L.tmp0);
  b.u8(OP.i64_const); b.sleb64(32);
  b.u8(OP.i64_shr_u);
  b.u8(OP.local_set); b.uleb(L.tmp3); // aHi

  b.u8(OP.local_get); b.uleb(L.tmp1);
  b.u8(OP.i64_const); b.sleb64(0xffffffffn);
  b.u8(OP.i64_and);
  b.u8(OP.local_set); b.uleb(L.tmp4); // bLo

  // t = aHi * bLo + ((aLo * bLo) >>> 32)  -> store in L.va (temp)
  b.u8(OP.local_get); b.uleb(L.tmp3);
  b.u8(OP.local_get); b.uleb(L.tmp4);
  b.u8(OP.i64_mul);
  b.u8(OP.local_get); b.uleb(L.tmp2);
  b.u8(OP.local_get); b.uleb(L.tmp4);
  b.u8(OP.i64_mul);
  b.u8(OP.i64_const); b.sleb64(32);
  b.u8(OP.i64_shr_u);
  b.u8(OP.i64_add);
  b.u8(OP.local_set); b.uleb(L.va); // t

  // bHi -> store in L.tmp4 (done with bLo)
  b.u8(OP.local_get); b.uleb(L.tmp1);
  b.u8(OP.i64_const); b.sleb64(32);
  b.u8(OP.i64_shr_u);
  b.u8(OP.local_set); b.uleb(L.tmp4); // bHi

  // hi = aHi * bHi + (t >>> 32) + (((t & 0xffffffff) + aLo * bHi) >>> 32)
  b.u8(OP.local_get); b.uleb(L.tmp3);
  b.u8(OP.local_get); b.uleb(L.tmp4);
  b.u8(OP.i64_mul);
  b.u8(OP.local_get); b.uleb(L.va);
  b.u8(OP.i64_const); b.sleb64(32);
  b.u8(OP.i64_shr_u);
  b.u8(OP.i64_add);
  b.u8(OP.local_get); b.uleb(L.va);
  b.u8(OP.i64_const); b.sleb64(0xffffffffn);
  b.u8(OP.i64_and);
  b.u8(OP.local_get); b.uleb(L.tmp2);
  b.u8(OP.local_get); b.uleb(L.tmp4);
  b.u8(OP.i64_mul);
  b.u8(OP.i64_add);
  b.u8(OP.i64_const); b.sleb64(32);
  b.u8(OP.i64_shr_u);
  b.u8(OP.i64_add);

  if (isSigned) {
    // smulh(a, b) = umulh(a, b) - ((a >>s 63) & b) - ((b >>s 63) & a)
    b.u8(OP.local_get); b.uleb(L.tmp0);
    b.u8(OP.i64_const); b.sleb64(63);
    b.u8(OP.i64_shr_s);
    b.u8(OP.local_get); b.uleb(L.tmp1);
    b.u8(OP.i64_and);
    b.u8(OP.i64_sub);
    b.u8(OP.local_get); b.uleb(L.tmp1);
    b.u8(OP.i64_const); b.sleb64(63);
    b.u8(OP.i64_shr_s);
    b.u8(OP.local_get); b.uleb(L.tmp0);
    b.u8(OP.i64_and);
    b.u8(OP.i64_sub);
  }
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
// Returns normally (reloading regs) if hostHelpers succeeds, or executes `return (pc, status)`.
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
    b.u8(OP.local_get); b.uleb(L.permBase);
    b.u8(OP.call); b.uleb(helperIdx);
    b.u8(OP.local_tee); b.uleb(L.callStatus);
    b.u8(OP.if_); b.u8(VOID);
    b.u8(OP.local_get); b.uleb(L.regsPtr);
    b.u8(OP.i64_load); emitMemArg(b, 3, KW_REGS_PC_OFF, 0);
    b.u8(OP.local_get); b.uleb(L.callStatus);
    b.u8(OP.ret);
    b.u8(OP.end);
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
    b.u8(OP.local_get); b.uleb(L.bailPc);
    b.u8(OP.i32_const); b.sleb32(bailoutReason);
    b.u8(OP.ret);
  }
}

// Flush caller-state to kw_regs before an internal v2 call / call_indirect
function emitPreCallSync(b, L, ctx, insn, callee) {
  if (ctx.abiVersion < 2) return;
  const isUnknown = !callee;
  // Callee-saved regs (x19..x29): only flush those THIS caller actually modified!
  const csFlush = ctx.calleeSavedWrittenMask;
  let flushMask = 0;
  if (isUnknown) {
    flushMask = (csFlush | (ctx.touchedGprMask & (1 << 8))) >>> 0;
  } else {
    const cLive = callee.liveInGprs ?? 0x3ff80100;
    const cDirect = callee.directLiveInGprs ?? 0;
    const neededCs = callee.canBailout ? csFlush : ((csFlush & cLive) >>> 0);
    const neededX8 = ((ctx.touchedGprMask & cLive) & (1 << 8)) >>> 0;
    // Scratch x9..x18 ONLY if directly read before def by the immediate callee (0 for normal C fns!)
    const neededScratch = ((ctx.touchedGprMask & cDirect) & 0x0007fe00) >>> 0;
    flushMask = (neededCs | neededX8 | neededScratch) >>> 0;
  }
  let vecFlush = 0;
  if (L.usesFpRegs) {
    // v0..v7 (args, 0x00ff) ONLY when callee (transitively) uses FP/Vec;
    // v8..v15 (callee-saved, 0xff00) ONLY those this caller modified when callee uses FP/Vec or can bail out;
    // v16..v31 (caller-saved scratch) NEVER flushed before BL/BLR!
    if (isUnknown || callee.usesFpRegs) {
      vecFlush = ((ctx.touchedVecMask & 0x00ff) | (ctx.defVecs & 0xff00)) >>> 0;
    } else if (callee.canBailout) {
      vecFlush = (ctx.defVecs & 0xff00) >>> 0;
    }
  }
  if (flushMask !== 0 || vecFlush !== 0) {
    emitStoreKwRegs(b, L, flushMask, vecFlush);
  }
  // Store x30 = return_pc + $g_elf_base if callee reads x30 or can bail out
  if (isUnknown || callee.canBailout || ((callee.directLiveInGprs ?? 0x40000000) & (1 << 30))) {
    b.u8(OP.local_get); b.uleb(L.regsPtr);
    emitRelocConst(b, ctx, insn.pc + 4);
    b.u8(OP.i64_store); emitMemArg(b, 3, KW_REGS_X_OFF + 30 * 8, 0);
  }
}

// Reload caller post-call returns (x1..x3 if live, v0..v7 if callee transitively uses FP/Vec!)
function emitPostCallReload(b, L, ctx, insn, callee) {
  if (ctx.abiVersion < 2) return;
  const postGpr = (insn.postCallGprLive ?? 0xe) & 0xe; // x1..x3
  if (postGpr !== 0) {
    emitLoadKwRegs(b, L, postGpr, 0);
  }
  if (L.usesFpRegs && (!callee || callee.usesFpRegs)) {
    const postVec = (insn.postCallVecLive ?? 0xff) & 0xff; // v0..v7
    if (postVec !== 0) {
      emitLoadKwRegs(b, L, 0, postVec);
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
    emitHwPermCheck(b, L, true, sz);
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
    emitHwPermCheck(b, L, op === "simd_st2", Q === 1 ? 32 : 16);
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
    emitHwPermCheck(b, L, op === "simd_st4", Q === 1 ? 64 : 32);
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
    emitHwPermCheck(b, L, op === "simd_st1_multi", nregs * regBytes);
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
    emitHwPermCheck(b, L, false, eb);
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
    emitHwPermCheck(b, L, op === "simd_st1_lane", eb);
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

  // ---- Memory Loads & Stores (including LDAR/STLR/LDXR/STXR/LDXP/STXP + [sp] hoisted!) ----
  if (insn.mem) {
    const m = insn.mem;
    const isUnchecked = uncheckedMem || (ctx.spHoisted && insn.spHoisted);
    emitMemAddrPre(b, L, insn, ctx);
    const pushVa32 = () => {
      if (isUnchecked) emitUncheckedVa32(b, L);
      else emitHwPermCheck(b, L, m.isStore, m.totalSize);
    };

    if (m.isPair) {
      if (m.isLoad) {
        pushVa32();
        b.u8(OP.local_tee); b.uleb(L.va32);
        if (m.isVec && m.size === 16) {
          emitSimd(b, OP.v128_load); emitMemArg(b, 0, 0, 1);
          b.u8(OP.local_set); b.uleb(L.v[insn.rt]);
          b.u8(OP.local_get); b.uleb(L.va32);
          emitSimd(b, OP.v128_load); emitMemArg(b, 0, 16, 1);
          b.u8(OP.local_set); b.uleb(L.v[insn.rt2]);
        } else if (m.isVec && m.size === 8) {
          b.u8(OP.f64_load); emitMemArg(b, 0, 0, 1);
          setF64(b, L, insn.rt);
          b.u8(OP.local_get); b.uleb(L.va32);
          b.u8(OP.f64_load); emitMemArg(b, 0, 8, 1);
          setF64(b, L, insn.rt2);
        } else if (m.isVec && m.size === 4) {
          b.u8(OP.f32_load); emitMemArg(b, 0, 0, 1);
          setF32(b, L, insn.rt);
          b.u8(OP.local_get); b.uleb(L.va32);
          b.u8(OP.f32_load); emitMemArg(b, 0, 4, 1);
          setF32(b, L, insn.rt2);
        } else if (m.size === 8) {
          b.u8(OP.i64_load); emitMemArg(b, 0, 0, 1);
          setGpr(b, L, insn.rt);
          b.u8(OP.local_get); b.uleb(L.va32);
          b.u8(OP.i64_load); emitMemArg(b, 0, 8, 1);
          setGpr(b, L, insn.rt2);
        } else {
          b.u8(m.isSigned ? OP.i64_load32_s : OP.i64_load32_u); emitMemArg(b, 0, 0, 1);
          setGpr(b, L, insn.rt);
          b.u8(OP.local_get); b.uleb(L.va32);
          b.u8(m.isSigned ? OP.i64_load32_s : OP.i64_load32_u); emitMemArg(b, 0, 4, 1);
          setGpr(b, L, insn.rt2);
        }
      } else {
        pushVa32();
        b.u8(OP.local_tee); b.uleb(L.va32);
        if (m.isVec && m.size === 16) {
          b.u8(OP.local_get); b.uleb(L.v[insn.rt]);
          emitSimd(b, OP.v128_store); emitMemArg(b, 0, 0, 1);
          b.u8(OP.local_get); b.uleb(L.va32);
          b.u8(OP.local_get); b.uleb(L.v[insn.rt2]);
          emitSimd(b, OP.v128_store); emitMemArg(b, 0, 16, 1);
        } else if (m.isVec && m.size === 8) {
          getF64(b, L, insn.rt);
          b.u8(OP.f64_store); emitMemArg(b, 0, 0, 1);
          b.u8(OP.local_get); b.uleb(L.va32);
          getF64(b, L, insn.rt2);
          b.u8(OP.f64_store); emitMemArg(b, 0, 8, 1);
        } else if (m.isVec && m.size === 4) {
          getF32(b, L, insn.rt);
          b.u8(OP.f32_store); emitMemArg(b, 0, 0, 1);
          b.u8(OP.local_get); b.uleb(L.va32);
          getF32(b, L, insn.rt2);
          b.u8(OP.f32_store); emitMemArg(b, 0, 4, 1);
        } else if (m.size === 8) {
          getGpr(b, L, insn.rt);
          b.u8(OP.i64_store); emitMemArg(b, 0, 0, 1);
          b.u8(OP.local_get); b.uleb(L.va32);
          getGpr(b, L, insn.rt2);
          b.u8(OP.i64_store); emitMemArg(b, 0, 8, 1);
        } else {
          getGpr32(b, L, insn.rt);
          b.u8(OP.i32_store); emitMemArg(b, 0, 0, 1);
          b.u8(OP.local_get); b.uleb(L.va32);
          getGpr32(b, L, insn.rt2);
          b.u8(OP.i32_store); emitMemArg(b, 0, 4, 1);
        }
        if (op === "stxp" && insn.rm >= 0) {
          b.u8(OP.i64_const); b.sleb64(0);
          setGpr(b, L, insn.rm);
        }
      }
      emitMemAddrPost(b, L, insn);
      return;
    }

    // Single register load/store
    pushVa32();
    if (m.isLoad) {
      if (m.isVec) {
        if (m.size === 16) {
          emitSimd(b, OP.v128_load); emitMemArg(b, 0, 0, 1);
          b.u8(OP.local_set); b.uleb(L.v[insn.rt]);
        } else if (m.size === 8) {
          b.u8(OP.f64_load); emitMemArg(b, 0, 0, 1);
          setF64(b, L, insn.rt);
        } else if (m.size === 4) {
          b.u8(OP.f32_load); emitMemArg(b, 0, 0, 1);
          setF32(b, L, insn.rt);
        } else if (m.size === 2) {
          b.u8(OP.i32_load16_u); emitMemArg(b, 0, 0, 1);
          b.u8(OP.local_set); b.uleb(L.itmp0);
          emitZeroV128(b);
          b.u8(OP.local_get); b.uleb(L.itmp0);
          emitSimd(b, OP.i16x8_replace_lane); b.u8(0);
          b.u8(OP.local_set); b.uleb(L.v[insn.rt]);
        } else {
          b.u8(OP.i32_load8_u); emitMemArg(b, 0, 0, 1);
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
        emitMemArg(b, 0, 0, 1);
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
          emitSimd(b, OP.v128_store); emitMemArg(b, 0, 0, 1);
        } else if (m.size === 8) {
          getF64(b, L, insn.rt);
          b.u8(OP.f64_store); emitMemArg(b, 0, 0, 1);
        } else if (m.size === 4) {
          getF32(b, L, insn.rt);
          b.u8(OP.f32_store); emitMemArg(b, 0, 0, 1);
        } else if (m.size === 2) {
          b.u8(OP.local_get); b.uleb(L.v[insn.rt]);
          emitSimd(b, OP.v128_store16_lane); emitMemArg(b, 0, 0, 1); b.u8(0);
        } else {
          b.u8(OP.local_get); b.uleb(L.v[insn.rt]);
          emitSimd(b, OP.v128_store8_lane); emitMemArg(b, 0, 0, 1); b.u8(0);
        }
      } else {
        getGpr(b, L, insn.rt);
        if (m.size === 1) b.u8(OP.i64_store8);
        else if (m.size === 2) b.u8(OP.i64_store16);
        else if (m.size === 4) b.u8(OP.i64_store32);
        else b.u8(OP.i64_store);
        emitMemArg(b, 0, 0, 1);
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
      // If one operand is NaN, return the other!
      const isMax = op === "fmaxnm";
      const la = is64 ? L.ftmp0 : L.stmp0;
      const lb = is64 ? L.ftmp1 : L.stmp1;
      b.u8(OP.local_set); b.uleb(lb);
      b.u8(OP.local_set); b.uleb(la);
      // if (a != a) b else if (b != b) a else max/min(a, b)
      b.u8(OP.local_get); b.uleb(la); b.u8(OP.local_get); b.uleb(la); b.u8(is64 ? OP.f64_ne : OP.f32_ne);
      b.u8(OP.if_); b.u8(is64 ? F64 : F32);
      b.u8(OP.local_get); b.uleb(lb);
      b.u8(OP.else_);
      b.u8(OP.local_get); b.uleb(lb); b.u8(OP.local_get); b.uleb(lb); b.u8(is64 ? OP.f64_ne : OP.f32_ne);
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
  if (op === "simd_uzp1" || op === "simd_uzp2" || op === "simd_zip1" || op === "simd_zip2") {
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
      } else {
        srcVec = (i & 1) ? 16 : 0;
        srcLane = (lanes >> 1) + (i >> 1);
      }
      for (let k = 0; k < eb; k++) shuf[i * eb + k] = srcVec + srcLane * eb + k;
    }
    b.raw(shuf);
    maskQ0(b, Q);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (op === "simd_umaxv" && insn.vec.elemBytes === 1 && insn.vec.Q === 1) {
    if (ctx.mode !== "bb-emu" && ctx.umaxvAnyTrueSet.has(insn.idx)) {
      emitZeroV128(b);
      b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
      emitSimd(b, OP.v128_any_true);
      emitSimd(b, OP.i32x4_replace_lane); b.u8(0);
      b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    } else {
      b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
      b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
      for (const s of [8, 4, 2, 1]) {
        b.u8(OP.local_get); b.uleb(L.v[insn.rd]);
        b.u8(OP.local_get); b.uleb(L.v[insn.rd]);
        b.u8(OP.local_get); b.uleb(L.v[insn.rd]);
        emitSimd(b, OP.i8x16_shuffle);
        for (let i = 0; i < 16; i++) b.u8((i + s) & 15);
        emitSimd(b, OP.i8x16_max_u);
        b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
      }
      b.u8(OP.local_get); b.uleb(L.v[insn.rd]);
      emitSimd(b, OP.i8x16_extract_lane_u); b.u8(0);
      b.u8(OP.local_set); b.uleb(L.itmp0);
      emitZeroV128(b);
      b.u8(OP.local_get); b.uleb(L.itmp0);
      emitSimd(b, OP.i32x4_replace_lane); b.u8(0);
      b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    }
    return;
  }
  if ((op === "simd_addv" || op === "simd_uaddlv") && insn.vec.elemBytes === 1) {
    // Horizontal byte sum (used after CNT for popcount!)
    const lanes = insn.vec.Q === 1 ? 16 : 8;
    b.u8(OP.i32_const); b.sleb32(0);
    for (let i = 0; i < lanes; i++) {
      b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
      emitSimd(b, OP.i8x16_extract_lane_u); b.u8(i);
      b.u8(OP.i32_add);
    }
    if (op === "simd_addv") { b.u8(OP.i32_const); b.sleb32(0xff); b.u8(OP.i32_and); }
    b.u8(OP.local_set); b.uleb(L.itmp0);
    emitZeroV128(b);
    b.u8(OP.local_get); b.uleb(L.itmp0);
    emitSimd(b, OP.i32x4_replace_lane); b.u8(0);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }

  // ---- Direct Function Call (BL) ----
  if (op === "bl") {
    const callee = ctx.calleeMap.get(insn.target);
    if (!callee) {
      if (ctx.abiVersion >= 2) {
        // Unlifted external BL target: set x30 = pc + 4 + g_elf_base, dispatch via host or bailout!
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
          b.u8(OP.local_get); b.uleb(L.permBase);
          b.u8(OP.call); b.uleb(ctx.dispatchCallIdx);
          b.u8(OP.local_tee); b.uleb(L.callStatus);
          b.u8(OP.if_); b.u8(VOID);
          b.u8(OP.local_get); b.uleb(L.regsPtr);
          b.u8(OP.i64_load); emitMemArg(b, 3, KW_REGS_PC_OFF, 0);
          b.u8(OP.local_get); b.uleb(L.callStatus);
          b.u8(OP.ret);
          b.u8(OP.end);
          emitLoadKwRegs(b, L, 0x0007ffff, ctx.flushVecMask);
          return;
        }
        b.u8(OP.local_get); b.uleb(L.bailPc);
        b.u8(OP.i32_const); b.sleb32(BAILOUT_INDIRECT);
        b.u8(OP.ret);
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
    // Internal AOT function call!
    if (L.regABI) {
      emitPreCallSync(b, L, ctx, insn, callee);
      for (let r = 0; r < 8; r++) getGpr(b, L, r);
      getGpr(b, L, 31, true);
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      b.u8(OP.local_get); b.uleb(L.permBase);
      b.u8(OP.call); b.uleb(callee.wasmFuncIdx);
      if (ctx.abiVersion >= 2) {
        // Multi-value (val_or_pc, status)
        b.u8(OP.local_set); b.uleb(L.callStatus);
        b.u8(OP.local_set); b.uleb(L.callRes);
        b.u8(OP.local_get); b.uleb(L.callStatus);
        b.u8(OP.if_); b.u8(VOID);
        b.u8(OP.local_get); b.uleb(L.callRes);
        b.u8(OP.local_get); b.uleb(L.callStatus);
        b.u8(OP.ret);
        b.u8(OP.end);
        b.u8(OP.local_get); b.uleb(L.callRes);
        setGpr(b, L, 0);
        emitPostCallReload(b, L, ctx, insn, callee);
      } else {
        setGpr(b, L, 0);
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
        b.u8(OP.local_get); b.uleb(L.callRes);
        b.u8(OP.local_get); b.uleb(L.callStatus);
        b.u8(OP.ret);
        b.u8(OP.end);
      }
      emitLoadKwRegs(b, L, 0xffffffff, L.usesFpRegs ? 0xffffffff : 0);
    }
    return;
  }

  // ---- Indirect Call (BLR xN): In-Wasm call_indirect table + dispatch_call/bailout fallback! ----
  if (op === "blr") {
    if (ctx.abiVersion >= 2) {
      getGpr(b, L, insn.rn);
      b.u8(OP.local_set); b.uleb(L.bailPc);
      // Look up (target - $g_elf_base) in internal funcref table!
      if (ctx.lookupPcFuncIdx >= 0) {
        b.u8(OP.local_get); b.uleb(L.bailPc);
        if (ctx.elfBaseGlobalIdx >= 0) {
          b.u8(OP.global_get); b.uleb(ctx.elfBaseGlobalIdx);
          b.u8(OP.i64_sub);
        }
        b.u8(OP.call); b.uleb(ctx.lookupPcFuncIdx);
        b.u8(OP.local_tee); b.uleb(L.itmp0);
        b.u8(OP.i32_const); b.sleb32(0);
        b.u8(OP.i32_ge_s);
        b.u8(OP.if_); b.u8(VOID);
        // HIT: direct in-Wasm call_indirect!
        if (L.regABI) {
          emitPreCallSync(b, L, ctx, insn, null);
          for (let r = 0; r < 8; r++) getGpr(b, L, r);
          getGpr(b, L, 31, true);
          b.u8(OP.local_get); b.uleb(L.regsPtr);
          b.u8(OP.local_get); b.uleb(L.permBase);
          b.u8(OP.local_get); b.uleb(L.itmp0);
          b.u8(OP.call_indirect); b.uleb(0); b.uleb(0); // type 0, table 0
          b.u8(OP.local_set); b.uleb(L.callStatus);
          b.u8(OP.local_set); b.uleb(L.callRes);
          b.u8(OP.local_get); b.uleb(L.callStatus);
          b.u8(OP.if_); b.u8(VOID);
          b.u8(OP.local_get); b.uleb(L.callRes);
          b.u8(OP.local_get); b.uleb(L.callStatus);
          b.u8(OP.ret);
          b.u8(OP.end);
          b.u8(OP.local_get); b.uleb(L.callRes);
          setGpr(b, L, 0);
          emitPostCallReload(b, L, ctx, insn, null);
        } else {
          emitStoreKwRegs(b, L, 0xffffffff, L.usesFpRegs ? 0xffffffff : 0);
          b.u8(OP.local_get); b.uleb(L.regsPtr);
          b.u8(OP.local_get); b.uleb(L.permBase);
          b.u8(OP.local_get); b.uleb(L.itmp0);
          b.u8(OP.call_indirect); b.uleb(0); b.uleb(0);
          b.u8(OP.local_set); b.uleb(L.callStatus);
          b.u8(OP.local_set); b.uleb(L.callRes);
          b.u8(OP.local_get); b.uleb(L.callStatus);
          b.u8(OP.if_); b.u8(VOID);
          b.u8(OP.local_get); b.uleb(L.callRes);
          b.u8(OP.local_get); b.uleb(L.callStatus);
          b.u8(OP.ret);
          b.u8(OP.end);
          emitLoadKwRegs(b, L, 0xffffffff, L.usesFpRegs ? 0xffffffff : 0);
        }
        b.u8(OP.else_);
      }
      // MISS (or no lookup table): dispatch_call host helper or structured bailout!
      ctx.bailoutSites++;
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
        b.u8(OP.local_get); b.uleb(L.permBase);
        b.u8(OP.call); b.uleb(ctx.dispatchCallIdx);
        b.u8(OP.local_tee); b.uleb(L.callStatus);
        b.u8(OP.if_); b.u8(VOID);
        b.u8(OP.local_get); b.uleb(L.regsPtr);
        b.u8(OP.i64_load); emitMemArg(b, 3, KW_REGS_PC_OFF, 0);
        b.u8(OP.local_get); b.uleb(L.callStatus);
        b.u8(OP.ret);
        b.u8(OP.end);
        emitLoadKwRegs(b, L, 0x0007ffff, ctx.flushVecMask);
      } else {
        b.u8(OP.local_get); b.uleb(L.bailPc);
        b.u8(OP.i32_const); b.sleb32(BAILOUT_INDIRECT);
        b.u8(OP.ret);
      }
      if (ctx.lookupPcFuncIdx >= 0) {
        b.u8(OP.end);
      }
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

// Emit balanced binary-search Wasm function `$lookup_pc(pc_rel: i64) -> i32`
// Maps sorted `addrs[0..N-1]` to table indices `0..N-1` (or `-1` if not found).
// Nesting depth is only `ceil(log2(N))` (~11 for 1584 functions)!
function emitLookupPcBody(sortedAddrs) {
  const b = new ByteBuf();
  if (sortedAddrs.length === 0) {
    b.u8(OP.i32_const); b.sleb32(-1);
    b.u8(OP.end);
    const body = new ByteBuf();
    body.uleb(0);
    body.raw(b.bytes);
    return body;
  }

  const emitNode = (lo, hi) => {
    if (lo === hi) {
      b.u8(OP.local_get); b.uleb(0);
      b.u8(OP.i64_const); b.sleb64(sortedAddrs[lo]);
      b.u8(OP.i64_eq);
      b.u8(OP.if_); b.u8(I32);
      b.u8(OP.i32_const); b.sleb32(lo);
      b.u8(OP.else_);
      b.u8(OP.i32_const); b.sleb32(-1);
      b.u8(OP.end);
      return;
    }
    const mid = (lo + hi) >>> 1;
    b.u8(OP.local_get); b.uleb(0);
    b.u8(OP.i64_const); b.sleb64(sortedAddrs[mid]);
    b.u8(OP.i64_le_u);
    b.u8(OP.if_); b.u8(I32);
    emitNode(lo, mid);
    b.u8(OP.else_);
    emitNode(mid + 1, hi);
    b.u8(OP.end);
  };

  emitNode(0, sortedAddrs.length - 1);
  b.u8(OP.end);

  const body = new ByteBuf();
  body.uleb(0);
  body.raw(b.bytes);
  return body;
}

// Emit a complete Wasm function body for an analyzed AArch64 function
function emitFunctionBody(analysis, mode, calleeMap, modCtx) {
  const abiVersion = modCtx.abiVersion;
  const regABI = mode === "whole-fn-abi" || mode === "whole-fn-hoist";
  const enableHoist = mode === "whole-fn-hoist";
  const useStructuredLoops = mode !== "bb-emu";
  const unifiedVec = Boolean(analysis.abi.unifiedVec);
  const usesFpRegs = Boolean(analysis.abi.usesFpRegs);
  const L = makeLocalMap(regABI, unifiedVec, usesFpRegs);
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
  const entryLoadGprMask = regABI ? ((lv.liveInGprs & 0x7fffff00) >>> 0) : 0xffffffff;
  const entryLoadVecMask = usesFpRegs ? (regABI ? lv.liveInVecs : 0xffffffff) : 0;
  // Touched regs (loaded on entry OR defined in fn OR params x0..x7, sp)
  const touchedGprMask = (entryLoadGprMask | lv.defGprs | 0x800000ff) >>> 0;
  const touchedVecMask = usesFpRegs ? ((entryLoadVecMask | lv.defVecs) >>> 0) : 0;
  const calleeSavedWrittenMask = (lv.defGprs & 0x3ff80000) >>> 0; // x19..x29
  const hasCalls = analysis.stats.directCalls > 0 || analysis.stats.indirectCalls > 0;
  const retRestoreCalleeMask = hasCalls ? ((calleeSavedWrittenMask | (entryLoadGprMask & 0x40000000)) >>> 0) : 0;
  const spHoisted = enableHoist && Boolean(analysis.spFrame?.hoistable && analysis.spFrame.hoistedOps > 0);

  const ctx = {
    mode,
    abiVersion,
    hostHelpers: modCtx.hostHelpers,
    segValidGlobalIdx: modCtx.segValidGlobalIdx,
    elfBaseGlobalIdx: modCtx.elfBaseGlobalIdx,
    lookupPcFuncIdx: modCtx.lookupPcFuncIdx,
    dispatchCallIdx: modCtx.dispatchCallIdx,
    handleSvcIdx: modCtx.handleSvcIdx,
    stepFallbackIdx: modCtx.stepFallbackIdx,
    jtHelperByKey: modCtx.jtHelperByKey,
    insnByIdx,
    calleeMap,
    umaxvAnyTrueSet,
    flushGprMask: touchedGprMask,
    flushVecMask: touchedVecMask,
    touchedGprMask,
    touchedVecMask,
    defVecs: usesFpRegs ? (lv.defVecs >>> 0) : 0,
    calleeSavedWrittenMask,
    spHoisted,
    bailoutSites: 0,
  };

  // ---- v2 SMC witness check ($g_seg_valid) at function entry ----
  if (abiVersion >= 2 && modCtx.segValidGlobalIdx >= 0) {
    b.u8(OP.global_get); b.uleb(modCtx.segValidGlobalIdx);
    b.u8(OP.i32_eqz);
    b.u8(OP.if_); b.u8(VOID);
    if (regABI) {
      // Flush entry params (x0..x7, sp) to kw_regs so host has exact entry state
      emitStoreKwRegs(b, L, 0x800000ff, 0);
    }
    b.u8(OP.local_get); b.uleb(L.regsPtr);
    emitRelocConst(b, ctx, analysis.fn.addr);
    b.u8(OP.local_tee); b.uleb(L.bailPc);
    b.u8(OP.i64_store); emitMemArg(b, 3, KW_REGS_PC_OFF, 0);
    b.u8(OP.local_get); b.uleb(L.bailPc);
    b.u8(OP.i32_const); b.sleb32(BAILOUT_SMC);
    b.u8(OP.ret);
    b.u8(OP.end);
  }

  // ---- Prologue: Load live-in non-param registers from kw_regs ----
  if (!regABI) {
    emitLoadKwRegs(b, L, 0xffffffff, usesFpRegs ? 0xffffffff : 0);
  } else if (abiVersion >= 2) {
    if (entryLoadGprMask !== 0 || entryLoadVecMask !== 0) {
      emitLoadKwRegs(b, L, entryLoadGprMask, entryLoadVecMask);
    }
  }

  // ---- [sp] Stack-Frame Entry hw_perm[] Hoisting Check (1 check for entire function!) ----
  if (spHoisted) {
    emitSpFrameEntryCheck(b, L, analysis.spFrame, ctx, analysis.fn.addr);
  }

  const blocks = analysis.blocks;
  const n = blocks.length;

  // Build map of single-block self-loops & tight 2-block loops for native Wasm loop lowering
  const selfLoopByHeader = new Map();
  const twoBlockLoopByHeader = new Map();
  const mergedLatchSet = new Set();

  if (useStructuredLoops) {
    const isCondBranch = (ins) => ins && (ins.flow === "bcond" || ins.flow === "cbz" || ins.flow === "tbz");
    const isAnyBranch = (ins) => ins && (ins.flow === "b" || ins.flow === "bcond" || ins.flow === "cbz" || ins.flow === "tbz");
    for (const loop of analysis.loops) {
      if (loop.body.length === 1) {
        const hBb = blocks[loop.header];
        const last = hBb.insns[hBb.insns.length - 1];
        if (isAnyBranch(last)) {
          selfLoopByHeader.set(loop.header, loop);
        }
      } else if (loop.body.length === 2 && loop.latches.length === 1) {
        const h = loop.header;
        const l = loop.latches[0];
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
          isCondBranch(hLast) && isCondBranch(lLast)
        ) {
          twoBlockLoopByHeader.set(h, { loop, latch: l, hExit, lExit });
          mergedLatchSet.add(l);
        }
      }
    }
    for (const loop of analysis.loops) {
      if (selfLoopByHeader.has(loop.header) || twoBlockLoopByHeader.has(loop.header)) continue;
      const h = loop.header;
      const hBb = blocks[h];
      if (hBb.succs.length !== 2) continue;
      const hLast = hBb.insns[hBb.insns.length - 1];
      if (!isCondBranch(hLast)) continue;
      for (const candL of hBb.succs) {
        if (candL === h) continue;
        const lBb = blocks[candL];
        const lLast = lBb.insns[lBb.insns.length - 1];
        if (!isCondBranch(lLast) || lBb.succs.length !== 2) continue;
        if (lBb.succs.includes(h)) {
          const hExit = hBb.succs.find((s) => s !== candL);
          const lExit = lBb.succs.find((s) => s !== h);
          twoBlockLoopByHeader.set(h, { loop, latch: candL, hExit, lExit });
          if (lBb.preds.length === 1 && lBb.preds[0] === h) {
            mergedLatchSet.add(candL);
          }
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

  const emitRet = () => {
    if (regABI) {
      if (abiVersion >= 2) {
        // Restore any callee-saved regs this fn wrote to kw_regs + sync multi-reg returns (x1 always for 16B structs like JSValue, x2..x3 if defined) & FP returns (v0..v3)
        let storeGpr = retRestoreCalleeMask;
        storeGpr = (storeGpr | 0x2 | (lv.defGprs & 0xc)) >>> 0;
        const storeVec = usesFpRegs ? ((lv.defVecs & 0x0f) | (hasCalls ? (lv.defVecs & 0xff00) : 0)) >>> 0 : 0;
        if (storeGpr !== 0 || storeVec !== 0) {
          emitStoreKwRegs(b, L, storeGpr, storeVec);
        }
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

  // Emit external tail-call `B target` -> native Wasm `return_call` (or v2 dispatch_call/bailout!)
  const emitTailCallTarget = (targetAddr, insnPc) => {
    const callee = calleeMap.get(targetAddr);
    if (callee && callee.kind === "aot_fn") {
      if (regABI) {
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
        b.u8(OP.local_get); b.uleb(L.permBase);
        b.u8(OP.call); b.uleb(ctx.dispatchCallIdx);
        b.u8(OP.local_tee); b.uleb(L.callStatus);
        b.u8(OP.if_); b.u8(VOID);
        b.u8(OP.local_get); b.uleb(L.regsPtr);
        b.u8(OP.i64_load); emitMemArg(b, 3, KW_REGS_PC_OFF, 0);
        b.u8(OP.local_get); b.uleb(L.callStatus);
        b.u8(OP.ret);
        b.u8(OP.end);
        b.u8(OP.local_get); b.uleb(L.regsPtr);
        b.u8(OP.i64_load); emitMemArg(b, 3, KW_REGS_X_OFF, 0);
        b.u8(OP.i32_const); b.sleb32(BAILOUT_OK);
        b.u8(OP.ret);
      } else {
        b.u8(OP.local_get); b.uleb(L.bailPc);
        b.u8(OP.i32_const); b.sleb32(BAILOUT_INDIRECT);
        b.u8(OP.ret);
      }
      return;
    }
    b.u8(OP.unreachable);
  };

  // Emit indirect tail-call `BR xN` (not a recovered jump table) -> in-Wasm return_call_indirect or dispatch_call/bailout!
  const emitIndirectBrTailCall = (targetInLocal) => {
    if (abiVersion < 2) {
      throw new Error(`Unsupported AArch64 op 'br' in v1 mode`);
    }
    if (ctx.lookupPcFuncIdx >= 0) {
      b.u8(OP.local_get); b.uleb(targetInLocal);
      if (ctx.elfBaseGlobalIdx >= 0) {
        b.u8(OP.global_get); b.uleb(ctx.elfBaseGlobalIdx);
        b.u8(OP.i64_sub);
      }
      b.u8(OP.call); b.uleb(ctx.lookupPcFuncIdx);
      b.u8(OP.local_tee); b.uleb(L.itmp0);
      b.u8(OP.i32_const); b.sleb32(0);
      b.u8(OP.i32_ge_s);
      b.u8(OP.if_); b.u8(VOID);
      if (regABI) {
        const storeGpr = (retRestoreCalleeMask | (touchedGprMask & (1 << 8))) >>> 0;
        const storeVec = usesFpRegs ? touchedVecMask : 0;
        if (storeGpr !== 0 || storeVec !== 0) emitStoreKwRegs(b, L, storeGpr, storeVec);
        for (let r = 0; r < 8; r++) getGpr(b, L, r);
        getGpr(b, L, 31, true);
        b.u8(OP.local_get); b.uleb(L.regsPtr);
        b.u8(OP.local_get); b.uleb(L.permBase);
        b.u8(OP.local_get); b.uleb(L.itmp0);
        b.u8(OP.return_call_indirect); b.uleb(0); b.uleb(0);
      } else {
        emitStoreKwRegs(b, L, 0xffffffff, usesFpRegs ? 0xffffffff : 0);
        b.u8(OP.local_get); b.uleb(L.regsPtr);
        b.u8(OP.local_get); b.uleb(L.permBase);
        b.u8(OP.local_get); b.uleb(L.itmp0);
        b.u8(OP.return_call_indirect); b.uleb(0); b.uleb(0);
      }
      b.u8(OP.end);
    }
    // MISS: host dispatch_call or bailout
    ctx.bailoutSites++;
    emitStoreKwRegs(b, L, ctx.flushGprMask, ctx.flushVecMask);
    b.u8(OP.local_get); b.uleb(L.regsPtr);
    b.u8(OP.local_get); b.uleb(targetInLocal);
    b.u8(OP.i64_store); emitMemArg(b, 3, KW_REGS_PC_OFF, 0);
    if (ctx.hostHelpers && ctx.dispatchCallIdx >= 0) {
      b.u8(OP.local_get); b.uleb(targetInLocal);
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      b.u8(OP.local_get); b.uleb(L.permBase);
      b.u8(OP.call); b.uleb(ctx.dispatchCallIdx);
      b.u8(OP.local_tee); b.uleb(L.callStatus);
      b.u8(OP.if_); b.u8(VOID);
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      b.u8(OP.i64_load); emitMemArg(b, 3, KW_REGS_PC_OFF, 0);
      b.u8(OP.local_get); b.uleb(L.callStatus);
      b.u8(OP.ret);
      b.u8(OP.end);
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      b.u8(OP.i64_load); emitMemArg(b, 3, KW_REGS_X_OFF, 0);
      b.u8(OP.i32_const); b.sleb32(BAILOUT_OK);
      b.u8(OP.ret);
    } else {
      b.u8(OP.local_get); b.uleb(targetInLocal);
      b.u8(OP.i32_const); b.sleb32(BAILOUT_INDIRECT);
      b.u8(OP.ret);
    }
  };

  // Emit recovered jump-table `BR` -> native Wasm `br_table`!
  const emitJumpTableDispatch = (bb, jt, bbIdx, dispDepth, isFlatDispatcher) => {
    const helperKey = `${analysis.fn.addr}_${jt.tableAddr}_${jt.basePc}_${jt.numEntries}`;
    const helperFuncIdx = ctx.jtHelperByKey.get(helperKey);

    const emitFastBrTable = () => {
      // Fast-path A: single-level flat dispatcher AND all targets are strictly forward (> bbIdx)!
      // Emits ONE SINGLE native Wasm `br_table` jumping straight to the target BB block!
      if (isFlatDispatcher && helperFuncIdx === undefined) {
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
      // Fast-path B: shared helper function `$jt_map(idx) -> targetBbId` (containing native `br_table`)
      if (helperFuncIdx !== undefined) {
        b.u8(OP.local_get); b.uleb(L.jtIdx);
        b.u8(OP.call); b.uleb(helperFuncIdx);
        b.u8(OP.local_set); b.uleb(L.bb);
        b.u8(OP.br); b.uleb(dispDepth);
        return;
      }
      // Fast-path C: inline `br_table` over unique targets setting `L.bb` & jumping to `$disp`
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
        b.u8(OP.i32_const); b.sleb32(uniqueBbs[u]);
        b.u8(OP.local_set); b.uleb(L.bb);
        b.u8(OP.br); b.uleb(dispDepth + (m - u));
      }
      b.u8(OP.end);
      b.u8(OP.i32_const); b.sleb32(defBb);
      b.u8(OP.local_set); b.uleb(L.bb);
      b.u8(OP.br); b.uleb(dispDepth);
    };

    const needsSlowFallback = jt.needsTableGuard || jt.kind === "ptr_table";
    if (!needsSlowFallback) {
      // Bounds guard (safe default if OOB)
      if (jt.defaultBbId >= 0) {
        b.u8(OP.local_get); b.uleb(L.jtIdx);
        b.u8(OP.i32_const); b.sleb32(jt.numEntries);
        b.u8(OP.i32_ge_u);
        b.u8(OP.if_); b.u8(VOID);
        b.u8(OP.i32_const); b.sleb32(jt.defaultBbId);
        b.u8(OP.local_set); b.uleb(L.bb);
        b.u8(OP.br); b.uleb(dispDepth + 1);
        b.u8(OP.end);
      }
      emitFastBrTable();
      return;
    }

    // Dynamic soundness guard: verify tableReg == (tableAddr + $g_elf_base) && idx < numEntries!
    b.u8(OP.local_get); b.uleb(L.jtIdx);
    b.u8(OP.i32_const); b.sleb32(jt.numEntries);
    b.u8(OP.i32_lt_u);
    if (jt.needsTableGuard) {
      b.u8(OP.local_get); b.uleb(L.jtTable);
      emitRelocConst(b, ctx, jt.tableAddr);
      b.u8(OP.i64_eq);
      b.u8(OP.i32_and);
    }
    b.u8(OP.if_); b.u8(VOID);
    // Notice inside `if_`, branch depth is +1!
    if (helperFuncIdx !== undefined) {
      b.u8(OP.local_get); b.uleb(L.jtIdx);
      b.u8(OP.call); b.uleb(helperFuncIdx);
      b.u8(OP.local_set); b.uleb(L.bb);
      b.u8(OP.br); b.uleb(dispDepth + 1);
    } else {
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
        b.u8(OP.i32_const); b.sleb32(uniqueBbs[u]);
        b.u8(OP.local_set); b.uleb(L.bb);
        b.u8(OP.br); b.uleb(dispDepth + 1 + (m - u));
      }
      b.u8(OP.end);
      b.u8(OP.i32_const); b.sleb32(defBb);
      b.u8(OP.local_set); b.uleb(L.bb);
      b.u8(OP.br); b.uleb(dispDepth + 1);
    }
    b.u8(OP.else_);
    // Slow fallback: compute exact dynamic BR target and dispatch/bailout!
    if (jt.kind === "ptr_table") {
      b.u8(OP.local_get); b.uleb(L.jtTable);
      b.u8(OP.local_get); b.uleb(L.jtIdx);
      b.u8(OP.i64_extend_i32_u);
      b.u8(OP.i64_const); b.sleb64(3);
      b.u8(OP.i64_shl);
      b.u8(OP.i64_add);
      b.u8(OP.local_set); b.uleb(L.va);
      emitHwPermCheck(b, L, false, 8);
      b.u8(OP.i64_load); emitMemArg(b, 0, 0, 1);
      b.u8(OP.local_set); b.uleb(L.bailPc);
    } else {
      getGpr(b, L, jt.dstReg);
      b.u8(OP.local_set); b.uleb(L.bailPc);
    }
    if (abiVersion >= 2) {
      emitIndirectBrTailCall(L.bailPc);
    } else {
      b.u8(OP.unreachable);
    }
    b.u8(OP.end);
  };

  // Helper to emit one general basic block (shared by 1-level & 2-level dispatchers!)
  const emitGeneralBb = (i, dispDepth, isFlatDispatcher) => {
    const bb = blocks[i];

    if (mergedLatchSet.has(i)) {
      b.u8(OP.unreachable);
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
        emitInnerLoopBody(false);
      }

      if (exitId >= 0) {
        b.u8(OP.i32_const); b.sleb32(exitId);
        b.u8(OP.local_set); b.uleb(L.bb);
        b.u8(OP.br); b.uleb(dispDepth);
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
          b.u8(OP.i32_const); b.sleb32(info.hExit);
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
          b.u8(OP.i32_const); b.sleb32(info.lExit);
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
        emitTwoBlockLoop(false);
      }

      b.u8(OP.br); b.uleb(dispDepth);
      return;
    }

    // ---- General Basic Block ----
    if (mode === "bb-emu") {
      emitLoadKwRegs(b, L, bbUsedMask[i], 0);
    }

    const last = bb.insns[bb.insns.length - 1];
    const hasTerminator =
      last && (last.flow === "b" || last.flow === "bcond" || last.flow === "cbz" || last.flow === "tbz" || last.flow === "ret" || last.flow === "br");
    const bodyEnd = hasTerminator ? bb.insns.length - 1 : bb.insns.length;

    for (let k = 0; k < bodyEnd; k++) {
      emitInsn(b, L, bb.insns[k], ctx, false);
    }

    if (mode === "bb-emu") {
      emitStoreKwRegs(b, L, bbDefMask[i], 0);
    }

    const fallthroughId = i + 1 < n ? i + 1 : -1;
    if (!hasTerminator) {
      if (fallthroughId >= 0) {
        b.u8(OP.i32_const); b.sleb32(fallthroughId);
        b.u8(OP.local_set); b.uleb(L.bb);
        b.u8(OP.br); b.uleb(dispDepth);
      } else {
        emitRet();
      }
    } else if (last.flow === "ret") {
      emitRet();
    } else if (last.flow === "br") {
      if (bb.jumpTable) {
        emitJumpTableDispatch(bb, bb.jumpTable, i, dispDepth, isFlatDispatcher);
      } else {
        getGpr(b, L, last.rn);
        b.u8(OP.local_set); b.uleb(L.bailPc);
        emitIndirectBrTailCall(L.bailPc);
      }
    } else if (last.flow === "b") {
      const tBb = analysis.bbByPc.get(last.target);
      if (tBb) {
        b.u8(OP.i32_const); b.sleb32(tBb.id);
        b.u8(OP.local_set); b.uleb(L.bb);
        b.u8(OP.br); b.uleb(dispDepth);
      } else {
        emitTailCallTarget(last.target, last.pc);
      }
    } else {
      const tBb = analysis.bbByPc.get(last.target);
      emitBranchCond(b, L, last, ctx);
      b.u8(OP.if_); b.u8(VOID);
      if (tBb) {
        b.u8(OP.i32_const); b.sleb32(tBb.id);
        b.u8(OP.local_set); b.uleb(L.bb);
      } else {
        emitTailCallTarget(last.target, last.pc);
      }
      b.u8(OP.else_);
      if (fallthroughId >= 0) {
        b.u8(OP.i32_const); b.sleb32(fallthroughId);
        b.u8(OP.local_set); b.uleb(L.bb);
      } else {
        emitRet();
      }
      b.u8(OP.end);
      b.u8(OP.br); b.uleb(dispDepth);
    }
  };

  // ---- Fast-Path: Acyclic DAG Topological Sort (0 loops, 0 jump tables, N <= 200) ----
  let topoOrder = null;
  if (useStructuredLoops && n > 1 && n <= 200 && analysis.loops.length === 0 && analysis.jumpTables.length === 0) {
    const reach = new Uint8Array(n);
    const stk = [0];
    reach[0] = 1;
    while (stk.length > 0) {
      const u = stk.pop();
      for (const s of blocks[u].succs) {
        if (!reach[s]) { reach[s] = 1; stk.push(s); }
      }
    }
    const indeg = new Int32Array(n);
    let reachCount = 0;
    for (let u = 0; u < n; u++) {
      if (!reach[u]) continue;
      reachCount++;
      for (const s of blocks[u].succs) indeg[s]++;
    }
    const q = [];
    if (indeg[0] === 0) q.push(0);
    const order = [];
    while (q.length > 0) {
      const u = q.shift();
      order.push(u);
      for (const s of blocks[u].succs) {
        indeg[s]--;
        if (indeg[s] === 0) q.push(s);
      }
    }
    if (order.length === reachCount) topoOrder = order;
  }

  if (topoOrder) {
    const m = topoOrder.length;
    const topoPos = new Map();
    for (let p = 0; p < m; p++) topoPos.set(topoOrder[p], p);
    for (let p = 1; p < m; p++) { b.u8(OP.block); b.u8(VOID); }
    for (let p = 0; p < m; p++) {
      if (p > 0) b.u8(OP.end);
      const origId = topoOrder[p];
      const bb = blocks[origId];
      const fallOrigId = origId + 1 < n ? origId + 1 : -1;
      const last = bb.insns[bb.insns.length - 1];
      const hasTerminator =
        last && (last.flow === "b" || last.flow === "bcond" || last.flow === "cbz" || last.flow === "tbz" || last.flow === "ret" || last.flow === "br");
      const bodyEnd = hasTerminator ? bb.insns.length - 1 : bb.insns.length;
      for (let k = 0; k < bodyEnd; k++) {
        emitInsn(b, L, bb.insns[k], ctx, false);
      }
      const emitJumpToOrig = (targetOrigId, extraDepth = 0) => {
        if (targetOrigId < 0 || !topoPos.has(targetOrigId)) {
          emitRet();
          return;
        }
        const q = topoPos.get(targetOrigId);
        if (q > p + 1) { b.u8(OP.br); b.uleb(q - p - 1 + extraDepth); }
      };
      if (!hasTerminator) {
        emitJumpToOrig(fallOrigId);
      } else if (last.flow === "ret") {
        emitRet();
      } else if (last.flow === "br") {
        getGpr(b, L, last.rn);
        b.u8(OP.local_set); b.uleb(L.bailPc);
        emitIndirectBrTailCall(L.bailPc);
      } else if (last.flow === "b") {
        const tBb = analysis.bbByPc.get(last.target);
        if (tBb) emitJumpToOrig(tBb.id);
        else emitTailCallTarget(last.target, last.pc);
      } else {
        const tBb = analysis.bbByPc.get(last.target);
        const tPos = tBb && topoPos.has(tBb.id) ? topoPos.get(tBb.id) : -1;
        const fPos = fallOrigId >= 0 && topoPos.has(fallOrigId) ? topoPos.get(fallOrigId) : -1;
        emitBranchCond(b, L, last, ctx);
        if (tPos > p + 1 && fPos === p + 1) {
          b.u8(OP.br_if); b.uleb(tPos - p - 1);
        } else if (fPos > p + 1 && tPos === p + 1) {
          b.u8(OP.i32_eqz);
          b.u8(OP.br_if); b.uleb(fPos - p - 1);
        } else {
          b.u8(OP.if_); b.u8(VOID);
          if (tBb) emitJumpToOrig(tBb.id, 1);
          else emitTailCallTarget(last.target, last.pc);
          b.u8(OP.else_);
          emitJumpToOrig(fallOrigId, 1);
          b.u8(OP.end);
        }
      }
    }
    if (abiVersion >= 2) {
      b.u8(OP.i64_const); b.sleb64(0);
      b.u8(OP.i32_const); b.sleb32(BAILOUT_OK);
    } else if (regABI) {
      b.u8(OP.i64_const); b.sleb64(0);
    }
    b.u8(OP.end);

    analysis.stats.bailoutSites = ctx.bailoutSites;
    const body = new ByteBuf();
    body.uleb(L.localDecls.length);
    for (const [cnt, ty] of L.localDecls) { body.uleb(cnt); body.u8(ty); }
    body.raw(b.bytes);
    return body;
  }

  // ---- CFG Dispatcher: 1-Level Flat (n <= 256) OR 2-Level Hierarchical (n > 256, max depth <= 128!) ----
  b.u8(OP.i32_const); b.sleb32(0);
  b.u8(OP.local_set); b.uleb(L.bb);

  if (n <= 256) {
    // 1-level flat dispatcher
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
    b.u8(OP.end); // end loop
  } else {
    // 2-level hierarchical dispatcher (guarantees nesting depth << 1000 even for 2364-BB JS_CallInternal / sqlite3VdbeExec!)
    // Choose power-of-2 chunk size >= sqrt(n)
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
      b.u8(OP.end); // closes group block $g; outer depth to loop is (numGroups - 1 - g)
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
        b.u8(OP.end); // closes inner block $j; remaining inner blocks = count - 1 - j
        const dispDepth = outerDepth + (count - 1 - j);
        emitGeneralBb(startBb + j, dispDepth, false);
      }
    }
    b.u8(OP.end); // end loop
  }

  if (abiVersion >= 2) {
    b.u8(OP.i64_const); b.sleb64(0);
    b.u8(OP.i32_const); b.sleb32(BAILOUT_OK);
  } else if (regABI) {
    b.u8(OP.i64_const); b.sleb64(0);
  }
  b.u8(OP.end); // end function

  analysis.stats.bailoutSites = ctx.bailoutSites;
  const body = new ByteBuf();
  body.uleb(L.localDecls.length);
  for (const [cnt, ty] of L.localDecls) {
    body.uleb(cnt);
    body.u8(ty);
  }
  body.raw(b.bytes);
  return body;
}

/**
 * Compile one or more analyzed AArch64 functions into a single valid Wasm 3.0 module!
 *
 * @param {object} opts
 * @param {Array<object>} opts.analyses - Array of `analyzeFunction()` outputs to lift
 * @param {string} opts.mode - "bb-emu" | "whole-fn" | "whole-fn-abi" | "whole-fn-hoist"
 * @param {Array<{name:string, addr:number}>} [opts.mathImports] - External f64->f64 imports (e.g. cos, sin)
 * @param {Array<{name:string, addr:number}>} [opts.stubImports] - External cold stub functions
 * @param {number} [opts.abiVersion=1] - 1 (backward-compatible) | 2 (Multi-Value bailout, PIE $g_elf_base, $g_seg_valid, BLR table)
 * @param {boolean} [opts.hostHelpers] - In v2, import env.{dispatch_call, handle_svc, step_fallback} for in-place re-entry (default true in v2)
 * @param {number} [opts.loadVaddr=0] - Base vaddr subtracted in $lookup_pc if PIE offset-indexed (default 0: uses raw ELF VAs + $g_elf_base bias)
 */
export function emitWasmModule({
  analyses,
  mode,
  mathImports = [],
  stubImports = [],
  abiVersion = 1,
  hostHelpers = undefined,
  loadVaddr = 0,
}) {
  const isV2 = abiVersion >= 2;
  const useHostHelpers = isV2 ? (hostHelpers !== false) : false;
  const regABI = mode === "whole-fn-abi" || mode === "whole-fn-hoist";
  const mod = new ByteBuf();

  // Magic + version
  mod.raw([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);

  // Discover jump-table helpers needed (shared tables OR tables inside huge >256-BB functions!)
  const jtHelpers = []; // { key, targetBbIds, defaultBbId }
  const jtHelperByKey = new Map();
  for (const a of analyses) {
    if (!a.jumpTables || a.jumpTables.length === 0) continue;
    const keyUseCount = new Map();
    for (const jt of a.jumpTables) {
      const k = `${a.fn.addr}_${jt.tableAddr}_${jt.basePc}_${jt.numEntries}`;
      keyUseCount.set(k, (keyUseCount.get(k) || 0) + 1);
    }
    for (const jt of a.jumpTables) {
      const k = `${a.fn.addr}_${jt.tableAddr}_${jt.basePc}_${jt.numEntries}`;
      if (!jtHelperByKey.has(k) && (keyUseCount.get(k) > 1 || a.blocks.length > 256 || jt.targetBbIds.length > 64)) {
        jtHelperByKey.set(k, -1); // placeholder; real funcIdx assigned below
        jtHelpers.push({ key: k, targetBbIds: jt.targetBbIds, defaultBbId: jt.defaultBbId });
      }
    }
  }

  // Does any v2 function use BLR or unresolved BR? (Emit $lookup_pc + funcref table)
  const needsLookupTable = isV2 && analyses.length > 0 && analyses.some(
    (a) => (a.stats.indirectCalls > 0 || a.stats.unresolvedIndirectBranches > 0 || a.jumpTables?.some((j) => j.kind === "ptr_table"))
  );

  // ---- Type section (Section 1) ----
  // Assign type indices dynamically:
  //   type 0: lifted fn type
  //     v1 regABI: (param i64*9 i32 i32) (result i64)
  //     v1 memABI: (param i32 i32)       (result)
  //     v2 regABI: (param i64*9 i32 i32) (result i64 i32)
  //     v2 memABI: (param i32 i32)       (result i64 i32)
  //   optional math type: (param f64) (result f64)
  //   optional helper type: (param i64 i32 i32) (result i32)
  //   optional lookup type: (param i64) (result i32)
  //   optional jtMap type: (param i32) (result i32)
  const types = [];
  // type 0: lifted fn
  types.push(() => {
    const t = new ByteBuf();
    t.u8(0x60);
    if (regABI) {
      t.uleb(11);
      for (let i = 0; i < 9; i++) t.u8(I64);
      t.u8(I32); t.u8(I32);
    } else {
      t.uleb(2);
      t.u8(I32); t.u8(I32);
    }
    if (isV2) {
      t.uleb(2); t.u8(I64); t.u8(I32);
    } else if (regABI) {
      t.uleb(1); t.u8(I64);
    } else {
      t.uleb(0);
    }
    return t;
  });

  let mathTypeIdx = -1;
  if (mathImports.length > 0) {
    mathTypeIdx = types.length;
    types.push(() => {
      const t = new ByteBuf();
      t.u8(0x60); t.uleb(1); t.u8(F64); t.uleb(1); t.u8(F64);
      return t;
    });
  }

  let hostHelperTypeIdx = -1;
  if (useHostHelpers) {
    hostHelperTypeIdx = types.length;
    types.push(() => {
      const t = new ByteBuf();
      t.u8(0x60); t.uleb(3); t.u8(I64); t.u8(I32); t.u8(I32); t.uleb(1); t.u8(I32);
      return t;
    });
  }

  let lookupTypeIdx = -1;
  if (needsLookupTable) {
    lookupTypeIdx = types.length;
    types.push(() => {
      const t = new ByteBuf();
      t.u8(0x60); t.uleb(1); t.u8(I64); t.uleb(1); t.u8(I32);
      return t;
    });
  }

  let jtMapTypeIdx = -1;
  if (jtHelpers.length > 0) {
    jtMapTypeIdx = types.length;
    types.push(() => {
      const t = new ByteBuf();
      t.u8(0x60); t.uleb(1); t.u8(I32); t.uleb(1); t.u8(I32);
      return t;
    });
  }

  const typeSec = new ByteBuf();
  typeSec.uleb(types.length);
  for (const fn of types) typeSec.raw(fn().bytes);
  mod.section(1, typeSec);

  // ---- Import section (Section 2) ----
  const impSec = new ByteBuf();
  const impCount = 2 + mathImports.length + stubImports.length + (useHostHelpers ? 3 : 0);
  impSec.uleb(impCount);
  // memory 0: env.memory
  impSec.str("env"); impSec.str("memory");
  impSec.u8(0x02); impSec.u8(0x00); impSec.uleb(20);
  // memory 1: env.guest_va
  impSec.str("env"); impSec.str("guest_va");
  impSec.u8(0x02); impSec.u8(0x00); impSec.uleb(16);

  const calleeMap = new Map();
  let nextFuncIdx = 0;

  for (const m of mathImports) {
    impSec.str("env"); impSec.str(m.name);
    impSec.u8(0x00); impSec.uleb(mathTypeIdx);
    calleeMap.set(m.addr, { kind: "math_f64", wasmFuncIdx: nextFuncIdx++, usesFpRegs: true, canBailout: false });
  }
  for (const s of stubImports) {
    impSec.str("env"); impSec.str(s.name);
    impSec.u8(0x00); impSec.uleb(0);
    calleeMap.set(s.addr, { kind: "aot_fn", wasmFuncIdx: nextFuncIdx++, usesFpRegs: true, canBailout: true, liveInGprs: 0xffffffff });
  }

  let dispatchCallIdx = -1;
  let handleSvcIdx = -1;
  let stepFallbackIdx = -1;
  if (useHostHelpers) {
    dispatchCallIdx = nextFuncIdx++;
    impSec.str("env"); impSec.str("dispatch_call");
    impSec.u8(0x00); impSec.uleb(hostHelperTypeIdx);
    handleSvcIdx = nextFuncIdx++;
    impSec.str("env"); impSec.str("handle_svc");
    impSec.u8(0x00); impSec.uleb(hostHelperTypeIdx);
    stepFallbackIdx = nextFuncIdx++;
    impSec.str("env"); impSec.str("step_fallback");
    impSec.u8(0x00); impSec.uleb(hostHelperTypeIdx);
  }
  mod.section(2, impSec);

  // Map internal lifted functions + helpers
  // Only propagate callee-saved (x19..x29) + indirect-ret (x8) bits (0x3ff80100) transitively;
  // never propagate caller-saved scratch (x9..x18) across call edges!
  const CALLEE_TRANS_GPR_MASK = 0x3ff80100;
  const funcIndices = [];
  for (const a of analyses) {
    const fidx = nextFuncIdx++;
    funcIndices.push(fidx);
    const hasUnknown =
      a.stats.indirectCalls > 0 ||
      a.stats.unresolvedIndirectBranches > 0 ||
      a.insns.some((ins) => ins.op === "svc" || ins.op === "unknown" || ins.op === "simd_other" || ins.op === "simd_3same" || ins.op === "simd_2misc");
    const directLive = (a.liveness?.liveInGprs ?? 0xffffffff) >>> 0;
    calleeMap.set(a.fn.addr, {
      kind: "aot_fn",
      wasmFuncIdx: fidx,
      directLiveInGprs: directLive,
      liveInGprs: ((directLive & CALLEE_TRANS_GPR_MASK) | (hasUnknown ? CALLEE_TRANS_GPR_MASK : 0)) >>> 0,
      usesFpRegs: Boolean(a.abi.usesFpRegs) || hasUnknown,
      canBailout: hasUnknown,
    });
  }

  // Transitive call-graph fixed-point propagation over ALL direct BL & external tail-B edges!
  // Ensures wrapper functions (e.g. `strtod -> strtox -> __floatscan` returning f64 in v0,
  // or non-leaf wrappers saving x19..x29 / calling FP callees) propagate `usesFpRegs`,
  // `canBailout`, and `x8,x19..x29` cleanly up to every caller without spilling scratch regs!
  if (isV2 && analyses.length > 0) {
    const directEdges = analyses.map((a) => {
      const targets = new Set();
      let hasUnliftedTarget = false;
      for (const ins of a.insns) {
        if (ins.flow === "bl") {
          if (calleeMap.has(ins.target)) targets.add(ins.target);
          else hasUnliftedTarget = true;
        } else if (ins.flow === "b" || ins.flow === "bcond" || ins.flow === "cbz" || ins.flow === "tbz") {
          if (ins.target >= 0 && !a.bbByPc.has(ins.target)) {
            if (calleeMap.has(ins.target)) targets.add(ins.target);
            else hasUnliftedTarget = true;
          }
        }
      }
      return { addr: a.fn.addr, targets: [...targets], hasUnliftedTarget };
    });

    for (const edge of directEdges) {
      if (edge.hasUnliftedTarget) {
        const info = calleeMap.get(edge.addr);
        info.usesFpRegs = true;
        info.liveInGprs = (info.liveInGprs | CALLEE_TRANS_GPR_MASK) >>> 0;
        info.canBailout = true;
      }
    }

    let changed = true;
    let guard = 0;
    while (changed && guard < 128) {
      changed = false;
      guard++;
      for (const edge of directEdges) {
        const callerInfo = calleeMap.get(edge.addr);
        for (const tAddr of edge.targets) {
          const calleeInfo = calleeMap.get(tAddr);
          if (!calleeInfo) continue;
          if (calleeInfo.usesFpRegs && !callerInfo.usesFpRegs) {
            callerInfo.usesFpRegs = true;
            changed = true;
          }
          if (calleeInfo.canBailout && !callerInfo.canBailout) {
            callerInfo.canBailout = true;
            changed = true;
          }
          const mergedLive = (callerInfo.liveInGprs | (calleeInfo.liveInGprs & CALLEE_TRANS_GPR_MASK)) >>> 0;
          if (mergedLive !== callerInfo.liveInGprs) {
            callerInfo.liveInGprs = mergedLive;
            changed = true;
          }
        }
      }
    }
  }

  let lookupPcFuncIdx = -1;
  if (needsLookupTable) {
    lookupPcFuncIdx = nextFuncIdx++;
  }
  for (const h of jtHelpers) {
    const fidx = nextFuncIdx++;
    h.funcIdx = fidx;
    jtHelperByKey.set(h.key, fidx);
  }

  // ---- Function section (Section 3) ----
  const totalDefinedFuncs = analyses.length + (needsLookupTable ? 1 : 0) + jtHelpers.length;
  const fnSec = new ByteBuf();
  fnSec.uleb(totalDefinedFuncs);
  for (let i = 0; i < analyses.length; i++) fnSec.uleb(0);
  if (needsLookupTable) fnSec.uleb(lookupTypeIdx);
  for (let i = 0; i < jtHelpers.length; i++) fnSec.uleb(jtMapTypeIdx);
  mod.section(3, fnSec);

  // ---- Table section (Section 4): internal funcref table for BLR call_indirect ----
  let sortedForTable = null;
  if (needsLookupTable) {
    sortedForTable = analyses
      .map((a, i) => ({ addr: a.fn.addr, funcIdx: funcIndices[i] }))
      .sort((x, y) => x.addr - y.addr);
    const tblSec = new ByteBuf();
    tblSec.uleb(1);
    tblSec.u8(FUNCREF);
    tblSec.u8(0x01); // min + max
    tblSec.uleb(sortedForTable.length);
    tblSec.uleb(sortedForTable.length);
    mod.section(4, tblSec);
  }

  // ---- Global section (Section 6): $g_seg_valid (i32 = 1) & $g_elf_base (i64 = 0) in v2 ----
  let segValidGlobalIdx = -1;
  let elfBaseGlobalIdx = -1;
  if (isV2) {
    segValidGlobalIdx = 0;
    elfBaseGlobalIdx = 1;
    const globSec = new ByteBuf();
    globSec.uleb(2);
    // global 0: (mut i32) = 1 (g_seg_valid)
    globSec.u8(I32); globSec.u8(0x01); globSec.u8(OP.i32_const); globSec.sleb32(1); globSec.u8(OP.end);
    // global 1: (mut i64) = 0 (g_elf_base)
    globSec.u8(I64); globSec.u8(0x01); globSec.u8(OP.i64_const); globSec.sleb64(0); globSec.u8(OP.end);
    mod.section(6, globSec);
  }

  // ---- Export section (Section 7) ----
  const expSec = new ByteBuf();
  expSec.uleb(analyses.length + (isV2 ? 2 : 0));
  for (let i = 0; i < analyses.length; i++) {
    expSec.str(analyses[i].fn.name);
    expSec.u8(0x00); // func
    expSec.uleb(funcIndices[i]);
  }
  if (isV2) {
    expSec.str("g_seg_valid"); expSec.u8(0x03); expSec.uleb(segValidGlobalIdx);
    expSec.str("g_elf_base"); expSec.u8(0x03); expSec.uleb(elfBaseGlobalIdx);
  }
  mod.section(7, expSec);

  // ---- Element section (Section 9): populate funcref table 0 ----
  if (needsLookupTable && sortedForTable) {
    const elemSec = new ByteBuf();
    elemSec.uleb(1); // 1 active segment
    elemSec.u8(0x00); // table 0 active, funcidx vector
    elemSec.u8(OP.i32_const); elemSec.sleb32(0); elemSec.u8(OP.end);
    elemSec.uleb(sortedForTable.length);
    for (const entry of sortedForTable) elemSec.uleb(entry.funcIdx);
    mod.section(9, elemSec);
  }

  // ---- Code section (Section 10) ----
  const modCtx = {
    abiVersion,
    hostHelpers: useHostHelpers,
    segValidGlobalIdx,
    elfBaseGlobalIdx,
    lookupPcFuncIdx,
    dispatchCallIdx,
    handleSvcIdx,
    stepFallbackIdx,
    jtHelperByKey,
    loadVaddr,
  };

  const codeSec = new ByteBuf();
  codeSec.uleb(totalDefinedFuncs);
  for (const a of analyses) {
    const body = emitFunctionBody(a, mode, calleeMap, modCtx);
    codeSec.uleb(body.bytes.length);
    codeSec.raw(body.bytes);
  }
  if (needsLookupTable && sortedForTable) {
    const lookupBody = emitLookupPcBody(sortedForTable.map((x) => x.addr));
    codeSec.uleb(lookupBody.bytes.length);
    codeSec.raw(lookupBody.bytes);
  }
  for (const h of jtHelpers) {
    const jtBody = emitJumpTableHelperBody(h.targetBbIds, h.defaultBbId);
    codeSec.uleb(jtBody.bytes.length);
    codeSec.raw(jtBody.bytes);
  }
  mod.section(10, codeSec);

  return mod.toUint8Array();
}
