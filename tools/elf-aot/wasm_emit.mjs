// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//
// Zero-Dependency Wasm 3.0 Binary Emitter for Whole-Function AArch64 ELF -> Wasm AOT.
// Supports 4 ablation modes on identical decoded AArch64 IR:
//   - "bb-emu"         : Basic-block style (per-BB kw_regs reload/spill, full NZCV, per-load hw_perm, kw_regs call ABI)
//   - "whole-fn"       : + Whole-function CFG + SSA register locals + cross-BB dead NZCV / compare fusion + native loops
//   - "whole-fn-abi"   : + Native Wasm `call` / `return` (M5 hardware RAS) + Register-Passing ABI (x0..x7, sp)
//   - "whole-fn-hoist" : + Loop-Invariant `hw_perm[]` Range Check Hoisting (0 per-load perm checks inside loops!)
//
// Memory contract (100% compatible with kwemu CAP_HW_MMU / stock Wasmtime 52.0.1):
//   - memory 0 (`env.memory`)   : host/emulator memory (kw_regs at 0x0, hw_perm[(1<<20)+2] at PERM_BASE = 0x10000)
//   - memory 1 (`env.guest_va`) : 4 GiB memory32 hardware-aliased guest VA aperture

import { insnDefGprs, insnUseGprs } from "./cfg_analyze.mjs";

export const KW_REGS_X_OFF = 0;
export const KW_REGS_SP_OFF = 248;
export const KW_REGS_PC_OFF = 256;
export const KW_REGS_NZCV_OFF = 264;
export const KW_REGS_V_OFF = 288;
export const HW_PERM_BASE = 0x10000;

// Wasm value types
const I32 = 0x7f;
const I64 = 0x7e;
const F32 = 0x7d;
const F64 = 0x7c;
const V128 = 0x7b;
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
  drop: 0x1a,
  select: 0x1b,
  local_get: 0x20,
  local_set: 0x21,
  local_tee: 0x22,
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
  f64_abs: 0x99,
  f64_neg: 0x9a,
  f64_nearest: 0x9e,
  f64_sqrt: 0x9f,
  f64_add: 0xa0,
  f64_sub: 0xa1,
  f64_mul: 0xa2,
  f64_div: 0xa3,
  i32_wrap_i64: 0xa7,
  i32_trunc_f64_s: 0xaa,
  i32_trunc_f64_u: 0xab,
  i64_extend_i32_s: 0xac,
  i64_extend_i32_u: 0xad,
  i64_trunc_f64_s: 0xb0,
  i64_trunc_f64_u: 0xb1,
  f64_convert_i32_s: 0xb7,
  f64_convert_i32_u: 0xb8,
  f64_convert_i64_s: 0xb9,
  f64_convert_i64_u: 0xba,
  f64_reinterpret_i64: 0xbf,
  i64_reinterpret_f64: 0xbd,
  i32_reinterpret_f32: 0xbc,
  f32_reinterpret_i32: 0xbe,
  i32_extend8_s: 0xc0,
  i32_extend16_s: 0xc1,
  i64_extend8_s: 0xc2,
  i64_extend16_s: 0xc3,
  i64_extend32_s: 0xc4,
  simd_prefix: 0xfd,
  // SIMD opcodes (following 0xfd)
  v128_load: 0x00,
  v128_store: 0x0b,
  v128_const: 0x0c,
  i8x16_shuffle: 0x0d,
  i64x2_splat: 0x12,
  f64x2_splat: 0x14,
  i8x16_extract_lane_u: 0x16,
  i32x4_extract_lane: 0x1b,
  i64x2_extract_lane: 0x1d,
  f64x2_extract_lane: 0x21,
  f64x2_replace_lane: 0x22,
  i32x4_replace_lane: 0x1c,
  i64x2_replace_lane: 0x1e,
  v128_and: 0x4e,
  v128_or: 0x50,
  v128_xor: 0x51,
  v128_any_true: 0x53,
  i8x16_max_u: 0x79,
  f64x2_add: 0xf0,
  f64x2_sub: 0xf1,
  f64x2_mul: 0xf2,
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

// Local layout inside every lifted Wasm function:
//   Params:
//     If regABI (whole-fn-abi / whole-fn-hoist):
//       0..7  : i64 x0..x7
//       8     : i64 sp
//       9     : i32 regs_ptr (for cold fallback / callee-saved / external calls)
//       10    : i32 perm_base (HW_PERM_BASE in memory 0)
//       Result: i64 (x0)
//     If memABI (bb-emu / whole-fn):
//       0     : i32 regs_ptr
//       1     : i32 perm_base
//       Result: (none — return value in kw_regs.x[0])
//   Locals:
//     gprs[0..30] : i64 (note: in regABI, 0..7 alias params 0..7!)
//     sp          : i64 (in regABI, aliases param 8!)
//     dregs[0..31]: f64 (scalar double shadow for fast FP64 ops!)
//     vregs[0..31]: v128 (full 128-bit NEON regs!)
//     l_bb        : i32 (current basic block id)
//     l_nzcv      : i32 (4-bit N<<3|Z<<2|C<<1|V or 32-bit PSTATE.NZCV)
//     l_cmp       : i32 (fused boolean compare result)
//     l_va        : i64 (effective guest VA)
//     l_va32      : i32 (truncated 32-bit VA)
//     l_tmp0..3   : i64
//     l_itmp0..2  : i32
//     l_ftmp0..1  : f64
//     l_hoist_ok  : i32 (1 if preheader hw_perm range check passed)
//     l_vpn       : i32
//     l_vpn_end   : i32

function makeLocalMap(regABI) {
  const map = { regABI, gpr: new Array(32), d: new Array(32), v: new Array(32) };
  let idx = 0;
  if (regABI) {
    for (let r = 0; r < 8; r++) map.gpr[r] = idx++;
    map.gpr[31] = idx++; // sp
    map.regsPtr = idx++;
    map.permBase = idx++;
    map.paramCount = idx;
    // Non-param locals
    map.localDecls = [];
    const addLocals = (count, type) => {
      const start = idx;
      map.localDecls.push([count, type]);
      idx += count;
      return start;
    };
    const gStart = addLocals(23, I64); // x8..x30
    for (let r = 8; r <= 30; r++) map.gpr[r] = gStart + (r - 8);
    const dStart = addLocals(32, F64);
    for (let r = 0; r < 32; r++) map.d[r] = dStart + r;
    const vStart = addLocals(32, V128);
    for (let r = 0; r < 32; r++) map.v[r] = vStart + r;
    const i64TmpStart = addLocals(5, I64);
    map.va = i64TmpStart;
    map.tmp0 = i64TmpStart + 1;
    map.tmp1 = i64TmpStart + 2;
    map.tmp2 = i64TmpStart + 3;
    map.tmp3 = i64TmpStart + 4;
    const i32TmpStart = addLocals(10, I32);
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
    const f64TmpStart = addLocals(2, F64);
    map.ftmp0 = f64TmpStart;
    map.ftmp1 = f64TmpStart + 1;
  } else {
    map.regsPtr = idx++;
    map.permBase = idx++;
    map.paramCount = idx;
    map.localDecls = [];
    const addLocals = (count, type) => {
      const start = idx;
      map.localDecls.push([count, type]);
      idx += count;
      return start;
    };
    const gStart = addLocals(32, I64);
    for (let r = 0; r < 32; r++) map.gpr[r] = gStart + r;
    const dStart = addLocals(32, F64);
    for (let r = 0; r < 32; r++) map.d[r] = dStart + r;
    const vStart = addLocals(32, V128);
    for (let r = 0; r < 32; r++) map.v[r] = vStart + r;
    const i64TmpStart = addLocals(5, I64);
    map.va = i64TmpStart;
    map.tmp0 = i64TmpStart + 1;
    map.tmp1 = i64TmpStart + 2;
    map.tmp2 = i64TmpStart + 3;
    map.tmp3 = i64TmpStart + 4;
    const i32TmpStart = addLocals(10, I32);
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
    const f64TmpStart = addLocals(2, F64);
    map.ftmp0 = f64TmpStart;
    map.ftmp1 = f64TmpStart + 1;
  }
  return map;
}

// Helper emitters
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

function getGpr32(b, L, r) {
  if (r === 31) {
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

// Emit hardware-MMU permission check for [L.va, L.va + size) on memory 0 hw_perm[]
// Leaves i32 va32 on stack! Traps with unreachable on fault (exact match with hw_mmu miss -> handBack).
function emitHwPermCheck(b, L, isWrite, size) {
  const bit = isWrite ? 2 : 1;
  // va32 = wrap(va)
  b.u8(OP.local_get); b.uleb(L.va);
  b.u8(OP.i32_wrap_i64);
  b.u8(OP.local_tee); b.uleb(L.va32);
  // perm[va32 >> 12]
  b.u8(OP.i32_const); b.sleb32(12);
  b.u8(OP.i32_shr_u);
  b.u8(OP.local_get); b.uleb(L.permBase);
  b.u8(OP.i32_add);
  b.u8(OP.i32_load8_u); emitMemArg(b, 0, 0, 0);
  b.u8(OP.i32_const); b.sleb32(bit);
  b.u8(OP.i32_and);
  b.u8(OP.i32_const); b.sleb32(bit);
  b.u8(OP.i32_xor);
  // | (va >> 32)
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
    // Inline straddle check (matching kwemu jitcore.zig hwPermCheckImpl)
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

// Emit unchecked VA truncation for hoisted loop memory ops (0 perm checks!)
function emitUncheckedVa32(b, L) {
  b.u8(OP.local_get); b.uleb(L.va);
  b.u8(OP.i32_wrap_i64);
}

// Emit preheader hw_perm[] range check for a hoisted loop range:
// Checks [start_va, end_va) in 4 KiB pages; sets L.hoistOk = 0 if ANY page lacks permBits or >= 2^32.
// Expects start_va in L.tmp0 and end_va (exclusive) in L.tmp1!
function emitRangePermCheck(b, L, permBits) {
  // Check: start < end && (end <= 0x1_0000_0000) && (start <= end)
  b.u8(OP.local_get); b.uleb(L.hoistOk);
  b.u8(OP.if_); b.u8(VOID);
  // Check hi32 of start == 0 and end <= 0x100000000 and start <= end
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
  // If start < end, iterate vpn = start>>12 .. (end-1)>>12
  b.u8(OP.local_get); b.uleb(L.tmp0);
  b.u8(OP.local_get); b.uleb(L.tmp1);
  b.u8(OP.i64_lt_u);
  b.u8(OP.if_); b.u8(VOID);
  // vpn = (i32)(start >> 12)
  b.u8(OP.local_get); b.uleb(L.tmp0);
  b.u8(OP.i64_const); b.sleb64(12);
  b.u8(OP.i64_shr_u);
  b.u8(OP.i32_wrap_i64);
  b.u8(OP.local_set); b.uleb(L.vpn);
  // vpnEnd = (i32)((end - 1) >> 12)
  b.u8(OP.local_get); b.uleb(L.tmp1);
  b.u8(OP.i64_const); b.sleb64(1);
  b.u8(OP.i64_sub);
  b.u8(OP.i64_const); b.sleb64(12);
  b.u8(OP.i64_shr_u);
  b.u8(OP.i32_wrap_i64);
  b.u8(OP.local_set); b.uleb(L.vpnEnd);
  // loop while vpn <= vpnEnd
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
  b.u8(OP.br); b.uleb(2); // break block
  b.u8(OP.end);
  // vpn++
  b.u8(OP.local_get); b.uleb(L.vpn);
  b.u8(OP.i32_const); b.sleb32(1);
  b.u8(OP.i32_add);
  b.u8(OP.local_tee); b.uleb(L.vpn);
  b.u8(OP.local_get); b.uleb(L.vpnEnd);
  b.u8(OP.i32_le_u);
  b.u8(OP.br_if); b.uleb(0);
  b.u8(OP.end); // end loop
  b.u8(OP.end); // end block
  b.u8(OP.end); // end if start < end
  b.u8(OP.end); // end else
  b.u8(OP.end); // end if hoistOk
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

  // Compute trip count N in L.tmp2
  if (tc.kind === "countdown") {
    getGpr(b, L, tc.reg);
    if (tc.step > 1) {
      b.u8(OP.i64_const); b.sleb64(tc.step);
      b.u8(OP.i64_div_u);
    }
    b.u8(OP.local_set); b.uleb(L.tmp2);
  } else if (tc.kind === "const_bound") {
    // N = (limit > iv) ? ceil((limit - iv) / step) : 1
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
    // N = (limitReg > iv) ? ceil((limitReg - iv) / step) : 1
    // Note: in simd_memcmp, limitReg = 32753 (len - 15), step = 16, so max accessed offset is
    // iv + (ceil((limitReg - iv)/16)) * 16 — actually the entry runs once even if iv == 0,
    // and loop continues while iv + 16 < limitReg, so total iterations <= ((limitReg - iv) / step) + 1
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

  // Guard: tripCount must be >= 1 and < (1<<28) to avoid underflow/wraparound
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

  // Store (N - 1) in L.tmp2 so last accessed byte is start + (N - 1) * byteStride + span!
  b.u8(OP.local_get); b.uleb(L.tmp2);
  b.u8(OP.i64_const); b.sleb64(1);
  b.u8(OP.i64_sub);
  b.u8(OP.local_set); b.uleb(L.tmp2);

  for (const r of loop.hoistedRanges) {
    if (r.kind === "affine_base_iv") {
      // start = base + (iv << idxShift) + minOff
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
      // end = start + (N - 1) * byteStride + (maxEndOff - minOff)
      b.u8(OP.local_get); b.uleb(L.tmp2);
      b.u8(OP.i64_const); b.sleb64(r.byteStride);
      b.u8(OP.i64_mul);
      b.u8(OP.i64_const); b.sleb64(r.maxEndOff - r.minOff);
      b.u8(OP.i64_add);
      b.u8(OP.i64_add);
      b.u8(OP.local_set); b.uleb(L.tmp1);
      emitRangePermCheck(b, L, r.permBits);
    } else if (r.kind === "affine_ptr_iv") {
      // start = ptrReg + minOff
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

// Emit shifted/extended register operand (pushes i64 or i32 depending on is64)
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
      case 0: // UXTB
        b.u8(OP.i64_const); b.sleb64(0xff); b.u8(OP.i64_and); break;
      case 1: // UXTH
        b.u8(OP.i64_const); b.sleb64(0xffff); b.u8(OP.i64_and); break;
      case 2: // UXTW
        b.u8(OP.i32_wrap_i64); b.u8(OP.i64_extend_i32_u); break;
      case 3: // UXTX
        break;
      case 4: // SXTB
        b.u8(OP.i64_extend8_s); break;
      case 5: // SXTH
        b.u8(OP.i64_extend16_s); break;
      case 6: // SXTW
        b.u8(OP.i32_wrap_i64); b.u8(OP.i64_extend_i32_s); break;
      case 7: // SXTX
        break;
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

// Compute full 4-bit NZCV for subtraction (a - b) and store in L.nzcv (bits 31..28 = N,Z,C,V)
// Also spills to kw_regs.nzcv in bb-emu mode!
function emitSetSubFlags(b, L, is64, spillToMem) {
  // Expects: lhs in L.tmp0 (i64) or L.itmp0 (i32), rhs in L.tmp1/L.itmp1, res in L.tmp2/L.itmp2
  if (is64) {
    // N = (res <s 0) << 31
    b.u8(OP.local_get); b.uleb(L.tmp2);
    b.u8(OP.i64_const); b.sleb64(0);
    b.u8(OP.i64_lt_s);
    b.u8(OP.i32_const); b.sleb32(31);
    b.u8(OP.i32_shl);
    // Z = (res == 0) << 30
    b.u8(OP.local_get); b.uleb(L.tmp2);
    b.u8(OP.i64_eqz);
    b.u8(OP.i32_const); b.sleb32(30);
    b.u8(OP.i32_shl);
    b.u8(OP.i32_or);
    // C = (lhs >=u rhs) << 29
    b.u8(OP.local_get); b.uleb(L.tmp0);
    b.u8(OP.local_get); b.uleb(L.tmp1);
    b.u8(OP.i64_ge_u);
    b.u8(OP.i32_const); b.sleb32(29);
    b.u8(OP.i32_shl);
    b.u8(OP.i32_or);
    // V = (((lhs ^ rhs) & (lhs ^ res)) <s 0) << 28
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
    // 32-bit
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
  if (spillToMem) {
    b.u8(OP.local_get); b.uleb(L.regsPtr);
    b.u8(OP.local_get); b.uleb(L.nzcv);
    b.u8(OP.i32_store); emitMemArg(b, 2, KW_REGS_NZCV_OFF, 0);
  }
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
    // V = ((~(lhs ^ rhs) & (lhs ^ res)) <s 0) << 28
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
  if (spillToMem) {
    b.u8(OP.local_get); b.uleb(L.regsPtr);
    b.u8(OP.local_get); b.uleb(L.nzcv);
    b.u8(OP.i32_store); emitMemArg(b, 2, KW_REGS_NZCV_OFF, 0);
  }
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
  if (spillToMem) {
    b.u8(OP.local_get); b.uleb(L.regsPtr);
    b.u8(OP.local_get); b.uleb(L.nzcv);
    b.u8(OP.i32_store); emitMemArg(b, 2, KW_REGS_NZCV_OFF, 0);
  }
}

// Evaluate ARM condition code from L.nzcv (bits 31..28 = N,Z,C,V) -> pushes i32 (0 or 1)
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
    case 0: bit(30); break; // EQ: Z == 1
    case 1: bit(30); b.u8(OP.i32_eqz); break; // NE: Z == 0
    case 2: bit(29); break; // CS/HS: C == 1
    case 3: bit(29); b.u8(OP.i32_eqz); break; // CC/LO: C == 0
    case 4: bit(31); break; // MI: N == 1
    case 5: bit(31); b.u8(OP.i32_eqz); break; // PL: N == 0
    case 6: bit(28); break; // VS: V == 1
    case 7: bit(28); b.u8(OP.i32_eqz); break; // VC: V == 0
    case 8: // HI: C == 1 && Z == 0
      bit(29); bit(30); b.u8(OP.i32_eqz); b.u8(OP.i32_and); break;
    case 9: // LS: C == 0 || Z == 1
      bit(29); b.u8(OP.i32_eqz); bit(30); b.u8(OP.i32_or); break;
    case 10: // GE: N == V
      bit(31); bit(28); b.u8(OP.i32_eq); break;
    case 11: // LT: N != V
      bit(31); bit(28); b.u8(OP.i32_ne); break;
    case 12: // GT: Z == 0 && N == V
      bit(30); b.u8(OP.i32_eqz); bit(31); bit(28); b.u8(OP.i32_eq); b.u8(OP.i32_and); break;
    case 13: // LE: Z == 1 || N != V
      bit(30); bit(31); bit(28); b.u8(OP.i32_ne); b.u8(OP.i32_or); break;
    default:
      b.u8(OP.i32_const); b.sleb32(1); break;
  }
}

// Emit direct fused Wasm compare for (setter + consumer cond) -> stores boolean i32 in L.cmp!
// ZERO NZCV bit extraction, ZERO carry/overflow arithmetic, ZERO memory writes!
function emitFusedCompare(b, L, setter, cond) {
  const is64 = setter.is64;
  const op = setter.op;
  const isSub = op === "subs_imm" || op === "subs_reg" || op === "subs_ext";
  const isLogic = op === "ands_imm" || op === "ands_reg";

  if (isSub) {
    // Compare lhs (tmp0/itmp0) vs rhs (tmp1/itmp1) directly!
    const getL = () => { b.u8(OP.local_get); b.uleb(is64 ? L.tmp0 : L.itmp0); };
    const getR = () => { b.u8(OP.local_get); b.uleb(is64 ? L.tmp1 : L.itmp1); };
    const cmpOp = (c) => {
      switch (c & 0xf) {
        case 0: return is64 ? OP.i64_eq : OP.i32_eq;
        case 1: return is64 ? OP.i64_ne : OP.i32_ne;
        case 2: return is64 ? OP.i64_ge_u : OP.i32_ge_u;
        case 3: return is64 ? OP.i64_lt_u : OP.i32_lt_u;
        case 8: return is64 ? OP.i64_gt_u : OP.i32_gt_u;
        case 9: return is64 ? OP.i64_le_u : OP.i32_le_u;
        case 10: return is64 ? OP.i64_ge_s : OP.i32_ge_s;
        case 11: return is64 ? OP.i64_lt_s : OP.i32_lt_s;
        case 12: return is64 ? OP.i64_gt_s : OP.i32_gt_s;
        case 13: return is64 ? OP.i64_le_s : OP.i32_le_s;
        default: return -1;
      }
    };
    const co = cmpOp(cond);
    if (co >= 0) {
      getL();
      getR();
      b.u8(co);
      b.u8(OP.local_set); b.uleb(L.cmp);
      return true;
    }
  } else if (isLogic) {
    // Result is in L.tmp2 / L.itmp2
    if (cond === 0 || cond === 1) {
      b.u8(OP.local_get); b.uleb(is64 ? L.tmp2 : L.itmp2);
      if (cond === 0) {
        b.u8(is64 ? OP.i64_eqz : OP.i32_eqz);
      } else {
        b.u8(is64 ? OP.i64_const : OP.i32_const);
        if (is64) b.sleb64(0); else b.sleb32(0);
        b.u8(is64 ? OP.i64_ne : OP.i32_ne);
      }
      b.u8(OP.local_set); b.uleb(L.cmp);
      return true;
    }
  }
  return false;
}

// Spill / reload GPRs & FPRs to/from struct kw_regs in memory 0
function emitLoadKwRegs(b, L, gprMask, loadFp = true, loadVec = false) {
  for (let r = 0; r < 31; r++) {
    if (gprMask & (1 << r)) {
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      b.u8(OP.i64_load); emitMemArg(b, 3, KW_REGS_X_OFF + r * 8, 0);
      b.u8(OP.local_set); b.uleb(L.gpr[r]);
    }
  }
  if (gprMask & 0x80000000) {
    b.u8(OP.local_get); b.uleb(L.regsPtr);
    b.u8(OP.i64_load); emitMemArg(b, 3, KW_REGS_SP_OFF, 0);
    b.u8(OP.local_set); b.uleb(L.gpr[31]);
  }
  if (loadFp) {
    for (let r = 0; r < 32; r++) {
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      b.u8(OP.f64_load); emitMemArg(b, 3, KW_REGS_V_OFF + r * 16, 0);
      b.u8(OP.local_set); b.uleb(L.d[r]);
    }
  }
  if (loadVec) {
    for (let r = 0; r < 32; r++) {
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      emitSimd(b, OP.v128_load); emitMemArg(b, 4, KW_REGS_V_OFF + r * 16, 0);
      b.u8(OP.local_set); b.uleb(L.v[r]);
    }
  }
}

function emitStoreKwRegs(b, L, gprMask, storeFp = true, storeVec = false) {
  for (let r = 0; r < 31; r++) {
    if (gprMask & (1 << r)) {
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      b.u8(OP.local_get); b.uleb(L.gpr[r]);
      b.u8(OP.i64_store); emitMemArg(b, 3, KW_REGS_X_OFF + r * 8, 0);
    }
  }
  if (gprMask & 0x80000000) {
    b.u8(OP.local_get); b.uleb(L.regsPtr);
    b.u8(OP.local_get); b.uleb(L.gpr[31]);
    b.u8(OP.i64_store); emitMemArg(b, 3, KW_REGS_SP_OFF, 0);
  }
  if (storeFp) {
    for (let r = 0; r < 32; r++) {
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      b.u8(OP.local_get); b.uleb(L.d[r]);
      b.u8(OP.f64_store); emitMemArg(b, 3, KW_REGS_V_OFF + r * 16, 0);
    }
  }
  if (storeVec) {
    for (let r = 0; r < 32; r++) {
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      b.u8(OP.local_get); b.uleb(L.v[r]);
      emitSimd(b, OP.v128_store); emitMemArg(b, 4, KW_REGS_V_OFF + r * 16, 0);
    }
  }
}

// Compute effective address into L.va (and perform pre-index writeback if mode === "pre")
function emitMemAddrPre(b, L, insn) {
  const m = insn.mem;
  if (m.mode === "lit") {
    b.u8(OP.i64_const); b.sleb64(m.imm);
    b.u8(OP.local_set); b.uleb(L.va);
    return;
  }
  getGpr(b, L, insn.rn, true);
  if (m.mode === "uimm" || m.mode === "unscaled" || m.mode === "off") {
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
  } else if (m.mode === "post") {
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
  }
}

// Emit one non-branch AArch64 instruction
function emitInsn(b, L, insn, ctx, uncheckedMem) {
  const op = insn.op;
  const is64 = insn.is64;
  const fuseNzcv = ctx.mode !== "bb-emu";
  const spillNzcv = ctx.mode === "bb-emu";

  // Check if this setter is fused with a consumer
  const consumer = fuseNzcv && insn.fusedWith != null ? ctx.insnByIdx.get(insn.fusedWith) : null;

  // ---- Arithmetic & Logical Immediate ----
  if (op === "adr" || op === "adrp") {
    b.u8(OP.i64_const); b.sleb64(insn.imm);
    setGpr(b, L, insn.rd, false);
    return;
  }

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
        setGpr(b, L, insn.rd, false); // rd=31 is XZR when S=1
      } else {
        setGpr(b, L, insn.rd, true); // rd=31 is SP when S=0
      }
    } else {
      getGpr32(b, L, insn.rn);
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
      if (fuseNzcv && insn.liveFlagsAfter === 0) return; // 100% DEAD NZCV eliminated!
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

  // ---- Bitfield (UBFM = LSL/LSR/UXTB/UXTH/UBFX, SBFM = ASR/SXTB/SXTH/SBFX) ----
  if (op === "ubfm" || op === "sbfm") {
    const immr = insn.imm;
    const imms = insn.shift;
    const bits = is64 ? 64 : 32;
    const maxS = bits - 1;
    if (op === "ubfm") {
      if (imms === maxS) {
        // LSR #immr
        if (is64) {
          getGpr(b, L, insn.rn);
          b.u8(OP.i64_const); b.sleb64(immr);
          b.u8(OP.i64_shr_u);
          setGpr(b, L, insn.rd);
        } else {
          getGpr32(b, L, insn.rn);
          b.u8(OP.i32_const); b.sleb32(immr);
          b.u8(OP.i32_shr_u);
          setGpr32(b, L, insn.rd);
        }
        return;
      }
      if (imms + 1 === immr) {
        // LSL #(bits - immr)
        const sh = bits - immr;
        if (is64) {
          getGpr(b, L, insn.rn);
          b.u8(OP.i64_const); b.sleb64(sh);
          b.u8(OP.i64_shl);
          setGpr(b, L, insn.rd);
        } else {
          getGpr32(b, L, insn.rn);
          b.u8(OP.i32_const); b.sleb32(sh);
          b.u8(OP.i32_shl);
          setGpr32(b, L, insn.rd);
        }
        return;
      }
      // General UBFM:
      if (imms >= immr) {
        // UBFX: (rn >> immr) & ((1 << (imms - immr + 1)) - 1)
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
        // UBFIZ: (rn & ((1 << (imms + 1)) - 1)) << (bits - immr)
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
    } else {
      // SBFM: ASR or SBFX / SXTB / SXTH / SXTW
      if (imms === maxS) {
        if (is64) {
          getGpr(b, L, insn.rn);
          b.u8(OP.i64_const); b.sleb64(immr);
          b.u8(OP.i64_shr_s);
          setGpr(b, L, insn.rd);
        } else {
          getGpr32(b, L, insn.rn);
          b.u8(OP.i32_const); b.sleb32(immr);
          b.u8(OP.i32_shr_s);
          setGpr32(b, L, insn.rd);
        }
      } else {
        const shL = maxS - imms;
        const shR = bits - (imms - immr + 1);
        if (is64) {
          getGpr(b, L, insn.rn);
          b.u8(OP.i64_const); b.sleb64(shL); b.u8(OP.i64_shl);
          b.u8(OP.i64_const); b.sleb64(shR); b.u8(OP.i64_shr_s);
          setGpr(b, L, insn.rd);
        } else {
          getGpr32(b, L, insn.rn);
          b.u8(OP.i32_const); b.sleb32(shL); b.u8(OP.i32_shl);
          b.u8(OP.i32_const); b.sleb32(shR); b.u8(OP.i32_shr_s);
          setGpr32(b, L, insn.rd);
        }
      }
      return;
    }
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
      getGpr32(b, L, insn.rn);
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
    if (spillNzcv) {
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      b.u8(OP.local_get); b.uleb(L.nzcv);
      b.u8(OP.i32_store); emitMemArg(b, 2, KW_REGS_NZCV_OFF, 0);
    }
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
      if (fuseNzcv && insn.fusedFrom != null) {
        b.u8(OP.local_get); b.uleb(L.cmp);
      } else {
        emitEvalCondFromNzcv(b, L, insn.cond, spillNzcv);
      }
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
      if (fuseNzcv && insn.fusedFrom != null) {
        b.u8(OP.local_get); b.uleb(L.cmp);
      } else {
        emitEvalCondFromNzcv(b, L, insn.cond, spillNzcv);
      }
      b.u8(OP.select);
      setGpr32(b, L, insn.rd);
    }
    return;
  }

  // ---- Mul / Div / Variable shifts / CLZ ----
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
    if (is64) {
      getGpr(b, L, insn.rn); b.u8(OP.i64_clz); setGpr(b, L, insn.rd);
    } else {
      getGpr32(b, L, insn.rn); b.u8(OP.i32_clz); setGpr32(b, L, insn.rd);
    }
    return;
  }

  if (op === "nop") return;

  // ---- Memory Loads & Stores (on memory 1: env.guest_va!) ----
  if (insn.mem) {
    const m = insn.mem;
    emitMemAddrPre(b, L, insn);
    const pushVa32 = () => {
      if (uncheckedMem) emitUncheckedVa32(b, L);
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
          b.u8(OP.local_set); b.uleb(L.d[insn.rt]);
          b.u8(OP.local_get); b.uleb(L.va32);
          b.u8(OP.f64_load); emitMemArg(b, 0, 8, 1);
          b.u8(OP.local_set); b.uleb(L.d[insn.rt2]);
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
          b.u8(OP.local_get); b.uleb(L.d[insn.rt]);
          b.u8(OP.f64_store); emitMemArg(b, 0, 0, 1);
          b.u8(OP.local_get); b.uleb(L.va32);
          b.u8(OP.local_get); b.uleb(L.d[insn.rt2]);
          b.u8(OP.f64_store); emitMemArg(b, 0, 8, 1);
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
          b.u8(OP.local_set); b.uleb(L.d[insn.rt]);
        } else {
          b.u8(OP.i32_load); emitMemArg(b, 0, 0, 1);
          b.u8(OP.drop);
        }
      } else {
        if (m.size === 1) {
          b.u8(m.isSigned ? OP.i64_load8_s : OP.i64_load8_u);
        } else if (m.size === 2) {
          b.u8(m.isSigned ? OP.i64_load16_s : OP.i64_load16_u);
        } else if (m.size === 4) {
          b.u8(m.isSigned ? OP.i64_load32_s : OP.i64_load32_u);
        } else {
          b.u8(OP.i64_load);
        }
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
          b.u8(OP.local_get); b.uleb(L.d[insn.rt]);
          b.u8(OP.f64_store); emitMemArg(b, 0, 0, 1);
        }
      } else {
        getGpr(b, L, insn.rt);
        if (m.size === 1) b.u8(OP.i64_store8);
        else if (m.size === 2) b.u8(OP.i64_store16);
        else if (m.size === 4) b.u8(OP.i64_store32);
        else b.u8(OP.i64_store);
        emitMemArg(b, 0, 0, 1);
      }
    }
    emitMemAddrPost(b, L, insn);
    return;
  }

  // ---- Scalar FP64 Operations ----
  if (op === "fmov_reg") {
    b.u8(OP.local_get); b.uleb(L.d[insn.rn]);
    b.u8(OP.local_set); b.uleb(L.d[insn.rd]);
    return;
  }
  if (op === "fmov_imm") {
    b.u8(OP.f64_const); b.f64(insn.imm);
    b.u8(OP.local_set); b.uleb(L.d[insn.rd]);
    return;
  }
  if (op === "fmov_from_gpr") {
    getGpr(b, L, insn.rn);
    b.u8(OP.f64_reinterpret_i64);
    b.u8(OP.local_set); b.uleb(L.d[insn.rd]);
    return;
  }
  if (op === "fmov_to_gpr") {
    if (insn.is64) {
      b.u8(OP.local_get); b.uleb(L.d[insn.rn]);
      b.u8(OP.i64_reinterpret_f64);
      setGpr(b, L, insn.rd);
    } else {
      // fmov wD, sN -> extract low 32 bits from v[rn] (used after umaxv!)
      b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
      emitSimd(b, OP.i32x4_extract_lane); b.u8(0);
      setGpr32(b, L, insn.rd);
    }
    return;
  }
  if (op === "ucvtf" || op === "scvtf") {
    if (insn.imm === 1) {
      getGpr(b, L, insn.rn);
      b.u8(op === "ucvtf" ? OP.f64_convert_i64_u : OP.f64_convert_i64_s);
    } else {
      getGpr32(b, L, insn.rn);
      b.u8(op === "ucvtf" ? OP.f64_convert_i32_u : OP.f64_convert_i32_s);
    }
    b.u8(OP.local_set); b.uleb(L.d[insn.rd]);
    return;
  }
  if (op === "fcvtas" || op === "fcvtzs") {
    // FCVTAS: round ties away from zero -> x + copysign(0.5, x) truncated!
    b.u8(OP.local_get); b.uleb(L.d[insn.rn]);
    if (op === "fcvtas") {
      b.u8(OP.local_tee); b.uleb(L.ftmp0);
      b.u8(OP.f64_const); b.f64(0.5);
      b.u8(OP.f64_const); b.f64(-0.5);
      b.u8(OP.local_get); b.uleb(L.ftmp0);
      b.u8(OP.f64_const); b.f64(0.0);
      b.u8(OP.f64_ge);
      b.u8(OP.select);
      b.u8(OP.f64_add);
    }
    if (insn.imm === 1) {
      b.u8(OP.i64_trunc_f64_s);
      setGpr(b, L, insn.rd);
    } else {
      b.u8(OP.i32_trunc_f64_s);
      setGpr32(b, L, insn.rd);
    }
    return;
  }
  if (op === "fneg" || op === "fabs" || op === "fsqrt") {
    b.u8(OP.local_get); b.uleb(L.d[insn.rn]);
    b.u8(op === "fneg" ? OP.f64_neg : op === "fabs" ? OP.f64_abs : OP.f64_sqrt);
    b.u8(OP.local_set); b.uleb(L.d[insn.rd]);
    return;
  }
  if (op === "fadd" || op === "fsub" || op === "fmul" || op === "fdiv" || op === "fnmul") {
    b.u8(OP.local_get); b.uleb(L.d[insn.rn]);
    b.u8(OP.local_get); b.uleb(L.d[insn.rm]);
    b.u8(
      op === "fadd" ? OP.f64_add
      : op === "fsub" ? OP.f64_sub
      : op === "fdiv" ? OP.f64_div
      : OP.f64_mul
    );
    if (op === "fnmul") b.u8(OP.f64_neg);
    b.u8(OP.local_set); b.uleb(L.d[insn.rd]);
    return;
  }
  if (op === "fmadd" || op === "fmsub" || op === "fnmadd" || op === "fnmsub") {
    // fmadd:  ra + rn * rm
    // fmsub:  ra - rn * rm
    // fnmadd: -ra - rn * rm
    // fnmsub: -ra + rn * rm
    b.u8(OP.local_get); b.uleb(L.d[insn.ra]);
    if (op === "fnmadd" || op === "fnmsub") b.u8(OP.f64_neg);
    b.u8(OP.local_get); b.uleb(L.d[insn.rn]);
    b.u8(OP.local_get); b.uleb(L.d[insn.rm]);
    b.u8(OP.f64_mul);
    b.u8(op === "fmadd" || op === "fnmsub" ? OP.f64_add : OP.f64_sub);
    b.u8(OP.local_set); b.uleb(L.d[insn.rd]);
    return;
  }

  // ---- AdvSIMD (NEON) Operations ----
  if (op === "simd_movi") {
    // Handle MOVI d, #0 (imm8=0)
    b.u8(OP.f64_const); b.f64(0.0);
    b.u8(OP.local_set); b.uleb(L.d[insn.rd]);
    emitSimd(b, OP.v128_const);
    for (let i = 0; i < 16; i++) b.u8(insn.imm & 0xff);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (op === "simd_dup_gpr") {
    // DUP vD.2d, xN
    getGpr(b, L, insn.rn);
    emitSimd(b, OP.i64x2_splat);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (op === "simd_eor" || op === "simd_and" || op === "simd_orr") {
    b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
    b.u8(OP.local_get); b.uleb(L.v[insn.rm]);
    emitSimd(b, op === "simd_eor" ? OP.v128_xor : op === "simd_and" ? OP.v128_and : OP.v128_or);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (op === "simd_fmul" || op === "simd_fadd" || op === "simd_fsub") {
    b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
    b.u8(OP.local_get); b.uleb(L.v[insn.rm]);
    emitSimd(b, op === "simd_fmul" ? OP.f64x2_mul : op === "simd_fadd" ? OP.f64x2_add : OP.f64x2_sub);
    b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    return;
  }
  if (op === "simd_umaxv") {
    // umaxv bD, vN.16b -> if we are in whole-fn+ and next insns are fmov w, sD; cbz w,
    // v128.any_true(vN) produces exact 0 vs non-zero in lane 0!
    // Otherwise compute exact horizontal max across all 16 bytes.
    if (ctx.mode !== "bb-emu" && ctx.umaxvAnyTrueSet.has(insn.idx)) {
      emitSimd(b, OP.v128_const);
      for (let i = 0; i < 16; i++) b.u8(0);
      b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
      emitSimd(b, OP.v128_any_true);
      emitSimd(b, OP.i32x4_replace_lane); b.u8(0);
      b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    } else {
      // Exact 4-step horizontal reduction using i8x16.shuffle + i8x16.max_u
      b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
      b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
      const shifts = [8, 4, 2, 1];
      for (const s of shifts) {
        b.u8(OP.local_get); b.uleb(L.v[insn.rd]);
        b.u8(OP.local_get); b.uleb(L.v[insn.rd]);
        b.u8(OP.local_get); b.uleb(L.v[insn.rd]);
        emitSimd(b, OP.i8x16_shuffle);
        for (let i = 0; i < 16; i++) b.u8((i + s) & 15);
        emitSimd(b, OP.i8x16_max_u);
        b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
      }
      // Zero upper 15 bytes (exact ARMv8 UMAXV bD semantics)
      b.u8(OP.local_get); b.uleb(L.v[insn.rd]);
      emitSimd(b, OP.i8x16_extract_lane_u); b.u8(0);
      b.u8(OP.local_set); b.uleb(L.itmp0);
      emitSimd(b, OP.v128_const);
      for (let i = 0; i < 16; i++) b.u8(0);
      b.u8(OP.local_get); b.uleb(L.itmp0);
      emitSimd(b, OP.i32x4_replace_lane); b.u8(0);
      b.u8(OP.local_set); b.uleb(L.v[insn.rd]);
    }
    return;
  }
  if (op === "simd_umov") {
    b.u8(OP.local_get); b.uleb(L.v[insn.rn]);
    if (insn.vec.elemBytes === 1) {
      emitSimd(b, OP.i8x16_extract_lane_u); b.u8(insn.vec.lane);
      setGpr32(b, L, insn.rd);
    } else if (insn.vec.elemBytes === 4) {
      emitSimd(b, OP.i32x4_extract_lane); b.u8(insn.vec.lane);
      setGpr32(b, L, insn.rd);
    } else {
      emitSimd(b, OP.i64x2_extract_lane); b.u8(insn.vec.lane);
      setGpr(b, L, insn.rd);
    }
    return;
  }

  // ---- Direct Function Call (BL) ----
  if (op === "bl") {
    const callee = ctx.calleeMap.get(insn.target);
    if (!callee) {
      throw new Error(`Unresolved BL target 0x${insn.target.toString(16)} at 0x${insn.pc.toString(16)}`);
    }
    if (callee.kind === "math_f64") {
      // External math import (cos/sin: (param f64) (result f64))
      if (ctx.mode === "bb-emu" || ctx.mode === "whole-fn") {
        // Memory-passing ABI: spill d0 to kw_regs, reload, call, spill result!
        b.u8(OP.local_get); b.uleb(L.regsPtr);
        b.u8(OP.local_get); b.uleb(L.d[0]);
        b.u8(OP.f64_store); emitMemArg(b, 3, KW_REGS_V_OFF, 0);
        b.u8(OP.local_get); b.uleb(L.regsPtr);
        b.u8(OP.f64_load); emitMemArg(b, 3, KW_REGS_V_OFF, 0);
        b.u8(OP.call); b.uleb(callee.wasmFuncIdx);
        b.u8(OP.local_set); b.uleb(L.d[0]);
        b.u8(OP.local_get); b.uleb(L.regsPtr);
        b.u8(OP.local_get); b.uleb(L.d[0]);
        b.u8(OP.f64_store); emitMemArg(b, 3, KW_REGS_V_OFF, 0);
      } else {
        // Register-passing ABI: direct native Wasm call with f64 param/result!
        b.u8(OP.local_get); b.uleb(L.d[0]);
        b.u8(OP.call); b.uleb(callee.wasmFuncIdx);
        b.u8(OP.local_set); b.uleb(L.d[0]);
      }
      return;
    }
    // Internal AOT function call!
    if (L.regABI) {
      // Breakthrough #2: Register-Passing ABI + Native Wasm `call` (Apple M5 hardware RAS!)
      for (let r = 0; r < 8; r++) getGpr(b, L, r);
      getGpr(b, L, 31, true); // sp
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      b.u8(OP.local_get); b.uleb(L.permBase);
      b.u8(OP.call); b.uleb(callee.wasmFuncIdx);
      setGpr(b, L, 0); // x0 = return value!
    } else {
      // Memory-passing ABI (spill x0..x30 + sp to kw_regs, call(regsPtr, permBase), reload!)
      emitStoreKwRegs(b, L, 0xffffffff, false, false);
      b.u8(OP.local_get); b.uleb(L.regsPtr);
      b.u8(OP.local_get); b.uleb(L.permBase);
      b.u8(OP.call); b.uleb(callee.wasmFuncIdx);
      emitLoadKwRegs(b, L, 0xffffffff, false, false);
    }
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

// Emit a complete Wasm function body for an analyzed AArch64 function
function emitFunctionBody(analysis, mode, calleeMap) {
  const regABI = mode === "whole-fn-abi" || mode === "whole-fn-hoist";
  const enableHoist = mode === "whole-fn-hoist";
  const useStructuredLoops = mode !== "bb-emu";
  const L = makeLocalMap(regABI);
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

  const ctx = { mode, insnByIdx, calleeMap, umaxvAnyTrueSet };

  // Build map of single-block self-loops & tight 2-block loops for native Wasm loop lowering!
  const selfLoopByHeader = new Map();
  const twoBlockLoopByHeader = new Map(); // header -> { loop, latch }
  const mergedLatchSet = new Set();

  if (useStructuredLoops) {
    for (const loop of analysis.loops) {
      if (loop.body.length === 1) {
        selfLoopByHeader.set(loop.header, loop);
      } else if (loop.body.length === 2 && loop.latches.length === 1) {
        // Check if tight 2-block loop where latch ONLY falls through to header (or exits)
        const h = loop.header;
        const l = loop.latches[0];
        const lBb = analysis.blocks[l];
        const hBb = analysis.blocks[h];
        const lLast = lBb.insns[lBb.insns.length - 1];
        const hLast = hBb.insns[hBb.insns.length - 1];
        const hExit = hBb.succs.find((s) => s !== l);
        const lExit = lBb.succs.find((s) => s !== h);
        // Pattern in simd_memcmp: BB2 (header: ldr q0/q1, eor, umaxv, cbz -> BB1) <-> BB1 (latch: add #16, cmp, b.hs exit -> falls to BB2)
        if (
          hBb.succs.includes(l) && lBb.succs.includes(h) &&
          hBb.succs.length <= 2 && lBb.succs.length <= 2 &&
          lBb.preds.length === 1 && lBb.preds[0] === h &&
          (hLast.flow === "cbz" || hLast.flow === "bcond") &&
          (lLast.flow === "bcond" || lLast.flow === "cbz")
        ) {
          twoBlockLoopByHeader.set(h, { loop, latch: l, hExit, lExit });
          mergedLatchSet.add(l);
        }
      }
    }
  }

  // Also detect simd_memcmp's 2-block hot loop even when the natural loop includes cold mismatch BBs!
  // Pattern: BB_H has 2 succs (latch BB_L + cold exit), BB_L has succs {BB_H, loop_exit}.
  // If BB_L has other preds (e.g. from cold mismatch), keep BB_L in dispatcher instead of deleting it!
  if (useStructuredLoops) {
    for (const loop of analysis.loops) {
      if (selfLoopByHeader.has(loop.header) || twoBlockLoopByHeader.has(loop.header)) continue;
      const h = loop.header;
      const hBb = analysis.blocks[h];
      if (hBb.succs.length !== 2) continue;
      for (const candL of hBb.succs) {
        if (candL === h) continue;
        const lBb = analysis.blocks[candL];
        if (lBb.succs.includes(h) && lBb.succs.length <= 2) {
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

  // Precompute used GPR bitmask per BB for bb-emu reload/spill
  const bbUsedMask = analysis.blocks.map((bb) => {
    let m = 0;
    for (const insn of bb.insns) {
      for (const r of insnUseGprs(insn)) m |= 1 << r;
    }
    return m >>> 0;
  });
  const bbDefMask = analysis.blocks.map((bb) => {
    let m = 0;
    for (const insn of bb.insns) {
      for (const r of insnDefGprs(insn)) m |= 1 << r;
    }
    return m >>> 0;
  });

  // Prologue: in memABI (bb-emu / whole-fn), load all GPRs + SP from kw_regs once on entry
  if (!regABI) {
    emitLoadKwRegs(b, L, 0xffffffff, analysis.abi.usesFpRegs, analysis.abi.usesVecRegs);
  }

  const blocks = analysis.blocks;
  const n = blocks.length;

  const emitRet = () => {
    if (regABI) {
      getGpr(b, L, 0);
      b.u8(OP.ret);
    } else {
      emitStoreKwRegs(b, L, 0xffffffff, analysis.abi.usesFpRegs, analysis.abi.usesVecRegs);
      b.u8(OP.ret);
    }
  };

  // Check if the entire CFG is an acyclic DAG (0 loops) -> Kahn's topological sort!
  // Emits nested `block`s in topological order with ZERO `br_table` and ZERO `$bb` state!
  let topoOrder = null;
  if (useStructuredLoops && n > 1 && analysis.loops.length === 0) {
    // Build reachable subgraph from BB 0 and compute topological order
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
    if (order.length === reachCount) {
      topoOrder = order;
    }
  }

  if (topoOrder) {
    const m = topoOrder.length;
    const topoPos = new Map();
    for (let p = 0; p < m; p++) topoPos.set(topoOrder[p], p);
    // Open nested blocks $L_{m-1} .. $L_1:
    // While inside topo position p, target position q (q > p) is at branch depth (q - p - 1)!
    for (let p = 1; p < m; p++) {
      b.u8(OP.block); b.u8(VOID);
    }
    for (let p = 0; p < m; p++) {
      if (p > 0) b.u8(OP.end); // closes block $L_p -> start of BB topoOrder[p]!
      const origId = topoOrder[p];
      const bb = blocks[origId];
      const fallOrigId = origId + 1 < n ? origId + 1 : -1;
      const last = bb.insns[bb.insns.length - 1];
      const hasTerminator =
        last && (last.flow === "b" || last.flow === "bcond" || last.flow === "cbz" || last.flow === "tbz" || last.flow === "ret");
      const bodyEnd = hasTerminator ? bb.insns.length - 1 : bb.insns.length;
      for (let k = 0; k < bodyEnd; k++) {
        emitInsn(b, L, bb.insns[k], ctx, false);
      }
      const emitJumpToOrig = (targetOrigId) => {
        if (targetOrigId < 0 || !topoPos.has(targetOrigId)) {
          emitRet();
          return;
        }
        const q = topoPos.get(targetOrigId);
        if (q > p + 1) {
          b.u8(OP.br); b.uleb(q - p - 1);
        }
        // if q === p + 1, falls straight through!
      };
      if (!hasTerminator) {
        emitJumpToOrig(fallOrigId);
      } else if (last.flow === "ret") {
        emitRet();
      } else if (last.flow === "b") {
        const tBb = analysis.bbByPc.get(last.target);
        if (tBb) emitJumpToOrig(tBb.id);
        else b.u8(OP.unreachable);
      } else {
        // Conditional branch: bcond / cbz / tbz -> direct Wasm `br_if`!
        const tBb = analysis.bbByPc.get(last.target);
        const tPos = tBb && topoPos.has(tBb.id) ? topoPos.get(tBb.id) : -1;
        const fPos = fallOrigId >= 0 && topoPos.has(fallOrigId) ? topoPos.get(fallOrigId) : -1;
        emitBranchCond(b, L, last, ctx);
        if (tPos > p + 1 && fPos === p + 1) {
          // Optimal: taken jumps directly via `br_if`, not-taken falls straight through!
          b.u8(OP.br_if); b.uleb(tPos - p - 1);
        } else if (fPos > p + 1 && tPos === p + 1) {
          // Inverted: not-taken jumps via `br_if`, taken falls straight through!
          b.u8(OP.i32_eqz);
          b.u8(OP.br_if); b.uleb(fPos - p - 1);
        } else {
          // General forward targets
          b.u8(OP.if_); b.u8(VOID);
          if (tBb) emitJumpToOrig(tBb.id); else b.u8(OP.unreachable);
          b.u8(OP.else_);
          emitJumpToOrig(fallOrigId);
          b.u8(OP.end);
        }
      }
    }
    if (regABI) {
      b.u8(OP.i64_const); b.sleb64(0);
    }
    b.u8(OP.end); // end function

    const body = new ByteBuf();
    body.uleb(L.localDecls.length);
    for (const [cnt, ty] of L.localDecls) {
      body.uleb(cnt);
      body.u8(ty);
    }
    body.raw(b.bytes);
    return body;
  }

  // Initialize bb = 0
  b.u8(OP.i32_const); b.sleb32(0);
  b.u8(OP.local_set); b.uleb(L.bb);

  // Emit CFG dispatcher:
  // loop $disp (depth n + 1 inside innermost block)
  //   block $b_{n-1} ... block $b_0 { local.get $bb; br_table 0 1 ... n-1 0 }
  //   <bb 0 code -> sets $bb and br $disp>
  //   end $b_0
  //   ...
  // end $disp
  b.u8(OP.loop); b.u8(VOID); // depth = (n - i) from block i body!
  for (let i = 0; i < n; i++) {
    b.u8(OP.block); b.u8(VOID);
  }
  b.u8(OP.local_get); b.uleb(L.bb);
  b.u8(OP.br_table);
  b.uleb(n);
  for (let i = 0; i < n; i++) b.uleb(i);
  b.uleb(0); // default

  for (let i = 0; i < n; i++) {
    b.u8(OP.end); // closes block $b_i -> now executing BB i!
    // Depth of outer $disp loop from here: (n - 1 - i) blocks still open + 1 for loop = (n - 1 - i)
    const dispDepth = n - 1 - i;
    const bb = blocks[i];

    // Skip merged latch blocks (they execute inside their header's native Wasm loop!)
    if (mergedLatchSet.has(i)) {
      b.u8(OP.unreachable);
      continue;
    }

    // ---- Fast-Path A: Native Structured Single-Block Loop (with optional hoisted hw_perm[]!) ----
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
        b.u8(OP.end); // end inner loop
      };

      if (enableHoist && loop.hoistedRanges.length > 0 && loop.tripCount) {
        // Breakthrough #3: Hoist hw_perm[] check outside the loop!
        emitLoopPreheaderHoistCheck(b, L, loop);
        b.u8(OP.local_get); b.uleb(L.hoistOk);
        b.u8(OP.if_); b.u8(VOID);
        emitInnerLoopBody(true);  // ZERO per-load hw_perm[] checks!
        b.u8(OP.else_);
        emitInnerLoopBody(false); // Exact fault-preserving fallback!
        b.u8(OP.end);
      } else {
        emitInnerLoopBody(false);
      }

      if (exitId >= 0) {
        b.u8(OP.i32_const); b.sleb32(exitId);
        b.u8(OP.local_set); b.uleb(L.bb);
        b.u8(OP.br); b.uleb(dispDepth);
      } else {
        emitRet();
      }
      continue;
    }

    // ---- Fast-Path B: Native Structured 2-Block Hot Loop (e.g. simd_memcmp BB2 <-> BB1!) ----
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
        b.u8(OP.block); b.u8(VOID); // break-out target (depth 1 inside loop)
        b.u8(OP.loop); b.u8(VOID);  // continue target (depth 0 inside loop)
        // Header instructions
        for (let k = 0; k < hBb.insns.length - 1; k++) {
          emitInsn(b, L, hBb.insns[k], ctx, unchecked && Boolean(hBb.insns[k].hoistablePerm));
        }
        // Header branch: if NOT going to latch, exit to info.hExit!
        emitBranchCond(b, L, hLast, ctx);
        if (hTakenIsLatch) b.u8(OP.i32_eqz); // branch if exiting
        b.u8(OP.if_); b.u8(VOID);
        b.u8(OP.i32_const); b.sleb32(info.hExit);
        b.u8(OP.local_set); b.uleb(L.bb);
        b.u8(OP.br); b.uleb(2); // break outer block
        b.u8(OP.end);

        // Latch instructions
        for (let k = 0; k < lBb.insns.length - 1; k++) {
          emitInsn(b, L, lBb.insns[k], ctx, unchecked && Boolean(lBb.insns[k].hoistablePerm));
        }
        // Latch branch: if going back to header, br_if 0! Else exit to info.lExit!
        emitBranchCond(b, L, lLast, ctx);
        if (!lTakenIsHeader) b.u8(OP.i32_eqz);
        b.u8(OP.br_if); b.uleb(0); // continue loop!
        b.u8(OP.i32_const); b.sleb32(info.lExit);
        b.u8(OP.local_set); b.uleb(L.bb);
        b.u8(OP.end); // end loop
        b.u8(OP.end); // end block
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
      continue;
    }

    // ---- General Basic Block ----
    if (mode === "bb-emu") {
      // Simulate basic-block JIT reload from kw_regs on BB entry
      emitLoadKwRegs(b, L, bbUsedMask[i], false, false);
    }

    const last = bb.insns[bb.insns.length - 1];
    const hasTerminator =
      last && (last.flow === "b" || last.flow === "bcond" || last.flow === "cbz" || last.flow === "tbz" || last.flow === "ret");
    const bodyEnd = hasTerminator ? bb.insns.length - 1 : bb.insns.length;

    for (let k = 0; k < bodyEnd; k++) {
      emitInsn(b, L, bb.insns[k], ctx, false);
    }

    if (mode === "bb-emu") {
      // Simulate basic-block JIT spill to kw_regs on BB exit
      emitStoreKwRegs(b, L, bbDefMask[i], false, false);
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
    } else if (last.flow === "b") {
      const tBb = analysis.bbByPc.get(last.target);
      if (tBb) {
        b.u8(OP.i32_const); b.sleb32(tBb.id);
        b.u8(OP.local_set); b.uleb(L.bb);
        b.u8(OP.br); b.uleb(dispDepth);
      } else {
        // External tail call or unreachable cold path (e.g. arena_alloc OOM)
        b.u8(OP.unreachable);
      }
    } else {
      // Conditional branch: bcond / cbz / tbz
      const tBb = analysis.bbByPc.get(last.target);
      emitBranchCond(b, L, last, ctx);
      b.u8(OP.if_); b.u8(VOID);
      if (tBb) {
        b.u8(OP.i32_const); b.sleb32(tBb.id);
        b.u8(OP.local_set); b.uleb(L.bb);
      } else {
        b.u8(OP.unreachable);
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
  }

  b.u8(OP.end); // end outer $disp loop
  if (regABI) {
    b.u8(OP.i64_const); b.sleb64(0);
  }
  b.u8(OP.end); // end function

  // Encode full function body (locals + instructions)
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
 * @param {Array<{name:string, addr:number}>} [opts.stubImports] - External cold stub functions (e.g. exit/fwrite_unlocked)
 */
export function emitWasmModule({ analyses, mode, mathImports = [], stubImports = [] }) {
  const regABI = mode === "whole-fn-abi" || mode === "whole-fn-hoist";
  const mod = new ByteBuf();

  // Magic + version
  mod.raw([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);

  // Type section:
  //   type 0: lifted fn type
  //     regABI: (param i64*9 i32 i32) (result i64)
  //     memABI: (param i32 i32) (result)
  //   type 1: math f64->f64 (if mathImports.length > 0)
  const typeSec = new ByteBuf();
  const hasMath = mathImports.length > 0;
  typeSec.uleb(hasMath ? 2 : 1);
  // type 0
  typeSec.u8(0x60);
  if (regABI) {
    typeSec.uleb(11);
    for (let i = 0; i < 9; i++) typeSec.u8(I64);
    typeSec.u8(I32);
    typeSec.u8(I32);
    typeSec.uleb(1);
    typeSec.u8(I64);
  } else {
    typeSec.uleb(2);
    typeSec.u8(I32);
    typeSec.u8(I32);
    typeSec.uleb(0);
  }
  if (hasMath) {
    // type 1: (param f64) (result f64)
    typeSec.u8(0x60);
    typeSec.uleb(1); typeSec.u8(F64);
    typeSec.uleb(1); typeSec.u8(F64);
  }
  mod.section(1, typeSec);

  // Import section:
  //   0: env.memory   (memory32 min=20)
  //   1: env.guest_va (memory32 min=64, max=65536) -- compatible with 4 GiB aperture or smaller test mem
  //   2..: mathImports (env.<name>, func type 1)
  //   ..: stubImports (env.<name>, func type 0)
  const impSec = new ByteBuf();
  const impCount = 2 + mathImports.length + stubImports.length;
  impSec.uleb(impCount);
  // env.memory
  impSec.str("env"); impSec.str("memory");
  impSec.u8(0x02); impSec.u8(0x00); impSec.uleb(20);
  // env.guest_va
  impSec.str("env"); impSec.str("guest_va");
  impSec.u8(0x02); impSec.u8(0x00); impSec.uleb(16);

  const calleeMap = new Map();
  let nextFuncIdx = 0;

  for (const m of mathImports) {
    impSec.str("env"); impSec.str(m.name);
    impSec.u8(0x00); impSec.uleb(1);
    calleeMap.set(m.addr, { kind: "math_f64", wasmFuncIdx: nextFuncIdx++ });
  }
  for (const s of stubImports) {
    impSec.str("env"); impSec.str(s.name);
    impSec.u8(0x00); impSec.uleb(0);
    calleeMap.set(s.addr, { kind: "aot_fn", wasmFuncIdx: nextFuncIdx++ });
  }
  mod.section(2, impSec);

  // Map internal lifted functions
  const funcIndices = [];
  for (const a of analyses) {
    const fidx = nextFuncIdx++;
    funcIndices.push(fidx);
    calleeMap.set(a.fn.addr, { kind: "aot_fn", wasmFuncIdx: fidx });
  }

  // Function section
  const fnSec = new ByteBuf();
  fnSec.uleb(analyses.length);
  for (let i = 0; i < analyses.length; i++) fnSec.uleb(0);
  mod.section(3, fnSec);

  // Export section
  const expSec = new ByteBuf();
  expSec.uleb(analyses.length);
  for (let i = 0; i < analyses.length; i++) {
    expSec.str(analyses[i].fn.name);
    expSec.u8(0x00); // func
    expSec.uleb(funcIndices[i]);
  }
  mod.section(7, expSec);

  // Code section
  const codeSec = new ByteBuf();
  codeSec.uleb(analyses.length);
  for (const a of analyses) {
    const body = emitFunctionBody(a, mode, calleeMap);
    codeSec.uleb(body.bytes.length);
    codeSec.raw(body.bytes);
  }
  mod.section(10, codeSec);

  return mod.toUint8Array();
}
