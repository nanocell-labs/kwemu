// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//
// 128-bit Wasm3 SIMD & Bulk-Memory Libc Intrinsics for Whole-ELF AArch64 AOT.
//
// Detects hot libc memory/string routines by:
//   1. Standard ELF symbol name (`memcpy`, `memmove`, `memset`, `memcmp`, `memchr`,
//      `strlen`, `strnlen`, `strcmp`, `strncmp`, `__memcpy`, `__memmove`, `__memset`)
//   2. Branch-masked AArch64 machine-code SHA-256 fingerprints (for stripped ELFs!)
//
// Replaces their lifted bodies with hand-tuned, page-safe 128-bit Wasm3 SIMD +
// `memory.copy` / `memory.fill` implementations operating directly on `memory 1`
// with exact AAPCS64 return semantics (and zero `hw_perm` / `kw_regs` traffic!).

import { createHash } from "node:crypto";

const I32 = 0x7f;
const I64 = 0x7e;
const V128 = 0x7b;
const VOID = 0x40;

const OP = {
  block: 0x02,
  loop: 0x03,
  if_: 0x04,
  else_: 0x05,
  end: 0x0b,
  br: 0x0c,
  br_if: 0x0d,
  ret: 0x0f,
  select: 0x1b,
  local_get: 0x20,
  local_set: 0x21,
  local_tee: 0x22,
  i32_load: 0x28,
  i64_load: 0x29,
  i32_load8_u: 0x2d,
  i32_load16_u: 0x2f,
  i32_store: 0x36,
  i64_store: 0x37,
  i32_store8: 0x3a,
  i32_store16: 0x3b,
  i32_const: 0x41,
  i64_const: 0x42,
  i32_eqz: 0x45,
  i32_eq: 0x46,
  i32_ne: 0x47,
  i32_lt_u: 0x49,
  i32_gt_u: 0x4b,
  i32_le_u: 0x4d,
  i32_ge_u: 0x4f,
  i64_eqz: 0x50,
  i64_gt_u: 0x56,
  i32_ctz: 0x68,
  i32_add: 0x6a,
  i32_sub: 0x6b,
  i32_and: 0x71,
  i32_or: 0x72,
  i32_shr_u: 0x76,
  i64_add: 0x7c,
  i64_mul: 0x7e,
  i32_wrap_i64: 0xa7,
  i64_extend_i32_u: 0xad,
  misc_prefix: 0xfc,
  memory_copy: 0x0a,
  memory_fill: 0x0b,
  simd_prefix: 0xfd,
  v128_load: 0x00,
  v128_store: 0x0b,
  v128_const: 0x0c,
  i8x16_splat: 0x0f,
  i8x16_eq: 0x23,
  i8x16_ne: 0x24,
  v128_or: 0x50,
  i8x16_bitmask: 0x64,
};

class Buf {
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
  memArg1(offset = 0) {
    this.uleb(0x40); // align=0 | multi-memory flag
    this.uleb(1); // memory 1 (guest_va)
    this.uleb(offset >>> 0);
  }
  simd(op) {
    this.u8(OP.simd_prefix);
    this.uleb(op);
  }
  zeroV128() {
    this.simd(OP.v128_const);
    for (let i = 0; i < 16; i++) this.u8(0);
  }
}

// Symbol name aliases -> canonical intrinsic kind
const SYMBOL_TO_INTRINSIC = {
  memcpy: "memcpy",
  __memcpy: "memcpy",
  memmove: "memmove",
  __memmove: "memmove",
  memset: "memset",
  __memset: "memset",
  memcmp: "memcmp",
  __memcmp: "memcmp",
  memchr: "memchr",
  __memchr: "memchr",
  strlen: "strlen",
  __strlen: "strlen",
  strnlen: "strnlen",
  __strnlen: "strnlen",
  strcmp: "strcmp",
  __strcmp: "strcmp",
  strncmp: "strncmp",
  __strncmp: "strncmp",
};

// Exact branch-masked SHA-256 (24 hex) fingerprints of musl AArch64 libc routines
// (allows 100% deterministic intrinsic recognition even on completely stripped ELFs!)
const FINGERPRINT_TO_INTRINSIC = {
  "3db76c246c44d88a3a66bf58": "memcpy",
  "d6c597aad605c0bb055dcb75": "memmove",
  "25aeec42e1958d33f94927b9": "memset",
  "650b9e2a42bddd40fb476a97": "memcmp",
  "2bd92dd154a8faf7c3925ddb": "memchr",
  "a51a555200200c57f359482c": "strlen",
  "782a9d7ffa6bc946b5df3ecd": "strnlen",
  "905ef4c6a2dd843d31d14dcf": "strcmp",
  "f459b0d095136be57e644a33": "strncmp",
};

// Intrinsic metadata: exact AAPCS64 live-in GPR bitmask (bits 0..7) and return count
export const INTRINSIC_ABI = {
  memcpy: { inGprMask: 0x07, returnsX1: false }, // (dst, src, n) -> dst
  memmove: { inGprMask: 0x07, returnsX1: false }, // (dst, src, n) -> dst
  memset: { inGprMask: 0x07, returnsX1: false }, // (dst, c, n) -> dst
  memcmp: { inGprMask: 0x07, returnsX1: false }, // (a, b, n) -> diff
  memchr: { inGprMask: 0x07, returnsX1: false }, // (s, c, n) -> ptr|0
  strlen: { inGprMask: 0x01, returnsX1: false }, // (s) -> len
  strnlen: { inGprMask: 0x03, returnsX1: false }, // (s, maxn) -> len
  strcmp: { inGprMask: 0x03, returnsX1: false }, // (a, b) -> diff
  strncmp: { inGprMask: 0x07, returnsX1: false }, // (a, b, n) -> diff
};

function branchMaskedSha256(bytes) {
  const out = Buffer.from(bytes);
  for (let i = 0; i + 4 <= out.length; i += 4) {
    const w = out.readUInt32LE(i);
    const top6 = w >>> 26;
    if (top6 === 0b100101 || top6 === 0b000101) {
      out.writeUInt32LE((w & 0xfc000000) >>> 0, i);
    }
  }
  return createHash("sha256").update(out).digest("hex").slice(0, 24);
}

/**
 * Identify whether an ELF function matches a supported 128-bit Wasm3 SIMD libc intrinsic.
 * Returns canonical name (e.g. `"memcpy"`, `"strlen"`) or `null`.
 */
export function detectLibcIntrinsic(elf, fn) {
  if (!fn || fn.size < 16 || fn.size > 2048) return null;
  if (fn.name && SYMBOL_TO_INTRINSIC[fn.name]) {
    // Sanity-check it isn't a PLT stub (16B)
    if (!fn.isPlt) return SYMBOL_TO_INTRINSIC[fn.name];
  }
  const bytes = elf.readVA(fn.addr, fn.size);
  if (!bytes) return null;
  const fp = branchMaskedSha256(bytes);
  return FINGERPRINT_TO_INTRINSIC[fp] || null;
}

function finalizeBody(localDecls, codeBuf) {
  const body = new Buf();
  body.uleb(localDecls.length);
  for (const [cnt, ty] of localDecls) {
    body.uleb(cnt);
    body.u8(ty);
  }
  body.raw(codeBuf.bytes);
  return body;
}

// ---- 1. memcpy / memmove(x0=dst, x1=src, x2=n) -> x0 ----
// Overlap-safe for ALL lengths (small <=64 loads all into locals before storing; >64 uses memory.copy 1 1).
function emitMemcpyBody() {
  // params: 0=dst(i64), 1=src(i64), 2=n(i64)
  // locals: 3=d(i32), 4=s(i32), 5=len(i32), 6=i0(i32), 7=i1(i32)
  //         8=q0(i64), 9=q1(i64)
  //         10=v0(v128), 11=v1(v128), 12=v2(v128), 13=v3(v128)
  const b = new Buf();
  const P_DST = 0, P_SRC = 1, P_N = 2;
  const D = 3, S = 4, LEN = 5, I0 = 6, I1 = 7;
  const Q0 = 8, Q1 = 9;
  const V0 = 10, V1 = 11, V2 = 12, V3 = 13;

  // if (n == 0) return dst
  b.u8(OP.local_get); b.uleb(P_N);
  b.u8(OP.i64_eqz);
  b.u8(OP.if_); b.u8(VOID);
  b.u8(OP.local_get); b.uleb(P_DST);
  b.u8(OP.ret);
  b.u8(OP.end);

  b.u8(OP.local_get); b.uleb(P_DST); b.u8(OP.i32_wrap_i64); b.u8(OP.local_set); b.uleb(D);
  b.u8(OP.local_get); b.uleb(P_SRC); b.u8(OP.i32_wrap_i64); b.u8(OP.local_set); b.uleb(S);
  b.u8(OP.local_get); b.uleb(P_N); b.u8(OP.i32_wrap_i64); b.u8(OP.local_tee); b.uleb(LEN);

  // if (len <= 16)
  b.u8(OP.i32_const); b.sleb32(16);
  b.u8(OP.i32_le_u);
  b.u8(OP.if_); b.u8(VOID);
    // if (len >= 8)
    b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_const); b.sleb32(8); b.u8(OP.i32_ge_u);
    b.u8(OP.if_); b.u8(VOID);
      b.u8(OP.local_get); b.uleb(S); b.u8(OP.i64_load); b.memArg1(0); b.u8(OP.local_set); b.uleb(Q0);
      b.u8(OP.local_get); b.uleb(S); b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_add);
      b.u8(OP.i32_const); b.sleb32(8); b.u8(OP.i32_sub);
      b.u8(OP.i64_load); b.memArg1(0); b.u8(OP.local_set); b.uleb(Q1);
      b.u8(OP.local_get); b.uleb(D); b.u8(OP.local_get); b.uleb(Q0); b.u8(OP.i64_store); b.memArg1(0);
      b.u8(OP.local_get); b.uleb(D); b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_add);
      b.u8(OP.i32_const); b.sleb32(8); b.u8(OP.i32_sub);
      b.u8(OP.local_get); b.uleb(Q1); b.u8(OP.i64_store); b.memArg1(0);
    b.u8(OP.else_);
      // if (len >= 4)
      b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_const); b.sleb32(4); b.u8(OP.i32_ge_u);
      b.u8(OP.if_); b.u8(VOID);
        b.u8(OP.local_get); b.uleb(S); b.u8(OP.i32_load); b.memArg1(0); b.u8(OP.local_set); b.uleb(I0);
        b.u8(OP.local_get); b.uleb(S); b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_add);
        b.u8(OP.i32_const); b.sleb32(4); b.u8(OP.i32_sub);
        b.u8(OP.i32_load); b.memArg1(0); b.u8(OP.local_set); b.uleb(I1);
        b.u8(OP.local_get); b.uleb(D); b.u8(OP.local_get); b.uleb(I0); b.u8(OP.i32_store); b.memArg1(0);
        b.u8(OP.local_get); b.uleb(D); b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_add);
        b.u8(OP.i32_const); b.sleb32(4); b.u8(OP.i32_sub);
        b.u8(OP.local_get); b.uleb(I1); b.u8(OP.i32_store); b.memArg1(0);
      b.u8(OP.else_);
        // if (len >= 2)
        b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_const); b.sleb32(2); b.u8(OP.i32_ge_u);
        b.u8(OP.if_); b.u8(VOID);
          b.u8(OP.local_get); b.uleb(S); b.u8(OP.i32_load16_u); b.memArg1(0); b.u8(OP.local_set); b.uleb(I0);
          b.u8(OP.local_get); b.uleb(S); b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_add);
          b.u8(OP.i32_const); b.sleb32(2); b.u8(OP.i32_sub);
          b.u8(OP.i32_load16_u); b.memArg1(0); b.u8(OP.local_set); b.uleb(I1);
          b.u8(OP.local_get); b.uleb(D); b.u8(OP.local_get); b.uleb(I0); b.u8(OP.i32_store16); b.memArg1(0);
          b.u8(OP.local_get); b.uleb(D); b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_add);
          b.u8(OP.i32_const); b.sleb32(2); b.u8(OP.i32_sub);
          b.u8(OP.local_get); b.uleb(I1); b.u8(OP.i32_store16); b.memArg1(0);
        b.u8(OP.else_);
          // len == 1
          b.u8(OP.local_get); b.uleb(D);
          b.u8(OP.local_get); b.uleb(S); b.u8(OP.i32_load8_u); b.memArg1(0);
          b.u8(OP.i32_store8); b.memArg1(0);
        b.u8(OP.end);
      b.u8(OP.end);
    b.u8(OP.end);
    b.u8(OP.local_get); b.uleb(P_DST); b.u8(OP.ret);
  b.u8(OP.end);

  // if (len <= 32)
  b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_const); b.sleb32(32); b.u8(OP.i32_le_u);
  b.u8(OP.if_); b.u8(VOID);
    b.u8(OP.local_get); b.uleb(S); b.simd(OP.v128_load); b.memArg1(0); b.u8(OP.local_set); b.uleb(V0);
    b.u8(OP.local_get); b.uleb(S); b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_add);
    b.u8(OP.i32_const); b.sleb32(16); b.u8(OP.i32_sub);
    b.simd(OP.v128_load); b.memArg1(0); b.u8(OP.local_set); b.uleb(V1);
    b.u8(OP.local_get); b.uleb(D); b.u8(OP.local_get); b.uleb(V0); b.simd(OP.v128_store); b.memArg1(0);
    b.u8(OP.local_get); b.uleb(D); b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_add);
    b.u8(OP.i32_const); b.sleb32(16); b.u8(OP.i32_sub);
    b.u8(OP.local_get); b.uleb(V1); b.simd(OP.v128_store); b.memArg1(0);
    b.u8(OP.local_get); b.uleb(P_DST); b.u8(OP.ret);
  b.u8(OP.end);

  // if (len <= 64)
  b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_const); b.sleb32(64); b.u8(OP.i32_le_u);
  b.u8(OP.if_); b.u8(VOID);
    b.u8(OP.local_get); b.uleb(S); b.simd(OP.v128_load); b.memArg1(0); b.u8(OP.local_set); b.uleb(V0);
    b.u8(OP.local_get); b.uleb(S); b.simd(OP.v128_load); b.memArg1(16); b.u8(OP.local_set); b.uleb(V1);
    b.u8(OP.local_get); b.uleb(S); b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_add);
    b.u8(OP.i32_const); b.sleb32(32); b.u8(OP.i32_sub);
    b.u8(OP.local_tee); b.uleb(I0);
    b.simd(OP.v128_load); b.memArg1(0); b.u8(OP.local_set); b.uleb(V2);
    b.u8(OP.local_get); b.uleb(I0); b.simd(OP.v128_load); b.memArg1(16); b.u8(OP.local_set); b.uleb(V3);

    b.u8(OP.local_get); b.uleb(D); b.u8(OP.local_get); b.uleb(V0); b.simd(OP.v128_store); b.memArg1(0);
    b.u8(OP.local_get); b.uleb(D); b.u8(OP.local_get); b.uleb(V1); b.simd(OP.v128_store); b.memArg1(16);
    b.u8(OP.local_get); b.uleb(D); b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_add);
    b.u8(OP.i32_const); b.sleb32(32); b.u8(OP.i32_sub);
    b.u8(OP.local_tee); b.uleb(I1);
    b.u8(OP.local_get); b.uleb(V2); b.simd(OP.v128_store); b.memArg1(0);
    b.u8(OP.local_get); b.uleb(I1); b.u8(OP.local_get); b.uleb(V3); b.simd(OP.v128_store); b.memArg1(16);
    b.u8(OP.local_get); b.uleb(P_DST); b.u8(OP.ret);
  b.u8(OP.end);

  // len > 64: native bulk-memory memory.copy 1 1 (exact memmove semantics on Apple M5 SIMD)
  b.u8(OP.local_get); b.uleb(D);
  b.u8(OP.local_get); b.uleb(S);
  b.u8(OP.local_get); b.uleb(LEN);
  b.u8(OP.misc_prefix); b.uleb(OP.memory_copy); b.uleb(1); b.uleb(1);

  b.u8(OP.local_get); b.uleb(P_DST);
  b.u8(OP.end);

  return finalizeBody([[5, I32], [2, I64], [4, V128]], b);
}

// ---- 2. memset(x0=dst, x1=c, x2=n) -> x0 ----
function emitMemsetBody() {
  // params: 0=dst(i64), 1=c(i64), 2=n(i64)
  // locals: 3=d(i32), 4=c8(i32), 5=len(i32), 6=i0(i32), 7=q0(i64), 8=v0(v128)
  const b = new Buf();
  const P_DST = 0, P_C = 1, P_N = 2;
  const D = 3, C8 = 4, LEN = 5, I0 = 6, Q0 = 7, V0 = 8;

  b.u8(OP.local_get); b.uleb(P_N); b.u8(OP.i64_eqz);
  b.u8(OP.if_); b.u8(VOID);
  b.u8(OP.local_get); b.uleb(P_DST); b.u8(OP.ret);
  b.u8(OP.end);

  b.u8(OP.local_get); b.uleb(P_DST); b.u8(OP.i32_wrap_i64); b.u8(OP.local_set); b.uleb(D);
  b.u8(OP.local_get); b.uleb(P_C); b.u8(OP.i32_wrap_i64); b.u8(OP.i32_const); b.sleb32(0xff); b.u8(OP.i32_and);
  b.u8(OP.local_set); b.uleb(C8);
  b.u8(OP.local_get); b.uleb(P_N); b.u8(OP.i32_wrap_i64); b.u8(OP.local_tee); b.uleb(LEN);

  // if (len <= 64)
  b.u8(OP.i32_const); b.sleb32(64); b.u8(OP.i32_le_u);
  b.u8(OP.if_); b.u8(VOID);
    // if (len >= 16)
    b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_const); b.sleb32(16); b.u8(OP.i32_ge_u);
    b.u8(OP.if_); b.u8(VOID);
      b.u8(OP.local_get); b.uleb(C8); b.simd(OP.i8x16_splat); b.u8(OP.local_set); b.uleb(V0);
      b.u8(OP.local_get); b.uleb(D); b.u8(OP.local_get); b.uleb(V0); b.simd(OP.v128_store); b.memArg1(0);
      b.u8(OP.local_get); b.uleb(D); b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_add);
      b.u8(OP.i32_const); b.sleb32(16); b.u8(OP.i32_sub);
      b.u8(OP.local_get); b.uleb(V0); b.simd(OP.v128_store); b.memArg1(0);
      b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_const); b.sleb32(32); b.u8(OP.i32_gt_u);
      b.u8(OP.if_); b.u8(VOID);
        b.u8(OP.local_get); b.uleb(D); b.u8(OP.local_get); b.uleb(V0); b.simd(OP.v128_store); b.memArg1(16);
        b.u8(OP.local_get); b.uleb(D); b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_add);
        b.u8(OP.i32_const); b.sleb32(32); b.u8(OP.i32_sub);
        b.u8(OP.local_get); b.uleb(V0); b.simd(OP.v128_store); b.memArg1(0);
      b.u8(OP.end);
    b.u8(OP.else_);
      // len < 16
      b.u8(OP.local_get); b.uleb(C8); b.u8(OP.i64_extend_i32_u);
      b.u8(OP.i64_const); b.sleb64(0x0101010101010101n);
      b.u8(OP.i64_mul); b.u8(OP.local_set); b.uleb(Q0);
      b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_const); b.sleb32(8); b.u8(OP.i32_ge_u);
      b.u8(OP.if_); b.u8(VOID);
        b.u8(OP.local_get); b.uleb(D); b.u8(OP.local_get); b.uleb(Q0); b.u8(OP.i64_store); b.memArg1(0);
        b.u8(OP.local_get); b.uleb(D); b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_add);
        b.u8(OP.i32_const); b.sleb32(8); b.u8(OP.i32_sub);
        b.u8(OP.local_get); b.uleb(Q0); b.u8(OP.i64_store); b.memArg1(0);
      b.u8(OP.else_);
        b.u8(OP.local_get); b.uleb(Q0); b.u8(OP.i32_wrap_i64); b.u8(OP.local_set); b.uleb(I0);
        b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_const); b.sleb32(4); b.u8(OP.i32_ge_u);
        b.u8(OP.if_); b.u8(VOID);
          b.u8(OP.local_get); b.uleb(D); b.u8(OP.local_get); b.uleb(I0); b.u8(OP.i32_store); b.memArg1(0);
          b.u8(OP.local_get); b.uleb(D); b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_add);
          b.u8(OP.i32_const); b.sleb32(4); b.u8(OP.i32_sub);
          b.u8(OP.local_get); b.uleb(I0); b.u8(OP.i32_store); b.memArg1(0);
        b.u8(OP.else_);
          b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_const); b.sleb32(2); b.u8(OP.i32_ge_u);
          b.u8(OP.if_); b.u8(VOID);
            b.u8(OP.local_get); b.uleb(D); b.u8(OP.local_get); b.uleb(I0); b.u8(OP.i32_store16); b.memArg1(0);
            b.u8(OP.local_get); b.uleb(D); b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_add);
            b.u8(OP.i32_const); b.sleb32(2); b.u8(OP.i32_sub);
            b.u8(OP.local_get); b.uleb(I0); b.u8(OP.i32_store16); b.memArg1(0);
          b.u8(OP.else_);
            b.u8(OP.local_get); b.uleb(D); b.u8(OP.local_get); b.uleb(C8); b.u8(OP.i32_store8); b.memArg1(0);
          b.u8(OP.end);
        b.u8(OP.end);
      b.u8(OP.end);
    b.u8(OP.end);
    b.u8(OP.local_get); b.uleb(P_DST); b.u8(OP.ret);
  b.u8(OP.end);

  // len > 64: native memory.fill 1
  b.u8(OP.local_get); b.uleb(D);
  b.u8(OP.local_get); b.uleb(C8);
  b.u8(OP.local_get); b.uleb(LEN);
  b.u8(OP.misc_prefix); b.uleb(OP.memory_fill); b.uleb(1);

  b.u8(OP.local_get); b.uleb(P_DST);
  b.u8(OP.end);

  return finalizeBody([[4, I32], [1, I64], [1, V128]], b);
}

// ---- 3. strlen(x0=s) -> i64 ----
// Page-safe 16B-aligned 128-bit SIMD NUL scanner (`i8x16.eq(v, 0)` + `i8x16.bitmask` + `i32.ctz`).
function emitStrlenBody() {
  // params: 0=s(i64)
  // locals: 1=start(i32), 2=p(i32), 3=mask(i32), 4=zero(v128)
  const b = new Buf();
  const P_S = 0, START = 1, P = 2, MASK = 3, ZERO = 4;

  b.zeroV128(); b.u8(OP.local_set); b.uleb(ZERO);
  b.u8(OP.local_get); b.uleb(P_S); b.u8(OP.i32_wrap_i64); b.u8(OP.local_tee); b.uleb(START);
  b.u8(OP.i32_const); b.sleb32(-16); b.u8(OP.i32_and); b.u8(OP.local_tee); b.uleb(P);
  b.simd(OP.v128_load); b.memArg1(0);
  b.u8(OP.local_get); b.uleb(ZERO);
  b.simd(OP.i8x16_eq);
  b.simd(OP.i8x16_bitmask);
  b.u8(OP.local_get); b.uleb(START); b.u8(OP.i32_const); b.sleb32(15); b.u8(OP.i32_and);
  b.u8(OP.i32_shr_u);
  b.u8(OP.local_tee); b.uleb(MASK);
  b.u8(OP.if_); b.u8(VOID);
    b.u8(OP.local_get); b.uleb(MASK); b.u8(OP.i32_ctz);
    b.u8(OP.i64_extend_i32_u); b.u8(OP.ret);
  b.u8(OP.end);

  b.u8(OP.loop); b.u8(VOID);
    b.u8(OP.local_get); b.uleb(P); b.u8(OP.i32_const); b.sleb32(16); b.u8(OP.i32_add);
    b.u8(OP.local_tee); b.uleb(P);
    b.simd(OP.v128_load); b.memArg1(0);
    b.u8(OP.local_get); b.uleb(ZERO);
    b.simd(OP.i8x16_eq);
    b.simd(OP.i8x16_bitmask);
    b.u8(OP.local_tee); b.uleb(MASK);
    b.u8(OP.i32_eqz);
    b.u8(OP.br_if); b.uleb(0);
  b.u8(OP.end);

  b.u8(OP.local_get); b.uleb(P);
  b.u8(OP.local_get); b.uleb(START);
  b.u8(OP.i32_sub);
  b.u8(OP.local_get); b.uleb(MASK); b.u8(OP.i32_ctz);
  b.u8(OP.i32_add);
  b.u8(OP.i64_extend_i32_u);
  b.u8(OP.end);

  return finalizeBody([[3, I32], [1, V128]], b);
}

// ---- 4. strnlen(x0=s, x1=maxn) -> i64 ----
function emitStrnlenBody() {
  // params: 0=s(i64), 1=maxn(i64)
  // locals: 2=start(i32), 3=p(i32), 4=mask(i32), 5=lim(i32), 6=scanned(i32), 7=found(i32), 8=zero(v128)
  const b = new Buf();
  const P_S = 0, P_N = 1, START = 2, P = 3, MASK = 4, LIM = 5, SCANNED = 6, FOUND = 7, ZERO = 8;

  b.u8(OP.local_get); b.uleb(P_N); b.u8(OP.i64_eqz);
  b.u8(OP.if_); b.u8(VOID);
  b.u8(OP.i64_const); b.sleb64(0); b.u8(OP.ret);
  b.u8(OP.end);

  // Clamp limit to 0x7fff_ffff (guest VA space is 256 MiB)
  b.u8(OP.local_get); b.uleb(P_N); b.u8(OP.i64_const); b.sleb64(0x7fffffff); b.u8(OP.i64_gt_u);
  b.u8(OP.if_); b.u8(I32);
    b.u8(OP.i32_const); b.sleb32(0x7fffffff);
  b.u8(OP.else_);
    b.u8(OP.local_get); b.uleb(P_N); b.u8(OP.i32_wrap_i64);
  b.u8(OP.end);
  b.u8(OP.local_set); b.uleb(LIM);

  b.zeroV128(); b.u8(OP.local_set); b.uleb(ZERO);
  b.u8(OP.local_get); b.uleb(P_S); b.u8(OP.i32_wrap_i64); b.u8(OP.local_tee); b.uleb(START);
  b.u8(OP.i32_const); b.sleb32(-16); b.u8(OP.i32_and); b.u8(OP.local_tee); b.uleb(P);
  b.simd(OP.v128_load); b.memArg1(0);
  b.u8(OP.local_get); b.uleb(ZERO);
  b.simd(OP.i8x16_eq);
  b.simd(OP.i8x16_bitmask);
  b.u8(OP.local_get); b.uleb(START); b.u8(OP.i32_const); b.sleb32(15); b.u8(OP.i32_and);
  b.u8(OP.i32_shr_u);
  b.u8(OP.local_tee); b.uleb(MASK);
  b.u8(OP.if_); b.u8(VOID);
    b.u8(OP.local_get); b.uleb(MASK); b.u8(OP.i32_ctz); b.u8(OP.local_tee); b.uleb(FOUND);
    b.u8(OP.local_get); b.uleb(LIM);
    b.u8(OP.local_get); b.uleb(FOUND); b.u8(OP.local_get); b.uleb(LIM); b.u8(OP.i32_lt_u);
    b.u8(OP.select);
    b.u8(OP.i64_extend_i32_u); b.u8(OP.ret);
  b.u8(OP.end);

  // scanned = 16 - (start & 15)
  b.u8(OP.i32_const); b.sleb32(16);
  b.u8(OP.local_get); b.uleb(START); b.u8(OP.i32_const); b.sleb32(15); b.u8(OP.i32_and);
  b.u8(OP.i32_sub);
  b.u8(OP.local_set); b.uleb(SCANNED);

  b.u8(OP.block); b.u8(VOID);
  b.u8(OP.loop); b.u8(VOID);
    b.u8(OP.local_get); b.uleb(SCANNED); b.u8(OP.local_get); b.uleb(LIM); b.u8(OP.i32_ge_u);
    b.u8(OP.br_if); b.uleb(1);
    b.u8(OP.local_get); b.uleb(P); b.u8(OP.i32_const); b.sleb32(16); b.u8(OP.i32_add);
    b.u8(OP.local_tee); b.uleb(P);
    b.simd(OP.v128_load); b.memArg1(0);
    b.u8(OP.local_get); b.uleb(ZERO);
    b.simd(OP.i8x16_eq);
    b.simd(OP.i8x16_bitmask);
    b.u8(OP.local_tee); b.uleb(MASK);
    b.u8(OP.if_); b.u8(VOID);
      b.u8(OP.local_get); b.uleb(SCANNED);
      b.u8(OP.local_get); b.uleb(MASK); b.u8(OP.i32_ctz);
      b.u8(OP.i32_add); b.u8(OP.local_tee); b.uleb(FOUND);
      b.u8(OP.local_get); b.uleb(LIM);
      b.u8(OP.local_get); b.uleb(FOUND); b.u8(OP.local_get); b.uleb(LIM); b.u8(OP.i32_lt_u);
      b.u8(OP.select);
      b.u8(OP.i64_extend_i32_u); b.u8(OP.ret);
    b.u8(OP.end);
    b.u8(OP.local_get); b.uleb(SCANNED); b.u8(OP.i32_const); b.sleb32(16); b.u8(OP.i32_add);
    b.u8(OP.local_set); b.uleb(SCANNED);
    b.u8(OP.br); b.uleb(0);
  b.u8(OP.end);
  b.u8(OP.end);

  b.u8(OP.local_get); b.uleb(LIM); b.u8(OP.i64_extend_i32_u);
  b.u8(OP.end);

  return finalizeBody([[6, I32], [1, V128]], b);
}

// ---- 5. memchr(x0=s, x1=c, x2=n) -> ptr|0 ----
function emitMemchrBody() {
  // params: 0=s(i64), 1=c(i64), 2=n(i64)
  // locals: 3=start(i32), 4=p(i32), 5=mask(i32), 6=lim(i32), 7=scanned(i32), 8=found(i32), 9=needle(v128)
  const b = new Buf();
  const P_S = 0, P_C = 1, P_N = 2;
  const START = 3, P = 4, MASK = 5, LIM = 6, SCANNED = 7, FOUND = 8, NEEDLE = 9;

  b.u8(OP.local_get); b.uleb(P_N); b.u8(OP.i64_eqz);
  b.u8(OP.if_); b.u8(VOID);
  b.u8(OP.i64_const); b.sleb64(0); b.u8(OP.ret);
  b.u8(OP.end);

  // Clamp limit to 0x7fff_ffff (guest VA space is 256 MiB)
  b.u8(OP.local_get); b.uleb(P_N); b.u8(OP.i64_const); b.sleb64(0x7fffffff); b.u8(OP.i64_gt_u);
  b.u8(OP.if_); b.u8(I32);
    b.u8(OP.i32_const); b.sleb32(0x7fffffff);
  b.u8(OP.else_);
    b.u8(OP.local_get); b.uleb(P_N); b.u8(OP.i32_wrap_i64);
  b.u8(OP.end);
  b.u8(OP.local_set); b.uleb(LIM);
  b.u8(OP.local_get); b.uleb(P_C); b.u8(OP.i32_wrap_i64); b.simd(OP.i8x16_splat); b.u8(OP.local_set); b.uleb(NEEDLE);

  b.u8(OP.local_get); b.uleb(P_S); b.u8(OP.i32_wrap_i64); b.u8(OP.local_tee); b.uleb(START);
  b.u8(OP.i32_const); b.sleb32(-16); b.u8(OP.i32_and); b.u8(OP.local_tee); b.uleb(P);
  b.simd(OP.v128_load); b.memArg1(0);
  b.u8(OP.local_get); b.uleb(NEEDLE);
  b.simd(OP.i8x16_eq);
  b.simd(OP.i8x16_bitmask);
  b.u8(OP.local_get); b.uleb(START); b.u8(OP.i32_const); b.sleb32(15); b.u8(OP.i32_and);
  b.u8(OP.i32_shr_u);
  b.u8(OP.local_tee); b.uleb(MASK);
  b.u8(OP.if_); b.u8(VOID);
    b.u8(OP.local_get); b.uleb(MASK); b.u8(OP.i32_ctz); b.u8(OP.local_tee); b.uleb(FOUND);
    b.u8(OP.local_get); b.uleb(LIM); b.u8(OP.i32_lt_u);
    b.u8(OP.if_); b.u8(VOID);
      b.u8(OP.local_get); b.uleb(P_S);
      b.u8(OP.local_get); b.uleb(FOUND); b.u8(OP.i64_extend_i32_u);
      b.u8(OP.i64_add); b.u8(OP.ret);
    b.u8(OP.end);
    b.u8(OP.i64_const); b.sleb64(0); b.u8(OP.ret);
  b.u8(OP.end);

  b.u8(OP.i32_const); b.sleb32(16);
  b.u8(OP.local_get); b.uleb(START); b.u8(OP.i32_const); b.sleb32(15); b.u8(OP.i32_and);
  b.u8(OP.i32_sub);
  b.u8(OP.local_set); b.uleb(SCANNED);

  b.u8(OP.block); b.u8(VOID);
  b.u8(OP.loop); b.u8(VOID);
    b.u8(OP.local_get); b.uleb(SCANNED); b.u8(OP.local_get); b.uleb(LIM); b.u8(OP.i32_ge_u);
    b.u8(OP.br_if); b.uleb(1);
    b.u8(OP.local_get); b.uleb(P); b.u8(OP.i32_const); b.sleb32(16); b.u8(OP.i32_add);
    b.u8(OP.local_tee); b.uleb(P);
    b.simd(OP.v128_load); b.memArg1(0);
    b.u8(OP.local_get); b.uleb(NEEDLE);
    b.simd(OP.i8x16_eq);
    b.simd(OP.i8x16_bitmask);
    b.u8(OP.local_tee); b.uleb(MASK);
    b.u8(OP.if_); b.u8(VOID);
      b.u8(OP.local_get); b.uleb(SCANNED);
      b.u8(OP.local_get); b.uleb(MASK); b.u8(OP.i32_ctz);
      b.u8(OP.i32_add); b.u8(OP.local_tee); b.uleb(FOUND);
      b.u8(OP.local_get); b.uleb(LIM); b.u8(OP.i32_lt_u);
      b.u8(OP.if_); b.u8(VOID);
        b.u8(OP.local_get); b.uleb(P_S);
        b.u8(OP.local_get); b.uleb(FOUND); b.u8(OP.i64_extend_i32_u);
        b.u8(OP.i64_add); b.u8(OP.ret);
      b.u8(OP.end);
      b.u8(OP.i64_const); b.sleb64(0); b.u8(OP.ret);
    b.u8(OP.end);
    b.u8(OP.local_get); b.uleb(SCANNED); b.u8(OP.i32_const); b.sleb32(16); b.u8(OP.i32_add);
    b.u8(OP.local_set); b.uleb(SCANNED);
    b.u8(OP.br); b.uleb(0);
  b.u8(OP.end);
  b.u8(OP.end);

  b.u8(OP.i64_const); b.sleb64(0);
  b.u8(OP.end);

  return finalizeBody([[6, I32], [1, V128]], b);
}

// ---- 6. memcmp(x0=a, x1=b, x2=n) -> i64 (unsigned-byte diff in w0) ----
function emitMemcmpBody() {
  // params: 0=a(i64), 1=b(i64), 2=n(i64)
  // locals: 3=pa(i32), 4=pb(i32), 5=len(i32), 6=mask(i32), 7=ba(i32), 8=bb(i32)
  const b = new Buf();
  const P_A = 0, P_B = 1, P_N = 2;
  const PA = 3, PB = 4, LEN = 5, MASK = 6, BA = 7, BB = 8;

  b.u8(OP.local_get); b.uleb(P_A); b.u8(OP.i32_wrap_i64); b.u8(OP.local_set); b.uleb(PA);
  b.u8(OP.local_get); b.uleb(P_B); b.u8(OP.i32_wrap_i64); b.u8(OP.local_set); b.uleb(PB);
  // Clamp length to 0x7fff_ffff (guest VA space is 256 MiB)
  b.u8(OP.local_get); b.uleb(P_N); b.u8(OP.i64_const); b.sleb64(0x7fffffff); b.u8(OP.i64_gt_u);
  b.u8(OP.if_); b.u8(I32);
    b.u8(OP.i32_const); b.sleb32(0x7fffffff);
  b.u8(OP.else_);
    b.u8(OP.local_get); b.uleb(P_N); b.u8(OP.i32_wrap_i64);
  b.u8(OP.end);
  b.u8(OP.local_set); b.uleb(LEN);

  // 16-byte SIMD loop
  b.u8(OP.block); b.u8(VOID);
  b.u8(OP.loop); b.u8(VOID);
    b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_const); b.sleb32(16); b.u8(OP.i32_lt_u);
    b.u8(OP.br_if); b.uleb(1);
    b.u8(OP.local_get); b.uleb(PA); b.simd(OP.v128_load); b.memArg1(0);
    b.u8(OP.local_get); b.uleb(PB); b.simd(OP.v128_load); b.memArg1(0);
    b.simd(OP.i8x16_ne);
    b.simd(OP.i8x16_bitmask);
    b.u8(OP.local_tee); b.uleb(MASK);
    b.u8(OP.if_); b.u8(VOID);
      b.u8(OP.local_get); b.uleb(MASK); b.u8(OP.i32_ctz); b.u8(OP.local_set); b.uleb(MASK);
      b.u8(OP.local_get); b.uleb(PA); b.u8(OP.local_get); b.uleb(MASK); b.u8(OP.i32_add);
      b.u8(OP.i32_load8_u); b.memArg1(0);
      b.u8(OP.local_get); b.uleb(PB); b.u8(OP.local_get); b.uleb(MASK); b.u8(OP.i32_add);
      b.u8(OP.i32_load8_u); b.memArg1(0);
      b.u8(OP.i32_sub);
      b.u8(OP.i64_extend_i32_u); b.u8(OP.ret);
    b.u8(OP.end);
    b.u8(OP.local_get); b.uleb(PA); b.u8(OP.i32_const); b.sleb32(16); b.u8(OP.i32_add); b.u8(OP.local_set); b.uleb(PA);
    b.u8(OP.local_get); b.uleb(PB); b.u8(OP.i32_const); b.sleb32(16); b.u8(OP.i32_add); b.u8(OP.local_set); b.uleb(PB);
    b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_const); b.sleb32(16); b.u8(OP.i32_sub); b.u8(OP.local_set); b.uleb(LEN);
    b.u8(OP.br); b.uleb(0);
  b.u8(OP.end);
  b.u8(OP.end);

  // Scalar tail (0..15 bytes)
  b.u8(OP.block); b.u8(VOID);
  b.u8(OP.loop); b.u8(VOID);
    b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_eqz);
    b.u8(OP.br_if); b.uleb(1);
    b.u8(OP.local_get); b.uleb(PA); b.u8(OP.i32_load8_u); b.memArg1(0); b.u8(OP.local_tee); b.uleb(BA);
    b.u8(OP.local_get); b.uleb(PB); b.u8(OP.i32_load8_u); b.memArg1(0); b.u8(OP.local_tee); b.uleb(BB);
    b.u8(OP.i32_ne);
    b.u8(OP.if_); b.u8(VOID);
      b.u8(OP.local_get); b.uleb(BA); b.u8(OP.local_get); b.uleb(BB); b.u8(OP.i32_sub);
      b.u8(OP.i64_extend_i32_u); b.u8(OP.ret);
    b.u8(OP.end);
    b.u8(OP.local_get); b.uleb(PA); b.u8(OP.i32_const); b.sleb32(1); b.u8(OP.i32_add); b.u8(OP.local_set); b.uleb(PA);
    b.u8(OP.local_get); b.uleb(PB); b.u8(OP.i32_const); b.sleb32(1); b.u8(OP.i32_add); b.u8(OP.local_set); b.uleb(PB);
    b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_const); b.sleb32(1); b.u8(OP.i32_sub); b.u8(OP.local_set); b.uleb(LEN);
    b.u8(OP.br); b.uleb(0);
  b.u8(OP.end);
  b.u8(OP.end);

  b.u8(OP.i64_const); b.sleb64(0);
  b.u8(OP.end);

  return finalizeBody([[6, I32]], b);
}

// ---- 7. strcmp(x0=a, x1=b) -> i64 ----
function emitStrcmpBody() {
  // params: 0=a(i64), 1=b(i64)
  // locals: 2=pa(i32), 3=pb(i32), 4=mask(i32), 5=ba(i32), 6=bb(i32), 7=va(v128), 8=zero(v128)
  const b = new Buf();
  const P_A = 0, P_B = 1;
  const PA = 2, PB = 3, MASK = 4, BA = 5, BB = 6, VA = 7, ZERO = 8;

  b.zeroV128(); b.u8(OP.local_set); b.uleb(ZERO);
  b.u8(OP.local_get); b.uleb(P_A); b.u8(OP.i32_wrap_i64); b.u8(OP.local_set); b.uleb(PA);
  b.u8(OP.local_get); b.uleb(P_B); b.u8(OP.i32_wrap_i64); b.u8(OP.local_set); b.uleb(PB);

  b.u8(OP.loop); b.u8(VOID);
    // Page-safe SIMD guard: ((pa & 4095) <= 4080) && ((pb & 4095) <= 4080)
    b.u8(OP.local_get); b.uleb(PA); b.u8(OP.i32_const); b.sleb32(4095); b.u8(OP.i32_and);
    b.u8(OP.i32_const); b.sleb32(4080); b.u8(OP.i32_le_u);
    b.u8(OP.local_get); b.uleb(PB); b.u8(OP.i32_const); b.sleb32(4095); b.u8(OP.i32_and);
    b.u8(OP.i32_const); b.sleb32(4080); b.u8(OP.i32_le_u);
    b.u8(OP.i32_and);
    b.u8(OP.if_); b.u8(VOID);
      b.u8(OP.local_get); b.uleb(PA); b.simd(OP.v128_load); b.memArg1(0); b.u8(OP.local_tee); b.uleb(VA);
      b.u8(OP.local_get); b.uleb(PB); b.simd(OP.v128_load); b.memArg1(0);
      b.simd(OP.i8x16_ne);
      b.u8(OP.local_get); b.uleb(VA); b.u8(OP.local_get); b.uleb(ZERO);
      b.simd(OP.i8x16_eq);
      b.simd(OP.v128_or);
      b.simd(OP.i8x16_bitmask);
      b.u8(OP.local_tee); b.uleb(MASK);
      b.u8(OP.if_); b.u8(VOID);
        b.u8(OP.local_get); b.uleb(MASK); b.u8(OP.i32_ctz); b.u8(OP.local_set); b.uleb(MASK);
        b.u8(OP.local_get); b.uleb(PA); b.u8(OP.local_get); b.uleb(MASK); b.u8(OP.i32_add);
        b.u8(OP.i32_load8_u); b.memArg1(0);
        b.u8(OP.local_get); b.uleb(PB); b.u8(OP.local_get); b.uleb(MASK); b.u8(OP.i32_add);
        b.u8(OP.i32_load8_u); b.memArg1(0);
        b.u8(OP.i32_sub);
        b.u8(OP.i64_extend_i32_u); b.u8(OP.ret);
      b.u8(OP.end);
      b.u8(OP.local_get); b.uleb(PA); b.u8(OP.i32_const); b.sleb32(16); b.u8(OP.i32_add); b.u8(OP.local_set); b.uleb(PA);
      b.u8(OP.local_get); b.uleb(PB); b.u8(OP.i32_const); b.sleb32(16); b.u8(OP.i32_add); b.u8(OP.local_set); b.uleb(PB);
      b.u8(OP.br); b.uleb(1);
    b.u8(OP.else_);
      b.u8(OP.local_get); b.uleb(PA); b.u8(OP.i32_load8_u); b.memArg1(0); b.u8(OP.local_tee); b.uleb(BA);
      b.u8(OP.local_get); b.uleb(PB); b.u8(OP.i32_load8_u); b.memArg1(0); b.u8(OP.local_tee); b.uleb(BB);
      b.u8(OP.i32_ne);
      b.u8(OP.local_get); b.uleb(BA); b.u8(OP.i32_eqz);
      b.u8(OP.i32_or);
      b.u8(OP.if_); b.u8(VOID);
        b.u8(OP.local_get); b.uleb(BA); b.u8(OP.local_get); b.uleb(BB); b.u8(OP.i32_sub);
        b.u8(OP.i64_extend_i32_u); b.u8(OP.ret);
      b.u8(OP.end);
      b.u8(OP.local_get); b.uleb(PA); b.u8(OP.i32_const); b.sleb32(1); b.u8(OP.i32_add); b.u8(OP.local_set); b.uleb(PA);
      b.u8(OP.local_get); b.uleb(PB); b.u8(OP.i32_const); b.sleb32(1); b.u8(OP.i32_add); b.u8(OP.local_set); b.uleb(PB);
      b.u8(OP.br); b.uleb(1);
    b.u8(OP.end);
  b.u8(OP.end);

  b.u8(OP.i64_const); b.sleb64(0);
  b.u8(OP.end);

  return finalizeBody([[5, I32], [2, V128]], b);
}

// ---- 8. strncmp(x0=a, x1=b, x2=n) -> i64 ----
function emitStrncmpBody() {
  // params: 0=a(i64), 1=b(i64), 2=n(i64)
  // locals: 3=pa(i32), 4=pb(i32), 5=len(i32), 6=mask(i32), 7=ba(i32), 8=bb(i32), 9=va(v128), 10=zero(v128)
  const b = new Buf();
  const P_A = 0, P_B = 1, P_N = 2;
  const PA = 3, PB = 4, LEN = 5, MASK = 6, BA = 7, BB = 8, VA = 9, ZERO = 10;

  b.u8(OP.local_get); b.uleb(P_N); b.u8(OP.i64_eqz);
  b.u8(OP.if_); b.u8(VOID);
  b.u8(OP.i64_const); b.sleb64(0); b.u8(OP.ret);
  b.u8(OP.end);

  b.u8(OP.local_get); b.uleb(P_N); b.u8(OP.i64_const); b.sleb64(0x7fffffff); b.u8(OP.i64_gt_u);
  b.u8(OP.if_); b.u8(I32);
    b.u8(OP.i32_const); b.sleb32(0x7fffffff);
  b.u8(OP.else_);
    b.u8(OP.local_get); b.uleb(P_N); b.u8(OP.i32_wrap_i64);
  b.u8(OP.end);
  b.u8(OP.local_set); b.uleb(LEN);

  b.zeroV128(); b.u8(OP.local_set); b.uleb(ZERO);
  b.u8(OP.local_get); b.uleb(P_A); b.u8(OP.i32_wrap_i64); b.u8(OP.local_set); b.uleb(PA);
  b.u8(OP.local_get); b.uleb(P_B); b.u8(OP.i32_wrap_i64); b.u8(OP.local_set); b.uleb(PB);

  b.u8(OP.block); b.u8(VOID);
  b.u8(OP.loop); b.u8(VOID);
    b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_eqz);
    b.u8(OP.br_if); b.uleb(1);

    // 16B SIMD fast path when len >= 16 and neither pointer crosses a 4 KiB page boundary
    b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_const); b.sleb32(16); b.u8(OP.i32_ge_u);
    b.u8(OP.local_get); b.uleb(PA); b.u8(OP.i32_const); b.sleb32(4095); b.u8(OP.i32_and);
    b.u8(OP.i32_const); b.sleb32(4080); b.u8(OP.i32_le_u);
    b.u8(OP.i32_and);
    b.u8(OP.local_get); b.uleb(PB); b.u8(OP.i32_const); b.sleb32(4095); b.u8(OP.i32_and);
    b.u8(OP.i32_const); b.sleb32(4080); b.u8(OP.i32_le_u);
    b.u8(OP.i32_and);
    b.u8(OP.if_); b.u8(VOID);
      b.u8(OP.local_get); b.uleb(PA); b.simd(OP.v128_load); b.memArg1(0); b.u8(OP.local_tee); b.uleb(VA);
      b.u8(OP.local_get); b.uleb(PB); b.simd(OP.v128_load); b.memArg1(0);
      b.simd(OP.i8x16_ne);
      b.u8(OP.local_get); b.uleb(VA); b.u8(OP.local_get); b.uleb(ZERO);
      b.simd(OP.i8x16_eq);
      b.simd(OP.v128_or);
      b.simd(OP.i8x16_bitmask);
      b.u8(OP.local_tee); b.uleb(MASK);
      b.u8(OP.if_); b.u8(VOID);
        b.u8(OP.local_get); b.uleb(MASK); b.u8(OP.i32_ctz); b.u8(OP.local_set); b.uleb(MASK);
        b.u8(OP.local_get); b.uleb(PA); b.u8(OP.local_get); b.uleb(MASK); b.u8(OP.i32_add);
        b.u8(OP.i32_load8_u); b.memArg1(0);
        b.u8(OP.local_get); b.uleb(PB); b.u8(OP.local_get); b.uleb(MASK); b.u8(OP.i32_add);
        b.u8(OP.i32_load8_u); b.memArg1(0);
        b.u8(OP.i32_sub);
        b.u8(OP.i64_extend_i32_u); b.u8(OP.ret);
      b.u8(OP.end);
      b.u8(OP.local_get); b.uleb(PA); b.u8(OP.i32_const); b.sleb32(16); b.u8(OP.i32_add); b.u8(OP.local_set); b.uleb(PA);
      b.u8(OP.local_get); b.uleb(PB); b.u8(OP.i32_const); b.sleb32(16); b.u8(OP.i32_add); b.u8(OP.local_set); b.uleb(PB);
      b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_const); b.sleb32(16); b.u8(OP.i32_sub); b.u8(OP.local_set); b.uleb(LEN);
      b.u8(OP.br); b.uleb(1);
    b.u8(OP.else_);
      b.u8(OP.local_get); b.uleb(PA); b.u8(OP.i32_load8_u); b.memArg1(0); b.u8(OP.local_tee); b.uleb(BA);
      b.u8(OP.local_get); b.uleb(PB); b.u8(OP.i32_load8_u); b.memArg1(0); b.u8(OP.local_tee); b.uleb(BB);
      b.u8(OP.i32_ne);
      b.u8(OP.local_get); b.uleb(BA); b.u8(OP.i32_eqz);
      b.u8(OP.i32_or);
      b.u8(OP.if_); b.u8(VOID);
        b.u8(OP.local_get); b.uleb(BA); b.u8(OP.local_get); b.uleb(BB); b.u8(OP.i32_sub);
        b.u8(OP.i64_extend_i32_u); b.u8(OP.ret);
      b.u8(OP.end);
      b.u8(OP.local_get); b.uleb(PA); b.u8(OP.i32_const); b.sleb32(1); b.u8(OP.i32_add); b.u8(OP.local_set); b.uleb(PA);
      b.u8(OP.local_get); b.uleb(PB); b.u8(OP.i32_const); b.sleb32(1); b.u8(OP.i32_add); b.u8(OP.local_set); b.uleb(PB);
      b.u8(OP.local_get); b.uleb(LEN); b.u8(OP.i32_const); b.sleb32(1); b.u8(OP.i32_sub); b.u8(OP.local_set); b.uleb(LEN);
      b.u8(OP.br); b.uleb(1);
    b.u8(OP.end);
  b.u8(OP.end);
  b.u8(OP.end);

  b.u8(OP.i64_const); b.sleb64(0);
  b.u8(OP.end);

  return finalizeBody([[6, I32], [2, V128]], b);
}

/**
 * Emit the raw Wasm Code section body (locals + instructions) for a recognized
 * 128-bit Wasm3 SIMD libc intrinsic. Signature matches `INTRINSIC_ABI[kind]`
 * (exact live-in i64 params -> single i64 result, zero `kw_regs` / `hw_perm`!).
 */
export function emitLibcIntrinsicBody(kind) {
  switch (kind) {
    case "memcpy":
    case "memmove":
      return emitMemcpyBody();
    case "memset":
      return emitMemsetBody();
    case "strlen":
      return emitStrlenBody();
    case "strnlen":
      return emitStrnlenBody();
    case "memchr":
      return emitMemchrBody();
    case "memcmp":
      return emitMemcmpBody();
    case "strcmp":
      return emitStrcmpBody();
    case "strncmp":
      return emitStrncmpBody();
    default:
      return null;
  }
}
