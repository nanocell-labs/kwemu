#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io> and contributors
// Scientific Wasm JIT Codegen Inspector (`tools/wasm-audit.mjs`).
//
// Parses every dumped JIT `.wasm` module in a directory with a zero-dependency
// Wasm binary decoder (MVP + Multi-Memory + SIMD + Relaxed-SIMD +
// Wide-Arithmetic + Tail-Call + Memory64 + Bulk-Memory + Atomics +
// Branch-Hinting), computes opcode histograms, mem0 vs mem1 op splits,
// local-type distributions, branch-hint audits, and validates every module
// against Winch-aarch64, Cranelift, and V8 feature profiles via
// `wasm-tools validate`.

import { readdirSync, readFileSync, statSync, writeFileSync, existsSync, mkdirSync } from "node:fs";
import { spawn } from "node:child_process";
import { dirname, join, relative, resolve } from "node:path";
import os from "node:os";
import { fmt, fmtBytes, summarize } from "./lib/stats.mjs";

const DEC = new TextDecoder();

// ---- Wasm Opcode Tables ------------------------------------------------------

const SINGLE_BYTE_OPS = {
  0x00: "unreachable", 0x01: "nop", 0x02: "block", 0x03: "loop", 0x04: "if", 0x05: "else",
  0x0b: "end", 0x0c: "br", 0x0d: "br_if", 0x0e: "br_table", 0x0f: "return",
  0x10: "call", 0x11: "call_indirect", 0x12: "return_call", 0x13: "return_call_indirect",
  0x1a: "drop", 0x1b: "select", 0x1c: "select.t",
  0x20: "local.get", 0x21: "local.set", 0x22: "local.tee",
  0x23: "global.get", 0x24: "global.set", 0x25: "table.get", 0x26: "table.set",
  0x28: "i32.load", 0x29: "i64.load", 0x2a: "f32.load", 0x2b: "f64.load",
  0x2c: "i32.load8_s", 0x2d: "i32.load8_u", 0x2e: "i32.load16_s", 0x2f: "i32.load16_u",
  0x30: "i64.load8_s", 0x31: "i64.load8_u", 0x32: "i64.load16_s", 0x33: "i64.load16_u",
  0x34: "i64.load32_s", 0x35: "i64.load32_u",
  0x36: "i32.store", 0x37: "i64.store", 0x38: "f32.store", 0x39: "f64.store",
  0x3a: "i32.store8", 0x3b: "i32.store16", 0x3c: "i64.store8", 0x3d: "i64.store16", 0x3e: "i64.store32",
  0x3f: "memory.size", 0x40: "memory.grow",
  0x41: "i32.const", 0x42: "i64.const", 0x43: "f32.const", 0x44: "f64.const",
  0x45: "i32.eqz", 0x46: "i32.eq", 0x47: "i32.ne", 0x48: "i32.lt_s", 0x49: "i32.lt_u",
  0x4a: "i32.gt_s", 0x4b: "i32.gt_u", 0x4c: "i32.le_s", 0x4d: "i32.le_u", 0x4e: "i32.ge_s", 0x4f: "i32.ge_u",
  0x50: "i64.eqz", 0x51: "i64.eq", 0x52: "i64.ne", 0x53: "i64.lt_s", 0x54: "i64.lt_u",
  0x55: "i64.gt_s", 0x56: "i64.gt_u", 0x57: "i64.le_s", 0x58: "i64.le_u", 0x59: "i64.ge_s", 0x5a: "i64.ge_u",
  0x5b: "f32.eq", 0x5c: "f32.ne", 0x5d: "f32.lt", 0x5e: "f32.gt", 0x5f: "f32.le", 0x60: "f32.ge",
  0x61: "f64.eq", 0x62: "f64.ne", 0x63: "f64.lt", 0x64: "f64.gt", 0x65: "f64.le", 0x66: "f64.ge",
  0x67: "i32.clz", 0x68: "i32.ctz", 0x69: "i32.popcnt",
  0x6a: "i32.add", 0x6b: "i32.sub", 0x6c: "i32.mul", 0x6d: "i32.div_s", 0x6e: "i32.div_u",
  0x6f: "i32.rem_s", 0x70: "i32.rem_u", 0x71: "i32.and", 0x72: "i32.or", 0x73: "i32.xor",
  0x74: "i32.shl", 0x75: "i32.shr_s", 0x76: "i32.shr_u", 0x77: "i32.rotl", 0x78: "i32.rotr",
  0x79: "i64.clz", 0x7a: "i64.ctz", 0x7b: "i64.popcnt",
  0x7c: "i64.add", 0x7d: "i64.sub", 0x7e: "i64.mul", 0x7f: "i64.div_s", 0x80: "i64.div_u",
  0x81: "i64.rem_s", 0x82: "i64.rem_u", 0x83: "i64.and", 0x84: "i64.or", 0x85: "i64.xor",
  0x86: "i64.shl", 0x87: "i64.shr_s", 0x88: "i64.shr_u", 0x89: "i64.rotl", 0x8a: "i64.rotr",
  0x8b: "f32.abs", 0x8c: "f32.neg", 0x8d: "f32.ceil", 0x8e: "f32.floor", 0x8f: "f32.trunc",
  0x90: "f32.nearest", 0x91: "f32.sqrt", 0x92: "f32.add", 0x93: "f32.sub", 0x94: "f32.mul",
  0x95: "f32.div", 0x96: "f32.min", 0x97: "f32.max", 0x98: "f32.copysign",
  0x99: "f64.abs", 0x9a: "f64.neg", 0x9b: "f64.ceil", 0x9c: "f64.floor", 0x9d: "f64.trunc",
  0x9e: "f64.nearest", 0x9f: "f64.sqrt", 0xa0: "f64.add", 0xa1: "f64.sub", 0xa2: "f64.mul",
  0xa3: "f64.div", 0xa4: "f64.min", 0xa5: "f64.max", 0xa6: "f64.copysign",
  0xa7: "i32.wrap_i64", 0xa8: "i32.trunc_f32_s", 0xa9: "i32.trunc_f32_u",
  0xaa: "i32.trunc_f64_s", 0xab: "i32.trunc_f64_u",
  0xac: "i64.extend_i32_s", 0xad: "i64.extend_i32_u",
  0xae: "i64.trunc_f32_s", 0xaf: "i64.trunc_f32_u",
  0xb0: "i64.trunc_f64_s", 0xb1: "i64.trunc_f64_u",
  0xb2: "f32.convert_i32_s", 0xb3: "f32.convert_i32_u", 0xb4: "f32.convert_i64_s", 0xb5: "f32.convert_i64_u",
  0xb6: "f32.demote_f64",
  0xb7: "f64.convert_i32_s", 0xb8: "f64.convert_i32_u", 0xb9: "f64.convert_i64_s", 0xba: "f64.convert_i64_u",
  0xbb: "f64.promote_f32",
  0xbc: "i32.reinterpret_f32", 0xbd: "i64.reinterpret_f64",
  0xbe: "f32.reinterpret_i32", 0xbf: "f64.reinterpret_i64",
  0xc0: "i32.extend8_s", 0xc1: "i32.extend16_s",
  0xc2: "i64.extend8_s", 0xc3: "i64.extend16_s", 0xc4: "i64.extend32_s",
  0xd0: "ref.null", 0xd1: "ref.is_null", 0xd2: "ref.func",
};

const FC_OPS = {
  0x00: "i32.trunc_sat_f32_s", 0x01: "i32.trunc_sat_f32_u",
  0x02: "i32.trunc_sat_f64_s", 0x03: "i32.trunc_sat_f64_u",
  0x04: "i64.trunc_sat_f32_s", 0x05: "i64.trunc_sat_f32_u",
  0x06: "i64.trunc_sat_f64_s", 0x07: "i64.trunc_sat_f64_u",
  0x08: "memory.init", 0x09: "data.drop", 0x0a: "memory.copy", 0x0b: "memory.fill",
  0x0c: "table.init", 0x0d: "elem.drop", 0x0e: "table.copy",
  0x0f: "table.grow", 0x10: "table.size", 0x11: "table.fill",
  0x12: "i64.add128", 0x13: "i64.sub128", 0x14: "i64.mul_wide_s", // legacy/spec alias check
  0x15: "i64.mul_wide_s", 0x16: "i64.mul_wide_u",
};

const FD_OPS = {
  0x00: "v128.load", 0x01: "v128.load8x8_s", 0x02: "v128.load8x8_u",
  0x03: "v128.load16x4_s", 0x04: "v128.load16x4_u", 0x05: "v128.load32x2_s", 0x06: "v128.load32x2_u",
  0x07: "v128.load8_splat", 0x08: "v128.load16_splat", 0x09: "v128.load32_splat", 0x0a: "v128.load64_splat",
  0x0b: "v128.store", 0x0c: "v128.const", 0x0d: "i8x16.shuffle", 0x0e: "i8x16.swizzle",
  0x0f: "i8x16.splat", 0x10: "i16x8.splat", 0x11: "i32x4.splat", 0x12: "i64x2.splat",
  0x13: "f32x4.splat", 0x14: "f64x2.splat",
  0x15: "i8x16.extract_lane_s", 0x16: "i8x16.extract_lane_u", 0x17: "i8x16.replace_lane",
  0x18: "i16x8.extract_lane_s", 0x19: "i16x8.extract_lane_u", 0x1a: "i16x8.replace_lane",
  0x1b: "i32x4.extract_lane", 0x1c: "i32x4.replace_lane",
  0x1d: "i64x2.extract_lane", 0x1e: "i64x2.replace_lane",
  0x1f: "f32x4.extract_lane", 0x20: "f32x4.replace_lane",
  0x21: "f64x2.extract_lane", 0x22: "f64x2.replace_lane",
  0x4d: "v128.not", 0x4e: "v128.and", 0x4f: "v128.andnot", 0x50: "v128.or",
  0x51: "v128.xor", 0x52: "v128.bitselect", 0x53: "v128.any_true",
  0x54: "v128.load8_lane", 0x55: "v128.load16_lane", 0x56: "v128.load32_lane", 0x57: "v128.load64_lane",
  0x58: "v128.store8_lane", 0x59: "v128.store16_lane", 0x5a: "v128.store32_lane", 0x5b: "v128.store64_lane",
  0x5c: "v128.load32_zero", 0x5d: "v128.load64_zero",
  0x6e: "i8x16.add", 0x71: "i8x16.sub", 0x8e: "i16x8.add", 0x91: "i16x8.sub", 0x95: "i16x8.mul",
  0xae: "i32x4.add", 0xb1: "i32x4.sub", 0xb5: "i32x4.mul", 0xce: "i64x2.add", 0xd1: "i64x2.sub",
  0xe4: "f32x4.add", 0xe5: "f32x4.sub", 0xe6: "f32x4.mul", 0xe7: "f32x4.div",
  0xf0: "f64x2.add", 0xf1: "f64x2.sub", 0xf2: "f64x2.mul", 0xf3: "f64x2.div",
  // Relaxed SIMD (0x100..0x113)
  0x100: "i8x16.relaxed_swizzle",
  0x101: "i32x4.relaxed_trunc_f32x4_s", 0x102: "i32x4.relaxed_trunc_f32x4_u",
  0x103: "i32x4.relaxed_trunc_f64x2_s_zero", 0x104: "i32x4.relaxed_trunc_f64x2_u_zero",
  0x105: "f32x4.relaxed_madd", 0x106: "f32x4.relaxed_nmadd",
  0x107: "f64x2.relaxed_madd", 0x108: "f64x2.relaxed_nmadd",
  0x109: "i8x16.relaxed_laneselect", 0x10a: "i16x8.relaxed_laneselect",
  0x10b: "i32x4.relaxed_laneselect", 0x10c: "i64x2.relaxed_laneselect",
  0x10d: "f32x4.relaxed_min", 0x10e: "f32x4.relaxed_max",
  0x10f: "f64x2.relaxed_min", 0x110: "f64x2.relaxed_max",
  0x111: "i16x8.relaxed_q15mulr_s", 0x112: "i16x8.relaxed_dot_i8x16_i7x16_s",
  0x113: "i32x4.relaxed_dot_i8x16_i7x16_add_s",
};

const VALTYPES = {
  0x7f: "i32",
  0x7e: "i64",
  0x7d: "f32",
  0x7c: "f64",
  0x7b: "v128",
  0x70: "funcref",
  0x6f: "externref",
};

const FEATURE_PROFILES = [
  {
    id: "winch-aarch64",
    label: "Winch-aarch64 (Wasmtime 52+: mem64+multi-mem+simd, no relaxed-simd/tail/wide-mul/threads)",
    features:
      "mvp,mutable-global,sign-extension,saturating-float-to-int,bulk-memory,reference-types,multi-value,multi-memory,memory64,simd,-relaxed-simd,-tail-call,-wide-arithmetic,-threads",
  },
  {
    id: "winch-aarch64-mem32",
    label: "Winch-aarch64 (mem32+multi-mem+simd, no mem64/relaxed-simd/tail/wide-mul/threads)",
    features:
      "mvp,mutable-global,sign-extension,saturating-float-to-int,bulk-memory,reference-types,multi-value,multi-memory,simd,-memory64,-relaxed-simd,-tail-call,-wide-arithmetic,-threads",
  },
  {
    id: "cranelift",
    label: "Cranelift (Wasmtime 52+ full + multi-memory)",
    features:
      "mvp,mutable-global,sign-extension,saturating-float-to-int,bulk-memory,reference-types,multi-value,multi-memory,simd,relaxed-simd,tail-call,wide-arithmetic,memory64,threads",
  },
  {
    id: "v8",
    label: "V8 (Node 24 + multi-memory)",
    features:
      "mvp,mutable-global,sign-extension,saturating-float-to-int,bulk-memory,reference-types,multi-value,multi-memory,simd,relaxed-simd,tail-call,wide-arithmetic,memory64,threads",
  },
];

// ---- Binary Reader -----------------------------------------------------------

class Reader {
  constructor(bytes, start = 0, end = bytes.length) {
    this.b = bytes;
    this.pos = start;
    this.end = end;
  }
  eof() {
    return this.pos >= this.end;
  }
  u8() {
    if (this.pos >= this.end) throw new Error(`unexpected EOF at ${this.pos}`);
    return this.b[this.pos++];
  }
  skip(n) {
    if (this.pos + n > this.end) throw new Error(`skip(${n}) past EOF at ${this.pos}`);
    this.pos += n;
  }
  uleb32() {
    let result = 0;
    let shift = 0;
    for (let i = 0; i < 5; i++) {
      const byte = this.u8();
      result += (byte & 0x7f) * 2 ** shift;
      if ((byte & 0x80) === 0) return result;
      shift += 7;
    }
    throw new Error(`invalid uleb32 at ${this.pos}`);
  }
  uleb64() {
    let result = 0n;
    let shift = 0n;
    for (let i = 0; i < 10; i++) {
      const byte = this.u8();
      result |= BigInt(byte & 0x7f) << shift;
      if ((byte & 0x80) === 0) return result;
      shift += 7n;
    }
    throw new Error(`invalid uleb64 at ${this.pos}`);
  }
  sleb32() {
    let result = 0;
    let shift = 0;
    let byte = 0;
    for (let i = 0; i < 5; i++) {
      byte = this.u8();
      result |= (byte & 0x7f) << shift;
      shift += 7;
      if ((byte & 0x80) === 0) break;
    }
    if (shift < 32 && byte & 0x40) result |= -(1 << shift);
    return result;
  }
  sleb64() {
    for (let i = 0; i < 10; i++) {
      const byte = this.u8();
      if ((byte & 0x80) === 0) return;
    }
    throw new Error(`invalid sleb64 at ${this.pos}`);
  }
  readMemarg() {
    const align = this.uleb32();
    const memidx = (align & 0x40) !== 0 ? this.uleb32() : 0; // multi-memory index
    const offset = this.uleb64(); // offset (handles both mem32 and mem64)
    return { align: align & 0x3f, memidx, offset };
  }
  skipBlockType() {
    const first = this.b[this.pos];
    if (first === 0x40 || VALTYPES[first]) {
      this.pos++;
    } else {
      this.sleb64(); // s33 type index
    }
  }
}

function classifyOpcode(name, prefix, sub) {
  if (prefix === 0xfd) {
    if (sub >= 0x100) return "relaxed_simd";
    if ((sub >= 0x00 && sub <= 0x0a) || (sub >= 0x54 && sub <= 0x57) || sub === 0x5c || sub === 0x5d) return "loads";
    if (sub === 0x0b || (sub >= 0x58 && sub <= 0x5b)) return "stores";
    return "simd_v128";
  }
  if (prefix === 0xfc) {
    if (sub >= 0x12 && sub <= 0x16) return "wide_mul";
    if (sub <= 0x07) return "fp_scalar";
    return "other";
  }
  if (prefix === 0xfe) {
    return "atomics";
  }
  if (name.includes(".load")) return "loads";
  if (name.includes(".store")) return "stores";
  if (name === "return_call" || name === "return_call_indirect") return "tail_calls";
  if (name === "call" || name === "call_indirect") return "calls";
  if (
    name === "block" || name === "loop" || name === "if" || name === "else" ||
    name === "end" || name === "br" || name === "br_if" || name === "br_table" ||
    name === "return" || name === "select" || name === "select.t"
  ) {
    return "branches";
  }
  if (name.startsWith("local.") || name.startsWith("global.") || name === "drop") return "locals";
  if (name.startsWith("i32.")) return "i32_alu";
  if (name.startsWith("i64.")) return "i64_alu";
  if (name.startsWith("f32.") || name.startsWith("f64.")) return "fp_scalar";
  return "other";
}

function parseWasmModule(bytes, relPath) {
  if (bytes.length < 8 || bytes[0] !== 0x00 || bytes[1] !== 0x61 || bytes[2] !== 0x73 || bytes[3] !== 0x6d) {
    throw new Error(`not a wasm binary: ${relPath}`);
  }
  const r = new Reader(bytes, 8, bytes.length);
  const mod = {
    path: relPath,
    bytes: bytes.length,
    codeSectionBytes: 0,
    funcCount: 0,
    isMemory64: false,
    isSharedMemory: false,
    importedMemories: [],
    memStats: {
      mem0_ops: 0,
      mem0_loads: 0,
      mem0_stores: 0,
      mem0_simd_ops: 0,
      mem1_ops: 0,
      mem1_loads: 0,
      mem1_stores: 0,
      mem1_simd_ops: 0,
      mem_other_ops: 0,
    },
    locals: { i32: 0, i64: 0, f32: 0, f64: 0, v128: 0, other: 0 },
    perFuncLocals: [],
    opcodes: Object.create(null),
    categories: {
      loads: 0,
      stores: 0,
      i32_alu: 0,
      i64_alu: 0,
      fp_scalar: 0,
      branches: 0,
      calls: 0,
      tail_calls: 0,
      locals: 0,
      simd_v128: 0,
      relaxed_simd: 0,
      wide_mul: 0,
      atomics: 0,
      other: 0,
    },
    features: {
      simd_ops: 0,
      relaxed_simd_ops: 0,
      wide_mul_ops: 0,
      tail_call_ops: 0,
      br_table_ops: 0,
      mem0_ops: 0,
      mem1_ops: 0,
      mem1_simd_ops: 0,
      mem32_addr_wraps: 0,
      total_i32_wraps: 0,
      atomic_ops: 0,
    },
    totalOps: 0,
    branchHints: {
      sections: 0,
      overheadBytes: 0,
      count: 0,
      valid: true,
      errors: [],
    },
    decodeErrors: [],
  };

  let parsedHints = null; // Map<funcIdx, number[]>
  let seenCode = false;

  while (!r.eof()) {
    const sectionStart = r.pos;
    const secId = r.u8();
    const secSize = r.uleb32();
    const secEnd = r.pos + secSize;
    const sectionTotalBytes = secEnd - sectionStart;

    if (secId === 0) {
      const nameLen = r.uleb32();
      const name = DEC.decode(bytes.subarray(r.pos, r.pos + nameLen));
      r.skip(nameLen);
      if (name === "metadata.code.branch_hint") {
        mod.branchHints.sections++;
        mod.branchHints.overheadBytes += sectionTotalBytes;
        if (seenCode) {
          mod.branchHints.valid = false;
          mod.branchHints.errors.push("branch_hint section appears after code section");
        }
        if (mod.branchHints.sections > 1) {
          mod.branchHints.valid = false;
          mod.branchHints.errors.push("duplicate branch_hint section");
        }
        try {
          parsedHints = new Map();
          const nFuncs = r.uleb32();
          for (let fi = 0; fi < nFuncs; fi++) {
            const funcIdx = r.uleb32();
            const nHints = r.uleb32();
            const offsets = [];
            for (let hi = 0; hi < nHints; hi++) {
              const offset = r.uleb32();
              const len = r.uleb32();
              const val = len >= 1 ? r.u8() : -1;
              if (len > 1) r.skip(len - 1);
              if (len !== 1 || (val !== 0 && val !== 1)) {
                mod.branchHints.valid = false;
                mod.branchHints.errors.push(`invalid hint value (${val}, len=${len}) at fn=${funcIdx} off=${offset}`);
              }
              offsets.push(offset);
              mod.branchHints.count++;
            }
            parsedHints.set(funcIdx, offsets);
          }
          if (r.pos !== secEnd) {
            mod.branchHints.valid = false;
            mod.branchHints.errors.push(`trailing bytes in branch_hint section (${secEnd - r.pos})`);
          }
        } catch (e) {
          mod.branchHints.valid = false;
          mod.branchHints.errors.push(`parse error: ${e.message}`);
        }
      }
    } else if (secId === 2) {
      // Import section: inspect memory/table limits
      const nImp = r.uleb32();
      for (let i = 0; i < nImp; i++) {
        const modLen = r.uleb32();
        const modName = DEC.decode(bytes.subarray(r.pos, r.pos + modLen));
        r.skip(modLen);
        const nmLen = r.uleb32();
        const impName = DEC.decode(bytes.subarray(r.pos, r.pos + nmLen));
        r.skip(nmLen);
        const kind = r.u8();
        if (kind === 0x00) {
          r.uleb32(); // typeidx
        } else if (kind === 0x01) {
          r.u8(); // elemtype
          const flags = r.u8();
          const is64 = (flags & 0x04) !== 0;
          if (is64) r.uleb64(); else r.uleb32();
          if (flags & 0x01) {
            if (is64) r.uleb64(); else r.uleb32();
          }
        } else if (kind === 0x02) {
          const flags = r.u8();
          const is64 = (flags & 0x04) !== 0;
          const shared = (flags & 0x02) !== 0;
          if (is64) mod.isMemory64 = true;
          if (shared) mod.isSharedMemory = true;
          const min = is64 ? r.uleb64() : BigInt(r.uleb32());
          const max = flags & 0x01 ? (is64 ? r.uleb64() : BigInt(r.uleb32())) : null;
          mod.importedMemories.push({
            index: mod.importedMemories.length,
            module: modName,
            name: impName,
            is64,
            shared,
            min: Number(min),
            max: max === null ? null : Number(max),
          });
        } else if (kind === 0x03) {
          r.u8(); // valtype
          r.u8(); // mut
        }
      }
    } else if (secId === 10) {
      seenCode = true;
      mod.codeSectionBytes = secSize;
      const nFuncs = r.uleb32();
      mod.funcCount = nFuncs;

      for (let fi = 0; fi < nFuncs; fi++) {
        const bodySize = r.uleb32();
        const bodyStart = r.pos;
        const bodyEnd = bodyStart + bodySize;
        const fr = new Reader(bytes, bodyStart, bodyEnd);

        const funcLocals = { i32: 0, i64: 0, f32: 0, f64: 0, v128: 0, other: 0 };
        const nLocalDecls = fr.uleb32();
        for (let g = 0; g < nLocalDecls; g++) {
          const cnt = fr.uleb32();
          const vt = fr.u8();
          const tname = VALTYPES[vt] ?? "other";
          if (tname in funcLocals) {
            funcLocals[tname] += cnt;
            mod.locals[tname] += cnt;
          } else {
            funcLocals.other += cnt;
            mod.locals.other += cnt;
          }
        }
        mod.perFuncLocals.push(funcLocals);

        // Validate branch hints for this function if present (`if`=0x04 or `br_if`=0x0d)
        const codeStartRel = fr.pos - bodyStart;
        const hintOffsets = parsedHints?.get(fi);
        if (hintOffsets) {
          let prev = codeStartRel - 1;
          for (const off of hintOffsets) {
            const targetOp = bytes[bodyStart + off];
            if (off <= prev || off >= bodySize || (targetOp !== 0x04 && targetOp !== 0x0d)) {
              mod.branchHints.valid = false;
              mod.branchHints.errors.push(
                `fn=${fi} hint offset ${off} out of order or opcode=0x${(targetOp ?? 0).toString(16)} != if(0x04)/br_if(0x0d)`,
              );
            }
            prev = off;
          }
        }

        // Decode every instruction in the function body
        const recordMemOp = (ma, isLoad, isStore, isSimd) => {
          if (ma.memidx === 0) {
            mod.memStats.mem0_ops++;
            mod.features.mem0_ops++;
            if (isLoad) mod.memStats.mem0_loads++;
            if (isStore) mod.memStats.mem0_stores++;
            if (isSimd) mod.memStats.mem0_simd_ops++;
          } else if (ma.memidx === 1) {
            mod.memStats.mem1_ops++;
            mod.features.mem1_ops++;
            if (isLoad) mod.memStats.mem1_loads++;
            if (isStore) mod.memStats.mem1_stores++;
            if (isSimd) {
              mod.memStats.mem1_simd_ops++;
              mod.features.mem1_simd_ops++;
            }
          } else {
            mod.memStats.mem_other_ops++;
          }
        };
        let prevOpName = "";
        try {
          while (!fr.eof()) {
            const op = fr.u8();
            let name;
            let prefix = 0;
            let sub = 0;

            if (op === 0xfc) {
              prefix = 0xfc;
              sub = fr.uleb32();
              name = FC_OPS[sub] ?? `fc.0x${sub.toString(16)}`;
              if (sub === 0x08 || sub === 0x0a || sub === 0x0c || sub === 0x0e) {
                fr.uleb32();
                fr.uleb32();
              } else if (sub === 0x09 || sub === 0x0b || sub === 0x0d || (sub >= 0x0f && sub <= 0x11)) {
                fr.uleb32();
              }
              if (sub >= 0x12 && sub <= 0x16) mod.features.wide_mul_ops++;
            } else if (op === 0xfd) {
              prefix = 0xfd;
              sub = fr.uleb32();
              name = FD_OPS[sub] ?? (sub >= 0x100 ? `relaxed_simd.0x${sub.toString(16)}` : `simd.0x${sub.toString(16)}`);
              if ((sub >= 0x00 && sub <= 0x0a) || sub === 0x5c || sub === 0x5d) {
                recordMemOp(fr.readMemarg(), true, false, true);
              } else if (sub === 0x0b) {
                recordMemOp(fr.readMemarg(), false, true, true);
              } else if (sub === 0x0c || sub === 0x0d) {
                fr.skip(16);
              } else if (sub >= 0x15 && sub <= 0x22) {
                fr.u8();
              } else if (sub >= 0x54 && sub <= 0x57) {
                recordMemOp(fr.readMemarg(), true, false, true);
                fr.u8();
              } else if (sub >= 0x58 && sub <= 0x5b) {
                recordMemOp(fr.readMemarg(), false, true, true);
                fr.u8();
              }
              if (sub >= 0x100) mod.features.relaxed_simd_ops++;
              else mod.features.simd_ops++;
            } else if (op === 0xfe) {
              prefix = 0xfe;
              sub = fr.uleb32();
              name = `atomic.0x${sub.toString(16)}`;
              if (sub === 0x03) fr.u8();
              else recordMemOp(fr.readMemarg(), false, false, false);
              mod.features.atomic_ops++;
            } else {
              name = SINGLE_BYTE_OPS[op] ?? `op.0x${op.toString(16)}`;
              // Skip immediates
              if (op === 0x02 || op === 0x03 || op === 0x04) {
                fr.skipBlockType();
              } else if (
                op === 0x0c || op === 0x0d || op === 0x10 || op === 0x12 ||
                (op >= 0x20 && op <= 0x26) || op === 0x3f || op === 0x40 || op === 0xd0 || op === 0xd2
              ) {
                fr.uleb32();
              } else if (op === 0x11 || op === 0x13) {
                fr.uleb32();
                fr.uleb32();
              } else if (op === 0x0e) {
                const n = fr.uleb32();
                for (let t = 0; t <= n; t++) fr.uleb32();
                mod.features.br_table_ops++;
              } else if (op === 0x1c) {
                const n = fr.uleb32();
                fr.skip(n);
              } else if (op >= 0x28 && op <= 0x35) {
                recordMemOp(fr.readMemarg(), true, false, false);
              } else if (op >= 0x36 && op <= 0x3e) {
                recordMemOp(fr.readMemarg(), false, true, false);
              } else if (op === 0x41) {
                fr.sleb32();
              } else if (op === 0x42) {
                fr.sleb64();
              } else if (op === 0x43) {
                fr.skip(4);
              } else if (op === 0x44) {
                fr.skip(8);
              }
            }

            mod.opcodes[name] = (mod.opcodes[name] ?? 0) + 1;
            const cat = classifyOpcode(name, prefix, sub);
            mod.categories[cat]++;
            mod.totalOps++;

            if (name === "return_call" || name === "return_call_indirect") {
              mod.features.tail_call_ops++;
            }
            if (name === "i32.wrap_i64") {
              mod.features.total_i32_wraps++;
            }
            if (!mod.isMemory64 && prevOpName === "i32.wrap_i64" && cat === "loads") {
              mod.features.mem32_addr_wraps++;
            }
            prevOpName = name;
          }
        } catch (e) {
          mod.decodeErrors.push(`fn=${fi}: ${e.message}`);
        }
        r.pos = bodyEnd;
      }
    }

    r.pos = secEnd;
  }

  if (parsedHints && !seenCode) {
    mod.branchHints.valid = false;
    mod.branchHints.errors.push("branch_hint section without code section");
  }

  return mod;
}

// ---- wasm-tools validation ---------------------------------------------------

function findWasmTools(explicit) {
  const candidates = [
    explicit,
    process.env.WASM_TOOLS,
    "/Users/bigorangeqwq/.cargo/bin/wasm-tools",
    "wasm-tools",
  ].filter(Boolean);
  for (const c of candidates) {
    if (c.includes("/") && !existsSync(c)) continue;
    return c;
  }
  return null;
}

function validateOne(wasmToolsBin, filePath, features, validateCustom = false) {
  return new Promise((resolvePromise) => {
    const args = ["validate", `--features=${features}`];
    if (validateCustom) args.push("--validate-custom");
    args.push(filePath);
    const child = spawn(wasmToolsBin, args, { stdio: ["ignore", "pipe", "pipe"] });
    let err = "";
    child.stderr.on("data", (d) => (err += d.toString("utf8")));
    child.on("error", (e) => resolvePromise({ ok: false, error: e.message }));
    child.on("close", (code) => {
      resolvePromise({ ok: code === 0, error: code === 0 ? null : err.trim().split("\n")[0] ?? "validation failed" });
    });
  });
}

async function runPool(items, concurrency, worker) {
  const results = new Array(items.length);
  let next = 0;
  const runners = Array.from({ length: Math.min(concurrency, items.length) }, async () => {
    while (next < items.length) {
      const idx = next++;
      results[idx] = await worker(items[idx], idx);
    }
  });
  await Promise.all(runners);
  return results;
}

function collectWasmFiles(dir) {
  const out = [];
  function walk(cur) {
    const entries = readdirSync(cur, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name));
    for (const ent of entries) {
      const full = join(cur, ent.name);
      if (ent.isDirectory()) walk(full);
      else if (ent.isFile() && ent.name.endsWith(".wasm")) out.push(full);
    }
  }
  walk(dir);
  return out;
}

// ---- CLI & Report Generation -------------------------------------------------

function parseCli(argv) {
  const opts = {
    dir: null,
    json: null,
    md: null,
    wasmTools: null,
    noValidate: false,
    parallel: Math.max(2, Math.min(os.cpus().length, 8)),
    quiet: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--dir") opts.dir = argv[++i];
    else if (a === "--json") opts.json = argv[++i];
    else if (a === "--md") opts.md = argv[++i];
    else if (a === "--wasm-tools") opts.wasmTools = argv[++i];
    else if (a === "--no-validate") opts.noValidate = true;
    else if (a === "--parallel") opts.parallel = Math.max(1, Number(argv[++i]));
    else if (a === "--quiet") opts.quiet = true;
    else if (a === "--help" || a === "-h") {
      console.log(
        "usage: node tools/wasm-audit.mjs --dir <dump-dir> [--json out.json] [--md out.md] [--wasm-tools path] [--no-validate] [--parallel N]",
      );
      process.exit(0);
    } else if (!a.startsWith("-") && !opts.dir) {
      opts.dir = a;
    } else {
      throw new Error(`unknown argument: ${a}`);
    }
  }
  if (!opts.dir) throw new Error("missing --dir <dump-dir>");
  return opts;
}

function renderMarkdown(report) {
  const lines = [];
  lines.push(`# Wasm JIT Codegen Audit`);
  lines.push("");
  lines.push(`- **Directory**: \`${report.dir}\``);
  lines.push(`- **Timestamp**: ${report.timestamp}`);
  lines.push(`- **Modules**: ${report.modules.count} (${fmtBytes(report.modules.total_bytes)} total)`);
  lines.push(`- **Functions**: ${report.functions.count} (code section: ${fmtBytes(report.functions.code_section_bytes)})`);
  lines.push(`- **Total decoded Wasm instructions**: ${report.opcodes.total.toLocaleString("en-US")}`);
  lines.push(`- **Memory mode**: ${report.memory.memory64_modules} memory64 / ${report.memory.memory32_modules} memory32 (${report.memory.shared_modules} shared)`);
  const mm = report.memory;
  const importedSummary = Object.entries(mm.imported_memories ?? {})
    .map(([k, v]) => `\`${k}\` (${v})`)
    .join(", ");
  lines.push(
    `- **Imported memories**: ${(mm.memories_imported_total ?? 0).toLocaleString("en-US")} across ${report.modules.count} modules (${mm.multi_memory_modules ?? 0} multi-memory${importedSummary ? `: ${importedSummary}` : ""})`,
  );
  const totalMemOps = (mm.mem0_ops ?? 0) + (mm.mem1_ops ?? 0) + (mm.mem_other_ops ?? 0);
  if (totalMemOps > 0) {
    const m1Pct = ((mm.mem1_ops ?? 0) / totalMemOps) * 100;
    lines.push(
      `- **Multi-memory ops**: \`mem0\` = ${(mm.mem0_ops ?? 0).toLocaleString("en-US")} (${(mm.mem0_loads ?? 0).toLocaleString("en-US")} loads / ${(mm.mem0_stores ?? 0).toLocaleString("en-US")} stores, ${(mm.mem0_simd_ops ?? 0).toLocaleString("en-US")} SIMD) | \`mem1\` = ${(mm.mem1_ops ?? 0).toLocaleString("en-US")} (${fmt(m1Pct, 1)}% — ${(mm.mem1_loads ?? 0).toLocaleString("en-US")} loads / ${(mm.mem1_stores ?? 0).toLocaleString("en-US")} stores, ${(mm.mem1_simd_ops ?? 0).toLocaleString("en-US")} SIMD)`,
    );
  }
  if (report.decode_errors.length) {
    lines.push(`- **Decode warnings**: ${report.decode_errors.length}`);
  }
  lines.push("");

  lines.push(`## Module & Code Size Distribution`);
  lines.push("");
  lines.push(`| Metric | Min | p25 | Median | p75 | p95 | Max | Mean | Total |`);
  lines.push(`| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |`);
  const ms = report.modules.size_bytes;
  const cs = report.functions.code_bytes_per_module;
  lines.push(
    `| Module size (B) | ${ms.min} | ${fmt(ms.p25, 0)} | ${fmt(ms.median, 0)} | ${fmt(ms.p75, 0)} | ${fmt(ms.p95, 0)} | ${ms.max} | ${fmt(ms.mean, 1)} | ${report.modules.total_bytes} |`,
  );
  lines.push(
    `| Code section (B) | ${cs.min} | ${fmt(cs.p25, 0)} | ${fmt(cs.median, 0)} | ${fmt(cs.p75, 0)} | ${fmt(cs.p95, 0)} | ${cs.max} | ${fmt(cs.mean, 1)} | ${report.functions.code_section_bytes} |`,
  );
  lines.push("");

  lines.push(`## Local Variables by Wasm Type`);
  lines.push("");
  lines.push(`| Wasm Type | Total Locals | Share | Median / Fn | p95 / Fn | Max / Fn |`);
  lines.push(`| --- | ---: | ---: | ---: | ---: | ---: |`);
  const totalLocals = Object.values(report.locals.totals).reduce((s, v) => s + v, 0);
  for (const t of ["i32", "i64", "f32", "f64", "v128", "other"]) {
    const tot = report.locals.totals[t] ?? 0;
    const st = report.locals.per_function[t];
    if (tot === 0 && t === "other") continue;
    const share = totalLocals > 0 ? (tot / totalLocals) * 100 : 0;
    lines.push(`| \`${t}\` | ${tot.toLocaleString("en-US")} | ${fmt(share, 1)}% | ${fmt(st.median, 1)} | ${fmt(st.p95, 1)} | ${st.max} |`);
  }
  lines.push("");

  lines.push(`## Opcode Category Breakdown`);
  lines.push("");
  lines.push(`| Category | Count | Share |`);
  lines.push(`| --- | ---: | ---: |`);
  const totalOps = report.opcodes.total || 1;
  const cats = Object.entries(report.opcodes.categories).sort((a, b) => b[1] - a[1]);
  for (const [cat, count] of cats) {
    lines.push(`| ${cat} | ${count.toLocaleString("en-US")} | ${fmt((count / totalOps) * 100, 2)}% |`);
  }
  lines.push("");

  lines.push(`### Feature & Lowering Counters`);
  lines.push("");
  lines.push(`| Indicator | Total Ops | Modules Using |`);
  lines.push(`| --- | ---: | ---: |`);
  for (const [k, v] of Object.entries(report.features)) {
    const modsUsing = report.feature_modules?.[k] ?? 0;
    lines.push(`| ${k} | ${v.toLocaleString("en-US")} | ${modsUsing} / ${report.modules.count} |`);
  }
  lines.push("");

  lines.push(`## Top 25 Wasm Opcodes`);
  lines.push("");
  lines.push(`| Rank | Opcode | Count | Share |`);
  lines.push(`| ---: | --- | ---: | ---: |`);
  report.opcodes.top25.forEach((row, idx) => {
    lines.push(`| ${idx + 1} | \`${row.opcode}\` | ${row.count.toLocaleString("en-US")} | ${fmt(row.share_pct, 2)}% |`);
  });
  lines.push("");

  lines.push(`## Branch Hint Section Audit (\`metadata.code.branch_hint\`)`);
  lines.push("");
  const bh = report.branch_hints;
  lines.push(`- **Modules with branch hints**: ${bh.modules_with_hints} / ${report.modules.count}`);
  lines.push(`- **Total hints**: ${bh.total_hints.toLocaleString("en-US")}`);
  lines.push(`- **Valid modules**: ${bh.valid_modules} / ${report.modules.count} (${bh.invalid_modules} invalid)`);
  lines.push(`- **Overhead bytes**: ${fmtBytes(bh.overhead_bytes)} (${fmt(bh.overhead_pct, 2)}% of total module bytes)`);
  if (bh.errors.length) {
    lines.push(`- **Sample errors**:`);
    for (const e of bh.errors.slice(0, 10)) lines.push(`  - \`${e.module}\`: ${e.error}`);
  }
  lines.push("");

  if (report.compatibility) {
    lines.push(`## Feature Compatibility Matrix (\`wasm-tools validate\`)`);
    lines.push("");
    lines.push(`| Profile | Valid | Invalid | Pass Rate | Top Rejection Reason |`);
    lines.push(`| --- | ---: | ---: | ---: | --- |`);
    for (const p of report.compatibility.profiles) {
      const rate = report.modules.count > 0 ? (p.valid / report.modules.count) * 100 : 0;
      const topReason = p.top_reasons[0] ? `\`${p.top_reasons[0].reason}\` (${p.top_reasons[0].count})` : "-";
      lines.push(`| ${p.label} | ${p.valid} | ${p.invalid} | ${fmt(rate, 1)}% | ${topReason} |`);
    }
    lines.push("");
  }

  return lines.join("\n");
}

async function main() {
  const opts = parseCli(process.argv.slice(2));
  const dirAbs = resolve(opts.dir);
  if (!existsSync(dirAbs) || !statSync(dirAbs).isDirectory()) {
    throw new Error(`not a directory: ${dirAbs}`);
  }

  const files = collectWasmFiles(dirAbs);
  if (!files.length) {
    throw new Error(`no .wasm files found in ${dirAbs}`);
  }

  const parsed = files.map((f) => parseWasmModule(readFileSync(f), relative(dirAbs, f)));

  const totalBytes = parsed.reduce((s, m) => s + m.bytes, 0);
  const totalCodeBytes = parsed.reduce((s, m) => s + m.codeSectionBytes, 0);
  const totalFuncs = parsed.reduce((s, m) => s + m.funcCount, 0);
  const totalOps = parsed.reduce((s, m) => s + m.totalOps, 0);

  const aggOpcodes = Object.create(null);
  const aggCategories = {
    loads: 0, stores: 0, i32_alu: 0, i64_alu: 0, fp_scalar: 0,
    branches: 0, calls: 0, tail_calls: 0, locals: 0,
    simd_v128: 0, relaxed_simd: 0, wide_mul: 0, atomics: 0, other: 0,
  };
  const aggFeatures = {
    simd_ops: 0, relaxed_simd_ops: 0, wide_mul_ops: 0, tail_call_ops: 0,
    br_table_ops: 0, mem0_ops: 0, mem1_ops: 0, mem1_simd_ops: 0,
    mem32_addr_wraps: 0, total_i32_wraps: 0, atomic_ops: 0,
  };
  const aggFeatureMods = {
    simd_ops: 0, relaxed_simd_ops: 0, wide_mul_ops: 0, tail_call_ops: 0,
    br_table_ops: 0, mem0_ops: 0, mem1_ops: 0, mem1_simd_ops: 0,
    mem32_addr_wraps: 0, total_i32_wraps: 0, atomic_ops: 0,
  };
  const aggMemStats = {
    mem0_ops: 0, mem0_loads: 0, mem0_stores: 0, mem0_simd_ops: 0,
    mem1_ops: 0, mem1_loads: 0, mem1_stores: 0, mem1_simd_ops: 0,
    mem_other_ops: 0,
  };
  const importedMemCounts = new Map();
  const aggLocals = { i32: 0, i64: 0, f32: 0, f64: 0, v128: 0, other: 0 };
  const perFuncLocalArrays = { i32: [], i64: [], f32: [], f64: [], v128: [], other: [] };

  let mem64Mods = 0;
  let sharedMods = 0;
  let multiMemMods = 0;
  let memoriesImportedTotal = 0;
  let bhMods = 0;
  let bhTotal = 0;
  let bhOverhead = 0;
  let bhValid = 0;
  const bhErrors = [];
  const decodeErrors = [];

  for (const m of parsed) {
    if (m.isMemory64) mem64Mods++;
    if (m.isSharedMemory) sharedMods++;
    if (m.importedMemories.length >= 2) multiMemMods++;
    memoriesImportedTotal += m.importedMemories.length;
    for (const im of m.importedMemories) {
      const key = `${im.module}.${im.name}`;
      importedMemCounts.set(key, (importedMemCounts.get(key) ?? 0) + 1);
    }
    for (const k of Object.keys(aggMemStats)) aggMemStats[k] += m.memStats[k];
    if (m.branchHints.sections > 0) bhMods++;
    bhTotal += m.branchHints.count;
    bhOverhead += m.branchHints.overheadBytes;
    if (m.branchHints.valid) bhValid++;
    else {
      for (const e of m.branchHints.errors) bhErrors.push({ module: m.path, error: e });
    }
    for (const e of m.decodeErrors) decodeErrors.push({ module: m.path, error: e });

    for (const [k, v] of Object.entries(m.opcodes)) aggOpcodes[k] = (aggOpcodes[k] ?? 0) + v;
    for (const k of Object.keys(aggCategories)) aggCategories[k] += m.categories[k];
    for (const k of Object.keys(aggFeatures)) {
      aggFeatures[k] += m.features[k];
      if (m.features[k] > 0) aggFeatureMods[k]++;
    }
    for (const k of Object.keys(aggLocals)) aggLocals[k] += m.locals[k];
    for (const fl of m.perFuncLocals) {
      for (const k of Object.keys(perFuncLocalArrays)) perFuncLocalArrays[k].push(fl[k]);
    }
  }

  const sortedOps = Object.entries(aggOpcodes).sort((a, b) => b[1] - a[1]);
  const top25 = sortedOps.slice(0, 25).map(([opcode, count]) => ({
    opcode,
    count,
    share_pct: totalOps > 0 ? (count / totalOps) * 100 : 0,
  }));

  let compatibility = null;
  const wasmToolsBin = opts.noValidate ? null : findWasmTools(opts.wasmTools);
  if (wasmToolsBin) {
    const profileResults = [];
    for (const profile of FEATURE_PROFILES) {
      const checks = await runPool(files, opts.parallel, async (f) => {
        const r = await validateOne(wasmToolsBin, f, profile.features, false);
        return { path: relative(dirAbs, f), ...r };
      });
      const valid = checks.filter((c) => c.ok).length;
      const invalidList = checks.filter((c) => !c.ok);
      const reasonCounts = new Map();
      for (const inv of invalidList) {
        const key = inv.error ?? "unknown";
        reasonCounts.set(key, (reasonCounts.get(key) ?? 0) + 1);
      }
      const topReasons = [...reasonCounts.entries()]
        .sort((a, b) => b[1] - a[1])
        .slice(0, 5)
        .map(([reason, count]) => ({ reason, count }));
      profileResults.push({
        id: profile.id,
        label: profile.label,
        features: profile.features,
        valid,
        invalid: invalidList.length,
        top_reasons: topReasons,
        incompatible_modules: invalidList.slice(0, 25),
      });
    }
    compatibility = { wasm_tools: wasmToolsBin, profiles: profileResults };
  }

  const report = {
    version: 1,
    timestamp: new Date().toISOString(),
    dir: dirAbs,
    modules: {
      count: parsed.length,
      total_bytes: totalBytes,
      size_bytes: summarize(parsed.map((m) => m.bytes)),
    },
    functions: {
      count: totalFuncs,
      code_section_bytes: totalCodeBytes,
      code_bytes_per_module: summarize(parsed.map((m) => m.codeSectionBytes)),
    },
    memory: {
      memory64_modules: mem64Mods,
      memory32_modules: parsed.length - mem64Mods,
      shared_modules: sharedMods,
      multi_memory_modules: multiMemMods,
      memories_imported_total: memoriesImportedTotal,
      imported_memories: Object.fromEntries(
        [...importedMemCounts.entries()].sort((a, b) => b[1] - a[1]),
      ),
      ...aggMemStats,
    },
    locals: {
      totals: aggLocals,
      per_function: Object.fromEntries(
        Object.entries(perFuncLocalArrays).map(([k, arr]) => [k, summarize(arr)]),
      ),
    },
    opcodes: {
      total: totalOps,
      unique: sortedOps.length,
      categories: aggCategories,
      top25,
      histogram: Object.fromEntries(sortedOps),
    },
    features: aggFeatures,
    feature_modules: aggFeatureMods,
    branch_hints: {
      modules_with_hints: bhMods,
      total_hints: bhTotal,
      valid_modules: bhValid,
      invalid_modules: parsed.length - bhValid,
      overhead_bytes: bhOverhead,
      overhead_pct: totalBytes > 0 ? (bhOverhead / totalBytes) * 100 : 0,
      errors: bhErrors,
    },
    compatibility,
    decode_errors: decodeErrors,
  };

  const md = renderMarkdown(report);
  if (opts.json) {
    mkdirSync(dirname(resolve(opts.json)), { recursive: true });
    writeFileSync(resolve(opts.json), JSON.stringify(report, null, 2) + "\n");
  }
  if (opts.md) {
    mkdirSync(dirname(resolve(opts.md)), { recursive: true });
    writeFileSync(resolve(opts.md), md + "\n");
  }
  if (!opts.quiet) {
    process.stdout.write(md + "\n");
  }
}

main().catch((e) => {
  console.error(`wasm-audit error: ${e.message}`);
  process.exit(1);
});
