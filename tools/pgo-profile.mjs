#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io> and contributors
// PGO Edge Profiler & I-Cache Hot-Module Layout Planner (`tools/pgo-profile.mjs`).
//
// Parses a directory of dumped kwemu JIT `.wasm` modules (`--dump-jit <dir>`)
// with a zero-dependency Wasm binary decoder (MVP + Multi-Memory `align & 0x40`
// + SIMD + Relaxed-SIMD + Wide-Arithmetic + Tail-Call + Memory64 + Bulk-Memory
// + Atomics + Branch-Hinting), extracts exact entry/member PCs, region structure,
// local counts, opcode mix, `branch_hint` counts, and inter-module constant-PC
// call/exit edges (`i64.const TARGET_PC` / `select` -> `l_npc` local 4),
// computes an I-Cache-optimal function layout ordering (Tarjan SCC + weighted
// Pettis-Hansen hot-chain DFS clustering) for Wave 9 `super_aot.rs`, and emits
// both a concise Markdown summary and machine-readable `pgo-plan.json`.

import {
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  writeFileSync,
} from "node:fs";
import { basename, dirname, join, relative, resolve } from "node:path";
import { fmt, fmtBytes, sha256Hex, summarize } from "./lib/stats.mjs";

const DEC = new TextDecoder();

// kwemu JIT core locals & exit result codes (`src/a64/jit/common.zig`, `src/emu/jitcore.zig`)
const L_NPC = 4;
const L_CODE = 5;
const CODE_DONE = 64;
const CODE_DONE_SIDE = 65;
const CODE_DONE_STOP = 66;
const CODE_SYSCALL = 67;
const CODE_RETRY = 68;
const CODE_CHAIN = 69;
const CODE_V2_XFER = 70;
const CODE_SIDE = 128;

// ---- Wasm Opcode Tables & Operand Arities ------------------------------------

const VALTYPES = {
  0x7f: "i32",
  0x7e: "i64",
  0x7d: "f32",
  0x7c: "f64",
  0x7b: "v128",
  0x70: "funcref",
  0x6f: "externref",
};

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
  0x12: "i64.add128", 0x13: "i64.sub128", 0x14: "i64.mul_wide_s",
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

// SIMD unary opcodes (1 operand -> 1 result); most other SIMD ops are binary (2 -> 1).
const FD_UNARY = new Set([
  0x0f, 0x10, 0x11, 0x12, 0x13, 0x14,
  0x15, 0x16, 0x18, 0x19, 0x1b, 0x1d, 0x1f, 0x21,
  0x4d, 0x53, 0x5e, 0x5f,
  0x60, 0x61, 0x62, 0x63, 0x64,
  0x67, 0x68, 0x69, 0x6a,
  0x7c, 0x7d, 0x7e, 0x7f,
  0x80, 0x81, 0x82, 0x83, 0x87, 0x88, 0x89, 0x8a,
  0xa0, 0xa1, 0xa3, 0xa4, 0xa7, 0xa8, 0xa9, 0xaa,
  0xc0, 0xc1, 0xc3, 0xc4, 0xc7, 0xc8, 0xc9, 0xca,
  0xe0, 0xe1, 0xe3,
  0xec, 0xed, 0xee, 0xef,
  0xf8, 0xf9, 0xfa, 0xfb, 0xfc, 0xfd, 0xfe, 0xff,
  0x101, 0x102, 0x103, 0x104,
]);

const FD_TERNARY = new Set([
  0x52, // v128.bitselect
  0x105, 0x106, 0x107, 0x108, // relaxed madd/nmadd
  0x109, 0x10a, 0x10b, 0x10c, // relaxed laneselect
  0x113, // i32x4.relaxed_dot_i8x16_i7x16_add_s
]);

function hexPc(pc) {
  return "0x" + BigInt.asUintN(64, pc).toString(16);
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
    if (sub >= 0x08 && sub <= 0x0b) return "bulk_mem";
    return "other";
  }
  if (prefix === 0xfe) return "atomics";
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
    if (shift < 32 && (byte & 0x40) !== 0) result |= -(1 << shift);
    return result;
  }
  /** Signed LEB128 i64 returned as unsigned 64-bit BigInt (exact AArch64 PC representation). */
  sleb64U() {
    let result = 0n;
    let shift = 0n;
    let byte = 0;
    for (let i = 0; i < 10; i++) {
      byte = this.u8();
      result |= BigInt(byte & 0x7f) << shift;
      shift += 7n;
      if ((byte & 0x80) === 0) break;
    }
    if (shift < 64n && (byte & 0x40) !== 0) {
      result |= ~0n << shift;
    }
    return BigInt.asUintN(64, result);
  }
  /** Multi-memory memarg: bit 6 (`align & 0x40`) signals explicit u32 memidx. */
  readMemarg() {
    const align = this.uleb32();
    const memidx = (align & 0x40) !== 0 ? this.uleb32() : 0;
    const offset = this.uleb64();
    return { align: align & 0x3f, memidx, offset };
  }
  /** Returns { nParams, nResults } for a block type. */
  readBlockType(types) {
    const first = this.b[this.pos];
    if (first === 0x40) {
      this.pos++;
      return { nParams: 0, nResults: 0 };
    }
    if (VALTYPES[first]) {
      this.pos++;
      return { nParams: 0, nResults: 1 };
    }
    const idx = Number(BigInt.asIntN(64, this.sleb64U()));
    const ty = types[idx];
    return ty ? { nParams: ty.nParams, nResults: ty.nResults } : { nParams: 0, nResults: 0 };
  }
}

function parseCompileIndex(filePath, fallbackIdx) {
  const base = basename(filePath, ".wasm");
  const m = /(\d+)$/.exec(base);
  return m ? Number(m[1]) : fallbackIdx;
}

// ---- Module Decoder & Constant-PC Edge Extractor -----------------------------

function analyzeWasmModule(bytes, relPath, fallbackIdx) {
  if (bytes.length < 8 || bytes[0] !== 0x00 || bytes[1] !== 0x61 || bytes[2] !== 0x73 || bytes[3] !== 0x6d) {
    throw new Error(`not a wasm binary: ${relPath}`);
  }
  const r = new Reader(bytes, 8, bytes.length);
  const sha256 = sha256Hex(bytes);
  const compileIdx = parseCompileIndex(relPath, fallbackIdx);

  const types = []; // { nParams, nResults }
  const importedFuncTypes = [];
  const definedFuncTypes = [];
  const importedMemories = [];
  const exportsList = [];

  let parsedHints = null; // Map<funcIdx, { count, likely, unlikely, offsets }>
  let branchHintsTotal = 0;
  let branchHintsLikely = 0;
  let branchHintsUnlikely = 0;
  let branchHintBytes = 0;
  let branchHintValid = true;
  let seenCode = false;
  let isMemory64 = false;
  let codeSectionBytes = 0;

  const functions = [];
  const localsTotal = { i32: 0, i64: 0, f32: 0, f64: 0, v128: 0, other: 0 };
  const opcodes = Object.create(null);
  const categories = {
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
    bulk_mem: 0,
    other: 0,
  };
  const memStats = {
    mem0_ops: 0,
    mem0_loads: 0,
    mem0_stores: 0,
    mem0_simd: 0,
    mem1_ops: 0,
    mem1_loads: 0,
    mem1_stores: 0,
    mem1_simd: 0,
    mem_other_ops: 0,
  };
  let totalOps = 0;
  const decodeErrors = [];

  // Control-flow & PC extraction accumulators
  const exactOwnPcs = new Set(); // BigInt PCs from code_done_stop (66), code_retry (68), code_v2_xfer (70), targetIf
  const stopPcs = new Set();     // BigInt PCs from code_done_stop (66) / code_retry (68)
  const targetIfPcs = new Set(); // BigInt PCs from `local.get 4; i64.const PC; i64.eq`
  const handbackPcs = [];        // { pc: BigInt, opIdx: number, fnIdx: number }
  const exitSites = [];          // { fnIdx, code, kind, isConst, targets: BigInt[] }
  let hasLoop = false;
  let hasBrTable = false;
  let hasTailCalls = false;
  let hasIndirectCall = false;

  while (!r.eof()) {
    const secStart = r.pos;
    const secId = r.u8();
    const secSize = r.uleb32();
    const secEnd = r.pos + secSize;

    if (secId === 0) {
      const nameLen = r.uleb32();
      const name = DEC.decode(bytes.subarray(r.pos, r.pos + nameLen));
      r.skip(nameLen);
      if (name === "metadata.code.branch_hint") {
        branchHintBytes += secEnd - secStart;
        if (seenCode || parsedHints) branchHintValid = false;
        try {
          parsedHints = new Map();
          const nFuncs = r.uleb32();
          for (let fi = 0; fi < nFuncs; fi++) {
            const funcIdx = r.uleb32();
            const nHints = r.uleb32();
            let likely = 0;
            let unlikely = 0;
            const offsets = [];
            for (let hi = 0; hi < nHints; hi++) {
              const off = r.uleb32();
              const len = r.uleb32();
              const val = len >= 1 ? r.u8() : -1;
              if (len > 1) r.skip(len - 1);
              if (len !== 1 || (val !== 0 && val !== 1)) branchHintValid = false;
              if (val === 1) likely++;
              else if (val === 0) unlikely++;
              offsets.push(off);
            }
            branchHintsTotal += nHints;
            branchHintsLikely += likely;
            branchHintsUnlikely += unlikely;
            parsedHints.set(funcIdx, { count: nHints, likely, unlikely, offsets });
          }
          if (r.pos !== secEnd) branchHintValid = false;
        } catch {
          branchHintValid = false;
        }
      }
    } else if (secId === 1) {
      const nTypes = r.uleb32();
      for (let i = 0; i < nTypes; i++) {
        const form = r.u8();
        if (form === 0x60) {
          const nParams = r.uleb32();
          r.skip(nParams);
          const nResults = r.uleb32();
          r.skip(nResults);
          types.push({ nParams, nResults });
        } else {
          r.pos = secEnd;
          break;
        }
      }
    } else if (secId === 2) {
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
          importedFuncTypes.push(r.uleb32());
        } else if (kind === 0x01) {
          r.u8();
          const flags = r.u8();
          const is64 = (flags & 0x04) !== 0;
          if (is64) r.uleb64(); else r.uleb32();
          if (flags & 0x01) {
            if (is64) r.uleb64(); else r.uleb32();
          }
        } else if (kind === 0x02) {
          const flags = r.u8();
          const is64 = (flags & 0x04) !== 0;
          if (is64) isMemory64 = true;
          const min = is64 ? r.uleb64() : BigInt(r.uleb32());
          const max = flags & 0x01 ? (is64 ? r.uleb64() : BigInt(r.uleb32())) : null;
          importedMemories.push({
            index: importedMemories.length,
            module: modName,
            name: impName,
            is64,
            min: Number(min),
            max: max === null ? null : Number(max),
          });
        } else if (kind === 0x03) {
          r.u8();
          r.u8();
        }
      }
    } else if (secId === 3) {
      const nFuncs = r.uleb32();
      for (let i = 0; i < nFuncs; i++) definedFuncTypes.push(r.uleb32());
    } else if (secId === 7) {
      const nExp = r.uleb32();
      for (let i = 0; i < nExp; i++) {
        const nmLen = r.uleb32();
        const nm = DEC.decode(bytes.subarray(r.pos, r.pos + nmLen));
        r.skip(nmLen);
        const kind = r.u8();
        const idx = r.uleb32();
        exportsList.push({ name: nm, kind, index: idx });
      }
    } else if (secId === 10) {
      seenCode = true;
      codeSectionBytes = secSize;
      const nFuncs = r.uleb32();
      const allFuncTypes = [...importedFuncTypes, ...definedFuncTypes];

      for (let fi = 0; fi < nFuncs; fi++) {
        const bodySize = r.uleb32();
        const bodyStart = r.pos;
        const bodyEnd = bodyStart + bodySize;
        const fr = new Reader(bytes, bodyStart, bodyEnd);

        const fnLocals = { i32: 0, i64: 0, f32: 0, f64: 0, v128: 0, other: 0 };
        const nDecls = fr.uleb32();
        for (let g = 0; g < nDecls; g++) {
          const cnt = fr.uleb32();
          const vt = fr.u8();
          const tname = VALTYPES[vt] ?? "other";
          fnLocals[tname] = (fnLocals[tname] ?? 0) + cnt;
          localsTotal[tname] = (localsTotal[tname] ?? 0) + cnt;
        }
        const totalFnLocals =
          fnLocals.i32 + fnLocals.i64 + fnLocals.f32 + fnLocals.f64 + fnLocals.v128 + fnLocals.other;

        const fnTypeIdx = definedFuncTypes[fi] ?? 0;
        const fnType = types[fnTypeIdx] ?? { nParams: 0, nResults: 0 };
        const fnHints = parsedHints?.get(fi) ?? { count: 0, likely: 0, unlikely: 0, offsets: [] };

        let fnOps = 0;
        let fnMem0 = 0;
        let fnMem1 = 0;
        let fnLoops = 0;
        let fnBrTables = 0;
        const fnCalls = [];
        const fnTailCalls = [];
        const fnOwnPcs = new Set();

        // Abstract operand stack + control-frame stack for exact l_npc/l_code extraction
        const DYN = { k: "dyn" };
        const stack = [];
        const frames = [{ kind: "func", base: 0, nResults: fnType.nResults, unreachable: false }];
        let pendingNpc = null;

        const popN = (n) => {
          const top = frames[frames.length - 1];
          const base = top ? top.base : 0;
          const out = new Array(n);
          for (let i = n - 1; i >= 0; i--) {
            if (stack.length > base) out[i] = stack.pop();
            else out[i] = DYN;
          }
          return out;
        };
        const pop1 = () => {
          const top = frames[frames.length - 1];
          const base = top ? top.base : 0;
          return stack.length > base ? stack.pop() : DYN;
        };
        const push1 = (v) => stack.push(v);
        const markUnreachable = () => {
          const top = frames[frames.length - 1];
          if (top) {
            stack.length = top.base;
            top.unreachable = true;
          }
          pendingNpc = null;
        };

        const recordMem = (ma, isLoad, isStore, isSimd) => {
          if (ma.memidx === 0) {
            memStats.mem0_ops++;
            fnMem0++;
            if (isLoad) memStats.mem0_loads++;
            if (isStore) memStats.mem0_stores++;
            if (isSimd) memStats.mem0_simd++;
          } else if (ma.memidx === 1) {
            memStats.mem1_ops++;
            fnMem1++;
            if (isLoad) memStats.mem1_loads++;
            if (isStore) memStats.mem1_stores++;
            if (isSimd) memStats.mem1_simd++;
          } else {
            memStats.mem_other_ops++;
          }
        };

        const extractConstTargets = (val) => {
          if (!val) return { isConst: false, targets: [], isSelect: false };
          if (val.k === "const") return { isConst: true, targets: [val.v], isSelect: false };
          if (val.k === "select") {
            const out = [];
            let allConst = true;
            for (const branch of [val.a, val.b]) {
              if (branch && branch.k === "const") out.push(branch.v);
              else allConst = false;
            }
            return { isConst: allConst && out.length > 0, targets: out, isSelect: true };
          }
          return { isConst: false, targets: [], isSelect: false };
        };

        const commitExit = (npcVal, codeVal) => {
          const codeNum = codeVal && codeVal.k === "const" ? Number(codeVal.v) : null;
          if (codeNum === null) return;
          const info = extractConstTargets(npcVal);

          if (codeNum === CODE_DONE_STOP || codeNum === CODE_RETRY) {
            for (const pc of info.targets) {
              stopPcs.add(pc);
              exactOwnPcs.add(pc);
              fnOwnPcs.add(pc);
            }
            return;
          }
          if (codeNum === CODE_V2_XFER) {
            for (const pc of info.targets) {
              exactOwnPcs.add(pc);
              fnOwnPcs.add(pc);
            }
            return;
          }
          if (codeNum === CODE_CHAIN) return;
          if (codeNum >= 0 && codeNum < CODE_DONE) {
            for (const pc of info.targets) {
              handbackPcs.push({ pc, opIdx: codeNum, fnIdx: fi });
            }
            return;
          }

          // Inter-module exit: CODE_DONE (64), CODE_DONE_SIDE (65), CODE_SYSCALL (67), CODE_SIDE+k (>=128)
          let kind = "done";
          if (codeNum === CODE_DONE_SIDE || codeNum >= CODE_SIDE) kind = "side";
          else if (codeNum === CODE_SYSCALL) kind = "syscall";
          else if (info.isSelect) kind = "select";

          exitSites.push({
            fnIdx: fi,
            code: codeNum,
            kind,
            isConst: info.isConst,
            isSelect: info.isSelect,
            targets: info.targets,
          });
        };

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
              if (sub <= 0x07) {
                pop1();
                push1(DYN);
              } else if (sub === 0x08 || sub === 0x0a || sub === 0x0c || sub === 0x0e) {
                fr.uleb32();
                fr.uleb32();
                popN(3);
              } else if (sub === 0x09 || sub === 0x0d) {
                fr.uleb32();
              } else if (sub === 0x0b || sub === 0x11) {
                fr.uleb32();
                popN(3);
              } else if (sub === 0x0f) {
                fr.uleb32();
                popN(2);
                push1(DYN);
              } else if (sub === 0x10) {
                fr.uleb32();
                push1(DYN);
              } else if (sub === 0x12 || sub === 0x13) {
                popN(4);
                push1(DYN);
                push1(DYN);
              } else if (sub === 0x14 || sub === 0x15 || sub === 0x16) {
                popN(2);
                push1(DYN);
                push1(DYN);
              }
            } else if (op === 0xfd) {
              prefix = 0xfd;
              sub = fr.uleb32();
              name = FD_OPS[sub] ?? (sub >= 0x100 ? `relaxed_simd.0x${sub.toString(16)}` : `simd.0x${sub.toString(16)}`);
              if ((sub >= 0x00 && sub <= 0x0a) || sub === 0x5c || sub === 0x5d) {
                recordMem(fr.readMemarg(), true, false, true);
                pop1();
                push1(DYN);
              } else if (sub === 0x0b) {
                recordMem(fr.readMemarg(), false, true, true);
                popN(2);
              } else if (sub === 0x0c) {
                fr.skip(16);
                push1(DYN);
              } else if (sub === 0x0d) {
                fr.skip(16);
                popN(2);
                push1(DYN);
              } else if (sub >= 0x15 && sub <= 0x22) {
                fr.u8();
                if (FD_UNARY.has(sub)) {
                  pop1();
                  push1(DYN);
                } else {
                  popN(2);
                  push1(DYN);
                }
              } else if (sub >= 0x54 && sub <= 0x57) {
                recordMem(fr.readMemarg(), true, false, true);
                fr.u8();
                popN(2);
                push1(DYN);
              } else if (sub >= 0x58 && sub <= 0x5b) {
                recordMem(fr.readMemarg(), false, true, true);
                fr.u8();
                popN(2);
              } else if (FD_TERNARY.has(sub)) {
                popN(3);
                push1(DYN);
              } else if (FD_UNARY.has(sub)) {
                pop1();
                push1(DYN);
              } else {
                popN(2);
                push1(DYN);
              }
            } else if (op === 0xfe) {
              prefix = 0xfe;
              sub = fr.uleb32();
              name = `atomic.0x${sub.toString(16)}`;
              if (sub === 0x03) {
                fr.u8();
              } else {
                recordMem(fr.readMemarg(), false, false, false);
                if (sub === 0x00) { popN(2); push1(DYN); }
                else if (sub === 0x01 || sub === 0x02) { popN(3); push1(DYN); }
                else if (sub >= 0x10 && sub <= 0x16) { pop1(); push1(DYN); }
                else if (sub >= 0x17 && sub <= 0x1d) { popN(2); }
                else if (sub >= 0x48 && sub <= 0x4e) { popN(3); push1(DYN); }
                else { popN(2); push1(DYN); }
              }
            } else {
              name = SINGLE_BYTE_OPS[op] ?? `op.0x${op.toString(16)}`;
              switch (op) {
                case 0x00: // unreachable
                  markUnreachable();
                  break;
                case 0x01: // nop
                  break;
                case 0x02: // block
                case 0x03: // loop
                case 0x04: { // if
                  const bt = fr.readBlockType(types);
                  if (op === 0x04) pop1();
                  if (op === 0x03) { hasLoop = true; fnLoops++; }
                  const base = Math.max(0, stack.length - bt.nParams);
                  frames.push({ kind: name, base, nParams: bt.nParams, nResults: bt.nResults, unreachable: false });
                  pendingNpc = null;
                  break;
                }
                case 0x05: { // else
                  const top = frames[frames.length - 1];
                  if (top) {
                    stack.length = top.base;
                    top.unreachable = false;
                  }
                  pendingNpc = null;
                  break;
                }
                case 0x0b: { // end
                  const finished = frames.pop();
                  if (finished) {
                    stack.length = finished.base;
                    for (let k = 0; k < finished.nResults; k++) push1(DYN);
                  }
                  pendingNpc = null;
                  break;
                }
                case 0x0c: // br
                  fr.uleb32();
                  markUnreachable();
                  break;
                case 0x0d: // br_if
                  fr.uleb32();
                  pop1();
                  pendingNpc = null;
                  break;
                case 0x0e: { // br_table
                  const n = fr.uleb32();
                  for (let t = 0; t <= n; t++) fr.uleb32();
                  pop1();
                  hasBrTable = true;
                  fnBrTables++;
                  markUnreachable();
                  break;
                }
                case 0x0f: // return
                  markUnreachable();
                  break;
                case 0x10: // call
                case 0x12: { // return_call
                  const fidx = fr.uleb32();
                  const ty = types[allFuncTypes[fidx] ?? 0] ?? { nParams: 0, nResults: 0 };
                  popN(ty.nParams);
                  if (op === 0x12) {
                    hasTailCalls = true;
                    fnTailCalls.push(fidx);
                    markUnreachable();
                  } else {
                    fnCalls.push(fidx);
                    for (let k = 0; k < ty.nResults; k++) push1(DYN);
                  }
                  break;
                }
                case 0x11: // call_indirect
                case 0x13: { // return_call_indirect
                  const tidx = fr.uleb32();
                  fr.uleb32(); // tableidx
                  const ty = types[tidx] ?? { nParams: 0, nResults: 0 };
                  popN(ty.nParams + 1);
                  hasIndirectCall = true;
                  if (op === 0x13) {
                    hasTailCalls = true;
                    markUnreachable();
                  } else {
                    for (let k = 0; k < ty.nResults; k++) push1(DYN);
                  }
                  break;
                }
                case 0x1a: // drop
                  pop1();
                  break;
                case 0x1b: // select
                case 0x1c: { // select.t
                  if (op === 0x1c) {
                    const n = fr.uleb32();
                    fr.skip(n);
                  }
                  const [a, b] = popN(3); // [val_if_true, val_if_false, cond]
                  push1({ k: "select", a, b });
                  break;
                }
                case 0x20: { // local.get
                  const idx = fr.uleb32();
                  push1(idx === L_NPC ? { k: "l_npc" } : { k: "local", idx });
                  break;
                }
                case 0x21: { // local.set
                  const idx = fr.uleb32();
                  const val = pop1();
                  if (idx === L_NPC) {
                    pendingNpc = val;
                  } else if (idx === L_CODE && pendingNpc !== null) {
                    commitExit(pendingNpc, val);
                    pendingNpc = null;
                  }
                  break;
                }
                case 0x22: { // local.tee
                  const idx = fr.uleb32();
                  const val = pop1();
                  if (idx === L_NPC) {
                    pendingNpc = val;
                  } else if (idx === L_CODE && pendingNpc !== null) {
                    commitExit(pendingNpc, val);
                    pendingNpc = null;
                  }
                  push1(val);
                  break;
                }
                case 0x23: // global.get
                  fr.uleb32();
                  push1(DYN);
                  break;
                case 0x24: // global.set
                  fr.uleb32();
                  pop1();
                  break;
                case 0x25: // table.get
                  fr.uleb32();
                  pop1();
                  push1(DYN);
                  break;
                case 0x26: // table.set
                  fr.uleb32();
                  popN(2);
                  break;
                case 0x3f: // memory.size
                  fr.uleb32();
                  push1(DYN);
                  break;
                case 0x40: // memory.grow
                  fr.uleb32();
                  pop1();
                  push1(DYN);
                  break;
                case 0x41: { // i32.const
                  const v = fr.sleb32();
                  push1({ k: "const32", v });
                  break;
                }
                case 0x42: { // i64.const
                  const v = fr.sleb64U();
                  push1({ k: "const", v });
                  break;
                }
                case 0x43:
                  fr.skip(4);
                  push1(DYN);
                  break;
                case 0x44:
                  fr.skip(8);
                  push1(DYN);
                  break;
                case 0x51: { // i64.eq — detect `targetIf`: local.get 4; i64.const MEMBER_PC; i64.eq
                  const [lhs, rhs] = popN(2);
                  if (lhs.k === "l_npc" && rhs.k === "const") {
                    targetIfPcs.add(rhs.v);
                    exactOwnPcs.add(rhs.v);
                    fnOwnPcs.add(rhs.v);
                  } else if (rhs.k === "l_npc" && lhs.k === "const") {
                    targetIfPcs.add(lhs.v);
                    exactOwnPcs.add(lhs.v);
                    fnOwnPcs.add(lhs.v);
                  }
                  push1(DYN);
                  break;
                }
                case 0xd0:
                case 0xd2:
                  fr.uleb32();
                  push1(DYN);
                  break;
                case 0xd1:
                  pop1();
                  push1(DYN);
                  break;
                default:
                  if (op >= 0x28 && op <= 0x35) {
                    recordMem(fr.readMemarg(), true, false, false);
                    pop1();
                    push1(DYN);
                  } else if (op >= 0x36 && op <= 0x3e) {
                    recordMem(fr.readMemarg(), false, true, false);
                    popN(2);
                  } else if (
                    op === 0x45 || op === 0x50 ||
                    (op >= 0x67 && op <= 0x69) || (op >= 0x79 && op <= 0x7b) ||
                    (op >= 0x8b && op <= 0x91) || (op >= 0x99 && op <= 0x9f) ||
                    (op >= 0xa7 && op <= 0xc4)
                  ) {
                    pop1();
                    push1(DYN);
                  } else if (
                    (op >= 0x46 && op <= 0x4f) || (op >= 0x51 && op <= 0x66) ||
                    (op >= 0x6a && op <= 0x78) || (op >= 0x7c && op <= 0x8a) ||
                    (op >= 0x92 && op <= 0x98) || (op >= 0xa0 && op <= 0xa6)
                  ) {
                    popN(2);
                    push1(DYN);
                  }
                  break;
              }
            }

            opcodes[name] = (opcodes[name] ?? 0) + 1;
            const cat = classifyOpcode(name, prefix, sub);
            categories[cat]++;
            totalOps++;
            fnOps++;
          }
        } catch (e) {
          decodeErrors.push(`fn=${fi}: ${e.message}`);
        }

        functions.push({
          index: fi,
          type_idx: fnTypeIdx,
          body_bytes: bodySize,
          total_ops: fnOps,
          locals: fnLocals,
          total_locals: totalFnLocals,
          branch_hints: fnHints.count,
          branch_hints_likely: fnHints.likely,
          branch_hints_unlikely: fnHints.unlikely,
          mem0_ops: fnMem0,
          mem1_ops: fnMem1,
          loops: fnLoops,
          br_tables: fnBrTables,
          internal_calls: fnCalls,
          internal_tail_calls: fnTailCalls,
          member_pcs: [...fnOwnPcs].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0)).map(hexPc),
        });

        r.pos = bodyEnd;
      }
    }

    r.pos = secEnd;
  }

  // Classify module structure
  const isV2 =
    functions.length > 1 &&
    definedFuncTypes.length === functions.length &&
    definedFuncTypes.every((t) => t === 0) &&
    functions[0].total_locals === 0;
  let kind;
  if (isV2) kind = "region-v2";
  else if (stopPcs.size >= 2 || hasBrTable || targetIfPcs.size >= 2) kind = "region-v1";
  else if (stopPcs.size === 1 && hasLoop) kind = "self-loop";
  else kind = "single-block";

  // Infer entry PC(s) when single-block has no code_done_stop (use handback op 0 or min pc - 4*k)
  const inferredOwnPcs = new Set();
  if (exactOwnPcs.size === 0 && handbackPcs.length > 0) {
    let bestStart = null;
    for (const hb of handbackPcs) {
      const cand = BigInt.asUintN(64, hb.pc - 4n * BigInt(hb.opIdx));
      if (hb.opIdx === 0) {
        bestStart = hb.pc;
        break;
      }
      if (bestStart === null || cand < bestStart) bestStart = cand;
    }
    if (bestStart !== null) inferredOwnPcs.add(bestStart);
  }

  const allOwnPcs = new Set([...exactOwnPcs, ...inferredOwnPcs]);
  const sortedOwnPcs = [...allOwnPcs].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  const primaryPc = sortedOwnPcs.length > 0 ? sortedOwnPcs[0] : null;
  const pcConfidence = exactOwnPcs.size > 0 ? "exact" : inferredOwnPcs.size > 0 ? "inferred_handback" : "unknown";

  // Separate self-edges vs inter-module exits
  let constExitSites = 0;
  let dynExitSites = 0;
  let selectExitSites = 0;
  const rawEdges = []; // { targetPc: BigInt, kind, fnIdx, code }
  for (const ex of exitSites) {
    if (ex.isConst) {
      constExitSites++;
      if (ex.isSelect) selectExitSites++;
      for (const targetPc of ex.targets) {
        if (!allOwnPcs.has(targetPc)) {
          rawEdges.push({ targetPc, kind: ex.kind, fnIdx: ex.fnIdx, code: ex.code });
        }
      }
    } else {
      dynExitSites++;
      // Partial select (one const arm, one dyn arm)
      for (const targetPc of ex.targets) {
        if (!allOwnPcs.has(targetPc)) {
          rawEdges.push({ targetPc, kind: ex.kind, fnIdx: ex.fnIdx, code: ex.code });
        }
      }
    }
  }

  return {
    file: relPath,
    sha256,
    compile_idx: compileIdx,
    kind,
    wasm_bytes: bytes.length,
    code_bytes: codeSectionBytes,
    func_count: functions.length,
    v2_clusters: isV2 ? functions.length - 1 : 0,
    is_memory64: isMemory64,
    is_multi_memory: importedMemories.length > 1,
    imported_memories: importedMemories,
    exports: exportsList.map((e) => e.name),
    total_ops: totalOps,
    locals: localsTotal,
    opcodes,
    categories,
    mem_stats: memStats,
    branch_hints: {
      total: branchHintsTotal,
      likely: branchHintsLikely,
      unlikely: branchHintsUnlikely,
      bytes: branchHintBytes,
      valid: branchHintValid,
    },
    has_loop: hasLoop,
    has_br_table: hasBrTable,
    has_tail_calls: hasTailCalls,
    has_indirect_call: hasIndirectCall,
    pc_confidence: pcConfidence,
    primary_pc: primaryPc,
    own_pcs: sortedOwnPcs,
    stop_pc_count: stopPcs.size,
    handback_count: handbackPcs.length,
    exit_sites_total: constExitSites + dynExitSites,
    const_exit_sites: constExitSites,
    select_exit_sites: selectExitSites,
    dyn_exit_sites: dynExitSites,
    raw_edges: rawEdges,
    functions,
    decode_errors: decodeErrors,
  };
}

// ---- Optional `-Dkwemu-stats` Parser -----------------------------------------

function loadStatsContext(statsPath, targetCase, targetBackend) {
  if (!statsPath) return null;
  const raw = readFileSync(statsPath, "utf8");
  if (raw.trim().startsWith("{")) {
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed.rows)) {
      let rows = parsed.rows;
      if (targetCase) rows = rows.filter((r) => r.case === targetCase);
      if (targetBackend) rows = rows.filter((r) => r.backend === targetBackend);
      if (rows.length === 0) return { source: statsPath, matched: false, rows: [] };
      const row = rows[0];
      const mins = (row.instret ?? 0) / 1e6;
      const ent = row.jx?.entries ?? 0;
      const hb = row.jx?.handbacks ?? 0;
      const hops = row.jx?.region_hops ?? 0;
      const chained = row.jx?.chained ?? 0;
      const v2x = row.jx?.v2_xfer ?? 0;
      return {
        source: statsPath,
        matched: true,
        case: row.case,
        backend: row.backend,
        instret: row.instret ?? 0,
        mips: row.mips ?? 0,
        exec_ms: row.exec_ms ?? 0,
        compile_ms: row.compile_ms ?? 0,
        jit_compiles: row.jit_compiles ?? 0,
        jit_bytes: row.jit_bytes ?? 0,
        entries: ent,
        handbacks: hb,
        handbacks_per_minsn: mins > 0 ? hb / mins : 0,
        region_hops: hops,
        chained,
        v2_xfer: v2x,
        chained_per_entry: ent > 0 ? chained / ent : 0,
        region_hops_per_entry: ent > 0 ? hops / ent : 0,
        walks_r: row.stats?.walks_r ?? 0,
        walks_w: row.stats?.walks_w ?? 0,
        walks_x: row.stats?.walks_x ?? 0,
        decoded: row.stats?.decoded ?? 0,
        lookups_slow: row.stats?.lookups_slow ?? 0,
        generic: row.stats?.generic ?? 0,
        top_ops: (row.top_ops ?? []).slice(0, 10),
      };
    }
  }

  // Raw stderr log containing [kwemu-stats] / [kwemu-jx] / [kwemu]
  const ctx = { source: statsPath, matched: false };
  const mKw = /\[kwemu\]\s+instret=(\d+)\s+time=(\d+)ms\s+MIPS=([\d.]+)/.exec(raw);
  if (mKw) {
    ctx.matched = true;
    ctx.instret = Number(mKw[1]);
    ctx.exec_ms = Number(mKw[2]);
    ctx.mips = Number(mKw[3]);
  }
  const mJx =
    /\[kwemu-jx\]\s+entries=(\d+)\s+handbacks=(\d+)\s+region_hops=(\d+)\s+chained=(\d+)\s+chain_left=(\d+)\s+v2_xfer=(\d+)\s+split=(\d+)\s+fill=(\d+)/.exec(
      raw,
    );
  if (mJx) {
    ctx.matched = true;
    ctx.entries = Number(mJx[1]);
    ctx.handbacks = Number(mJx[2]);
    ctx.region_hops = Number(mJx[3]);
    ctx.chained = Number(mJx[4]);
    ctx.v2_xfer = Number(mJx[6]);
    ctx.chained_per_entry = ctx.entries > 0 ? ctx.chained / ctx.entries : 0;
    ctx.region_hops_per_entry = ctx.entries > 0 ? ctx.region_hops / ctx.entries : 0;
  }
  const mSt =
    /\[kwemu-stats\]\s+lookups_slow=(\d+)\s+revalidated=(\d+)\s+decoded=(\d+)\s+resets=(\d+)\s+blocks=(\d+)\s+block_insns=(\d+)\s+single_steps=(\d+)\s+walks r\/w\/x=(\d+)\/(\d+)\/(\d+)\s+generic=(\d+)/.exec(
      raw,
    );
  if (mSt) {
    ctx.matched = true;
    ctx.lookups_slow = Number(mSt[1]);
    ctx.decoded = Number(mSt[3]);
    ctx.walks_r = Number(mSt[8]);
    ctx.walks_w = Number(mSt[9]);
    ctx.walks_x = Number(mSt[10]);
    ctx.generic = Number(mSt[11]);
  }
  return ctx;
}

// ---- CFG Construction, Tarjan SCC & Pettis-Hansen I-Cache Layout -------------

const EDGE_WEIGHT_BY_KIND = {
  done: 3.0,
  select: 2.0,
  side: 1.0,
  syscall: 0.5,
};

function computeTarjanSCC(nodeCount, adj) {
  let nextIndex = 0;
  const indices = new Int32Array(nodeCount).fill(-1);
  const lowlink = new Int32Array(nodeCount).fill(0);
  const onStack = new Uint8Array(nodeCount);
  const stack = [];
  const sccs = [];

  // Iterative Tarjan to avoid call-stack overflow on large module directories
  for (let start = 0; start < nodeCount; start++) {
    if (indices[start] !== -1) continue;
    const callStack = [{ u: start, ei: 0 }];
    indices[start] = lowlink[start] = nextIndex++;
    stack.push(start);
    onStack[start] = 1;

    while (callStack.length > 0) {
      const frame = callStack[callStack.length - 1];
      const u = frame.u;
      const neighbors = adj[u];
      if (frame.ei < neighbors.length) {
        const v = neighbors[frame.ei++].to;
        if (indices[v] === -1) {
          indices[v] = lowlink[v] = nextIndex++;
          stack.push(v);
          onStack[v] = 1;
          callStack.push({ u: v, ei: 0 });
        } else if (onStack[v]) {
          if (indices[v] < lowlink[u]) lowlink[u] = indices[v];
        }
      } else {
        callStack.pop();
        if (callStack.length > 0) {
          const parent = callStack[callStack.length - 1].u;
          if (lowlink[u] < lowlink[parent]) lowlink[parent] = lowlink[u];
        }
        if (lowlink[u] === indices[u]) {
          const comp = [];
          while (true) {
            const w = stack.pop();
            onStack[w] = 0;
            comp.push(w);
            if (w === u) break;
          }
          sccs.push(comp);
        }
      }
    }
  }
  return sccs;
}

function buildPgoPlan(modules, { keepSuperseded, clusterBudgetBytes }) {
  // Sort by compile index (chronological JIT compilation order)
  const ordered = [...modules].sort((a, b) => a.compile_idx - b.compile_idx);

  // Deduplicate superseded modules: a module whose entire set of known entry PCs
  // is later covered by a newer (typically grown-region) module is marked superseded.
  const latestOwnerByPc = new Map(); // BigInt -> module index in `ordered`
  const ownersByPc = new Map(); // BigInt -> number[]
  for (let i = 0; i < ordered.length; i++) {
    for (const pc of ordered[i].own_pcs) {
      latestOwnerByPc.set(pc, i);
      let list = ownersByPc.get(pc);
      if (!list) {
        list = [];
        ownersByPc.set(pc, list);
      }
      list.push(i);
    }
  }

  const supersededSet = new Set();
  const growthGenerations = new Int32Array(ordered.length).fill(1);
  if (!keepSuperseded) {
    for (let i = 0; i < ordered.length; i++) {
      const m = ordered[i];
      if (m.own_pcs.length === 0) continue;
      // Superseded iff every known PC of m is owned by some strictly later module
      let allCoveredLater = true;
      const supersedingTargets = new Set();
      for (const pc of m.own_pcs) {
        const latest = latestOwnerByPc.get(pc);
        if (latest === undefined || latest <= i) {
          allCoveredLater = false;
          break;
        }
        supersedingTargets.add(latest);
      }
      if (allCoveredLater) {
        supersededSet.add(i);
        for (const t of supersedingTargets) growthGenerations[t]++;
      }
    }
  }

  const active = [];
  const activePcOwner = new Map(); // BigInt -> activeIdx
  for (let i = 0; i < ordered.length; i++) {
    if (supersededSet.has(i)) continue;
    const aIdx = active.length;
    const mod = ordered[i];
    active.push({
      activeIdx: aIdx,
      mod,
      growth_generations: growthGenerations[i],
    });
    for (const pc of mod.own_pcs) {
      activePcOwner.set(pc, aIdx);
    }
  }

  // Resolve inter-module constant-PC edges across active modules
  const n = active.length;
  const adjMap = Array.from({ length: n }, () => new Map()); // toIdx -> { count, baseWeight, kinds: Set, targetPcs: Set }
  const inDegree = new Int32Array(n);
  const outDegree = new Int32Array(n);
  const unresolvedTargets = new Map(); // hexPc -> count

  let constEdgesTotal = 0;
  let resolvedEdgesTotal = 0;
  let unresolvedEdgesTotal = 0;

  for (let u = 0; u < n; u++) {
    const mod = active[u].mod;
    for (const edge of mod.raw_edges) {
      constEdgesTotal++;
      const v = activePcOwner.get(edge.targetPc);
      if (v !== undefined && v !== u) {
        resolvedEdgesTotal++;
        let rec = adjMap[u].get(v);
        if (!rec) {
          rec = { to: v, count: 0, baseWeight: 0, kinds: new Set(), targetPcs: new Set() };
          adjMap[u].set(v, rec);
        }
        rec.count++;
        rec.baseWeight += EDGE_WEIGHT_BY_KIND[edge.kind] ?? 1.0;
        rec.kinds.add(edge.kind);
        rec.targetPcs.add(edge.targetPc);
      } else if (v === undefined) {
        unresolvedEdgesTotal++;
        const k = hexPc(edge.targetPc);
        unresolvedTargets.set(k, (unresolvedTargets.get(k) ?? 0) + 1);
      }
    }
  }

  // Compute node degrees & structural PGO heat score
  for (let u = 0; u < n; u++) {
    for (const [v, rec] of adjMap[u].entries()) {
      outDegree[u] += rec.count;
      inDegree[v] += rec.count;
    }
  }

  const maxCompileIdx = Math.max(1, ...active.map((a) => a.mod.compile_idx));
  const heat = new Float64Array(n);
  for (let u = 0; u < n; u++) {
    const m = active[u].mod;
    const kindBonus =
      m.kind === "region-v2" ? 4.0 :
      m.kind === "region-v1" ? 3.5 :
      m.kind === "self-loop" ? 3.0 : 1.0;
    const earlinessBonus = 1.0 + 1.5 * (1.0 - m.compile_idx / (maxCompileIdx + 1));
    const growthBonus = 1.0 + 0.85 * Math.max(0, active[u].growth_generations - 1);
    const loopBonus = m.has_loop ? 1.5 : 1.0;
    const degreeBonus = 1.0 + Math.log2(1 + inDegree[u] * 2 + outDegree[u]);
    const memberBonus = 1.0 + 0.25 * Math.min(16, Math.max(1, m.own_pcs.length));
    heat[u] = Number((kindBonus * earlinessBonus * growthBonus * loopBonus * degreeBonus * memberBonus).toFixed(3));
  }

  // Build weighted adjacency lists
  const adj = Array.from({ length: n }, (_, u) =>
    [...adjMap[u].values()]
      .map((rec) => ({
        to: rec.to,
        count: rec.count,
        weight: rec.baseWeight * Math.sqrt(heat[u] * heat[rec.to]),
        kinds: [...rec.kinds].sort(),
        targetPcs: [...rec.targetPcs].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0)).map(hexPc),
      }))
      .sort((a, b) => b.weight - a.weight || b.count - a.count || a.to - b.to),
  );

  // Tarjan SCC on resolved inter-module CFG
  const sccs = computeTarjanSCC(n, adj);
  const nodeScc = new Int32Array(n);
  sccs.forEach((comp, sid) => {
    for (const u of comp) nodeScc[u] = sid;
  });

  // Condensation DAG between SCCs
  const sccCount = sccs.length;
  const sccHeat = new Float64Array(sccCount);
  const sccAdjMap = Array.from({ length: sccCount }, () => new Map());
  const sccInWeight = new Float64Array(sccCount);

  for (let sid = 0; sid < sccCount; sid++) {
    let h = 0;
    for (const u of sccs[sid]) {
      h += heat[u];
      for (const e of adj[u]) {
        const tsid = nodeScc[e.to];
        if (tsid === sid) {
          h += e.weight * 0.5; // internal cycle bonus
        } else {
          sccAdjMap[sid].set(tsid, (sccAdjMap[sid].get(tsid) ?? 0) + e.weight);
          sccInWeight[tsid] += e.weight;
        }
      }
    }
    sccHeat[sid] = h;
  }

  // Order SCCs: pick hottest unplaced SCC (favoring roots with heavy outgoing chains),
  // then greedily chain into heaviest unplaced successor SCC (hot-cluster spatial locality).
  const sccPlaced = new Uint8Array(sccCount);
  const sccOrder = [];
  const sccsByHeat = Array.from({ length: sccCount }, (_, i) => i).sort(
    (a, b) => sccHeat[b] - sccHeat[a] || sccs[b].length - sccs[a].length || a - b,
  );

  for (const seed of sccsByHeat) {
    if (sccPlaced[seed]) continue;
    let cur = seed;
    while (cur !== -1 && !sccPlaced[cur]) {
      sccPlaced[cur] = 1;
      sccOrder.push(cur);
      // Pick heaviest unplaced successor SCC
      let bestNext = -1;
      let bestW = -1;
      for (const [nextSid, w] of sccAdjMap[cur].entries()) {
        if (!sccPlaced[nextSid] && w > bestW) {
          bestW = w;
          bestNext = nextSid;
        }
      }
      cur = bestNext;
    }
  }

  // Inside each SCC, order nodes via weighted greedy DFS hot-chain traversal
  const finalOrder = []; // array of activeIdx
  const nodeVisited = new Uint8Array(n);

  for (const sid of sccOrder) {
    const comp = sccs[sid];
    const inComp = new Set(comp);
    // Entry preference: highest incoming weight from ALREADY placed nodes, else highest heat
    const compSorted = [...comp].sort((a, b) => heat[b] - heat[a] || active[a].mod.compile_idx - active[b].mod.compile_idx);
    for (const startNode of compSorted) {
      if (nodeVisited[startNode]) continue;
      // Iterative greedy hot-chain DFS inside the SCC
      const dfsStack = [startNode];
      while (dfsStack.length > 0) {
        const u = dfsStack.pop();
        if (nodeVisited[u]) continue;
        nodeVisited[u] = 1;
        finalOrder.push(u);
        // Push unvisited neighbors in reverse weight order so heaviest edge is popped NEXT (adjacent!)
        const nexts = adj[u].filter((e) => inComp.has(e.to) && !nodeVisited[e.to]);
        for (let i = nexts.length - 1; i >= 0; i--) {
          dfsStack.push(nexts[i].to);
        }
      }
    }
  }

  // Group ordered functions into I-Cache clusters (respecting SCC boundaries & clusterBudgetBytes)
  const orderPos = new Int32Array(n);
  finalOrder.forEach((aIdx, pos) => {
    orderPos[aIdx] = pos;
  });

  const clusters = [];
  let curCluster = null;
  let cumCodeBytes = 0;

  const superModuleOrder = finalOrder.map((aIdx, pos) => {
    const entry = active[aIdx];
    const m = entry.mod;
    const sid = nodeScc[aIdx];
    const needNewCluster =
      !curCluster ||
      (curCluster.code_bytes > 0 && curCluster.code_bytes + m.code_bytes > clusterBudgetBytes && curCluster.scc_ids[curCluster.scc_ids.length - 1] !== sid);
    if (needNewCluster) {
      curCluster = {
        cluster_id: clusters.length,
        start_order: pos,
        end_order: pos,
        module_count: 0,
        func_count: 0,
        code_bytes: 0,
        wasm_bytes: 0,
        total_heat: 0,
        scc_ids: [],
      };
      clusters.push(curCluster);
    }
    curCluster.end_order = pos;
    curCluster.module_count++;
    curCluster.func_count += m.func_count;
    curCluster.code_bytes += m.code_bytes;
    curCluster.wasm_bytes += m.wasm_bytes;
    curCluster.total_heat = Number((curCluster.total_heat + heat[aIdx]).toFixed(3));
    if (!curCluster.scc_ids.includes(sid)) curCluster.scc_ids.push(sid);

    cumCodeBytes += m.code_bytes;

    const directTargets = adj[aIdx].map((e) => {
      const targetMod = active[e.to].mod;
      const targetClusterHints = e.targetPcs.map((pcHex) => {
        const fn = targetMod.functions.find((f) => f.member_pcs.includes(pcHex));
        return { pc: pcHex, func_idx: fn ? fn.index : 0 };
      });
      return {
        target_order: orderPos[e.to],
        target_file: targetMod.file,
        target_sha256: targetMod.sha256,
        target_pcs: e.targetPcs,
        target_func_hints: targetClusterHints,
        edge_kinds: e.kinds,
        count: e.count,
        weight: Number(e.weight.toFixed(3)),
      };
    });

    return {
      order: pos,
      cluster_id: curCluster.cluster_id,
      scc_id: sid,
      file: m.file,
      sha256: m.sha256,
      compile_idx: m.compile_idx,
      kind: m.kind,
      pc_confidence: m.pc_confidence,
      primary_pc: m.primary_pc !== null ? hexPc(m.primary_pc) : null,
      entry_pcs: m.own_pcs.map(hexPc),
      wasm_bytes: m.wasm_bytes,
      code_bytes: m.code_bytes,
      func_count: m.func_count,
      cumulative_code_bytes: cumCodeBytes,
      heat_score: heat[aIdx],
      growth_generations: entry.growth_generations,
      in_degree: inDegree[aIdx],
      out_degree: outDegree[aIdx],
      const_exit_sites: m.const_exit_sites,
      dyn_exit_sites: m.dyn_exit_sites,
      branch_hints: m.branch_hints.total,
      direct_call_targets: directTargets,
    };
  });

  // Evaluate I-Cache locality metrics: Naive (compile_idx order) vs PGO layout
  const evalLayout = (orderList) => {
    const offset = new Float64Array(n);
    const posOf = new Int32Array(n);
    let cursor = 0;
    for (let i = 0; i < orderList.length; i++) {
      const aIdx = orderList[i];
      posOf[aIdx] = i;
      offset[aIdx] = cursor + active[aIdx].mod.code_bytes / 2;
      cursor += active[aIdx].mod.code_bytes;
    }
    const spans = [];
    let within16k = 0;
    let within64k = 0;
    let adjacent = 0;
    let weightedSpanSum = 0;
    let weightSum = 0;
    for (let u = 0; u < n; u++) {
      for (const e of adj[u]) {
        const dist = Math.abs(offset[e.to] - offset[u]);
        for (let c = 0; c < e.count; c++) spans.push(dist);
        weightedSpanSum += dist * e.weight;
        weightSum += e.weight;
        if (dist <= 16384) within16k += e.count;
        if (dist <= 65536) within64k += e.count;
        if (Math.abs(posOf[e.to] - posOf[u]) === 1) adjacent += e.count;
      }
    }
    const s = summarize(spans);
    const totalE = spans.length || 1;
    return {
      edge_count: spans.length,
      mean_span_bytes: s.mean,
      median_span_bytes: s.median,
      p95_span_bytes: s.p95,
      weighted_mean_span_bytes: weightSum > 0 ? weightedSpanSum / weightSum : 0,
      within_16kib_pct: (within16k / totalE) * 100,
      within_64kib_pct: (within64k / totalE) * 100,
      adjacent_edges: adjacent,
    };
  };

  const naiveOrder = Array.from({ length: n }, (_, i) => i);
  const naiveMetrics = evalLayout(naiveOrder);
  const pgoMetrics = evalLayout(finalOrder);
  const spanReductionPct =
    naiveMetrics.mean_span_bytes > 0
      ? ((naiveMetrics.mean_span_bytes - pgoMetrics.mean_span_bytes) / naiveMetrics.mean_span_bytes) * 100
      : 0;
  const weightedSpanReductionPct =
    naiveMetrics.weighted_mean_span_bytes > 0
      ? ((naiveMetrics.weighted_mean_span_bytes - pgoMetrics.weighted_mean_span_bytes) /
          naiveMetrics.weighted_mean_span_bytes) *
        100
      : 0;

  // Flatten resolved edges for JSON
  const flatEdges = [];
  for (let u = 0; u < n; u++) {
    for (const e of adj[u]) {
      flatEdges.push({
        from_order: orderPos[u],
        to_order: orderPos[e.to],
        from_file: active[u].mod.file,
        to_file: active[e.to].mod.file,
        from_pc: active[u].mod.primary_pc !== null ? hexPc(active[u].mod.primary_pc) : null,
        to_pcs: e.targetPcs,
        kinds: e.kinds,
        count: e.count,
        weight: Number(e.weight.toFixed(3)),
        same_scc: nodeScc[u] === nodeScc[e.to],
      });
    }
  }
  flatEdges.sort((a, b) => b.weight - a.weight || b.count - a.count);

  const nonTrivialSccs = sccs.filter((c) => c.length > 1).length;
  const topUnresolved = [...unresolvedTargets.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, 15)
    .map(([pc, count]) => ({ pc, count }));

  return {
    activeCount: n,
    supersededCount: supersededSet.size,
    constEdgesTotal,
    resolvedEdgesTotal,
    unresolvedEdgesTotal,
    sccCount,
    nonTrivialSccs,
    clusters,
    superModuleOrder,
    edges: flatEdges,
    topUnresolved,
    layoutMetrics: {
      naive_mean_edge_span_bytes: Number(naiveMetrics.mean_span_bytes.toFixed(1)),
      pgo_mean_edge_span_bytes: Number(pgoMetrics.mean_span_bytes.toFixed(1)),
      span_reduction_pct: Number(spanReductionPct.toFixed(2)),
      naive_weighted_span_bytes: Number(naiveMetrics.weighted_mean_span_bytes.toFixed(1)),
      pgo_weighted_span_bytes: Number(pgoMetrics.weighted_mean_span_bytes.toFixed(1)),
      weighted_span_reduction_pct: Number(weightedSpanReductionPct.toFixed(2)),
      naive_median_span_bytes: Number(naiveMetrics.median_span_bytes.toFixed(1)),
      pgo_median_span_bytes: Number(pgoMetrics.median_span_bytes.toFixed(1)),
      naive_within_16kib_pct: Number(naiveMetrics.within_16kib_pct.toFixed(2)),
      pgo_within_16kib_pct: Number(pgoMetrics.within_16kib_pct.toFixed(2)),
      naive_within_64kib_pct: Number(naiveMetrics.within_64kib_pct.toFixed(2)),
      pgo_within_64kib_pct: Number(pgoMetrics.within_64kib_pct.toFixed(2)),
      naive_adjacent_edges: naiveMetrics.adjacent_edges,
      pgo_adjacent_edges: pgoMetrics.adjacent_edges,
    },
  };
}

// ---- Report Aggregation & Markdown Rendering ---------------------------------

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

function buildReport(dir, modules, plan, statsCtx) {
  const sum = (fn) => modules.reduce((s, m) => s + fn(m), 0);
  const totalWasmBytes = sum((m) => m.wasm_bytes);
  const totalCodeBytes = sum((m) => m.code_bytes);
  const totalFuncs = sum((m) => m.func_count);
  const totalOps = sum((m) => m.total_ops);
  const totalBranchHints = sum((m) => m.branch_hints.total);
  const totalBranchHintsLikely = sum((m) => m.branch_hints.likely);
  const totalBranchHintsUnlikely = sum((m) => m.branch_hints.unlikely);
  const totalBranchHintBytes = sum((m) => m.branch_hints.bytes);
  const invalidHints = modules.filter((m) => !m.branch_hints.valid).length;
  const multiMemMods = modules.filter((m) => m.is_multi_memory).length;
  const mem64Mods = modules.filter((m) => m.is_memory64).length;

  const totalExitSites = sum((m) => m.exit_sites_total);
  const constExitSites = sum((m) => m.const_exit_sites);
  const selectExitSites = sum((m) => m.select_exit_sites);
  const dynExitSites = sum((m) => m.dyn_exit_sites);
  const constExitPct = totalExitSites > 0 ? (constExitSites / totalExitSites) * 100 : 0;

  const activeWasmBytes = plan.superModuleOrder.reduce((s, m) => s + m.wasm_bytes, 0);
  const activeCodeBytes = plan.superModuleOrder.reduce((s, m) => s + m.code_bytes, 0);
  const resolvedPct = plan.constEdgesTotal > 0 ? (plan.resolvedEdgesTotal / plan.constEdgesTotal) * 100 : 0;

  const kindCounts = {};
  const categories = {};
  const opTotals = Object.create(null);
  const locals = { i32: 0, i64: 0, f32: 0, f64: 0, v128: 0, other: 0 };
  const mem = {
    mem0_ops: 0,
    mem0_loads: 0,
    mem0_stores: 0,
    mem0_simd: 0,
    mem1_ops: 0,
    mem1_loads: 0,
    mem1_stores: 0,
    mem1_simd: 0,
    mem_other_ops: 0,
  };
  const decodeErrors = [];

  for (const m of modules) {
    kindCounts[m.kind] = (kindCounts[m.kind] ?? 0) + 1;
    for (const [k, v] of Object.entries(m.categories)) categories[k] = (categories[k] ?? 0) + v;
    for (const [k, v] of Object.entries(m.opcodes)) opTotals[k] = (opTotals[k] ?? 0) + v;
    for (const [k, v] of Object.entries(m.locals)) locals[k] = (locals[k] ?? 0) + v;
    for (const [k, v] of Object.entries(m.mem_stats)) mem[k] += v;
    for (const err of m.decode_errors) decodeErrors.push(`${m.file}: ${err}`);
  }

  const topOpcodes = Object.entries(opTotals)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 15)
    .map(([opcode, count]) => ({
      opcode,
      count,
      share_pct: Number(((count / Math.max(1, totalOps)) * 100).toFixed(2)),
    }));

  const fnSizes = modules.flatMap((m) => m.functions.map((f) => f.body_bytes));
  const fnLocals = modules.flatMap((m) => m.functions.map((f) => f.total_locals));

  return {
    version: 1,
    generator: "kwemu/tools/pgo-profile.mjs",
    timestamp: new Date().toISOString(),
    source_dir: dir,
    stats_source: statsCtx?.source ?? null,
    summary: {
      total_dumped_modules: modules.length,
      active_modules: plan.activeCount,
      superseded_modules: plan.supersededCount,
      module_kinds: kindCounts,
      total_wasm_bytes: totalWasmBytes,
      active_wasm_bytes: activeWasmBytes,
      total_code_bytes: totalCodeBytes,
      active_code_bytes: activeCodeBytes,
      total_functions: totalFuncs,
      total_instructions: totalOps,
      memory64_modules: mem64Mods,
      memory32_modules: modules.length - mem64Mods,
      multi_memory_modules: multiMemMods,
      mem_stats: mem,
      locals_total: locals,
      func_size_bytes: summarize(fnSizes),
      func_locals: summarize(fnLocals),
      branch_hints: {
        total: totalBranchHints,
        likely: totalBranchHintsLikely,
        unlikely: totalBranchHintsUnlikely,
        bytes: totalBranchHintBytes,
        invalid_modules: invalidHints,
      },
      exit_sites_total: totalExitSites,
      const_pc_exit_sites: constExitSites,
      select_const_exit_sites: selectExitSites,
      dynamic_exit_sites: dynExitSites,
      const_pc_exit_pct: Number(constExitPct.toFixed(2)),
      const_pc_edges_total: plan.constEdgesTotal,
      resolved_inter_module_edges: plan.resolvedEdgesTotal,
      unresolved_const_pc_edges: plan.unresolvedEdgesTotal,
      resolved_edge_pct: Number(resolvedPct.toFixed(2)),
      scc_count: plan.sccCount,
      non_trivial_sccs: plan.nonTrivialSccs,
      decode_errors: decodeErrors.length,
    },
    opcode_mix: {
      categories,
      top15: topOpcodes,
    },
    layout_metrics: plan.layoutMetrics,
    ordered_hashes: plan.superModuleOrder.map((m) => m.sha256),
    clusters: plan.clusters,
    super_module_order: plan.superModuleOrder,
    edges: plan.edges,
    top_unresolved_pcs: plan.topUnresolved,
    stats_context: statsCtx,
    modules: modules.map((m) => ({
      file: m.file,
      sha256: m.sha256,
      compile_idx: m.compile_idx,
      kind: m.kind,
      wasm_bytes: m.wasm_bytes,
      code_bytes: m.code_bytes,
      func_count: m.func_count,
      total_ops: m.total_ops,
      is_multi_memory: m.is_multi_memory,
      locals: m.locals,
      branch_hints: m.branch_hints.total,
      pc_confidence: m.pc_confidence,
      primary_pc: m.primary_pc !== null ? hexPc(m.primary_pc) : null,
      own_pcs: m.own_pcs.map(hexPc),
      const_exit_sites: m.const_exit_sites,
      dyn_exit_sites: m.dyn_exit_sites,
      handback_count: m.handback_count,
    })),
  };
}

function renderMarkdown(report, topN) {
  const s = report.summary;
  const lm = report.layout_metrics;
  const lines = [];

  lines.push(`# kwemu PGO Edge Profile & Super-Module Layout Plan`);
  lines.push("");
  lines.push(`- **Dump Directory**: \`${report.source_dir}\``);
  lines.push(
    `- **Modules**: ${s.total_dumped_modules} dumped → **${s.active_modules} active** (${s.superseded_modules} superseded by region growth) | ${fmtBytes(s.active_wasm_bytes)} active / ${fmtBytes(s.total_wasm_bytes)} total (${fmtBytes(s.active_code_bytes)} code)`,
  );
  const kindStr = Object.entries(s.module_kinds)
    .sort((a, b) => b[1] - a[1])
    .map(([k, v]) => `\`${k}\`: ${v}`)
    .join(", ");
  lines.push(`- **Region Structure**: ${kindStr} | **Functions**: ${s.total_functions} (median ${fmt(s.func_size_bytes.median, 0)} B, p95 ${fmt(s.func_size_bytes.p95, 0)} B)`);
  const totalMemOps = s.mem_stats.mem0_ops + s.mem_stats.mem1_ops + s.mem_stats.mem_other_ops;
  const m1Pct = totalMemOps > 0 ? (s.mem_stats.mem1_ops / totalMemOps) * 100 : 0;
  lines.push(
    `- **Memory & Hints**: ${s.memory32_modules} mem32 / ${s.memory64_modules} mem64, ${s.multi_memory_modules} multi-memory (\`mem0\`=${s.mem_stats.mem0_ops.toLocaleString("en-US")}, \`mem1\`=${s.mem_stats.mem1_ops.toLocaleString("en-US")} [${fmt(m1Pct, 1)}%]) | \`branch_hint\`: ${s.branch_hints.total.toLocaleString("en-US")} (${s.branch_hints.unlikely} unlikely / ${s.branch_hints.likely} likely, ${fmtBytes(s.branch_hints.bytes)})`,
  );
  lines.push(
    `- **Inter-Module Exit Sites**: **${s.const_pc_exit_sites.toLocaleString("en-US")} / ${s.exit_sites_total.toLocaleString("en-US")} (${fmt(s.const_pc_exit_pct, 1)}%) constant-PC** (${s.select_const_exit_sites} conditional \`select\`, ${s.dynamic_exit_sites} dynamic \`br/blr/ret\`)`,
  );
  lines.push(
    `- **Inter-Module Direct-Call Graph**: **${s.resolved_inter_module_edges.toLocaleString("en-US")} / ${s.const_pc_edges_total.toLocaleString("en-US")} (${fmt(s.resolved_edge_pct, 1)}%)** constant-PC edges resolve directly to another active module → eligible for Wave 9 \`return_call\` direct lowering (${s.scc_count} SCCs, ${s.non_trivial_sccs} multi-module hot cycles)`,
  );
  if (report.stats_context?.matched) {
    const st = report.stats_context;
    lines.push(
      `- **\`-Dkwemu-stats\` Context** (\`${st.case ?? "log"}\` / \`${st.backend ?? "live"}\`): ${fmt(st.mips, 1)} MIPS | entries=${(st.entries ?? 0).toLocaleString("en-US")} | chained=${(st.chained ?? 0).toLocaleString("en-US")} (${fmt(st.chained_per_entry, 1)}/entry) | hops=${(st.region_hops ?? 0).toLocaleString("en-US")} | handbacks=${(st.handbacks ?? 0).toLocaleString("en-US")}`,
    );
  }
  lines.push("");

  lines.push(`## I-Cache Layout Quality (Naive Compile Order vs PGO Hot-Cluster Order)`);
  lines.push("");
  lines.push(`| Metric | Naive Order | PGO Hot-Cluster Order | Improvement |`);
  lines.push(`| --- | ---: | ---: | ---: |`);
  lines.push(
    `| Mean inter-module edge span | ${fmtBytes(lm.naive_mean_edge_span_bytes)} | ${fmtBytes(lm.pgo_mean_edge_span_bytes)} | ${lm.span_reduction_pct >= 0 ? "-" : "+"}${fmt(Math.abs(lm.span_reduction_pct), 1)}% |`,
  );
  lines.push(
    `| Heat-weighted mean edge span | ${fmtBytes(lm.naive_weighted_span_bytes)} | ${fmtBytes(lm.pgo_weighted_span_bytes)} | ${lm.weighted_span_reduction_pct >= 0 ? "-" : "+"}${fmt(Math.abs(lm.weighted_span_reduction_pct), 1)}% |`,
  );
  lines.push(
    `| Median edge span | ${fmtBytes(lm.naive_median_span_bytes)} | ${fmtBytes(lm.pgo_median_span_bytes)} | - |`,
  );
  lines.push(
    `| Edges within 16 KiB | ${fmt(lm.naive_within_16kib_pct, 1)}% | ${fmt(lm.pgo_within_16kib_pct, 1)}% | +${fmt(lm.pgo_within_16kib_pct - lm.naive_within_16kib_pct, 1)} pp |`,
  );
  lines.push(
    `| Edges within 64 KiB (L1i) | ${fmt(lm.naive_within_64kib_pct, 1)}% | ${fmt(lm.pgo_within_64kib_pct, 1)}% | +${fmt(lm.pgo_within_64kib_pct - lm.naive_within_64kib_pct, 1)} pp |`,
  );
  lines.push(
    `| Adjacent fall-through edges | ${lm.naive_adjacent_edges} | ${lm.pgo_adjacent_edges} | +${lm.pgo_adjacent_edges - lm.naive_adjacent_edges} |`,
  );
  lines.push("");

  lines.push(`## Opcode Mix & Locals Summary`);
  lines.push("");
  const totalOps = Math.max(1, s.total_instructions);
  const catRows = Object.entries(report.opcode_mix.categories)
    .filter(([, v]) => v > 0)
    .sort((a, b) => b[1] - a[1]);
  lines.push(`| Opcode Category | Count | Share |`);
  lines.push(`| --- | ---: | ---: |`);
  for (const [cat, cnt] of catRows) {
    lines.push(`| ${cat} | ${cnt.toLocaleString("en-US")} | ${fmt((cnt / totalOps) * 100, 2)}% |`);
  }
  lines.push("");
  const locSummary = Object.entries(s.locals_total)
    .filter(([, v]) => v > 0)
    .map(([t, v]) => `\`${t}\`=${v.toLocaleString("en-US")}`)
    .join(", ");
  lines.push(`- **Locals across ${s.total_functions} functions**: ${locSummary} (median ${fmt(s.func_locals.median, 1)}/fn, p95 ${fmt(s.func_locals.p95, 1)}/fn, max ${s.func_locals.max}/fn)`);
  lines.push("");

  lines.push(`## Recommended Super-Module Function Ordering (Top ${Math.min(topN, report.super_module_order.length)} of ${report.super_module_order.length})`);
  lines.push("");
  lines.push(
    `| Order | Cl | SCC | File | Kind | Primary PC | PCs | Code | CumCode | Heat | Gen | In/Out | Const/Dyn Exits | Direct Targets |`,
  );
  lines.push(
    `| ---: | ---: | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |`,
  );
  for (const row of report.super_module_order.slice(0, topN)) {
    const tgts = row.direct_call_targets
      .slice(0, 3)
      .map((t) => `#${t.target_order}(${t.count})`)
      .join(", ");
    lines.push(
      `| ${row.order} | ${row.cluster_id} | ${row.scc_id} | \`${row.file}\` | ${row.kind} | \`${row.primary_pc ?? "-"}\` | ${row.entry_pcs.length} | ${fmtBytes(row.code_bytes)} | ${fmtBytes(row.cumulative_code_bytes)} | ${fmt(row.heat_score, 1)} | ${row.growth_generations} | ${row.in_degree}/${row.out_degree} | ${row.const_exit_sites}/${row.dyn_exit_sites} | ${tgts || "-"} |`,
    );
  }
  lines.push("");

  if (report.edges.length > 0) {
    lines.push(`## Top Hot Inter-Module Constant-PC Edges (Wave 9 \`return_call\` Candidates)`);
    lines.push("");
    lines.push(`| Rank | From (#order) | To (#order) | Target PC(s) | Kinds | Static Sites | Weight | Same SCC |`);
    lines.push(`| ---: | --- | --- | --- | --- | ---: | ---: | :---: |`);
    report.edges.slice(0, Math.min(15, report.edges.length)).forEach((e, idx) => {
      lines.push(
        `| ${idx + 1} | \`${e.from_file}\` (#${e.from_order}) | \`${e.to_file}\` (#${e.to_order}) | \`${e.to_pcs.slice(0, 2).join(",")}\` | ${e.kinds.join("+")} | ${e.count} | ${fmt(e.weight, 1)} | ${e.same_scc ? "yes" : "no"} |`,
      );
    });
    lines.push("");
  }

  return lines.join("\n");
}

// ---- CLI ---------------------------------------------------------------------

function parseCli(argv) {
  const opts = {
    dir: null,
    stats: null,
    targetCase: null,
    targetBackend: null,
    planJson: null,
    md: null,
    top: 20,
    keepSuperseded: false,
    clusterBudgetBytes: 64 * 1024,
    quiet: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--dump-jit" || a === "--dir") opts.dir = argv[++i];
    else if (a === "--stats") opts.stats = argv[++i];
    else if (a === "--case") opts.targetCase = argv[++i];
    else if (a === "--backend") opts.targetBackend = argv[++i];
    else if (a === "--plan" || a === "--json" || a === "--out-json") opts.planJson = argv[++i];
    else if (a === "--md" || a === "--out-md") opts.md = argv[++i];
    else if (a === "--top") opts.top = Math.max(1, Number(argv[++i]));
    else if (a === "--cluster-kib") opts.clusterBudgetBytes = Math.max(4, Number(argv[++i])) * 1024;
    else if (a === "--keep-superseded") opts.keepSuperseded = true;
    else if (a === "--quiet") opts.quiet = true;
    else if (a === "--help" || a === "-h") {
      console.log(
        [
          "usage: node tools/pgo-profile.mjs --dump-jit <dir> [options]",
          "",
          "Options:",
          "  --dump-jit <dir>      Directory of dumped JIT .wasm modules (alias: --dir)",
          "  --stats <file>        Optional -Dkwemu-stats JSON (stats-profile-*.json) or stderr log",
          "  --case <name>         Case name filter when --stats is a multi-case JSON",
          "  --backend <name>      Backend filter when --stats is a multi-case JSON",
          "  --plan <path>         Write machine-readable pgo-plan.json (alias: --json)",
          "  --md <path>           Write Markdown summary report",
          "  --top <N>             Number of ordered modules to show in Markdown (default: 20)",
          "  --cluster-kib <KiB>   Target I-Cache cluster budget in KiB (default: 64)",
          "  --keep-superseded     Include earlier blocks superseded by region growth",
          "  --quiet               Do not print Markdown summary to stdout",
        ].join("\n"),
      );
      process.exit(0);
    } else if (!a.startsWith("-") && !opts.dir) {
      opts.dir = a;
    } else {
      throw new Error(`unknown argument: ${a}`);
    }
  }
  if (!opts.dir) throw new Error("missing --dump-jit <dir>");
  return opts;
}

function main() {
  const opts = parseCli(process.argv.slice(2));
  const dirAbs = resolve(opts.dir);
  if (!existsSync(dirAbs)) throw new Error(`dump directory not found: ${dirAbs}`);
  const files = collectWasmFiles(dirAbs);
  if (files.length === 0) throw new Error(`no .wasm files found in ${dirAbs}`);

  const modules = files.map((filePath, idx) => {
    const bytes = readFileSync(filePath);
    const rel = relative(dirAbs, filePath);
    return analyzeWasmModule(bytes, rel, idx);
  });

  const statsCtx = opts.stats ? loadStatsContext(resolve(opts.stats), opts.targetCase, opts.targetBackend) : null;
  const plan = buildPgoPlan(modules, {
    keepSuperseded: opts.keepSuperseded,
    clusterBudgetBytes: opts.clusterBudgetBytes,
  });
  const report = buildReport(dirAbs, modules, plan, statsCtx);
  const md = renderMarkdown(report, opts.top);

  if (opts.planJson) {
    const outPath = resolve(opts.planJson);
    mkdirSync(dirname(outPath), { recursive: true });
    writeFileSync(outPath, JSON.stringify(report, null, 2) + "\n");
  }
  if (opts.md) {
    const mdPath = resolve(opts.md);
    mkdirSync(dirname(mdPath), { recursive: true });
    writeFileSync(mdPath, md + "\n");
  }
  if (!opts.quiet) {
    console.log(md);
  }
}

try {
  main();
} catch (e) {
  console.error(`pgo-profile error: ${e.message}`);
  process.exit(1);
}
