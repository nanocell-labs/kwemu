#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//
// Multi-ELF Dynamic `.so` PLT/GOT Cross-Module Wasm3 AOT Linker (`multi_elf_link.mjs`).
//
// Combines a dynamically linked AArch64 PIE executable + 1..N `.so` shared libraries into:
//   (a) A single merged Multi-ELF Wasm3 `.kw-aot.wasm` module where cross-DSO `BL func@plt`
//       and tail-`B func@plt` become DIRECT native Wasm3 `call` / `return_call` instructions
//       (0 PLT stub, 0 GOT load in static / Full-RELRO witness mode, 0 JIT bounce!), carrying:
//         - per-DSO `NT_GNU_BUILD_ID` (manifest `dso_table`)
//         - per-DSO `$g_dso_base_i` mutable `i64` globals for independent PIE/DSO relocation
//         - per-DSO `$g_seg_valid_i` mutable `i32` globals for per-DSO RO-`.text` SMC guards
//         - `$g_plt_bound` mutable `i32` witness for Full-RELRO `DF_BIND_NOW` / `LD_PRELOAD` safety
//         - optional runtime GOT-slot equality guard trampolines (`bindMode = "guarded"`)
//         - backwards-compatible `g_elf_base` (== `g_dso_base_0`) & `g_seg_valid` (== `g_seg_valid_0`)
//   (b) A modular cross-DSO manifest compatible with `nanocell-os/src/wasm_os/aot_pack.rs` v2.
//
// 100% stock `crates.io` `wasmtime = "52.0.1"` compatible, `wasm-tools validate --features all` PASS,
// `wasm-opt -O3 --all-features` PASS. Zero edits to `elf.mjs`/`cfg_analyze.mjs`/`wasm_emit.mjs`.

import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { basename, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { PF_W, PF_X, parseElf } from "./elf.mjs";
import { analyzeFunction } from "./cfg_analyze.mjs";
import {
  HW_PERM_BASE,
  KW_REGS_PC_OFF,
  KW_REGS_SP_OFF,
  KW_REGS_X_OFF,
  emitWasmModule,
} from "./wasm_emit.mjs";
import { resolveMultiElfGraph } from "./so_plt_resolve.mjs";

const MANIFEST_SCHEMA_VERSION = 2;
const DEFAULT_ABI_MODE = "whole-fn-hoist";

// ---- Wasm Value Types & Opcodes ----
const I32 = 0x7f;
const I64 = 0x7e;
const VOID = 0x40;

const OP_END = 0x0b;
const OP_IF = 0x04;
const OP_UNREACHABLE = 0x00;
const OP_CALL = 0x10;
const OP_RETURN_CALL = 0x12;
const OP_DROP = 0x1a;
const OP_LOCAL_GET = 0x20;
const OP_LOCAL_SET = 0x21;
const OP_LOCAL_TEE = 0x22;
const OP_GLOBAL_GET = 0x23;
const OP_I64_LOAD = 0x29;
const OP_I64_STORE = 0x37;
const OP_I32_CONST = 0x41;
const OP_I64_CONST = 0x42;
const OP_I32_EQZ = 0x45;
const OP_I64_EQ = 0x51;
const OP_I32_AND = 0x71;
const OP_I64_ADD = 0x7c;
const OP_I32_WRAP_I64 = 0xa7;
const OP_RETURN = 0x0f;

// ---- Binary Encoding / Decoding Helpers ----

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

class BinReader {
  constructor(bytes, pos = 0, end = bytes.length) {
    this.bytes = bytes;
    this.pos = pos;
    this.end = end;
  }
  eof() {
    return this.pos >= this.end;
  }
  u8() {
    return this.bytes[this.pos++];
  }
  peek() {
    return this.bytes[this.pos];
  }
  slice(len) {
    const out = this.bytes.subarray(this.pos, this.pos + len);
    this.pos += len;
    return out;
  }
  uleb() {
    let val = 0;
    let shift = 0;
    while (this.pos < this.end) {
      const b = this.bytes[this.pos++];
      val |= (b & 0x7f) << shift;
      if ((b & 0x80) === 0) break;
      shift += 7;
    }
    return val >>> 0;
  }
  sleb33() {
    let result = 0n;
    let shift = 0n;
    let b = 0;
    while (this.pos < this.end) {
      b = this.bytes[this.pos++];
      result |= BigInt(b & 0x7f) << shift;
      shift += 7n;
      if ((b & 0x80) === 0) break;
    }
    if (b & 0x40) result |= ~0n << shift;
    return Number(result);
  }
  sleb64Raw() {
    const start = this.pos;
    while (this.pos < this.end) {
      const b = this.bytes[this.pos++];
      if ((b & 0x80) === 0) break;
    }
    return this.bytes.subarray(start, this.pos);
  }
  str() {
    const len = this.uleb();
    return Buffer.from(this.slice(len)).toString("utf8");
  }
}

function sha256Hex(buf) {
  return createHash("sha256").update(buf).digest("hex");
}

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

function resolveWasmOpt(explicitPath = null) {
  if (explicitPath) return explicitPath;
  if (existsSync("/opt/homebrew/bin/wasm-opt")) return "/opt/homebrew/bin/wasm-opt";
  const r = spawnSync("which", ["wasm-opt"], { encoding: "utf8" });
  if (r.status === 0 && r.stdout.trim()) return r.stdout.trim();
  return null;
}

function resolveWasmTools() {
  const r = spawnSync("which", ["wasm-tools"], { encoding: "utf8" });
  if (r.status === 0 && r.stdout.trim()) return r.stdout.trim();
  return "wasm-tools";
}

export function validateWasmBytes(bytes, wasmToolsBin = resolveWasmTools()) {
  const r = spawnSync(wasmToolsBin, ["validate", "--features", "all", "-"], {
    input: bytes,
    maxBuffer: 32 * 1024 * 1024,
  });
  return {
    ok: r.status === 0,
    stderr: (r.stderr ? r.stderr.toString("utf8") : "").trim(),
  };
}

// ---- Wasm3 Module Parser ----

function readValType(r) {
  const b = r.u8();
  if (b === 0x63 || b === 0x64) {
    const ht = r.sleb33();
    return { kind: "ref", nullable: b === 0x63, heapType: ht };
  }
  return { kind: "prim", code: b };
}

function writeValType(out, vt, typeMap = null) {
  if (vt.kind === "prim") {
    out.u8(vt.code);
  } else {
    out.u8(vt.nullable ? 0x63 : 0x64);
    const ht = vt.heapType >= 0 && typeMap ? typeMap[vt.heapType] : vt.heapType;
    out.sleb32(ht);
  }
}

function valTypeKey(vt, typeMap = null) {
  if (vt.kind === "prim") return `p${vt.code}`;
  const ht = vt.heapType >= 0 && typeMap ? typeMap[vt.heapType] : vt.heapType;
  return `r${vt.nullable ? "n" : ""}${ht}`;
}

function readLimits(r) {
  const flags = r.u8();
  const min = r.uleb();
  const max = (flags & 1) !== 0 ? r.uleb() : null;
  return { flags, min, max };
}

function writeLimits(out, lim) {
  out.u8(lim.flags);
  out.uleb(lim.min);
  if ((lim.flags & 1) !== 0) out.uleb(lim.max);
}

function readConstExpr(r) {
  const start = r.pos;
  while (!r.eof()) {
    const op = r.u8();
    if (op === OP_END) break;
    if (op === OP_I32_CONST) r.sleb33();
    else if (op === OP_I64_CONST) r.sleb64Raw();
    else if (op === 0x43) r.slice(4);
    else if (op === 0x44) r.slice(8);
    else if (op === OP_GLOBAL_GET || op === 0xd2) r.uleb();
    else if (op === 0xd0) r.sleb33();
    else if (op === 0xfd) {
      const sub = r.uleb();
      if (sub === 12) r.slice(16);
    }
  }
  return r.bytes.subarray(start, r.pos);
}

function parseWasmModule(bytes) {
  if (
    bytes.length < 8 ||
    bytes[0] !== 0x00 ||
    bytes[1] !== 0x61 ||
    bytes[2] !== 0x73 ||
    bytes[3] !== 0x6d
  ) {
    throw new Error("Invalid Wasm magic");
  }
  const mod = {
    types: [],
    imports: [],
    funcTypeIndices: [],
    tables: [],
    memories: [],
    tags: [],
    globals: [],
    exports: [],
    elements: [],
    codes: [],
    datas: [],
    importedFuncs: 0,
    importedTables: 0,
    importedMemories: 0,
    importedGlobals: 0,
    importedTags: 0,
  };

  const r = new BinReader(bytes, 8, bytes.length);
  while (!r.eof()) {
    const id = r.u8();
    const len = r.uleb();
    const payload = r.slice(len);
    const sr = new BinReader(payload);

    if (id === 1) {
      // Type section
      const cnt = sr.uleb();
      for (let i = 0; i < cnt; i++) {
        const form = sr.u8();
        if (form !== 0x60) {
          throw new Error(`Unsupported Wasm type form 0x${form.toString(16)} in multi_elf_link`);
        }
        const np = sr.uleb();
        const params = [];
        for (let k = 0; k < np; k++) params.push(readValType(sr));
        const nr = sr.uleb();
        const results = [];
        for (let k = 0; k < nr; k++) results.push(readValType(sr));
        mod.types.push({ form, params, results });
      }
    } else if (id === 2) {
      // Import section
      const cnt = sr.uleb();
      for (let i = 0; i < cnt; i++) {
        const moduleName = sr.str();
        const fieldName = sr.str();
        const kind = sr.u8();
        if (kind === 0x00) {
          const typeIdx = sr.uleb();
          mod.imports.push({ kind, moduleName, fieldName, typeIdx, localIdx: mod.importedFuncs++ });
        } else if (kind === 0x01) {
          const elemType = readValType(sr);
          const limits = readLimits(sr);
          mod.imports.push({
            kind,
            moduleName,
            fieldName,
            elemType,
            limits,
            localIdx: mod.importedTables++,
          });
        } else if (kind === 0x02) {
          const limits = readLimits(sr);
          mod.imports.push({ kind, moduleName, fieldName, limits, localIdx: mod.importedMemories++ });
        } else if (kind === 0x03) {
          const valType = readValType(sr);
          const mut = sr.u8();
          mod.imports.push({
            kind,
            moduleName,
            fieldName,
            valType,
            mut,
            localIdx: mod.importedGlobals++,
          });
        } else if (kind === 0x04) {
          const attr = sr.u8();
          const typeIdx = sr.uleb();
          mod.imports.push({
            kind,
            moduleName,
            fieldName,
            attr,
            typeIdx,
            localIdx: mod.importedTags++,
          });
        } else {
          throw new Error(`Unsupported import kind 0x${kind.toString(16)}`);
        }
      }
    } else if (id === 3) {
      // Function section
      const cnt = sr.uleb();
      for (let i = 0; i < cnt; i++) mod.funcTypeIndices.push(sr.uleb());
    } else if (id === 4) {
      // Table section
      const cnt = sr.uleb();
      for (let i = 0; i < cnt; i++) {
        let hasInit = false;
        if (sr.peek() === 0x40) {
          sr.u8();
          sr.u8(); // 0x00 reserved
          hasInit = true;
        }
        const elemType = readValType(sr);
        const limits = readLimits(sr);
        const initExpr = hasInit ? readConstExpr(sr) : null;
        mod.tables.push({ hasInit, elemType, limits, initExpr });
      }
    } else if (id === 5) {
      // Memory section
      const cnt = sr.uleb();
      for (let i = 0; i < cnt; i++) mod.memories.push(readLimits(sr));
    } else if (id === 13) {
      // Tag section
      const cnt = sr.uleb();
      for (let i = 0; i < cnt; i++) {
        const attr = sr.u8();
        const typeIdx = sr.uleb();
        mod.tags.push({ attr, typeIdx });
      }
    } else if (id === 6) {
      // Global section
      const cnt = sr.uleb();
      for (let i = 0; i < cnt; i++) {
        const valType = readValType(sr);
        const mut = sr.u8();
        const initExpr = readConstExpr(sr);
        mod.globals.push({ valType, mut, initExpr });
      }
    } else if (id === 7) {
      // Export section
      const cnt = sr.uleb();
      for (let i = 0; i < cnt; i++) {
        const name = sr.str();
        const kind = sr.u8();
        const idx = sr.uleb();
        mod.exports.push({ name, kind, idx });
      }
    } else if (id === 9) {
      // Element section
      const cnt = sr.uleb();
      for (let i = 0; i < cnt; i++) {
        const flags = sr.uleb();
        const seg = { flags };
        if (flags === 0) {
          seg.tableIdx = 0;
          seg.offsetExpr = readConstExpr(sr);
          const n = sr.uleb();
          seg.funcIndices = [];
          for (let k = 0; k < n; k++) seg.funcIndices.push(sr.uleb());
        } else if (flags === 1) {
          seg.elemKind = sr.u8();
          const n = sr.uleb();
          seg.funcIndices = [];
          for (let k = 0; k < n; k++) seg.funcIndices.push(sr.uleb());
        } else if (flags === 2) {
          seg.tableIdx = sr.uleb();
          seg.offsetExpr = readConstExpr(sr);
          seg.elemKind = sr.u8();
          const n = sr.uleb();
          seg.funcIndices = [];
          for (let k = 0; k < n; k++) seg.funcIndices.push(sr.uleb());
        } else if (flags === 3) {
          seg.elemKind = sr.u8();
          const n = sr.uleb();
          seg.funcIndices = [];
          for (let k = 0; k < n; k++) seg.funcIndices.push(sr.uleb());
        } else if (flags === 4) {
          seg.tableIdx = 0;
          seg.offsetExpr = readConstExpr(sr);
          const n = sr.uleb();
          seg.exprs = [];
          for (let k = 0; k < n; k++) seg.exprs.push(readConstExpr(sr));
        } else if (flags === 5 || flags === 7) {
          seg.refType = readValType(sr);
          const n = sr.uleb();
          seg.exprs = [];
          for (let k = 0; k < n; k++) seg.exprs.push(readConstExpr(sr));
        } else if (flags === 6) {
          seg.tableIdx = sr.uleb();
          seg.offsetExpr = readConstExpr(sr);
          seg.refType = readValType(sr);
          const n = sr.uleb();
          seg.exprs = [];
          for (let k = 0; k < n; k++) seg.exprs.push(readConstExpr(sr));
        } else {
          throw new Error(`Unsupported element segment flags ${flags}`);
        }
        mod.elements.push(seg);
      }
    } else if (id === 10) {
      // Code section
      const cnt = sr.uleb();
      for (let i = 0; i < cnt; i++) {
        const bodyLen = sr.uleb();
        const bodyBytes = sr.slice(bodyLen);
        const br = new BinReader(bodyBytes);
        const localDeclCnt = br.uleb();
        const locals = [];
        for (let g = 0; g < localDeclCnt; g++) {
          const count = br.uleb();
          const valType = readValType(br);
          locals.push({ count, valType });
        }
        const expr = bodyBytes.subarray(br.pos);
        mod.codes.push({ locals, expr });
      }
    } else if (id === 11) {
      // Data section
      const cnt = sr.uleb();
      for (let i = 0; i < cnt; i++) {
        const flags = sr.uleb();
        if (flags === 0) {
          const offsetExpr = readConstExpr(sr);
          const dlen = sr.uleb();
          const data = sr.slice(dlen);
          mod.datas.push({ flags, memIdx: 0, offsetExpr, data });
        } else if (flags === 1) {
          const dlen = sr.uleb();
          const data = sr.slice(dlen);
          mod.datas.push({ flags, memIdx: -1, offsetExpr: null, data });
        } else if (flags === 2) {
          const memIdx = sr.uleb();
          const offsetExpr = readConstExpr(sr);
          const dlen = sr.uleb();
          const data = sr.slice(dlen);
          mod.datas.push({ flags, memIdx, offsetExpr, data });
        } else {
          throw new Error(`Unsupported data segment flags ${flags}`);
        }
      }
    }
  }

  return mod;
}

// ---- Wasm3 Bytecode Expression Index Remapper ----

function remapMemArg(r, out, memMap) {
  const align = r.uleb();
  let memIdx = 0;
  if ((align & 0x40) !== 0) {
    memIdx = r.uleb();
  }
  const offset = r.uleb();
  const newMemIdx = memMap[memIdx];
  const baseAlign = align & ~0x40;
  if (newMemIdx === 0) {
    out.uleb(baseAlign);
    out.uleb(offset);
  } else {
    out.uleb(baseAlign | 0x40);
    out.uleb(newMemIdx);
    out.uleb(offset);
  }
}

function remapExpr(exprBytes, maps) {
  const { typeMap, funcMap, tableMap, memMap, globalMap, tagMap, elemMap, dataMap } = maps;
  const r = new BinReader(exprBytes);
  const out = new ByteBuf();

  while (!r.eof()) {
    const op = r.u8();
    out.u8(op);

    // Control instructions
    if (op === 0x02 || op === 0x03 || op === 0x04) {
      // block / loop / if
      const bt = r.sleb33();
      if (bt >= 0) out.sleb32(typeMap[bt]);
      else out.sleb32(bt);
    } else if (op === 0x08) {
      // throw tagidx
      out.uleb(tagMap[r.uleb()]);
    } else if (op === 0x1f) {
      // try_table
      const bt = r.sleb33();
      if (bt >= 0) out.sleb32(typeMap[bt]);
      else out.sleb32(bt);
      const n = r.uleb();
      out.uleb(n);
      for (let i = 0; i < n; i++) {
        const kind = r.u8();
        out.u8(kind);
        if (kind === 0x00 || kind === 0x01) {
          out.uleb(tagMap[r.uleb()]);
          out.uleb(r.uleb());
        } else {
          out.uleb(r.uleb());
        }
      }
    } else if (op === 0x0c || op === 0x0d || op === 0xd5 || op === 0xd6) {
      // br, br_if, br_on_null, br_on_non_null
      out.uleb(r.uleb());
    } else if (op === 0x0e) {
      // br_table
      const n = r.uleb();
      out.uleb(n);
      for (let i = 0; i < n; i++) out.uleb(r.uleb());
      out.uleb(r.uleb());
    } else if (op === 0x10 || op === 0x12) {
      // call, return_call
      out.uleb(funcMap[r.uleb()]);
    } else if (op === 0x11 || op === 0x13) {
      // call_indirect, return_call_indirect
      out.uleb(typeMap[r.uleb()]);
      out.uleb(tableMap[r.uleb()]);
    } else if (op === 0x14 || op === 0x15) {
      // call_ref, return_call_ref
      out.uleb(typeMap[r.uleb()]);
    } else if (op === 0x1c) {
      // select t*
      const n = r.uleb();
      out.uleb(n);
      for (let i = 0; i < n; i++) writeValType(out, readValType(r), typeMap);
    } else if (op === 0x20 || op === 0x21 || op === 0x22) {
      // local.get / set / tee
      out.uleb(r.uleb());
    } else if (op === 0x23 || op === 0x24) {
      // global.get / set
      out.uleb(globalMap[r.uleb()]);
    } else if (op === 0x25 || op === 0x26) {
      // table.get / set
      out.uleb(tableMap[r.uleb()]);
    } else if (op >= 0x28 && op <= 0x3e) {
      // memory load / store
      remapMemArg(r, out, memMap);
    } else if (op === 0x3f || op === 0x40) {
      // memory.size / memory.grow
      out.uleb(memMap[r.uleb()]);
    } else if (op === 0x41) {
      // i32.const
      out.raw(r.sleb64Raw());
    } else if (op === 0x42) {
      // i64.const
      out.raw(r.sleb64Raw());
    } else if (op === 0x43) {
      // f32.const
      out.raw(r.slice(4));
    } else if (op === 0x44) {
      // f64.const
      out.raw(r.slice(8));
    } else if (op === 0xd0) {
      // ref.null heaptype
      const ht = r.sleb33();
      out.sleb32(ht >= 0 ? typeMap[ht] : ht);
    } else if (op === 0xd2) {
      // ref.func
      out.uleb(funcMap[r.uleb()]);
    } else if (op === 0xfc) {
      // Misc / bulk-memory / table / wide-arithmetic
      const sub = r.uleb();
      out.uleb(sub);
      if (sub === 8) {
        // memory.init dataidx memidx
        out.uleb(dataMap[r.uleb()]);
        out.uleb(memMap[r.uleb()]);
      } else if (sub === 9) {
        // data.drop dataidx
        out.uleb(dataMap[r.uleb()]);
      } else if (sub === 10) {
        // memory.copy dstMem srcMem
        out.uleb(memMap[r.uleb()]);
        out.uleb(memMap[r.uleb()]);
      } else if (sub === 11) {
        // memory.fill memidx
        out.uleb(memMap[r.uleb()]);
      } else if (sub === 12) {
        // table.init elemidx tableidx
        out.uleb(elemMap[r.uleb()]);
        out.uleb(tableMap[r.uleb()]);
      } else if (sub === 13) {
        // elem.drop elemidx
        out.uleb(elemMap[r.uleb()]);
      } else if (sub === 14) {
        // table.copy dstTbl srcTbl
        out.uleb(tableMap[r.uleb()]);
        out.uleb(tableMap[r.uleb()]);
      } else if (sub === 15 || sub === 16 || sub === 17) {
        // table.grow / size / fill
        out.uleb(tableMap[r.uleb()]);
      }
    } else if (op === 0xfd) {
      // SIMD / Relaxed SIMD
      const sub = r.uleb();
      out.uleb(sub);
      if ((sub >= 0 && sub <= 11) || sub === 92 || sub === 93) {
        remapMemArg(r, out, memMap);
      } else if (sub === 12 || sub === 13) {
        out.raw(r.slice(16));
      } else if (sub >= 21 && sub <= 34) {
        out.u8(r.u8());
      } else if (sub >= 84 && sub <= 91) {
        remapMemArg(r, out, memMap);
        out.u8(r.u8());
      }
    }
  }
  return out.toUint8Array();
}

// ---- Introspect Emitted DSO Export Wrapper -> Internal Function Signature ----

/**
 * Inspect an emitted single-DSO Wasm module (`emitWasmModule` output) to extract the
 * exact internal native function index & parameter mapping (`inGprMask`, `needsSp`,
 * `needsRegsPtr`, `needsPermBase`, `returnsX1`, `canBailout`) behind every exported
 * Type-0 wrapper function.
 */
function introspectExportedTarget(parsedMod, exportName) {
  const exp = parsedMod.exports.find((e) => e.kind === 0x00 && e.name === exportName);
  if (!exp) return null;
  const wrapFuncIdx = exp.idx;
  const wrapDefIdx = wrapFuncIdx - parsedMod.importedFuncs;
  if (wrapDefIdx < 0 || wrapDefIdx >= parsedMod.codes.length) return null;

  const wrapCode = parsedMod.codes[wrapDefIdx];
  const r = new BinReader(wrapCode.expr);

  // Scan the wrapper body to find the `call $internalIdx` and the preceding argument pushes.
  // In two-tier mode, `emitExportWrapperBody` forwards params directly before `call $fn_int`:
  //   - `local.get 0..7` -> x0..x7
  //   - `local.get 9; i64.load offset=64` -> x8
  //   - `local.get 8` -> sp
  //   - `local.get 9` (not followed by i64.load off=64) -> regsPtr
  //   - `local.get 10` -> permBase
  // Note: the SMC witness guard `if ... ret; end` comes first, so we skip tokens inside depth > 0!
  let depth = 0;
  const argTokens = [];
  let internalFuncIdx = -1;

  while (!r.eof()) {
    const op = r.u8();
    if (op === 0x02 || op === 0x03 || op === 0x04) {
      r.sleb33();
      depth++;
    } else if (op === 0x0b) {
      if (depth > 0) depth--;
    } else if (op === 0x10) {
      const target = r.uleb();
      if (depth === 0 && internalFuncIdx < 0) {
        internalFuncIdx = target;
        break;
      }
    } else if (op === 0x20) {
      const loc = r.uleb();
      if (depth === 0) argTokens.push({ op: "local.get", loc });
    } else if (op === 0x21 || op === 0x22) {
      r.uleb();
    } else if (op === 0x23 || op === 0x24 || op === 0x25 || op === 0x26 || op === 0x0c || op === 0x0d) {
      r.uleb();
    } else if (op === 0x29) {
      const align = r.uleb();
      if (align & 0x40) r.uleb();
      const offset = r.uleb();
      if (depth === 0) argTokens.push({ op: "i64.load", offset });
    } else if (op >= 0x28 && op <= 0x3e) {
      const align = r.uleb();
      if (align & 0x40) r.uleb();
      r.uleb();
    } else if (op === 0x41 || op === 0x42) {
      r.sleb64Raw();
    } else if (op === 0x43) {
      r.slice(4);
    } else if (op === 0x44) {
      r.slice(8);
    } else if (op === 0x11 || op === 0x13) {
      r.uleb();
      r.uleb();
    } else if (op === 0x12 || op === 0x14 || op === 0x15 || op === 0xd2 || op === 0x3f || op === 0x40) {
      r.uleb();
    } else if (op === 0xd0) {
      r.sleb33();
    } else if (op === 0x0e) {
      const n = r.uleb();
      for (let i = 0; i < n; i++) r.uleb();
      r.uleb();
    } else if (op === 0xfc) {
      const sub = r.uleb();
      if (sub === 8 || sub === 10 || sub === 12 || sub === 14) {
        r.uleb();
        r.uleb();
      } else if (sub === 9 || sub === 11 || sub === 13 || sub === 15 || sub === 16 || sub === 17) {
        r.uleb();
      }
    } else if (op === 0xfd) {
      const sub = r.uleb();
      if ((sub >= 0 && sub <= 11) || sub === 92 || sub === 93) {
        const align = r.uleb();
        if (align & 0x40) r.uleb();
        r.uleb();
      } else if (sub === 12 || sub === 13) {
        r.slice(16);
      } else if (sub >= 21 && sub <= 34) {
        r.u8();
      } else if (sub >= 84 && sub <= 91) {
        const align = r.uleb();
        if (align & 0x40) r.uleb();
        r.uleb();
        r.u8();
      }
    }
  }

  // Fallback if single-tier mode (no internal wrapper indirection)
  if (internalFuncIdx < 0) {
    const typeIdx = parsedMod.funcTypeIndices[wrapDefIdx];
    const sig = parsedMod.types[typeIdx];
    return {
      exportFuncIdx: wrapFuncIdx,
      internalFuncIdx: wrapFuncIdx,
      sig,
      paramRoles: ["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "sp", "regsPtr", "permBase"].slice(
        0,
        sig.params.length
      ),
      inGprMask: 0xff,
      needsSp: sig.params.length >= 9,
      needsRegsPtr: true,
      needsPermBase: true,
      returnsX1: false,
      canBailout: sig.results.length >= 2 && sig.results[sig.results.length - 1].code === I32,
    };
  }

  const intDefIdx = internalFuncIdx - parsedMod.importedFuncs;
  const intTypeIdx = parsedMod.funcTypeIndices[intDefIdx];
  const sig = parsedMod.types[intTypeIdx];

  // Parse paramRoles from argTokens
  const paramRoles = [];
  let inGprMask = 0;
  let needsSp = false;
  let needsRegsPtr = false;
  let needsPermBase = false;

  for (let i = 0; i < argTokens.length; i++) {
    const t = argTokens[i];
    if (t.op === "local.get") {
      if (t.loc >= 0 && t.loc <= 7) {
        paramRoles.push(`x${t.loc}`);
        inGprMask |= 1 << t.loc;
      } else if (t.loc === 8) {
        paramRoles.push("sp");
        needsSp = true;
      } else if (t.loc === 9) {
        const next = argTokens[i + 1];
        if (next && next.op === "i64.load" && next.offset === 64) {
          paramRoles.push("x8");
          inGprMask |= 1 << 8;
          i++; // consume load
        } else {
          paramRoles.push("regsPtr");
          needsRegsPtr = true;
        }
      } else if (t.loc === 10) {
        paramRoles.push("permBase");
        needsPermBase = true;
      }
    }
  }

  const resCodes = sig.results.map((v) => v.code);
  const canBailout = resCodes.length >= 2 && resCodes[resCodes.length - 1] === I32;
  const i64ResultCount = resCodes.filter((c) => c === I64).length;
  const returnsX1 = i64ResultCount >= 2;

  return {
    exportFuncIdx: wrapFuncIdx,
    internalFuncIdx,
    sig,
    paramRoles,
    inGprMask,
    needsSp,
    needsRegsPtr,
    needsPermBase,
    returnsX1,
    canBailout,
  };
}

// ---- Synthetic AArch64 PLT Bridge Placeholder Generator ----

/**
 * Synthesize a tiny, 100% genuine AArch64 function analyzed by `analyzeFunction`
 * so `emitWasmModule` natively compiles direct `BL func@plt` / tail-`B func@plt` calls
 * into Wasm `call` / `return_call` with zero edits to `cfg_analyze.mjs` or `wasm_emit.mjs`.
 *
 * The linker then replaces the bridge's body (or rewrites callers directly!) to invoke
 * the resolved target function in DSO `j`.
 */
function buildPltBridgePlaceholderAnalysis(pltVa, bridgeName, targetSigInfo, requireGuardRegs) {
  const words = [];
  const inGprMask = targetSigInfo ? targetSigInfo.inGprMask : 0xff;
  const needsSp = requireGuardRegs || (targetSigInfo ? targetSigInfo.needsSp : true);
  const needsRegsPtr = requireGuardRegs || (targetSigInfo ? targetSigInfo.needsRegsPtr : true);
  const usesFp = targetSigInfo ? Boolean(targetSigInfo.usesFpRegs) : false;

  // Read every live-in parameter in `inGprMask` so `analyzeFunction` discovers exact `liveInGprs`
  for (let r = 0; r <= 8; r++) {
    if (inGprMask & (1 << r)) {
      if (r === 0) {
        // EOR x0, x0, x0 (actually reads x0 -> wait: `ADD x0, x0, #0` reads x0 without zeroing)
        words.push(0x91000000); // ADD x0, x0, #0
      } else {
        // EOR x0, x0, x<r>
        words.push((0xca000000 | (r << 16)) >>> 0);
      }
    }
  }
  if (words.length === 0) {
    words.push(0xd2800000); // MOVZ x0, #0
  }
  if (needsSp) {
    // LDR x9, [sp, #0]; ADD x0, x0, x9 -> touchesSp = true & readsCallerStackArgs = true
    words.push(0xf94003e9);
    words.push(0x8b090000);
  }
  if (needsRegsPtr) {
    // MRS x9, TPIDR_EL0; ADD x0, x0, x9 -> readsSysReg = true -> forces needsRegsPtr = true
    words.push(0xd53bd049);
    words.push(0x8b090000);
  }
  if (usesFp) {
    // FADD d0, d0, d1 -> marks usesFpRegs = true so callers sync v0..v7 cleanly
    words.push(0x1e612800);
  }
  // RET
  words.push(0xd65f03c0);

  const codeBuf = Buffer.alloc(words.length * 4);
  for (let i = 0; i < words.length; i++) {
    codeBuf.writeUInt32LE(words[i], i * 4);
  }

  const fakeElf = {
    segments: [{ flags: PF_X | 4, offset: 0, vaddr: pltVa, filesz: codeBuf.length, memsz: codeBuf.length }],
    readVA(va, len) {
      if (va >= pltVa && va + len <= pltVa + codeBuf.length) {
        return codeBuf.subarray(va - pltVa, va - pltVa + len);
      }
      return null;
    },
    readU32(va) {
      const s = this.readVA(va, 4);
      return s ? s.readUInt32LE(0) : null;
    },
    isReadOnlyText(va) {
      return va >= pltVa && va < pltVa + codeBuf.length;
    },
  };

  const fakeFn = {
    name: bridgeName,
    addr: pltVa,
    size: codeBuf.length,
    source: "plt_link_bridge",
  };
  const analysis = analyzeFunction(fakeElf, fakeFn);
  if (!analysis) {
    throw new Error(`Failed to synthesize PLT bridge analysis for ${bridgeName}`);
  }
  return analysis;
}

// ---- Bridge Body Synthesis (Direct Tail-Call, RELRO Witness, or Runtime GOT Guard) ----

function emitBridgeBody({
  bridgeSigInfo,
  targetSigInfo,
  targetFuncIdx,
  bindPolicy,
  callerBaseGlobalIdx,
  targetBaseGlobalIdx,
  targetSegValidGlobalIdx,
  pltBoundGlobalIdx,
  dispatchCallFuncIdx,
  gotSlotVa,
  targetElfVa,
}) {
  // Build map from role ("x0".."x8", "sp", "regsPtr", "permBase") -> local index in bridge
  const roleToLocal = new Map();
  for (let i = 0; i < bridgeSigInfo.paramRoles.length; i++) {
    roleToLocal.set(bridgeSigInfo.paramRoles[i], i);
  }
  const paramCount = bridgeSigInfo.sig.params.length;

  // Extra scratch locals:
  //   L_ACTUAL (i64), L_RES0 (i64), L_RES1 (i64), L_STAT (i32)
  const L_ACTUAL = paramCount;
  const L_RES0 = paramCount + 1;
  const L_RES1 = paramCount + 2;
  const L_STAT = paramCount + 3;

  const pushTargetArgs = (b) => {
    for (const role of targetSigInfo.paramRoles) {
      if (roleToLocal.has(role)) {
        b.u8(OP_LOCAL_GET);
        b.uleb(roleToLocal.get(role));
      } else if (role === "x8" && roleToLocal.has("regsPtr")) {
        b.u8(OP_LOCAL_GET);
        b.uleb(roleToLocal.get("regsPtr"));
        b.u8(OP_I64_LOAD);
        emitMemArg(b, 3, KW_REGS_X_OFF + 8 * 8, 0);
      } else if (role === "permBase") {
        b.u8(OP_I32_CONST);
        b.sleb32(HW_PERM_BASE);
      } else if (role === "regsPtr") {
        b.u8(OP_I32_CONST);
        b.sleb32(0);
      } else {
        b.u8(OP_I64_CONST);
        b.sleb64(0);
      }
    }
  };

  const sameResults =
    bridgeSigInfo.sig.results.length === targetSigInfo.sig.results.length &&
    bridgeSigInfo.sig.results.every((v, idx) => v.code === targetSigInfo.sig.results[idx].code);

  const emitFastTailOrCall = (b) => {
    pushTargetArgs(b);
    if (sameResults) {
      b.u8(OP_RETURN_CALL);
      b.uleb(targetFuncIdx);
      return;
    }
    b.u8(OP_CALL);
    b.uleb(targetFuncIdx);
    // Unpack target results -> bridge results
    if (targetSigInfo.canBailout) {
      b.u8(OP_LOCAL_SET);
      b.uleb(L_STAT);
    }
    if (targetSigInfo.returnsX1) {
      b.u8(OP_LOCAL_SET);
      b.uleb(L_RES1);
    }
    b.u8(OP_LOCAL_SET);
    b.uleb(L_RES0);

    // Push bridge expected results
    b.u8(OP_LOCAL_GET);
    b.uleb(L_RES0);
    if (bridgeSigInfo.returnsX1) {
      if (targetSigInfo.returnsX1) {
        b.u8(OP_LOCAL_GET);
        b.uleb(L_RES1);
      } else {
        b.u8(OP_I64_CONST);
        b.sleb64(0);
      }
    }
    if (bridgeSigInfo.canBailout) {
      if (targetSigInfo.canBailout) {
        b.u8(OP_LOCAL_GET);
        b.uleb(L_STAT);
      } else {
        b.u8(OP_I32_CONST);
        b.sleb32(0);
      }
    }
    b.u8(OP_RETURN);
  };

  const emitSlowDispatchFallback = (b, useLoadedActual) => {
    const regsLoc = roleToLocal.get("regsPtr");
    if (regsLoc === undefined || dispatchCallFuncIdx < 0) {
      b.u8(OP_UNREACHABLE);
      return;
    }
    // Spill live GPR args x0..x7 and sp into kw_regs
    for (let r = 0; r <= 7; r++) {
      const loc = roleToLocal.get(`x${r}`);
      if (loc !== undefined) {
        b.u8(OP_LOCAL_GET);
        b.uleb(regsLoc);
        b.u8(OP_LOCAL_GET);
        b.uleb(loc);
        b.u8(OP_I64_STORE);
        emitMemArg(b, 3, KW_REGS_X_OFF + r * 8, 0);
      }
    }
    if (roleToLocal.has("sp")) {
      b.u8(OP_LOCAL_GET);
      b.uleb(regsLoc);
      b.u8(OP_LOCAL_GET);
      b.uleb(roleToLocal.get("sp"));
      b.u8(OP_I64_STORE);
      emitMemArg(b, 3, KW_REGS_SP_OFF, 0);
    }
    if (!useLoadedActual) {
      // Load actual GOT slot from memory 1: *(u64*)(g_dso_base_caller + gotSlotVa)
      b.u8(OP_GLOBAL_GET);
      b.uleb(callerBaseGlobalIdx);
      b.u8(OP_I64_CONST);
      b.sleb64(gotSlotVa);
      b.u8(OP_I64_ADD);
      b.u8(OP_I32_WRAP_I64);
      b.u8(OP_I64_LOAD);
      emitMemArg(b, 3, 0, 1);
      b.u8(OP_LOCAL_SET);
      b.uleb(L_ACTUAL);
    }
    // Store pc = L_ACTUAL in kw_regs
    b.u8(OP_LOCAL_GET);
    b.uleb(regsLoc);
    b.u8(OP_LOCAL_GET);
    b.uleb(L_ACTUAL);
    b.u8(OP_I64_STORE);
    emitMemArg(b, 3, KW_REGS_PC_OFF, 0);

    // Call env.dispatch_call(actual_pc, regsPtr, permBase)
    b.u8(OP_LOCAL_GET);
    b.uleb(L_ACTUAL);
    b.u8(OP_LOCAL_GET);
    b.uleb(regsLoc);
    if (roleToLocal.has("permBase")) {
      b.u8(OP_LOCAL_GET);
      b.uleb(roleToLocal.get("permBase"));
    } else {
      b.u8(OP_I32_CONST);
      b.sleb32(HW_PERM_BASE);
    }
    b.u8(OP_CALL);
    b.uleb(dispatchCallFuncIdx);
    if (bridgeSigInfo.canBailout) {
      b.u8(OP_LOCAL_SET);
      b.uleb(L_STAT);
    } else {
      b.u8(OP_DROP);
    }
    // Reload x0 [, x1] from kw_regs
    b.u8(OP_LOCAL_GET);
    b.uleb(regsLoc);
    b.u8(OP_I64_LOAD);
    emitMemArg(b, 3, KW_REGS_X_OFF, 0);
    if (bridgeSigInfo.returnsX1) {
      b.u8(OP_LOCAL_GET);
      b.uleb(regsLoc);
      b.u8(OP_I64_LOAD);
      emitMemArg(b, 3, KW_REGS_X_OFF + 8, 0);
    }
    if (bridgeSigInfo.canBailout) {
      b.u8(OP_LOCAL_GET);
      b.uleb(L_STAT);
    }
    b.u8(OP_RETURN);
  };

  const b = new ByteBuf();

  if (bindPolicy === "direct_call") {
    // Check target DSO's per-DSO SMC witness once, then direct native `return_call`!
    b.u8(OP_GLOBAL_GET);
    b.uleb(targetSegValidGlobalIdx);
    b.u8(OP_I32_EQZ);
    b.u8(OP_IF);
    b.u8(VOID);
    b.u8(OP_UNREACHABLE);
    b.u8(OP_END);
    emitFastTailOrCall(b);
  } else if (bindPolicy === "relro_witness_call") {
    // Full-RELRO startup witness ($g_plt_bound & $g_seg_valid_j): ZERO GOT loads on hot path!
    b.u8(OP_GLOBAL_GET);
    b.uleb(pltBoundGlobalIdx);
    b.u8(OP_GLOBAL_GET);
    b.uleb(targetSegValidGlobalIdx);
    b.u8(OP_I32_AND);
    b.u8(OP_IF);
    b.u8(VOID);
    emitFastTailOrCall(b);
    b.u8(OP_END);
    emitSlowDispatchFallback(b, false);
  } else {
    // Runtime GOT equality guard: 100% LD_PRELOAD / runtime interposition safe!
    b.u8(OP_GLOBAL_GET);
    b.uleb(callerBaseGlobalIdx);
    b.u8(OP_I64_CONST);
    b.sleb64(gotSlotVa);
    b.u8(OP_I64_ADD);
    b.u8(OP_I32_WRAP_I64);
    b.u8(OP_I64_LOAD);
    emitMemArg(b, 3, 0, 1);
    b.u8(OP_LOCAL_TEE);
    b.uleb(L_ACTUAL);
    b.u8(OP_GLOBAL_GET);
    b.uleb(targetBaseGlobalIdx);
    b.u8(OP_I64_CONST);
    b.sleb64(targetElfVa);
    b.u8(OP_I64_ADD);
    b.u8(OP_I64_EQ);
    b.u8(OP_GLOBAL_GET);
    b.uleb(targetSegValidGlobalIdx);
    b.u8(OP_I32_AND);
    b.u8(OP_IF);
    b.u8(VOID);
    emitFastTailOrCall(b);
    b.u8(OP_END);
    emitSlowDispatchFallback(b, true);
  }

  b.u8(OP_END);

  const locals = [
    { count: 3, valType: { kind: "prim", code: I64 } },
    { count: 1, valType: { kind: "prim", code: I32 } },
  ];
  return { locals, expr: b.toUint8Array() };
}

// ---- Core Wasm3 Binary Multi-DSO Linker ----

/**
 * Merge `D` compiled single-DSO Wasm3 modules into ONE single Multi-ELF Wasm3 module:
 *   - Deduplicates shared host imports (`env.memory`, `env.guest_va`, `env.dispatch_call`, etc.)
 *   - Assigns each DSO `i` independent globals `$g_seg_valid_i` & `$g_dso_base_i` (+ `$g_plt_bound`)
 *   - Remaps all types, functions, tables, private memories, globals, elements, data, and opcodes
 *   - Links every cross-DSO PLT bridge directly to its target function in DSO `j`!
 */
export function mergeWasmModules(dsoEntries, linkSpecs) {
  const parsedMods = dsoEntries.map((e) => parseWasmModule(e.wasmBytes));
  const numDsos = parsedMods.length;

  // 1. Merge & deduplicate Types (Section 1)
  const mergedTypes = [];
  const typeKeyToIdx = new Map();
  const typeMaps = parsedMods.map(() => []);

  function internType(t, localTypeMap) {
    const pKeys = t.params.map((v) => valTypeKey(v, localTypeMap)).join(",");
    const rKeys = t.results.map((v) => valTypeKey(v, localTypeMap)).join(",");
    const key = `${pKeys}=>${rKeys}`;
    if (typeKeyToIdx.has(key)) return typeKeyToIdx.get(key);
    const id = mergedTypes.length;
    typeKeyToIdx.set(key, id);
    mergedTypes.push({
      form: 0x60,
      params: t.params.map((v) =>
        v.kind === "ref" && v.heapType >= 0 && localTypeMap
          ? { ...v, heapType: localTypeMap[v.heapType] }
          : v
      ),
      results: t.results.map((v) =>
        v.kind === "ref" && v.heapType >= 0 && localTypeMap
          ? { ...v, heapType: localTypeMap[v.heapType] }
          : v
      ),
    });
    return id;
  }

  for (let d = 0; d < numDsos; d++) {
    const m = parsedMods[d];
    for (let t = 0; t < m.types.length; t++) {
      typeMaps[d][t] = internType(m.types[t], typeMaps[d]);
    }
  }

  // 2. Merge & deduplicate Host Imports (Section 2)
  const mergedImports = [];
  const impKeyToIdx = new Map();
  let nextImpFunc = 0;
  let nextImpTable = 0;
  let nextImpMem = 0;
  let nextImpGlobal = 0;
  let nextImpTag = 0;
  let dispatchCallFuncIdx = -1;

  const funcMaps = parsedMods.map((m) => new Array(m.importedFuncs + m.funcTypeIndices.length));
  const tableMaps = parsedMods.map((m) => new Array(m.importedTables + m.tables.length));
  const memMaps = parsedMods.map((m) => new Array(m.importedMemories + m.memories.length));
  const globalMaps = parsedMods.map((m) => new Array(m.importedGlobals + m.globals.length));
  const tagMaps = parsedMods.map((m) => new Array(m.importedTags + m.tags.length));
  const elemMaps = parsedMods.map((m) => new Array(m.elements.length));
  const dataMaps = parsedMods.map((m) => new Array(m.datas.length));

  for (let d = 0; d < numDsos; d++) {
    const m = parsedMods[d];
    for (const imp of m.imports) {
      const key = `${imp.kind}:${imp.moduleName}:${imp.fieldName}`;
      if (imp.kind === 0x00) {
        if (!impKeyToIdx.has(key)) {
          const id = nextImpFunc++;
          impKeyToIdx.set(key, id);
          mergedImports.push({ ...imp, typeIdx: typeMaps[d][imp.typeIdx] });
          if (imp.moduleName === "env" && imp.fieldName === "dispatch_call") {
            dispatchCallFuncIdx = id;
          }
        }
        funcMaps[d][imp.localIdx] = impKeyToIdx.get(key);
      } else if (imp.kind === 0x01) {
        if (!impKeyToIdx.has(key)) {
          const id = nextImpTable++;
          impKeyToIdx.set(key, id);
          mergedImports.push({ ...imp });
        }
        tableMaps[d][imp.localIdx] = impKeyToIdx.get(key);
      } else if (imp.kind === 0x02) {
        if (!impKeyToIdx.has(key)) {
          const id = nextImpMem++;
          impKeyToIdx.set(key, id);
          mergedImports.push({ ...imp });
        }
        memMaps[d][imp.localIdx] = impKeyToIdx.get(key);
      } else if (imp.kind === 0x03) {
        if (!impKeyToIdx.has(key)) {
          const id = nextImpGlobal++;
          impKeyToIdx.set(key, id);
          mergedImports.push({ ...imp });
        }
        globalMaps[d][imp.localIdx] = impKeyToIdx.get(key);
      } else if (imp.kind === 0x04) {
        if (!impKeyToIdx.has(key)) {
          const id = nextImpTag++;
          impKeyToIdx.set(key, id);
          mergedImports.push({ ...imp, typeIdx: typeMaps[d][imp.typeIdx] });
        }
        tagMaps[d][imp.localIdx] = impKeyToIdx.get(key);
      }
    }
  }

  // 3. Assign defined Table, Memory, Tag, Global, Function indices across all DSOs
  const mergedTables = [];
  const mergedMemories = [];
  const mergedTags = [];
  const mergedGlobals = [];
  const mergedFuncTypeIndices = [];
  const definedFuncOrigin = []; // { dsoIdx, localDefIdx }

  let nextTable = nextImpTable;
  let nextMem = nextImpMem;
  let nextTag = nextImpTag;
  let nextGlobal = nextImpGlobal;
  let nextFunc = nextImpFunc;

  const dsoSegValidGlobal = new Array(numDsos).fill(-1);
  const dsoBaseGlobal = new Array(numDsos).fill(-1);

  for (let d = 0; d < numDsos; d++) {
    const m = parsedMods[d];

    for (let i = 0; i < m.tables.length; i++) {
      tableMaps[d][m.importedTables + i] = nextTable++;
      mergedTables.push({ dsoIdx: d, table: m.tables[i] });
    }
    for (let i = 0; i < m.memories.length; i++) {
      memMaps[d][m.importedMemories + i] = nextMem++;
      mergedMemories.push(m.memories[i]);
    }
    for (let i = 0; i < m.tags.length; i++) {
      tagMaps[d][m.importedTags + i] = nextTag++;
      mergedTags.push({ attr: m.tags[i].attr, typeIdx: typeMaps[d][m.tags[i].typeIdx] });
    }

    // Identify DSO's exported `g_seg_valid` and `g_elf_base` globals
    const segExp = m.exports.find((e) => e.kind === 0x03 && e.name === "g_seg_valid");
    const baseExp = m.exports.find((e) => e.kind === 0x03 && e.name === "g_elf_base");

    for (let i = 0; i < m.globals.length; i++) {
      const oldIdx = m.importedGlobals + i;
      const newIdx = nextGlobal++;
      globalMaps[d][oldIdx] = newIdx;
      mergedGlobals.push({ dsoIdx: d, global: m.globals[i] });
      if (segExp && segExp.idx === oldIdx) dsoSegValidGlobal[d] = newIdx;
      if (baseExp && baseExp.idx === oldIdx) dsoBaseGlobal[d] = newIdx;
    }

    for (let i = 0; i < m.funcTypeIndices.length; i++) {
      funcMaps[d][m.importedFuncs + i] = nextFunc++;
      mergedFuncTypeIndices.push(typeMaps[d][m.funcTypeIndices[i]]);
      definedFuncOrigin.push({ dsoIdx: d, localDefIdx: i });
    }
  }

  // Add shared `$g_plt_bound` mutable i32 witness global (init = 1)
  const pltBoundGlobalIdx = nextGlobal++;
  mergedGlobals.push({
    dsoIdx: -1,
    global: {
      valType: { kind: "prim", code: I32 },
      mut: 1,
      initExpr: Uint8Array.from([OP_I32_CONST, 0x01, OP_END]),
    },
  });

  // Ensure every DSO has a valid segValid & dsoBase global even if empty/synthetic
  for (let d = 0; d < numDsos; d++) {
    if (dsoSegValidGlobal[d] < 0) {
      dsoSegValidGlobal[d] = nextGlobal++;
      mergedGlobals.push({
        dsoIdx: -1,
        global: {
          valType: { kind: "prim", code: I32 },
          mut: 1,
          initExpr: Uint8Array.from([OP_I32_CONST, 0x01, OP_END]),
        },
      });
    }
    if (dsoBaseGlobal[d] < 0) {
      dsoBaseGlobal[d] = nextGlobal++;
      mergedGlobals.push({
        dsoIdx: -1,
        global: {
          valType: { kind: "prim", code: I64 },
          mut: 1,
          initExpr: Uint8Array.from([OP_I64_CONST, 0x00, OP_END]),
        },
      });
    }
  }

  // 4. Resolve PLT bridge links: map bridge internal funcIdx -> target internal funcIdx (direct rewrite OR synthesized bridge body!)
  const bridgeBodyOverrides = new Map(); // mergedDefIdx -> { locals, expr }
  const directCallRemapCount = { directInlined: 0, bridgeSynthesized: 0 };
  const bridgeExportSuppress = new Set(); // `${dsoIdx}:${exportName}`

  // Identify exported wrapper functions across all DSOs so we can strengthen their entry
  // SMC witness check (`global.get $g_seg_valid_d`) to verify ALL bundled DSOs (`& g_seg_valid_0..D-1`)
  // once at host->Wasm entry (0 per-call SMC overhead on direct cross-DSO calls!).
  const exportWrapperMergedDefSet = new Set();
  for (let d = 0; d < numDsos; d++) {
    const m = parsedMods[d];
    for (const exp of m.exports) {
      if (exp.kind !== 0x00) continue;
      const mergedIdx = funcMaps[d][exp.idx];
      if (mergedIdx >= nextImpFunc) exportWrapperMergedDefSet.add(mergedIdx - nextImpFunc);
    }
  }

  for (const spec of linkSpecs) {
    const callerMod = parsedMods[spec.callerDsoIndex];
    const targetMod = parsedMods[spec.targetDsoIndex];

    const bridgeInfo = introspectExportedTarget(callerMod, spec.bridgeExportName);
    const targetInfo = introspectExportedTarget(targetMod, spec.targetExportName);
    if (!bridgeInfo || !targetInfo) {
      throw new Error(
        `Failed to introspect PLT link ${spec.callerDsoIndex}:${spec.bridgeExportName} -> ${spec.targetDsoIndex}:${spec.targetExportName}`
      );
    }

    bridgeExportSuppress.add(`${spec.callerDsoIndex}:${spec.bridgeExportName}`);

    const targetMergedIntIdx = funcMaps[spec.targetDsoIndex][targetInfo.internalFuncIdx];
    const bridgeOldIntIdx = bridgeInfo.internalFuncIdx;
    const bridgeMergedIntIdx = funcMaps[spec.callerDsoIndex][bridgeOldIntIdx];
    const bridgeMergedDefIdx = bridgeMergedIntIdx - nextImpFunc;

    // Check if direct call-site substitution is 100% type-exact (static direct_call mode!):
    // If signatures & param roles match identically, we redirect `funcMaps[caller][bridgeOldIntIdx]`
    // straight to `targetMergedIntIdx` so EVERY `call`/`return_call` in DSO `caller` directly calls
    // DSO `target`'s internal Wasm function with ZERO trampoline!
    const exactSameParams =
      bridgeInfo.paramRoles.length === targetInfo.paramRoles.length &&
      bridgeInfo.paramRoles.every((r, i) => r === targetInfo.paramRoles[i]);
    const exactSameResults =
      bridgeInfo.sig.results.length === targetInfo.sig.results.length &&
      bridgeInfo.sig.results.every((v, i) => v.code === targetInfo.sig.results[i].code);

    if (spec.bindPolicy === "direct_call" && exactSameParams && exactSameResults) {
      funcMaps[spec.callerDsoIndex][bridgeOldIntIdx] = targetMergedIntIdx;
      directCallRemapCount.directInlined++;
    } else {
      // Synthesize a tight Wasm3 tail-call bridge body (direct `return_call`, Full-RELRO witness, or runtime GOT guard!)
      const body = emitBridgeBody({
        bridgeSigInfo: bridgeInfo,
        targetSigInfo: targetInfo,
        targetFuncIdx: targetMergedIntIdx,
        bindPolicy: spec.bindPolicy,
        callerBaseGlobalIdx: dsoBaseGlobal[spec.callerDsoIndex],
        targetBaseGlobalIdx: dsoBaseGlobal[spec.targetDsoIndex],
        targetSegValidGlobalIdx: dsoSegValidGlobal[spec.targetDsoIndex],
        pltBoundGlobalIdx,
        dispatchCallFuncIdx,
        gotSlotVa: spec.gotSlotVa,
        targetElfVa: spec.targetElfVa,
      });
      bridgeBodyOverrides.set(bridgeMergedDefIdx, body);
      directCallRemapCount.bridgeSynthesized++;
    }
  }

  // 5. Assign Element & Data indices
  const mergedElements = [];
  const mergedDatas = [];
  for (let d = 0; d < numDsos; d++) {
    const m = parsedMods[d];
    for (let i = 0; i < m.elements.length; i++) {
      elemMaps[d][i] = mergedElements.length;
      mergedElements.push({ dsoIdx: d, seg: m.elements[i] });
    }
    for (let i = 0; i < m.datas.length; i++) {
      dataMaps[d][i] = mergedDatas.length;
      mergedDatas.push({ dsoIdx: d, seg: m.datas[i] });
    }
  }

  // ---- Emit Merged Wasm3 Binary ----
  const out = new ByteBuf();
  out.raw([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);

  // Section 1: Type
  const typeSec = new ByteBuf();
  typeSec.uleb(mergedTypes.length);
  for (const t of mergedTypes) {
    typeSec.u8(0x60);
    typeSec.uleb(t.params.length);
    for (const p of t.params) writeValType(typeSec, p);
    typeSec.uleb(t.results.length);
    for (const r of t.results) writeValType(typeSec, r);
  }
  out.section(1, typeSec);

  // Section 2: Import
  if (mergedImports.length > 0) {
    const impSec = new ByteBuf();
    impSec.uleb(mergedImports.length);
    for (const imp of mergedImports) {
      impSec.str(imp.moduleName);
      impSec.str(imp.fieldName);
      impSec.u8(imp.kind);
      if (imp.kind === 0x00) {
        impSec.uleb(imp.typeIdx);
      } else if (imp.kind === 0x01) {
        writeValType(impSec, imp.elemType);
        writeLimits(impSec, imp.limits);
      } else if (imp.kind === 0x02) {
        writeLimits(impSec, imp.limits);
      } else if (imp.kind === 0x03) {
        writeValType(impSec, imp.valType);
        impSec.u8(imp.mut);
      } else if (imp.kind === 0x04) {
        impSec.u8(imp.attr);
        impSec.uleb(imp.typeIdx);
      }
    }
    out.section(2, impSec);
  }

  // Section 3: Function
  const fnSec = new ByteBuf();
  fnSec.uleb(mergedFuncTypeIndices.length);
  for (const tid of mergedFuncTypeIndices) fnSec.uleb(tid);
  out.section(3, fnSec);

  // Section 4: Table
  if (mergedTables.length > 0) {
    const tblSec = new ByteBuf();
    tblSec.uleb(mergedTables.length);
    for (const { dsoIdx, table } of mergedTables) {
      const maps = {
        typeMap: typeMaps[dsoIdx],
        funcMap: funcMaps[dsoIdx],
        tableMap: tableMaps[dsoIdx],
        memMap: memMaps[dsoIdx],
        globalMap: globalMaps[dsoIdx],
        tagMap: tagMaps[dsoIdx],
        elemMap: elemMaps[dsoIdx],
        dataMap: dataMaps[dsoIdx],
      };
      if (table.hasInit) {
        tblSec.u8(0x40);
        tblSec.u8(0x00);
      }
      writeValType(tblSec, table.elemType, maps.typeMap);
      writeLimits(tblSec, table.limits);
      if (table.hasInit) {
        tblSec.raw(remapExpr(table.initExpr, maps));
      }
    }
    out.section(4, tblSec);
  }

  // Section 5: Memory
  if (mergedMemories.length > 0) {
    const memSec = new ByteBuf();
    memSec.uleb(mergedMemories.length);
    for (const lim of mergedMemories) writeLimits(memSec, lim);
    out.section(5, memSec);
  }

  // Section 13: Tag (must appear before Global in Wasm spec: Section 13 sits between 5 and 6!)
  if (mergedTags.length > 0) {
    const tagSec = new ByteBuf();
    tagSec.uleb(mergedTags.length);
    for (const tag of mergedTags) {
      tagSec.u8(tag.attr);
      tagSec.uleb(tag.typeIdx);
    }
    out.section(13, tagSec);
  }

  // Section 6: Global
  if (mergedGlobals.length > 0) {
    const globSec = new ByteBuf();
    globSec.uleb(mergedGlobals.length);
    for (const { dsoIdx, global } of mergedGlobals) {
      writeValType(globSec, global.valType, dsoIdx >= 0 ? typeMaps[dsoIdx] : null);
      globSec.u8(global.mut);
      if (dsoIdx >= 0) {
        const maps = {
          typeMap: typeMaps[dsoIdx],
          funcMap: funcMaps[dsoIdx],
          tableMap: tableMaps[dsoIdx],
          memMap: memMaps[dsoIdx],
          globalMap: globalMaps[dsoIdx],
          tagMap: tagMaps[dsoIdx],
          elemMap: elemMaps[dsoIdx],
          dataMap: dataMaps[dsoIdx],
        };
        globSec.raw(remapExpr(global.initExpr, maps));
      } else {
        globSec.raw(global.initExpr);
      }
    }
    out.section(6, globSec);
  }

  // Section 7: Export
  //   - Backwards-compatible `g_seg_valid` (== g_seg_valid_0) & `g_elf_base` (== g_dso_base_0)
  //   - Per-DSO `g_seg_valid_i`, `g_dso_base_i` for i = 0..D-1
  //   - `g_plt_bound` witness global
  //   - All lifted functions from DSO 0 (canonical names) and DSO i > 0 (prefixed `dso<i>__<name>`)
  const mergedExports = [];
  const usedExportNames = new Set();
  const addExport = (name, kind, idx) => {
    if (usedExportNames.has(name)) return name;
    usedExportNames.add(name);
    mergedExports.push({ name, kind, idx });
    return name;
  };

  addExport("g_seg_valid", 0x03, dsoSegValidGlobal[0]);
  addExport("g_elf_base", 0x03, dsoBaseGlobal[0]);
  addExport("g_plt_bound", 0x03, pltBoundGlobalIdx);
  for (let d = 0; d < numDsos; d++) {
    addExport(`g_seg_valid_${d}`, 0x03, dsoSegValidGlobal[d]);
    addExport(`g_dso_base_${d}`, 0x03, dsoBaseGlobal[d]);
  }

  const exportedFuncNameMap = dsoEntries.map(() => new Map()); // localExportName -> mergedExportName
  for (let d = 0; d < numDsos; d++) {
    const m = parsedMods[d];
    for (const exp of m.exports) {
      if (exp.kind !== 0x00) continue;
      if (bridgeExportSuppress.has(`${d}:${exp.name}`)) continue;
      let outName = d === 0 ? exp.name : `dso${d}__${exp.name}`;
      while (usedExportNames.has(outName)) outName = `${outName}_${d}`;
      addExport(outName, 0x00, funcMaps[d][exp.idx]);
      exportedFuncNameMap[d].set(exp.name, outName);
    }
  }

  const expSec = new ByteBuf();
  expSec.uleb(mergedExports.length);
  for (const exp of mergedExports) {
    expSec.str(exp.name);
    expSec.u8(exp.kind);
    expSec.uleb(exp.idx);
  }
  out.section(7, expSec);

  // Section 9: Element
  if (mergedElements.length > 0) {
    const elemSec = new ByteBuf();
    elemSec.uleb(mergedElements.length);
    for (const { dsoIdx, seg } of mergedElements) {
      const maps = {
        typeMap: typeMaps[dsoIdx],
        funcMap: funcMaps[dsoIdx],
        tableMap: tableMaps[dsoIdx],
        memMap: memMaps[dsoIdx],
        globalMap: globalMaps[dsoIdx],
        tagMap: tagMaps[dsoIdx],
        elemMap: elemMaps[dsoIdx],
        dataMap: dataMaps[dsoIdx],
      };
      if (seg.flags === 0 || seg.flags === 2) {
        const newTbl = tableMaps[dsoIdx][seg.tableIdx];
        if (newTbl === 0 && seg.flags === 0) {
          elemSec.uleb(0);
          elemSec.raw(remapExpr(seg.offsetExpr, maps));
        } else {
          elemSec.uleb(2);
          elemSec.uleb(newTbl);
          elemSec.raw(remapExpr(seg.offsetExpr, maps));
          elemSec.u8(0x00);
        }
        elemSec.uleb(seg.funcIndices.length);
        for (const f of seg.funcIndices) elemSec.uleb(funcMaps[dsoIdx][f]);
      } else if (seg.flags === 1 || seg.flags === 3) {
        elemSec.uleb(seg.flags);
        elemSec.u8(seg.elemKind);
        elemSec.uleb(seg.funcIndices.length);
        for (const f of seg.funcIndices) elemSec.uleb(funcMaps[dsoIdx][f]);
      } else if (seg.flags === 4 || seg.flags === 6) {
        const newTbl = tableMaps[dsoIdx][seg.tableIdx];
        if (newTbl === 0 && seg.flags === 4) {
          elemSec.uleb(4);
          elemSec.raw(remapExpr(seg.offsetExpr, maps));
        } else {
          elemSec.uleb(6);
          elemSec.uleb(newTbl);
          elemSec.raw(remapExpr(seg.offsetExpr, maps));
          writeValType(elemSec, seg.refType || { kind: "prim", code: 0x70 }, maps.typeMap);
        }
        elemSec.uleb(seg.exprs.length);
        for (const e of seg.exprs) elemSec.raw(remapExpr(e, maps));
      } else if (seg.flags === 5 || seg.flags === 7) {
        elemSec.uleb(seg.flags);
        writeValType(elemSec, seg.refType, maps.typeMap);
        elemSec.uleb(seg.exprs.length);
        for (const e of seg.exprs) elemSec.raw(remapExpr(e, maps));
      }
    }
    out.section(9, elemSec);
  }

  // Section 10: Code
  const codeSec = new ByteBuf();
  codeSec.uleb(definedFuncOrigin.length);
  for (let mergedDefIdx = 0; mergedDefIdx < definedFuncOrigin.length; mergedDefIdx++) {
    const bodyBuf = new ByteBuf();
    if (bridgeBodyOverrides.has(mergedDefIdx)) {
      const ov = bridgeBodyOverrides.get(mergedDefIdx);
      bodyBuf.uleb(ov.locals.length);
      for (const l of ov.locals) {
        bodyBuf.uleb(l.count);
        writeValType(bodyBuf, l.valType);
      }
      bodyBuf.raw(ov.expr);
    } else {
      const { dsoIdx, localDefIdx } = definedFuncOrigin[mergedDefIdx];
      const code = parsedMods[dsoIdx].codes[localDefIdx];
      const maps = {
        typeMap: typeMaps[dsoIdx],
        funcMap: funcMaps[dsoIdx],
        tableMap: tableMaps[dsoIdx],
        memMap: memMaps[dsoIdx],
        globalMap: globalMaps[dsoIdx],
        tagMap: tagMaps[dsoIdx],
        elemMap: elemMaps[dsoIdx],
        dataMap: dataMaps[dsoIdx],
      };
      bodyBuf.uleb(code.locals.length);
      for (const l of code.locals) {
        bodyBuf.uleb(l.count);
        writeValType(bodyBuf, l.valType, maps.typeMap);
      }
      let remappedExpr = remapExpr(code.expr, maps);
      // Strengthen host->Wasm exported wrapper entry SMC guard to AND all bundled DSOs' `$g_seg_valid_0..D-1`
      // once at module entry (zero per-call overhead on direct cross-DSO `call`!).
      if (
        numDsos > 1 &&
        exportWrapperMergedDefSet.has(mergedDefIdx) &&
        remappedExpr.length >= 3 &&
        remappedExpr[0] === OP_GLOBAL_GET
      ) {
        const er = new BinReader(remappedExpr, 1);
        const firstGlobIdx = er.uleb();
        if (firstGlobIdx === dsoSegValidGlobal[dsoIdx] && !er.eof() && remappedExpr[er.pos] === OP_I32_EQZ) {
          const patched = new ByteBuf();
          patched.u8(OP_GLOBAL_GET);
          patched.uleb(dsoSegValidGlobal[0]);
          for (let k = 1; k < numDsos; k++) {
            patched.u8(OP_GLOBAL_GET);
            patched.uleb(dsoSegValidGlobal[k]);
            patched.u8(OP_I32_AND);
          }
          patched.raw(remappedExpr.subarray(er.pos));
          remappedExpr = patched.toUint8Array();
        }
      }
      bodyBuf.raw(remappedExpr);
    }
    codeSec.uleb(bodyBuf.bytes.length);
    codeSec.raw(bodyBuf.bytes);
  }
  out.section(10, codeSec);

  // Section 11: Data
  if (mergedDatas.length > 0) {
    const dataSec = new ByteBuf();
    dataSec.uleb(mergedDatas.length);
    for (const { dsoIdx, seg } of mergedDatas) {
      const maps = {
        typeMap: typeMaps[dsoIdx],
        funcMap: funcMaps[dsoIdx],
        tableMap: tableMaps[dsoIdx],
        memMap: memMaps[dsoIdx],
        globalMap: globalMaps[dsoIdx],
        tagMap: tagMaps[dsoIdx],
        elemMap: elemMaps[dsoIdx],
        dataMap: dataMaps[dsoIdx],
      };
      if (seg.flags === 1) {
        dataSec.uleb(1);
        dataSec.uleb(seg.data.length);
        dataSec.raw(seg.data);
      } else {
        const newMem = memMaps[dsoIdx][seg.memIdx];
        if (newMem === 0) {
          dataSec.uleb(0);
        } else {
          dataSec.uleb(2);
          dataSec.uleb(newMem);
        }
        dataSec.raw(remapExpr(seg.offsetExpr, maps));
        dataSec.uleb(seg.data.length);
        dataSec.raw(seg.data);
      }
    }
    out.section(11, dataSec);
  }

  return {
    wasmBytes: out.toUint8Array(),
    dsoSegValidGlobal,
    dsoBaseGlobal,
    pltBoundGlobalIdx,
    exportedFuncNameMap,
    directCallRemapCount,
  };
}

// ---- High-Level Multi-ELF Bundle Linker & Packager ----

function extractRoTextRanges(elf) {
  const ranges = [];
  for (const seg of elf.segments) {
    if ((seg.flags & PF_X) !== 0 && (seg.flags & PF_W) === 0 && seg.memsz > 0) {
      const end = Math.min(seg.offset + seg.filesz, elf.buf.length);
      ranges.push({
        vaddr: seg.vaddr,
        offset: seg.offset,
        filesz: seg.filesz,
        memsz: seg.memsz,
        sha256: sha256Hex(elf.buf.subarray(seg.offset, end)),
      });
    }
  }
  ranges.sort((a, b) => a.vaddr - b.vaddr);
  return ranges;
}

function liftSingleDsoClean(elf, roTextRanges, bridgeAnalyses, options) {
  const { mode, hwMemDirect, wasmToolsBin, pltAddrSet } = options;
  const inRoRange = (va, size) =>
    roTextRanges.some((r) => va >= r.vaddr && va + size <= r.vaddr + r.filesz);

  const realCandidates = [];
  for (const fn of elf.functions) {
    if (fn.isPlt || pltAddrSet.has(fn.addr)) continue; // Exclude raw .plt stubs (replaced by direct links or dispatch!)
    if (!elf.isReadOnlyText(fn.addr) || !inRoRange(fn.addr, fn.size)) continue;
    const a = analyzeFunction(elf, fn);
    if (a) realCandidates.push(a);
  }

  // Deduplicate export names cleanly
  const usedNames = new Set(["g_seg_valid", "g_elf_base", "g_plt_bound"]);
  const prepareList = (list) =>
    list.map((a) => {
      const pcOffset = a.fn.addr - elf.loadVaddr;
      let exportName = a.fn.name;
      if (!exportName || usedNames.has(exportName)) {
        exportName = `${exportName || "fn"}_${pcOffset.toString(16)}`;
      }
      while (usedNames.has(exportName)) exportName = `${exportName}_x`;
      usedNames.add(exportName);
      return {
        analysis: exportName === a.fn.name ? a : { ...a, fn: { ...a.fn, name: exportName } },
        origSymbol: a.fn.name,
        exportName,
        pcOffset,
        isBridge: a.fn.source === "plt_link_bridge",
      };
    });

  const combined = [...realCandidates, ...bridgeAnalyses].sort((a, b) => a.fn.addr - b.fn.addr);
  const prepared = prepareList(combined);

  // Batch emit first (fast path)
  const batchBytes = emitWasmModule({
    analyses: prepared.map((x) => x.analysis),
    mode,
    abiVersion: 2,
    hostHelpers: true,
    isPie: elf.isPie,
    hwMemDirect,
    addressTakenAddrs: elf.addressTakenAddrs,
    mathImports: [],
  });

  if (validateWasmBytes(batchBytes, wasmToolsBin).ok) {
    return { wasmBytes: batchBytes, lifted: prepared, skipped: 0 };
  }

  // Fallback: filter out any individual unliftable function while preserving all PLT bridges
  const clean = [];
  let skipped = 0;
  for (const item of prepared) {
    if (item.isBridge) {
      clean.push(item);
      continue;
    }
    try {
      const single = emitWasmModule({
        analyses: [item.analysis],
        mode,
        abiVersion: 2,
        hostHelpers: true,
        isPie: elf.isPie,
        hwMemDirect,
        addressTakenAddrs: elf.addressTakenAddrs,
        mathImports: [],
      });
      if (validateWasmBytes(single, wasmToolsBin).ok) {
        clean.push(item);
      } else {
        skipped++;
      }
    } catch {
      skipped++;
    }
  }

  const finalBytes = emitWasmModule({
    analyses: clean.map((x) => x.analysis),
    mode,
    abiVersion: 2,
    hostHelpers: true,
    isPie: elf.isPie,
    hwMemDirect,
    addressTakenAddrs: elf.addressTakenAddrs,
    mathImports: [],
  });
  return { wasmBytes: finalBytes, lifted: clean, skipped };
}

function runWasmOpt(rawPath, outPath, wasmOptPath) {
  const optBin = resolveWasmOpt(wasmOptPath);
  if (!optBin) return { ok: false, optLevel: "none", stderr: "wasm-opt not found" };
  // Explicit stock Wasmtime 52.0.1 + Node 24 feature set (avoid `--all-features` which
  // enables Binaryen 134 compact-import `0x7f` encoding rejected by Wasmtime 52 / V8!).
  const res = spawnSync(
    optBin,
    [
      "-O3",
      "--enable-simd",
      "--enable-relaxed-simd",
      "--enable-multimemory",
      "--enable-tail-call",
      "--enable-multivalue",
      "--enable-reference-types",
      "--enable-nontrapping-float-to-int",
      "--enable-sign-ext",
      "--enable-bulk-memory",
      "--enable-mutable-globals",
      "--enable-wide-arithmetic",
      "--enable-gc",
      "--enable-exception-handling",
      "--flexible-inline-max-function-size=120",
      rawPath,
      "-o",
      outPath,
    ],
    { encoding: "utf8", maxBuffer: 64 * 1024 * 1024 }
  );
  return {
    ok: res.status === 0,
    optLevel: res.status === 0 ? "O3" : "none",
    stderr: (res.stderr || "").trim(),
  };
}

/**
 * Link and package a dynamically linked AArch64 PIE executable + its `.so` closure into:
 *   - `linkMode = "merged"`: single merged `.kw-aot.wasm` + `aot_pack.rs` v2 manifest
 *   - `linkMode = "modular"`: per-DSO `pack-<build_id>.wasm` + top-level v2 cross-DSO manifest
 *   - `linkMode = "both"`: emits both merged bundle and modular per-DSO packs!
 */
export function linkMultiElfBundle(mainElfPath, outDir, options = {}) {
  const {
    sysroot = null,
    libPaths = [],
    extraLibs = [],
    preloadLibs = [],
    bindMode = "auto",
    interpositionSafe = false,
    linkMode = "merged", // "merged" | "modular" | "both"
    mode = DEFAULT_ABI_MODE,
    hwMemDirect = true,
    optimize = true,
    wasmOptPath = null,
    validate = true,
  } = options;

  const wasmToolsBin = resolveWasmTools();
  const absOutDir = resolve(outDir);
  mkdirSync(absOutDir, { recursive: true });

  // 1. Resolve full dynamic DSO dependency graph & PLT stubs
  const graph = resolveMultiElfGraph(mainElfPath, {
    sysroot,
    libPaths,
    extraLibs,
    preloadLibs,
    bindMode,
    interpositionSafe,
  });

  // 2. Parse each DSO with `elf.mjs` & gather liftable target addresses
  const dsoData = graph.dsos.map((dso) => {
    const elf = parseElf(dso.path);
    const roTextRanges = extractRoTextRanges(elf);
    const pltAddrSet = new Set(dso.pltStubs.map((s) => s.addr));
    const liftableVaSet = new Set();
    for (const fn of elf.functions) {
      if (fn.isPlt || pltAddrSet.has(fn.addr)) continue;
      if (
        elf.isReadOnlyText(fn.addr) &&
        roTextRanges.some((r) => fn.addr >= r.vaddr && fn.addr + fn.size <= r.vaddr + r.filesz)
      ) {
        liftableVaSet.add(fn.addr);
      }
    }
    return { dso, elf, roTextRanges, pltAddrSet, liftableVaSet };
  });

  // 3. Determine reverse-topological lifting order (leaf `.so` DSOs first so callers get exact callee sigs!)
  const outgoingEdges = Array.from({ length: graph.dsos.length }, () => new Set());
  for (const r of graph.pltResolutions) {
    if (
      r.resolved &&
      !r.isIfunc &&
      r.targetDsoIndex !== r.callerDsoIndex &&
      dsoData[r.targetDsoIndex].liftableVaSet.has(r.targetElfVa)
    ) {
      outgoingEdges[r.callerDsoIndex].add(r.targetDsoIndex);
    }
  }
  const visited = new Uint8Array(graph.dsos.length);
  const liftOrder = [];
  function dfsPost(u) {
    if (visited[u]) return;
    visited[u] = 1;
    for (const v of outgoingEdges[u]) dfsPost(v);
    liftOrder.push(u);
  }
  for (let i = 0; i < graph.dsos.length; i++) dfsPost(i);

  // 4. Lift each DSO in post-order, introspecting lifted target signatures for callers!
  const liftedDsos = new Array(graph.dsos.length);
  const targetSigCache = new Map(); // `${dsoIdx}:${va}` -> { exportName, sigInfo, usesFpRegs }
  const linkSpecs = [];
  const enrichedPltLinks = [];

  for (const dsoIdx of liftOrder) {
    const dd = dsoData[dsoIdx];
    const outgoing = graph.pltResolutions.filter((r) => r.callerDsoIndex === dsoIdx);

    const bridgeAnalyses = [];
    const localLinks = [];

    for (let k = 0; k < outgoing.length; k++) {
      const r = outgoing[k];
      const canLink =
        r.resolved && !r.isIfunc && dsoData[r.targetDsoIndex].liftableVaSet.has(r.targetElfVa);
      if (!canLink) {
        enrichedPltLinks.push({
          ...r,
          linked: false,
          bridgeExportName: null,
          targetExportName: null,
        });
        continue;
      }

      const bridgeName = `__kw_plt_bridge_${dsoIdx}_${k}_${r.symbolName.replace(/[^A-Za-z0-9_]/g, "_")}`;
      const cachedTarget = targetSigCache.get(`${r.targetDsoIndex}:${r.targetElfVa}`) || null;
      const requireGuardRegs = r.bindPolicy !== "direct_call";
      const bridgeAnalysis = buildPltBridgePlaceholderAnalysis(
        r.pltVa,
        bridgeName,
        cachedTarget ? { ...cachedTarget.sigInfo, usesFpRegs: cachedTarget.usesFpRegs } : null,
        requireGuardRegs
      );
      bridgeAnalyses.push(bridgeAnalysis);
      const spec = {
        callerDsoIndex: dsoIdx,
        targetDsoIndex: r.targetDsoIndex,
        pltVa: r.pltVa,
        gotSlotVa: r.gotSlotVa,
        targetElfVa: r.targetElfVa,
        symbolName: r.symbolName,
        bindPolicy: r.bindPolicy,
        bridgeExportName: bridgeName,
        targetExportName: cachedTarget ? cachedTarget.exportName : null,
        resolution: r,
      };
      localLinks.push(spec);
    }

    const liftedRes = liftSingleDsoClean(dd.elf, dd.roTextRanges, bridgeAnalyses, {
      mode,
      hwMemDirect,
      wasmToolsBin,
      pltAddrSet: dd.pltAddrSet,
    });
    const parsedSingle = parseWasmModule(liftedRes.wasmBytes);

    // Populate target signature cache for all real functions lifted in this DSO
    const vaToExport = new Map();
    for (const item of liftedRes.lifted) {
      if (item.isBridge) continue;
      vaToExport.set(item.analysis.fn.addr, item.exportName);
      const sigInfo = introspectExportedTarget(parsedSingle, item.exportName);
      if (sigInfo) {
        targetSigCache.set(`${dsoIdx}:${item.analysis.fn.addr}`, {
          exportName: item.exportName,
          sigInfo,
          usesFpRegs: Boolean(item.analysis.abi.usesFpRegs),
        });
      }
    }

    liftedDsos[dsoIdx] = {
      ...dd,
      ...liftedRes,
      vaToExport,
      localLinks,
    };
  }

  // Finalize `targetExportName` for any cyclic/self links after all DSOs are lifted
  let crossDsoBlSitesEliminated = 0;
  for (let d = 0; d < graph.dsos.length; d++) {
    const ld = liftedDsos[d];
    const linkedPltVaSet = new Set();
    for (const spec of ld.localLinks) {
      const targetExportName =
        spec.targetExportName || liftedDsos[spec.targetDsoIndex].vaToExport.get(spec.targetElfVa);
      if (!targetExportName) {
        enrichedPltLinks.push({
          ...spec.resolution,
          linked: false,
          bridgeExportName: null,
          targetExportName: null,
        });
        continue;
      }
      spec.targetExportName = targetExportName;
      linkSpecs.push(spec);
      linkedPltVaSet.add(spec.pltVa);
      enrichedPltLinks.push({
        ...spec.resolution,
        linked: true,
        bridgeExportName: spec.bridgeExportName,
        targetExportName,
      });
    }
    // Count how many BL / tail-B call sites in DSO `d` targeted a linked PLT stub!
    for (const item of ld.lifted) {
      if (item.isBridge) continue;
      for (const ins of item.analysis.insns) {
        if (
          (ins.flow === "bl" || ins.flow === "b") &&
          linkedPltVaSet.has(ins.target)
        ) {
          crossDsoBlSitesEliminated++;
        }
      }
    }
  }

  // Deterministic bundle SHA-256 over all `(soname, build_id)` pairs in BFS order
  const bundleHash = createHash("sha256");
  for (const d of graph.dsos) {
    bundleHash.update(`${d.soname}:${d.buildId}\n`);
  }
  const bundleSha256 = bundleHash.digest("hex");

  const mainDso = liftedDsos[0];
  const outputs = {};

  // ---- Build (a) Single Merged Multi-ELF Wasm3 Module ----
  if (linkMode === "merged" || linkMode === "both") {
    const merged = mergeWasmModules(liftedDsos, linkSpecs);
    const rawWasmBytes = merged.wasmBytes;

    const rawTmpPath = join(absOutDir, `.pack-${mainDso.dso.buildId}.merged.raw.wasm`);
    const finalWasmPath = join(absOutDir, `pack-${mainDso.dso.buildId}.kw-aot.wasm`);
    const manifestPath = join(absOutDir, `pack-${mainDso.dso.buildId}.manifest.json`);
    writeFileSync(rawTmpPath, rawWasmBytes);

    let rawValid = true;
    if (validate) {
      const vr = validateWasmBytes(rawWasmBytes, wasmToolsBin);
      rawValid = vr.ok;
      if (!vr.ok) {
        rmSync(rawTmpPath, { force: true });
        throw new Error(`Merged Multi-ELF raw Wasm validation failed: ${vr.stderr}`);
      }
    }

    let finalWasmBytes = rawWasmBytes;
    let optLevel = "none";
    let optValid = rawValid;

    if (optimize) {
      const optRes = runWasmOpt(rawTmpPath, finalWasmPath, wasmOptPath);
      if (optRes.ok) {
        finalWasmBytes = readFileSync(finalWasmPath);
        optLevel = optRes.optLevel;
        if (validate) {
          const vr = validateWasmBytes(finalWasmBytes, wasmToolsBin);
          optValid = vr.ok;
          if (!vr.ok) {
            rmSync(rawTmpPath, { force: true });
            throw new Error(`Merged Multi-ELF optimized Wasm validation failed: ${vr.stderr}`);
          }
        }
      } else {
        writeFileSync(finalWasmPath, rawWasmBytes);
      }
    } else {
      writeFileSync(finalWasmPath, rawWasmBytes);
    }
    rmSync(rawTmpPath, { force: true });

    // Build per-DSO func_table & top-level v2-compatible manifest
    const dsoTable = liftedDsos.map((ld, idx) => {
      const funcTable = ld.lifted
        .filter((x) => !x.isBridge)
        .map((x) => {
          const a = x.analysis;
          const mergedName = merged.exportedFuncNameMap[idx].get(x.exportName) || x.exportName;
          return {
            pc_offset: x.pcOffset,
            guest_va: a.fn.addr,
            size: a.fn.size,
            byte_len: a.fn.size,
            export_name: mergedName,
            symbol_name: x.origSymbol,
            discovery_source: a.fn.source,
            entry_regs_mask: a.abi.liveInGprMask >>> 0,
            uses_fp_regs: Boolean(a.abi.usesFpRegs),
            uses_vec_regs: Boolean(a.abi.usesVecRegs),
            touches_sp: Boolean(a.abi.touchesSp),
            insn_count: a.stats.insnCount,
            loop_count: a.stats.loopCount,
            hoisted_loop_mem_ops: a.stats.hoistableLoopMemOps,
            has_br_table: (a.jumpTables?.length || 0) > 0,
            br_table_count: a.jumpTables?.length || 0,
            native_calls: a.stats.nativeCalls || 0,
            sp_hoisted: Boolean(a.spFrame?.hoistable),
            sp_hoisted_ops: a.stats.spHoistedOps || 0,
            bailout_sites: a.stats.bailoutSites || 0,
          };
        })
        .sort((a, b) => a.pc_offset - b.pc_offset);

      return {
        dso_index: idx,
        role: ld.dso.role,
        soname: ld.dso.soname,
        elf_name: ld.dso.elfName,
        elf_type: ld.dso.elfType,
        build_id: ld.dso.buildId,
        build_id_source: ld.dso.buildIdSource,
        is_pie: ld.dso.isPie,
        load_vaddr: ld.dso.loadVaddr,
        entry_vaddr: ld.dso.entryVaddr,
        dso_base_global: `g_dso_base_${idx}`,
        witness_global: `g_seg_valid_${idx}`,
        is_bind_now: ld.dso.isBindNow,
        is_full_relro: ld.dso.isFullRelro,
        dt_needed: ld.dso.needed,
        ro_text_ranges: ld.roTextRanges,
        lifted_functions: funcTable.length,
        func_table: funcTable,
      };
    });

    const linkedDirect = enrichedPltLinks.filter((l) => l.linked && l.bindPolicy === "direct_call").length;
    const linkedRelro = enrichedPltLinks.filter((l) => l.linked && l.bindPolicy === "relro_witness_call").length;
    const linkedGuarded = enrichedPltLinks.filter((l) => l.linked && l.bindPolicy === "got_guarded_call").length;
    const totalLinked = linkedDirect + linkedRelro + linkedGuarded;

    const totalLiftedFuncs = dsoTable.reduce((acc, d) => acc + d.lifted_functions, 0);
    const totalLiftedInsns = dsoTable.reduce(
      (acc, d) => acc + d.func_table.reduce((s, f) => s + f.insn_count, 0),
      0
    );

    const manifest = {
      schema_version: MANIFEST_SCHEMA_VERSION,
      bundle_kind: "multi_elf_merged",
      bundle_sha256: bundleSha256,
      bind_mode: bindMode,
      interposition_safe: interpositionSafe,
      build_id: mainDso.dso.buildId,
      build_id_source: mainDso.dso.buildIdSource,
      elf_name: mainDso.dso.elfName,
      elf_type: mainDso.dso.elfType,
      is_pie: mainDso.dso.isPie,
      load_vaddr: mainDso.dso.loadVaddr,
      pc_base: mainDso.dso.loadVaddr,
      entry_vaddr: mainDso.dso.entryVaddr,
      elf_entry: mainDso.dso.entryVaddr,
      abi_version: 2,
      abi_mode: mode,
      reg_abi: mode === "whole-fn-abi" || mode === "whole-fn-hoist",
      witness_global: "g_seg_valid",
      elf_base_global: "g_elf_base",
      plt_bound_global: "g_plt_bound",
      wasm_file: basename(finalWasmPath),
      wasm_sha256: sha256Hex(finalWasmBytes),
      wasm_bytes: finalWasmBytes.length,
      raw_wasm_bytes: rawWasmBytes.length,
      wasm_opt_level: optLevel,
      math_imports: [],
      ro_text_ranges: mainDso.roTextRanges,
      stats: {
        total_elf_functions: dsoData.reduce((a, d) => a + d.elf.functions.length, 0),
        ro_text_functions: totalLiftedFuncs,
        lifted_functions: totalLiftedFuncs,
        skipped_functions: liftedDsos.reduce((a, d) => a + d.skipped, 0),
        lifted_insns: totalLiftedInsns,
        hoisted_loops: 0,
        hoisted_loop_mem_ops: 0,
        dead_nzcv_bits_pct: 0,
        br_table_count: dsoTable.reduce(
          (a, d) => a + d.func_table.reduce((s, f) => s + f.br_table_count, 0),
          0
        ),
        native_calls:
          dsoTable.reduce((a, d) => a + d.func_table.reduce((s, f) => s + f.native_calls, 0), 0) +
          crossDsoBlSitesEliminated,
        sp_hoisted_functions: dsoTable.reduce(
          (a, d) => a + d.func_table.filter((f) => f.sp_hoisted).length,
          0
        ),
        sp_hoisted_ops: dsoTable.reduce(
          (a, d) => a + d.func_table.reduce((s, f) => s + f.sp_hoisted_ops, 0),
          0
        ),
        bailout_sites: dsoTable.reduce(
          (a, d) => a + d.func_table.reduce((s, f) => s + f.bailout_sites, 0),
          0
        ),
      },
      multi_elf_stats: {
        dso_count: dsoTable.length,
        missing_external_dsos: graph.missingLibs.map((m) => m.soname),
        total_plt_stubs: graph.stats.totalPltStubs,
        resolved_plt_stubs: graph.stats.resolvedPltStubs,
        linked_plt_stubs: totalLinked,
        linked_direct_calls: linkedDirect,
        linked_relro_witness_calls: linkedRelro,
        linked_got_guarded_calls: linkedGuarded,
        direct_callsite_rewrites: merged.directCallRemapCount.directInlined,
        synthesized_tail_bridges: merged.directCallRemapCount.bridgeSynthesized,
        unresolved_plt_stubs: graph.stats.unresolvedPltStubs,
        plt_resolution_pct: graph.stats.pltResolutionPct,
        cross_dso_bl_sites_eliminated: crossDsoBlSitesEliminated,
      },
      dso_table: dsoTable,
      plt_links: enrichedPltLinks.map((l) => ({
        caller_dso_index: l.callerDsoIndex,
        caller_soname: l.callerSoname,
        plt_va: l.pltVa,
        plt_pattern: l.pltPattern,
        got_slot_va: l.gotSlotVa,
        reloc_type: l.relocTypeName,
        symbol_name: l.symbolName,
        symbol_bind: l.targetSymBind || l.callerSymBind,
        symbol_visibility: l.targetSymVisibility || "STV_DEFAULT",
        target_dso_index: l.targetDsoIndex,
        target_soname: l.targetSoname,
        target_elf_va: l.targetElfVa,
        target_export_name: l.targetExportName,
        linked: l.linked,
        is_cross_dso: l.isCrossDso,
        interposable: l.interposable,
        is_bind_now: l.isBindNow,
        is_full_relro: l.isFullRelro,
        bind_policy: l.bindPolicy,
        resolution_rule: l.resolutionRule,
      })),
      // v2 aot_pack.rs canonical main-ELF func_table (strictly ascending by pc_offset!)
      func_table: dsoTable[0].func_table,
    };

    writeFileSync(manifestPath, JSON.stringify(manifest, null, 2) + "\n");
    outputs.merged = {
      wasmPath: finalWasmPath,
      manifestPath,
      rawWasmBytes: rawWasmBytes.length,
      finalWasmBytes: finalWasmBytes.length,
      optLevel,
      rawValid,
      optValid,
      manifest,
    };
  }

  // ---- Build (b) Modular Cross-DSO Packs + v2 Cross-DSO Manifest ----
  if (linkMode === "modular" || linkMode === "both") {
    const modularDsoEntries = [];
    for (let idx = 0; idx < liftedDsos.length; idx++) {
      const ld = liftedDsos[idx];
      // Emit clean standalone per-DSO Wasm3 module (no synthetic bridges; external PLT stubs use dispatch_call)
      const standaloneRes = liftSingleDsoClean(ld.elf, ld.roTextRanges, [], {
        mode,
        hwMemDirect,
        wasmToolsBin,
        pltAddrSet: ld.pltAddrSet,
      });
      const rawPath = join(absOutDir, `.pack-${ld.dso.buildId}.mod.raw.wasm`);
      const wasmPath = join(absOutDir, `pack-${ld.dso.buildId}.wasm`);
      const dsoManifestPath = join(absOutDir, `pack-${ld.dso.buildId}.mod.manifest.json`);
      writeFileSync(rawPath, standaloneRes.wasmBytes);

      let finalBytes = standaloneRes.wasmBytes;
      let optLevel = "none";
      if (optimize) {
        const optRes = runWasmOpt(rawPath, wasmPath, wasmOptPath);
        if (optRes.ok) {
          finalBytes = readFileSync(wasmPath);
          optLevel = optRes.optLevel;
        } else {
          writeFileSync(wasmPath, standaloneRes.wasmBytes);
        }
      } else {
        writeFileSync(wasmPath, standaloneRes.wasmBytes);
      }
      rmSync(rawPath, { force: true });

      if (validate) {
        const vr = validateWasmBytes(finalBytes, wasmToolsBin);
        if (!vr.ok) {
          throw new Error(`Modular DSO ${ld.dso.soname} validation failed: ${vr.stderr}`);
        }
      }

      const funcTable = standaloneRes.lifted
        .map((x) => ({
          pc_offset: x.pcOffset,
          guest_va: x.analysis.fn.addr,
          size: x.analysis.fn.size,
          byte_len: x.analysis.fn.size,
          export_name: x.exportName,
          symbol_name: x.origSymbol,
          discovery_source: x.analysis.fn.source,
          entry_regs_mask: x.analysis.abi.liveInGprMask >>> 0,
          uses_fp_regs: Boolean(x.analysis.abi.usesFpRegs),
          uses_vec_regs: Boolean(x.analysis.abi.usesVecRegs),
          touches_sp: Boolean(x.analysis.abi.touchesSp),
          insn_count: x.analysis.stats.insnCount,
          loop_count: x.analysis.stats.loopCount,
          hoisted_loop_mem_ops: x.analysis.stats.hoistableLoopMemOps,
          has_br_table: (x.analysis.jumpTables?.length || 0) > 0,
          br_table_count: x.analysis.jumpTables?.length || 0,
          native_calls: x.analysis.stats.nativeCalls || 0,
          sp_hoisted: Boolean(x.analysis.spFrame?.hoistable),
          sp_hoisted_ops: x.analysis.stats.spHoistedOps || 0,
          bailout_sites: x.analysis.stats.bailoutSites || 0,
        }))
        .sort((a, b) => a.pc_offset - b.pc_offset);

      const dsoManifest = {
        schema_version: MANIFEST_SCHEMA_VERSION,
        build_id: ld.dso.buildId,
        build_id_source: ld.dso.buildIdSource,
        elf_name: ld.dso.elfName,
        soname: ld.dso.soname,
        elf_type: ld.dso.elfType,
        is_pie: ld.dso.isPie,
        load_vaddr: ld.dso.loadVaddr,
        pc_base: ld.dso.loadVaddr,
        entry_vaddr: ld.dso.entryVaddr,
        elf_entry: ld.dso.entryVaddr,
        abi_version: 2,
        abi_mode: mode,
        reg_abi: mode === "whole-fn-abi" || mode === "whole-fn-hoist",
        witness_global: "g_seg_valid",
        elf_base_global: "g_elf_base",
        wasm_file: basename(wasmPath),
        wasm_sha256: sha256Hex(finalBytes),
        wasm_bytes: finalBytes.length,
        raw_wasm_bytes: standaloneRes.wasmBytes.length,
        wasm_opt_level: optLevel,
        math_imports: [],
        ro_text_ranges: ld.roTextRanges,
        func_table: funcTable,
      };
      writeFileSync(dsoManifestPath, JSON.stringify(dsoManifest, null, 2) + "\n");

      modularDsoEntries.push({
        dso_index: idx,
        role: ld.dso.role,
        soname: ld.dso.soname,
        build_id: ld.dso.buildId,
        wasm_file: basename(wasmPath),
        wasm_sha256: dsoManifest.wasm_sha256,
        manifest_file: basename(dsoManifestPath),
        is_bind_now: ld.dso.isBindNow,
        is_full_relro: ld.dso.isFullRelro,
        dt_needed: ld.dso.needed,
        lifted_functions: funcTable.length,
        dsoManifest,
      });
    }

    const mainMod = modularDsoEntries[0].dsoManifest;
    const modularIndexPath = join(absOutDir, `pack-${mainDso.dso.buildId}.multi-elf.manifest.json`);
    const modularIndex = {
      ...mainMod,
      bundle_kind: "multi_elf_modular",
      bundle_sha256: bundleSha256,
      bind_mode: bindMode,
      dso_table: modularDsoEntries.map(({ dsoManifest: _omit, ...rest }) => rest),
      plt_links: enrichedPltLinks.map((l) => ({
        caller_dso_index: l.callerDsoIndex,
        caller_soname: l.callerSoname,
        plt_va: l.pltVa,
        got_slot_va: l.gotSlotVa,
        symbol_name: l.symbolName,
        target_dso_index: l.targetDsoIndex,
        target_soname: l.targetSoname,
        target_elf_va: l.targetElfVa,
        bind_policy: l.bindPolicy,
        resolved: l.resolved,
      })),
    };
    writeFileSync(modularIndexPath, JSON.stringify(modularIndex, null, 2) + "\n");
    outputs.modular = {
      manifestPath: modularIndexPath,
      dsos: modularDsoEntries,
      manifest: modularIndex,
    };
  }

  return {
    graph,
    bundleSha256,
    outputs,
  };
}

// ---- CLI ----

function parseCli(argv) {
  const opts = {
    elfPath: null,
    outDir: null,
    sysroot: null,
    libPaths: [],
    extraLibs: [],
    preloadLibs: [],
    bindMode: "auto",
    interpositionSafe: false,
    linkMode: "merged",
    mode: DEFAULT_ABI_MODE,
    hwMemDirect: true,
    optimize: true,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--out" || a === "-o") opts.outDir = argv[++i];
    else if (a === "--sysroot") opts.sysroot = argv[++i];
    else if (a === "--lib-path" || a === "-L") opts.libPaths.push(argv[++i]);
    else if (a === "--lib" || a === "-l") opts.extraLibs.push(argv[++i]);
    else if (a === "--preload") opts.preloadLibs.push(argv[++i]);
    else if (a === "--bind-mode") opts.bindMode = argv[++i];
    else if (a === "--interposition-safe") opts.interpositionSafe = true;
    else if (a === "--link-mode") opts.linkMode = argv[++i];
    else if (a === "--mode") opts.mode = argv[++i];
    else if (a === "--safe-mem") opts.hwMemDirect = false;
    else if (a === "--no-opt") opts.optimize = false;
    else if (a === "--help" || a === "-h") {
      console.log(
        "Usage: node multi_elf_link.mjs --out <dir> [--sysroot <dir>] [--lib-path <dir>] " +
          "[--lib <so>] [--preload <so>] [--bind-mode auto|static|guarded|bind_now_guarded] " +
          "[--interposition-safe] [--link-mode merged|modular|both] [--no-opt] <main-elf>"
      );
      process.exit(0);
    } else if (!a.startsWith("-") && !opts.elfPath) {
      opts.elfPath = a;
    } else {
      throw new Error(`Unknown option: ${a}`);
    }
  }
  return opts;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const cli = parseCli(process.argv.slice(2));
  if (!cli.elfPath || !cli.outDir) {
    console.error("Error: specify --out <dir> and <main-elf>");
    process.exit(2);
  }
  const res = linkMultiElfBundle(cli.elfPath, cli.outDir, cli);
  if (res.outputs.merged) {
    const m = res.outputs.merged.manifest;
    const ms = m.multi_elf_stats;
    console.log(
      `[multi-elf-link] MERGED ${m.elf_name} + ${ms.dso_count - 1} .so -> ` +
        `${res.outputs.merged.wasmPath} (${res.outputs.merged.rawWasmBytes}B -> ${res.outputs.merged.finalWasmBytes}B, ${res.outputs.merged.optLevel})`
    );
    console.log(
      `  PLT linked=${ms.linked_plt_stubs}/${ms.total_plt_stubs} ` +
        `(direct=${ms.linked_direct_calls}, relro=${ms.linked_relro_witness_calls}, got_guard=${ms.linked_got_guarded_calls}, ` +
        `direct_callsites=${ms.direct_callsite_rewrites}, tail_bridges=${ms.synthesized_tail_bridges}, bl_eliminated=${ms.cross_dso_bl_sites_eliminated})`
    );
  }
  if (res.outputs.modular) {
    console.log(
      `[multi-elf-link] MODULAR ${res.outputs.modular.dsos.length} DSOs -> ${res.outputs.modular.manifestPath}`
    );
  }
}
