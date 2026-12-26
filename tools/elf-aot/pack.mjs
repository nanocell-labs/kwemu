#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//
// Offline Build-ID Indexed Whole-ELF AOT Pack Builder (`pack.mjs`, Manifest Schema v2).
//
// Given one or more AArch64 ELF binaries (ET_EXEC static or ET_DYN PIE / shared lib):
//   1. Extracts `NT_GNU_BUILD_ID` from `PT_NOTE`/`.note.gnu.build-id` (falling back
//      to deterministic SHA-256 over executable `PT_LOAD` segments matching `aot_pack.rs`).
//   2. Discovers functions via `elf.mjs` (.symtab/.dynsym + .eh_frame + .plt + _start + BL/tail-B).
//   3. Lifts functions via `cfg_analyze.mjs` + `wasm_emit.mjs` (v2 multi-value bailout ABI,
//      `br_table` jump tables, native BL/RET + regABI, loop/SP `hw_perm[]` hoisting,
//      PIE `$g_elf_base` relocation, RO-`.text` SMC witness `$g_seg_valid`).
//   4. Optionally optimizes with `wasm-opt -O3`, validates with `wasm-tools validate`,
//      and emits:
//        - `pack-<build_id>.wasm`
//        - `pack-<build_id>.manifest.json` (schema_version = 2)
//
// Usage:
//   node pack.mjs --out <dir> [--no-opt] [--mode whole-fn-hoist] [--abi-version 2] <elf1> [elf2 ...]
//   node pack.mjs --self-test [--no-opt]

import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { ET_DYN, PF_W, PF_X, extractBuildId, parseElf } from "./elf.mjs";
import { analyzeFunction } from "./cfg_analyze.mjs";
import * as wasmEmitMod from "./wasm_emit.mjs";
import { linkMultiElfBundle } from "./multi_elf_link.mjs";
import { buildPgoTieredAotPack } from "./pgo_tier.mjs";

export { buildPgoTieredAotPack };

const { emitWasmModule } = wasmEmitMod;

const HERE = dirname(fileURLToPath(import.meta.url));
const KWEMU_ROOT = resolve(HERE, "../..");

const ELF_MAGIC = 0x464c457f;
const EM_AARCH64 = 183;
const PT_NOTE = 4;
const NT_GNU_BUILD_ID = 3;

export const MANIFEST_SCHEMA_VERSION = 2;
export const DEFAULT_WITNESS_GLOBAL = "g_seg_valid";
export const DEFAULT_ELF_BASE_GLOBAL = "g_elf_base";
export const DEFAULT_ABI_MODE = "whole-fn-hoist";

const SUPPORTED_MATH_IMPORTS = new Set(["cos", "sin"]);

function sha256Hex(buf) {
  return createHash("sha256").update(buf).digest("hex");
}

function alignUp(val, align) {
  return (val + (align - 1)) & ~(align - 1);
}

/**
 * Re-exported Build-ID extractor delegating to `elf.mjs::extractBuildId`
 * (byte-for-byte identical to `nanocell-os/src/wasm_os/aot_pack.rs`).
 */
export function extractElfBuildId(buf) {
  return extractBuildId(buf);
}

/**
 * Extract all read-only executable (`PF_X && !PF_W`) `PT_LOAD` segments sorted by `vaddr`.
 */
export function extractRoTextRanges(elf) {
  const ranges = [];
  for (const seg of elf.segments) {
    if ((seg.flags & PF_X) !== 0 && (seg.flags & PF_W) === 0 && seg.memsz > 0) {
      const end = Math.min(seg.offset + seg.filesz, elf.buf.length);
      const bytes = elf.buf.subarray(seg.offset, end);
      ranges.push({
        vaddr: seg.vaddr,
        offset: seg.offset,
        filesz: seg.filesz,
        memsz: seg.memsz,
        sha256: sha256Hex(bytes),
      });
    }
  }
  ranges.sort((a, b) => a.vaddr - b.vaddr);
  return ranges;
}

// ---- Zero-Dependency Wasm Binary Helpers for Witness / PIE Global Injection ----

function readUleb(bytes, pos) {
  let val = 0;
  let shift = 0;
  while (pos < bytes.length) {
    const b = bytes[pos++];
    val |= (b & 0x7f) << shift;
    if ((b & 0x80) === 0) break;
    shift += 7;
  }
  return { val: val >>> 0, pos };
}

function encodeUleb(val) {
  const out = [];
  let x = val >>> 0;
  do {
    let b = x & 0x7f;
    x >>>= 7;
    if (x !== 0) b |= 0x80;
    out.push(b);
  } while (x !== 0);
  return out;
}

function encodeStr(s) {
  const raw = Buffer.from(s, "utf8");
  return [...encodeUleb(raw.length), ...raw];
}

function parseWasmSections(bytes) {
  if (
    bytes.length < 8 ||
    bytes[0] !== 0x00 ||
    bytes[1] !== 0x61 ||
    bytes[2] !== 0x73 ||
    bytes[3] !== 0x6d
  ) {
    throw new Error("Invalid Wasm binary magic");
  }
  const sections = [];
  let pos = 8;
  while (pos < bytes.length) {
    const id = bytes[pos++];
    const lenR = readUleb(bytes, pos);
    pos = lenR.pos;
    const payload = bytes.subarray(pos, pos + lenR.val);
    pos += lenR.val;
    sections.push({ id, payload });
  }
  return sections;
}

function encodeSection(id, payload) {
  const lenBytes = encodeUleb(payload.length);
  const out = new Uint8Array(1 + lenBytes.length + payload.length);
  out[0] = id;
  out.set(lenBytes, 1);
  out.set(payload, 1 + lenBytes.length);
  return out;
}

function countImportedGlobals(importPayload) {
  if (!importPayload) return 0;
  let pos = 0;
  const cntR = readUleb(importPayload, pos);
  pos = cntR.pos;
  let globals = 0;
  for (let i = 0; i < cntR.val; i++) {
    const modLen = readUleb(importPayload, pos);
    pos = modLen.pos + modLen.val;
    const nameLen = readUleb(importPayload, pos);
    pos = nameLen.pos + nameLen.val;
    const kind = importPayload[pos++];
    if (kind === 0x00) {
      pos = readUleb(importPayload, pos).pos; // typeidx
    } else if (kind === 0x01) {
      pos++; // elemtype
      const flags = importPayload[pos++];
      pos = readUleb(importPayload, pos).pos;
      if (flags & 1) pos = readUleb(importPayload, pos).pos;
    } else if (kind === 0x02) {
      const flags = importPayload[pos++];
      pos = readUleb(importPayload, pos).pos;
      if (flags & 1) pos = readUleb(importPayload, pos).pos;
    } else if (kind === 0x03) {
      pos += 2; // valtype + mut
      globals++;
    } else {
      throw new Error(`Unsupported import kind 0x${kind.toString(16)}`);
    }
  }
  return globals;
}

/**
 * Verify that an emitted (or wasm-opt optimized) Wasm binary exports the named global.
 */
export function hasExportedGlobal(wasmBytes, exportName) {
  const bytes = wasmBytes instanceof Uint8Array ? wasmBytes : Uint8Array.from(wasmBytes);
  const sections = parseWasmSections(bytes);
  const exportSec = sections.find((s) => s.id === 7);
  if (!exportSec) return false;
  let pos = 0;
  const cntR = readUleb(exportSec.payload, pos);
  pos = cntR.pos;
  for (let i = 0; i < cntR.val; i++) {
    const nameLenR = readUleb(exportSec.payload, pos);
    pos = nameLenR.pos;
    const name = Buffer.from(
      exportSec.payload.subarray(pos, pos + nameLenR.val)
    ).toString("utf8");
    pos += nameLenR.val;
    const kind = exportSec.payload[pos++];
    pos = readUleb(exportSec.payload, pos).pos;
    if (kind === 0x03 && name === exportName) return true;
  }
  return false;
}

/**
 * Inject a mutable exported i32 RO-`.text` SMC witness global (default `g_seg_valid`,
 * initialized to `1`) and prepend a zero-overhead entry check:
 *   `global.get $g_seg_valid; i32.eqz; if; unreachable; end`
 * into every lifted function body. Idempotent: if the module already exports
 * `witnessExportName` (e.g. emitted directly by v2 `wasm_emit.mjs`), returns bytes unchanged.
 */
export function injectSegValidWitness(wasmBytes, witnessExportName = DEFAULT_WITNESS_GLOBAL) {
  const bytes = wasmBytes instanceof Uint8Array ? wasmBytes : Uint8Array.from(wasmBytes);
  if (hasExportedGlobal(bytes, witnessExportName)) {
    return bytes;
  }
  const sections = parseWasmSections(bytes);
  const importSec = sections.find((s) => s.id === 2);
  const importedGlobals = countImportedGlobals(importSec?.payload);

  // 1. Build or extend Section 6 (Global)
  const existingGlobalSec = sections.find((s) => s.id === 6);
  let witnessGlobalIdx = importedGlobals;
  let newGlobalPayload;
  if (existingGlobalSec) {
    const cntR = readUleb(existingGlobalSec.payload, 0);
    witnessGlobalIdx = importedGlobals + cntR.val;
    const rest = existingGlobalSec.payload.subarray(cntR.pos);
    const entry = [0x7f, 0x01, 0x41, 0x01, 0x0b]; // (mut i32) (i32.const 1) end
    const countEnc = encodeUleb(cntR.val + 1);
    newGlobalPayload = new Uint8Array(countEnc.length + rest.length + entry.length);
    newGlobalPayload.set(countEnc, 0);
    newGlobalPayload.set(rest, countEnc.length);
    newGlobalPayload.set(entry, countEnc.length + rest.length);
  } else {
    newGlobalPayload = Uint8Array.from([0x01, 0x7f, 0x01, 0x41, 0x01, 0x0b]);
  }

  // 2. Extend Section 7 (Export) with `(export "<witnessExportName>" (global $witnessGlobalIdx))`
  const exportSec = sections.find((s) => s.id === 7);
  let newExportPayload;
  const globalExportBytes = [...encodeStr(witnessExportName), 0x03, ...encodeUleb(witnessGlobalIdx)];
  if (exportSec) {
    const cntR = readUleb(exportSec.payload, 0);
    const rest = exportSec.payload.subarray(cntR.pos);
    const countEnc = encodeUleb(cntR.val + 1);
    newExportPayload = new Uint8Array(countEnc.length + rest.length + globalExportBytes.length);
    newExportPayload.set(countEnc, 0);
    newExportPayload.set(rest, countEnc.length);
    newExportPayload.set(globalExportBytes, countEnc.length + rest.length);
  } else {
    newExportPayload = Uint8Array.from([0x01, ...globalExportBytes]);
  }

  // 3. Rewrite Section 10 (Code): prepend SMC witness entry check in every function body
  const guardPrefix = Uint8Array.from([
    0x23, // global.get
    ...encodeUleb(witnessGlobalIdx),
    0x45, // i32.eqz
    0x04, // if
    0x40, // void
    0x00, // unreachable
    0x0b, // end
  ]);

  const codeSec = sections.find((s) => s.id === 10);
  if (!codeSec) throw new Error("Wasm module missing Code section");

  const codeChunks = [];
  let pos = 0;
  const fnCountR = readUleb(codeSec.payload, pos);
  pos = fnCountR.pos;
  codeChunks.push(Uint8Array.from(encodeUleb(fnCountR.val)));

  for (let i = 0; i < fnCountR.val; i++) {
    const bodyLenR = readUleb(codeSec.payload, pos);
    pos = bodyLenR.pos;
    const bodyStart = pos;
    const bodyEnd = bodyStart + bodyLenR.val;
    pos = bodyEnd;

    let bpos = bodyStart;
    const localDeclCntR = readUleb(codeSec.payload, bpos);
    bpos = localDeclCntR.pos;
    for (let g = 0; g < localDeclCntR.val; g++) {
      bpos = readUleb(codeSec.payload, bpos).pos; // count
      bpos += 1; // valtype
    }
    const localsHeader = codeSec.payload.subarray(bodyStart, bpos);
    const bodyExpr = codeSec.payload.subarray(bpos, bodyEnd);
    const newBodyLen = localsHeader.length + guardPrefix.length + bodyExpr.length;

    codeChunks.push(Uint8Array.from(encodeUleb(newBodyLen)));
    codeChunks.push(localsHeader);
    codeChunks.push(guardPrefix);
    codeChunks.push(bodyExpr);
  }

  let totalCodeBytes = 0;
  for (const c of codeChunks) totalCodeBytes += c.length;
  const newCodePayload = new Uint8Array(totalCodeBytes);
  let writeOff = 0;
  for (const c of codeChunks) {
    newCodePayload.set(c, writeOff);
    writeOff += c.length;
  }

  return reassembleSections(sections, newGlobalPayload, newExportPayload, newCodePayload);
}

/**
 * Ensure an exported mutable `i64` `$g_elf_base` global (init `0`) exists in the Wasm module.
 * Idempotent: returns `wasmBytes` unchanged if already exported.
 */
export function ensureElfBaseGlobal(wasmBytes, exportName = DEFAULT_ELF_BASE_GLOBAL) {
  const bytes = wasmBytes instanceof Uint8Array ? wasmBytes : Uint8Array.from(wasmBytes);
  if (hasExportedGlobal(bytes, exportName)) {
    return bytes;
  }
  const sections = parseWasmSections(bytes);
  const importSec = sections.find((s) => s.id === 2);
  const importedGlobals = countImportedGlobals(importSec?.payload);

  const existingGlobalSec = sections.find((s) => s.id === 6);
  let globalIdx = importedGlobals;
  let newGlobalPayload;
  const entry = [0x7e, 0x01, 0x42, 0x00, 0x0b]; // (mut i64) (i64.const 0) end
  if (existingGlobalSec) {
    const cntR = readUleb(existingGlobalSec.payload, 0);
    globalIdx = importedGlobals + cntR.val;
    const rest = existingGlobalSec.payload.subarray(cntR.pos);
    const countEnc = encodeUleb(cntR.val + 1);
    newGlobalPayload = new Uint8Array(countEnc.length + rest.length + entry.length);
    newGlobalPayload.set(countEnc, 0);
    newGlobalPayload.set(rest, countEnc.length);
    newGlobalPayload.set(entry, countEnc.length + rest.length);
  } else {
    newGlobalPayload = Uint8Array.from([0x01, ...entry]);
  }

  const exportSec = sections.find((s) => s.id === 7);
  const globalExportBytes = [...encodeStr(exportName), 0x03, ...encodeUleb(globalIdx)];
  let newExportPayload;
  if (exportSec) {
    const cntR = readUleb(exportSec.payload, 0);
    const rest = exportSec.payload.subarray(cntR.pos);
    const countEnc = encodeUleb(cntR.val + 1);
    newExportPayload = new Uint8Array(countEnc.length + rest.length + globalExportBytes.length);
    newExportPayload.set(countEnc, 0);
    newExportPayload.set(rest, countEnc.length);
    newExportPayload.set(globalExportBytes, countEnc.length + rest.length);
  } else {
    newExportPayload = Uint8Array.from([0x01, ...globalExportBytes]);
  }

  return reassembleSections(sections, newGlobalPayload, newExportPayload, null);
}

function reassembleSections(sections, newGlobalPayload, newExportPayload, newCodePayload) {
  const outParts = [Uint8Array.from([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00])];
  let emittedGlobal = false;
  let emittedExport = false;

  for (const sec of sections) {
    if (sec.id > 6 && !emittedGlobal && newGlobalPayload) {
      outParts.push(encodeSection(6, newGlobalPayload));
      emittedGlobal = true;
    }
    if (sec.id > 7 && !emittedExport && newExportPayload) {
      outParts.push(encodeSection(7, newExportPayload));
      emittedExport = true;
    }
    if (sec.id === 6 && newGlobalPayload) {
      outParts.push(encodeSection(6, newGlobalPayload));
      emittedGlobal = true;
    } else if (sec.id === 7 && newExportPayload) {
      outParts.push(encodeSection(7, newExportPayload));
      emittedExport = true;
    } else if (sec.id === 10 && newCodePayload) {
      outParts.push(encodeSection(10, newCodePayload));
    } else {
      outParts.push(encodeSection(sec.id, sec.payload));
    }
  }
  if (!emittedGlobal && newGlobalPayload) outParts.push(encodeSection(6, newGlobalPayload));
  if (!emittedExport && newExportPayload) outParts.push(encodeSection(7, newExportPayload));

  let totalLen = 0;
  for (const p of outParts) totalLen += p.length;
  const result = new Uint8Array(totalLen);
  let off = 0;
  for (const p of outParts) {
    result.set(p, off);
    off += p.length;
  }
  return result;
}

// ---- Tool Discovery & Validation ----

function resolveWasmOpt(explicitPath) {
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

function validateWasmFile(wasmPath, wasmToolsBin) {
  const r = spawnSync(wasmToolsBin, ["validate", "--features", "all", wasmPath], {
    encoding: "utf8",
    maxBuffer: 16 * 1024 * 1024,
  });
  return {
    ok: r.status === 0,
    stderr: (r.stderr || "").trim(),
  };
}

function lifterSupportsV2() {
  return typeof wasmEmitMod.BAILOUT_OK === "number";
}

// ---- Function Selection & Whole-Program Lifting ----

function validateWasmBytes(bytes, wasmToolsBin) {
  const r = spawnSync(wasmToolsBin, ["validate", "--features", "all", "-"], {
    input: bytes,
    maxBuffer: 16 * 1024 * 1024,
  });
  return {
    ok: r.status === 0,
    stderr: (r.stderr ? r.stderr.toString("utf8") : "").trim(),
  };
}

function selectLiftableFunctions(elf, roTextRanges, mode, abiVersion, hwMemDirect) {
  const inRoRange = (va, size) =>
    roTextRanges.some((r) => va >= r.vaddr && va + size <= r.vaddr + r.filesz);

  const candidates = [];
  for (const fn of elf.functions) {
    if (!elf.isReadOnlyText(fn.addr) || !inRoRange(fn.addr, fn.size)) continue;
    const a = analyzeFunction(elf, fn);
    if (a) candidates.push(a);
  }

  const byAddr = new Map(candidates.map((a) => [a.fn.addr, a]));
  const mathByAddr = new Map();
  for (const fn of elf.functions) {
    if (SUPPORTED_MATH_IMPORTS.has(fn.name) && !mathByAddr.has(fn.addr)) {
      mathByAddr.set(fn.addr, { name: fn.name, addr: fn.addr });
    }
  }

  const useV2 = abiVersion >= 2 && lifterSupportsV2();
  const skipReasons = new Map();
  const wasmToolsBin = resolveWasmTools();

  // Fast path for v2 whole-program mode: emit all candidates in one batch first.
  // Use `wasm-tools validate --features all` so Wasm3 features (wide-arithmetic, etc.) validate!
  if (useV2 && candidates.length > 0) {
    try {
      const sorted = [...candidates].sort((a, b) => a.fn.addr - b.fn.addr);
      const batch = emitWasmModule({
        analyses: sorted,
        mode,
        abiVersion: 2,
        hostHelpers: true,
        isPie: elf.isPie,
        hwMemDirect,
        addressTakenAddrs: elf.addressTakenAddrs,
        mathImports: [],
      });
      if (validateWasmBytes(batch, wasmToolsBin).ok) {
        return {
          candidates,
          lifted: sorted,
          usedMathImports: [],
          skipReasons,
          effectiveAbiVersion: 2,
        };
      }
    } catch {
      // Fall through to per-function filtering below
    }
  }

  const opClean = new Set();
  for (const a of candidates) {
    const blMath = [];
    const blStubs = [];
    const seenTargets = new Set();
    if (!useV2) {
      for (const insn of a.insns) {
        if (insn.op !== "bl" || seenTargets.has(insn.target)) continue;
        seenTargets.add(insn.target);
        if (mathByAddr.has(insn.target)) {
          blMath.push(mathByAddr.get(insn.target));
        } else {
          blStubs.push({ name: `__stub_${blStubs.length}`, addr: insn.target });
        }
      }
    }
    try {
      const single = emitWasmModule({
        analyses: [a],
        mode,
        abiVersion: useV2 ? 2 : 1,
        hostHelpers: useV2,
        isPie: elf.isPie,
        hwMemDirect,
        addressTakenAddrs: elf.addressTakenAddrs,
        mathImports: useV2 ? [] : blMath,
        stubImports: useV2 ? [] : blStubs,
      });
      const valid = useV2 ? validateWasmBytes(single, wasmToolsBin).ok : WebAssembly.validate(single);
      if (!valid) {
        skipReasons.set(
          "wasm validation failed",
          (skipReasons.get("wasm validation failed") || 0) + 1
        );
        continue;
      }
      opClean.add(a.fn.addr);
    } catch (err) {
      const reason = String(err.message || err).replace(/0x[0-9a-f]+/g, "0x...");
      skipReasons.set(reason, (skipReasons.get(reason) || 0) + 1);
    }
  }

  // In v2 whole-program mode, unlifted BL targets emit clean bailout (status = 3),
  // so we keep ALL cleanly-emitted functions (no call-graph pruning!).
  // In v1 legacy mode, prune to closed direct-BL set.
  const selected = new Set(opClean);
  if (!useV2) {
    let changed = true;
    while (changed) {
      changed = false;
      for (const addr of [...selected]) {
        const a = byAddr.get(addr);
        let resolved = true;
        for (const insn of a.insns) {
          if (insn.op === "bl" && !selected.has(insn.target) && !mathByAddr.has(insn.target)) {
            resolved = false;
            break;
          }
        }
        if (!resolved) {
          selected.delete(addr);
          changed = true;
        }
      }
    }
  }

  const lifted = [...selected]
    .sort((a, b) => a - b)
    .map((addr) => byAddr.get(addr));

  const usedMathAddrs = new Set();
  if (!useV2) {
    for (const a of lifted) {
      for (const insn of a.insns) {
        if (insn.op === "bl" && mathByAddr.has(insn.target)) {
          usedMathAddrs.add(insn.target);
        }
      }
    }
  }
  const usedMathImports = [...usedMathAddrs]
    .sort((a, b) => a - b)
    .map((addr) => mathByAddr.get(addr));

  return { candidates, lifted, usedMathImports, skipReasons, effectiveAbiVersion: useV2 ? 2 : 1 };
}

/**
 * Build a Build-ID indexed Whole-ELF AOT pack (`pack-<build_id>.wasm` +
 * `pack-<build_id>.manifest.json` with `schema_version = 2`) for one AArch64 ELF binary.
 */
export function buildElfAotPack(elfPath, outDir, options = {}) {
  const {
    mode = DEFAULT_ABI_MODE,
    abiVersion = 2,
    optimize = true,
    hwMemDirect = true,
    enableLibcSimd = undefined,
    wasmOptPath = null,
    witnessGlobal = DEFAULT_WITNESS_GLOBAL,
    elfBaseGlobal = DEFAULT_ELF_BASE_GLOBAL,
    validate = true,
  } = options;

  const absElfPath = resolve(elfPath);
  const elf = parseElf(absElfPath);
  const buildIdInfo = {
    buildId: elf.buildId,
    source: elf.buildIdSource,
    noteBytes: elf.buildIdBytes,
  };
  const roTextRanges = extractRoTextRanges(elf);
  if (roTextRanges.length === 0) {
    throw new Error(`No RO executable PT_LOAD segment found in ${absElfPath}`);
  }
  const loadVaddr = elf.loadVaddr;
  const pcBase = loadVaddr;

  const { candidates, lifted, usedMathImports, skipReasons, effectiveAbiVersion } =
    selectLiftableFunctions(elf, roTextRanges, mode, abiVersion, hwMemDirect);
  if (lifted.length === 0) {
    throw new Error(`No cleanly-liftable functions found in ${absElfPath}`);
  }

  // Deterministic unique export names
  const usedExportNames = new Set([witnessGlobal, elfBaseGlobal]);
  const liftedForEmit = lifted.map((a) => {
    const pcOffset = a.fn.addr - loadVaddr;
    let exportName = a.fn.name;
    if (!exportName || usedExportNames.has(exportName)) {
      exportName = `${exportName || "fn"}_${pcOffset.toString(16)}`;
    }
    while (usedExportNames.has(exportName)) {
      exportName = `${exportName}_x`;
    }
    usedExportNames.add(exportName);
    return {
      analysis: exportName === a.fn.name ? a : { ...a, fn: { ...a.fn, name: exportName } },
      origSymbol: a.fn.name,
      exportName,
      pcOffset,
    };
  });

  const rawModule = emitWasmModule({
    analyses: liftedForEmit.map((x) => x.analysis),
    mode,
    abiVersion: effectiveAbiVersion,
    hostHelpers: effectiveAbiVersion >= 2,
    isPie: elf.isPie,
    hwMemDirect,
    enableLibcSimd,
    addressTakenAddrs: elf.addressTakenAddrs,
    mathImports: usedMathImports,
  });

  let instrumentedRaw = injectSegValidWitness(rawModule, witnessGlobal);
  instrumentedRaw = ensureElfBaseGlobal(instrumentedRaw, elfBaseGlobal);

  mkdirSync(outDir, { recursive: true });
  const packWasmPath = join(outDir, `pack-${buildIdInfo.buildId}.wasm`);
  const packManifestPath = join(outDir, `pack-${buildIdInfo.buildId}.manifest.json`);

  const wasmToolsBin = resolveWasmTools();
  const rawTmpPath = join(outDir, `.pack-${buildIdInfo.buildId}.raw.wasm`);
  writeFileSync(rawTmpPath, instrumentedRaw);

  let rawValid = true;
  if (validate) {
    const vr = validateWasmFile(rawTmpPath, wasmToolsBin);
    rawValid = vr.ok;
    if (!vr.ok) {
      rmSync(rawTmpPath, { force: true });
      throw new Error(`Raw pack validation failed for ${basename(absElfPath)}: ${vr.stderr}`);
    }
  }

  let finalWasm = instrumentedRaw;
  let optLevel = "none";
  let optValid = rawValid;
  const optBin = optimize ? resolveWasmOpt(wasmOptPath) : null;

  if (optBin) {
    // Explicit stock Wasmtime 52.0.1 + Node 24 feature set (avoid `--all-features` which
    // enables Binaryen 134 compact-import `0x7f` encoding rejected by Wasmtime 52 / V8!).
    const optRes = spawnSync(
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
        rawTmpPath,
        "-o",
        packWasmPath,
      ],
      { encoding: "utf8", maxBuffer: 64 * 1024 * 1024 }
    );
    if (optRes.status !== 0) {
      console.error(`[pack.mjs] wasm-opt -O3 failed on ${basename(absElfPath)} (rc=${optRes.status}): ${optRes.stderr}`);
      writeFileSync(packWasmPath, instrumentedRaw);
      finalWasm = instrumentedRaw;
      optLevel = "none";
    } else {
      finalWasm = readFileSync(packWasmPath);
      optLevel = "O3";
      if (validate) {
        const vr = validateWasmFile(packWasmPath, wasmToolsBin);
        optValid = vr.ok;
        if (!vr.ok) {
          rmSync(rawTmpPath, { force: true });
          throw new Error(
            `Optimized pack validation failed for ${basename(absElfPath)}: ${vr.stderr}`
          );
        }
      }
    }
  } else {
    writeFileSync(packWasmPath, instrumentedRaw);
  }
  rmSync(rawTmpPath, { force: true });

  if (!hasExportedGlobal(finalWasm, witnessGlobal)) {
    throw new Error(
      `Witness global '${witnessGlobal}' missing from final Wasm pack for ${basename(absElfPath)}`
    );
  }

  // Aggregate lifting statistics (including Wave 16 Wasm3-Native metrics!)
  let liftedInsns = 0;
  let hoistedLoops = 0;
  let hoistedLoopMemOps = 0;
  let flagBitsWritten = 0;
  let deadFlagBits = 0;
  let totalBrTables = 0;
  let totalNativeCalls = 0;
  let spHoistedFunctions = 0;
  let totalSpHoistedOps = 0;
  let totalBailoutSites = 0;
  let pureNativeFunctions = 0;
  let sroaFunctions = 0;
  let totalSroaSlots = 0;
  let totalElidedCalleeSaves = 0;
  let deadSpFunctions = 0;
  let libcSimdIntrinsics = 0;
  let addrTakenFunctions = 0;

  const liftedAddrSet = new Set(liftedForEmit.map((x) => x.analysis.fn.addr));

  const funcTable = liftedForEmit
    .map(({ analysis: a, origSymbol, exportName, pcOffset }) => {
      const fnHoistedLoops = a.loops.filter((l) => l.hoistedRanges.length > 0 && l.tripCount).length;
      const brTableCount =
        a.stats?.brTableCount ?? (Array.isArray(a.jumpTables) ? a.jumpTables.length : 0);
      const nativeCalls =
        a.stats?.nativeCalls ??
        a.insns.filter((ins) => ins.op === "bl" && liftedAddrSet.has(ins.target)).length;
      const spHoisted = Boolean(a.stats?.spHoisted ?? a.spFrame?.hoistable ?? false);
      const spHoistedOps = a.stats?.spHoistedOps ?? 0;
      const bailoutSites = a.stats?.bailoutSites ?? 0;

      liftedInsns += a.stats.insnCount;
      hoistedLoops += fnHoistedLoops;
      hoistedLoopMemOps += a.stats.hoistableLoopMemOps;
      flagBitsWritten += a.stats.totalFlagBitsWritten;
      deadFlagBits += a.stats.deadFlagBits;
      totalBrTables += brTableCount;
      totalNativeCalls += nativeCalls;
      if (spHoisted) spHoistedFunctions++;
      totalSpHoistedOps += spHoistedOps;
      totalBailoutSites += bailoutSites;
      if (a.stats.pureNative) pureNativeFunctions++;
      if (a.stats.sroaApplied) {
        sroaFunctions++;
        totalSroaSlots += a.stats.sroaSlots || 0;
        totalElidedCalleeSaves += a.stats.elidedCalleeSaves || 0;
      }
      if (a.stats.deadSpApplied) deadSpFunctions++;
      if (a.stats.libcSimdApplied) libcSimdIntrinsics++;
      if (a.stats.addrTaken) addrTakenFunctions++;

      return {
        pc_offset: pcOffset,
        guest_va: a.fn.addr,
        size: a.fn.size,
        byte_len: a.fn.size,
        export_name: exportName,
        symbol_name: origSymbol,
        discovery_source: a.fn.source,
        entry_regs_mask: a.abi.liveInGprMask >>> 0,
        uses_fp_regs: Boolean(a.abi.usesFpRegs),
        uses_vec_regs: Boolean(a.abi.usesVecRegs),
        touches_sp: Boolean(a.abi.touchesSp),
        insn_count: a.stats.insnCount,
        loop_count: a.stats.loopCount,
        hoisted_loop_mem_ops: a.stats.hoistableLoopMemOps,
        has_br_table: brTableCount > 0,
        br_table_count: brTableCount,
        native_calls: nativeCalls,
        sp_hoisted: spHoisted,
        sp_hoisted_ops: spHoistedOps,
        bailout_sites: bailoutSites,
      };
    })
    .sort((a, b) => a.pc_offset - b.pc_offset);

  const regAbi = mode === "whole-fn-abi" || mode === "whole-fn-hoist";
  const manifest = {
    schema_version: MANIFEST_SCHEMA_VERSION,
    build_id: buildIdInfo.buildId,
    build_id_source: buildIdInfo.source,
    elf_name: basename(absElfPath),
    elf_type: elf.elfType,
    is_pie: elf.isPie,
    load_vaddr: loadVaddr,
    pc_base: pcBase,
    entry_vaddr: elf.entryVaddr,
    elf_entry: elf.entryVaddr,
    abi_version: effectiveAbiVersion,
    abi_mode: mode,
    reg_abi: regAbi,
    witness_global: witnessGlobal,
    elf_base_global: elfBaseGlobal,
    wasm_file: basename(packWasmPath),
    wasm_sha256: sha256Hex(finalWasm),
    wasm_bytes: finalWasm.length,
    raw_wasm_bytes: instrumentedRaw.length,
    wasm_opt_level: optLevel,
    math_imports: usedMathImports.map((m) => m.name),
    ro_text_ranges: roTextRanges,
    stats: {
      total_elf_functions: elf.functions.length,
      ro_text_functions: candidates.length,
      lifted_functions: funcTable.length,
      skipped_functions: candidates.length - funcTable.length,
      lifted_insns: liftedInsns,
      hoisted_loops: hoistedLoops,
      hoisted_loop_mem_ops: hoistedLoopMemOps,
      dead_nzcv_bits_pct:
        flagBitsWritten > 0 ? Number(((100 * deadFlagBits) / flagBitsWritten).toFixed(2)) : 0,
      br_table_count: totalBrTables,
      native_calls: totalNativeCalls,
      sp_hoisted_functions: spHoistedFunctions,
      sp_hoisted_ops: totalSpHoistedOps,
      bailout_sites: totalBailoutSites,
      pure_native_functions: pureNativeFunctions,
      sroa_functions: sroaFunctions,
      sroa_slots: totalSroaSlots,
      elided_callee_saves: totalElidedCalleeSaves,
      dead_sp_functions: deadSpFunctions,
      libc_simd_intrinsics: libcSimdIntrinsics,
      addr_taken_functions: addrTakenFunctions,
      hw_mem_direct: hwMemDirect,
    },
    func_table: funcTable,
  };

  writeFileSync(packManifestPath, JSON.stringify(manifest, null, 2) + "\n");

  return {
    elfPath: absElfPath,
    elfName: basename(absElfPath),
    buildId: buildIdInfo.buildId,
    buildIdSource: buildIdInfo.source,
    isPie: elf.isPie,
    packWasmPath,
    packManifestPath,
    rawWasmBytes: instrumentedRaw.length,
    finalWasmBytes: finalWasm.length,
    optLevel,
    rawValid,
    optValid,
    witnessExported: true,
    elfBaseExported: hasExportedGlobal(finalWasm, elfBaseGlobal),
    skipReasons: Object.fromEntries(skipReasons),
    manifest,
  };
}

/**
 * Build Build-ID AOT packs for an array of ELF paths.
 */
export function buildDistroAotPacks(elfPaths, outDir, options = {}) {
  const results = [];
  for (const p of elfPaths) {
    results.push(buildElfAotPack(p, outDir, options));
  }
  return results;
}

/**
 * Build a Multi-ELF `.so` PLT/GOT linked AOT pack (merged `.kw-aot.wasm` and/or
 * modular cross-DSO v2 manifests compatible with `nanocell-os/src/wasm_os/aot_pack.rs`).
 */
export function buildMultiElfAotPack(mainElfPath, outDir, options = {}) {
  return linkMultiElfBundle(mainElfPath, outDir, options);
}

/**
 * Build a minimal synthetic ELF64 AArch64 buffer carrying an `NT_GNU_BUILD_ID`
 * note in `PT_NOTE` (supporting both ET_EXEC and ET_DYN PIE).
 */
function synthesizeGnuBuildIdElf(buildIdBytes, eType = 2) {
  const buf = Buffer.alloc(256, 0);
  buf.writeUInt32LE(ELF_MAGIC, 0);
  buf[4] = 2; // ELFCLASS64
  buf[5] = 1; // ELFDATA2LSB
  buf[6] = 1; // EV_CURRENT
  buf.writeUInt16LE(eType, 16);
  buf.writeUInt16LE(EM_AARCH64, 18);
  buf.writeUInt32LE(1, 20);
  buf.writeBigUInt64LE(64n, 32); // e_phoff
  buf.writeUInt16LE(64, 52); // e_ehsize
  buf.writeUInt16LE(56, 54); // e_phentsize
  buf.writeUInt16LE(1, 56); // e_phnum

  const noteOff = 128;
  const name = Buffer.from("GNU\0", "ascii");
  const desc = Buffer.from(buildIdBytes);
  const noteSize = 12 + alignUp(name.length, 4) + alignUp(desc.length, 4);

  buf.writeUInt32LE(PT_NOTE, 64);
  buf.writeUInt32LE(4, 68); // PF_R
  buf.writeBigUInt64LE(BigInt(noteOff), 72);
  buf.writeBigUInt64LE(0x1000n, 80);
  buf.writeBigUInt64LE(0x1000n, 88);
  buf.writeBigUInt64LE(BigInt(noteSize), 96);
  buf.writeBigUInt64LE(BigInt(noteSize), 104);
  buf.writeBigUInt64LE(4n, 112);

  buf.writeUInt32LE(name.length, noteOff);
  buf.writeUInt32LE(desc.length, noteOff + 4);
  buf.writeUInt32LE(NT_GNU_BUILD_ID, noteOff + 8);
  name.copy(buf, noteOff + 12);
  desc.copy(buf, noteOff + 12 + alignUp(name.length, 4));
  return buf;
}

export function runSelfTest(options = {}) {
  // 1. Self-test PT_NOTE NT_GNU_BUILD_ID extraction on both ET_EXEC and ET_DYN PIE
  const expectedNoteHex = "deadbeefcafebabe0123456789abcdef11223344";
  const synExec = synthesizeGnuBuildIdElf(Buffer.from(expectedNoteHex, "hex"), 2);
  const synPie = synthesizeGnuBuildIdElf(Buffer.from(expectedNoteHex, "hex"), ET_DYN);
  const synRes = extractElfBuildId(synExec);
  const synPieRes = extractElfBuildId(synPie);
  if (
    synRes.source !== "gnu_build_id" ||
    synRes.buildId !== expectedNoteHex ||
    synPieRes.source !== "gnu_build_id" ||
    synPieRes.buildId !== expectedNoteHex
  ) {
    throw new Error(`Synthetic NT_GNU_BUILD_ID test failed: ${JSON.stringify(synRes)}`);
  }

  // 2. Pack real guest ELFs into a temporary directory and verify + clean up
  const selfTestElfs = [
    join(KWEMU_ROOT, "zig-out/guest/e2e/e2e_sqlite.elf"),
    join(KWEMU_ROOT, "zig-out/guest/e2e/e2e_quickjs.elf"),
    join(KWEMU_ROOT, "zig-out/guest/e2e/e2e_chess.elf"),
    join(KWEMU_ROOT, "zig-out/guest/e2e/e2e_zstd.elf"),
    join(KWEMU_ROOT, "zig-out/guest/corpus/json_parse.elf"),
  ].filter((p) => existsSync(p));

  const workDir = mkdtempSync(join(tmpdir(), "kwemu-aot-pack-selftest-"));
  try {
    const results = [];
    let validatedCount = 0;
    for (const elfPath of selfTestElfs) {
      const res = buildElfAotPack(elfPath, workDir, {
        optimize: options.optimize !== false,
        mode: options.mode || DEFAULT_ABI_MODE,
        abiVersion: options.abiVersion ?? 2,
        validate: true,
      });
      if (!res.rawValid || !res.optValid || !res.witnessExported || !res.elfBaseExported) {
        throw new Error(`Validation failed for ${res.elfName}`);
      }
      const parsed = JSON.parse(readFileSync(res.packManifestPath, "utf8"));
      if (
        parsed.schema_version !== MANIFEST_SCHEMA_VERSION ||
        parsed.build_id !== res.buildId ||
        parsed.witness_global !== DEFAULT_WITNESS_GLOBAL ||
        parsed.elf_base_global !== DEFAULT_ELF_BASE_GLOBAL ||
        typeof parsed.is_pie !== "boolean" ||
        typeof parsed.load_vaddr !== "number" ||
        typeof parsed.entry_vaddr !== "number" ||
        !Array.isArray(parsed.ro_text_ranges) ||
        parsed.ro_text_ranges.length === 0 ||
        !Array.isArray(parsed.func_table) ||
        parsed.func_table.length === 0
      ) {
        throw new Error(`Manifest v2 verification failed for ${res.elfName}`);
      }
      validatedCount++;
      results.push(res);
    }

    console.log("=== Whole-ELF AOT Pack v2 Self-Test (PASS) ===");
    console.log(`  Synthetic PT_NOTE NT_GNU_BUILD_ID (ET_EXEC & ET_DYN PIE): PASS (${expectedNoteHex})`);
    console.log(
      "  ELF                 | Type   | Build-ID (12ch) | Lifted / Total  | br_tbl | Raw Wasm   | Final Wasm | Valid"
    );
    console.log(
      "  --------------------+--------+-----------------+-----------------+--------+------------+------------+------"
    );
    for (const r of results) {
      const m = r.manifest;
      const liftedStr = `${m.stats.lifted_functions}/${m.stats.total_elf_functions}`;
      console.log(
        `  ${r.elfName.padEnd(19)} | ${m.elf_type.padEnd(6)} | ${r.buildId.slice(0, 12).padEnd(15)} | ` +
          `${liftedStr.padStart(15)} | ${String(m.stats.br_table_count).padStart(6)} | ` +
          `${String(r.rawWasmBytes + " B").padStart(10)} | ` +
          `${String(r.finalWasmBytes + " B").padStart(10)} | ${r.optValid ? "PASS" : "FAIL"}`
      );
    }
    console.log(
      `  Validation Pass Rate: ${validatedCount}/${results.length} raw + ${validatedCount}/${results.length} ${results[0]?.optLevel || "none"} (100%)`
    );
    return { synRes, results, validatedCount };
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
}

function parseCli(argv) {
  const args = {
    outDir: null,
    selfTest: false,
    optimize: true,
    mode: DEFAULT_ABI_MODE,
    abiVersion: 2,
    multiElf: false,
    sysroot: null,
    libPaths: [],
    extraLibs: [],
    preloadLibs: [],
    bindMode: "auto",
    interpositionSafe: false,
    linkMode: "merged",
    hwMemDirect: true,
    pgoTier: null,
    profilePath: null,
    autoProfile: false,
    guestArgs: [],
    hotPct: 10,
    hotWeightPct: 95,
    closureHops: 1,
    unboundedClosure: false,
    loadBias: null,
    binaryFilter: null,
    coldOpt: "none",
    prefaultCapMib: 4,
    stem: null,
    elfs: [],
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--self-test") args.selfTest = true;
    else if (a === "--no-opt") args.optimize = false;
    else if (a === "--safe-mem") args.hwMemDirect = false;
    else if (a === "--out" || a === "-o") args.outDir = argv[++i];
    else if (a === "--mode") args.mode = argv[++i];
    else if (a === "--abi-version") args.abiVersion = Number(argv[++i]);
    else if (a === "--pgo-tier") args.pgoTier = argv[++i];
    else if (a === "--profile" || a === "-p") args.profilePath = argv[++i];
    else if (a === "--auto-profile") args.autoProfile = true;
    else if (a === "--guest-args") args.guestArgs = argv[++i].split(",").filter(Boolean);
    else if (a === "--hot-pct") args.hotPct = Number(argv[++i]);
    else if (a === "--hot-weight-pct") args.hotWeightPct = Number(argv[++i]);
    else if (a === "--closure-hops") args.closureHops = Number(argv[++i]);
    else if (a === "--unbounded-closure") args.unboundedClosure = true;
    else if (a === "--load-bias") args.loadBias = argv[++i];
    else if (a === "--binary-filter") args.binaryFilter = argv[++i];
    else if (a === "--cold-opt") args.coldOpt = argv[++i];
    else if (a === "--prefault-cap-mib") args.prefaultCapMib = Number(argv[++i]);
    else if (a === "--stem") args.stem = argv[++i];
    else if (a === "--multi-elf") args.multiElf = true;
    else if (a === "--sysroot") {
      args.sysroot = argv[++i];
      args.multiElf = true;
    } else if (a === "--lib-path" || a === "-L") {
      args.libPaths.push(argv[++i]);
      args.multiElf = true;
    } else if (a === "--lib" || a === "-l") {
      args.extraLibs.push(argv[++i]);
      args.multiElf = true;
    } else if (a === "--preload") {
      args.preloadLibs.push(argv[++i]);
      args.multiElf = true;
    } else if (a === "--bind-mode") {
      args.bindMode = argv[++i];
      args.multiElf = true;
    } else if (a === "--interposition-safe") {
      args.interpositionSafe = true;
      args.multiElf = true;
    } else if (a === "--link-mode") {
      args.linkMode = argv[++i];
      args.multiElf = true;
    } else if (a === "--help" || a === "-h") {
      console.log(
        "Usage:\n" +
          "  node pack.mjs --out <dir> [--no-opt] [--mode whole-fn-hoist] [--abi-version 2] <elf1> [elf2 ...]\n" +
          "  node pack.mjs --out <dir> --pgo-tier <hot-only|split-cold> (--profile <file> | --auto-profile)\n" +
          "                [--hot-pct 10] [--hot-weight-pct 95] [--closure-hops 1] [--cold-opt none|O1]\n" +
          "                [--load-bias 0x...] [--prefault-cap-mib 4] [--guest-args 5] [--stem <name>] <elf>\n" +
          "  node pack.mjs --out <dir> --multi-elf [--sysroot <dir>] [--lib-path <dir>] [--lib <so>]\n" +
          "                [--preload <so>] [--bind-mode auto|static|guarded|bind_now_guarded]\n" +
          "                [--interposition-safe] [--link-mode merged|modular|both] [--no-opt] <main-pie-elf>\n" +
          "  node pack.mjs --self-test [--no-opt]"
      );
      process.exit(0);
    } else if (a.startsWith("-")) {
      throw new Error(`Unknown option: ${a}`);
    } else {
      args.elfs.push(a);
    }
  }
  return args;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const cli = parseCli(process.argv.slice(2));
  if (cli.selfTest) {
    runSelfTest({ optimize: cli.optimize, mode: cli.mode, abiVersion: cli.abiVersion });
  } else if (cli.pgoTier) {
    if (!cli.outDir || cli.elfs.length === 0) {
      console.error("Error: specify --out <dir> and <elf> with --pgo-tier");
      process.exit(2);
    }
    for (const elfArg of cli.elfs) {
      const res = buildPgoTieredAotPack(elfArg, resolve(cli.outDir), {
        pgoTier: cli.pgoTier,
        profilePath: cli.profilePath,
        autoProfile: cli.autoProfile,
        guestArgs: cli.guestArgs,
        hotPct: cli.hotPct,
        hotWeightPct: cli.hotWeightPct,
        closureHops: cli.closureHops,
        unboundedClosure: cli.unboundedClosure,
        loadBias: cli.loadBias,
        binaryFilter: cli.binaryFilter,
        hotOpt: cli.optimize ? "O3" : "none",
        coldOpt: cli.coldOpt,
        prefaultCapBytes: Math.round(cli.prefaultCapMib * 1024 * 1024),
        mode: cli.mode,
        hwMemDirect: cli.hwMemDirect,
        stem: cli.stem,
        validate: true,
      });
      const hotInfo = `hot=${res.hot.liftedFunctions}fns (${res.hot.finalWasmBytes}B ${res.hot.optLevel}, prefault=${res.hot.hotTextPrefaultBytes}B)`;
      const coldInfo = res.cold
        ? ` + cold=${res.cold.liftedFunctions}fns (${res.cold.finalWasmBytes}B ${res.cold.optLevel}, lazy=true)`
        : ` (cold=${res.classification.coldFunctions.length}fns -> kwemu fallback)`;
      console.log(
        `[pack:pgo-${res.pgoTier}] ${res.elfName} (${res.hot.manifest.elf_type}, pie=${res.isPie}) -> ` +
          `build_id=${res.buildId.slice(0, 16)}.. ${hotInfo}${coldInfo} packMs=${res.totalPackMs.toFixed(0)}ms`
      );
    }
  } else if (cli.multiElf) {
    if (!cli.outDir || cli.elfs.length === 0) {
      console.error("Error: specify --out <dir> and <main-pie-elf> with --multi-elf");
      process.exit(2);
    }
    const res = buildMultiElfAotPack(cli.elfs[0], resolve(cli.outDir), {
      sysroot: cli.sysroot,
      libPaths: cli.libPaths,
      extraLibs: cli.extraLibs,
      preloadLibs: cli.preloadLibs,
      bindMode: cli.bindMode,
      interpositionSafe: cli.interpositionSafe,
      linkMode: cli.linkMode,
      mode: cli.mode,
      hwMemDirect: cli.hwMemDirect,
      optimize: cli.optimize,
      validate: true,
    });
    if (res.outputs.merged) {
      const m = res.outputs.merged.manifest;
      const ms = m.multi_elf_stats;
      console.log(
        `[pack:multi-elf] MERGED ${m.elf_name} + ${ms.dso_count - 1} .so ` +
          `build_id=${m.build_id.slice(0, 16)}.. ` +
          `plt_linked=${ms.linked_plt_stubs}/${ms.total_plt_stubs} ` +
          `bl_eliminated=${ms.cross_dso_bl_sites_eliminated} ` +
          `wasm=${res.outputs.merged.rawWasmBytes}B -> ${res.outputs.merged.finalWasmBytes}B (${res.outputs.merged.optLevel}) ` +
          `out=${res.outputs.merged.wasmPath}`
      );
    }
    if (res.outputs.modular) {
      console.log(
        `[pack:multi-elf] MODULAR ${res.outputs.modular.dsos.length} DSOs -> ${res.outputs.modular.manifestPath}`
      );
    }
  } else {
    if (!cli.outDir || cli.elfs.length === 0) {
      console.error("Error: specify --out <dir> and at least one ELF, or --self-test");
      process.exit(2);
    }
    const results = buildDistroAotPacks(cli.elfs, resolve(cli.outDir), {
      optimize: cli.optimize,
      mode: cli.mode,
      abiVersion: cli.abiVersion,
      validate: true,
    });
    for (const r of results) {
      console.log(
        `[pack] ${r.elfName} (${r.manifest.elf_type}, pie=${r.isPie}) -> ` +
          `build_id=${r.buildId.slice(0, 16)}.. (${r.buildIdSource}) ` +
          `lifted=${r.manifest.stats.lifted_functions}/${r.manifest.stats.total_elf_functions} ` +
          `br_table=${r.manifest.stats.br_table_count} ` +
          `wasm=${r.rawWasmBytes}B -> ${r.finalWasmBytes}B (${r.optLevel}) ` +
          `out=${r.packWasmPath}`
      );
    }
  }
}
