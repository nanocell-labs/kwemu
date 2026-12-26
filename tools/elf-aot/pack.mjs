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

function selectLiftableFunctions(elf, roTextRanges, mode, abiVersion) {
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

  // Fast path for v2 whole-program mode: emit all candidates in one batch first.
  // Only fall back to per-function filtering if batch emission/validation fails.
  if (useV2 && candidates.length > 0) {
    try {
      const sorted = [...candidates].sort((a, b) => a.fn.addr - b.fn.addr);
      const batch = emitWasmModule({
        analyses: sorted,
        mode,
        abiVersion: 2,
        hostHelpers: true,
        isPie: elf.isPie,
        mathImports: [],
      });
      if (WebAssembly.validate(batch)) {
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
        mathImports: useV2 ? [] : blMath,
        stubImports: useV2 ? [] : blStubs,
      });
      if (!WebAssembly.validate(single)) {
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
  // In v2, pc_base == load_vaddr (0 for PIE/ET_DYN, lowest PT_LOAD vaddr for ET_EXEC)
  // so guest_va_in_elf == load_vaddr + pc_offset, and at runtime for PIE:
  // pc_offset == runtime_va - elf_base!
  const loadVaddr = elf.loadVaddr;
  const pcBase = loadVaddr;

  const { candidates, lifted, usedMathImports, skipReasons, effectiveAbiVersion } =
    selectLiftableFunctions(elf, roTextRanges, mode, abiVersion);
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
        rawTmpPath,
        "-o",
        packWasmPath,
      ],
      { encoding: "utf8", maxBuffer: 64 * 1024 * 1024 }
    );
    if (optRes.status !== 0) {
      // Fallback: keep validated raw Wasm if wasm-opt rejects an exotic feature combo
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

  // Aggregate lifting statistics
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
    elfs: [],
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--self-test") args.selfTest = true;
    else if (a === "--no-opt") args.optimize = false;
    else if (a === "--out" || a === "-o") args.outDir = argv[++i];
    else if (a === "--mode") args.mode = argv[++i];
    else if (a === "--abi-version") args.abiVersion = Number(argv[++i]);
    else if (a === "--help" || a === "-h") {
      console.log(
        "Usage:\n" +
          "  node pack.mjs --out <dir> [--no-opt] [--mode whole-fn-hoist] [--abi-version 2] <elf1> [elf2 ...]\n" +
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
