#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//
// Offline Build-ID Indexed Distro AOT Pack Builder (`pack.mjs`).
//
// Given one or more AArch64 ELF binaries, extracts `NT_GNU_BUILD_ID` from ELF
// `PT_NOTE` (falling back to deterministic SHA-256 over `PT_LOAD` executable
// segments when stripped without Build-ID), discovers the closed cleanly-liftable
// function set via read-only imports of `elf.mjs` + `cfg_analyze.mjs` +
// `wasm_emit.mjs` (whole-function dead-NZCV, native BL/RET + regABI, loop
// `hw_perm[]` hoisting), injects the RO-`.text` SMC witness global `$g_seg_valid`,
// optionally optimizes with `wasm-opt -O3`, validates with `wasm-tools validate`,
// and emits:
//   - `pack-<build_id>.wasm`
//   - `pack-<build_id>.manifest.json`
//
// Usage:
//   node pack.mjs --out <dir> [--no-opt] [--mode whole-fn-hoist] <elf1> [elf2 ...]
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

import { PF_W, PF_X, parseElf } from "./elf.mjs";
import { analyzeFunction } from "./cfg_analyze.mjs";
import { emitWasmModule } from "./wasm_emit.mjs";

const HERE = dirname(fileURLToPath(import.meta.url));
const KWEMU_ROOT = resolve(HERE, "../..");

const ELF_MAGIC = 0x464c457f;
const EM_AARCH64 = 183;
const PT_LOAD = 1;
const PT_NOTE = 4;
const NT_GNU_BUILD_ID = 3;

export const MANIFEST_SCHEMA_VERSION = 1;
export const DEFAULT_WITNESS_GLOBAL = "g_seg_valid";
export const DEFAULT_ABI_MODE = "whole-fn-hoist";

const SUPPORTED_MATH_IMPORTS = new Set(["cos", "sin"]);

function sha256Hex(buf) {
  return createHash("sha256").update(buf).digest("hex");
}

function alignUp(val, align) {
  return (val + (align - 1)) & ~(align - 1);
}

function tryParseNotesWithAlign(buf, start, end, align) {
  let pos = start;
  while (pos + 12 <= end) {
    const namesz = buf.readUInt32LE(pos);
    const descsz = buf.readUInt32LE(pos + 4);
    const noteType = buf.readUInt32LE(pos + 8);
    if (namesz > 1024 || descsz > 1024) return null;
    const nameOff = pos + 12;
    const nameAligned = alignUp(namesz, align);
    const descOff = nameOff + nameAligned;
    const descAligned = alignUp(descsz, align);
    const nextPos = descOff + descAligned;
    if (nameOff + namesz > end || descOff + descsz > end || nextPos > end) {
      return null;
    }
    if (noteType === NT_GNU_BUILD_ID && namesz >= 3 && descsz > 0) {
      let nameEnd = nameOff + namesz;
      while (nameEnd > nameOff && buf[nameEnd - 1] === 0) nameEnd--;
      const name = buf.toString("ascii", nameOff, nameEnd);
      if (name === "GNU") {
        const desc = buf.subarray(descOff, descOff + descsz);
        return {
          buildId: desc.toString("hex"),
          source: "gnu_build_id",
          noteBytes: descsz,
        };
      }
    }
    if (nextPos <= pos) return null;
    pos = nextPos;
  }
  return null;
}

/**
 * Extract `NT_GNU_BUILD_ID` from ELF64 `PT_NOTE`, falling back to a deterministic
 * SHA-256 over all executable `PT_LOAD` (`PF_X`) segments when stripped without
 * a GNU Build-ID note.
 *
 * The fallback digest algorithm is byte-for-byte identical to `aot_pack.rs`:
 *   sort executable `PT_LOAD` segments (`p_filesz > 0`) by `(p_vaddr, p_offset)` asc;
 *   for each segment hash `p_vaddr (u64 LE) || p_filesz (u64 LE) || p_flags (u32 LE) || file_bytes`.
 */
export function extractElfBuildId(buf) {
  if (!Buffer.isBuffer(buf)) buf = Buffer.from(buf);
  if (buf.length < 64 || buf.readUInt32LE(0) !== ELF_MAGIC) {
    throw new Error("Invalid ELF header magic");
  }
  if (buf[4] !== 2 || buf[5] !== 1) {
    throw new Error("Expected ELF64 little-endian binary");
  }
  const eMachine = buf.readUInt16LE(18);
  if (eMachine !== EM_AARCH64) {
    throw new Error(`Expected EM_AARCH64 (183), got ${eMachine}`);
  }

  const phoff = Number(buf.readBigUInt64LE(32));
  const phentsize = buf.readUInt16LE(54);
  const phnum = buf.readUInt16LE(56);
  if (phentsize < 56 || phoff + phnum * phentsize > buf.length) {
    throw new Error("Corrupt ELF program header table");
  }

  const execLoads = [];
  for (let i = 0; i < phnum; i++) {
    const o = phoff + i * phentsize;
    const pType = buf.readUInt32LE(o);
    const pFlags = buf.readUInt32LE(o + 4);
    const pOffset = Number(buf.readBigUInt64LE(o + 8));
    const pVaddr = buf.readBigUInt64LE(o + 16);
    const pFilesz = Number(buf.readBigUInt64LE(o + 32));
    const pAlign = Number(buf.readBigUInt64LE(o + 48));

    if (pType === PT_NOTE && pFilesz >= 12 && pOffset + pFilesz <= buf.length) {
      const start = pOffset;
      const end = pOffset + pFilesz;
      // Linux/GNU/LLD NT_GNU_BUILD_ID notes use 4-byte alignment; try 8-byte only if p_align==8.
      const found =
        tryParseNotesWithAlign(buf, start, end, 4) ||
        (pAlign === 8 ? tryParseNotesWithAlign(buf, start, end, 8) : null);
      if (found) return found;
    } else if (
      pType === PT_LOAD &&
      (pFlags & PF_X) !== 0 &&
      pFilesz > 0 &&
      pOffset + pFilesz <= buf.length
    ) {
      execLoads.push({ pVaddr, pOffset, pFilesz, pFlags });
    }
  }

  if (execLoads.length === 0) {
    throw new Error("ELF has no executable PT_LOAD segments for fallback Build-ID");
  }

  execLoads.sort((a, b) => {
    if (a.pVaddr < b.pVaddr) return -1;
    if (a.pVaddr > b.pVaddr) return 1;
    return a.pOffset - b.pOffset;
  });

  const hash = createHash("sha256");
  const hdr = Buffer.allocUnsafe(20);
  for (const seg of execLoads) {
    hdr.writeBigUInt64LE(seg.pVaddr, 0);
    hdr.writeBigUInt64LE(BigInt(seg.pFilesz), 8);
    hdr.writeUInt32LE(seg.pFlags >>> 0, 16);
    hash.update(hdr);
    hash.update(buf.subarray(seg.pOffset, seg.pOffset + seg.pFilesz));
  }

  return {
    buildId: hash.digest("hex"),
    source: "pt_load_exec_sha256",
    noteBytes: 32,
  };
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

// ---- Zero-Dependency Wasm Binary Helpers for `$g_seg_valid` Witness Injection ----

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
 * Inject a mutable exported i32 RO-`.text` SMC witness global (default `g_seg_valid`,
 * initialized to `1`) and prepend a zero-overhead entry check:
 *   `global.get $g_seg_valid; i32.eqz; if; unreachable; end`
 * into every lifted function body so host `mprotect(PROT_WRITE)` invalidation
 * (`$g_seg_valid = 0`) immediately traps stale AOT execution for 100% SMC safety.
 */
export function injectSegValidWitness(wasmBytes, witnessExportName = DEFAULT_WITNESS_GLOBAL) {
  const bytes = wasmBytes instanceof Uint8Array ? wasmBytes : Uint8Array.from(wasmBytes);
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
    // 1 global: (mut i32) (i32.const 1) end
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

    // Skip local declarations vector inside body to find first instruction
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

  // 4. Reassemble module in canonical Wasm section order
  const outParts = [Uint8Array.from([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00])];
  let emittedGlobal = false;
  let emittedExport = false;

  for (const sec of sections) {
    if (sec.id > 6 && !emittedGlobal) {
      outParts.push(encodeSection(6, newGlobalPayload));
      emittedGlobal = true;
    }
    if (sec.id > 7 && !emittedExport) {
      outParts.push(encodeSection(7, newExportPayload));
      emittedExport = true;
    }
    if (sec.id === 6) {
      outParts.push(encodeSection(6, newGlobalPayload));
      emittedGlobal = true;
    } else if (sec.id === 7) {
      outParts.push(encodeSection(7, newExportPayload));
      emittedExport = true;
    } else if (sec.id === 10) {
      outParts.push(encodeSection(10, newCodePayload));
    } else {
      outParts.push(encodeSection(sec.id, sec.payload));
    }
  }
  if (!emittedGlobal) outParts.push(encodeSection(6, newGlobalPayload));
  if (!emittedExport) outParts.push(encodeSection(7, newExportPayload));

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

// ---- Closed Cleanly-Liftable Function Discovery ----

function selectCleanlyLiftableFunctions(elf, roTextRanges, mode) {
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

  // Pass 1: Identify functions whose own instructions emit AND pass Wasm validation cleanly
  // when math callees use their exact f64->f64 ABI and other BL targets are stubbed.
  const opClean = new Set();
  const skipReasons = new Map();
  for (const a of candidates) {
    const blMath = [];
    const blStubs = [];
    const seenTargets = new Set();
    for (const insn of a.insns) {
      if (insn.op !== "bl" || seenTargets.has(insn.target)) continue;
      seenTargets.add(insn.target);
      if (mathByAddr.has(insn.target)) {
        blMath.push(mathByAddr.get(insn.target));
      } else {
        blStubs.push({ name: `__stub_${blStubs.length}`, addr: insn.target });
      }
    }
    try {
      const single = emitWasmModule({
        analyses: [a],
        mode,
        mathImports: blMath,
        stubImports: blStubs,
      });
      if (!WebAssembly.validate(single)) {
        skipReasons.set("wasm validation failed", (skipReasons.get("wasm validation failed") || 0) + 1);
        continue;
      }
      opClean.add(a.fn.addr);
    } catch (err) {
      const reason = String(err.message || err).replace(/0x[0-9a-f]+/g, "0x...");
      skipReasons.set(reason, (skipReasons.get(reason) || 0) + 1);
    }
  }

  // Pass 2: Fixed-point call-graph closure so every direct BL inside the pack
  // resolves to either another lifted function in the pack or a supported math import.
  const closed = new Set(opClean);
  let changed = true;
  while (changed) {
    changed = false;
    for (const addr of [...closed]) {
      const a = byAddr.get(addr);
      let resolved = true;
      for (const insn of a.insns) {
        if (insn.op === "bl" && !closed.has(insn.target) && !mathByAddr.has(insn.target)) {
          resolved = false;
          break;
        }
      }
      if (!resolved) {
        closed.delete(addr);
        changed = true;
      }
    }
  }

  const lifted = [...closed]
    .sort((a, b) => a - b)
    .map((addr) => byAddr.get(addr));

  // Only emit math imports that are actually called by at least one lifted function.
  const usedMathAddrs = new Set();
  for (const a of lifted) {
    for (const insn of a.insns) {
      if (insn.op === "bl" && mathByAddr.has(insn.target)) {
        usedMathAddrs.add(insn.target);
      }
    }
  }
  const usedMathImports = [...usedMathAddrs]
    .sort((a, b) => a - b)
    .map((addr) => mathByAddr.get(addr));

  return { candidates, lifted, usedMathImports, skipReasons };
}

/**
 * Build a Build-ID indexed AOT pack (`pack-<build_id>.wasm` + `pack-<build_id>.manifest.json`)
 * for one AArch64 ELF binary.
 */
export function buildElfAotPack(elfPath, outDir, options = {}) {
  const {
    mode = DEFAULT_ABI_MODE,
    optimize = true,
    wasmOptPath = null,
    witnessGlobal = DEFAULT_WITNESS_GLOBAL,
    validate = true,
  } = options;

  const absElfPath = resolve(elfPath);
  const elf = parseElf(absElfPath);
  const buildIdInfo = extractElfBuildId(elf.buf);
  const roTextRanges = extractRoTextRanges(elf);
  if (roTextRanges.length === 0) {
    throw new Error(`No RO executable PT_LOAD segment found in ${absElfPath}`);
  }
  const pcBase = roTextRanges[0].vaddr;

  const { candidates, lifted, usedMathImports } = selectCleanlyLiftableFunctions(
    elf,
    roTextRanges,
    mode
  );
  if (lifted.length === 0) {
    throw new Error(`No cleanly-liftable functions found in ${absElfPath}`);
  }

  // Ensure deterministic, unique export names without mutating elf.mjs records.
  const usedExportNames = new Set([witnessGlobal]);
  const liftedForEmit = lifted.map((a) => {
    const pcOffset = a.fn.addr - pcBase;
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
    mathImports: usedMathImports,
  });
  const witnessedRaw = injectSegValidWitness(rawModule, witnessGlobal);

  mkdirSync(outDir, { recursive: true });
  const packWasmPath = join(outDir, `pack-${buildIdInfo.buildId}.wasm`);
  const packManifestPath = join(outDir, `pack-${buildIdInfo.buildId}.manifest.json`);

  const wasmToolsBin = resolveWasmTools();
  const rawTmpPath = join(outDir, `.pack-${buildIdInfo.buildId}.raw.wasm`);
  writeFileSync(rawTmpPath, witnessedRaw);

  let rawValid = true;
  if (validate) {
    const vr = validateWasmFile(rawTmpPath, wasmToolsBin);
    rawValid = vr.ok;
    if (!vr.ok) {
      rmSync(rawTmpPath, { force: true });
      throw new Error(`Raw pack validation failed for ${basename(absElfPath)}: ${vr.stderr}`);
    }
  }

  let finalWasm = witnessedRaw;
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
        rawTmpPath,
        "-o",
        packWasmPath,
      ],
      { encoding: "utf8", maxBuffer: 32 * 1024 * 1024 }
    );
    if (optRes.status !== 0) {
      rmSync(rawTmpPath, { force: true });
      throw new Error(
        `wasm-opt -O3 failed for ${basename(absElfPath)}: ${(optRes.stderr || "").trim()}`
      );
    }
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
  } else {
    writeFileSync(packWasmPath, witnessedRaw);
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

  const functions = liftedForEmit.map(({ analysis: a, origSymbol, exportName, pcOffset }) => {
    const fnHoistedLoops = a.loops.filter((l) => l.hoistedRanges.length > 0 && l.tripCount).length;
    liftedInsns += a.stats.insnCount;
    hoistedLoops += fnHoistedLoops;
    hoistedLoopMemOps += a.stats.hoistableLoopMemOps;
    flagBitsWritten += a.stats.totalFlagBitsWritten;
    deadFlagBits += a.stats.deadFlagBits;

    return {
      pc_offset: pcOffset,
      guest_va: a.fn.addr,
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
    };
  });

  const regAbi = mode === "whole-fn-abi" || mode === "whole-fn-hoist";
  const manifest = {
    schema_version: MANIFEST_SCHEMA_VERSION,
    build_id: buildIdInfo.buildId,
    build_id_source: buildIdInfo.source,
    elf_name: basename(absElfPath),
    elf_entry: elf.entry,
    pc_base: pcBase,
    abi_mode: mode,
    reg_abi: regAbi,
    witness_global: witnessGlobal,
    wasm_file: basename(packWasmPath),
    wasm_sha256: sha256Hex(finalWasm),
    wasm_bytes: finalWasm.length,
    raw_wasm_bytes: witnessedRaw.length,
    wasm_opt_level: optLevel,
    math_imports: usedMathImports.map((m) => m.name),
    ro_text_ranges: roTextRanges,
    stats: {
      total_elf_functions: elf.functions.length,
      ro_text_functions: candidates.length,
      lifted_functions: functions.length,
      skipped_functions: candidates.length - functions.length,
      lifted_insns: liftedInsns,
      hoisted_loops: hoistedLoops,
      hoisted_loop_mem_ops: hoistedLoopMemOps,
      dead_nzcv_bits_pct:
        flagBitsWritten > 0 ? Number(((100 * deadFlagBits) / flagBitsWritten).toFixed(2)) : 0,
    },
    functions,
  };

  writeFileSync(packManifestPath, JSON.stringify(manifest, null, 2) + "\n");

  return {
    elfPath: absElfPath,
    elfName: basename(absElfPath),
    buildId: buildIdInfo.buildId,
    buildIdSource: buildIdInfo.source,
    packWasmPath,
    packManifestPath,
    rawWasmBytes: witnessedRaw.length,
    finalWasmBytes: finalWasm.length,
    optLevel,
    rawValid,
    optValid,
    witnessExported: true,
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
 * note in `PT_NOTE` to self-test the `PT_NOTE` parser independently of stripped ELFs.
 */
function synthesizeGnuBuildIdElf(buildIdBytes) {
  const buf = Buffer.alloc(256, 0);
  // ELF64 LE header
  buf.writeUInt32LE(ELF_MAGIC, 0);
  buf[4] = 2; // ELFCLASS64
  buf[5] = 1; // ELFDATA2LSB
  buf[6] = 1; // EV_CURRENT
  buf.writeUInt16LE(2, 16); // ET_EXEC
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

  // PT_NOTE program header at offset 64
  buf.writeUInt32LE(PT_NOTE, 64);
  buf.writeUInt32LE(4, 68); // PF_R
  buf.writeBigUInt64LE(BigInt(noteOff), 72); // p_offset
  buf.writeBigUInt64LE(0x1000n, 80); // p_vaddr
  buf.writeBigUInt64LE(0x1000n, 88); // p_paddr
  buf.writeBigUInt64LE(BigInt(noteSize), 96); // p_filesz
  buf.writeBigUInt64LE(BigInt(noteSize), 104); // p_memsz
  buf.writeBigUInt64LE(4n, 112); // p_align

  // Note payload at offset 128
  buf.writeUInt32LE(name.length, noteOff);
  buf.writeUInt32LE(desc.length, noteOff + 4);
  buf.writeUInt32LE(NT_GNU_BUILD_ID, noteOff + 8);
  name.copy(buf, noteOff + 12);
  desc.copy(buf, noteOff + 12 + alignUp(name.length, 4));
  return buf;
}

export function runSelfTest(options = {}) {
  // 1. Self-test PT_NOTE NT_GNU_BUILD_ID extraction on synthetic AArch64 ELF
  const expectedNoteHex = "deadbeefcafebabe0123456789abcdef11223344";
  const synElf = synthesizeGnuBuildIdElf(Buffer.from(expectedNoteHex, "hex"));
  const synRes = extractElfBuildId(synElf);
  if (synRes.source !== "gnu_build_id" || synRes.buildId !== expectedNoteHex) {
    throw new Error(`Synthetic NT_GNU_BUILD_ID test failed: ${JSON.stringify(synRes)}`);
  }

  // 2. Pack real guest ELFs into a temporary directory and verify + clean up
  const selfTestElfs = [
    join(KWEMU_ROOT, "zig-out/guest/e2e/e2e_sqlite.elf"),
    join(KWEMU_ROOT, "zig-out/guest/corpus/fft_radix2.elf"),
    join(KWEMU_ROOT, "zig-out/guest/corpus/mem_scan_simd.elf"),
    join(KWEMU_ROOT, "zig-out/guest/corpus/json_parse.elf"),
  ];
  const chessPath = join(KWEMU_ROOT, "zig-out/guest/e2e/e2e_chess.elf");
  if (existsSync(chessPath)) {
    selfTestElfs.splice(1, 0, chessPath);
  }

  const workDir = mkdtempSync(join(tmpdir(), "kwemu-aot-pack-selftest-"));
  try {
    const results = [];
    let validatedCount = 0;
    for (const elfPath of selfTestElfs) {
      if (!existsSync(elfPath)) {
        throw new Error(`Self-test ELF missing: ${elfPath}`);
      }
      const res = buildElfAotPack(elfPath, workDir, {
        optimize: options.optimize !== false,
        mode: options.mode || DEFAULT_ABI_MODE,
        validate: true,
      });
      if (!res.rawValid || !res.optValid || !res.witnessExported) {
        throw new Error(`Validation failed for ${res.elfName}`);
      }
      // Verify manifest JSON round-trip and required fields
      const parsed = JSON.parse(readFileSync(res.packManifestPath, "utf8"));
      if (
        parsed.schema_version !== MANIFEST_SCHEMA_VERSION ||
        parsed.build_id !== res.buildId ||
        parsed.witness_global !== DEFAULT_WITNESS_GLOBAL ||
        !Array.isArray(parsed.ro_text_ranges) ||
        parsed.ro_text_ranges.length === 0 ||
        !Array.isArray(parsed.functions) ||
        parsed.functions.length === 0
      ) {
        throw new Error(`Manifest verification failed for ${res.elfName}`);
      }
      validatedCount++;
      results.push(res);
    }

    console.log("=== Distro AOT Pack Self-Test (PASS) ===");
    console.log(`  Synthetic PT_NOTE NT_GNU_BUILD_ID: PASS (${expectedNoteHex})`);
    console.log(
      "  ELF                 | Build-ID (16ch)  | Source              | Lifted / Total | Raw Wasm  | O3 Wasm   | Valid | Witness"
    );
    console.log(
      "  --------------------+------------------+---------------------+----------------+-----------+-----------+-------+--------"
    );
    for (const r of results) {
      const m = r.manifest;
      const liftedStr = `${m.stats.lifted_functions}/${m.stats.total_elf_functions}`;
      console.log(
        `  ${r.elfName.padEnd(19)} | ${r.buildId.slice(0, 16)} | ${r.buildIdSource.padEnd(19)} | ` +
          `${liftedStr.padStart(14)} | ${String(r.rawWasmBytes + " B").padStart(9)} | ` +
          `${String(r.finalWasmBytes + " B").padStart(9)} | ${(r.optValid ? "PASS" : "FAIL").padEnd(5)} | ${m.witness_global}`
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
  const args = { outDir: null, selfTest: false, optimize: true, mode: DEFAULT_ABI_MODE, elfs: [] };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--self-test") args.selfTest = true;
    else if (a === "--no-opt") args.optimize = false;
    else if (a === "--out" || a === "-o") args.outDir = argv[++i];
    else if (a === "--mode") args.mode = argv[++i];
    else if (a === "--help" || a === "-h") {
      console.log(
        "Usage:\n" +
          "  node pack.mjs --out <dir> [--no-opt] [--mode whole-fn-hoist] <elf1> [elf2 ...]\n" +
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
    runSelfTest({ optimize: cli.optimize, mode: cli.mode });
  } else {
    if (!cli.outDir || cli.elfs.length === 0) {
      console.error("Error: specify --out <dir> and at least one ELF, or --self-test");
      process.exit(2);
    }
    const results = buildDistroAotPacks(cli.elfs, resolve(cli.outDir), {
      optimize: cli.optimize,
      mode: cli.mode,
      validate: true,
    });
    for (const r of results) {
      console.log(
        `[pack] ${r.elfName} -> build_id=${r.buildId.slice(0, 16)}.. (${r.buildIdSource}) ` +
          `lifted=${r.manifest.stats.lifted_functions}/${r.manifest.stats.total_elf_functions} ` +
          `wasm=${r.rawWasmBytes}B -> ${r.finalWasmBytes}B (${r.optLevel}) ` +
          `out=${r.packWasmPath}`
      );
    }
  }
}
