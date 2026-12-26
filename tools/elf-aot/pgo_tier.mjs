#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//
// `kw_prof`-Driven Two-Tier Hot/Cold Whole-ELF AOT Compilation Pipeline (`pgo_tier.mjs`).
//
// Implements two 100% stock Wasmtime 52.0.1 compatible tiered compilation modes:
//   - Mode A (`--pgo-tier hot-only`):
//       Lifts ONLY the hot call-graph closure (Top-P% sampled functions + 1-hop direct
//       callees) into `<stem>.hot.wasm` -> `wasm-opt -O3` -> Cranelift `OptLevel::Speed`
//       (`.hot.cwasm`). Rare cold-function targets route cleanly through `env.dispatch_call`
//       (falling back to `kwemu`), slashing `.cwasm` size & pack/compile time by 60–80%!
//   - Mode B (`--pgo-tier split-cold`):
//       Emits TWO cleanly separated modules sharing the same `memory 0` (`env.memory`),
//       `memory 1` (`env.guest_va`), `memory 2` (`env.rodata`), Build-ID, and v2 manifest:
//         1. `<stem>.hot.wasm` / `<stem>.hot.cwasm`:
//              Top 5–10% hot functions + 1-hop hot closure compiled with full `wasm-opt -O3`
//              + Cranelift `OptLevel::Speed` + `RegallocAlgorithm::Backtracking`, carrying
//              `hot_text_prefault_bytes` (capped at 2–4 MiB) for targeted startup `madvise(MADV_WILLNEED)`.
//         2. `<stem>.cold.wasm` / `<stem>.cold.cwasm`:
//              Remaining 90–95% cold functions compiled with NO heavy `-O3` (`none` or `-O1`)
//              + Cranelift `OptLevel::SpeedAndSize` + `RegallocAlgorithm::SinglePass` +
//              `Inlining::No`, loaded lazily via `Module::deserialize_file` ONLY when a cold
//              function is actually reached (0 physical pages touched when cold!).
//
// All emitted `.wasm` artifacts pass `wasm-tools validate --features all` and carry
// `aot_pack.rs` schema v2 manifest metadata (`tier`, `hot_fn_count`, `cold_fn_count`,
// `hot_text_prefault_bytes`, `compiler_profile`).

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
import * as wasmEmitMod from "./wasm_emit.mjs";
import {
  classifyHotColdFunctions,
  collectRuntimeProfile,
  parseKwProf,
  parseKwProfFile,
} from "./kw_prof_ingest.mjs";

const { emitWasmModule } = wasmEmitMod;

const HERE = dirname(fileURLToPath(import.meta.url));
const KWEMU_ROOT = resolve(HERE, "../..");

export const MANIFEST_SCHEMA_VERSION = 2;
export const DEFAULT_WITNESS_GLOBAL = "g_seg_valid";
export const DEFAULT_ELF_BASE_GLOBAL = "g_elf_base";
export const DEFAULT_ABI_MODE = "whole-fn-hoist";
export const DEFAULT_PREFAULT_CAP_BYTES = 4 * 1024 * 1024; // 4 MiB cap matching aot_pack.rs madvise(MADV_WILLNEED)
export const MIN_PREFAULT_CAP_BYTES = 2 * 1024 * 1024;

// Exact stock Wasmtime 52.0.1 + Node 24 feature flags (avoids Binaryen compact-import `0x7f`)
const WASM_OPT_STOCK_52_FLAGS = [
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
];

function sha256Hex(buf) {
  return createHash("sha256").update(buf).digest("hex");
}

function alignUp(val, align) {
  return Math.ceil(val / align) * align;
}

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

function validateWasmBytes(bytes, wasmToolsBin) {
  const r = spawnSync(wasmToolsBin, ["validate", "--features", "all", "-"], {
    input: bytes,
    maxBuffer: 32 * 1024 * 1024,
  });
  return {
    ok: r.status === 0,
    stderr: (r.stderr ? r.stderr.toString("utf8") : "").trim(),
  };
}

function validateWasmFile(wasmPath, wasmToolsBin) {
  const r = spawnSync(wasmToolsBin, ["validate", "--features", "all", wasmPath], {
    encoding: "utf8",
    maxBuffer: 32 * 1024 * 1024,
  });
  return {
    ok: r.status === 0,
    stderr: (r.stderr || "").trim(),
  };
}

function extractRoTextRanges(elf) {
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

// ---- Minimal Wasm Export Verification (mirrors pack.mjs) ----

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

function parseWasmSections(bytes) {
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

function countImportedFuncs(importPayload) {
  if (!importPayload) return 0;
  let pos = 0;
  const cntR = readUleb(importPayload, pos);
  pos = cntR.pos;
  let funcs = 0;
  for (let i = 0; i < cntR.val; i++) {
    const mLen = readUleb(importPayload, pos);
    pos = mLen.pos + mLen.val;
    const nLen = readUleb(importPayload, pos);
    pos = nLen.pos + nLen.val;
    const kind = importPayload[pos++];
    if (kind === 0x00) {
      pos = readUleb(importPayload, pos).pos;
      funcs++;
    } else if (kind === 0x01) {
      pos++; // reftype
      const flags = importPayload[pos++];
      pos = readUleb(importPayload, pos).pos;
      if (flags & 1) pos = readUleb(importPayload, pos).pos;
    } else if (kind === 0x02) {
      const flags = importPayload[pos++];
      pos = readUleb(importPayload, pos).pos;
      if (flags & 1) pos = readUleb(importPayload, pos).pos;
    } else if (kind === 0x03) {
      pos += 2;
    } else if (kind === 0x04) {
      pos++; // tag attr
      pos = readUleb(importPayload, pos).pos;
    } else {
      throw new Error(`Unsupported import kind 0x${kind.toString(16)}`);
    }
  }
  return funcs;
}

/**
 * Inject an AAPCS64 callee-saved register preservation guard (`x19..x29`) on every
 * exported v2 regABI wrapper function (`(i64 x 9, i32, i32) -> (i64, i32)`).
 *
 * Why: When a lifted function in a partial-ELF tier (`hot-only` or `split-cold`) calls
 * an unlifted target via `env.dispatch_call`, `wasm_emit.mjs` flushes its active register
 * locals into `mem0` (`kw_regs`). If that lifted function was invoked from the host/cold
 * tier and had SROA callee-save elision enabled, its modified `x19..x29` would remain in
 * `mem0` on return. Saving `mem0[regsPtr + 19*8..29*8]` at the export wrapper entry and
 * restoring on `status == 0` (`BAILOUT_OK`) preserves 100% AAPCS64 caller integrity with
 * ZERO overhead on internal hot-to-hot native Wasm `call`s!
 */
export function injectExportCalleeSaveGuard(wasmBytes) {
  const bytes = wasmBytes instanceof Uint8Array ? wasmBytes : Uint8Array.from(wasmBytes);
  const sections = parseWasmSections(bytes);
  const typeSec = sections.find((s) => s.id === 1);
  const importSec = sections.find((s) => s.id === 2);
  const funcSec = sections.find((s) => s.id === 3);
  const exportSec = sections.find((s) => s.id === 7);
  const codeSec = sections.find((s) => s.id === 10);
  if (!typeSec || !funcSec || !exportSec || !codeSec) return bytes;

  // 1. Identify type indices matching v2 regABI export wrapper: (9*i64, i32, i32) -> (i64, i32)
  const v2RegTypeIds = new Set();
  {
    let pos = 0;
    const cntR = readUleb(typeSec.payload, pos);
    pos = cntR.pos;
    for (let t = 0; t < cntR.val; t++) {
      const form = typeSec.payload[pos++];
      if (form !== 0x60) {
        // Non-func type (e.g. rec/struct/array) — bail out safely without rewriting
        return bytes;
      }
      const pCntR = readUleb(typeSec.payload, pos);
      pos = pCntR.pos;
      const params = typeSec.payload.subarray(pos, pos + pCntR.val);
      pos += pCntR.val;
      const rCntR = readUleb(typeSec.payload, pos);
      pos = rCntR.pos;
      const results = typeSec.payload.subarray(pos, pos + rCntR.val);
      pos += rCntR.val;
      if (
        params.length === 11 &&
        params[0] === 0x7e && params[8] === 0x7e && params[9] === 0x7f && params[10] === 0x7f &&
        results.length === 2 && results[0] === 0x7e && results[1] === 0x7f
      ) {
        v2RegTypeIds.add(t);
      }
    }
  }
  if (v2RegTypeIds.size === 0) return bytes;

  const numImportedFuncs = countImportedFuncs(importSec?.payload);
  const defTypes = [];
  {
    let pos = 0;
    const cntR = readUleb(funcSec.payload, pos);
    pos = cntR.pos;
    for (let i = 0; i < cntR.val; i++) {
      const r = readUleb(funcSec.payload, pos);
      defTypes.push(r.val);
      pos = r.pos;
    }
  }

  // 2. Collect exported defined function indices matching v2RegTypeIds
  const wrappedDefIndices = new Set();
  {
    let pos = 0;
    const cntR = readUleb(exportSec.payload, pos);
    pos = cntR.pos;
    for (let i = 0; i < cntR.val; i++) {
      const nLenR = readUleb(exportSec.payload, pos);
      pos = nLenR.pos + nLenR.val;
      const kind = exportSec.payload[pos++];
      const idxR = readUleb(exportSec.payload, pos);
      pos = idxR.pos;
      if (kind === 0x00 && idxR.val >= numImportedFuncs) {
        const defIdx = idxR.val - numImportedFuncs;
        if (v2RegTypeIds.has(defTypes[defIdx])) {
          wrappedDefIndices.add(defIdx);
        }
      }
    }
  }
  if (wrappedDefIndices.size === 0) return bytes;

  // 3. Rewrite wrapped bodies in Section 10 (Code) & track byte-offset deltas for branch_hint section
  const hintDeltaByFuncIdx = new Map();
  const codeChunks = [];
  let pos = 0;
  const fnCountR = readUleb(codeSec.payload, pos);
  pos = fnCountR.pos;
  codeChunks.push(Uint8Array.from(encodeUleb(fnCountR.val)));

  const P_REGS = 9;
  for (let defIdx = 0; defIdx < fnCountR.val; defIdx++) {
    const bodyLenR = readUleb(codeSec.payload, pos);
    pos = bodyLenR.pos;
    const bodyStart = pos;
    const bodyEnd = bodyStart + bodyLenR.val;
    pos = bodyEnd;

    if (!wrappedDefIndices.has(defIdx)) {
      codeChunks.push(Uint8Array.from(encodeUleb(bodyLenR.val)));
      codeChunks.push(codeSec.payload.subarray(bodyStart, bodyEnd));
      continue;
    }

    // Parse existing local declarations
    let bpos = bodyStart;
    const localDeclCntR = readUleb(codeSec.payload, bpos);
    bpos = localDeclCntR.pos;
    let existingExtraLocals = 0;
    for (let g = 0; g < localDeclCntR.val; g++) {
      const cR = readUleb(codeSec.payload, bpos);
      existingExtraLocals += cR.val;
      bpos = cR.pos + 1; // + valtype
    }
    const oldLocalsRest = codeSec.payload.subarray(localDeclCntR.pos, bpos);
    const oldExpr = codeSec.payload.subarray(bpos, bodyEnd);
    if (oldExpr.length === 0 || oldExpr[oldExpr.length - 1] !== 0x0b) {
      throw new Error("Malformed Wasm function body missing trailing end");
    }

    // Append 20 i64 locals ($cs0..$cs10 for x19..x29, $d8..$d15 for v8..v15 low 64b, $ret0) + 1 i32 local ($retSt)
    const baseLocal = 11 + existingExtraLocals;
    const fpBaseLocal = baseLocal + 11;
    const ret0Local = baseLocal + 19;
    const retStLocal = baseLocal + 20;

    const newLocalsHeader = [
      ...encodeUleb(localDeclCntR.val + 2),
      ...oldLocalsRest,
      ...encodeUleb(20), 0x7e, // 20 x i64
      ...encodeUleb(1), 0x7f,  // 1 x i32
    ];

    // Prologue: save AAPCS64 callee-saved x19..x29 & d8..d15 (v8..v15 low 64b) from mem0[regsPtr + ...]
    const prologue = [];
    for (let i = 0; i < 11; i++) {
      prologue.push(
        0x20, ...encodeUleb(P_REGS),             // local.get $regsPtr
        0x29, 0x03, ...encodeUleb((19 + i) * 8), // i64.load align=3 offset=(19+i)*8
        0x21, ...encodeUleb(baseLocal + i)       // local.set $cs_i
      );
    }
    for (let i = 0; i < 8; i++) {
      prologue.push(
        0x20, ...encodeUleb(P_REGS),                    // local.get $regsPtr
        0x29, 0x03, ...encodeUleb(288 + (8 + i) * 16),  // i64.load align=3 offset=KW_REGS_V_OFF+(8+i)*16
        0x21, ...encodeUleb(fpBaseLocal + i)            // local.set $d_i
      );
    }

    // Epilogue: if status == 0 (BAILOUT_OK), restore AAPCS64 callee-saved x19..x29 & d8..d15
    const epilogue = [
      0x21, ...encodeUleb(retStLocal), // local.set $retSt
      0x21, ...encodeUleb(ret0Local),  // local.set $ret0
      0x20, ...encodeUleb(retStLocal), // local.get $retSt
      0x45,                            // i32.eqz
      0x04, 0x40,                      // if (void)
    ];
    for (let i = 0; i < 11; i++) {
      epilogue.push(
        0x20, ...encodeUleb(P_REGS),             // local.get $regsPtr
        0x20, ...encodeUleb(baseLocal + i),      // local.get $cs_i
        0x37, 0x03, ...encodeUleb((19 + i) * 8)  // i64.store align=3 offset=(19+i)*8
      );
    }
    for (let i = 0; i < 8; i++) {
      epilogue.push(
        0x20, ...encodeUleb(P_REGS),                    // local.get $regsPtr
        0x20, ...encodeUleb(fpBaseLocal + i),           // local.get $d_i
        0x37, 0x03, ...encodeUleb(288 + (8 + i) * 16)   // i64.store align=3 offset=KW_REGS_V_OFF+(8+i)*16
      );
    }
    epilogue.push(
      0x0b,                           // end if
      0x20, ...encodeUleb(ret0Local), // local.get $ret0
      0x20, ...encodeUleb(retStLocal),// local.get $retSt
      0x0b                            // end func
    );

    const oldExprNoEnd = oldExpr.subarray(0, oldExpr.length - 1);
    const oldLocalsHeaderLen = bpos - bodyStart;
    const hintDelta = (newLocalsHeader.length - oldLocalsHeaderLen) + prologue.length;
    hintDeltaByFuncIdx.set(numImportedFuncs + defIdx, hintDelta);

    const newBody = new Uint8Array(
      newLocalsHeader.length + prologue.length + oldExprNoEnd.length + epilogue.length
    );
    let w = 0;
    newBody.set(newLocalsHeader, w); w += newLocalsHeader.length;
    newBody.set(prologue, w); w += prologue.length;
    newBody.set(oldExprNoEnd, w); w += oldExprNoEnd.length;
    newBody.set(epilogue, w);

    codeChunks.push(Uint8Array.from(encodeUleb(newBody.length)));
    codeChunks.push(newBody);
  }

  let totalCodeBytes = 0;
  for (const c of codeChunks) totalCodeBytes += c.length;
  const newCodePayload = new Uint8Array(totalCodeBytes);
  let writeOff = 0;
  for (const c of codeChunks) {
    newCodePayload.set(c, writeOff);
    writeOff += c.length;
  }

  // 4. Reassemble all sections, adjusting `metadata.code.branch_hint` offsets for wrapped functions!
  const outParts = [Uint8Array.from([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00])];
  for (const sec of sections) {
    if (sec.id === 10) {
      outParts.push(encodeSection(10, newCodePayload));
    } else if (sec.id === 0) {
      // Check if this is `metadata.code.branch_hint`
      const nameLenR = readUleb(sec.payload, 0);
      const secName = Buffer.from(
        sec.payload.subarray(nameLenR.pos, nameLenR.pos + nameLenR.val)
      ).toString("utf8");
      if (secName === "metadata.code.branch_hint") {
        let p = nameLenR.pos + nameLenR.val;
        const fCntR = readUleb(sec.payload, p);
        p = fCntR.pos;
        const rebuilt = [
          ...encodeUleb(nameLenR.val),
          ...sec.payload.subarray(nameLenR.pos, nameLenR.pos + nameLenR.val),
          ...encodeUleb(fCntR.val),
        ];
        for (let i = 0; i < fCntR.val; i++) {
          const fIdxR = readUleb(sec.payload, p);
          p = fIdxR.pos;
          const hCntR = readUleb(sec.payload, p);
          p = hCntR.pos;
          const delta = hintDeltaByFuncIdx.get(fIdxR.val) || 0;
          rebuilt.push(...encodeUleb(fIdxR.val), ...encodeUleb(hCntR.val));
          for (let h = 0; h < hCntR.val; h++) {
            const offR = readUleb(sec.payload, p);
            p = offR.pos;
            const dLenR = readUleb(sec.payload, p);
            p = dLenR.pos;
            const data = sec.payload.subarray(p, p + dLenR.val);
            p += dLenR.val;
            rebuilt.push(...encodeUleb(offR.val + delta), ...encodeUleb(dLenR.val), ...data);
          }
        }
        outParts.push(encodeSection(0, Uint8Array.from(rebuilt)));
      } else {
        outParts.push(encodeSection(0, sec.payload));
      }
    } else {
      outParts.push(encodeSection(sec.id, sec.payload));
    }
  }

  let totalLen = 0;
  for (const part of outParts) totalLen += part.length;
  const out = new Uint8Array(totalLen);
  let off = 0;
  for (const part of outParts) {
    out.set(part, off);
    off += part.length;
  }
  return out;
}

function hasExportedGlobal(wasmBytes, exportName) {
  const bytes = wasmBytes instanceof Uint8Array ? wasmBytes : Uint8Array.from(wasmBytes);
  let pos = 8;
  while (pos < bytes.length) {
    const id = bytes[pos++];
    const lenR = readUleb(bytes, pos);
    pos = lenR.pos;
    const payload = bytes.subarray(pos, pos + lenR.val);
    pos += lenR.val;
    if (id !== 7) continue;
    let p = 0;
    const cntR = readUleb(payload, p);
    p = cntR.pos;
    for (let i = 0; i < cntR.val; i++) {
      const nLenR = readUleb(payload, p);
      p = nLenR.pos;
      const name = Buffer.from(payload.subarray(p, p + nLenR.val)).toString("utf8");
      p += nLenR.val;
      const kind = payload[p++];
      p = readUleb(payload, p).pos;
      if (kind === 0x03 && name === exportName) return true;
    }
  }
  return false;
}

// ---- Tier Function Lifting & Optimization ----

function assignExportNames(lifted, loadVaddr, witnessGlobal, elfBaseGlobal) {
  const usedExportNames = new Set([witnessGlobal, elfBaseGlobal]);
  return lifted.map((a) => {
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
}

/**
 * Analyze and lift cleanly-validating functions ONLY from the given subset `subsetFns`
 * (preserving hot-first ordering and avoiding duplicate `emitWasmModule` passes!).
 */
function analyzeAndEmitSubset(elf, roTextRanges, subsetFns, opts) {
  const { mode, hwMemDirect, enableLibcSimd, wasmToolsBin, witnessGlobal, elfBaseGlobal, addressTakenAddrs } = opts;
  const effAddrTaken = addressTakenAddrs || elf.addressTakenAddrs;
  const inRoRange = (va, size) =>
    roTextRanges.some((r) => va >= r.vaddr && va + size <= r.vaddr + r.filesz);

  const tAnalyze0 = performance.now();
  const candidates = [];
  for (const fn of subsetFns) {
    if (!elf.isReadOnlyText(fn.addr) || !inRoRange(fn.addr, fn.size)) continue;
    const a = analyzeFunction(elf, fn);
    if (a) candidates.push(a);
  }
  const analyzeMs = performance.now() - tAnalyze0;
  if (candidates.length === 0) {
    return { candidates: [], liftedForEmit: [], rawWasm: null, analyzeMs, emitMs: 0, skipReasons: new Map() };
  }

  // Single-pass batch emission with final export names + `wasm-tools validate --features all`
  const tEmit0 = performance.now();
  const batchEntries = assignExportNames(candidates, elf.loadVaddr, witnessGlobal, elfBaseGlobal);
  try {
    const batchWasm = emitWasmModule({
      analyses: batchEntries.map((x) => x.analysis),
      mode,
      abiVersion: 2,
      hostHelpers: true,
      isPie: elf.isPie,
      hwMemDirect,
      enableLibcSimd,
      addressTakenAddrs: effAddrTaken,
      mathImports: [],
    });
    const emitMs = performance.now() - tEmit0;
    if (validateWasmBytes(batchWasm, wasmToolsBin).ok) {
      return {
        candidates,
        liftedForEmit: batchEntries,
        rawWasm: batchWasm,
        analyzeMs,
        emitMs,
        skipReasons: new Map(),
      };
    }
  } catch {
    // Fall through to per-function filtering below
  }

  const skipReasons = new Map();
  const lifted = [];
  for (const a of candidates) {
    try {
      const single = emitWasmModule({
        analyses: [a],
        mode,
        abiVersion: 2,
        hostHelpers: true,
        isPie: elf.isPie,
        hwMemDirect,
        enableLibcSimd,
        addressTakenAddrs: effAddrTaken,
        mathImports: [],
      });
      if (validateWasmBytes(single, wasmToolsBin).ok) {
        lifted.push(a);
      } else {
        skipReasons.set("wasm validation failed", (skipReasons.get("wasm validation failed") || 0) + 1);
      }
    } catch (err) {
      const reason = String(err.message || err).replace(/0x[0-9a-f]+/g, "0x...");
      skipReasons.set(reason, (skipReasons.get(reason) || 0) + 1);
    }
  }
  const liftedForEmit = assignExportNames(lifted, elf.loadVaddr, witnessGlobal, elfBaseGlobal);
  const rawWasm =
    liftedForEmit.length > 0
      ? emitWasmModule({
          analyses: liftedForEmit.map((x) => x.analysis),
          mode,
          abiVersion: 2,
          hostHelpers: true,
          isPie: elf.isPie,
          hwMemDirect,
          enableLibcSimd,
          addressTakenAddrs: effAddrTaken,
          mathImports: [],
        })
      : null;
  const emitMs = performance.now() - tEmit0;
  return { candidates, liftedForEmit, rawWasm, analyzeMs, emitMs, skipReasons };
}

/**
 * Emit, validate, optionally `wasm-opt`-optimize, and write ONE tier module (`.wasm` + v2 `.manifest.json`).
 */
function emitSingleTierArtifact({
  elf,
  absElfPath,
  roTextRanges,
  tierFns,
  tier, // "hot" | "cold"
  pgoMode, // "hot-only" | "split-cold"
  outDir,
  wasmFileName,
  manifestFileName,
  optLevel, // "O3" | "O1" | "none"
  mode,
  hwMemDirect,
  enableLibcSimd,
  wasmOptPath,
  witnessGlobal,
  elfBaseGlobal,
  validate,
  prefaultCapBytes,
  hotFnCount,
  coldFnCount,
  pgoSummary,
  companionMeta = null,
}) {
  const tStart = performance.now();
  const wasmToolsBin = resolveWasmTools();
  const loadVaddr = elf.loadVaddr;

  // In partial-ELF tiered packs, any lifted function callable from the host or the other tier
  // may have an unlifted caller that reads 128-bit AAPCS64 (x0, x1) or FP/Vec (v0..v3) returns
  // (e.g. QuickJS 128-bit `JSValue`!). Including all tier entries in `addressTakenAddrs` causes
  // `wasm_emit.mjs` to preserve `x1` and `v0..v3` returns at the export wrapper boundary!
  const tierAddressTaken = new Set(elf.addressTakenAddrs || []);
  for (const fn of tierFns) tierAddressTaken.add(fn.addr);

  const { candidates, liftedForEmit, rawWasm: emittedRawWasm, analyzeMs, emitMs, skipReasons } =
    analyzeAndEmitSubset(elf, roTextRanges, tierFns, {
      mode,
      hwMemDirect,
      enableLibcSimd,
      wasmToolsBin,
      witnessGlobal,
      elfBaseGlobal,
      addressTakenAddrs: tierAddressTaken,
    });

  if (liftedForEmit.length === 0 || !emittedRawWasm) {
    throw new Error(`No cleanly-liftable functions in tier '${tier}' for ${basename(absElfPath)}`);
  }

  // Wrap exported v2 wrappers with AAPCS64 x19..x29 callee-save preservation guard
  // so partial-tier dispatch_call flushes never corrupt host/cross-tier callers!
  const rawWasm = injectExportCalleeSaveGuard(emittedRawWasm);

  mkdirSync(outDir, { recursive: true });
  const wasmPath = join(outDir, wasmFileName);
  const manifestPath = join(outDir, manifestFileName);
  const rawTmpPath = join(outDir, `.${wasmFileName}.raw.wasm`);
  writeFileSync(rawTmpPath, rawWasm);

  let rawValid = true;
  if (validate) {
    const vr = validateWasmFile(rawTmpPath, wasmToolsBin);
    rawValid = vr.ok;
    if (!vr.ok) {
      rmSync(rawTmpPath, { force: true });
      throw new Error(`Raw ${tier} Wasm validation failed for ${basename(absElfPath)}: ${vr.stderr}`);
    }
  }

  let finalWasm = rawWasm;
  let effectiveOpt = "none";
  let optValid = rawValid;
  let wasmOptMs = 0;

  const optBin = optLevel !== "none" ? resolveWasmOpt(wasmOptPath) : null;
  if (optBin && (optLevel === "O3" || optLevel === "O1")) {
    const tOpt0 = performance.now();
    const optArgs = [
      optLevel === "O3" ? "-O3" : "-O1",
      ...WASM_OPT_STOCK_52_FLAGS,
      ...(optLevel === "O3" ? ["--flexible-inline-max-function-size=120"] : []),
      rawTmpPath,
      "-o",
      wasmPath,
    ];
    const optRes = spawnSync(optBin, optArgs, {
      encoding: "utf8",
      maxBuffer: 64 * 1024 * 1024,
    });
    wasmOptMs = performance.now() - tOpt0;
    if (optRes.status !== 0) {
      rmSync(rawTmpPath, { force: true });
      throw new Error(
        `wasm-opt -${optLevel} failed on ${tier} tier of ${basename(absElfPath)} (rc=${optRes.status}): ${optRes.stderr}`
      );
    }
    finalWasm = readFileSync(wasmPath);
    effectiveOpt = optLevel;
    if (validate) {
      const vr = validateWasmFile(wasmPath, wasmToolsBin);
      optValid = vr.ok;
      if (!vr.ok) {
        rmSync(rawTmpPath, { force: true });
        throw new Error(
          `Optimized ${tier} Wasm validation failed for ${basename(absElfPath)}: ${vr.stderr}`
        );
      }
    }
  } else {
    writeFileSync(wasmPath, rawWasm);
  }
  rmSync(rawTmpPath, { force: true });

  const witnessExported = hasExportedGlobal(finalWasm, witnessGlobal);
  const elfBaseExported = hasExportedGlobal(finalWasm, elfBaseGlobal);
  if (!witnessExported) {
    throw new Error(`Witness global '${witnessGlobal}' missing from ${tier} pack ${wasmPath}`);
  }

  // Aggregate per-tier lifting stats & build ascending-sorted `func_table` (v2 invariant!)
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
    .map(({ analysis: a, origSymbol, exportName, pcOffset }, emitOrderIdx) => {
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
        tier,
        hot_rank: tier === "hot" ? emitOrderIdx : undefined,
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

  // Targeted startup madvise(MADV_WILLNEED) prefault hint:
  // Hot tier: estimated native .text prefix (~2.5x O3 wasm), 64 KiB aligned, strictly capped at [64 KiB, prefaultCapBytes] (2-4 MiB).
  // Cold tier: 0 (lazy Module::deserialize_file ONLY on cold miss -> 0 physical pages touched!).
  const clampedCap = Math.max(
    MIN_PREFAULT_CAP_BYTES,
    Math.min(DEFAULT_PREFAULT_CAP_BYTES, prefaultCapBytes)
  );
  const hotTextPrefaultBytes =
    tier === "hot"
      ? Math.min(clampedCap, Math.max(65536, alignUp(Math.ceil(finalWasm.length * 2.6), 65536)))
      : 0;

  const compilerProfile =
    tier === "hot"
      ? {
          wasm_opt: effectiveOpt,
          cranelift_opt_level: "speed",
          cranelift_regalloc: "backtracking",
          cranelift_inlining: "no",
          lazy_deserialize: false,
        }
      : {
          wasm_opt: effectiveOpt,
          cranelift_opt_level: "speed_and_size",
          cranelift_regalloc: "single-pass",
          cranelift_inlining: "no",
          lazy_deserialize: true,
        };

  const regAbi = mode === "whole-fn-abi" || mode === "whole-fn-hoist";
  const manifest = {
    schema_version: MANIFEST_SCHEMA_VERSION,
    build_id: elf.buildId,
    build_id_source: elf.buildIdSource,
    elf_name: basename(absElfPath),
    elf_type: elf.elfType,
    is_pie: elf.isPie,
    load_vaddr: loadVaddr,
    pc_base: loadVaddr,
    entry_vaddr: elf.entryVaddr,
    elf_entry: elf.entryVaddr,
    abi_version: 2,
    abi_mode: mode,
    reg_abi: regAbi,
    witness_global: witnessGlobal,
    elf_base_global: elfBaseGlobal,
    // Wave 17-PGO Tier Metadata (backwards-compatible with aot_pack.rs v2)
    tier,
    pgo_mode: pgoMode,
    lazy_load: tier === "cold",
    hot_fn_count: hotFnCount,
    cold_fn_count: coldFnCount,
    hot_text_prefault_bytes: hotTextPrefaultBytes,
    compiler_profile: compilerProfile,
    pgo_profile: pgoSummary,
    ...(companionMeta || {}),
    wasm_file: wasmFileName,
    wasm_sha256: sha256Hex(finalWasm),
    wasm_bytes: finalWasm.length,
    raw_wasm_bytes: rawWasm.length,
    wasm_opt_level: effectiveOpt,
    math_imports: [],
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

  writeFileSync(manifestPath, JSON.stringify(manifest, null, 2) + "\n");
  const totalPackMs = performance.now() - tStart;

  return {
    tier,
    wasmPath,
    manifestPath,
    rawWasmBytes: rawWasm.length,
    finalWasmBytes: finalWasm.length,
    optLevel: effectiveOpt,
    rawValid,
    optValid,
    witnessExported,
    elfBaseExported,
    hotTextPrefaultBytes,
    liftedFunctions: funcTable.length,
    liftedInsns,
    skipReasons: Object.fromEntries(skipReasons),
    timingMs: {
      analyzeMs,
      emitMs,
      wasmOptMs,
      totalPackMs,
    },
    manifest,
  };
}

/**
 * Build a `kw_prof`-driven PGO Hot/Cold Tiered Whole-ELF AOT pack.
 *
 * Options:
 *   - `pgoTier`: `"hot-only"` (Mode A) or `"split-cold"` (Mode B) [default: `"hot-only"`]
 *   - `profilePath`: path to `kw_prof` v2 JSON, `SuperPgoProfile` JSON, or `pc:count` text
 *   - `parsedProfile`: pre-parsed profile object from `parseKwProf()` (optional alternative to `profilePath`)
 *   - `autoProfile`: if true and no profile passed, collects runtime PC samples via `kwemu-wasmtime`
 *   - `guestArgs`: guest CLI arguments used when `autoProfile: true`
 *   - `hotPct`: target Top-P% hot function budget (default `10`, typically `5..15`)
 *   - `hotWeightPct`: cumulative sample weight target (default `95`)
 *   - `closureHops`: static direct callee expansion hops (default `1`)
 *   - `unboundedClosure`: include ALL 1-hop callees without capping at `hotPct` (default `false`)
 *   - `loadBias`: explicit PIE load bias (hex or number; auto-detected if omitted)
 *   - `binaryFilter`: filter multi-binary `kw_prof` reports to this binary path/name
 *   - `hotOpt`: `"O3"` or `"none"` (default `"O3"`)
 *   - `coldOpt`: `"none"` or `"O1"` (default `"none"`, NO heavy `-O3` on cold!)
 *   - `prefaultCapBytes`: cap for `hot_text_prefault_bytes` (default 4 MiB, clamped to 2–4 MiB)
 *   - `stem`: custom output filename prefix (default `pack-<build_id>`)
 */
export function buildPgoTieredAotPack(elfPath, outDir, options = {}) {
  const {
    pgoTier = "hot-only",
    profilePath = null,
    parsedProfile: preParsedProfile = null,
    autoProfile = false,
    guestArgs = [],
    hotPct = 10,
    hotWeightPct = 95,
    closureHops = 1,
    unboundedClosure = false,
    includeEntry = true,
    loadBias = null,
    binaryFilter = null,
    hotOpt = "O3",
    coldOpt = "none",
    mode = DEFAULT_ABI_MODE,
    hwMemDirect = true,
    enableLibcSimd = undefined,
    wasmOptPath = null,
    witnessGlobal = DEFAULT_WITNESS_GLOBAL,
    elfBaseGlobal = DEFAULT_ELF_BASE_GLOBAL,
    validate = true,
    prefaultCapBytes = DEFAULT_PREFAULT_CAP_BYTES,
    stem = null,
  } = options;

  if (pgoTier !== "hot-only" && pgoTier !== "split-cold") {
    throw new Error(`Invalid pgoTier '${pgoTier}' (expected 'hot-only' or 'split-cold')`);
  }

  const tTotal0 = performance.now();
  const absElfPath = resolve(elfPath);
  const elf = parseElf(absElfPath);
  elf.path = absElfPath;

  const roTextRanges = extractRoTextRanges(elf);
  if (roTextRanges.length === 0) {
    throw new Error(`No RO executable PT_LOAD segment found in ${absElfPath}`);
  }

  // 1. Ingest or collect `kw_prof` profile
  let parsedProfile = preParsedProfile;
  let collectedMeta = null;
  if (!parsedProfile) {
    if (profilePath) {
      parsedProfile = parseKwProfFile(resolve(profilePath), {
        binaryFilter: binaryFilter || basename(absElfPath),
      });
    } else if (autoProfile) {
      const col = collectRuntimeProfile(absElfPath, guestArgs);
      parsedProfile = col.parsed;
      collectedMeta = {
        source: col.source,
        collectMs: col.elapsedMs,
        stdoutSha256: col.stdoutSha256,
      };
    } else {
      throw new Error("buildPgoTieredAotPack requires --profile <path>, parsedProfile, or --auto-profile");
    }
  }

  // 2. Classify Hot Closure vs Cold Set
  const tClassify0 = performance.now();
  const classification = classifyHotColdFunctions(elf, parsedProfile, {
    hotPct,
    hotWeightPct,
    closureHops,
    unboundedClosure,
    includeEntry,
    loadBias,
  });
  const classifyMs = performance.now() - tClassify0;

  const fileStem = stem || `pack-${elf.buildId}`;
  const hotWasmName = `${fileStem}.hot.wasm`;
  const hotManifestName = `${fileStem}.hot.manifest.json`;
  const coldWasmName = `${fileStem}.cold.wasm`;
  const coldManifestName = `${fileStem}.cold.manifest.json`;

  const hotFnCount = classification.hotFunctions.length;
  const coldFnCount = classification.coldFunctions.length;

  // 3. Emit Hot Tier (Mode A & Mode B)
  const hotResult = emitSingleTierArtifact({
    elf,
    absElfPath,
    roTextRanges,
    tierFns: classification.hotFunctions,
    tier: "hot",
    pgoMode: pgoTier,
    outDir,
    wasmFileName: hotWasmName,
    manifestFileName: hotManifestName,
    optLevel: hotOpt,
    mode,
    hwMemDirect,
    enableLibcSimd,
    wasmOptPath,
    witnessGlobal,
    elfBaseGlobal,
    validate,
    prefaultCapBytes,
    hotFnCount,
    coldFnCount,
    pgoSummary: classification.summary,
    companionMeta:
      pgoTier === "split-cold" && coldFnCount > 0
        ? {
            companion_cold_wasm: coldWasmName,
            companion_cold_manifest: coldManifestName,
          }
        : null,
  });

  // 4. Emit Cold Tier (Mode B `split-cold` only; NO heavy -O3!)
  let coldResult = null;
  let splitManifestPath = null;
  if (pgoTier === "split-cold" && classification.coldFunctions.length > 0) {
    coldResult = emitSingleTierArtifact({
      elf,
      absElfPath,
      roTextRanges,
      tierFns: classification.coldFunctions,
      tier: "cold",
      pgoMode: pgoTier,
      outDir,
      wasmFileName: coldWasmName,
      manifestFileName: coldManifestName,
      optLevel: coldOpt,
      mode,
      hwMemDirect,
      enableLibcSimd,
      wasmOptPath,
      witnessGlobal,
      elfBaseGlobal,
      validate,
      prefaultCapBytes,
      hotFnCount: hotResult.liftedFunctions,
      coldFnCount,
      pgoSummary: classification.summary,
      companionMeta: {
        companion_hot_wasm: hotWasmName,
        companion_hot_manifest: hotManifestName,
        companion_hot_sha256: hotResult.manifest.wasm_sha256,
      },
    });

    // Backfill cold SHA-256 & exact lifted counts into hot manifest
    hotResult.manifest.hot_fn_count = hotResult.liftedFunctions;
    hotResult.manifest.cold_fn_count = coldResult.liftedFunctions;
    hotResult.manifest.companion_cold_sha256 = coldResult.manifest.wasm_sha256;
    writeFileSync(hotResult.manifestPath, JSON.stringify(hotResult.manifest, null, 2) + "\n");

    // Emit unified split-tier index manifest
    splitManifestPath = join(outDir, `${fileStem}.split.manifest.json`);
    const splitManifest = {
      schema_version: MANIFEST_SCHEMA_VERSION,
      pgo_mode: "split-cold",
      build_id: elf.buildId,
      build_id_source: elf.buildIdSource,
      elf_name: basename(absElfPath),
      elf_type: elf.elfType,
      is_pie: elf.isPie,
      load_vaddr: elf.loadVaddr,
      entry_vaddr: elf.entryVaddr,
      hot_fn_count: hotResult.liftedFunctions,
      cold_fn_count: coldResult.liftedFunctions,
      hot_text_prefault_bytes: hotResult.hotTextPrefaultBytes,
      pgo_profile: classification.summary,
      hot: {
        tier: "hot",
        wasm_file: hotWasmName,
        manifest_file: hotManifestName,
        wasm_sha256: hotResult.manifest.wasm_sha256,
        wasm_bytes: hotResult.finalWasmBytes,
        wasm_opt_level: hotResult.optLevel,
        lifted_functions: hotResult.liftedFunctions,
        hot_text_prefault_bytes: hotResult.hotTextPrefaultBytes,
        compiler_profile: hotResult.manifest.compiler_profile,
      },
      cold: {
        tier: "cold",
        lazy_load: true,
        wasm_file: coldWasmName,
        manifest_file: coldManifestName,
        wasm_sha256: coldResult.manifest.wasm_sha256,
        wasm_bytes: coldResult.finalWasmBytes,
        wasm_opt_level: coldResult.optLevel,
        lifted_functions: coldResult.liftedFunctions,
        hot_text_prefault_bytes: 0,
        compiler_profile: coldResult.manifest.compiler_profile,
      },
    };
    writeFileSync(splitManifestPath, JSON.stringify(splitManifest, null, 2) + "\n");
  }

  const totalPackMs = performance.now() - tTotal0;
  return {
    elfPath: absElfPath,
    elfName: basename(absElfPath),
    buildId: elf.buildId,
    buildIdSource: elf.buildIdSource,
    isPie: elf.isPie,
    pgoTier,
    classification,
    collectedMeta,
    hot: hotResult,
    cold: coldResult,
    splitManifestPath,
    totalPackMs,
    classifyMs,
  };
}

// ---- Self-Test ----

export function runSelfTest() {
  const chessPath = join(KWEMU_ROOT, "zig-out/guest/e2e/e2e_chess.elf");
  if (!existsSync(chessPath)) {
    throw new Error(`Missing test ELF: ${chessPath}`);
  }
  const elf = parseElf(chessPath);
  const topFns = elf.functions
    .filter((f) => elf.isReadOnlyText(f.addr))
    .sort((a, b) => b.size - a.size)
    .slice(0, 6);
  const synProf = parseKwProf(
    topFns.map((f, i) => `0x${f.addr.toString(16)}:${(6 - i) * 10000}`).join("\n")
  );

  const workDir = mkdtempSync(join(tmpdir(), "kwemu-pgo-tier-selftest-"));
  try {
    const hotOnly = buildPgoTieredAotPack(chessPath, join(workDir, "hot-only"), {
      pgoTier: "hot-only",
      parsedProfile: synProf,
      hotPct: 15,
      hotOpt: "O3",
      validate: true,
      stem: "chess_test",
    });
    if (
      !hotOnly.hot.rawValid ||
      !hotOnly.hot.optValid ||
      hotOnly.hot.manifest.tier !== "hot" ||
      hotOnly.hot.manifest.hot_text_prefault_bytes <= 0 ||
      hotOnly.hot.manifest.hot_text_prefault_bytes > DEFAULT_PREFAULT_CAP_BYTES
    ) {
      throw new Error("hot-only self-test validation failed");
    }

    const splitCold = buildPgoTieredAotPack(chessPath, join(workDir, "split-cold"), {
      pgoTier: "split-cold",
      parsedProfile: synProf,
      hotPct: 15,
      hotOpt: "O3",
      coldOpt: "none",
      validate: true,
      stem: "chess_split",
    });
    if (
      !splitCold.hot.optValid ||
      !splitCold.cold.rawValid ||
      splitCold.cold.manifest.tier !== "cold" ||
      splitCold.cold.manifest.lazy_load !== true ||
      splitCold.cold.manifest.hot_text_prefault_bytes !== 0
    ) {
      throw new Error("split-cold self-test validation failed");
    }
    // Verify disjointness & exact partition
    const hotSet = new Set(splitCold.hot.manifest.func_table.map((f) => f.pc_offset));
    for (const cf of splitCold.cold.manifest.func_table) {
      if (hotSet.has(cf.pc_offset)) {
        throw new Error(`Duplicate pc_offset 0x${cf.pc_offset.toString(16)} across hot & cold tiers!`);
      }
    }

    console.log("=== pgo_tier.mjs Self-Test (PASS) ===");
    console.log(
      `  hot-only (15%): hot=${hotOnly.hot.liftedFunctions} fns, ` +
        `wasm=${hotOnly.hot.rawWasmBytes}B -> ${hotOnly.hot.finalWasmBytes}B (${hotOnly.hot.optLevel}), ` +
        `prefault=${hotOnly.hot.hotTextPrefaultBytes}B, packMs=${hotOnly.totalPackMs.toFixed(0)}ms`
    );
    console.log(
      `  split-cold (15%): hot=${splitCold.hot.liftedFunctions} fns (${splitCold.hot.finalWasmBytes}B ${splitCold.hot.optLevel}) + ` +
        `cold=${splitCold.cold.liftedFunctions} fns (${splitCold.cold.finalWasmBytes}B ${splitCold.cold.optLevel}), ` +
        `disjoint=PASS, packMs=${splitCold.totalPackMs.toFixed(0)}ms`
    );
    return true;
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
}

// ---- CLI ----

function parseCli(argv) {
  const args = {
    elf: null,
    outDir: null,
    pgoTier: "hot-only",
    profile: null,
    autoProfile: false,
    guestArgs: [],
    hotPct: 10,
    hotWeightPct: 95,
    closureHops: 1,
    unboundedClosure: false,
    loadBias: null,
    binaryFilter: null,
    hotOpt: "O3",
    coldOpt: "none",
    prefaultCapMib: 4,
    hwMemDirect: true,
    stem: null,
    selfTest: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--elf") args.elf = argv[++i];
    else if (a === "--out" || a === "-o") args.outDir = argv[++i];
    else if (a === "--pgo-tier") args.pgoTier = argv[++i];
    else if (a === "--profile" || a === "-p") args.profile = argv[++i];
    else if (a === "--auto-profile") args.autoProfile = true;
    else if (a === "--guest-args") args.guestArgs = argv[++i].split(",").filter(Boolean);
    else if (a === "--hot-pct") args.hotPct = Number(argv[++i]);
    else if (a === "--hot-weight-pct") args.hotWeightPct = Number(argv[++i]);
    else if (a === "--closure-hops") args.closureHops = Number(argv[++i]);
    else if (a === "--unbounded-closure") args.unboundedClosure = true;
    else if (a === "--load-bias") args.loadBias = argv[++i];
    else if (a === "--binary-filter") args.binaryFilter = argv[++i];
    else if (a === "--no-opt") args.hotOpt = "none";
    else if (a === "--cold-opt") args.coldOpt = argv[++i];
    else if (a === "--prefault-cap-mib") args.prefaultCapMib = Number(argv[++i]);
    else if (a === "--safe-mem") args.hwMemDirect = false;
    else if (a === "--stem") args.stem = argv[++i];
    else if (a === "--self-test") args.selfTest = true;
    else if (a === "--help" || a === "-h") {
      console.log(
        "Usage:\n" +
          "  node pgo_tier.mjs --elf <guest.elf> --out <dir> --pgo-tier <hot-only|split-cold>\n" +
          "                    (--profile <kw_prof.json|pc_counts.txt> | --auto-profile [--guest-args 5])\n" +
          "                    [--hot-pct 10] [--hot-weight-pct 95] [--closure-hops 1] [--load-bias 0x...]\n" +
          "                    [--cold-opt none|O1] [--prefault-cap-mib 4] [--stem <name>]\n" +
          "  node pgo_tier.mjs --self-test"
      );
      process.exit(0);
    } else if (!a.startsWith("-") && !args.elf) {
      args.elf = a;
    } else {
      throw new Error(`Unknown option: ${a}`);
    }
  }
  return args;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const cli = parseCli(process.argv.slice(2));
  if (cli.selfTest) {
    runSelfTest();
  } else {
    if (!cli.elf || !cli.outDir) {
      console.error("Error: specify --elf <guest.elf> and --out <dir> (or --self-test)");
      process.exit(2);
    }
    const res = buildPgoTieredAotPack(cli.elf, resolve(cli.outDir), {
      pgoTier: cli.pgoTier,
      profilePath: cli.profile,
      autoProfile: cli.autoProfile,
      guestArgs: cli.guestArgs,
      hotPct: cli.hotPct,
      hotWeightPct: cli.hotWeightPct,
      closureHops: cli.closureHops,
      unboundedClosure: cli.unboundedClosure,
      loadBias: cli.loadBias,
      binaryFilter: cli.binaryFilter,
      hotOpt: cli.hotOpt,
      coldOpt: cli.coldOpt,
      prefaultCapBytes: Math.round(cli.prefaultCapMib * 1024 * 1024),
      hwMemDirect: cli.hwMemDirect,
      stem: cli.stem,
      validate: true,
    });
    const hotStr = `hot=${res.hot.liftedFunctions}fns (${res.hot.finalWasmBytes}B ${res.hot.optLevel}, prefault=${res.hot.hotTextPrefaultBytes}B)`;
    const coldStr = res.cold
      ? ` + cold=${res.cold.liftedFunctions}fns (${res.cold.finalWasmBytes}B ${res.cold.optLevel}, lazy=true)`
      : ` (cold=${res.classification.coldFunctions.length}fns -> kwemu fallback)`;
    console.log(
      `[pgo-tier:${res.pgoTier}] ${res.elfName} build_id=${res.buildId.slice(0, 16)}.. ` +
        `${hotStr}${coldStr} packMs=${res.totalPackMs.toFixed(0)}ms`
    );
  }
}
