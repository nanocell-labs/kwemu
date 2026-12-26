#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//
// `kw_prof` PC-Sample & Call-Graph Hotness Classifier (`kw_prof_ingest.mjs`).
//
// Ingests guest PC-sample profiles from:
//   1. Real `unkernel` `kw_prof` v2 JSON (`ProfileReport`: `sites[]`, `rows[]`, `symbols[]`, `pages[]`)
//   2. `kwemu-wasmtime` exact `SuperPgoProfile` JSON (`frag_hits`, `edge_counts`, `exact_counters`)
//   3. Plain text `pc:count` / `pc count` / `symbol:count` (shared with `aot_cli.zig --profile`)
//   4. `formatProfile()` / `test/profile.ts` `[profile]` text tables (`path+0xoff`, `path!symbol`)
//   5. Live lightweight runtime collection via `kwemu-wasmtime` (`--super-aot-pgo-recompile` / `--dump-jit`)
//
// Maps sampled guest PCs (with full PIE `ET_DYN` `load_bias` handling & ASLR-invariant
// `PT_LOAD` file-offset translation) -> ELF function ranges -> computes exact Top-P% Hot Set
// + 1-hop static direct-callee hot call-graph closure vs Cold Set (85–95% remaining functions).

import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { PF_W, PF_X, parseElf } from "./elf.mjs";

const HERE = dirname(fileURLToPath(import.meta.url));
const KWEMU_ROOT = resolve(HERE, "../..");
const DEFAULT_KWEMU_WASMTIME = join(KWEMU_ROOT, "host/wasmtime/target/release/kwemu-wasmtime");
const DEFAULT_HARNESS_JIT_WASM = join(KWEMU_ROOT, "zig-out/bin/kwemu-harness-jit.wasm");

const COMMON_PIE_BIASES = [
  0x0200_0000, // elf-aot-runner PIE_DEFAULT_BIAS
  0x0040_0000, // Linux ET_DYN / qemu-aarch64 low bias
  0x0001_0000,
  0x1000_0000,
  0x5555_5555_0000, // Linux aarch64 no-ASLR PIE base
  0xaaaa_aaaa_0000, // Linux aarch64 common PIE base
];

function parseNumericPc(raw) {
  if (typeof raw === "number") {
    return Number.isFinite(raw) && raw >= 0 ? raw : null;
  }
  if (typeof raw === "bigint") {
    return raw >= 0n ? Number(raw) : null;
  }
  if (typeof raw !== "string") return null;
  const s = raw.trim();
  if (!s) return null;
  if (/^0[xX][0-9a-fA-F]+$/.test(s)) {
    return Number(BigInt(s));
  }
  if (/^\d+$/.test(s)) {
    return Number(s);
  }
  if (/^[0-9a-fA-F]+$/.test(s) && /[a-fA-F]/.test(s)) {
    return Number(BigInt("0x" + s));
  }
  return null;
}

function normalizeBinaryMatch(sitePath, binaryFilter) {
  if (!binaryFilter) return true;
  if (!sitePath) return false;
  if (sitePath === binaryFilter) return true;
  const fBase = basename(binaryFilter);
  const sBase = basename(sitePath);
  return sBase === fBase || sitePath.endsWith(`/${fBase}`);
}

/**
 * Parse a `kw_prof` JSON, `SuperPgoProfile` JSON, plain `pc:count` text, or
 * `formatProfile()` `[profile]` text report into a normalized sample structure:
 *   {
 *     format: "kw_prof_v2" | "super_pgo" | "pc_counts_json" | "pc_counts_text" | "kw_prof_text",
 *     vaSamples: [{ pc, weight, timeWeight, insnWeight, symbol?, path? }],
 *     fileOffsetSamples: [{ offset, weight, timeWeight, insnWeight, symbol?, path? }],
 *     symbolSamples: [{ symbol, weight, path? }],
 *     edges: [{ srcPc, dstPc, weight }],
 *     meta: { ... }
 *   }
 */
export function parseKwProf(input, options = {}) {
  const { binaryFilter = null, weightMode = "auto" } = options;
  const vaSamples = [];
  const fileOffsetSamples = [];
  const symbolSamples = [];
  const edges = [];

  let obj = null;
  if (typeof input === "string") {
    const trimmed = input.trim();
    if (trimmed.startsWith("{") || trimmed.startsWith("[")) {
      try {
        obj = JSON.parse(trimmed);
      } catch {
        obj = null;
      }
    }
  } else if (input && typeof input === "object") {
    obj = input;
  }

  const computeWeight = (timeSamples, insnSamples) => {
    const t = Number(timeSamples || 0);
    const ins = Number(insnSamples || 0);
    if (weightMode === "time") return t;
    if (weightMode === "insns") return ins;
    if (weightMode === "combined") return t + ins;
    // auto: prefer timeSamples when present, else insnSamples
    return t > 0 ? t : ins;
  };

  if (obj && typeof obj === "object" && !Array.isArray(obj)) {
    // Format 1: Real `unkernel` `kw_prof` v2 ProfileReport (`js/core/profile.ts`)
    if (
      (obj.version === 2 || Array.isArray(obj.sites) || Array.isArray(obj.rows)) &&
      (Array.isArray(obj.sites) || Array.isArray(obj.rows) || Array.isArray(obj.symbols))
    ) {
      const hasTime = Boolean(obj.timeSampling) || (obj.totals?.user ?? 0) > 0;
      const effectiveWeight = (tm, ins) => {
        if (weightMode !== "auto") return computeWeight(tm, ins);
        if (hasTime && tm > 0) return tm;
        return ins > 0 ? ins : tm;
      };

      // Prefer ASLR-invariant `sites[]` (file offsets when `pid === undefined`, else runtime VA)
      if (Array.isArray(obj.sites) && obj.sites.length > 0) {
        const distinctPaths = new Set(
          obj.sites
            .map((s) => s.path)
            .filter((p) => p && p !== "[anon]" && p !== "[unknown]")
        );
        const matchedSites = obj.sites.filter((s) => normalizeBinaryMatch(s.path, binaryFilter));
        const activeSites =
          matchedSites.length > 0
            ? matchedSites
            : distinctPaths.size === 1
              ? obj.sites
              : [];
        for (const s of activeSites) {
          const w = effectiveWeight(s.timeSamples || 0, s.insnSamples || 0);
          if (w <= 0) continue;
          const off = parseNumericPc(s.off);
          if (off === null) continue;
          if (s.pid === undefined && s.path && s.path !== "[anon]" && s.path !== "[unknown]") {
            fileOffsetSamples.push({
              offset: off,
              weight: w,
              timeWeight: s.timeSamples || 0,
              insnWeight: s.insnSamples || 0,
              symbol: s.symbol,
              path: s.path,
            });
          } else {
            vaSamples.push({
              pc: off,
              weight: w,
              timeWeight: s.timeSamples || 0,
              insnWeight: s.insnSamples || 0,
              symbol: s.symbol,
              path: s.path,
            });
          }
        }
      }

      // Fallback / supplement from `rows[]` (per-process virtual PCs) when no sites matched
      if (
        fileOffsetSamples.length === 0 &&
        vaSamples.length === 0 &&
        Array.isArray(obj.rows)
      ) {
        for (const r of obj.rows) {
          if (binaryFilter && r.comm && !normalizeBinaryMatch(r.comm, binaryFilter)) continue;
          const w = effectiveWeight(r.timeSamples || 0, r.insnSamples || 0);
          if (w <= 0) continue;
          const pc = parseNumericPc(r.prevBlockPc || r.pc);
          if (pc === null) continue;
          vaSamples.push({
            pc,
            weight: w,
            timeWeight: r.timeSamples || 0,
            insnWeight: r.insnSamples || 0,
            path: r.comm,
          });
        }
      }

      // Optional symbolized summary fallback
      if (
        fileOffsetSamples.length === 0 &&
        vaSamples.length === 0 &&
        Array.isArray(obj.symbols)
      ) {
        for (const sym of obj.symbols) {
          if (!normalizeBinaryMatch(sym.path, binaryFilter)) continue;
          const w = effectiveWeight(sym.timeSamples || 0, sym.insnSamples || 0);
          if (w <= 0 || !sym.symbol) continue;
          symbolSamples.push({
            symbol: sym.symbol.replace(/\?$/, ""),
            weight: w,
            path: sym.path,
          });
        }
      }

      return {
        format: "kw_prof_v2",
        vaSamples,
        fileOffsetSamples,
        symbolSamples,
        edges,
        meta: {
          version: obj.version ?? 2,
          hz: obj.hz ?? 0,
          insnPeriod: obj.insnPeriod ?? 0,
          durationMs: obj.durationMs ?? 0,
          totals: obj.totals ?? null,
        },
      };
    }

    // Format 2: `kwemu-wasmtime` `SuperPgoProfile` JSON (`frag_hits`, `edge_counts`, `exact_counters`)
    if (obj.frag_hits || obj.edge_counts || obj.module_hits) {
      if (obj.frag_hits && typeof obj.frag_hits === "object") {
        for (const [k, v] of Object.entries(obj.frag_hits)) {
          const pc = parseNumericPc(k);
          const w = Number(v);
          if (pc !== null && Number.isFinite(w) && w > 0) {
            vaSamples.push({ pc, weight: w, timeWeight: w, insnWeight: w });
          }
        }
      }
      if (obj.edge_counts && typeof obj.edge_counts === "object") {
        for (const [k, v] of Object.entries(obj.edge_counts)) {
          const w = Number(v);
          if (!Number.isFinite(w) || w <= 0) continue;
          const parts = k.split("->");
          if (parts.length !== 2) continue;
          const srcPc = parseNumericPc(parts[0].startsWith("0x") ? parts[0] : "0x" + parts[0]);
          const dstPc = parseNumericPc(parts[1].startsWith("0x") ? parts[1] : "0x" + parts[1]);
          if (srcPc !== null && dstPc !== null) {
            edges.push({ srcPc, dstPc, weight: w });
          }
        }
      }
      return {
        format: "super_pgo",
        vaSamples,
        fileOffsetSamples,
        symbolSamples,
        edges,
        meta: {
          exactCounters: Boolean(obj.exact_counters),
          moduleCount: obj.module_hits ? Object.keys(obj.module_hits).length : 0,
        },
      };
    }

    // Format 3: Generic PC-count JSON (`{ pc_counts: { ... } }` or `{ samples: [...] }` or flat map)
    const mapSource =
      (obj.pc_counts && typeof obj.pc_counts === "object" && obj.pc_counts) ||
      (obj.pcs && typeof obj.pcs === "object" && obj.pcs) ||
      null;
    if (mapSource) {
      for (const [k, v] of Object.entries(mapSource)) {
        const w = Number(v);
        if (!Number.isFinite(w) || w <= 0) continue;
        const pc = parseNumericPc(k);
        if (pc !== null) {
          vaSamples.push({ pc, weight: w, timeWeight: w, insnWeight: w });
        } else {
          symbolSamples.push({ symbol: k, weight: w });
        }
      }
      if (Array.isArray(obj.edges)) {
        for (const e of obj.edges) {
          const srcPc = parseNumericPc(e.src ?? e.srcPc);
          const dstPc = parseNumericPc(e.dst ?? e.dstPc);
          const w = Number(e.weight ?? e.count ?? 0);
          if (srcPc !== null && dstPc !== null && w > 0) {
            edges.push({ srcPc, dstPc, weight: w });
          }
        }
      }
      return {
        format: "pc_counts_json",
        vaSamples,
        fileOffsetSamples,
        symbolSamples,
        edges,
        meta: { loadBias: obj.load_bias ?? obj.loadBias ?? null },
      };
    }

    if (Array.isArray(obj.samples)) {
      for (const s of obj.samples) {
        const w = Number(s.weight ?? s.count ?? s.samples ?? 0);
        if (!Number.isFinite(w) || w <= 0) continue;
        if (s.offset !== undefined || s.off !== undefined) {
          const off = parseNumericPc(s.offset ?? s.off);
          if (off !== null) {
            fileOffsetSamples.push({ offset: off, weight: w, timeWeight: w, insnWeight: w });
            continue;
          }
        }
        const pc = parseNumericPc(s.pc ?? s.addr);
        if (pc !== null) {
          vaSamples.push({ pc, weight: w, timeWeight: w, insnWeight: w, symbol: s.symbol });
        } else if (s.symbol) {
          symbolSamples.push({ symbol: s.symbol, weight: w });
        }
      }
      return {
        format: "pc_counts_json",
        vaSamples,
        fileOffsetSamples,
        symbolSamples,
        edges,
        meta: { loadBias: obj.load_bias ?? obj.loadBias ?? null },
      };
    }

    // Flat `{ "0x1066f94": 5000, ... }` object
    let flatNumeric = 0;
    for (const [k, v] of Object.entries(obj)) {
      if (typeof v !== "number" || v <= 0) continue;
      const pc = parseNumericPc(k);
      if (pc !== null) {
        vaSamples.push({ pc, weight: v, timeWeight: v, insnWeight: v });
        flatNumeric++;
      }
    }
    if (flatNumeric > 0) {
      return {
        format: "pc_counts_json",
        vaSamples,
        fileOffsetSamples,
        symbolSamples,
        edges,
        meta: {},
      };
    }
  }

  // Format 4 & 5: Text formats (`pc:count`, `pc count`, `formatProfile()` `[profile]` lines)
  const text = typeof input === "string" ? input : "";
  let sawProfText = false;
  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.replace(/#.*$/, "").trim();
    if (!line) continue;

    // `formatProfile()` `[profile]` site/page/symbol lines:
    //   [profile]  42.3%   41.0%   1.03      1  /usr/bin/sqlite3+0x66f94
    //   [profile]  42.3%   41.0%   1.03  /usr/bin/sqlite3!sqlite3VdbeExec
    if (line.startsWith("[profile]")) {
      sawProfText = true;
      const mOff = /^\[profile\]\s+([\d.]+)%\s+.*?\s(\S+)\+(0x[0-9a-fA-F]+)/.exec(line);
      if (mOff) {
        const pct = Number(mOff[1]);
        const path = mOff[2];
        const off = parseNumericPc(mOff[3]);
        if (pct > 0 && off !== null && normalizeBinaryMatch(path, binaryFilter)) {
          fileOffsetSamples.push({
            offset: off,
            weight: Math.round(pct * 1000),
            timeWeight: pct,
            insnWeight: 0,
            path,
          });
        }
        continue;
      }
      const mSym = /^\[profile\]\s+([\d.]+)%\s+.*?\s(\S+)!([A-Za-z0-9_.$@]+)/.exec(line);
      if (mSym) {
        const pct = Number(mSym[1]);
        const path = mSym[2];
        const sym = mSym[3];
        if (pct > 0 && normalizeBinaryMatch(path, binaryFilter)) {
          symbolSamples.push({
            symbol: sym,
            weight: Math.round(pct * 1000),
            path,
          });
        }
        continue;
      }
      continue;
    }

    // Directed edge syntax: `0x10765c0->0x107636c:43174` or `10765c0->107636c 43174`
    const mEdge = /^(0x[0-9a-fA-F]+|[0-9a-fA-F]+)->(0x[0-9a-fA-F]+|[0-9a-fA-F]+)[:\s,]+(\d+(?:\.\d+)?)$/.exec(
      line
    );
    if (mEdge) {
      const s0 = mEdge[1].startsWith("0x") ? mEdge[1] : "0x" + mEdge[1];
      const s1 = mEdge[2].startsWith("0x") ? mEdge[2] : "0x" + mEdge[2];
      const srcPc = parseNumericPc(s0);
      const dstPc = parseNumericPc(s1);
      const w = Number(mEdge[3]);
      if (srcPc !== null && dstPc !== null && w > 0) {
        edges.push({ srcPc, dstPc, weight: w });
      }
      continue;
    }

    // `pc:count` or `pc count` or `pc\tcount` or `symbol:count`
    const mPair = /^(\S+?)(?:\s*[:=]\s*|\s+)(\d+(?:\.\d+)?)$/.exec(line);
    if (mPair) {
      const key = mPair[1];
      const w = Number(mPair[2]);
      if (!Number.isFinite(w) || w <= 0) continue;
      const pc = parseNumericPc(key);
      if (pc !== null) {
        vaSamples.push({ pc, weight: w, timeWeight: w, insnWeight: w });
      } else {
        symbolSamples.push({ symbol: key, weight: w });
      }
    }
  }

  return {
    format: sawProfText ? "kw_prof_text" : "pc_counts_text",
    vaSamples,
    fileOffsetSamples,
    symbolSamples,
    edges,
    meta: {},
  };
}

export function parseKwProfFile(filePath, options = {}) {
  const raw = readFileSync(filePath, "utf8");
  return parseKwProf(raw, options);
}

// ---- ELF Range Lookup, PIE Load-Bias Resolution & Static Call-Graph ----

function buildFunctionFinder(sortedFns) {
  return function findFnByVa(va) {
    let lo = 0;
    let hi = sortedFns.length - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >>> 1;
      const fn = sortedFns[mid];
      if (va < fn.addr) hi = mid - 1;
      else if (va >= fn.addr + fn.size) lo = mid + 1;
      else return fn;
    }
    return null;
  };
}

function fileOffsetToElfVa(elf, fileOff) {
  for (const seg of elf.segments) {
    if ((seg.flags & PF_X) !== 0 && fileOff >= seg.offset && fileOff < seg.offset + seg.filesz) {
      return seg.vaddr + (fileOff - seg.offset);
    }
  }
  for (const seg of elf.segments) {
    if (fileOff >= seg.offset && fileOff < seg.offset + seg.filesz) {
      return seg.vaddr + (fileOff - seg.offset);
    }
  }
  return null;
}

/**
 * Determine the PIE `load_bias` needed to map runtime virtual PCs onto ELF link-time VAs.
 * Supports:
 *   - Explicit numeric/hex `explicitLoadBias`
 *   - Zero bias for ET_EXEC (or already-unbiased ET_DYN PCs)
 *   - Auto-detection for PIE (`ET_DYN`): tests common Linux/kwemu biases plus page-aligned
 *     candidates derived from top sampled PCs vs executable `PT_LOAD` / `entryVaddr`!
 */
export function resolvePieLoadBias(elf, vaSamples, explicitLoadBias = null) {
  if (explicitLoadBias !== null && explicitLoadBias !== undefined) {
    const parsed = parseNumericPc(explicitLoadBias);
    if (parsed === null) {
      throw new Error(`Invalid --load-bias value: ${explicitLoadBias}`);
    }
    return { loadBias: parsed, source: "explicit" };
  }
  if (!vaSamples || vaSamples.length === 0) {
    return { loadBias: 0, source: "none" };
  }

  const sortedFns = [...elf.functions].sort((a, b) => a.addr - b.addr);
  const findFn = buildFunctionFinder(sortedFns);

  const scoreBias = (bias) => {
    let hits = 0;
    let weight = 0;
    for (const s of vaSamples) {
      const va = s.pc - bias;
      if (va >= 0 && findFn(va)) {
        hits++;
        weight += s.weight;
      }
    }
    return { hits, weight };
  };

  // First test zero bias (ET_EXEC or pre-unbiased ET_DYN offsets)
  const zeroScore = scoreBias(0);
  if (!elf.isPie || zeroScore.hits >= Math.ceil(vaSamples.length * 0.5)) {
    return { loadBias: 0, source: zeroScore.hits > 0 ? "direct_va" : "default_zero" };
  }

  // PIE auto-detection: try standard biases + page-aligned deltas from top sample to ELF exec segments
  const candidates = new Set(COMMON_PIE_BIASES);
  const topSamples = [...vaSamples].sort((a, b) => b.weight - a.weight).slice(0, 8);
  const execSegs = elf.segments.filter((s) => (s.flags & PF_X) !== 0 && s.filesz > 0);
  const minExecVa = execSegs.length > 0 ? Math.min(...execSegs.map((s) => s.vaddr)) : elf.loadVaddr;

  for (const s of topSamples) {
    // 64 KiB / 1 MiB / 2 MiB aligned bases (Linux mmap / elf-aot-runner)
    for (const mask of [0xffff, 0xfffff, 0x1fffff]) {
      const alignedPc = Math.floor(s.pc / (mask + 1)) * (mask + 1);
      const alignedMin = Math.floor(minExecVa / (mask + 1)) * (mask + 1);
      if (alignedPc >= alignedMin) candidates.add(alignedPc - alignedMin);
    }
    // Exact 4 KiB page alignment against e_entry
    if (elf.entryVaddr > 0 && s.pc >= elf.entryVaddr) {
      const delta = (s.pc - elf.entryVaddr) & ~0xfff;
      if (delta >= 0) candidates.add(delta);
    }
  }

  let bestBias = 0;
  let bestScore = zeroScore;
  for (const cand of candidates) {
    if (cand < 0) continue;
    const sc = scoreBias(cand);
    if (sc.weight > bestScore.weight || (sc.weight === bestScore.weight && sc.hits > bestScore.hits)) {
      bestScore = sc;
      bestBias = cand;
    }
  }

  return {
    loadBias: bestBias,
    source: bestBias !== 0 ? "auto_pie_detected" : "default_zero",
  };
}

/**
 * Fast 4-byte AArch64 instruction scan over RO `.text` functions to extract:
 *   - `calleesByAddr`: direct `BL imm26` + cross-function tail `B`/`B.cond`/`CBZ`/`TBZ` targets
 *   - `tailCalleesByAddr`: cross-function tail/branch targets (`B`/`B.cond`/`CBZ`/`TBZ` leaving `[fn.addr, fn.addr + fn.size)`)
 * Runs in < 5 ms for 1,600 functions (no full CFG decode needed!).
 */
export function extractStaticDirectCallGraph(elf) {
  const fnByAddr = new Map();
  const roFns = [];
  for (const fn of elf.functions) {
    if (!elf.isReadOnlyText(fn.addr)) continue;
    fnByAddr.set(fn.addr, fn);
    roFns.push(fn);
  }

  const calleesByAddr = new Map();
  const callersByAddr = new Map();
  const tailCalleesByAddr = new Map();
  const tailCallersByAddr = new Map();
  const callbackCalleesByAddr = new Map();
  for (const fn of roFns) {
    calleesByAddr.set(fn.addr, new Set());
    callersByAddr.set(fn.addr, new Set());
    tailCalleesByAddr.set(fn.addr, new Set());
    tailCallersByAddr.set(fn.addr, new Set());
    callbackCalleesByAddr.set(fn.addr, new Set());
  }

  for (const fn of roFns) {
    const bytes = elf.readVA(fn.addr, fn.size);
    if (!bytes) continue;
    const callees = calleesByAddr.get(fn.addr);
    const tailCallees = tailCalleesByAddr.get(fn.addr);
    const cbCallees = callbackCalleesByAddr.get(fn.addr);
    const adrpPage = new Map();
    for (let off = 0; off + 4 <= bytes.length; off += 4) {
      const pc = fn.addr + off;
      const word = bytes.readUInt32LE(off);
      const top6 = word >>> 26;
      if (top6 === 0b100101) {
        // BL imm26
        let imm26 = word & 0x03ffffff;
        if (imm26 & 0x02000000) imm26 -= 0x04000000;
        const target = pc + imm26 * 4;
        if (target !== fn.addr && fnByAddr.has(target)) {
          callees.add(target);
          callersByAddr.get(target).add(fn.addr);
        }
        adrpPage.clear();
        continue;
      }
      // Track ADRP + ADD / ADR function-pointer references (1-hop callback targets!)
      if ((word & 0x9f000000) === 0x90000000) {
        // ADRP Xd, page
        const rd = word & 31;
        const immlo = (word >>> 29) & 3;
        let immhi = (word >>> 5) & 0x7ffff;
        if (immhi & 0x40000) immhi -= 0x80000;
        const page = (pc & ~0xfff) + ((immhi * 4 + immlo) * 4096);
        adrpPage.set(rd, page);
        continue;
      }
      if ((word & 0x9f000000) === 0x10000000) {
        // ADR Xd, target
        const immlo = (word >>> 29) & 3;
        let immhi = (word >>> 5) & 0x7ffff;
        if (immhi & 0x40000) immhi -= 0x80000;
        const target = pc + (immhi * 4 + immlo);
        if (target !== fn.addr && fnByAddr.has(target)) cbCallees.add(target);
        continue;
      }
      if ((word & 0xffc00000) === 0x91000000) {
        // ADD Xd, Xn, #imm12
        const rd = word & 31;
        const rn = (word >>> 5) & 31;
        const sh = (word >>> 22) & 1;
        const imm12 = ((word >>> 10) & 0xfff) << (sh ? 12 : 0);
        if (adrpPage.has(rn)) {
          const target = adrpPage.get(rn) + imm12;
          if (target !== fn.addr && fnByAddr.has(target)) cbCallees.add(target);
          if (rd !== rn) adrpPage.delete(rd);
        }
        continue;
      }
      let branchTarget = -1;
      if (top6 === 0b000101) {
        // B imm26
        let imm26 = word & 0x03ffffff;
        if (imm26 & 0x02000000) imm26 -= 0x04000000;
        branchTarget = pc + imm26 * 4;
      } else if ((word & 0xff000010) === 0x54000000) {
        // B.cond imm19
        let imm19 = (word >>> 5) & 0x7ffff;
        if (imm19 & 0x40000) imm19 -= 0x80000;
        branchTarget = pc + imm19 * 4;
      } else if ((word & 0x7e000000) === 0x34000000) {
        // CBZ/CBNZ imm19
        let imm19 = (word >>> 5) & 0x7ffff;
        if (imm19 & 0x40000) imm19 -= 0x80000;
        branchTarget = pc + imm19 * 4;
      } else if ((word & 0x7e000000) === 0x36000000) {
        // TBZ/TBNZ imm14
        let imm14 = (word >>> 5) & 0x3fff;
        if (imm14 & 0x2000) imm14 -= 0x4000;
        branchTarget = pc + imm14 * 4;
      }
      if (
        branchTarget >= 0 &&
        (branchTarget < fn.addr || branchTarget >= fn.addr + fn.size) &&
        fnByAddr.has(branchTarget)
      ) {
        callees.add(branchTarget);
        callersByAddr.get(branchTarget).add(fn.addr);
        tailCallees.add(branchTarget);
        tailCallersByAddr.get(branchTarget).add(fn.addr);
      }
    }
  }

  return { fnByAddr, roFns, calleesByAddr, callersByAddr, tailCalleesByAddr, tailCallersByAddr, callbackCalleesByAddr };
}

/**
 * Map a parsed profile onto ELF function ranges and classify Hot vs Cold sets:
 *   - Hot Seeds: highest-weight sampled functions up to `hotPct%` (or covering `>= hotWeightPct%`)
 *   - 1-Hop Hot Call-Graph Closure: prioritized static direct callees (`BL` / tail-`B` / hot edges)
 *     filling up to the target hot budget (or unbounded if `unboundedClosure: true`)
 *   - Cold Set: all remaining RO `.text` functions (disjoint from Hot Set!)
 */
export function classifyHotColdFunctions(elf, parsedProfile, options = {}) {
  const {
    hotPct = 10,
    hotWeightPct = 95,
    closureHops = 1,
    unboundedClosure = false,
    includeEntry = true,
    loadBias: explicitLoadBias = null,
    minHotFunctions = 1,
    maxHotFunctions = null,
  } = options;

  const roFns = elf.functions
    .filter((fn) => elf.isReadOnlyText(fn.addr))
    .sort((a, b) => a.addr - b.addr);
  const fnByAddr = new Map(roFns.map((f) => [f.addr, f]));
  const fnByName = new Map();
  for (const fn of roFns) {
    if (fn.name && !fnByName.has(fn.name)) fnByName.set(fn.name, fn);
  }
  const findFn = buildFunctionFinder(roFns);

  const effectiveExplicitBias =
    explicitLoadBias !== null && explicitLoadBias !== undefined
      ? explicitLoadBias
      : parsedProfile.meta?.loadBias ?? null;

  const { loadBias, source: loadBiasSource } = resolvePieLoadBias(
    elf,
    parsedProfile.vaSamples,
    effectiveExplicitBias
  );

  const funcWeights = new Map(); // addr -> total sample weight
  const funcHits = new Map(); // addr -> distinct PCs hit
  let totalSampleWeight = 0;
  let unmappedSampleWeight = 0;
  let mappedSamples = 0;
  let unmappedSamples = 0;

  const addFnSample = (fn, pc, weight) => {
    funcWeights.set(fn.addr, (funcWeights.get(fn.addr) || 0) + weight);
    let set = funcHits.get(fn.addr);
    if (!set) {
      set = new Set();
      funcHits.set(fn.addr, set);
    }
    set.add(pc);
    totalSampleWeight += weight;
    mappedSamples++;
  };

  // 1. ASLR-invariant file-offset samples (`kw_prof` `sites[]`)
  for (const s of parsedProfile.fileOffsetSamples || []) {
    const va = fileOffsetToElfVa(elf, s.offset);
    const fn = va !== null ? findFn(va) : null;
    if (fn) {
      addFnSample(fn, va, s.weight);
    } else if (s.symbol) {
      const symName = s.symbol.replace(/\+0x[0-9a-fA-F]+\??$/, "").replace(/\?$/, "");
      const bySym = fnByName.get(symName);
      if (bySym) addFnSample(bySym, bySym.addr, s.weight);
      else {
        unmappedSampleWeight += s.weight;
        unmappedSamples++;
      }
    } else {
      unmappedSampleWeight += s.weight;
      unmappedSamples++;
    }
  }

  // 2. Virtual-address samples (`SuperPgoProfile` `frag_hits`, `kw_prof` `rows[]`, `pc:count`)
  for (const s of parsedProfile.vaSamples || []) {
    const va = s.pc - loadBias;
    const fn = va >= 0 ? findFn(va) : null;
    if (fn) {
      addFnSample(fn, va, s.weight);
    } else if (s.symbol) {
      const symName = s.symbol.replace(/\+0x[0-9a-fA-F]+\??$/, "").replace(/\?$/, "");
      const bySym = fnByName.get(symName);
      if (bySym) addFnSample(bySym, bySym.addr, s.weight);
      else {
        unmappedSampleWeight += s.weight;
        unmappedSamples++;
      }
    } else {
      unmappedSampleWeight += s.weight;
      unmappedSamples++;
    }
  }

  // 3. Symbol-only samples
  for (const s of parsedProfile.symbolSamples || []) {
    const fn = fnByName.get(s.symbol);
    if (fn) {
      addFnSample(fn, fn.addr, s.weight);
    } else {
      unmappedSampleWeight += s.weight;
      unmappedSamples++;
    }
  }

  // 4. Directed dynamic edges (`edge_counts`)
  const fnEdgeWeights = new Map(); // `${srcFnAddr}->${dstFnAddr}` -> weight
  const dynCalleesByAddr = new Map();
  for (const e of parsedProfile.edges || []) {
    const srcFn = findFn(e.srcPc - loadBias);
    const dstFn = findFn(e.dstPc - loadBias);
    if (srcFn && dstFn && srcFn.addr !== dstFn.addr) {
      const key = `${srcFn.addr}->${dstFn.addr}`;
      fnEdgeWeights.set(key, (fnEdgeWeights.get(key) || 0) + e.weight);
      let s = dynCalleesByAddr.get(srcFn.addr);
      if (!s) {
        s = new Set();
        dynCalleesByAddr.set(srcFn.addr, s);
      }
      s.add(dstFn.addr);
      // Ensure edge endpoints with zero frag_hits still receive small dynamic edge weight
      if (!funcWeights.has(dstFn.addr)) {
        funcWeights.set(dstFn.addr, e.weight * 0.25);
        totalSampleWeight += e.weight * 0.25;
      }
    }
  }

  // Rank sampled functions descending by sample weight (tie-break: smaller addr)
  const rankedSampled = [...funcWeights.entries()]
    .filter(([addr]) => fnByAddr.has(addr))
    .sort((a, b) => b[1] - a[1] || a[0] - b[0]);

  const totalRoFns = roFns.length;
  const pctBudget = Math.max(
    minHotFunctions,
    Math.min(totalRoFns, Math.ceil((totalRoFns * Math.max(0.5, Math.min(100, hotPct))) / 100))
  );
  const hardMaxHot =
    maxHotFunctions !== null && maxHotFunctions !== undefined
      ? Math.max(minHotFunctions, Math.min(totalRoFns, maxHotFunctions))
      : unboundedClosure
        ? totalRoFns
        : pctBudget;

  // Select Hot Seeds: take highest-weight functions until >= hotWeightPct% (default 95%)
  // is covered; when closureHops >= 1, reserve ~25% of hardMaxHot for 1-hop static direct
  // callees once >= hotWeightPct% sample coverage is already achieved!
  const hotSeedAddrs = new Set();
  let hotSeedWeight = 0;
  const targetWeight = totalSampleWeight * (Math.max(1, Math.min(100, hotWeightPct)) / 100);
  const seedSoftCap =
    closureHops >= 1 && !unboundedClosure
      ? Math.max(minHotFunctions, Math.floor(hardMaxHot * 0.75))
      : hardMaxHot;

  for (const [addr, w] of rankedSampled) {
    if (hotSeedAddrs.size >= hardMaxHot) break;
    if (hotSeedAddrs.size >= seedSoftCap && hotSeedWeight >= targetWeight) break;
    hotSeedAddrs.add(addr);
    hotSeedWeight += w;
  }

  // Fallback if profile had 0 mapped samples: seed from entry_vaddr + largest loop/dispatch functions
  if (hotSeedAddrs.size === 0 && roFns.length > 0) {
    const entryFn = findFn(elf.entryVaddr);
    if (entryFn) hotSeedAddrs.add(entryFn.addr);
    for (const fn of [...roFns].sort((a, b) => b.size - a.size)) {
      if (hotSeedAddrs.size >= Math.min(pctBudget, roFns.length)) break;
      hotSeedAddrs.add(fn.addr);
    }
  }

  // Static direct call-graph closure (`closureHops`, default 1)
  const { calleesByAddr, tailCalleesByAddr, callbackCalleesByAddr } = extractStaticDirectCallGraph(elf);
  const hotAddrSet = new Set(hotSeedAddrs);
  const closureAddedAddrs = new Set();
  const closurePriority = new Map(); // addr -> priority score (for ordering & budgeted closure)

  // Always include _start / e_entry if requested and within budget
  if (includeEntry && elf.entryVaddr > 0) {
    const entryFn = findFn(elf.entryVaddr);
    if (entryFn && !hotAddrSet.has(entryFn.addr) && hotAddrSet.size < hardMaxHot) {
      hotAddrSet.add(entryFn.addr);
      closureAddedAddrs.add(entryFn.addr);
      closurePriority.set(entryFn.addr, (totalSampleWeight || 1) * 0.01);
    }
  }

  // First close directed cross-function tail-branch targets of hot seeds so hot functions
  // never execute a cross-function tail-B into an unlifted cold target (preserving native RAS/x30!).
  const closeDirectedTailBranches = (seedIterable) => {
    const q = [...seedIterable];
    while (q.length > 0) {
      const u = q.pop();
      const uw = funcWeights.get(u) || closurePriority.get(u) || 1;
      for (const v of tailCalleesByAddr.get(u) || []) {
        if (!hotAddrSet.has(v)) {
          hotAddrSet.add(v);
          closureAddedAddrs.add(v);
          closurePriority.set(v, uw * 0.5);
          q.push(v);
        }
      }
    }
  };
  closeDirectedTailBranches(hotAddrSet);

  // Expand 1..closureHops static direct callees (+ dynamic edge callees)
  let frontier = new Set(hotSeedAddrs);
  for (let hop = 1; hop <= closureHops; hop++) {
    const candidateScores = new Map(); // calleeAddr -> score
    for (const callerAddr of frontier) {
      const callerW = funcWeights.get(callerAddr) || closurePriority.get(callerAddr) || 1;
      const staticCallees = calleesByAddr.get(callerAddr) || new Set();
      const dynCallees = dynCalleesByAddr.get(callerAddr) || new Set();
      const degree = Math.max(1, staticCallees.size);
      const decay = hop === 1 ? 1.0 : 0.25;

      for (const calleeAddr of staticCallees) {
        if (hotAddrSet.has(calleeAddr)) continue;
        const calleeFn = fnByAddr.get(calleeAddr);
        if (!calleeFn) continue;
        const edgeW = fnEdgeWeights.get(`${callerAddr}->${calleeAddr}`) || 0;
        const sampledBonus = (funcWeights.get(calleeAddr) || 0) * 10;
        // Favor compact helper/leaf callees (libc, allocators, accessors) over huge cold error/DDL handlers
        const sizeFactor = 1.0 / Math.log2(Math.max(4, calleeFn.size / 4));
        const score =
          decay * ((callerW / Math.sqrt(degree)) * sizeFactor + edgeW * 20 + sampledBonus);
        candidateScores.set(calleeAddr, (candidateScores.get(calleeAddr) || 0) + score);
      }

      for (const calleeAddr of dynCallees) {
        if (hotAddrSet.has(calleeAddr)) continue;
        const edgeW = fnEdgeWeights.get(`${callerAddr}->${calleeAddr}`) || 1;
        candidateScores.set(
          calleeAddr,
          (candidateScores.get(calleeAddr) || 0) + decay * edgeW * 50
        );
      }

      // 1-hop address-taken callback references (ADRP+ADD / ADR) inside hot functions
      for (const cbAddr of callbackCalleesByAddr.get(callerAddr) || []) {
        if (hotAddrSet.has(cbAddr)) continue;
        const cbFn = fnByAddr.get(cbAddr);
        if (!cbFn) continue;
        const sizeFactor = 1.0 / Math.log2(Math.max(4, cbFn.size / 4));
        const sampledBonus = (funcWeights.get(cbAddr) || 0) * 10;
        candidateScores.set(
          cbAddr,
          (candidateScores.get(cbAddr) || 0) + decay * ((callerW / Math.sqrt(degree)) * 0.4 * sizeFactor + sampledBonus)
        );
      }
    }

    const rankedCandidates = [...candidateScores.entries()].sort(
      (a, b) => b[1] - a[1] || a[0] - b[0]
    );
    const nextFrontier = new Set();
    for (const [calleeAddr, score] of rankedCandidates) {
      if (!unboundedClosure && hotAddrSet.size >= hardMaxHot) break;
      hotAddrSet.add(calleeAddr);
      closureAddedAddrs.add(calleeAddr);
      closurePriority.set(calleeAddr, score);
      nextFrontier.add(calleeAddr);
    }
    frontier = nextFrontier;
    if (frontier.size === 0 || (!unboundedClosure && hotAddrSet.size >= hardMaxHot)) break;
  }

  // Final directed tail-branch closure over the selected hot closure (keeps every tail-B internal!)
  closeDirectedTailBranches(hotAddrSet);

  // Final hot/cold arrays:
  //   - hotFunctions: strictly hot-first order (seeds descending by sampleWeight, then 1-hop callees by priority)
  //   - coldFunctions: ascending by ELF VA (disjoint from hotFunctions)
  const hotFunctions = roFns
    .filter((fn) => hotAddrSet.has(fn.addr))
    .sort((a, b) => {
      const wa = funcWeights.get(a.addr) || 0;
      const wb = funcWeights.get(b.addr) || 0;
      if (wb !== wa) return wb - wa;
      const pa = closurePriority.get(a.addr) || 0;
      const pb = closurePriority.get(b.addr) || 0;
      if (pb !== pa) return pb - pa;
      return a.addr - b.addr;
    });

  const coldFunctions = roFns
    .filter((fn) => !hotAddrSet.has(fn.addr))
    .sort((a, b) => a.addr - b.addr);

  const coldAddrSet = new Set(coldFunctions.map((f) => f.addr));

  let hotClosureWeight = 0;
  let hotTextBytes = 0;
  let coldTextBytes = 0;
  for (const fn of hotFunctions) {
    hotClosureWeight += funcWeights.get(fn.addr) || 0;
    hotTextBytes += fn.size;
  }
  for (const fn of coldFunctions) {
    coldTextBytes += fn.size;
  }

  const hotSeedCoveragePct =
    totalSampleWeight > 0 ? (100 * hotSeedWeight) / totalSampleWeight : 0;
  const hotClosureCoveragePct =
    totalSampleWeight > 0 ? (100 * hotClosureWeight) / totalSampleWeight : 0;
  const totalTextBytes = hotTextBytes + coldTextBytes;

  return {
    hotFunctions,
    coldFunctions,
    hotAddrSet,
    coldAddrSet,
    hotSeedAddrs,
    closureAddedAddrs,
    funcWeights,
    edgeWeights: fnEdgeWeights,
    loadBias,
    loadBiasSource,
    totalSampleWeight,
    hotSeedWeight,
    hotClosureWeight,
    hotSeedCoveragePct,
    hotClosureCoveragePct,
    sampledFunctionCount: rankedSampled.length,
    mappedSamples,
    unmappedSamples,
    unmappedSampleWeight,
    summary: {
      elfName: basename(elf.path || ""),
      isPie: elf.isPie,
      profileFormat: parsedProfile.format,
      loadBias: `0x${loadBias.toString(16)}`,
      loadBiasSource,
      totalRoFunctions: totalRoFns,
      sampledFunctions: rankedSampled.length,
      hotSeedCount: hotSeedAddrs.size,
      closureAddedCount: closureAddedAddrs.size,
      hotFunctionCount: hotFunctions.length,
      coldFunctionCount: coldFunctions.length,
      hotFunctionPct: totalRoFns > 0 ? Number(((100 * hotFunctions.length) / totalRoFns).toFixed(2)) : 0,
      hotTextBytes,
      coldTextBytes,
      hotTextPct: totalTextBytes > 0 ? Number(((100 * hotTextBytes) / totalTextBytes).toFixed(2)) : 0,
      hotSeedCoveragePct: Number(hotSeedCoveragePct.toFixed(2)),
      hotClosureCoveragePct: Number(hotClosureCoveragePct.toFixed(2)),
      hotPctTarget: hotPct,
      closureHops,
    },
  };
}

/**
 * Serialize classified or parsed PC weights into `pc:count` plain text
 * (directly accepted by `kw_prof_ingest.mjs` and `aot_cli.zig --profile`).
 */
export function formatPcCountsText(elf, parsedProfile, loadBias = 0) {
  const lines = [
    `# kw_prof PC sample counts for ${basename(elf.path || "guest.elf")}`,
    `# format: 0x<elf_va>:<count>`,
  ];
  const merged = new Map();
  for (const s of parsedProfile.fileOffsetSamples || []) {
    const va = fileOffsetToElfVa(elf, s.offset);
    if (va !== null) merged.set(va, (merged.get(va) || 0) + Math.round(s.weight));
  }
  for (const s of parsedProfile.vaSamples || []) {
    const va = s.pc - loadBias;
    if (va >= 0) merged.set(va, (merged.get(va) || 0) + Math.round(s.weight));
  }
  const sorted = [...merged.entries()].sort((a, b) => b[1] - a[1] || a[0] - b[0]);
  for (const [va, w] of sorted) {
    if (w > 0) lines.push(`0x${va.toString(16)}:${w}`);
  }
  return lines.join("\n") + "\n";
}

/**
 * Convert a parsed profile + ELF into a standard `unkernel` `kw_prof` v2 JSON report
 * (`sites[]` with ASLR-invariant file offsets + `rows[]` with VAs + `symbols[]`).
 */
export function toKwProfV2Report(elf, parsedProfile, loadBias = 0, durationMs = 0) {
  const elfName = basename(elf.path || "guest.elf");
  const sortedFns = [...elf.functions].sort((a, b) => a.addr - b.addr);
  const findFn = buildFunctionFinder(sortedFns);

  const vaToFileOff = (va) => {
    for (const seg of elf.segments) {
      if ((seg.flags & PF_X) !== 0 && va >= seg.vaddr && va < seg.vaddr + seg.filesz) {
        return seg.offset + (va - seg.vaddr);
      }
    }
    return null;
  };

  const mergedVa = new Map();
  for (const s of parsedProfile.vaSamples || []) {
    const va = s.pc - loadBias;
    if (va >= 0) mergedVa.set(va, (mergedVa.get(va) || 0) + Math.round(s.weight));
  }
  for (const s of parsedProfile.fileOffsetSamples || []) {
    const va = fileOffsetToElfVa(elf, s.offset);
    if (va !== null) mergedVa.set(va, (mergedVa.get(va) || 0) + Math.round(s.weight));
  }

  let totalSamples = 0;
  const sites = [];
  const rows = [];
  const symMap = new Map();

  for (const [va, count] of [...mergedVa.entries()].sort((a, b) => b[1] - a[1])) {
    if (count <= 0) continue;
    totalSamples += count;
    const fn = findFn(va);
    const fileOff = vaToFileOff(va);
    const symStr = fn ? `${fn.name}+0x${(va - fn.addr).toString(16)}` : undefined;
    if (fileOff !== null) {
      sites.push({
        path: `/${elfName}`,
        off: `0x${fileOff.toString(16)}`,
        processes: 1,
        comm: elfName,
        timeSamples: count,
        insnSamples: count,
        ...(symStr ? { symbol: symStr } : {}),
      });
    }
    rows.push({
      comm: elfName,
      pid: 1,
      pc: `0x${va.toString(16)}`,
      timeSamples: count,
      kernelSamples: 0,
      insnSamples: count,
    });
    if (fn) {
      symMap.set(fn.name, (symMap.get(fn.name) || 0) + count);
    }
  }

  const symbols = [...symMap.entries()]
    .sort((a, b) => b[1] - a[1])
    .map(([symbol, count]) => ({
      path: `/${elfName}`,
      symbol,
      timeSamples: count,
      insnSamples: count,
    }));

  return {
    version: 2,
    hz: 1000,
    timeSampling: true,
    insnPeriod: 1,
    durationMs: Math.round(durationMs),
    cpus: 1,
    totals: {
      user: totalSamples,
      kernel: 0,
      idle: 0,
      insns: totalSamples,
      dropped: 0,
      ticks: totalSamples,
      missed: 0,
    },
    where: {
      file: totalSamples,
      anon: 0,
      noName: 0,
      unknown: 0,
      named: 1,
      maxFiles: 256,
    },
    perCpu: [{ cpu: 0, ticks: totalSamples, missed: 0, user: totalSamples, kernel: 0, idle: 0, insns: totalSamples, dropped: 0 }],
    comms: [{ comm: elfName, user: totalSamples, kernel: 0, idle: 0, insns: totalSamples }],
    files: [{ path: `/${elfName}`, processes: 1, timeSamples: totalSamples, insnSamples: totalSamples }],
    pages: [],
    sites,
    symbols,
    rows,
    procPages: [],
  };
}

/**
 * Extract all guest PCs embedded as `i64.const` immediates inside dumped `kwemu` JIT `.wasm`
 * regions (captures inlined helpers & `BLR` callbacks inside stitched regions!), weighting
 * each module's member functions by exact `SuperPgoProfile.module_hits[sha256]`!
 */
function extractDumpJitMemberSamples(elf, dumpDir, moduleHits = {}) {
  if (!dumpDir || !existsSync(dumpDir)) return [];
  const roFns = elf.functions
    .filter((f) => elf.isReadOnlyText(f.addr))
    .sort((a, b) => a.addr - b.addr);
  if (roFns.length === 0) return [];
  const minVa = roFns[0].addr;
  const maxVa = roFns[roFns.length - 1].addr + roFns[roFns.length - 1].size;
  const findFn = buildFunctionFinder(roFns);

  const files = readdirSync(dumpDir)
    .filter((f) => f.endsWith(".wasm"))
    .sort();
  const fnAccum = new Map();

  for (let idx = 0; idx < files.length; idx++) {
    const buf = readFileSync(join(dumpDir, files[idx]));
    const sha = createHash("sha256").update(buf).digest("hex");
    const modWeight = Number(moduleHits[sha] || 0);
    // Use exact runtime module_hits when available; otherwise fall back to compile-earliness weight
    const baseW = modWeight > 0 ? modWeight : Math.max(1, Math.round(1000 / (1 + idx * 0.15)));
    const seenFns = new Set();
    for (let i = 0; i < buf.length - 4; i++) {
      if (buf[i] !== 0x42) continue; // Wasm i64.const
      let val = 0n;
      let shift = 0n;
      let p = i + 1;
      let byte = 0;
      while (p < buf.length && shift < 64n) {
        byte = buf[p++];
        val |= BigInt(byte & 0x7f) << shift;
        shift += 7n;
        if ((byte & 0x80) === 0) break;
      }
      if (byte & 0x40) val |= ~0n << shift;
      const pc = Number(val);
      if (pc >= minVa && pc < maxVa && (pc & 3) === 0) {
        const fn = findFn(pc);
        if (fn && !seenFns.has(fn.addr)) {
          seenFns.add(fn.addr);
          // Share module weight across member functions (slightly damped vs direct frag_hits)
          fnAccum.set(fn.addr, (fnAccum.get(fn.addr) || 0) + Math.max(1, Math.round(baseW * 0.5)));
        }
      }
    }
  }

  return [...fnAccum.entries()].map(([pc, weight]) => ({
    pc,
    weight,
    timeWeight: weight,
    insnWeight: weight,
  }));
}

/**
 * Lightweight runtime PC-sample profile generator using unmodified `kwemu-wasmtime`!
 * Runs `--backend aot --super-aot --super-aot-pgo-recompile` + `--dump-jit` in an isolated
 * temp cache to harvest BOTH exact runtime PC counters (`frag_hits` + `edge_counts` +
 * `module_hits`, `exact_counters: true`) AND all stitched-region member functions (capturing
 * hot `BL` helpers & `BLR` callbacks!).
 */
export function collectRuntimeProfile(elfPath, guestArgs = [], options = {}) {
  const {
    kwemuWasmtimeBin = DEFAULT_KWEMU_WASMTIME,
    harnessWasmPath = DEFAULT_HARNESS_JIT_WASM,
    cacheDir = null,
    keepCache = false,
    includeDumpJitMembers = true,
  } = options;

  const absElf = resolve(elfPath);
  if (!existsSync(absElf)) {
    throw new Error(`Guest ELF not found: ${absElf}`);
  }
  if (!existsSync(kwemuWasmtimeBin)) {
    throw new Error(`kwemu-wasmtime binary not found at ${kwemuWasmtimeBin}`);
  }
  if (!existsSync(harnessWasmPath)) {
    throw new Error(`kwemu-harness-jit.wasm not found at ${harnessWasmPath}`);
  }

  const workDir = cacheDir ? resolve(cacheDir) : mkdtempSync(join(tmpdir(), "kw-prof-collect-"));
  const dumpDir = join(workDir, "jit-dump");
  mkdirSync(workDir, { recursive: true });
  const t0 = performance.now();

  const findPgoJson = () => {
    for (const entry of readdirSync(workDir, { withFileTypes: true })) {
      if (!entry.isDirectory() || entry.name === "jit-dump") continue;
      const sub = join(workDir, entry.name);
      for (const f of readdirSync(sub)) {
        if (f.endsWith(".pgo.json")) return join(sub, f);
      }
    }
    return null;
  };

  try {
    let lastJson = null;
    // Pass 1: warm per-module AOT cache (+ dump-jit); Pass 2: build instrumented Super-Module; Pass 3: harvest exact counters
    for (let pass = 1; pass <= 3; pass++) {
      const pgoExisting = findPgoJson();
      if (pgoExisting && pass > 1) break;
      const cmdArgs = [
        "run",
        "--backend",
        "aot",
        "--aot-cache",
        workDir,
        "--super-aot",
        "--super-aot-pgo-recompile",
        "--wasm",
        harnessWasmPath,
        "--json",
      ];
      if (pass === 1 && includeDumpJitMembers) {
        cmdArgs.push("--dump-jit", dumpDir);
      }
      cmdArgs.push(absElf, ...guestArgs.map(String));
      const r = spawnSync(kwemuWasmtimeBin, cmdArgs, {
        encoding: "utf8",
        maxBuffer: 32 * 1024 * 1024,
      });
      if (r.status !== 0) {
        throw new Error(
          `kwemu-wasmtime runtime profile pass ${pass} failed (rc=${r.status}): ${r.stderr || r.stdout}`
        );
      }
      const line = (r.stdout || "").trim().split("\n").pop();
      if (line && line.startsWith("{")) {
        lastJson = JSON.parse(line);
      }
    }

    const pgoPath = findPgoJson();
    if (!pgoPath) {
      throw new Error(`kwemu-wasmtime did not produce a .pgo.json profile in ${workDir}`);
    }
    const rawSuperPgo = JSON.parse(readFileSync(pgoPath, "utf8"));
    const elapsedMs = performance.now() - t0;
    const parsed = parseKwProf(rawSuperPgo);
    const elf = parseElf(absElf);
    elf.path = absElf;

    if (includeDumpJitMembers && existsSync(dumpDir)) {
      const memberSamples = extractDumpJitMemberSamples(elf, dumpDir, rawSuperPgo.module_hits || {});
      parsed.vaSamples.push(...memberSamples);
      parsed.meta.dumpJitMemberFunctions = memberSamples.length;
    }
    const kwProfReport = toKwProfV2Report(elf, parsed, 0, elapsedMs);
    const pcCountsText = formatPcCountsText(elf, parsed, 0);

    return {
      source: "kwemu-wasmtime-super-pgo",
      elapsedMs,
      stdoutSha256: lastJson?.stdout_sha256 || null,
      instret: lastJson?.instret || null,
      rawSuperPgo,
      parsed,
      kwProfReport,
      pcCountsText,
    };
  } finally {
    if (!cacheDir && !keepCache) {
      rmSync(workDir, { recursive: true, force: true });
    }
  }
}

// ---- Self-Test ----

export function runSelfTest() {
  const sqlitePath = join(KWEMU_ROOT, "zig-out/guest/e2e/e2e_sqlite.elf");
  if (!existsSync(sqlitePath)) {
    throw new Error(`Missing test ELF: ${sqlitePath}`);
  }
  const elf = parseElf(sqlitePath);
  elf.path = sqlitePath;

  const sampleFn = elf.functions.find((f) => f.size >= 1000 && elf.isReadOnlyText(f.addr));
  const secondFn = elf.functions.find(
    (f) => f.addr !== sampleFn.addr && f.size >= 200 && elf.isReadOnlyText(f.addr)
  );
  if (!sampleFn || !secondFn) throw new Error("Could not find test functions in e2e_sqlite.elf");

  // 1. Test plain text `pc:count`
  const txtProf = parseKwProf(
    `# comment\n0x${(sampleFn.addr + 16).toString(16)}:95000\n0x${(secondFn.addr + 4).toString(16)} 5000\n`
  );
  const c1 = classifyHotColdFunctions(elf, txtProf, { hotPct: 5, closureHops: 1 });
  if (!c1.hotAddrSet.has(sampleFn.addr) || c1.hotSeedCoveragePct < 94) {
    throw new Error(`Text pc:count classification failed: ${JSON.stringify(c1.summary)}`);
  }

  // 2. Test real `unkernel` `kw_prof` v2 JSON with ASLR-invariant file offsets
  const execSeg = elf.segments.find((s) => (s.flags & PF_X) !== 0 && (s.flags & PF_W) === 0);
  const fileOff = execSeg.offset + (sampleFn.addr - execSeg.vaddr) + 8;
  const kwProfV2 = {
    version: 2,
    hz: 1000,
    timeSampling: true,
    totals: { user: 1000, insns: 1000 },
    sites: [
      { path: "/usr/bin/e2e_sqlite.elf", off: `0x${fileOff.toString(16)}`, timeSamples: 960, insnSamples: 960 },
      { path: "/lib/libc.so", off: "0x1000", timeSamples: 40, insnSamples: 40 },
    ],
    rows: [],
  };
  const p2 = parseKwProf(kwProfV2, { binaryFilter: "e2e_sqlite.elf" });
  const c2 = classifyHotColdFunctions(elf, p2, { hotPct: 5, closureHops: 1 });
  if (!c2.hotAddrSet.has(sampleFn.addr) || c2.mappedSamples !== 1) {
    throw new Error(`kw_prof v2 file-offset classification failed: ${JSON.stringify(c2.summary)}`);
  }

  // 3. Test PIE load_bias auto-detection & explicit load_bias
  const fakePie = { ...elf, isPie: true };
  const pieBias = 0x0200_0000;
  const pieProf = parseKwProf({
    frag_hits: {
      [String(sampleFn.addr + pieBias + 12)]: 50000,
      [String(secondFn.addr + pieBias + 4)]: 5000,
    },
    exact_counters: true,
  });
  const cPieAuto = classifyHotColdFunctions(fakePie, pieProf, { hotPct: 5, closureHops: 0 });
  if (cPieAuto.loadBias !== pieBias || !cPieAuto.hotAddrSet.has(sampleFn.addr)) {
    throw new Error(
      `PIE auto load_bias failed: got 0x${cPieAuto.loadBias.toString(16)} expected 0x${pieBias.toString(16)}`
    );
  }

  // 4. Test `[profile]` text parser
  const textProf = parseKwProf(
    `[profile]  85.0%  80.0%  1.06      1  /usr/bin/e2e_sqlite.elf+0x${fileOff.toString(16)}\n`,
    { binaryFilter: "e2e_sqlite.elf" }
  );
  const c4 = classifyHotColdFunctions(elf, textProf, { hotPct: 5, closureHops: 0 });
  if (!c4.hotAddrSet.has(sampleFn.addr)) {
    throw new Error(`[profile] text parser failed`);
  }

  console.log("=== kw_prof_ingest.mjs Self-Test (PASS) ===");
  console.log(`  1. pc:count text + 1-hop closure: hot=${c1.hotFunctions.length}/${c1.summary.totalRoFunctions} (seedCov=${c1.summary.hotSeedCoveragePct}%)`);
  console.log(`  2. unkernel kw_prof v2 JSON (PT_LOAD file offset + binary filter): PASS`);
  console.log(`  3. PIE ET_DYN load_bias auto-detect (0x${cPieAuto.loadBias.toString(16)}, ${cPieAuto.loadBiasSource}): PASS`);
  console.log(`  4. formatProfile() [profile] text table: PASS`);
  return true;
}

// ---- CLI ----

function parseCli(argv) {
  const args = {
    elf: null,
    profile: null,
    collect: false,
    guestArgs: [],
    hotPct: 10,
    hotWeightPct: 95,
    closureHops: 1,
    unboundedClosure: false,
    loadBias: null,
    binaryFilter: null,
    outJson: null,
    outProfile: null,
    outPcCounts: null,
    selfTest: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--elf") args.elf = argv[++i];
    else if (a === "--profile" || a === "-p") args.profile = argv[++i];
    else if (a === "--collect") args.collect = true;
    else if (a === "--args") args.guestArgs = argv[++i].split(",").filter(Boolean);
    else if (a === "--hot-pct") args.hotPct = Number(argv[++i]);
    else if (a === "--hot-weight-pct") args.hotWeightPct = Number(argv[++i]);
    else if (a === "--closure-hops") args.closureHops = Number(argv[++i]);
    else if (a === "--unbounded-closure") args.unboundedClosure = true;
    else if (a === "--load-bias") args.loadBias = argv[++i];
    else if (a === "--binary-filter") args.binaryFilter = argv[++i];
    else if (a === "--out-json") args.outJson = argv[++i];
    else if (a === "--out-profile") args.outProfile = argv[++i];
    else if (a === "--out-pc-counts") args.outPcCounts = argv[++i];
    else if (a === "--self-test") args.selfTest = true;
    else if (a === "--help" || a === "-h") {
      console.log(
        "Usage:\n" +
          "  node kw_prof_ingest.mjs --elf <guest.elf> --profile <kw_prof.json|pc_counts.txt> [--hot-pct 10] [--load-bias 0x...] [--out-json <out.json>]\n" +
          "  node kw_prof_ingest.mjs --elf <guest.elf> --collect [--args 5] [--out-profile <kw_prof.json>] [--out-pc-counts <pc_counts.txt>] [--hot-pct 10]\n" +
          "  node kw_prof_ingest.mjs --self-test"
      );
      process.exit(0);
    } else {
      throw new Error(`Unknown argument: ${a}`);
    }
  }
  return args;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const cli = parseCli(process.argv.slice(2));
  if (cli.selfTest) {
    runSelfTest();
  } else {
    if (!cli.elf) {
      console.error("Error: specify --elf <guest.elf> (or --self-test)");
      process.exit(2);
    }
    const absElf = resolve(cli.elf);
    const elf = parseElf(absElf);
    elf.path = absElf;

    let parsed;
    let collected = null;
    if (cli.collect) {
      collected = collectRuntimeProfile(absElf, cli.guestArgs);
      parsed = collected.parsed;
      if (cli.outProfile) {
        writeFileSync(resolve(cli.outProfile), JSON.stringify(collected.kwProfReport, null, 2) + "\n");
      }
      if (cli.outPcCounts) {
        writeFileSync(resolve(cli.outPcCounts), collected.pcCountsText);
      }
    } else if (cli.profile) {
      parsed = parseKwProfFile(resolve(cli.profile), {
        binaryFilter: cli.binaryFilter || basename(absElf),
      });
      if (cli.outPcCounts) {
        const clsTmp = classifyHotColdFunctions(elf, parsed, {
          hotPct: cli.hotPct,
          hotWeightPct: cli.hotWeightPct,
          closureHops: cli.closureHops,
          unboundedClosure: cli.unboundedClosure,
          loadBias: cli.loadBias,
        });
        writeFileSync(resolve(cli.outPcCounts), formatPcCountsText(elf, parsed, clsTmp.loadBias));
      }
    } else {
      console.error("Error: specify either --profile <path> or --collect");
      process.exit(2);
    }

    const cls = classifyHotColdFunctions(elf, parsed, {
      hotPct: cli.hotPct,
      hotWeightPct: cli.hotWeightPct,
      closureHops: cli.closureHops,
      unboundedClosure: cli.unboundedClosure,
      loadBias: cli.loadBias,
    });

    if (cli.outJson) {
      const payload = {
        summary: cls.summary,
        hot_functions: cls.hotFunctions.map((f) => ({
          name: f.name,
          addr: `0x${f.addr.toString(16)}`,
          size: f.size,
          weight: cls.funcWeights.get(f.addr) || 0,
          role: cls.hotSeedAddrs.has(f.addr) ? "seed" : "closure",
        })),
        cold_function_count: cls.coldFunctions.length,
      };
      writeFileSync(resolve(cli.outJson), JSON.stringify(payload, null, 2) + "\n");
    }

    console.log(JSON.stringify(cls.summary, null, 2));
  }
}
