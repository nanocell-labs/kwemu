#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//
// Phase 4 Track B: Exact 45-benchmark Wasm JIT & ELF audit for:
//   1. Software budget (l_jl) + I.poll() overhead (vs Wasmtime epoch_interruption)
//   2. FP guard / NaN / FPSR / FMA / fpToInt overhead (vs --fast-fp)
//   3. SMC / checkedEntry / hw_perm / $g_tidx / ELF RO-.text overhead (vs Zero-SMC)
//
// Read-only against kwemu/unkernel/nanocell; writes temp JIT dumps to /tmp/kwemu-fp-dump
// and report JSON into tools/fast-profile/.

import {
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { spawn } from "node:child_process";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { CORE_BENCH_CASES, DEFAULT_PATHS, REPO_ROOT } from "../lib/runners.mjs";

const HERE = fileURLToPath(new URL(".", import.meta.url));
const DUMP_ROOT = "/tmp/kwemu-fp-dump";

const FP_FOCUS = new Set([
  "fft_radix2",
  "gemm_lu",
  "raytrace",
  "nbody_mandel",
  "e2e_transformer",
  "e2e_graphics_png",
  "core/kbench-fp",
  "img_conv_simd",
]);

function loadAll45Cases() {
  const corpus = JSON.parse(readFileSync(DEFAULT_PATHS.corpusManifest, "utf8")).cases;
  const e2e = JSON.parse(readFileSync(DEFAULT_PATHS.e2eManifest, "utf8")).cases;
  return [
    ...corpus.map((c) => ({ ...c, suite: "corpus" })),
    ...e2e.map((c) => ({ ...c, suite: "e2e" })),
    ...CORE_BENCH_CASES.map((c) => ({ ...c, suite: "core" })),
  ];
}

function runCmd(cmd, args, timeoutMs = 120_000) {
  return new Promise((res) => {
    const child = spawn(cmd, args, { cwd: REPO_ROOT, stdio: ["ignore", "pipe", "pipe"] });
    const out = [];
    const err = [];
    const t = setTimeout(() => child.kill("SIGKILL"), timeoutMs);
    child.stdout.on("data", (d) => out.push(d));
    child.stderr.on("data", (d) => err.push(d));
    child.on("close", (code) => {
      clearTimeout(t);
      res({
        code,
        stdout: Buffer.concat(out).toString("utf8"),
        stderr: Buffer.concat(err).toString("utf8"),
      });
    });
  });
}

async function runPool(items, concurrency, fn) {
  const results = new Array(items.length);
  let next = 0;
  async function worker() {
    while (next < items.length) {
      const i = next++;
      results[i] = await fn(items[i], i);
    }
  }
  await Promise.all(Array.from({ length: Math.min(concurrency, items.length) }, worker));
  return results;
}

// ---- ELF PT_LOAD Segment Auditor ---------------------------------------------

function auditElfSegments(elfRelPath) {
  const buf = readFileSync(resolve(REPO_ROOT, elfRelPath));
  if (buf.length < 64 || buf[0] !== 0x7f || buf[1] !== 0x45 || buf[2] !== 0x4c || buf[3] !== 0x46) {
    return { error: "not_elf" };
  }
  const phoff = Number(buf.readBigUInt64LE(32));
  const phentsize = buf.readUInt16LE(54);
  const phnum = buf.readUInt16LE(56);

  let roExecPages = 0;
  let rwxExecPages = 0;
  let rwDataPages = 0;
  let roDataPages = 0;
  let hasGnuStackExec = false;
  const page = 4096;
  const pageFlags = new Map(); // pageAddr -> OR'd PF_*

  for (let i = 0; i < phnum; i++) {
    const off = phoff + i * phentsize;
    const ptype = buf.readUInt32LE(off);
    const pflags = buf.readUInt32LE(off + 4);
    if (ptype === 0x6474e551) {
      // PT_GNU_STACK
      if (pflags & 1) hasGnuStackExec = true;
      continue;
    }
    if (ptype !== 1) continue; // PT_LOAD
    const vaddr = Number(buf.readBigUInt64LE(off + 16));
    const memsz = Number(buf.readBigUInt64LE(off + 40));
    if (memsz === 0) continue;
    const start = Math.floor(vaddr / page) * page;
    const end = Math.ceil((vaddr + memsz) / page) * page;
    for (let va = start; va < end; va += page) {
      pageFlags.set(va, (pageFlags.get(va) ?? 0) | pflags);
    }
  }

  for (const flags of pageFlags.values()) {
    const x = (flags & 1) !== 0;
    const w = (flags & 2) !== 0;
    if (x && !w) roExecPages++;
    else if (x && w) rwxExecPages++;
    else if (w) rwDataPages++;
    else roDataPages++;
  }
  return {
    roExecPages,
    rwxExecPages,
    rwDataPages,
    roDataPages,
    hasGnuStackExec,
    totalExecPages: roExecPages + rwxExecPages,
  };
}

// ---- Exact Wasm Binary Instruction Decoder -----------------------------------

class Reader {
  constructor(buf, start = 0, end = buf.length) {
    this.buf = buf;
    this.pos = start;
    this.end = end;
  }
  eof() {
    return this.pos >= this.end;
  }
  u8() {
    return this.buf[this.pos++];
  }
  skip(n) {
    this.pos += n;
  }
  uleb32() {
    let val = 0;
    let shift = 0;
    while (true) {
      const b = this.buf[this.pos++];
      val |= (b & 0x7f) << shift;
      if ((b & 0x80) === 0) return val >>> 0;
      shift += 7;
    }
  }
  sleb32() {
    let val = 0;
    let shift = 0;
    let b;
    do {
      b = this.buf[this.pos++];
      val |= (b & 0x7f) << shift;
      shift += 7;
    } while (b & 0x80);
    if (shift < 32 && (b & 0x40)) val |= ~0 << shift;
    return val;
  }
  sleb64() {
    let val = 0n;
    let shift = 0n;
    let b;
    do {
      b = BigInt(this.buf[this.pos++]);
      val |= (b & 0x7fn) << shift;
      shift += 7n;
    } while (b & 0x80n);
    if (shift < 64n && (b & 0x40n)) val |= ~0n << shift;
    return val;
  }
  uleb64() {
    let val = 0n;
    let shift = 0n;
    while (true) {
      const b = BigInt(this.buf[this.pos++]);
      val |= (b & 0x7fn) << shift;
      if ((b & 0x80n) === 0n) return val;
      shift += 7n;
    }
  }
  f32() {
    const v = this.buf.readFloatLE(this.pos);
    const bits = this.buf.readUInt32LE(this.pos);
    this.pos += 4;
    return { v, bits };
  }
  f64() {
    const v = this.buf.readDoubleLE(this.pos);
    const bits = this.buf.readBigUInt64LE(this.pos);
    this.pos += 8;
    return { v, bits };
  }
  memarg(isMem64) {
    const align = this.uleb32();
    let memidx = 0;
    if (align & 0x40) memidx = this.uleb32();
    const offset = isMem64 ? Number(this.uleb64()) : this.uleb32();
    return { align: align & 0x3f, memidx, offset };
  }
}

function decodeModuleFunctions(bytes) {
  const r = new Reader(bytes, 8, bytes.length);
  let isMem64 = false;
  let hasGuestVa = false;
  let hasTable = false;
  const funcs = [];

  while (!r.eof()) {
    const secId = r.u8();
    const secSize = r.uleb32();
    const secEnd = r.pos + secSize;

    if (secId === 2) {
      const nImp = r.uleb32();
      for (let i = 0; i < nImp; i++) {
        const ml = r.uleb32();
        r.skip(ml);
        const nl = r.uleb32();
        const name = bytes.subarray(r.pos, r.pos + nl).toString("utf8");
        r.skip(nl);
        const kind = r.u8();
        if (kind === 0) r.uleb32();
        else if (kind === 1) {
          hasTable = true;
          r.u8();
          const flags = r.u8();
          const is64 = (flags & 4) !== 0;
          if (is64) r.uleb64();
          else r.uleb32();
          if (flags & 1) {
            if (is64) r.uleb64();
            else r.uleb32();
          }
        } else if (kind === 2) {
          if (name === "guest_va") hasGuestVa = true;
          const flags = r.u8();
          const is64 = (flags & 4) !== 0;
          if (is64 && name === "memory") isMem64 = true;
          if (is64) r.uleb64();
          else r.uleb32();
          if (flags & 1) {
            if (is64) r.uleb64();
            else r.uleb32();
          }
        } else if (kind === 3) {
          r.u8();
          r.u8();
        }
      }
    } else if (secId === 10) {
      const nFuncs = r.uleb32();
      for (let fi = 0; fi < nFuncs; fi++) {
        const bodySize = r.uleb32();
        const bodyStart = r.pos;
        const bodyEnd = bodyStart + bodySize;
        const fr = new Reader(bytes, bodyStart, bodyEnd);
        const nLocs = fr.uleb32();
        const localDecls = [];
        for (let g = 0; g < nLocs; g++) {
          const cnt = fr.uleb32();
          const vt = fr.u8();
          localDecls.push({ cnt, vt });
        }
        const ops = [];
        const stack = []; // 'block' | 'loop' | 'if'
        let loopDepth = 0;

        while (!fr.eof()) {
          const opStart = fr.pos;
          const op = fr.u8();
          let sub = -1;
          let imm = null;
          let mem = null;

          if (op === 0x02 || op === 0x03 || op === 0x04) {
            const bt = fr.buf[fr.pos];
            if (bt === 0x40 || bt === 0x7f || bt === 0x7e || bt === 0x7d || bt === 0x7c || bt === 0x7b) {
              fr.u8();
            } else {
              fr.sleb32();
            }
            if (op === 0x03) {
              stack.push("loop");
              loopDepth++;
            } else if (op === 0x02) stack.push("block");
            else stack.push("if");
          } else if (op === 0x0b) {
            const popped = stack.pop();
            if (popped === "loop") loopDepth--;
          } else if (op === 0x0c || op === 0x0d || op === 0x10 || op === 0x12) {
            imm = fr.uleb32();
          } else if (op === 0x0e) {
            const n = fr.uleb32();
            for (let k = 0; k <= n; k++) fr.uleb32();
            imm = n;
          } else if (op === 0x11 || op === 0x13) {
            const ti = fr.uleb32();
            const tbl = fr.uleb32();
            imm = { ti, tbl };
          } else if (op === 0x1c) {
            const n = fr.uleb32();
            for (let k = 0; k < n; k++) fr.u8();
          } else if (op >= 0x20 && op <= 0x26) {
            imm = fr.uleb32();
          } else if (op >= 0x28 && op <= 0x3e) {
            mem = fr.memarg(isMem64 && false);
            // Note: memarg offset is u32 for mem32 and u64 for mem64 (if memidx==0 && isMem64)
            // Re-parse properly:
            fr.pos = opStart + 1;
            const align = fr.uleb32();
            let memidx = 0;
            if (align & 0x40) memidx = fr.uleb32();
            const offset = memidx === 0 && isMem64 ? Number(fr.uleb64()) : fr.uleb32();
            mem = { align: align & 0x3f, memidx, offset };
          } else if (op === 0x3f || op === 0x40) {
            imm = fr.uleb32();
          } else if (op === 0x41) {
            imm = fr.sleb32();
          } else if (op === 0x42) {
            imm = fr.sleb64();
          } else if (op === 0x43) {
            imm = fr.f32();
          } else if (op === 0x44) {
            imm = fr.f64();
          } else if (op === 0xd0 || op === 0xd2) {
            imm = fr.uleb32();
          } else if (op === 0xfc) {
            sub = fr.uleb32();
            if (sub === 0x08 || sub === 0x0a || sub === 0x0c || sub === 0x0e) {
              fr.uleb32();
              fr.uleb32();
            } else if (sub === 0x09 || sub === 0x0b || sub === 0x0d || (sub >= 0x0f && sub <= 0x11)) {
              fr.uleb32();
            }
          } else if (op === 0xfd) {
            sub = fr.uleb32();
            if ((sub >= 0x00 && sub <= 0x0b) || sub === 0x5c || sub === 0x5d) {
              const align = fr.uleb32();
              let memidx = 0;
              if (align & 0x40) memidx = fr.uleb32();
              const offset = memidx === 0 && isMem64 ? Number(fr.uleb64()) : fr.uleb32();
              mem = { align: align & 0x3f, memidx, offset };
            } else if (sub === 0x0c || sub === 0x0d) {
              imm = Buffer.from(bytes.subarray(fr.pos, fr.pos + 16));
              fr.skip(16);
            } else if (sub >= 0x15 && sub <= 0x22) {
              imm = fr.u8();
            } else if (sub >= 0x54 && sub <= 0x5b) {
              const align = fr.uleb32();
              let memidx = 0;
              if (align & 0x40) memidx = fr.uleb32();
              const offset = memidx === 0 && isMem64 ? Number(fr.uleb64()) : fr.uleb32();
              mem = { align: align & 0x3f, memidx, offset };
              imm = fr.u8();
            }
          } else if (op === 0xfe) {
            sub = fr.uleb32();
            if (sub === 0x03) fr.u8();
            else {
              const align = fr.uleb32();
              let memidx = 0;
              if (align & 0x40) memidx = fr.uleb32();
              const offset = memidx === 0 && isMem64 ? Number(fr.uleb64()) : fr.uleb32();
              mem = { align: align & 0x3f, memidx, offset };
            }
          }

          ops.push({
            op,
            sub,
            imm,
            mem,
            len: fr.pos - opStart,
            loopDepth,
          });
        }
        funcs.push({ bodySize, localDecls, ops });
        r.pos = bodyEnd;
      }
    }
    r.pos = secEnd;
  }
  return { isMem64, hasGuestVa, hasTable, funcs };
}

// ---- Pattern Analyzer for Tracks 1, 2, 3 ------------------------------------

function createStats() {
  return {
    modules: 0,
    functions: 0,
    totalBytes: 0,
    codeBytes: 0,
    totalOps: 0,
    loopOps: 0,
    loopBytes: 0,

    // Track 1: l_jl + I.poll()
    t1: {
      pollSites: 0,
      pollSitesInLoop: 0,
      budgetChecks: 0,
      budgetChecksInLoop: 0,
      budgetSubs: 0,
      budgetSubsInLoop: 0,
      budgetRefunds: 0,
      budgetRefundsInLoop: 0,
      budgetReturnPack: 0,
      // Total ops & bytes attributable to l_jl + I.poll() (excluding shared exit body)
      ops: 0,
      bytes: 0,
      loopOps: 0,
      loopBytes: 0,
      // Break down cold stop arms vs hot path
      hotOps: 0,
      hotBytes: 0,
      hotLoopOps: 0,
      hotLoopBytes: 0,
      // Total l_jl references (local.get/set/tee 3)
      lJlRefs: 0,
      lIrqRefs: 0,
    },

    // Track 2: FP guards & canonicalization
    t2: {
      fpPayloadOps: 0,
      fpPayloadScalarOps: 0,
      fpPayloadSimdOps: 0,
      fpPayloadFmaOps: 0,
      fpPayloadCvtOps: 0,
      fpEntryL1: 0,
      fpEntryL2: 0,
      fpSlowCalls: 0,
      inRangeChecks: 0,
      nanSelfChecks: 0,
      finiteSubChecks: 0,
      fpReinterprets: 0,
      fpToIntRangeChecks: 0,
      fpsrLoads: 0,
      fpsrStores: 0,
      fpcrLoads: 0,
      fmaSoftSplits: 0,
      noFlagMaskBitmasks: 0,
      // Estimated total FP guard overhead ops & bytes (conservative exact match)
      guardOps: 0,
      guardBytes: 0,
      guardLoopOps: 0,
      guardLoopBytes: 0,
      // Scalar seg/run min/max factor tracking (f64.abs/min/max with 0x1p-450/510/+Inf)
      segFactorChecks: 0,
      segEndChecks: 0,
    },

    // Track 3: SMC / checkedEntry / hw_perm / chainOut
    t3: {
      checkedEntrySites: 0,
      checkedEntryInLoop: 0,
      checkedEntryOps: 0,
      checkedEntryBytes: 0,
      checkedEntryLoopOps: 0,
      checkedEntryLoopBytes: 0,
      hwPermReadProbes: 0,
      hwPermWriteProbes: 0,
      hwPermWriteProbeOps: 0,
      hwPermWriteProbeBytes: 0,
      chainTailIndirectSites: 0,
      xferLookups: 0,
    },
  };
}

function mergeStats(dst, src) {
  dst.modules += src.modules;
  dst.functions += src.functions;
  dst.totalBytes += src.totalBytes;
  dst.codeBytes += src.codeBytes;
  dst.totalOps += src.totalOps;
  dst.loopOps += src.loopOps;
  dst.loopBytes += src.loopBytes;
  for (const k of Object.keys(dst.t1)) dst.t1[k] += src.t1[k];
  for (const k of Object.keys(dst.t2)) dst.t2[k] += src.t2[k];
  for (const k of Object.keys(dst.t3)) dst.t3[k] += src.t3[k];
}

// Helper: find matching `end` for an `if` / `block` / `loop` at index `ifIdx`
function findMatchingEnd(ops, startIdx) {
  let depth = 0;
  for (let i = startIdx; i < ops.length; i++) {
    const o = ops[i].op;
    if (o === 0x02 || o === 0x03 || o === 0x04) depth++;
    else if (o === 0x0b) {
      depth--;
      if (depth === 0) return i;
    }
  }
  return -1;
}

function sumBytes(ops, a, b) {
  let s = 0;
  for (let i = a; i <= b && i < ops.length; i++) s += ops[i].len;
  return s;
}

const PURE_SCALAR_FP_OPS = new Set([
  0x8b, 0x8c, 0x8d, 0x8e, 0x8f, 0x90, 0x91, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98,
  0x99, 0x9a, 0x9b, 0x9c, 0x9d, 0x9e, 0x9f, 0xa0, 0xa1, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6,
]);
const PURE_CVT_FP_OPS = new Set([
  0xa8, 0xa9, 0xaa, 0xab, 0xae, 0xaf, 0xb0, 0xb1,
  0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xbb,
]);
const PURE_SIMD_FP_SUBS = new Set([
  0x67, 0x68, 0x69, 0x6a, 0x74, 0x75, 0x7a, 0x94,
  0xe0, 0xe1, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9,
  0xec, 0xed, 0xef, 0xf0, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5,
  0xf8, 0xf9, 0xfa, 0xfb, 0x5e, 0x5f,
  0x105, 0x106, 0x107, 0x108, // relaxed madd/nmadd
]);

function analyzeModule(bytes, stats) {
  const mod = decodeModuleFunctions(bytes);
  stats.modules++;
  stats.totalBytes += bytes.length;

  for (const fn of mod.funcs) {
    stats.functions++;
    stats.codeBytes += fn.bodySize;
    const ops = fn.ops;
    stats.totalOps += ops.length;

    // Identify local holding i32-wrapped irqp (local.get 2; i32.wrap_i64; local.set L_IRQ32)
    let irq32Loc = -1;
    for (let i = 0; i < Math.min(ops.length, 40); i++) {
      if (
        ops[i].op === 0x20 && ops[i].imm === 2 &&
        i + 2 < ops.length &&
        ops[i + 1].op === 0xa7 &&
        (ops[i + 2].op === 0x21 || ops[i + 2].op === 0x22)
      ) {
        irq32Loc = ops[i + 2].imm;
        break;
      }
    }

    // Track claimed indices per category to avoid double-counting overlapping patterns
    const claimedT1 = new Uint8Array(ops.length);
    const claimedT2 = new Uint8Array(ops.length);
    const claimedT3 = new Uint8Array(ops.length);

    const claim = (arr, a, b) => {
      let cOps = 0;
      let cBytes = 0;
      let cLoopOps = 0;
      let cLoopBytes = 0;
      for (let k = Math.max(0, a); k <= Math.min(ops.length - 1, b); k++) {
        if (!arr[k]) {
          arr[k] = 1;
          cOps++;
          cBytes += ops[k].len;
          if (ops[k].loopDepth > 0) {
            cLoopOps++;
            cLoopBytes += ops[k].len;
          }
        }
      }
      return { cOps, cBytes, cLoopOps, cLoopBytes };
    };

    for (let i = 0; i < ops.length; i++) {
      const o = ops[i];
      if (o.loopDepth > 0) {
        stats.loopOps++;
        stats.loopBytes += o.len;
      }

      // Raw l_jl / l_irq refs
      if ((o.op === 0x20 || o.op === 0x21 || o.op === 0x22) && o.imm === 3) stats.t1.lJlRefs++;
      if ((o.op === 0x20 || o.op === 0x21 || o.op === 0x22) && (o.imm === 2 || o.imm === irq32Loc)) {
        stats.t1.lIrqRefs++;
      }

      // ---------------- TRACK 1: I.poll() + l_jl budget ----------------
      // Pattern 1A: I.poll() followed by l_jl < (const N | local.get l_va); i32.or; (if ... end | br_if)
      // I.poll() in mem32 with hasPtrs(): local.get irq32Loc; i32.load off=0
      // or without hasPtrs(): local.get 2; i32.wrap_i64; i32.load off=0
      const isPoll2 =
        o.op === 0x20 && o.imm === irq32Loc && irq32Loc >= 0 &&
        i + 1 < ops.length && ops[i + 1].op === 0x28 && ops[i + 1].mem?.offset === 0 && ops[i + 1].mem?.memidx === 0;
      const isPoll3 =
        o.op === 0x20 && o.imm === 2 &&
        i + 2 < ops.length && ops[i + 1].op === 0xa7 &&
        ops[i + 2].op === 0x28 && ops[i + 2].mem?.offset === 0 && ops[i + 2].mem?.memidx === 0;
      const isPollMem64 =
        o.op === 0x20 && o.imm === 2 &&
        i + 1 < ops.length && ops[i + 1].op === 0x28 && ops[i + 1].mem?.offset === 0 && ops[i + 1].mem?.memidx === 0;

      if (isPoll2 || isPoll3 || isPollMem64) {
        const pLen = isPoll3 ? 3 : 2;
        const j = i + pLen;
        // Check for immediate `local.get 3; (i64.const | local.get); i64.lt_u; i32.or`
        if (
          j + 4 < ops.length &&
          ops[j].op === 0x20 && ops[j].imm === 3 &&
          (ops[j + 1].op === 0x42 || ops[j + 1].op === 0x20) &&
          ops[j + 2].op === 0x54 && // i64.lt_u
          ops[j + 3].op === 0x72 // i32.or
        ) {
          stats.t1.pollSites++;
          stats.t1.budgetChecks++;
          if (o.loopDepth > 0) {
            stats.t1.pollSitesInLoop++;
            stats.t1.budgetChecksInLoop++;
          }
          const hotEnd = j + 4; // includes `if` or `br_if`
          const h = claim(claimedT1, i, hotEnd);
          stats.t1.hotOps += h.cOps;
          stats.t1.hotBytes += h.cBytes;
          stats.t1.hotLoopOps += h.cLoopOps;
          stats.t1.hotLoopBytes += h.cLoopBytes;
          stats.t1.ops += h.cOps;
          stats.t1.bytes += h.cBytes;
          stats.t1.loopOps += h.cLoopOps;
          stats.t1.loopBytes += h.cLoopBytes;
          // If it opens an `if ... exit; brExit; end`, claim the cold stop arm too!
          if (ops[hotEnd].op === 0x04) {
            const endIdx = findMatchingEnd(ops, hotEnd);
            if (endIdx > hotEnd && endIdx - hotEnd <= 20) {
              const cold = claim(claimedT1, hotEnd + 1, endIdx);
              stats.t1.ops += cold.cOps;
              stats.t1.bytes += cold.cBytes;
              stats.t1.loopOps += cold.cLoopOps;
              stats.t1.loopBytes += cold.cLoopBytes;
            }
          }
        }
      }

      // Pattern 1B: l_jl -= N or l_jl -= l_va (local.get 3; i64.const/local.get; i64.sub; local.set 3)
      if (
        o.op === 0x20 && o.imm === 3 &&
        i + 3 < ops.length &&
        (ops[i + 1].op === 0x42 || ops[i + 1].op === 0x20) &&
        ops[i + 2].op === 0x7d && // i64.sub
        ops[i + 3].op === 0x21 && ops[i + 3].imm === 3
      ) {
        stats.t1.budgetSubs++;
        if (o.loopDepth > 0) stats.t1.budgetSubsInLoop++;
        const r = claim(claimedT1, i, i + 3);
        stats.t1.hotOps += r.cOps;
        stats.t1.hotBytes += r.cBytes;
        stats.t1.hotLoopOps += r.cLoopOps;
        stats.t1.hotLoopBytes += r.cLoopBytes;
        stats.t1.ops += r.cOps;
        stats.t1.bytes += r.cBytes;
        stats.t1.loopOps += r.cLoopOps;
        stats.t1.loopBytes += r.cLoopBytes;
      }

      // Pattern 1C: l_jl += refund (local.get 3; i64.const R; i64.add; local.set 3)
      if (
        o.op === 0x20 && o.imm === 3 &&
        i + 3 < ops.length &&
        ops[i + 1].op === 0x42 &&
        ops[i + 2].op === 0x7c && // i64.add
        ops[i + 3].op === 0x21 && ops[i + 3].imm === 3
      ) {
        stats.t1.budgetRefunds++;
        if (o.loopDepth > 0) stats.t1.budgetRefundsInLoop++;
        const r = claim(claimedT1, i, i + 3);
        stats.t1.ops += r.cOps;
        stats.t1.bytes += r.cBytes;
        stats.t1.loopOps += r.cLoopOps;
        stats.t1.loopBytes += r.cLoopBytes;
      }

      // Pattern 1D: return packing (local.get 3; i64.const 8; i64.shl)
      if (
        o.op === 0x20 && o.imm === 3 &&
        i + 2 < ops.length &&
        ops[i + 1].op === 0x42 && ops[i + 1].imm === 8n &&
        ops[i + 2].op === 0x86 // i64.shl
      ) {
        stats.t1.budgetReturnPack++;
        const r = claim(claimedT1, i, i + 2);
        stats.t1.ops += r.cOps;
        stats.t1.bytes += r.cBytes;
        stats.t1.loopOps += r.cLoopOps;
        stats.t1.loopBytes += r.cLoopBytes;
      }

      // ---------------- TRACK 2: FP payload vs FP guards ----------------
      if (PURE_SCALAR_FP_OPS.has(o.op)) {
        stats.t2.fpPayloadOps++;
        stats.t2.fpPayloadScalarOps++;
      } else if (PURE_CVT_FP_OPS.has(o.op)) {
        stats.t2.fpPayloadOps++;
        stats.t2.fpPayloadCvtOps++;
      } else if (o.op === 0xfd && PURE_SIMD_FP_SUBS.has(o.sub)) {
        stats.t2.fpPayloadOps++;
        stats.t2.fpPayloadSimdOps++;
        if (o.sub >= 0x105 && o.sub <= 0x108) stats.t2.fpPayloadFmaOps++;
      }

      // Reinterprets (cross-bank GPR <-> FP for exponent/NaN bit checks)
      if (o.op === 0xbc || o.op === 0xbd || o.op === 0xbe || o.op === 0xbf) {
        stats.t2.fpReinterprets++;
      }

      // FPCR / FPSR accesses: fpcr_off = 268 (33*8 + 4), fpsr_off = 272
      if (o.op === 0x29 && o.mem?.memidx === 0 && o.mem?.offset === 268) {
        stats.t2.fpcrLoads++;
        // Check if this is `fpEntry` (i64.load 268; i64.const mask; i64.and; i64.const flags; i64.ne; if ... end)
        if (
          i + 5 < ops.length &&
          ops[i + 1].op === 0x42 &&
          ops[i + 2].op === 0x83 && // i64.and
          ops[i + 3].op === 0x42 &&
          ops[i + 4].op === 0x52 && // i64.ne
          ops[i + 5].op === 0x04 // if
        ) {
          const flags = ops[i + 3].imm;
          if (flags === (0x1fn << 32n)) stats.t2.fpEntryL2++;
          else if (flags === (0x10n << 32n)) stats.t2.fpEntryL1++;
          const endIdx = findMatchingEnd(ops, i + 5);
          if (endIdx > i + 5) {
            const g = claim(claimedT2, Math.max(0, i - 1), endIdx);
            stats.t2.guardOps += g.cOps;
            stats.t2.guardBytes += g.cBytes;
            stats.t2.guardLoopOps += g.cLoopOps;
            stats.t2.guardLoopBytes += g.cLoopBytes;
          }
        }
      }
      if (o.op === 0x28 && o.mem?.memidx === 0 && o.mem?.offset === 268) stats.t2.fpcrLoads++;
      if (o.op === 0x28 && o.mem?.memidx === 0 && o.mem?.offset === 272) stats.t2.fpsrLoads++;
      if (o.op === 0x36 && o.mem?.memidx === 0 && o.mem?.offset === 272) {
        stats.t2.fpsrStores++;
        const g = claim(claimedT2, Math.max(0, i - 5), i);
        stats.t2.guardOps += g.cOps;
        stats.t2.guardBytes += g.cBytes;
        stats.t2.guardLoopOps += g.cLoopOps;
        stats.t2.guardLoopBytes += g.cLoopBytes;
      }

      // inRange / out-of-range bit-shift check (f64: shl 1; sub (2<<53); lt_u/ge_u ((0x7ff-3)<<53))
      if (
        o.op === 0x42 && o.imm === 1n &&
        i + 5 < ops.length &&
        ops[i + 1].op === 0x86 && // i64.shl
        ops[i + 2].op === 0x42 && (ops[i + 2].imm === (2n << 53n) || ops[i + 2].imm === (580n << 53n) || ops[i + 2].imm === (0x7ffn << 53n)) &&
        (ops[i + 3].op === 0x7d || ops[i + 3].op === 0x58) // i64.sub or i64.ge_u
      ) {
        stats.t2.inRangeChecks++;
        const spanEnd = ops[i + 3].op === 0x7d ? i + 5 : i + 3;
        const g = claim(claimedT2, Math.max(0, i - 1), spanEnd);
        stats.t2.guardOps += g.cOps;
        stats.t2.guardBytes += g.cBytes;
        stats.t2.guardLoopOps += g.cLoopOps;
        stats.t2.guardLoopBytes += g.cLoopBytes;
        // Also claim cold guard `if` arm if immediately following
        if (spanEnd + 1 < ops.length && ops[spanEnd + 1].op === 0x04) {
          const endIdx = findMatchingEnd(ops, spanEnd + 1);
          if (endIdx > spanEnd + 1 && endIdx - spanEnd <= 80) {
            const g2 = claim(claimedT2, spanEnd + 1, endIdx);
            stats.t2.guardOps += g2.cOps;
            stats.t2.guardBytes += g2.cBytes;
            stats.t2.guardLoopOps += g2.cLoopOps;
            stats.t2.guardLoopBytes += g2.cLoopBytes;
          }
        }
      }
      // f32 inRange: i32.const 1; i32.shl; i32.const (2<<24); i32.sub; i32.const ((0xff-3)<<24); i32.lt_u/ge_u
      if (
        o.op === 0x41 && o.imm === 1 &&
        i + 5 < ops.length &&
        ops[i + 1].op === 0x74 && // i32.shl
        ops[i + 2].op === 0x41 && (ops[i + 2].imm === (2 << 24) || ops[i + 2].imm === ((0xff << 24) | 0))
      ) {
        stats.t2.inRangeChecks++;
        const spanEnd = ops[i + 3].op === 0x6b ? i + 5 : i + 3;
        const g = claim(claimedT2, Math.max(0, i - 1), spanEnd);
        stats.t2.guardOps += g.cOps;
        stats.t2.guardBytes += g.cBytes;
        stats.t2.guardLoopOps += g.cLoopOps;
        stats.t2.guardLoopBytes += g.cLoopBytes;
        if (spanEnd + 1 < ops.length && ops[spanEnd + 1].op === 0x04) {
          const endIdx = findMatchingEnd(ops, spanEnd + 1);
          if (endIdx > spanEnd + 1 && endIdx - spanEnd <= 80) {
            const g2 = claim(claimedT2, spanEnd + 1, endIdx);
            stats.t2.guardOps += g2.cOps;
            stats.t2.guardBytes += g2.cBytes;
            stats.t2.guardLoopOps += g2.cLoopOps;
            stats.t2.guardLoopBytes += g2.cLoopBytes;
          }
        }
      }

      // Finite check: (r - r) != 0.0 -> local.tee ft; local.get ft; f64.sub/f32.sub; f64.const 0/f32.const 0; f64.ne/f32.ne; if ... end
      if (
        (o.op === 0xa1 || o.op === 0x93) &&
        i >= 2 &&
        ops[i - 2].op === 0x22 && ops[i - 1].op === 0x20 && ops[i - 2].imm === ops[i - 1].imm &&
        i + 3 < ops.length &&
        ((ops[i + 1].op === 0x44 && ops[i + 1].imm.bits === 0n && ops[i + 2].op === 0x62) ||
         (ops[i + 1].op === 0x43 && ops[i + 1].imm.bits === 0 && ops[i + 2].op === 0x5c)) &&
        ops[i + 3].op === 0x04
      ) {
        stats.t2.finiteSubChecks++;
        const endIdx = findMatchingEnd(ops, i + 3);
        const g = claim(claimedT2, i - 1, endIdx > i + 3 ? endIdx : i + 3);
        stats.t2.guardOps += g.cOps;
        stats.t2.guardBytes += g.cBytes;
        stats.t2.guardLoopOps += g.cLoopOps;
        stats.t2.guardLoopBytes += g.cLoopBytes;
      }

      // NaN self-check: local.get/tee X; local.get X; f64.ne / f32.ne / f64x2.ne / f32x4.ne
      if (
        (o.op === 0x62 || o.op === 0x5c || (o.op === 0xfd && (o.sub === 0x48 || o.sub === 0x42))) &&
        i >= 2 &&
        (ops[i - 2].op === 0x20 || ops[i - 2].op === 0x22) &&
        ops[i - 1].op === 0x20 &&
        ops[i - 2].imm === ops[i - 1].imm
      ) {
        stats.t2.nanSelfChecks++;
        let endIdx = i;
        if (i + 1 < ops.length && ops[i + 1].op === 0x04) {
          const e2 = findMatchingEnd(ops, i + 1);
          if (e2 > i + 1 && e2 - i <= 50) endIdx = e2;
        } else if (i + 2 < ops.length && ops[i + 1].op === 0xfd && ops[i + 1].sub === 0x53 && ops[i + 2].op === 0x04) {
          const e2 = findMatchingEnd(ops, i + 2);
          if (e2 > i + 2 && e2 - i <= 50) endIdx = e2;
        }
        const g = claim(claimedT2, i - 1, endIdx);
        stats.t2.guardOps += g.cOps;
        stats.t2.guardBytes += g.cBytes;
        stats.t2.guardLoopOps += g.cLoopOps;
        stats.t2.guardLoopBytes += g.cLoopBytes;
      }

      // Scalar FP segment/run factor-min check: f64.const 1.0; local.get r; f64.abs; local.get r; f64.const 0.0; f64.eq; select; [local.get min; f64.min]; local.set min
      if (
        ((o.op === 0x44 && o.imm.bits === 0x3ff0000000000000n) ||
         (o.op === 0x43 && o.imm.bits === 0x3f800000)) &&
        i + 7 < ops.length &&
        (ops[i + 2].op === 0x99 || ops[i + 2].op === 0x8b) && // f64/f32.abs
        (ops[i + 5].op === 0x61 || ops[i + 5].op === 0x5b) && // f64/f32.eq
        ops[i + 6].op === 0x1b // select
      ) {
        stats.t2.segFactorChecks++;
        const endK = (i + 9 < ops.length && (ops[i + 8].op === 0xa4 || ops[i + 8].op === 0x96)) ? i + 9 : i + 7;
        const g = claim(claimedT2, i, endK);
        stats.t2.guardOps += g.cOps;
        stats.t2.guardBytes += g.cBytes;
        stats.t2.guardLoopOps += g.cLoopOps;
        stats.t2.guardLoopBytes += g.cLoopBytes;
      }

      // Scalar FP segment/run end-of-run check: f64.const +Inf; f64.lt; [local.get min; f64.const 0x1p-450/510; f64.ge; i32.and]; i32.eqz; if ... rollback ... end
      if (
        ((o.op === 0x44 && o.imm.bits === 0x7ff0000000000000n) ||
         (o.op === 0x43 && o.imm.bits === 0x7f800000)) &&
        i + 3 < ops.length &&
        (ops[i + 1].op === 0x63 || ops[i + 1].op === 0x5d) // f64.lt / f32.lt
      ) {
        stats.t2.segEndChecks++;
        let k = i + 2;
        if (k + 4 < ops.length && ops[k + 3].op === 0x71) k += 4; // optional min check + i32.and
        if (k < ops.length && ops[k].op === 0x45) k++; // i32.eqz
        let endIdx = k;
        if (k < ops.length && ops[k].op === 0x04) {
          const e2 = findMatchingEnd(ops, k);
          if (e2 > k && e2 - k <= 60) endIdx = e2;
        }
        const g = claim(claimedT2, Math.max(0, i - 1), endIdx);
        stats.t2.guardOps += g.cOps;
        stats.t2.guardBytes += g.cBytes;
        stats.t2.guardLoopOps += g.cLoopOps;
        stats.t2.guardLoopBytes += g.cLoopBytes;
      }

      // SIMD noFlagMask bitmask check: i32x4.bitmask (0xb1) / i64x2.bitmask (0xd1); i32.const 15|3; i32.ne; if ... end
      if (
        o.op === 0xfd && (o.sub === 0xb1 || o.sub === 0xd1) &&
        i + 3 < ops.length &&
        ops[i + 1].op === 0x41 && (ops[i + 1].imm === 15 || ops[i + 1].imm === 3) &&
        ops[i + 2].op === 0x47 && // i32.ne
        ops[i + 3].op === 0x04 // if
      ) {
        stats.t2.noFlagMaskBitmasks++;
        const endIdx = findMatchingEnd(ops, i + 3);
        const startBack = Math.max(0, i - 14);
        const g = claim(claimedT2, startBack, endIdx > i + 3 ? endIdx : i + 3);
        stats.t2.guardOps += g.cOps;
        stats.t2.guardBytes += g.cBytes;
        stats.t2.guardLoopOps += g.cLoopOps;
        stats.t2.guardLoopBytes += g.cLoopBytes;
      }

      // fpToInt range check: f64.const (lo); f64.gt; local.get fr; f64.const (hi); f64.lt; i32.and; i32.eqz; if ...
      if (
        o.op === 0x44 &&
        (o.imm.v === -1.0 || o.imm.v === -2147483649.0 || o.imm.v === -9223372036854775808.0 - 2048.0) &&
        i + 7 < ops.length &&
        ops[i + 1].op === 0x64 && // f64.gt
        ops[i + 4].op === 0x63 && // f64.lt
        ops[i + 5].op === 0x71 // i32.and
      ) {
        stats.t2.fpToIntRangeChecks++;
        let endIdx = i + 6;
        if (i + 7 < ops.length && ops[i + 6].op === 0x45 && ops[i + 7].op === 0x04) {
          // Only claim up to the `else` (the saturation/IOC arm, NOT the actual trunc in else!)
          let d = 0;
          for (let m = i + 7; m < ops.length; m++) {
            if (ops[m].op === 0x02 || ops[m].op === 0x03 || ops[m].op === 0x04) d++;
            else if (ops[m].op === 0x05 && d === 1) {
              endIdx = m;
              break;
            } else if (ops[m].op === 0x0b) {
              d--;
              if (d === 0) {
                endIdx = m;
                break;
              }
            }
          }
        }
        const g = claim(claimedT2, Math.max(0, i - 1), endIdx);
        stats.t2.guardOps += g.cOps;
        stats.t2.guardBytes += g.cBytes;
        stats.t2.guardLoopOps += g.cLoopOps;
        stats.t2.guardLoopBytes += g.cLoopBytes;
      }

      // fmaSoft Veltkamp split constant: 134217729.0 (2^27 + 1)
      if (o.op === 0x44 && o.imm.v === 134217729.0) {
        stats.t2.fmaSoftSplits++;
      }

      // fpSlow call_indirect (in table mode): preceded by 4 pushes (x, cpu, raw, pc) -> call_indirect
      if (o.op === 0x11 && i >= 6 && ops[i + 1]?.op === 0x1a) {
        // Check if this is inside an FP cold path (args: local.get 0, local.get 1, i64.const raw, i64.const pc, i32.const/i64.const fn)
        if (
          ops[i - 5].op === 0x20 && ops[i - 5].imm === 0 &&
          ops[i - 4].op === 0x20 && ops[i - 4].imm === 1 &&
          ops[i - 3].op === 0x42 && ops[i - 2].op === 0x42
        ) {
          stats.t2.fpSlowCalls++;
        }
      }

      // ---------------- TRACK 3: SMC / checkedEntry / hw_perm / chainOut ----------------
      // Pattern 3A: checkedEntry block.op + tgen vs tlb_x[0/1].gen check:
      //   ptrCpu; i32.load off=at+op; i32.const b.op; i32.ne;
      //   ptrCpu; i64.load off=at+tgen; local.tee l_tg;
      //   ptrCpu; i64.load off=set; i64.ne;
      //   local.get l_tg; ptrCpu; i64.load off=set+24; i64.ne; i32.and; i32.or; if ... end
      if (
        o.op === 0x28 && o.mem?.memidx === 0 && // i32.load block.op
        i + 15 < ops.length &&
        ops[i + 1].op === 0x41 && // i32.const b.op
        ops[i + 2].op === 0x47 && // i32.ne
        ops[i + 4].op === 0x29 && // i64.load block.tgen
        ops[i + 5].op === 0x22 && // local.tee l_tg
        ops[i + 7].op === 0x29 && // i64.load tlb_x[0].gen
        ops[i + 8].op === 0x52 && // i64.ne
        ops[i + 9].op === 0x20 && ops[i + 9].imm === ops[i + 5].imm && // local.get l_tg
        ops[i + 11].op === 0x29 && // i64.load tlb_x[1].gen
        ops[i + 12].op === 0x52 && // i64.ne
        ops[i + 13].op === 0x71 && // i32.and
        ops[i + 14].op === 0x72 && // i32.or
        ops[i + 15].op === 0x04 // if
      ) {
        stats.t3.checkedEntrySites++;
        if (o.loopDepth > 0) stats.t3.checkedEntryInLoop++;
        let startIdx = Math.max(0, i - 1);
        let endIdx = findMatchingEnd(ops, i + 15);
        if (endIdx < 0) endIdx = i + 15;
        // Check if wrapped in `if ((l_g & bit) == 0) { ... l_g |= bit; }`
        if (
          startIdx >= 5 &&
          ops[startIdx - 1].op === 0x04 &&
          ops[startIdx - 2].op === 0x50 && // i64.eqz
          ops[startIdx - 3].op === 0x83 && // i64.and
          ops[startIdx - 4].op === 0x42 && // i64.const bit
          ops[startIdx - 5].op === 0x20 // local.get l_g
        ) {
          startIdx = startIdx - 5;
          const outerEnd = findMatchingEnd(ops, i - 2);
          if (outerEnd > endIdx) endIdx = outerEnd;
        }
        const r = claim(claimedT3, startIdx, endIdx);
        stats.t3.checkedEntryOps += r.cOps;
        stats.t3.checkedEntryBytes += r.cBytes;
        stats.t3.checkedEntryLoopOps += r.cLoopOps;
        stats.t3.checkedEntryLoopBytes += r.cLoopBytes;
      }

      // Pattern 3B: hwPermProbe: i32.load8_u off=0 mem0; i32.const (1|2); i32.and; i32.const (1|2); i32.xor
      if (
        o.op === 0x2d && o.mem?.memidx === 0 && o.mem?.offset === 0 &&
        i + 4 < ops.length &&
        ops[i + 1].op === 0x41 && (ops[i + 1].imm === 1 || ops[i + 1].imm === 2) &&
        ops[i + 2].op === 0x71 && // i32.and
        ops[i + 3].op === 0x41 && ops[i + 3].imm === ops[i + 1].imm &&
        ops[i + 4].op === 0x73 // i32.xor
      ) {
        if (ops[i + 1].imm === 1) {
          stats.t3.hwPermReadProbes++;
        } else {
          stats.t3.hwPermWriteProbes++;
          // Approximate write probe cost (5 ops: load8_u + and 2 + xor 2; plus addr compute ~5 ops)
          const r = claim(claimedT3, Math.max(0, i - 5), i + 4);
          stats.t3.hwPermWriteProbeOps += r.cOps;
          stats.t3.hwPermWriteProbeBytes += r.cBytes;
        }
      }

      // Pattern 3C: chainOut tailCallSlot (`return_call_indirect`)
      if (o.op === 0x13) {
        stats.t3.chainTailIndirectSites++;
      }
      // Pattern 3D: chainOut xfer 2-way probe (`i32.const 3; i32.shl; local.get X; i32.const 8; i32.shr_u; i32.xor`)
      if (
        o.op === 0x41 && o.imm === 3 &&
        i + 5 < ops.length &&
        ops[i + 1].op === 0x74 && // i32.shl
        ops[i + 2].op === 0x20 &&
        ops[i + 3].op === 0x41 && ops[i + 3].imm === 8 &&
        ops[i + 4].op === 0x76 && // i32.shr_u
        ops[i + 5].op === 0x73 // i32.xor
      ) {
        stats.t3.xferLookups++;
      }
    }
  }
}

async function main() {
  const analyzeOnly = process.argv.includes("--analyze-only");
  const cases = loadAll45Cases();
  console.error(`[audit-45] Found ${cases.length} benchmark cases (30 corpus + 9 e2e + 6 core)`);

  let runResults;
  let winchResults;
  const fpCases = cases.filter((c) => FP_FOCUS.has(c.name));

  if (analyzeOnly && existsSync(join(DUMP_ROOT, "cranelift"))) {
    console.error(`[audit-45] Re-analyzing existing dump at ${DUMP_ROOT}`);
    runResults = cases.map((c) => {
      const safeName = c.name.replace(/\//g, "_");
      return { case: c, safeName, dumpDir: join(DUMP_ROOT, "cranelift", safeName), ok: true, parsed: null };
    });
    winchResults = fpCases.map((c) => {
      const safeName = c.name.replace(/\//g, "_");
      return { case: c, safeName, dumpDir: join(DUMP_ROOT, "winch", safeName), ok: true };
    });
  } else {
    rmSync(DUMP_ROOT, { recursive: true, force: true });
    mkdirSync(DUMP_ROOT, { recursive: true });

    // 1. Dump Cranelift JIT modules across all 45 benchmarks in parallel
    const t0 = Date.now();
    runResults = await runPool(cases, 6, async (c) => {
      const safeName = c.name.replace(/\//g, "_");
      const dumpDir = join(DUMP_ROOT, "cranelift", safeName);
      mkdirSync(dumpDir, { recursive: true });
      const elfAbs = resolve(REPO_ROOT, c.elf);
      const args = [
        "run",
        "--backend",
        "cranelift",
        "--wasm",
        DEFAULT_PATHS.jitWasm,
        "--json",
        "--quiet-guest",
        "--dump-jit",
        dumpDir,
        "--",
        elfAbs,
        ...(c.bench_args ?? []),
      ];
      const r = await runCmd(DEFAULT_PATHS.wasmtimeBin, args);
      let parsed = null;
      try {
        const lines = r.stdout.trim().split(/\r?\n/).filter((l) => l.startsWith("{"));
        if (lines.length) parsed = JSON.parse(lines[lines.length - 1]);
      } catch {}
      return { case: c, safeName, dumpDir, ok: r.code === 0 && parsed !== null, parsed, stderr: r.stderr.slice(0, 200) };
    });
    console.error(`[audit-45] Cranelift dump finished in ${((Date.now() - t0) / 1000).toFixed(1)}s`);

    // Also dump Winch for the 8 FP-focus benchmarks to measure fmaSoft!
    winchResults = await runPool(fpCases, 4, async (c) => {
      const safeName = c.name.replace(/\//g, "_");
      const dumpDir = join(DUMP_ROOT, "winch", safeName);
      mkdirSync(dumpDir, { recursive: true });
      const elfAbs = resolve(REPO_ROOT, c.elf);
      const args = [
        "run",
        "--backend",
        "winch",
        "--wasm",
        DEFAULT_PATHS.jitWasm,
        "--json",
        "--quiet-guest",
        "--dump-jit",
        dumpDir,
        "--",
        elfAbs,
        ...(c.bench_args ?? []),
      ];
      const r = await runCmd(DEFAULT_PATHS.wasmtimeBin, args);
      return { case: c, safeName, dumpDir, ok: r.code === 0 };
    });
  }

  // 2. Audit all dumped modules & ELFs
  const total = createStats();
  const perCase = [];
  const elfSummary = { totalElfs: 0, roOnlyElfs: 0, rwxElfs: 0, totalRoExecPages: 0, totalRwxExecPages: 0 };

  for (const rr of runResults) {
    const c = rr.case;
    const cs = createStats();
    const files = existsSync(rr.dumpDir)
      ? readdirSync(rr.dumpDir).filter((f) => f.endsWith(".wasm")).sort()
      : [];
    for (const f of files) {
      const bytes = readFileSync(join(rr.dumpDir, f));
      analyzeModule(bytes, cs);
    }
    mergeStats(total, cs);

    const elf = auditElfSegments(c.elf);
    elfSummary.totalElfs++;
    if (elf.rwxExecPages === 0) elfSummary.roOnlyElfs++;
    else elfSummary.rwxElfs++;
    elfSummary.totalRoExecPages += elf.roExecPages ?? 0;
    elfSummary.totalRwxExecPages += elf.rwxExecPages ?? 0;

    perCase.push({
      name: c.name,
      suite: c.suite,
      category: c.category,
      ok: rr.ok,
      mips: rr.parsed?.mips ?? 0,
      instret: rr.parsed?.instret ?? 0,
      exec_ms: (rr.parsed?.timing_ns?.guest_run_ns ?? 0) / 1e6,
      elf,
      stats: cs,
    });
  }

  // Audit Winch FP focus
  const winchFp = [];
  for (const wr of winchResults) {
    const cs = createStats();
    const files = existsSync(wr.dumpDir)
      ? readdirSync(wr.dumpDir).filter((f) => f.endsWith(".wasm")).sort()
      : [];
    for (const f of files) analyzeModule(readFileSync(join(wr.dumpDir, f)), cs);
    winchFp.push({ name: wr.case.name, stats: cs });
  }

  const outPath = join(HERE, "audit-45-report.json");
  writeFileSync(
    outPath,
    JSON.stringify({ total, elfSummary, perCase, winchFp }, null, 2),
  );

  // Print concise executive summary to stdout
  const pct = (a, b) => (b > 0 ? ((a / b) * 100).toFixed(2) + "%" : "0.00%");
  console.log("=== 45-BENCHMARK AGGREGATE AUDIT (Cranelift + CAP_HW_MMU) ===");
  console.log(
    `Modules: ${total.modules} | Funcs: ${total.functions} | Total Wasm: ${(total.totalBytes / 1024).toFixed(1)} KiB | Code: ${(total.codeBytes / 1024).toFixed(1)} KiB | Total Ops: ${total.totalOps.toLocaleString()} | Loop Ops: ${total.loopOps.toLocaleString()} (${pct(total.loopOps, total.totalOps)})`,
  );
  console.log("");
  console.log("--- TRACK 1: l_jl Budget + I.poll() Overhead ---");
  console.log(
    `Poll+Budget check sites: ${total.t1.budgetChecks} (${total.t1.budgetChecksInLoop} in loops) | Subs: ${total.t1.budgetSubs} (${total.t1.budgetSubsInLoop} in loops) | Refunds: ${total.t1.budgetRefunds} | RetPacks: ${total.t1.budgetReturnPack}`,
  );
  console.log(
    `Total T1 Ops: ${total.t1.ops.toLocaleString()} (${pct(total.t1.ops, total.totalOps)} of all ops) | Bytes: ${(total.t1.bytes / 1024).toFixed(1)} KiB (${pct(total.t1.bytes, total.codeBytes)} of code)`,
  );
  console.log(
    `Hot-path T1 Ops: ${total.t1.hotOps.toLocaleString()} (${pct(total.t1.hotOps, total.totalOps)}) | In-Loop T1 Ops: ${total.t1.loopOps.toLocaleString()} (${pct(total.t1.loopOps, total.loopOps)} of loop ops) | In-Loop Hot T1 Ops: ${total.t1.hotLoopOps.toLocaleString()} (${pct(total.t1.hotLoopOps, total.loopOps)})`,
  );
  console.log(`Raw local refs: l_jl=${total.t1.lJlRefs.toLocaleString()}, l_irq/l_irq32=${total.t1.lIrqRefs.toLocaleString()}`);

  console.log("");
  console.log("--- TRACK 2: FP Guards & Canonicalization (Focus Benchmarks) ---");
  console.log("Benchmark            | FP Ops (Sc/Vec/FMA/Cvt) | fpEntry(L1/L2) | inRange | NaN | FinSub | SegFac/End | fpToInt | fpSlow | GuardOps (% total | guard:payload)");
  for (const pc of perCase) {
    if (!FP_FOCUS.has(pc.name)) continue;
    const t2 = pc.stats.t2;
    const ratio = t2.fpPayloadOps > 0 ? (t2.guardOps / t2.fpPayloadOps).toFixed(2) + "x" : "-";
    console.log(
      `${pc.name.padEnd(20)} | ${String(t2.fpPayloadOps).padStart(5)} (${t2.fpPayloadScalarOps}/${t2.fpPayloadSimdOps}/${t2.fpPayloadFmaOps}/${t2.fpPayloadCvtOps})`.padEnd(46) +
      `| ${t2.fpEntryL1}/${t2.fpEntryL2}`.padEnd(17) +
      `| ${String(t2.inRangeChecks).padStart(7)} ` +
      `| ${String(t2.nanSelfChecks).padStart(3)} ` +
      `| ${String(t2.finiteSubChecks).padStart(6)} ` +
      `| ${t2.segFactorChecks}/${t2.segEndChecks}`.padEnd(12) +
      `| ${String(t2.fpToIntRangeChecks).padStart(7)} ` +
      `| ${String(t2.fpSlowCalls).padStart(6)} ` +
      `| ${t2.guardOps} (${pct(t2.guardOps, pc.stats.totalOps)} | ${ratio})`,
    );
  }
  console.log("Winch FP Focus (fmaSoft Veltkamp splits & guard ops):");
  for (const wf of winchFp) {
    const t2 = wf.stats.t2;
    console.log(
      `  ${wf.name.padEnd(20)}: totalOps=${wf.stats.totalOps}, fpPayload=${t2.fpPayloadOps}, fmaSoftSplits=${t2.fmaSoftSplits}, inRange=${t2.inRangeChecks}, fpSlow=${t2.fpSlowCalls}, guardOps=${t2.guardOps} (${pct(t2.guardOps, wf.stats.totalOps)})`,
    );
  }

  console.log("");
  console.log("--- TRACK 3: SMC / checkedEntry / hw_perm / ELF RO-.text ---");
  console.log(
    `ELFs: ${elfSummary.roOnlyElfs}/${elfSummary.totalElfs} are 100% RO .text (PF_X && !PF_W)! RO exec pages: ${elfSummary.totalRoExecPages}, RWX exec pages: ${elfSummary.totalRwxExecPages}`,
  );
  console.log(
    `checkedEntry (block.op+tgen+l_g) sites: ${total.t3.checkedEntrySites} (${total.t3.checkedEntryInLoop} in loops) | Ops: ${total.t3.checkedEntryOps.toLocaleString()} (${pct(total.t3.checkedEntryOps, total.totalOps)} of all ops, ${pct(total.t3.checkedEntryLoopOps, total.loopOps)} of loop ops) | Bytes: ${(total.t3.checkedEntryBytes / 1024).toFixed(1)} KiB (${pct(total.t3.checkedEntryBytes, total.codeBytes)} of code)`,
  );
  console.log(
    `chainOut xfer lookups: ${total.t3.xferLookups} | return_call_indirect sites: ${total.t3.chainTailIndirectSites}`,
  );
  console.log(
    `hwPermProbe: read=${total.t3.hwPermReadProbes.toLocaleString()}, write=${total.t3.hwPermWriteProbes.toLocaleString()} (write probe ops=${total.t3.hwPermWriteProbeOps.toLocaleString()}, ${pct(total.t3.hwPermWriteProbeOps, total.totalOps)})`,
  );
  console.log(`Report saved to ${outPath}`);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
