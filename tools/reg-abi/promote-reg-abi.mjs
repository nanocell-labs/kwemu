#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
// Wave 11 Track 5: Real Wasm-to-Wasm Multi-Value Register-Passing ABI Promoter.
//
// Transforms real dumped kwemu Super-Modules (`super.wasm` from `e2e_sqlite`,
// `e2e_chess`, `e2e_quickjs`, `json_parse`, etc.) into valid Multi-Value
// Register-Passing ABI Super-Modules:
//   - Preserves 100% legacy `KW_ABI_VERSION 9` compatibility via thin exported
//     wrappers `f0..f{M-1}: (x, cpu, irqp, jl) -> i64` that load K promoted
//     registers ONCE on entry, call the internal promoted Reg-ABI graph, and
//     flush K registers ONCE on final exit.
//   - Deletes prologue `kw_regs` loads and epilogue `kw_regs` stores for all K
//     promoted registers inside every internal worker function.
//   - Rewrites every direct `return_call` (chainOut + v2_xfer + v2 dispatcher)
//     and native `BL`/`RET` `call`/`return` to pass & return the K promoted
//     registers directly in Wasm Multi-Value parameters/results (hardware ARM64
//     registers in Cranelift!).
//   - Materializes cold-path `mem 0` spill/reload around `call_indirect`
//     (`opexec.jitGeneric`) and `return_call_indirect` (`chainOut` fallback)
//     for 100% architectural exactness.
//   - Supports BOTH `--ctx 4` (`(x, cpu, irqp, jl, r0..r{K-1})`) and `--ctx 1`
//     (`(jl, r0..r{K-1})` with Super-Module globals `$g_x32/$g_cpu32/$g_irq32`
//     + `$g_x64/$g_cpu64/$g_irq64`).

import { readFileSync, writeFileSync, existsSync, mkdirSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { resolve, basename, join } from "node:path";
import { parseWasmModule, analyzeFunc, slotName } from "./audit-reg-abi.mjs";

const ENC = new TextEncoder();

// ---- Wasm Binary Encoder Helpers --------------------------------------------

function uleb(v) {
  const out = [];
  let n = v >>> 0;
  do {
    let b = n & 0x7f;
    n >>>= 7;
    if (n !== 0) b |= 0x80;
    out.push(b);
  } while (n !== 0);
  return out;
}

function ulebBig(v) {
  const out = [];
  let n = BigInt(v);
  do {
    let b = Number(n & 0x7fn);
    n >>= 7n;
    if (n !== 0n) b |= 0x80;
    out.push(b);
  } while (n !== 0n);
  return out;
}

function sleb32(v) {
  const out = [];
  let n = v | 0;
  while (true) {
    const b = n & 0x7f;
    n >>= 7;
    if ((n === 0 && (b & 0x40) === 0) || (n === -1 && (b & 0x40) !== 0)) {
      out.push(b);
      break;
    }
    out.push(b | 0x80);
  }
  return out;
}

function encodeStr(s) {
  const b = ENC.encode(s);
  return [...uleb(b.length), ...b];
}

function encodeSectionBytes(id, payloadBytes) {
  const hdr = [id, ...uleb(payloadBytes.length)];
  const out = new Uint8Array(hdr.length + payloadBytes.length);
  out.set(hdr, 0);
  out.set(payloadBytes, hdr.length);
  return out;
}

function concatBytes(chunks) {
  let total = 0;
  for (const c of chunks) total += c.length;
  const out = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.length;
  }
  return out;
}

function emitLocalGet(idx) {
  return [0x20, ...uleb(idx)];
}
function emitLocalSet(idx) {
  return [0x21, ...uleb(idx)];
}
function emitGlobalGet(idx) {
  return [0x23, ...uleb(idx)];
}
function emitGlobalSet(idx) {
  return [0x24, ...uleb(idx)];
}
function emitI64Load0(offset) {
  return [0x29, 0x03, ...ulebBig(offset)];
}
function emitI64Store0(offset) {
  return [0x37, 0x03, ...ulebBig(offset)];
}

// Re-read raw sections of a Wasm binary so we can preserve imports/globals verbatim.
function readRawSections(buf) {
  const sections = [];
  let pos = 8;
  while (pos < buf.length) {
    const id = buf[pos++];
    let len = 0;
    let shift = 0;
    while (true) {
      const b = buf[pos++];
      len |= (b & 0x7f) << shift;
      if ((b & 0x80) === 0) break;
      shift += 7;
    }
    sections.push({ id, payload: buf.subarray(pos, pos + len) });
    pos += len;
  }
  return sections;
}

// ---- Core Function Rewriter -------------------------------------------------

/**
 * Promote a real dumped Super-Module `.wasm` to Multi-Value Register-Passing ABI.
 * @param {Uint8Array} srcBuf - Original Super-Module `.wasm` bytes
 * @param {object} opts
 * @param {number[]} opts.regs - Guest GPR slots to promote (0..30 = x0..x30, 31 = sp)
 * @param {number} opts.ctxParams - 4 (`x,cpu,irqp,jl`) or 1 (`jl` + globals)
 */
export function promoteSuperModule(srcBuf, { regs, ctxParams = 1 }) {
  const K = regs.length;
  if (ctxParams !== 4 && ctxParams !== 1) {
    throw new Error(`ctxParams must be 4 or 1, got ${ctxParams}`);
  }
  const mod = parseWasmModule(srcBuf);
  const rawSections = readRawSections(srcBuf);
  const analyses = mod.bodies.map((b, i) => analyzeFunc(b, i));

  // Verify every function in the Super-Module uses type 0 (`(i64*4)->i64`)
  const nFuncs = mod.bodies.length;
  const isPromotedFn = mod.funcTypeIdxs.map((ti) => ti === 0);
  if (isPromotedFn.some((x) => !x)) {
    throw new Error("Unexpected non-type-0 internal function in Super-Module");
  }

  // ---- 1. Type Section ----
  // Keep all original types (type 0 = `(i64*4)->i64` for thin wrappers & table 0),
  // append `regTypeIdx` = `(i64*(ctxParams+K)) -> (i64*(1+K))`.
  const regTypeIdx = mod.types.length;
  const typesPayload = [...uleb(mod.types.length + 1)];
  for (const t of mod.types) {
    typesPayload.push(0x60, ...uleb(t.params.length), ...t.params, ...uleb(t.results.length), ...t.results);
  }
  typesPayload.push(
    0x60,
    ...uleb(ctxParams + K),
    ...new Array(ctxParams + K).fill(0x7e),
    ...uleb(1 + K),
    ...new Array(1 + K).fill(0x7e)
  );

  // ---- 2. Imports Section (verbatim) ----
  const impSec = rawSections.find((s) => s.id === 2);

  // ---- 3. Globals Section ----
  // Keep all original globals verbatim; if ctxParams === 1, append 6 globals:
  //   gX32 (i32), gCpu32 (i32), gIrq32 (i32), gX64 (i64), gCpu64 (i64), gIrq64 (i64)
  const origGlobCount = mod.globals.length;
  const gX32 = origGlobCount;
  const gCpu32 = origGlobCount + 1;
  const gIrq32 = origGlobCount + 2;
  const gX64 = origGlobCount + 3;
  const gCpu64 = origGlobCount + 4;
  const gIrq64 = origGlobCount + 5;

  const origGlobSec = rawSections.find((s) => s.id === 6);
  let globPayload;
  if (ctxParams === 1) {
    // Strip leading count ULEB from original globals payload
    let off = 0;
    if (origGlobSec) {
      while ((origGlobSec.payload[off++] & 0x80) !== 0) {}
    }
    const existingBytes = origGlobSec ? Array.from(origGlobSec.payload.subarray(off)) : [];
    globPayload = [...uleb(origGlobCount + 6), ...existingBytes];
    for (let i = 0; i < 3; i++) globPayload.push(0x7f, 0x01, 0x41, 0x00, 0x0b); // mut i32 = 0
    for (let i = 0; i < 3; i++) globPayload.push(0x7e, 0x01, 0x42, 0x00, 0x0b); // mut i64 = 0
  } else {
    globPayload = origGlobSec ? Array.from(origGlobSec.payload) : null;
  }

  // ---- 4. Exports & Thin Legacy Wrappers + 1 Shared Cold Indirect Trampoline ----
  // Exported functions `f0..f{M-1}` get thin type-0 wrappers at indices `nFuncs .. nFuncs+M-1`.
  // One shared `$cold_indirect_tramp` at index `nFuncs + M` handles EVERY cold `return_call_indirect`
  // fallback across the entire Super-Module (1 instruction `return_call $cold_indirect_tramp` at
  // every site instead of inlining `6*K` spill+reload ops per function!).
  const exportedFuncs = mod.exportList.filter((e) => e.kind === 0);
  const hasTable = mod.imports.some((im) => im.kind === 1);
  const coldTrampIdx = nFuncs + exportedFuncs.length;
  const totalFuncs = nFuncs + exportedFuncs.length + (hasTable ? 1 : 0);

  // Type for `$cold_indirect_tramp`:
  //   4-ctx: `(x, cpu, irqp, jl, tidx: i32, r0..r{K-1}) -> (ret, r0..r{K-1})`
  //   1-ctx: `(jl, tidx: i32, r0..r{K-1}) -> (ret, r0..r{K-1})`
  const coldTrampTypeIdx = regTypeIdx + 1;
  if (hasTable) {
    // Re-encode type section count (+2 types: regTypeIdx and coldTrampTypeIdx)
    const t2 = [...uleb(mod.types.length + 2)];
    for (const t of mod.types) {
      t2.push(0x60, ...uleb(t.params.length), ...t.params, ...uleb(t.results.length), ...t.results);
    }
    t2.push(
      0x60,
      ...uleb(ctxParams + K),
      ...new Array(ctxParams + K).fill(0x7e),
      ...uleb(1 + K),
      ...new Array(1 + K).fill(0x7e)
    );
    t2.push(
      0x60,
      ...uleb(ctxParams + 1 + K),
      ...new Array(ctxParams).fill(0x7e),
      0x7f, // tidx: i32
      ...new Array(K).fill(0x7e),
      ...uleb(1 + K),
      ...new Array(1 + K).fill(0x7e)
    );
    typesPayload.length = 0;
    typesPayload.push(...t2);
  }

  const funcPayload = [...uleb(totalFuncs)];
  for (let i = 0; i < nFuncs; i++) funcPayload.push(...uleb(regTypeIdx));
  for (let i = 0; i < exportedFuncs.length; i++) funcPayload.push(...uleb(0)); // thin legacy wrapper
  if (hasTable) funcPayload.push(...uleb(coldTrampTypeIdx));

  const exportPayload = [...uleb(mod.exportList.length)];
  let wrapperCursor = nFuncs;
  for (const ex of mod.exportList) {
    if (ex.kind === 0) {
      exportPayload.push(...encodeStr(ex.name), 0x00, ...uleb(wrapperCursor++));
    } else {
      exportPayload.push(...encodeStr(ex.name), ex.kind, ...uleb(ex.idx));
    }
  }

  // ---- 5. Rewrite Internal Function Bodies `0 .. nFuncs-1` ----
  const stats = {
    funcsPromoted: nFuncs,
    thinWrappersAdded: exportedFuncs.length,
    prologueLoadsEliminated: 0,
    epilogueStoresEliminated: 0,
    directReturnCallsPromoted: 0,
    nativeBlCallsPromoted: 0,
    indirectFallbacksWrapped: 0,
    genericCallsWrapped: 0,
    origOps: 0,
    promotedOps: 0,
  };

  const regToParamSlot = new Map();
  for (let i = 0; i < K; i++) {
    regToParamSlot.set(regs[i], ctxParams + i);
  }

  const encodedBodies = [];

  for (let fi = 0; fi < nFuncs; fi++) {
    const body = mod.bodies[fi];
    const an = analyses[fi];
    const ops = body.ops;
    stats.origOps += ops.length;

    // Expand original declared local types into a flat array starting at local index 4
    const origLocalTypes = [];
    for (const grp of body.locals) {
      for (let c = 0; c < grp.count; c++) origLocalTypes.push(grp.valType);
    }

    // Build local index mapping from original local idx -> new local idx:
    //   New params:
    //     ctxParams === 4: 0=x, 1=cpu, 2=irqp, 3=jl, 4..4+K-1 = promoted regs
    //     ctxParams === 1: 0=jl, 1..K = promoted regs
    //   New declared locals:
    //     All original locals 4..end shifted by `localShift = (ctxParams + K) - 4`,
    //     EXCEPT locals mapped directly to promoted reg params still stay allocated (or
    //     remapped cleanly to param index `ctxParams + slotIdx` so prologue load & epilogue
    //     store vanish with ZERO copy!).
    const localShift = ctxParams + K - 4;
    const origToNewLocal = new Map();

    // Map original param 3 (jl) -> new jl param (`3` in 4-ctx, `0` in 1-ctx)
    if (ctxParams === 4) {
      origToNewLocal.set(0, 0);
      origToNewLocal.set(1, 1);
      origToNewLocal.set(2, 2);
      origToNewLocal.set(3, 3);
    } else {
      origToNewLocal.set(3, 0);
    }
    for (let l = 4; l < 4 + origLocalTypes.length; l++) {
      origToNewLocal.set(l, l + localShift);
    }

    // Identify prologue loads & epilogue stores of promoted registers to DELETE,
    // and bind those guest register locals directly to their incoming param index!
    const skipOpIdx = new Set();
    const regLocalBindings = new Map(); // slot -> original localIdx

    if (!an.isV2Dispatcher) {
      for (const pl of an.prologueLoads) {
        if (pl.kind === "gpr" && regToParamSlot.has(pl.slot)) {
          skipOpIdx.add(pl.opStartIdx);
          skipOpIdx.add(pl.opStartIdx + 1);
          skipOpIdx.add(pl.opStartIdx + 2);
          regLocalBindings.set(pl.slot, pl.localIdx);
          origToNewLocal.set(pl.localIdx, regToParamSlot.get(pl.slot));
          stats.prologueLoadsEliminated++;
        }
      }
      for (const es of an.epilogueStores) {
        if (es.kind === "gpr" && regToParamSlot.has(es.slot)) {
          skipOpIdx.add(es.opStartIdx);
          skipOpIdx.add(es.opStartIdx + 1);
          skipOpIdx.add(es.opStartIdx + 2);
          if (!regLocalBindings.has(es.slot)) {
            // Written without prologue load (e.g. memberKills): bind local to param directly!
            regLocalBindings.set(es.slot, es.localIdx);
            origToNewLocal.set(es.localIdx, regToParamSlot.get(es.slot));
          }
          stats.epilogueStoresEliminated++;
        }
      }
    }

    // Allocate 1 extra scratch i32 local for `x32` ONLY if needed in a dispatcher (never needed)
    // or if mem64 fallback; in mem32 workers, `an.xPtrLocal` is already a local!
    const x32NewLocal = an.isMem32 ? origToNewLocal.get(an.xPtrLocal) : -1;

    // Also strip redundant `if (cpu == 0) { return 0; }` guard at top of internal worker
    // functions (thin wrappers `f0..f{M-1}` already handle `cpu == 0` warm-compile once!).
    // Exact kwemu sequence at ops[0..5]: `local.get 1; i64.eqz; if; i64.const 0; return; end`
    if (
      !an.isV2Dispatcher &&
      ops.length >= 6 &&
      ops[0].op === 0x20 &&
      ops[0].arg === 1 &&
      ops[1].op === 0x50 &&
      ops[2].op === 0x04 &&
      ops[3].op === 0x42 &&
      ops[3].arg === 0n &&
      ops[4].op === 0x0f &&
      ops[5].op === 0x0b
    ) {
      for (let k = 0; k < 6; k++) skipOpIdx.add(k);
    }

    // In `ctxParams === 1` mode, also detect `initPtrs` patterns (`local.get 0/1/2; i32.wrap_i64; local.set $p32`)
    // and replace directly with `global.get $gX32/$gCpu32/$gIrq32; local.set $p32`!
    const initPtrRewrite = new Map(); // opIdx -> globalIdx (replaces opIdx & skips opIdx+1)
    if (ctxParams === 1 && !an.isV2Dispatcher) {
      for (let i = 0; i + 2 < Math.min(ops.length, 45); i++) {
        if (ops[i].op === 0x20 && ops[i].arg <= 2 && ops[i + 1].op === 0xa7 && ops[i + 2].op === 0x21) {
          initPtrRewrite.set(i, origGlobCount + ops[i].arg);
          skipOpIdx.add(i + 1); // skip i32.wrap_i64
        }
      }
    }

    // Helper: emit `x32` pointer onto stack
    const emitX32Ptr = (out) => {
      if (ctxParams === 1) out.push(...emitGlobalGet(gX32));
      else if (x32NewLocal >= 0) out.push(...emitLocalGet(x32NewLocal));
      else out.push(...emitLocalGet(0), 0xa7);
    };

    // Helper: push all K promoted registers onto stack
    const emitPushPromoted = (out) => {
      for (let i = 0; i < K; i++) out.push(...emitLocalGet(ctxParams + i));
    };

    // Helper: pop all K promoted registers in reverse order into params
    const emitPopPromoted = (out) => {
      for (let i = K - 1; i >= 0; i--) out.push(...emitLocalSet(ctxParams + i));
    };

    // Helper: cold spill K promoted registers to mem 0 (stack-neutral!)
    const emitColdSpill = (out) => {
      for (let i = 0; i < K; i++) {
        emitX32Ptr(out);
        out.push(...emitLocalGet(ctxParams + i));
        out.push(...emitI64Store0(regs[i] * 8));
      }
    };

    // Helper: cold reload K promoted registers from mem 0 into params (stack-neutral!)
    const emitColdReloadIntoParams = (out) => {
      for (let i = 0; i < K; i++) {
        emitX32Ptr(out);
        out.push(...emitI64Load0(regs[i] * 8));
        out.push(...emitLocalSet(ctxParams + i));
      }
    };

    // Helper: push K promoted registers freshly loaded from mem 0
    const emitColdLoadPush = (out) => {
      for (let i = 0; i < K; i++) {
        emitX32Ptr(out);
        out.push(...emitI64Load0(regs[i] * 8));
      }
    };

    // Helper: strip the 3 preceding ctx args `(x, cpu, irqp)` before a `call`/`return_call`
    // in `ctxParams === 1` mode!
    // In EVERY kwemu call site, args are pushed in exact order:
    //   `local.get 0; local.get 1; local.get 2; <jl expr>; return_call/call $target`
    //   or in v2 dispatcher warmup: `i64.const 0; i64.const 0; i64.const 0; i64.const 0; call $c`
    // So in `ctxParams === 1` mode, we mark the exact 3 preceding `local.get 0,1,2` (or 3 `i64.const 0`)
    // right before every internal `call` / `return_call`!
    // Wait: what if `<jl expr>` is multi-op (like `local.get 3; i64.const mask; i64.or` in v2 dispatcher)?
    // Let's detect the exact start of the `local.get 0; local.get 1; local.get 2` triple right before `<jl expr>`!
    const ctxDropAt = new Set();
    if (ctxParams === 1) {
      for (let i = 0; i < ops.length; i++) {
        const o = ops[i];
        if (o.op !== 0x10 && o.op !== 0x12 && o.op !== 0x13) continue; // internal call / return_call + cold return_call_indirect!
        // Scan backward up to 10 ops to find `local.get 0; local.get 1; local.get 2`
        // OR `i64.const 0; i64.const 0; i64.const 0; i64.const 0`
        let found = false;
        if (
          o.op !== 0x13 &&
          i >= 4 &&
          ops[i - 4].op === 0x42 &&
          ops[i - 4].arg === 0n &&
          ops[i - 3].op === 0x42 &&
          ops[i - 3].arg === 0n &&
          ops[i - 2].op === 0x42 &&
          ops[i - 2].arg === 0n &&
          ops[i - 1].op === 0x42 &&
          ops[i - 1].arg === 0n
        ) {
          ctxDropAt.add(i - 4);
          ctxDropAt.add(i - 3);
          ctxDropAt.add(i - 2);
          found = true;
        } else {
          for (let back = 3; back <= Math.min(i, 12); back++) {
            const p = i - back;
            if (
              ops[p].op === 0x20 &&
              ops[p].arg === 0 &&
              ops[p + 1].op === 0x20 &&
              ops[p + 1].arg === 1 &&
              ops[p + 2].op === 0x20 &&
              ops[p + 2].arg === 2
            ) {
              ctxDropAt.add(p);
              ctxDropAt.add(p + 1);
              ctxDropAt.add(p + 2);
              found = true;
              break;
            }
          }
        }
        if (!found) {
          throw new Error(`Could not locate ctx triple before call/return_call at fn ${fi} op ${i}`);
        }
      }
    }

    // Check if the final instruction before the function's closing `end` is an unconditional
    // terminator (`return_call`, `return`, `unreachable`) so we know whether to append promoted
    // regs at function fallthrough!
    const lastOpBeforeEnd = ops.length >= 2 ? ops[ops.length - 2] : null;
    const fallsThroughToEnd =
      lastOpBeforeEnd !== null &&
      lastOpBeforeEnd.op !== 0x12 &&
      lastOpBeforeEnd.op !== 0x13 &&
      lastOpBeforeEnd.op !== 0x0f &&
      lastOpBeforeEnd.op !== 0x00;

    // Emit rewritten instruction stream
    const codeBytes = [];
    for (let i = 0; i < ops.length; i++) {
      if (skipOpIdx.has(i) || ctxDropAt.has(i)) continue;
      const o = ops[i];

      // 1-ctx initPtrs rewrite (`local.get 0/1/2; i32.wrap_i64` -> `global.get $gX32/$gCpu32/$gIrq32`)
      if (initPtrRewrite.has(i)) {
        codeBytes.push(...emitGlobalGet(initPtrRewrite.get(i)));
        continue;
      }

      // Final closing `end` of the function
      if (i === ops.length - 1 && o.op === 0x0b) {
        if (fallsThroughToEnd) {
          emitPushPromoted(codeBytes);
        }
        codeBytes.push(0x0b);
        continue;
      }

      // `return` (0x0f): push K promoted registers after the return i64
      if (o.op === 0x0f) {
        emitPushPromoted(codeBytes);
        codeBytes.push(0x0f);
        continue;
      }

      // `return_call $target` (0x12): append K promoted registers!
      if (o.op === 0x12) {
        emitPushPromoted(codeBytes);
        codeBytes.push(0x12, ...uleb(o.arg));
        stats.directReturnCallsPromoted++;
        continue;
      }

      // `call $target` (0x10):
      //   - Inside v2 dispatcher `cpu == 0` warmup: followed by `drop`, so push K zeros, call, drop K extra!
      //   - Inside worker `BL`/`RET` native call: push K promoted regs, call, pop K promoted regs back!
      if (o.op === 0x10) {
        if (an.isV2Dispatcher) {
          for (let k = 0; k < K; k++) codeBytes.push(0x42, 0x00); // i64.const 0
          codeBytes.push(0x10, ...uleb(o.arg));
          for (let k = 0; k < K; k++) codeBytes.push(0x1a); // drop K extra returns (existing drop drops ret)
        } else {
          emitPushPromoted(codeBytes);
          codeBytes.push(0x10, ...uleb(o.arg));
          emitPopPromoted(codeBytes);
          stats.nativeBlCallsPromoted++;
        }
        continue;
      }

      // `return_call_indirect (type 0, table 0)` (0x13):
      //   Shared cold trampoline! Stack currently has `(ctx..., tidx: i32)`:
      //   push K promoted regs and tail-call `$cold_indirect_tramp` (ZERO inline spill/reload bloat!).
      if (o.op === 0x13) {
        emitPushPromoted(codeBytes);
        codeBytes.push(0x12, ...uleb(coldTrampIdx));
        stats.indirectFallbacksWrapped++;
        continue;
      }

      // `call_indirect (type 0, table 0)` (0x11):
      //   `opexec.jitGeneric` / `opexec.jitFp`! Spill K regs before, reload K regs after!
      if (o.op === 0x11) {
        emitColdSpill(codeBytes);
        codeBytes.push(0x11, ...uleb(o.arg.typeIdx), ...uleb(o.arg.tableIdx));
        emitColdReloadIntoParams(codeBytes);
        stats.genericCallsWrapped++;
        continue;
      }

      // `local.get` / `local.set` / `local.tee` (0x20..0x22)
      if (o.op === 0x20 || o.op === 0x21 || o.op === 0x22) {
        const origL = o.arg;
        if (ctxParams === 1 && origL <= 2) {
          // Remaining read of original x/cpu/irqp (e.g. `cpu == 0`, `cpu + cur`, `return_call_indirect` args)
          if (o.op !== 0x20) {
            throw new Error(`Unexpected write to param ${origL} in fn ${fi}`);
          }
          codeBytes.push(...emitGlobalGet(gX64 + origL));
          continue;
        }
        const newL = origToNewLocal.get(origL);
        if (newL === undefined) {
          throw new Error(`Unmapped local ${origL} in fn ${fi}`);
        }
        codeBytes.push(o.op, ...uleb(newL));
        continue;
      }

      // All other operators: copy raw bytes verbatim!
      for (let b = o.pos; b < o.pos + o.len; b++) {
        codeBytes.push(srcBuf[b]);
      }
    }

    // Encode locals header (preserve original local groups verbatim!)
    const localsHeader = [...uleb(body.locals.length)];
    for (const grp of body.locals) {
      localsHeader.push(...uleb(grp.count), grp.valType);
    }
    const fullBody = [...localsHeader, ...codeBytes];
    encodedBodies.push(fullBody);
  }

  // ---- 6. Emit Thin Legacy Entry Wrappers `f0..f{M-1}` (`type 0`) ----
  // f{j}(x: i64, cpu: i64, irqp: i64, jl: i64) -> i64
  for (const ex of exportedFuncs) {
    const targetFn = ex.idx;
    // Locals: l4 = x32 (i32), l5 = ret (i64), l6..l{6+K-1} = returned promoted regs (i64)
    const lX32 = 4;
    const lRet = 5;
    const localsHeader = [0x02, 0x01, 0x7f, ...uleb(1 + K), 0x7e];
    const b = [];

    // cpu == 0 warm-compile guard: return 0 immediately
    b.push(0x20, 0x01, 0x50, 0x04, 0x40, 0x42, 0x00, 0x0f, 0x0b);

    // x32 = i32.wrap_i64(x)
    b.push(0x20, 0x00, 0xa7, 0x22, lX32);
    if (ctxParams === 1) {
      b.push(...emitGlobalSet(gX32));
      b.push(0x20, 0x01, 0xa7, ...emitGlobalSet(gCpu32));
      b.push(0x20, 0x02, 0xa7, ...emitGlobalSet(gIrq32));
      b.push(0x20, 0x00, ...emitGlobalSet(gX64));
      b.push(0x20, 0x01, ...emitGlobalSet(gCpu64));
      b.push(0x20, 0x02, ...emitGlobalSet(gIrq64));
    } else {
      b.push(0x1a); // drop
    }

    // Push ctx args
    if (ctxParams === 4) {
      b.push(0x20, 0x00, 0x20, 0x01, 0x20, 0x02, 0x20, 0x03);
    } else {
      b.push(0x20, 0x03); // jl only
    }
    // Load K promoted regs ONCE from mem 0
    for (let i = 0; i < K; i++) {
      b.push(...emitLocalGet(lX32), ...emitI64Load0(regs[i] * 8));
    }
    // Call internal promoted function
    b.push(0x10, ...uleb(targetFn));
    // Pop K returned regs in reverse order, then ret
    for (let i = K - 1; i >= 0; i--) {
      b.push(...emitLocalSet(lRet + 1 + i));
    }
    b.push(...emitLocalSet(lRet));
    // Flush K returned regs ONCE back to mem 0
    for (let i = 0; i < K; i++) {
      b.push(...emitLocalGet(lX32), ...emitLocalGet(lRet + 1 + i), ...emitI64Store0(regs[i] * 8));
    }
    b.push(...emitLocalGet(lRet), 0x0b);

    encodedBodies.push([...localsHeader, ...b]);
  }

  // ---- 6B. Emit ONE Shared Cold Indirect Trampoline `$cold_indirect_tramp` ----
  // Params:
  //   4-ctx: 0=x, 1=cpu, 2=irqp, 3=jl, 4=tidx(i32), 5..5+K-1 = r0..r{K-1}
  //   1-ctx: 0=jl, 1=tidx(i32), 2..2+K-1 = r0..r{K-1}
  if (hasTable) {
    const tidxParam = ctxParams;
    const regBase = ctxParams + 1;
    const lX32 = ctxParams + 1 + K;
    const localsHeader = [0x01, 0x01, 0x7f]; // 1 i32 local: lX32
    const b = [];

    if (ctxParams === 1) {
      b.push(...emitGlobalGet(gX32), ...emitLocalSet(lX32));
    } else {
      b.push(0x20, 0x00, 0xa7, ...emitLocalSet(lX32));
    }
    // Spill K regs to mem 0
    for (let i = 0; i < K; i++) {
      b.push(...emitLocalGet(lX32), ...emitLocalGet(regBase + i), ...emitI64Store0(regs[i] * 8));
    }
    // Call legacy type-0 slot via `call_indirect (type 0, table 0)`
    if (ctxParams === 1) {
      b.push(...emitGlobalGet(gX64), ...emitGlobalGet(gCpu64), ...emitGlobalGet(gIrq64), ...emitLocalGet(0));
    } else {
      b.push(0x20, 0x00, 0x20, 0x01, 0x20, 0x02, 0x20, 0x03);
    }
    b.push(...emitLocalGet(tidxParam), 0x11, 0x00, 0x00);
    // Reload K regs onto stack after `ret` and return `(ret, r0..r{K-1})`
    for (let i = 0; i < K; i++) {
      b.push(...emitLocalGet(lX32), ...emitI64Load0(regs[i] * 8));
    }
    b.push(0x0b);
    encodedBodies.push([...localsHeader, ...b]);
  }

  // ---- 7. Assemble Final Promoted Wasm Binary ----
  const codeChunks = [new Uint8Array(uleb(encodedBodies.length))];
  for (const eb of encodedBodies) {
    codeChunks.push(new Uint8Array(uleb(eb.length)));
    codeChunks.push(Uint8Array.from(eb));
  }
  const codePayload = concatBytes(codeChunks);

  const sectionChunks = [new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00])];
  sectionChunks.push(encodeSectionBytes(1, Uint8Array.from(typesPayload)));
  if (impSec) sectionChunks.push(encodeSectionBytes(2, impSec.payload));
  sectionChunks.push(encodeSectionBytes(3, Uint8Array.from(funcPayload)));
  if (globPayload) sectionChunks.push(encodeSectionBytes(6, Uint8Array.from(globPayload)));
  sectionChunks.push(encodeSectionBytes(7, Uint8Array.from(exportPayload)));
  sectionChunks.push(encodeSectionBytes(10, codePayload));

  const promotedBuf = concatBytes(sectionChunks);
  const reparsed = parseWasmModule(promotedBuf);
  stats.promotedOps = reparsed.bodies.reduce((a, b) => a + b.ops.length, 0);
  stats.origBytes = srcBuf.length;
  stats.promotedBytes = promotedBuf.length;
  stats.origCodeBytes = mod.codeBytes;
  stats.promotedCodeBytes = reparsed.codeBytes;
  // Also count ops/bytes ONLY across the `nFuncs` hot internal functions (excluding cold thin wrappers)
  stats.hotInternalOps = reparsed.bodies.slice(0, nFuncs).reduce((a, b) => a + b.ops.length, 0);
  stats.hotInternalCodeBytes = reparsed.bodies.slice(0, nFuncs).reduce((a, b) => a + b.codeBytes, 0);

  return { wasm: promotedBuf, stats };
}

// ---- CLI Driver: Promote Real Dumped Super-Modules & Validate + Compile ------

function main() {
  const args = process.argv.slice(2);
  let dumpRoot = "/tmp/reg-abi-dump";
  let outDir = "/tmp/reg-abi-promoted";
  let compileBin = "/Users/bigorangeqwq/projects/nanocell-labs/kwemu/tools/reg-abi/bench-rs/target/release/reg-abi-bench";
  let jsonOut = "/Users/bigorangeqwq/projects/nanocell-labs/kwemu/tools/reg-abi/promote-report.json";
  let targets = ["e2e_sqlite", "e2e_chess", "e2e_quickjs", "json_parse"];

  for (let i = 0; i < args.length; i++) {
    if (args[i] === "--dump-root") dumpRoot = args[++i];
    else if (args[i] === "--out-dir") outDir = args[++i];
    else if (args[i] === "--compile-bin") compileBin = args[++i];
    else if (args[i] === "--json-out") jsonOut = args[++i];
    else if (args[i] === "--targets") targets = args[++i].split(",");
  }

  mkdirSync(outDir, { recursive: true });

  // Load PGO top-K regs from audit-report.json if present
  const auditPath = "/Users/bigorangeqwq/projects/nanocell-labs/kwemu/tools/reg-abi/audit-report.json";
  const pgoTop = new Map();
  if (existsSync(auditPath)) {
    const ar = JSON.parse(readFileSync(auditPath, "utf8"));
    for (const g of ar.guests) {
      pgoTop.set(g.name, g.top12Regs.map((r) => r.slot));
    }
  }

  const hasCompileBin = existsSync(compileBin);
  const report = [];

  console.log("=== Wave 11 Track 5: Real Super-Module Multi-Value Reg-ABI Promotion & Stock Wasmtime 52.0.1 Verification ===\n");
  console.log(
    "Guest       | Profile              | Valid | ProLdElim | EpiStElim | HotOps Delta | HotCode Delta | cwasm(B) Delta | Compile(ms)"
  );
  console.log("-".repeat(126));

  for (const name of targets) {
    const srcPath = resolve(dumpRoot, name, "super", "super.wasm");
    if (!existsSync(srcPath)) continue;
    const srcBuf = readFileSync(srcPath);
    const top = pgoTop.get(name) || [8, 30, 0, 9, 19, 31, 1, 20];

    // Compile baseline Super-Module .cwasm if compiler binary exists
    let baseCwasmBytes = 0;
    let baseCompileMs = 0;
    if (hasCompileBin) {
      const baseCwasmPath = join(outDir, `${name}_baseline.cwasm`);
      const res = JSON.parse(
        execFileSync(compileBin, ["--compile-wasm", srcPath, baseCwasmPath], { encoding: "utf8" })
      );
      baseCwasmBytes = res.cwasm_bytes;
      baseCompileMs = res.compile_ms;
    }

    const profiles = [
      { id: "k3_pgo_1ctx", label: "K=3 PGO-Opt (1ctx,0sp)", regs: top.slice(0, 3), ctxParams: 1 },
      { id: "k5_pgo_1ctx", label: "K=5 PGO-Opt (1ctx)", regs: top.slice(0, 5), ctxParams: 1 },
      { id: "k5_x0_x3_sp_1ctx", label: "K=5 x0..x3,sp (1ctx)", regs: [0, 1, 2, 3, 31], ctxParams: 1 },
      { id: "k8_pgo_1ctx", label: "K=8 PGO-Opt (1ctx)", regs: top.slice(0, 8), ctxParams: 1 },
      { id: "k9_x0_x7_sp_1ctx", label: "K=9 x0..x7,sp (1ctx)", regs: [0, 1, 2, 3, 4, 5, 6, 7, 31], ctxParams: 1 },
      { id: "k5_x0_x3_sp_4ctx", label: "K=5 x0..x3,sp (4ctx)", regs: [0, 1, 2, 3, 31], ctxParams: 4 },
    ];

    const guestRows = [];
    for (const p of profiles) {
      const { wasm, stats } = promoteSuperModule(srcBuf, { regs: p.regs, ctxParams: p.ctxParams });
      const outWasm = join(outDir, `${name}_${p.id}.wasm`);
      writeFileSync(outWasm, wasm);

      // Strict validation via `wasm-tools validate --features=all`
      let valid = false;
      try {
        execFileSync("wasm-tools", ["validate", "--features=all", outWasm], { stdio: "pipe" });
        valid = true;
      } catch (e) {
        console.error(`VALIDATION FAILED for ${name} ${p.id}:`, e.stderr?.toString() || e.message);
      }

      let cwasmBytes = 0;
      let compileMs = 0;
      if (valid && hasCompileBin) {
        const outCwasm = join(outDir, `${name}_${p.id}.cwasm`);
        const res = JSON.parse(
          execFileSync(compileBin, ["--compile-wasm", outWasm, outCwasm], { encoding: "utf8" })
        );
        cwasmBytes = res.cwasm_bytes;
        compileMs = res.compile_ms;
      }

      const hotOpsDeltaPct = (100 * (stats.hotInternalOps - stats.origOps)) / stats.origOps;
      const hotCodeDeltaPct =
        (100 * (stats.hotInternalCodeBytes - stats.origCodeBytes)) / stats.origCodeBytes;
      const cwasmDeltaPct = baseCwasmBytes
        ? (100 * (cwasmBytes - baseCwasmBytes)) / baseCwasmBytes
        : 0;

      console.log(
        `${name.padEnd(11)} | ${p.label.padEnd(20)} | ${valid ? "PASS " : "FAIL "} | ${String(stats.prologueLoadsEliminated).padStart(9)} | ${String(stats.epilogueStoresEliminated).padStart(9)} | ${hotOpsDeltaPct.toFixed(2).padStart(11)}% | ${hotCodeDeltaPct.toFixed(2).padStart(12)}% | ${baseCwasmBytes ? `${cwasmDeltaPct >= 0 ? "+" : ""}${cwasmDeltaPct.toFixed(2)}%`.padStart(14) : "n/a".padStart(14)} | ${compileMs.toFixed(1).padStart(11)}`
      );

      guestRows.push({
        profile: p.id,
        label: p.label,
        regs: p.regs.map(slotName),
        ctxParams: p.ctxParams,
        valid,
        ...stats,
        hotOpsDeltaPct,
        hotCodeDeltaPct,
        baseCwasmBytes,
        baseCompileMs,
        cwasmBytes,
        cwasmDeltaPct,
        compileMs,
      });
    }
    report.push({ guest: name, baseCwasmBytes, baseCompileMs, profiles: guestRows });
  }

  writeFileSync(jsonOut, JSON.stringify({ generated_at: new Date().toISOString(), guests: report }, null, 2));
  console.log(`\nWrote promotion verification JSON to ${jsonOut}`);
}

if (process.argv[1] && basename(process.argv[1]) === "promote-reg-abi.mjs") {
  main();
}
