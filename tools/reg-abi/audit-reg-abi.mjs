#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
// Wave 11 Track 5: Static + Dynamic Register-Passing ABI Audit for kwemu Super-Modules.
//
// Parses real dumped kwemu Super-Modules (`e2e_sqlite`, `e2e_chess`, `e2e_quickjs`,
// `json_parse`, etc.) with a zero-dependency Wasm binary decoder (MVP + Multi-Value +
// Multi-Memory + SIMD + Relaxed-SIMD + Wide-Arithmetic + Tail-Call + Branch-Hinting),
// extracts exact per-function prologue `kw_regs` loads, epilogue `kw_regs` stores,
// outgoing `v2_xfer` / `chainOut` `return_call` / `BL` native `call` edges, computes
// register-width K sweeps (`x0..x3+sp`, `x0..x7+sp`, frequency-optimal, AAPCS64
// live-in/live-out masks), and combines with `bench/stats-profile-v8.json` dynamic
// edge counts.

import { readFileSync, writeFileSync, existsSync } from "node:fs";
import { resolve, basename } from "node:path";

const DEC = new TextDecoder();

// ---- Wasm Binary Reader ------------------------------------------------------

class Reader {
  constructor(buf, start = 0, end = buf.length) {
    this.buf = buf;
    this.pos = start;
    this.end = end;
  }
  get eof() {
    return this.pos >= this.end;
  }
  u8() {
    if (this.pos >= this.end) throw new Error(`EOF at ${this.pos}`);
    return this.buf[this.pos++];
  }
  skip(n) {
    this.pos += n;
  }
  bytes(n) {
    const s = this.buf.subarray(this.pos, this.pos + n);
    this.pos += n;
    return s;
  }
  uleb() {
    let v = 0;
    let shift = 0;
    while (true) {
      const b = this.u8();
      v |= (b & 0x7f) << shift;
      if ((b & 0x80) === 0) return v >>> 0;
      shift += 7;
    }
  }
  ulebBig() {
    let v = 0n;
    let shift = 0n;
    while (true) {
      const b = this.u8();
      v |= BigInt(b & 0x7f) << shift;
      if ((b & 0x80) === 0) return v;
      shift += 7n;
    }
  }
  sleb32() {
    let v = 0;
    let shift = 0;
    let b;
    do {
      b = this.u8();
      v |= (b & 0x7f) << shift;
      shift += 7;
    } while ((b & 0x80) !== 0);
    if (shift < 32 && (b & 0x40) !== 0) v |= -(1 << shift);
    return v | 0;
  }
  sleb64() {
    let v = 0n;
    let shift = 0n;
    let b;
    do {
      b = this.u8();
      v |= BigInt(b & 0x7f) << shift;
      shift += 7n;
    } while ((b & 0x80) !== 0);
    if (shift < 64n && (b & 0x40) !== 0) v |= -(1n << shift);
    return v;
  }
  str() {
    const n = this.uleb();
    return DEC.decode(this.bytes(n));
  }
  memarg() {
    const rawAlign = this.uleb();
    let memIdx = 0;
    let align = rawAlign;
    if ((rawAlign & 0x40) !== 0) {
      align = rawAlign & 0x3f;
      memIdx = this.uleb();
    }
    const offset = Number(this.ulebBig());
    return { align, memIdx, offset };
  }
  blocktype() {
    const peek = this.buf[this.pos];
    if (
      peek === 0x40 ||
      peek === 0x7f ||
      peek === 0x7e ||
      peek === 0x7d ||
      peek === 0x7c ||
      peek === 0x7b ||
      peek === 0x70 ||
      peek === 0x6f
    ) {
      this.pos++;
      return { kind: "val", byte: peek };
    }
    const idx = this.sleb32();
    return { kind: "type", idx };
  }
}

function skipLimits(r) {
  const flags = r.u8();
  const is64 = (flags & 0x04) !== 0;
  if (is64) r.ulebBig();
  else r.uleb();
  if ((flags & 0x01) !== 0) {
    if (is64) r.ulebBig();
    else r.uleb();
  }
  if ((flags & 0x08) !== 0) r.uleb(); // custom page size
}

function skipInitExpr(r) {
  while (!r.eof) {
    const op = r.u8();
    if (op === 0x0b) return;
    if (op === 0x41) r.sleb32();
    else if (op === 0x42) r.sleb64();
    else if (op === 0x43) r.skip(4);
    else if (op === 0x44) r.skip(8);
    else if (op === 0x23) r.uleb();
    else if (op === 0xd0) r.u8();
    else if (op === 0xd2) r.uleb();
    else if (op === 0xfd) {
      const sub = r.uleb();
      if (sub === 0x0c) r.skip(16);
    } else {
      throw new Error(`Unsupported init expr opcode 0x${op.toString(16)}`);
    }
  }
}

// Decode every operator in a function body into compact structured records.
function decodeBodyOps(buf, bodyStart, bodyEnd) {
  const r = new Reader(buf, bodyStart, bodyEnd);
  const localGroups = r.uleb();
  const locals = [];
  for (let i = 0; i < localGroups; i++) {
    const count = r.uleb();
    const valType = r.u8();
    locals.push({ count, valType });
  }
  const codeStart = r.pos;
  const ops = [];
  let depth = 0;

  while (r.pos < r.end) {
    const opStart = r.pos;
    const op = r.u8();
    const rec = { op, sub: -1, pos: opStart, depth, arg: null, len: 0 };

    if (op === 0x02 || op === 0x03 || op === 0x04) {
      // block, loop, if
      rec.arg = r.blocktype();
      depth++;
    } else if (op === 0x05) {
      // else (stays at same depth inside if)
      rec.depth = depth - 1;
    } else if (op === 0x0b) {
      // end
      if (depth > 0) depth--;
      rec.depth = depth;
    } else if (op === 0x0c || op === 0x0d) {
      // br, br_if
      rec.arg = r.uleb();
    } else if (op === 0x0e) {
      // br_table
      const n = r.uleb();
      const targets = [];
      for (let i = 0; i <= n; i++) targets.push(r.uleb());
      rec.arg = targets;
    } else if (op === 0x10 || op === 0x12) {
      // call, return_call
      rec.arg = r.uleb();
    } else if (op === 0x11 || op === 0x13) {
      // call_indirect, return_call_indirect
      const typeIdx = r.uleb();
      const tableIdx = r.uleb();
      rec.arg = { typeIdx, tableIdx };
    } else if (op === 0x1c) {
      // select t*
      const n = r.uleb();
      r.skip(n);
    } else if (op >= 0x20 && op <= 0x26) {
      // local.*, global.*, table.*
      rec.arg = r.uleb();
    } else if (op >= 0x28 && op <= 0x3e) {
      // memory load / store
      rec.arg = r.memarg();
    } else if (op === 0x3f || op === 0x40) {
      // memory.size / memory.grow
      rec.arg = r.uleb();
    } else if (op === 0x41) {
      rec.arg = r.sleb32();
    } else if (op === 0x42) {
      rec.arg = r.sleb64();
    } else if (op === 0x43) {
      r.skip(4);
    } else if (op === 0x44) {
      r.skip(8);
    } else if (op === 0xd0) {
      rec.arg = r.u8();
    } else if (op === 0xd2) {
      rec.arg = r.uleb();
    } else if (op === 0xfc) {
      const sub = r.uleb();
      rec.sub = sub;
      if (sub === 0x08 || sub === 0x0c || sub === 0x0e) {
        r.uleb();
        r.uleb();
      } else if (sub === 0x09 || sub === 0x0b || sub === 0x0d || sub === 0x0f || sub === 0x10 || sub === 0x11) {
        r.uleb();
      } else if (sub === 0x0a) {
        r.uleb();
        r.uleb();
      }
      // 0x00..0x07 trunc_sat, 0x12..0x16 wide arithmetic have no immediates
    } else if (op === 0xfd) {
      const sub = r.uleb();
      rec.sub = sub;
      if ((sub >= 0x00 && sub <= 0x0b) || sub === 0x5c || sub === 0x5d) {
        rec.arg = r.memarg();
      } else if (sub >= 0x54 && sub <= 0x5b) {
        const ma = r.memarg();
        const lane = r.u8();
        rec.arg = { ...ma, lane };
      } else if (sub === 0x0c || sub === 0x0d) {
        r.skip(16);
      } else if (sub >= 0x15 && sub <= 0x22) {
        rec.arg = r.u8();
      }
    } else if (op === 0xfe) {
      const sub = r.uleb();
      rec.sub = sub;
      if (sub === 0x03) {
        r.u8(); // atomic.fence
      } else {
        rec.arg = r.memarg();
      }
    }
    rec.len = r.pos - opStart;
    ops.push(rec);
  }
  return { locals, codeStart, codeBytes: bodyEnd - codeStart, ops };
}

export function parseWasmModule(buf) {
  const r = new Reader(buf);
  const magic = r.bytes(4);
  if (magic[0] !== 0x00 || magic[1] !== 0x61 || magic[2] !== 0x73 || magic[3] !== 0x6d) {
    throw new Error("Invalid Wasm magic");
  }
  r.skip(4); // version

  const mod = {
    types: [],
    imports: [],
    funcTypeIdxs: [],
    globals: [],
    exports: new Map(), // funcIdx -> name (for funcs)
    exportList: [],
    bodies: [],
    importedFuncs: 0,
    rawBytes: buf.length,
    codeBytes: 0,
  };

  while (!r.eof) {
    const secId = r.u8();
    const secLen = r.uleb();
    const secEnd = r.pos + secLen;

    if (secId === 1) {
      const n = r.uleb();
      for (let i = 0; i < n; i++) {
        const form = r.u8();
        if (form !== 0x60) throw new Error(`Unsupported type form 0x${form.toString(16)}`);
        const np = r.uleb();
        const params = [];
        for (let j = 0; j < np; j++) params.push(r.u8());
        const nr = r.uleb();
        const results = [];
        for (let j = 0; j < nr; j++) results.push(r.u8());
        mod.types.push({ params, results });
      }
    } else if (secId === 2) {
      const n = r.uleb();
      for (let i = 0; i < n; i++) {
        const module = r.str();
        const name = r.str();
        const kind = r.u8();
        if (kind === 0) {
          const typeIdx = r.uleb();
          mod.imports.push({ module, name, kind, typeIdx });
          mod.importedFuncs++;
        } else if (kind === 1) {
          r.u8(); // elemtype
          skipLimits(r);
          mod.imports.push({ module, name, kind });
        } else if (kind === 2) {
          skipLimits(r);
          mod.imports.push({ module, name, kind });
        } else if (kind === 3) {
          r.u8();
          r.u8();
          mod.imports.push({ module, name, kind });
        }
      }
    } else if (secId === 3) {
      const n = r.uleb();
      for (let i = 0; i < n; i++) mod.funcTypeIdxs.push(r.uleb());
    } else if (secId === 6) {
      const n = r.uleb();
      for (let i = 0; i < n; i++) {
        const valType = r.u8();
        const mut = r.u8();
        skipInitExpr(r);
        mod.globals.push({ valType, mut });
      }
    } else if (secId === 7) {
      const n = r.uleb();
      for (let i = 0; i < n; i++) {
        const name = r.str();
        const kind = r.u8();
        const idx = r.uleb();
        mod.exportList.push({ name, kind, idx });
        if (kind === 0) mod.exports.set(idx, name);
      }
    } else if (secId === 10) {
      mod.codeBytes = secLen;
      const n = r.uleb();
      for (let i = 0; i < n; i++) {
        const bodyLen = r.uleb();
        const bodyStart = r.pos;
        const bodyEnd = bodyStart + bodyLen;
        mod.bodies.push(decodeBodyOps(buf, bodyStart, bodyEnd));
        r.pos = bodyEnd;
      }
    }
    r.pos = secEnd;
  }
  return mod;
}

// ---- kw_regs Slot Identification --------------------------------------------

// struct kw_regs layout (`include/kw_emu.h`):
//   0..240   (slots 0..30): x0..x30 (u64)
//   248      (slot 31):     sp (u64)
//   256      (slot 32):     pc (u64)
//   264      (slot 33):     nzcv (u32) / fpcr@268 / fpsr@272
//   280      (slot 35):     tpidr_el0 (u64)
//   288..792 (slots 36..99): v0..v31 (16B each; vN at 288 + N*16)

export function slotName(slot) {
  if (slot >= 0 && slot <= 30) return `x${slot}`;
  if (slot === 31) return "sp";
  if (slot === 32) return "pc";
  if (slot === 33) return "nzcv";
  if (slot === 35) return "tpidr";
  if (slot >= 36 && slot < 68) return `v${slot - 36}`;
  return `slot${slot}`;
}

function classifyRegOffset(op, sub, memarg) {
  if (!memarg || memarg.memIdx !== 0) return null;
  const off = memarg.offset;
  // GPR x0..x30 + sp
  if (off >= 0 && off <= 248 && (off & 7) === 0 && (op === 0x29 || op === 0x37)) {
    return { slot: off >> 3, kind: "gpr" };
  }
  // nzcv (i64.load32_u = 0x35, i64.store32 = 0x3e)
  if (off === 264 && (op === 0x35 || op === 0x3e)) {
    return { slot: 33, kind: "nzcv" };
  }
  // tpidr_el0
  if (off === 280 && (op === 0x29 || op === 0x37)) {
    return { slot: 35, kind: "tpidr" };
  }
  // V0..V31 (v128.load/store, f64.load/store, f32.load/store, or i64 halves)
  if (off >= 288 && off < 800 && (off & 7) === 0) {
    const vIdx = (off - 288) >> 4;
    if (
      (op === 0xfd && (sub === 0x00 || sub === 0x0b)) ||
      op === 0x2a ||
      op === 0x2b ||
      op === 0x38 ||
      op === 0x39 ||
      op === 0x29 ||
      op === 0x37
    ) {
      return { slot: 36 + vIdx, kind: "vec" };
    }
  }
  return null;
}

// Analyze a single function body in a kwemu JIT module or Super-Module.
export function analyzeFunc(body, funcIdx) {
  const ops = body.ops;
  // 1. Detect `l_x32` (mem32): `local.get 0; i32.wrap_i64; local.set $x32`
  let xPtrLocal = 0; // fallback mem64: param 0 directly
  let isMem32 = false;
  let cpuPtrLocal = 1;
  let irqPtrLocal = 2;
  for (let i = 0; i + 2 < Math.min(ops.length, 40); i++) {
    if (ops[i].op === 0x20 && ops[i].arg === 0 && ops[i + 1].op === 0xa7 && ops[i + 2].op === 0x21) {
      xPtrLocal = ops[i + 2].arg;
      isMem32 = true;
    } else if (ops[i].op === 0x20 && ops[i].arg === 1 && ops[i + 1].op === 0xa7 && ops[i + 2].op === 0x21) {
      cpuPtrLocal = ops[i + 2].arg;
    } else if (ops[i].op === 0x20 && ops[i].arg === 2 && ops[i + 1].op === 0xa7 && ops[i + 2].op === 0x21) {
      irqPtrLocal = ops[i + 2].arg;
    }
  }

  // Detect v2 dispatcher function (`f` with 0 declared locals, br_table -> return_call cluster_c)
  const totalDeclaredLocals = body.locals.reduce((a, g) => a + g.count, 0);
  const isV2Dispatcher =
    totalDeclaredLocals === 0 && ops.some((o) => o.op === 0x0e) && ops.some((o) => o.op === 0x12);

  if (isV2Dispatcher) {
    const dispatchTargets = [];
    for (const o of ops) {
      if (o.op === 0x12) dispatchTargets.push(o.arg);
    }
    return {
      funcIdx,
      isV2Dispatcher: true,
      dispatchTargets: [...new Set(dispatchTargets)],
      totalOps: ops.length,
      codeBytes: body.codeBytes,
      xPtrLocal,
      cpuPtrLocal,
      irqPtrLocal,
      isMem32,
      prologueLoads: [],
      epilogueStores: [],
      bodyRegLoads: 0,
      bodyRegStores: 0,
      prologueOps: 0,
      prologueBytes: 0,
      epilogueOps: 0,
      epilogueBytes: 0,
      edges: [],
      hasRetFastPath: false,
      hasReturnCallIndirect: false,
    };
  }

  // Find the main body outer `block` (depth 0 -> 1) after the `cpu == 0` guard `if`!
  // Pattern in kwemu:
  //   [cpu == 0 if ... end] -> [initPtrs] -> [v2 unpack] -> [prologue loads at depth 0] ->
  //   block (depth 0 -> 1) ... end (depth 0) -> [epilogue stores at depth 0] ->
  //   [v2_xfer if] -> [chainOut block/loop] -> [pc store & return]
  let mainBlockStart = -1;
  let mainBlockEnd = -1;
  for (let i = 0; i < ops.length; i++) {
    if (ops[i].op === 0x02 && ops[i].depth === 0) {
      mainBlockStart = i;
      // Find matching end at depth 0
      for (let j = i + 1; j < ops.length; j++) {
        if (ops[j].op === 0x0b && ops[j].depth === 0) {
          mainBlockEnd = j;
          break;
        }
      }
      break;
    }
  }

  const prologueLoads = []; // { slot, kind, localIdx, opStartIdx, opEndIdx, bytes }
  const epilogueStores = []; // { slot, kind, localIdx, opStartIdx, opEndIdx, bytes }
  let prologueOps = 0;
  let prologueBytes = 0;
  let epilogueOps = 0;
  let epilogueBytes = 0;
  let bodyRegLoads = 0;
  let bodyRegStores = 0;

  // 2. Scan prologue (0 .. mainBlockStart) at depth 0 for `local.get xPtr; <load>; local.set $r`
  const proLimit = mainBlockStart >= 0 ? mainBlockStart : ops.length;
  for (let i = 0; i + 2 < proLimit; i++) {
    const a = ops[i];
    const b = ops[i + 1];
    const c = ops[i + 2];
    if (a.depth !== 0 || b.depth !== 0 || c.depth !== 0) continue;
    if (a.op === 0x20 && a.arg === xPtrLocal && c.op === 0x21) {
      const cls = classifyRegOffset(b.op, b.sub, b.arg);
      if (cls) {
        const bytes = a.len + b.len + c.len;
        prologueLoads.push({
          ...cls,
          localIdx: c.arg,
          opStartIdx: i,
          opEndIdx: i + 2,
          bytes,
        });
        prologueOps += 3;
        prologueBytes += bytes;
        i += 2;
      }
    }
  }

  // 3. Scan body (mainBlockStart .. mainBlockEnd) for generic-spill reloads/stores
  if (mainBlockStart >= 0 && mainBlockEnd > mainBlockStart) {
    for (let i = mainBlockStart; i + 2 < mainBlockEnd; i++) {
      const a = ops[i];
      const b = ops[i + 1];
      const c = ops[i + 2];
      if (a.op === 0x20 && a.arg === xPtrLocal && c.op === 0x21) {
        if (classifyRegOffset(b.op, b.sub, b.arg)) bodyRegLoads++;
      } else if (a.op === 0x20 && a.arg === xPtrLocal && b.op === 0x20) {
        if (classifyRegOffset(c.op, c.sub, c.arg)) bodyRegStores++;
      }
    }
  }

  // 4. Scan epilogue (mainBlockEnd + 1 .. first post-epilogue block/loop/if at depth 0)
  let epilogueEnd = ops.length;
  if (mainBlockEnd >= 0) {
    for (let i = mainBlockEnd + 1; i < ops.length; i++) {
      const o = ops[i];
      // Epilogue ends when we hit v2_xfer (`l_code == 70` `if`), `chainOut` (`block`/`loop`),
      // or `pc` store (`offset=256`). Note: `d_only`/`s_only` zero-upper-half emits a depth-0 `if`
      // after `l_dw` check inside epilogue, so we scan depth-0 stores up to the `pc` store or
      // `chainOut` block/loop!
      if (o.depth === 0 && (o.op === 0x02 || o.op === 0x03)) {
        epilogueEnd = i;
        break;
      }
      // Also stop at `local.get 5; i64.const 70; i64.eq` (v2_xfer)
      if (
        o.depth === 0 &&
        i + 2 < ops.length &&
        o.op === 0x20 &&
        o.arg === 5 &&
        ops[i + 1].op === 0x42 &&
        ops[i + 1].arg === 70n &&
        ops[i + 2].op === 0x51
      ) {
        epilogueEnd = i;
        break;
      }
      // Or `local.get xPtr; local.get 4; i64.store offset=256` (pc store when no chainOut)
      if (
        o.depth === 0 &&
        i + 2 < ops.length &&
        o.op === 0x20 &&
        o.arg === xPtrLocal &&
        ops[i + 1].op === 0x20 &&
        ops[i + 1].arg === 4 &&
        ops[i + 2].op === 0x37 &&
        ops[i + 2].arg?.offset === 256
      ) {
        epilogueEnd = i;
        break;
      }
    }

    for (let i = mainBlockEnd + 1; i + 2 < epilogueEnd; i++) {
      const a = ops[i];
      const b = ops[i + 1];
      const c = ops[i + 2];
      if (a.depth !== 0 || b.depth !== 0 || c.depth !== 0) continue;
      if (a.op === 0x20 && a.arg === xPtrLocal && b.op === 0x20) {
        const cls = classifyRegOffset(c.op, c.sub, c.arg);
        if (cls) {
          const bytes = a.len + b.len + c.len;
          epilogueStores.push({
            ...cls,
            localIdx: b.arg,
            opStartIdx: i,
            opEndIdx: i + 2,
            bytes,
          });
          epilogueOps += 3;
          epilogueBytes += bytes;
          i += 2;
        }
      }
    }
  }

  // 5. Extract outgoing direct call/tail-call edges after epilogueEnd
  const edges = [];
  let inV2Xfer = false;
  let v2XferDepth = -1;
  let hasRetFastPath = false;
  let hasReturnCallIndirect = false;

  for (let i = Math.max(0, epilogueEnd); i < ops.length; i++) {
    const o = ops[i];
    if (
      !inV2Xfer &&
      o.depth === 0 &&
      i + 3 < ops.length &&
      o.op === 0x20 &&
      o.arg === 5 &&
      ops[i + 1].op === 0x42 &&
      ops[i + 1].arg === 70n &&
      ops[i + 2].op === 0x51 &&
      ops[i + 3].op === 0x04
    ) {
      inV2Xfer = true;
      v2XferDepth = 0;
    } else if (inV2Xfer && o.op === 0x0b && o.depth === v2XferDepth) {
      inV2Xfer = false;
    }

    // Detect Super-Module v2 CODE_LEAF_RET (71) fast return
    if (o.op === 0x42 && o.arg === 71n) {
      hasRetFastPath = true;
    }

    if (o.op === 0x12) {
      // return_call
      edges.push({
        kind: inV2Xfer ? "v2_xfer" : "chain_return_call",
        targetFn: o.arg,
        opIdx: i,
      });
    } else if (o.op === 0x10) {
      // native BL -> call
      edges.push({
        kind: "bl_native_call",
        targetFn: o.arg,
        opIdx: i,
      });
    } else if (o.op === 0x13) {
      hasReturnCallIndirect = true;
    }
  }

  return {
    funcIdx,
    isV2Dispatcher: false,
    dispatchTargets: [],
    totalOps: ops.length,
    codeBytes: body.codeBytes,
    xPtrLocal,
    cpuPtrLocal,
    irqPtrLocal,
    isMem32,
    mainBlockStart,
    mainBlockEnd,
    epilogueEnd,
    prologueLoads,
    epilogueStores,
    bodyRegLoads,
    bodyRegStores,
    prologueOps,
    prologueBytes,
    epilogueOps,
    epilogueBytes,
    edges,
    hasRetFastPath,
    hasReturnCallIndirect,
  };
}

// ---- Audit Aggregation & Width-K Sweep --------------------------------------

const CANDIDATE_SETS = [
  { id: "k4_x0_x3", label: "x0..x3 (K=4)", regs: [0, 1, 2, 3] },
  { id: "k5_x0_x3_sp", label: "x0..x3 + sp (K=5)", regs: [0, 1, 2, 3, 31] },
  { id: "k6_x0_x4_sp", label: "x0..x4 + sp (K=6)", regs: [0, 1, 2, 3, 4, 31] },
  { id: "k6_x0_x3_sp_x8", label: "x0..x3 + sp + x8 (K=6)", regs: [0, 1, 2, 3, 8, 31] },
  { id: "k7_x0_x3_sp_fp_lr", label: "x0..x3 + sp + x29,x30 (K=7)", regs: [0, 1, 2, 3, 29, 30, 31] },
  { id: "k8_x0_x7", label: "x0..x7 (K=8)", regs: [0, 1, 2, 3, 4, 5, 6, 7] },
  { id: "k9_x0_x7_sp", label: "x0..x7 + sp (K=9)", regs: [0, 1, 2, 3, 4, 5, 6, 7, 31] },
  { id: "k11_x0_x7_sp_fp_lr", label: "x0..x7 + sp + x29,x30 (K=11)", regs: [0, 1, 2, 3, 4, 5, 6, 7, 29, 30, 31] },
  { id: "k12_x0_x8_sp_x19_x20", label: "x0..x8 + sp + x19,x20 (K=12)", regs: [0, 1, 2, 3, 4, 5, 6, 7, 8, 19, 20, 31] },
  { id: "k16_aapcs_all", label: "x0..x12 + sp,x29,x30 (K=16)", regs: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 29, 30, 31] },
];

function auditSuperModule(name, wasmPath, dynStats) {
  const buf = readFileSync(wasmPath);
  const mod = parseWasmModule(buf);
  const funcs = mod.bodies.map((b, i) => analyzeFunc(b, i));

  // Build effective GPR load/store sets for every function (for v2 dispatchers,
  // compute the weighted average / union over their cluster targets so caller->dispatcher
  // edges reflect the real callee cluster's loads!).
  const gprLoadsOf = new Map();
  const gprStoresOf = new Map();
  for (const f of funcs) {
    if (!f.isV2Dispatcher) {
      gprLoadsOf.set(
        f.funcIdx,
        new Set(f.prologueLoads.filter((x) => x.kind === "gpr").map((x) => x.slot))
      );
      gprStoresOf.set(
        f.funcIdx,
        new Set(f.epilogueStores.filter((x) => x.kind === "gpr").map((x) => x.slot))
      );
    }
  }
  for (const f of funcs) {
    if (f.isV2Dispatcher) {
      // Average across cluster targets is modeled by expanding edges to each target cluster
      // with weight 1 / targets.length, plus keep union for summary.
      const uLoad = new Set();
      const uStore = new Set();
      for (const t of f.dispatchTargets) {
        for (const r of gprLoadsOf.get(t) || []) uLoad.add(r);
        for (const r of gprStoresOf.get(t) || []) uStore.add(r);
      }
      gprLoadsOf.set(f.funcIdx, uLoad);
      gprStoresOf.set(f.funcIdx, uStore);
    }
  }

  const workerFuncs = funcs.filter((f) => !f.isV2Dispatcher);
  const totalOps = funcs.reduce((a, f) => a + f.totalOps, 0);
  const totalCodeBytes = funcs.reduce((a, f) => a + f.codeBytes, 0);
  const totalPrologueOps = workerFuncs.reduce((a, f) => a + f.prologueOps, 0);
  const totalPrologueBytes = workerFuncs.reduce((a, f) => a + f.prologueBytes, 0);
  const totalEpilogueOps = workerFuncs.reduce((a, f) => a + f.epilogueOps, 0);
  const totalEpilogueBytes = workerFuncs.reduce((a, f) => a + f.epilogueBytes, 0);

  let totalProGpr = 0;
  let totalProVec = 0;
  let totalProNzcv = 0;
  let totalProTpidr = 0;
  let totalEpiGpr = 0;
  let totalEpiVec = 0;
  let totalEpiNzcv = 0;
  let totalEpiTpidr = 0;

  const perRegFuncLoad = new Int32Array(32);
  const perRegFuncStore = new Int32Array(32);

  for (const f of workerFuncs) {
    for (const l of f.prologueLoads) {
      if (l.kind === "gpr") {
        totalProGpr++;
        perRegFuncLoad[l.slot]++;
      } else if (l.kind === "vec") totalProVec++;
      else if (l.kind === "nzcv") totalProNzcv++;
      else if (l.kind === "tpidr") totalProTpidr++;
    }
    for (const s of f.epilogueStores) {
      if (s.kind === "gpr") {
        totalEpiGpr++;
        perRegFuncStore[s.slot]++;
      } else if (s.kind === "vec") totalEpiVec++;
      else if (s.kind === "nzcv") totalEpiNzcv++;
      else if (s.kind === "tpidr") totalEpiTpidr++;
    }
  }

  // Expand resolved edges: if target is a v2 dispatcher, distribute edge weight across its clusters
  // (or target directly if single-block/v1).
  const resolvedEdges = [];
  const edgeKindCounts = { v2_xfer: 0, chain_return_call: 0, bl_native_call: 0 };

  for (const f of workerFuncs) {
    const srcStores = gprStoresOf.get(f.funcIdx) || new Set();
    const srcLoads = gprLoadsOf.get(f.funcIdx) || new Set();
    for (const e of f.edges) {
      edgeKindCounts[e.kind] = (edgeKindCounts[e.kind] || 0) + 1;
      const target = funcs[e.targetFn];
      if (!target) continue;
      if (target.isV2Dispatcher && target.dispatchTargets.length > 0) {
        const w = 1 / target.dispatchTargets.length;
        for (const cIdx of target.dispatchTargets) {
          resolvedEdges.push({
            src: f.funcIdx,
            dst: cIdx,
            kind: e.kind,
            weight: w,
            srcStores,
            srcLoads,
            dstLoads: gprLoadsOf.get(cIdx) || new Set(),
            dstStores: gprStoresOf.get(cIdx) || new Set(),
          });
        }
      } else {
        resolvedEdges.push({
          src: f.funcIdx,
          dst: target.funcIdx,
          kind: e.kind,
          weight: 1.0,
          srcStores,
          srcLoads,
          dstLoads: gprLoadsOf.get(target.funcIdx) || new Set(),
          dstStores: gprStoresOf.get(target.funcIdx) || new Set(),
        });
      }
    }
  }

  // Edge-weighted per-register metrics
  const edgeWeightTotal = resolvedEdges.reduce((a, e) => a + e.weight, 0);
  const edgeRegSrcStore = new Float64Array(32);
  const edgeRegDstLoad = new Float64Array(32);
  const edgeRegBothRaw = new Float64Array(32); // caller stores r AND callee loads r
  const edgeRegEither = new Float64Array(32); // caller stores r OR callee loads r

  let totalEdgeGprStores = 0;
  let totalEdgeGprLoads = 0;
  let totalEdgeRawPairs = 0;

  for (const e of resolvedEdges) {
    totalEdgeGprStores += e.srcStores.size * e.weight;
    totalEdgeGprLoads += e.dstLoads.size * e.weight;
    for (let r = 0; r < 32; r++) {
      const s = e.srcStores.has(r);
      const l = e.dstLoads.has(r);
      if (s) edgeRegSrcStore[r] += e.weight;
      if (l) edgeRegDstLoad[r] += e.weight;
      if (s && l) {
        edgeRegBothRaw[r] += e.weight;
        totalEdgeRawPairs += e.weight;
      }
      if (s || l) edgeRegEither[r] += e.weight;
    }
  }

  const totalEdgeMemOps = totalEdgeGprStores + totalEdgeGprLoads;
  const meanGprLoadsPerFunc = totalProGpr / Math.max(1, workerFuncs.length);
  const meanGprStoresPerFunc = totalEpiGpr / Math.max(1, workerFuncs.length);
  const meanEdgeStores = totalEdgeGprStores / Math.max(1, edgeWeightTotal);
  const meanEdgeLoads = totalEdgeGprLoads / Math.max(1, edgeWeightTotal);
  const meanEdgeMemOps = totalEdgeMemOps / Math.max(1, edgeWeightTotal);

  // Rank all 32 GPRs by (edgeSrcStore + edgeDstLoad)
  const regRanking = [];
  for (let r = 0; r < 32; r++) {
    const combined = edgeRegSrcStore[r] + edgeRegDstLoad[r];
    regRanking.push({
      slot: r,
      name: slotName(r),
      funcLoadPct: (100 * perRegFuncLoad[r]) / Math.max(1, workerFuncs.length),
      funcStorePct: (100 * perRegFuncStore[r]) / Math.max(1, workerFuncs.length),
      edgeSrcStorePct: (100 * edgeRegSrcStore[r]) / Math.max(1, edgeWeightTotal),
      edgeDstLoadPct: (100 * edgeRegDstLoad[r]) / Math.max(1, edgeWeightTotal),
      edgeRawHandoffPct: (100 * edgeRegBothRaw[r]) / Math.max(1, edgeWeightTotal),
      edgeMemOpsSharePct: (100 * combined) / Math.max(1, totalEdgeMemOps),
      combinedScore: combined,
    });
  }
  const rankedByImpact = [...regRanking].sort((a, b) => b.combinedScore - a.combinedScore);

  // Evaluate candidate fixed-K register sets + frequency-optimal K=1..12 + callee-specific live-in masks
  function evalFixedSet(id, label, regList) {
    const regSet = new Set(regList);
    // In a uniform Reg-ABI carrying `regList` live in Wasm params/returns:
    // - On EVERY direct edge `src -> dst`:
    //   - `src` ELIMINATES epilogue stores for `r in (srcStores ∩ regSet)` (passed in reg instead of mem 0!)
    //   - `dst` ELIMINATES prologue loads for `r in (dstLoads ∩ regSet)` (received in reg instead of mem 0!)
    //   - HOWEVER, if `r in regSet` is NOT read/written by `src` (never loaded in src's prologue),
    //     it is ALREADY live in `src`'s incoming Wasm param (passthrough at 0 memory ops!).
    //   - Wait: what about register pressure / extra live-through passthroughs?
    //     Count how many of the K passed regs are unused passthroughs in `dst`!
    let elimStores = 0;
    let elimLoads = 0;
    let elimRaw = 0;
    let passthroughUnused = 0;
    for (const e of resolvedEdges) {
      for (const r of regSet) {
        const s = e.srcStores.has(r);
        const l = e.dstLoads.has(r);
        if (s) elimStores += e.weight;
        if (l) elimLoads += e.weight;
        if (s && l) elimRaw += e.weight;
        if (!l && !e.dstStores.has(r)) passthroughUnused += e.weight;
      }
    }
    const elimTotal = elimStores + elimLoads;
    const savedMemOpsPerEdge = elimTotal / Math.max(1, edgeWeightTotal);
    const savedPctOfGprEdgeMemOps = (100 * elimTotal) / Math.max(1, totalEdgeMemOps);
    const savedPctOfRawHandoffs = (100 * elimRaw) / Math.max(1, totalEdgeRawPairs);
    const avgPassthroughPerEdge = passthroughUnused / Math.max(1, edgeWeightTotal);

    // Dynamic projection using real `stats-profile-v8.json` (`chained + v2_xfer`)
    let dynEdgesM = null;
    let dynElimMemOpsM = null;
    if (dynStats) {
      const totalDynEdges = (dynStats.chained || 0) + (dynStats.v2_xfer || 0);
      dynEdgesM = totalDynEdges / 1e6;
      dynElimMemOpsM = (totalDynEdges * savedMemOpsPerEdge) / 1e6;
    }

    return {
      id,
      label,
      k: regList.length,
      regs: regList.map(slotName),
      savedStoresPerEdge: elimStores / Math.max(1, edgeWeightTotal),
      savedLoadsPerEdge: elimLoads / Math.max(1, edgeWeightTotal),
      savedMemOpsPerEdge,
      savedPctOfGprEdgeMemOps,
      savedPctOfRawHandoffs,
      avgPassthroughPerEdge,
      dynEdgesM,
      dynElimMemOpsM,
    };
  }

  const fixedSetResults = CANDIDATE_SETS.map((c) => evalFixedSet(c.id, c.label, c.regs));

  // Frequency-optimal top-K for K = 1..12
  const freqOptimalSweep = [];
  for (let k = 1; k <= 12; k++) {
    const topK = rankedByImpact.slice(0, k).map((x) => x.slot);
    freqOptimalSweep.push(evalFixedSet(`opt_k${k}`, `Freq-Optimal Top-${k}`, topK));
  }

  // Callee-specific AAPCS64 live-in / live-out mask upper bound (for budget R = 4, 5, 6, 8, 9, unlimited):
  // If each callee function takes up to R of its OWN `dstLoads` (prioritizing `srcStores ∩ dstLoads`,
  // then remaining `dstLoads`), how many edge memory ops are eliminated vs uniform K?
  const calleeSpecialized = [];
  for (const cap of [4, 5, 6, 8, 9, 32]) {
    let elimStores = 0;
    let elimLoads = 0;
    let elimRaw = 0;
    for (const e of resolvedEdges) {
      // Callee signature is fixed per callee (not per edge): choose callee's top `cap`
      // registers from `dstLoads` ordered by global AAPCS64 priority (x0..x7, sp, x8..x15, x19..x30).
      const aapcsOrder = [
        0, 1, 2, 3, 31, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 16, 17, 18,
      ];
      const calleeLive = [];
      for (const r of aapcsOrder) {
        if (e.dstLoads.has(r)) {
          calleeLive.push(r);
          if (calleeLive.length >= cap) break;
        }
      }
      for (const r of calleeLive) {
        // Callee always eliminates its prologue load of r.
        elimLoads += e.weight;
        // Caller eliminates its epilogue store of r ONLY if r is dead after or overwritten,
        // or if caller can keep it in register across the chain (strictly: caller skips store
        // if ALL targets take r, or conservatively if caller wrote r and passes it to callee
        // without needing it in mem 0 for a cold exit — same as uniform ABI when callee
        // takes ownership of r!). Note: if another later callee NOT taking r reads r from mem 0,
        // specialized ABI must STILL spill r to mem 0 at caller unless r is dead!
        // That's a CRITICAL subtlety of specialized masks vs uniform ABI:
        //   - Specialized live-in mask eliminates `dstLoads` for `r in calleeLive`,
        //     and eliminates `srcStores` ONLY if `src` knows `dst` overwrites `r` OR passes `r` onward!
        //   - Here we record BOTH upper-bound (optimistic: caller skips store if in calleeLive)
        //     and conservative (caller must still sync to mem 0 if callee doesn't own whole reg set).
        if (e.srcStores.has(r)) {
          elimStores += e.weight;
          elimRaw += e.weight;
        }
      }
    }
    calleeSpecialized.push({
      maxWidth: cap,
      label: cap === 32 ? "Callee-LiveIn (Unbounded)" : `Callee-LiveIn (max ${cap} regs)`,
      savedLoadsPerEdge: elimLoads / Math.max(1, edgeWeightTotal),
      savedStoresUpperBoundPerEdge: elimStores / Math.max(1, edgeWeightTotal),
      savedMemOpsUpperBoundPerEdge: (elimLoads + elimStores) / Math.max(1, edgeWeightTotal),
      savedPctUpperBound: (100 * (elimLoads + elimStores)) / Math.max(1, totalEdgeMemOps),
      savedPctLoadsOnly: (100 * elimLoads) / Math.max(1, totalEdgeMemOps),
    });
  }

  return {
    name,
    wasmPath,
    wasmBytes: mod.rawBytes,
    codeBytes: mod.codeBytes,
    totalFuncs: funcs.length,
    workerFuncs: workerFuncs.length,
    v2Dispatchers: funcs.length - workerFuncs.length,
    totalOps,
    prologueOps: totalPrologueOps,
    prologueBytes: totalPrologueBytes,
    epilogueOps: totalEpilogueOps,
    epilogueBytes: totalEpilogueBytes,
    regTrafficOpsPct: (100 * (totalPrologueOps + totalEpilogueOps)) / Math.max(1, totalOps),
    regTrafficBytesPct: (100 * (totalPrologueBytes + totalEpilogueBytes)) / Math.max(1, totalCodeBytes),
    counts: {
      prologue: { gpr: totalProGpr, vec: totalProVec, nzcv: totalProNzcv, tpidr: totalProTpidr },
      epilogue: { gpr: totalEpiGpr, vec: totalEpiVec, nzcv: totalEpiNzcv, tpidr: totalEpiTpidr },
      meanGprLoadsPerFunc,
      meanGprStoresPerFunc,
      meanGprMemOpsPerFunc: meanGprLoadsPerFunc + meanGprStoresPerFunc,
    },
    edges: {
      rawDirectEdges: edgeKindCounts.v2_xfer + edgeKindCounts.chain_return_call + edgeKindCounts.bl_native_call,
      byKind: edgeKindCounts,
      expandedWeightedEdges: edgeWeightTotal,
      meanSrcGprStoresPerEdge: meanEdgeStores,
      meanDstGprLoadsPerEdge: meanEdgeLoads,
      meanTotalGprMemOpsPerEdge: meanEdgeMemOps,
      meanRawHandoffPairsPerEdge: totalEdgeRawPairs / Math.max(1, edgeWeightTotal),
    },
    dynamic: dynStats || null,
    top12Regs: rankedByImpact.slice(0, 12),
    allRegs: regRanking,
    fixedSetSweep: fixedSetResults,
    freqOptimalSweep,
    calleeSpecialized,
  };
}

// ---- CLI Entry ---------------------------------------------------------------

function main() {
  const args = process.argv.slice(2);
  let dumpRoot = "/tmp/reg-abi-dump";
  let statsPath = "/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/stats-profile-v8.json";
  let jsonOut = "/Users/bigorangeqwq/projects/nanocell-labs/kwemu/tools/reg-abi/audit-report.json";
  let targets = ["e2e_sqlite", "e2e_chess", "e2e_quickjs", "json_parse"];

  for (let i = 0; i < args.length; i++) {
    if (args[i] === "--dump-root") dumpRoot = args[++i];
    else if (args[i] === "--stats") statsPath = args[++i];
    else if (args[i] === "--json-out") jsonOut = args[++i];
    else if (args[i] === "--targets") targets = args[++i].split(",");
  }

  // Load dynamic stats (first row per case = Cranelift default with v2 enabled)
  const dynMap = new Map();
  if (existsSync(statsPath)) {
    const sp = JSON.parse(readFileSync(statsPath, "utf8"));
    for (const r of sp.rows || []) {
      if (!dynMap.has(r.case)) {
        dynMap.set(r.case, {
          instret: r.instret,
          mips: r.mips,
          exec_ms: r.exec_ms,
          entries: r.jx.entries,
          region_hops: r.jx.region_hops,
          chained: r.jx.chained,
          v2_xfer: r.jx.v2_xfer,
          total_inter_fn_hops: (r.jx.chained || 0) + (r.jx.v2_xfer || 0),
          insns_per_inter_fn_hop: r.instret / Math.max(1, (r.jx.chained || 0) + (r.jx.v2_xfer || 0)),
        });
      }
    }
  }

  const results = [];
  for (const name of targets) {
    const wasmPath = resolve(dumpRoot, name, "super", "super.wasm");
    if (!existsSync(wasmPath)) {
      console.error(`Missing Super-Module: ${wasmPath}`);
      continue;
    }
    results.push(auditSuperModule(name, wasmPath, dynMap.get(name)));
  }

  // Print concise human-readable report
  console.log("=== Wave 11 Track 5: Static + Dynamic Register-Spill Audit (Real Super-Modules) ===\n");
  console.log(
    "Guest        | Funcs(W/D) | Pro+Epi Ops% | Bytes% | Avg GPR Ld/St/Fn | Edge Ld+St | RAW/Edge | Dyn Hops(M) | Insns/Hop"
  );
  console.log("-".repeat(118));
  for (const r of results) {
    const dynHops = r.dynamic ? (r.dynamic.total_inter_fn_hops / 1e6).toFixed(2) : "n/a";
    const iph = r.dynamic ? r.dynamic.insns_per_inter_fn_hop.toFixed(1) : "n/a";
    console.log(
      `${r.name.padEnd(12)} | ${String(r.workerFuncs).padStart(4)}/${String(r.v2Dispatchers).padEnd(4)} | ${r.regTrafficOpsPct.toFixed(2).padStart(11)}% | ${r.regTrafficBytesPct.toFixed(2).padStart(5)}% | ${r.counts.meanGprLoadsPerFunc.toFixed(1).padStart(5)} / ${r.counts.meanGprStoresPerFunc.toFixed(1).padStart(5)}    | ${r.edges.meanTotalGprMemOpsPerEdge.toFixed(2).padStart(10)} | ${r.edges.meanRawHandoffPairsPerEdge.toFixed(2).padStart(8)} | ${String(dynHops).padStart(11)} | ${String(iph).padStart(9)}`
    );
  }

  console.log("\n=== Top-10 Hottest GPRs per Guest (Edge Store% / Edge Load% / RAW Handoff% / Share of All GPR Edge MemOps) ===");
  for (const r of results) {
    console.log(`\n[${r.name}] (${r.edges.rawDirectEdges} direct edges: v2_xfer=${r.edges.byKind.v2_xfer}, chain_rc=${r.edges.byKind.chain_return_call}, bl_call=${r.edges.byKind.bl_native_call})`);
    const line = r.top12Regs
      .slice(0, 10)
      .map(
        (x) =>
          `${x.name}(L:${x.edgeDstLoadPct.toFixed(0)}%,S:${x.edgeSrcStorePct.toFixed(0)}%,RAW:${x.edgeRawHandoffPct.toFixed(0)}%,sh:${x.edgeMemOpsSharePct.toFixed(1)}%)`
      )
      .join(" | ");
    console.log("  " + line);
  }

  console.log("\n=== Width-K Sweep: Eliminated GPR Edge MemOps/Edge (% of all GPR edge mem0 loads+stores) & Dynamic Millions Eliminated ===");
  const header =
    "ABI Variant".padEnd(30) +
    results.map((r) => `| ${r.name.padStart(20)}`).join(" ");
  console.log(header);
  console.log("-".repeat(header.length));
  const nSets = results[0]?.fixedSetSweep.length || 0;
  for (let s = 0; s < nSets; s++) {
    const label = results[0].fixedSetSweep[s].label;
    const cols = results.map((r) => {
      const x = r.fixedSetSweep[s];
      const dm = x.dynElimMemOpsM != null ? `${x.dynElimMemOpsM.toFixed(0)}M` : "-";
      return `| ${x.savedMemOpsPerEdge.toFixed(1).padStart(4)} (${x.savedPctOfGprEdgeMemOps.toFixed(1).padStart(4)}%, ${dm.padStart(5)})`;
    });
    console.log(label.padEnd(30) + cols.join(" "));
  }

  console.log("\n=== Frequency-Optimal Top-K vs Callee-LiveIn Specialized Ceiling ===");
  for (const k of [4, 5, 6, 8, 9]) {
    const cols = results.map((r) => {
      const opt = r.freqOptimalSweep[k - 1];
      return `| ${opt.savedMemOpsPerEdge.toFixed(1).padStart(4)} (${opt.savedPctOfGprEdgeMemOps.toFixed(1).padStart(4)}%)`;
    });
    console.log(`Freq-Optimal Top-${k}`.padEnd(30) + cols.join(" "));
  }
  for (let ci = 0; ci < (results[0]?.calleeSpecialized.length || 0); ci++) {
    const label = results[0].calleeSpecialized[ci].label;
    const cols = results.map((r) => {
      const c = r.calleeSpecialized[ci];
      return `| ${c.savedMemOpsUpperBoundPerEdge.toFixed(1).padStart(4)} (${c.savedPctUpperBound.toFixed(1).padStart(4)}%)`;
    });
    console.log(label.padEnd(30) + cols.join(" "));
  }

  const report = {
    generated_at: new Date().toISOString(),
    dump_root: dumpRoot,
    guests: results,
  };
  writeFileSync(jsonOut, JSON.stringify(report, null, 2));
  console.log(`\nWrote full audit JSON to ${jsonOut}`);
}

if (process.argv[1] && basename(process.argv[1]) === "audit-reg-abi.mjs") {
  main();
}
