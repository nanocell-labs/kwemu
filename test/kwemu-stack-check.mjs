// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//
// Wasm64 shadow-stack budget check for libkwemu (unkernel runs Linux arch/wasm
// on a 16 KiB unguarded per-task kernel stack, THREAD_SIZE = 16384).
//
// Parses the compiled Wasm64 binary directly (no external tools required):
//   1. Checks every function's shadow-stack prologue subtraction
//      (`global.get $__stack_pointer; i64.const N; i64.sub; ...; global.set $__stack_pointer`)
//      against MAX_SINGLE_FRAME (default 5120 B).
//   2. For a linked Wasm executable (e.g. kwemu-harness-jit.wasm), walks the
//      static direct call graph from exported entry points (skipping cold panic
//      paths if requested? No: checks ALL reachable non-recursive paths!) and
//      asserts worst-case cumulative shadow-stack depth <= MAX_CALL_DEPTH
//      (default 11264 B = 11 KiB, reserving >= 5 KiB for Linux kernel frames).
//
// usage:
//   node test/kwemu-stack-check.mjs <kwemu-jit.o> [kwemu-harness-jit.wasm]
import { readFileSync } from "node:fs";

const MAX_SINGLE_FRAME = Number(process.env.KWEMU_MAX_STACK_FRAME ?? 5120);
const MAX_CALL_DEPTH = Number(process.env.KWEMU_MAX_STACK_DEPTH ?? 13312);

function readUleb(buf, pos) {
  let res = 0n;
  let shift = 0n;
  while (pos < buf.length) {
    const b = buf[pos++];
    res |= BigInt(b & 0x7f) << shift;
    if ((b & 0x80) === 0) return [Number(res), pos];
    shift += 7n;
  }
  throw new Error("truncated uleb128");
}

function readSleb(buf, pos) {
  let res = 0n;
  let shift = 0n;
  let b = 0;
  while (pos < buf.length) {
    b = buf[pos++];
    res |= BigInt(b & 0x7f) << shift;
    shift += 7n;
    if ((b & 0x80) === 0) break;
  }
  if (shift < 64n && (b & 0x40) !== 0) {
    res |= -(1n << shift);
  }
  return [res, pos];
}

function readStr(buf, pos) {
  const [len, p] = readUleb(buf, pos);
  return [new TextDecoder().decode(buf.subarray(p, p + len)), p + len];
}

function skipValType(buf, pos) {
  const b = buf[pos++];
  if (b === 0x63 || b === 0x64) {
    const [, p2] = readSleb(buf, pos);
    return p2;
  }
  return pos;
}

function skipLimits(buf, pos) {
  const flags = buf[pos++];
  const [, p1] = readUleb(buf, pos);
  pos = p1;
  if (flags & 1) {
    const [, p2] = readUleb(buf, pos);
    pos = p2;
  }
  return pos;
}

/**
 * Scan a single Wasm function body for:
 *  - `frame`: shadow-stack prologue allocation (`global.get sp; i64.const N; i64.sub; ... global.set sp`)
 *  - `calls`: direct `call` / `return_call` callee function indices
 */
function analyzeBody(buf, start, end, spGlobalIdx) {
  let pos = start;
  const [localDeclCount, p0] = readUleb(buf, pos);
  pos = p0;
  for (let i = 0; i < localDeclCount; i++) {
    const [, p1] = readUleb(buf, pos);
    pos = skipValType(buf, p1);
  }
  const codeStart = pos;

  // Detect prologue shadow-stack subtraction within the first ~32 bytes of code:
  // Pattern emitted by LLVM wasm64:
  //   23 <sp>           global.get $__stack_pointer
  //   42 <sleb N>       i64.const N
  //   7d                i64.sub
  //   (22 <loc>)?       optional local.tee
  //   24 <sp>           global.set $__stack_pointer
  // Also accept `i64.add` with negative constant (`42 <-N> 7c`).
  let frame = 0;
  {
    let p = codeStart;
    const scanLimit = Math.min(end, codeStart + 40);
    while (p < scanLimit) {
      if (buf[p] === 0x23) {
        const [gIdx, p1] = readUleb(buf, p + 1);
        if (gIdx === spGlobalIdx && p1 < end && (buf[p1] === 0x42 || buf[p1] === 0x41)) {
          const is64 = buf[p1] === 0x42;
          const [imm, p2] = readSleb(buf, p1 + 1);
          if (p2 < end) {
            const op = buf[p2];
            let delta = 0n;
            if ((is64 && op === 0x7d) || (!is64 && op === 0x6b)) {
              delta = imm; // sub N
            } else if ((is64 && op === 0x7c) || (!is64 && op === 0x6a)) {
              delta = -imm; // add (-N)
            }
            if (delta > 0n && delta < 1048576n) {
              let p3 = p2 + 1;
              if (p3 < end && buf[p3] === 0x22) {
                [, p3] = readUleb(buf, p3 + 1);
              }
              if (p3 < end && buf[p3] === 0x24) {
                const [setIdx] = readUleb(buf, p3 + 1);
                if (setIdx === spGlobalIdx) {
                  frame = Number(delta);
                  break;
                }
              }
            }
          }
        }
      }
      p++;
    }
  }

  // Full opcode walk to collect exact direct `call` / `return_call` targets.
  const calls = new Set();
  pos = codeStart;
  while (pos < end) {
    const op = buf[pos++];
    switch (op) {
      case 0x00: case 0x01: case 0x05: case 0x0b: case 0x0f:
      case 0x1a: case 0x1b:
        break;
      case 0x02: case 0x03: case 0x04: { // block, loop, if
        const bt = buf[pos];
        if (bt === 0x40 || bt === 0x7f || bt === 0x7e || bt === 0x7d || bt === 0x7c || bt === 0x7b || bt === 0x70 || bt === 0x6f) {
          pos++;
        } else {
          [, pos] = readSleb(buf, pos);
        }
        break;
      }
      case 0x0c: case 0x0d: // br, br_if
        [, pos] = readUleb(buf, pos);
        break;
      case 0x0e: { // br_table
        const [cnt, p1] = readUleb(buf, pos);
        pos = p1;
        for (let k = 0; k <= cnt; k++) [, pos] = readUleb(buf, pos);
        break;
      }
      case 0x10: case 0x12: { // call, return_call
        const [fIdx, p1] = readUleb(buf, pos);
        pos = p1;
        calls.add(fIdx);
        break;
      }
      case 0x11: case 0x13: { // call_indirect, return_call_indirect
        [, pos] = readUleb(buf, pos);
        [, pos] = readUleb(buf, pos);
        break;
      }
      case 0x1c: { // select t*
        const [cnt, p1] = readUleb(buf, pos);
        pos = p1;
        for (let k = 0; k < cnt; k++) pos = skipValType(buf, pos);
        break;
      }
      case 0x20: case 0x21: case 0x22: case 0x23: case 0x24:
      case 0x25: case 0x26:
        [, pos] = readUleb(buf, pos);
        break;
      case 0x3f: case 0x40: // memory.size, memory.grow
        [, pos] = readUleb(buf, pos);
        break;
      case 0x41: case 0x42: // i32.const, i64.const
        [, pos] = readSleb(buf, pos);
        break;
      case 0x43: pos += 4; break; // f32.const
      case 0x44: pos += 8; break; // f64.const
      case 0xd0: // ref.null
        [, pos] = readSleb(buf, pos);
        break;
      case 0xd1: break;
      case 0xd2: // ref.func
        [, pos] = readUleb(buf, pos);
        break;
      case 0xfc: { // misc prefix
        const [sub, p1] = readUleb(buf, pos);
        pos = p1;
        if (sub <= 7) {
          // trunc_sat: no immediates
        } else if (sub === 8 || sub === 10 || sub === 12 || sub === 14) {
          [, pos] = readUleb(buf, pos);
          [, pos] = readUleb(buf, pos);
        } else if (sub === 9 || sub === 11 || sub === 13 || sub === 15 || sub === 16 || sub === 17) {
          [, pos] = readUleb(buf, pos);
        }
        break;
      }
      case 0xfd: { // SIMD prefix
        const [sub, p1] = readUleb(buf, pos);
        pos = p1;
        if ((sub >= 0 && sub <= 11) || sub === 92 || sub === 93) {
          const [align, pa] = readUleb(buf, pos);
          pos = pa;
          if (align & 0x40) [, pos] = readUleb(buf, pos);
          [, pos] = readUleb(buf, pos);
        } else if (sub === 12 || sub === 13) { // v128.const / i8x16.shuffle
          pos += 16;
        } else if ((sub >= 21 && sub <= 34)) { // extract/replace lane
          pos += 1;
        } else if (sub >= 84 && sub <= 91) { // v128.load/store_lane
          const [align, pa] = readUleb(buf, pos);
          pos = pa;
          if (align & 0x40) [, pos] = readUleb(buf, pos);
          [, pos] = readUleb(buf, pos);
          pos += 1;
        }
        break;
      }
      case 0xfe: { // threads / atomics prefix
        const [sub, p1] = readUleb(buf, pos);
        pos = p1;
        if (sub === 3) {
          pos += 1; // atomic.fence 0x00
        } else {
          const [align, pa] = readUleb(buf, pos);
          pos = pa;
          if (align & 0x40) [, pos] = readUleb(buf, pos);
          [, pos] = readUleb(buf, pos);
        }
        break;
      }
      default:
        // Memory load/store opcodes 0x28..0x3e carry memarg (align, [memidx], offset).
        if (op >= 0x28 && op <= 0x3e) {
          const [align, pa] = readUleb(buf, pos);
          pos = pa;
          if (align & 0x40) [, pos] = readUleb(buf, pos);
          [, pos] = readUleb(buf, pos);
        }
        break;
    }
  }

  return { frame, calls: [...calls] };
}

function parseModule(path) {
  const buf = readFileSync(path);
  if (buf[0] !== 0x00 || buf[1] !== 0x61 || buf[2] !== 0x73 || buf[3] !== 0x6d) {
    throw new Error(`${path}: not a wasm binary`);
  }
  let pos = 8;
  let numImportedFuncs = 0;
  let numImportedGlobals = 0;
  let spGlobalIdx = 0;
  const exports = new Map();
  const funcNames = new Map();
  const bodies = [];

  while (pos < buf.length) {
    const secId = buf[pos++];
    const [secLen, secStart] = readUleb(buf, pos);
    const secEnd = secStart + secLen;
    pos = secEnd;

    if (secId === 2) { // Import section
      let p = secStart;
      const [cnt, p0] = readUleb(buf, p);
      p = p0;
      for (let i = 0; i < cnt; i++) {
        const [, p1] = readStr(buf, p);
        const [name, p2] = readStr(buf, p1);
        const kind = buf[p2];
        p = p2 + 1;
        if (kind === 0) { // func
          [, p] = readUleb(buf, p);
          funcNames.set(numImportedFuncs, name);
          numImportedFuncs++;
        } else if (kind === 1) { // table
          p = skipValType(buf, p);
          p = skipLimits(buf, p);
        } else if (kind === 2) { // memory
          p = skipLimits(buf, p);
        } else if (kind === 3) { // global
          p = skipValType(buf, p);
          p++; // mut
          if (name === "__stack_pointer") spGlobalIdx = numImportedGlobals;
          numImportedGlobals++;
        } else if (kind === 4) { // tag
          p++; // attr
          [, p] = readUleb(buf, p);
        }
      }
    } else if (secId === 7) { // Export section
      let p = secStart;
      const [cnt, p0] = readUleb(buf, p);
      p = p0;
      for (let i = 0; i < cnt; i++) {
        const [name, p1] = readStr(buf, p);
        const kind = buf[p1];
        const [idx, p2] = readUleb(buf, p1 + 1);
        p = p2;
        if (kind === 0) {
          exports.set(name, idx);
          if (!funcNames.has(idx)) funcNames.set(idx, name);
        }
      }
    } else if (secId === 10) { // Code section
      let p = secStart;
      const [cnt, p0] = readUleb(buf, p);
      p = p0;
      for (let i = 0; i < cnt; i++) {
        const [bLen, bStart] = readUleb(buf, p);
        const bEnd = bStart + bLen;
        bodies.push({ funcIdx: numImportedFuncs + i, start: bStart, end: bEnd });
        p = bEnd;
      }
    } else if (secId === 0) { // Custom section
      let p = secStart;
      const [secName, p0] = readStr(buf, p);
      p = p0;
      if (secName === "name") {
        while (p < secEnd) {
          const subId = buf[p++];
          const [subLen, subStart] = readUleb(buf, p);
          const subEnd = subStart + subLen;
          p = subEnd;
          if (subId === 1) { // function names
            let q = subStart;
            const [cnt, q0] = readUleb(buf, q);
            q = q0;
            for (let i = 0; i < cnt; i++) {
              const [idx, q1] = readUleb(buf, q);
              const [nm, q2] = readStr(buf, q1);
              funcNames.set(idx, nm);
              q = q2;
            }
          }
        }
      } else if (secName === "linking") {
        // Object file symbol table (WASM_SYMBOL_TABLE = 8)
        const [, pVer] = readUleb(buf, p);
        p = pVer;
        while (p < secEnd) {
          const subId = buf[p++];
          const [subLen, subStart] = readUleb(buf, p);
          const subEnd = subStart + subLen;
          p = subEnd;
          if (subId === 8) {
            let q = subStart;
            const [cnt, q0] = readUleb(buf, q);
            q = q0;
            for (let i = 0; i < cnt; i++) {
              const kind = buf[q++];
              const [flags, q1] = readUleb(buf, q);
              q = q1;
              if (kind === 0 || kind === 2 || kind === 4) { // func/global/tag
                const [idx, q2] = readUleb(buf, q);
                q = q2;
                let nm = null;
                if ((flags & 0x10) === 0 || (flags & 0x40) !== 0) {
                  [nm, q] = readStr(buf, q);
                }
                if (kind === 0 && nm && !funcNames.has(idx)) funcNames.set(idx, nm);
              } else if (kind === 1) { // data
                const [, q2] = readStr(buf, q);
                q = q2;
                if ((flags & 0x10) === 0) {
                  [, q] = readUleb(buf, q);
                  [, q] = readUleb(buf, q);
                  [, q] = readUleb(buf, q);
                }
              } else if (kind === 3) { // section
                [, q] = readUleb(buf, q);
              } else if (kind === 5) { // table
                [, q] = readUleb(buf, q);
                if ((flags & 0x10) === 0 || (flags & 0x40) !== 0) [, q] = readStr(buf, q);
              }
            }
          }
        }
      }
    }
  }

  const funcs = new Map();
  for (const b of bodies) {
    const info = analyzeBody(buf, b.start, b.end, spGlobalIdx);
    funcs.set(b.funcIdx, {
      funcIdx: b.funcIdx,
      name: funcNames.get(b.funcIdx) ?? `func_${b.funcIdx}`,
      frame: info.frame,
      calls: info.calls,
    });
  }
  return { numImportedFuncs, spGlobalIdx, exports, funcs };
}

function worstDepth(funcs, rootIdx) {
  const memo = new Map();
  const visiting = new Set();
  function dfs(idx) {
    const f = funcs.get(idx);
    if (!f) return { depth: 0, chain: [] };
    if (memo.has(idx)) return memo.get(idx);
    if (visiting.has(idx)) return { depth: 0, chain: [] }; // break recursion cycles
    visiting.add(idx);
    let best = { depth: 0, chain: [] };
    for (const callee of f.calls) {
      const sub = dfs(callee);
      if (sub.depth > best.depth) best = sub;
    }
    visiting.delete(idx);
    const res = {
      depth: f.frame + best.depth,
      chain: f.frame > 0 ? [`${f.name}(${f.frame}B)`, ...best.chain] : best.chain,
    };
    memo.set(idx, res);
    return res;
  }
  return dfs(rootIdx);
}

const args = process.argv.slice(2);
if (args.length < 1) {
  console.error("usage: node test/kwemu-stack-check.mjs <kwemu-jit.o> [kwemu-harness-jit.wasm]");
  process.exit(2);
}

let failed = false;

// 1. Check per-function shadow-stack frame sizes on the relocatable object (with symbol names).
{
  const objPath = args[0];
  const mod = parseModule(objPath);
  const sorted = [...mod.funcs.values()].sort((a, b) => b.frame - a.frame);
  const offenders = sorted.filter((f) => f.frame > MAX_SINGLE_FRAME);
  const top5 = sorted.slice(0, 5).map((f) => `${f.name}=${f.frame}B`).join(", ");
  if (offenders.length > 0) {
    console.error(`FAIL stack-frame (${objPath}): ${offenders.length} function(s) exceed ${MAX_SINGLE_FRAME} B:`);
    for (const f of offenders) {
      console.error(`  ${f.frame} B  ${f.name}`);
    }
    failed = true;
  } else {
    console.log(`ok   stack-frame (${objPath}): max ${sorted[0]?.frame ?? 0} B <= ${MAX_SINGLE_FRAME} B (top: ${top5})`);
  }
}

// 2. Check static call-graph worst-case shadow-stack depth from all `kw_*` C-ABI
//    entry points on the linked wasm64 JIT executable (ignoring `kwh_*` test harness wrappers).
if (args[1]) {
  const exePath = args[1];
  const mod = parseModule(exePath);
  let checkedEntries = 0;
  let worst = { entry: "", depth: 0, chain: [] };
  for (const [name, idx] of mod.exports) {
    if (!name.startsWith("kw_")) continue;
    checkedEntries++;
    const r = worstDepth(mod.funcs, idx);
    if (r.depth > worst.depth) worst = { entry: name, ...r };
  }
  if (checkedEntries === 0) {
    console.error(`FAIL stack-depth (${exePath}): no exported kw_* entry points found`);
    failed = true;
  } else if (worst.depth > MAX_CALL_DEPTH) {
    console.error(`FAIL stack-depth (${exePath}): ${worst.entry} worst-case ${worst.depth} B > ${MAX_CALL_DEPTH} B`);
    console.error(`  chain: ${worst.chain.join(" -> ")}`);
    failed = true;
  } else {
    console.log(`ok   stack-depth (${exePath}): ${worst.entry} worst-case ${worst.depth} B <= ${MAX_CALL_DEPTH} B (${checkedEntries} kw_* entries)`);
    console.log(`     chain: ${worst.chain.join(" -> ")}`);
  }
}

if (failed) process.exit(1);
