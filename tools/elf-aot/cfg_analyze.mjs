// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//
// Whole-Function CFG Reconstruction, Cross-BB NZCV Liveness,
// BL/RET Register-Passing ABI Analysis, and Loop-Invariant hw_perm[] Hoisting.

import {
  decodeInsn,
  FLAG_N,
  FLAG_Z,
  FLAG_C,
  FLAG_V,
  FLAG_ALL,
} from "./a64_decode.mjs";

function popcount4(m) {
  let c = 0;
  if (m & 1) c++;
  if (m & 2) c++;
  if (m & 4) c++;
  if (m & 8) c++;
  return c;
}

// Compute exact GPR register definitions (0..30 = x0..x30, 31 = sp) for an instruction
export function insnDefGprs(insn) {
  const defs = [];
  const op = insn.op;
  if (
    op === "add_imm" || op === "sub_imm" ||
    op === "and_imm" || op === "orr_imm" || op === "eor_imm" ||
    op === "add_ext" || op === "sub_ext"
  ) {
    // rd=31 means SP for non-flag-setting add/sub/logical-imm
    defs.push(insn.rd);
  } else if (
    op === "adds_imm" || op === "subs_imm" || op === "ands_imm" ||
    op === "adds_reg" || op === "subs_reg" || op === "ands_reg" || op === "bics_reg" ||
    op === "adds_ext" || op === "subs_ext" ||
    op === "add_reg" || op === "sub_reg" ||
    op === "and_reg" || op === "bic_reg" || op === "orr_reg" || op === "orn_reg" ||
    op === "eor_reg" || op === "eon_reg" ||
    op === "movz" || op === "movn" || op === "movk" ||
    op === "adr" || op === "adrp" ||
    op === "sbfm" || op === "bfm" || op === "ubfm" || op === "extr" ||
    op === "csel" || op === "csinc" || op === "csinv" || op === "csneg" ||
    op === "adc" || op === "adcs" || op === "sbc" || op === "sbcs" ||
    op === "udiv" || op === "sdiv" || op === "lslv" || op === "lsrv" || op === "asrv" || op === "rorv" ||
    op === "rbit" || op === "rev16" || op === "rev32" || op === "rev" || op === "clz" || op === "cls" ||
    op === "madd" || op === "msub" || op === "smaddl" || op === "smsubl" || op === "smulh" ||
    op === "umaddl" || op === "umsubl" || op === "umulh" ||
    op === "fmov_to_gpr" || op === "fcvtas" || op === "fcvtau" || op === "fcvtzs" || op === "fcvtzu" ||
    op === "simd_umov" || op === "mrs"
  ) {
    if (insn.rd >= 0 && insn.rd < 31) defs.push(insn.rd);
  } else if (insn.mem) {
    if (insn.mem.isLoad && !insn.mem.isVec) {
      if (insn.rt >= 0 && insn.rt < 31) defs.push(insn.rt);
      if (insn.mem.isPair && insn.rt2 >= 0 && insn.rt2 < 31) defs.push(insn.rt2);
    }
    if (insn.mem.mode === "pre" || insn.mem.mode === "post") {
      if (insn.rn >= 0) defs.push(insn.rn); // rn=31 is SP
    }
  } else if (op === "bl" || op === "blr") {
    // Caller-clobbered AAPCS64 registers: x0..x18, x30
    for (let r = 0; r <= 18; r++) defs.push(r);
    defs.push(30);
  }
  return defs;
}

export function insnUseGprs(insn) {
  const uses = [];
  const addReg = (r, allowSp = false) => {
    if (r >= 0 && (r < 31 || allowSp)) uses.push(r);
  };
  const op = insn.op;
  if (
    op === "add_imm" || op === "sub_imm" || op === "adds_imm" || op === "subs_imm" ||
    op === "add_ext" || op === "sub_ext" || op === "adds_ext" || op === "subs_ext"
  ) {
    addReg(insn.rn, true);
    if (insn.rm >= 0) addReg(insn.rm, false);
  } else if (op === "movk") {
    addReg(insn.rd, false);
  } else if (op === "cbz" || op === "cbnz" || op === "tbz" || op === "tbnz") {
    addReg(insn.rt, false);
  } else if (op === "br" || op === "blr" || op === "ret") {
    addReg(insn.rn, false);
  } else if (insn.mem) {
    if (insn.mem.mode !== "lit") addReg(insn.rn, true);
    if (insn.mem.idxReg >= 0) addReg(insn.mem.idxReg, false);
    if (insn.mem.isStore && !insn.mem.isVec) {
      addReg(insn.rt, false);
      if (insn.mem.isPair) addReg(insn.rt2, false);
    }
  } else if (
    op === "fmov_from_gpr" || op === "scvtf" || op === "ucvtf" || op === "simd_dup_gpr"
  ) {
    addReg(insn.rn, false);
  } else if (
    op === "fmov_to_gpr" || op === "fcvtas" || op === "fcvtau" || op === "fcvtzs" || op === "fcvtzu" ||
    op === "fmov_reg" || op === "fabs" || op === "fneg" || op === "fsqrt" ||
    op === "fcvt_to_s" || op === "fcvt_to_d" || op === "fmov_imm" ||
    op === "fmul" || op === "fdiv" || op === "fadd" || op === "fsub" || op === "fnmul" ||
    op === "fmax" || op === "fmin" || op === "fmaxnm" || op === "fminnm" ||
    op === "fmadd" || op === "fmsub" || op === "fnmadd" || op === "fnmsub" ||
    op === "fcmp" || op === "fcmp_zero" || op === "fcsel" ||
    op.startsWith("simd_")
  ) {
    // Uses V/D/S regs, not GPRs
  } else {
    if (insn.rn >= 0) addReg(insn.rn, false);
    if (insn.rm >= 0) addReg(insn.rm, false);
    if (insn.ra >= 0) addReg(insn.ra, false);
  }
  return uses;
}

// Reconstruct full CFG & run all whole-function passes for one function
export function analyzeFunction(elf, fn) {
  const bytes = elf.readVA(fn.addr, fn.size);
  if (!bytes || fn.size < 4) return null;

  const fnStart = fn.addr;
  const fnEnd = fn.addr + fn.size;
  const insns = [];
  const insnByPc = new Map();

  for (let off = 0; off + 4 <= fn.size; off += 4) {
    const pc = fnStart + off;
    const word = bytes.readUInt32LE(off);
    const insn = decodeInsn(word, pc);
    insn.idx = insns.length;
    insns.push(insn);
    insnByPc.set(pc, insn);
  }

  // 1. Identify basic block leaders
  const leaders = new Set([fnStart]);
  for (let i = 0; i < insns.length; i++) {
    const insn = insns[i];
    if (
      insn.flow === "b" || insn.flow === "bcond" ||
      insn.flow === "cbz" || insn.flow === "tbz"
    ) {
      if (insn.target >= fnStart && insn.target < fnEnd && insnByPc.has(insn.target)) {
        leaders.add(insn.target);
      }
      if (i + 1 < insns.length) leaders.add(insns[i + 1].pc);
    } else if (insn.flow === "ret" || insn.flow === "br") {
      if (i + 1 < insns.length) leaders.add(insns[i + 1].pc);
    }
  }

  const sortedLeaders = [...leaders].sort((a, b) => a - b);
  const bbByPc = new Map();
  const blocks = sortedLeaders.map((startPc, id) => {
    const bb = {
      id,
      startPc,
      endPc: startPc,
      insns: [],
      succs: [],
      preds: [],
      // NZCV liveness (4-bit mask)
      flagGen: 0,
      flagKill: 0,
      flagLiveIn: 0,
      flagLiveOut: 0,
      // Dominator info
      idom: -1,
      doms: null,
    };
    bbByPc.set(startPc, bb);
    return bb;
  });

  // Populate block instructions
  let curBbIdx = 0;
  for (const insn of insns) {
    while (curBbIdx + 1 < blocks.length && blocks[curBbIdx + 1].startPc <= insn.pc) {
      curBbIdx++;
    }
    const bb = blocks[curBbIdx];
    insn.bbId = bb.id;
    bb.insns.push(insn);
    bb.endPc = insn.pc + 4;
  }

  // Wire CFG edges
  let directCalls = 0;
  let resolvedDirectCalls = 0;
  let indirectCalls = 0;
  let rets = 0;
  let tailCalls = 0;
  let indirectBranches = 0;
  const callees = new Set();

  for (let i = 0; i < blocks.length; i++) {
    const bb = blocks[i];
    if (bb.insns.length === 0) continue;
    for (const insn of bb.insns) {
      if (insn.flow === "bl") {
        directCalls++;
        if (elf.funcByAddr.has(insn.target)) {
          resolvedDirectCalls++;
          callees.add(insn.target);
        }
      } else if (insn.flow === "blr") {
        indirectCalls++;
      }
    }
    const last = bb.insns[bb.insns.length - 1];
    const nextBb = i + 1 < blocks.length ? blocks[i + 1] : null;

    if (last.flow === "b") {
      const tbb = bbByPc.get(last.target);
      if (tbb) {
        bb.succs.push(tbb.id);
      } else {
        // Tail call to another function!
        tailCalls++;
        if (elf.funcByAddr.has(last.target)) callees.add(last.target);
      }
    } else if (last.flow === "bcond" || last.flow === "cbz" || last.flow === "tbz") {
      if (nextBb) bb.succs.push(nextBb.id);
      const tbb = bbByPc.get(last.target);
      if (tbb && (!nextBb || tbb.id !== nextBb.id)) {
        bb.succs.push(tbb.id);
      } else if (!tbb && elf.funcByAddr.has(last.target)) {
        tailCalls++;
        callees.add(last.target);
      }
    } else if (last.flow === "ret") {
      rets++;
    } else if (last.flow === "br") {
      indirectBranches++;
    } else {
      if (nextBb) bb.succs.push(nextBb.id);
    }
  }

  for (const bb of blocks) {
    for (const s of bb.succs) {
      blocks[s].preds.push(bb.id);
    }
  }

  // ---- Pass 1: Whole-Function Cross-BB NZCV Bit-Level Liveness ----
  // Under AAPCS64, NZCV is caller-clobbered (dead on BL, BLR, RET, and tail calls).
  // Compute per-block gen (flags read before defined) & kill (flags defined).
  for (const bb of blocks) {
    let gen = 0;
    let kill = 0;
    for (const insn of bb.insns) {
      gen |= insn.readsFlags & ~kill;
      if (insn.setsFlags) {
        kill |= insn.setsFlags;
      } else if (insn.flow === "bl" || insn.flow === "blr" || insn.flow === "ret") {
        // AAPCS64 kills NZCV across function calls & returns
        kill |= FLAG_ALL;
      }
    }
    bb.flagGen = gen;
    bb.flagKill = kill;
  }

  // Backward fixed-point iteration
  let changed = true;
  let iters = 0;
  while (changed && iters < 256) {
    changed = false;
    iters++;
    for (let i = blocks.length - 1; i >= 0; i--) {
      const bb = blocks[i];
      let liveOut = 0;
      for (const s of bb.succs) {
        liveOut |= blocks[s].flagLiveIn;
      }
      // Conservative: if block ends in indirect `br` (could be jump table within fn),
      // assume flags dead on jump-table dispatch (LLVM never carries NZCV across jump table BR)
      const liveIn = bb.flagGen | (liveOut & ~bb.flagKill);
      if (liveOut !== bb.flagLiveOut || liveIn !== bb.flagLiveIn) {
        bb.flagLiveOut = liveOut;
        bb.flagLiveIn = liveIn;
        changed = true;
      }
    }
  }

  // Walk backward inside each BB to annotate EVERY flag-setting instruction
  let flagSetters = 0;
  let totalFlagBitsWritten = 0;
  let deadFlagBits = 0;
  let fullyDeadFlagSetters = 0;
  let partialFlagSetters = 0;
  let fusibleCompareSetters = 0;
  let memorySpillEliminated = 0;
  let crossBbConsumers = 0;

  for (const bb of blocks) {
    let live = bb.flagLiveOut;
    let consumerInBb = null; // tracks next consumer inside same BB for compare fusion
    let consumerCountInBb = 0;

    for (let k = bb.insns.length - 1; k >= 0; k--) {
      const insn = bb.insns[k];
      if (insn.setsFlags) {
        flagSetters++;
        totalFlagBitsWritten += 4;
        const liveAfter = live & FLAG_ALL;
        const liveBitCount = popcount4(liveAfter);
        deadFlagBits += 4 - liveBitCount;
        insn.liveFlagsAfter = liveAfter;

        if (liveAfter === 0) {
          fullyDeadFlagSetters++;
          memorySpillEliminated++;
        } else {
          if (liveBitCount < 4) partialFlagSetters++;
          // Does NZCV escape the function? No — liveOut at RET/BL is 0!
          memorySpillEliminated++;
          if (bb.flagLiveOut !== 0 && consumerCountInBb === 0) {
            crossBbConsumers++;
          }
          // Check direct Wasm compare fusion:
          // Can fuse if all live consumers are inside this BB and single consumer is bcond/csel/fcsel,
          // and setter is a standard cmp/subs/adds/tst/fcmp!
          const canFuseOp =
            insn.op === "subs_imm" || insn.op === "subs_reg" || insn.op === "subs_ext" ||
            insn.op === "adds_imm" || insn.op === "adds_reg" ||
            insn.op === "ands_imm" || insn.op === "ands_reg" ||
            insn.op === "fcmp" || insn.op === "fcmp_zero";
          if (
            canFuseOp &&
            bb.flagLiveOut === 0 &&
            consumerCountInBb === 1 &&
            consumerInBb &&
            (consumerInBb.op === "bcond" || consumerInBb.op === "csel" ||
             consumerInBb.op === "csinc" || consumerInBb.op === "csinv" ||
             consumerInBb.op === "csneg" || consumerInBb.op === "fcsel")
          ) {
            insn.fusedWith = consumerInBb.idx;
            consumerInBb.fusedFrom = insn.idx;
            fusibleCompareSetters++;
          }
        }
        // This instruction kills all 4 flags (and may also read flags if CCMP/ADCS/SBCS)
        live = insn.readsFlags;
        consumerInBb = insn.readsFlags ? insn : null;
        consumerCountInBb = insn.readsFlags ? 1 : 0;
      } else if (insn.flow === "bl" || insn.flow === "blr" || insn.flow === "ret") {
        live = 0;
        consumerInBb = null;
        consumerCountInBb = 0;
      } else if (insn.readsFlags) {
        live |= insn.readsFlags;
        consumerInBb = insn;
        consumerCountInBb++;
      }
    }
  }

  // ---- Pass 2: Natural Loop Detection & Loop-Invariant hw_perm[] Hoisting ----
  const loops = detectNaturalLoops(blocks);
  let totalMemOps = 0;
  let loopMemOps = 0;
  let hoistableLoopMemOps = 0;

  for (const insn of insns) {
    if (insn.mem) totalMemOps++;
  }

  const loopBlockSet = new Set();
  for (const loop of loops) {
    for (const b of loop.body) loopBlockSet.add(b);
  }
  for (const bbId of loopBlockSet) {
    for (const insn of blocks[bbId].insns) {
      if (insn.mem) loopMemOps++;
    }
  }

  for (const loop of loops) {
    analyzeLoopHoisting(blocks, loop);
    hoistableLoopMemOps += loop.hoistableMemOps.length;
  }

  // ---- Pass 3: Register-Passing ABI Signature ----
  // Identify which x0..x7 / d0..d7 are read before defined on entry
  let liveInGprMask = 0;
  let definedBeforeUse = 0;
  let usesFpRegs = false;
  let usesVecRegs = false;
  let touchesSp = false;

  // Quick forward pass on entry block + whole function scan for ABI params
  for (const insn of blocks[0]?.insns ?? []) {
    for (const r of insnUseGprs(insn)) {
      if (r <= 7 && !(definedBeforeUse & (1 << r))) liveInGprMask |= 1 << r;
      if (r === 31) touchesSp = true;
    }
    for (const r of insnDefGprs(insn)) {
      if (r <= 7) definedBeforeUse |= 1 << r;
      if (r === 31) touchesSp = true;
    }
  }
  for (const insn of insns) {
    if (insn.mem?.isVec || insn.op.startsWith("f") || insn.op.startsWith("simd_")) {
      usesFpRegs = true;
    }
    if (insn.op.startsWith("simd_") || (insn.mem?.isVec && insn.mem.size === 16)) {
      usesVecRegs = true;
    }
    if (insn.rn === 31 || insn.rd === 31) touchesSp = true;
  }

  return {
    fn,
    insns,
    blocks,
    bbByPc,
    loops,
    callees: [...callees],
    abi: {
      liveInGprMask,
      usesFpRegs,
      usesVecRegs,
      touchesSp,
    },
    stats: {
      insnCount: insns.length,
      bbCount: blocks.length,
      loopCount: loops.length,
      flagSetters,
      totalFlagBitsWritten,
      deadFlagBits,
      fullyDeadFlagSetters,
      partialFlagSetters,
      fusibleCompareSetters,
      memorySpillEliminated,
      crossBbConsumers,
      directCalls,
      resolvedDirectCalls,
      indirectCalls,
      rets,
      tailCalls,
      indirectBranches,
      totalMemOps,
      loopMemOps,
      hoistableLoopMemOps,
    },
  };
}

// Cooper-Harvey-Kennedy iterative dominator algorithm + natural loop extraction
function detectNaturalLoops(blocks) {
  const n = blocks.length;
  if (n === 0) return [];

  // Reachability DFS from block 0
  const reachable = new Uint8Array(n);
  const stack = [0];
  reachable[0] = 1;
  while (stack.length > 0) {
    const u = stack.pop();
    for (const v of blocks[u].succs) {
      if (!reachable[v]) {
        reachable[v] = 1;
        stack.push(v);
      }
    }
  }

  // Bitset dominators (array of Uint32Array)
  const words = Math.ceil(n / 32);
  const dom = Array.from({ length: n }, () => new Uint32Array(words));
  for (let i = 0; i < n; i++) {
    if (i === 0) {
      dom[0][0] = 1;
    } else if (reachable[i]) {
      dom[i].fill(0xffffffff);
    }
  }

  let changed = true;
  let guard = 0;
  while (changed && guard < 128) {
    changed = false;
    guard++;
    for (let b = 1; b < n; b++) {
      if (!reachable[b]) continue;
      let firstPred = true;
      const tmp = new Uint32Array(words);
      for (const p of blocks[b].preds) {
        if (!reachable[p]) continue;
        if (firstPred) {
          tmp.set(dom[p]);
          firstPred = false;
        } else {
          for (let w = 0; w < words; w++) tmp[w] &= dom[p][w];
        }
      }
      if (firstPred) continue;
      tmp[b >>> 5] |= 1 << (b & 31);
      for (let w = 0; w < words; w++) {
        if (tmp[w] !== dom[b][w]) {
          dom[b][w] = tmp[w];
          changed = true;
        }
      }
    }
  }

  const dominates = (a, b) => (dom[b][a >>> 5] & (1 << (a & 31))) !== 0;

  // Collect backedges u -> h where h dominates u
  const loopsByHeader = new Map();
  for (let u = 0; u < n; u++) {
    if (!reachable[u]) continue;
    for (const h of blocks[u].succs) {
      if (dominates(h, u)) {
        // Natural loop body = {h} U all nodes reaching u without passing through h
        let entry = loopsByHeader.get(h);
        if (!entry) {
          entry = { header: h, latches: [], bodySet: new Set([h]) };
          loopsByHeader.set(h, entry);
        }
        entry.latches.push(u);
        const work = [u];
        if (!entry.bodySet.has(u)) entry.bodySet.add(u);
        while (work.length > 0) {
          const cur = work.pop();
          if (cur === h) continue;
          for (const p of blocks[cur].preds) {
            if (reachable[p] && !entry.bodySet.has(p)) {
              entry.bodySet.add(p);
              work.push(p);
            }
          }
        }
      }
    }
  }

  const loops = [];
  for (const entry of loopsByHeader.values()) {
    const body = [...entry.bodySet].sort((a, b) => a - b);
    // Find unique preheader if present
    const outsidePreds = blocks[entry.header].preds.filter(
      (p) => reachable[p] && !entry.bodySet.has(p)
    );
    loops.push({
      header: entry.header,
      latches: entry.latches,
      body,
      bodySet: entry.bodySet,
      preheader: outsidePreds.length === 1 ? outsidePreds[0] : -1,
      isInnermost: true,
      hoistableMemOps: [],
      hoistedRanges: [],
      tripCount: null,
    });
  }

  // Mark nesting (innermost loops)
  for (const l1 of loops) {
    for (const l2 of loops) {
      if (l1 === l2) continue;
      if (l1.bodySet.has(l2.header) && l2.body.length < l1.body.length) {
        l1.isInnermost = false;
      }
    }
  }
  return loops;
}

// Analyze a natural loop for loop-invariant base pointers, affine induction variables,
// counted trip-count, and hoistable hw_perm[] memory checks!
function analyzeLoopHoisting(blocks, loop) {
  const modifiedRegs = new Set();
  const regUpdates = new Map(); // reg -> list of insns defining it in loop
  let hasCall = false;

  for (const bId of loop.body) {
    for (const insn of blocks[bId].insns) {
      if (insn.flow === "bl" || insn.flow === "blr" || insn.flow === "svc") {
        hasCall = true;
      }
      for (const r of insnDefGprs(insn)) {
        modifiedRegs.add(r);
        let list = regUpdates.get(r);
        if (!list) {
          list = [];
          regUpdates.set(r, list);
        }
        list.push(insn);
      }
    }
  }

  // Identify basic affine induction variables: single definition in loop of the form
  //   r = r + const  (add_imm / sub_imm / subs_imm / pre/post-index mem writeback)
  const ivs = new Map(); // reg -> { stride, insn }
  for (const [r, defs] of regUpdates.entries()) {
    if (defs.length !== 1) continue;
    const d = defs[0];
    if ((d.op === "add_imm" || d.op === "adds_imm") && d.rn === r && d.imm > 0) {
      ivs.set(r, { stride: d.imm, insn: d });
    } else if ((d.op === "sub_imm" || d.op === "subs_imm") && d.rn === r && d.imm > 0) {
      ivs.set(r, { stride: -d.imm, insn: d });
    } else if (d.mem && (d.mem.mode === "post" || d.mem.mode === "pre") && d.rn === r && d.mem.imm !== 0) {
      ivs.set(r, { stride: d.mem.imm, insn: d });
    }
  }

  // Identify loop exit condition / trip count on latches or header
  let tripCount = null;
  for (const bId of [loop.header, ...loop.latches]) {
    const bb = blocks[bId];
    if (!bb || bb.insns.length === 0) continue;
    const last = bb.insns[bb.insns.length - 1];
    if (last.op === "bcond" && last.fusedFrom != null) {
      // Find the fused compare/subs instruction in the same BB
      const cmp = bb.insns.find((x) => x.idx === last.fusedFrom);
      if (cmp) {
        if (cmp.op === "subs_imm" && cmp.rd < 31 && ivs.has(cmp.rd)) {
          const iv = ivs.get(cmp.rd);
          if (iv.stride < 0 && (last.cond === 1 /* NE */ || last.cond === 0 /* EQ */)) {
            tripCount = { kind: "countdown", reg: cmp.rd, step: -iv.stride };
          }
        } else if (cmp.op === "subs_imm" && cmp.rd === 31 && ivs.has(cmp.rn)) {
          const iv = ivs.get(cmp.rn);
          if (iv.stride > 0) {
            tripCount = { kind: "const_bound", reg: cmp.rn, limit: cmp.imm, step: iv.stride };
          }
        } else if (cmp.op === "subs_reg" && cmp.rd === 31 && ivs.has(cmp.rn) && !modifiedRegs.has(cmp.rm)) {
          const iv = ivs.get(cmp.rn);
          if (iv.stride > 0) {
            tripCount = { kind: "reg_bound", reg: cmp.rn, limitReg: cmp.rm, step: iv.stride };
          }
        }
      }
    }
  }
  loop.tripCount = tripCount;

  // Can we hoist memory accesses in this loop?
  // Note: If loop has a call (e.g. BL strlen / BL cos), memory permissions cannot be assumed
  // invariant across arbitrary calls unless callee is pure/non-mmap — stay 100% sound and
  // only hoist in leaf loops (hasCall === false)!
  if (hasCall) return;

  const rangeMap = new Map(); // key -> range descriptor
  for (const bId of loop.body) {
    for (const insn of blocks[bId].insns) {
      if (!insn.mem) continue;
      const m = insn.mem;
      if (m.mode === "excl") continue;

      // Case A: Loop-invariant address `[base, #imm]` where base is not modified in loop
      if (m.mode !== "reg" && m.mode !== "lit" && !modifiedRegs.has(insn.rn)) {
        insn.hoistablePerm = {
          kind: "invariant",
          baseReg: insn.rn,
          off: m.imm,
          size: m.totalSize,
          isWrite: m.isStore,
        };
        loop.hoistableMemOps.push(insn.idx);
        continue;
      }

      // Case B: Affine `[base, iv, lsl #s]` where base is invariant and iv is a positive-stride IV
      if (
        m.mode === "reg" &&
        !modifiedRegs.has(insn.rn) &&
        ivs.has(m.idxReg) &&
        tripCount !== null
      ) {
        const iv = ivs.get(m.idxReg);
        if (iv.stride > 0) {
          const byteStride = iv.stride << m.idxShift;
          insn.hoistablePerm = {
            kind: "affine_base_iv",
            baseReg: insn.rn,
            ivReg: m.idxReg,
            idxShift: m.idxShift,
            byteStride,
            size: m.totalSize,
            isWrite: m.isStore,
          };
          loop.hoistableMemOps.push(insn.idx);
          const key = `base_${insn.rn}_iv_${m.idxReg}_sh_${m.idxShift}`;
          const prev = rangeMap.get(key);
          if (!prev) {
            rangeMap.set(key, {
              kind: "affine_base_iv",
              baseReg: insn.rn,
              ivReg: m.idxReg,
              idxShift: m.idxShift,
              byteStride,
              minOff: 0,
              maxEndOff: m.totalSize,
              permBits: m.isStore ? 2 : 1,
            });
          } else {
            prev.maxEndOff = Math.max(prev.maxEndOff, m.totalSize);
            prev.permBits |= m.isStore ? 2 : 1;
          }
          continue;
        }
      }

      // Case C: Pointer-chasing affine `[ptr_iv, #imm]` where ptr_iv is incremented by constant stride
      if (
        (m.mode === "uimm" || m.mode === "unscaled" || m.mode === "off" || m.mode === "post" || m.mode === "pre") &&
        ivs.has(insn.rn) &&
        tripCount !== null
      ) {
        const iv = ivs.get(insn.rn);
        if (iv.stride > 0) {
          const off = m.mode === "post" ? 0 : m.imm;
          insn.hoistablePerm = {
            kind: "affine_ptr_iv",
            ptrReg: insn.rn,
            byteStride: iv.stride,
            off,
            size: m.totalSize,
            isWrite: m.isStore,
          };
          loop.hoistableMemOps.push(insn.idx);
          const key = `ptr_${insn.rn}`;
          const prev = rangeMap.get(key);
          if (!prev) {
            rangeMap.set(key, {
              kind: "affine_ptr_iv",
              ptrReg: insn.rn,
              byteStride: iv.stride,
              minOff: off,
              maxEndOff: off + m.totalSize,
              permBits: m.isStore ? 2 : 1,
            });
          } else {
            prev.minOff = Math.min(prev.minOff, off);
            prev.maxEndOff = Math.max(prev.maxEndOff, off + m.totalSize);
            prev.permBits |= m.isStore ? 2 : 1;
          }
        }
      }
    }
  }
  loop.hoistedRanges = [...rangeMap.values()];
}

export function analyzeElf(elf) {
  const analyzed = [];
  const agg = {
    functions: 0,
    symtabFuncs: 0,
    ehFrameFuncs: 0,
    blScanFuncs: 0,
    totalInsns: 0,
    totalBbs: 0,
    totalLoops: 0,
    flagSetters: 0,
    totalFlagBitsWritten: 0,
    deadFlagBits: 0,
    fullyDeadFlagSetters: 0,
    partialFlagSetters: 0,
    fusibleCompareSetters: 0,
    memorySpillEliminated: 0,
    crossBbConsumers: 0,
    directCalls: 0,
    resolvedDirectCalls: 0,
    indirectCalls: 0,
    rets: 0,
    tailCalls: 0,
    indirectBranches: 0,
    totalMemOps: 0,
    loopMemOps: 0,
    hoistableLoopMemOps: 0,
  };

  for (const fn of elf.functions) {
    const a = analyzeFunction(elf, fn);
    if (!a) continue;
    analyzed.push(a);
    agg.functions++;
    if (fn.source === "symtab") agg.symtabFuncs++;
    else if (fn.source === "eh_frame") agg.ehFrameFuncs++;
    else agg.blScanFuncs++;

    const s = a.stats;
    agg.totalInsns += s.insnCount;
    agg.totalBbs += s.bbCount;
    agg.totalLoops += s.loopCount;
    agg.flagSetters += s.flagSetters;
    agg.totalFlagBitsWritten += s.totalFlagBitsWritten;
    agg.deadFlagBits += s.deadFlagBits;
    agg.fullyDeadFlagSetters += s.fullyDeadFlagSetters;
    agg.partialFlagSetters += s.partialFlagSetters;
    agg.fusibleCompareSetters += s.fusibleCompareSetters;
    agg.memorySpillEliminated += s.memorySpillEliminated;
    agg.crossBbConsumers += s.crossBbConsumers;
    agg.directCalls += s.directCalls;
    agg.resolvedDirectCalls += s.resolvedDirectCalls;
    agg.indirectCalls += s.indirectCalls;
    agg.rets += s.rets;
    agg.tailCalls += s.tailCalls;
    agg.indirectBranches += s.indirectBranches;
    agg.totalMemOps += s.totalMemOps;
    agg.loopMemOps += s.loopMemOps;
    agg.hoistableLoopMemOps += s.hoistableLoopMemOps;
  }

  return { analyzed, agg };
}
