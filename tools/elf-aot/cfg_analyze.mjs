// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//
// Whole-Function CFG Reconstruction, BR Jump-Table Recovery (Switch & Computed-Goto),
// Cross-BB NZCV Liveness, BL/RET Register-Passing ABI Analysis,
// Loop-Invariant hw_perm[] Hoisting, and [sp] Stack-Frame hw_perm[] Hoisting.

import {
  decodeInsn,
  FLAG_N,
  FLAG_Z,
  FLAG_C,
  FLAG_V,
  FLAG_ALL,
} from "./a64_decode.mjs";

const PF_W = 2;

function popcount4(m) {
  let c = 0;
  if (m & 1) c++;
  if (m & 2) c++;
  if (m & 4) c++;
  if (m & 8) c++;
  return c;
}

const ATOMIC_RMW_OPS = new Set([
  "ldadd", "ldclr", "ldeor", "ldset", "ldsmax", "ldsmin", "ldumax", "ldumin", "swp",
]);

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
    op === "fmov_to_gpr" || op === "fmov_top_to_gpr" ||
    op === "fcvtas" || op === "fcvtau" || op === "fcvtzs" || op === "fcvtzu" ||
    op === "fcvtns" || op === "fcvtnu" || op === "fcvtps" || op === "fcvtpu" ||
    op === "fcvtms" || op === "fcvtmu" ||
    op === "simd_umov" || op === "simd_smov" || op === "mrs"
  ) {
    if (insn.rd >= 0 && insn.rd < 31) defs.push(insn.rd);
  } else if (op === "cas") {
    if (insn.rm >= 0 && insn.rm < 31) defs.push(insn.rm); // Rs receives old memory value
  } else if (ATOMIC_RMW_OPS.has(op)) {
    if (insn.rt >= 0 && insn.rt < 31) defs.push(insn.rt);
  } else if (op === "stxr" || op === "stxp") {
    if (insn.rm >= 0 && insn.rm < 31) defs.push(insn.rm); // Rs status reg
  } else if (insn.mem) {
    if (insn.mem.isLoad && !insn.mem.isVec) {
      if (insn.rt >= 0 && insn.rt < 31) defs.push(insn.rt);
      if (insn.mem.isPair && insn.rt2 >= 0 && insn.rt2 < 31) defs.push(insn.rt2);
    }
    if (insn.mem.mode === "pre" || insn.mem.mode === "post" || insn.mem.mode === "post_reg") {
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
  } else if (op === "bfm") {
    addReg(insn.rn, false);
    addReg(insn.rd, false); // BFI/BFXIL merges into existing Rd!
  } else if (op === "cbz" || op === "cbnz" || op === "tbz" || op === "tbnz") {
    addReg(insn.rt, false);
  } else if (op === "br" || op === "blr" || op === "ret") {
    addReg(insn.rn, false);
  } else if (op === "msr") {
    addReg(insn.rt, false);
  } else if (op === "cas") {
    addReg(insn.rn, true);
    addReg(insn.rm, false); // Rs compare value
    addReg(insn.rt, false); // Rt new value
  } else if (ATOMIC_RMW_OPS.has(op)) {
    addReg(insn.rn, true);
    addReg(insn.rm, false); // Rs operand
  } else if (insn.mem) {
    if (insn.mem.mode !== "lit") addReg(insn.rn, true);
    if (insn.mem.idxReg >= 0) addReg(insn.mem.idxReg, false);
    if (insn.mem.isStore && !insn.mem.isVec) {
      addReg(insn.rt, false);
      if (insn.mem.isPair) addReg(insn.rt2, false);
    }
  } else if (
    op === "fmov_from_gpr" || op === "fmov_top_from_gpr" ||
    op === "scvtf" || op === "ucvtf" ||
    op === "simd_dup_gpr" || op === "simd_ins_gpr"
  ) {
    addReg(insn.rn, false);
  } else if (
    op === "fmov_to_gpr" || op === "fmov_top_to_gpr" ||
    op === "fcvtas" || op === "fcvtau" || op === "fcvtzs" || op === "fcvtzu" ||
    op === "fcvtns" || op === "fcvtnu" || op === "fcvtps" || op === "fcvtpu" ||
    op === "fcvtms" || op === "fcvtmu" ||
    op === "fmov_reg" || op === "fabs" || op === "fneg" || op === "fsqrt" ||
    op === "fcvt_to_s" || op === "fcvt_to_d" || op === "fmov_imm" ||
    op === "frintn" || op === "frintp" || op === "frintm" || op === "frintz" ||
    op === "frinta" || op === "frintx" || op === "frinti" ||
    op === "fmul" || op === "fdiv" || op === "fadd" || op === "fsub" || op === "fnmul" ||
    op === "fmax" || op === "fmin" || op === "fmaxnm" || op === "fminnm" ||
    op === "fmadd" || op === "fmsub" || op === "fnmadd" || op === "fnmsub" ||
    op === "fcmp" || op === "fcmp_zero" || op === "fccmp" || op === "fcsel" ||
    op.startsWith("simd_") || op === "fp1src" || op === "fp2src"
  ) {
    // Uses V/D/S regs, not GPRs
  } else if (op === "bl") {
    // Caller argument registers x0..x7 are read by callee (handled separately in liveness)
  } else {
    if (insn.rn >= 0) addReg(insn.rn, false);
    if (insn.rm >= 0) addReg(insn.rm, false);
    if (insn.ra >= 0) addReg(insn.ra, false);
  }
  return uses;
}

export function insnDefVecs(insn) {
  const defs = [];
  const op = insn.op;
  if (op === "simd_ld1_multi" || op === "simd_ld2" || op === "simd_ld4") {
    for (let k = 0; k < insn.vec.nregs; k++) defs.push((insn.rt + k) & 31);
    return defs;
  }
  if (insn.mem && insn.mem.isVec && insn.mem.isLoad) {
    if (insn.rt >= 0) defs.push(insn.rt);
    if (insn.mem.isPair && insn.rt2 >= 0) defs.push(insn.rt2);
    return defs;
  }
  if (
    op === "fmov_reg" || op === "fmov_imm" || op === "fmov_from_gpr" || op === "fmov_top_from_gpr" ||
    op === "scvtf" || op === "ucvtf" || op === "fabs" || op === "fneg" || op === "fsqrt" ||
    op === "fcvt_to_s" || op === "fcvt_to_d" ||
    op === "frintn" || op === "frintp" || op === "frintm" || op === "frintz" ||
    op === "frinta" || op === "frintx" || op === "frinti" ||
    op === "fmul" || op === "fdiv" || op === "fadd" || op === "fsub" || op === "fnmul" ||
    op === "fmax" || op === "fmin" || op === "fmaxnm" || op === "fminnm" ||
    op === "fmadd" || op === "fmsub" || op === "fnmadd" || op === "fnmsub" ||
    op === "fcsel" ||
    (op.startsWith("simd_") && op !== "simd_umov" && op !== "simd_smov")
  ) {
    if (insn.rd >= 0) defs.push(insn.rd);
  }
  return defs;
}

export function insnUseVecs(insn) {
  const uses = [];
  const op = insn.op;
  if (op === "simd_st1_multi" || op === "simd_st2" || op === "simd_st4") {
    for (let k = 0; k < insn.vec.nregs; k++) uses.push((insn.rt + k) & 31);
    return uses;
  }
  if (op === "simd_ld1_lane") {
    if (insn.rt >= 0) uses.push(insn.rt); // modifies only 1 lane, preserves others!
    return uses;
  }
  if (insn.mem && insn.mem.isVec && insn.mem.isStore) {
    if (insn.rt >= 0) uses.push(insn.rt);
    if (insn.mem.isPair && insn.rt2 >= 0) uses.push(insn.rt2);
    return uses;
  }
  if (op === "fmov_top_from_gpr" || op === "simd_ins_gpr" || op === "simd_bsl" || op === "simd_bit" || op === "simd_bif") {
    if (insn.rd >= 0) uses.push(insn.rd);
  }
  if (
    op === "fmov_to_gpr" || op === "fmov_top_to_gpr" ||
    op === "fcvtas" || op === "fcvtau" || op === "fcvtzs" || op === "fcvtzu" ||
    op === "fcvtns" || op === "fcvtnu" || op === "fcvtps" || op === "fcvtpu" ||
    op === "fcvtms" || op === "fcvtmu" ||
    op === "fmov_reg" || op === "fabs" || op === "fneg" || op === "fsqrt" ||
    op === "fcvt_to_s" || op === "fcvt_to_d" ||
    op === "frintn" || op === "frintp" || op === "frintm" || op === "frintz" ||
    op === "frinta" || op === "frintx" || op === "frinti" ||
    op === "fmul" || op === "fdiv" || op === "fadd" || op === "fsub" || op === "fnmul" ||
    op === "fmax" || op === "fmin" || op === "fmaxnm" || op === "fminnm" ||
    op === "fmadd" || op === "fmsub" || op === "fnmadd" || op === "fnmsub" ||
    op === "fcmp" || op === "fcmp_zero" || op === "fccmp" || op === "fcsel" ||
    (op.startsWith("simd_") && op !== "simd_movi" && op !== "simd_dup_gpr" && op !== "simd_ins_gpr")
  ) {
    if (insn.rn >= 0) uses.push(insn.rn);
    if (insn.rm >= 0) uses.push(insn.rm);
    if (insn.ra >= 0) uses.push(insn.ra);
  }
  return uses;
}

// Check if (setterOp, cond) is directly supported by emitFusedCompare in wasm_emit.mjs
function canFuseCompare(setterOp, cond) {
  const c = cond & 0xf;
  if (setterOp === "subs_imm" || setterOp === "subs_reg" || setterOp === "subs_ext") {
    // Supported: EQ(0), NE(1), CS(2), CC(3), HI(8), LS(9), GE(10), LT(11), GT(12), LE(13)
    return c <= 3 || (c >= 8 && c <= 13);
  }
  if (setterOp === "ands_imm" || setterOp === "ands_reg") {
    return c === 0 || c === 1;
  }
  if (setterOp === "fcmp" || setterOp === "fcmp_zero") {
    return c <= 13;
  }
  return false;
}

function isReadOnlyVA(elf, va) {
  if (!elf.segments) return true;
  for (const seg of elf.segments) {
    if (va >= seg.vaddr && va < seg.vaddr + seg.filesz) {
      return (seg.flags & PF_W) === 0;
    }
  }
  return false;
}

// Recover AArch64 switch jump tables (Clang/Zig/GCC relative offset tables) AND
// computed-goto pointer tables (e.g. QuickJS JS_CallInternal 256-entry u64 table)!
function recoverJumpTables(elf, fn, insns, insnByPc) {
  const fnStart = fn.addr;
  const fnEnd = fn.addr + fn.size;
  const jumpTables = [];

  // Pre-scan all constant address definitions (ADR / ADRP+ADD) and def counts per GPR
  const constDefsByReg = new Map(); // reg -> Array<{ idx, addr }>
  const allDefCount = new Int32Array(32);

  for (let i = 0; i < insns.length; i++) {
    const ins = insns[i];
    for (const r of insnDefGprs(ins)) {
      if (r >= 0 && r < 32) allDefCount[r]++;
    }
    if (ins.op === "adr" && ins.rd >= 0 && ins.rd < 31) {
      let arr = constDefsByReg.get(ins.rd);
      if (!arr) { arr = []; constDefsByReg.set(ins.rd, arr); }
      arr.push({ idx: i, addr: ins.imm });
    } else if (ins.op === "adrp" && ins.rd >= 0 && ins.rd < 31) {
      // Look ahead up to 6 insns for matching `add_imm rd2, rd, #lo`
      let foundAdd = false;
      for (let j = i + 1; j < Math.min(insns.length, i + 7); j++) {
        const next = insns[j];
        if (next.op === "add_imm" && next.is64 && next.rn === ins.rd && next.rd < 31) {
          const addr = ins.imm + next.imm;
          let arr = constDefsByReg.get(next.rd);
          if (!arr) { arr = []; constDefsByReg.set(next.rd, arr); }
          arr.push({ idx: j, addr });
          foundAdd = true;
          if (next.rd === ins.rd) break;
        }
        if (next.flow !== "seq") break;
        if (insnDefGprs(next).includes(ins.rd)) break;
      }
      if (!foundAdd) {
        let arr = constDefsByReg.get(ins.rd);
        if (!arr) { arr = []; constDefsByReg.set(ins.rd, arr); }
        arr.push({ idx: i, addr: ins.imm });
      }
    }
  }

  // Helper: find local constant address definition of `reg` scanning backward from `fromIdx`
  const findLocalConstAddr = (reg, fromIdx, maxBack = 20) => {
    let addOff = 0;
    let curReg = reg;
    for (let j = fromIdx - 1; j >= Math.max(0, fromIdx - maxBack); j--) {
      const x = insns[j];
      if (x.flow === "ret" || x.flow === "br" || x.flow === "b") break;
      const defs = insnDefGprs(x);
      if (!defs.includes(curReg)) continue;
      if (x.op === "adr" && x.rd === curReg) {
        return { addr: x.imm + addOff, defIdx: j, local: true };
      }
      if (x.op === "adrp" && x.rd === curReg) {
        return { addr: x.imm + addOff, defIdx: j, local: true };
      }
      if (x.op === "add_imm" && x.is64 && x.rd === curReg) {
        addOff += x.imm;
        curReg = x.rn;
        continue;
      }
      // Overwritten by a non-constant instruction
      return null;
    }
    return null;
  };

  // Helper: resolve tableAddr either locally or from function-wide constant defs
  const resolveTableAddr = (tableReg, ldrIdx, validator) => {
    const local = findLocalConstAddr(tableReg, ldrIdx, 20);
    if (local && validator(local.addr)) {
      return { addr: local.addr, needsGuard: false, local: true };
    }
    const defs = constDefsByReg.get(tableReg);
    if (!defs || defs.length === 0) return null;
    // Prefer nearest preceding constant def, then any constant def in the function
    const sorted = [...defs].sort((a, b) => {
      const aBefore = a.idx < ldrIdx ? 0 : 1;
      const bBefore = b.idx < ldrIdx ? 0 : 1;
      if (aBefore !== bBefore) return aBefore - bBefore;
      return Math.abs(ldrIdx - a.idx) - Math.abs(ldrIdx - b.idx);
    });
    const seen = new Set();
    for (const d of sorted) {
      if (seen.has(d.addr)) continue;
      seen.add(d.addr);
      if (validator(d.addr)) {
        // Count how many defs of tableReg in the function are NOT this exact ADRP+ADD sequence
        const sameAddrDefs = defs.filter((x) => x.addr === d.addr).length;
        // ADRP+ADD is 2 defs per load; single-constant prologue reg has allDefCount <= 2*sameAddrDefs (+1 for callee-saved restore?)
        const needsGuard = allDefCount[tableReg] > sameAddrDefs * 2 + 1;
        return { addr: d.addr, needsGuard, local: false };
      }
    }
    return null;
  };

  for (let brIdx = 0; brIdx < insns.length; brIdx++) {
    const br = insns[brIdx];
    if (br.op !== "br") continue;
    const dstReg = br.rn;
    if (dstReg < 0 || dstReg >= 31) continue;

    // ---- Pattern A: Relative-Offset Switch Table ----
    // Find `add_reg` / `add_ext` defining `dstReg` before `br`
    let addIdx = -1;
    for (let j = brIdx - 1; j >= Math.max(0, brIdx - 12); j--) {
      const x = insns[j];
      if (x.flow !== "seq") break;
      if (insnDefGprs(x).includes(dstReg)) {
        if ((x.op === "add_reg" || x.op === "add_ext") && x.is64 && x.rd === dstReg) {
          if (x.op === "add_reg" && x.shiftType !== 0) break;
          addIdx = j;
        }
        break;
      }
    }

    if (addIdx >= 0) {
      const addInsn = insns[addIdx];
      const addShift = addInsn.shift;
      // Candidate (baseReg, offReg) pairs: usually rn=base, rm=off (shifted); if shift==0, try both orders
      const pairs = [[addInsn.rn, addInsn.rm]];
      if (addShift === 0 && addInsn.op === "add_reg") pairs.push([addInsn.rm, addInsn.rn]);

      let recovered = false;
      for (const [baseReg, offReg] of pairs) {
        if (baseReg < 0 || baseReg >= 31 || offReg < 0 || offReg >= 31) continue;
        // Find `ldr_reg` defining `offReg` before `addIdx`
        let ldrIdx = -1;
        for (let j = addIdx - 1; j >= Math.max(0, addIdx - 14); j--) {
          const x = insns[j];
          if (x.flow !== "seq") break;
          if (insnDefGprs(x).includes(offReg)) {
            if (x.op === "ldr_reg" && x.rt === offReg && x.mem && (x.mem.size === 1 || x.mem.size === 2 || x.mem.size === 4)) {
              ldrIdx = j;
            }
            break;
          }
        }
        if (ldrIdx < 0) continue;

        // Resolve `basePc` for `baseReg`
        const baseInfo = findLocalConstAddr(baseReg, addIdx, 16);
        if (!baseInfo) continue;
        const basePc = baseInfo.addr;
        const ldrInsn = insns[ldrIdx];
        const tableReg = ldrInsn.rn;
        const idxReg = ldrInsn.mem.idxReg;
        const elemSize = ldrInsn.mem.size;
        const isSigned = ldrInsn.mem.isSigned;
        if (tableReg < 0 || tableReg >= 31 || idxReg < 0 || idxReg >= 31) continue;

        // Find upper bound `numEntries` and optional `defaultPc` scanning backward from `ldrIdx`
        let numEntries = -1;
        let defaultPc = -1;
        let trackedIdx = idxReg;
        for (let j = ldrIdx - 1; j >= Math.max(0, ldrIdx - 28); j--) {
          const x = insns[j];
          // Check bcond jumping past br (B.HI / B.HS / B.CS)
          if (x.op === "bcond" && (x.cond === 8 || x.cond === 2)) {
            // Find preceding subs_imm comparing trackedIdx
            for (let k = j - 1; k >= Math.max(0, j - 6); k--) {
              const c = insns[k];
              if (c.setsFlags) {
                if (c.op === "subs_imm" && c.rd === 31 && c.rn === trackedIdx) {
                  numEntries = x.cond === 8 ? (c.imm + 1) : c.imm;
                  defaultPc = x.target;
                }
                break;
              }
            }
            if (numEntries > 0) break;
          }
          // Track simple zero-extension / copy of idxReg (e.g. `uxtw`, `mov`, `and #mask`)
          if (insnDefGprs(x).includes(trackedIdx)) {
            if (x.op === "and_imm" && x.rd === trackedIdx) {
              const mask = Number(x.imm64);
              if (mask > 0 && mask <= 1023 && ((mask + 1) & mask) === 0) {
                numEntries = mask + 1;
                break;
              }
            } else if (x.op === "ldr_uimm" && x.rt === trackedIdx && x.mem?.size === 1 && !x.mem.isSigned) {
              // Byte load -> max 256 entries if table fits!
              numEntries = 256;
              break;
            } else if (x.op === "ubfm" && x.rd === trackedIdx && x.imm === 0 && x.shift === 31) {
              trackedIdx = x.rn;
            } else if (x.op === "orr_reg" && x.rd === trackedIdx && x.rn === 31 && x.shift === 0) {
              trackedIdx = x.rm;
            } else {
              break;
            }
          }
        }

        if (numEntries < 2 || numEntries > 4096) continue;

        const validateRelTable = (tableAddr) => {
          const tblBytes = elf.readVA(tableAddr, numEntries * elemSize);
          if (!tblBytes) return false;
          for (let k = 0; k < numEntries; k++) {
            let off;
            if (elemSize === 1) off = isSigned ? tblBytes.readInt8(k) : tblBytes.readUInt8(k);
            else if (elemSize === 2) off = isSigned ? tblBytes.readInt16LE(k * 2) : tblBytes.readUInt16LE(k * 2);
            else off = isSigned ? tblBytes.readInt32LE(k * 4) : tblBytes.readUInt32LE(k * 4);
            const tpc = basePc + (off << addShift);
            if (tpc < fnStart || tpc >= fnEnd || (tpc & 3) !== 0 || !insnByPc.has(tpc)) {
              return false;
            }
          }
          return true;
        };

        const tableInfo = resolveTableAddr(tableReg, ldrIdx, validateRelTable);
        if (!tableInfo) continue;

        const tblBytes = elf.readVA(tableInfo.addr, numEntries * elemSize);
        const targetPcs = [];
        for (let k = 0; k < numEntries; k++) {
          let off;
          if (elemSize === 1) off = isSigned ? tblBytes.readInt8(k) : tblBytes.readUInt8(k);
          else if (elemSize === 2) off = isSigned ? tblBytes.readInt16LE(k * 2) : tblBytes.readUInt16LE(k * 2);
          else off = isSigned ? tblBytes.readInt32LE(k * 4) : tblBytes.readUInt32LE(k * 4);
          targetPcs.push(basePc + (off << addShift));
        }

        jumpTables.push({
          kind: "rel_table",
          brIdx,
          brPc: br.pc,
          ldrIdx,
          addIdx,
          tableReg,
          tableAddr: tableInfo.addr,
          basePc,
          idxReg,
          offReg,
          dstReg,
          elemSize,
          isSigned,
          addShift,
          numEntries,
          defaultPc: (defaultPc >= fnStart && defaultPc < fnEnd && insnByPc.has(defaultPc)) ? defaultPc : -1,
          needsTableGuard: tableInfo.needsGuard || !isReadOnlyVA(elf, tableInfo.addr),
          targetPcs,
          targetBbIds: [],
          defaultBbId: -1,
        });
        recovered = true;
        break;
      }
      if (recovered) continue;
    }

    // ---- Pattern B: Computed-Goto 64-bit Pointer Table (e.g. QuickJS JS_CallInternal) ----
    // `ldr xDst, [xTable, idxReg, uxtw/lsl #3]; ...; br xDst`
    let ldrIdx = -1;
    for (let j = brIdx - 1; j >= Math.max(0, brIdx - 10); j--) {
      const x = insns[j];
      if (x.flow !== "seq") break;
      if (insnDefGprs(x).includes(dstReg)) {
        if (x.op === "ldr_reg" && x.rt === dstReg && x.mem && x.mem.size === 8 && x.mem.idxShift === 3 && !x.mem.isSigned) {
          ldrIdx = j;
        }
        break;
      }
    }
    if (ldrIdx >= 0) {
      const ldrInsn = insns[ldrIdx];
      const tableReg = ldrInsn.rn;
      const idxReg = ldrInsn.mem.idxReg;
      if (tableReg < 0 || tableReg >= 31 || idxReg < 0 || idxReg >= 31) continue;

      const countValidPtrs = (tableAddr) => {
        let cnt = 0;
        for (let k = 0; k < 1024; k++) {
          const b = elf.readVA(tableAddr + k * 8, 8);
          if (!b) break;
          const ptr = Number(b.readBigUInt64LE(0));
          if (ptr >= fnStart && ptr < fnEnd && (ptr & 3) === 0 && insnByPc.has(ptr)) {
            cnt++;
          } else {
            break;
          }
        }
        return cnt;
      };

      let tableInfo = resolveTableAddr(tableReg, ldrIdx, (addr) => countValidPtrs(addr) >= 4);
      // Fallback: if tableReg was copied from another register holding a known computed-goto table
      // (e.g. `mov x28, x22; ...; ldr x8, [x28, w27, uxtw #3]; br x8` in QuickJS JS_CallInternal!),
      // check all constant pointer tables in this function and guard dynamically on `L.jtTable == tableAddr`!
      if (!tableInfo) {
        const seenAddrs = new Set();
        for (const prevJt of jumpTables) {
          if (prevJt.kind === "ptr_table" && !seenAddrs.has(prevJt.tableAddr)) {
            seenAddrs.add(prevJt.tableAddr);
            tableInfo = { addr: prevJt.tableAddr, needsGuard: true, local: false };
            break;
          }
        }
        if (!tableInfo) {
          for (const defs of constDefsByReg.values()) {
            for (const d of defs) {
              if (seenAddrs.has(d.addr)) continue;
              seenAddrs.add(d.addr);
              if (countValidPtrs(d.addr) >= 4) {
                tableInfo = { addr: d.addr, needsGuard: true, local: false };
                break;
              }
            }
            if (tableInfo) break;
          }
        }
      }
      if (!tableInfo) continue;

      const numEntries = countValidPtrs(tableInfo.addr);
      const targetPcs = [];
      for (let k = 0; k < numEntries; k++) {
        const b = elf.readVA(tableInfo.addr + k * 8, 8);
        targetPcs.push(Number(b.readBigUInt64LE(0)));
      }

      jumpTables.push({
        kind: "ptr_table",
        brIdx,
        brPc: br.pc,
        ldrIdx,
        addIdx: -1,
        tableReg,
        tableAddr: tableInfo.addr,
        basePc: 0,
        idxReg,
        offReg: -1,
        dstReg,
        elemSize: 8,
        isSigned: false,
        addShift: 0,
        numEntries,
        defaultPc: -1,
        needsTableGuard: tableInfo.needsGuard || !tableInfo.local,
        targetPcs,
        targetBbIds: [],
        defaultBbId: -1,
      });
    }
  }

  return jumpTables;
}

// Analyze [sp, #imm] stack-frame bounds/permission hoisting at function entry.
// Hoists all intra-function [sp, #imm] checks to 1 entry check when:
//   - sp is decremented by a fixed frameSize in BB 0 (or unchanged),
//   - no dynamic/loop sp adjustment occurs anywhere in the function,
//   - BB 0 unconditionally accesses the allocated frame [sp_entry - frameSize, sp_entry).
function analyzeSpFrameHoisting(blocks) {
  const result = {
    hoistable: false,
    frameSize: 0,
    minRelOff: 0,
    maxRelEndOff: 0,
    permBits: 0,
    hoistedOps: 0,
  };
  if (blocks.length === 0) return result;

  // Step 1: Walk BB 0 to determine prologue sp adjustment (frameSize) and verify no dynamic sp ops
  const bb0 = blocks[0];
  let curSpDelta = 0;
  let frameSize = 0;
  let bb0TouchesFrame = false;
  let seenPrologueSub = false;

  for (const insn of bb0.insns) {
    const op = insn.op;
    if (op === "sub_imm" && insn.is64 && insn.rd === 31 && insn.rn === 31) {
      curSpDelta -= insn.imm;
      if (curSpDelta < -frameSize) frameSize = -curSpDelta;
      seenPrologueSub = true;
    } else if (op === "add_imm" && insn.is64 && insn.rd === 31 && insn.rn === 31) {
      // Epilogue in single-BB function
      curSpDelta += insn.imm;
    } else if (insn.mem && insn.rn === 31 && (insn.mem.mode === "pre" || insn.mem.mode === "post")) {
      if (insn.mem.mode === "pre") {
        curSpDelta += insn.mem.imm;
        if (curSpDelta < -frameSize) frameSize = -curSpDelta;
        seenPrologueSub = true;
        if (curSpDelta >= -frameSize && curSpDelta + insn.mem.totalSize <= 0) {
          bb0TouchesFrame = true;
        }
      } else {
        // post-index (epilogue restore in single-BB fn)
        curSpDelta += insn.mem.imm;
      }
    } else if (insnDefGprs(insn).includes(31)) {
      // Dynamic sp modification (e.g. alloca / VLA / `sub sp, sp, xN` / `mov sp, x29`) -> bail out!
      return result;
    } else if (insn.mem && insn.rn === 31 && (insn.mem.mode === "uimm" || insn.mem.mode === "off" || insn.mem.mode === "unscaled")) {
      const relStart = curSpDelta + insn.mem.imm;
      const relEnd = relStart + insn.mem.totalSize;
      if (seenPrologueSub && relStart >= -frameSize && relEnd <= 0) {
        bb0TouchesFrame = true;
      }
    }
  }

  if (frameSize <= 0 || frameSize > 262144 || !bb0TouchesFrame) {
    return result;
  }

  // Step 2: Verify ALL other BBs never dynamically modify sp and track sp-relative accesses!
  // In non-entry BBs, sp starts at `-frameSize` (invariant across the function body),
  // and may only be restored by `+frameSize` (or stepwise `post`-index restores summing to `+frameSize`) right before RET/tail-B!
  const candidateOps = [];
  let minRelOff = 0;
  let maxRelEndOff = -frameSize;
  let permBits = 0;

  // Re-walk BB 0 to record hoistable sp mem ops in BB 0
  let sp0 = 0;
  for (const insn of bb0.insns) {
    const op = insn.op;
    if (op === "sub_imm" && insn.is64 && insn.rd === 31 && insn.rn === 31) {
      sp0 -= insn.imm;
    } else if (op === "add_imm" && insn.is64 && insn.rd === 31 && insn.rn === 31) {
      sp0 += insn.imm;
    } else if (insn.mem && insn.rn === 31) {
      const m = insn.mem;
      if (m.mode === "pre") {
        sp0 += m.imm;
        const r0 = sp0;
        const r1 = sp0 + m.totalSize;
        if (r0 >= -frameSize && r1 <= 0) {
          candidateOps.push(insn);
          if (r0 < minRelOff) minRelOff = r0;
          if (r1 > maxRelEndOff) maxRelEndOff = r1;
          permBits |= m.isStore ? 2 : 1;
        }
      } else if (m.mode === "post") {
        const r0 = sp0;
        const r1 = sp0 + m.totalSize;
        sp0 += m.imm;
        if (r0 >= -frameSize && r1 <= 0) {
          candidateOps.push(insn);
          if (r0 < minRelOff) minRelOff = r0;
          if (r1 > maxRelEndOff) maxRelEndOff = r1;
          permBits |= m.isStore ? 2 : 1;
        }
      } else if (m.mode === "uimm" || m.mode === "off" || m.mode === "unscaled") {
        const r0 = sp0 + m.imm;
        const r1 = r0 + m.totalSize;
        if (r0 >= -frameSize && r1 <= 0) {
          candidateOps.push(insn);
          if (r0 < minRelOff) minRelOff = r0;
          if (r1 > maxRelEndOff) maxRelEndOff = r1;
          permBits |= m.isStore ? 2 : 1;
        }
      }
    }
  }

  // If BB 0 doesn't end at -frameSize (unless BB 0 itself returns!), not a simple single-frame prologue
  const bb0Last = bb0.insns[bb0.insns.length - 1];
  const bb0Returns = bb0Last && (bb0Last.flow === "ret" || (bb0Last.flow === "b" && bb0.succs.length === 0));
  if (!bb0Returns && sp0 !== -frameSize) {
    return result;
  }

  for (let b = 1; b < blocks.length; b++) {
    const bb = blocks[b];
    let spCur = -frameSize;
    let spModifiedInBb = false;
    for (const insn of bb.insns) {
      const op = insn.op;
      if (op === "add_imm" && insn.is64 && insn.rd === 31 && insn.rn === 31) {
        spCur += insn.imm;
        spModifiedInBb = true;
      } else if (op === "sub_imm" && insn.is64 && insn.rd === 31 && insn.rn === 31) {
        // Non-prologue sp decrement (e.g. shrink-wrapped or stack arg push) -> disable hoisting
        return result;
      } else if (insn.mem && insn.rn === 31) {
        const m = insn.mem;
        if (m.mode === "pre") {
          return result;
        } else if (m.mode === "post") {
          const r0 = spCur;
          const r1 = spCur + m.totalSize;
          spCur += m.imm;
          spModifiedInBb = true;
          if (r0 >= -frameSize && r1 <= 0) {
            candidateOps.push(insn);
            if (r0 < minRelOff) minRelOff = r0;
            if (r1 > maxRelEndOff) maxRelEndOff = r1;
            permBits |= m.isStore ? 2 : 1;
          }
        } else if (m.mode === "uimm" || m.mode === "off" || m.mode === "unscaled") {
          const r0 = spCur + m.imm;
          const r1 = r0 + m.totalSize;
          if (r0 >= -frameSize && r1 <= 0) {
            candidateOps.push(insn);
            if (r0 < minRelOff) minRelOff = r0;
            if (r1 > maxRelEndOff) maxRelEndOff = r1;
            permBits |= m.isStore ? 2 : 1;
          }
        }
      } else if (insnDefGprs(insn).includes(31)) {
        return result;
      }
    }
    // If sp was restored in this BB, ensure it doesn't fall through to another BB expecting sp = -frameSize!
    if (spModifiedInBb && spCur !== -frameSize && bb.succs.length > 0) {
      // Allow only if successor is a shared epilogue tail that only pops/rets? Stay 100% sound: bail out!
      return result;
    }
  }

  if (candidateOps.length === 0 || minRelOff >= maxRelEndOff) {
    return result;
  }

  for (const insn of candidateOps) {
    insn.spHoisted = true;
  }

  result.hoistable = true;
  result.frameSize = frameSize;
  result.minRelOff = minRelOff;
  result.maxRelEndOff = maxRelEndOff;
  result.permBits = permBits;
  result.hoistedOps = candidateOps.length;
  return result;
}

// Compute exact function-wide register liveness (GPR + Vec + post-call x1..x3 reads)
function computeRegisterLiveness(blocks, insns) {
  const n = blocks.length;
  const gprGen = new Uint32Array(n);
  const gprKill = new Uint32Array(n);
  const vecGen = new Uint32Array(n);
  const vecKill = new Uint32Array(n);

  let defGprs = 0;
  let usedGprs = 0;
  let defVecs = 0;
  let usedVecs = 0;
  let usesF32 = false;
  let usesF64 = false;
  let usesVec128 = false;

  for (let i = 0; i < n; i++) {
    let gg = 0, gk = 0;
    let vg = 0, vk = 0;
    for (const insn of blocks[i].insns) {
      for (const r of insnUseGprs(insn)) {
        const bit = (1 << r) >>> 0;
        usedGprs = (usedGprs | bit) >>> 0;
        gg = (gg | (bit & ~gk)) >>> 0;
      }
      for (const r of insnDefGprs(insn)) {
        const bit = (1 << r) >>> 0;
        defGprs = (defGprs | bit) >>> 0;
        gk = (gk | bit) >>> 0;
      }
      for (const r of insnUseVecs(insn)) {
        const bit = (1 << r) >>> 0;
        usedVecs = (usedVecs | bit) >>> 0;
        vg = (vg | (bit & ~vk)) >>> 0;
      }
      for (const r of insnDefVecs(insn)) {
        const bit = (1 << r) >>> 0;
        defVecs = (defVecs | bit) >>> 0;
        vk = (vk | bit) >>> 0;
      }
      // Track FP/Vec widths
      if (insn.op.startsWith("simd_") || insn.op === "fmov_top_to_gpr" || insn.op === "fmov_top_from_gpr") {
        usesVec128 = true;
      } else if (insn.mem?.isVec) {
        if (insn.mem.size === 16) usesVec128 = true;
        else if (insn.mem.size === 8) usesF64 = true;
        else if (insn.mem.size === 4 || insn.mem.size === 2 || insn.mem.size === 1) usesF32 = true;
      } else if (
        insn.op === "fcvt_to_s" || insn.op === "fcvt_to_d"
      ) {
        usesF32 = true;
        usesF64 = true;
      } else if (
        insn.op.startsWith("f") && insn.op !== "fp1src" && insn.op !== "fp2src"
      ) {
        if (insn.is64) usesF64 = true;
        else usesF32 = true;
      }
    }
    gprGen[i] = gg;
    gprKill[i] = gk;
    vecGen[i] = vg;
    vecKill[i] = vk;
  }

  // Backward fixed-point for GPR & Vec liveness
  // Seed AAPCS64 return registers (x0..x3, v0..v3) on every RET / external tail-B / non-JT BR block
  // INSIDE the fixed-point loop so multi-reg returns (e.g. QuickJS 16B JSValue in x0,x1 and
  // __floatscan/__multf3 q0/d0 returns) propagate across any number of intermediate jump/epilogue BBs!
  const isExitBlock = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const bInsns = blocks[i].insns;
    const last = bInsns[bInsns.length - 1];
    if (last && (last.flow === "ret" || (last.flow === "b" && blocks[i].succs.length === 0) || (last.flow === "br" && !blocks[i].jumpTable))) {
      isExitBlock[i] = 1;
    }
  }

  const gprLiveIn = new Uint32Array(n);
  const gprLiveOut = new Uint32Array(n);
  const vecLiveIn = new Uint32Array(n);
  const vecLiveOut = new Uint32Array(n);

  let changed = true;
  let guard = 0;
  while (changed && guard < 128) {
    changed = false;
    guard++;
    for (let i = n - 1; i >= 0; i--) {
      let gout = isExitBlock[i] ? 0x0f : 0;
      let vout = isExitBlock[i] ? 0x0f : 0;
      for (const s of blocks[i].succs) {
        gout = (gout | gprLiveIn[s]) >>> 0;
        vout = (vout | vecLiveIn[s]) >>> 0;
      }
      const gin = (gprGen[i] | (gout & ~gprKill[i])) >>> 0;
      const vin = (vecGen[i] | (vout & ~vecKill[i])) >>> 0;
      if (gout !== gprLiveOut[i] || gin !== gprLiveIn[i] || vout !== vecLiveOut[i] || vin !== vecLiveIn[i]) {
        gprLiveOut[i] = gout;
        gprLiveIn[i] = gin;
        vecLiveOut[i] = vout;
        vecLiveIn[i] = vin;
        changed = true;
      }
    }
  }

  // Annotate every BL/BLR with exact post-call live GPRs & Vecs!
  for (let i = 0; i < n; i++) {
    let liveG = gprLiveOut[i];
    let liveV = vecLiveOut[i];
    const bInsns = blocks[i].insns;
    for (let k = bInsns.length - 1; k >= 0; k--) {
      const insn = bInsns[k];
      if (insn.op === "bl" || insn.op === "blr") {
        insn.postCallGprLive = liveG;
        insn.postCallVecLive = liveV;
      }
      for (const r of insnDefGprs(insn)) liveG = (liveG & ~(1 << r)) >>> 0;
      for (const r of insnUseGprs(insn)) liveG = (liveG | (1 << r)) >>> 0;
      for (const r of insnDefVecs(insn)) liveV = (liveV & ~(1 << r)) >>> 0;
      for (const r of insnUseVecs(insn)) liveV = (liveV | (1 << r)) >>> 0;
    }
  }

  return {
    liveInGprs: gprLiveIn[0] >>> 0,
    defGprs: defGprs >>> 0,
    usedGprs: usedGprs >>> 0,
    liveInVecs: vecLiveIn[0] >>> 0,
    defVecs: defVecs >>> 0,
    usedVecs: usedVecs >>> 0,
    usesF32,
    usesF64,
    usesVec128,
    unifiedVec: usesF32 || usesVec128,
  };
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

  // 0. Recover BR jump tables (relative-offset switch tables + computed-goto pointer tables)
  const jumpTables = recoverJumpTables(elf, fn, insns, insnByPc);
  const jtByBrIdx = new Map();
  for (const jt of jumpTables) {
    jtByBrIdx.set(jt.brIdx, jt);
    insns[jt.ldrIdx].jtCapture = jt;
  }

  // 1. Identify basic block leaders (including ALL recovered jump-table targets!)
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
  for (const jt of jumpTables) {
    for (const tpc of jt.targetPcs) leaders.add(tpc);
    if (jt.defaultPc >= 0) leaders.add(jt.defaultPc);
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
      jumpTable: null,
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

  // Resolve jump-table target BB IDs & attach to their BR blocks
  for (const jt of jumpTables) {
    jt.targetBbIds = jt.targetPcs.map((tpc) => bbByPc.get(tpc).id);
    jt.defaultBbId = jt.defaultPc >= 0 ? (bbByPc.get(jt.defaultPc)?.id ?? -1) : -1;
    const brBb = blocks[insns[jt.brIdx].bbId];
    brBb.jumpTable = jt;
  }

  // Wire CFG edges
  let directCalls = 0;
  let resolvedDirectCalls = 0;
  let indirectCalls = 0;
  let rets = 0;
  let tailCalls = 0;
  let indirectBranches = 0;
  let unresolvedIndirectBranches = 0;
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
      if (bb.jumpTable) {
        const added = new Set();
        for (const tid of bb.jumpTable.targetBbIds) {
          if (!added.has(tid)) {
            added.add(tid);
            bb.succs.push(tid);
          }
        }
        if (bb.jumpTable.defaultBbId >= 0 && !added.has(bb.jumpTable.defaultBbId)) {
          bb.succs.push(bb.jumpTable.defaultBbId);
        }
      } else {
        unresolvedIndirectBranches++;
      }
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
  for (const bb of blocks) {
    let gen = 0;
    let kill = 0;
    for (const insn of bb.insns) {
      gen |= insn.readsFlags & ~kill;
      if (insn.setsFlags) {
        kill |= insn.setsFlags;
      } else if (insn.flow === "bl" || insn.flow === "blr" || insn.flow === "ret") {
        kill |= FLAG_ALL;
      }
    }
    bb.flagGen = gen;
    bb.flagKill = kill;
  }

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
      const liveIn = bb.flagGen | (liveOut & ~bb.flagKill);
      if (liveOut !== bb.flagLiveOut || liveIn !== bb.flagLiveIn) {
        bb.flagLiveOut = liveOut;
        bb.flagLiveIn = liveIn;
        changed = true;
      }
    }
  }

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
    let consumerInBb = null;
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
          memorySpillEliminated++;
          if (bb.flagLiveOut !== 0 && consumerCountInBb === 0) {
            crossBbConsumers++;
          }
          if (
            bb.flagLiveOut === 0 &&
            consumerCountInBb === 1 &&
            consumerInBb &&
            (consumerInBb.op === "bcond" || consumerInBb.op === "csel" ||
             consumerInBb.op === "csinc" || consumerInBb.op === "csinv" ||
             consumerInBb.op === "csneg" || consumerInBb.op === "fcsel") &&
            canFuseCompare(insn.op, consumerInBb.cond)
          ) {
            insn.fusedWith = consumerInBb.idx;
            consumerInBb.fusedFrom = insn.idx;
            fusibleCompareSetters++;
          }
        }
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

  // ---- Pass 3: [sp, #imm] Stack-Frame hw_perm[] Hoisting ----
  const spFrame = analyzeSpFrameHoisting(blocks);

  // ---- Pass 4: Exact Whole-Function Register Liveness & ABI ----
  const liveness = computeRegisterLiveness(blocks, insns);
  const liveInGprMask = liveness.liveInGprs & 0xff;
  const usesFpRegs = liveness.usesF32 || liveness.usesF64 || liveness.usesVec128;
  const usesVecRegs = liveness.usesVec128;
  const touchesSp = Boolean((liveness.usedGprs | liveness.defGprs) & 0x80000000);

  return {
    fn,
    insns,
    blocks,
    bbByPc,
    loops,
    jumpTables,
    spFrame,
    liveness,
    callees: [...callees],
    abi: {
      liveInGprMask,
      usesFpRegs,
      usesVecRegs,
      usesF32: liveness.usesF32,
      usesF64: liveness.usesF64,
      unifiedVec: liveness.unifiedVec,
      touchesSp,
    },
    stats: {
      insnCount: insns.length,
      bbCount: blocks.length,
      loopCount: loops.length,
      brTableCount: jumpTables.length,
      nativeCalls: resolvedDirectCalls,
      spHoisted: spFrame.hoistable,
      spHoistedOps: spFrame.hoistedOps,
      bailoutSites: 0, // updated during emitWasmModule if needed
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
      unresolvedIndirectBranches,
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

  // Guard dominator bitset cost on huge dispatch functions (e.g. 2000+ BBs in JS_CallInternal/VdbeExec)
  if (n > 1024) return [];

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

  const loopsByHeader = new Map();
  for (let u = 0; u < n; u++) {
    if (!reachable[u]) continue;
    for (const h of blocks[u].succs) {
      if (dominates(h, u)) {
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
  const regUpdates = new Map();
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

  const ivs = new Map();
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

  let tripCount = null;
  for (const bId of [loop.header, ...loop.latches]) {
    const bb = blocks[bId];
    if (!bb || bb.insns.length === 0) continue;
    const last = bb.insns[bb.insns.length - 1];
    if (last.op === "bcond" && last.fusedFrom != null) {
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

  if (hasCall) return;

  const rangeMap = new Map();
  for (const bId of loop.body) {
    for (const insn of blocks[bId].insns) {
      if (!insn.mem) continue;
      const m = insn.mem;
      if (m.mode === "excl" || m.mode === "atomic") continue;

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
    brTableCount: 0,
    spHoistedFunctions: 0,
    spHoistedOps: 0,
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
    unresolvedIndirectBranches: 0,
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
    agg.brTableCount += s.brTableCount;
    if (s.spHoisted) agg.spHoistedFunctions++;
    agg.spHoistedOps += s.spHoistedOps;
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
    agg.unresolvedIndirectBranches += s.unresolvedIndirectBranches;
    agg.totalMemOps += s.totalMemOps;
    agg.loopMemOps += s.loopMemOps;
    agg.hoistableLoopMemOps += s.hoistableLoopMemOps;
  }

  return { analyzed, agg };
}
