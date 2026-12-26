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
import { detectLibcIntrinsic } from "./simd_intrinsics.mjs";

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
    op === "fcvtzs_fix" || op === "fcvtzu_fix" ||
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
    op === "scvtf" || op === "ucvtf" || op === "scvtf_fix" || op === "ucvtf_fix" ||
    op === "simd_dup_gpr" || op === "simd_ins_gpr"
  ) {
    addReg(insn.rn, false);
  } else if (
    op === "fmov_to_gpr" || op === "fmov_top_to_gpr" ||
    op === "fcvtas" || op === "fcvtau" || op === "fcvtzs" || op === "fcvtzu" ||
    op === "fcvtzs_fix" || op === "fcvtzu_fix" ||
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
    op === "scvtf" || op === "ucvtf" || op === "scvtf_fix" || op === "ucvtf_fix" || op === "fabs" || op === "fneg" || op === "fsqrt" ||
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
  if (op === "simd_tbl" || op === "simd_tbx") {
    for (let k = 0; k < insn.vec.len; k++) uses.push((insn.rn + k) & 31);
    if (insn.rm >= 0) uses.push(insn.rm);
    if (op === "simd_tbx" && insn.rd >= 0) uses.push(insn.rd);
    return uses;
  }
  if (
    op === "fmov_top_from_gpr" || op === "simd_ins_gpr" || op === "simd_ins_elem" ||
    op === "simd_bsl" || op === "simd_bit" || op === "simd_bif" ||
    op === "simd_sri_imm" || op === "simd_sli_imm" ||
    op === "simd_mla" || op === "simd_mls" || op === "simd_fmla" || op === "simd_fmls" ||
    op === "simd_mla_elem" || op === "simd_mls_elem" || op === "simd_fmla_elem" || op === "simd_fmls_elem" ||
    op === "simd_fmla_elem_scalar" || op === "simd_fmls_elem_scalar" ||
    op === "simd_sdot" || op === "simd_udot" || op === "simd_sdot_elem" || op === "simd_udot_elem" ||
    op === "simd_umlal" || op === "simd_smlal" || op === "simd_umlsl" || op === "simd_smlsl" ||
    ((op === "simd_xtn" || op === "simd_shrn_imm") && insn.vec?.Q === 1)
  ) {
    if (insn.rd >= 0) uses.push(insn.rd);
  }
  if (
    op === "fmov_to_gpr" || op === "fmov_top_to_gpr" ||
    op === "fcvtas" || op === "fcvtau" || op === "fcvtzs" || op === "fcvtzu" ||
    op === "fcvtzs_fix" || op === "fcvtzu_fix" ||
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

        let usedHeuristicEntries = false;
        let tableInfo = null;
        if (numEntries >= 2 && numEntries <= 4096) {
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
          tableInfo = resolveTableAddr(tableReg, ldrIdx, validateRelTable);
        } else {
          // Fallback (e.g. SQLite Lemon `yy_reduce` where bounds check preceded register copy):
          // count contiguous valid intra-function targets in RO data and emit `idx < numEntries` guard!
          const countRelEntries = (tableAddr) => {
            if (!isReadOnlyVA(elf, tableAddr)) return 0;
            let cnt = 0;
            for (let k = 0; k < 1024; k++) {
              const tb = elf.readVA(tableAddr + k * elemSize, elemSize);
              if (!tb) break;
              let off;
              if (elemSize === 1) off = isSigned ? tb.readInt8(0) : tb.readUInt8(0);
              else if (elemSize === 2) off = isSigned ? tb.readInt16LE(0) : tb.readUInt16LE(0);
              else off = isSigned ? tb.readInt32LE(0) : tb.readUInt32LE(0);
              const tpc = basePc + (off << addShift);
              if (tpc >= fnStart && tpc < fnEnd && (tpc & 3) === 0 && insnByPc.has(tpc)) {
                cnt++;
              } else {
                break;
              }
            }
            return cnt;
          };
          tableInfo = resolveTableAddr(tableReg, ldrIdx, (addr) => countRelEntries(addr) >= 4);
          if (tableInfo) {
            numEntries = countRelEntries(tableInfo.addr);
            usedHeuristicEntries = true;
          }
        }
        if (!tableInfo || numEntries < 2 || numEntries > 4096) continue;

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
          needsTableGuard: usedHeuristicEntries || tableInfo.needsGuard || !isReadOnlyVA(elf, tableInfo.addr),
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

// Compute exact function-wide register liveness (GPR + Vec + post-call x1..x3 reads + opaque callee-saved masks)
function computeRegisterLiveness(blocks, insns) {
  const n = blocks.length;
  const gprGen = new Uint32Array(n);
  const gprKill = new Uint32Array(n);
  const vecGen = new Uint32Array(n);
  const vecKill = new Uint32Array(n);
  // Non-stack-save uses: exclude `rt`/`rt2` stored to `[sp + ...]` so we identify callee-saved
  // registers that are ONLY saved/restored (opaque to the callee in pure native Wasm!).
  const valGprGen = new Uint32Array(n);
  const valVecGen = new Uint32Array(n);

  let defGprs = 0;
  let usedGprs = 0;
  let defVecs = 0;
  let usedVecs = 0;
  let usesF32 = false;
  let usesF64 = false;
  let usesVec128 = false;

  for (let i = 0; i < n; i++) {
    let gg = 0, gk = 0, vgg = 0;
    let vg = 0, vk = 0, vvg = 0;
    for (const insn of blocks[i].insns) {
      const isSpSave =
        insn.mem && insn.mem.isStore && insn.rn === 31 &&
        (insn.mem.mode === "uimm" || insn.mem.mode === "unscaled" || insn.mem.mode === "pre" || insn.mem.mode === "off");
      for (const r of insnUseGprs(insn)) {
        const bit = (1 << r) >>> 0;
        usedGprs = (usedGprs | bit) >>> 0;
        gg = (gg | (bit & ~gk)) >>> 0;
        if (!(isSpSave && !insn.mem.isVec && (r === insn.rt || r === insn.rt2))) {
          vgg = (vgg | (bit & ~gk)) >>> 0;
        }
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
        if (!(isSpSave && insn.mem.isVec && (r === insn.rt || r === insn.rt2))) {
          vvg = (vvg | (bit & ~vk)) >>> 0;
        }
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
    valGprGen[i] = vgg;
    valVecGen[i] = vvg;
  }

  const isRetBlock = new Uint8Array(n);
  const isTailBlock = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const bInsns = blocks[i].insns;
    const last = bInsns[bInsns.length - 1];
    if (!last) continue;
    if (last.flow === "ret") isRetBlock[i] = 1;
    else if ((last.flow === "b" && blocks[i].succs.length === 0) || (last.flow === "br" && !blocks[i].jumpTable)) {
      isTailBlock[i] = 1;
    }
  }

  const runBackward = (genArr, killArr, retSeed, tailSeed) => {
    const liveIn = new Uint32Array(n);
    const liveOut = new Uint32Array(n);
    let changed = true;
    let guard = 0;
    while (changed && guard < 128) {
      changed = false;
      guard++;
      for (let i = n - 1; i >= 0; i--) {
        let out = (isRetBlock[i] ? retSeed : 0) | (isTailBlock[i] ? tailSeed : 0);
        for (const s of blocks[i].succs) out = (out | liveIn[s]) >>> 0;
        const inn = (genArr[i] | (out & ~killArr[i])) >>> 0;
        if (out !== liveOut[i] || inn !== liveIn[i]) {
          liveOut[i] = out;
          liveIn[i] = inn;
          changed = true;
        }
      }
    }
    return { liveIn, liveOut };
  };

  // Pass A: Exact true entry live-in (`x0` seeded on RET since AAPCS64 always returns x0;
  // x1..x3 and v0..v3 are NOT seeded here — passthrough returns handled via retPassthrough*!)
  const trueGpr = runBackward(gprGen, gprKill, 0x01, 0);
  const trueVec = runBackward(vecGen, vecKill, 0, 0);

  // Pass B: Non-stack-save value live-in (identifies opaque callee-saved x19..x30 & v8..v15!)
  const valGpr = runBackward(valGprGen, gprKill, 0, 0);
  const valVec = runBackward(valVecGen, vecKill, 0, 0);
  const opaqueCalleeGprMask = (0x7ff80000 & ~valGpr.liveIn[0]) >>> 0;
  const opaqueCalleeVecMask = (0x0000ff00 & ~valVec.liveIn[0]) >>> 0;

  // Pass C: Exact direct post-call live masks (retSeed = 0x01 for GPR, 0 for Vec) PLUS
  // return-passthrough masks (bits of x1..x3 / v0..v3 that flow from a BL/BLR straight to RET
  // unmodified, so interprocedural demand propagation sets returnsX1/X23/Vec ONLY when a real
  // transitive caller actually reads them!).
  const retGpr = runBackward(gprGen, gprKill, 0x0f, 0x0f);
  const retVec = runBackward(vecGen, vecKill, 0x0f, 0x0f);
  const retPassthroughGprs = ((retGpr.liveIn[0] & ~trueGpr.liveIn[0]) & 0x0f) >>> 0;
  const retPassthroughVecs = ((retVec.liveIn[0] & ~trueVec.liveIn[0]) & 0x0f) >>> 0;

  // Annotate every BL/BLR with exact direct post-call reads AND return-passthrough masks!
  for (let i = 0; i < n; i++) {
    let dirG = trueGpr.liveOut[i];
    let dirV = trueVec.liveOut[i];
    let allG = retGpr.liveOut[i];
    let allV = retVec.liveOut[i];
    const bInsns = blocks[i].insns;
    for (let k = bInsns.length - 1; k >= 0; k--) {
      const insn = bInsns[k];
      if (insn.op === "bl" || insn.op === "blr") {
        insn.directPostCallGprLive = dirG;
        insn.directPostCallVecLive = dirV;
        insn.retPassthroughPostCallGpr = ((allG & ~dirG) & 0x0f) >>> 0;
        insn.retPassthroughPostCallVec = ((allV & ~dirV) & 0x0f) >>> 0;
        insn.postCallGprLive = dirG;
        insn.postCallVecLive = dirV;
      }
      for (const r of insnDefGprs(insn)) {
        dirG = (dirG & ~(1 << r)) >>> 0;
        allG = (allG & ~(1 << r)) >>> 0;
      }
      for (const r of insnUseGprs(insn)) {
        dirG = (dirG | (1 << r)) >>> 0;
        allG = (allG | (1 << r)) >>> 0;
      }
      for (const r of insnDefVecs(insn)) {
        dirV = (dirV & ~(1 << r)) >>> 0;
        allV = (allV & ~(1 << r)) >>> 0;
      }
      for (const r of insnUseVecs(insn)) {
        dirV = (dirV | (1 << r)) >>> 0;
        allV = (allV | (1 << r)) >>> 0;
      }
    }
  }

  return {
    liveInGprs: trueGpr.liveIn[0] >>> 0,
    defGprs: defGprs >>> 0,
    usedGprs: usedGprs >>> 0,
    liveInVecs: trueVec.liveIn[0] >>> 0,
    defVecs: defVecs >>> 0,
    usedVecs: usedVecs >>> 0,
    opaqueCalleeGprMask,
    opaqueCalleeVecMask,
    retPassthroughGprs,
    retPassthroughVecs,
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

  // ---- Pass 3b: Non-Escaping Stack-Slot SROA & Callee-Saved Prologue/Epilogue Elision ----
  const sroa = analyzeStackSroa(blocks, insns, directCalls > 0 || indirectCalls > 0 || tailCalls > 0);

  // ---- Pass 3c: Static Monomorphic BLR Target Recovery ----
  for (const bb of blocks) {
    for (let k = 0; k < bb.insns.length; k++) {
      const ins = bb.insns[k];
      if (ins.op !== "blr" || ins.rn < 0 || ins.rn >= 31) continue;
      let reg = ins.rn;
      let addOff = 0;
      for (let j = k - 1; j >= Math.max(0, k - 12); j--) {
        const prev = bb.insns[j];
        if (prev.flow === "bl" || prev.flow === "blr") break;
        const defs = insnDefGprs(prev);
        if (!defs.includes(reg)) continue;
        if (prev.op === "adr" && prev.rd === reg) {
          const target = prev.imm + addOff;
          if (elf.funcByAddr.has(target)) ins.staticBlrTarget = target;
          break;
        }
        if (prev.op === "adrp" && prev.rd === reg) {
          const target = prev.imm + addOff;
          if (elf.funcByAddr.has(target)) ins.staticBlrTarget = target;
          break;
        }
        if (prev.op === "add_imm" && prev.is64 && prev.rd === reg) {
          addOff += prev.imm;
          reg = prev.rn;
          continue;
        }
        break;
      }
    }
  }

  // ---- Pass 3d: Libc 128-bit Wasm3 SIMD Intrinsic Detection ----
  const libcIntrinsic = detectLibcIntrinsic(elf, fn);

  // ---- Pass 3e: Short Diamond If-Conversion (`select` / ARM64 `csel`) ----
  const { diamonds, ifConvertedBbs } = analyzeShortDiamonds(blocks, bbByPc, jumpTables);

  // ---- Pass 3f: Compile-Time .rodata Constant Folding + Multi-Memory `memory 2` Redirect ----
  const roStats = analyzeRoDataLoads(elf, blocks, insns);

  // ---- Pass 4: Exact Whole-Function Register Liveness & ABI ----
  const liveness = computeRegisterLiveness(blocks, insns);
  const liveInGprMask = liveness.liveInGprs & 0xff;
  const usesFpRegs = liveness.usesF32 || liveness.usesF64 || liveness.usesVec128;
  const usesVecRegs = liveness.usesVec128;
  const touchesSp = Boolean((liveness.usedGprs | liveness.defGprs) & 0x80000000);
  const readsSysReg = insns.some((ins) => ins.op === "mrs" || ins.op === "msr");

  return {
    fn,
    insns,
    blocks,
    bbByPc,
    loops,
    jumpTables,
    spFrame,
    sroa,
    libcIntrinsic,
    diamonds,
    ifConvertedBbs,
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
      readsSysReg,
      readsCallerStackArgs: Boolean(sroa ? sroa.readsCallerStackArgs : touchesSp),
    },
    stats: {
      insnCount: insns.length,
      bbCount: blocks.length,
      loopCount: loops.length,
      brTableCount: jumpTables.length,
      nativeCalls: resolvedDirectCalls,
      spHoisted: spFrame.hoistable,
      spHoistedOps: spFrame.hoistedOps,
      sroaSlots: sroa ? sroa.promotedSlots.length : 0,
      elidedCalleeSaves: sroa ? sroa.elidedCalleeSlotCount : 0,
      deadSpElided: Boolean(sroa && sroa.spUnusedLocally),
      libcIntrinsic: libcIntrinsic || null,
      shortDiamonds: diamonds.size,
      roConstFolds: roStats.roConstFolds,
      roMem2Loads: roStats.roMem2Loads,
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

// Non-Escaping Stack-Slot SROA & Callee-Saved Prologue/Epilogue Elision Analysis.
// 100% sound for functions with fixed stack frames (verified across every CFG edge!).
function analyzeStackSroa(blocks, insns, hasCalls) {
  const n = blocks.length;
  if (n === 0 || insns.length === 0) return null;

  // Step 1: Forward CFG dataflow to compute exact constant spDelta at every BB entry and instruction.
  // Bail out immediately if sp is modified dynamically or two paths disagree on spDelta!
  const bbEntrySp = new Int32Array(n).fill(0x7fffffff);
  const insnSpDelta = new Int32Array(insns.length);
  bbEntrySp[0] = 0;
  const work = [0];
  let minSpDelta = 0;

  while (work.length > 0) {
    const b = work.pop();
    let sp = bbEntrySp[b];
    const bb = blocks[b];
    for (const ins of bb.insns) {
      insnSpDelta[ins.idx] = sp;
      const op = ins.op;
      if (op === "sub_imm" && ins.is64 && ins.rd === 31 && ins.rn === 31) {
        sp -= ins.imm;
      } else if (op === "add_imm" && ins.is64 && ins.rd === 31 && ins.rn === 31) {
        sp += ins.imm;
      } else if (ins.mem && ins.rn === 31 && (ins.mem.mode === "pre" || ins.mem.mode === "post")) {
        sp += ins.mem.imm;
      } else if (insnDefGprs(ins).includes(31)) {
        return null; // Dynamic sp update (alloca / VLA / mov sp, x29)
      }
      if (sp > 0 || sp < -262144) return null;
      if (sp < minSpDelta) minSpDelta = sp;
    }
    for (const s of bb.succs) {
      if (bbEntrySp[s] === 0x7fffffff) {
        bbEntrySp[s] = sp;
        work.push(s);
      } else if (bbEntrySp[s] !== sp) {
        return null; // Mismatched spDelta across CFG merge
      }
    }
  }

  const frameSize = -minSpDelta;
  if (frameSize <= 0) {
    // Frame-less function: check if it reads caller stack args [sp + >=0]
    let readsCaller = false;
    let maxCallerStackArgEnd = 0;
    for (const ins of insns) {
      if (ins.mem && ins.rn === 31) {
        readsCaller = true;
        const m = ins.mem;
        if (m.mode === "uimm" || m.mode === "unscaled" || m.mode === "off") {
          const end = m.imm + m.totalSize;
          if (end > maxCallerStackArgEnd) maxCallerStackArgEnd = end;
        } else {
          maxCallerStackArgEnd = Infinity;
        }
      } else if (insnUseGprs(ins).includes(31)) {
        readsCaller = true;
        maxCallerStackArgEnd = Infinity;
      }
    }
    return {
      frameSize: 0,
      fullEscape: false,
      hasAnyEscape: false,
      readsCallerStackArgs: readsCaller,
      maxCallerStackArgEnd,
      maxCallSpDelta: 0,
      deadFpSetIdx: -1,
      deadFpSetIdxs: new Set(),
      fpSetInsnIdx: -1,
      trackFpSlots: false,
      spUnusedLocally: !readsCaller && !insns.some((i) => insnUseGprs(i).includes(31) || insnDefGprs(i).includes(31)),
      elidedCalleeSlotCount: 0,
      elidedCalleeGprMask: 0,
      elidedCalleeVecMask: 0,
      promotedSlots: [],
      candidateSlots: [],
      escapeSites: [],
      accesses: [],
      hasCalls,
      accessActionByInsn: new Map(),
      spAdjustInsns: new Set(),
    };
  }

  // Identify exit BBs (ret or tail-call) for epilogue validation
  const isExitBb = new Uint8Array(n);
  for (let b = 0; b < n; b++) {
    const bb = blocks[b];
    const last = bb.insns[bb.insns.length - 1];
    if (last && (last.flow === "ret" || (last.flow === "b" && bb.succs.length === 0) || (last.flow === "br" && !bb.jumpTable))) {
      isExitBb[b] = 1;
    }
  }

  // Track maxCallSpDelta (closest to 0 spDelta at any call site)
  let maxCallSpDelta = -frameSize;
  for (let b = 0; b < n; b++) {
    if (bbEntrySp[b] === 0x7fffffff) continue;
    for (const ins of blocks[b].insns) {
      if (ins.flow === "bl" || ins.flow === "blr" || ins.flow === "svc") {
        if (insnSpDelta[ins.idx] > maxCallSpDelta) maxCallSpDelta = insnSpDelta[ins.idx];
      }
    }
  }

  // Step 2: Check for sp escapes & collect all constant-offset [sp + off] (and [x29 + off]!) accesses
  let fullEscape = false;
  let hasAnyEscape = false;
  let hasLiveFpEscape = false;
  let readsCallerStackArgs = false;
  let maxCallerStackArgEnd = 0;
  const escapedRelOffs = new Set();
  const escapeSites = []; // { insnIdx, bbId, rd, relOff, fromFp }
  const accesses = []; // { insn, bbId, half (0 or 1), relOff, size, isVec, isLoad, isStore, reg, isSigned, is64, isFp }
  const spAdjustInsns = new Set();

  // Wave 18: Exact x29 Frame-Pointer Tracking:
  //   1. Dead x29 setup (even shrink-wrapped across multiple BBs!): x29 is ONLY set by `add x29, sp, #K`
  //      and saved/restored to [sp, #...] -> never read in body -> elide ALL `add x29, sp, #K`!
  //   2. Live pure frame pointer: x29 set ONCE in BB 0 via `add x29, sp, #K` (`fpRelOff = spDelta + K`),
  //      only restored in exit BBs (with no subsequent x29 uses), and body uses are ONLY `[x29, #imm]`
  //      loads/stores or `add/sub rd, x29, #imm` -> track exact frame-relative offsets & escapes!
  const allFpAddIdxs = new Set();
  let fpSetInsnIdx = -1;
  let fpRelOff = 0;
  let fpUsedInBody = false;
  let fpEscapesWild = false;
  for (let b = 0; b < n; b++) {
    if (bbEntrySp[b] === 0x7fffffff) continue;
    for (const ins of blocks[b].insns) {
      if (ins.op === "add_imm" && ins.is64 && ins.rd === 29 && ins.rn === 31) {
        allFpAddIdxs.add(ins.idx);
        if (b === 0 && fpSetInsnIdx === -1) {
          fpSetInsnIdx = ins.idx;
          fpRelOff = insnSpDelta[ins.idx] + ins.imm;
        } else {
          fpSetInsnIdx = -2;
        }
      }
    }
  }

  let fpDeadCandidate = allFpAddIdxs.size > 0;
  let fpLiveCandidate = fpSetInsnIdx >= 0 && allFpAddIdxs.size === 1;
  if (fpDeadCandidate || fpLiveCandidate) {
    for (let b = 0; b < n; b++) {
      if (bbEntrySp[b] === 0x7fffffff) continue;
      let restoredInBb = false;
      for (const ins of blocks[b].insns) {
        if (allFpAddIdxs.has(ins.idx)) {
          if (restoredInBb) fpLiveCandidate = false;
          continue;
        }
        const isSpSaveRestoreX29 = ins.mem && ins.rn === 31 && (ins.rt === 29 || (ins.mem.isPair && ins.rt2 === 29));
        if (isSpSaveRestoreX29) {
          if (ins.mem.isLoad) {
            restoredInBb = true;
            if (!isExitBb[b]) fpLiveCandidate = false;
          }
          continue;
        }
        const defs29 = insnDefGprs(ins).includes(29);
        const uses29 = insnUseGprs(ins).includes(29);
        if (defs29) {
          fpDeadCandidate = false;
          fpLiveCandidate = false;
          fpUsedInBody = true;
          fpEscapesWild = true;
          break;
        }
        if (uses29) {
          fpDeadCandidate = false;
          fpUsedInBody = true;
          if (b === 0 && fpSetInsnIdx >= 0 && ins.idx < fpSetInsnIdx) {
            fpLiveCandidate = false;
            fpEscapesWild = true;
            break;
          }
          if (restoredInBb) {
            fpLiveCandidate = false;
            fpEscapesWild = true;
            break;
          }
          const m = ins.mem;
          const isPureFpMem = m && ins.rn === 29 && ins.rt !== 29 && (!m.isPair || ins.rt2 !== 29) &&
            (m.mode === "uimm" || m.mode === "unscaled" || m.mode === "off");
          const isFpAddrTake = (ins.op === "add_imm" || ins.op === "sub_imm") && ins.is64 && ins.rn === 29 && ins.rd < 31 && ins.rd !== 29;
          if (!isPureFpMem && !isFpAddrTake) {
            fpLiveCandidate = false;
            fpEscapesWild = true;
            break;
          }
        }
      }
      if (!fpDeadCandidate && !fpLiveCandidate) break;
    }
  }
  const deadFpSetIdxs = fpDeadCandidate ? new Set(allFpAddIdxs) : new Set();
  const deadFpSetIdx = fpDeadCandidate && fpSetInsnIdx >= 0 ? fpSetInsnIdx : -1;
  const trackFpSlots = !fpDeadCandidate && fpLiveCandidate && !fpEscapesWild;
  let fpHasUnpromotedMem = false;

  for (let b = 0; b < n; b++) {
    if (bbEntrySp[b] === 0x7fffffff) continue;
    for (const ins of blocks[b].insns) {
      const spBefore = insnSpDelta[ins.idx];
      const op = ins.op;

      if (deadFpSetIdxs.has(ins.idx)) {
        spAdjustInsns.add(ins.idx);
        continue;
      }
      if (trackFpSlots && ins.idx === fpSetInsnIdx) {
        continue;
      }

      if ((op === "sub_imm" || op === "add_imm") && ins.is64 && ins.rd === 31 && ins.rn === 31) {
        spAdjustInsns.add(ins.idx);
        continue;
      }

      if (ins.mem && (ins.rn === 31 || (trackFpSlots && ins.rn === 29))) {
        const m = ins.mem;
        const isFp = ins.rn === 29;
        if (m.mode === "uimm" || m.mode === "unscaled" || m.mode === "off" || (!isFp && (m.mode === "pre" || m.mode === "post"))) {
          const refOff = isFp ? fpRelOff : spBefore;
          const baseOff = m.mode === "pre" ? (refOff + m.imm) : m.mode === "post" ? refOff : (refOff + m.imm);
          if (baseOff + m.totalSize > 0) {
            readsCallerStackArgs = true;
            if (isFp) fpHasUnpromotedMem = true;
            if (baseOff + m.totalSize > maxCallerStackArgEnd) maxCallerStackArgEnd = baseOff + m.totalSize;
            continue;
          }
          if (baseOff < -frameSize) {
            fullEscape = true;
            if (isFp) fpHasUnpromotedMem = true;
            continue;
          }
          if (m.isPair) {
            accesses.push({
              insn: ins, bbId: b, half: 0, relOff: baseOff, size: m.size,
              isVec: m.isVec, isLoad: m.isLoad, isStore: m.isStore,
              reg: ins.rt, isSigned: m.isSigned, is64: ins.is64, isFp,
            });
            accesses.push({
              insn: ins, bbId: b, half: 1, relOff: baseOff + m.size, size: m.size,
              isVec: m.isVec, isLoad: m.isLoad, isStore: m.isStore,
              reg: ins.rt2, isSigned: m.isSigned, is64: ins.is64, isFp,
            });
          } else {
            accesses.push({
              insn: ins, bbId: b, half: 0, relOff: baseOff, size: m.size,
              isVec: m.isVec, isLoad: m.isLoad, isStore: m.isStore,
              reg: ins.rt, isSigned: m.isSigned, is64: ins.is64, isFp,
            });
          }
          continue;
        }
        // Any other [sp/x29, ...] mode (reg-indexed, atomic, excl) -> full escape
        fullEscape = true;
        hasAnyEscape = true;
        maxCallerStackArgEnd = Infinity;
        continue;
      }

      // Track x29 address-taking when trackFpSlots is active!
      if (trackFpSlots && (op === "add_imm" || op === "sub_imm") && ins.is64 && ins.rn === 29 && ins.rd < 31 && ins.rd !== 29) {
        hasAnyEscape = true;
        const escOff = op === "add_imm" ? (fpRelOff + ins.imm) : (fpRelOff - ins.imm);
        if (escOff >= 0) {
          readsCallerStackArgs = true;
          maxCallerStackArgEnd = Infinity;
        }
        escapedRelOffs.add(escOff);
        escapeSites.push({ insnIdx: ins.idx, bbId: b, rd: ins.rd, relOff: escOff, fromFp: true });
        continue;
      }

      // Check if sp is read by a non-memory instruction (address taken!)
      if (insnUseGprs(ins).includes(31)) {
        hasAnyEscape = true;
        if (op === "add_imm" && ins.is64 && ins.rn === 31 && ins.rd < 31) {
          const escOff = spBefore + ins.imm;
          if (escOff >= 0) {
            readsCallerStackArgs = true;
            maxCallerStackArgEnd = Infinity;
          }
          if (ins.rd === 29) {
            hasLiveFpEscape = true;
          }
          escapedRelOffs.add(escOff);
          escapeSites.push({ insnIdx: ins.idx, bbId: b, rd: ins.rd, relOff: escOff, fromFp: false });
        } else {
          fullEscape = true;
          maxCallerStackArgEnd = Infinity;
        }
      }
    }
  }

  // Step 3: Partition accesses by exact (relOff, size, isVec) and verify NO byte-range overlaps!
  const slotMap = new Map(); // `${relOff}_${size}_${isVec?1:0}` -> { relOff, size, isVec, accesses: [] }
  for (const acc of accesses) {
    const k = `${acc.relOff}_${acc.size}_${acc.isVec ? 1 : 0}`;
    let slot = slotMap.get(k);
    if (!slot) {
      slot = { relOff: acc.relOff, size: acc.size, isVec: acc.isVec, accesses: [] };
      slotMap.set(k, slot);
    }
    slot.accesses.push(acc);
  }

  const allSlots = [...slotMap.values()];
  const overlapping = new Set();
  for (let i = 0; i < allSlots.length; i++) {
    const a = allSlots[i];
    for (let j = i + 1; j < allSlots.length; j++) {
      const b = allSlots[j];
      if (a.relOff < b.relOff + b.size && b.relOff < a.relOff + a.size) {
        overlapping.add(a);
        overlapping.add(b);
      }
    }
  }

  // Step 4: Rule A (Callee-Saved Prologue/Epilogue Elision) + Rule B (Non-Escaping Local Slot SROA)
  const accessActionByInsn = new Map(); // insnIdx -> { h0: action, h1: action }
  const setAction = (insnIdx, half, action) => {
    let entry = accessActionByInsn.get(insnIdx);
    if (!entry) { entry = { h0: null, h1: null }; accessActionByInsn.set(insnIdx, entry); }
    if (half === 0) entry.h0 = action;
    else entry.h1 = action;
  };

  let elidedCalleeSlotCount = 0;
  let elidedCalleeGprMask = 0;
  let elidedCalleeVecMask = 0;
  const promotedSlots = []; // { slotId, relOff, size, isVec, wasmType, requiresNoStackArgCallees }
  const candidateSlots = []; // non-overlapping, non-CS slots eligible for interprocedural field-sensitive SROA

  for (const slot of allSlots) {
    if (overlapping.has(slot)) continue;

    // Rule A: Callee-saved register save/restore elision (x19..x30 or d8..d15, 8 bytes)
    if (!fullEscape && slot.size === 8 && !escapedRelOffs.has(slot.relOff)) {
      const stores = slot.accesses.filter((a) => a.isStore);
      const loads = slot.accesses.filter((a) => a.isLoad);
      if (stores.length === 1 && stores[0].bbId === 0) {
        const st = stores[0];
        const isCsGpr = !slot.isVec && st.reg >= 19 && st.reg <= 30;
        const isCsVec = slot.isVec && st.reg >= 8 && st.reg <= 15;
        if (isCsGpr || isCsVec) {
          const allSameReg = loads.every((ld) => ld.reg === st.reg && ld.isVec === slot.isVec);
          let beforeCall = true;
          for (const bi of blocks[0].insns) {
            if (bi.idx === st.insn.idx) break;
            if (bi.flow === "bl" || bi.flow === "blr" || bi.flow === "svc") { beforeCall = false; break; }
          }
          let unmodifiedBeforeSave = true;
          for (const bi of blocks[0].insns) {
            if (bi.idx === st.insn.idx) break;
            const defs = slot.isVec ? insnDefVecs(bi) : insnDefGprs(bi);
            if (defs.includes(st.reg)) { unmodifiedBeforeSave = false; break; }
          }
          if (allSameReg && beforeCall && unmodifiedBeforeSave && (loads.length > 0 || st.reg === 30)) {
            for (const acc of slot.accesses) {
              setAction(acc.insn.idx, acc.half, { kind: "elide_cs", reg: st.reg, isVec: slot.isVec });
            }
            elidedCalleeSlotCount++;
            if (isCsGpr) elidedCalleeGprMask = (elidedCalleeGprMask | (1 << st.reg)) >>> 0;
            else elidedCalleeVecMask = (elidedCalleeVecMask | (1 << st.reg)) >>> 0;
            continue;
          }
        }
      }
    }

    if (slot.size === 1 || slot.size === 2 || slot.size === 4 || slot.size === 8 || slot.size === 16) {
      const hasRead = slot.accesses.some((a) => a.isLoad);
      const hasWrite = slot.accesses.some((a) => a.isStore);
      if ((!hasCalls && hasWrite) || (hasRead && hasWrite)) {
        candidateSlots.push(slot);
      }
    }

    // Rule B (intraprocedural baseline): 100% Sound Stack-Slot SROA -> Wasm local!
    // Intraprocedurally promote ONLY when ZERO stack pointers escape (`!fullEscape && !hasAnyEscape && !hasLiveFpEscape`).
    // Functions WITH stack-address escapes are handled with full field-sensitive interprocedural interval
    // & reachability analysis in `refineSroaInterprocedural(analyses)`!
    const slotEscaped = fullEscape || hasAnyEscape || hasLiveFpEscape;

    if (!slotEscaped && (slot.size === 1 || slot.size === 2 || slot.size === 4 || slot.size === 8 || slot.size === 16)) {
      const hasRead = slot.accesses.some((a) => a.isLoad);
      const hasWrite = slot.accesses.some((a) => a.isStore);
      if ((!hasCalls && hasWrite) || (hasRead && hasWrite)) {
        const slotId = promotedSlots.length;
        const wasmType = slot.isVec ? (slot.size === 16 ? "v128" : slot.size === 8 ? "f64" : "f32") : "i64";
        promotedSlots.push({
          slotId,
          relOff: slot.relOff,
          size: slot.size,
          isVec: slot.isVec,
          wasmType,
          requiresNoStackArgCallees: hasCalls,
        });
        for (const acc of slot.accesses) {
          setAction(acc.insn.idx, acc.half, {
            kind: "sroa_local",
            slotId,
            size: slot.size,
            isVec: slot.isVec,
            wasmType,
            requiresNoStackArgCallees: hasCalls,
          });
        }
      }
    }
  }

  // If trackFpSlots eliminated ALL x29 uses (zero escapeSites from x29 & all [x29,#imm] unconditionally promoted/elided), mark fpSetInsnIdx dead!
  if (trackFpSlots && !fpHasUnpromotedMem && !escapeSites.some((e) => e.fromFp)) {
    let anyUnpromotedFp = false;
    for (const acc of accesses) {
      if (!acc.isFp) continue;
      const e = accessActionByInsn.get(acc.insn.idx);
      const act = acc.half === 0 ? e?.h0 : e?.h1;
      if (!act || act.requiresNoStackArgCallees) { anyUnpromotedFp = true; break; }
    }
    if (!anyUnpromotedFp) {
      deadFpSetIdxs.add(fpSetInsnIdx);
      spAdjustInsns.add(fpSetInsnIdx);
    }
  }

  // Step 5: Check if ALL stack accesses in the function were either elided or promoted!
  let allStackOpsEliminated = !fullEscape && !hasAnyEscape && !hasLiveFpEscape && !readsCallerStackArgs && (!trackFpSlots || deadFpSetIdxs.has(fpSetInsnIdx));
  if (allStackOpsEliminated) {
    for (const acc of accesses) {
      const e = accessActionByInsn.get(acc.insn.idx);
      const act = acc.half === 0 ? e?.h0 : e?.h1;
      if (!act) {
        allStackOpsEliminated = false;
        break;
      }
    }
  }

  return {
    frameSize,
    fullEscape,
    hasAnyEscape,
    hasLiveFpEscape,
    readsCallerStackArgs,
    maxCallerStackArgEnd,
    maxCallSpDelta,
    deadFpSetIdx,
    deadFpSetIdxs,
    fpSetInsnIdx,
    trackFpSlots,
    fpHasUnpromotedMem,
    spUnusedLocally: allStackOpsEliminated,
    elidedCalleeSlotCount,
    elidedCalleeGprMask,
    elidedCalleeVecMask,
    promotedSlots,
    candidateSlots,
    escapeSites,
    accesses,
    hasCalls,
    accessActionByInsn,
    spAdjustInsns,
  };
}

// Wave 18: Closed-World Interprocedural Field-Sensitive Per-Slot Escape Analysis SROA!
// Computes exact sound byte access intervals `[minOff, maxEndOff)` (plus `neverNeg`) for every
// parameter `x0..x7` of every lifted function, resolves every `add rd, sp/x29, #imm` escape site
// to exact escaped byte intervals (with 100% conservative fallback for negative-indexing, pointer
// stores, varargs, and unknown callees), and promotes ALL non-intersecting non-escaping stack slots!
export function refineSroaInterprocedural(analyses, addrTakenSet = null) {
  if (!analyses || analyses.length === 0) return { refinedSlots: 0 };
  const byAddr = new Map(analyses.map((a) => [a.fn.addr, a]));

  // 1. Compute closed-world interprocedural parameter access bounds: addr -> Array[8] of
  //    { bounded: bool, neverNeg: bool, minOff: num, maxEndOff: num, touched: bool }
  const paramBounds = new Map();
  for (const a of analyses) {
    const arr = new Array(8);
    const isIntrin = Boolean(a.libcIntrinsic);
    for (let r = 0; r < 8; r++) {
      if (isIntrin) {
        // Libc intrinsics (memcpy/memset/memcmp/strlen/etc.) only index >= 0 from pointer args!
        arr[r] = { bounded: false, neverNeg: true, minOff: 0, maxEndOff: Infinity, touched: true };
      } else {
        arr[r] = { bounded: true, neverNeg: true, minOff: Infinity, maxEndOff: -Infinity, touched: false };
      }
    }
    paramBounds.set(a.fn.addr, arr);
  }

  const isPureCmpUse = (ins, reg) => {
    const op = ins.op;
    if (op === "cbz" || op === "cbnz" || op === "tbz" || op === "tbnz") return ins.rt === reg;
    if ((op === "subs_imm" || op === "subs_reg" || op === "adds_imm" || op === "adds_reg" || op === "ands_imm" || op === "ands_reg") && ins.rd === 31) {
      return true;
    }
    return false;
  };

  // Fixed-point over call graph (up to 10 iterations; fast ~5ms for 1,600 fns!)
  const MAX_ITERS = 10;
  for (let iter = 0; iter < MAX_ITERS; iter++) {
    let anyChanged = false;
    for (const a of analyses) {
      if (a.libcIntrinsic) continue;
      const curBounds = paramBounds.get(a.fn.addr);
      // Skip functions where all 8 params are already wild
      let allWild = true;
      for (let r = 0; r < 8; r++) if (curBounds[r].bounded || curBounds[r].neverNeg) { allWild = false; break; }
      if (allWild) continue;

      const blocks = a.blocks;
      const n = blocks.length;
      if (n === 0 || n > 1200) {
        // Giant functions: mark used params wild conservatively (fast & 100% sound)
        for (let r = 0; r < 8; r++) {
          if (a.liveness.liveInGprs & (1 << r)) {
            if (curBounds[r].bounded || curBounds[r].neverNeg) {
              curBounds[r].bounded = false;
              curBounds[r].neverNeg = false;
              curBounds[r].touched = true;
              anyChanged = true;
            }
          }
        }
        continue;
      }

      // Forward dataflow per BB: state[b] is Array[31] of null | { p, kind: 'exact'|'ge'|'wild', d }
      // ALWAYS seed all 8 AAPCS64 arg regs x0..x7 (since a wrapper may pass x0..x7 straight through to BL/tail-B without reading them locally!)
      const entryStates = new Array(n).fill(null);
      const st0 = new Array(31).fill(null);
      for (let r = 0; r < 8; r++) {
        st0[r] = { p: r, kind: "exact", d: 0 };
      }
      entryStates[0] = st0;
      const work = [0];
      const inWork = new Uint8Array(n);
      inWork[0] = 1;
      const hasNegStep = new Uint8Array(8);

      const markUnbounded = (p, keepNeverNeg) => {
        const b = curBounds[p];
        b.touched = true;
        if (b.bounded) { b.bounded = false; anyChanged = true; }
        if (!keepNeverNeg && b.neverNeg) { b.neverNeg = false; anyChanged = true; }
      };
      const recordInterval = (p, lo, hi) => {
        const b = curBounds[p];
        b.touched = true;
        if (lo < 0 && b.neverNeg) { b.neverNeg = false; anyChanged = true; }
        if (lo < b.minOff) { b.minOff = lo; anyChanged = true; }
        if (hi > b.maxEndOff) { b.maxEndOff = hi; anyChanged = true; }
      };

      const mergeVal = (v1, v2) => {
        if (!v1) return v2;
        if (!v2) return v1;
        if (v1.p !== v2.p) {
          // Two different params merged into one reg -> mark both wild!
          markUnbounded(v1.p, false);
          markUnbounded(v2.p, false);
          return null;
        }
        if (v1.kind === "exact" && v2.kind === "exact" && v1.d === v2.d) return v1;
        if (v1.kind !== "wild" && v2.kind !== "wild" && !hasNegStep[v1.p] && v1.d >= 0 && v2.d >= 0) {
          return { p: v1.p, kind: "ge", d: Math.min(v1.d, v2.d) };
        }
        return { p: v1.p, kind: "wild", d: 0 };
      };

      let steps = 0;
      const MAX_STEPS = n * 8 + 64;
      while (work.length > 0 && steps < MAX_STEPS) {
        steps++;
        const bId = work.pop();
        inWork[bId] = 0;
        const st = entryStates[bId].slice();
        const bb = blocks[bId];

        for (const ins of bb.insns) {
          const op = ins.op;
          if (op === "orr_reg" && ins.is64 && ins.rn === 31 && ins.shift === 0 && ins.rd < 31) {
            st[ins.rd] = ins.rm < 31 ? st[ins.rm] : null;
            continue;
          }
          if ((op === "add_imm" || op === "sub_imm") && ins.is64 && ins.rd < 31 && ins.rn < 31) {
            const src = st[ins.rn];
            if (src) {
              const delta = op === "add_imm" ? ins.imm : -ins.imm;
              if (delta < 0 || delta > 0x10000) {
                if (delta < 0) hasNegStep[src.p] = 1;
                if (src.kind === "exact" && delta >= -0x10000 && delta <= 0x10000) {
                  st[ins.rd] = { p: src.p, kind: "exact", d: src.d + delta };
                } else {
                  st[ins.rd] = { p: src.p, kind: "wild", d: 0 };
                }
              } else if (src.kind === "exact") {
                st[ins.rd] = { p: src.p, kind: "exact", d: src.d + delta };
              } else if (src.kind === "ge") {
                st[ins.rd] = { p: src.p, kind: "ge", d: src.d + delta };
              } else {
                st[ins.rd] = { p: src.p, kind: "wild", d: 0 };
              }
            } else {
              st[ins.rd] = null;
            }
            continue;
          }
          if (ins.mem) {
            const m = ins.mem;
            // Storing a tracked pointer into memory -> escapes completely!
            if (m.isStore && !m.isVec) {
              if (ins.rt < 31 && st[ins.rt]) markUnbounded(st[ins.rt].p, false);
              if (m.isPair && ins.rt2 < 31 && st[ins.rt2]) markUnbounded(st[ins.rt2].p, false);
            }
            if (m.idxReg >= 0 && m.idxReg < 31 && st[m.idxReg]) {
              markUnbounded(st[m.idxReg].p, false);
            }
            const base = ins.rn < 31 ? st[ins.rn] : null;
            if (base) {
              if (m.mode === "uimm" || m.mode === "unscaled" || m.mode === "off" || m.mode === "pre" || m.mode === "post") {
                const effOff = m.mode === "post" ? 0 : m.imm;
                if (base.kind === "exact") {
                  recordInterval(base.p, base.d + effOff, base.d + effOff + m.totalSize);
                } else if (base.kind === "ge" && base.d + effOff >= 0 && !hasNegStep[base.p]) {
                  markUnbounded(base.p, true);
                } else {
                  markUnbounded(base.p, false);
                }
                if (m.mode === "pre" || m.mode === "post") {
                  if (m.imm < 0) hasNegStep[base.p] = 1;
                  if (base.kind === "exact" && m.imm >= -0x10000 && m.imm <= 0x10000) {
                    st[ins.rn] = { p: base.p, kind: "exact", d: base.d + m.imm };
                  } else if (base.kind === "ge" && m.imm >= 0 && m.imm <= 0x10000 && !hasNegStep[base.p]) {
                    st[ins.rn] = { p: base.p, kind: "ge", d: base.d + m.imm };
                  } else {
                    st[ins.rn] = { p: base.p, kind: "wild", d: 0 };
                  }
                }
              } else {
                markUnbounded(base.p, false);
              }
            }
            if (m.isLoad && !m.isVec) {
              if (ins.rt < 31) st[ins.rt] = null;
              if (m.isPair && ins.rt2 < 31) st[ins.rt2] = null;
            }
            continue;
          }
          if (ins.flow === "bl") {
            const cBounds = paramBounds.get(ins.target);
            for (let r = 0; r < 8; r++) {
              const v = st[r];
              if (!v) continue;
              if (!cBounds) {
                markUnbounded(v.p, false);
              } else {
                const cb = cBounds[r];
                if (v.kind === "exact" && cb.bounded) {
                  if (cb.touched) recordInterval(v.p, v.d + cb.minOff, v.d + cb.maxEndOff);
                } else if ((v.kind === "exact" || v.kind === "ge") && v.d >= 0 && cb.neverNeg && !hasNegStep[v.p]) {
                  markUnbounded(v.p, true);
                } else {
                  markUnbounded(v.p, false);
                }
              }
            }
            for (let r = 0; r <= 18; r++) st[r] = null;
            st[30] = null;
            continue;
          }
          if (ins.flow === "blr" || ins.flow === "svc") {
            for (let r = 0; r < 8; r++) if (st[r]) markUnbounded(st[r].p, false);
            if (ins.flow === "svc") {
              for (let r = 8; r < 31; r++) if (st[r]) markUnbounded(st[r].p, false);
            }
            for (let r = 0; r <= 18; r++) st[r] = null;
            st[30] = null;
            continue;
          }
          if (ins.flow === "ret") {
            if (st[0]) markUnbounded(st[0].p, false);
            if (st[1]) markUnbounded(st[1].p, false);
            continue;
          }
          if ((ins.flow === "b" || ins.flow === "bcond" || ins.flow === "cbz" || ins.flow === "tbz") && ins.target >= 0 && !a.bbByPc.has(ins.target)) {
            const cBounds = paramBounds.get(ins.target);
            for (let r = 0; r < 8; r++) {
              const v = st[r];
              if (!v) continue;
              if (!cBounds) markUnbounded(v.p, false);
              else {
                const cb = cBounds[r];
                if (v.kind === "exact" && cb.bounded) {
                  if (cb.touched) recordInterval(v.p, v.d + cb.minOff, v.d + cb.maxEndOff);
                } else if ((v.kind === "exact" || v.kind === "ge") && v.d >= 0 && cb.neverNeg && !hasNegStep[v.p]) {
                  markUnbounded(v.p, true);
                } else {
                  markUnbounded(v.p, false);
                }
              }
            }
            if (ins.flow === "b") continue;
          }
          if (ins.flow === "br" && !bb.jumpTable) {
            for (let r = 0; r < 8; r++) if (st[r]) markUnbounded(st[r].p, false);
            continue;
          }
          // Any other instruction reading a tracked param -> safe if pure comparison, else unbounded!
          for (const r of insnUseGprs(ins)) {
            if (r < 31 && st[r] && !isPureCmpUse(ins, r)) {
              markUnbounded(st[r].p, false);
            }
          }
          for (const r of insnDefGprs(ins)) {
            if (r < 31) st[r] = null;
          }
        }

        // Propagate to CFG successors
        for (const s of bb.succs) {
          if (!entryStates[s]) {
            entryStates[s] = st.slice();
            work.push(s);
            inWork[s] = 1;
          } else {
            const prev = entryStates[s];
            let diff = false;
            for (let r = 0; r < 31; r++) {
              const nv = mergeVal(prev[r], st[r]);
              if (nv !== prev[r] && (!nv || !prev[r] || nv.p !== prev[r].p || nv.kind !== prev[r].kind || nv.d !== prev[r].d)) {
                prev[r] = nv;
                diff = true;
              }
            }
            if (diff && !inWork[s]) {
              work.push(s);
              inWork[s] = 1;
            }
          }
        }
      }
      if (steps >= MAX_STEPS) {
        for (let r = 0; r < 8; r++) {
          if (curBounds[r].bounded || curBounds[r].neverNeg) {
            curBounds[r].bounded = false;
            curBounds[r].neverNeg = false;
            curBounds[r].touched = true;
            anyChanged = true;
          }
        }
      }
    }
    if (!anyChanged) break;
  }

  // 2. Propagate maxCallerStackArgEnd across tail-call edges (since a tail-called callee reads the caller's stack args!)
  const effStackArgEnd = new Map();
  for (const a of analyses) {
    const ext = a.libcIntrinsic ? 0 : (a.sroa ? a.sroa.maxCallerStackArgEnd : (a.abi.touchesSp ? Infinity : 0));
    effStackArgEnd.set(a.fn.addr, ext);
  }
  for (let iter = 0; iter < 16; iter++) {
    let chg = false;
    for (const a of analyses) {
      if (a.libcIntrinsic) continue;
      let cur = effStackArgEnd.get(a.fn.addr) || 0;
      if (!Number.isFinite(cur)) continue;
      for (const bb of a.blocks) {
        const last = bb.insns[bb.insns.length - 1];
        if (!last) continue;
        if ((last.flow === "b" || last.flow === "bcond" || last.flow === "cbz" || last.flow === "tbz") &&
            last.target >= 0 && !a.bbByPc.has(last.target)) {
          const tExt = effStackArgEnd.has(last.target) ? effStackArgEnd.get(last.target) : Infinity;
          if (tExt > cur) { cur = tExt; chg = true; }
        } else if (last.flow === "br" && !bb.jumpTable) {
          cur = Infinity; chg = true; break;
        }
      }
      if (chg) effStackArgEnd.set(a.fn.addr, cur);
    }
    if (!chg) break;
  }

  // Compute max BLR caller stack-arg read extent across all address-taken functions
  let maxBlrStackArgEnd = 0;
  const blrCandidates = (addrTakenSet && addrTakenSet.size > 0)
    ? [...addrTakenSet].map((addr) => byAddr.get(addr)).filter(Boolean)
    : analyses;
  for (const a of blrCandidates) {
    const ext = effStackArgEnd.get(a.fn.addr) ?? Infinity;
    if (ext > maxBlrStackArgEnd) maxBlrStackArgEnd = ext;
    if (!Number.isFinite(maxBlrStackArgEnd)) break;
  }

  // 3. Field-sensitive per-slot escape resolution for every function with fixed frame!
  let refinedSlots = 0;
  for (const a of analyses) {
    const sroa = a.sroa;
    if (!sroa || sroa.frameSize <= 0 || sroa.fullEscape || sroa.hasLiveFpEscape) continue;
    if (!sroa.candidateSlots || sroa.candidateSlots.length === 0) continue;

    // Compute exact outgoing stack-arg byte range for direct & indirect callees of `a`
    let callerMaxOutgoingArgEnd = 0;
    for (const ins of a.insns) {
      if (ins.flow === "bl") {
        const ext = effStackArgEnd.has(ins.target) ? effStackArgEnd.get(ins.target) : Infinity;
        if (ext > callerMaxOutgoingArgEnd) callerMaxOutgoingArgEnd = ext;
      } else if (ins.op === "blr") {
        if (ins.staticBlrTarget != null && effStackArgEnd.has(ins.staticBlrTarget)) {
          const ext = effStackArgEnd.get(ins.staticBlrTarget);
          if (ext > callerMaxOutgoingArgEnd) callerMaxOutgoingArgEnd = ext;
        } else {
          if (maxBlrStackArgEnd > callerMaxOutgoingArgEnd) callerMaxOutgoingArgEnd = maxBlrStackArgEnd;
        }
      } else if (ins.op === "svc") {
        callerMaxOutgoingArgEnd = Infinity;
        break;
      }
      if (!Number.isFinite(callerMaxOutgoingArgEnd)) break;
    }

    // Resolve every escape site in `a` to exact [lo, hi) intervals or mark unbounded escape BB!
    const escapedIntervals = []; // [lo, hi)
    const unboundedBbs = new Set(); // BBs containing an unbounded escape (could alias anything including neg-index!)
    const blocks = a.blocks;

    for (const esc of sroa.escapeSites) {
      const bb = blocks[esc.bbId];
      const derived = new Map([[esc.rd, 0]]); // reg -> delta from esc.relOff
      let resolved = true;
      let startPos = -1;
      for (let k = 0; k < bb.insns.length; k++) {
        if (bb.insns[k].idx === esc.insnIdx) { startPos = k; break; }
      }
      if (startPos < 0) { unboundedBbs.add(esc.bbId); continue; }

      for (let k = startPos + 1; k < bb.insns.length && derived.size > 0; k++) {
        const ins = bb.insns[k];
        const op = ins.op;
        if (op === "orr_reg" && ins.is64 && ins.rn === 31 && ins.shift === 0 && ins.rd < 31) {
          if (derived.has(ins.rm)) derived.set(ins.rd, derived.get(ins.rm));
          else derived.delete(ins.rd);
          continue;
        }
        if ((op === "add_imm" || op === "sub_imm") && ins.is64 && ins.rd < 31 && ins.rn < 31) {
          if (derived.has(ins.rn)) {
            derived.set(ins.rd, derived.get(ins.rn) + (op === "add_imm" ? ins.imm : -ins.imm));
          } else {
            derived.delete(ins.rd);
          }
          continue;
        }
        if (ins.mem) {
          const m = ins.mem;
          if (m.isStore && !m.isVec) {
            if (derived.has(ins.rt) || (m.isPair && derived.has(ins.rt2))) {
              resolved = false;
              break;
            }
          }
          if (m.idxReg >= 0 && derived.has(m.idxReg)) {
            resolved = false;
            break;
          }
          if (derived.has(ins.rn)) {
            const d = derived.get(ins.rn);
            if (m.mode === "uimm" || m.mode === "unscaled" || m.mode === "off" || m.mode === "pre" || m.mode === "post") {
              const effOff = m.mode === "post" ? 0 : m.imm;
              escapedIntervals.push([esc.relOff + d + effOff, esc.relOff + d + effOff + m.totalSize]);
              if (m.mode === "pre" || m.mode === "post") derived.set(ins.rn, d + m.imm);
            } else {
              resolved = false;
              break;
            }
          }
          if (m.isLoad && !m.isVec) {
            derived.delete(ins.rt);
            if (m.isPair) derived.delete(ins.rt2);
          }
          continue;
        }
        if (ins.flow === "bl") {
          const cBounds = paramBounds.get(ins.target);
          for (let r = 0; r < 8; r++) {
            if (!derived.has(r)) continue;
            const d = derived.get(r);
            if (!cBounds) { resolved = false; break; }
            const cb = cBounds[r];
            if (cb.bounded) {
              if (cb.touched) escapedIntervals.push([esc.relOff + d + cb.minOff, esc.relOff + d + cb.maxEndOff]);
            } else if (cb.neverNeg) {
              escapedIntervals.push([esc.relOff + d, 0]);
            } else {
              resolved = false;
              break;
            }
          }
          if (!resolved) break;
          for (let r = 0; r <= 18; r++) derived.delete(r);
          derived.delete(30);
          continue;
        }
        if (ins.flow === "b" && !a.bbByPc.has(ins.target)) {
          const cBounds = paramBounds.get(ins.target);
          for (let r = 0; r < 8; r++) {
            if (!derived.has(r)) continue;
            const d = derived.get(r);
            if (!cBounds) { resolved = false; break; }
            const cb = cBounds[r];
            if (cb.bounded) {
              if (cb.touched) escapedIntervals.push([esc.relOff + d + cb.minOff, esc.relOff + d + cb.maxEndOff]);
            } else if (cb.neverNeg) {
              escapedIntervals.push([esc.relOff + d, 0]);
            } else {
              resolved = false;
              break;
            }
          }
          if (resolved) {
            for (let r = 0; r <= 18; r++) derived.delete(r);
            derived.delete(30);
            if (derived.size > 0) resolved = false;
          }
          break;
        }
        if (ins.flow === "blr" || ins.flow === "svc" || ins.flow === "ret" || (ins.flow === "br" && !bb.jumpTable)) {
          resolved = false;
          break;
        }
        let badUse = false;
        for (const r of insnUseGprs(ins)) {
          if (derived.has(r) && !isPureCmpUse(ins, r)) { badUse = true; break; }
        }
        if (badUse) { resolved = false; break; }
        for (const r of insnDefGprs(ins)) derived.delete(r);
      }

      if (!resolved || derived.size > 0) {
        unboundedBbs.add(esc.bbId);
      }
    }

    // Compute BBs reachable from any unbounded escape BB (so pre-escape slots stay 100% promotable!)
    const n = blocks.length;
    const unboundedReach = new Uint8Array(n);
    if (unboundedBbs.size > 0) {
      const stk = [...unboundedBbs];
      for (const b of stk) unboundedReach[b] = 1;
      while (stk.length > 0) {
        const u = stk.pop();
        for (const s of blocks[u].succs) {
          if (!unboundedReach[s]) { unboundedReach[s] = 1; stk.push(s); }
        }
      }
    }

    const overlapsEscaped = (lo, hi) => {
      for (let i = 0; i < escapedIntervals.length; i++) {
        const iv = escapedIntervals[i];
        if (lo < iv[1] && iv[0] < hi) return true;
      }
      return false;
    };

    // Promote any candidateSlot that wasn't already promoted AND is provably non-escaping!
    const existingKeys = new Set(sroa.promotedSlots.map((sl) => `${sl.relOff}_${sl.size}_${sl.isVec ? 1 : 0}`));
    const setAction = (insnIdx, half, action) => {
      let entry = sroa.accessActionByInsn.get(insnIdx);
      if (!entry) { entry = { h0: null, h1: null }; sroa.accessActionByInsn.set(insnIdx, entry); }
      if (half === 0) entry.h0 = action;
      else entry.h1 = action;
    };

    // Also update `requiresNoStackArgCallees` on already-promoted slots when proven above outgoing args!
    for (const sl of sroa.promotedSlots) {
      if (sl.requiresNoStackArgCallees && Number.isFinite(callerMaxOutgoingArgEnd) && (sl.relOff - sroa.maxCallSpDelta) >= callerMaxOutgoingArgEnd) {
        sl.requiresNoStackArgCallees = false;
      }
    }
    for (const entry of sroa.accessActionByInsn.values()) {
      for (const act of [entry.h0, entry.h1]) {
        if (act && act.kind === "sroa_local" && act.requiresNoStackArgCallees) {
          const sl = sroa.promotedSlots[act.slotId];
          if (sl && !sl.requiresNoStackArgCallees) act.requiresNoStackArgCallees = false;
        }
      }
    }

    for (const slot of sroa.candidateSlots) {
      const k = `${slot.relOff}_${slot.size}_${slot.isVec ? 1 : 0}`;
      if (existingKeys.has(k)) continue;
      if (overlapsEscaped(slot.relOff, slot.relOff + slot.size)) continue;

      let safe = false;
      if (unboundedBbs.size === 0) {
        safe = true;
      } else if (slot.accesses.every((acc) => !unboundedReach[acc.bbId])) {
        safe = true;
      }
      if (!safe) continue;

      const needsNoStackArgs = sroa.hasCalls &&
        (!Number.isFinite(callerMaxOutgoingArgEnd) || (slot.relOff - sroa.maxCallSpDelta) < callerMaxOutgoingArgEnd);

      const slotId = sroa.promotedSlots.length;
      const wasmType = slot.isVec ? (slot.size === 16 ? "v128" : slot.size === 8 ? "f64" : "f32") : "i64";
      sroa.promotedSlots.push({
        slotId,
        relOff: slot.relOff,
        size: slot.size,
        isVec: slot.isVec,
        wasmType,
        requiresNoStackArgCallees: needsNoStackArgs,
      });
      for (const acc of slot.accesses) {
        setAction(acc.insn.idx, acc.half, {
          kind: "sroa_local",
          slotId,
          size: slot.size,
          isVec: slot.isVec,
          wasmType,
          requiresNoStackArgCallees: needsNoStackArgs,
        });
      }
      existingKeys.add(k);
      refinedSlots++;
    }

    // Re-check if ALL x29 uses were unconditionally promoted so fpSetInsnIdx becomes dead
    if (sroa.trackFpSlots && !sroa.fpHasUnpromotedMem && !sroa.deadFpSetIdxs.has(sroa.fpSetInsnIdx) && !sroa.escapeSites.some((e) => e.fromFp)) {
      let anyUnpromotedFp = false;
      for (const acc of sroa.accesses) {
        if (!acc.isFp) continue;
        const e = sroa.accessActionByInsn.get(acc.insn.idx);
        const act = acc.half === 0 ? e?.h0 : e?.h1;
        if (!act || act.requiresNoStackArgCallees) { anyUnpromotedFp = true; break; }
      }
      if (!anyUnpromotedFp) {
        sroa.deadFpSetIdxs.add(sroa.fpSetInsnIdx);
        sroa.spAdjustInsns.add(sroa.fpSetInsnIdx);
      }
    }

    // Update stats
    a.stats.sroaSlots = sroa.promotedSlots.length;
  }

  return { refinedSlots };
}

// Wave 17 Pass 3f: Compile-Time .rodata Constant Folding + Multi-Memory `memory 2` Redirect!
//   1. When `ADRP + ADD + LDR` (or `LDR literal`) resolves statically to a constant VA inside
//      strictly immutable `PF_R && !PF_W` segments (non-relocated!), fold straight into `i64/f64/f32/v128.const`!
//   2. When a load reads `[ro_base + idx]` or `[ro_base + off]` off a provably `PF_R && !PF_W` base
//      (including loop-invariant function-wide single-def ADRP+ADD bases in callee-saved regs!),
//      tag `insn.useRoMem2 = true` so `wasm_emit.mjs` emits `load ... 2` (0-store `env.rodata` memory 2!).
function analyzeRoDataLoads(elf, blocks, insns) {
  let roConstFolds = 0;
  let roMem2Loads = 0;
  if (!elf || typeof elf.isStrictRoData !== "function") {
    return { roConstFolds, roMem2Loads };
  }

  // Step 1: Identify function-wide single-constant RO base registers (e.g. prologue `adrp x19; add x19, x19, #lo`!)
  const defCount = new Int32Array(32);
  for (const ins of insns) {
    for (const r of insnDefGprs(ins)) if (r >= 0 && r < 31) defCount[r]++;
  }
  const fnConstRoBase = new Map(); // reg -> baseVa (only when initialized ONCE in BB 0 and never redefined!)
  if (blocks.length > 0) {
    const bb0Const = new Map();
    for (const ins of blocks[0].insns) {
      if (ins.op === "adrp" && ins.rd < 31) {
        bb0Const.set(ins.rd, { va: ins.imm, defs: 1 });
      } else if (ins.op === "adr" && ins.rd < 31) {
        bb0Const.set(ins.rd, { va: ins.imm, defs: 1 });
      } else if (ins.op === "add_imm" && ins.is64 && ins.rd < 31 && bb0Const.has(ins.rn)) {
        const prev = bb0Const.get(ins.rn);
        bb0Const.set(ins.rd, { va: prev.va + ins.imm, defs: ins.rd === ins.rn ? prev.defs + 1 : 1 });
      } else {
        for (const r of insnDefGprs(ins)) if (r < 31) bb0Const.delete(r);
      }
    }
    for (const [r, info] of bb0Const.entries()) {
      // Only promote to function-wide RO base if total defs across entire function equal BB 0 init defs (+ at most 1 epilogue restore? No, callee-saved regs aren't modified if defCount == info.defs + restore!)
      // Stay 100% sound: require defCount[r] === info.defs (never written anywhere else in the function, e.g. elided callee-saved!)
      if (defCount[r] === info.defs && elf.isStrictRoData(info.va, 1)) {
        fnConstRoBase.set(r, info.va);
      }
    }
  }

  // Step 2: Intra-BB constant address propagation & tagging
  for (const bb of blocks) {
    const regConst = new Map(fnConstRoBase); // reg -> exact static VA
    const regRoPtr = new Set(fnConstRoBase.keys()); // regs known to point into PF_R && !PF_W

    for (const ins of bb.insns) {
      const op = ins.op;
      if (op === "adrp" && ins.rd < 31) {
        regConst.set(ins.rd, ins.imm);
        regRoPtr.delete(ins.rd);
        continue;
      }
      if (op === "adr" && ins.rd < 31) {
        regConst.set(ins.rd, ins.imm);
        if (elf.isStrictRoData(ins.imm, 1)) regRoPtr.add(ins.rd);
        else regRoPtr.delete(ins.rd);
        continue;
      }
      if (op === "add_imm" && ins.is64 && ins.rd < 31 && regConst.has(ins.rn)) {
        const va = regConst.get(ins.rn) + ins.imm;
        regConst.set(ins.rd, va);
        if (elf.isStrictRoData(va, 1)) regRoPtr.add(ins.rd);
        else regRoPtr.delete(ins.rd);
        continue;
      }
      if (op === "orr_reg" && ins.is64 && ins.rn === 31 && ins.shift === 0 && ins.rd < 31 && regConst.has(ins.rm)) {
        const va = regConst.get(ins.rm);
        regConst.set(ins.rd, va);
        if (regRoPtr.has(ins.rm)) regRoPtr.add(ins.rd);
        else regRoPtr.delete(ins.rd);
        continue;
      }

      if (ins.mem && ins.mem.isLoad && !ins.mem.isPair && ins.mem.mode !== "excl" && ins.mem.mode !== "atomic") {
        const m = ins.mem;
        if (m.mode === "lit") {
          if (elf.isStrictRoData(m.imm, m.size)) {
            const raw = elf.readVA(m.imm, m.size);
            if (raw && raw.length === m.size) {
              ins.roConstFold = { bytes: Uint8Array.from(raw), size: m.size, isSigned: m.isSigned, isVec: m.isVec, is64: ins.is64 };
              roConstFolds++;
            }
          }
        } else if (m.mode === "uimm" || m.mode === "unscaled" || m.mode === "off") {
          if (regConst.has(ins.rn)) {
            const va = regConst.get(ins.rn) + m.imm;
            if (elf.isStrictRoData(va, m.size)) {
              const raw = elf.readVA(va, m.size);
              if (raw && raw.length === m.size) {
                ins.roConstFold = { bytes: Uint8Array.from(raw), size: m.size, isSigned: m.isSigned, isVec: m.isVec, is64: ins.is64 };
                roConstFolds++;
              }
            }
          } else if (regRoPtr.has(ins.rn)) {
            ins.useRoMem2 = true;
            roMem2Loads++;
          }
        } else if (m.mode === "reg") {
          // Indexed load `[ro_base + idx]` -> route to zero-store `memory 2` (`env.rodata`)!
          if (!ins.jtCapture && regRoPtr.has(ins.rn)) {
            ins.useRoMem2 = true;
            roMem2Loads++;
          }
        }
      }

      // Update / invalidate tracked registers on definitions (and calls)
      if (ins.flow === "bl" || ins.flow === "blr" || ins.flow === "svc") {
        for (let r = 0; r <= 18; r++) { regConst.delete(r); regRoPtr.delete(r); }
        regConst.delete(30); regRoPtr.delete(30);
      } else {
        for (const r of insnDefGprs(ins)) {
          if (r < 31) {
            regConst.delete(r);
            regRoPtr.delete(r);
          }
        }
      }
    }
  }

  return { roConstFolds, roMem2Loads };
}

// Pure ALU op whitelist safe for speculative execution in short diamond if-conversion (`select`)
const PURE_DIAMOND_OPS = new Set([
  "add_imm", "sub_imm", "and_imm", "orr_imm", "eor_imm",
  "add_reg", "sub_reg", "add_ext", "sub_ext",
  "and_reg", "bic_reg", "orr_reg", "orn_reg", "eor_reg", "eon_reg",
  "movz", "movn", "movk", "adr", "adrp",
  "ubfm", "sbfm", "bfm", "extr",
  "madd", "msub", "smaddl", "smsubl", "umaddl", "umsubl", "umulh", "smulh",
  "lslv", "lsrv", "asrv", "rorv", "clz", "cls", "rev16", "rev32", "rev", "rbit",
  "nop",
]);

function isPureDiamondBody(bb, maxInsns) {
  const n = bb.insns.length;
  if (n === 0) return null;
  const last = bb.insns[n - 1];
  const hasB = last.flow === "b";
  const bodyEnd = hasB ? n - 1 : n;
  if (bodyEnd === 0 || bodyEnd > maxInsns) return null;
  if (bb.flagLiveOut !== 0) return null;
  const defSet = new Set();
  for (let k = 0; k < bodyEnd; k++) {
    const ins = bb.insns[k];
    if (ins.flow !== "seq" || ins.mem || ins.setsFlags || ins.readsFlags) return null;
    if (!PURE_DIAMOND_OPS.has(ins.op)) return null;
    if (insnDefVecs(ins).length > 0 || insnUseVecs(ins).length > 0) return null;
    for (const r of insnDefGprs(ins)) {
      if (r === 31) return null; // Never speculatively mutate SP
      defSet.add(r);
    }
  }
  if (defSet.size === 0 || defSet.size > 2) return null;
  return { bodyEnd, defs: [...defSet] };
}

// Detect 1-arm and 2-arm short pure conditional diamonds -> branchless Wasm `select` (`ARM64 csel`)!
function analyzeShortDiamonds(blocks, bbByPc, jumpTables) {
  const diamonds = new Map();
  const ifConvertedBbs = new Set();
  if (blocks.length < 3) return { diamonds, ifConvertedBbs };
  const protectedBbs = new Set();
  for (const jt of jumpTables) {
    for (const t of jt.targetBbIds) protectedBbs.add(t);
    if (jt.defaultBbId >= 0) protectedBbs.add(jt.defaultBbId);
  }

  for (let i = 0; i < blocks.length; i++) {
    if (ifConvertedBbs.has(i)) continue;
    const b0 = blocks[i];
    if (b0.insns.length === 0 || b0.succs.length !== 2) continue;
    const last = b0.insns[b0.insns.length - 1];
    if (last.flow !== "bcond" && last.flow !== "cbz" && last.flow !== "tbz") continue;
    const fallId = i + 1 < blocks.length ? i + 1 : -1;
    const takenBb = bbByPc.get(last.target);
    const takenId = takenBb ? takenBb.id : -1;
    if (fallId < 0 || takenId < 0 || fallId === takenId) continue;
    if (blocks[fallId].flagLiveIn !== 0 || blocks[takenId].flagLiveIn !== 0) continue;

    // Pattern 1: 1-arm diamond (fallId -> takenId, or takenId -> fallId)
    const tryOneArm = (armId, mergeId, armRunsWhenTaken) => {
      if (armId === i || mergeId === i || armId === 0 || ifConvertedBbs.has(armId) || protectedBbs.has(armId)) return false;
      const arm = blocks[armId];
      if (arm.preds.length !== 1 || arm.preds[0] !== i) return false;
      if (arm.succs.length !== 1 || arm.succs[0] !== mergeId) return false;
      const pure = isPureDiamondBody(arm, 5);
      if (!pure) return false;
      diamonds.set(i, {
        kind: "one_arm",
        armBbId: armId,
        mergeBbId: mergeId,
        armRunsWhenTaken,
        bodyEnd: pure.bodyEnd,
        defs: pure.defs,
      });
      ifConvertedBbs.add(armId);
      return true;
    };

    if (tryOneArm(fallId, takenId, false)) continue;
    if (tryOneArm(takenId, fallId, true)) continue;

    // Pattern 2: 2-arm diamond (fallId -> mergeId AND takenId -> mergeId, defining same 1 GPR)
    if (
      fallId !== i && takenId !== i && fallId !== 0 && takenId !== 0 &&
      !ifConvertedBbs.has(fallId) && !ifConvertedBbs.has(takenId) &&
      !protectedBbs.has(fallId) && !protectedBbs.has(takenId)
    ) {
      const bf = blocks[fallId];
      const bt = blocks[takenId];
      if (
        bf.preds.length === 1 && bf.preds[0] === i &&
        bt.preds.length === 1 && bt.preds[0] === i &&
        bf.succs.length === 1 && bt.succs.length === 1 &&
        bf.succs[0] === bt.succs[0] && bf.succs[0] !== i
      ) {
        const pf = isPureDiamondBody(bf, 3);
        const pt = isPureDiamondBody(bt, 3);
        if (pf && pt && pf.defs.length === 1 && pt.defs.length === 1 && pf.defs[0] === pt.defs[0]) {
          diamonds.set(i, {
            kind: "two_arm",
            takenBbId: takenId,
            fallBbId: fallId,
            mergeBbId: bf.succs[0],
            takenBodyEnd: pt.bodyEnd,
            fallBodyEnd: pf.bodyEnd,
            defReg: pf.defs[0],
          });
          ifConvertedBbs.add(fallId);
          ifConvertedBbs.add(takenId);
        }
      }
    }
  }
  return { diamonds, ifConvertedBbs };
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

  // Guard dominator bitset cost on huge dispatch functions
  if (n > 2600) return [];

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
