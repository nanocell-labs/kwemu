// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//
// AArch64 (ARMv8.0-A + FP + AdvSIMD) Instruction Decoder for Whole-Function AOT Lifting.
// Decodes 32-bit instruction words directly from ELF .text into structured IR with:
//   - Exact register defs & uses (GPR x0..x30, sp, V/D/S/Q v0..v31)
//   - Exact per-bit NZCV flag defs & uses (N=1, Z=2, C=4, V=8)
//   - Exact control-flow targets & call/ret classification
//   - Exact memory access metadata (base, index, shift, imm, writeback, size, vec)

export const FLAG_N = 1;
export const FLAG_Z = 2;
export const FLAG_C = 4;
export const FLAG_V = 8;
export const FLAG_ALL = FLAG_N | FLAG_Z | FLAG_C | FLAG_V;

export const COND_NAMES = [
  "eq", "ne", "cs", "cc", "mi", "pl", "vs", "vc",
  "hi", "ls", "ge", "lt", "gt", "le", "al", "nv",
];

// Exact NZCV flag bits read by each ARM64 condition code
export function condFlagMask(cond) {
  switch (cond & 0xf) {
    case 0x0: case 0x1: return FLAG_Z;                 // EQ, NE
    case 0x2: case 0x3: return FLAG_C;                 // CS/HS, CC/LO
    case 0x4: case 0x5: return FLAG_N;                 // MI, PL
    case 0x6: case 0x7: return FLAG_V;                 // VS, VC
    case 0x8: case 0x9: return FLAG_C | FLAG_Z;        // HI, LS
    case 0xa: case 0xb: return FLAG_N | FLAG_V;        // GE, LT
    case 0xc: case 0xd: return FLAG_N | FLAG_Z | FLAG_V; // GT, LE
    default: return 0;                                 // AL, NV
  }
}

function sext(val, bits) {
  const mask = 1 << (bits - 1);
  return (val ^ mask) - mask;
}

function sextBig(val, bits) {
  const m = 1n << BigInt(bits - 1);
  return (BigInt(val) ^ m) - m;
}

// Decode ARM64 bitmask immediate (N, immr, imms) -> BigInt (64-bit unsigned)
export function decodeBitmaskImm(is64, N, immr, imms) {
  const combined = (N << 6) | (~imms & 0x3f);
  let len = 0;
  for (let i = 6; i >= 0; i--) {
    if ((combined >> i) & 1) {
      len = i;
      break;
    }
  }
  if (len < 1) return 0n;
  const esize = 1 << len;
  const levels = esize - 1;
  const S = imms & levels;
  const R = immr & levels;
  const welem = (1n << BigInt(S + 1)) - 1n;
  const rot = BigInt(R);
  const es = BigInt(esize);
  const emask = (1n << es) - 1n;
  const rotated = ((welem >> rot) | (welem << (es - rot))) & emask;
  let result = 0n;
  const totalBits = is64 ? 64 : 32;
  for (let off = 0; off < totalBits; off += esize) {
    result |= rotated << BigInt(off);
  }
  return result;
}

// Decode 8-bit ARM floating-point immediate to JS Number (f64)
export function decodeFpImm8(imm8) {
  const sign = (imm8 >> 7) & 1;
  const exp3 = (imm8 >> 4) & 7;
  const frac = imm8 & 0xf;
  const e = ((exp3 & 4) ? 0x3fc : 0x400) | (exp3 & 3);
  const bits = (BigInt(sign) << 63n) | (BigInt(e) << 52n) | (BigInt(frac) << 48n);
  const dv = new DataView(new ArrayBuffer(8));
  dv.setBigUint64(0, bits, true);
  return dv.getFloat64(0, true);
}

export function decodeInsn(word, pc) {
  const w = word >>> 0;
  const insn = {
    pc,
    word: w,
    op: "unknown",
    is64: true,
    rd: -1,
    rn: -1,
    rm: -1,
    ra: -1,
    rt: -1,
    rt2: -1,
    imm: 0,
    imm64: 0n,
    shift: 0,
    shiftType: 0, // 0=LSL, 1=LSR, 2=ASR, 3=ROR
    extType: -1,  // 0..7 UXTB..SXTX
    cond: -1,
    target: -1,
    setsFlags: 0,
    readsFlags: 0,
    flow: "seq",  // seq | b | bcond | cbz | tbz | bl | blr | br | ret | svc
    mem: null,    // { isLoad, isStore, size, isPair, isVec, isSigned, mode, imm, idxReg, idxShift, extType }
    vec: null,    // { elemBits, lanes, isFP, lane }
  };

  const op0 = (w >>> 25) & 0xf;

  // ---- 1. Data Processing -- Immediate (op0 = 100x) ----
  if ((op0 & 0xe) === 0b1000) {
    const op0_dp = (w >>> 23) & 0x7;
    if (op0_dp === 0b000 || op0_dp === 0b001) {
      // PC-rel addressing: ADR / ADRP
      const isAdrp = (w >>> 31) & 1;
      const immlo = (w >>> 29) & 3;
      const immhi = (w >>> 5) & 0x7ffff;
      const rd = w & 31;
      const simm = sext((immhi << 2) | immlo, 21);
      insn.op = isAdrp ? "adrp" : "adr";
      insn.rd = rd;
      insn.imm = isAdrp ? (Math.floor(pc / 4096) * 4096 + simm * 4096) : (pc + simm);
      return insn;
    }
    if (op0_dp === 0b010) {
      // Add/subtract (immediate)
      const sf = (w >>> 31) & 1;
      const isSub = (w >>> 30) & 1;
      const S = (w >>> 29) & 1;
      const sh = (w >>> 22) & 1;
      const imm12 = ((w >>> 10) & 0xfff) << (sh ? 12 : 0);
      const rn = (w >>> 5) & 31;
      const rd = w & 31;
      insn.is64 = sf === 1;
      insn.op = isSub ? (S ? "subs_imm" : "sub_imm") : (S ? "adds_imm" : "add_imm");
      insn.rd = rd; // NOTE: when S=0, rd=31 is SP; when S=1, rd=31 is XZR (CMP/CMN)
      insn.rn = rn; // rn=31 is SP
      insn.imm = imm12;
      if (S) insn.setsFlags = FLAG_ALL;
      return insn;
    }
    if (op0_dp === 0b100) {
      // Logical (immediate): AND, ORR, EOR, ANDS
      const sf = (w >>> 31) & 1;
      const opc = (w >>> 29) & 3;
      const N = (w >>> 22) & 1;
      const immr = (w >>> 16) & 0x3f;
      const imms = (w >>> 10) & 0x3f;
      const rn = (w >>> 5) & 31;
      const rd = w & 31;
      insn.is64 = sf === 1;
      insn.op = ["and_imm", "orr_imm", "eor_imm", "ands_imm"][opc];
      insn.rd = rd;
      insn.rn = rn;
      insn.imm64 = decodeBitmaskImm(insn.is64, N, immr, imms);
      insn.imm = Number(insn.imm64 & 0xffffffffn);
      if (opc === 3) insn.setsFlags = FLAG_ALL;
      return insn;
    }
    if (op0_dp === 0b101) {
      // Move wide (immediate): MOVN, MOVZ, MOVK
      const sf = (w >>> 31) & 1;
      const opc = (w >>> 29) & 3;
      const hw = (w >>> 21) & 3;
      const imm16 = (w >>> 5) & 0xffff;
      const rd = w & 31;
      insn.is64 = sf === 1;
      insn.op = opc === 0 ? "movn" : opc === 2 ? "movz" : opc === 3 ? "movk" : "unknown";
      insn.rd = rd;
      insn.imm = imm16;
      insn.shift = hw * 16;
      return insn;
    }
    if (op0_dp === 0b110) {
      // Bitfield: SBFM, BFM, UBFM
      const sf = (w >>> 31) & 1;
      const opc = (w >>> 29) & 3;
      const immr = (w >>> 16) & 0x3f;
      const imms = (w >>> 10) & 0x3f;
      const rn = (w >>> 5) & 31;
      const rd = w & 31;
      insn.is64 = sf === 1;
      insn.op = opc === 0 ? "sbfm" : opc === 1 ? "bfm" : opc === 2 ? "ubfm" : "unknown";
      insn.rd = rd;
      insn.rn = rn;
      insn.imm = immr;
      insn.shift = imms;
      return insn;
    }
    if (op0_dp === 0b111) {
      // Extract: EXTR
      const sf = (w >>> 31) & 1;
      const rm = (w >>> 16) & 31;
      const imms = (w >>> 10) & 0x3f;
      const rn = (w >>> 5) & 31;
      const rd = w & 31;
      insn.is64 = sf === 1;
      insn.op = "extr";
      insn.rd = rd;
      insn.rn = rn;
      insn.rm = rm;
      insn.imm = imms;
      return insn;
    }
    return insn;
  }

  // ---- 2. Branches, Exception Generating, System (op0 = 101x) ----
  if ((op0 & 0xe) === 0b1010) {
    const top6 = w >>> 26;
    if (top6 === 0b000101 || top6 === 0b100101) {
      // B / BL imm26
      const isBL = (w >>> 31) & 1;
      const imm26 = sext(w & 0x03ffffff, 26);
      insn.op = isBL ? "bl" : "b";
      insn.flow = isBL ? "bl" : "b";
      insn.target = pc + imm26 * 4;
      return insn;
    }
    if ((w >>> 24) === 0b01010100 && ((w >>> 4) & 1) === 0) {
      // B.cond
      const imm19 = sext((w >>> 5) & 0x7ffff, 19);
      const cond = w & 0xf;
      insn.op = "bcond";
      insn.flow = "bcond";
      insn.cond = cond;
      insn.target = pc + imm19 * 4;
      insn.readsFlags = condFlagMask(cond);
      return insn;
    }
    if (((w >>> 25) & 0x3f) === 0b011010) {
      // CBZ / CBNZ
      const sf = (w >>> 31) & 1;
      const isNz = (w >>> 24) & 1;
      const imm19 = sext((w >>> 5) & 0x7ffff, 19);
      const rt = w & 31;
      insn.is64 = sf === 1;
      insn.op = isNz ? "cbnz" : "cbz";
      insn.flow = "cbz";
      insn.rt = rt;
      insn.target = pc + imm19 * 4;
      return insn;
    }
    if (((w >>> 25) & 0x3f) === 0b011011) {
      // TBZ / TBNZ
      const b5 = (w >>> 31) & 1;
      const isNz = (w >>> 24) & 1;
      const b40 = (w >>> 19) & 0x1f;
      const imm14 = sext((w >>> 5) & 0x3fff, 14);
      const rt = w & 31;
      insn.is64 = b5 === 1;
      insn.op = isNz ? "tbnz" : "tbz";
      insn.flow = "tbz";
      insn.rt = rt;
      insn.imm = (b5 << 5) | b40;
      insn.target = pc + imm14 * 4;
      return insn;
    }
    if ((w >>> 25) === 0b1101011) {
      // Unconditional branch (register): BR, BLR, RET
      const opc = (w >>> 21) & 0xf;
      const rn = (w >>> 5) & 31;
      if (opc === 0) {
        insn.op = "br";
        insn.flow = "br";
        insn.rn = rn;
      } else if (opc === 1) {
        insn.op = "blr";
        insn.flow = "blr";
        insn.rn = rn;
      } else if (opc === 2) {
        insn.op = "ret";
        insn.flow = "ret";
        insn.rn = rn;
      }
      return insn;
    }
    if ((w >>> 24) === 0b11010100) {
      const opc = (w >>> 21) & 7;
      const ll = w & 3;
      if (opc === 0 && ll === 1) {
        insn.op = "svc";
        insn.flow = "svc";
        insn.imm = (w >>> 5) & 0xffff;
      } else {
        insn.op = "brk";
      }
      return insn;
    }
    if ((w >>> 22) === 0b1101010100) {
      // System / hints / barriers / MRS / MSR
      // All hint space (NOP, YIELD, WFE, WFI, SEV, SEVL, BTI, PAC hints, CSDB) & barriers (CLREX, DSB, DMB, ISB)
      const sysTop = (w & 0xfffff000) >>> 0;
      if (((w & 0xfffff0ff) >>> 0) === 0xd503305f) {
        insn.op = "clrex";
      } else if (sysTop === 0xd5032000 || sysTop === 0xd5033000) {
        insn.op = "nop";
      } else if ((w >>> 20) === 0xd53) {
        insn.op = "mrs";
        insn.rd = w & 31;
        insn.imm = (w >>> 5) & 0x7fff;
        if (insn.imm === 0x5a10) insn.readsFlags = FLAG_ALL; // MRS NZCV (op0=3,op1=3,CRn=4,CRm=2,op2=0 -> 15-bit 0x5a10)
      } else if ((w >>> 20) === 0xd51) {
        insn.op = "msr";
        insn.rt = w & 31;
        insn.imm = (w >>> 5) & 0x7fff;
        if (insn.imm === 0x5a10) insn.setsFlags = FLAG_ALL; // MSR NZCV
      } else {
        insn.op = "sys";
      }
      return insn;
    }
    return insn;
  }

  // ---- 3. Loads and Stores (op0 = x1x0) ----
  if ((op0 & 0x5) === 0b0100) {
    const op0_ls = (w >>> 28) & 0xf;
    const op1_ls = (w >>> 26) & 1; // V bit (1 = SIMD/FP)
    const op2_ls = (w >>> 23) & 3;
    const op3_ls = (w >>> 16) & 0x3f;
    const op4_ls = (w >>> 10) & 3;

    // Advanced SIMD load/store multiple structures: LD1/ST1 (1..4 regs), LD2/ST2, LD4/ST4
    // 0 Q 001100 post L 0 Rm opcode size Rn Rt
    if (((w >>> 31) & 1) === 0 && ((w >>> 24) & 0x3f) === 0b001100 && ((w >>> 21) & 1) === 0) {
      const Q = (w >>> 30) & 1;
      const post = (w >>> 23) & 1;
      const L = (w >>> 22) & 1;
      const rm = (w >>> 16) & 31;
      const opc = (w >>> 12) & 0xf;
      const size = (w >>> 10) & 3;
      const rn = (w >>> 5) & 31;
      const rt = w & 31;
      const ld1NregsMap = { 0b0111: 1, 0b1010: 2, 0b0110: 3, 0b0010: 4 };
      const ld1Nregs = ld1NregsMap[opc];
      if (ld1Nregs) {
        const regBytes = Q === 1 ? 16 : 8;
        const totalSize = ld1Nregs * regBytes;
        insn.op = L ? "simd_ld1_multi" : "simd_st1_multi";
        insn.rn = rn;
        insn.rt = rt;
        insn.rm = post ? rm : -1;
        insn.vec = { Q, nregs: ld1Nregs, regBytes };
        insn.mem = {
          isLoad: L === 1, isStore: L === 0, size: regBytes, totalSize,
          isPair: false, isVec: true, isSigned: false,
          mode: post ? (rm === 31 ? "post" : "post_reg") : "uimm",
          imm: post && rm === 31 ? totalSize : 0,
          idxReg: post && rm !== 31 ? rm : -1, idxShift: 0, extType: -1,
        };
        return insn;
      }
      if ((opc === 0b1000 || opc === 0b0000) && (Q === 1 || size < 3)) {
        // LD2/ST2 (opc=0b1000, nregs=2) and LD4/ST4 (opc=0b0000, nregs=4)
        const nregs = opc === 0b1000 ? 2 : 4;
        const regBytes = Q === 1 ? 16 : 8;
        const totalSize = nregs * regBytes;
        insn.op = opc === 0b1000 ? (L ? "simd_ld2" : "simd_st2") : (L ? "simd_ld4" : "simd_st4");
        insn.rn = rn;
        insn.rt = rt;
        insn.rm = post ? rm : -1;
        insn.vec = { Q, nregs, regBytes, elemBytes: 1 << size, size };
        insn.mem = {
          isLoad: L === 1, isStore: L === 0, size: regBytes, totalSize,
          isPair: false, isVec: true, isSigned: false,
          mode: post ? (rm === 31 ? "post" : "post_reg") : "uimm",
          imm: post && rm === 31 ? totalSize : 0,
          idxReg: post && rm !== 31 ? rm : -1, idxShift: 0, extType: -1,
        };
        return insn;
      }
    }

    // Advanced SIMD load/store single structure & LD1R (0 Q 001101 post L 0 Rm opcode S size Rn Rt)
    if (((w >>> 31) & 1) === 0 && ((w >>> 24) & 0x3f) === 0b001101 && ((w >>> 21) & 1) === 0) {
      const Q = (w >>> 30) & 1;
      const post = (w >>> 23) & 1;
      const L = (w >>> 22) & 1;
      const rm = (w >>> 16) & 31;
      const opc = (w >>> 13) & 7;
      const S = (w >>> 12) & 1;
      const size = (w >>> 10) & 3;
      const rn = (w >>> 5) & 31;
      const rt = w & 31;
      // LD1R: L=1, opc=0b110, S=0
      if (L === 1 && opc === 0b110 && S === 0) {
        const eb = 1 << size;
        insn.op = "simd_ld1r";
        insn.rn = rn;
        insn.rt = rt;
        insn.rm = post ? rm : -1;
        insn.vec = { Q, elemBytes: eb };
        insn.mem = {
          isLoad: true, isStore: false, size: eb, totalSize: eb,
          isPair: false, isVec: true, isSigned: false,
          mode: post ? (rm === 31 ? "post" : "post_reg") : "uimm",
          imm: post && rm === 31 ? eb : 0,
          idxReg: post && rm !== 31 ? rm : -1, idxShift: 0, extType: -1,
        };
        return insn;
      }
      // Single-lane LD1/ST1: opc=0b000 (8b), opc=0b010 & (size&1)==0 (16b), opc=0b100 & size==0 (32b), opc=0b100 & size==1 & S==0 (64b)
      let eb = 0, lane = 0;
      if (opc === 0b000) { eb = 1; lane = (Q << 3) | (S << 2) | size; }
      else if (opc === 0b010 && (size & 1) === 0) { eb = 2; lane = (Q << 2) | (S << 1) | (size >> 1); }
      else if (opc === 0b100 && size === 0) { eb = 4; lane = (Q << 1) | S; }
      else if (opc === 0b100 && size === 1 && S === 0) { eb = 8; lane = Q; }
      if (eb > 0) {
        insn.op = L ? "simd_ld1_lane" : "simd_st1_lane";
        insn.rn = rn;
        insn.rt = rt;
        insn.rm = post ? rm : -1;
        insn.vec = { Q: 1, elemBytes: eb, lane };
        insn.mem = {
          isLoad: L === 1, isStore: L === 0, size: eb, totalSize: eb,
          isPair: false, isVec: true, isSigned: false,
          mode: post ? (rm === 31 ? "post" : "post_reg") : "uimm",
          imm: post && rm === 31 ? eb : 0,
          idxReg: post && rm !== 31 ? rm : -1, idxShift: 0, extType: -1,
        };
        return insn;
      }
    }

    // Load/store register pair (LDP/STP/LDNP/STNP):
    // bits [31:30] = opc, [29:27] = 101, [26] = V, [25:23] = mode (0xx), [22] = L
    if (((w >>> 27) & 0x7) === 0b101 && ((w >>> 25) & 1) === 0) {
      const opc = (w >>> 30) & 3;
      const V = (w >>> 26) & 1;
      const modeBits = (w >>> 23) & 3; // 0=no-alloc, 1=post, 2=signed-off, 3=pre
      const L = (w >>> 22) & 1;
      const imm7 = sext((w >>> 15) & 0x7f, 7);
      const rt2 = (w >>> 10) & 31;
      const rn = (w >>> 5) & 31;
      const rt = w & 31;
      let scale = 2;
      let isSigned = false;
      if (V === 0) {
        scale = opc === 2 ? 3 : 2;
        isSigned = opc === 1 && L === 1;
      } else {
        scale = opc + 2; // 0->4(S), 1->8(D), 2->16(Q)
      }
      const elemSize = 1 << scale;
      const mode = modeBits === 1 ? "post" : modeBits === 3 ? "pre" : "off";
      insn.is64 = scale >= 3;
      insn.op = L ? (V ? "ldp_v" : isSigned ? "ldpsw" : "ldp") : (V ? "stp_v" : "stp");
      insn.rt = rt;
      insn.rt2 = rt2;
      insn.rn = rn;
      insn.imm = imm7 * elemSize;
      insn.mem = {
        isLoad: L === 1,
        isStore: L === 0,
        size: elemSize,
        totalSize: elemSize * 2,
        isPair: true,
        isVec: V === 1,
        isSigned,
        mode,
        imm: imm7 * elemSize,
        idxReg: -1,
        idxShift: 0,
        extType: -1,
      };
      return insn;
    }

    // Load/store register (all modes: unsigned imm, pre/post imm, unscaled, reg offset):
    // bits [29:27] = size(2) 111, bit 26 = V, bits [25:24] = 00 or 01
    if (((w >>> 27) & 0x7) === 0b111 || (((w >>> 27) & 0x7) === 0b011 && false)) {
      // Actually bits [29:27] is size[1:0] + 1? No: bits [31:30] = size, [29:27] = 111, [26] = V, [25:24] = 0x
    }
    if (((w >>> 27) & 0x7) === 0b111 && ((w >>> 25) & 1) === 0) {
      const sizeBits = (w >>> 30) & 3;
      const V = (w >>> 26) & 1;
      const isUnsignedImm = (w >>> 24) & 1;
      const opc = (w >>> 22) & 3;
      const rn = (w >>> 5) & 31;
      const rt = w & 31;

      const bit21 = (w >>> 21) & 1;

      // PRFM (prefetch memory): V=0, size=3, opc=2 -> architectural NOP hint
      if (V === 0 && sizeBits === 3 && opc === 2) {
        insn.op = "nop";
        return insn;
      }

      // RCpc LDAPR: V=0, isUnsignedImm=0, opc=2 (or 0? actually bits[23:21]=101, bits[20:10]=00000110000)
      if (V === 0 && isUnsignedImm === 0 && opc === 2 && bit21 === 1 && ((w >>> 10) & 0x7ff) === 0b00000_1100_00) {
        const memSize = 1 << sizeBits;
        insn.op = "ldar";
        insn.is64 = sizeBits === 3;
        insn.rt = rt;
        insn.rn = rn;
        insn.mem = {
          isLoad: true, isStore: false, size: memSize, totalSize: memSize,
          isPair: false, isVec: false, isSigned: false, mode: "uimm",
          imm: 0, idxReg: -1, idxShift: 0, extType: -1,
        };
        return insn;
      }

      // LSE Atomics (LDADD/LDCLR/LDEOR/LDSET/LDSMAX/LDSMIN/LDUMAX/LDUMIN/SWP):
      // size 111 0 00 A R 1 Rs o3 opc 00 Rn Rt
      if (V === 0 && isUnsignedImm === 0 && bit21 === 1 && op4_ls === 0b00) {
        const rs = (w >>> 16) & 31;
        const o3 = (w >>> 15) & 1;
        const aopc = (w >>> 12) & 7;
        const memSize = 1 << sizeBits;
        const atomOps = ["ldadd", "ldclr", "ldeor", "ldset", "ldsmax", "ldsmin", "ldumax", "ldumin"];
        if (o3 === 0) {
          insn.op = atomOps[aopc];
        } else if (o3 === 1 && aopc === 0) {
          insn.op = "swp";
        } else {
          return insn;
        }
        insn.is64 = sizeBits === 3;
        insn.rn = rn;
        insn.rt = rt;
        insn.rm = rs;
        insn.mem = {
          isLoad: true, isStore: true, size: memSize, totalSize: memSize,
          isPair: false, isVec: false, isSigned: false, mode: "atomic",
          imm: 0, idxReg: -1, idxShift: 0, extType: -1,
        };
        return insn;
      }

      let scale = sizeBits;
      let isLoad = false;
      let isSigned = false;
      let is64Dst = false;
      if (V === 0) {
        if (opc === 0) { isLoad = false; }
        else if (opc === 1) { isLoad = true; is64Dst = sizeBits === 3; }
        else if (opc === 2) { isLoad = true; isSigned = true; is64Dst = true; }
        else if (opc === 3) { isLoad = true; isSigned = true; is64Dst = false; }
      } else {
        // SIMD/FP: opc bit 1 gives bit 2 of scale (size=0, opc=2/3 -> 16-byte Q!)
        scale = ((opc & 2) << 1) | sizeBits; // 0=B(1),1=H(2),2=S(4),3=D(8),4=Q(16)
        isLoad = (opc & 1) === 1;
        is64Dst = scale >= 3;
      }
      const memSize = 1 << scale;
      insn.is64 = is64Dst;
      insn.rt = rt;
      insn.rn = rn;

      if (isUnsignedImm) {
        const imm12 = (w >>> 10) & 0xfff;
        const off = imm12 << scale;
        insn.op = isLoad ? (V ? "ldr_v_uimm" : "ldr_uimm") : (V ? "str_v_uimm" : "str_uimm");
        insn.imm = off;
        insn.mem = {
          isLoad, isStore: !isLoad, size: memSize, totalSize: memSize,
          isPair: false, isVec: V === 1, isSigned, mode: "uimm",
          imm: off, idxReg: -1, idxShift: 0, extType: -1,
        };
        return insn;
      }

      if (bit21 === 1 && op4_ls === 0b10) {
        // Register offset: LDR/STR Rt, [Rn, Rm, ext #shift]
        const rm = (w >>> 16) & 31;
        const option = (w >>> 13) & 7;
        const S = (w >>> 12) & 1;
        const idxShift = S ? scale : 0;
        insn.op = isLoad ? (V ? "ldr_v_reg" : "ldr_reg") : (V ? "str_v_reg" : "str_reg");
        insn.rm = rm;
        insn.extType = option;
        insn.shift = idxShift;
        insn.mem = {
          isLoad, isStore: !isLoad, size: memSize, totalSize: memSize,
          isPair: false, isVec: V === 1, isSigned, mode: "reg",
          imm: 0, idxReg: rm, idxShift, extType: option,
        };
        return insn;
      }

      if (bit21 === 0) {
        const imm9 = sext((w >>> 12) & 0x1ff, 9);
        const modeBits = op4_ls; // 0=unscaled, 1=post, 3=pre
        const mode = modeBits === 1 ? "post" : modeBits === 3 ? "pre" : "unscaled";
        insn.op = isLoad ? (V ? "ldr_v_imm" : "ldr_imm") : (V ? "str_v_imm" : "str_imm");
        insn.imm = imm9;
        insn.mem = {
          isLoad, isStore: !isLoad, size: memSize, totalSize: memSize,
          isPair: false, isVec: V === 1, isSigned, mode,
          imm: imm9, idxReg: -1, idxShift: 0, extType: -1,
        };
        return insn;
      }
    }

    // Load register (literal): bits [29:27] = 011, [25:24] = 00
    if (((w >>> 27) & 0x7) === 0b011 && ((w >>> 24) & 3) === 0) {
      const opc = (w >>> 30) & 3;
      const V = (w >>> 26) & 1;
      if (V === 0 && opc === 3) {
        // PRFM literal -> NOP
        insn.op = "nop";
        return insn;
      }
      const imm19 = sext((w >>> 5) & 0x7ffff, 19);
      const rt = w & 31;
      const memSize = V ? (4 << opc) : (opc === 1 ? 8 : 4); // opc=0: W(4), opc=1: X(8), opc=2: SW(4)
      insn.op = V ? "ldr_v_lit" : "ldr_lit";
      insn.rt = rt;
      insn.is64 = V ? (memSize >= 8) : (opc !== 0);
      insn.imm = pc + imm19 * 4;
      insn.mem = {
        isLoad: true, isStore: false, size: memSize, totalSize: memSize,
        isPair: false, isVec: V === 1, isSigned: !V && opc === 2,
        mode: "lit", imm: pc + imm19 * 4, idxReg: -1, idxShift: 0, extType: -1,
      };
      return insn;
    }

    // Load/store exclusive, acquire/release, and CAS: bits [29:24] = 001000
    if (((w >>> 24) & 0x3f) === 0b001000) {
      const sizeBits = (w >>> 30) & 3;
      const o2 = (w >>> 23) & 1;
      const L = (w >>> 22) & 1;
      const o1 = (w >>> 21) & 1;
      const rs = (w >>> 16) & 31;
      const rt2 = (w >>> 10) & 31;
      const rn = (w >>> 5) & 31;
      const rt = w & 31;
      const memSize = 1 << sizeBits;
      insn.rn = rn;
      insn.rt = rt;
      insn.is64 = sizeBits === 3;
      if (o2 === 1 && o1 === 1 && rt2 === 31) {
        // CAS / CASA / CASL / CASAL
        insn.op = "cas";
        insn.rm = rs;
        insn.mem = {
          isLoad: true, isStore: true, size: memSize, totalSize: memSize,
          isPair: false, isVec: false, isSigned: false, mode: "atomic",
          imm: 0, idxReg: -1, idxShift: 0, extType: -1,
        };
        return insn;
      }
      if (o2 === 1 && o1 === 0) {
        // LDAR / LDLAR / STLR / STLLR (ordered load/store, no status reg!)
        insn.op = L ? "ldar" : "stlr";
        insn.mem = {
          isLoad: L === 1, isStore: L === 0, size: memSize, totalSize: memSize,
          isPair: false, isVec: false, isSigned: false, mode: "uimm",
          imm: 0, idxReg: -1, idxShift: 0, extType: -1,
        };
        return insn;
      }
      if (o2 === 0 && o1 === 0) {
        // LDXR / LDAXR / STXR / STLXR
        insn.op = L ? "ldxr" : "stxr";
        insn.rm = L ? -1 : rs;
        insn.mem = {
          isLoad: L === 1, isStore: L === 0, size: memSize, totalSize: memSize,
          isPair: false, isVec: false, isSigned: false, mode: "excl",
          imm: 0, idxReg: -1, idxShift: 0, extType: -1,
        };
        return insn;
      }
      if (o2 === 0 && o1 === 1 && (sizeBits === 2 || sizeBits === 3)) {
        // LDXP / LDAXP / STXP / STLXP
        insn.op = L ? "ldxp" : "stxp";
        insn.rt2 = rt2;
        insn.rm = L ? -1 : rs;
        insn.mem = {
          isLoad: L === 1, isStore: L === 0, size: memSize, totalSize: memSize * 2,
          isPair: true, isVec: false, isSigned: false, mode: "excl",
          imm: 0, idxReg: -1, idxShift: 0, extType: -1,
        };
        return insn;
      }
    }
    return insn;
  }

  // ---- 4. Data Processing -- Register (op0 = x101) ----
  if ((op0 & 0x7) === 0b101) {
    const sf = (w >>> 31) & 1;
    const op0_r = (w >>> 30) & 1;
    const op1_r = (w >>> 28) & 1;
    const op2_r = (w >>> 21) & 0xf;
    insn.is64 = sf === 1;

    if (op1_r === 0 && (op2_r & 0x8) === 0) {
      // Logical (shifted register)
      const opc = (w >>> 29) & 3;
      const shiftType = (w >>> 22) & 3;
      const N = (w >>> 21) & 1;
      const rm = (w >>> 16) & 31;
      const imm6 = (w >>> 10) & 0x3f;
      const rn = (w >>> 5) & 31;
      const rd = w & 31;
      const ops = [
        ["and_reg", "bic_reg"],
        ["orr_reg", "orn_reg"],
        ["eor_reg", "eon_reg"],
        ["ands_reg", "bics_reg"],
      ];
      insn.op = ops[opc][N];
      insn.rd = rd;
      insn.rn = rn;
      insn.rm = rm;
      insn.shiftType = shiftType;
      insn.shift = imm6;
      if (opc === 3) insn.setsFlags = FLAG_ALL;
      return insn;
    }

    if (op1_r === 0 && (op2_r & 0x9) === 0x8) {
      // Add/subtract (shifted register)
      const isSub = (w >>> 30) & 1;
      const S = (w >>> 29) & 1;
      const shiftType = (w >>> 22) & 3;
      const rm = (w >>> 16) & 31;
      const imm6 = (w >>> 10) & 0x3f;
      const rn = (w >>> 5) & 31;
      const rd = w & 31;
      insn.op = isSub ? (S ? "subs_reg" : "sub_reg") : (S ? "adds_reg" : "add_reg");
      insn.rd = rd;
      insn.rn = rn;
      insn.rm = rm;
      insn.shiftType = shiftType;
      insn.shift = imm6;
      if (S) insn.setsFlags = FLAG_ALL;
      return insn;
    }

    if (op1_r === 0 && (op2_r & 0x9) === 0x9) {
      // Add/subtract (extended register)
      const isSub = (w >>> 30) & 1;
      const S = (w >>> 29) & 1;
      const rm = (w >>> 16) & 31;
      const option = (w >>> 13) & 7;
      const imm3 = (w >>> 10) & 7;
      const rn = (w >>> 5) & 31;
      const rd = w & 31;
      insn.op = isSub ? (S ? "subs_ext" : "sub_ext") : (S ? "adds_ext" : "add_ext");
      insn.rd = rd;
      insn.rn = rn;
      insn.rm = rm;
      insn.extType = option;
      insn.shift = imm3;
      if (S) insn.setsFlags = FLAG_ALL;
      return insn;
    }

    if (op1_r === 1 && op2_r === 0b0000) {
      // Add/subtract (with carry): ADC, ADCS, SBC, SBCS
      const isSub = (w >>> 30) & 1;
      const S = (w >>> 29) & 1;
      const rm = (w >>> 16) & 31;
      const rn = (w >>> 5) & 31;
      const rd = w & 31;
      insn.op = isSub ? (S ? "sbcs" : "sbc") : (S ? "adcs" : "adc");
      insn.rd = rd;
      insn.rn = rn;
      insn.rm = rm;
      insn.readsFlags = FLAG_C;
      if (S) insn.setsFlags = FLAG_ALL;
      return insn;
    }

    if (op1_r === 1 && op2_r === 0b0010) {
      // Conditional compare (register / immediate): CCMN, CCMP
      const isSub = (w >>> 30) & 1;
      const isImm = (w >>> 11) & 1;
      const rm = (w >>> 16) & 31;
      const cond = (w >>> 12) & 0xf;
      const rn = (w >>> 5) & 31;
      const nzcv = w & 0xf;
      insn.op = isSub ? (isImm ? "ccmp_imm" : "ccmp_reg") : (isImm ? "ccmn_imm" : "ccmn_reg");
      insn.rn = rn;
      if (isImm) insn.imm = rm; else insn.rm = rm;
      insn.cond = cond;
      insn.shift = nzcv;
      insn.readsFlags = condFlagMask(cond);
      insn.setsFlags = FLAG_ALL;
      return insn;
    }

    if (op1_r === 1 && op2_r === 0b0100) {
      // Conditional select: CSEL, CSINC, CSINV, CSNEG
      const op_cs = (w >>> 30) & 1;
      const op2_cs = (w >>> 10) & 3;
      const rm = (w >>> 16) & 31;
      const cond = (w >>> 12) & 0xf;
      const rn = (w >>> 5) & 31;
      const rd = w & 31;
      const ops = [
        ["csel", "csinc"],
        ["csinv", "csneg"],
      ];
      insn.op = ops[op_cs][op2_cs & 1] ?? "csel";
      insn.rd = rd;
      insn.rn = rn;
      insn.rm = rm;
      insn.cond = cond;
      insn.readsFlags = condFlagMask(cond);
      return insn;
    }

    if (op1_r === 1 && op2_r === 0b0110) {
      const S = (w >>> 29) & 1;
      if (op0_r === 0 && S === 0) {
        // Data-processing (2 source): UDIV, SDIV, LSLV, LSRV, ASRV, RORV
        const rm = (w >>> 16) & 31;
        const opcode = (w >>> 10) & 0x3f;
        const rn = (w >>> 5) & 31;
        const rd = w & 31;
        const map = {
          0b000010: "udiv",
          0b000011: "sdiv",
          0b001000: "lslv",
          0b001001: "lsrv",
          0b001010: "asrv",
          0b001011: "rorv",
        };
        insn.op = map[opcode] || "dp2src";
        insn.rd = rd;
        insn.rn = rn;
        insn.rm = rm;
        return insn;
      }
      if (op0_r === 1 && S === 0) {
        // Data-processing (1 source): RBIT, REV16, REV32, REV, CLZ, CLS
        const opcode = (w >>> 10) & 0x3f;
        const rn = (w >>> 5) & 31;
        const rd = w & 31;
        const map = {
          0b000000: "rbit",
          0b000001: "rev16",
          0b000010: "rev32",
          0b000011: "rev",
          0b000100: "clz",
          0b000101: "cls",
        };
        insn.op = map[opcode] || "dp1src";
        insn.rd = rd;
        insn.rn = rn;
        return insn;
      }
    }

    if (op1_r === 1 && (op2_r & 0x8) === 0x8) {
      // Data-processing (3 source): MADD, MSUB, SMADDL, SMSUBL, SMULH, UMADDL, UMSUBL, UMULH
      const op31 = (w >>> 21) & 7;
      const o0 = (w >>> 15) & 1;
      const rm = (w >>> 16) & 31;
      const ra = (w >>> 10) & 31;
      const rn = (w >>> 5) & 31;
      const rd = w & 31;
      const names = {
        "0_0": "madd",
        "0_1": "msub",
        "1_0": "smaddl",
        "1_1": "smsubl",
        "2_0": "smulh",
        "5_0": "umaddl",
        "5_1": "umsubl",
        "6_0": "umulh",
      };
      insn.op = names[`${op31}_${o0}`] || "dp3src";
      insn.rd = rd;
      insn.rn = rn;
      insn.rm = rm;
      insn.ra = ra;
      return insn;
    }
    return insn;
  }

  // ---- 5. Data Processing -- Scalar Floating-Point & Advanced SIMD (op0 = x111) ----
  if ((op0 & 0x7) === 0b111) {
    // Scalar FP data processing: bit 28 = 0, bit 24 = 1 -> bits [28:24] = 01111?
    // Actually:
    //   FP 1-src / 2-src / cmp / imm / cvt: bits [28:24] = 11110, bit 31 = M(0), bit 30 = 0
    //   FP 3-src (FMADD/FMSUB/FNMADD/FNMSUB): bits [28:24] = 11111
    const bit28 = (w >>> 28) & 1;
    const bit24 = (w >>> 24) & 1;
    const ftype = (w >>> 22) & 3; // 0=f32, 1=f64

    // Scalar FP 3-source: FMADD, FMSUB, FNMADD, FNMSUB (bits [31:24] = 00011111)
    if ((w >>> 24) === 0b00011111 && (ftype === 0 || ftype === 1)) {
      const o1 = (w >>> 21) & 1;
      const rm = (w >>> 16) & 31;
      const o0 = (w >>> 15) & 1;
      const ra = (w >>> 10) & 31;
      const rn = (w >>> 5) & 31;
      const rd = w & 31;
      const ops = ["fmadd", "fmsub", "fnmadd", "fnmsub"];
      insn.op = ops[(o1 << 1) | o0];
      insn.is64 = ftype === 1;
      insn.rd = rd;
      insn.rn = rn;
      insn.rm = rm;
      insn.ra = ra;
      return insn;
    }

    // Scalar FP (bits [28:24] = 11110)
    if (((w >>> 24) & 0x1f) === 0b11110 && (ftype === 0 || ftype === 1 || ftype === 2)) {
      const sf = (w >>> 31) & 1;
      const S = (w >>> 29) & 1;
      const bit21 = (w >>> 21) & 1;
      const rd = w & 31;
      const rn = (w >>> 5) & 31;
      const rm = (w >>> 16) & 31;
      insn.is64 = ftype === 1;

      if (S === 0 && bit21 === 0 && ((w >>> 30) & 1) === 0 && (ftype === 0 || ftype === 1)) {
        // Floating-point fixed-point conversion: SCVTF / UCVTF / FCVTZS / FCVTZU with #fbits
        // sf 0 0 11110 ftype 0 rmode(2) opcode(3) scale(6) Rn Rd
        const rmode = (w >>> 19) & 3;
        const opcode = (w >>> 16) & 7;
        const scale = (w >>> 10) & 0x3f;
        const fbits = 64 - scale;
        insn.rd = rd;
        insn.rn = rn;
        insn.imm = sf;
        insn.shift = fbits;
        if (rmode === 0 && opcode === 2) { insn.op = "scvtf_fix"; return insn; }
        if (rmode === 0 && opcode === 3) { insn.op = "ucvtf_fix"; return insn; }
        if (rmode === 3 && opcode === 0) { insn.op = "fcvtzs_fix"; return insn; }
        if (rmode === 3 && opcode === 1) { insn.op = "fcvtzu_fix"; return insn; }
      }

      if (S === 0 && bit21 === 1) {
        const low10 = (w >>> 10) & 0x3f;
        // FP-integer conversion & FMOV GPR<->FP: bits [15:10] = 000000
        if (low10 === 0 && ((w >>> 30) & 1) === 0 && (ftype === 0 || ftype === 1)) {
          const rmode = (w >>> 19) & 3;
          const opcode = (w >>> 16) & 7;
          insn.rd = rd;
          insn.rn = rn;
          if (rmode === 0 && opcode === 0) { insn.op = "fcvtns"; insn.imm = sf; return insn; }
          if (rmode === 0 && opcode === 1) { insn.op = "fcvtnu"; insn.imm = sf; return insn; }
          if (rmode === 0 && opcode === 2) { insn.op = "scvtf"; insn.imm = sf; return insn; }
          if (rmode === 0 && opcode === 3) { insn.op = "ucvtf"; insn.imm = sf; return insn; }
          if (rmode === 0 && opcode === 4) { insn.op = "fcvtas"; insn.imm = sf; return insn; }
          if (rmode === 0 && opcode === 5) { insn.op = "fcvtau"; insn.imm = sf; return insn; }
          if (rmode === 1 && opcode === 0) { insn.op = "fcvtps"; insn.imm = sf; return insn; }
          if (rmode === 1 && opcode === 1) { insn.op = "fcvtpu"; insn.imm = sf; return insn; }
          if (rmode === 2 && opcode === 0) { insn.op = "fcvtms"; insn.imm = sf; return insn; }
          if (rmode === 2 && opcode === 1) { insn.op = "fcvtmu"; insn.imm = sf; return insn; }
          if (rmode === 3 && opcode === 0) { insn.op = "fcvtzs"; insn.imm = sf; return insn; }
          if (rmode === 3 && opcode === 1) { insn.op = "fcvtzu"; insn.imm = sf; return insn; }
          if (rmode === 0 && opcode === 6) { insn.op = "fmov_to_gpr"; insn.imm = sf; return insn; }
          if (rmode === 0 && opcode === 7) { insn.op = "fmov_from_gpr"; insn.imm = sf; return insn; }
        }
        // FMOV top 64-bit lane of v128 (ftype=2, rmode=1, opcode=6/7)
        if (low10 === 0 && ((w >>> 30) & 1) === 0 && ftype === 2 && sf === 1) {
          const rmode = (w >>> 19) & 3;
          const opcode = (w >>> 16) & 7;
          if (rmode === 1 && opcode === 6) { insn.op = "fmov_top_to_gpr"; insn.rd = rd; insn.rn = rn; insn.is64 = true; return insn; }
          if (rmode === 1 && opcode === 7) { insn.op = "fmov_top_from_gpr"; insn.rd = rd; insn.rn = rn; insn.is64 = true; return insn; }
        }
        if (ftype === 0 || ftype === 1) {
          // FP 2-source: bits [11:10] = 10
          if ((w & 0xc00) === 0x800 && ((w >>> 30) & 3) === 0) {
            const opcode = (w >>> 12) & 0xf;
            const map = {
              0: "fmul", 1: "fdiv", 2: "fadd", 3: "fsub",
              4: "fmax", 5: "fmin", 6: "fmaxnm", 7: "fminnm", 8: "fnmul",
            };
            insn.op = map[opcode] || "fp2src";
            insn.rd = rd;
            insn.rn = rn;
            insn.rm = rm;
            return insn;
          }
          // FP 1-source: bits [14:10] = 10000
          if (((w >>> 10) & 0x1f) === 0b10000 && ((w >>> 30) & 3) === 0) {
            const opcode = (w >>> 15) & 0x3f;
            const map = {
              0: "fmov_reg", 1: "fabs", 2: "fneg", 3: "fsqrt",
              4: "fcvt_to_s", 5: "fcvt_to_d",
              8: "frintn", 9: "frintp", 10: "frintm", 11: "frintz",
              12: "frinta", 14: "frintx", 15: "frinti",
            };
            insn.op = map[opcode] || "fp1src";
            insn.rd = rd;
            insn.rn = rn;
            return insn;
          }
          // FP compare: bits [13:10] = 1000
          if (((w >>> 10) & 0x3f) === 0b001000 && ((w >>> 30) & 3) === 0) {
            const op_fcmp = (w >>> 3) & 3; // bit 3 = zero compare
            insn.op = (op_fcmp & 1) ? "fcmp_zero" : "fcmp";
            insn.rn = rn;
            insn.rm = (op_fcmp & 1) ? -1 : rm;
            insn.setsFlags = FLAG_ALL;
            return insn;
          }
          // FP conditional compare (FCCMP/FCCMPE): bits [11:10] = 01
          if ((w & 0xc00) === 0x400 && ((w >>> 30) & 3) === 0) {
            const cond = (w >>> 12) & 0xf;
            insn.op = "fccmp";
            insn.rn = rn;
            insn.rm = rm;
            insn.cond = cond;
            insn.shift = w & 0xf;
            insn.readsFlags = condFlagMask(cond);
            insn.setsFlags = FLAG_ALL;
            return insn;
          }
          // FP immediate: bits [12:10] = 100
          if (((w >>> 10) & 0x7) === 0b100 && ((w >>> 30) & 3) === 0 && ((w >>> 5) & 0x1f) === 0) {
            const imm8 = (w >>> 13) & 0xff;
            insn.op = "fmov_imm";
            insn.rd = rd;
            insn.imm = decodeFpImm8(imm8);
            return insn;
          }
          // FP conditional select: bits [11:10] = 11
          if ((w & 0xc00) === 0xc00 && ((w >>> 30) & 3) === 0) {
            const cond = (w >>> 12) & 0xf;
            insn.op = "fcsel";
            insn.rd = rd;
            insn.rn = rn;
            insn.rm = rm;
            insn.cond = cond;
            insn.readsFlags = condFlagMask(cond);
            return insn;
          }
        }
      }
    }

    // ---- Advanced SIMD (NEON) common instructions ----
    const Q = (w >>> 30) & 1;
    const U = (w >>> 29) & 1;
    const size = (w >>> 22) & 3;
    const rd = w & 31;
    const rn = (w >>> 5) & 31;
    const rm = (w >>> 16) & 31;

    // MOVI (modified immediate, including MOVI d, #0 -> 0x2f00e400):
    // 0 Q op 0111100000 abc cmode 01 defgh Rd
    if (((w >>> 31) & 1) === 0 && ((w >>> 19) & 0x3ff) === 0b0111100000 && ((w >>> 10) & 3) === 0b01) {
      const abc = (w >>> 16) & 7;
      const cmode = (w >>> 12) & 0xf;
      const op_m = (w >>> 29) & 1;
      const defgh = (w >>> 5) & 0x1f;
      const imm8 = (abc << 5) | defgh;
      insn.op = "simd_movi";
      insn.rd = rd;
      insn.imm = imm8;
      insn.vec = { Q, op_m, cmode };
      return insn;
    }

    // DUP (element): 0 Q 0 01110000 imm5 000001 Rn Rd
    if (((w >>> 31) & 1) === 0 && ((w >>> 21) & 0x1ff) === 0b001110000 && ((w >>> 10) & 0x3f) === 0b000001) {
      const imm5 = (w >>> 16) & 0x1f;
      const tz = imm5 & -imm5;
      if (tz > 0) {
        const lane = imm5 >> (Math.log2(tz) + 1);
        insn.op = "simd_dup_elem";
        insn.rd = rd;
        insn.rn = rn;
        insn.vec = { Q, elemBytes: tz, lane };
        return insn;
      }
    }

    // INS (general): 0 1 0 01110000 imm5 000111 Rn Rd
    if (((w >>> 30) & 3) === 1 && ((w >>> 21) & 0x1ff) === 0b001110000 && ((w >>> 10) & 0x3f) === 0b000111) {
      const imm5 = (w >>> 16) & 0x1f;
      const tz = imm5 & -imm5;
      if (tz > 0) {
        const lane = imm5 >> (Math.log2(tz) + 1);
        insn.op = "simd_ins_gpr";
        insn.rd = rd;
        insn.rn = rn;
        insn.vec = { Q: 1, elemBytes: tz, lane };
        return insn;
      }
    }

    // SMOV: 0 Q 0 01110000 imm5 001011 Rn Rd
    if (((w >>> 31) & 1) === 0 && ((w >>> 21) & 0x1ff) === 0b001110000 && ((w >>> 10) & 0x3f) === 0b001011) {
      const imm5 = (w >>> 16) & 0x1f;
      const tz = imm5 & -imm5;
      if (tz > 0) {
        const lane = imm5 >> (Math.log2(tz) + 1);
        insn.op = "simd_smov";
        insn.rd = rd;
        insn.rn = rn;
        insn.is64 = Q === 1;
        insn.vec = { elemBytes: tz, lane };
        return insn;
      }
    }

    // DUP (general): 0 Q 0 01110000 imm5 000011 Rn Rd
    if (((w >>> 31) & 1) === 0 && ((w >>> 21) & 0x1ff) === 0b001110000 && ((w >>> 10) & 0x3f) === 0b000011) {
      const imm5 = (w >>> 16) & 0x1f;
      const tz = imm5 & -imm5;
      insn.op = "simd_dup_gpr";
      insn.rd = rd;
      insn.rn = rn;
      insn.imm = imm5;
      insn.vec = { Q, elemBytes: tz || 8 };
      return insn;
    }

    // UMOV: 0 Q 0 01110000 imm5 001111 Rn Rd
    if (((w >>> 31) & 1) === 0 && ((w >>> 21) & 0x1ff) === 0b001110000 && ((w >>> 10) & 0x3f) === 0b001111) {
      const imm5 = (w >>> 16) & 0x1f;
      const tz = imm5 & -imm5;
      const elemBytes = tz; // 1=B, 2=H, 4=S, 8=D
      const lane = imm5 >> (Math.log2(tz) + 1);
      insn.op = "simd_umov";
      insn.rd = rd;
      insn.rn = rn;
      insn.is64 = Q === 1;
      insn.vec = { elemBytes, lane };
      return insn;
    }

    // EXT: 0 Q 101110 000 Rm 0 imm4 0 Rn Rd
    if (((w >>> 31) & 1) === 0 && ((w >>> 21) & 0x1ff) === 0b101110000 && ((w >>> 15) & 1) === 0 && ((w >>> 10) & 1) === 0) {
      const imm4 = (w >>> 11) & 0xf;
      insn.op = "simd_ext";
      insn.rd = rd;
      insn.rn = rn;
      insn.rm = rm;
      insn.imm = imm4;
      insn.vec = { Q };
      return insn;
    }

    // INS (element): 0 1 1 01110000 imm5 0 imm4 1 Rn Rd
    if (((w >>> 21) & 0x7ff) === 0b01101110000 && ((w >>> 15) & 1) === 0 && ((w >>> 10) & 1) === 1) {
      const imm5 = (w >>> 16) & 0x1f;
      const imm4 = (w >>> 11) & 0xf;
      const tz = imm5 & -imm5;
      if (tz > 0 && tz <= 8) {
        const eszLog = Math.log2(tz);
        const dstLane = imm5 >> (eszLog + 1);
        const srcLane = imm4 >> eszLog;
        insn.op = "simd_ins_elem";
        insn.rd = rd;
        insn.rn = rn;
        insn.vec = { Q: 1, elemBytes: tz, dstLane, srcLane };
        return insn;
      }
    }

    // Scalar Copy DUP (element): 0 1 0 11110000 imm5 000001 Rn Rd
    if (((w >>> 21) & 0x7ff) === 0b01011110000 && ((w >>> 10) & 0x3f) === 0b000001) {
      const imm5 = (w >>> 16) & 0x1f;
      const tz = imm5 & -imm5;
      if (tz > 0 && tz <= 8) {
        const lane = imm5 >> (Math.log2(tz) + 1);
        insn.op = "simd_dup_scalar";
        insn.rd = rd;
        insn.rn = rn;
        insn.vec = { elemBytes: tz, lane };
        return insn;
      }
    }

    // TBL / TBX: 0 Q 0 01110 000 Rm 0 len[1:0] op 00 Rn Rd
    if (((w >>> 31) & 1) === 0 && ((w >>> 21) & 0x1ff) === 0b001110000 && ((w >>> 15) & 1) === 0 && ((w >>> 10) & 3) === 0) {
      const len = ((w >>> 13) & 3) + 1;
      const isTbx = (w >>> 12) & 1;
      insn.op = isTbx ? "simd_tbx" : "simd_tbl";
      insn.rd = rd;
      insn.rn = rn;
      insn.rm = rm;
      insn.vec = { Q, len };
      return insn;
    }

    // Across-lanes: UMAXV / UMINV / SMAXV / SMINV / ADDV / UADDLV
    // 0 Q U 01110 size 11000 opcode 10 Rn Rd
    if (((w >>> 24) & 0x1f) === 0b01110 && ((w >>> 17) & 0x1f) === 0b11000 && ((w >>> 10) & 3) === 0b10 && ((w >>> 31) & 1) === 0) {
      const opcode = (w >>> 12) & 0x1f;
      if (U === 1 && opcode === 0b01010) {
        insn.op = "simd_umaxv";
        insn.rd = rd; insn.rn = rn; insn.vec = { Q, elemBytes: 1 << size }; return insn;
      }
      if (U === 1 && opcode === 0b11010) {
        insn.op = "simd_uminv";
        insn.rd = rd; insn.rn = rn; insn.vec = { Q, elemBytes: 1 << size }; return insn;
      }
      if (U === 0 && opcode === 0b01010) {
        insn.op = "simd_smaxv";
        insn.rd = rd; insn.rn = rn; insn.vec = { Q, elemBytes: 1 << size }; return insn;
      }
      if (U === 0 && opcode === 0b11010) {
        insn.op = "simd_sminv";
        insn.rd = rd; insn.rn = rn; insn.vec = { Q, elemBytes: 1 << size }; return insn;
      }
      if (U === 1 && opcode === 0b00011) {
        insn.op = "simd_uaddlv";
        insn.rd = rd; insn.rn = rn; insn.vec = { Q, elemBytes: 1 << size }; return insn;
      }
      if (U === 0 && opcode === 0b11011) {
        insn.op = "simd_addv";
        insn.rd = rd; insn.rn = rn; insn.vec = { Q, elemBytes: 1 << size }; return insn;
      }
    }

    // AdvSIMD Shift by immediate: 0 Q U 011110 immh(4) immb(3) opcode(5) 1 Rn Rd (immh != 0)
    if (((w >>> 31) & 1) === 0 && ((w >>> 23) & 0x3f) === 0b011110 && ((w >>> 10) & 1) === 1) {
      const immh = (w >>> 19) & 0xf;
      const immb = (w >>> 16) & 7;
      const opcode = (w >>> 11) & 0x1f;
      if (immh !== 0) {
        const eszLog = 31 - Math.clz32(immh);
        const elemBytes = 1 << eszLog;
        const ebits = elemBytes * 8;
        const immh_immb = (immh << 3) | immb;
        insn.rd = rd;
        insn.rn = rn;
        if (U === 0 && opcode === 0x0a) {
          insn.op = "simd_shl_imm";
          insn.vec = { Q, elemBytes, shift: immh_immb - ebits };
          return insn;
        }
        if (U === 1 && opcode === 0x00) {
          insn.op = "simd_ushr_imm";
          insn.vec = { Q, elemBytes, shift: 2 * ebits - immh_immb };
          return insn;
        }
        if (U === 0 && opcode === 0x00) {
          insn.op = "simd_sshr_imm";
          insn.vec = { Q, elemBytes, shift: 2 * ebits - immh_immb };
          return insn;
        }
        if (U === 1 && opcode === 0x08) {
          insn.op = "simd_sri_imm";
          insn.vec = { Q, elemBytes, shift: 2 * ebits - immh_immb };
          return insn;
        }
        if (U === 1 && opcode === 0x0a) {
          insn.op = "simd_sli_imm";
          insn.vec = { Q, elemBytes, shift: immh_immb - ebits };
          return insn;
        }
        if (U === 0 && opcode === 0x10 && elemBytes <= 4) {
          insn.op = "simd_shrn_imm";
          insn.vec = { Q, elemBytes, shift: 2 * ebits - immh_immb };
          return insn;
        }
        if (opcode === 0x14 && elemBytes <= 4) {
          insn.op = U === 1 ? "simd_ushll_imm" : "simd_sshll_imm";
          insn.vec = { Q, elemBytes, shift: immh_immb - ebits };
          return insn;
        }
      }
    }

    // AdvSIMD Scalar x Indexed Element: 0 1 U 11111 size L M Rm[3:0] opcode[3:0] H 0 Rn Rd
    if (((w >>> 30) & 3) === 1 && ((w >>> 24) & 0x1f) === 0b11111 && ((w >>> 10) & 1) === 0) {
      const L = (w >>> 21) & 1;
      const M = (w >>> 20) & 1;
      const rmLo = (w >>> 16) & 0xf;
      const opcode = (w >>> 12) & 0xf;
      const H = (w >>> 11) & 1;
      if (U === 0 && (opcode === 9 || opcode === 1 || opcode === 5) && (size === 2 || size === 3)) {
        const isF64 = (size & 1) === 1;
        const rmIdx = (M << 4) | rmLo;
        const lane = isF64 ? H : ((H << 1) | L);
        insn.op = opcode === 9 ? "simd_fmul_elem_scalar" : opcode === 1 ? "simd_fmla_elem_scalar" : "simd_fmls_elem_scalar";
        insn.is64 = isF64;
        insn.rd = rd;
        insn.rn = rn;
        insn.rm = rmIdx;
        insn.vec = { isF64, lane };
        return insn;
      }
    }

    // AdvSIMD Vector x Indexed Element: 0 Q U 01111 size L M Rm[3:0] opcode[3:0] H 0 Rn Rd
    if (((w >>> 31) & 1) === 0 && ((w >>> 24) & 0x1f) === 0b01111 && ((w >>> 10) & 1) === 0) {
      const L = (w >>> 21) & 1;
      const M = (w >>> 20) & 1;
      const rmLo = (w >>> 16) & 0xf;
      const opcode = (w >>> 12) & 0xf;
      const H = (w >>> 11) & 1;
      if (U === 0 && (opcode === 9 || opcode === 1 || opcode === 5) && (size === 2 || size === 3)) {
        const isF64 = (size & 1) === 1;
        const rmIdx = (M << 4) | rmLo;
        const lane = isF64 ? H : ((H << 1) | L);
        insn.op = opcode === 9 ? "simd_fmul_elem" : opcode === 1 ? "simd_fmla_elem" : "simd_fmls_elem";
        insn.rd = rd;
        insn.rn = rn;
        insn.rm = rmIdx;
        insn.vec = { Q, isF64, lane };
        return insn;
      }
      if ((opcode === 8 || opcode === 0 || opcode === 4) && (size === 1 || size === 2)) {
        const rmIdx = size === 1 ? rmLo : ((M << 4) | rmLo);
        const lane = size === 1 ? ((H << 2) | (L << 1) | M) : ((H << 1) | L);
        insn.op = opcode === 8 ? "simd_mul_elem" : opcode === 0 ? "simd_mla_elem" : "simd_mls_elem";
        insn.rd = rd;
        insn.rn = rn;
        insn.rm = rmIdx;
        insn.vec = { Q, size, lane };
        return insn;
      }
      // AdvSIMD DotProd by-element: SDOT/UDOT Vd.{2S,4S}, Vn.{8B,16B}, Vm.4B[index]
      // 0 Q U 01111 10 L M Rm(3:0) 1110 H 0 Rn Rd
      if (size === 2 && opcode === 0b1110) {
        const rmIdx = (M << 4) | rmLo;
        const lane = (H << 1) | L;
        insn.op = U ? "simd_udot_elem" : "simd_sdot_elem";
        insn.rd = rd;
        insn.rn = rn;
        insn.rm = rmIdx;
        insn.vec = { Q, U, lane };
        return insn;
      }
    }

    // AdvSIMD DotProd vector: SDOT/UDOT Vd.{2S,4S}, Vn.{8B,16B}, Vm.{8B,16B}
    // 0 Q U 01110 10 0 Rm 100101 Rn Rd
    if ((w & 0x9fe0fc00) === 0x0e809400) {
      insn.op = U ? "simd_udot" : "simd_sdot";
      insn.rd = rd;
      insn.rn = rn;
      insn.rm = rm;
      insn.vec = { Q, U };
      return insn;
    }

    // AdvSIMD Three-Different: 0 Q U 01110 size 1 Rm opcode 00 Rn Rd (size <= 2)
    if (((w >>> 31) & 1) === 0 && ((w >>> 24) & 0x1f) === 0b01110 && ((w >>> 21) & 1) === 1 && ((w >>> 10) & 3) === 0 && size <= 2) {
      const opcode = (w >>> 12) & 0xf;
      const dmap = {
        0x0: U ? "simd_uaddl" : "simd_saddl",
        0x1: U ? "simd_uaddw" : "simd_saddw",
        0x2: U ? "simd_usubl" : "simd_ssubl",
        0x3: U ? "simd_usubw" : "simd_ssubw",
        0x8: U ? "simd_umlal" : "simd_smlal",
        0xa: U ? "simd_umlsl" : "simd_smlsl",
        0xc: U ? "simd_umull" : "simd_smull",
      };
      if (dmap[opcode]) {
        insn.op = dmap[opcode];
        insn.rd = rd;
        insn.rn = rn;
        insn.rm = rm;
        insn.vec = { Q, U, size };
        return insn;
      }
    }

    // Three same: 0 Q U 01110 size 1 Rm opcode 1 Rn Rd
    if (((w >>> 24) & 0x1f) === 0b01110 && ((w >>> 21) & 1) === 1 && ((w >>> 10) & 1) === 1 && ((w >>> 31) & 1) === 0) {
      const opcode = (w >>> 11) & 0x1f;
      insn.rd = rd;
      insn.rn = rn;
      insn.rm = rm;
      insn.vec = { Q, U, size };
      if (opcode === 0b00011) {
        if (U === 0 && size === 0) { insn.op = "simd_and"; return insn; }
        if (U === 0 && size === 1) { insn.op = "simd_bic"; return insn; }
        if (U === 0 && size === 2) { insn.op = "simd_orr"; return insn; }
        if (U === 0 && size === 3) { insn.op = "simd_orn"; return insn; }
        if (U === 1 && size === 0) { insn.op = "simd_eor"; return insn; }
        if (U === 1 && size === 1) { insn.op = "simd_bsl"; return insn; }
        if (U === 1 && size === 2) { insn.op = "simd_bit"; return insn; }
        if (U === 1 && size === 3) { insn.op = "simd_bif"; return insn; }
      }
      if (U === 0 && opcode === 0b10000) { insn.op = "simd_add"; return insn; }
      if (U === 1 && opcode === 0b10000) { insn.op = "simd_sub"; return insn; }
      if (U === 0 && opcode === 0b10011 && size <= 2) { insn.op = "simd_mul"; return insn; }
      if (U === 0 && opcode === 0b10010 && size <= 2) { insn.op = "simd_mla"; return insn; }
      if (U === 1 && opcode === 0b10010 && size <= 2) { insn.op = "simd_mls"; return insn; }
      if (U === 1 && opcode === 0b10001) { insn.op = "simd_cmeq"; return insn; }
      if (U === 0 && opcode === 0b10001) { insn.op = "simd_cmtst"; return insn; }
      if (U === 0 && opcode === 0b00110) { insn.op = "simd_cmgt"; return insn; }
      if (U === 0 && opcode === 0b00111) { insn.op = "simd_cmge"; return insn; }
      if (U === 1 && opcode === 0b00110) { insn.op = "simd_cmhi"; return insn; }
      if (U === 1 && opcode === 0b00111) { insn.op = "simd_cmhs"; return insn; }
      if (U === 0 && opcode === 0b01000) { insn.op = "simd_sshl"; return insn; }
      if (U === 1 && opcode === 0b01000) { insn.op = "simd_ushl"; return insn; }
      if (U === 0 && opcode === 0b10111) { insn.op = "simd_addp"; return insn; }
      if (U === 0 && opcode === 0b01100 && size <= 2) { insn.op = "simd_smax"; return insn; }
      if (U === 0 && opcode === 0b01101 && size <= 2) { insn.op = "simd_smin"; return insn; }
      if (U === 1 && opcode === 0b01100 && size <= 2) { insn.op = "simd_umax"; return insn; }
      if (U === 1 && opcode === 0b01101 && size <= 2) { insn.op = "simd_umin"; return insn; }
      if (U === 1 && opcode === 0b11011 && (size === 0 || size === 1)) { insn.op = "simd_fmul"; return insn; }
      if (U === 0 && opcode === 0b11001) {
        insn.op = (size & 2) ? "simd_fmls" : "simd_fmla";
        insn.vec = { Q, U, size: size & 1 };
        return insn;
      }
      if (U === 0 && opcode === 0b11010) {
        insn.op = (size & 2) ? "simd_fsub" : "simd_fadd";
        insn.vec = { Q, U, size: size & 1 };
        return insn;
      }
      if (U === 1 && opcode === 0b11111 && (size === 0 || size === 1)) { insn.op = "simd_fdiv"; return insn; }
      insn.op = "simd_3same";
      return insn;
    }

    // Two-reg misc: 0 Q U 01110 size 10000 opcode 10 Rn Rd
    if (((w >>> 24) & 0x1f) === 0b01110 && ((w >>> 17) & 0x1f) === 0b10000 && ((w >>> 10) & 3) === 0b10 && ((w >>> 31) & 1) === 0) {
      const opcode = (w >>> 12) & 0x1f;
      insn.rd = rd;
      insn.rn = rn;
      insn.vec = { Q, U, size };
      if (U === 0 && opcode === 0b00101 && size === 0) { insn.op = "simd_cnt"; return insn; }
      if (U === 1 && opcode === 0b00101 && size === 0) { insn.op = "simd_not"; return insn; }
      if (U === 0 && opcode === 0b00000 && size <= 2) { insn.op = "simd_rev64"; return insn; }
      if (U === 1 && opcode === 0b00000 && size <= 1) { insn.op = "simd_rev32"; return insn; }
      if (U === 0 && opcode === 0b00001 && size === 0) { insn.op = "simd_rev16"; return insn; }
      if (U === 0 && opcode === 0b01001) { insn.op = "simd_cmeq_zero"; return insn; }
      if (U === 0 && opcode === 0b01000) { insn.op = "simd_cmgt_zero"; return insn; }
      if (U === 1 && opcode === 0b01000) { insn.op = "simd_cmge_zero"; return insn; }
      if (U === 1 && opcode === 0b01001) { insn.op = "simd_cmle_zero"; return insn; }
      if (U === 0 && opcode === 0b01010) { insn.op = "simd_cmlt_zero"; return insn; }
      if (U === 0 && opcode === 0b01011) { insn.op = "simd_abs"; return insn; }
      if (U === 1 && opcode === 0b01011) { insn.op = "simd_neg"; return insn; }
      if (U === 0 && opcode === 0b01111 && (size === 2 || size === 3)) { insn.op = "simd_fabs"; insn.vec = { Q, U, size: size & 1 }; return insn; }
      if (U === 1 && opcode === 0b01111 && (size === 2 || size === 3)) { insn.op = "simd_fneg"; insn.vec = { Q, U, size: size & 1 }; return insn; }
      if (U === 0 && opcode === 0b10010 && size <= 2) { insn.op = "simd_xtn"; return insn; }
      if (U === 1 && opcode === 0b10011 && size <= 2) { insn.op = "simd_shll"; return insn; }
      if (opcode === 0b11101 && (size === 0 || size === 1)) {
        insn.op = U === 1 ? "simd_ucvtf" : "simd_scvtf";
        return insn;
      }
      if (opcode === 0b11011 && (size === 2 || size === 3)) {
        insn.op = U === 1 ? "simd_fcvtzu" : "simd_fcvtzs";
        insn.vec = { Q, U, size: size & 1 };
        return insn;
      }
      insn.op = "simd_2misc";
      return insn;
    }

    // AdvSIMD Scalar Two-Reg Misc: 0 1 U 11110 size 10000 opcode 10 Rn Rd
    if (((w >>> 30) & 3) === 1 && ((w >>> 24) & 0x1f) === 0b11110 && ((w >>> 17) & 0x1f) === 0b10000 && ((w >>> 10) & 3) === 0b10) {
      const opcode = (w >>> 12) & 0x1f;
      insn.rd = rd;
      insn.rn = rn;
      insn.vec = { U, size };
      if (opcode === 0b11101 && (size === 0 || size === 1)) {
        insn.op = U === 1 ? "simd_ucvtf_scalar" : "simd_scvtf_scalar";
        return insn;
      }
      if (opcode === 0b11011 && (size === 2 || size === 3)) {
        insn.op = U === 1 ? "simd_fcvtzu_scalar" : "simd_fcvtzs_scalar";
        insn.vec = { U, size: size & 1 };
        return insn;
      }
      if (U === 0 && opcode === 0b01011 && size === 3) { insn.op = "simd_abs_scalar"; return insn; }
      if (U === 1 && opcode === 0b01011 && size === 3) { insn.op = "simd_neg_scalar"; return insn; }
    }

    // AdvSIMD Scalar Pairwise: ADDP Dd, Vn.2D (0x5ef1_b800) / FADDP Sd/Dd (0x7e30_d800 / 0x7e70_d800)
    if ((w & 0xff3ffc00) === 0x5e31b800) {
      insn.op = "simd_addp_scalar";
      insn.rd = rd; insn.rn = rn;
      return insn;
    }
    if ((w & 0xffbefc00) === 0x7e30d800) {
      insn.op = "simd_faddp_scalar";
      insn.rd = rd; insn.rn = rn; insn.is64 = ((w >>> 22) & 1) === 1;
      return insn;
    }

    // AdvSIMD Scalar Three-Same: ADD/SUB/CMEQ Dd, Dn, Dm (0x5e20_0400, size=3)
    if ((w & 0xdf200400) === 0x5e200400 && size === 3) {
      const opcode = (w >>> 11) & 0x1f;
      insn.rd = rd; insn.rn = rn; insn.rm = rm;
      if (U === 0 && opcode === 16) { insn.op = "simd_add_scalar"; return insn; }
      if (U === 1 && opcode === 16) { insn.op = "simd_sub_scalar"; return insn; }
      if (U === 1 && opcode === 17) { insn.op = "simd_cmeq_scalar"; return insn; }
    }

    // Permute (UZP1, TRN1, ZIP1, UZP2, TRN2, ZIP2): 0 Q 0 01110 size 0 Rm 0 opcode 10 Rn Rd
    if (((w >>> 24) & 0x1f) === 0b01110 && U === 0 && ((w >>> 21) & 1) === 0 && ((w >>> 10) & 3) === 0b10 && ((w >>> 31) & 1) === 0) {
      const opcode = (w >>> 12) & 7;
      const map = { 1: "simd_uzp1", 2: "simd_trn1", 3: "simd_zip1", 5: "simd_uzp2", 6: "simd_trn2", 7: "simd_zip2" };
      if (map[opcode]) {
        insn.op = map[opcode];
        insn.rd = rd;
        insn.rn = rn;
        insn.rm = rm;
        insn.vec = { Q, size };
        return insn;
      }
    }

    insn.op = "simd_other";
    return insn;
  }

  return insn;
}
