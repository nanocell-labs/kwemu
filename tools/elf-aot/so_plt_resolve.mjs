#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//
// Dynamic ELF64 AArch64 Section Parser, Dependency Graph Resolver, and
// Deterministic `.plt` / `.plt.got` -> `(soname, symbol_name, target_elf_va)` Resolver.
//
// Parses `.dynamic` / `PT_DYNAMIC`, `DT_NEEDED`, `DT_SONAME`, `DT_RPATH`/`DT_RUNPATH`,
// `.dynsym`, `.dynstr`, `.rela.plt`, `.rela.dyn`, `.plt`, `.plt.got`, `.got.plt`,
// and `PT_GNU_RELRO` for an AArch64 PIE binary + its `.so` closure.
//
// Deterministically decodes AArch64 PLT stub instruction sequences:
//   - Standard 16-byte LLD/GNU ld stub: `ADRP x16; LDR x17, [x16, #off]; ADD x16, x16, #off; BR x17`
//   - BTI-hardened 16/20-byte stub:     `BTI c; ADRP x16; LDR x17, [x16, #off]; [ADD x16]; BR/BRAAZ x17`
//   - Compact `.plt.got` / `-z now`:    `[BTI c]; ADRP x16; LDR x16/x17, [x16, #off]; BR x16/x17`
// and joins the decoded `got_slot_va` against `.rela.plt` (`R_AARCH64_JUMP_SLOT`) and
// `.rela.dyn` (`R_AARCH64_GLOB_DAT`), applying exact ELF64 `STB_GLOBAL`/`STB_WEAK`,
// `STV_PROTECTED`, `DF_SYMBOLIC`, `DF_BIND_NOW`/`PT_GNU_RELRO`, and `LD_PRELOAD`
// interposition-guard rules.

import { existsSync, readFileSync, realpathSync } from "node:fs";
import { basename, dirname, isAbsolute, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { ET_DYN, ET_EXEC, PF_R, PF_W, PF_X, extractBuildId } from "./elf.mjs";

// ---- ELF64 / AArch64 Constants ----
const ELF_MAGIC = 0x464c457f;
const EM_AARCH64 = 183;

export const PT_LOAD = 1;
export const PT_DYNAMIC = 2;
export const PT_INTERP = 3;
export const PT_NOTE = 4;
export const PT_GNU_RELRO = 0x6474e552;

export const SHT_SYMTAB = 2;
export const SHT_STRTAB = 3;
export const SHT_RELA = 4;
export const SHT_DYNAMIC = 6;
export const SHT_NOTE = 7;
export const SHT_DYNSYM = 11;

// Dynamic tags
export const DT_NULL = 0;
export const DT_NEEDED = 1;
export const DT_PLTRELSZ = 2;
export const DT_PLTGOT = 3;
export const DT_HASH = 4;
export const DT_STRTAB = 5;
export const DT_SYMTAB = 6;
export const DT_RELA = 7;
export const DT_RELASZ = 8;
export const DT_RELAENT = 9;
export const DT_STRSZ = 10;
export const DT_SYMENT = 11;
export const DT_INIT = 12;
export const DT_FINI = 13;
export const DT_SONAME = 14;
export const DT_RPATH = 15;
export const DT_SYMBOLIC = 16;
export const DT_PLTREL = 20;
export const DT_JMPREL = 23;
export const DT_BIND_NOW = 24;
export const DT_INIT_ARRAY = 25;
export const DT_FINI_ARRAY = 26;
export const DT_INIT_ARRAYSZ = 27;
export const DT_FINI_ARRAYSZ = 28;
export const DT_RUNPATH = 29;
export const DT_FLAGS = 30;
export const DT_GNU_HASH = 0x6ffffef5;
export const DT_FLAGS_1 = 0x6ffffffb;

// DT_FLAGS / DT_FLAGS_1 bits
export const DF_SYMBOLIC = 0x00000002;
export const DF_TEXTREL = 0x00000004;
export const DF_BIND_NOW = 0x00000008;

export const DF_1_NOW = 0x00000001;
export const DF_1_INTERPOSE = 0x00000400;
export const DF_1_PIE = 0x08000000;

// Symbol binding / type / visibility
export const STB_LOCAL = 0;
export const STB_GLOBAL = 1;
export const STB_WEAK = 2;

export const STT_NOTYPE = 0;
export const STT_OBJECT = 1;
export const STT_FUNC = 2;
export const STT_SECTION = 3;
export const STT_FILE = 4;
export const STT_COMMON = 5;
export const STT_TLS = 6;
export const STT_GNU_IFUNC = 10;

export const STV_DEFAULT = 0;
export const STV_INTERNAL = 1;
export const STV_HIDDEN = 2;
export const STV_PROTECTED = 3;

export const SHN_UNDEF = 0;

// AArch64 relocation types
export const R_AARCH64_NONE = 0;
export const R_AARCH64_ABS64 = 257;
export const R_AARCH64_COPY = 1024;
export const R_AARCH64_GLOB_DAT = 1025;
export const R_AARCH64_JUMP_SLOT = 1026;
export const R_AARCH64_RELATIVE = 1027;
export const R_AARCH64_TLS_DTPMOD = 1028;
export const R_AARCH64_TLS_DTPREL = 1029;
export const R_AARCH64_TLS_TPREL = 1030;
export const R_AARCH64_TLSDESC = 1031;
export const R_AARCH64_IRELATIVE = 1032;

const BIND_NAMES = {
  [STB_LOCAL]: "STB_LOCAL",
  [STB_GLOBAL]: "STB_GLOBAL",
  [STB_WEAK]: "STB_WEAK",
};

const TYPE_NAMES = {
  [STT_NOTYPE]: "STT_NOTYPE",
  [STT_OBJECT]: "STT_OBJECT",
  [STT_FUNC]: "STT_FUNC",
  [STT_SECTION]: "STT_SECTION",
  [STT_FILE]: "STT_FILE",
  [STT_COMMON]: "STT_COMMON",
  [STT_TLS]: "STT_TLS",
  [STT_GNU_IFUNC]: "STT_GNU_IFUNC",
};

const VIS_NAMES = {
  [STV_DEFAULT]: "STV_DEFAULT",
  [STV_INTERNAL]: "STV_INTERNAL",
  [STV_HIDDEN]: "STV_HIDDEN",
  [STV_PROTECTED]: "STV_PROTECTED",
};

const RELOC_NAMES = {
  [R_AARCH64_NONE]: "R_AARCH64_NONE",
  [R_AARCH64_ABS64]: "R_AARCH64_ABS64",
  [R_AARCH64_COPY]: "R_AARCH64_COPY",
  [R_AARCH64_GLOB_DAT]: "R_AARCH64_GLOB_DAT",
  [R_AARCH64_JUMP_SLOT]: "R_AARCH64_JUMP_SLOT",
  [R_AARCH64_RELATIVE]: "R_AARCH64_RELATIVE",
  [R_AARCH64_TLS_DTPMOD]: "R_AARCH64_TLS_DTPMOD",
  [R_AARCH64_TLS_DTPREL]: "R_AARCH64_TLS_DTPREL",
  [R_AARCH64_TLS_TPREL]: "R_AARCH64_TLS_TPREL",
  [R_AARCH64_TLSDESC]: "R_AARCH64_TLSDESC",
  [R_AARCH64_IRELATIVE]: "R_AARCH64_IRELATIVE",
};

function readU16(buf, off) {
  return buf.readUInt16LE(off);
}
function readU32(buf, off) {
  return buf.readUInt32LE(off);
}
function readU64(buf, off) {
  return Number(buf.readBigUInt64LE(off));
}
function readI64(buf, off) {
  return Number(buf.readBigInt64LE(off));
}
function readCString(buf, off, maxEnd = buf.length) {
  if (off < 0 || off >= maxEnd) return "";
  let end = off;
  while (end < maxEnd && buf[end] !== 0) end++;
  return buf.toString("utf8", off, end);
}

// ---- AArch64 PLT Instruction Decoders ----

function isBtiInsn(w) {
  // BTI / BTI c / BTI j / BTI jc: 1101 0101 0000 0011 0010 0100 xx01 1111
  return ((w & 0xffffff3f) >>> 0) === 0xd503241f;
}

function isNopInsn(w) {
  return (w >>> 0) === 0xd503201f;
}

function decodeAdrp(w, pc) {
  if (((w & 0x9f000000) >>> 0) !== 0x90000000) return null;
  const rd = w & 31;
  const immlo = (w >>> 29) & 3;
  const immhi = (w >>> 5) & 0x7ffff;
  let imm21 = (immhi << 2) | immlo;
  if (imm21 & 0x100000) imm21 -= 0x200000;
  const pcPage = Math.floor(pc / 4096) * 4096;
  return { rd, page: pcPage + imm21 * 4096 };
}

function decodeLdr64Uimm(w) {
  // LDR Xt, [Xn, #imm12*8]: 1111 1001 01 imm12 Rn Rt
  if (((w & 0xffc00000) >>> 0) !== 0xf9400000) return null;
  const rt = w & 31;
  const rn = (w >>> 5) & 31;
  const imm12 = (w >>> 10) & 0xfff;
  return { rt, rn, offset: imm12 * 8 };
}

function decodeAdd64Imm(w) {
  // ADD Xd, Xn, #imm12{, lsl #12}: 1001 0001 sh imm12 Rn Rd
  if (((w & 0xff800000) >>> 0) !== 0x91000000) return null;
  const rd = w & 31;
  const rn = (w >>> 5) & 31;
  const sh = (w >>> 22) & 1 ? 12 : 0;
  const imm = ((w >>> 10) & 0xfff) << sh;
  return { rd, rn, imm };
}

function decodeBr(w) {
  // BR Xn: 1101 0110 0001 1111 0000 00 Rn 00000
  const masked = (w & 0xfffffc1f) >>> 0;
  if (masked === 0xd61f0000) {
    return { rn: (w >>> 5) & 31, pac: false };
  }
  // BRAAZ Xn / BRABZ Xn (PAC-hardened PLT stubs)
  if (masked === 0xd61f081f || masked === 0xd61f0c1f) {
    return { rn: (w >>> 5) & 31, pac: true };
  }
  return null;
}

/**
 * Try decoding an AArch64 PLT / `.plt.got` stub starting at `pc` inside `buf[off..end]`.
 * Returns `{ addr, size, gotSlotVa, pattern, hasBti, hasPac, targetReg, baseReg }` or `null`.
 */
export function decodeA64PltStub(buf, off, end, pc) {
  let pos = off;
  let curPc = pc;
  let hasBti = false;

  if (pos + 12 > end) return null;

  let w0 = readU32(buf, pos);
  if (isBtiInsn(w0)) {
    hasBti = true;
    pos += 4;
    curPc += 4;
    if (pos + 12 > end) return null;
    w0 = readU32(buf, pos);
  }

  // Must start with ADRP x16 (or x17)
  const adrp = decodeAdrp(w0, curPc);
  if (!adrp || (adrp.rd !== 16 && adrp.rd !== 17)) return null;
  pos += 4;
  curPc += 4;

  // Next: LDR x17/x16, [x16, #got_off]
  if (pos + 4 > end) return null;
  const ldr = decodeLdr64Uimm(readU32(buf, pos));
  if (!ldr || ldr.rn !== adrp.rd || (ldr.rt !== 16 && ldr.rt !== 17)) return null;
  pos += 4;
  curPc += 4;

  const gotSlotVa = adrp.page + ldr.offset;

  // Next: either ADD x16, x16, #got_off (lazy PLT stub) OR direct BR x17/x16 (.plt.got / -z now)
  if (pos + 4 > end) return null;
  const w2 = readU32(buf, pos);
  const add = decodeAdd64Imm(w2);
  let hasAdd = false;
  if (add && add.rd === adrp.rd && add.rn === adrp.rd && add.imm === ldr.offset) {
    hasAdd = true;
    pos += 4;
    curPc += 4;
    if (pos + 4 > end) return null;
  }

  const br = decodeBr(readU32(buf, pos));
  if (!br || br.rn !== ldr.rt) return null;
  pos += 4;

  // Optional single trailing NOP padding (e.g. 20-byte BTI or 16-byte .plt.got)
  if (pos + 4 <= end && isNopInsn(readU32(buf, pos))) {
    pos += 4;
  }

  let pattern;
  if (hasAdd) {
    pattern = hasBti ? "plt_bti" : "plt_standard";
  } else {
    pattern = hasBti ? "plt_got_bti" : "plt_got";
  }

  return {
    addr: pc,
    size: pos - off,
    gotSlotVa,
    pattern,
    hasBti,
    hasPac: br.pac,
    hasLazyAdd: hasAdd,
    baseReg: adrp.rd,
    targetReg: ldr.rt,
  };
}

/**
 * Parse dynamic ELF64 AArch64 metadata (`.dynamic`, `DT_NEEDED`, `.dynsym`,
 * `.dynstr`, `.rela.plt`, `.rela.dyn`, `.plt`, `.plt.got`, `.got.plt`, `PT_GNU_RELRO`).
 */
export function parseDynamicElf(elfPath) {
  const absPath = resolve(elfPath);
  const buf = readFileSync(absPath);
  if (buf.length < 64 || readU32(buf, 0) !== ELF_MAGIC) {
    throw new Error(`Not an ELF binary: ${absPath}`);
  }
  if (buf[4] !== 2 || buf[5] !== 1) {
    throw new Error(`Expected ELF64 little-endian binary: ${absPath}`);
  }
  const eType = readU16(buf, 16);
  const eMachine = readU16(buf, 18);
  if (eMachine !== EM_AARCH64) {
    throw new Error(`Expected EM_AARCH64 (183), got ${eMachine}: ${absPath}`);
  }
  if (eType !== ET_EXEC && eType !== ET_DYN) {
    throw new Error(`Expected ET_EXEC or ET_DYN, got e_type=${eType}: ${absPath}`);
  }

  const entryVaddr = readU64(buf, 24);
  const phoff = readU64(buf, 32);
  const shoff = readU64(buf, 40);
  const phentsize = readU16(buf, 54);
  const phnum = readU16(buf, 56);
  const shentsize = readU16(buf, 58);
  const shnum = readU16(buf, 60);
  const shstrndx = readU16(buf, 62);

  // Program headers
  const loadSegments = [];
  let dynamicPhdr = null;
  let interpPhdr = null;
  let relroPhdr = null;

  for (let i = 0; i < phnum; i++) {
    const o = phoff + i * phentsize;
    if (o + 56 > buf.length) break;
    const p = {
      type: readU32(buf, o),
      flags: readU32(buf, o + 4),
      offset: readU64(buf, o + 8),
      vaddr: readU64(buf, o + 16),
      paddr: readU64(buf, o + 24),
      filesz: readU64(buf, o + 32),
      memsz: readU64(buf, o + 40),
      align: readU64(buf, o + 48),
    };
    if (p.type === PT_LOAD) loadSegments.push(p);
    else if (p.type === PT_DYNAMIC) dynamicPhdr = p;
    else if (p.type === PT_INTERP) interpPhdr = p;
    else if (p.type === PT_GNU_RELRO) relroPhdr = p;
  }

  const loadVaddr =
    loadSegments.length > 0 ? Math.min(...loadSegments.map((s) => s.vaddr)) : 0;

  function vaToFileOffset(va) {
    for (const seg of loadSegments) {
      if (va >= seg.vaddr && va < seg.vaddr + seg.filesz) {
        return seg.offset + (va - seg.vaddr);
      }
    }
    return -1;
  }

  // Section headers (optional on stripped ELFs)
  const rawSections = [];
  if (shoff > 0 && shnum > 0 && shentsize >= 64) {
    for (let i = 0; i < shnum; i++) {
      const o = shoff + i * shentsize;
      if (o + 64 > buf.length) break;
      rawSections.push({
        index: i,
        nameOff: readU32(buf, o),
        type: readU32(buf, o + 4),
        flags: readU64(buf, o + 8),
        addr: readU64(buf, o + 16),
        offset: readU64(buf, o + 24),
        size: readU64(buf, o + 32),
        link: readU32(buf, o + 40),
        info: readU32(buf, o + 44),
        entsize: readU64(buf, o + 56),
      });
    }
  }
  const shstrSec = shstrndx < rawSections.length ? rawSections[shstrndx] : null;
  const sections = rawSections.map((s) => ({
    ...s,
    name:
      shstrSec && shstrSec.offset + s.nameOff < buf.length
        ? readCString(buf, shstrSec.offset + s.nameOff)
        : "",
  }));
  const sectionByName = new Map();
  for (const s of sections) {
    if (s.name) sectionByName.set(s.name, s);
  }

  const noteSections = sections.filter(
    (s) => s.type === SHT_NOTE || s.name === ".note.gnu.build-id"
  );
  const buildIdInfo = extractBuildId(buf, noteSections);

  let interp = null;
  if (interpPhdr && interpPhdr.filesz > 0 && interpPhdr.offset + interpPhdr.filesz <= buf.length) {
    interp = readCString(buf, interpPhdr.offset, interpPhdr.offset + interpPhdr.filesz);
  }

  // ---- Parse .dynamic / PT_DYNAMIC ----
  const dynSec = sectionByName.get(".dynamic") || null;
  const dynOff = dynSec ? dynSec.offset : dynamicPhdr ? dynamicPhdr.offset : -1;
  const dynSize = dynSec ? dynSec.size : dynamicPhdr ? dynamicPhdr.filesz : 0;

  const dynEntries = [];
  const neededOffs = [];
  let sonameOff = -1;
  let rpathOff = -1;
  let runpathOff = -1;
  let dtStrtabVa = 0;
  let dtStrsz = 0;
  let dtSymtabVa = 0;
  let dtSyment = 24;
  let dtHashVa = 0;
  let dtGnuHashVa = 0;
  let dtPltGotVa = 0;
  let dtJmpRelVa = 0;
  let dtPltRelSz = 0;
  let dtPltRelType = 0;
  let dtRelaVa = 0;
  let dtRelaSz = 0;
  let dtRelaEnt = 24;
  let dtFlags = 0;
  let dtFlags1 = 0;
  let hasDtBindNow = false;
  let hasDtSymbolic = false;

  if (dynOff >= 0 && dynSize >= 16) {
    const end = Math.min(dynOff + dynSize, buf.length);
    for (let pos = dynOff; pos + 16 <= end; pos += 16) {
      const tag = Number(buf.readBigInt64LE(pos));
      const val = readU64(buf, pos + 8);
      if (tag === DT_NULL) break;
      dynEntries.push({ tag, val });
      switch (tag) {
        case DT_NEEDED:
          neededOffs.push(val);
          break;
        case DT_SONAME:
          sonameOff = val;
          break;
        case DT_RPATH:
          rpathOff = val;
          break;
        case DT_RUNPATH:
          runpathOff = val;
          break;
        case DT_STRTAB:
          dtStrtabVa = val;
          break;
        case DT_STRSZ:
          dtStrsz = val;
          break;
        case DT_SYMTAB:
          dtSymtabVa = val;
          break;
        case DT_SYMENT:
          dtSyment = val || 24;
          break;
        case DT_HASH:
          dtHashVa = val;
          break;
        case DT_GNU_HASH:
          dtGnuHashVa = val;
          break;
        case DT_PLTGOT:
          dtPltGotVa = val;
          break;
        case DT_JMPREL:
          dtJmpRelVa = val;
          break;
        case DT_PLTRELSZ:
          dtPltRelSz = val;
          break;
        case DT_PLTREL:
          dtPltRelType = val;
          break;
        case DT_RELA:
          dtRelaVa = val;
          break;
        case DT_RELASZ:
          dtRelaSz = val;
          break;
        case DT_RELAENT:
          dtRelaEnt = val || 24;
          break;
        case DT_FLAGS:
          dtFlags |= val;
          break;
        case DT_FLAGS_1:
          dtFlags1 |= val;
          break;
        case DT_BIND_NOW:
          hasDtBindNow = true;
          break;
        case DT_SYMBOLIC:
          hasDtSymbolic = true;
          break;
      }
    }
  }

  // Locate .dynstr (prefer section header, fall back to DT_STRTAB)
  const dynstrSec = sectionByName.get(".dynstr") || null;
  const dynstrOff = dynstrSec
    ? dynstrSec.offset
    : dtStrtabVa
      ? vaToFileOffset(dtStrtabVa)
      : -1;
  const dynstrSize = dynstrSec ? dynstrSec.size : dtStrsz;
  const dynstrEnd = dynstrOff >= 0 ? Math.min(dynstrOff + dynstrSize, buf.length) : 0;

  const readDynStr = (strOff) => {
    if (dynstrOff < 0 || strOff < 0 || dynstrOff + strOff >= dynstrEnd) return "";
    return readCString(buf, dynstrOff + strOff, dynstrEnd);
  };

  const needed = neededOffs.map(readDynStr).filter(Boolean);
  const soname = sonameOff >= 0 ? readDynStr(sonameOff) : basename(absPath);
  const rpath = rpathOff >= 0 ? readDynStr(rpathOff).split(":").filter(Boolean) : [];
  const runpath = runpathOff >= 0 ? readDynStr(runpathOff).split(":").filter(Boolean) : [];

  const isBindNow = Boolean(
    hasDtBindNow || (dtFlags & DF_BIND_NOW) !== 0 || (dtFlags1 & DF_1_NOW) !== 0
  );
  const isSymbolic = Boolean(hasDtSymbolic || (dtFlags & DF_SYMBOLIC) !== 0);
  const isPie = eType === ET_DYN;
  const isSharedLib =
    eType === ET_DYN && !interp && (dtFlags1 & DF_1_PIE) === 0 && (sonameOff >= 0 || entryVaddr === 0);

  // Full RELRO check: BIND_NOW + PT_GNU_RELRO covers .got.plt / DT_PLTGOT
  const gotPltSec = sectionByName.get(".got.plt") || sectionByName.get(".got") || null;
  let isFullRelro = false;
  if (isBindNow && relroPhdr && relroPhdr.memsz > 0) {
    const relroStart = relroPhdr.vaddr;
    const relroEnd = relroPhdr.vaddr + relroPhdr.memsz;
    if (gotPltSec && gotPltSec.size > 0) {
      isFullRelro =
        gotPltSec.addr >= relroStart && gotPltSec.addr + gotPltSec.size <= relroEnd;
    } else if (dtPltGotVa) {
      isFullRelro = dtPltGotVa >= relroStart && dtPltGotVa < relroEnd;
    }
  }

  // ---- Parse .dynsym ----
  const dynsymSec = sections.find((s) => s.type === SHT_DYNSYM) || null;
  const dynsymOff = dynsymSec
    ? dynsymSec.offset
    : dtSymtabVa
      ? vaToFileOffset(dtSymtabVa)
      : -1;
  const dynsymEnt = dynsymSec ? dynsymSec.entsize || 24 : dtSyment || 24;
  let dynsymCount = 0;
  if (dynsymSec && dynsymEnt >= 24) {
    dynsymCount = Math.floor(dynsymSec.size / dynsymEnt);
  } else if (dynsymOff >= 0 && dtHashVa) {
    const hOff = vaToFileOffset(dtHashVa);
    if (hOff >= 0 && hOff + 8 <= buf.length) {
      dynsymCount = readU32(buf, hOff + 4); // nchain == symbol count
    }
  } else if (dynsymOff >= 0 && dynstrOff > dynsymOff) {
    // Fallback heuristic when section headers & DT_HASH are both absent
    dynsymCount = Math.floor((dynstrOff - dynsymOff) / dynsymEnt);
  }

  const dynsyms = [];
  const exportedSymbols = new Map(); // name -> sym (defined, non-local, non-hidden)
  if (dynsymOff >= 0 && dynsymCount > 0) {
    for (let i = 0; i < dynsymCount; i++) {
      const o = dynsymOff + i * dynsymEnt;
      if (o + 24 > buf.length) break;
      const stName = readU32(buf, o);
      const stInfo = buf[o + 4];
      const stOther = buf[o + 5];
      const stShndx = readU16(buf, o + 6);
      const stValue = readU64(buf, o + 8);
      const stSize = readU64(buf, o + 16);
      const bind = stInfo >>> 4;
      const type = stInfo & 0x0f;
      const visibility = stOther & 0x03;
      const name = readDynStr(stName);
      const isDefined = stShndx !== SHN_UNDEF && stValue !== 0;
      const sym = {
        index: i,
        name,
        bind,
        bindName: BIND_NAMES[bind] || `STB_${bind}`,
        type,
        typeName: TYPE_NAMES[type] || `STT_${type}`,
        visibility,
        visibilityName: VIS_NAMES[visibility] || `STV_${visibility}`,
        shndx: stShndx,
        value: stValue,
        size: stSize,
        isDefined,
        isUndef: stShndx === SHN_UNDEF,
        isFunc: type === STT_FUNC,
        isIfunc: type === STT_GNU_IFUNC,
      };
      dynsyms.push(sym);

      if (
        name &&
        isDefined &&
        (bind === STB_GLOBAL || bind === STB_WEAK) &&
        visibility !== STV_HIDDEN &&
        visibility !== STV_INTERNAL
      ) {
        const prev = exportedSymbols.get(name);
        // Prefer STB_GLOBAL over STB_WEAK if both appear in the same DSO
        if (!prev || (prev.bind === STB_WEAK && bind === STB_GLOBAL)) {
          exportedSymbols.set(name, sym);
        }
      }
    }
  }

  // ---- Parse .rela.plt and .rela.dyn ----
  function parseRelaRange(off, size, entsize = 24, sourceName = ".rela") {
    const out = [];
    if (off < 0 || size < 24 || entsize < 24) return out;
    const count = Math.floor(size / entsize);
    for (let i = 0; i < count; i++) {
      const o = off + i * entsize;
      if (o + 24 > buf.length) break;
      const rOffset = readU64(buf, o);
      const rInfo = buf.readBigUInt64LE(o + 8);
      const rAddend = readI64(buf, o + 16);
      const symIdx = Number(rInfo >> 32n);
      const relocType = Number(rInfo & 0xffffffffn);
      const sym = symIdx < dynsyms.length ? dynsyms[symIdx] : null;
      out.push({
        index: i,
        source: sourceName,
        rOffset,
        symIdx,
        relocType,
        relocTypeName: RELOC_NAMES[relocType] || `R_AARCH64_${relocType}`,
        rAddend,
        symName: sym ? sym.name : "",
        sym,
      });
    }
    return out;
  }

  const relaPltSec = sectionByName.get(".rela.plt") || null;
  const relaPltOff = relaPltSec
    ? relaPltSec.offset
    : dtJmpRelVa
      ? vaToFileOffset(dtJmpRelVa)
      : -1;
  const relaPltSize = relaPltSec ? relaPltSec.size : dtPltRelSz;
  const relaPltEnt = relaPltSec ? relaPltSec.entsize || 24 : 24;
  const relaPlt = parseRelaRange(relaPltOff, relaPltSize, relaPltEnt, ".rela.plt");

  const relaDynSec = sectionByName.get(".rela.dyn") || null;
  const relaDynOff = relaDynSec
    ? relaDynSec.offset
    : dtRelaVa
      ? vaToFileOffset(dtRelaVa)
      : -1;
  const relaDynSize = relaDynSec ? relaDynSec.size : dtRelaSz;
  const relaDynEnt = relaDynSec ? relaDynSec.entsize || 24 : dtRelaEnt || 24;
  const relaDyn = parseRelaRange(relaDynOff, relaDynSize, relaDynEnt, ".rela.dyn");

  const relaByGotOffset = new Map();
  for (const r of relaPlt) {
    relaByGotOffset.set(r.rOffset, r);
  }
  for (const r of relaDyn) {
    if (r.relocType === R_AARCH64_GLOB_DAT || r.relocType === R_AARCH64_JUMP_SLOT) {
      if (!relaByGotOffset.has(r.rOffset)) {
        relaByGotOffset.set(r.rOffset, r);
      }
    }
  }

  // ---- Decode AArch64 .plt / .plt.got Stubs Deterministically ----
  const pltStubs = [];
  const seenStubAddrs = new Set();

  function scanPltSection(sec, secLabel) {
    if (!sec || sec.size < 12 || sec.offset + sec.size > buf.length) return;
    const secStart = sec.offset;
    const secEnd = sec.offset + sec.size;
    let pos = secStart;
    while (pos + 12 <= secEnd) {
      const pc = sec.addr + (pos - secStart);
      const stub = decodeA64PltStub(buf, pos, secEnd, pc);
      if (stub) {
        const reloc = relaByGotOffset.get(stub.gotSlotVa) || null;
        // Skip PLT0 resolver header (its GOT load targets .got.plt[2], which has no JUMP_SLOT/GLOB_DAT reloc!)
        if (reloc && !seenStubAddrs.has(stub.addr)) {
          seenStubAddrs.add(stub.addr);
          pltStubs.push({
            ...stub,
            section: secLabel,
            reloc,
            relocType: reloc.relocType,
            relocTypeName: reloc.relocTypeName,
            symbolName: reloc.symName,
            symIdx: reloc.symIdx,
            sym: reloc.sym,
          });
          pos += stub.size;
          continue;
        }
      }
      pos += 4;
    }
  }

  scanPltSection(sectionByName.get(".plt"), ".plt");
  scanPltSection(sectionByName.get(".plt.got"), ".plt.got");
  scanPltSection(sectionByName.get(".iplt"), ".iplt");

  // Fallback for section-stripped ELFs: scan executable PT_LOAD segments for PLT stubs whose
  // decoded `gotSlotVa` matches an unmatched R_AARCH64_JUMP_SLOT relocation!
  if (pltStubs.length < relaPlt.filter((r) => r.relocType === R_AARCH64_JUMP_SLOT).length) {
    const matchedGotSlots = new Set(pltStubs.map((s) => s.gotSlotVa));
    for (const seg of loadSegments) {
      if ((seg.flags & PF_X) === 0 || seg.filesz < 12) continue;
      const segStart = seg.offset;
      const segEnd = Math.min(seg.offset + seg.filesz, buf.length);
      let pos = segStart;
      while (pos + 12 <= segEnd) {
        const pc = seg.vaddr + (pos - segStart);
        if (!seenStubAddrs.has(pc)) {
          const stub = decodeA64PltStub(buf, pos, segEnd, pc);
          if (stub && !matchedGotSlots.has(stub.gotSlotVa)) {
            const reloc = relaByGotOffset.get(stub.gotSlotVa);
            if (reloc && reloc.relocType === R_AARCH64_JUMP_SLOT) {
              seenStubAddrs.add(stub.addr);
              matchedGotSlots.add(stub.gotSlotVa);
              pltStubs.push({
                ...stub,
                section: ".plt(scan)",
                reloc,
                relocType: reloc.relocType,
                relocTypeName: reloc.relocTypeName,
                symbolName: reloc.symName,
                symIdx: reloc.symIdx,
                sym: reloc.sym,
              });
              pos += stub.size;
              continue;
            }
          }
        }
        pos += 4;
      }
    }
  }

  pltStubs.sort((a, b) => a.addr - b.addr);

  return {
    path: absPath,
    realPath: existsSync(absPath) ? realpathSync(absPath) : absPath,
    elfName: basename(absPath),
    soname,
    eType,
    elfType: eType === ET_DYN ? "ET_DYN" : "ET_EXEC",
    isPie,
    isSharedLib,
    entryVaddr,
    loadVaddr,
    buildId: buildIdInfo.buildId,
    buildIdSource: buildIdInfo.source,
    interp,
    needed,
    rpath,
    runpath,
    dtFlags,
    dtFlags1,
    isBindNow,
    isSymbolic,
    isFullRelro,
    dtPltGotVa,
    hasRelro: Boolean(relroPhdr),
    relroRange: relroPhdr ? { vaddr: relroPhdr.vaddr, memsz: relroPhdr.memsz } : null,
    loadSegments,
    sections,
    sectionByName,
    dynsyms,
    exportedSymbols,
    relaPlt,
    relaDyn,
    relaByGotOffset,
    pltStubs,
    hasDynamic: dynEntries.length > 0,
  };
}

// ---- Shared Library Search Path Resolution ----

function expandOrigin(rawPath, originDir) {
  return rawPath.replace(/\$ORIGIN|\$\{ORIGIN\}/g, originDir);
}

function findSharedLibrary(soname, callerDso, options = {}) {
  const { sysroot = null, libPaths = [] } = options;
  if (isAbsolute(soname)) {
    if (sysroot) {
      const inSysroot = join(sysroot, soname);
      if (existsSync(inSysroot)) return resolve(inSysroot);
    }
    if (existsSync(soname)) return resolve(soname);
    return null;
  }

  const originDir = dirname(callerDso.path);
  const searchDirs = [];

  // 1. DT_RPATH (only if DT_RUNPATH is absent, per ELF spec)
  if (callerDso.runpath.length === 0 && callerDso.rpath.length > 0) {
    for (const p of callerDso.rpath) searchDirs.push(resolve(expandOrigin(p, originDir)));
  }
  // 2. Explicit --lib-path dirs
  for (const p of libPaths) searchDirs.push(resolve(p));
  // 3. DT_RUNPATH
  for (const p of callerDso.runpath) searchDirs.push(resolve(expandOrigin(p, originDir)));
  // 4. Caller's own directory (convenience for co-located build dirs)
  searchDirs.push(originDir);
  // 5. --sysroot standard AArch64 Linux library directories
  if (sysroot) {
    const sr = resolve(sysroot);
    for (const rel of [
      "lib",
      "usr/lib",
      "usr/local/lib",
      "lib/aarch64-linux-gnu",
      "usr/lib/aarch64-linux-gnu",
      "lib64",
      "usr/lib64",
    ]) {
      searchDirs.push(join(sr, rel));
    }
  }

  const seenDirs = new Set();
  for (const dir of searchDirs) {
    if (seenDirs.has(dir)) continue;
    seenDirs.add(dir);
    const candidate = join(dir, soname);
    if (existsSync(candidate)) {
      return resolve(candidate);
    }
  }
  return null;
}

/**
 * Resolve the complete Multi-ELF dependency closure (`main` + `preloadLibs` + BFS `DT_NEEDED`)
 * and map every AArch64 `.plt` / `.plt.got` stub deterministically to its target
 * `(targetDsoIndex, targetSoname, symbolName, targetElfVa)` with exact ELF64
 * `STB_GLOBAL`/`STB_WEAK`/`STV_PROTECTED`/`DF_BIND_NOW`/interposition policies.
 */
export function resolveMultiElfGraph(mainElfPath, options = {}) {
  const {
    sysroot = null,
    libPaths = [],
    extraLibs = [],
    preloadLibs = [],
    bindMode = "auto", // "static" | "guarded" | "bind_now_guarded" | "auto"
    interpositionSafe = false,
  } = options;

  const dsos = [];
  const dsoByRealPath = new Map();
  const dsoBySoname = new Map();
  const missingLibs = [];
  const missingLibSet = new Set();

  function addDso(elfPath, role) {
    const absPath = resolve(elfPath);
    const rp = existsSync(absPath) ? realpathSync(absPath) : absPath;
    if (dsoByRealPath.has(rp)) return dsoByRealPath.get(rp);
    const parsed = parseDynamicElf(absPath);
    const dso = {
      dsoIndex: dsos.length,
      role,
      ...parsed,
    };
    dsos.push(dso);
    dsoByRealPath.set(rp, dso);
    if (dso.soname && !dsoBySoname.has(dso.soname)) {
      dsoBySoname.set(dso.soname, dso);
    }
    if (!dsoBySoname.has(dso.elfName)) {
      dsoBySoname.set(dso.elfName, dso);
    }
    return dso;
  }

  // 1. Main executable is always DSO 0
  const mainDso = addDso(mainElfPath, "main");

  // 2. LD_PRELOAD libraries immediately follow main in global BFS symbol scope
  for (const p of preloadLibs) {
    addDso(p, "preload");
  }

  // 3. Explicit extra libraries (e.g. bundled .so passed directly on CLI)
  const preloadedExtras = new Map();
  for (const p of extraLibs) {
    const parsed = parseDynamicElf(p);
    preloadedExtras.set(parsed.soname, resolve(p));
    preloadedExtras.set(parsed.elfName, resolve(p));
  }

  // 4. Standard ELF BFS over DT_NEEDED
  for (let i = 0; i < dsos.length; i++) {
    const cur = dsos[i];
    for (const neededName of cur.needed) {
      if (dsoBySoname.has(neededName)) continue;
      let resolvedPath = preloadedExtras.get(neededName) || null;
      if (!resolvedPath) {
        resolvedPath = findSharedLibrary(neededName, cur, { sysroot, libPaths });
      }
      if (resolvedPath) {
        const child = addDso(resolvedPath, "shared_lib");
        if (!dsoBySoname.has(neededName)) dsoBySoname.set(neededName, child);
      } else if (!missingLibSet.has(neededName)) {
        missingLibSet.add(neededName);
        missingLibs.push({
          soname: neededName,
          requestedBy: cur.soname,
        });
      }
    }
  }

  // Also add any explicit extraLibs not referenced by DT_NEEDED
  for (const p of extraLibs) {
    addDso(p, "shared_lib");
  }

  // ---- ELF Global BFS Symbol Resolver ----
  function resolveSymbol(callerDso, symName) {
    if (!symName) return null;

    // Self-resolution for DF_SYMBOLIC or STV_PROTECTED definitions inside caller DSO
    const selfSym = callerDso.exportedSymbols.get(symName);
    if (
      selfSym &&
      selfSym.isDefined &&
      (callerDso.isSymbolic || selfSym.visibility === STV_PROTECTED)
    ) {
      return {
        targetDso: callerDso,
        targetSym: selfSym,
        resolutionRule: callerDso.isSymbolic ? "df_symbolic_self" : "stv_protected_self",
        weakOverridden: false,
        shadowedCandidates: [],
      };
    }

    let firstGlobal = null;
    let firstWeak = null;
    const candidates = [];

    for (const dso of dsos) {
      const sym = dso.exportedSymbols.get(symName);
      if (!sym || !sym.isDefined) continue;
      candidates.push({ dso, sym });
      if (sym.bind === STB_GLOBAL && !firstGlobal) {
        firstGlobal = { dso, sym };
      } else if (sym.bind === STB_WEAK && !firstWeak) {
        firstWeak = { dso, sym };
      }
    }

    if (firstGlobal) {
      const weakOverridden = Boolean(
        firstWeak && firstWeak.dso.dsoIndex < firstGlobal.dso.dsoIndex
      );
      return {
        targetDso: firstGlobal.dso,
        targetSym: firstGlobal.sym,
        resolutionRule: weakOverridden ? "global_overrides_weak" : "bfs_global",
        weakOverridden,
        shadowedCandidates: candidates
          .filter((c) => c.dso.dsoIndex !== firstGlobal.dso.dsoIndex)
          .map((c) => ({
            dsoIndex: c.dso.dsoIndex,
            soname: c.dso.soname,
            bindName: c.sym.bindName,
            value: c.sym.value,
          })),
      };
    }

    if (firstWeak) {
      return {
        targetDso: firstWeak.dso,
        targetSym: firstWeak.sym,
        resolutionRule: "bfs_weak",
        weakOverridden: false,
        shadowedCandidates: candidates
          .filter((c) => c.dso.dsoIndex !== firstWeak.dso.dsoIndex)
          .map((c) => ({
            dsoIndex: c.dso.dsoIndex,
            soname: c.dso.soname,
            bindName: c.sym.bindName,
            value: c.sym.value,
          })),
      };
    }

    return null;
  }

  // ---- Resolve every PLT stub across every DSO ----
  const pltResolutions = [];
  let totalPltStubs = 0;
  let resolvedPltStubs = 0;
  let unresolvedPltStubs = 0;
  let directCallStubs = 0;
  let relroWitnessStubs = 0;
  let gotGuardedStubs = 0;
  let ifuncStubs = 0;
  let crossDsoStubs = 0;
  let intraDsoPltStubs = 0;
  let weakBoundStubs = 0;

  for (const callerDso of dsos) {
    for (const stub of callerDso.pltStubs) {
      totalPltStubs++;
      const res = resolveSymbol(callerDso, stub.symbolName);

      if (!res) {
        unresolvedPltStubs++;
        pltResolutions.push({
          callerDsoIndex: callerDso.dsoIndex,
          callerSoname: callerDso.soname,
          pltVa: stub.addr,
          pltSize: stub.size,
          pltSection: stub.section,
          pltPattern: stub.pattern,
          gotSlotVa: stub.gotSlotVa,
          relocType: stub.relocType,
          relocTypeName: stub.relocTypeName,
          symbolName: stub.symbolName,
          callerSymBind: stub.sym ? stub.sym.bindName : "UNKNOWN",
          resolved: false,
          unresolvedReason: missingLibs.length > 0 ? "external_dso_not_loaded" : "symbol_not_found",
          targetDsoIndex: -1,
          targetSoname: null,
          targetElfVa: 0,
          targetSymBind: null,
          targetSymVisibility: null,
          targetSymType: null,
          isCrossDso: false,
          isIfunc: false,
          interposable: true,
          isBindNow: callerDso.isBindNow,
          isFullRelro: callerDso.isFullRelro,
          bindPolicy: "unresolved_dispatch",
          resolutionRule: "unresolved",
        });
        continue;
      }

      const { targetDso, targetSym, resolutionRule, weakOverridden, shadowedCandidates } = res;
      const isCrossDso = targetDso.dsoIndex !== callerDso.dsoIndex;
      const isIfunc = targetSym.isIfunc;
      const interposable =
        targetSym.visibility === STV_DEFAULT &&
        !callerDso.isSymbolic &&
        !(targetDso.dsoIndex === callerDso.dsoIndex && targetSym.visibility === STV_PROTECTED);

      let bindPolicy;
      if (isIfunc) {
        bindPolicy = "ifunc_dispatch";
        ifuncStubs++;
      } else if (bindMode === "static") {
        bindPolicy = "direct_call";
        directCallStubs++;
      } else if (bindMode === "guarded") {
        if (!interposable) {
          bindPolicy = "direct_call";
          directCallStubs++;
        } else {
          bindPolicy = "got_guarded_call";
          gotGuardedStubs++;
        }
      } else if (bindMode === "bind_now_guarded") {
        if (!interposable) {
          bindPolicy = "direct_call";
          directCallStubs++;
        } else if (callerDso.isBindNow && callerDso.isFullRelro) {
          bindPolicy = "relro_witness_call";
          relroWitnessStubs++;
        } else {
          bindPolicy = "got_guarded_call";
          gotGuardedStubs++;
        }
      } else {
        // "auto": direct when non-interposable or closed-world sealed;
        // Full-RELRO witness when BIND_NOW+RELRO + interpositionSafe; GOT guard otherwise when interpositionSafe
        if (!interposable) {
          bindPolicy = "direct_call";
          directCallStubs++;
        } else if (interpositionSafe) {
          if (callerDso.isBindNow && callerDso.isFullRelro) {
            bindPolicy = "relro_witness_call";
            relroWitnessStubs++;
          } else {
            bindPolicy = "got_guarded_call";
            gotGuardedStubs++;
          }
        } else {
          bindPolicy = "direct_call";
          directCallStubs++;
        }
      }

      resolvedPltStubs++;
      if (isCrossDso) crossDsoStubs++;
      else intraDsoPltStubs++;
      if (targetSym.bind === STB_WEAK) weakBoundStubs++;

      pltResolutions.push({
        callerDsoIndex: callerDso.dsoIndex,
        callerSoname: callerDso.soname,
        pltVa: stub.addr,
        pltSize: stub.size,
        pltSection: stub.section,
        pltPattern: stub.pattern,
        gotSlotVa: stub.gotSlotVa,
        relocType: stub.relocType,
        relocTypeName: stub.relocTypeName,
        symbolName: stub.symbolName,
        callerSymBind: stub.sym ? stub.sym.bindName : "UNKNOWN",
        resolved: true,
        unresolvedReason: null,
        targetDsoIndex: targetDso.dsoIndex,
        targetSoname: targetDso.soname,
        targetElfVa: targetSym.value,
        targetSymSize: targetSym.size,
        targetSymBind: targetSym.bindName,
        targetSymVisibility: targetSym.visibilityName,
        targetSymType: targetSym.typeName,
        isCrossDso,
        isIfunc,
        interposable,
        isBindNow: callerDso.isBindNow,
        isFullRelro: callerDso.isFullRelro,
        bindPolicy,
        resolutionRule,
        weakOverridden,
        shadowedCandidates,
      });
    }
  }

  // Resolution rate among stubs targeting loaded DSOs vs all stubs
  const pltResolutionPct =
    totalPltStubs > 0 ? Number(((100 * resolvedPltStubs) / totalPltStubs).toFixed(2)) : 100;

  return {
    mainDso,
    dsos,
    missingLibs,
    pltResolutions,
    bindMode,
    interpositionSafe,
    stats: {
      dsoCount: dsos.length,
      missingLibCount: missingLibs.length,
      totalPltStubs,
      resolvedPltStubs,
      unresolvedPltStubs,
      pltResolutionPct,
      crossDsoStubs,
      intraDsoPltStubs,
      directCallStubs,
      relroWitnessStubs,
      gotGuardedStubs,
      ifuncStubs,
      weakBoundStubs,
    },
  };
}

// ---- CLI ----

function parseCli(argv) {
  const opts = {
    elfPath: null,
    sysroot: null,
    libPaths: [],
    extraLibs: [],
    preloadLibs: [],
    bindMode: "auto",
    interpositionSafe: false,
    json: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--sysroot") opts.sysroot = argv[++i];
    else if (a === "--lib-path" || a === "-L") opts.libPaths.push(argv[++i]);
    else if (a === "--lib" || a === "-l") opts.extraLibs.push(argv[++i]);
    else if (a === "--preload") opts.preloadLibs.push(argv[++i]);
    else if (a === "--bind-mode") opts.bindMode = argv[++i];
    else if (a === "--interposition-safe") opts.interpositionSafe = true;
    else if (a === "--json") opts.json = true;
    else if (a === "--help" || a === "-h") {
      console.log(
        "Usage: node so_plt_resolve.mjs <main-elf> [--sysroot <dir>] [--lib-path <dir>] " +
          "[--lib <so>] [--preload <so>] [--bind-mode auto|static|guarded|bind_now_guarded] " +
          "[--interposition-safe] [--json]"
      );
      process.exit(0);
    } else if (!a.startsWith("-") && !opts.elfPath) {
      opts.elfPath = a;
    } else {
      throw new Error(`Unknown option: ${a}`);
    }
  }
  return opts;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const opts = parseCli(process.argv.slice(2));
  if (!opts.elfPath) {
    console.error("Error: specify <main-elf>");
    process.exit(2);
  }
  const graph = resolveMultiElfGraph(opts.elfPath, opts);
  if (opts.json) {
    const summary = {
      stats: graph.stats,
      dsos: graph.dsos.map((d) => ({
        dsoIndex: d.dsoIndex,
        role: d.role,
        soname: d.soname,
        path: d.path,
        elfType: d.elfType,
        buildId: d.buildId,
        isBindNow: d.isBindNow,
        isFullRelro: d.isFullRelro,
        needed: d.needed,
        pltStubCount: d.pltStubs.length,
        exportedSymbolCount: d.exportedSymbols.size,
      })),
      missingLibs: graph.missingLibs,
      pltResolutions: graph.pltResolutions,
    };
    console.log(JSON.stringify(summary, null, 2));
  } else {
    console.log(`=== AArch64 Multi-ELF PLT/GOT Resolution (${graph.mainDso.elfName}) ===`);
    console.log(
      `DSOs: ${graph.stats.dsoCount} | Missing: ${graph.stats.missingLibCount} | ` +
        `PLT stubs: ${graph.stats.resolvedPltStubs}/${graph.stats.totalPltStubs} (${graph.stats.pltResolutionPct}%) ` +
        `[direct=${graph.stats.directCallStubs}, relro=${graph.stats.relroWitnessStubs}, got_guard=${graph.stats.gotGuardedStubs}, unresolved=${graph.stats.unresolvedPltStubs}]`
    );
    for (const d of graph.dsos) {
      console.log(
        `  [dso ${d.dsoIndex}] ${d.soname} (${d.role}, ${d.elfType}, build_id=${d.buildId.slice(0, 12)}.., ` +
          `bind_now=${d.isBindNow}, full_relro=${d.isFullRelro}, plt=${d.pltStubs.length}, exports=${d.exportedSymbols.size})`
      );
    }
    if (graph.missingLibs.length > 0) {
      console.log("  Missing external DSOs:", graph.missingLibs.map((m) => m.soname).join(", "));
    }
    for (const r of graph.pltResolutions) {
      const dst = r.resolved
        ? `-> [dso ${r.targetDsoIndex}] ${r.targetSoname}!${r.symbolName}@0x${r.targetElfVa.toString(16)} (${r.targetSymBind}, ${r.bindPolicy})`
        : `-> UNRESOLVED (${r.unresolvedReason})`;
      console.log(
        `    [dso ${r.callerDsoIndex}] plt=0x${r.pltVa.toString(16)} (${r.pltPattern}) got=0x${r.gotSlotVa.toString(16)} ${r.symbolName} ${dst}`
      );
    }
  }
}
