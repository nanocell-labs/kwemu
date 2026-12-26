// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//
// ELF64 AArch64 Parser & Whole-Function Discovery Engine
// Discovers functions via:
//   1. .symtab / .dynsym (STT_FUNC) when unstripped
//   2. .eh_frame DWARF CIE/FDE table (exact [pc_begin, pc_end) even on stripped ELFs!)
//   3. BL call-target scan fallback for any remaining leaf functions without FDEs

import { readFileSync } from "node:fs";

const ELF_MAGIC = 0x464c457f;
const EM_AARCH64 = 183;
const PT_LOAD = 1;
const SHT_SYMTAB = 2;
const SHT_DYNSYM = 11;
const STT_FUNC = 2;

export const PF_X = 1;
export const PF_W = 2;
export const PF_R = 4;

// DWARF Exception Header Encoding (LSB specification)
const DW_EH_PE_FORMAT_MASK = 0x0f;
const DW_EH_PE_APP_MASK = 0x70;
const DW_EH_PE_OMIT = 0xff;
const DW_EH_PE_ABSPTR = 0x00;
const DW_EH_PE_ULEB128 = 0x01;
const DW_EH_PE_UDATA2 = 0x02;
const DW_EH_PE_UDATA4 = 0x03;
const DW_EH_PE_UDATA8 = 0x04;
const DW_EH_PE_SLEB128 = 0x09;
const DW_EH_PE_SDATA2 = 0x0a;
const DW_EH_PE_SDATA4 = 0x0b;
const DW_EH_PE_SDATA8 = 0x0c;
const DW_EH_PE_PCREL = 0x10;
const DW_EH_PE_TEXTREL = 0x20;
const DW_EH_PE_DATAREL = 0x30;
const DW_EH_PE_INDIRECT = 0x80;

function readU16(buf, off) {
  return buf.readUInt16LE(off);
}
function readU32(buf, off) {
  return buf.readUInt32LE(off);
}
function readI32(buf, off) {
  return buf.readInt32LE(off);
}
function readU64(buf, off) {
  return Number(buf.readBigUInt64LE(off));
}
function readI64(buf, off) {
  return Number(buf.readBigInt64LE(off));
}

function readCString(buf, off) {
  let end = off;
  while (end < buf.length && buf[end] !== 0) end++;
  return buf.toString("utf8", off, end);
}

function readULEB128(buf, pos) {
  let result = 0n;
  let shift = 0n;
  while (pos < buf.length) {
    const b = buf[pos++];
    result |= BigInt(b & 0x7f) << shift;
    if ((b & 0x80) === 0) break;
    shift += 7n;
  }
  return { val: Number(result), pos };
}

function readSLEB128(buf, pos) {
  let result = 0n;
  let shift = 0n;
  let b = 0;
  while (pos < buf.length) {
    b = buf[pos++];
    result |= BigInt(b & 0x7f) << shift;
    shift += 7n;
    if ((b & 0x80) === 0) break;
  }
  if (b & 0x40) {
    result |= (~0n) << shift;
  }
  return { val: Number(result), pos };
}

function readEncodedPtr(buf, pos, enc, pcAddr, dataRelBase = 0) {
  if (enc === DW_EH_PE_OMIT) return { val: 0, pos };
  const fmt = enc & DW_EH_PE_FORMAT_MASK;
  const app = enc & DW_EH_PE_APP_MASK;
  let val = 0;
  switch (fmt) {
    case DW_EH_PE_ABSPTR:
    case DW_EH_PE_UDATA8:
      val = readU64(buf, pos);
      pos += 8;
      break;
    case DW_EH_PE_SDATA8:
      val = readI64(buf, pos);
      pos += 8;
      break;
    case DW_EH_PE_UDATA4:
      val = readU32(buf, pos);
      pos += 4;
      break;
    case DW_EH_PE_SDATA4:
      val = readI32(buf, pos);
      pos += 4;
      break;
    case DW_EH_PE_UDATA2:
      val = readU16(buf, pos);
      pos += 2;
      break;
    case DW_EH_PE_SDATA2:
      val = buf.readInt16LE(pos);
      pos += 2;
      break;
    case DW_EH_PE_ULEB128: {
      const r = readULEB128(buf, pos);
      val = r.val;
      pos = r.pos;
      break;
    }
    case DW_EH_PE_SLEB128: {
      const r = readSLEB128(buf, pos);
      val = r.val;
      pos = r.pos;
      break;
    }
    default:
      throw new Error(`Unsupported DW_EH_PE format 0x${enc.toString(16)}`);
  }
  if (app === DW_EH_PE_PCREL) {
    val = pcAddr + val;
  } else if (app === DW_EH_PE_DATAREL) {
    val = dataRelBase + val;
  }
  return { val, pos };
}

function parseEhFrame(buf, sec) {
  const fdes = [];
  if (!sec || sec.size === 0) return fdes;
  const baseOff = sec.offset;
  const endOff = baseOff + sec.size;
  const baseVa = sec.addr;
  const cies = new Map(); // cieOff -> { fdeEnc, lsdaEnc, hasAugLen }

  let pos = baseOff;
  while (pos + 4 <= endOff) {
    const recStart = pos;
    let length = readU32(buf, pos);
    pos += 4;
    if (length === 0) break;
    if (length === 0xffffffff) {
      length = readU64(buf, pos);
      pos += 8;
    }
    const recEnd = pos + length;
    if (recEnd > endOff) break;

    const cieIdOff = pos;
    const cieId = readU32(buf, pos);
    pos += 4;

    if (cieId === 0) {
      // CIE
      const version = buf[pos++];
      const augStr = readCString(buf, pos);
      pos += augStr.length + 1;
      if (version >= 4) {
        pos += 2; // address_size, segment_size
      }
      pos = readULEB128(buf, pos).pos; // code_alignment_factor
      pos = readSLEB128(buf, pos).pos; // data_alignment_factor
      if (version === 1) {
        pos += 1;
      } else {
        pos = readULEB128(buf, pos).pos;
      }

      let fdeEnc = DW_EH_PE_ABSPTR;
      let lsdaEnc = DW_EH_PE_OMIT;
      let hasAugLen = false;
      if (augStr.startsWith("z")) {
        hasAugLen = true;
        const augLenR = readULEB128(buf, pos);
        pos = augLenR.pos;
        const augEnd = pos + augLenR.val;
        for (let i = 1; i < augStr.length && pos < augEnd; i++) {
          const ch = augStr[i];
          if (ch === "R") {
            fdeEnc = buf[pos++];
          } else if (ch === "L") {
            lsdaEnc = buf[pos++];
          } else if (ch === "P") {
            const pEnc = buf[pos++];
            const pcHere = baseVa + (pos - baseOff);
            pos = readEncodedPtr(buf, pos, pEnc & ~DW_EH_PE_INDIRECT, pcHere, baseVa).pos;
          } else if (ch === "S" || ch === "B") {
            // signal frame / B-key marker, no payload
          }
        }
      }
      cies.set(recStart, { fdeEnc, lsdaEnc, hasAugLen });
    } else {
      // FDE: cie_pointer is offset back from cieIdOff
      const cieOff = cieIdOff - cieId;
      const cie = cies.get(cieOff);
      if (cie) {
        const enc = cie.fdeEnc & ~DW_EH_PE_INDIRECT;
        const pcHere = baseVa + (pos - baseOff);
        const startR = readEncodedPtr(buf, pos, enc, pcHere, baseVa);
        pos = startR.pos;
        // Range uses only the format bits (never PCREL)
        const rangeEnc = enc & DW_EH_PE_FORMAT_MASK;
        const rangeR = readEncodedPtr(buf, pos, rangeEnc, 0, 0);
        if (startR.val !== 0 && rangeR.val > 0) {
          fdes.push({
            addr: startR.val,
            size: rangeR.val,
          });
        }
      }
    }
    pos = recEnd;
  }
  return fdes;
}

export function parseElf(path) {
  const buf = readFileSync(path);
  if (buf.length < 64 || readU32(buf, 0) !== ELF_MAGIC) {
    throw new Error(`Not an ELF binary: ${path}`);
  }
  if (buf[4] !== 2 || buf[5] !== 1) {
    throw new Error(`Expected ELF64 little-endian: ${path}`);
  }
  const eMachine = readU16(buf, 18);
  if (eMachine !== EM_AARCH64) {
    throw new Error(`Expected AArch64 (EM_AARCH64=183), got ${eMachine}: ${path}`);
  }

  const entry = readU64(buf, 24);
  const phoff = readU64(buf, 32);
  const shoff = readU64(buf, 40);
  const phentsize = readU16(buf, 54);
  const phnum = readU16(buf, 56);
  const shentsize = readU16(buf, 58);
  const shnum = readU16(buf, 60);
  const shstrndx = readU16(buf, 62);

  // Program headers
  const segments = [];
  for (let i = 0; i < phnum; i++) {
    const o = phoff + i * phentsize;
    const type = readU32(buf, o);
    const flags = readU32(buf, o + 4);
    const offset = readU64(buf, o + 8);
    const vaddr = readU64(buf, o + 16);
    const filesz = readU64(buf, o + 32);
    const memsz = readU64(buf, o + 40);
    const align = readU64(buf, o + 48);
    if (type === PT_LOAD) {
      segments.push({ flags, offset, vaddr, filesz, memsz, align });
    }
  }

  // Section headers
  const rawSections = [];
  for (let i = 0; i < shnum; i++) {
    const o = shoff + i * shentsize;
    rawSections.push({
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

  const shstrSec = rawSections[shstrndx];
  const sections = rawSections.map((s) => ({
    ...s,
    name: shstrSec ? readCString(buf, shstrSec.offset + s.nameOff) : "",
  }));

  const sectionByName = new Map();
  for (const s of sections) {
    if (s.name) sectionByName.set(s.name, s);
  }

  const textSec = sectionByName.get(".text");
  const rodataSec = sectionByName.get(".rodata");
  const ehFrameSec = sectionByName.get(".eh_frame");

  // Helper: read bytes at guest VA
  function readVA(va, len) {
    for (const seg of segments) {
      if (va >= seg.vaddr && va + len <= seg.vaddr + seg.filesz) {
        const off = seg.offset + (va - seg.vaddr);
        return buf.subarray(off, off + len);
      }
    }
    return null;
  }

  function isReadOnlyText(va) {
    for (const seg of segments) {
      if (va >= seg.vaddr && va < seg.vaddr + seg.memsz) {
        return (seg.flags & PF_X) !== 0 && (seg.flags & PF_W) === 0;
      }
    }
    return false;
  }

  // 1. Discover functions from .symtab / .dynsym
  const symFuncs = new Map(); // addr -> { name, addr, size, source }
  const symNames = new Map(); // addr -> name (even when st_size == 0)
  const symAliases = new Map(); // name -> addr
  let hasSymtab = false;
  for (const sec of sections) {
    if (sec.type !== SHT_SYMTAB && sec.type !== SHT_DYNSYM) continue;
    if (sec.type === SHT_SYMTAB) hasSymtab = true;
    const strSec = sections[sec.link];
    if (!strSec || sec.entsize === 0) continue;
    const count = Math.floor(sec.size / sec.entsize);
    for (let i = 0; i < count; i++) {
      const o = sec.offset + i * sec.entsize;
      const stName = readU32(buf, o);
      const stInfo = buf[o + 4];
      const stType = stInfo & 0x0f;
      const stValue = readU64(buf, o + 8);
      const stSize = readU64(buf, o + 16);
      if (stType === STT_FUNC && stValue !== 0) {
        const name = readCString(buf, strSec.offset + stName) || `fn_${stValue.toString(16)}`;
        if (!symAliases.has(name)) symAliases.set(name, stValue);
        if (!symNames.has(stValue) || symNames.get(stValue).startsWith("__")) {
          symNames.set(stValue, name);
        }
        if (stSize > 0) {
          const prev = symFuncs.get(stValue);
          if (!prev || (prev.name.startsWith("__") && !name.startsWith("__")) || prev.name.includes(".")) {
            symFuncs.set(stValue, {
              name,
              addr: stValue,
              size: stSize,
              source: "symtab",
            });
          }
        }
      }
    }
  }

  // 2. Discover functions from .eh_frame FDEs (works even when stripped!)
  const fdes = parseEhFrame(buf, ehFrameSec);
  const funcMap = new Map(symFuncs);
  let ehFrameAdded = 0;
  for (const fde of fdes) {
    if (!funcMap.has(fde.addr)) {
      funcMap.set(fde.addr, {
        name: symNames.get(fde.addr) || `sub_${fde.addr.toString(16)}`,
        addr: fde.addr,
        size: fde.size,
        source: "eh_frame",
      });
      ehFrameAdded++;
    }
  }

  // 3. Scan .text for direct BL targets not yet in funcMap (covers tiny leaf functions without FDEs)
  let blAdded = 0;
  if (textSec) {
    const textStart = textSec.addr;
    const textEnd = textSec.addr + textSec.size;
    const knownStarts = new Set(funcMap.keys());
    const blTargets = new Set();
    for (let off = 0; off + 4 <= textSec.size; off += 4) {
      const word = readU32(buf, textSec.offset + off);
      if ((word >>> 26) === 0b100101) {
        // BL imm26
        let imm26 = word & 0x03ffffff;
        if (imm26 & 0x02000000) imm26 -= 0x04000000;
        const target = textStart + off + imm26 * 4;
        if (target >= textStart && target < textEnd && !knownStarts.has(target)) {
          blTargets.add(target);
        }
      }
    }
    if (blTargets.size > 0) {
      const allStarts = [...knownStarts, ...blTargets, textEnd].sort((a, b) => a - b);
      // Avoid splitting inside an existing known function
      const sortedKnown = [...funcMap.values()].sort((a, b) => a.addr - b.addr);
      const insideKnown = (pc) => {
        for (const fn of sortedKnown) {
          if (pc >= fn.addr && pc < fn.addr + fn.size) return true;
          if (fn.addr > pc) break;
        }
        return false;
      };
      for (const target of blTargets) {
        if (insideKnown(target)) continue;
        const idx = allStarts.indexOf(target);
        const nextBoundary = idx + 1 < allStarts.length ? allStarts[idx + 1] : textEnd;
        const size = nextBoundary - target;
        if (size >= 4 && size <= 65536) {
          funcMap.set(target, {
            name: symNames.get(target) || `leaf_${target.toString(16)}`,
            addr: target,
            size,
            source: "bl_scan",
          });
          blAdded++;
        }
      }
    }
  }

  // Sort functions by address and filter to valid .text code
  const functions = [...funcMap.values()]
    .filter((fn) => fn.size >= 4 && readVA(fn.addr, fn.size) !== null)
    .sort((a, b) => a.addr - b.addr);

  const funcByAddr = new Map();
  const funcByName = new Map();
  for (const fn of functions) {
    funcByAddr.set(fn.addr, fn);
    if (!funcByName.has(fn.name)) funcByName.set(fn.name, fn);
  }
  for (const [alias, addr] of symAliases.entries()) {
    const fn = funcByAddr.get(addr);
    if (fn && !funcByName.has(alias)) funcByName.set(alias, fn);
  }

  return {
    path,
    buf,
    entry,
    segments,
    sections,
    textSec,
    rodataSec,
    ehFrameSec,
    hasSymtab,
    fdeCount: fdes.length,
    ehFrameAdded,
    blAdded,
    functions,
    funcByAddr,
    funcByName,
    readVA,
    isReadOnlyText,
  };
}
