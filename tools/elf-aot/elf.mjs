// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//
// ELF64 AArch64 Parser & Whole-Function Discovery Engine
// Supports both ET_EXEC (static) and ET_DYN (PIE executables & shared libraries).
// Extracts .note.gnu.build-id (with deterministic executable-PT_LOAD SHA-256 fallback)
// and discovers functions via:
//   1. .symtab / .dynsym (STT_FUNC) when present
//   2. .eh_frame DWARF CIE/FDE table (exact [pc_begin, pc_end) even on stripped ELFs)
//   3. .plt / .plt.got stubs (for dynamically-linked PIE / shared libraries)
//   4. e_entry (_start), direct BL targets, and cross-function tail-B targets

import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";

const ELF_MAGIC = 0x464c457f;
const EM_AARCH64 = 183;
export const ET_EXEC = 2;
export const ET_DYN = 3;
const PT_LOAD = 1;
const PT_NOTE = 4;
const NT_GNU_BUILD_ID = 3;
const SHT_SYMTAB = 2;
const SHT_RELA = 4;
const SHT_NOTE = 7;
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

function alignUp(val, align) {
  return (val + (align - 1)) & ~(align - 1);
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

function readEncodedPtr(buf, pos, enc, pcAddr, dataRelBase = 0, textRelBase = 0) {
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
  } else if (app === DW_EH_PE_TEXTREL) {
    val = textRelBase + val;
  }
  return { val, pos };
}

function tryParseGnuBuildIdNotes(buf, start, end, align) {
  let pos = start;
  while (pos + 12 <= end) {
    const namesz = buf.readUInt32LE(pos);
    const descsz = buf.readUInt32LE(pos + 4);
    const noteType = buf.readUInt32LE(pos + 8);
    if (namesz > 1024 || descsz > 1024) return null;
    const nameOff = pos + 12;
    const nameAligned = alignUp(namesz, align);
    const descOff = nameOff + nameAligned;
    const descAligned = alignUp(descsz, align);
    const nextPos = descOff + descAligned;
    if (nameOff + namesz > end || descOff + descsz > end || nextPos > end) {
      return null;
    }
    if (noteType === NT_GNU_BUILD_ID && namesz >= 3 && descsz > 0) {
      let nameEnd = nameOff + namesz;
      while (nameEnd > nameOff && buf[nameEnd - 1] === 0) nameEnd--;
      const name = buf.toString("ascii", nameOff, nameEnd);
      if (name === "GNU") {
        const desc = buf.subarray(descOff, descOff + descsz);
        return {
          buildId: desc.toString("hex"),
          source: "gnu_build_id",
          noteBytes: descsz,
        };
      }
    }
    if (nextPos <= pos) return null;
    pos = nextPos;
  }
  return null;
}

/**
 * Extract `NT_GNU_BUILD_ID` from ELF64 `PT_NOTE` (or `.note.gnu.build-id` section),
 * falling back to deterministic SHA-256 over executable `PT_LOAD` (`PF_X`) segments
 * byte-for-byte identical to `nanocell-os/src/wasm_os/aot_pack.rs`.
 */
export function extractBuildId(buf, noteSections = null) {
  if (!Buffer.isBuffer(buf)) buf = Buffer.from(buf);
  if (buf.length < 64 || readU32(buf, 0) !== ELF_MAGIC) {
    throw new Error("Invalid ELF header magic");
  }
  if (buf[4] !== 2 || buf[5] !== 1) {
    throw new Error("Expected ELF64 little-endian binary");
  }
  const eMachine = readU16(buf, 18);
  if (eMachine !== EM_AARCH64) {
    throw new Error(`Expected EM_AARCH64 (183), got ${eMachine}`);
  }

  const phoff = readU64(buf, 32);
  const phentsize = readU16(buf, 54);
  const phnum = readU16(buf, 56);
  if (phentsize < 56 || phoff + phnum * phentsize > buf.length) {
    throw new Error("Corrupt ELF program header table");
  }

  const execLoads = [];
  for (let i = 0; i < phnum; i++) {
    const o = phoff + i * phentsize;
    const pType = readU32(buf, o);
    const pFlags = readU32(buf, o + 4);
    const pOffset = readU64(buf, o + 8);
    const pVaddr = buf.readBigUInt64LE(o + 16);
    const pFilesz = readU64(buf, o + 32);
    const pAlign = readU64(buf, o + 48);

    if (pType === PT_NOTE && pFilesz >= 12 && pOffset + pFilesz <= buf.length) {
      const start = pOffset;
      const end = pOffset + pFilesz;
      const found =
        tryParseGnuBuildIdNotes(buf, start, end, 4) ||
        (pAlign === 8 ? tryParseGnuBuildIdNotes(buf, start, end, 8) : null);
      if (found) return found;
    } else if (
      pType === PT_LOAD &&
      (pFlags & PF_X) !== 0 &&
      pFilesz > 0 &&
      pOffset + pFilesz <= buf.length
    ) {
      execLoads.push({ pVaddr, pOffset, pFilesz, pFlags });
    }
  }

  if (Array.isArray(noteSections)) {
    for (const sec of noteSections) {
      if (sec.size >= 12 && sec.offset + sec.size <= buf.length) {
        const found =
          tryParseGnuBuildIdNotes(buf, sec.offset, sec.offset + sec.size, 4) ||
          tryParseGnuBuildIdNotes(buf, sec.offset, sec.offset + sec.size, 8);
        if (found) return found;
      }
    }
  }

  if (execLoads.length === 0) {
    throw new Error("ELF has no executable PT_LOAD segments for fallback Build-ID");
  }

  execLoads.sort((a, b) => {
    if (a.pVaddr < b.pVaddr) return -1;
    if (a.pVaddr > b.pVaddr) return 1;
    return a.pOffset - b.pOffset;
  });

  const hash = createHash("sha256");
  const hdr = Buffer.allocUnsafe(20);
  for (const seg of execLoads) {
    hdr.writeBigUInt64LE(seg.pVaddr, 0);
    hdr.writeBigUInt64LE(BigInt(seg.pFilesz), 8);
    hdr.writeUInt32LE(seg.pFlags >>> 0, 16);
    hash.update(hdr);
    hash.update(buf.subarray(seg.pOffset, seg.pOffset + seg.pFilesz));
  }

  return {
    buildId: hash.digest("hex"),
    source: "pt_load_exec_sha256",
    noteBytes: 32,
  };
}

function parseEhFrame(buf, sec, textRelBase = 0) {
  const fdes = [];
  if (!sec || sec.size === 0 || sec.offset + sec.size > buf.length) return fdes;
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
            pos = readEncodedPtr(
              buf,
              pos,
              pEnc & ~DW_EH_PE_INDIRECT,
              pcHere,
              baseVa,
              textRelBase
            ).pos;
          } else if (ch === "S" || ch === "B" || ch === "G") {
            // signal frame / B-key / MTE marker, no payload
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
        const startR = readEncodedPtr(buf, pos, enc, pcHere, baseVa, textRelBase);
        pos = startR.pos;
        // Range uses only the format bits (never PCREL)
        const rangeEnc = enc & DW_EH_PE_FORMAT_MASK;
        const rangeR = readEncodedPtr(buf, pos, rangeEnc, 0, 0, 0);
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

function parsePltStubs(buf, sections, sectionByName) {
  const stubs = [];
  const pltSec = sectionByName.get(".plt");
  const pltGotSec = sectionByName.get(".plt.got");
  const relaPltSec = sectionByName.get(".rela.plt");
  const dynsymSec = sections.find((s) => s.type === SHT_DYNSYM);
  const dynstrSec = dynsymSec ? sections[dynsymSec.link] : null;

  // Map rela.plt entry index -> symbol name if available
  const relaNames = [];
  if (
    relaPltSec &&
    relaPltSec.type === SHT_RELA &&
    relaPltSec.entsize >= 24 &&
    dynsymSec &&
    dynstrSec
  ) {
    const count = Math.floor(relaPltSec.size / relaPltSec.entsize);
    for (let i = 0; i < count; i++) {
      const o = relaPltSec.offset + i * relaPltSec.entsize;
      if (o + 24 > buf.length) break;
      const rInfo = buf.readBigUInt64LE(o + 8);
      const symIdx = Number(rInfo >> 32n);
      const symOff = dynsymSec.offset + symIdx * dynsymSec.entsize;
      if (dynsymSec.entsize >= 24 && symOff + 24 <= buf.length) {
        const stName = readU32(buf, symOff);
        const name = readCString(buf, dynstrSec.offset + stName);
        relaNames.push(name ? `${name}@plt` : `plt_${i}`);
      } else {
        relaNames.push(`plt_${i}`);
      }
    }
  }

  if (pltSec && pltSec.size >= 48) {
    // Standard AArch64 .plt layout: 32-byte PLT0 header + N * 16-byte stubs
    let stubIdx = 0;
    for (let off = 32; off + 16 <= pltSec.size; off += 16, stubIdx++) {
      const addr = pltSec.addr + off;
      stubs.push({
        name: relaNames[stubIdx] || `plt_${addr.toString(16)}`,
        addr,
        size: 16,
        source: "plt",
        isPlt: true,
      });
    }
  }

  if (pltGotSec && pltGotSec.size >= 16) {
    for (let off = 0; off + 16 <= pltGotSec.size; off += 16) {
      const addr = pltGotSec.addr + off;
      stubs.push({
        name: `plt_got_${addr.toString(16)}`,
        addr,
        size: 16,
        source: "plt",
        isPlt: true,
      });
    }
  }

  return stubs;
}

export function parseElf(path) {
  const buf = readFileSync(path);
  if (buf.length < 64 || readU32(buf, 0) !== ELF_MAGIC) {
    throw new Error(`Not an ELF binary: ${path}`);
  }
  if (buf[4] !== 2 || buf[5] !== 1) {
    throw new Error(`Expected ELF64 little-endian: ${path}`);
  }
  const eType = readU16(buf, 16);
  const eMachine = readU16(buf, 18);
  if (eMachine !== EM_AARCH64) {
    throw new Error(`Expected AArch64 (EM_AARCH64=183), got ${eMachine}: ${path}`);
  }
  if (eType !== ET_EXEC && eType !== ET_DYN) {
    throw new Error(`Expected ET_EXEC (2) or ET_DYN (3), got e_type=${eType}: ${path}`);
  }

  const isPie = eType === ET_DYN;
  const elfType = isPie ? "ET_DYN" : "ET_EXEC";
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
  const noteSegments = [];
  for (let i = 0; i < phnum; i++) {
    const o = phoff + i * phentsize;
    if (o + 56 > buf.length) break;
    const type = readU32(buf, o);
    const flags = readU32(buf, o + 4);
    const offset = readU64(buf, o + 8);
    const vaddr = readU64(buf, o + 16);
    const filesz = readU64(buf, o + 32);
    const memsz = readU64(buf, o + 40);
    const align = readU64(buf, o + 48);
    if (type === PT_LOAD) {
      segments.push({ flags, offset, vaddr, filesz, memsz, align });
    } else if (type === PT_NOTE) {
      noteSegments.push({ flags, offset, vaddr, filesz, memsz, align });
    }
  }

  const loadVaddr =
    segments.length > 0 ? Math.min(...segments.map((s) => s.vaddr)) : 0;

  // Section headers (optional — stripped/packed ELFs may have shnum === 0)
  const rawSections = [];
  if (shoff > 0 && shnum > 0 && shentsize >= 64) {
    for (let i = 0; i < shnum; i++) {
      const o = shoff + i * shentsize;
      if (o + 64 > buf.length) break;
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

  const textSec = sectionByName.get(".text") || null;
  const rodataSec = sectionByName.get(".rodata") || null;
  const ehFrameSec = sectionByName.get(".eh_frame") || null;
  const pltSec = sectionByName.get(".plt") || null;

  const noteSections = sections.filter(
    (s) => s.type === SHT_NOTE || s.name === ".note.gnu.build-id"
  );
  const buildIdInfo = extractBuildId(buf, noteSections);

  const textBytes =
    textSec && textSec.offset + textSec.size <= buf.length
      ? buf.subarray(textSec.offset, textSec.offset + textSec.size)
      : null;
  const rodataBytes =
    rodataSec && rodataSec.offset + rodataSec.size <= buf.length
      ? buf.subarray(rodataSec.offset, rodataSec.offset + rodataSec.size)
      : null;
  const textSha256 = textBytes
    ? createHash("sha256").update(textBytes).digest("hex")
    : buildIdInfo.buildId;

  // Helpers: read bytes/integers at guest VA (for .rodata / .text jump-table recovery)
  function readVA(va, len) {
    for (const seg of segments) {
      if (va >= seg.vaddr && va + len <= seg.vaddr + seg.filesz) {
        const off = seg.offset + (va - seg.vaddr);
        if (off + len <= buf.length) {
          return buf.subarray(off, off + len);
        }
      }
    }
    return null;
  }

  function readU8(va) {
    const s = readVA(va, 1);
    return s ? s[0] : null;
  }
  function readI8(va) {
    const s = readVA(va, 1);
    return s ? s.readInt8(0) : null;
  }
  function readU16VA(va) {
    const s = readVA(va, 2);
    return s ? s.readUInt16LE(0) : null;
  }
  function readI16VA(va) {
    const s = readVA(va, 2);
    return s ? s.readInt16LE(0) : null;
  }
  function readU32VA(va) {
    const s = readVA(va, 4);
    return s ? s.readUInt32LE(0) : null;
  }
  function readI32VA(va) {
    const s = readVA(va, 4);
    return s ? s.readInt32LE(0) : null;
  }
  function readU64VA(va) {
    const s = readVA(va, 8);
    return s ? Number(s.readBigUInt64LE(0)) : null;
  }
  function readI64VA(va) {
    const s = readVA(va, 8);
    return s ? Number(s.readBigInt64LE(0)) : null;
  }

  function isReadOnlyText(va) {
    for (const seg of segments) {
      if (va >= seg.vaddr && va < seg.vaddr + seg.memsz) {
        return (seg.flags & PF_X) !== 0 && (seg.flags & PF_W) === 0;
      }
    }
    return false;
  }

  // Collect relocated addresses (.rela.dyn / .rela.plt) so PIE constant folding never folds a relocated slot
  const relaOffsetSet = new Set();
  for (const sec of sections) {
    if (sec.type !== SHT_RELA || sec.entsize < 24 || sec.size === 0) continue;
    const count = Math.floor(sec.size / sec.entsize);
    for (let i = 0; i < count; i++) {
      const o = sec.offset + i * sec.entsize;
      if (o + 24 > buf.length) break;
      const rOffset = readU64(buf, o);
      relaOffsetSet.add(rOffset);
    }
  }

  function isReadOnlyData(va) {
    for (const seg of segments) {
      if (va >= seg.vaddr && va < seg.vaddr + seg.filesz) {
        return (seg.flags & PF_R) !== 0 && (seg.flags & PF_W) === 0;
      }
    }
    return false;
  }

  function isStrictRoData(va, size = 1) {
    if (size <= 0) return false;
    let inRo = false;
    for (const seg of segments) {
      if (va >= seg.vaddr && va + size <= seg.vaddr + seg.filesz) {
        if ((seg.flags & PF_R) !== 0 && (seg.flags & PF_W) === 0) {
          inRo = true;
          break;
        }
        return false;
      }
    }
    if (!inRo) return false;
    if (relaOffsetSet.size > 0) {
      // Reject if any 8-byte aligned relocation overlaps [va, va + size)
      const lo = va & ~7;
      for (let a = lo; a < va + size; a += 8) {
        if (relaOffsetSet.has(a)) return false;
      }
    }
    return true;
  }

  // 1. Discover functions from .symtab / .dynsym
  const symFuncs = new Map(); // addr -> { name, addr, size, source }
  const symNames = new Map(); // addr -> name (even when st_size == 0)
  const symAliases = new Map(); // name -> addr
  let hasSymtab = false;
  let hasDynsym = false;
  for (const sec of sections) {
    if (sec.type !== SHT_SYMTAB && sec.type !== SHT_DYNSYM) continue;
    const isSymtab = sec.type === SHT_SYMTAB;
    if (isSymtab) hasSymtab = true;
    else hasDynsym = true;
    const strSec = sections[sec.link];
    if (!strSec || sec.entsize === 0) continue;
    const count = Math.floor(sec.size / sec.entsize);
    for (let i = 0; i < count; i++) {
      const o = sec.offset + i * sec.entsize;
      if (o + 24 > buf.length) break;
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
          if (
            !prev ||
            (prev.name.startsWith("__") && !name.startsWith("__")) ||
            prev.name.includes(".")
          ) {
            symFuncs.set(stValue, {
              name,
              addr: stValue,
              size: stSize,
              source: isSymtab ? "symtab" : "dynsym",
            });
          }
        }
      }
    }
  }

  // 2. Discover functions from .eh_frame FDEs (works even when stripped & PIE!)
  const fdes = parseEhFrame(buf, ehFrameSec, textSec ? textSec.addr : loadVaddr);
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

  // 3. Discover .plt / .plt.got stubs (for dynamically linked PIE / shared libs)
  const pltStubs = parsePltStubs(buf, sections, sectionByName);
  let pltAdded = 0;
  for (const stub of pltStubs) {
    if (!funcMap.has(stub.addr)) {
      funcMap.set(stub.addr, stub);
      pltAdded++;
    }
  }

  // 4. Scan executable code for e_entry (_start), direct BL targets, and
  //    cross-function tail-B targets not yet in funcMap.
  const execRegions = [];
  if (textSec && textSec.size >= 4) {
    execRegions.push({
      addr: textSec.addr,
      offset: textSec.offset,
      size: textSec.size,
    });
  } else {
    for (const seg of segments) {
      if ((seg.flags & PF_X) !== 0 && seg.filesz >= 4) {
        execRegions.push({
          addr: seg.vaddr,
          offset: seg.offset,
          size: seg.filesz,
        });
      }
    }
  }

  let blAdded = 0;
  let entryAdded = 0;

  for (const region of execRegions) {
    const textStart = region.addr;
    const textEnd = region.addr + region.size;
    const knownStarts = new Set(funcMap.keys());
    const extraTargets = new Set();

    // Always treat e_entry (_start) as a function start if inside this exec region
    const entryInRegion = entry >= textStart && entry < textEnd && (entry & 3) === 0;
    if (entryInRegion && !knownStarts.has(entry)) {
      extraTargets.add(entry);
    }

    // Scan for BL targets and iterative cross-function tail-B targets
    const sortedKnown = [...funcMap.values()].sort((a, b) => a.addr - b.addr);
    const findKnownOwner = (pc) => {
      let lo = 0;
      let hi = sortedKnown.length - 1;
      while (lo <= hi) {
        const mid = (lo + hi) >>> 1;
        const fn = sortedKnown[mid];
        if (pc < fn.addr) hi = mid - 1;
        else if (pc >= fn.addr + fn.size) lo = mid + 1;
        else return fn;
      }
      return null;
    };

    for (let off = 0; off + 4 <= region.size; off += 4) {
      const pc = textStart + off;
      const word = readU32(buf, region.offset + off);
      const top6 = word >>> 26;
      if (top6 === 0b100101) {
        // BL imm26
        let imm26 = word & 0x03ffffff;
        if (imm26 & 0x02000000) imm26 -= 0x04000000;
        const target = pc + imm26 * 4;
        if (target >= textStart && target < textEnd && !knownStarts.has(target)) {
          extraTargets.add(target);
        }
      } else if (top6 === 0b000101) {
        // B imm26: record as a function start if it jumps OUTSIDE a known function
        // (tail call) OR out of _start prologue.
        let imm26 = word & 0x03ffffff;
        if (imm26 & 0x02000000) imm26 -= 0x04000000;
        const target = pc + imm26 * 4;
        if (target >= textStart && target < textEnd && !knownStarts.has(target)) {
          const owner = findKnownOwner(pc);
          if ((owner && (target < owner.addr || target >= owner.addr + owner.size)) ||
              (entryInRegion && pc >= entry && pc < entry + 64 && target > pc)) {
            if (!findKnownOwner(target)) {
              extraTargets.add(target);
            }
          }
        }
      } else if ((word & 0x9f000000) === 0x10000000) {
        // ADR xD, imm21 (e.g. musl/compiler tail-call trampolines into uncovered leaf gaps!)
        const immlo = (word >>> 29) & 3;
        const immhi = (word >>> 5) & 0x7ffff;
        let imm21 = (immhi << 2) | immlo;
        if (imm21 & 0x100000) imm21 -= 0x200000;
        const target = pc + imm21;
        if (
          target > textStart + 4 &&
          target < textEnd &&
          (target & 3) === 0 &&
          !knownStarts.has(target) &&
          !findKnownOwner(target)
        ) {
          const prevWord = readU32(buf, region.offset + (target - 4 - textStart));
          const prevTop6 = prevWord >>> 26;
          const isPrevTerm =
            prevWord === 0xd65f03c0 || // ret
            (prevWord & 0xfffffc1f) === 0xd61f0000 || // br xN
            prevTop6 === 0b000101 || // b imm26
            prevWord === 0xd503201f || // nop
            prevWord === 0;
          if (isPrevTerm) extraTargets.add(target);
        }
      }
    }

    // Also scan non-exec PT_LOAD segments for 8-byte function pointers landing in uncovered
    // .text gaps right after a function terminator (catches stripped leaf callbacks with no FDE!).
    for (const seg of segments) {
      if (seg.type !== PT_LOAD || (seg.flags & 1) !== 0 || seg.filesz < 8) continue;
      for (let off = 0; off + 8 <= seg.filesz; off += 8) {
        const ptr = readU64(buf, seg.offset + off);
        if (
          ptr > textStart + 4 &&
          ptr < textEnd &&
          (ptr & 3) === 0 &&
          !knownStarts.has(ptr) &&
          !extraTargets.has(ptr) &&
          !findKnownOwner(ptr)
        ) {
          const prevWord = readU32(buf, region.offset + (ptr - 4 - textStart));
          const prevTop6 = prevWord >>> 26;
          const isPrevTerm =
            prevWord === 0xd65f03c0 ||
            (prevWord & 0xfffffc1f) === 0xd61f0000 ||
            prevTop6 === 0b000101 ||
            prevWord === 0xd503201f ||
            prevWord === 0;
          if (isPrevTerm) extraTargets.add(ptr);
        }
      }
    }

    // Iterative pass: follow tail-B jumps out of newly discovered _start / _start_c chains
    // (e.g. _start -> _start_c -> __libc_start_main) up to 4 hops.
    for (let hop = 0; hop < 4 && extraTargets.size > 0; hop++) {
      let added = false;
      const allNow = [...knownStarts, ...extraTargets, textEnd]
        .filter((a) => a >= textStart && a <= textEnd)
        .sort((a, b) => a - b);
      for (const startPc of [...extraTargets]) {
        if (findKnownOwner(startPc)) continue;
        const idx = allNow.indexOf(startPc);
        const endPc = idx >= 0 && idx + 1 < allNow.length ? allNow[idx + 1] : textEnd;
        const limit = Math.min(endPc, startPc + 256);
        for (let pc = startPc; pc + 4 <= limit; pc += 4) {
          const word = readU32(buf, region.offset + (pc - textStart));
          if ((word >>> 26) === 0b000101) {
            let imm26 = word & 0x03ffffff;
            if (imm26 & 0x02000000) imm26 -= 0x04000000;
            const target = pc + imm26 * 4;
            if (
              target >= textStart &&
              target < textEnd &&
              (target < startPc || target >= endPc) &&
              !knownStarts.has(target) &&
              !extraTargets.has(target) &&
              !findKnownOwner(target)
            ) {
              extraTargets.add(target);
              added = true;
            }
          }
        }
      }
      if (!added) break;
    }

    if (extraTargets.size > 0) {
      const allStarts = [...knownStarts, ...extraTargets, textEnd]
        .filter((a) => a >= textStart && a <= textEnd)
        .sort((a, b) => a - b);

      for (const target of [...extraTargets].sort((a, b) => a - b)) {
        if (findKnownOwner(target)) continue;
        const idx = allStarts.indexOf(target);
        const nextBoundary = idx >= 0 && idx + 1 < allStarts.length ? allStarts[idx + 1] : textEnd;
        const size = nextBoundary - target;
        if (size >= 4 && size <= 65536) {
          const isEntry = target === entry;
          funcMap.set(target, {
            name: symNames.get(target) || (isEntry ? "_start" : `leaf_${target.toString(16)}`),
            addr: target,
            size,
            source: isEntry ? "entry" : "bl_scan",
          });
          if (isEntry) entryAdded++;
          else blAdded++;
        }
      }
    }
  }

  // Sort functions by address and filter to valid readable code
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

  // Closed-world static scan for address-taken functions (.rela.dyn, .rela.plt,
  // .got, .data.rel.ro, .data, .rodata, .init_array, .fini_array, and .text ADR/ADRP+ADD).
  const addressTakenAddrs = new Set();
  if (funcByAddr.has(entry)) addressTakenAddrs.add(entry);

  // (a) Relocation tables (.rela.dyn / .rela.plt): R_AARCH64_RELATIVE (1027) addends & ABS64/GLOB_DAT
  for (const sec of sections) {
    if (sec.type !== SHT_RELA || sec.entsize < 24 || sec.size === 0) continue;
    const count = Math.floor(sec.size / sec.entsize);
    for (let i = 0; i < count; i++) {
      const o = sec.offset + i * sec.entsize;
      if (o + 24 > buf.length) break;
      const rInfo = buf.readBigUInt64LE(o + 8);
      const rType = Number(rInfo & 0xffffffffn);
      const rAddend = readI64(buf, o + 16);
      if (rType === 1027 /* R_AARCH64_RELATIVE */) {
        if (funcByAddr.has(rAddend)) addressTakenAddrs.add(rAddend);
      }
    }
  }

  // (b) Scan all non-executable PT_LOAD segments (.rodata, .data.rel.ro, .got, .data, .init_array, ...)
  //     for 8-byte aligned pointers equal to any known function entry address
  for (const seg of segments) {
    if ((seg.flags & PF_X) !== 0 || seg.filesz < 8) continue;
    const segBytes = readVA(seg.vaddr, seg.filesz);
    if (!segBytes) continue;
    for (let off = 0; off + 8 <= segBytes.length; off += 8) {
      const val = Number(segBytes.readBigUInt64LE(off));
      if (funcByAddr.has(val)) addressTakenAddrs.add(val);
    }
  }

  // (c) Also scan executable RO segments for literal pools (8-byte pointers) & ADR / ADRP+ADD
  for (const region of execRegions) {
    const startVa = region.addr;
    const pageOf = new Map(); // rd -> page VA from recent ADRP
    for (let off = 0; off + 4 <= region.size; off += 4) {
      const pc = startVa + off;
      const w = readU32(buf, region.offset + off);
      // ADR: op=0, bits [28:24]=10000
      if (((w >>> 24) & 0x9f) === 0x10) {
        const rd = w & 31;
        let imm21 = (((w >>> 5) & 0x7ffff) << 2) | ((w >>> 29) & 3);
        if (imm21 & 0x100000) imm21 -= 0x200000;
        const target = pc + imm21;
        if (funcByAddr.has(target)) addressTakenAddrs.add(target);
        pageOf.delete(rd);
      } else if (((w >>> 24) & 0x9f) === 0x90) {
        // ADRP: op=1, bits [28:24]=10000
        const rd = w & 31;
        let imm21 = (((w >>> 5) & 0x7ffff) << 2) | ((w >>> 29) & 3);
        if (imm21 & 0x100000) imm21 -= 0x200000;
        const page = (pc & ~0xfff) + imm21 * 4096;
        if (funcByAddr.has(page)) addressTakenAddrs.add(page);
        if (rd < 31) pageOf.set(rd, page);
      } else if (((w >>> 22) & 0x3ff) === 0b1001000100) {
        // ADD Xd, Xn, #imm12{, lsl #12}
        const rd = w & 31;
        const rn = (w >>> 5) & 31;
        const sh = ((w >>> 22) & 1) ? 12 : 0;
        const imm12 = ((w >>> 10) & 0xfff) << sh;
        if (pageOf.has(rn)) {
          const va = pageOf.get(rn) + imm12;
          if (funcByAddr.has(va)) addressTakenAddrs.add(va);
        }
        if (rd < 31) pageOf.delete(rd);
      } else if ((w >>> 24) === 0x58) {
        // LDR Xt, label (literal pool 64-bit load)
        let imm19 = (w >>> 5) & 0x7ffff;
        if (imm19 & 0x40000) imm19 -= 0x80000;
        const litVa = pc + imm19 * 4;
        const val = readU64VA(litVa);
        if (val !== null && funcByAddr.has(val)) addressTakenAddrs.add(val);
        pageOf.delete(w & 31);
      } else {
        // Reset pageOf on branches/calls/ret
        const top6 = w >>> 26;
        if (top6 === 0b000101 || top6 === 0b100101 || (w & 0xfc000000) === 0xd4000000 || (w & 0xfe000000) === 0xd6000000) {
          pageOf.clear();
        }
      }
    }
  }

  return {
    path,
    buf,
    eType,
    elfType,
    isPie,
    loadVaddr,
    entry,
    entryVaddr: entry,
    buildId: buildIdInfo.buildId,
    buildIdSource: buildIdInfo.source,
    buildIdBytes: buildIdInfo.noteBytes,
    textSha256,
    segments,
    noteSegments,
    sections,
    textSec,
    rodataSec,
    ehFrameSec,
    pltSec,
    textBytes,
    rodataBytes,
    hasSymtab,
    hasDynsym,
    fdeCount: fdes.length,
    ehFrameAdded,
    pltAdded,
    entryAdded,
    blAdded,
    functions,
    funcByAddr,
    funcByName,
    addressTakenAddrs,
    readVA,
    readU8,
    readI8,
    readU16: readU16VA,
    readI16: readI16VA,
    readU32: readU32VA,
    readI32: readI32VA,
    readU64: readU64VA,
    readI64: readI64VA,
    isReadOnlyText,
    isReadOnlyData,
    isStrictRoData,
  };
}
