#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 nanocell-labs
//
// Per-Function Native AArch64 -> Wasm3 -> Host Cranelift ARM64 Expansion Profiler.
//
// Given a guest AArch64 ELF and either:
//   - a Whole-ELF AOT .cwasm / .wasm + .manifest.json (from tools/elf-aot), OR
//   - an online JIT --super-aot .cwasm + .manifest.json (from kwemu-wasmtime), OR
//   - auto-build mode (--mode elf-aot | --mode super-aot)
// disassembles BOTH the native AArch64 guest ELF and the host Cranelift .cwasm,
// maps every compiled host function back to its guest ELF function, and computes:
//   - native_insns, host_insns, expansion_ratio = host_insns / native_insns
//   - stack_spills, stack_spill_pct ([sp]/[x29] ldr/str/ldur/stur/ldp/stp)
//   - branches, mem_ops, weighted aggregate expansion ratio
//
// Usage:
//   node bench/fn-arm64-profile.mjs --elf zig-out/guest/e2e/e2e_sqlite.elf --mode elf-aot --out bench/traces/fn-profile-sqlite-w16.json
//   node bench/fn-arm64-profile.mjs --elf <guest.elf> --cwasm <path.cwasm> [--wasm <path.wasm>] [--manifest <path.json>] [--out <out.json>]

import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
	existsSync,
	mkdirSync,
	mkdtempSync,
	readdirSync,
	readFileSync,
	rmSync,
	statSync,
	writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { parseElf } from "../tools/elf-aot/elf.mjs";
import { buildElfAotPack } from "../tools/elf-aot/pack.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(__dirname, "..");
const RUNNER = join(ROOT, "host/wasmtime/target/release/kwemu-wasmtime");

// ---- Portable objdump / llvm-objdump Discovery (macOS + Linux) ----

const OBJDUMP_CANDIDATES = [
	process.env.OBJDUMP,
	"llvm-objdump",
	"/opt/homebrew/opt/llvm/bin/llvm-objdump",
	"/usr/bin/llvm-objdump",
	"aarch64-linux-gnu-objdump",
	"aarch64-unknown-linux-gnu-objdump",
	"objdump",
].filter(Boolean);

let cachedObjdump = null;

function findObjdump(sampleFile = null) {
	if (cachedObjdump && !sampleFile) return cachedObjdump;
	for (const bin of OBJDUMP_CANDIDATES) {
		const probe = sampleFile
			? spawnSync(bin, ["-f", sampleFile], { encoding: "utf8", maxBuffer: 4 * 1024 * 1024 })
			: spawnSync(bin, ["--version"], { encoding: "utf8", maxBuffer: 1024 * 1024 });
		if (probe.error || probe.status !== 0) continue;
		if (sampleFile) {
			const out = `${probe.stdout || ""}\n${probe.stderr || ""}`.toLowerCase();
			if (out.includes("can't disassemble") || out.includes("unknown architecture")) continue;
		}
		cachedObjdump = bin;
		return bin;
	}
	throw new Error(
		`No working AArch64 objdump found (tried: ${OBJDUMP_CANDIDATES.join(", ")}). Install llvm-objdump or binutils-aarch64-linux-gnu.`,
	);
}

function runObjdumpDisasm(filePath) {
	const bin = findObjdump(filePath);
	const r = spawnSync(bin, ["-d", filePath], {
		encoding: "utf8",
		maxBuffer: 256 * 1024 * 1024,
	});
	if (r.error || r.status !== 0 || !r.stdout) {
		// Fallback: try remaining candidates in case default host objdump cannot decode aarch64
		for (const alt of OBJDUMP_CANDIDATES) {
			if (alt === bin) continue;
			const r2 = spawnSync(alt, ["-d", filePath], {
				encoding: "utf8",
				maxBuffer: 256 * 1024 * 1024,
			});
			if (!r2.error && r2.status === 0 && r2.stdout && /^\s*[0-9a-f]+:\s+[0-9a-f]{8}\s+/im.test(r2.stdout)) {
				cachedObjdump = alt;
				return { bin: alt, stdout: r2.stdout };
			}
		}
		throw new Error(`objdump -d failed on ${filePath} (bin=${bin}, rc=${r.status}): ${r.stderr || r.error?.message}`);
	}
	return { bin, stdout: r.stdout };
}

// ---- ARM64 Instruction Classification ----

const BRANCH_EXACT = new Set(["b", "bl", "blr", "br", "cbz", "cbnz", "tbz", "tbnz", "ret", "retaa", "retab", "blraa", "blrab", "braa", "brab"]);

function isBranchMnem(mnem) {
	return BRANCH_EXACT.has(mnem) || mnem.startsWith("b.");
}

function isMemMnem(mnem) {
	return (
		mnem.startsWith("ldr") ||
		mnem.startsWith("str") ||
		mnem.startsWith("ldur") ||
		mnem.startsWith("stur") ||
		mnem.startsWith("ldp") ||
		mnem.startsWith("stp") ||
		mnem.startsWith("ldnp") ||
		mnem.startsWith("stnp") ||
		mnem.startsWith("ldtr") ||
		mnem.startsWith("sttr") ||
		mnem.startsWith("ldxr") ||
		mnem.startsWith("stxr") ||
		mnem.startsWith("ldaxr") ||
		mnem.startsWith("stlxr") ||
		mnem.startsWith("ldar") ||
		mnem.startsWith("stlr") ||
		mnem.startsWith("ld1") ||
		mnem.startsWith("st1") ||
		mnem.startsWith("ld2") ||
		mnem.startsWith("st2") ||
		mnem.startsWith("ld3") ||
		mnem.startsWith("st3") ||
		mnem.startsWith("ld4") ||
		mnem.startsWith("st4") ||
		mnem.startsWith("cas") ||
		mnem.startsWith("ldadd") ||
		mnem.startsWith("ldclr") ||
		mnem.startsWith("ldeor") ||
		mnem.startsWith("ldset") ||
		mnem.startsWith("swp")
	);
}

function isSpillMnem(mnem) {
	return (
		mnem.startsWith("ldr") ||
		mnem.startsWith("str") ||
		mnem.startsWith("ldur") ||
		mnem.startsWith("stur") ||
		mnem.startsWith("ldp") ||
		mnem.startsWith("stp")
	);
}

function isPureSpillMnem(mnem) {
	return (
		mnem.startsWith("ldr") ||
		mnem.startsWith("str") ||
		mnem.startsWith("ldur") ||
		mnem.startsWith("stur")
	);
}

function touchesFramePtr(ops) {
	return ops.includes("[sp") || ops.includes("[x29");
}

// ---- Minimal Fast Wasm Binary Parser (Imports, Exports, Code, Custom Sections) ----

function readUleb(bytes, pos) {
	let val = 0;
	let shift = 0;
	while (pos < bytes.length) {
		const b = bytes[pos++];
		val |= (b & 0x7f) << shift;
		if ((b & 0x80) === 0) break;
		shift += 7;
	}
	return { val: val >>> 0, pos };
}

function readSleb64(bytes, pos) {
	let result = 0n;
	let shift = 0n;
	let b = 0;
	while (pos < bytes.length) {
		b = bytes[pos++];
		result |= BigInt(b & 0x7f) << shift;
		shift += 7n;
		if ((b & 0x80) === 0) break;
	}
	if (b & 0x40) result |= (~0n) << shift;
	return { val: result, pos };
}

function parseWasmSections(buf) {
	if (buf.length < 8 || buf[0] !== 0x00 || buf[1] !== 0x61 || buf[2] !== 0x73 || buf[3] !== 0x6d) {
		throw new Error("Invalid Wasm magic");
	}
	const sections = [];
	let pos = 8;
	while (pos < buf.length) {
		const id = buf[pos++];
		const len = readUleb(buf, pos);
		pos = len.pos;
		const payload = buf.subarray(pos, pos + len.val);
		pos += len.val;
		sections.push({ id, payload });
	}
	return sections;
}

function parseWasmModuleMeta(wasmPath) {
	const buf = readFileSync(wasmPath);
	const sections = parseWasmSections(buf);
	let numImportedFuncs = 0;
	const funcExports = new Map(); // exportName -> funcIdx
	const exportedFuncIds = new Set();
	const customSections = new Map(); // name -> Buffer[]
	let codeBodies = []; // indexed by defined func ordinal (funcIdx = numImportedFuncs + i)

	for (const sec of sections) {
		const p = sec.payload;
		if (sec.id === 0) {
			let pos = 0;
			const nlen = readUleb(p, pos);
			pos = nlen.pos;
			const name = Buffer.from(p.subarray(pos, pos + nlen.val)).toString("utf8");
			pos += nlen.val;
			const data = p.subarray(pos);
			if (!customSections.has(name)) customSections.set(name, []);
			customSections.get(name).push(data);
		} else if (sec.id === 2) {
			// Import section
			let pos = 0;
			const cnt = readUleb(p, pos);
			pos = cnt.pos;
			for (let i = 0; i < cnt.val; i++) {
				const ml = readUleb(p, pos);
				pos = ml.pos + ml.val;
				const nl = readUleb(p, pos);
				pos = nl.pos + nl.val;
				const kind = p[pos++];
				if (kind === 0x00) {
					pos = readUleb(p, pos).pos;
					numImportedFuncs++;
				} else if (kind === 0x01) {
					pos++; // elemtype
					const flags = p[pos++];
					pos = readUleb(p, pos).pos;
					if (flags & 1) pos = readUleb(p, pos).pos;
				} else if (kind === 0x02) {
					const flags = p[pos++];
					pos = readUleb(p, pos).pos;
					if (flags & 1) pos = readUleb(p, pos).pos;
				} else if (kind === 0x03) {
					pos += 2; // valtype + mut
				} else if (kind === 0x04) {
					pos++; // attr
					pos = readUleb(p, pos).pos;
				}
			}
		} else if (sec.id === 7) {
			// Export section
			let pos = 0;
			const cnt = readUleb(p, pos);
			pos = cnt.pos;
			for (let i = 0; i < cnt.val; i++) {
				const nl = readUleb(p, pos);
				pos = nl.pos;
				const name = Buffer.from(p.subarray(pos, pos + nl.val)).toString("utf8");
				pos += nl.val;
				const kind = p[pos++];
				const idx = readUleb(p, pos);
				pos = idx.pos;
				if (kind === 0x00) {
					funcExports.set(name, idx.val);
					exportedFuncIds.add(idx.val);
				}
			}
		} else if (sec.id === 10) {
			// Code section
			let pos = 0;
			const cnt = readUleb(p, pos);
			pos = cnt.pos;
			codeBodies = new Array(cnt.val);
			for (let i = 0; i < cnt.val; i++) {
				const bsz = readUleb(p, pos);
				pos = bsz.pos;
				codeBodies[i] = p.subarray(pos, pos + bsz.val);
				pos += bsz.val;
			}
		}
	}

	// Scan each defined function's bytecode to detect thin wrappers -> internal body calls
	// and count approximate Wasm bytecode size.
	const wrapperTarget = new Map(); // funcIdx -> single tail-called internal funcIdx
	const wasmBodyBytes = new Map(); // funcIdx -> code body byte length
	const directCallees = new Map(); // funcIdx -> Set<funcIdx>

	for (let i = 0; i < codeBodies.length; i++) {
		const funcIdx = numImportedFuncs + i;
		const body = codeBodies[i];
		wasmBodyBytes.set(funcIdx, body.length);

		// Skip local declarations
		let pos = 0;
		const ldecl = readUleb(body, pos);
		pos = ldecl.pos;
		let totalLocals = 0;
		for (let j = 0; j < ldecl.val; j++) {
			const c = readUleb(body, pos);
			totalLocals += c.val;
			pos = c.pos + 1; // valtype byte (sufficient for MVP/SIMD valtypes)
		}

		// Quick pattern detection for Wave 16 wrappers & Super-AOT trampolines:
		// 1. Wave 16 exported wrapper: ends with `call <target>; i32.const 0; end` (0x10 <uleb> 0x41 0x00 0x0b)
		// 2. Tail-call trampoline: ends with `return_call <target>; end` (0x12 <uleb> 0x0b)
		// 3. Plain direct wrapper: ends with `call <target>; end` (0x10 <uleb> 0x0b)
		const end = body.length;
		if (end >= 4 && body[end - 1] === 0x0b) {
			// Check Wave 16 wrapper suffix: ... 0x10 <uleb(target)> 0x41 0x00 0x0b
			if (body[end - 2] === 0x00 && body[end - 3] === 0x41) {
				// Scan backwards up to 6 bytes for opcode 0x10 whose uleb lands exactly at end - 3
				for (let back = 2; back <= 6 && end - 3 - back >= pos; back++) {
					const opPos = end - 3 - back;
					if (body[opPos] === 0x10) {
						const r = readUleb(body, opPos + 1);
						if (r.pos === end - 3 && r.val >= numImportedFuncs) {
							// Confirm wrapper is small (SMC guard + arg forwarding, < 256 bytes, 0 locals)
							if (body.length <= 256 && totalLocals === 0) {
								wrapperTarget.set(funcIdx, r.val);
							}
							break;
						}
					}
				}
			}
			// Check return_call / call trampoline suffix: ... (0x12|0x10) <uleb(target)> 0x0b
			if (!wrapperTarget.has(funcIdx) && body.length <= 256) {
				for (let back = 2; back <= 6 && end - 1 - back >= pos; back++) {
					const opPos = end - 1 - back;
					if (body[opPos] === 0x12 || body[opPos] === 0x10) {
						const r = readUleb(body, opPos + 1);
						if (r.pos === end - 1 && r.val >= numImportedFuncs) {
							wrapperTarget.set(funcIdx, r.val);
							break;
						}
					}
				}
			}
		}
	}

	return {
		wasmBytes: buf.length,
		numImportedFuncs,
		numDefinedFuncs: codeBodies.length,
		funcExports,
		exportedFuncIds,
		wrapperTarget,
		wasmBodyBytes,
		directCallees,
		customSections,
	};
}

function parseKwemuFnSection(payload) {
	if (!payload || payload.length < 32) return null;
	if (payload[0] !== 0x4b || payload[1] !== 0x57 || payload[2] !== 0x46 || payload[3] !== 0x4e) {
		return null; // "KWFN"
	}
	const version = payload[4];
	if (version !== 1) return null;
	const flags = payload[5];
	const buf = Buffer.from(payload.buffer, payload.byteOffset, payload.byteLength);
	const fnEntryPc = Number(buf.readBigUInt64LE(8));
	const entryPc = Number(buf.readBigUInt64LE(16));
	const insnCount = buf.readUInt32LE(24);
	const nMembers = buf.readUInt16LE(28);
	const memberPcs = [];
	for (let i = 0; i < nMembers && 32 + (i + 1) * 8 <= buf.length; i++) {
		memberPcs.push(Number(buf.readBigUInt64LE(32 + i * 8)));
	}
	return { version, flags, fnEntryPc, entryPc, insnCount, memberPcs };
}

// ---- Disassembly Parsers ----

/**
 * Disassemble the guest AArch64 ELF and bucket exact native instruction metrics
 * into each discovered guest function `[fn.addr, fn.addr + fn.size)`.
 */
function profileGuestElf(elfPath, symElfPath = null) {
	const elf = parseElf(elfPath);

	// Optional symbol enrichment from an unstripped ELF
	const extraSyms = new Map(); // guest_va -> symbol name
	if (symElfPath && existsSync(symElfPath)) {
		try {
			const symElf = parseElf(symElfPath);
			for (const fn of symElf.functions) {
				if (fn.name && !/^fn_[0-9a-f]+$/i.test(fn.name)) {
					extraSyms.set(fn.addr, fn.name);
				}
			}
		} catch {
			// Ignore symbol enrichment errors
		}
	}

	const functions = elf.functions
		.map((fn) => {
			const enriched = extraSyms.get(fn.addr);
			const name = enriched || fn.name || `fn_${fn.addr.toString(16)}`;
			return {
				addr: fn.addr,
				end: fn.addr + fn.size,
				size: fn.size,
				name,
				source: fn.source || "unknown",
				native_insns: 0,
				native_branches: 0,
				native_mem_ops: 0,
				native_sp_ops: 0,
			};
		})
		.sort((a, b) => a.addr - b.addr);

	const { bin: objdumpBin, stdout } = runObjdumpDisasm(elfPath);

	// Binary-search bucket lookup for guest VA -> function
	const findFn = (pc) => {
		let lo = 0;
		let hi = functions.length - 1;
		while (lo <= hi) {
			const mid = (lo + hi) >>> 1;
			const f = functions[mid];
			if (pc < f.addr) hi = mid - 1;
			else if (pc >= f.end) lo = mid + 1;
			else return f;
		}
		return null;
	};

	let totalTextInsns = 0;
	let lastFn = null;
	for (const line of stdout.split("\n")) {
		const m = line.match(/^\s*([0-9a-f]+):\s+([0-9a-f]{8})\s+(\S+)(?:\s+(.*))?$/i);
		if (!m) continue;
		const mnem = m[3].toLowerCase();
		if (mnem.startsWith(".")) continue; // skip .word/.short/.byte data directives
		const pc = Number.parseInt(m[1], 16);
		const ops = (m[4] || "").toLowerCase();
		totalTextInsns++;

		let fn = lastFn && pc >= lastFn.addr && pc < lastFn.end ? lastFn : findFn(pc);
		lastFn = fn;
		if (!fn) continue;
		fn.native_insns++;
		if (isBranchMnem(mnem)) fn.native_branches++;
		if (isMemMnem(mnem)) fn.native_mem_ops++;
		if (isSpillMnem(mnem) && touchesFramePtr(ops)) fn.native_sp_ops++;
	}

	// Fallback if any function had 0 decoded instructions (e.g. non-.text executable section)
	for (const fn of functions) {
		if (fn.native_insns === 0 && fn.size >= 4) {
			fn.native_insns = Math.floor(fn.size / 4);
		}
	}

	const textMin = functions.length > 0 ? functions[0].addr : 0;
	const textMax = functions.length > 0 ? functions[functions.length - 1].end : 0;

	return {
		elf,
		functions,
		byAddr: new Map(functions.map((f) => [f.addr, f])),
		findFn,
		textMin,
		textMax,
		totalTextInsns,
		objdumpBin,
	};
}

/**
 * Disassemble a Wasmtime .cwasm ELF and extract per-function Cranelift ARM64 stats.
 * Keys are Wasm function indices parsed from `<wasm[0]::function[N]>:`.
 */
function profileCwasm(cwasmPath, textMin = 0, textMax = 0) {
	const cwasmBytes = statSync(cwasmPath).size;
	const { bin: objdumpBin, stdout } = runObjdumpDisasm(cwasmPath);

	const funcs = new Map(); // funcIdx -> stats object
	let cur = null;
	let curRegs = new Map(); // regName -> BigInt value built by mov/movz/movk
	let totalHostInsns = 0;
	let totalSpills = 0;
	let totalPureSpills = 0;
	let totalBranches = 0;
	let totalMemOps = 0;

	const recordPcCandidate = (fnObj, val) => {
		if (!fnObj || textMax <= textMin) return;
		if (val >= textMin && val < textMax && (val & 3) === 0) {
			fnObj.pc_immediates.set(val, (fnObj.pc_immediates.get(val) || 0) + 1);
		}
	};

	for (const line of stdout.split("\n")) {
		const hdr = line.match(/^([0-9a-f]+)\s+<([^>]+)>:\s*$/i);
		if (hdr) {
			const sym = hdr[2];
			const fm = sym.match(/^wasm\[\d+\]::function\[(\d+)\]$/);
			if (fm) {
				const funcIdx = Number(fm[1]);
				cur = {
					func_idx: funcIdx,
					symbol: sym,
					offset: Number.parseInt(hdr[1], 16),
					host_insns: 0,
					jump_table_words: 0,
					stack_spills: 0,
					pure_spills: 0,
					branches: 0,
					mem_ops: 0,
					hw_atomics: 0,
					hw_fences: 0,
					callees: [],
					pc_immediates: new Map(),
				};
				funcs.set(funcIdx, cur);
				curRegs = new Map();
			} else {
				cur = null;
				curRegs = new Map();
			}
			continue;
		}
		if (!cur) continue;

		const m = line.match(/^\s*([0-9a-f]+):\s+([0-9a-f]{8})\s+(\S+)(?:\s+(.*))?$/i);
		if (!m) continue;
		const mnem = m[3].toLowerCase();
		if (mnem.startsWith(".")) continue;
		const ops = (m[4] || "").toLowerCase();

		cur.host_insns++;
		totalHostInsns++;
		if (mnem === "udf") cur.jump_table_words++;

		if (isSpillMnem(mnem) && touchesFramePtr(ops)) {
			cur.stack_spills++;
			totalSpills++;
			if (isPureSpillMnem(mnem)) {
				cur.pure_spills++;
				totalPureSpills++;
			}
		}
		if (isBranchMnem(mnem)) {
			cur.branches++;
			totalBranches++;
			// Track direct callees `<wasm[0]::function[M]>`
			const cm = ops.match(/<wasm\[\d+\]::function\[(\d+)\]>/);
			if (cm) {
				const targetIdx = Number(cm[1]);
				if (targetIdx !== cur.func_idx) cur.callees.push(targetIdx);
			}
		}
		if (isMemMnem(mnem)) {
			cur.mem_ops++;
			totalMemOps++;
		}
		if (mnem === "dmb" || mnem === "dsb") cur.hw_fences++;
		if (
			mnem.startsWith("ldaxr") ||
			mnem.startsWith("stlxr") ||
			mnem.startsWith("ldxr") ||
			mnem.startsWith("stxr") ||
			mnem.startsWith("cas") ||
			mnem.startsWith("ldadd") ||
			mnem.startsWith("swp")
		) {
			cur.hw_atomics++;
		}

		// Lightweight mov/movz/movk constant tracker for fallback PC attribution
		if (mnem === "mov" || mnem === "movz") {
			const im = ops.match(/^([xw]\d+),\s+#(0x[0-9a-f]+|\d+)(?:,\s*lsl\s+#(\d+))?/);
			if (im) {
				const reg = "x" + im[1].slice(1);
				const imm = BigInt(im[2]);
				const shift = im[3] ? BigInt(im[3]) : 0n;
				const val = imm << shift;
				curRegs.set(reg, val);
				recordPcCandidate(cur, Number(val));
			}
		} else if (mnem === "movk") {
			const im = ops.match(/^([xw]\d+),\s+#(0x[0-9a-f]+|\d+)(?:,\s*lsl\s+#(\d+))?/);
			if (im) {
				const reg = "x" + im[1].slice(1);
				const imm = BigInt(im[2]) & 0xffffn;
				const shift = im[3] ? BigInt(im[3]) : 0n;
				const prev = curRegs.get(reg) ?? 0n;
				const next = (prev & ~(0xffffn << shift)) | (imm << shift);
				curRegs.set(reg, next);
				recordPcCandidate(cur, Number(next));
			}
		}
	}

	return {
		cwasmBytes,
		objdumpBin,
		funcs,
		totals: {
			wasm_funcs: funcs.size,
			host_insns: totalHostInsns,
			stack_spills: totalSpills,
			stack_spill_pct: totalHostInsns ? Number(((100 * totalSpills) / totalHostInsns).toFixed(2)) : 0,
			pure_spills: totalPureSpills,
			pure_spill_pct: totalHostInsns ? Number(((100 * totalPureSpills) / totalHostInsns).toFixed(2)) : 0,
			branches: totalBranches,
			mem_ops: totalMemOps,
		},
	};
}

// ---- Attribution: Whole-ELF AOT vs Online JIT Super-AOT ----

function attributeWholeElfAot(guestProfile, cwasmProfile, manifest, wasmMeta) {
	const funcTable = manifest?.func_table || [];
	const claimedBodyIds = new Set();
	const rows = [];
	let attributionMethod = "manifest+wasm";

	// Fallback map when .wasm is not supplied: infer (guest_va -> wrapper -> body) from .cwasm
	let cwasmVaToBody = null;
	if (!wasmMeta) {
		attributionMethod = "manifest+cwasm-heuristic";
		cwasmVaToBody = new Map();
		for (const f of cwasmProfile.funcs.values()) {
			if (f.pc_immediates.size > 0 && f.host_insns <= 80 && f.callees.length >= 1) {
				const lastCallee = f.callees[f.callees.length - 1];
				for (const pc of f.pc_immediates.keys()) {
					if (!cwasmVaToBody.has(pc)) {
						cwasmVaToBody.set(pc, { wrapperIdx: f.func_idx, bodyIdx: lastCallee });
					}
				}
			}
		}
	}

	for (const entry of funcTable) {
		const va = entry.guest_va;
		const guestFn = guestProfile.byAddr.get(va) || guestProfile.findFn(va);
		const nativeInsns = guestFn?.native_insns || entry.insn_count || Math.floor((entry.size || 0) / 4);
		if (nativeInsns <= 0) continue;

		let exportFuncIdx = null;
		let bodyFuncIdx = null;

		if (wasmMeta) {
			exportFuncIdx = wasmMeta.funcExports.get(entry.export_name) ?? null;
			if (exportFuncIdx !== null) {
				const unwrapped = wasmMeta.wrapperTarget.get(exportFuncIdx);
				if (unwrapped !== undefined && !wasmMeta.exportedFuncIds.has(unwrapped) && cwasmProfile.funcs.has(unwrapped)) {
					bodyFuncIdx = unwrapped;
				} else {
					bodyFuncIdx = exportFuncIdx;
				}
			}
		} else if (cwasmVaToBody?.has(va)) {
			const hit = cwasmVaToBody.get(va);
			exportFuncIdx = hit.wrapperIdx;
			bodyFuncIdx = hit.bodyIdx;
		}

		const cfn = bodyFuncIdx !== null ? cwasmProfile.funcs.get(bodyFuncIdx) : null;
		if (!cfn) continue;

		const sharedBody = claimedBodyIds.has(bodyFuncIdx);
		claimedBodyIds.add(bodyFuncIdx);

		const wrapperCfn = exportFuncIdx !== null && exportFuncIdx !== bodyFuncIdx ? cwasmProfile.funcs.get(exportFuncIdx) : null;
		const hostInsns = cfn.host_insns;
		const expansionRatio = Number((hostInsns / nativeInsns).toFixed(2));
		const stackSpillPct = hostInsns ? Number(((100 * cfn.stack_spills) / hostInsns).toFixed(2)) : 0;
		const pureSpillPct = hostInsns ? Number(((100 * cfn.pure_spills) / hostInsns).toFixed(2)) : 0;

		const displayName =
			guestFn?.name && !/^fn_[0-9a-f]+$/i.test(guestFn.name)
				? guestFn.name
				: entry.symbol_name && !/^fn_[0-9a-f]+$/i.test(entry.symbol_name)
					? entry.symbol_name
					: entry.export_name || `fn_${va.toString(16)}`;

		rows.push({
			name: displayName,
			export_name: entry.export_name,
			guest_va: `0x${va.toString(16)}`,
			guest_va_num: va,
			native_bytes: guestFn?.size ?? entry.size ?? nativeInsns * 4,
			native_insns: nativeInsns,
			native_branches: guestFn?.native_branches ?? 0,
			native_mem_ops: guestFn?.native_mem_ops ?? 0,
			wasm_func_idx: bodyFuncIdx,
			wrapper_func_idx: wrapperCfn ? exportFuncIdx : null,
			wrapper_host_insns: wrapperCfn ? wrapperCfn.host_insns : 0,
			wasm_body_bytes: wasmMeta?.wasmBodyBytes.get(bodyFuncIdx) ?? null,
			host_insns: hostInsns,
			host_bytes: hostInsns * 4,
			jump_table_words: cfn.jump_table_words,
			expansion_ratio: expansionRatio,
			stack_spills: cfn.stack_spills,
			stack_spill_pct: stackSpillPct,
			pure_spills: cfn.pure_spills,
			pure_spill_pct: pureSpillPct,
			branches: cfn.branches,
			mem_ops: cfn.mem_ops,
			shared_body: sharedBody,
			loop_count: entry.loop_count ?? 0,
			br_table_count: entry.br_table_count ?? 0,
		});
	}

	return { rows, attributionMethod, claimedBodyIds };
}

function attributeSuperAot(guestProfile, cwasmProfile, manifest, wasmMeta, jitDir) {
	const byGuestVa = new Map(); // guestFn.addr -> { guestFn, wasmFuncIds: Set<number>, fragments: number }
	const claimedBodyIds = new Set();
	let attributionMethod = "pc-const-heuristic";

	const addMapping = (guestFn, funcIdx) => {
		if (!guestFn || !cwasmProfile.funcs.has(funcIdx)) return;
		let entry = byGuestVa.get(guestFn.addr);
		if (!entry) {
			entry = { guestFn, wasmFuncIds: new Set(), fragments: 0 };
			byGuestVa.set(guestFn.addr, entry);
		}
		entry.wasmFuncIds.add(funcIdx);
		entry.fragments++;
		claimedBodyIds.add(funcIdx);
	};

	// Path 1: Exact mapping using --jit-dir (kwemu.fn SHA-256 -> fn_entry_pc) + super.wasm exports f0..f{N-1}
	if (jitDir && existsSync(jitDir) && wasmMeta && Array.isArray(manifest?.hashes)) {
		const hashToMeta = new Map();
		for (const f of readdirSync(jitDir)) {
			if (!f.endsWith(".wasm")) continue;
			const full = join(jitDir, f);
			const raw = readFileSync(full);
			const sha = createHash("sha256").update(raw).digest("hex");
			try {
				const m = parseWasmModuleMeta(full);
				const kwfnList = m.customSections.get("kwemu.fn");
				if (kwfnList && kwfnList.length > 0) {
					const meta = parseKwemuFnSection(kwfnList[0]);
					if (meta) hashToMeta.set(sha, meta);
				}
			} catch {
				// Skip malformed
			}
		}

		if (hashToMeta.size > 0) {
			attributionMethod = "kwemu.fn+super.wasm";
			const exportedSet = new Set(wasmMeta.exportedFuncIds);
			const seedByGuest = []; // { guestFn, exportIdx, bodyIdx }
			for (let j = 0; j < manifest.hashes.length; j++) {
				const sha = manifest.hashes[j];
				const kwfn = hashToMeta.get(sha);
				if (!kwfn) continue;
				const exportIdx = wasmMeta.funcExports.get(`f${j}`);
				if (exportIdx === undefined) continue;
				const unwrapped = wasmMeta.wrapperTarget.get(exportIdx);
				const bodyIdx = unwrapped !== undefined && cwasmProfile.funcs.has(unwrapped) ? unwrapped : exportIdx;
				const pc = kwfn.fnEntryPc || kwfn.entryPc;
				const guestFn = guestProfile.byAddr.get(pc) || guestProfile.findFn(pc);
				if (guestFn) {
					addMapping(guestFn, bodyIdx);
					if (bodyIdx !== exportIdx) addMapping(guestFn, exportIdx);
					seedByGuest.push({ guestFn, exportIdx, bodyIdx });
				}
			}

			// Attribute non-exported internal helpers (e.g. cold outlines / promoted clones)
			// exclusively reachable from a single guest function's entry in the .cwasm call graph.
			const helperOwners = new Map(); // funcIdx -> Set<guestAddr>
			for (const { guestFn, bodyIdx } of seedByGuest) {
				const visited = new Set([bodyIdx]);
				const queue = [bodyIdx];
				while (queue.length > 0) {
					const curId = queue.shift();
					const cfn = cwasmProfile.funcs.get(curId);
					if (!cfn) continue;
					for (const callee of cfn.callees) {
						if (visited.has(callee) || exportedSet.has(callee) || claimedBodyIds.has(callee)) continue;
						visited.add(callee);
						if (!helperOwners.has(callee)) helperOwners.set(callee, new Set());
						helperOwners.get(callee).add(guestFn.addr);
						queue.push(callee);
					}
				}
			}
			for (const [helperId, owners] of helperOwners.entries()) {
				if (owners.size === 1) {
					const onlyAddr = [...owners][0];
					const gf = guestProfile.byAddr.get(onlyAddr);
					if (gf) addMapping(gf, helperId);
				}
			}
		}
	}

	// Path 2: Fallback PC-immediate heuristic ONLY when kwemu.fn + super.wasm were unavailable
	if (attributionMethod !== "kwemu.fn+super.wasm") {
		for (const cfn of cwasmProfile.funcs.values()) {
			if (claimedBodyIds.has(cfn.func_idx)) continue;
			if (cfn.pc_immediates.size === 0) continue;
			const votes = new Map(); // guestFn.addr -> count
			for (const [pc, cnt] of cfn.pc_immediates.entries()) {
				const gf = guestProfile.findFn(pc);
				if (gf) votes.set(gf.addr, (votes.get(gf.addr) || 0) + cnt);
			}
			if (votes.size === 0) continue;
			let bestAddr = null;
			let bestCnt = -1;
			for (const [addr, cnt] of votes.entries()) {
				if (cnt > bestCnt) {
					bestCnt = cnt;
					bestAddr = addr;
				}
			}
			const gf = guestProfile.byAddr.get(bestAddr);
			if (gf) addMapping(gf, cfn.func_idx);
		}
	}

	const rows = [];
	for (const { guestFn, wasmFuncIds, fragments } of byGuestVa.values()) {
		const nativeInsns = guestFn.native_insns;
		if (nativeInsns <= 0) continue;
		let hostInsns = 0;
		let jumpTableWords = 0;
		let stackSpills = 0;
		let pureSpills = 0;
		let branches = 0;
		let memOps = 0;
		const idList = [...wasmFuncIds].sort((a, b) => a - b);
		for (const fid of idList) {
			const cfn = cwasmProfile.funcs.get(fid);
			if (!cfn) continue;
			hostInsns += cfn.host_insns;
			jumpTableWords += cfn.jump_table_words;
			stackSpills += cfn.stack_spills;
			pureSpills += cfn.pure_spills;
			branches += cfn.branches;
			memOps += cfn.mem_ops;
		}
		rows.push({
			name: guestFn.name,
			export_name: guestFn.name,
			guest_va: `0x${guestFn.addr.toString(16)}`,
			guest_va_num: guestFn.addr,
			native_bytes: guestFn.size,
			native_insns: nativeInsns,
			native_branches: guestFn.native_branches,
			native_mem_ops: guestFn.native_mem_ops,
			wasm_func_idx: idList.length === 1 ? idList[0] : idList,
			wasm_func_count: idList.length,
			fragments,
			host_insns: hostInsns,
			host_bytes: hostInsns * 4,
			jump_table_words: jumpTableWords,
			expansion_ratio: Number((hostInsns / nativeInsns).toFixed(2)),
			stack_spills: stackSpills,
			stack_spill_pct: hostInsns ? Number(((100 * stackSpills) / hostInsns).toFixed(2)) : 0,
			pure_spills: pureSpills,
			pure_spill_pct: hostInsns ? Number(((100 * pureSpills) / hostInsns).toFixed(2)) : 0,
			branches,
			mem_ops: memOps,
			shared_body: false,
		});
	}

	return { rows, attributionMethod, claimedBodyIds };
}

// ---- Summary Statistics & Markdown Rendering ----

function percentile(sorted, p) {
	if (sorted.length === 0) return 0;
	const idx = Math.min(sorted.length - 1, Math.floor(sorted.length * p));
	return sorted[idx];
}

const GOLDILOCKS_HOST_INSNS_THRESHOLD = 2500;
const GOLDILOCKS_SPILL_PCT_THRESHOLD = 15.0;

function classifyGoldilocks(hostInsns, stackSpillPct) {
	const oversized = hostInsns > GOLDILOCKS_HOST_INSNS_THRESHOLD;
	const highSpill = stackSpillPct > GOLDILOCKS_SPILL_PCT_THRESHOLD;
	const reasons = [];
	if (oversized) reasons.push(`host_insns>${GOLDILOCKS_HOST_INSNS_THRESHOLD}`);
	if (highSpill) reasons.push(`spill>${GOLDILOCKS_SPILL_PCT_THRESHOLD}%`);
	return {
		goldilocks_split_candidate: oversized || highSpill,
		goldilocks_reasons: reasons,
	};
}

function buildReport(meta, guestProfile, cwasmProfile, rows, opts) {
	const annotatedRows = rows.map((r) => ({
		...r,
		...classifyGoldilocks(r.host_insns, r.stack_spill_pct),
	}));
	const uniqueRows = annotatedRows.filter((r) => !r.shared_body);
	let matchedNativeInsns = 0;
	let matchedHostInsns = 0;
	let matchedSpills = 0;
	let matchedPureSpills = 0;
	let matchedBranches = 0;
	let matchedMemOps = 0;
	let wrapperHostInsns = 0;
	let goldilocksCount = 0;
	let goldilocksOversizedCount = 0;
	let goldilocksHighSpillCount = 0;
	let goldilocksHostInsns = 0;

	for (const r of uniqueRows) {
		matchedNativeInsns += r.native_insns;
		matchedHostInsns += r.host_insns;
		matchedSpills += r.stack_spills;
		matchedPureSpills += r.pure_spills;
		matchedBranches += r.branches;
		matchedMemOps += r.mem_ops;
		wrapperHostInsns += r.wrapper_host_insns || 0;
		if (r.goldilocks_split_candidate) {
			goldilocksCount++;
			goldilocksHostInsns += r.host_insns;
			if (r.host_insns > GOLDILOCKS_HOST_INSNS_THRESHOLD) goldilocksOversizedCount++;
			if (r.stack_spill_pct > GOLDILOCKS_SPILL_PCT_THRESHOLD) goldilocksHighSpillCount++;
		}
	}

	const ratios = uniqueRows.map((r) => r.expansion_ratio).sort((a, b) => a - b);
	const weightedExpansionRatio = matchedNativeInsns
		? Number((matchedHostInsns / matchedNativeInsns).toFixed(2))
		: 0;
	const wholeModuleExpansionRatio = guestProfile.totalTextInsns
		? Number((cwasmProfile.totals.host_insns / guestProfile.totalTextInsns).toFixed(2))
		: 0;

	const topBiggest = [...uniqueRows]
		.sort((a, b) => b.host_insns - a.host_insns || b.expansion_ratio - a.expansion_ratio)
		.slice(0, opts.top);

	const topExpansion = [...uniqueRows]
		.filter((r) => r.native_insns >= opts.minInsns)
		.sort((a, b) => b.expansion_ratio - a.expansion_ratio || b.host_insns - a.host_insns)
		.slice(0, opts.top);

	const topSpills = [...uniqueRows]
		.filter((r) => r.host_insns >= 64)
		.sort((a, b) => b.stack_spill_pct - a.stack_spill_pct || b.stack_spills - a.stack_spills)
		.slice(0, Math.min(10, opts.top));

	const goldilocksCandidates = [...uniqueRows]
		.filter((r) => r.goldilocks_split_candidate)
		.sort((a, b) => b.host_insns - a.host_insns || b.stack_spill_pct - a.stack_spill_pct);

	return {
		schema_version: 2,
		timestamp: new Date().toISOString(),
		elf: meta.elfPath,
		elf_name: basename(meta.elfPath),
		mode: meta.mode,
		attribution_method: meta.attributionMethod,
		objdump_bin: cwasmProfile.objdumpBin,
		opt_level: meta.optLevel,
		wasm_opt_level: meta.wasmOptLevel,
		cwasm_bytes: cwasmProfile.cwasmBytes,
		wasm_bytes: meta.wasmBytes,
		goldilocks_thresholds: {
			host_insns_gt: GOLDILOCKS_HOST_INSNS_THRESHOLD,
			stack_spill_pct_gt: GOLDILOCKS_SPILL_PCT_THRESHOLD,
		},
		aggregate: {
			guest_total_functions: guestProfile.functions.length,
			guest_total_text_insns: guestProfile.totalTextInsns,
			cwasm_total_functions: cwasmProfile.totals.wasm_funcs,
			cwasm_total_host_insns: cwasmProfile.totals.host_insns,
			cwasm_total_stack_spill_pct: cwasmProfile.totals.stack_spill_pct,
			cwasm_total_pure_spill_pct: cwasmProfile.totals.pure_spill_pct,
			matched_functions: annotatedRows.length,
			unique_body_functions: uniqueRows.length,
			shared_body_functions: annotatedRows.length - uniqueRows.length,
			matched_native_insns: matchedNativeInsns,
			matched_host_insns: matchedHostInsns,
			wrapper_host_insns: wrapperHostInsns,
			weighted_expansion_ratio: weightedExpansionRatio,
			whole_module_expansion_ratio: wholeModuleExpansionRatio,
			median_expansion_ratio: Number(percentile(ratios, 0.5).toFixed(2)),
			p90_expansion_ratio: Number(percentile(ratios, 0.9).toFixed(2)),
			matched_stack_spills: matchedSpills,
			matched_stack_spill_pct: matchedHostInsns
				? Number(((100 * matchedSpills) / matchedHostInsns).toFixed(2))
				: 0,
			matched_pure_spill_pct: matchedHostInsns
				? Number(((100 * matchedPureSpills) / matchedHostInsns).toFixed(2))
				: 0,
			matched_branches: matchedBranches,
			matched_mem_ops: matchedMemOps,
			goldilocks_split_candidates: goldilocksCount,
			goldilocks_oversized_gt_2500: goldilocksOversizedCount,
			goldilocks_high_spill_gt_15pct: goldilocksHighSpillCount,
			goldilocks_host_insns_share_pct: matchedHostInsns
				? Number(((100 * goldilocksHostInsns) / matchedHostInsns).toFixed(1))
				: 0,
		},
		top_biggest: topBiggest,
		top_expansion: topExpansion,
		top_spills: topSpills,
		goldilocks_split_candidates_top20: goldilocksCandidates.slice(0, 20),
		functions: uniqueRows.sort((a, b) => b.host_insns - a.host_insns),
	};
}

function fmtFuncIdx(idx) {
	if (Array.isArray(idx)) return idx.length <= 3 ? idx.join(",") : `${idx[0]}..(${idx.length})`;
	return idx === null || idx === undefined ? "-" : String(idx);
}

function fmtGoldilocks(r) {
	if (!r.goldilocks_split_candidate) return "-";
	const over = r.host_insns > GOLDILOCKS_HOST_INSNS_THRESHOLD;
	const spill = r.stack_spill_pct > GOLDILOCKS_SPILL_PCT_THRESHOLD;
	if (over && spill) return "**SPLIT (size+spill)**";
	if (over) return "**SPLIT (size)**";
	return "**SPLIT (spill)**";
}

function renderMarkdown(report, opts) {
	const a = report.aggregate;
	const lines = [
		`# Per-Function Host ARM64 Expansion Profile — \`${report.elf_name}\` (${report.mode})`,
		"",
		`- **Timestamp**: ${report.timestamp}`,
		`- **Mode**: \`${report.mode}\` (attribution: \`${report.attribution_method}\`, Cranelift \`--opt-level ${report.opt_level}\`, Wasm opt: \`${report.wasm_opt_level || "n/a"}\`)`,
		`- **Disassembler**: \`${report.objdump_bin}\``,
		`- **Artifacts**: \`.cwasm\` = **${(report.cwasm_bytes / 1024).toFixed(1)} KiB**${report.wasm_bytes ? `, \`.wasm\` = **${(report.wasm_bytes / 1024).toFixed(1)} KiB**` : ""}`,
		`- **Matched Functions**: **${a.matched_functions} / ${a.guest_total_functions}** guest functions (${a.unique_body_functions} unique bodies${a.shared_body_functions ? `, ${a.shared_body_functions} deduplicated stubs` : ""}; \`${a.cwasm_total_functions}\` Cranelift functions in \`.cwasm\`)`,
		`- **Aggregate Weighted Expansion Ratio (matched bodies)**: **${a.weighted_expansion_ratio.toFixed(2)}×** (\`${a.matched_native_insns.toLocaleString()}\` native AArch64 → \`${a.matched_host_insns.toLocaleString()}\` host Cranelift ARM64 insns; median **${a.median_expansion_ratio.toFixed(2)}×**, p90 **${a.p90_expansion_ratio.toFixed(2)}×**)`,
		`- **Whole-Module Expansion Ratio (incl. wrappers/helpers)**: **${a.whole_module_expansion_ratio.toFixed(2)}×** (\`${a.guest_total_text_insns.toLocaleString()}\` guest \`.text\` → \`${a.cwasm_total_host_insns.toLocaleString()}\` total \`.cwasm\` insns)`,
		`- **Aggregate Stack Spill %**: **${a.matched_stack_spill_pct.toFixed(2)}%** matched bodies / **${a.cwasm_total_stack_spill_pct.toFixed(2)}%** whole \`.cwasm\` (pure \`ldr/str/ldur/stur\`: **${a.matched_pure_spill_pct.toFixed(2)}%**)`,
		`- **Goldilocks Split Candidates** (\`host_insns > 2500\` OR \`stack_spill_pct > 15%\`): **${a.goldilocks_split_candidates} / ${a.unique_body_functions}** functions (**${a.goldilocks_host_insns_share_pct}%** of matched host ARM64 insns; \`${a.goldilocks_oversized_gt_2500}\` oversized \`>2500\`, \`${a.goldilocks_high_spill_gt_15pct}\` high-spill \`>15%\`)`,
		"",
		`## 1. Top-${report.top_biggest.length} Biggest Functions (by Host Cranelift ARM64 Insns)`,
		"",
		"| Rank | Function | Guest VA | Native Insns | Host ARM64 Insns | Expansion | Stack Spill % | Branches | Mem Ops | Goldilocks | Wasm Fn# |",
		"| ---: | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |",
	];

	report.top_biggest.forEach((r, idx) => {
		lines.push(
			`| ${idx + 1} | \`${r.name}\` | \`${r.guest_va}\` | ${r.native_insns.toLocaleString()} | **${r.host_insns.toLocaleString()}** | **${r.expansion_ratio.toFixed(2)}×** | ${r.stack_spill_pct.toFixed(1)}% | ${r.branches.toLocaleString()} | ${r.mem_ops.toLocaleString()} | ${fmtGoldilocks(r)} | ${fmtFuncIdx(r.wasm_func_idx)} |`,
		);
	});

	lines.push(
		"",
		`## 2. Top-${report.top_expansion.length} Highest Expansion Ratio Functions (\`native_insns >= ${opts.minInsns}\`)`,
		"",
		"| Rank | Function | Guest VA | Native Insns | Host ARM64 Insns | Expansion | Stack Spill % | Branches | Mem Ops | Goldilocks | Wasm Fn# |",
		"| ---: | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |",
	);

	report.top_expansion.forEach((r, idx) => {
		lines.push(
			`| ${idx + 1} | \`${r.name}\` | \`${r.guest_va}\` | ${r.native_insns.toLocaleString()} | ${r.host_insns.toLocaleString()} | **${r.expansion_ratio.toFixed(2)}×** | ${r.stack_spill_pct.toFixed(1)}% | ${r.branches.toLocaleString()} | ${r.mem_ops.toLocaleString()} | ${fmtGoldilocks(r)} | ${fmtFuncIdx(r.wasm_func_idx)} |`,
		);
	});

	if (report.top_spills.length > 0) {
		lines.push(
			"",
			`## 3. Top-${report.top_spills.length} Highest Register-Spill Pressure Functions (\`host_insns >= 64\`)`,
			"",
			"| Rank | Function | Guest VA | Native Insns | Host ARM64 Insns | Expansion | Stack Spill % | Pure Spill % | Spills | Goldilocks |",
			"| ---: | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
		);
		report.top_spills.forEach((r, idx) => {
			lines.push(
				`| ${idx + 1} | \`${r.name}\` | \`${r.guest_va}\` | ${r.native_insns.toLocaleString()} | ${r.host_insns.toLocaleString()} | ${r.expansion_ratio.toFixed(2)}× | **${r.stack_spill_pct.toFixed(1)}%** | ${r.pure_spill_pct.toFixed(1)}% | ${r.stack_spills.toLocaleString()} | ${fmtGoldilocks(r)} |`,
			);
		});
	}

	lines.push("");
	return lines.join("\n");
}

// ---- CLI Argument Parsing & Auto-Build Pipelines ----

function parseArgs(argv) {
	const opts = {
		elf: null,
		cwasm: null,
		wasm: null,
		manifest: null,
		jitDir: null,
		symElf: null,
		mode: "auto", // auto | elf-aot | super-aot
		optLevel: "speed",
		noOpt: false,
		benchArgs: [],
		top: 20,
		minInsns: 16,
		out: null,
		mdOut: null,
	};
	for (let i = 2; i < argv.length; i++) {
		const a = argv[i];
		if (a === "--elf" && argv[i + 1]) opts.elf = resolve(argv[++i]);
		else if (a === "--cwasm" && argv[i + 1]) opts.cwasm = resolve(argv[++i]);
		else if (a === "--wasm" && argv[i + 1]) opts.wasm = resolve(argv[++i]);
		else if (a === "--manifest" && argv[i + 1]) opts.manifest = resolve(argv[++i]);
		else if (a === "--jit-dir" && argv[i + 1]) opts.jitDir = resolve(argv[++i]);
		else if (a === "--sym-elf" && argv[i + 1]) opts.symElf = resolve(argv[++i]);
		else if (a === "--mode" && argv[i + 1]) opts.mode = argv[++i];
		else if (a === "--opt-level" && argv[i + 1]) opts.optLevel = argv[++i];
		else if (a === "--no-opt") opts.noOpt = true;
		else if (a === "--bench-args" && argv[i + 1]) {
			opts.benchArgs = argv[++i].split(",").filter((s) => s.length > 0);
		} else if (a === "--top" && argv[i + 1]) opts.top = Number(argv[++i]);
		else if (a === "--min-insns" && argv[i + 1]) opts.minInsns = Number(argv[++i]);
		else if (a === "--out" && argv[i + 1]) opts.out = resolve(argv[++i]);
		else if (a === "--md" && argv[i + 1]) opts.mdOut = resolve(argv[++i]);
		else if (a === "--help" || a === "-h") {
			console.log(
				"Usage:\n" +
					"  node bench/fn-arm64-profile.mjs --elf <guest.elf> [options]\n\n" +
					"Options:\n" +
					"  --cwasm <path>        Precompiled .cwasm (Whole-ELF AOT or --super-aot)\n" +
					"  --wasm <path>         Companion .wasm (auto-precompiles .cwasm if --cwasm omitted)\n" +
					"  --manifest <path>     Companion .manifest.json (pack-*.manifest.json or super*.json)\n" +
					"  --jit-dir <dir>       Dumped JIT .wasm dir for exact super-aot kwemu.fn mapping\n" +
					"  --sym-elf <path>      Optional unstripped ELF to enrich stripped symbol names\n" +
					"  --mode <mode>         auto | elf-aot | super-aot (auto-builds if no --cwasm/--wasm)\n" +
					"  --opt-level <lvl>     Cranelift opt level for auto-precompile (default: speed)\n" +
					"  --no-opt              Skip wasm-opt -O3 when auto-building elf-aot\n" +
					"  --bench-args <a,b>    Guest args when auto-running super-aot (e.g. 1)\n" +
					"  --top <N>             Top-N functions in Markdown tables (default: 20)\n" +
					"  --min-insns <N>       Min native_insns for Highest-Expansion table (default: 16)\n" +
					"  --out <path.json>     Write JSON report (also writes .md unless --md set)\n" +
					"  --md <path.md>        Write Markdown report",
			);
			process.exit(0);
		} else if (!a.startsWith("-") && !opts.elf) {
			opts.elf = resolve(a);
		}
	}
	if (!opts.elf) {
		console.error("Error: --elf <guest.elf> is required (use --help for usage).");
		process.exit(2);
	}
	if (!existsSync(opts.elf)) {
		console.error(`Error: guest ELF not found: ${opts.elf}`);
		process.exit(2);
	}
	if (opts.out && !opts.mdOut) opts.mdOut = opts.out.replace(/\.json$/, ".md");
	return opts;
}

function precompileWasm(wasmPath, outCwasmPath, optLevel = "speed") {
	if (!existsSync(RUNNER)) {
		throw new Error(`Missing kwemu-wasmtime binary at ${RUNNER}`);
	}
	const r = spawnSync(
		RUNNER,
		["precompile", "--opt-level", optLevel, "--wasm", wasmPath, "--out", outCwasmPath],
		{ encoding: "utf8", maxBuffer: 16 * 1024 * 1024 },
	);
	if (r.status !== 0 || !existsSync(outCwasmPath)) {
		throw new Error(`kwemu-wasmtime precompile failed (rc=${r.status}): ${r.stderr || r.stdout}`);
	}
}

function autoDiscoverCompanion(basePath, exts) {
	if (!basePath) return null;
	const dir = dirname(basePath);
	const stem = basePath.replace(/\.(cwasm|wasm|manifest\.json|json)$/i, "");
	for (const ext of exts) {
		const candidate = `${stem}${ext}`;
		if (existsSync(candidate)) return candidate;
	}
	// Try matching single file in same directory
	const entries = readdirSync(dir);
	for (const ext of exts) {
		const hits = entries.filter((e) => e.endsWith(ext));
		if (hits.length === 1) return join(dir, hits[0]);
	}
	return null;
}

function main() {
	const opts = parseArgs(process.argv);
	const tmpWork = mkdtempSync(join(tmpdir(), "kwemu-fn-profile-"));

	try {
		let cwasmPath = opts.cwasm;
		let wasmPath = opts.wasm;
		let manifestPath = opts.manifest;
		let jitDir = opts.jitDir;
		let mode = opts.mode;

		// Auto-discover companion files if user supplied partial paths
		if (cwasmPath && !wasmPath) wasmPath = autoDiscoverCompanion(cwasmPath, [".wasm"]);
		if (cwasmPath && !manifestPath) manifestPath = autoDiscoverCompanion(cwasmPath, [".manifest.json", ".json"]);
		if (wasmPath && !manifestPath) manifestPath = autoDiscoverCompanion(wasmPath, [".manifest.json", ".json"]);
		if (wasmPath && !cwasmPath) {
			const existing = autoDiscoverCompanion(wasmPath, [".cwasm"]);
			if (existing) {
				cwasmPath = existing;
			} else {
				cwasmPath = join(tmpWork, "precompiled.cwasm");
				process.stderr.write(`[fn-profile] precompiling ${basename(wasmPath)} -> .cwasm (opt=${opts.optLevel})...\n`);
				precompileWasm(wasmPath, cwasmPath, opts.optLevel);
			}
		}

		// Auto-build when neither --cwasm nor --wasm was provided
		if (!cwasmPath) {
			if (mode === "auto") mode = "elf-aot";
			if (mode === "elf-aot") {
				process.stderr.write(`[fn-profile] packing ${basename(opts.elf)} via tools/elf-aot (opt=${opts.noOpt ? "none" : "O3"})...\n`);
				const pack = buildElfAotPack(opts.elf, tmpWork, {
					optimize: !opts.noOpt,
					hwMemDirect: true,
					abiVersion: 2,
					validate: false,
				});
				wasmPath = pack.packWasmPath;
				manifestPath = pack.packManifestPath;
				cwasmPath = join(tmpWork, "pack.cwasm");
				process.stderr.write(`[fn-profile] precompiling Whole-ELF AOT .wasm -> .cwasm (opt=${opts.optLevel})...\n`);
				precompileWasm(wasmPath, cwasmPath, opts.optLevel);
			} else if (mode === "super-aot") {
				if (!existsSync(RUNNER)) throw new Error(`Missing runner: ${RUNNER}`);
				jitDir = join(tmpWork, "jit");
				const superDir = join(tmpWork, "super");
				mkdirSync(jitDir, { recursive: true });
				mkdirSync(superDir, { recursive: true });
				const benchArgs =
					opts.benchArgs.length > 0
						? opts.benchArgs
						: basename(opts.elf).startsWith("e2e_")
							? ["1"]
							: [];
				process.stderr.write(`[fn-profile] running ${basename(opts.elf)} --dump-jit (${benchArgs.join(" ")})...\n`);
				const runR = spawnSync(
					RUNNER,
					["run", "--backend", "aot", "--dump-jit", jitDir, opts.elf, ...benchArgs],
					{ cwd: ROOT, encoding: "utf8", maxBuffer: 16 * 1024 * 1024 },
				);
				if (runR.status !== 0) {
					throw new Error(`kwemu-wasmtime run failed (rc=${runR.status}): ${runR.stderr}`);
				}
				process.stderr.write("[fn-profile] linking Super-Module via super-link...\n");
				const linkR = spawnSync(
					RUNNER,
					["super-link", "--in-dir", jitDir, "--out-dir", superDir, "--opt-level", opts.optLevel],
					{ cwd: ROOT, encoding: "utf8", maxBuffer: 16 * 1024 * 1024 },
				);
				if (linkR.status !== 0) {
					throw new Error(`kwemu-wasmtime super-link failed (rc=${linkR.status}): ${linkR.stderr}`);
				}
				wasmPath = join(superDir, "super.wasm");
				cwasmPath = join(superDir, "super.cwasm");
				manifestPath = join(superDir, "super.manifest.json");
			} else {
				throw new Error(`Unknown --mode: ${mode} (expected auto, elf-aot, or super-aot)`);
			}
		}

		const manifest = manifestPath && existsSync(manifestPath)
			? JSON.parse(readFileSync(manifestPath, "utf8"))
			: null;

		// Auto-detect mode from manifest if needed
		if (mode === "auto") {
			if (manifest && Array.isArray(manifest.func_table)) mode = "elf-aot";
			else if (manifest && Array.isArray(manifest.hashes)) mode = "super-aot";
			else mode = "elf-aot";
		}

		process.stderr.write(`[fn-profile] disassembling native AArch64 ELF ${basename(opts.elf)}...\n`);
		const guestProfile = profileGuestElf(opts.elf, opts.symElf);

		process.stderr.write(`[fn-profile] disassembling host Cranelift .cwasm ${basename(cwasmPath)}...\n`);
		const cwasmProfile = profileCwasm(cwasmPath, guestProfile.textMin, guestProfile.textMax);

		const wasmMeta = wasmPath && existsSync(wasmPath) ? parseWasmModuleMeta(wasmPath) : null;

		const attributed =
			mode === "super-aot"
				? attributeSuperAot(guestProfile, cwasmProfile, manifest, wasmMeta, jitDir)
				: attributeWholeElfAot(guestProfile, cwasmProfile, manifest, wasmMeta);

		const report = buildReport(
			{
				elfPath: opts.elf,
				mode,
				attributionMethod: attributed.attributionMethod,
				optLevel: opts.optLevel,
				wasmOptLevel: manifest?.wasm_opt_level ?? (mode === "super-aot" ? "super-link" : null),
				wasmBytes: wasmMeta?.wasmBytes ?? manifest?.wasm_bytes ?? null,
			},
			guestProfile,
			cwasmProfile,
			attributed.rows,
			opts,
		);

		const md = renderMarkdown(report, opts);

		if (opts.out) {
			mkdirSync(dirname(opts.out), { recursive: true });
			writeFileSync(opts.out, JSON.stringify(report, null, 2) + "\n");
		}
		if (opts.mdOut) {
			mkdirSync(dirname(opts.mdOut), { recursive: true });
			writeFileSync(opts.mdOut, md);
		}
		if (opts.out || opts.mdOut) {
			process.stderr.write(
				`[fn-profile] matched=${report.aggregate.matched_functions}/${report.aggregate.guest_total_functions} ` +
					`weighted_expansion=${report.aggregate.weighted_expansion_ratio}x ` +
					`whole_module=${report.aggregate.whole_module_expansion_ratio}x ` +
					`spill=${report.aggregate.matched_stack_spill_pct}%\n`,
			);
			console.log(`Wrote ${[opts.out, opts.mdOut].filter(Boolean).join(" and ")}`);
		} else {
			console.log(md);
		}
	} finally {
		rmSync(tmpWork, { recursive: true, force: true });
	}
}

main();
