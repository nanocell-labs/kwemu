#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 nanocell-labs
//
// Capture a permanent, diffable multi-layer trace snapshot for kwemu benchmarks
// AND Whole-ELF AOT packs (`--elf-aot <path.wasm>`):
//   1. Wasm3 bytecode forensics (op histogram, mem0 vs mem1 vs mem2 .rodata,
//      hw_perm, local.*, i32.wrap_i64, call_ref, return_call_ref, try_table,
//      *.const, atomic/fence, wide-arith, relaxed-SIMD, declared locals, kwemu.fn)
//   2. Host native ARM64 machine-code forensics on .cwasm (total insns, regalloc
//      spills [sp]/[x29], branches, mem_ops, hardware atomics/fences)
//   3. Runtime & Super-AOT metrics (instret, time_ms, MIPS, SHA)
//
// Usage:
//   node bench/trace-snapshot.mjs --tag v10 [--benches e2e_sqlite,json_parse,...] [--super-aot] [--out bench/traces/v10.json]
//   node bench/trace-snapshot.mjs --tag w16-aot --elf-aot e2e_sqlite=/path/to/pack.wasm [--cwasm /path/to/pack.cwasm] [--out bench/traces/w16-aot.json]

import { execFileSync, spawnSync } from "node:child_process";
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

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(__dirname, "..");
const RUNNER = join(ROOT, "host/wasmtime/target/release/kwemu-wasmtime");

const DEFAULT_BENCHES = [
	{ name: "e2e_sqlite", path: "zig-out/guest/e2e/e2e_sqlite.elf", args: ["1"] },
	{ name: "e2e_quickjs", path: "zig-out/guest/e2e/e2e_quickjs.elf", args: ["1"] },
	{ name: "e2e_zstd", path: "zig-out/guest/e2e/e2e_zstd.elf", args: ["1"] },
	{ name: "e2e_chess", path: "zig-out/guest/e2e/e2e_chess.elf", args: ["1"] },
	{ name: "json_parse", path: "zig-out/guest/corpus/json_parse.elf", args: [] },
	{ name: "gemm_lu", path: "zig-out/guest/corpus/gemm_lu.elf", args: [] },
	{ name: "mem_scan_simd", path: "zig-out/guest/corpus/mem_scan_simd.elf", args: [] },
	{ name: "rbtree_hash", path: "zig-out/guest/corpus/rbtree_hash.elf", args: [] },
	{ name: "bytecode_vm", path: "zig-out/guest/corpus/bytecode_vm.elf", args: [] },
	{ name: "bignum_rsa", path: "zig-out/guest/corpus/bignum_rsa.elf", args: [] },
];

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

function runObjdump(filePath) {
	const order = cachedObjdump
		? [cachedObjdump, ...OBJDUMP_CANDIDATES.filter((c) => c !== cachedObjdump)]
		: OBJDUMP_CANDIDATES;
	for (const bin of order) {
		const r = spawnSync(bin, ["-d", filePath], {
			encoding: "utf8",
			maxBuffer: 256 * 1024 * 1024,
		});
		if (!r.error && r.status === 0 && r.stdout && /^\s*[0-9a-f]+:\s+[0-9a-f]{8}\s+/im.test(r.stdout)) {
			cachedObjdump = bin;
			return r.stdout;
		}
	}
	return null;
}

function parseElfAotArg(spec) {
	// Supports `name=/path/to/mod.wasm` or `/path/to/mod.wasm`
	const eq = spec.indexOf("=");
	if (eq > 0 && !existsSync(spec)) {
		return { name: spec.slice(0, eq).trim(), wasmPath: resolve(spec.slice(eq + 1).trim()) };
	}
	const wasmPath = resolve(spec.trim());
	return { name: null, wasmPath };
}

function parseArgs(argv) {
	const opts = {
		tag: "snapshot",
		benches: null,
		withJit: false,
		superAot: false,
		fastFp: false,
		optLevel: "speed",
		elfAot: [],
		cwasmOverrides: [],
		out: null,
		mdOut: null,
	};
	for (let i = 2; i < argv.length; i++) {
		const a = argv[i];
		if (a === "--tag" && argv[i + 1]) opts.tag = argv[++i];
		else if (a === "--benches" && argv[i + 1]) {
			opts.benches = argv[++i].split(",").map((s) => s.trim()).filter(Boolean);
			opts.withJit = true;
		} else if (a === "--with-jit") opts.withJit = true;
		else if (a === "--super-aot") opts.superAot = true;
		else if (a === "--fast-fp") opts.fastFp = true;
		else if (a === "--opt-level" && argv[i + 1]) opts.optLevel = argv[++i];
		else if (a === "--elf-aot" && argv[i + 1]) {
			for (const part of argv[++i].split(",").map((s) => s.trim()).filter(Boolean)) {
				opts.elfAot.push(parseElfAotArg(part));
			}
		} else if (a === "--cwasm" && argv[i + 1]) {
			opts.cwasmOverrides.push(resolve(argv[++i]));
		} else if (a === "--out" && argv[i + 1]) opts.out = resolve(argv[++i]);
		else if (a === "--md" && argv[i + 1]) opts.mdOut = resolve(argv[++i]);
		else if (a === "--help" || a === "-h") {
			console.log(
				"Usage:\n" +
					"  node bench/trace-snapshot.mjs --tag <name> [options]\n\n" +
					"Options:\n" +
					"  --benches a,b             Online JIT benchmarks to trace\n" +
					"  --with-jit                Also run default online JIT benchmarks alongside --elf-aot\n" +
					"  --super-aot               Enable --super-aot on online JIT runs\n" +
					"  --fast-fp                 Enable --fast-fp on online JIT runs\n" +
					"  --elf-aot [name=]<p.wasm> Snapshot Whole-ELF AOT .wasm (+ companion/precompiled .cwasm)\n" +
					"  --cwasm <p.cwasm>         Explicit .cwasm corresponding to --elf-aot entry\n" +
					"  --opt-level <lvl>         Cranelift opt level for auto-precompiling --elf-aot (default: speed)\n" +
					"  --out <path.json>         Output JSON path (default: bench/traces/<tag>.json)\n" +
					"  --md <path.md>            Output Markdown path",
			);
			process.exit(0);
		}
	}
	if (!opts.out) opts.out = join(ROOT, "bench/traces", `${opts.tag}.json`);
	if (!opts.mdOut) opts.mdOut = opts.out.replace(/\.json$/, ".md");
	return opts;
}

function gitHead() {
	try {
		const sha = execFileSync("git", ["rev-parse", "--short=12", "HEAD"], { cwd: ROOT, encoding: "utf8" }).trim();
		const dirty = execFileSync("git", ["status", "--porcelain"], { cwd: ROOT, encoding: "utf8" }).trim().length > 0;
		return dirty ? `${sha}-dirty` : sha;
	} catch {
		return "unknown";
	}
}

function analyzeWasmFiles(files) {
	let totalBytes = 0;
	let kwfnModules = 0;
	let funcs = 0;
	let totalOps = 0;
	let totalLocalsDeclared = 0;
	let maxLocalsPerFunc = 0;
	let mem0 = 0;
	let mem1 = 0;
	let mem2 = 0;
	let mem3 = 0;
	let setGetPairs = 0;
	let hwPermLoad8 = 0;
	let atomicOps = 0;
	let atomicFences = 0;
	let wideArithOps = 0;
	let relaxedSimdOps = 0;
	let simdOps = 0;
	let brTables = 0;
	let callIndirects = 0;
	let callRefs = 0;
	let returnCallRefs = 0;
	let tryTables = 0;
	const opCounts = Object.create(null);

	for (const f of files) {
		const raw = readFileSync(f);
		totalBytes += raw.length;
		if (raw.includes(Buffer.from("kwemu.fn"))) kwfnModules++;

		let wat = "";
		try {
			wat = execFileSync("wasm-tools", ["print", f], { encoding: "utf8", maxBuffer: 256 * 1024 * 1024 });
		} catch {
			continue;
		}
		let curFuncLocals = 0;
		let prevSetLocal = null;
		for (const rawLine of wat.split("\n")) {
			const s = rawLine.trim();
			if (!s || s.startsWith(";;")) continue;
			if (s.startsWith("(func ")) {
				if (funcs > 0 && curFuncLocals > maxLocalsPerFunc) maxLocalsPerFunc = curFuncLocals;
				funcs++;
				curFuncLocals = 0;
				prevSetLocal = null;
				continue;
			}
			if (s.startsWith("(local ")) {
				const inner = s.slice(7, s.lastIndexOf(")")).trim().split(/\s+/);
				const count = inner.filter((tok) => /^(i32|i64|f32|f64|v128|funcref|externref)$/.test(tok)).length;
				totalLocalsDeclared += count;
				curFuncLocals += count;
				continue;
			}
			if (s.startsWith("(") || s.startsWith(")")) {
				prevSetLocal = null;
				continue;
			}
			const parts = s.split(/\s+/);
			const op = parts[0];
			if (op === "end") {
				prevSetLocal = null;
				continue;
			}
			opCounts[op] = (opCounts[op] || 0) + 1;
			totalOps++;

			if (op === "local.set" && parts[1]) {
				prevSetLocal = parts[1];
			} else if (op === "local.get" && parts[1] && prevSetLocal === parts[1]) {
				setGetPairs++;
				prevSetLocal = null;
			} else {
				prevSetLocal = null;
			}

			if (/^(?:i32|i64|f32|f64|v128)\.(?:load|store)/.test(op)) {
				const arg1 = parts[1] || "";
				const rest = s.slice(op.length);
				if (arg1 === "3" || rest.includes("(;3;)")) {
					mem3++;
				} else if (arg1 === "2" || rest.includes("(;2;)")) {
					mem2++;
				} else if (arg1 === "1" || rest.includes("(;1;)")) {
					mem1++;
				} else {
					mem0++;
					if (op === "i32.load8_u") hwPermLoad8++;
				}
			}
			if (op === "atomic.fence") atomicFences++;
			if (op.includes(".atomic.")) atomicOps++;
			if (op === "i64.add128" || op === "i64.sub128" || op.startsWith("i64.mul_wide_")) wideArithOps++;
			if (op.includes(".relaxed_")) relaxedSimdOps++;
			if (/^(?:v128|i8x16|i16x8|i32x4|i64x2|f32x4|f64x2)\./.test(op)) simdOps++;
			if (op === "br_table") brTables++;
			if (op === "call_indirect" || op === "return_call_indirect") callIndirects++;
			if (op === "call_ref") callRefs++;
			if (op === "return_call_ref") returnCallRefs++;
			if (op === "try_table") tryTables++;
		}
		if (curFuncLocals > maxLocalsPerFunc) maxLocalsPerFunc = curFuncLocals;
	}

	const get = (k) => opCounts[k] || 0;
	const localGet = get("local.get");
	const localSet = get("local.set");
	const localTee = get("local.tee");
	const localTotal = localGet + localSet + localTee;
	const constTotal = Object.entries(opCounts)
		.filter(([k]) => k.endsWith(".const"))
		.reduce((acc, [, v]) => acc + v, 0);
	const top15 = Object.entries(opCounts)
		.sort((a, b) => b[1] - a[1])
		.slice(0, 15);

	return {
		modules: files.length,
		kwfn_modules: kwfnModules,
		funcs,
		wasm_bytes: totalBytes,
		total_ops: totalOps,
		locals_declared: totalLocalsDeclared,
		avg_locals_per_func: funcs ? Number((totalLocalsDeclared / funcs).toFixed(1)) : 0,
		max_locals_per_func: maxLocalsPerFunc,
		mem0,
		mem1,
		mem2,
		mem3,
		mem0_to_mem1_ratio: mem1 ? Number((mem0 / mem1).toFixed(3)) : 0,
		hw_perm_load8_u: hwPermLoad8,
		i32_xor: get("i32.xor"),
		i32_wrap_i64: get("i32.wrap_i64"),
		i64_div_u: get("i64.div_u"),
		local_total: localTotal,
		local_pct: totalOps ? Number(((100 * localTotal) / totalOps).toFixed(2)) : 0,
		local_get: localGet,
		local_set: localSet,
		local_tee: localTee,
		set_get_pairs: setGetPairs,
		const_total: constTotal,
		const_pct: totalOps ? Number(((100 * constTotal) / totalOps).toFixed(2)) : 0,
		i64_const: get("i64.const"),
		i32_const: get("i32.const"),
		br_table: brTables,
		call_indirect: callIndirects,
		call_ref: callRefs,
		return_call_ref: returnCallRefs,
		try_table: tryTables,
		atomic_ops: atomicOps,
		atomic_fences: atomicFences,
		wide_arith_ops: wideArithOps,
		simd_ops: simdOps,
		relaxed_simd_ops: relaxedSimdOps,
		top15_ops: top15,
	};
}

function analyzeWasmDir(dir) {
	const files = readdirSync(dir)
		.filter((f) => f.endsWith(".wasm"))
		.sort()
		.map((f) => join(dir, f));
	return analyzeWasmFiles(files);
}

function analyzeCwasmFiles(files) {
	if (!files || files.length === 0) return null;

	let cwasmBytes = 0;
	let arm64Insns = 0;
	let spSpills = 0;
	let pureSpills = 0;
	let branches = 0;
	let memOps = 0;
	let hwAtomics = 0;
	let hwFences = 0;

	for (const f of files) {
		if (!existsSync(f)) continue;
		cwasmBytes += statSync(f).size;
		const stdout = runObjdump(f);
		if (!stdout) continue;
		for (const line of stdout.split("\n")) {
			const m = line.match(/^\s*[0-9a-f]+:\s+[0-9a-f]{8}\s+(\S+)(?:\s+(.*))?$/i);
			if (!m) continue;
			const mnem = m[1].toLowerCase();
			if (mnem.startsWith(".")) continue;
			const ops = (m[2] || "").toLowerCase();
			arm64Insns++;
			if (
				(mnem.startsWith("ldr") ||
					mnem.startsWith("str") ||
					mnem.startsWith("ldur") ||
					mnem.startsWith("stur") ||
					mnem.startsWith("ldp") ||
					mnem.startsWith("stp")) &&
				(ops.includes("[sp") || ops.includes("[x29"))
			) {
				spSpills++;
				if (
					mnem.startsWith("ldr") ||
					mnem.startsWith("str") ||
					mnem.startsWith("ldur") ||
					mnem.startsWith("stur")
				) {
					pureSpills++;
				}
			}
			if (
				mnem.startsWith("ldr") ||
				mnem.startsWith("str") ||
				mnem.startsWith("ldur") ||
				mnem.startsWith("stur") ||
				mnem.startsWith("ldp") ||
				mnem.startsWith("stp") ||
				mnem.startsWith("ld1") ||
				mnem.startsWith("st1")
			) {
				memOps++;
			}
			if (
				mnem === "b" ||
				mnem.startsWith("b.") ||
				mnem === "cbz" ||
				mnem === "cbnz" ||
				mnem === "tbz" ||
				mnem === "tbnz" ||
				mnem === "bl" ||
				mnem === "blr" ||
				mnem === "br"
			) {
				branches++;
			}
			if (mnem === "dmb" || mnem === "dsb") hwFences++;
			if (
				mnem.startsWith("ldaxr") ||
				mnem.startsWith("stlxr") ||
				mnem.startsWith("ldxr") ||
				mnem.startsWith("stxr") ||
				mnem.startsWith("cas") ||
				mnem.startsWith("ldadd") ||
				mnem.startsWith("swp")
			) {
				hwAtomics++;
			}
		}
	}

	return {
		cwasm_files: files.length,
		cwasm_bytes: cwasmBytes,
		arm64_insns: arm64Insns,
		stack_spills: spSpills,
		stack_spill_pct: arm64Insns ? Number(((100 * spSpills) / arm64Insns).toFixed(2)) : 0,
		pure_spills: pureSpills,
		pure_spill_pct: arm64Insns ? Number(((100 * pureSpills) / arm64Insns).toFixed(2)) : 0,
		branches,
		mem_ops: memOps,
		hw_atomics: hwAtomics,
		hw_fences: hwFences,
	};
}

function analyzeCwasmDir(dir) {
	if (!existsSync(dir)) return null;
	const files = [];
	const walk = (d) => {
		for (const ent of readdirSync(d, { withFileTypes: true })) {
			const full = join(d, ent.name);
			if (ent.isDirectory()) walk(full);
			else if (ent.name.endsWith(".cwasm") && !ent.name.startsWith("harness-")) files.push(full);
		}
	};
	walk(dir);
	return analyzeCwasmFiles(files);
}

function runBenchTrace(bench, opts) {
	const workDir = mkdtempSync(join(tmpdir(), `kwemu-trace-${bench.name}-`));
	const dumpDir = join(workDir, "jit-wasm");
	const cacheDir = join(workDir, "aot-cache");
	mkdirSync(dumpDir, { recursive: true });
	mkdirSync(cacheDir, { recursive: true });
	try {
		const args = [
			"run",
			"--backend", "aot",
			"--aot-cache", cacheDir,
			"--dump-jit", dumpDir,
		];
		if (opts.superAot) args.push("--super-aot");
		if (opts.fastFp) args.push("--fast-fp");
		args.push(join(ROOT, bench.path), ...bench.args);

		const r = spawnSync(RUNNER, args, { cwd: ROOT, encoding: "utf8", maxBuffer: 16 * 1024 * 1024 });
		const combined = `${r.stdout || ""}\n${r.stderr || ""}`;
		const mInst = combined.match(/instret=(\d+)/);
		const mTime = combined.match(/time=(\d+)ms/);
		const mMips = combined.match(/MIPS=([0-9.]+)/);
		const mSys = combined.match(/syscalls=(\d+)/);
		const mDf = combined.match(/demand_faults=(\d+)/);
		const mAd = combined.match(/ad_faults=(\d+)/);
		const mOk = combined.match(/OK\s+\S+\s+([0-9a-f]{8,64})/i);

		const wasm = analyzeWasmDir(dumpDir);
		const nativeCode = analyzeCwasmDir(cacheDir);
		const expansionRatio =
			wasm.total_ops && nativeCode?.arm64_insns
				? Number((nativeCode.arm64_insns / wasm.total_ops).toFixed(2))
				: null;

		return {
			name: bench.name,
			source: opts.superAot ? "jit-super-aot" : "jit-aot",
			exit_code: r.status,
			sha: mOk ? mOk[1] : null,
			runtime: {
				instret: mInst ? Number(mInst[1]) : null,
				time_ms: mTime ? Number(mTime[1]) : null,
				mips: mMips ? Number(mMips[1]) : null,
				syscalls: mSys ? Number(mSys[1]) : null,
				demand_faults: mDf ? Number(mDf[1]) : null,
				ad_faults: mAd ? Number(mAd[1]) : null,
			},
			wasm,
			native_code: nativeCode,
			arm64_per_wasm_op: expansionRatio,
		};
	} finally {
		rmSync(workDir, { recursive: true, force: true });
	}
}

function runElfAotTrace(entry, explicitCwasm, opts) {
	if (!existsSync(entry.wasmPath)) {
		throw new Error(`--elf-aot .wasm not found: ${entry.wasmPath}`);
	}
	const workDir = mkdtempSync(join(tmpdir(), "kwemu-trace-elfaot-"));
	try {
		const stem = entry.wasmPath.replace(/\.wasm$/i, "");
		const manifestCandidate = `${stem}.manifest.json`;
		const manifest = existsSync(manifestCandidate)
			? JSON.parse(readFileSync(manifestCandidate, "utf8"))
			: null;

		const derivedName =
			entry.name ||
			(manifest?.elf_name ? manifest.elf_name.replace(/\.elf$/i, "") : null) ||
			basename(entry.wasmPath, ".wasm");

		let cwasmPath = explicitCwasm || (existsSync(`${stem}.cwasm`) ? `${stem}.cwasm` : null);
		let compileMs = null;
		if (!cwasmPath && existsSync(RUNNER)) {
			cwasmPath = join(workDir, `${derivedName}.cwasm`);
			const t0 = performance.now();
			const pre = spawnSync(
				RUNNER,
				["precompile", "--opt-level", opts.optLevel, "--wasm", entry.wasmPath, "--out", cwasmPath],
				{ encoding: "utf8", maxBuffer: 16 * 1024 * 1024 },
			);
			compileMs = Number((performance.now() - t0).toFixed(1));
			if (pre.status !== 0 || !existsSync(cwasmPath)) {
				process.stderr.write(`[trace] warning: precompile failed for ${entry.wasmPath}: ${pre.stderr}\n`);
				cwasmPath = null;
			}
		}

		const wasm = analyzeWasmFiles([entry.wasmPath]);
		const nativeCode = cwasmPath ? analyzeCwasmFiles([cwasmPath]) : null;
		const expansionRatio =
			wasm.total_ops && nativeCode?.arm64_insns
				? Number((nativeCode.arm64_insns / wasm.total_ops).toFixed(2))
				: null;

		return {
			name: derivedName,
			source: "elf-aot",
			wasm_path: entry.wasmPath,
			cwasm_path: explicitCwasm || (existsSync(`${stem}.cwasm`) ? `${stem}.cwasm` : null),
			exit_code: 0,
			sha: manifest?.wasm_sha256 ? manifest.wasm_sha256.slice(0, 16) : null,
			runtime: {
				instret: null,
				time_ms: null,
				mips: null,
				compile_ms: compileMs,
				syscalls: null,
				demand_faults: null,
				ad_faults: null,
			},
			elf_aot_manifest: manifest
				? {
						elf_name: manifest.elf_name,
						elf_type: manifest.elf_type,
						wasm_opt_level: manifest.wasm_opt_level,
						lifted_functions: manifest.stats?.lifted_functions ?? null,
						total_elf_functions: manifest.stats?.total_elf_functions ?? null,
						pure_native_functions: manifest.stats?.pure_native_functions ?? null,
						sroa_functions: manifest.stats?.sroa_functions ?? null,
						br_table_count: manifest.stats?.br_table_count ?? null,
					}
				: null,
			wasm,
			native_code: nativeCode,
			arm64_per_wasm_op: expansionRatio,
		};
	} finally {
		rmSync(workDir, { recursive: true, force: true });
	}
}

function renderMarkdown(snap) {
	const lines = [
		`# kwemu Deep Trace Snapshot — \`${snap.tag}\``,
		"",
		`- **Timestamp**: ${snap.timestamp}`,
		`- **Commit**: \`${snap.commit}\``,
		`- **Flags**: \`super_aot=${snap.flags.super_aot}\`, \`fast_fp=${snap.flags.fast_fp}\`, \`opt_level=${snap.flags.opt_level || "speed"}\`, \`elf_aot_count=${snap.flags.elf_aot_count || 0}\``,
		"",
		"| Benchmark | Source | Funcs | Wasm KiB | Wasm Ops | `mem0/mem1` | `mem2(.rodata)` | `hw_perm` | `local.*` % | `i32.wrap_i64` | `call_ref/ret` | `try_table` | `*.const` % | `.cwasm` KiB | ARM64 Insns | Stack Spill % | SHA |",
		"| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |",
	];
	for (const b of snap.benchmarks) {
		const w = b.wasm;
		const n = b.native_code;
		const src = b.source || "jit-aot";
		const mem2 = w.mem2 ?? 0;
		const callRefStr = `${w.call_ref ?? 0}/${w.return_call_ref ?? 0}`;
		const tryTbl = w.try_table ?? 0;
		lines.push(
			`| ${b.name} | \`${src}\` | ${w.funcs} | ${(w.wasm_bytes / 1024).toFixed(1)} | ${w.total_ops} | **${w.mem0_to_mem1_ratio.toFixed(2)}×** | ${mem2} | ${w.hw_perm_load8_u} | ${w.local_pct}% | ${w.i32_wrap_i64} | ${callRefStr} | ${tryTbl} | ${w.const_pct}% | ${n ? (n.cwasm_bytes / 1024).toFixed(1) : "-"} | ${n ? n.arm64_insns : "-"} | ${n ? `${n.stack_spill_pct}%` : "-"} | \`${b.sha || "ERR"}\` |`,
		);
	}
	lines.push("");
	return lines.join("\n");
}

const opts = parseArgs(process.argv);
const runJit = opts.elfAot.length === 0 || opts.withJit;

if (runJit && !existsSync(RUNNER)) {
	console.error(`Missing runner binary: ${RUNNER}`);
	process.exit(1);
}

const results = [];

if (runJit) {
	const selected = opts.benches
		? DEFAULT_BENCHES.filter((b) => opts.benches.includes(b.name))
		: DEFAULT_BENCHES;
	for (const b of selected) {
		if (!existsSync(join(ROOT, b.path))) continue;
		process.stderr.write(`[trace] ${b.name} (jit)... `);
		const r = runBenchTrace(b, opts);
		process.stderr.write(
			`exit=${r.exit_code} mods=${r.wasm.modules} ops=${r.wasm.total_ops} mem0/1=${r.wasm.mem0_to_mem1_ratio}x mem2=${r.wasm.mem2} arm64=${r.native_code?.arm64_insns ?? "-"} spill=${r.native_code?.stack_spill_pct ?? "-"}%\n`,
		);
		results.push(r);
	}
}

for (let i = 0; i < opts.elfAot.length; i++) {
	const entry = opts.elfAot[i];
	const explicitCwasm = opts.cwasmOverrides[i] || null;
	process.stderr.write(`[trace] ${entry.name || basename(entry.wasmPath)} (elf-aot)... `);
	const r = runElfAotTrace(entry, explicitCwasm, opts);
	process.stderr.write(
		`funcs=${r.wasm.funcs} ops=${r.wasm.total_ops} mem0/1=${r.wasm.mem0_to_mem1_ratio}x mem2=${r.wasm.mem2} call_ref=${r.wasm.call_ref}/${r.wasm.return_call_ref} try_table=${r.wasm.try_table} arm64=${r.native_code?.arm64_insns ?? "-"} spill=${r.native_code?.stack_spill_pct ?? "-"}%\n`,
	);
	results.push(r);
}

const snap = {
	schema_version: 2,
	tag: opts.tag,
	timestamp: new Date().toISOString(),
	commit: gitHead(),
	flags: {
		super_aot: opts.superAot,
		fast_fp: opts.fastFp,
		opt_level: opts.optLevel,
		elf_aot_count: opts.elfAot.length,
	},
	benchmarks: results,
};

mkdirSync(dirname(opts.out), { recursive: true });
writeFileSync(opts.out, JSON.stringify(snap, null, 2) + "\n");
writeFileSync(opts.mdOut, renderMarkdown(snap));
console.log(`Wrote ${opts.out} and ${opts.mdOut}`);
