#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 nanocell-labs
//
// 5-Dimension Pareto Compiler Tradeoff Auto-Tuner (`bench/pareto-tune.mjs`).
//
// Sweeps compiler tradeoff knobs across kwemu benchmarks (`e2e_sqlite`, `json_parse`,
// `e2e_zstd`, `e2e_chess`):
//   - `--super-reg-k` (alias `--super-aot-k`) in {0, 3, 5, 6, 8, auto}
//   - `--super-aot-pgo-recompile` in {false, true}
//   - `--opt-level` in {speed, speed-and-size, none}
//   - `--fast-fp` in {false, true}
//
// Records the 5D tradeoff frontier:
//   (warm_mips [MAX], cold_compile_ms [MIN], cwasm_kib [MIN], arm64_insns [MIN], stack_spill_pct [MIN])
// Computes exact Pareto-optimal configurations (suite-wide + per-benchmark), identifies
// dimension champions & the normalized knee/balanced point, and writes JSON + Markdown!
//
// Usage:
//   node bench/pareto-tune.mjs [--benches e2e_sqlite,json_parse,e2e_zstd,e2e_chess] [--grid curated|full|quick] [--warm-rounds 3] [--out bench/traces/pareto-w17.json]

import { spawnSync } from "node:child_process";
import {
	existsSync,
	mkdirSync,
	mkdtempSync,
	readdirSync,
	rmSync,
	statSync,
	writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(__dirname, "..");
const RUNNER = join(ROOT, "host/wasmtime/target/release/kwemu-wasmtime");

const BENCH_CATALOG = {
	e2e_sqlite: { name: "e2e_sqlite", path: "zig-out/guest/e2e/e2e_sqlite.elf", args: ["1"] },
	e2e_quickjs: { name: "e2e_quickjs", path: "zig-out/guest/e2e/e2e_quickjs.elf", args: ["1"] },
	e2e_zstd: { name: "e2e_zstd", path: "zig-out/guest/e2e/e2e_zstd.elf", args: ["1"] },
	e2e_chess: { name: "e2e_chess", path: "zig-out/guest/e2e/e2e_chess.elf", args: ["1"] },
	json_parse: { name: "json_parse", path: "zig-out/guest/corpus/json_parse.elf", args: [] },
	gemm_lu: { name: "gemm_lu", path: "zig-out/guest/corpus/gemm_lu.elf", args: [] },
	mem_scan_simd: { name: "mem_scan_simd", path: "zig-out/guest/corpus/mem_scan_simd.elf", args: [] },
	rbtree_hash: { name: "rbtree_hash", path: "zig-out/guest/corpus/rbtree_hash.elf", args: [] },
};

const DEFAULT_BENCH_NAMES = ["e2e_sqlite", "json_parse", "e2e_zstd", "e2e_chess"];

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

function disassembleCwasm(filePath) {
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

function analyzeSuperCwasmDir(cacheDir) {
	const superFiles = [];
	const fallbackFiles = [];
	const walk = (d) => {
		if (!existsSync(d)) return;
		for (const ent of readdirSync(d, { withFileTypes: true })) {
			const full = join(d, ent.name);
			if (ent.isDirectory()) walk(full);
			else if (ent.name.endsWith(".cwasm") && !ent.name.startsWith("harness-")) {
				if (ent.name.startsWith("super-")) superFiles.push(full);
				else fallbackFiles.push(full);
			}
		}
	};
	walk(cacheDir);
	const targets = superFiles.length > 0 ? superFiles : fallbackFiles;
	let cwasmBytes = 0;
	let arm64Insns = 0;
	let spSpills = 0;

	for (const f of targets) {
		cwasmBytes += statSync(f).size;
		const stdout = disassembleCwasm(f);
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
			}
		}
	}

	return {
		cwasm_files: targets.length,
		cwasm_bytes: cwasmBytes,
		cwasm_kib: Number((cwasmBytes / 1024).toFixed(1)),
		arm64_insns: arm64Insns,
		stack_spills: spSpills,
		stack_spill_pct: arm64Insns ? Number(((100 * spSpills) / arm64Insns).toFixed(2)) : 0,
	};
}

// ---- CLI Parsing & Configuration Grid ----

function parseBoolList(str) {
	return str
		.split(",")
		.map((s) => s.trim().toLowerCase())
		.filter(Boolean)
		.map((v) => v === "1" || v === "true" || v === "yes" || v === "on");
}

function parseArgs(argv) {
	const opts = {
		benches: DEFAULT_BENCH_NAMES,
		grid: "curated", // curated | full | quick
		kValues: null,
		pgoValues: null,
		optLevels: null,
		fastFpValues: null,
		warmRounds: 3,
		out: null,
		mdOut: null,
	};
	for (let i = 2; i < argv.length; i++) {
		const a = argv[i];
		if (a === "--benches" && argv[i + 1]) {
			opts.benches = argv[++i].split(",").map((s) => s.trim()).filter(Boolean);
		} else if (a === "--grid" && argv[i + 1]) {
			opts.grid = argv[++i];
		} else if ((a === "--k-values" || a === "--super-aot-k" || a === "--super-reg-k") && argv[i + 1]) {
			opts.kValues = argv[++i].split(",").map((s) => s.trim()).filter(Boolean);
		} else if (a === "--pgo" && argv[i + 1]) {
			opts.pgoValues = parseBoolList(argv[++i]);
		} else if (a === "--opt-levels" && argv[i + 1]) {
			opts.optLevels = argv[++i].split(",").map((s) => s.trim()).filter(Boolean);
		} else if (a === "--fast-fp-values" && argv[i + 1]) {
			opts.fastFpValues = parseBoolList(argv[++i]);
		} else if (a === "--warm-rounds" && argv[i + 1]) {
			opts.warmRounds = Math.max(1, Number(argv[++i]));
		} else if (a === "--out" && argv[i + 1]) {
			opts.out = resolve(argv[++i]);
		} else if (a === "--md" && argv[i + 1]) {
			opts.mdOut = resolve(argv[++i]);
		} else if (a === "--help" || a === "-h") {
			console.log(
				"Usage:\n" +
					"  node bench/pareto-tune.mjs [options]\n\n" +
					"Options:\n" +
					"  --benches a,b             Benchmarks to sweep (default: e2e_sqlite,json_parse,e2e_zstd,e2e_chess)\n" +
					"  --grid curated|full|quick Knob sweep preset (default: curated)\n" +
					"  --super-aot-k 0,3,5,6,8,auto  Override K values (passed to kwemu-wasmtime --super-reg-k)\n" +
					"  --pgo 0,1                 Override --super-aot-pgo-recompile sweep values\n" +
					"  --opt-levels speed,speed-and-size  Override Cranelift --opt-level values\n" +
					"  --fast-fp-values 0,1      Override --fast-fp sweep values\n" +
					"  --warm-rounds <N>         Warm runs per config for median MIPS (default: 3)\n" +
					"  --out <path.json>         Write JSON output (and .md unless --md set)\n" +
					"  --md <path.md>            Write Markdown output",
			);
			process.exit(0);
		}
	}
	if (opts.out && !opts.mdOut) opts.mdOut = opts.out.replace(/\.json$/, ".md");
	return opts;
}

function makeConfigId(cfg) {
	const parts = [`k=${cfg.super_aot_k}`, `opt=${cfg.opt_level}`];
	if (cfg.pgo_recompile) parts.push("pgo");
	if (cfg.fast_fp) parts.push("fastfp");
	return parts.join("+");
}

function buildConfigGrid(opts) {
	const explicitAxes = opts.kValues || opts.pgoValues || opts.optLevels || opts.fastFpValues;
	if (opts.grid === "full" || explicitAxes) {
		const ks = opts.kValues || ["0", "3", "5", "6", "8", "auto"];
		const pgos = opts.pgoValues || [false, true];
		const optLvls = opts.optLevels || ["speed", "speed-and-size"];
		const fastFps = opts.fastFpValues || [false, true];
		const grid = [];
		for (const k of ks) {
			for (const opt_level of optLvls) {
				for (const pgo_recompile of pgos) {
					for (const fast_fp of fastFps) {
						const cfg = { super_aot_k: k, opt_level, pgo_recompile, fast_fp };
						grid.push({ id: makeConfigId(cfg), ...cfg });
					}
				}
			}
		}
		return grid;
	}

	if (opts.grid === "quick") {
		const raw = [
			{ super_aot_k: "0", opt_level: "speed", pgo_recompile: false, fast_fp: false },
			{ super_aot_k: "5", opt_level: "speed", pgo_recompile: false, fast_fp: false },
			{ super_aot_k: "auto", opt_level: "speed", pgo_recompile: false, fast_fp: false },
			{ super_aot_k: "auto", opt_level: "speed-and-size", pgo_recompile: false, fast_fp: false },
			{ super_aot_k: "auto", opt_level: "speed", pgo_recompile: true, fast_fp: false },
			{ super_aot_k: "auto", opt_level: "speed", pgo_recompile: false, fast_fp: true },
		];
		return raw.map((c) => ({ id: makeConfigId(c), ...c }));
	}

	// Default `curated` frontier sweep: covers full K spectrum {0,3,5,6,8,auto}
	// plus PGO recompile, opt-level {speed, speed-and-size, none}, and fast-fp tradeoffs
	const raw = [
		{ super_aot_k: "0", opt_level: "speed", pgo_recompile: false, fast_fp: false },
		{ super_aot_k: "3", opt_level: "speed", pgo_recompile: false, fast_fp: false },
		{ super_aot_k: "5", opt_level: "speed", pgo_recompile: false, fast_fp: false },
		{ super_aot_k: "6", opt_level: "speed", pgo_recompile: false, fast_fp: false },
		{ super_aot_k: "8", opt_level: "speed", pgo_recompile: false, fast_fp: false },
		{ super_aot_k: "auto", opt_level: "speed", pgo_recompile: false, fast_fp: false },
		{ super_aot_k: "auto", opt_level: "speed", pgo_recompile: true, fast_fp: false },
		{ super_aot_k: "6", opt_level: "speed", pgo_recompile: true, fast_fp: false },
		{ super_aot_k: "auto", opt_level: "speed", pgo_recompile: false, fast_fp: true },
		{ super_aot_k: "auto", opt_level: "speed", pgo_recompile: true, fast_fp: true },
		{ super_aot_k: "auto", opt_level: "speed-and-size", pgo_recompile: false, fast_fp: false },
		{ super_aot_k: "0", opt_level: "speed-and-size", pgo_recompile: false, fast_fp: false },
		{ super_aot_k: "auto", opt_level: "speed-and-size", pgo_recompile: true, fast_fp: false },
		{ super_aot_k: "auto", opt_level: "none", pgo_recompile: false, fast_fp: false },
	];
	return raw.map((c) => ({ id: makeConfigId(c), ...c }));
}

// ---- Runner Execution & 5D Measurement ----

function invokeRunnerJson(bench, cfg, cacheDir) {
	const args = [
		"run",
		"--backend", "aot",
		"--super-aot",
		"--super-reg-k", String(cfg.super_aot_k),
		"--opt-level", cfg.opt_level,
		"--aot-cache", cacheDir,
		"--json",
	];
	if (cfg.pgo_recompile) args.push("--super-aot-pgo-recompile");
	if (cfg.fast_fp) args.push("--fast-fp");
	args.push(join(ROOT, bench.path), ...bench.args);

	const r = spawnSync(RUNNER, args, {
		cwd: ROOT,
		encoding: "utf8",
		maxBuffer: 16 * 1024 * 1024,
	});
	if (r.status !== 0) {
		throw new Error(`kwemu-wasmtime failed (rc=${r.status}) on ${bench.name} [${cfg.id}]: ${r.stderr || r.stdout}`);
	}
	const line = (r.stdout || "")
		.split("\n")
		.map((l) => l.trim())
		.find((l) => l.startsWith("{") && l.endsWith("}"));
	if (!line) {
		throw new Error(`Missing JSON output from kwemu-wasmtime on ${bench.name} [${cfg.id}]: ${r.stdout}`);
	}
	return JSON.parse(line);
}

function median(arr) {
	const s = [...arr].sort((a, b) => a - b);
	const m = Math.floor(s.length / 2);
	return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function measureBenchConfig(bench, cfg, warmRounds) {
	const workDir = mkdtempSync(join(tmpdir(), `kwemu-pareto-${bench.name}-`));
	const cacheDir = join(workDir, "cache");
	mkdirSync(cacheDir, { recursive: true });
	try {
		// Pass 1: Cold run (builds initial Super-Module .cwasm)
		const cold = invokeRunnerJson(bench, cfg, cacheDir);
		const jitCompileMs = (cold.timing_ns?.jit_compile_ns ?? 0) / 1e6;
		const superBuildMs = cold.jit?.super_aot_build_ms ?? 0;
		let coldCompileMs = jitCompileMs + superBuildMs;
		let pgoRecompileMs = 0;

		// If --super-aot-pgo-recompile is enabled, Pass 2 harvests exact runtime counters
		// and recompiles the PGO-optimized Super-Module.
		if (cfg.pgo_recompile) {
			const pgoPass = invokeRunnerJson(bench, cfg, cacheDir);
			pgoRecompileMs = pgoPass.jit?.super_aot_build_ms ?? 0;
			coldCompileMs += pgoRecompileMs;
		}

		// Warm steady-state passes
		const warmMipsSamples = [];
		let lastWarm = null;
		for (let r = 0; r < warmRounds; r++) {
			const w = invokeRunnerJson(bench, cfg, cacheDir);
			warmMipsSamples.push(w.mips);
			lastWarm = w;
		}

		const cwasmStats = analyzeSuperCwasmDir(cacheDir);
		const cwasmBytes = lastWarm?.jit?.super_aot_cwasm_bytes || cwasmStats.cwasm_bytes;

		return {
			bench: bench.name,
			config_id: cfg.id,
			stdout_sha256: lastWarm?.stdout_sha256 ?? cold.stdout_sha256 ?? null,
			exit_status: lastWarm?.exit_status ?? cold.exit_status,
			super_aot_loaded: Boolean(lastWarm?.jit?.super_aot_loaded),
			warm_mips: Number(median(warmMipsSamples).toFixed(2)),
			warm_mips_samples: warmMipsSamples,
			cold_compile_ms: Number(coldCompileMs.toFixed(2)),
			cold_jit_compile_ms: Number(jitCompileMs.toFixed(2)),
			cold_super_build_ms: Number(superBuildMs.toFixed(2)),
			pgo_recompile_ms: Number(pgoRecompileMs.toFixed(2)),
			cwasm_kib: Number((cwasmBytes / 1024).toFixed(1)),
			arm64_insns: cwasmStats.arm64_insns,
			stack_spills: cwasmStats.stack_spills,
			stack_spill_pct: cwasmStats.stack_spill_pct,
		};
	} finally {
		rmSync(workDir, { recursive: true, force: true });
	}
}

// ---- 5D Pareto Frontier Computation ----
// Objectives:
//   1. warm_mips:       MAXIMIZE
//   2. cold_compile_ms: MINIMIZE
//   3. cwasm_kib:       MINIMIZE
//   4. arm64_insns:     MINIMIZE
//   5. stack_spill_pct: MINIMIZE

function dominates5D(a, b) {
	const geMips = a.warm_mips >= b.warm_mips;
	const leCold = a.cold_compile_ms <= b.cold_compile_ms;
	const leSize = a.cwasm_kib <= b.cwasm_kib;
	const leInsns = a.arm64_insns <= b.arm64_insns;
	const leSpill = a.stack_spill_pct <= b.stack_spill_pct;
	if (!(geMips && leCold && leSize && leInsns && leSpill)) return false;
	return (
		a.warm_mips > b.warm_mips ||
		a.cold_compile_ms < b.cold_compile_ms ||
		a.cwasm_kib < b.cwasm_kib ||
		a.arm64_insns < b.arm64_insns ||
		a.stack_spill_pct < b.stack_spill_pct
	);
}

function computeParetoFront(points) {
	return points.map((p, idx) => {
		const dominatedBy = [];
		for (let j = 0; j < points.length; j++) {
			if (j === idx) continue;
			if (dominates5D(points[j], p)) dominatedBy.push(points[j].config_id);
		}
		return {
			...p,
			pareto_optimal: dominatedBy.length === 0,
			dominated_by: dominatedBy,
		};
	});
}

function pickKneePoint(paretoPoints) {
	if (paretoPoints.length === 0) return null;
	if (paretoPoints.length === 1) return paretoPoints[0];

	const norm = (vals, maximize) => {
		const lo = Math.min(...vals);
		const hi = Math.max(...vals);
		const span = hi - lo || 1;
		return vals.map((v) => (maximize ? (hi - v) / span : (v - lo) / span));
	};

	const dMips = norm(paretoPoints.map((p) => p.warm_mips), true);
	const dCold = norm(paretoPoints.map((p) => p.cold_compile_ms), false);
	const dSize = norm(paretoPoints.map((p) => p.cwasm_kib), false);
	const dInsns = norm(paretoPoints.map((p) => p.arm64_insns), false);
	const dSpill = norm(paretoPoints.map((p) => p.stack_spill_pct), false);

	let best = paretoPoints[0];
	let bestDist = Number.POSITIVE_INFINITY;
	for (let i = 0; i < paretoPoints.length; i++) {
		// Weighted utopia distance (slightly higher weight on warm_mips throughput)
		const dist = Math.sqrt(
			1.5 * dMips[i] ** 2 +
				dCold[i] ** 2 +
				dSize[i] ** 2 +
				dInsns[i] ** 2 +
				dSpill[i] ** 2,
		);
		if (dist < bestDist) {
			bestDist = dist;
			best = paretoPoints[i];
		}
	}
	return best;
}

function geomean(vals) {
	const pos = vals.filter((v) => v > 0);
	if (pos.length === 0) return 0;
	const logSum = pos.reduce((acc, v) => acc + Math.log(v), 0);
	return Math.exp(logSum / pos.length);
}

function renderMarkdown(report) {
	const lines = [
		`# kwemu 5D Pareto Compiler Tradeoff Frontier (\`${report.grid}\`)`,
		"",
		`- **Timestamp**: ${report.timestamp}`,
		`- **Benchmarks**: ${report.benchmarks.map((b) => `\`${b}\``).join(", ")}`,
		`- **Configurations Swept**: ${report.configs_total} (warm rounds = ${report.warm_rounds})`,
		`- **5D Objectives**: \`warm_mips\` (MAX), \`cold_compile_ms\` (MIN), \`cwasm_kib\` (MIN), \`arm64_insns\` (MIN), \`stack_spill_pct\` (MIN)`,
		`- **Suite Pareto-Optimal Frontier**: **${report.suite_pareto.length} / ${report.configs_total}** configurations`,
	];

	if (report.recommendations) {
		const rec = report.recommendations;
		lines.push(
			`- **Recommended Presets**:`,
			`  - **Balanced Knee**: \`${rec.balanced_knee?.config_id || "-"}\` (geomean **${rec.balanced_knee?.warm_mips} MIPS**, cold ${rec.balanced_knee?.cold_compile_ms} ms, ${rec.balanced_knee?.cwasm_kib} KiB, spill ${rec.balanced_knee?.stack_spill_pct}%)`,
			`  - **Max Throughput**: \`${rec.best_warm_mips?.config_id || "-"}\` (geomean **${rec.best_warm_mips?.warm_mips} MIPS**)`,
			`  - **Fastest Cold Compile**: \`${rec.best_cold_compile?.config_id || "-"}\` (${rec.best_cold_compile?.cold_compile_ms} ms)`,
			`  - **Smallest Code Size**: \`${rec.best_cwasm_size?.config_id || "-"}\` (${rec.best_cwasm_size?.cwasm_kib} KiB, ${rec.best_cwasm_size?.arm64_insns.toLocaleString()} ARM64 insns)`,
			`  - **Lowest Stack Spill %**: \`${rec.best_stack_spill?.config_id || "-"}\` (${rec.best_stack_spill?.stack_spill_pct}%)`,
		);
	}

	lines.push(
		"",
		"## 1. Suite-Wide 5D Pareto-Optimal Frontier",
		"",
		"| Config | `K` | Opt Level | PGO | FastFP | Geomean Warm MIPS | Sum Cold Compile (ms) | Sum `.cwasm` (KiB) | Sum ARM64 Insns | Weighted Spill % | Parity |",
		"| --- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |",
	);

	for (const p of report.suite_pareto) {
		lines.push(
			`| **${p.config_id}** | \`${p.super_aot_k}\` | \`${p.opt_level}\` | ${p.pgo_recompile ? "yes" : "no"} | ${p.fast_fp ? "yes" : "no"} | **${p.warm_mips.toFixed(1)}** | ${p.cold_compile_ms.toFixed(1)} | ${p.cwasm_kib.toFixed(1)} | ${p.arm64_insns.toLocaleString()} | ${p.stack_spill_pct.toFixed(2)}% | ${p.parity_ok ? "EXACT" : "DIFF"} |`,
		);
	}

	lines.push(
		"",
		"## 2. Full Configuration Sweep (All Evaluated Points)",
		"",
		"| Pareto | Config | Geomean Warm MIPS | Sum Cold Compile (ms) | Sum `.cwasm` (KiB) | Sum ARM64 Insns | Weighted Spill % | Dominated By |",
		"| :---: | --- | ---: | ---: | ---: | ---: | ---: | --- |",
	);

	for (const p of report.suite_all) {
		const dom = p.pareto_optimal ? "★ PARETO" : p.dominated_by.slice(0, 2).join(", ");
		lines.push(
			`| ${p.pareto_optimal ? "★" : "·"} | \`${p.config_id}\` | ${p.warm_mips.toFixed(1)} | ${p.cold_compile_ms.toFixed(1)} | ${p.cwasm_kib.toFixed(1)} | ${p.arm64_insns.toLocaleString()} | ${p.stack_spill_pct.toFixed(2)}% | ${dom} |`,
		);
	}

	lines.push("", "## 3. Per-Benchmark Pareto-Optimal Configurations", "");
	for (const bName of report.benchmarks) {
		const bFront = report.per_benchmark[bName].filter((x) => x.pareto_optimal);
		lines.push(
			`### \`${bName}\` (${bFront.length} Pareto-optimal)`,
			"",
			"| Config | Warm MIPS | Cold Compile (ms) | `.cwasm` (KiB) | ARM64 Insns | Stack Spill % |",
			"| --- | ---: | ---: | ---: | ---: | ---: |",
		);
		for (const x of bFront) {
			lines.push(
				`| \`${x.config_id}\` | **${x.warm_mips.toFixed(1)}** | ${x.cold_compile_ms.toFixed(1)} | ${x.cwasm_kib.toFixed(1)} | ${x.arm64_insns.toLocaleString()} | ${x.stack_spill_pct.toFixed(2)}% |`,
			);
		}
		lines.push("");
	}

	return lines.join("\n");
}

function main() {
	const opts = parseArgs(process.argv);
	if (!existsSync(RUNNER)) {
		console.error(`Missing runner binary: ${RUNNER}`);
		process.exit(1);
	}

	const benches = opts.benches
		.map((name) => BENCH_CATALOG[name])
		.filter((b) => b && existsSync(join(ROOT, b.path)));
	if (benches.length === 0) {
		console.error(`No valid benchmarks selected from: ${opts.benches.join(", ")}`);
		process.exit(2);
	}

	const configs = buildConfigGrid(opts);
	const perBenchRaw = Object.fromEntries(benches.map((b) => [b.name, []]));
	const baselineSha = new Map();
	const suitePoints = [];

	process.stderr.write(
		`[pareto-tune] sweeping ${configs.length} configs × ${benches.length} benchmarks (warm_rounds=${opts.warmRounds}, grid=${opts.grid})...\n`,
	);

	for (let ci = 0; ci < configs.length; ci++) {
		const cfg = configs[ci];
		const benchMeasurements = [];
		let parityOk = true;

		for (const bench of benches) {
			process.stderr.write(`[pareto-tune] (${ci + 1}/${configs.length}) ${cfg.id} on ${bench.name}... `);
			const m = measureBenchConfig(bench, cfg, opts.warmRounds);
			if (!baselineSha.has(bench.name) && m.stdout_sha256) {
				baselineSha.set(bench.name, m.stdout_sha256);
			} else if (m.stdout_sha256 && baselineSha.get(bench.name) !== m.stdout_sha256) {
				parityOk = false;
			}
			perBenchRaw[bench.name].push({ ...cfg, ...m });
			benchMeasurements.push(m);
			process.stderr.write(
				`warm=${m.warm_mips} MIPS cold=${m.cold_compile_ms}ms cwasm=${m.cwasm_kib}KiB insns=${m.arm64_insns} spill=${m.stack_spill_pct}%\n`,
			);
		}

		const totalInsns = benchMeasurements.reduce((a, m) => a + m.arm64_insns, 0);
		const totalSpills = benchMeasurements.reduce((a, m) => a + m.stack_spills, 0);
		suitePoints.push({
			config_id: cfg.id,
			super_aot_k: cfg.super_aot_k,
			opt_level: cfg.opt_level,
			pgo_recompile: cfg.pgo_recompile,
			fast_fp: cfg.fast_fp,
			warm_mips: Number(geomean(benchMeasurements.map((m) => m.warm_mips)).toFixed(2)),
			cold_compile_ms: Number(benchMeasurements.reduce((a, m) => a + m.cold_compile_ms, 0).toFixed(2)),
			cwasm_kib: Number(benchMeasurements.reduce((a, m) => a + m.cwasm_kib, 0).toFixed(1)),
			arm64_insns: totalInsns,
			stack_spill_pct: totalInsns ? Number(((100 * totalSpills) / totalInsns).toFixed(2)) : 0,
			parity_ok: parityOk,
		});
	}

	const suiteEvaluated = computeParetoFront(suitePoints).sort((a, b) => b.warm_mips - a.warm_mips);
	const suitePareto = suiteEvaluated.filter((p) => p.pareto_optimal);

	const perBenchmark = {};
	for (const bench of benches) {
		perBenchmark[bench.name] = computeParetoFront(perBenchRaw[bench.name]).sort(
			(a, b) => b.warm_mips - a.warm_mips,
		);
	}

	const recommendations =
		suitePareto.length > 0
			? {
					balanced_knee: pickKneePoint(suitePareto),
					best_warm_mips: [...suitePareto].sort((a, b) => b.warm_mips - a.warm_mips)[0],
					best_cold_compile: [...suitePareto].sort((a, b) => a.cold_compile_ms - b.cold_compile_ms)[0],
					best_cwasm_size: [...suitePareto].sort((a, b) => a.cwasm_kib - b.cwasm_kib)[0],
					best_stack_spill: [...suitePareto].sort((a, b) => a.stack_spill_pct - b.stack_spill_pct)[0],
				}
			: null;

	const report = {
		schema_version: 1,
		timestamp: new Date().toISOString(),
		grid: opts.grid,
		warm_rounds: opts.warmRounds,
		benchmarks: benches.map((b) => b.name),
		configs_total: configs.length,
		suite_pareto: suitePareto,
		suite_all: suiteEvaluated,
		per_benchmark: perBenchmark,
		recommendations,
	};

	const md = renderMarkdown(report);
	if (opts.out) {
		mkdirSync(dirname(opts.out), { recursive: true });
		writeFileSync(opts.out, JSON.stringify(report, null, 2) + "\n");
	}
	if (opts.mdOut) {
		mkdirSync(dirname(opts.mdOut), { recursive: true });
		writeFileSync(opts.mdOut, md);
	}
	if (opts.out || opts.mdOut) {
		console.log(`Wrote ${[opts.out, opts.mdOut].filter(Boolean).join(" and ")}`);
	} else {
		console.log(md);
	}
}

main();
