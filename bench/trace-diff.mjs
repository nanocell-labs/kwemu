#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 nanocell-labs
//
// Diff two kwemu deep trace snapshots produced by bench/trace-snapshot.mjs
// (supports online JIT vs online JIT, Whole-ELF AOT vs Whole-ELF AOT, and
// side-by-side online JIT vs Whole-ELF AOT comparisons!).
//
// Usage:
//   node bench/trace-diff.mjs bench/traces/v10.json bench/traces/v11.json [--pair beforeName:afterName] [--out diff.json] [--md diff.md]

import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";

function parseArgs(argv) {
	const opts = { beforePath: null, afterPath: null, pairs: [], out: null, mdOut: null };
	for (let i = 2; i < argv.length; i++) {
		const a = argv[i];
		if (a === "--pair" && argv[i + 1]) {
			const [b, af] = argv[++i].split(":");
			if (b && af) opts.pairs.push([b.trim(), af.trim()]);
		} else if (a === "--out" && argv[i + 1]) {
			opts.out = resolve(argv[++i]);
		} else if (a === "--md" && argv[i + 1]) {
			opts.mdOut = resolve(argv[++i]);
		} else if (a === "--help" || a === "-h") {
			console.log(
				"Usage: node bench/trace-diff.mjs <before.json> <after.json> [--pair beforeName:afterName] [--out diff.json] [--md diff.md]",
			);
			process.exit(0);
		} else if (!a.startsWith("-")) {
			if (!opts.beforePath) opts.beforePath = a;
			else if (!opts.afterPath) opts.afterPath = a;
		}
	}
	if (!opts.beforePath || !opts.afterPath) {
		console.error("Usage: node bench/trace-diff.mjs <before.json> <after.json>");
		process.exit(1);
	}
	return opts;
}

const pct = (a, b) => {
	if (!a && !b) return "0.0%";
	if (!a) return `+${b}`;
	const d = ((b - a) / a) * 100;
	return `${d >= 0 ? "+" : ""}${d.toFixed(1)}%`;
};

const pctNum = (a, b) => (a ? Number((((b - a) / a) * 100).toFixed(2)) : null);

const opts = parseArgs(process.argv);
const before = JSON.parse(readFileSync(opts.beforePath, "utf8"));
const after = JSON.parse(readFileSync(opts.afterPath, "utf8"));

const beforeByName = new Map(before.benchmarks.map((b) => [b.name, b]));
const afterByName = new Map(after.benchmarks.map((a) => [a.name, a]));

const matchedPairs = [];
if (opts.pairs.length > 0) {
	for (const [bn, an] of opts.pairs) {
		const b = beforeByName.get(bn);
		const a = afterByName.get(an);
		if (b && a) matchedPairs.push({ label: bn === an ? bn : `${bn}→${an}`, before: b, after: a });
	}
} else {
	for (const a of after.benchmarks) {
		const b = beforeByName.get(a.name);
		if (b) matchedPairs.push({ label: a.name, before: b, after: a });
	}
	// Single-entry fallback: allow diffing two single-benchmark snapshots with different names
	if (matchedPairs.length === 0 && before.benchmarks.length === 1 && after.benchmarks.length === 1) {
		const b = before.benchmarks[0];
		const a = after.benchmarks[0];
		matchedPairs.push({ label: `${b.name}→${a.name}`, before: b, after: a });
	}
}

const rows = [];
const lines = [
	`# kwemu Trace Diff: \`${before.tag}\` (${before.commit}) -> \`${after.tag}\` (${after.commit})`,
	"",
	"| Benchmark | Source | Wasm KiB | Wasm Ops | `mem0/mem1` | `mem2(.rodata)` | `hw_perm` | `local.*` | `i32.wrap_i64` | `call_ref/ret` | `try_table` | `*.const` | `.cwasm` KiB | ARM64 Insns | Stack Spill | SHA |",
	"| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |",
];

for (const { label, before: b, after: a } of matchedPairs) {
	const bw = b.wasm;
	const aw = a.wasm;
	const bn = b.native_code;
	const an = a.native_code;

	const bMem2 = bw.mem2 ?? 0;
	const aMem2 = aw.mem2 ?? 0;
	const bCallRef = (bw.call_ref ?? 0) + (bw.return_call_ref ?? 0);
	const aCallRef = (aw.call_ref ?? 0) + (aw.return_call_ref ?? 0);
	const bTryTbl = bw.try_table ?? 0;
	const aTryTbl = aw.try_table ?? 0;
	const bWrap = bw.i32_wrap_i64 ?? 0;
	const aWrap = aw.i32_wrap_i64 ?? 0;

	const srcTag =
		(b.source || "jit") === (a.source || "jit")
			? a.source || "jit"
			: `${b.source || "jit"}→${a.source || "jit"}`;

	const shaMatch =
		b.sha && a.sha && b.sha === a.sha
			? "EXACT"
			: b.source !== a.source
				? `${a.sha || "-"}`
				: `DIFF(${b.sha}->${a.sha})`;

	lines.push(
		`| ${label} | \`${srcTag}\` | ${pct(bw.wasm_bytes, aw.wasm_bytes)} | ${pct(bw.total_ops, aw.total_ops)} | ${bw.mem0_to_mem1_ratio.toFixed(2)}→${aw.mem0_to_mem1_ratio.toFixed(2)} | ${bMem2}→${aMem2} | ${bw.hw_perm_load8_u}→${aw.hw_perm_load8_u} (${pct(bw.hw_perm_load8_u, aw.hw_perm_load8_u)}) | ${pct(bw.local_total, aw.local_total)} | ${bWrap}→${aWrap} (${pct(bWrap, aWrap)}) | ${bCallRef}→${aCallRef} | ${bTryTbl}→${aTryTbl} | ${pct(bw.const_total, aw.const_total)} | ${bn && an ? pct(bn.cwasm_bytes, an.cwasm_bytes) : "-"} | ${bn && an ? pct(bn.arm64_insns, an.arm64_insns) : "-"} | ${bn && an ? `${bn.stack_spill_pct}→${an.stack_spill_pct}%` : "-"} | ${shaMatch} |`,
	);

	rows.push({
		name: label,
		source_before: b.source || "jit",
		source_after: a.source || "jit",
		wasm_bytes_pct: pctNum(bw.wasm_bytes, aw.wasm_bytes),
		wasm_ops_pct: pctNum(bw.total_ops, aw.total_ops),
		mem0_to_mem1_before: bw.mem0_to_mem1_ratio,
		mem0_to_mem1_after: aw.mem0_to_mem1_ratio,
		mem2_before: bMem2,
		mem2_after: aMem2,
		hw_perm_before: bw.hw_perm_load8_u,
		hw_perm_after: aw.hw_perm_load8_u,
		local_total_pct: pctNum(bw.local_total, aw.local_total),
		i32_wrap_i64_before: bWrap,
		i32_wrap_i64_after: aWrap,
		call_ref_before: bw.call_ref ?? 0,
		call_ref_after: aw.call_ref ?? 0,
		return_call_ref_before: bw.return_call_ref ?? 0,
		return_call_ref_after: aw.return_call_ref ?? 0,
		try_table_before: bTryTbl,
		try_table_after: aTryTbl,
		cwasm_bytes_pct: bn && an ? pctNum(bn.cwasm_bytes, an.cwasm_bytes) : null,
		arm64_insns_pct: bn && an ? pctNum(bn.arm64_insns, an.arm64_insns) : null,
		stack_spill_pct_before: bn?.stack_spill_pct ?? null,
		stack_spill_pct_after: an?.stack_spill_pct ?? null,
		sha_status: shaMatch,
	});
}

const md = lines.join("\n") + "\n";
if (opts.out) {
	mkdirSync(dirname(opts.out), { recursive: true });
	writeFileSync(
		opts.out,
		JSON.stringify(
			{
				before_tag: before.tag,
				before_commit: before.commit,
				after_tag: after.tag,
				after_commit: after.commit,
				diffs: rows,
			},
			null,
			2,
		) + "\n",
	);
}
if (opts.mdOut) {
	mkdirSync(dirname(opts.mdOut), { recursive: true });
	writeFileSync(opts.mdOut, md);
}
console.log(md);
