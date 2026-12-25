#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io> and contributors
// Scientific A/B Regression Comparator (`tools/bench-diff.mjs`).
//
// Compares two benchmark JSON reports produced by `tools/bench-suite.mjs`:
//   node tools/bench-diff.mjs bench/baseline.json bench/after.json
//
// Uses Mann-Whitney U hypothesis testing + IQR overlap + combined noise floor
// to classify every (benchmark, backend) delta as WIN, REG, or ~ (noise),
// alongside compile-time and JIT bytecode-size deltas.

import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fmt, geomean, mannWhitneyU } from "./lib/stats.mjs";

function parseCli(argv) {
  const opts = {
    before: null,
    after: null,
    backend: null,
    alpha: 0.05,
    minDeltaPct: 1.5,
    json: null,
    md: null,
    failOnReg: false,
  };
  const positional = [];
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--backend") opts.backend = argv[++i];
    else if (a === "--alpha") opts.alpha = Number(argv[++i]);
    else if (a === "--min-delta") opts.minDeltaPct = Number(argv[++i]);
    else if (a === "--json") opts.json = resolve(argv[++i]);
    else if (a === "--md") opts.md = resolve(argv[++i]);
    else if (a === "--fail-on-reg") opts.failOnReg = true;
    else if (a === "--help" || a === "-h") {
      console.log(
        "usage: node tools/bench-diff.mjs <before.json> <after.json> [--backend name] [--alpha 0.05] [--min-delta 1.5] [--json out.json] [--md out.md] [--fail-on-reg]",
      );
      process.exit(0);
    } else if (!a.startsWith("-")) {
      positional.push(a);
    } else {
      throw new Error(`unknown argument: ${a}`);
    }
  }
  if (positional.length < 2) {
    throw new Error("usage: node tools/bench-diff.mjs <before.json> <after.json>");
  }
  opts.before = resolve(positional[0]);
  opts.after = resolve(positional[1]);
  return opts;
}

function pctDelta(before, after) {
  if (!Number.isFinite(before) || before === 0) return null;
  return ((after - before) / Math.abs(before)) * 100;
}

function fmtSignedPct(v, digits = 2) {
  if (v === null || !Number.isFinite(v)) return "-";
  return `${v >= 0 ? "+" : ""}${v.toFixed(digits)}%`;
}

function comparePair(bEntry, aEntry, alpha, minDeltaPct) {
  const bMips = bEntry.guest_mips;
  const aMips = aEntry.guest_mips;
  const deltaPct = pctDelta(bMips.median, aMips.median) ?? 0;
  const ratio = bMips.median > 0 ? aMips.median / bMips.median : 1;

  const bSamples = (bEntry.raw ?? []).map((r) => r.guest_mips);
  const aSamples = (aEntry.raw ?? []).map((r) => r.guest_mips);
  const mw = mannWhitneyU(bSamples, aSamples);

  const iqrDisjoint = bMips.p75 < aMips.p25 || aMips.p75 < bMips.p25;
  const noiseFloorPct = Math.max(minDeltaPct, Math.max(bMips.cv_pct, aMips.cv_pct) * 1.5);
  // Require statistical significance from Mann-Whitney U (or exact minimum p<=0.10 + disjoint IQR
  // for tiny n=3 runs where two-sided exact Mann-Whitney cannot fall below 0.10), AND delta > noise floor.
  const minN = Math.min(bSamples.length, aSamples.length);
  const statSig =
    minN >= 4
      ? mw.p_value <= alpha && (iqrDisjoint || mw.p_value <= alpha / 2)
      : iqrDisjoint && mw.p_value <= Math.max(alpha, 0.1);
  const significant = Math.abs(deltaPct) >= noiseFloorPct && statSig;

  let verdict = "~";
  if (significant) verdict = deltaPct > 0 ? "WIN" : "REG";

  const compileDeltaPct = pctDelta(bEntry.compile_ms?.median ?? 0, aEntry.compile_ms?.median ?? 0);
  const usPerKibDeltaPct = pctDelta(bEntry.us_per_kib?.median ?? 0, aEntry.us_per_kib?.median ?? 0);
  const bytesDeltaPct = pctDelta(bEntry.jit_bytes ?? 0, aEntry.jit_bytes ?? 0);

  return {
    verdict,
    before_mips: bMips.median,
    after_mips: aMips.median,
    delta_pct: deltaPct,
    ratio,
    p_value: mw.p_value,
    mw_method: mw.method,
    iqr_disjoint: iqrDisjoint,
    noise_floor_pct: noiseFloorPct,
    before_cv_pct: bMips.cv_pct,
    after_cv_pct: aMips.cv_pct,
    before_compile_ms: bEntry.compile_ms?.median ?? 0,
    after_compile_ms: aEntry.compile_ms?.median ?? 0,
    compile_delta_pct: compileDeltaPct,
    us_per_kib_delta_pct: usPerKibDeltaPct,
    before_jit_bytes: bEntry.jit_bytes ?? 0,
    after_jit_bytes: aEntry.jit_bytes ?? 0,
    bytes_delta_pct: bytesDeltaPct,
  };
}

function renderMarkdown(diff) {
  const lines = [];
  lines.push(`# Benchmark A/B Comparison`);
  lines.push("");
  lines.push(`- **Baseline**: \`${diff.before_file}\` (${diff.before_meta?.git_commit ?? "?"}, ${diff.before_meta?.timestamp ?? "?"})`);
  lines.push(`- **Candidate**: \`${diff.after_file}\` (${diff.after_meta?.git_commit ?? "?"}, ${diff.after_meta?.timestamp ?? "?"})`);
  lines.push(`- **Significance criteria**: Mann-Whitney U \`p <= ${diff.config.alpha}\` (or disjoint IQRs) AND \`|delta| >= max(${diff.config.min_delta_pct}%, 1.5 * max(CV%))\``);
  lines.push("");

  lines.push(`## Backend Summary`);
  lines.push("");
  lines.push(`| Backend | Geomean Speedup | Geomean Delta | WIN | REG | Noise (~) | Compile Time Delta | JIT Bytes Delta |`);
  lines.push(`| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |`);
  for (const b of diff.backends) {
    const s = diff.summary[b];
    lines.push(
      `| \`${b}\` | **${fmt(s.geomean_ratio, 3)}x** | **${fmtSignedPct(s.geomean_delta_pct)}** | ${s.wins} | ${s.regs} | ${s.noise} | ${fmtSignedPct(s.compile_delta_pct)} | ${fmtSignedPct(s.bytes_delta_pct)} |`,
    );
  }
  lines.push("");

  for (const b of diff.backends) {
    lines.push(`## Detailed Results: \`${b}\``);
    lines.push("");
    lines.push(`| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |`);
    lines.push(`| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |`);
    for (const row of diff.rows[b]) {
      const iqrMark = row.iqr_disjoint ? "disjoint" : "overlap";
      const vBadge = row.verdict === "WIN" ? "**WIN**" : row.verdict === "REG" ? "**REG**" : "~";
      lines.push(
        `| ${row.benchmark} | ${fmt(row.before_mips, 1)} | ${fmt(row.after_mips, 1)} | ${fmtSignedPct(row.delta_pct)} | ${vBadge} | ${row.p_value.toFixed(3)} | ${iqrMark} | ${fmtSignedPct(row.compile_delta_pct, 1)} | ${fmtSignedPct(row.bytes_delta_pct, 1)} |`,
      );
    }
    lines.push("");
  }

  return lines.join("\n");
}

function main() {
  const opts = parseCli(process.argv.slice(2));
  const before = JSON.parse(readFileSync(opts.before, "utf8"));
  const after = JSON.parse(readFileSync(opts.after, "utf8"));

  const beforeMap = new Map((before.benchmarks ?? []).map((b) => [b.name, b]));
  const afterMap = new Map((after.benchmarks ?? []).map((b) => [b.name, b]));
  const commonBenchmarks = [...beforeMap.keys()].filter((k) => afterMap.has(k));
  if (!commonBenchmarks.length) {
    throw new Error("no overlapping benchmarks between the two reports");
  }

  const commonBackends = (before.backends ?? []).filter(
    (b) => (after.backends ?? []).includes(b) && (!opts.backend || opts.backend === b),
  );
  if (!commonBackends.length) {
    throw new Error("no overlapping backends between the two reports");
  }

  const rows = {};
  const summary = {};
  let totalRegs = 0;

  for (const b of commonBackends) {
    const list = [];
    let wins = 0;
    let regs = 0;
    let noise = 0;
    let sumBeforeCompile = 0;
    let sumAfterCompile = 0;
    let sumBeforeBytes = 0;
    let sumAfterBytes = 0;

    for (const name of commonBenchmarks) {
      const bEntry = beforeMap.get(name).backends?.[b];
      const aEntry = afterMap.get(name).backends?.[b];
      if (!bEntry || !aEntry) continue;
      const cmp = comparePair(bEntry, aEntry, opts.alpha, opts.minDeltaPct);
      list.push({ benchmark: name, ...cmp });
      if (cmp.verdict === "WIN") wins++;
      else if (cmp.verdict === "REG") {
        regs++;
        totalRegs++;
      } else noise++;
      sumBeforeCompile += cmp.before_compile_ms;
      sumAfterCompile += cmp.after_compile_ms;
      sumBeforeBytes += cmp.before_jit_bytes;
      sumAfterBytes += cmp.after_jit_bytes;
    }

    const gmRatio = geomean(list.map((r) => r.ratio));
    rows[b] = list;
    summary[b] = {
      benchmarks: list.length,
      geomean_ratio: gmRatio,
      geomean_delta_pct: (gmRatio - 1) * 100,
      wins,
      regs,
      noise,
      compile_delta_pct: pctDelta(sumBeforeCompile, sumAfterCompile),
      bytes_delta_pct: pctDelta(sumBeforeBytes, sumAfterBytes),
    };
  }

  const diff = {
    version: 1,
    before_file: opts.before,
    after_file: opts.after,
    before_meta: before.metadata,
    after_meta: after.metadata,
    config: { alpha: opts.alpha, min_delta_pct: opts.minDeltaPct },
    backends: commonBackends,
    summary,
    rows,
  };

  const md = renderMarkdown(diff);
  if (opts.json) {
    mkdirSync(dirname(opts.json), { recursive: true });
    writeFileSync(opts.json, JSON.stringify(diff, null, 2) + "\n");
  }
  if (opts.md) {
    mkdirSync(dirname(opts.md), { recursive: true });
    writeFileSync(opts.md, md + "\n");
  }
  process.stdout.write(md + "\n");

  if (opts.failOnReg && totalRegs > 0) {
    process.exit(1);
  }
}

try {
  main();
} catch (e) {
  console.error(`bench-diff error: ${e.message}`);
  process.exit(1);
}
