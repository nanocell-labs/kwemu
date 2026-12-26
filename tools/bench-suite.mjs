#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io> and contributors
// Scientific Statistical Benchmark Runner (`tools/bench-suite.mjs`).
//
// Runs selected corpus (`bench_args`) + core benchmarks (`bench`, `kbench`)
// across backends (native, wasmtime-winch, wasmtime-cranelift,
// wasmtime-aot-cold, wasmtime-aot-warm, node-v8) using:
//   - Configurable warmup (--warmup N, default 1) and timed rounds (--rounds N, default 5)
//   - Interleaved randomized backend order per round to cancel thermal/OS drift
//   - Full per-run breakdown + strict correctness verification (exit_status, stdout_sha256, instret)
//   - Robust statistics: median, mean, min, max, IQR (p75-p25), CV% (MAD/median),
//     geometric mean MIPS, and geometric mean speedup vs native & vs cranelift.

import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { tmpdir } from "node:os";
import {
  CORE_BENCH_CASES,
  DEFAULT_PATHS,
  REPO_ROOT,
  detectAvailableBackends,
  runBackend,
} from "./lib/runners.mjs";
import {
  collectMachineMetadata,
  fmt,
  fmtBytes,
  geomean,
  mulberry32,
  shuffled,
  summarize,
} from "./lib/stats.mjs";

const DEFAULT_BACKENDS = [
  "native",
  "wasmtime-winch",
  "wasmtime-cranelift",
  "wasmtime-aot-cold",
  "wasmtime-aot-warm",
  "node-v8",
];

function parseCli(argv) {
  const opts = {
    manifests: null,
    backends: null,
    filter: null,
    warmup: 1,
    rounds: 5,
    seed: 20260401,
    includeCore: true,
    includeCorpus: true,
    includeE2e: true,
    out: resolve(REPO_ROOT, "bench/baseline.json"),
    md: resolve(REPO_ROOT, "bench/baseline.md"),
    fromJson: null,
    wasmtimeFlags: [],
    timeoutMs: 240_000,
    noFiles: false,
  };

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--manifest") {
      const list = argv[++i].split(",").map((s) => resolve(s.trim())).filter(Boolean);
      opts.manifests = [...(opts.manifests ?? []), ...list];
    } else if (a === "--from-json") opts.fromJson = resolve(argv[++i]);
    else if (a === "--wasmtime-flags") opts.wasmtimeFlags.push(...argv[++i].split(/\s+/).filter(Boolean));
    else if (a === "--hw-mmu") opts.wasmtimeFlags.push("--hw-mmu");
    else if (a === "--no-hw-mmu") opts.wasmtimeFlags.push("--no-hw-mmu");
    else if (a === "--backends") opts.backends = argv[++i].split(",").map((s) => s.trim()).filter(Boolean);
    else if (a === "--filter") opts.filter = argv[++i];
    else if (a === "--warmup") opts.warmup = Math.max(0, Number(argv[++i]));
    else if (a === "--rounds") opts.rounds = Math.max(1, Number(argv[++i]));
    else if (a === "--seed") opts.seed = Number(argv[++i]);
    else if (a === "--out" || a === "--out-json") opts.out = resolve(argv[++i]);
    else if (a === "--md" || a === "--out-md") opts.md = resolve(argv[++i]);
    else if (a === "--suite") {
      const s = argv[++i];
      if (s === "all") {
        opts.includeCore = true;
        opts.includeCorpus = true;
        opts.includeE2e = true;
      } else if (s === "core") {
        opts.includeCore = true;
        opts.includeCorpus = false;
        opts.includeE2e = false;
      } else if (s === "corpus") {
        opts.includeCore = false;
        opts.includeCorpus = true;
        opts.includeE2e = false;
      } else if (s === "e2e") {
        opts.includeCore = false;
        opts.includeCorpus = false;
        opts.includeE2e = true;
      } else {
        throw new Error(`unknown --suite value: ${s} (expected all|e2e|corpus|core)`);
      }
    } else if (a === "--core-only") {
      opts.includeCore = true;
      opts.includeCorpus = false;
      opts.includeE2e = false;
    } else if (a === "--corpus-only") {
      opts.includeCore = false;
      opts.includeCorpus = true;
      opts.includeE2e = false;
    } else if (a === "--e2e-only") {
      opts.includeCore = false;
      opts.includeCorpus = false;
      opts.includeE2e = true;
    } else if (a === "--no-core") opts.includeCore = false;
    else if (a === "--no-e2e") opts.includeE2e = false;
    else if (a === "--timeout") opts.timeoutMs = Math.max(1000, Number(argv[++i]));
    else if (a === "--no-files") opts.noFiles = true;
    else if (a === "--help" || a === "-h") {
      console.log(
        "usage: node tools/bench-suite.mjs [--backends list] [--suite all|e2e|corpus|core] [--filter regex] [--warmup N] [--rounds N] [--seed N] [--out|--out-json bench/baseline.json] [--md|--out-md bench/baseline.md] [--hw-mmu|--no-hw-mmu] [--wasmtime-flags \"...\"] [--core-only|--corpus-only|--e2e-only] [--manifest path[,path2]]",
      );
      process.exit(0);
    } else {
      throw new Error(`unknown argument: ${a}`);
    }
  }
  return opts;
}

function loadBenchCases(opts) {
  const cases = [];
  const manifestPaths = opts.manifests ?? [
    ...(opts.includeCorpus ? [DEFAULT_PATHS.corpusManifest] : []),
    ...(opts.includeE2e ? [DEFAULT_PATHS.e2eManifest] : []),
  ];
  for (const mpath of manifestPaths) {
    if (!existsSync(mpath)) continue;
    const raw = JSON.parse(readFileSync(mpath, "utf8"));
    for (const c of raw.cases ?? []) {
      cases.push({
        name: c.name,
        elf: c.elf,
        args: c.bench_args ?? c.verify_args ?? [],
        expected_status: c.expected_status ?? 0,
        category: c.category ?? "corpus",
        tags: c.tags ?? [],
      });
    }
  }
  if (opts.includeCore && !opts.manifests) {
    for (const c of CORE_BENCH_CASES) {
      if (existsSync(resolve(REPO_ROOT, c.elf))) {
        cases.push({
          name: c.name,
          elf: c.elf,
          args: c.bench_args,
          expected_status: c.expected_status,
          category: c.category,
          tags: ["core"],
        });
      }
    }
  }
  if (opts.filter) {
    const re = new RegExp(opts.filter);
    return cases.filter((c) => re.test(c.name) || re.test(c.category));
  }
  return cases;
}

function summarizeBackendRuns(runs) {
  const mips = summarize(runs.map((r) => r.guest_mips));
  const execMs = summarize(runs.map((r) => r.exec_ms));
  const compileMs = summarize(runs.map((r) => r.compile_ms));
  const instantiateMs = summarize(runs.map((r) => r.instantiate_ms));
  const firstCallMs = summarize(runs.map((r) => r.first_call_ms));
  const serializeMs = summarize(runs.map((r) => r.serialize_ms));
  const deserializeMs = summarize(runs.map((r) => r.deserialize_ms));
  const usPerKib = summarize(runs.map((r) => r.us_per_kib));
  const jitCompiles = summarize(runs.map((r) => r.jit_compiles));
  const jitBytes = summarize(runs.map((r) => r.jit_bytes));
  const aotHits = summarize(runs.map((r) => r.aot_cache_hits));
  const aotMisses = summarize(runs.map((r) => r.aot_cache_misses));
  const bgQueued = summarize(runs.map((r) => r.bg_aot_queued ?? 0));
  const bgCompiled = summarize(runs.map((r) => r.bg_aot_compiled ?? 0));
  const bgCpuMs = summarize(runs.map((r) => r.bg_aot_cpu_ms ?? 0));
  const bgDrainMs = summarize(runs.map((r) => r.bg_aot_drain_wait_ms ?? 0));
  const last = runs[runs.length - 1] ?? {};

  return {
    rounds: runs.length,
    instret: last.instret ?? 0,
    stdout_sha256: last.stdout_sha256 ?? "",
    caps: last.caps ?? 0,
    mem32: Boolean(last.mem32),
    hw_mmu: Boolean(last.hw_mmu ?? (((last.caps ?? 0) & 32768) !== 0)),
    guest_mips: mips,
    exec_ms: execMs,
    compile_ms: compileMs,
    instantiate_ms: instantiateMs,
    first_call_ms: firstCallMs,
    serialize_ms: serializeMs,
    deserialize_ms: deserializeMs,
    us_per_kib: usPerKib,
    jit_compiles: jitCompiles.median,
    jit_bytes: jitBytes.median,
    aot_cache_hits: aotHits.median,
    aot_cache_misses: aotMisses.median,
    bg_aot_queued: bgQueued.median,
    bg_aot_compiled: bgCompiled.median,
    bg_aot_cpu_ms: bgCpuMs,
    bg_aot_drain_wait_ms: bgDrainMs,
    raw: runs,
  };
}

function renderMarkdown(report) {
  const lines = [];
  const meta = report.metadata;
  const backends = report.backends;

  lines.push(`# kwemu Scientific Benchmark Report`);
  lines.push("");
  lines.push(`## Environment & Methodology`);
  lines.push("");
  lines.push(`- **Timestamp**: ${meta.timestamp}`);
  lines.push(`- **CPU**: ${meta.cpu_brand} (${meta.platform}/${meta.arch}, ${meta.cpu_count} cores, ${meta.total_mem_gib} GiB RAM)`);
  lines.push(`- **OS**: \`${meta.uname}\``);
  lines.push(`- **Node**: ${meta.node_version} | **Zig**: ${meta.zig_version ?? "unknown"} | **Commit**: \`${meta.git_commit ?? "unknown"}${meta.git_dirty ? "-dirty" : ""}\``);
  lines.push(`- **Methodology**: ${report.config.warmup} warmup + ${report.config.rounds} timed rounds per benchmark, **interleaved randomized backend order** per round (PRNG seed \`${report.config.seed}\`), exact \`exit_status\` / \`stdout_sha256\` / \`instret\` verified on every run.`);
  if (report.config.wasmtime_flags?.length) {
    lines.push(`- **Wasmtime flags**: \`${report.config.wasmtime_flags.join(" ")}\``);
  }
  const hwMmuBackends = backends.filter((b) =>
    report.benchmarks.some((bm) => bm.backends[b]?.hw_mmu),
  );
  if (hwMmuBackends.length) {
    lines.push(`- **Hardware MMU (\`CAP_HW_MMU\`, \`memory 1\`) active**: ${hwMmuBackends.map((b) => `\`${b}\``).join(", ")}`);
  }
  lines.push("");

  // Aggregate summary table
  lines.push(`## Aggregate Summary (Geometric Mean Across ${report.benchmarks.length} Benchmarks)`);
  lines.push("");
  lines.push(`| Backend | Geomean MIPS | vs native | vs cranelift | Median CV% | Total JIT Compiles | Total JIT Bytes | Median Compile (ms) | Median us/KiB |`);
  lines.push(`| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |`);
  for (const b of backends) {
    const agg = report.aggregate[b];
    if (!agg) continue;
    const vsNat = agg.speedup_vs_native ? `${fmt(agg.speedup_vs_native, 2)}x` : "-";
    const vsCl = agg.speedup_vs_cranelift ? `${fmt(agg.speedup_vs_cranelift, 2)}x` : "-";
    lines.push(
      `| \`${b}\` | **${fmt(agg.geomean_mips, 1)}** | ${vsNat} | ${vsCl} | ${fmt(agg.median_cv_pct, 2)}% | ${Math.round(agg.total_jit_compiles)} | ${fmtBytes(agg.total_jit_bytes)} | ${fmt(agg.total_compile_ms, 1)} | ${fmt(agg.median_us_per_kib, 1)} |`,
    );
  }
  lines.push("");

  // Per-suite/tier breakdown (e2e, corpus, core)
  if (report.by_suite && Object.keys(report.by_suite).length > 1) {
    lines.push(`## Geometric Mean MIPS by Suite`);
    lines.push("");
    lines.push(`| Suite | Cases | ${backends.map((b) => `\`${b}\``).join(" | ")} |`);
    lines.push(`| --- | ---: | ${backends.map(() => "---:").join(" | ")} |`);
    for (const [suiteName, suiteInfo] of Object.entries(report.by_suite)) {
      const cols = backends.map((b) => {
        const g = suiteInfo.geomean_mips[b];
        return g ? fmt(g, 1) : "-";
      });
      lines.push(`| ${suiteName} | ${suiteInfo.count} | ${cols.join(" | ")} |`);
    }
    lines.push("");
  }

  // Per-benchmark MIPS table
  lines.push(`## Per-Benchmark Guest MIPS (Median [IQR, CV%])`);
  lines.push("");
  lines.push(`| Benchmark | Minsns | ${backends.map((b) => `${b}`).join(" | ")} |`);
  lines.push(`| --- | ---: | ${backends.map(() => "---:").join(" | ")} |`);
  for (const bm of report.benchmarks) {
    const minsns = bm.reference_instret ? (bm.reference_instret / 1e6).toFixed(1) : "-";
    const cols = backends.map((b) => {
      const s = bm.backends[b];
      if (!s) return "-";
      return `${fmt(s.guest_mips.median, 1)} (${fmt(s.guest_mips.cv_pct, 1)}%)`;
    });
    lines.push(`| ${bm.name} | ${minsns} | ${cols.join(" | ")} |`);
  }
  lines.push("");

  // Compile & AOT breakdown table for JIT backends
  const jitBackends = backends.filter((b) => b !== "native");
  if (jitBackends.length) {
    lines.push(`## JIT Compile & AOT Cache Breakdown (Medians per Benchmark)`);
    lines.push("");
    lines.push(`| Benchmark | Backend | Exec (ms) | Compile (ms) | Inst (ms) | 1stCall (ms) | Ser (ms) | Deser (ms) | Compiles | JIT Bytes | us/KiB | AOT Hits/Misses |`);
    lines.push(`| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |`);
    for (const bm of report.benchmarks) {
      for (const b of jitBackends) {
        const s = bm.backends[b];
        if (!s) continue;
        const aotCol = b === "wasmtime-winch-to-aot"
          ? `bg:${Math.round(s.bg_aot_compiled ?? 0)}/${Math.round(s.bg_aot_queued ?? 0)} (${fmt(s.bg_aot_drain_wait_ms?.median ?? 0, 1)}ms)`
          : b.includes("aot")
            ? `${Math.round(s.aot_cache_hits)}/${Math.round(s.aot_cache_misses)}`
            : "-";
        lines.push(
          `| ${bm.name} | \`${b}\` | ${fmt(s.exec_ms.median, 1)} | ${fmt(s.compile_ms.median, 2)} | ${fmt(s.instantiate_ms.median, 2)} | ${fmt(s.first_call_ms.median, 2)} | ${fmt(s.serialize_ms.median, 2)} | ${fmt(s.deserialize_ms.median, 2)} | ${Math.round(s.jit_compiles)} | ${fmtBytes(s.jit_bytes)} | ${fmt(s.us_per_kib.median, 1)} | ${aotCol} |`,
        );
      }
    }
    lines.push("");
  }

  return lines.join("\n");
}

async function main() {
  const opts = parseCli(process.argv.slice(2));
  if (opts.fromJson) {
    const report = JSON.parse(readFileSync(opts.fromJson, "utf8"));
    const md = renderMarkdown(report);
    if (opts.md) {
      mkdirSync(dirname(opts.md), { recursive: true });
      writeFileSync(opts.md, md + "\n");
      console.log(`Rendered MD from ${opts.fromJson} -> ${opts.md}`);
    } else {
      process.stdout.write(md + "\n");
    }
    return;
  }
  const available = detectAvailableBackends(DEFAULT_PATHS);
  const requested = opts.backends ?? DEFAULT_BACKENDS.filter((b) => available[b]);
  const backends = [];
  for (const b of requested) {
    if (b === "wasmtime-aot") {
      if (!available["wasmtime-aot"]) throw new Error("wasmtime-aot unavailable");
      backends.push("wasmtime-aot-cold", "wasmtime-aot-warm");
    } else {
      if (!available[b]) {
        if (opts.backends) throw new Error(`backend ${b} is not available`);
        continue;
      }
      backends.push(b);
    }
  }
  const cases = loadBenchCases(opts);
  if (!cases.length) throw new Error("no benchmarks matched");
  if (!backends.length) throw new Error("no backends available");

  const rng = mulberry32(opts.seed);
  const aotRoot = mkdtempSync(join(tmpdir(), "kwemu-bench-aot-"));
  const benchResults = [];

  try {
    console.log(
      `bench-suite: ${cases.length} benchmarks x ${backends.length} backends [${backends.join(", ")}] (warmup=${opts.warmup}, rounds=${opts.rounds}, seed=${opts.seed})`,
    );

    for (const tc of cases) {
      const elfAbs = resolve(REPO_ROOT, tc.elf);
      if (!existsSync(elfAbs)) {
        throw new Error(`missing benchmark ELF: ${tc.elf}`);
      }
      const slug = tc.name.replace(/[^a-zA-Z0-9_-]/g, "_");
      const coldCacheDir = join(aotRoot, `${slug}_cold`);
      const warmCacheDir = join(aotRoot, `${slug}_warm`);
      const wcColdCacheDir = join(aotRoot, `${slug}_wc_cold`);
      const wcWarmCacheDir = join(aotRoot, `${slug}_wc_warm`);

      const cacheDirFor = (b) => {
        if (b === "wasmtime-winch-to-aot") return wcColdCacheDir;
        if (b === "wasmtime-aot-warm-wc" || b === "wasmtime-aot-winch-compat-warm") return wcWarmCacheDir;
        if (b.includes("aot") && b.endsWith("-cold")) return coldCacheDir;
        if (b.includes("aot") && b.endsWith("-warm")) return warmCacheDir;
        return null;
      };

      // Establish reference oracle (native if available, else first backend)
      let refInstret = null;
      let refHwMmuInstret = null;
      let refSha256 = null;
      if (available.native) {
        const ref = await runBackend({
          backend: "native",
          elf: tc.elf,
          args: tc.args,
          paths: DEFAULT_PATHS,
          timeoutMs: opts.timeoutMs,
        });
        if (!ref.ok || ref.exit_status !== tc.expected_status) {
          throw new Error(`native oracle failed on ${tc.name}: status=${ref.exit_status} err=${ref.error}`);
        }
        refInstret = ref.instret;
        refSha256 = ref.stdout_sha256;
      }

      // Pre-populate warm winch-compat AOT cache via `--winch-to-aot` so every
      // `wasmtime-aot-warm-wc` round tests genuine Winch->AOT handoff (100% cache hits).
      if (backends.includes("wasmtime-aot-warm-wc") || backends.includes("wasmtime-aot-winch-compat-warm")) {
        const preWc = await runBackend({
          backend: "wasmtime-winch-to-aot",
          elf: tc.elf,
          args: tc.args,
          paths: DEFAULT_PATHS,
          aotCacheDir: wcWarmCacheDir,
          extraFlags: opts.wasmtimeFlags,
          timeoutMs: opts.timeoutMs,
        });
        if (!preWc.ok || preWc.exit_status !== tc.expected_status) {
          throw new Error(`winch-to-aot pre-populate failed on ${tc.name}: ${preWc.error}`);
        }
      }

      // If wasmtime-aot-warm is in backends, make sure warmCacheDir is populated before timed rounds
      if (backends.some((b) => b.includes("aot") && b.endsWith("-warm")) && opts.warmup === 0) {
        const warmB = backends.find((b) => b.includes("aot") && b.endsWith("-warm"));
        const pre = await runBackend({
          backend: warmB,
          elf: tc.elf,
          args: tc.args,
          paths: DEFAULT_PATHS,
          aotCacheDir: warmCacheDir,
          extraFlags: opts.wasmtimeFlags,
          timeoutMs: opts.timeoutMs,
        });
        if (!pre.ok || pre.exit_status !== tc.expected_status) {
          throw new Error(`warm AOT pre-populate failed on ${tc.name}: ${pre.error}`);
        }
      }

      const verifyRun = (b, rec, phase) => {
        if (!rec.ok) {
          throw new Error(`[${phase}] ${tc.name} on ${b} failed: ${rec.error}`);
        }
        if (rec.exit_status !== tc.expected_status) {
          throw new Error(`[${phase}] ${tc.name} on ${b}: exit_status=${rec.exit_status}, want ${tc.expected_status}`);
        }
        if (refSha256 === null) {
          refSha256 = rec.stdout_sha256;
          if (rec.hw_mmu) refHwMmuInstret = rec.instret;
          else refInstret = rec.instret;
        } else {
          if (rec.stdout_sha256 !== refSha256) {
            throw new Error(
              `[${phase}] ${tc.name} on ${b}: stdout_sha256 mismatch (${rec.stdout_sha256} != ${refSha256})`,
            );
          }
          if (rec.hw_mmu) {
            if (!rec.instret) {
              throw new Error(`[${phase}] ${tc.name} on ${b}: hw_mmu instret=0`);
            }
            if (refHwMmuInstret === null) {
              refHwMmuInstret = rec.instret;
              if (refInstret && Math.abs(rec.instret - refInstret) / refInstret > 0.01) {
                throw new Error(
                  `[${phase}] ${tc.name} on ${b}: hw_mmu instret=${rec.instret} diverged >1% from native ${refInstret}`,
                );
              }
            } else if (rec.instret !== refHwMmuInstret) {
              throw new Error(
                `[${phase}] ${tc.name} on ${b}: hw_mmu instret mismatch (${rec.instret} != ${refHwMmuInstret})`,
              );
            }
          } else if (refInstret !== null && rec.instret !== refInstret) {
            throw new Error(
              `[${phase}] ${tc.name} on ${b}: instret mismatch (${rec.instret} != ${refInstret})`,
            );
          }
        }
      };

      // Warmup rounds (randomized order)
      for (let w = 0; w < opts.warmup; w++) {
        for (const b of shuffled(backends, rng)) {
          const cacheDir = cacheDirFor(b);
          const rec = await runBackend({
            backend: b,
            elf: tc.elf,
            args: tc.args,
            paths: DEFAULT_PATHS,
            aotCacheDir: cacheDir,
            extraFlags: b.startsWith("wasmtime-") ? opts.wasmtimeFlags : [],
            timeoutMs: opts.timeoutMs,
          });
          verifyRun(b, rec, `warmup-${w + 1}`);
        }
      }

      // Timed rounds (interleaved randomized backend order each round!)
      const perBackendRuns = Object.fromEntries(backends.map((b) => [b, []]));
      const roundOrders = [];
      for (let r = 0; r < opts.rounds; r++) {
        const order = shuffled(backends, rng);
        roundOrders.push(order);
        for (const b of order) {
          const cacheDir = cacheDirFor(b);
          const rec = await runBackend({
            backend: b,
            elf: tc.elf,
            args: tc.args,
            paths: DEFAULT_PATHS,
            aotCacheDir: cacheDir,
            extraFlags: b.startsWith("wasmtime-") ? opts.wasmtimeFlags : [],
            timeoutMs: opts.timeoutMs,
          });
          verifyRun(b, rec, `round-${r + 1}`);
          perBackendRuns[b].push({
            round: r + 1,
            guest_mips: rec.guest_mips,
            instret: rec.instret,
            exec_ms: rec.exec_ms,
            compile_ms: rec.compile_ms,
            instantiate_ms: rec.instantiate_ms,
            first_call_ms: rec.first_call_ms,
            serialize_ms: rec.serialize_ms,
            deserialize_ms: rec.deserialize_ms,
            jit_compiles: rec.jit_compiles,
            jit_bytes: rec.jit_bytes,
            us_per_kib: rec.us_per_kib,
            aot_cache_hits: rec.aot_cache_hits,
            aot_cache_misses: rec.aot_cache_misses,
            bg_aot_queued: rec.bg_aot_queued,
            bg_aot_compiled: rec.bg_aot_compiled,
            bg_aot_cpu_ms: rec.bg_aot_cpu_ms,
            bg_aot_drain_wait_ms: rec.bg_aot_drain_wait_ms,
            stdout_sha256: rec.stdout_sha256,
            caps: rec.caps,
            mem32: rec.mem32,
            hw_mmu: rec.hw_mmu,
          });
        }
      }

      const summarizedBackends = {};
      for (const b of backends) {
        summarizedBackends[b] = summarizeBackendRuns(perBackendRuns[b]);
      }

      const lineCols = backends
        .map((b) => `${b}=${fmt(summarizedBackends[b].guest_mips.median, 1)}`)
        .join(" | ");
      console.log(
        `OK   ${tc.name.padEnd(22)} (${((refInstret ?? refHwMmuInstret ?? 0) / 1e6).toFixed(1).padStart(6)}M) ${lineCols}`,
      );

      benchResults.push({
        name: tc.name,
        category: tc.category,
        tags: tc.tags,
        elf: tc.elf,
        args: tc.args,
        reference_instret: refInstret,
        reference_hw_mmu_instret: refHwMmuInstret,
        reference_stdout_sha256: refSha256,
        round_orders: roundOrders,
        backends: summarizedBackends,
      });
    }

    // Aggregate statistics per backend
    const aggregate = {};
    for (const b of backends) {
      const mipsList = benchResults.map((bm) => bm.backends[b]?.guest_mips.median ?? 0).filter((v) => v > 0);
      const cvList = benchResults.map((bm) => bm.backends[b]?.guest_mips.cv_pct ?? 0);
      const usPerKibList = benchResults
        .map((bm) => bm.backends[b]?.us_per_kib.median ?? 0)
        .filter((v) => v > 0);
      const totalCompiles = benchResults.reduce((s, bm) => s + (bm.backends[b]?.jit_compiles ?? 0), 0);
      const totalBytes = benchResults.reduce((s, bm) => s + (bm.backends[b]?.jit_bytes ?? 0), 0);
      const totalCompileMs = benchResults.reduce((s, bm) => s + (bm.backends[b]?.compile_ms.median ?? 0), 0);
      const gmMips = geomean(mipsList);

      const ratiosVsNative = benchResults
        .map((bm) => {
          const cur = bm.backends[b]?.guest_mips.median ?? 0;
          const nat = bm.backends.native?.guest_mips.median ?? 0;
          return cur > 0 && nat > 0 ? cur / nat : 0;
        })
        .filter((v) => v > 0);

      const ratiosVsCranelift = benchResults
        .map((bm) => {
          const cur = bm.backends[b]?.guest_mips.median ?? 0;
          const cl = bm.backends["wasmtime-cranelift"]?.guest_mips.median ?? 0;
          return cur > 0 && cl > 0 ? cur / cl : 0;
        })
        .filter((v) => v > 0);

      aggregate[b] = {
        geomean_mips: gmMips,
        speedup_vs_native: ratiosVsNative.length ? geomean(ratiosVsNative) : null,
        speedup_vs_cranelift: ratiosVsCranelift.length ? geomean(ratiosVsCranelift) : null,
        median_cv_pct: summarize(cvList).median,
        total_jit_compiles: totalCompiles,
        total_jit_bytes: totalBytes,
        total_compile_ms: totalCompileMs,
        median_us_per_kib: usPerKibList.length ? summarize(usPerKibList).median : 0,
      };
    }

    // Per-suite geometric mean (core vs corpus vs e2e)
    const bySuite = {};
    const suiteOf = (bm) => (bm.category === "core" ? "core" : bm.category === "e2e" ? "e2e" : "corpus");
    for (const suiteName of ["e2e", "corpus", "core"]) {
      const subset = benchResults.filter((bm) => suiteOf(bm) === suiteName);
      if (!subset.length) continue;
      const gmByBackend = {};
      for (const b of backends) {
        const vals = subset.map((bm) => bm.backends[b]?.guest_mips.median ?? 0).filter((v) => v > 0);
        gmByBackend[b] = geomean(vals);
      }
      bySuite[suiteName] = { count: subset.length, geomean_mips: gmByBackend };
    }

    const report = {
      version: 1,
      metadata: collectMachineMetadata({
        repoRoot: REPO_ROOT,
        wasmtimeBin: DEFAULT_PATHS.wasmtimeBin,
      }),
      config: {
        warmup: opts.warmup,
        rounds: opts.rounds,
        seed: opts.seed,
        interleaved_randomized: true,
        wasmtime_flags: opts.wasmtimeFlags,
      },
      backends,
      aggregate,
      by_suite: bySuite,
      benchmarks: benchResults,
    };

    const md = renderMarkdown(report);
    if (!opts.noFiles) {
      if (opts.out) {
        mkdirSync(dirname(opts.out), { recursive: true });
        writeFileSync(opts.out, JSON.stringify(report, null, 2) + "\n");
      }
      if (opts.md) {
        mkdirSync(dirname(opts.md), { recursive: true });
        writeFileSync(opts.md, md + "\n");
      }
    }

    console.log("\n--- Aggregate Geometric Mean MIPS ---");
    for (const b of backends) {
      const a = aggregate[b];
      console.log(
        `  ${b.padEnd(20)} geomean=${fmt(a.geomean_mips, 1).padStart(7)} MIPS` +
          (a.speedup_vs_native ? `  vs-native=${fmt(a.speedup_vs_native, 2)}x` : "") +
          (a.speedup_vs_cranelift ? `  vs-cranelift=${fmt(a.speedup_vs_cranelift, 2)}x` : "") +
          `  med-CV=${fmt(a.median_cv_pct, 2)}%`,
      );
    }
    if (!opts.noFiles) {
      console.log(`\nWrote JSON: ${opts.out}`);
      console.log(`Wrote MD:   ${opts.md}`);
    }
  } finally {
    rmSync(aotRoot, { recursive: true, force: true });
  }
}

main().catch((e) => {
  console.error(`bench-suite error: ${e.message}`);
  process.exit(1);
});
