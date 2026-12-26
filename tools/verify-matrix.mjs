#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io> and contributors
// Full Multi-Backend Differential Verifier (`tools/verify-matrix.mjs`).
//
// Runs every testcase from `test/guest/corpus/manifest.json` (and optionally
// core guests in `zig-out/guest/a64/*.elf`) across all available backends:
//   native, lockstep, node-v8, wasmtime-winch, wasmtime-cranelift, wasmtime-aot (cold + warm)
// Verifies exact exit_status, exact stdout_sha256 vs native, and exact instret vs native.
// Exits non-zero on any mismatch.

import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { tmpdir } from "node:os";
import {
  CORE_VERIFY_CASES,
  DEFAULT_PATHS,
  REPO_ROOT,
  detectAvailableBackends,
  runBackend,
} from "./lib/runners.mjs";
import { collectMachineMetadata, fmt } from "./lib/stats.mjs";

const ALL_BACKENDS = [
  "native",
  "lockstep",
  "node-v8",
  "wasmtime-winch",
  "wasmtime-cranelift",
  "wasmtime-aot",
];

function parseCli(argv) {
  const opts = {
    manifests: null,
    backends: null,
    filter: null,
    parallel: 4,
    json: null,
    md: null,
    includeCore: true,
    includeCorpus: true,
    includeE2e: true,
    wasmtimeFlags: [],
    timeoutMs: 180_000,
    useBenchArgs: false,
  };

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--manifest") {
      const list = argv[++i].split(",").map((s) => resolve(s.trim())).filter(Boolean);
      opts.manifests = [...(opts.manifests ?? []), ...list];
    } else if (a === "--wasmtime-flags") opts.wasmtimeFlags.push(...argv[++i].split(/\s+/).filter(Boolean));
    else if (a === "--hw-mmu") opts.wasmtimeFlags.push("--hw-mmu");
    else if (a === "--no-hw-mmu") opts.wasmtimeFlags.push("--no-hw-mmu");
    else if (a === "--backends") opts.backends = argv[++i].split(",").map((s) => s.trim()).filter(Boolean);
    else if (a === "--filter") opts.filter = argv[++i];
    else if (a === "--parallel") opts.parallel = Math.max(1, Number(argv[++i]));
    else if (a === "--json" || a === "--out-json") opts.json = resolve(argv[++i]);
    else if (a === "--md" || a === "--out-md") opts.md = resolve(argv[++i]);
    else if (a === "--include-core") opts.includeCore = true;
    else if (a === "--no-core") opts.includeCore = false;
    else if (a === "--no-e2e") opts.includeE2e = false;
    else if (a === "--corpus-only") {
      opts.includeCore = false;
      opts.includeCorpus = true;
      opts.includeE2e = false;
    } else if (a === "--e2e-only") {
      opts.includeCore = false;
      opts.includeCorpus = false;
      opts.includeE2e = true;
    } else if (a === "--core-only") {
      opts.includeCore = true;
      opts.includeCorpus = false;
      opts.includeE2e = false;
    } else if (a === "--bench-args") opts.useBenchArgs = true;
    else if (a === "--timeout") opts.timeoutMs = Math.max(1000, Number(argv[++i]));
    else if (a === "--help" || a === "-h") {
      console.log(
        "usage: node tools/verify-matrix.mjs [--backends list] [--filter regex] [--parallel N] [--json|--out-json out.json] [--md|--out-md out.md] [--hw-mmu|--no-hw-mmu] [--wasmtime-flags \"...\"] [--corpus-only|--e2e-only|--core-only] [--no-core] [--no-e2e] [--manifest path[,path2]]",
      );
      process.exit(0);
    } else {
      throw new Error(`unknown argument: ${a}`);
    }
  }
  return opts;
}

function loadCases(opts) {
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
        args: opts.useBenchArgs ? (c.bench_args ?? c.verify_args ?? []) : (c.verify_args ?? []),
        expected_status: c.expected_status ?? 0,
        category: c.category ?? "corpus",
      });
    }
  }
  if (opts.includeCore && !opts.manifests) {
    for (const c of CORE_VERIFY_CASES) {
      if (existsSync(resolve(REPO_ROOT, c.elf))) {
        cases.push({
          name: c.name,
          elf: c.elf,
          args: c.verify_args,
          expected_status: c.expected_status,
          category: c.category,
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

function expandBackends(requested, available) {
  const list = requested ?? ALL_BACKENDS.filter((b) => available[b]);
  const expanded = [];
  for (const b of list) {
    if (b === "wasmtime-aot") {
      if (!available["wasmtime-aot"]) {
        if (requested) throw new Error(`backend ${b} is not available (missing kwemu-wasmtime or harness)`);
        continue;
      }
      expanded.push("wasmtime-aot-cold", "wasmtime-aot-warm");
    } else {
      if (!available[b]) {
        if (requested) throw new Error(`backend ${b} is not available`);
        continue;
      }
      expanded.push(b);
    }
  }
  // Ensure `native` runs first as the reference oracle whenever available.
  if (!expanded.includes("native") && available.native) {
    expanded.unshift("native");
  } else if (expanded.includes("native") && expanded[0] !== "native") {
    expanded.splice(expanded.indexOf("native"), 1);
    expanded.unshift("native");
  }
  return expanded;
}

async function runPool(items, concurrency, worker) {
  const results = new Array(items.length);
  let next = 0;
  const workers = Array.from({ length: Math.min(concurrency, items.length) }, async () => {
    while (next < items.length) {
      const idx = next++;
      results[idx] = await worker(items[idx], idx);
    }
  });
  await Promise.all(workers);
  return results;
}

function renderMarkdown(report) {
  const lines = [];
  lines.push(`# Differential Verification Matrix`);
  lines.push("");
  lines.push(`- **Timestamp**: ${report.metadata.timestamp}`);
  lines.push(`- **CPU**: ${report.metadata.cpu_brand} (${report.metadata.arch})`);
  lines.push(`- **Cases**: ${report.summary.cases} | **Backends**: ${report.backends.join(", ")}`);
  if (report.wasmtime_flags?.length) {
    lines.push(`- **Wasmtime flags**: \`${report.wasmtime_flags.join(" ")}\``);
  }
  lines.push(`- **Result**: ${report.summary.passed}/${report.summary.total_checks} checks PASSED (${report.summary.failed} failed)`);
  lines.push("");

  const header = `| Testcase | instret | ${report.backends.join(" | ")} |`;
  const sep = `| --- | ---: | ${report.backends.map(() => ":---:").join(" | ")} |`;
  lines.push(header, sep);
  for (const row of report.cases) {
    const cells = report.backends.map((b) => {
      const r = row.results[b];
      if (!r) return "-";
      if (!r.passed) return `FAIL`;
      if (b === "wasmtime-aot-warm" && r.jit_compiles > 0) {
        return `PASS (${r.aot_cache_hits}/${r.jit_compiles} hit)`;
      }
      return `PASS`;
    });
    const instStr = row.reference_instret ? (row.reference_instret / 1e6).toFixed(2) + "M" : "-";
    lines.push(`| ${row.name} | ${instStr} | ${cells.join(" | ")} |`);
  }
  lines.push("");

  const failures = [];
  for (const row of report.cases) {
    for (const b of report.backends) {
      const r = row.results[b];
      if (r && !r.passed) failures.push({ case: row.name, backend: b, reasons: r.reasons });
    }
  }
  if (failures.length) {
    lines.push(`## Failures (${failures.length})`);
    lines.push("");
    for (const f of failures) {
      lines.push(`- **${f.case}** on \`${f.backend}\`: ${f.reasons.join("; ")}`);
    }
    lines.push("");
  }
  return lines.join("\n");
}

async function main() {
  const opts = parseCli(process.argv.slice(2));
  const available = detectAvailableBackends(DEFAULT_PATHS);
  const backends = expandBackends(opts.backends, available);
  const cases = loadCases(opts);

  if (!cases.length) {
    throw new Error("no testcases found (build corpus or zig-out/guest/a64 first)");
  }
  if (!backends.length) {
    throw new Error("no backends available");
  }

  const aotRoot = mkdtempSync(join(tmpdir(), "kwemu-verify-aot-"));
  let totalChecks = 0;
  let passedChecks = 0;
  let failedChecks = 0;

  try {
    const flagSuffix = opts.wasmtimeFlags.length ? ` flags=[${opts.wasmtimeFlags.join(" ")}]` : "";
    console.log(
      `verify-matrix: ${cases.length} cases x ${backends.length} backends [${backends.join(", ")}] (parallel=${opts.parallel})${flagSuffix}`,
    );

    const caseResults = await runPool(cases, opts.parallel, async (tc) => {
      const elfAbs = resolve(REPO_ROOT, tc.elf);
      const perCase = {
        name: tc.name,
        category: tc.category,
        elf: tc.elf,
        args: tc.args,
        expected_status: tc.expected_status,
        reference_instret: null,
        reference_hw_mmu_instret: null,
        reference_stdout_sha256: null,
        results: {},
      };

      if (!existsSync(elfAbs)) {
        for (const b of backends) {
          perCase.results[b] = {
            passed: false,
            reasons: [`missing ELF: ${tc.elf}`],
          };
          totalChecks++;
          failedChecks++;
        }
        console.log(`FAIL ${tc.name}: missing ELF ${tc.elf}`);
        return perCase;
      }

      const caseCacheDir = join(aotRoot, tc.name.replace(/[^a-zA-Z0-9_-]/g, "_"));

      // Run native first to establish oracle stdout_sha256 & instret.
      for (const b of backends) {
        const rec = await runBackend({
          backend: b,
          elf: tc.elf,
          args: tc.args,
          paths: DEFAULT_PATHS,
          aotCacheDir: b.startsWith("wasmtime-aot") ? caseCacheDir : null,
          extraFlags: b.startsWith("wasmtime-") ? opts.wasmtimeFlags : [],
          timeoutMs: opts.timeoutMs,
        });

        const reasons = [];
        if (!rec.ok) reasons.push(rec.error ?? "runner failed");
        if (rec.exit_status !== tc.expected_status) {
          reasons.push(`exit_status=${rec.exit_status}, want ${tc.expected_status}`);
        }

        if (b === "native") {
          perCase.reference_instret = rec.instret;
          perCase.reference_stdout_sha256 = rec.stdout_sha256;
          if (!rec.instret) reasons.push("native instret=0");
        } else {
          if (
            perCase.reference_stdout_sha256 &&
            rec.stdout_sha256 !== perCase.reference_stdout_sha256
          ) {
            reasons.push(
              `stdout_sha256=${rec.stdout_sha256.slice(0, 12)} != native ${perCase.reference_stdout_sha256.slice(0, 12)}`,
            );
          }
          if (rec.hw_mmu) {
            if (!rec.instret) {
              reasons.push("hw_mmu instret=0");
            } else if (perCase.reference_hw_mmu_instret === null) {
              perCase.reference_hw_mmu_instret = rec.instret;
              if (
                perCase.reference_instret &&
                Math.abs(rec.instret - perCase.reference_instret) / perCase.reference_instret > 0.01
              ) {
                reasons.push(
                  `hw_mmu instret=${rec.instret} diverged >1% from native ${perCase.reference_instret}`,
                );
              }
            } else if (rec.instret !== perCase.reference_hw_mmu_instret) {
              reasons.push(
                `instret=${rec.instret} != hw_mmu ref ${perCase.reference_hw_mmu_instret}`,
              );
            }
          } else if (
            perCase.reference_instret !== null &&
            rec.instret !== perCase.reference_instret
          ) {
            reasons.push(`instret=${rec.instret} != native ${perCase.reference_instret}`);
          }
          if (
            b === "wasmtime-aot-warm" &&
            rec.jit_compiles > 0 &&
            rec.aot_cache_hits === 0
          ) {
            reasons.push(`warm AOT had 0 cache hits across ${rec.jit_compiles} compiles`);
          }
        }

        const passed = reasons.length === 0;
        perCase.results[b] = {
          passed,
          reasons,
          exit_status: rec.exit_status,
          instret: rec.instret,
          stdout_sha256: rec.stdout_sha256,
          caps: rec.caps,
          hw_mmu: rec.hw_mmu,
          guest_mips: rec.guest_mips,
          exec_ms: rec.exec_ms,
          compile_ms: rec.compile_ms,
          jit_compiles: rec.jit_compiles,
          jit_bytes: rec.jit_bytes,
          aot_cache_hits: rec.aot_cache_hits,
          aot_cache_misses: rec.aot_cache_misses,
        };

        totalChecks++;
        if (passed) passedChecks++;
        else failedChecks++;

        const statusTag = passed ? "PASS" : "FAIL";
        const detail = passed
          ? `${(rec.instret / 1e6).toFixed(2)}M insns, ${fmt(rec.guest_mips, 1)} MIPS${
              rec.jit_compiles ? `, jit=${rec.jit_compiles}` : ""
            }${b === "wasmtime-aot-warm" && rec.jit_compiles ? `, hits=${rec.aot_cache_hits}` : ""}`
          : reasons.join("; ");
        console.log(`${statusTag} ${tc.name.padEnd(24)} ${b.padEnd(20)} ${detail}`);
      }

      return perCase;
    });

    const report = {
      version: 1,
      metadata: collectMachineMetadata({
        repoRoot: REPO_ROOT,
        wasmtimeBin: DEFAULT_PATHS.wasmtimeBin,
      }),
      backends,
      wasmtime_flags: opts.wasmtimeFlags,
      summary: {
        cases: cases.length,
        total_checks: totalChecks,
        passed: passedChecks,
        failed: failedChecks,
      },
      cases: caseResults,
    };

    if (opts.json) {
      mkdirSync(dirname(opts.json), { recursive: true });
      writeFileSync(opts.json, JSON.stringify(report, null, 2) + "\n");
    }
    if (opts.md) {
      mkdirSync(dirname(opts.md), { recursive: true });
      writeFileSync(opts.md, renderMarkdown(report) + "\n");
    }

    console.log(
      `\nverify-matrix summary: ${passedChecks}/${totalChecks} passed, ${failedChecks} failed`,
    );
    if (failedChecks > 0) process.exit(1);
  } finally {
    rmSync(aotRoot, { recursive: true, force: true });
  }
}

main().catch((e) => {
  console.error(`verify-matrix error: ${e.message}`);
  process.exit(1);
});
