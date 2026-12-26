#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io> and contributors
// X-Ray Microarchitectural & JIT Profiler (`tools/stats-profile.mjs`).
//
// Builds `-Dkwemu-stats=true` into `vendor/build/kwemu-stats` (never clobbering
// `zig-out/`) and profiles guest workloads under Wasmtime (`cranelift`, `winch`)
// or `native`, decoding `[kwemu-stats]`, `[kwemu-ops]` (with live `ops.zig` H
// enum resolution), `[kwemu-jx]`, and `[kwemu]` into an actionable X-ray table.

import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { tmpdir } from "node:os";
import { DEFAULT_PATHS, REPO_ROOT } from "./lib/runners.mjs";
import { fmt, fmtBytes } from "./lib/stats.mjs";

const STATS_PREFIX = join(REPO_ROOT, "vendor/build/kwemu-stats");
const STATS_NATIVE = join(STATS_PREFIX, "bin/kwemu-harness");
const STATS_JIT_WASM = join(STATS_PREFIX, "bin/kwemu-harness-jit.wasm");

const DEFAULT_TARGETS = [
  "e2e_sqlite",
  "e2e_quickjs",
  "e2e_zstd",
  "e2e_chess",
  "e2e_transformer",
  "huffman",
  "json_parse",
  "bytecode_vm",
  "q8_matmul",
];

function parseOpsEnum() {
  const src = readFileSync(join(REPO_ROOT, "src/a64/ops.zig"), "utf8");
  const start = src.indexOf("pub const H = enum");
  if (start < 0) return [];
  const braceOpen = src.indexOf("{", start);
  const braceClose = src.indexOf("};", braceOpen);
  if (braceOpen < 0 || braceClose < 0) return [];
  const body = src.slice(braceOpen + 1, braceClose);
  const names = [];
  for (const rawLine of body.split(/\r?\n/)) {
    const line = rawLine.replace(/\/\/.*$/, "").trim();
    if (!line) continue;
    for (const part of line.split(",")) {
      const tok = part.trim();
      if (!tok) continue;
      const ident = tok.split("=")[0].trim();
      if (/^[a-zA-Z_][a-zA-Z0-9_]*$/.test(ident)) names.push(ident);
    }
  }
  return names;
}

function findZig() {
  const candidates = [
    process.env.ZIG,
    "/Users/bigorangeqwq/projects/nanocell-labs/unkernel/vendor/toolchain/zig/zig",
    "zig",
  ].filter(Boolean);
  for (const c of candidates) {
    if (c.includes("/") && !existsSync(c)) continue;
    return c;
  }
  throw new Error("zig binary not found (set ZIG=)");
}

function ensureStatsBuild(rebuild) {
  if (!rebuild && existsSync(STATS_JIT_WASM) && existsSync(STATS_NATIVE)) return;
  const zig = findZig();
  console.log(`stats-profile: building -Dkwemu-stats=true -> ${STATS_PREFIX} ...`);
  const p = spawnSync(zig, ["build", "-Dkwemu-stats=true", "--prefix", STATS_PREFIX], {
    cwd: REPO_ROOT,
    stdio: "inherit",
  });
  if (p.status !== 0) throw new Error(`zig build -Dkwemu-stats=true failed (exit ${p.status})`);
}

function loadAllManifestCases() {
  const map = new Map();
  for (const mpath of [DEFAULT_PATHS.corpusManifest, DEFAULT_PATHS.e2eManifest]) {
    if (!existsSync(mpath)) continue;
    const raw = JSON.parse(readFileSync(mpath, "utf8"));
    for (const c of raw.cases ?? []) map.set(c.name, c);
  }
  return map;
}

function parseStderrStats(stderr, opNames) {
  const kwemuStats = {};
  const mStats =
    /\[kwemu-stats\]\s+lookups_slow=(\d+)\s+revalidated=(\d+)\s+decoded=(\d+)\s+resets=(\d+)\s+blocks=(\d+)\s+block_insns=(\d+)\s+single_steps=(\d+)\s+walks r\/w\/x=(\d+)\/(\d+)\/(\d+)\s+generic=(\d+)/.exec(
      stderr,
    );
  if (mStats) {
    kwemuStats.lookups_slow = Number(mStats[1]);
    kwemuStats.revalidated = Number(mStats[2]);
    kwemuStats.decoded = Number(mStats[3]);
    kwemuStats.resets = Number(mStats[4]);
    kwemuStats.blocks = Number(mStats[5]);
    kwemuStats.block_insns = Number(mStats[6]);
    kwemuStats.single_steps = Number(mStats[7]);
    kwemuStats.walks_r = Number(mStats[8]);
    kwemuStats.walks_w = Number(mStats[9]);
    kwemuStats.walks_x = Number(mStats[10]);
    kwemuStats.generic = Number(mStats[11]);
  }

  const jx = {};
  const mJx =
    /\[kwemu-jx\]\s+entries=(\d+)\s+handbacks=(\d+)\s+region_hops=(\d+)\s+chained=(\d+)\s+chain_left=(\d+)\s+v2_xfer=(\d+)\s+split=(\d+)\s+fill=(\d+)/.exec(
      stderr,
    );
  if (mJx) {
    jx.entries = Number(mJx[1]);
    jx.handbacks = Number(mJx[2]);
    jx.region_hops = Number(mJx[3]);
    jx.chained = Number(mJx[4]);
    jx.chain_left = Number(mJx[5]);
    jx.v2_xfer = Number(mJx[6]);
    jx.split = Number(mJx[7]);
    jx.fill = Number(mJx[8]);
  }

  const topOps = [];
  const mOps = /\[kwemu-ops\]([^\n]*)/.exec(stderr);
  if (mOps) {
    for (const tok of mOps[1].trim().split(/\s+/)) {
      const m = /^(\d+):([\d.]+)$/.exec(tok);
      if (!m) continue;
      const id = Number(m[1]);
      topOps.push({
        id,
        name: opNames[id] ?? `op_${id}`,
        pct: Number(m[2]),
      });
    }
  }

  const kw = {};
  const mKw =
    /\[kwemu\]\s+instret=(\d+)\s+time=(\d+)ms\s+MIPS=([\d.]+)\s+syscalls=(\d+)\s+demand_faults=(\d+)\s+ad_faults=(\d+)\s+spurious=(\d+)\s+frames=(\d+)/.exec(
      stderr,
    );
  if (mKw) {
    kw.instret = Number(mKw[1]);
    kw.time_ms = Number(mKw[2]);
    kw.mips = Number(mKw[3]);
    kw.syscalls = Number(mKw[4]);
    kw.demand_faults = Number(mKw[5]);
    kw.ad_faults = Number(mKw[6]);
    kw.spurious = Number(mKw[7]);
    kw.frames = Number(mKw[8]);
  }

  return { kwemuStats, jx, topOps, kw };
}

function profileOne({ backend, tc, args, extraFlags, opNames, tmpDir }) {
  const elfAbs = resolve(REPO_ROOT, tc.elf);
  if (backend === "native") {
    const p = spawnSync(STATS_NATIVE, ["--stats", elfAbs, ...args], {
      cwd: REPO_ROOT,
      encoding: "utf8",
      maxBuffer: 32 * 1024 * 1024,
    });
    if (p.status !== (tc.expected_status ?? 0)) {
      throw new Error(`native stats run failed on ${tc.name}: exit=${p.status}\n${p.stderr}`);
    }
    const parsed = parseStderrStats(p.stderr, opNames);
    return {
      case: tc.name,
      backend,
      instret: parsed.kw.instret ?? 0,
      mips: parsed.kw.mips ?? 0,
      exec_ms: parsed.kw.time_ms ?? 0,
      compile_ms: 0,
      jit_compiles: 0,
      jit_bytes: 0,
      stats: parsed.kwemuStats,
      jx: parsed.jx,
      top_ops: parsed.topOps,
    };
  }

  const wtBackend = backend === "winch" ? "winch" : backend === "aot" ? "aot" : "cranelift";
  const jsonOut = join(tmpDir, `${tc.name}_${backend}.json`);
  const cmdArgs = [
    "run",
    "--backend",
    wtBackend,
    "--wasm",
    STATS_JIT_WASM,
    "--json-out",
    jsonOut,
    ...extraFlags,
    "--",
    elfAbs,
    ...args,
  ];
  const p = spawnSync(DEFAULT_PATHS.wasmtimeBin, cmdArgs, {
    cwd: REPO_ROOT,
    encoding: "utf8",
    maxBuffer: 32 * 1024 * 1024,
  });
  if (p.status !== 0) {
    throw new Error(`kwemu-wasmtime ${backend} failed on ${tc.name}: exit=${p.status}\n${p.stderr}`);
  }
  const j = JSON.parse(readFileSync(jsonOut, "utf8"));
  const parsed = parseStderrStats(p.stderr, opNames);
  return {
    case: tc.name,
    backend,
    caps: j.caps,
    instret: j.instret,
    mips: j.mips,
    exec_ms: (j.timing_ns?.guest_run_ns ?? 0) / 1e6,
    compile_ms: (j.timing_ns?.jit_compile_ns ?? 0) / 1e6,
    jit_compiles: j.jit?.compiles ?? 0,
    jit_bytes: j.jit?.bytes ?? 0,
    stats: parsed.kwemuStats,
    jx: parsed.jx,
    top_ops: parsed.topOps,
  };
}

function parseCli(argv) {
  const opts = {
    targets: DEFAULT_TARGETS,
    backends: ["cranelift", "winch"],
    useVerifyArgs: false,
    rebuild: false,
    extraFlags: [],
    json: null,
    md: null,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--targets") opts.targets = argv[++i].split(",").map((s) => s.trim()).filter(Boolean);
    else if (a === "--backends") opts.backends = argv[++i].split(",").map((s) => s.trim()).filter(Boolean);
    else if (a === "--verify-args") opts.useVerifyArgs = true;
    else if (a === "--rebuild") opts.rebuild = true;
    else if (a === "--chain") opts.extraFlags.push("--chain");
    else if (a === "--v2") opts.extraFlags.push("--v2");
    else if (a === "--mem32") opts.extraFlags.push("--mem32");
    else if (a === "--hw-mmu") opts.extraFlags.push("--hw-mmu");
    else if (a === "--no-hw-mmu") opts.extraFlags.push("--no-hw-mmu");
    else if (a === "--wasmtime-flags") opts.extraFlags.push(...argv[++i].split(/\s+/).filter(Boolean));
    else if (a === "--json" || a === "--out-json") opts.json = resolve(argv[++i]);
    else if (a === "--md" || a === "--out-md") opts.md = resolve(argv[++i]);
    else if (a === "--help" || a === "-h") {
      console.log(
        "usage: node tools/stats-profile.mjs [--targets a,b] [--backends cranelift,winch,native] [--verify-args] [--chain] [--v2] [--mem32] [--rebuild] [--json out.json] [--md out.md]",
      );
      process.exit(0);
    } else {
      throw new Error(`unknown argument: ${a}`);
    }
  }
  return opts;
}

function renderMarkdown(report) {
  const lines = [];
  lines.push(`# kwemu \`-Dkwemu-stats\` X-Ray Profile`);
  lines.push("");
  lines.push(`- **Timestamp**: ${report.timestamp}`);
  lines.push(`- **Args mode**: ${report.args_mode} | **Extra Wasmtime flags**: \`${report.extra_flags.join(" ") || "(none)"}\``);
  lines.push("");

  lines.push(`## JIT Execution, Hand-backs, Region Hops & TLB Walks`);
  lines.push("");
  lines.push(
    `| Benchmark | Backend | Minsns | MIPS | Compiles | Entries | Handbacks | HB/M | RegionHops | Chained | SlowLk | Decoded | Walks r/w/x | Generic % |`,
  );
  lines.push(`| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |`);
  for (const r of report.rows) {
    const mins = r.instret / 1e6;
    const hb = r.jx.handbacks ?? 0;
    const hbPerM = mins > 0 ? hb / mins : 0;
    const genPct = r.instret > 0 ? ((r.stats.generic ?? 0) / r.instret) * 100 : 0;
    const walks = `${r.stats.walks_r ?? 0}/${r.stats.walks_w ?? 0}/${r.stats.walks_x ?? 0}`;
    lines.push(
      `| ${r.case} | \`${r.backend}\` | ${fmt(mins, 1)} | ${fmt(r.mips, 1)} | ${r.jit_compiles} (${fmtBytes(r.jit_bytes)}) | ${(r.jx.entries ?? 0).toLocaleString("en-US")} | ${hb.toLocaleString("en-US")} | ${fmt(hbPerM, 0)} | ${(r.jx.region_hops ?? 0).toLocaleString("en-US")} | ${(r.jx.chained ?? 0).toLocaleString("en-US")} | ${(r.stats.lookups_slow ?? 0).toLocaleString("en-US")} | ${(r.stats.decoded ?? 0).toLocaleString("en-US")} | ${walks} | ${fmt(genPct, 2)}% |`,
    );
  }
  lines.push("");

  lines.push(`## Top Executed A64 Decoded Ops (from interpreter / block-tier counters)`);
  lines.push("");
  lines.push(`| Benchmark | Backend | Top 8 Executed Ops (name:share%) |`);
  lines.push(`| --- | --- | --- |`);
  for (const r of report.rows) {
    const topStr = r.top_ops
      .slice(0, 8)
      .map((o) => `\`${o.name}\`:${o.pct.toFixed(1)}%`)
      .join(", ");
    lines.push(`| ${r.case} | \`${r.backend}\` | ${topStr || "-"} |`);
  }
  lines.push("");
  return lines.join("\n");
}

function main() {
  const opts = parseCli(process.argv.slice(2));
  ensureStatsBuild(opts.rebuild);
  const opNames = parseOpsEnum();
  const caseMap = loadAllManifestCases();
  const tmpDir = mkdtempSync(join(tmpdir(), "kwemu-stats-prof-"));

  try {
    const rows = [];
    for (const name of opts.targets) {
      const tc = caseMap.get(name);
      if (!tc) throw new Error(`target not found in manifests: ${name}`);
      const args = opts.useVerifyArgs ? (tc.verify_args ?? ["1"]) : (tc.bench_args ?? tc.verify_args ?? ["1"]);
      for (const backend of opts.backends) {
        const row = profileOne({
          backend,
          tc,
          args,
          extraFlags: opts.extraFlags,
          opNames,
          tmpDir,
        });
        rows.push(row);
        const mins = row.instret / 1e6;
        const hbPerM = mins > 0 ? (row.jx.handbacks ?? 0) / mins : 0;
        const genPct = row.instret > 0 ? ((row.stats.generic ?? 0) / row.instret) * 100 : 0;
        console.log(
          `${name.padEnd(20)} ${backend.padEnd(10)} ${fmt(row.mips, 1).padStart(6)} MIPS | ent=${String(row.jx.entries ?? 0).padStart(8)} hb=${String(row.jx.handbacks ?? 0).padStart(7)} (${fmt(hbPerM, 0)}/M) hops=${String(row.jx.region_hops ?? 0).padStart(8)} gen=${fmt(genPct, 2)}%`,
        );
      }
    }

    const report = {
      version: 1,
      timestamp: new Date().toISOString(),
      args_mode: opts.useVerifyArgs ? "verify_args" : "bench_args",
      extra_flags: opts.extraFlags,
      op_enum_count: opNames.length,
      rows,
    };
    const md = renderMarkdown(report);
    if (opts.json) {
      mkdirSync(dirname(opts.json), { recursive: true });
      writeFileSync(opts.json, JSON.stringify(report, null, 2) + "\n");
    }
    if (opts.md) {
      mkdirSync(dirname(opts.md), { recursive: true });
      writeFileSync(opts.md, md + "\n");
    }
    console.log("\n" + md);
  } finally {
    rmSync(tmpDir, { recursive: true, force: true });
  }
}

try {
  main();
} catch (e) {
  console.error(`stats-profile error: ${e.message}`);
  process.exit(1);
}
