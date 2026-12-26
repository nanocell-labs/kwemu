#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io> and contributors
// Bare-Metal Apple Silicon (aarch64-macos) Reference Comparator (`tools/bare-metal-m5.mjs`).
//
// Compiles the 9 real-world E2E + pure-C/C++ corpus benchmarks natively for the
// host arm64 CPU with the exact same compiler (`zig cc`) and optimization flags
// as the guest AArch64 ELFs (into `vendor/build/bare-metal-m5/`, never touching
// `zig-out/`), measures pure in-process execution time via `CLOCK_MONOTONIC_RAW`
// with exact `stdout_sha256` verification, and computes % of bare-metal M5 speed
// against a `tools/bench-suite.mjs` JSON report (e.g. `bench/v8.json`).

import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { DEFAULT_PATHS, REPO_ROOT } from "./lib/runners.mjs";
import { collectMachineMetadata, fmt, geomean, sha256Hex, summarize } from "./lib/stats.mjs";

const BUILD_DIR = join(REPO_ROOT, "vendor/build/bare-metal-m5");
const E2E_DIR = join(REPO_ROOT, "test/guest/e2e");
const CORPUS_DIR = join(REPO_ROOT, "test/guest/corpus");

const SQLITE3_SRC_DIR =
  process.env.SQLITE3_SRC_DIR ??
  "/Users/bigorangeqwq/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/libsqlite3-sys-0.35.0/sqlite3";
const QUICKJS_SRC_DIR =
  process.env.QUICKJS_SRC_DIR ??
  "/Users/bigorangeqwq/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/rquickjs-sys-0.15.0/quickjs";
const ZSTD_SRC_DIR =
  process.env.ZSTD_SRC_DIR ??
  "/Users/bigorangeqwq/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/zstd-sys-2.2.0+zstd.1.6.0/zstd/lib";

const TIMING_SHIM_C = `
#include <stdio.h>
#include <time.h>
int kw_bench_main(int argc, char **argv);
int main(int argc, char **argv) {
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t0);
    int rc = kw_bench_main(argc, argv);
    clock_gettime(CLOCK_MONOTONIC_RAW, &t1);
    unsigned long long ns =
        (unsigned long long)(t1.tv_sec - t0.tv_sec) * 1000000000ULL +
        (unsigned long long)(t1.tv_nsec - t0.tv_nsec);
    fprintf(stderr, "[bare-metal] ns=%llu\\n", ns);
    return rc;
}
`;

// Native build recipes matching test/guest/e2e/build.sh and test/guest/corpus/build.sh.
const CORPUS_RECIPES = {
  json_parse: { src: "json_parse.c", opt: "-O2", flags: ["-mcpu=generic"] },
  regex_nfa: { src: "regex_nfa.c", opt: "-O2", flags: ["-mcpu=generic"] },
  utf8_base64: { src: "utf8_base64.c", opt: "-O3", flags: ["-mcpu=generic"] },
  lz77_codec: { src: "lz77_codec.c", opt: "-O2", flags: ["-mcpu=generic"] },
  huffman: { src: "huffman.c", opt: "-O2", flags: ["-mcpu=generic"] },
  bwt_rle: { src: "bwt_rle.c", opt: "-O2", flags: ["-mcpu=generic"] },
  chacha_poly: { src: "chacha_poly.c", opt: "-O3", flags: ["-mcpu=generic"] },
  blake2_sip: { src: "blake2_sip.c", opt: "-O2", flags: ["-mcpu=generic+crc"] },
  bignum_rsa: { src: "bignum_rsa.c", opt: "-O2", flags: ["-mcpu=generic"] },
  sort_suite: { src: "sort_suite.c", opt: "-O2", flags: ["-mcpu=generic"] },
  graph_dijkstra: { src: "graph_dijkstra.c", opt: "-O2", flags: ["-mcpu=generic"] },
  rbtree_hash: { src: "rbtree_hash.c", opt: "-O2", flags: ["-mcpu=generic"] },
  bytecode_vm: { src: "bytecode_vm.c", opt: "-O2", flags: ["-mcpu=generic"] },
  bf_interp: { src: "bf_interp.c", opt: "-O2", flags: ["-mcpu=generic"] },
  lisp_eval: { src: "lisp_eval.c", opt: "-O2", flags: ["-mcpu=generic"] },
  fft_radix2: { src: "fft_radix2.c", opt: "-O2", flags: ["-mcpu=generic"] },
  gemm_lu: { src: "gemm_lu.c", opt: "-O3", flags: ["-mcpu=generic"] },
  raytrace: { src: "raytrace.c", opt: "-O2", flags: ["-mcpu=generic"] },
  nbody_mandel: { src: "nbody_mandel.c", opt: "-O2", flags: ["-mcpu=generic"] },
  img_conv_simd: { src: "img_conv_simd.c", opt: "-O3", flags: ["-mcpu=generic", "-fvectorize", "-fslp-vectorize"] },
  q8_matmul: { src: "q8_matmul.c", opt: "-O3", flags: ["-mcpu=generic+dotprod", "-fvectorize", "-fslp-vectorize"] },
  mem_scan_simd: { src: "mem_scan_simd.c", opt: "-O3", flags: ["-mcpu=generic", "-fvectorize", "-fslp-vectorize"] },
  code_footprint: { src: "code_footprint.c", opt: "-O2", flags: ["-mcpu=generic"] },
  // page_straddle uses Linux 4 KiB mprotect() which requires 4 KiB host pages (macOS arm64 is 16 KiB).
  bitfield_w32_o0: { src: "bitfield_w32.c", opt: "-O0", flags: ["-mcpu=generic", '-DTEST_NAME="bitfield_w32_o0"'] },
  bitfield_w32_o2: { src: "bitfield_w32.c", opt: "-O2", flags: ["-mcpu=generic", '-DTEST_NAME="bitfield_w32_o2"'] },
  protocol_fsm: { src: "protocol_fsm.c", opt: "-Os", flags: ["-mcpu=generic"] },
};

const E2E_SELF_CONTAINED = {
  e2e_compiler_vm: { opt: "-O2", flags: [] },
  e2e_http_crypto_pipeline: { opt: "-O2", flags: [] },
  e2e_graphics_png: { opt: "-O3", flags: ["-lm"] },
  e2e_kv_engine: { opt: "-O2", flags: [] },
  e2e_transformer: { opt: "-O3", flags: ["-lm"] },
  e2e_chess: { opt: "-O2", flags: [] },
};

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
  throw new Error("zig binary not found");
}

function runChecked(cmd, args) {
  const p = spawnSync(cmd, args, { cwd: REPO_ROOT, encoding: "utf8", maxBuffer: 16 * 1024 * 1024 });
  if (p.status !== 0) {
    throw new Error(`command failed (${p.status}): ${cmd} ${args.join(" ")}\n${p.stderr}`);
  }
  return p;
}

function listCFiles(dir) {
  return readdirSync(dir)
    .filter((f) => f.endsWith(".c"))
    .sort()
    .map((f) => join(dir, f));
}

function buildNativeBinary(zig, name, shimObj, force) {
  const outBin = join(BUILD_DIR, name);
  if (!force && existsSync(outBin)) return outBin;

  const driverObj = join(BUILD_DIR, `${name}.driver.o`);
  if (name === "e2e_sqlite") {
    const libObj = join(BUILD_DIR, "sqlite3.o");
    const flags = [
      "-O2",
      "-DSQLITE_OS_UNIX=1",
      "-DSQLITE_OS_OTHER=0",
      "-DSQLITE_THREADSAFE=0",
      "-DSQLITE_OMIT_LOAD_EXTENSION",
      "-DSQLITE_OMIT_WAL",
      "-DSQLITE_DQS=0",
      "-DSQLITE_DEFAULT_MEMSTATUS=0",
      "-Wno-unused-parameter",
      "-Wno-sign-compare",
      `-I${E2E_DIR}`,
      `-I${SQLITE3_SRC_DIR}`,
    ];
    if (force || !existsSync(libObj)) {
      runChecked(zig, ["cc", "-c", ...flags, join(SQLITE3_SRC_DIR, "sqlite3.c"), "-o", libObj]);
    }
    runChecked(zig, ["cc", "-c", ...flags, "-Dmain=kw_bench_main", join(E2E_DIR, "e2e_sqlite.c"), "-o", driverObj]);
    runChecked(zig, ["cc", "-O2", shimObj, driverObj, libObj, "-lm", "-o", outBin]);
    return outBin;
  }

  if (name === "e2e_quickjs") {
    const flags = [
      "-O2",
      "-D_GNU_SOURCE",
      "-DNDEBUG",
      "-Wno-implicit-const-int-float-conversion",
      "-Wno-unused-parameter",
      "-Wno-sign-compare",
      "-Wno-array-bounds",
      `-I${E2E_DIR}`,
      `-I${QUICKJS_SRC_DIR}`,
    ];
    const qjsFiles = ["quickjs.c", "libregexp.c", "libunicode.c", "dtoa.c", "cutils.c"]
      .map((f) => join(QUICKJS_SRC_DIR, f))
      .filter((f) => existsSync(f));
    const objs = [];
    for (const src of qjsFiles) {
      const obj = join(BUILD_DIR, `qjs_${src.split("/").pop()}.o`);
      if (force || !existsSync(obj)) {
        runChecked(zig, ["cc", "-c", ...flags, src, "-o", obj]);
      }
      objs.push(obj);
    }
    runChecked(zig, ["cc", "-c", ...flags, "-Dmain=kw_bench_main", join(E2E_DIR, "e2e_quickjs.c"), "-o", driverObj]);
    runChecked(zig, ["cc", "-O2", shimObj, driverObj, ...objs, "-lm", "-o", outBin]);
    return outBin;
  }

  if (name === "e2e_zstd") {
    const flags = [
      "-O2",
      "-DZSTD_DISABLE_ASM",
      "-DZSTD_LEGACY_SUPPORT=0",
      "-Wno-unused-parameter",
      "-Wno-sign-compare",
      `-I${E2E_DIR}`,
      `-I${ZSTD_SRC_DIR}`,
      `-I${join(ZSTD_SRC_DIR, "common")}`,
    ];
    const zstdSrcs = [
      ...listCFiles(join(ZSTD_SRC_DIR, "common")),
      ...listCFiles(join(ZSTD_SRC_DIR, "compress")),
      ...listCFiles(join(ZSTD_SRC_DIR, "decompress")),
    ];
    const objs = [];
    for (let i = 0; i < zstdSrcs.length; i++) {
      const obj = join(BUILD_DIR, `zstd_${i}.o`);
      if (force || !existsSync(obj)) {
        runChecked(zig, ["cc", "-c", ...flags, zstdSrcs[i], "-o", obj]);
      }
      objs.push(obj);
    }
    runChecked(zig, ["cc", "-c", ...flags, "-Dmain=kw_bench_main", join(E2E_DIR, "e2e_zstd.c"), "-o", driverObj]);
    runChecked(zig, ["cc", "-O2", shimObj, driverObj, ...objs, "-lm", "-o", outBin]);
    return outBin;
  }

  if (name in E2E_SELF_CONTAINED) {
    const rec = E2E_SELF_CONTAINED[name];
    runChecked(zig, [
      "cc",
      "-c",
      rec.opt,
      "-Wall",
      "-Wextra",
      "-Wno-unused-function",
      `-I${E2E_DIR}`,
      "-Dmain=kw_bench_main",
      join(E2E_DIR, `${name}.c`),
      "-o",
      driverObj,
    ]);
    runChecked(zig, ["cc", rec.opt, shimObj, driverObj, ...rec.flags, "-o", outBin]);
    return outBin;
  }

  if (name in CORPUS_RECIPES) {
    const rec = CORPUS_RECIPES[name];
    runChecked(zig, [
      "cc",
      "-c",
      "-std=gnu11",
      "-Wall",
      "-Wextra",
      "-Wno-unused-parameter",
      rec.opt,
      ...rec.flags,
      `-I${CORPUS_DIR}`,
      "-Dmain=kw_bench_main",
      join(CORPUS_DIR, rec.src),
      "-o",
      driverObj,
    ]);
    runChecked(zig, ["cc", rec.opt, shimObj, driverObj, "-lm", "-o", outBin]);
    return outBin;
  }

  return null;
}

function measureNative(binPath, args, expectedStatus, warmup, rounds) {
  const execOne = () => {
    const p = spawnSync(binPath, args, { cwd: REPO_ROOT, maxBuffer: 16 * 1024 * 1024 });
    if (p.error) throw p.error;
    if (p.status !== expectedStatus) {
      throw new Error(`${binPath} exited ${p.status} (want ${expectedStatus}): ${p.stderr.toString("utf8")}`);
    }
    const err = p.stderr.toString("utf8");
    const m = /\[bare-metal\]\s+ns=(\d+)/.exec(err);
    if (!m) throw new Error(`missing [bare-metal] ns= in stderr of ${binPath}`);
    return {
      exec_ms: Number(m[1]) / 1e6,
      stdout_sha256: sha256Hex(p.stdout),
    };
  };

  for (let w = 0; w < warmup; w++) execOne();
  const samples = [];
  let sha = "";
  for (let r = 0; r < rounds; r++) {
    const res = execOne();
    samples.push(res.exec_ms);
    sha = res.stdout_sha256;
  }
  return { exec_ms: summarize(samples), stdout_sha256: sha };
}

function parseCli(argv) {
  const opts = {
    compare: null,
    suite: "all", // all | e2e | corpus
    filter: null,
    warmup: 2,
    rounds: 7,
    force: false,
    json: null,
    md: null,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--compare") opts.compare = resolve(argv[++i]);
    else if (a === "--suite") opts.suite = argv[++i];
    else if (a === "--filter") opts.filter = argv[++i];
    else if (a === "--warmup") opts.warmup = Math.max(0, Number(argv[++i]));
    else if (a === "--rounds") opts.rounds = Math.max(1, Number(argv[++i]));
    else if (a === "--force") opts.force = true;
    else if (a === "--json" || a === "--out-json") opts.json = resolve(argv[++i]);
    else if (a === "--md" || a === "--out-md") opts.md = resolve(argv[++i]);
    else if (a === "--help" || a === "-h") {
      console.log(
        "usage: node tools/bare-metal-m5.mjs [--compare bench/v8.json] [--suite all|e2e|corpus] [--filter regex] [--warmup 2] [--rounds 7] [--force] [--json out.json] [--md out.md]",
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
  lines.push(`# Bare-Metal Apple Silicon vs kwemu Comparison`);
  lines.push("");
  lines.push(`- **Timestamp**: ${report.metadata.timestamp}`);
  lines.push(`- **CPU**: ${report.metadata.cpu_brand} (${report.metadata.platform}/${report.metadata.arch})`);
  lines.push(`- **Zig**: ${report.metadata.zig_version ?? "unknown"} | **Warmup/Rounds**: ${report.config.warmup}/${report.config.rounds}`);
  if (report.compare_file) lines.push(`- **Compared report**: \`${report.compare_file}\``);
  lines.push("");

  lines.push(`## Aggregate Summary (Geometric Mean)`);
  lines.push("");
  lines.push(`| Scope | Cases | Bare-Metal Eqv. MIPS | kwemu \`aot-warm\` MIPS | **% of Bare-Metal M5** | Slowdown vs Bare-Metal |`);
  lines.push(`| --- | ---: | ---: | ---: | ---: | ---: |`);
  for (const [scope, s] of Object.entries(report.summary)) {
    lines.push(
      `| ${scope} | ${s.count} | ${fmt(s.geomean_bare_mips, 1)} | ${s.geomean_aot_warm_mips ? fmt(s.geomean_aot_warm_mips, 1) : "-"} | ${s.geomean_pct_of_bare ? `**${fmt(s.geomean_pct_of_bare, 1)}%**` : "-"} | ${s.geomean_slowdown ? `${fmt(s.geomean_slowdown, 2)}×` : "-"} |`,
    );
  }
  lines.push("");

  lines.push(`## Per-Benchmark Breakdown`);
  lines.push("");
  lines.push(`| Benchmark | Suite | Minsns | Bare-Metal (ms) | Bare-Metal Eqv. MIPS | \`aot-warm\` (ms) | \`aot-warm\` MIPS | **% of Bare-Metal** | Slowdown | SHA Parity |`);
  lines.push(`| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |`);
  for (const r of report.rows) {
    const minsns = r.reference_instret ? (r.reference_instret / 1e6).toFixed(1) : "-";
    const parity = r.sha_match === null ? "-" : r.sha_match ? "EXACT" : "DIFF*";
    lines.push(
      `| ${r.name} | ${r.suite} | ${minsns} | ${fmt(r.bare_ms.median, 2)} | ${r.bare_eqv_mips ? fmt(r.bare_eqv_mips, 0) : "-"} | ${r.aot_warm_ms ? fmt(r.aot_warm_ms, 2) : "-"} | ${r.aot_warm_mips ? fmt(r.aot_warm_mips, 1) : "-"} | ${r.pct_of_bare ? `**${fmt(r.pct_of_bare, 1)}%**` : "-"} | ${r.slowdown ? `${fmt(r.slowdown, 2)}×` : "-"} | ${parity} |`,
    );
  }
  lines.push("");
  lines.push(`*(Note: Bare-metal binaries are compiled with the exact same \`zig cc\` version and \`-O2\`/\`-O3\` flags targeting native \`aarch64-macos\`, timed in-process via \`CLOCK_MONOTONIC_RAW\` around \`main()\` to exclude dyld/fork overhead apples-to-apples with kwemu \`guest_run_ns\`. \`DIFF*\` may occur only if a workload depends on musl vs macOS libm rounding.)*`);
  lines.push("");
  return lines.join("\n");
}

function main() {
  const opts = parseCli(process.argv.slice(2));
  const zig = findZig();
  mkdirSync(BUILD_DIR, { recursive: true });

  const shimC = join(BUILD_DIR, "timing_shim.c");
  const shimObj = join(BUILD_DIR, "timing_shim.o");
  writeFileSync(shimC, TIMING_SHIM_C);
  if (opts.force || !existsSync(shimObj)) {
    runChecked(zig, ["cc", "-O2", "-c", shimC, "-o", shimObj]);
  }

  const compareData = opts.compare ? JSON.parse(readFileSync(opts.compare, "utf8")) : null;
  const compareMap = new Map((compareData?.benchmarks ?? []).map((b) => [b.name, b]));

  const cases = [];
  const loadManifest = (path, suite) => {
    if (!existsSync(path)) return;
    const raw = JSON.parse(readFileSync(path, "utf8"));
    for (const c of raw.cases ?? []) {
      if (suite === "e2e" && !(c.name in E2E_SELF_CONTAINED) && !["e2e_sqlite", "e2e_quickjs", "e2e_zstd"].includes(c.name)) continue;
      if (suite === "corpus" && !(c.name in CORPUS_RECIPES)) continue;
      cases.push({
        name: c.name,
        suite,
        args: c.bench_args ?? c.verify_args ?? [],
        expected_status: c.expected_status ?? 0,
      });
    }
  };
  if (opts.suite === "all" || opts.suite === "e2e") loadManifest(DEFAULT_PATHS.e2eManifest, "e2e");
  if (opts.suite === "all" || opts.suite === "corpus") loadManifest(DEFAULT_PATHS.corpusManifest, "corpus");

  const filtered = opts.filter ? cases.filter((c) => new RegExp(opts.filter).test(c.name)) : cases;
  if (!filtered.length) throw new Error("no bare-metal cases matched");

  const rows = [];
  for (const tc of filtered) {
    const binPath = buildNativeBinary(zig, tc.name, shimObj, opts.force);
    if (!binPath) continue;
    const meas = measureNative(binPath, tc.args, tc.expected_status, opts.warmup, opts.rounds);
    const cmp = compareMap.get(tc.name);
    const refInstret = cmp?.reference_instret ?? null;
    const aotWarm = cmp?.backends?.["wasmtime-aot-warm"] ?? null;
    const aotWarmMs = aotWarm?.exec_ms?.median ?? null;
    const aotWarmMips = aotWarm?.guest_mips?.median ?? null;
    const bareEqvMips = refInstret && meas.exec_ms.median > 0 ? refInstret / (meas.exec_ms.median * 1e3) : null;
    const pctOfBare = aotWarmMs && meas.exec_ms.median > 0 ? (meas.exec_ms.median / aotWarmMs) * 100 : null;
    const slowdown = aotWarmMs && meas.exec_ms.median > 0 ? aotWarmMs / meas.exec_ms.median : null;
    const shaMatch = cmp?.reference_stdout_sha256 ? meas.stdout_sha256 === cmp.reference_stdout_sha256 : null;

    rows.push({
      name: tc.name,
      suite: tc.suite,
      args: tc.args,
      reference_instret: refInstret,
      bare_ms: meas.exec_ms,
      bare_eqv_mips: bareEqvMips,
      aot_warm_ms: aotWarmMs,
      aot_warm_mips: aotWarmMips,
      pct_of_bare: pctOfBare,
      slowdown,
      sha_match: shaMatch,
      stdout_sha256: meas.stdout_sha256,
    });

    console.log(
      `M5   ${tc.name.padEnd(25)} bare=${fmt(meas.exec_ms.median, 2).padStart(7)}ms` +
        (bareEqvMips ? ` (${fmt(bareEqvMips, 0).padStart(6)} eqv MIPS)` : "") +
        (pctOfBare ? ` | aot-warm=${fmt(aotWarmMips, 1).padStart(6)} MIPS (${fmt(pctOfBare, 1)}% of M5, ${fmt(slowdown, 2)}x)` : ""),
    );
  }

  const makeSummary = (subset) => ({
    count: subset.length,
    geomean_bare_mips: geomean(subset.map((r) => r.bare_eqv_mips).filter((v) => v > 0)),
    geomean_aot_warm_mips: geomean(subset.map((r) => r.aot_warm_mips).filter((v) => v > 0)),
    geomean_pct_of_bare: geomean(subset.map((r) => r.pct_of_bare).filter((v) => v > 0)),
    geomean_slowdown: geomean(subset.map((r) => r.slowdown).filter((v) => v > 0)),
  });

  const summary = {
    "All tested": makeSummary(rows),
  };
  for (const s of ["e2e", "corpus"]) {
    const sub = rows.filter((r) => r.suite === s);
    if (sub.length) summary[s] = makeSummary(sub);
  }

  const report = {
    version: 1,
    metadata: collectMachineMetadata({ repoRoot: REPO_ROOT }),
    config: { suite: opts.suite, warmup: opts.warmup, rounds: opts.rounds },
    compare_file: opts.compare,
    summary,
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
}

try {
  main();
} catch (e) {
  console.error(`bare-metal-m5 error: ${e.message}`);
  process.exit(1);
}
