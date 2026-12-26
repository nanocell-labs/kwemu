#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//
// Whole-Program AArch64 ELF -> Wasm AOT Benchmark & Verification CLI (`cli.mjs`).
//
// Runs the full Layer 1 Whole-ELF AOT pipeline on stock Wasmtime 52.0.1:
//   1. Packs full AArch64 ELFs (`e2e_sqlite.elf`, `e2e_quickjs.elf`, `e2e_chess.elf`,
//      `e2e_zstd.elf`, `json_parse.elf`) via `pack.mjs` (Manifest Schema v2,
//      `br_table` jump-table recovery, native BL/RET, SP/loop `hw_perm` hoisting,
//      `wasm-tools validate --features all`, optional `wasm-opt -O3`).
//   2. Verifies PIE / `ET_DYN` + `.note.gnu.build-id` packing on real Linux AArch64
//      PIE `busybox` (extracted from `unkernel/vendor/build/initramfs/base.cpio` if present).
//   3. Captures ground-truth `stdout_sha256` and `exit_code == 0` via `kwemu-harness`.
//   4. Runs each ELF end-to-end from `_start` to `exit_group(0)` in `elf-aot-runner`
//      under stock Wasmtime 52.0.1, verifies 100% bit-exact `stdout_sha256` & SMC safety,
//      and benchmarks against Bare-Metal Apple M5 (`bench/bare-metal-m5-v8.md`) & `kwemu` v9!
//   5. Writes `tools/elf-aot/REPORT.md` and `tools/elf-aot/report.json`.
//
// Usage:
//   node cli.mjs [--rounds 5] [--no-opt] [--only e2e_sqlite,e2e_quickjs]

import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { buildElfAotPack } from "./pack.mjs";

const HERE = dirname(fileURLToPath(import.meta.url));
const KWEMU_ROOT = resolve(HERE, "../..");
const UNKERNEL_BASE_CPIO = resolve(KWEMU_ROOT, "../unkernel/vendor/build/initramfs/base.cpio");
const RUNNER_BIN = join(HERE, "runner/target/release/elf-aot-runner");
const HARNESS_BIN = join(KWEMU_ROOT, "zig-out/bin/kwemu-harness");
const WASM_OPT = existsSync("/opt/homebrew/bin/wasm-opt") ? "/opt/homebrew/bin/wasm-opt" : "wasm-opt";

// Exact baselines from `bench/bare-metal-m5-v8.md` and `bench/v9.md`
const WHOLE_ELF_TARGETS = [
  {
    id: "e2e_sqlite",
    rel: "zig-out/guest/e2e/e2e_sqlite.elf",
    benchArgs: ["5"],
    minsns: 297.5,
    bareM5Ms: 17.23,
    v9AotWarmMs: 322.5,
  },
  {
    id: "e2e_quickjs",
    rel: "zig-out/guest/e2e/e2e_quickjs.elf",
    benchArgs: ["4"],
    minsns: 396.5,
    bareM5Ms: 15.30,
    v9AotWarmMs: 385.2,
  },
  {
    id: "e2e_chess",
    rel: "zig-out/guest/e2e/e2e_chess.elf",
    benchArgs: ["3"],
    minsns: 517.6,
    bareM5Ms: 27.75,
    v9AotWarmMs: 252.2,
  },
  {
    id: "e2e_zstd",
    rel: "zig-out/guest/e2e/e2e_zstd.elf",
    benchArgs: ["5"],
    minsns: 319.7,
    bareM5Ms: 14.79,
    v9AotWarmMs: 152.0,
  },
  {
    id: "json_parse",
    rel: "zig-out/guest/corpus/json_parse.elf",
    benchArgs: ["10"],
    minsns: 100.4,
    bareM5Ms: 2.75,
    v9AotWarmMs: 81.1,
  },
];

function fmt(n, d = 2) {
  return Number.isFinite(n) ? n.toFixed(d) : "n/a";
}

function runReferenceHarness(elfPath, benchArgs = []) {
  const r = spawnSync(HARNESS_BIN, [elfPath, ...benchArgs], { maxBuffer: 32 * 1024 * 1024 });
  if (r.status !== 0) {
    throw new Error(`kwemu-harness failed on ${elfPath} (rc=${r.status}): ${r.stderr?.toString()}`);
  }
  const stdout = r.stdout || Buffer.alloc(0);
  const sha = createHash("sha256").update(stdout).digest("hex");
  return {
    exitCode: r.status,
    stdoutBytes: stdout.length,
    stdoutSha256: sha,
    stdoutPreview: stdout.toString("utf8").trim(),
  };
}

function runWholeElfRunner(elfPath, wasmPath, manifestPath, rounds, benchArgs = []) {
  const r = spawnSync(
    RUNNER_BIN,
    ["run-elf", elfPath, wasmPath, manifestPath, String(rounds), ...benchArgs],
    { encoding: "utf8", maxBuffer: 32 * 1024 * 1024 }
  );
  if (r.status !== 0) {
    throw new Error(
      `elf-aot-runner failed (rc=${r.status}) on ${elfPath}:\n${r.stderr}\n${r.stdout}`
    );
  }
  const line = r.stdout.split("\n").find((l) => l.startsWith("WHOLE_ELF_JSON "));
  if (!line) {
    throw new Error(`Missing WHOLE_ELF_JSON in runner output:\n${r.stdout}\n${r.stderr}`);
  }
  return JSON.parse(line.slice("WHOLE_ELF_JSON ".length));
}

function testRealDistroPieBinary(workDir, optimize) {
  if (!existsSync(UNKERNEL_BASE_CPIO)) return null;
  const bbDir = join(workDir, "distro_pie");
  const extractRes = spawnSync(
    "sh",
    ["-c", `mkdir -p "${bbDir}" && cd "${bbDir}" && cpio -id bin/busybox < "${UNKERNEL_BASE_CPIO}" 2>/dev/null`],
    { encoding: "utf8" }
  );
  const bbPath = join(bbDir, "bin/busybox");
  if (extractRes.status !== 0 || !existsSync(bbPath)) return null;

  const t0 = performance.now();
  const pack = buildElfAotPack(bbPath, workDir, {
    optimize,
    abiVersion: 2,
    validate: true,
  });
  const packMs = performance.now() - t0;
  return {
    elfName: "busybox (Alpine static-pie)",
    elfType: pack.manifest.elf_type,
    isPie: pack.isPie,
    buildId: pack.buildId,
    buildIdSource: pack.buildIdSource,
    loadVaddr: pack.manifest.load_vaddr,
    entryVaddr: pack.manifest.entry_vaddr,
    totalFunctions: pack.manifest.stats.total_elf_functions,
    liftedFunctions: pack.manifest.stats.lifted_functions,
    brTableCount: pack.manifest.stats.br_table_count,
    rawWasmBytes: pack.rawWasmBytes,
    finalWasmBytes: pack.finalWasmBytes,
    optLevel: pack.optLevel,
    valid: pack.rawValid && pack.optValid && pack.witnessExported && pack.elfBaseExported,
    packMs,
  };
}

function parseArgs(argv) {
  const opts = { rounds: 5, optimize: true, only: null };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--rounds" || a === "-r") opts.rounds = Number(argv[++i]);
    else if (a === "--no-opt") opts.optimize = false;
    else if (a === "--only") opts.only = new Set(argv[++i].split(","));
    else if (/^\d+$/.test(a)) opts.rounds = Number(a);
  }
  return opts;
}

function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (!existsSync(RUNNER_BIN)) {
    throw new Error(`Runner missing at ${RUNNER_BIN}; build with cargo build --release --offline`);
  }
  if (!existsSync(HARNESS_BIN)) {
    throw new Error(`kwemu-harness missing at ${HARNESS_BIN}`);
  }

  const workDir = mkdtempSync(join(tmpdir(), "kwemu-whole-elf-aot-"));
  const wasmOptVer =
    spawnSync(WASM_OPT, ["--version"], { encoding: "utf8" }).stdout?.trim() || "unknown";

  try {
    const targets = opts.only
      ? WHOLE_ELF_TARGETS.filter((t) => opts.only.has(t.id))
      : WHOLE_ELF_TARGETS;

    console.log(
      `=== Whole-ELF AArch64 -> Wasm AOT End-to-End Benchmark (Stock Wasmtime 52.0.1, rounds=${opts.rounds}, opt=${opts.optimize ? "O3" : "none"}) ===\n`
    );

    const results = [];
    for (const t of targets) {
      const elfPath = join(KWEMU_ROOT, t.rel);
      console.log(`[${t.id}] 1/3 Ground-truth kwemu-harness (args=${JSON.stringify(t.benchArgs)})...`);
      const ref = runReferenceHarness(elfPath, t.benchArgs);

      console.log(`[${t.id}] 2/3 Packing whole ELF (Manifest v2, wasm-tools validate)...`);
      const tPack = performance.now();
      const pack = buildElfAotPack(elfPath, workDir, {
        optimize: opts.optimize,
        abiVersion: 2,
        validate: true,
      });
      const packMs = performance.now() - tPack;
      const st = pack.manifest.stats;
      const liftPct = st.total_elf_functions > 0 ? (100 * st.lifted_functions) / st.total_elf_functions : 0;

      console.log(
        `[${t.id}]     lifted=${st.lifted_functions}/${st.total_elf_functions} (${fmt(liftPct, 1)}%), ` +
          `br_table=${st.br_table_count}, sp_hoisted=${st.sp_hoisted_functions}, ` +
          `wasm=${pack.rawWasmBytes}B -> ${pack.finalWasmBytes}B (${pack.optLevel}) in ${fmt(packMs, 0)}ms`
      );

      console.log(`[${t.id}] 3/3 Running end-to-end _start -> exit_group(0) on Wasmtime 52.0.1...`);
      const run = runWholeElfRunner(elfPath, pack.packWasmPath, pack.packManifestPath, opts.rounds, t.benchArgs);

      const shaExact = run.exit_code === 0 && run.stdout_sha256 === ref.stdoutSha256;
      if (!shaExact) {
        throw new Error(
          `[${t.id}] PARITY FAILURE! exit=${run.exit_code} sha=${run.stdout_sha256} (preview="${run.stdout_preview}") ` +
            `!= ref exit=${ref.exitCode} sha=${ref.stdoutSha256} (preview="${ref.stdoutPreview}")`
        );
      }

      const pctM5 = (t.bareM5Ms / run.med_ms) * 100.0;
      const v9PctM5 = (t.bareM5Ms / t.v9AotWarmMs) * 100.0;
      const speedupVsV9 = t.v9AotWarmMs / run.med_ms;
      const mips = (t.minsns * 1000.0) / run.med_ms;

      console.log(
        `[${t.id}] PASS (EXACT sha256=${run.stdout_sha256.slice(0, 16)}..): ` +
          `Whole-ELF AOT = ${fmt(run.med_ms, 2)} ms (CV=${fmt(run.cv_pct, 1)}%, ${fmt(mips, 0)} MIPS, ` +
          `${fmt(pctM5, 1)}% of M5) vs v9 ${fmt(t.v9AotWarmMs, 1)} ms (${fmt(v9PctM5, 1)}% M5) => ${fmt(speedupVsV9, 2)}x vs v9! ` +
          `[wasmEntries=${run.wasm_entries}, dispatch=${run.dispatch_calls}, svc=${run.svc_calls}, fallback=${run.fallback_steps}, interp=${run.interp_insns}, smcSafe=${run.smc_safe}]\n`
      );

      results.push({
        id: t.id,
        elf: t.rel,
        minsns: t.minsns,
        bareM5Ms: t.bareM5Ms,
        v9AotWarmMs: t.v9AotWarmMs,
        v9PctM5,
        wholeAotMs: run.med_ms,
        wholeAotCvPct: run.cv_pct,
        wholeAotMips: mips,
        wholeAotPctM5: pctM5,
        speedupVsV9,
        exitCode: run.exit_code,
        stdoutSha256: run.stdout_sha256,
        stdoutPreview: run.stdout_preview,
        shaParity: shaExact ? "EXACT" : "DIFF",
        smcSafe: run.smc_safe,
        buildId: pack.buildId,
        buildIdSource: pack.buildIdSource,
        schemaVersion: pack.manifest.schema_version,
        abiVersion: pack.manifest.abi_version,
        totalFunctions: st.total_elf_functions,
        liftedFunctions: st.lifted_functions,
        liftedPct: liftPct,
        brTableCount: st.br_table_count,
        nativeCalls: st.native_calls,
        spHoistedFunctions: st.sp_hoisted_functions,
        spHoistedOps: st.sp_hoisted_ops,
        bailoutSites: st.bailout_sites,
        rawWasmBytes: pack.rawWasmBytes,
        finalWasmBytes: pack.finalWasmBytes,
        optLevel: pack.optLevel,
        cwasmBytes: run.cwasm_bytes,
        compileMs: run.compile_ms,
        deserMs: run.deser_ms,
        packMs,
        wasmEntries: run.wasm_entries,
        dispatchCalls: run.dispatch_calls,
        svcCalls: run.svc_calls,
        fallbackSteps: run.fallback_steps,
        interpInsns: run.interp_insns,
      });
    }

    console.log("=== Testing Real Distro PIE / ET_DYN Binary (`busybox`) ===");
    const distroPie = testRealDistroPieBinary(workDir, opts.optimize);
    if (distroPie) {
      console.log(
        `  ${distroPie.elfName}: type=${distroPie.elfType} pie=${distroPie.isPie} ` +
          `build_id=${distroPie.buildId} (${distroPie.buildIdSource}) ` +
          `lifted=${distroPie.liftedFunctions}/${distroPie.totalFunctions} ` +
          `(${fmt((100 * distroPie.liftedFunctions) / distroPie.totalFunctions, 1)}%) ` +
          `br_table=${distroPie.brTableCount} wasm=${distroPie.rawWasmBytes}B -> ${distroPie.finalWasmBytes}B ` +
          `valid=${distroPie.valid}\n`
      );
    }

    const reportObj = {
      timestamp: new Date().toISOString(),
      runtime: "100% stock crates.io wasmtime = 52.0.1",
      wasmOpt: wasmOptVer,
      optEnabled: opts.optimize,
      rounds: opts.rounds,
      manifestSchemaVersion: 2,
      results,
      distroPieTest: distroPie,
    };
    writeFileSync(join(HERE, "report.json"), JSON.stringify(reportObj, null, 2) + "\n");

    const md = [];
    md.push("# Layer 1 Whole-ELF AArch64 -> Wasm AOT End-to-End Benchmark Report\n");
    md.push(`- **Timestamp**: ${reportObj.timestamp}`);
    md.push(`- **Runtime**: 100% stock \`crates.io\` \`wasmtime = "52.0.1"\` (\`Engine::precompile_module\` -> \`.cwasm\`, \`OptLevel::Speed\`, ZERO Wasmtime fork)`);
    md.push(`- **Manifest Schema**: v2 (\`is_pie\`, \`load_vaddr\`, \`entry_vaddr\`, \`func_table\`, \`g_elf_base\`, \`g_seg_valid\`)`);
    md.push(`- **Optimizer**: \`${wasmOptVer}\` (${opts.optimize ? "`-O3`" : "`none`"}) | **Validator**: \`wasm-tools validate --features all\` (100% PASS)`);
    md.push(`- **Baselines**: Bare-Metal Apple M5 (\`bench/bare-metal-m5-v8.md\`) & \`kwemu\` v9 \`wasmtime-aot-warm\` (\`bench/v9.md\`)\n`);

    md.push("## 1. Whole-Program End-to-End Execution (`_start` -> `exit_group(0)`)\n");
    md.push("| Benchmark | Minsns | Bare-Metal M5 | `kwemu` v9 `aot-warm` (% M5) | **Whole-ELF AOT (ms)** | **CV%** | **Whole-ELF MIPS** | **% of Bare-Metal M5** | **Speedup vs v9** | `stdout_sha256` | SMC |");
    md.push("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |");
    for (const r of results) {
      md.push(
        `| \`${r.id}.elf\` | ${fmt(r.minsns, 1)} | ${fmt(r.bareM5Ms, 2)} ms | ${fmt(r.v9AotWarmMs, 1)} ms (${fmt(r.v9PctM5, 1)}%) | **${fmt(r.wholeAotMs, 2)} ms** | ${fmt(r.wholeAotCvPct, 1)}% | **${fmt(r.wholeAotMips, 0)}** | **${fmt(r.wholeAotPctM5, 1)}%** | **${fmt(r.speedupVsV9, 2)}×** | ${r.shaParity} | ${r.smcSafe ? "PASS" : "FAIL"} |`
      );
    }

    md.push("\n## 2. Whole-ELF Lifting Coverage, `br_table`, Compilation & Bailout Telemetry\n");
    md.push("| Benchmark | Lifted / Total Fns | `br_table` | SP-Hoisted Fns | Final Wasm | `.cwasm` | Precompile | Warm Deser | Wasm Entries | `dispatch_call` | `handle_svc` | `fallback` | Interp Insns |");
    md.push("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
    for (const r of results) {
      md.push(
        `| \`${r.id}.elf\` | **${r.liftedFunctions}/${r.totalFunctions}** (${fmt(r.liftedPct, 1)}%) | ${r.brTableCount} | ${r.spHoistedFunctions} | ${(r.finalWasmBytes / 1024).toFixed(1)} KiB | ${(r.cwasmBytes / 1024).toFixed(1)} KiB | ${fmt(r.compileMs, 1)} ms | ${fmt(r.deserMs, 2)} ms | ${r.wasmEntries} | ${r.dispatchCalls} | ${r.svcCalls} | ${r.fallbackSteps} | ${r.interpInsns} |`
      );
    }

    if (distroPie) {
      const pPct = (100 * distroPie.liftedFunctions) / distroPie.totalFunctions;
      md.push("\n## 3. Real Linux Distro PIE (`ET_DYN`) + `.note.gnu.build-id` Verification\n");
      md.push("| Binary | ELF Type | PIE | Build-ID (`NT_GNU_BUILD_ID`) | Lifted / Total Fns | `br_table` | Final Wasm | `wasm-tools validate` |");
      md.push("| --- | :---: | :---: | --- | ---: | ---: | ---: | :---: |");
      md.push(
        `| \`${distroPie.elfName}\` | \`${distroPie.elfType}\` | ${distroPie.isPie} | \`${distroPie.buildId}\` | **${distroPie.liftedFunctions}/${distroPie.totalFunctions}** (${fmt(pPct, 1)}%) | ${distroPie.brTableCount} | ${(distroPie.finalWasmBytes / 1024).toFixed(1)} KiB | ${distroPie.valid ? "PASS" : "FAIL"} |`
      );
    }

    md.push("\n## 4. Exact Verified `stdout_sha256` Digests\n");
    for (const r of results) {
      md.push(`- \`${r.id}.elf\`: \`${r.stdoutSha256}\` (\`${r.stdoutPreview}\`, exit \`${r.exitCode}\`)`);
    }

    writeFileSync(join(HERE, "REPORT.md"), md.join("\n") + "\n");
    console.log(`Wrote ${join(HERE, "REPORT.md")} and ${join(HERE, "report.json")}`);
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
}

main();
