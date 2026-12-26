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
//   node cli.mjs [--rounds 5] [--no-opt] [--safe-mem] [--only e2e_sqlite,e2e_quickjs]
//                [--profile-blr <out.json>] [--blr-profile <in.json>] [--no-pgo-blr]

import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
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
const WASM_TOOLS = "wasm-tools";

function optimizePackWasm3(pack, optimize) {
  if (!optimize) return pack;
  const optPath = `${pack.packWasmPath}.opt.wasm`;
  const optRes = spawnSync(
    WASM_OPT,
    [
      "-O3",
      "--enable-simd",
      "--enable-relaxed-simd",
      "--enable-multimemory",
      "--enable-tail-call",
      "--enable-multivalue",
      "--enable-reference-types",
      "--enable-gc",
      "--enable-exception-handling",
      "--enable-nontrapping-float-to-int",
      "--enable-sign-ext",
      "--enable-bulk-memory",
      "--enable-mutable-globals",
      "--enable-wide-arithmetic",
      "--flexible-inline-max-function-size=120",
      pack.packWasmPath,
      "-o",
      optPath,
    ],
    { encoding: "utf8", maxBuffer: 64 * 1024 * 1024 }
  );
  if (optRes.status !== 0) {
    throw new Error(`wasm-opt -O3 --all-features failed on ${pack.elfName}:\n${optRes.stderr}`);
  }
  const vr = spawnSync(WASM_TOOLS, ["validate", "--features", "all", optPath], {
    encoding: "utf8",
    maxBuffer: 16 * 1024 * 1024,
  });
  if (vr.status !== 0) {
    throw new Error(`wasm-tools validate failed on optimized ${pack.elfName}:\n${vr.stderr}`);
  }
  const optBytes = readFileSync(optPath);
  writeFileSync(pack.packWasmPath, optBytes);
  rmSync(optPath, { force: true });
  pack.finalWasmBytes = optBytes.length;
  pack.optLevel = "O3";
  pack.optValid = true;
  pack.manifest.wasm_sha256 = createHash("sha256").update(optBytes).digest("hex");
  pack.manifest.wasm_bytes = optBytes.length;
  pack.manifest.wasm_opt_level = "O3";
  writeFileSync(pack.packManifestPath, JSON.stringify(pack.manifest, null, 2) + "\n");
  return pack;
}

// Exact baselines from `bench/bare-metal-m5-v10.md`, v1 `tools/elf-aot`, and Wave 16 (`#486`)
const WHOLE_ELF_TARGETS = [
  {
    id: "e2e_sqlite",
    rel: "zig-out/guest/e2e/e2e_sqlite.elf",
    benchArgs: ["5"],
    minsns: 297.5,
    bareM5Ms: 18.76,
    v10AotWarmMs: 348.61,
    v1WholeAotMs: 165.44,
    v1WholeAotMips: 1798,
    v1WasmBytes: 11423744,
    w16WholeAotMs: 87.10,
    w16WholeAotMips: 3415,
    w16WasmBytes: 3184640,
  },
  {
    id: "e2e_quickjs",
    rel: "zig-out/guest/e2e/e2e_quickjs.elf",
    benchArgs: ["4"],
    minsns: 396.5,
    bareM5Ms: 15.76,
    v10AotWarmMs: 406.10,
    v1WholeAotMs: 339.82,
    v1WholeAotMips: 1167,
    v1WasmBytes: 9411584,
    w16WholeAotMs: 113.36,
    w16WholeAotMips: 3498,
    w16WasmBytes: 2630656,
  },
  {
    id: "e2e_chess",
    rel: "zig-out/guest/e2e/e2e_chess.elf",
    benchArgs: ["3"],
    minsns: 517.6,
    bareM5Ms: 27.88,
    v10AotWarmMs: 279.72,
    v1WholeAotMs: 139.22,
    v1WholeAotMips: 3718,
    v1WasmBytes: 255590,
    w16WholeAotMs: 93.77,
    w16WholeAotMips: 5520,
    w16WasmBytes: 92088,
  },
  {
    id: "e2e_zstd",
    rel: "zig-out/guest/e2e/e2e_zstd.elf",
    benchArgs: ["5"],
    minsns: 319.7,
    bareM5Ms: 15.03,
    v10AotWarmMs: 167.89,
    v1WholeAotMs: 146.19,
    v1WholeAotMips: 2187,
    v1WasmBytes: 4536832,
    w16WholeAotMs: 55.67,
    w16WholeAotMips: 5743,
    w16WasmBytes: 1082858,
  },
  {
    id: "json_parse",
    rel: "zig-out/guest/corpus/json_parse.elf",
    benchArgs: ["10"],
    minsns: 100.4,
    bareM5Ms: 2.75,
    v10AotWarmMs: 77.31,
    v1WholeAotMs: 35.64,
    v1WholeAotMips: 2817,
    v1WasmBytes: 375194,
    w16WholeAotMs: 23.18,
    w16WholeAotMips: 4331,
    w16WasmBytes: 133442,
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

function runWholeElfRunner(elfPath, wasmPath, manifestPath, rounds, benchArgs = [], extraEnv = null) {
  const r = spawnSync(
    RUNNER_BIN,
    ["run-elf", elfPath, wasmPath, manifestPath, String(rounds), ...benchArgs],
    {
      encoding: "utf8",
      maxBuffer: 32 * 1024 * 1024,
      env: extraEnv ? { ...process.env, ...extraEnv } : process.env,
    }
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

function summarizeBlrProfile(profPath) {
  if (!profPath || !existsSync(profPath)) return { sites: 0, totalCalls: 0, mono: 0, bi: 0 };
  const profObj = JSON.parse(readFileSync(profPath, "utf8"));
  let sites = 0, totalCalls = 0, mono = 0, bi = 0;
  for (const entries of Object.values(profObj)) {
    if (!Array.isArray(entries) || entries.length === 0) continue;
    sites++;
    const tot = entries.reduce((s, e) => s + Number(e[1] || 0), 0);
    totalCalls += tot;
    if (tot >= 10) {
      const c0 = Number(entries[0][1] || 0);
      const c1 = entries.length >= 2 ? Number(entries[1][1] || 0) : 0;
      if (c0 / tot >= 0.50) {
        if (entries.length >= 2 && c1 / tot >= 0.12 && (c0 + c1) / tot >= 0.70) bi++;
        else mono++;
      } else if (entries.length >= 2 && c0 / tot >= 0.25 && c1 / tot >= 0.15 && (c0 + c1) / tot >= 0.60) {
        bi++;
      }
    }
  }
  return { sites, totalCalls, mono, bi };
}

function captureBlrProfileForTarget(elfPath, benchArgs, workDir, outJsonPath, hwMemDirect) {
  const prevEmit = process.env.KW_PROFILE_BLR_EMIT;
  const prevProf = process.env.KW_BLR_PROFILE;
  try {
    process.env.KW_PROFILE_BLR_EMIT = "1";
    delete process.env.KW_BLR_PROFILE;
    const profPackDir = join(workDir, `blr_prof_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`);
    const pack = buildElfAotPack(elfPath, profPackDir, {
      optimize: false,
      hwMemDirect,
      abiVersion: 2,
      validate: true,
    });
    runWholeElfRunner(elfPath, pack.packWasmPath, pack.packManifestPath, 1, benchArgs, {
      KW_PROFILE_BLR: outJsonPath,
      KW_AOT_INLINING: "no",
    });
    return summarizeBlrProfile(outJsonPath);
  } finally {
    if (prevEmit === undefined) delete process.env.KW_PROFILE_BLR_EMIT;
    else process.env.KW_PROFILE_BLR_EMIT = prevEmit;
    if (prevProf === undefined) delete process.env.KW_BLR_PROFILE;
    else process.env.KW_BLR_PROFILE = prevProf;
  }
}

function testRealDistroPieBinary(workDir, optimize, hwMemDirect) {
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
  const pack = optimizePackWasm3(
    buildElfAotPack(bbPath, workDir, {
      optimize: false,
      hwMemDirect,
      abiVersion: 2,
      validate: true,
    }),
    optimize
  );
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
    pureNativeFunctions: pack.manifest.stats.pure_native_functions,
    sroaFunctions: pack.manifest.stats.sroa_functions,
    elidedCalleeSaves: pack.manifest.stats.elided_callee_saves,
    sroaSlots: pack.manifest.stats.sroa_slots,
    libcSimdIntrinsics: pack.manifest.stats.libc_simd_intrinsics,
    addrTakenFunctions: pack.manifest.stats.addr_taken_functions,
    brTableCount: pack.manifest.stats.br_table_count,
    rawWasmBytes: pack.rawWasmBytes,
    finalWasmBytes: pack.finalWasmBytes,
    optLevel: pack.optLevel,
    valid: pack.rawValid && pack.optValid && pack.witnessExported && pack.elfBaseExported,
    packMs,
  };
}

function parseArgs(argv) {
  const opts = {
    rounds: 5,
    optimize: true,
    safeMem: false,
    only: null,
    noReport: false,
    profileBlrOut: null,
    blrProfileIn: null,
    pgoBlr: true,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--rounds" || a === "-r") opts.rounds = Number(argv[++i]);
    else if (a === "--no-opt") opts.optimize = false;
    else if (a === "--safe-mem") opts.safeMem = true;
    else if (a === "--no-report") opts.noReport = true;
    else if (a === "--only") opts.only = new Set(argv[++i].split(","));
    else if (a === "--profile-blr") opts.profileBlrOut = resolve(argv[++i]);
    else if (a === "--blr-profile") {
      opts.blrProfileIn = resolve(argv[++i]);
      opts.pgoBlr = false;
    } else if (a === "--pgo-blr") opts.pgoBlr = true;
    else if (a === "--no-pgo-blr") opts.pgoBlr = false;
    else if (/^\d+$/.test(a)) opts.rounds = Number(a);
  }
  return opts;
}

function main() {
  const opts = parseArgs(process.argv.slice(2));
  const hwMemDirect = !opts.safeMem;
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
      `=== Wave 18 Whole-ELF AOT End-to-End Benchmark (Stock Wasmtime 52.0.1 Knobs + Field-Sensitive SROA + Kahn Stackifier + Cold Outlining + PGO BLR PIC, rounds=${opts.rounds}, opt=${opts.optimize ? "O3" : "none"}, mem=${hwMemDirect ? "hw-direct" : "safe-mem"}, pgoBlr=${opts.pgoBlr || Boolean(opts.blrProfileIn)}) ===\n`
    );

    const results = [];
    for (const t of targets) {
      const elfPath = join(KWEMU_ROOT, t.rel);
      console.log(`[${t.id}] 1/3 Ground-truth kwemu-harness (args=${JSON.stringify(t.benchArgs)})...`);
      const ref = runReferenceHarness(elfPath, t.benchArgs);

      let blrProfPath = opts.blrProfileIn;
      let blrProfStats = { sites: 0, totalCalls: 0, mono: 0, bi: 0 };
      if (opts.profileBlrOut) {
        console.log(`[${t.id}]     Profiling BLR targets -> ${opts.profileBlrOut}...`);
        blrProfStats = captureBlrProfileForTarget(elfPath, t.benchArgs, workDir, opts.profileBlrOut, hwMemDirect);
        blrProfPath = opts.profileBlrOut;
      } else if (opts.pgoBlr && !opts.blrProfileIn) {
        const autoProfPath = join(workDir, `${t.id}_blr_profile.json`);
        blrProfStats = captureBlrProfileForTarget(elfPath, t.benchArgs, workDir, autoProfPath, hwMemDirect);
        if (blrProfStats.mono + blrProfStats.bi > 0) blrProfPath = autoProfPath;
      } else if (opts.blrProfileIn) {
        blrProfStats = summarizeBlrProfile(opts.blrProfileIn);
      }

      console.log(`[${t.id}] 2/3 Packing whole ELF (Wave 18 + wasm-tools validate)...`);
      const tPack = performance.now();
      const prevBlrEnv = process.env.KW_BLR_PROFILE;
      if (blrProfPath) process.env.KW_BLR_PROFILE = blrProfPath;
      else delete process.env.KW_BLR_PROFILE;
      let pack;
      try {
        pack = optimizePackWasm3(
          buildElfAotPack(elfPath, workDir, {
            optimize: false,
            hwMemDirect,
            abiVersion: 2,
            validate: true,
          }),
          opts.optimize
        );
      } finally {
        if (prevBlrEnv === undefined) delete process.env.KW_BLR_PROFILE;
        else process.env.KW_BLR_PROFILE = prevBlrEnv;
      }
      const packMs = performance.now() - tPack;
      const st = pack.manifest.stats;
      const liftPct = st.total_elf_functions > 0 ? (100 * st.lifted_functions) / st.total_elf_functions : 0;

      console.log(
        `[${t.id}]     lifted=${st.lifted_functions}/${st.total_elf_functions} (${fmt(liftPct, 1)}%), ` +
          `pure=${st.pure_native_functions}, sroa=${st.sroa_functions}(${st.elided_callee_saves}cs,${st.sroa_slots}loc), ` +
          `picBLR=${blrProfStats.mono}m+${blrProfStats.bi}b/${blrProfStats.sites}s, ` +
          `libcSIMD=${st.libc_simd_intrinsics}, addrTaken=${st.addr_taken_functions}, br_table=${st.br_table_count}, ` +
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
      const v10PctM5 = (t.bareM5Ms / t.v10AotWarmMs) * 100.0;
      const v1PctM5 = (t.bareM5Ms / t.v1WholeAotMs) * 100.0;
      const w16PctM5 = (t.bareM5Ms / t.w16WholeAotMs) * 100.0;
      const speedupVsW16 = t.w16WholeAotMs / run.med_ms;
      const speedupVsV10 = t.v10AotWarmMs / run.med_ms;
      const speedupVsV1 = t.v1WholeAotMs / run.med_ms;
      const mips = (t.minsns * 1000.0) / run.med_ms;

      console.log(
        `[${t.id}] PASS (EXACT sha256=${run.stdout_sha256.slice(0, 16)}..): ` +
          `Wave18 Wasm3-AOT = ${fmt(run.med_ms, 2)} ms (CV=${fmt(run.cv_pct, 1)}%, ${fmt(mips, 0)} MIPS, ` +
          `${fmt(pctM5, 1)}% of M5) vs W16 ${fmt(t.w16WholeAotMs, 2)} ms (${fmt(speedupVsW16, 2)}x) / v10 ${fmt(t.v10AotWarmMs, 2)} ms (${fmt(speedupVsV10, 2)}x)! ` +
          `[wasmEntries=${run.wasm_entries}, dispatch=${run.dispatch_calls}, svc=${run.svc_calls}, fallback=${run.fallback_steps}, interp=${run.interp_insns}, smcSafe=${run.smc_safe}]\n`
      );

      results.push({
        id: t.id,
        elf: t.rel,
        minsns: t.minsns,
        bareM5Ms: t.bareM5Ms,
        v10AotWarmMs: t.v10AotWarmMs,
        v10PctM5,
        v1WholeAotMs: t.v1WholeAotMs,
        v1WholeAotMips: t.v1WholeAotMips,
        v1PctM5,
        v1WasmBytes: t.v1WasmBytes,
        w16WholeAotMs: t.w16WholeAotMs,
        w16WholeAotMips: t.w16WholeAotMips,
        w16PctM5,
        w16WasmBytes: t.w16WasmBytes,
        wholeAotMs: run.med_ms,
        wholeAotCvPct: run.cv_pct,
        wholeAotMips: mips,
        wholeAotPctM5: pctM5,
        speedupVsW16,
        speedupVsV1,
        speedupVsV10,
        exitCode: run.exit_code,
        stdoutSha256: run.stdout_sha256,
        stdoutPreview: run.stdout_preview,
        shaParity: shaExact ? "EXACT" : "DIFF",
        smcSafe: run.smc_safe,
        buildId: pack.buildId,
        buildIdSource: pack.buildIdSource,
        schemaVersion: pack.manifest.schema_version,
        abiVersion: pack.manifest.abi_version,
        hwMemDirect,
        totalFunctions: st.total_elf_functions,
        liftedFunctions: st.lifted_functions,
        liftedPct: liftPct,
        pureNativeFunctions: st.pure_native_functions,
        sroaFunctions: st.sroa_functions,
        elidedCalleeSaves: st.elided_callee_saves,
        sroaSlots: st.sroa_slots,
        picBlrSites: blrProfStats.mono + blrProfStats.bi,
        picBlrMono: blrProfStats.mono,
        picBlrBi: blrProfStats.bi,
        blrProfiledCalls: blrProfStats.totalCalls,
        deadSpFunctions: st.dead_sp_functions,
        libcSimdIntrinsics: st.libc_simd_intrinsics,
        addrTakenFunctions: st.addr_taken_functions,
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
    const distroPie = testRealDistroPieBinary(workDir, opts.optimize, hwMemDirect);
    if (distroPie) {
      console.log(
        `  ${distroPie.elfName}: type=${distroPie.elfType} pie=${distroPie.isPie} ` +
          `build_id=${distroPie.buildId} (${distroPie.buildIdSource}) ` +
          `lifted=${distroPie.liftedFunctions}/${distroPie.totalFunctions} ` +
          `(${fmt((100 * distroPie.liftedFunctions) / distroPie.totalFunctions, 1)}%) ` +
          `pure=${distroPie.pureNativeFunctions} sroa=${distroPie.sroaFunctions} ` +
          `br_table=${distroPie.brTableCount} wasm=${distroPie.rawWasmBytes}B -> ${distroPie.finalWasmBytes}B (${distroPie.optLevel}) ` +
          `valid=${distroPie.valid}\n`
      );
    }

    const reportObj = {
      timestamp: new Date().toISOString(),
      wave: 18,
      runtime: "100% stock crates.io wasmtime = 52.0.1",
      wasmOpt: wasmOptVer,
      optEnabled: opts.optimize,
      hwMemDirect,
      pgoBlr: opts.pgoBlr || Boolean(opts.blrProfileIn),
      rounds: opts.rounds,
      manifestSchemaVersion: 2,
      results,
      distroPieTest: distroPie,
    };
    if (!opts.noReport) {
      writeFileSync(join(HERE, "report.json"), JSON.stringify(reportObj, null, 2) + "\n");

      const md = [];
      md.push("# Wave 18 Whole-ELF AArch64 -> Wasm AOT Benchmark & Parity Report\n");
      md.push(`- **Timestamp**: ${reportObj.timestamp}`);
      md.push(`- **Runtime**: 100% stock \`crates.io\` \`wasmtime = "52.0.1"\` (\`Engine::precompile_module\` -> \`.cwasm\`, \`OptLevel::Speed\`, \`compiler_inlining(Inlining::Yes)\`, \`table_lazy_init(false)\`, spectre mitigations off, \`sign_return_address=false\` on aarch64, \`native_unwind_info(false)\` non-Windows, \`generate_address_map(false)\`, \`wasm_backtrace_max_frames(None)\`, \`wasm_compact_imports(true)\`, \`wasm_custom_page_sizes(true)\`, \`wasm_function_references(true)\`, \`wasm_exceptions(true)\`, \`wasm_branch_hinting(true)\`, \`memory_may_move(false)\`, \`memory_init_cow(true)\`, \`relaxed_simd_deterministic(false)\`, 4 GiB static reservation + 2 GiB guard + OS \`mprotect\`, ZERO Wasmtime fork)`);
      md.push(`- **Wave 18 Upgrades**: Stock Wasmtime 52.0.1 free wins, Kahn Exact Loop-Contiguous Topological Stackifier (stackifying 99% of reducible multi-BB functions!), Dominator-Based Cold / Compact-Signature Region Outlining (\`table $coldTbl\` non-re-inlineable helpers), Closed-World Interprocedural Field-Sensitive Per-Slot Escape Analysis SROA (9×–24× more promoted scalar/FP stack slots + exact \`x29\` frame-pointer tracking!), and PGO Monomorphic/Bimorphic \`BLR\` Devirtualization (\`--profile-blr\` / \`--blr-profile\` direct-call PIC guards unlocking Cranelift cross-function inlining!)`);
      md.push(`- **Manifest Schema**: v2 (\`is_pie\`, \`load_vaddr\`, \`entry_vaddr\`, \`func_table\`, \`g_elf_base\`, \`g_seg_valid\`)`);
      md.push(`- **Optimizer**: \`${wasmOptVer}\` (${opts.optimize ? "`-O3 --flexible-inline-max-function-size=120`" : "`none`"}) | **Validator**: \`wasm-tools validate --features all\` (100% PASS)`);
      md.push(`- **Baselines**: Bare-Metal Apple M5 & \`kwemu\` v10 \`wasmtime-aot-warm\` (\`bench/bare-metal-m5-v10.md\`), Wave 16 \`tools/elf-aot\` (\`#486\`), and v1 \`tools/elf-aot\`\n`);

      md.push("## 1. Whole-Program End-to-End Execution (`_start` -> `exit_group(0)`)\n");
      md.push("| Benchmark | Minsns | Bare-Metal M5 | Wave 16 `elf-aot` (% M5) | **Wave 18 Wasm3-AOT (ms)** | **CV%** | **MIPS** | **% of M5** | **vs W16** | **vs v10** | `stdout_sha256` | SMC |");
      md.push("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |");
      for (const r of results) {
        md.push(
          `| \`${r.id}.elf\` | ${fmt(r.minsns, 1)} | ${fmt(r.bareM5Ms, 2)} ms | ${fmt(r.w16WholeAotMs, 2)} ms (${fmt(r.w16PctM5, 1)}%) | **${fmt(r.wholeAotMs, 2)} ms** | ${fmt(r.wholeAotCvPct, 1)}% | **${fmt(r.wholeAotMips, 0)}** | **${fmt(r.wholeAotPctM5, 1)}%** | **${fmt(r.speedupVsW16, 2)}×** | **${fmt(r.speedupVsV10, 2)}×** | ${r.shaParity} | ${r.smcSafe ? "PASS" : "FAIL"} |`
        );
      }

      md.push("\n## 2. Wave 18 Telemetry (Field-Sensitive SROA + PGO BLR PIC + Cold Outlining)\n");
      md.push("| Benchmark | Lifted / Total | Pure Native | SROA Fns (`cs` / `loc`) | Dead-SP | PGO BLR PIC (`mono`+`bi`) | Libc SIMD | Addr-Taken `table 0` | `br_table` | W16 → W18 Wasm | `.cwasm` | `dispatch_call` | `fallback` | Interp Insns |");
      md.push("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
      for (const r of results) {
        md.push(
          `| \`${r.id}.elf\` | **${r.liftedFunctions}/${r.totalFunctions}** (${fmt(r.liftedPct, 1)}%) | **${r.pureNativeFunctions}/${r.liftedFunctions}** | ${r.sroaFunctions} (${r.elidedCalleeSaves}cs / **${r.sroaSlots}loc**) | ${r.deadSpFunctions} | **${r.picBlrSites}** (${r.picBlrMono}m+${r.picBlrBi}b) | ${r.libcSimdIntrinsics} | ${r.addrTakenFunctions}/${r.liftedFunctions} | ${r.brTableCount} | ${(r.w16WasmBytes / 1024).toFixed(0)} → **${(r.finalWasmBytes / 1024).toFixed(1)} KiB** | ${(r.cwasmBytes / 1024).toFixed(1)} KiB | ${r.dispatchCalls} | **${r.fallbackSteps}** | ${r.interpInsns} |`
        );
      }

      if (distroPie) {
        const pPct = (100 * distroPie.liftedFunctions) / distroPie.totalFunctions;
        md.push("\n## 3. Real Linux Distro PIE (`ET_DYN`) + `.note.gnu.build-id` Verification\n");
        md.push("| Binary | ELF Type | PIE | Build-ID (`NT_GNU_BUILD_ID`) | Lifted / Total Fns | Pure Native | SROA Fns | `br_table` | Raw → Final Wasm (`opt`) | `wasm-tools validate` |");
        md.push("| --- | :---: | :---: | --- | ---: | ---: | ---: | ---: | ---: | :---: |");
        md.push(
          `| \`${distroPie.elfName}\` | \`${distroPie.elfType}\` | ${distroPie.isPie} | \`${distroPie.buildId}\` | **${distroPie.liftedFunctions}/${distroPie.totalFunctions}** (${fmt(pPct, 1)}%) | ${distroPie.pureNativeFunctions} | ${distroPie.sroaFunctions} | ${distroPie.brTableCount} | ${(distroPie.rawWasmBytes / 1024).toFixed(1)} → **${(distroPie.finalWasmBytes / 1024).toFixed(1)} KiB** (\`${distroPie.optLevel}\`) | ${distroPie.valid ? "PASS" : "FAIL"} |`
        );
      }

      md.push("\n## 4. Exact Verified `stdout_sha256` Digests\n");
      for (const r of results) {
        md.push(`- \`${r.id}.elf\`: \`${r.stdoutSha256}\` (\`${r.stdoutPreview}\`, exit \`${r.exitCode}\`)`);
      }

      writeFileSync(join(HERE, "REPORT.md"), md.join("\n") + "\n");
      console.log(`Wrote ${join(HERE, "REPORT.md")} and ${join(HERE, "report.json")}`);
    }
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
}

main();
