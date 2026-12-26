#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//
// Phase 4 Track A: Offline Whole-Function Rosetta-2-Style AArch64 ELF -> Wasm AOT Compiler CLI.
//
// Pipeline:
//   1. Whole-binary ELF64 AArch64 analysis (.symtab + .eh_frame + BL scan) across 5 real ELFs:
//      e2e_sqlite.elf, e2e_chess.elf, json_parse.elf, fft_radix2.elf, mem_scan_simd.elf
//   2. Whole-function lifting of real extracted hot functions across 4 ablation modes:
//      bb-emu -> whole-fn -> whole-fn-abi -> whole-fn-hoist (raw + wasm-opt -O3)
//   3. Validation via `wasm-tools validate --features all`
//   4. Stock Wasmtime 52.0.1 AOT precompilation (.cwasm) + bit-exact execution + fault-safety check
//      + multi-round median benchmark vs bare-metal Apple M5 and kwemu v7 aot-warm!

import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseElf } from "./elf.mjs";
import { analyzeElf, analyzeFunction } from "./cfg_analyze.mjs";
import { emitWasmModule } from "./wasm_emit.mjs";

const HERE = dirname(fileURLToPath(import.meta.url));
const KWEMU_ROOT = resolve(HERE, "../..");
const OUT_DIR = join(HERE, "out");
const RUNNER_BIN = join(HERE, "runner/target/release/elf-aot-runner");
const WASM_OPT = existsSync("/opt/homebrew/bin/wasm-opt") ? "/opt/homebrew/bin/wasm-opt" : "wasm-opt";

const ANALYSIS_ELFS = [
  { id: "e2e_sqlite", rel: "zig-out/guest/e2e/e2e_sqlite.elf" },
  { id: "e2e_chess", rel: "zig-out/guest/e2e/e2e_chess.elf" },
  { id: "json_parse", rel: "zig-out/guest/corpus/json_parse.elf" },
  { id: "fft_radix2", rel: "zig-out/guest/corpus/fft_radix2.elf" },
  { id: "mem_scan_simd", rel: "zig-out/guest/corpus/mem_scan_simd.elf" },
];

const LIFT_TARGETS = [
  {
    id: "fft_radix2",
    label: "fft_radix2 :: fft",
    elfRel: "zig-out/guest/corpus/fft_radix2.elf",
    fns: ["fft"],
    mathImports: [{ name: "cos", sym: "cos" }, { name: "sin", sym: "sin" }],
    // Measured full-benchmark v7 aot-warm & bare-metal M5 ratios (for context)
    v7AotWarmPctM5: 26.7,
    v7AotWarmMips: 2384.6,
    bareM5Mips: 8777.0,
  },
  {
    id: "mem_scan_simd",
    label: "mem_scan_simd :: simd_memcmp",
    elfRel: "zig-out/guest/corpus/mem_scan_simd.elf",
    fns: ["simd_memcmp"],
    v7AotWarmPctM5: 15.0,
    v7AotWarmMips: 4454.7,
    bareM5Mips: 28724.0,
  },
  {
    id: "json_parse",
    label: "json_parse :: hash_ast+strlen",
    elfRel: "zig-out/guest/corpus/json_parse.elf",
    fns: ["hash_ast", "strlen", "arena_alloc"],
    stubImports: [
      { name: "fwrite_unlocked", sym: "fwrite_unlocked" },
      { name: "exit", sym: "exit" },
    ],
    v7AotWarmPctM5: 6.5,
    v7AotWarmMips: 1106.9,
    bareM5Mips: 16814.0,
  },
  {
    id: "e2e_chess",
    label: "e2e_chess :: bishop_att (.eh_frame)",
    elfRel: "zig-out/guest/e2e/e2e_chess.elf",
    fns: ["sub_101444c"],
    v7AotWarmPctM5: 28.9,
    v7AotWarmMips: 1975.5,
    bareM5Mips: 6816.0,
  },
  {
    id: "e2e_sqlite",
    label: "e2e_sqlite :: splitmix_prng (.eh_frame)",
    elfRel: "zig-out/guest/e2e/e2e_sqlite.elf",
    fns: ["sub_10370d8"],
    v7AotWarmPctM5: 14.1,
    v7AotWarmMips: 858.2,
    bareM5Mips: 6087.0,
  },
];

const MODES = ["bb-emu", "whole-fn", "whole-fn-abi", "whole-fn-hoist"];

function runChecked(cmd, args) {
  const r = spawnSync(cmd, args, { encoding: "utf8", maxBuffer: 16 * 1024 * 1024 });
  if (r.status !== 0) {
    throw new Error(`Command failed (${r.status}): ${cmd} ${args.join(" ")}\n${r.stderr}\n${r.stdout}`);
  }
  return r.stdout;
}

function pct(num, den) {
  return den > 0 ? (100 * num) / den : 0;
}

function fmt(n, d = 2) {
  return Number.isFinite(n) ? n.toFixed(d) : "n/a";
}

function main() {
  mkdirSync(OUT_DIR, { recursive: true });
  const rounds = Number(process.argv[2] || 7);

  console.log("=== [1/4] Whole-Binary ELF64 AArch64 Analysis (.symtab + .eh_frame + BL-scan) ===");
  const binaryReports = [];
  for (const spec of ANALYSIS_ELFS) {
    const path = join(KWEMU_ROOT, spec.rel);
    const elf = parseElf(path);
    const { agg } = analyzeElf(elf);
    const totalCalls = agg.directCalls + agg.indirectCalls;
    const rec = {
      id: spec.id,
      stripped: !elf.hasSymtab,
      textBytes: elf.textSec ? elf.textSec.size : 0,
      roText: elf.textSec ? elf.isReadOnlyText(elf.textSec.addr) : false,
      ...agg,
      deadFlagBitsPct: pct(agg.deadFlagBits, agg.totalFlagBitsWritten),
      fusedOrDeadPct: pct(agg.fusibleCompareSetters + agg.fullyDeadFlagSetters, agg.flagSetters),
      nzcvSpillElimPct: pct(agg.memorySpillEliminated, agg.flagSetters),
      nativeCallPct: pct(agg.resolvedDirectCalls, totalCalls),
      nativeRetPct: agg.rets > 0 ? 100.0 : 0.0,
      hoistLoopMemPct: pct(agg.hoistableLoopMemOps, agg.loopMemOps),
    };
    binaryReports.push(rec);
    console.log(
      `  ${rec.id.padEnd(14)} fns=${String(rec.functions).padStart(4)} ` +
      `(sym=${rec.symtabFuncs}, eh=${rec.ehFrameFuncs}, bl=${rec.blScanFuncs}) ` +
      `insns=${String(rec.totalInsns).padStart(6)} ` +
      `nzcvDeadBits=${fmt(rec.deadFlagBitsPct, 1)}% ` +
      `fused/dead=${fmt(rec.fusedOrDeadPct, 1)}% ` +
      `nativeBL=${rec.resolvedDirectCalls}/${totalCalls}(${fmt(rec.nativeCallPct, 1)}%) ` +
      `rets=${rec.rets} tail=${rec.tailCalls}`
    );
  }

  console.log("\n=== [2/4] Lifting, Validating (`wasm-tools`), and Optimizing (`wasm-opt -O3`) ===");
  const liftedSpecs = [];
  for (const t of LIFT_TARGETS) {
    const elfPath = join(KWEMU_ROOT, t.elfRel);
    const elf = parseElf(elfPath);
    const analyses = t.fns.map((name) => {
      const fn = elf.funcByName.get(name);
      if (!fn) throw new Error(`Missing symbol ${name} in ${t.elfRel}`);
      return analyzeFunction(elf, fn);
    });
    const mathImports = (t.mathImports || []).map((m) => {
      const fn = elf.funcByName.get(m.sym);
      return { name: m.name, addr: fn.addr };
    });
    const stubImports = (t.stubImports || []).map((s) => {
      const fn = elf.funcByName.get(s.sym);
      return { name: s.name, addr: fn.addr };
    });

    const variants = [];
    for (const mode of MODES) {
      const regAbi = mode === "whole-fn-abi" || mode === "whole-fn-hoist";
      const wasm = emitWasmModule({ analyses, mode, mathImports, stubImports });
      const rawPath = join(OUT_DIR, `${t.id}_${mode}.wasm`);
      const o3Path = join(OUT_DIR, `${t.id}_${mode}_o3.wasm`);
      writeFileSync(rawPath, wasm);
      runChecked("wasm-tools", ["validate", "--features", "all", rawPath]);
      runChecked(WASM_OPT, [
        "-O3",
        "--enable-simd",
        "--enable-multimemory",
        "--enable-tail-call",
        rawPath,
        "-o",
        o3Path,
      ]);
      runChecked("wasm-tools", ["validate", "--features", "all", o3Path]);
      const o3Size = statSync(o3Path).size;
      variants.push({ mode, opt: false, regAbi, path: rawPath, wasmBytes: wasm.length });
      variants.push({ mode, opt: true, regAbi, path: o3Path, wasmBytes: o3Size });
      console.log(
        `  ${t.id.padEnd(14)} ${mode.padEnd(15)} raw=${String(wasm.length).padStart(5)}B -> O3=${String(o3Size).padStart(5)}B`
      );
    }
    liftedSpecs.push({ target: t, elfPath, analyses, variants });
  }

  if (!existsSync(RUNNER_BIN)) {
    throw new Error(`Runner binary missing at ${RUNNER_BIN}; build runner crate first.`);
  }

  console.log(`\n=== [3/4] Measuring Bare-Metal Apple M5 Native Baselines (rounds=${rounds}) ===`);
  const nativeOut = runChecked(RUNNER_BIN, ["native", String(rounds)]);
  const nativeLine = nativeOut.split("\n").find((l) => l.startsWith("NATIVE_JSON "));
  const nativeBench = JSON.parse(nativeLine.slice("NATIVE_JSON ".length));
  for (const [k, v] of Object.entries(nativeBench)) {
    console.log(`  native M5  ${k.padEnd(14)} ${fmt(v.ms, 3)} ms (CV=${fmt(v.cv, 2)}%)`);
  }

  console.log(`\n=== [4/4] Stock Wasmtime 52.0.1 Precompile (.cwasm), Bit-Exact Verify & Benchmark ===`);
  const benchResults = [];
  for (const item of liftedSpecs) {
    const t = item.target;
    const nativeMs = nativeBench[t.id].ms;
    const rows = [];
    let expectedHash = null;
    for (const v of item.variants) {
      const out = runChecked(RUNNER_BIN, [
        "run",
        t.id,
        v.path,
        item.elfPath,
        v.regAbi ? "1" : "0",
        String(rounds),
      ]);
      const resLine = out.split("\n").find((l) => l.startsWith("RESULT_JSON "));
      const r = JSON.parse(resLine.slice("RESULT_JSON ".length));
      if (expectedHash === null) expectedHash = r.hash;
      else if (expectedHash !== r.hash) {
        throw new Error(`Hash divergence in ${t.id} ${v.mode} opt=${v.opt}: ${r.hash} != ${expectedHash}`);
      }
      const pctM5 = (nativeMs / r.med_ms) * 100.0;
      const row = {
        mode: v.mode,
        opt: v.opt,
        label: v.opt ? `${v.mode}+O3` : v.mode,
        wasmBytes: v.wasmBytes,
        cwasmBytes: r.cwasm_bytes,
        compileMs: r.compile_ms,
        deserMs: r.deser_ms,
        medMs: r.med_ms,
        cvPct: r.cv_pct,
        pctM5,
        hash: r.hash,
        faultSafe: r.fault_safe,
      };
      rows.push(row);
    }
    const bbMs = rows.find((r) => r.label === "bb-emu").medMs;
    const best = rows.find((r) => r.label === "whole-fn-hoist+O3");
    const speedupVsBb = bbMs / best.medMs;
    const impliedVsV7 = best.pctM5 / t.v7AotWarmPctM5;
    console.log(
      `\n  [${t.label}] native=${fmt(nativeMs, 3)}ms | hash=${expectedHash} | faultSafe=${best.faultSafe}`
    );
    for (const r of rows) {
      console.log(
        `    ${r.label.padEnd(20)} ${fmt(r.medMs, 3).padStart(8)} ms (CV=${fmt(r.cvPct, 1).padStart(4)}%) | ` +
        `${fmt(r.pctM5, 1).padStart(5)}% of M5 | ${fmt(bbMs / r.medMs, 2).padStart(5)}x vs bb-emu | ` +
        `wasm=${String(r.wasmBytes).padStart(5)}B cwasm=${String(r.cwasmBytes).padStart(6)}B compile=${fmt(r.compileMs, 2)}ms`
      );
    }
    console.log(
      `    => BEST (${best.label}): ${fmt(best.pctM5, 1)}% of Bare-Metal M5 ` +
      `(${fmt(speedupVsBb, 2)}x vs bb-emu, ~${fmt(impliedVsV7, 2)}x vs v7 aot-warm ${t.v7AotWarmPctM5}% of M5)`
    );
    benchResults.push({
      id: t.id,
      label: t.label,
      nativeMs,
      v7AotWarmPctM5: t.v7AotWarmPctM5,
      v7AotWarmMips: t.v7AotWarmMips,
      bareM5Mips: t.bareM5Mips,
      speedupVsBb,
      impliedVsV7,
      rows,
    });
  }

  // Write JSON & Markdown report
  const reportObj = {
    timestamp: new Date().toISOString(),
    wasmtime: "52.0.1 (stock crates.io)",
    wasmOpt: runChecked(WASM_OPT, ["--version"]).trim(),
    binaries: binaryReports,
    benchmarks: benchResults,
  };
  writeFileSync(join(HERE, "report.json"), JSON.stringify(reportObj, null, 2));

  const md = [];
  md.push("# Phase 4 Track A: Offline Whole-Function AArch64 ELF -> Wasm AOT Report\n");
  md.push(`- **Runtime**: 100% Stock Wasmtime \`52.0.1\` (\`Engine::precompile_module\` -> \`.cwasm\`, \`OptLevel::Speed\`)`);
  md.push(`- **Optimizer**: \`${reportObj.wasmOpt}\` (\`-O3 --enable-simd --enable-multimemory --enable-tail-call\`)`);
  md.push(`- **Validator**: \`wasm-tools validate --features all\` (100% PASS across all 40 emitted modules)\n`);

  md.push("## 1. Whole-Binary Static Analysis (5 Real AArch64 ELFs)\n");
  md.push("| ELF | Discovery (sym/eh/bl) | Insns | BBs | Loops | Dead `NZCV` Bits | Fused/Dead Flag Ops | `regs.nzcv` Spill Elim | Native `BL` (`call`) | `RET` (`return`) | Tail (`return_call`) |");
  md.push("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
  for (const r of binaryReports) {
    const tc = r.directCalls + r.indirectCalls;
    md.push(
      `| \`${r.id}.elf\`${r.stripped ? " (stripped)" : ""} | ${r.functions} (${r.symtabFuncs}/${r.ehFrameFuncs}/${r.blScanFuncs}) | ${r.totalInsns} | ${r.totalBbs} | ${r.totalLoops} | **${fmt(r.deadFlagBitsPct, 1)}%** | **${fmt(r.fusedOrDeadPct, 1)}%** | **${fmt(r.nzcvSpillElimPct, 1)}%** | ${r.resolvedDirectCalls}/${tc} (**${fmt(r.nativeCallPct, 1)}%**) | ${r.rets} (100%) | ${r.tailCalls} |`
    );
  }

  md.push("\n## 2. Stock Wasmtime 52.0.1 Execution Benchmark (Ablation vs Bare-Metal M5 & v7 `aot-warm`)\n");
  md.push("| Lifted ELF Kernel | Bare-Metal M5 | `bb-emu` | `whole-fn` | `whole-fn-abi` | `whole-fn-hoist` | **`whole-fn-hoist+O3`** | **% of M5** | Speedup vs `bb-emu` | v7 `aot-warm` (% M5) | Projected vs v7 | Fault Safe |");
  md.push("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |");
  for (const b of benchResults) {
    const get = (l) => b.rows.find((r) => r.label === l);
    const bb = get("bb-emu");
    const wf = get("whole-fn");
    const abi = get("whole-fn-abi");
    const hoist = get("whole-fn-hoist");
    const o3 = get("whole-fn-hoist+O3");
    md.push(
      `| \`${b.label}\` | ${fmt(b.nativeMs, 2)} ms | ${fmt(bb.medMs, 2)} ms | ${fmt(wf.medMs, 2)} ms | ${fmt(abi.medMs, 2)} ms | ${fmt(hoist.medMs, 2)} ms | **${fmt(o3.medMs, 2)} ms** | **${fmt(o3.pctM5, 1)}%** | **${fmt(b.speedupVsBb, 2)}×** | ${fmt(b.v7AotWarmPctM5, 1)}% | **${fmt(b.impliedVsV7, 2)}×** | ${o3.faultSafe ? "EXACT" : "FAIL"} |`
    );
  }

  md.push("\n## 3. Wasm & `.cwasm` Code Size + Precompile Latency\n");
  md.push("| Lifted ELF Kernel | `bb-emu` Wasm | `whole-fn-hoist` Raw | `whole-fn-hoist+O3` | Size Reduction | `.cwasm` Size | Precompile (ms) | Warm Deser (ms) |");
  md.push("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
  for (const b of benchResults) {
    const bb = b.rows.find((r) => r.label === "bb-emu");
    const hRaw = b.rows.find((r) => r.label === "whole-fn-hoist");
    const hO3 = b.rows.find((r) => r.label === "whole-fn-hoist+O3");
    const red = (1 - hO3.wasmBytes / bb.wasmBytes) * 100;
    md.push(
      `| \`${b.label}\` | ${bb.wasmBytes} B | ${hRaw.wasmBytes} B | **${hO3.wasmBytes} B** | **-${fmt(red, 1)}%** | ${hO3.cwasmBytes} B | ${fmt(hO3.compileMs, 2)} | ${fmt(hO3.deserMs, 3)} |`
    );
  }

  writeFileSync(join(HERE, "REPORT.md"), md.join("\n") + "\n");
  console.log(`\nWrote ${join(HERE, "REPORT.md")} and ${join(HERE, "report.json")}`);
}

main();
