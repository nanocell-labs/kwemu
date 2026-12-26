#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//
// Wave 17 Correctness Suite A (`kwemu`):
// Adversarial Differential Correctness Orchestrator + Wasm3/objdump Codegen Verifier.
//
// Compiles every guest in `test/w17-correctness/*.c` with:
//   zig cc -target aarch64-linux-musl -static -O2
// and differentially verifies exact `exit_code` + exact `stdout` (and exact fault
// address / access type on intentional MMU protection faults!) across:
//   - native-ref        (`kwemu-harness --ref` — AArch64 reference interpreter)
//   - native-lockstep   (`kwemu-harness --lockstep 1` — decoded-op vs ref lockstep)
//   - no-jit            (`kwemu-wasmtime run --jit-off`)
//   - hw-mmu            (`kwemu-wasmtime run --hw-mmu`)
//   - no-hw-mmu         (`kwemu-wasmtime run --no-hw-mmu`)
//   - super-aot         (`kwemu-wasmtime run --hw-mmu --super-aot --aot-cache <dir> --backend aot`)
//   - spec-zero-hwperm  (`kwemu-wasmtime run --hw-mmu --spec-zero-hwperm`)
//   - fast-fp           (`kwemu-wasmtime run --hw-mmu --fast-fp`, where applicable)
//   - elf-aot           (`tools/elf-aot/pack.mjs` + `elf-aot-runner run-elf`)
// Finally runs `test/w17-correctness/codegen-objdump-check.mjs` (WAT + ARM64 `.cwasm` objdump).

import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { runCodegenObjdumpChecks } from "./w17-correctness/codegen-objdump-check.mjs";

const HERE = dirname(fileURLToPath(import.meta.url));
const KWEMU_ROOT = resolve(HERE, "..");
const SRC_DIR = join(HERE, "w17-correctness");
const ZIG = process.env.ZIG ?? "/Users/bigorangeqwq/projects/nanocell-labs/unkernel/vendor/toolchain/zig/zig";
const HARNESS_BIN = join(KWEMU_ROOT, "zig-out/bin/kwemu-harness");
const WASMTIME_BIN = join(KWEMU_ROOT, "host/wasmtime/target/release/kwemu-wasmtime");
const PACK_MJS = join(KWEMU_ROOT, "tools/elf-aot/pack.mjs");
const ELF_AOT_RUNNER = join(KWEMU_ROOT, "tools/elf-aot/runner/target/release/elf-aot-runner");

function sha256(s) {
  return createHash("sha256").update(s).digest("hex");
}

function compileGuest(name, outDir) {
  const src = join(SRC_DIR, `${name}.c`);
  const elf = join(outDir, `${name}.elf`);
  const p = spawnSync(ZIG, ["cc", "-target", "aarch64-linux-musl", "-static", "-O2", "-Wall", "-Wextra", src, "-o", elf], {
    encoding: "utf8",
  });
  if (p.status !== 0) {
    throw new Error(`zig cc failed for ${name}:\n${p.stderr}`);
  }
  return elf;
}

function runCmd(bin, args, timeoutMs = 60_000) {
  const t0 = performance.now();
  const p = spawnSync(bin, args, { encoding: "utf8", timeout: timeoutMs, maxBuffer: 32 * 1024 * 1024 });
  const ms = performance.now() - t0;
  return {
    status: p.status ?? (p.signal ? 128 : -1),
    stdout: p.stdout ?? "",
    stderr: p.stderr ?? "",
    signal: p.signal ?? null,
    ms,
  };
}

function parseFaultInfo(stdout, stderr) {
  const expM = /EXPECT_FAULT mode=(\S+) lo=(0x[0-9a-f]+) hi=(0x[0-9a-f]+) write=(\d)/.exec(stdout);
  const fltM = /\[harness\] (?:protection fault \((\d+)\)|segfault) at (0x[0-9a-f]+)(?: \([^)]*\))? pc=(0x[0-9a-f]+)/.exec(stderr);
  return {
    expected: expM
      ? { mode: expM[1], lo: BigInt(expM[2]), hi: BigInt(expM[3]), write: Number(expM[4]) }
      : null,
    actual: fltM
      ? { access: fltM[1] !== undefined ? Number(fltM[1]) : null, va: BigInt(fltM[2]), pc: BigInt(fltM[3]) }
      : null,
    silentSuccess: stdout.includes("SILENT_SUCCESS_BUG"),
  };
}

function runElfAot(elfPath, guestArgs, packWorkDir, tag) {
  if (!existsSync(ELF_AOT_RUNNER)) {
    return { skipped: true, reason: "elf-aot-runner not built" };
  }
  const outDir = join(packWorkDir, `pack_${tag}`);
  const pk = runCmd("node", [PACK_MJS, "--out", outDir, "--no-opt", elfPath], 120_000);
  if (pk.status !== 0) {
    return { status: -1, stdout: "", stderr: `pack.mjs failed: ${pk.stderr.slice(0, 300)}`, ms: pk.ms };
  }
  const files = readdirSync(outDir);
  const wasmFile = files.find((f) => f.endsWith(".wasm"));
  const manFile = files.find((f) => f.endsWith(".manifest.json"));
  if (!wasmFile || !manFile) {
    return { status: -1, stdout: "", stderr: "pack.mjs produced no .wasm/.manifest.json", ms: pk.ms };
  }
  const rr = runCmd(ELF_AOT_RUNNER, ["run-elf", elfPath, join(outDir, wasmFile), join(outDir, manFile), "1", ...guestArgs], 60_000);
  const jm = /WHOLE_ELF_JSON (\{.*\})/.exec(rr.stdout);
  if (!jm) {
    return {
      status: rr.status,
      stdout: rr.stdout,
      stderr: rr.stderr,
      ms: rr.ms,
      rawFail: true,
    };
  }
  const info = JSON.parse(jm[1]);
  return {
    status: info.exit_code,
    stdoutSha256: info.stdout_sha256,
    stdoutPreview: info.stdout_preview,
    stdoutBytes: info.stdout_bytes,
    stderr: rr.stderr,
    ms: rr.ms,
    info,
  };
}

// ---- Test Definitions ----

const NORMAL_CASES = [
  {
    id: "mmu_4k_valid",
    guest: "mmu_4k_subpage",
    args: ["valid"],
    testFastFp: false,
    testElfAot: true,
    testLockstep: true,
  },
  {
    id: "sroa_tailcall_pic",
    guest: "sroa_tailcall_pic",
    args: [],
    testFastFp: true,
    testElfAot: true,
    testLockstep: false, // 500k mutual tail-call is ~5M insns; native-ref + lockstep on shorter or full?
  },
  {
    id: "rodata_only",
    guest: "rodata_smc_icache",
    args: ["rodata-only"],
    testFastFp: true,
    testElfAot: true,
    testLockstep: true,
  },
  {
    id: "rodata_smc_icache",
    guest: "rodata_smc_icache",
    args: [],
    testFastFp: true,
    testElfAot: true,
    testLockstep: true,
  },
  {
    id: "simd_alu_fp_atomic",
    guest: "simd_alu_fp_atomic",
    args: [],
    testFastFp: false, // tested with --fast-fp-mode below so strict fmin/fmax -0.0 doesn't mask real bugs
    testElfAot: true,
    testLockstep: true,
  },
  {
    id: "simd_alu_fp_atomic_fastfp",
    guest: "simd_alu_fp_atomic",
    args: ["--fast-fp-mode"],
    testFastFp: true,
    testElfAot: false,
    testLockstep: false,
  },
];

const MMU_FAULT_MODES = [
  "read_none",
  "write_ro",
  "straddle_none_u64",
  "straddle_none_ldp",
  "straddle_none_ldrq",
  "straddle_ro_u64",
  "straddle_ro_stp",
  "straddle_ro_strq",
  "hot_ro",
  "hot_none",
];

function main() {
  const workDir = mkdtempSync(join(tmpdir(), "kwemu-w17-correct-"));
  const superAotDir = join(workDir, "super_aot_cache");
  const packWorkDir = join(workDir, "elf_aot_packs");
  const elfs = {};
  const bugs = [];
  let totalChecks = 0;
  let passedChecks = 0;

  try {
    console.log("=== Compiling Wave 17 Correctness Guests (zig cc -target aarch64-linux-musl -static -O2) ===");
    for (const name of ["mmu_4k_subpage", "sroa_tailcall_pic", "rodata_smc_icache", "simd_alu_fp_atomic"]) {
      elfs[name] = compileGuest(name, workDir);
      console.log(`  compiled ${name}.elf`);
    }

    // ---- 1. Normal (Exit-0) Differential Matrix ----
    console.log("\n=== 1. Behavioral Differential Matrix (Normal Guests) ===");
    const normalModes = [
      { name: "no-jit", run: (elf, args) => runCmd(WASMTIME_BIN, ["run", "--jit-off", elf, ...args]) },
      { name: "hw-mmu", run: (elf, args) => runCmd(WASMTIME_BIN, ["run", "--hw-mmu", elf, ...args]) },
      { name: "no-hw-mmu", run: (elf, args) => runCmd(WASMTIME_BIN, ["run", "--no-hw-mmu", elf, ...args]) },
      {
        name: "super-aot",
        run: (elf, args) =>
          runCmd(WASMTIME_BIN, ["run", "--hw-mmu", "--super-aot", "--backend", "aot", "--aot-cache", superAotDir, elf, ...args]),
      },
      { name: "spec-zero-hwperm", run: (elf, args) => runCmd(WASMTIME_BIN, ["run", "--hw-mmu", "--spec-zero-hwperm", elf, ...args]) },
    ];

    const normalRows = [];
    for (const tc of NORMAL_CASES) {
      const elf = elfs[tc.guest];
      const ref = runCmd(HARNESS_BIN, ["--ref", elf, ...tc.args]);
      const refSha = sha256(ref.stdout);
      const row = { id: tc.id, refStatus: ref.status, refOut: ref.stdout.trim(), results: {} };

      if (ref.status !== 0) {
        bugs.push({ case: tc.id, mode: "native-ref", msg: `ref exited ${ref.status}: ${ref.stderr.trim()}` });
      }

      // Optional lockstep check
      if (tc.testLockstep) {
        totalChecks++;
        const ls = runCmd(HARNESS_BIN, ["--lockstep", "1", elf, ...tc.args]);
        const ok = ls.status === ref.status && ls.stdout === ref.stdout;
        row.results.lockstep = ok ? "PASS" : `FAIL(${ls.status})`;
        if (ok) passedChecks++;
        else bugs.push({ case: tc.id, mode: "lockstep", msg: `status=${ls.status} want=${ref.status} stderr=${ls.stderr.trim().slice(0, 200)}` });
      }

      for (const m of normalModes) {
        totalChecks++;
        const r = m.run(elf, tc.args);
        const ok = r.status === ref.status && r.stdout === ref.stdout;
        row.results[m.name] = ok ? "PASS" : `FAIL(${r.status})`;
        if (ok) passedChecks++;
        else {
          bugs.push({
            case: tc.id,
            mode: m.name,
            msg: `status=${r.status} (ref=${ref.status}) stdout=${JSON.stringify(r.stdout.trim())} (ref=${JSON.stringify(ref.stdout.trim())}) stderr=${r.stderr.trim().slice(0, 200)}`,
          });
        }
      }

      if (tc.testFastFp) {
        totalChecks++;
        const r = runCmd(WASMTIME_BIN, ["run", "--hw-mmu", "--fast-fp", elf, ...tc.args]);
        const ok = r.status === ref.status && r.stdout === ref.stdout;
        row.results["fast-fp"] = ok ? "PASS" : `FAIL(${r.status})`;
        if (ok) passedChecks++;
        else {
          bugs.push({
            case: tc.id,
            mode: "fast-fp",
            msg: `status=${r.status} (ref=${ref.status}) stdout=${JSON.stringify(r.stdout.trim())} (ref=${JSON.stringify(ref.stdout.trim())})`,
          });
        }
      }

      if (tc.testElfAot) {
        totalChecks++;
        const r = runElfAot(elf, tc.args, packWorkDir, tc.id);
        if (r.skipped) {
          row.results["elf-aot"] = "SKIP";
          totalChecks--;
        } else {
          const ok = !r.rawFail && r.status === ref.status && r.stdoutSha256 === refSha;
          row.results["elf-aot"] = ok ? "PASS" : `FAIL(${r.status})`;
          if (ok) passedChecks++;
          else {
            bugs.push({
              case: tc.id,
              mode: "elf-aot",
              msg: `status=${r.status} (ref=${ref.status}) sha=${r.stdoutSha256 ?? "none"} (ref=${refSha}) preview=${JSON.stringify(r.stdoutPreview ?? r.stdout ?? "")} err=${(r.stderr ?? "").trim().slice(0, 220)}`,
            });
          }
        }
      }

      normalRows.push(row);
      const summary = Object.entries(row.results).map(([k, v]) => `${k}=${v}`).join(" ");
      console.log(`  ${tc.id.padEnd(26)} ref=${ref.status} | ${summary}`);
    }

    // ---- 2. Adversarial 4 KiB Mixed-Superpage & Straddle Fault Matrix ----
    console.log("\n=== 2. 4 KiB Mixed-Superpage & Guard-Page Fault Precision Matrix ===");
    const faultModes = [
      { name: "no-jit", run: (elf, args) => runCmd(WASMTIME_BIN, ["run", "--jit-off", elf, ...args]) },
      { name: "hw-mmu", run: (elf, args) => runCmd(WASMTIME_BIN, ["run", "--hw-mmu", elf, ...args]) },
      { name: "no-hw-mmu", run: (elf, args) => runCmd(WASMTIME_BIN, ["run", "--no-hw-mmu", elf, ...args]) },
      {
        name: "super-aot",
        run: (elf, args) =>
          runCmd(WASMTIME_BIN, ["run", "--hw-mmu", "--super-aot", "--backend", "aot", "--aot-cache", superAotDir, elf, ...args]),
      },
      { name: "spec-zero-hwperm", run: (elf, args) => runCmd(WASMTIME_BIN, ["run", "--hw-mmu", "--spec-zero-hwperm", elf, ...args]) },
    ];

    for (const fmode of MMU_FAULT_MODES) {
      const elf = elfs.mmu_4k_subpage;
      const ref = runCmd(HARNESS_BIN, ["--ref", elf, fmode]);
      const refInfo = parseFaultInfo(ref.stdout, ref.stderr);
      const refValid =
        ref.status === 139 &&
        !refInfo.silentSuccess &&
        refInfo.expected !== null &&
        refInfo.actual !== null &&
        refInfo.actual.va >= refInfo.expected.lo &&
        refInfo.actual.va <= refInfo.expected.hi;

      if (!refValid) {
        bugs.push({
          case: `mmu_fault:${fmode}`,
          mode: "native-ref",
          msg: `ref fault check failed: status=${ref.status} info=${JSON.stringify(refInfo, (_, v) => typeof v === "bigint" ? "0x" + v.toString(16) : v)} stderr=${ref.stderr.trim()}`,
        });
      }

      const cells = [];
      for (const m of faultModes) {
        totalChecks++;
        const r = m.run(elf, [fmode]);
        const info = parseFaultInfo(r.stdout, r.stderr);
        // Note: hw-mmu uses 4 GiB VA layout (mmap_base=0xc000_0000) while no-hw-mmu/ref use 0x3f_0000_0000,
        // so compare relative offset `(actual.va - expected.lo)` AND exact access type AND exact PC!
        const refRel = refInfo.actual && refInfo.expected ? refInfo.actual.va - refInfo.expected.lo : null;
        const gotRel = info.actual && info.expected ? info.actual.va - info.expected.lo : null;
        const ok =
          r.status === 139 &&
          !info.silentSuccess &&
          info.expected !== null &&
          info.actual !== null &&
          info.actual.va >= info.expected.lo &&
          info.actual.va <= info.expected.hi &&
          gotRel === refRel &&
          info.actual.access === refInfo.actual?.access &&
          info.actual.pc === refInfo.actual?.pc;
        cells.push(`${m.name}=${ok ? "PASS" : `FAIL(${r.status})`}`);
        if (ok) passedChecks++;
        else {
          bugs.push({
            case: `mmu_fault:${fmode}`,
            mode: m.name,
            msg: `status=${r.status} silent=${info.silentSuccess} got_rel=${gotRel} ref_rel=${refRel} got_acc=${info.actual?.access} ref_acc=${refInfo.actual?.access} got_pc=${info.actual ? "0x" + info.actual.pc.toString(16) : "none"} ref_pc=${refInfo.actual ? "0x" + refInfo.actual.pc.toString(16) : "none"} stderr=${r.stderr.trim().slice(0, 220)}`,
          });
        }
      }
      console.log(`  fault:${fmode.padEnd(20)} ref=139(rel=+${refInfo.actual && refInfo.expected ? refInfo.actual.va - refInfo.expected.lo : "?"}) | ${cells.join(" ")}`);
    }

    // ---- 3. Wasm3 WAT + Cranelift `.cwasm` ARM64 `objdump -d` Codegen Checks ----
    console.log("\n=== 3. Wasm3 WAT & Cranelift .cwasm objdump -d Codegen Matrix ===");
    const cgResults = runCodegenObjdumpChecks();
    for (const r of cgResults) {
      totalChecks++;
      console.log(`  ${r.ok ? "PASS" : "FAIL"}  ${r.id.padEnd(6)} ${r.desc} | ${r.detail}`);
      if (r.ok) passedChecks++;
      else bugs.push({ case: `codegen:${r.id}`, mode: "wat+objdump", msg: `${r.desc}: ${r.detail}` });
    }

    // ---- Summary ----
    console.log(`\n=== SUMMARY: ${passedChecks}/${totalChecks} checks PASSED (${bugs.length} failure(s)) ===`);
    if (bugs.length > 0) {
      console.log("\n=== FAILURES / BUGS DETECTED ===");
      for (const b of bugs) {
        console.log(`- [${b.case}] (${b.mode}): ${b.msg}`);
      }
      process.exit(1);
    }
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
}

main();
