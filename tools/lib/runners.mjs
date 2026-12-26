// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io> and contributors
// Unified backend execution layer for verify-matrix.mjs and bench-suite.mjs.

import { spawn } from "node:child_process";
import { existsSync, mkdirSync, rmSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { sha256Hex } from "./stats.mjs";

const LIB_DIR = fileURLToPath(new URL(".", import.meta.url));
export const REPO_ROOT = resolve(LIB_DIR, "../..");
export const NODE_V8_RUNNER = join(LIB_DIR, "node-v8-runner.mjs");

export const DEFAULT_PATHS = {
  nativeHarness: join(REPO_ROOT, "zig-out/bin/kwemu-harness"),
  jitWasm: join(REPO_ROOT, "zig-out/bin/kwemu-harness-jit.wasm"),
  wasmtimeBin: join(REPO_ROOT, "host/wasmtime/target/release/kwemu-wasmtime"),
  corpusManifest: join(REPO_ROOT, "test/guest/corpus/manifest.json"),
  e2eManifest: join(REPO_ROOT, "test/guest/e2e/manifest.json"),
  coreGuestDir: join(REPO_ROOT, "zig-out/guest/a64"),
};

/** Spawn a process asynchronously and capture raw stdout Buffer, stderr string, exit code, wall ns. */
function execAsync(cmd, args, { cwd = REPO_ROOT, env = process.env, timeoutMs = 180_000 } = {}) {
  return new Promise((resolvePromise) => {
    const t0 = process.hrtime.bigint();
    const child = spawn(cmd, args, { cwd, env, stdio: ["ignore", "pipe", "pipe"] });
    const outChunks = [];
    const errChunks = [];
    let timedOut = false;

    const timer =
      timeoutMs > 0
        ? setTimeout(() => {
            timedOut = true;
            child.kill("SIGKILL");
          }, timeoutMs)
        : null;

    child.stdout.on("data", (chunk) => outChunks.push(chunk));
    child.stderr.on("data", (chunk) => errChunks.push(chunk));

    child.on("error", (err) => {
      if (timer) clearTimeout(timer);
      resolvePromise({
        spawnError: err.message,
        exitCode: -1,
        signal: null,
        timedOut,
        stdout: Buffer.alloc(0),
        stderr: err.message,
        wallNs: Number(process.hrtime.bigint() - t0),
      });
    });

    child.on("close", (code, signal) => {
      if (timer) clearTimeout(timer);
      resolvePromise({
        spawnError: null,
        exitCode: code ?? -1,
        signal,
        timedOut,
        stdout: Buffer.concat(outChunks),
        stderr: Buffer.concat(errChunks).toString("utf8"),
        wallNs: Number(process.hrtime.bigint() - t0),
      });
    });
  });
}

/** Normalize raw execution output into a common scientific measurement record. */
function buildRecord(raw) {
  const timing = raw.timing_ns ?? {};
  const jit = raw.jit ?? {};
  const execMs = (timing.guest_run_ns ?? 0) / 1e6;
  const compileMs = (timing.jit_compile_ns ?? 0) / 1e6;
  const instantiateMs = (timing.jit_instantiate_ns ?? 0) / 1e6;
  const firstCallMs = (timing.jit_first_call_ns ?? 0) / 1e6;
  const serializeMs = (timing.jit_serialize_ns ?? 0) / 1e6;
  const deserializeMs = (timing.jit_deserialize_ns ?? 0) / 1e6;
  const jitBytes = jit.bytes ?? 0;
  const jitCompiles = jit.compiles ?? 0;
  const usPerKib =
    jitBytes > 0 ? ((timing.jit_compile_ns ?? 0) / 1e3) / (jitBytes / 1024) : 0;
  const guestMips =
    Number.isFinite(raw.mips) && raw.mips > 0
      ? raw.mips
      : execMs > 0 && raw.instret > 0
        ? raw.instret / (execMs * 1e3)
        : 0;

  return {
    backend: raw.backend,
    ok: raw.ok ?? true,
    error: raw.error ?? null,
    exit_status: raw.exit_status,
    instret: raw.instret ?? 0,
    guest_mips: guestMips,
    stdout_sha256: raw.stdout_sha256 ?? "",
    stdout_bytes: raw.stdout_bytes ?? 0,
    caps: raw.caps ?? 0,
    mem32: Boolean(raw.mem32),
    hw_mmu: Boolean(raw.hw_mmu ?? (((raw.caps ?? 0) & 32768) !== 0)),
    opt_level: raw.opt_level ?? "default",
    exec_ms: execMs,
    compile_ms: compileMs,
    instantiate_ms: instantiateMs,
    first_call_ms: firstCallMs,
    serialize_ms: serializeMs,
    deserialize_ms: deserializeMs,
    harness_load_ms: (timing.harness_load_ns ?? 0) / 1e6,
    harness_instantiate_ms: (timing.harness_instantiate_ns ?? 0) / 1e6,
    jit_compiles: jitCompiles,
    jit_frees: jit.frees ?? 0,
    jit_failures: jit.failures ?? 0,
    jit_bytes: jitBytes,
    us_per_kib: usPerKib,
    aot_cache_hits: jit.aot_cache_hits ?? 0,
    aot_cache_misses: jit.aot_cache_misses ?? 0,
    bg_aot_queued: jit.bg_aot_queued ?? 0,
    bg_aot_compiled: jit.bg_aot_compiled ?? 0,
    bg_aot_cpu_ms: jit.bg_aot_cpu_ms ?? 0,
    bg_aot_drain_wait_ms: jit.bg_aot_drain_wait_ms ?? 0,
    jit_errors: jit.errors ?? [],
  };
}

/** Named Phase 2 Wasmtime backend presets -> { wtBackend, presetFlags, isAotCold, isAotWarm }. */
export const WASMTIME_PRESETS = {
  "wasmtime-winch": { wtBackend: "winch", presetFlags: [] },
  "wasmtime-winch-chain": { wtBackend: "winch", presetFlags: ["--chain"] },
  "wasmtime-winch-mem32": { wtBackend: "winch", presetFlags: ["--mem32"] },
  "wasmtime-cranelift": { wtBackend: "cranelift", presetFlags: [] },
  "wasmtime-cranelift-chain": { wtBackend: "cranelift", presetFlags: ["--chain"] },
  "wasmtime-cranelift-v2": { wtBackend: "cranelift", presetFlags: ["--v2", "--chain"] },
  "wasmtime-cranelift-mem32": { wtBackend: "cranelift", presetFlags: ["--mem32"] },
  "wasmtime-cranelift-fast": { wtBackend: "cranelift", presetFlags: ["--opt-level", "speed_and_size"] },
  "wasmtime-cranelift-optnone": { wtBackend: "cranelift", presetFlags: ["--opt-level", "none"] },
  "wasmtime-aot": { wtBackend: "aot", presetFlags: [] },
  "wasmtime-aot-cold": { wtBackend: "aot", presetFlags: [], isAotCold: true },
  "wasmtime-aot-warm": { wtBackend: "aot", presetFlags: [], isAotWarm: true },
  "wasmtime-aot-chain-cold": { wtBackend: "aot", presetFlags: ["--chain"], isAotCold: true },
  "wasmtime-aot-chain-warm": { wtBackend: "aot", presetFlags: ["--chain"], isAotWarm: true },
  "wasmtime-aot-mem32-cold": { wtBackend: "aot", presetFlags: ["--mem32"], isAotCold: true },
  "wasmtime-aot-mem32-warm": { wtBackend: "aot", presetFlags: ["--mem32"], isAotWarm: true },
  "wasmtime-winch-to-aot": { wtBackend: "winch", presetFlags: [], isWinchToAot: true },
  "wasmtime-aot-warm-wc": { wtBackend: "aot", presetFlags: ["--aot-profile", "winch-compat"], isAotWarm: true, isWinchCompat: true },
  "wasmtime-aot-winch-compat-cold": { wtBackend: "aot", presetFlags: ["--aot-profile", "winch-compat"], isAotCold: true },
  "wasmtime-aot-winch-compat-warm": { wtBackend: "aot", presetFlags: ["--aot-profile", "winch-compat"], isAotWarm: true, isWinchCompat: true },
  "wasmtime-winch-swmmu": { wtBackend: "winch", presetFlags: ["--no-hw-mmu"] },
  "wasmtime-cranelift-swmmu": { wtBackend: "cranelift", presetFlags: ["--no-hw-mmu"] },
  "wasmtime-aot-swmmu-cold": { wtBackend: "aot", presetFlags: ["--no-hw-mmu"], isAotCold: true },
  "wasmtime-aot-swmmu-warm": { wtBackend: "aot", presetFlags: ["--no-hw-mmu"], isAotWarm: true },
};

/** Check which backends are currently built and available on disk. */
export function detectAvailableBackends(paths = DEFAULT_PATHS) {
  const avail = {};
  const hasNative = existsSync(paths.nativeHarness);
  const hasJitWasm = existsSync(paths.jitWasm);
  const hasWasmtime = existsSync(paths.wasmtimeBin);

  avail.native = hasNative;
  avail.lockstep = hasNative;
  avail["node-v8"] = hasJitWasm;
  for (const name of Object.keys(WASMTIME_PRESETS)) {
    avail[name] = hasWasmtime && hasJitWasm;
  }
  return avail;
}

/**
 * Run a single guest ELF on a named backend.
 * Supported backends:
 *   native, lockstep, node-v8,
 *   wasmtime-winch, wasmtime-cranelift,
 *   wasmtime-aot-cold, wasmtime-aot-warm
 */
export async function runBackend({
  backend,
  elf,
  args = [],
  paths = DEFAULT_PATHS,
  aotCacheDir = null,
  dumpJitDir = null,
  extraFlags = [],
  timeoutMs = 180_000,
}) {
  const elfAbs = resolve(REPO_ROOT, elf);

  if (backend === "native" || backend === "lockstep") {
    const cmdArgs = ["--stats"];
    if (backend === "lockstep") cmdArgs.push("--lockstep", "1");
    cmdArgs.push(...extraFlags, elfAbs, ...args);
    const r = await execAsync(paths.nativeHarness, cmdArgs, { timeoutMs });
    if (r.spawnError || r.timedOut) {
      return buildRecord({
        backend,
        ok: false,
        error: r.timedOut ? `timeout after ${timeoutMs}ms` : r.spawnError,
        exit_status: -1,
      });
    }
    const instretMatch = /instret=(\d+)/.exec(r.stderr);
    const lockstepMatch =
      backend === "lockstep"
        ? /\[lockstep\]\s+\d+\s+events,\s+(\d+)\s+instructions,\s+identical/.exec(r.stderr)
        : null;
    const timeMatch = /time=(\d+(?:\.\d+)?)ms/.exec(r.stderr);
    const mipsMatch = /MIPS=([\d.]+)/.exec(r.stderr);
    const parsedOk = backend === "lockstep" ? lockstepMatch !== null : instretMatch !== null;
    const instret = lockstepMatch
      ? Number(lockstepMatch[1])
      : instretMatch
        ? Number(instretMatch[1])
        : 0;
    const execNs = timeMatch ? Number(timeMatch[1]) * 1e6 : r.wallNs;
    const mips = mipsMatch
      ? Number(mipsMatch[1])
      : execNs > 0 && instret > 0
        ? (instret / (execNs / 1e9)) / 1e6
        : 0;
    return buildRecord({
      backend,
      ok: parsedOk,
      error: parsedOk
        ? null
        : `missing ${backend === "lockstep" ? "[lockstep] identical" : "[kwemu] stats"} in stderr: ${r.stderr.slice(0, 400)}`,
      exit_status: r.exitCode,
      instret,
      mips,
      stdout_sha256: sha256Hex(r.stdout),
      stdout_bytes: r.stdout.byteLength,
      timing_ns: { guest_run_ns: execNs },
      jit: {},
    });
  }

  if (backend === "node-v8") {
    const cmdArgs = [
      NODE_V8_RUNNER,
      "--wasm",
      paths.jitWasm,
      "--json",
      "--quiet-guest",
      ...extraFlags,
    ];
    if (dumpJitDir) cmdArgs.push("--dump-jit", dumpJitDir);
    cmdArgs.push("--", elfAbs, ...args);
    const r = await execAsync(process.execPath, cmdArgs, { timeoutMs });
    return parseJsonRunnerResult(backend, r, timeoutMs);
  }

  const preset = WASMTIME_PRESETS[backend];
  if (preset) {
    const wtBackend = preset.wtBackend;

    let cacheDir = aotCacheDir;
    if ((preset.isAotCold || preset.isWinchToAot) && cacheDir) {
      rmSync(cacheDir, { recursive: true, force: true });
      mkdirSync(cacheDir, { recursive: true });
    } else if (cacheDir) {
      mkdirSync(cacheDir, { recursive: true });
    }

    const cmdArgs = [
      "run",
      "--backend",
      wtBackend,
      "--wasm",
      paths.jitWasm,
      "--json",
      "--quiet-guest",
      ...preset.presetFlags,
    ];
    if (cacheDir && preset.isWinchToAot) cmdArgs.push("--winch-to-aot", cacheDir);
    else if (cacheDir && wtBackend === "aot") cmdArgs.push("--aot-cache", cacheDir);
    if (dumpJitDir) cmdArgs.push("--dump-jit", dumpJitDir);
    cmdArgs.push(...extraFlags, "--", elfAbs, ...args);

    const r = await execAsync(paths.wasmtimeBin, cmdArgs, { timeoutMs });
    return parseJsonRunnerResult(backend, r, timeoutMs);
  }

  throw new Error(`unknown backend: ${backend}`);
}

function parseJsonRunnerResult(backend, r, timeoutMs) {
  if (r.spawnError || r.timedOut) {
    return buildRecord({
      backend,
      ok: false,
      error: r.timedOut ? `timeout after ${timeoutMs}ms` : r.spawnError,
      exit_status: -1,
    });
  }
  const text = r.stdout.toString("utf8").trim();
  // Extract the last JSON object line in case anything else was logged.
  const lines = text.split(/\r?\n/).filter((l) => l.trim().startsWith("{"));
  const jsonLine = lines[lines.length - 1];
  if (!jsonLine) {
    return buildRecord({
      backend,
      ok: false,
      error: `runner exited ${r.exitCode} without JSON (stderr: ${r.stderr.slice(0, 500)})`,
      exit_status: r.exitCode,
    });
  }
  try {
    const parsed = JSON.parse(jsonLine);
    const jitErrors = parsed.jit?.errors ?? [];
    const ok = r.exitCode === 0 && jitErrors.length === 0;
    return buildRecord({
      ...parsed,
      backend,
      ok,
      error: ok
        ? null
        : jitErrors.length
          ? `jit errors: ${jitErrors.slice(0, 3).join("; ")}`
          : `runner exit ${r.exitCode}: ${r.stderr.slice(0, 300)}`,
    });
  } catch (e) {
    return buildRecord({
      backend,
      ok: false,
      error: `invalid JSON from runner: ${e.message} (raw: ${jsonLine.slice(0, 300)})`,
      exit_status: r.exitCode,
    });
  }
}

/** Core guests built by `zig build` under zig-out/guest/a64/. */
export const CORE_VERIFY_CASES = [
  { name: "core/hello", elf: "zig-out/guest/a64/hello.elf", verify_args: ["x", "y z"], expected_status: 42, category: "core" },
  { name: "core/inttest", elf: "zig-out/guest/a64/inttest.elf", verify_args: [], expected_status: 0, category: "core" },
  { name: "core/simdmovetest", elf: "zig-out/guest/a64/simdmovetest.elf", verify_args: [], expected_status: 0, category: "core" },
  { name: "core/cryptotest", elf: "zig-out/guest/a64/cryptotest.elf", verify_args: [], expected_status: 0, category: "core" },
  { name: "core/atomictest", elf: "zig-out/guest/a64/atomictest.elf", verify_args: [], expected_status: 0, category: "core" },
  { name: "core/lsetest", elf: "zig-out/guest/a64/lsetest.elf", verify_args: [], expected_status: 0, category: "core" },
  { name: "core/simdtest", elf: "zig-out/guest/a64/simdtest.elf", verify_args: [], expected_status: 0, category: "core" },
  { name: "core/fptest", elf: "zig-out/guest/a64/fptest.elf", verify_args: [], expected_status: 0, category: "core" },
  { name: "core/simdfptest", elf: "zig-out/guest/a64/simdfptest.elf", verify_args: [], expected_status: 0, category: "core" },
  { name: "core/dottest", elf: "zig-out/guest/a64/dottest.elf", verify_args: [], expected_status: 0, category: "core" },
  { name: "core/fp16test", elf: "zig-out/guest/a64/fp16test.elf", verify_args: [], expected_status: 0, category: "core" },
  { name: "core/bench", elf: "zig-out/guest/a64/bench.elf", verify_args: ["200000", "2", "20"], expected_status: 0, category: "core" },
  { name: "core/kbench", elf: "zig-out/guest/a64/kbench.elf", verify_args: ["interp", "2"], expected_status: 0, category: "core" },
];

export const CORE_BENCH_CASES = [
  { name: "core/sieve+fib", elf: "zig-out/guest/a64/bench.elf", bench_args: ["2000000", "3", "27"], expected_status: 0, category: "core" },
  { name: "core/kbench-mem", elf: "zig-out/guest/a64/kbench.elf", bench_args: ["mem"], expected_status: 0, category: "core" },
  { name: "core/kbench-fib", elf: "zig-out/guest/a64/kbench.elf", bench_args: ["fib"], expected_status: 0, category: "core" },
  { name: "core/kbench-fp", elf: "zig-out/guest/a64/kbench.elf", bench_args: ["fp"], expected_status: 0, category: "core" },
  { name: "core/kbench-sha", elf: "zig-out/guest/a64/kbench.elf", bench_args: ["sha"], expected_status: 0, category: "core" },
  { name: "core/kbench-interp", elf: "zig-out/guest/a64/kbench.elf", bench_args: ["interp"], expected_status: 0, category: "core" },
];
