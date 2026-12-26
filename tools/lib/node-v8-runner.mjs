#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io> and contributors
// Standalone Node 24 (V8) JIT runner for kwemu-harness-jit.wasm with the same
// JSON schema as host/wasmtime's `kwemu-wasmtime run --json`.
// Runs each guest in an isolated process so V8 compilation & GC state start clean.

import { readFile } from "node:fs/promises";
import { mkdirSync, writeFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { join, resolve } from "node:path";
import { fusedFma } from "../../test/kwemu-jit-host.mjs";

const WIDE_MUL_PROBE = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0,
  1, 4, 1, 96, 0, 0,
  3, 2, 1, 0,
  10, 20, 1, 18, 0,
  66, 0, 66, 0, 0xfc, 0x15, 26, 26,
  66, 0, 66, 0, 0xfc, 0x16, 26, 26, 11,
]);

function parseArgs(argv) {
  const opts = {
    wasm: "zig-out/bin/kwemu-harness-jit.wasm",
    mem32: false,
    jitOff: false,
    eager: false,
    v2: false,
    chain: false,
    relocatable: false,
    fastJit: false,
    noSimd: false,
    noFma: false,
    noTail: false,
    noWideMul: false,
    noBranchHint: false,
    dumpJit: null,
    json: false,
    quietGuest: false,
    guest: null,
    guestArgs: [],
  };

  let i = 0;
  while (i < argv.length) {
    const a = argv[i];
    if (a === "--") {
      opts.guest = argv[i + 1] ?? null;
      opts.guestArgs = argv.slice(i + 2);
      break;
    }
    if (a === "--wasm") opts.wasm = argv[++i];
    else if (a === "--mem32") opts.mem32 = true;
    else if (a === "--jit-off") opts.jitOff = true;
    else if (a === "--eager") opts.eager = true;
    else if (a === "--v2") opts.v2 = true;
    else if (a === "--chain") opts.chain = true;
    else if (a === "--relocatable") opts.relocatable = true;
    else if (a === "--fast-jit") opts.fastJit = true;
    else if (a === "--no-simd") opts.noSimd = true;
    else if (a === "--no-fma") opts.noFma = true;
    else if (a === "--no-tail") opts.noTail = true;
    else if (a === "--no-wide-mul") opts.noWideMul = true;
    else if (a === "--no-branch-hint") opts.noBranchHint = true;
    else if (a === "--dump-jit") opts.dumpJit = argv[++i];
    else if (a === "--json") opts.json = true;
    else if (a === "--quiet-guest") opts.quietGuest = true;
    else if (!a.startsWith("-")) {
      opts.guest = a;
      opts.guestArgs = argv.slice(i + 1);
      break;
    } else {
      throw new Error(`unknown option: ${a}`);
    }
    i++;
  }
  if (!opts.guest) {
    throw new Error("usage: node-v8-runner.mjs [--wasm <harness.wasm>] [flags...] -- <guest.elf> [args...]");
  }
  return opts;
}

const opts = parseArgs(process.argv.slice(2));
const wasmPath = resolve(opts.wasm);
const dumpDir = opts.dumpJit ? resolve(opts.dumpJit) : null;
if (dumpDir) mkdirSync(dumpDir, { recursive: true });

const available = !opts.jitOff;
const simd = available && !opts.noSimd;
const fma = simd && !opts.noFma && fusedFma();
const tail = available && !opts.noTail;
const wideMul = available && !opts.noWideMul && WebAssembly.validate(WIDE_MUL_PROBE);
const caps =
  (available ? 1 : 0) |
  (opts.mem32 ? 2 : 0) |
  (opts.eager ? 4 : 0) |
  (available ? 16 : 0) |
  (simd ? 32 : 0) |
  (fma ? 64 : 0) |
  (tail ? 128 : 0) |
  (opts.v2 ? 256 : 0) |
  (opts.chain ? 512 : 0) |
  (wideMul ? 1024 : 0) |
  (opts.relocatable ? 2048 : 0) |
  (opts.fastJit ? 4096 : 0) |
  (opts.noBranchHint ? 8192 : 0);

const dec = new TextDecoder();
const stdoutHash = createHash("sha256");
let stdoutBytes = 0;
let errText = "";

let mem = null;
let table = null;
let bigTable = true;
const saved = new Map();
const jit = {
  compiles: 0,
  frees: 0,
  failures: 0,
  bytes: 0,
  aot_cache_hits: 0,
  aot_cache_misses: 0,
  installed_end: 0,
  errors: [],
};
const timing = {
  harness_load_ns: 0n,
  harness_instantiate_ns: 0n,
  guest_run_ns: 0n,
  jit_compile_ns: 0n,
  jit_instantiate_ns: 0n,
  jit_first_call_ns: 0n,
  jit_serialize_ns: 0n,
  jit_deserialize_ns: 0n,
};

const idx = (slot) => (bigTable ? BigInt(slot) : slot);

const tLoad0 = process.hrtime.bigint();
const wasmBytes = await readFile(wasmPath);
const harnessModule = await WebAssembly.compile(wasmBytes);
timing.harness_load_ns = process.hrtime.bigint() - tLoad0;

const imports = {
  env: {
    host_write(fd, ptr, len) {
      const chunk = new Uint8Array(mem.buffer, Number(ptr), Number(len));
      if (fd === 2) {
        errText += dec.decode(chunk, { stream: true });
      } else {
        stdoutHash.update(chunk);
        stdoutBytes += chunk.byteLength;
        if (!opts.quietGuest && !opts.json) process.stdout.write(chunk);
      }
    },
    host_now_ns: () => Number(process.hrtime.bigint()),
  },
  unkernel: {
    kw_host_jit_caps: () => caps,
    kw_host_jit_mmu: () => 0,
    kw_host_jit_compile(ptr, len, slot, flags) {
      try {
        if (!table) throw new Error("missing __indirect_function_table export");
        const bytes = new Uint8Array(mem.buffer, Number(ptr), Number(len)).slice();
        if (dumpDir) {
          const fname = `${String(jit.compiles).padStart(4, "0")}.wasm`;
          writeFileSync(join(dumpDir, fname), bytes);
        }
        const tc0 = process.hrtime.bigint();
        const mod = new WebAssembly.Module(bytes);
        const tc1 = process.hrtime.bigint();
        const inst = new WebAssembly.Instance(mod, { env: { memory: mem, table } });
        const tc2 = process.hrtime.bigint();
        timing.jit_compile_ns += tc1 - tc0;
        timing.jit_instantiate_ns += tc2 - tc1;

        if (!saved.has(slot)) saved.set(slot, table.get(idx(slot)));
        table.set(idx(slot), inst.exports.f);

        if (flags & 1) {
          const tf0 = process.hrtime.bigint();
          const rc = inst.exports.f(0n, 0n, 0n, 0n);
          timing.jit_first_call_ns += process.hrtime.bigint() - tf0;
          if (rc !== 0n) jit.errors.push(`f(0,0,0,0) returned ${rc} (slot ${slot})`);
        }
        jit.compiles++;
        jit.bytes += bytes.byteLength;
        return 0;
      } catch (e) {
        jit.failures++;
        if (jit.errors.length < 20) jit.errors.push(`slot ${slot}: ${e.message}`);
        return -1;
      }
    },
    kw_host_jit_free(slot) {
      if (saved.has(slot)) {
        table.set(idx(slot), saved.get(slot));
        saved.delete(slot);
        jit.frees++;
      } else if (jit.errors.length < 20) {
        jit.errors.push(`free of uninstalled slot ${slot}`);
      }
    },
  },
};

const tInst0 = process.hrtime.bigint();
const inst = await WebAssembly.instantiate(harnessModule, imports);
timing.harness_instantiate_ns = process.hrtime.bigint() - tInst0;

const ex = inst.exports;
mem = ex.memory;
table = ex.__indirect_function_table;
bigTable = typeof table?.length === "bigint";

const image = await readFile(opts.guest);
const argBytes = new TextEncoder().encode([opts.guest, ...opts.guestArgs].join("\0") + "\0");
const total = image.length + argBytes.length;
const ptr = Number(ex.kwh_buf(BigInt(total)));
if (!ptr) throw new Error(`guest image too large (${total} bytes)`);
new Uint8Array(mem.buffer, ptr, image.length).set(image);
new Uint8Array(mem.buffer, ptr + image.length, argBytes.length).set(argBytes);

const tRun0 = process.hrtime.bigint();
const exitStatus = ex.kwh_run(BigInt(image.length), BigInt(argBytes.length), 1);
timing.guest_run_ns = process.hrtime.bigint() - tRun0;
errText += dec.decode();

jit.installed_end = saved.size;
const instretMatch = /instret=(\d+)/.exec(errText);
const mipsMatch = /MIPS=([\d.]+)/.exec(errText);
const instret = instretMatch ? Number(instretMatch[1]) : 0;
const mips =
  mipsMatch
    ? Number(mipsMatch[1])
    : timing.guest_run_ns > 0n
      ? (instret / (Number(timing.guest_run_ns) / 1e9)) / 1e6
      : 0;

const result = {
  backend: "node-v8",
  opt_level: "default",
  mem32: opts.mem32,
  caps,
  guest: opts.guest,
  exit_status: exitStatus,
  instret,
  mips,
  stdout_sha256: stdoutHash.digest("hex"),
  stdout_bytes: stdoutBytes,
  timing_ns: {
    harness_load_ns: Number(timing.harness_load_ns),
    harness_instantiate_ns: Number(timing.harness_instantiate_ns),
    guest_run_ns: Number(timing.guest_run_ns),
    jit_compile_ns: Number(timing.jit_compile_ns),
    jit_instantiate_ns: Number(timing.jit_instantiate_ns),
    jit_first_call_ns: Number(timing.jit_first_call_ns),
    jit_serialize_ns: 0,
    jit_deserialize_ns: 0,
  },
  jit,
};

if (opts.json) {
  process.stdout.write(JSON.stringify(result) + "\n");
} else {
  process.stderr.write(errText);
  process.exitCode = exitStatus;
}
