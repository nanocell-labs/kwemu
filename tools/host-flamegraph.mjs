#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io> and contributors
// Internal Wasm Function Flamegraph Exporter for kwemu (`tools/host-flamegraph.mjs`).
//
// Profiles kwemu's internal Wasm functions under Node/V8 (`--cpu-prof`) using a
// ReleaseFast binary built with `-Dwasm-names=true` (preserving the Wasm `name`
// section with zero runtime overhead), reconstructs full call stacks from V8's
// `.cpuprofile` samples/timeDeltas, and emits:
//   - `<out>/kwemu-internal.folded`       (all workloads combined, workload-prefixed)
//   - `<out>/kwemu-internal-flat.folded`  (all workloads merged without workload root)
//   - `<out>/kwemu-internal.svg`          (interactive flamegraph via flamegraph.pl)
//   - `<out>/kwemu-internal-by-guest.svg` (per-guest flamegraph via flamegraph.pl)
//   - `<out>/kwemu-internal.json`         (structured self/inclusive function breakdown)
//
// Usage:
//   node tools/host-flamegraph.mjs [--wasm path/to/kwemu-harness.wasm] [--out dir] [--rounds N] [--jit]

import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

const argv = process.argv.slice(2);
const opt = (name, def) => {
  const i = argv.indexOf(name);
  return i >= 0 ? argv[i + 1] : def;
};

const useJit = argv.includes("--jit");
const rounds = Number(opt("--rounds", "3"));
const outDir = resolve(opt("--out", "zig-out/flamegraph"));
const wasmPath = resolve(opt("--wasm", useJit ? "zig-out/bin/kwemu-harness-jit.wasm" : "zig-out/bin/kwemu-harness.wasm"));
const intervalUs = Number(opt("--interval", "100"));

if (!existsSync(wasmPath)) {
  throw new Error(`Wasm binary not found: ${wasmPath} (build with -Dwasm-names=true)`);
}

// Parse Wasm `name` custom section (subsection 1: function names) as fallback
// in case V8 emits `wasm-function[N]` or mangled names.
function parseWasmFunctionNames(bytes) {
  const names = new Map();
  let pos = 8; // skip \0asm + version
  const readVarU32 = () => {
    let r = 0, s = 0;
    while (true) {
      const b = bytes[pos++];
      r |= (b & 0x7f) << s;
      if ((b & 0x80) === 0) return r >>> 0;
      s += 7;
    }
  };
  const dec = new TextDecoder();
  while (pos < bytes.length) {
    const id = bytes[pos++];
    const size = readVarU32();
    const end = pos + size;
    if (id === 0) {
      const nameLen = readVarU32();
      const secName = dec.decode(bytes.subarray(pos, pos + nameLen));
      pos += nameLen;
      if (secName === "name") {
        while (pos < end) {
          const subId = bytes[pos++];
          const subSize = readVarU32();
          const subEnd = pos + subSize;
          if (subId === 1) {
            const count = readVarU32();
            for (let i = 0; i < count; i++) {
              const fnIdx = readVarU32();
              const len = readVarU32();
              const fnName = dec.decode(bytes.subarray(pos, pos + len));
              pos += len;
              names.set(fnIdx, fnName);
            }
          }
          pos = subEnd;
        }
      }
    }
    pos = end;
  }
  return names;
}

const wasmNames = parseWasmFunctionNames(readFileSync(wasmPath));
if (wasmNames.size === 0) {
  console.warn("WARNING: No Wasm `name` section found in", wasmPath, "- build with -Dwasm-names=true for symbolic names!");
}

function cleanFnName(raw, url, isHostModule) {
  if (!raw) return "(anonymous)";
  if (url && url.startsWith("wasm://") && !isHostModule) {
    return `jit_module::${raw}`.replace(/[;\s]+/g, "_");
  }
  // Resolve `wasm-function[N]` ONLY for the host kwemu Wasm module
  const m = /^wasm-function\[(\d+)\]$/.exec(raw);
  let name = m && wasmNames.has(Number(m[1])) ? wasmNames.get(Number(m[1])) : raw;
  // Strip Zig/LLVM anon suffixes and leading dots for readable flamegraph labels
  name = name.replace(/^\.L/, "").replace(/__anon_\d+/g, "").replace(/__struct_\d+/g, "");
  return name.replace(/[;\s]+/g, "_");
}

const defaultWorkloads = [
  { name: "sieve_fib", elf: "zig-out/guest/a64/bench.elf", args: ["2000000", "3", "27"] },
  { name: "kbench_mem", elf: "zig-out/guest/a64/kbench.elf", args: ["mem"] },
  { name: "kbench_fib", elf: "zig-out/guest/a64/kbench.elf", args: ["fib"] },
  { name: "kbench_fp", elf: "zig-out/guest/a64/kbench.elf", args: ["fp"] },
  { name: "kbench_k_lp", elf: "zig-out/guest/a64/kbench.elf", args: ["k_lp"] },
  { name: "kbench_sha", elf: "zig-out/guest/a64/kbench.elf", args: ["sha"] },
  { name: "kbench_interp", elf: "zig-out/guest/a64/kbench.elf", args: ["interp"] },
  { name: "json_parse", elf: "zig-out/guest/corpus/json_parse.elf", args: [] },
  { name: "graph_dijkstra", elf: "zig-out/guest/corpus/graph_dijkstra.elf", args: [] },
  { name: "lisp_eval", elf: "zig-out/guest/corpus/lisp_eval.elf", args: [] },
  { name: "regex_nfa", elf: "zig-out/guest/corpus/regex_nfa.elf", args: [] },
  { name: "mem_scan_simd", elf: "zig-out/guest/corpus/mem_scan_simd.elf", args: [] },
].filter((w) => existsSync(w.elf));

const tmp = mkdtempSync(join(tmpdir(), "kwemu-fg-"));
mkdirSync(outDir, { recursive: true });

const foldedByGuest = new Map();
const foldedFlat = new Map();
const selfUs = new Map();
const inclUs = new Map();
const byWorkload = {};
let totalUs = 0;

function addStack(map, key, us) {
  map.set(key, (map.get(key) ?? 0) + us);
}

for (const w of defaultWorkloads) {
  byWorkload[w.name] = { totalUs: 0, selfUs: {} };
  for (let r = 0; r < rounds; r++) {
    const profFile = `${w.name}-${r}.cpuprofile`;
    const runnerArgs = [
      "--cpu-prof",
      `--cpu-prof-interval=${intervalUs}`,
      `--cpu-prof-dir=${tmp}`,
      `--cpu-prof-name=${profFile}`,
      "tools/lib/node-v8-runner.mjs",
      "--wasm", wasmPath,
      "--quiet-guest",
      "--json",
      "--",
      w.elf,
      ...w.args,
    ];
    const p = spawnSync(process.execPath, runnerArgs, { encoding: "utf8", maxBuffer: 32 * 1024 * 1024 });
    if (p.status !== 0) {
      console.error(`FAIL ${w.name} round ${r}:\n${p.stderr}`);
      continue;
    }
    const prof = JSON.parse(readFileSync(join(tmp, profFile), "utf8"));
    const byId = new Map();
    const parentOf = new Map();
    let hostWasmUrl = null;
    for (const node of prof.nodes) {
      byId.set(node.id, node);
      const cf = node.callFrame ?? {};
      if (!hostWasmUrl && cf.url?.startsWith("wasm://") && (cf.functionName === "kwh_run" || cf.functionName === "kw_run" || cf.functionName?.includes("opexec"))) {
        hostWasmUrl = cf.url;
      }
      for (const child of node.children ?? []) {
        parentOf.set(child, node.id);
      }
    }
    const samples = prof.samples ?? [];
    const deltas = prof.timeDeltas ?? [];
    for (let i = 0; i < samples.length; i++) {
      const nodeId = samples[i];
      const dt = Math.max(0, deltas[i] ?? intervalUs);
      if (dt === 0) continue;
      // Walk up from leaf to root
      const rawFrames = [];
      let cur = nodeId;
      while (cur !== undefined) {
        const n = byId.get(cur);
        if (!n) break;
        const cf = n.callFrame ?? {};
        const fn = cf.functionName ?? "";
        const url = cf.url ?? "";
        if (fn !== "(root)" && fn !== "(idle)") {
          rawFrames.push({ fn, url });
        }
        cur = parentOf.get(cur);
      }
      rawFrames.reverse();
      // Keep only stacks that enter kwemu (`wasm://` or `kwh_run` / `kw_run`)
      const firstWasm = rawFrames.findIndex((f) => f.url.startsWith("wasm://") || f.fn === "kwh_run" || f.fn === "kw_run");
      if (firstWasm < 0) continue;
      const frames = rawFrames.slice(firstWasm).map((f) => cleanFnName(f.fn, f.url, !hostWasmUrl || f.url === hostWasmUrl));
      if (!frames.length) continue;

      const flatKey = frames.join(";");
      const guestKey = `${w.name};${flatKey}`;
      addStack(foldedFlat, flatKey, dt);
      addStack(foldedByGuest, guestKey, dt);
      totalUs += dt;
      byWorkload[w.name].totalUs += dt;

      const leaf = frames[frames.length - 1];
      selfUs.set(leaf, (selfUs.get(leaf) ?? 0) + dt);
      byWorkload[w.name].selfUs[leaf] = (byWorkload[w.name].selfUs[leaf] ?? 0) + dt;
      for (const f of new Set(frames)) {
        inclUs.set(f, (inclUs.get(f) ?? 0) + dt);
      }
    }
  }
}

rmSync(tmp, { recursive: true, force: true });

function writeFolded(path, map) {
  const lines = [...map.entries()]
    .filter(([, v]) => v > 0)
    .sort((a, b) => b[1] - a[1])
    .map(([k, v]) => `${k} ${Math.round(v)}`);
  writeFileSync(path, lines.join("\n") + "\n");
}

const flatFolded = join(outDir, "kwemu-internal-flat.folded");
const guestFolded = join(outDir, "kwemu-internal.folded");
writeFolded(flatFolded, foldedFlat);
writeFolded(guestFolded, foldedByGuest);

const fgPl = ["/opt/homebrew/bin/flamegraph.pl", "/usr/local/bin/flamegraph.pl", "flamegraph.pl"].find((p) => p === "flamegraph.pl" || existsSync(p));
function renderSvg(inFolded, outSvg, title) {
  const r = spawnSync(fgPl, ["--title", title, "--countname", "us", "--width", "1600", "--fontsize", "11", inFolded], { encoding: "utf8", maxBuffer: 32 * 1024 * 1024 });
  if (r.status === 0 && r.stdout) {
    writeFileSync(outSvg, r.stdout);
    return true;
  }
  console.warn(`flamegraph.pl failed for ${outSvg}: ${r.stderr}`);
  return false;
}

const flatSvg = join(outDir, "kwemu-internal.svg");
const guestSvg = join(outDir, "kwemu-internal-by-guest.svg");
renderSvg(flatFolded, flatSvg, `kwemu internal Wasm flamegraph (${useJit ? "wasm64+jit" : "wasm64"} -O3, ${defaultWorkloads.length} workloads x ${rounds}r)`);
renderSvg(guestFolded, guestSvg, `kwemu internal Wasm flamegraph by guest (${useJit ? "wasm64+jit" : "wasm64"} -O3)`);

const rows = [...selfUs.entries()]
  .sort((a, b) => b[1] - a[1])
  .map(([name, self]) => ({
    name,
    self_ms: +(self / 1000).toFixed(2),
    self_pct: +(100 * self / Math.max(1, totalUs)).toFixed(2),
    incl_ms: +((inclUs.get(name) ?? self) / 1000).toFixed(2),
    incl_pct: +(100 * (inclUs.get(name) ?? self) / Math.max(1, totalUs)).toFixed(2),
  }));

writeFileSync(join(outDir, "kwemu-internal.json"), JSON.stringify({
  wasm: wasmPath,
  wasm_named_functions: wasmNames.size,
  rounds,
  interval_us: intervalUs,
  total_ms: +(totalUs / 1000).toFixed(2),
  rows,
  by_workload: byWorkload,
}, null, 2));

console.log(`Profiled ${defaultWorkloads.length} workloads x ${rounds} rounds (${(totalUs / 1000).toFixed(1)} ms Wasm samples, ${wasmNames.size} named Wasm functions)`);
console.log("\n| Function | Self ms | Self % | Incl ms | Incl % |");
console.log("| --- | ---: | ---: | ---: | ---: |");
for (const r of rows.slice(0, 25)) {
  console.log(`| \`${r.name}\` | ${r.self_ms.toFixed(2)} | ${r.self_pct.toFixed(2)}% | ${r.incl_ms.toFixed(2)} | ${r.incl_pct.toFixed(2)}% |`);
}
console.log(`\nExported:\n  ${flatSvg}\n  ${guestSvg}\n  ${flatFolded}\n  ${guestFolded}\n  ${join(outDir, "kwemu-internal.json")}`);
