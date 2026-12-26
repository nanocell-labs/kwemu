#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io> and contributors
// Joint Time-Attribution & Folded-Stack Flamegraph Generator (`tools/flamegraph.mjs`).
//
// Operates in three modes:
//   1. Live ELF execution under `kwemu-wasmtime` (`--elf <path>` or `--target <name>`),
//      optionally pairing `-Dkwemu-stats` stderr counters with exact `timing_ns`.
//   2. Offline analysis of `bench-suite.mjs` JSON (`--bench bench/v7.json`) and/or
//      `stats-profile.mjs` JSON (`--stats bench/stats-profile-v7.json`) — including
//      Joint Mode joining exact wall/compile/ser/deser/inst timings with Handbacks,
//      RegionHops, Chained Exits, V2 Transfers, TLB Walks, and Generic Calls!
//
// Emits:
//   - Folded stack format (`guest;backend;phase;category <microseconds>`) compatible
//     with `flamegraph.pl`, `speedscope`, and `inferno-flamegraph`.
//   - Crisp terminal/Markdown time-attribution breakdown table + ASCII proportion bars.
//   - Optional machine-readable JSON breakdown (`--json`).

import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import { CORE_BENCH_CASES, DEFAULT_PATHS, REPO_ROOT, WASMTIME_PRESETS } from "./lib/runners.mjs";
import { fmt } from "./lib/stats.mjs";

// Calibrated per-event microarchitectural overhead weights (ns/event on Apple M5
// Wasmtime 52.0.1). Used only when `-Dkwemu-stats` counters are present to attribute
// net guest execution time across Handbacks, RegionHops, Chained Exits, V2 Transfers,
// Non-Chained Entries, TLB Walks, Cold Decode, and Generic Interpreter Calls; total
// estimated overhead is strictly bounded by observed `net_exec_us` (exact conservation).
const DEFAULT_COSTS_NS = {
  handback: 180.0,
  chained_exit: 12.0,
  region_hop: 4.5,
  v2_xfer: 8.0,
  entry_dispatch: 45.0,
  tlb_walk: 120.0,
  decode_lookup: 350.0,
  generic_call: 35.0,
};

function sanitizeFrame(s) {
  return String(s ?? "unknown")
    .trim()
    .replace(/[;\s]+/g, "_")
    .replace(/^_+|_+$/g, "") || "unknown";
}

function backendCompilerTag(backend) {
  const b = String(backend).toLowerCase();
  if (b.includes("winch-to-aot")) return "winch";
  if (b.includes("winch")) return "winch";
  if (b.includes("aot")) return "cranelift_aot";
  if (b.includes("cranelift")) return "cranelift";
  if (b.includes("v8") || b.includes("node")) return "v8_turbofan";
  if (b === "native") return "native_interp";
  return sanitizeFrame(backend);
}

/** Map a bench-suite backend name to its matching stats-profile backend key. */
function statsBackendKey(benchBackend) {
  const b = String(benchBackend).toLowerCase();
  if (b === "native") return "native";
  if (b.includes("winch")) return "winch";
  if (b.includes("cranelift") || b.includes("aot")) return "cranelift";
  return b;
}

function parseOpsEnum() {
  const p = join(REPO_ROOT, "src/a64/ops.zig");
  if (!existsSync(p)) return [];
  const src = readFileSync(p, "utf8");
  const start = src.indexOf("pub const H = enum");
  if (start < 0) return [];
  const braceOpen = src.indexOf("{", start);
  const braceClose = src.indexOf("};", braceOpen);
  if (braceOpen < 0 || braceClose < 0) return [];
  const names = [];
  for (const rawLine of src.slice(braceOpen + 1, braceClose).split(/\r?\n/)) {
    const line = rawLine.replace(/\/\/.*$/, "").trim();
    if (!line) continue;
    for (const part of line.split(",")) {
      const ident = part.trim().split("=")[0].trim();
      if (/^[a-zA-Z_][a-zA-Z0-9_]*$/.test(ident)) names.push(ident);
    }
  }
  return names;
}

function parseStderrStats(stderr, opNames) {
  const stats = {};
  const mStats =
    /\[kwemu-stats\]\s+lookups_slow=(\d+)\s+revalidated=(\d+)\s+decoded=(\d+)\s+resets=(\d+)\s+blocks=(\d+)\s+block_insns=(\d+)\s+single_steps=(\d+)\s+walks r\/w\/x=(\d+)\/(\d+)\/(\d+)\s+generic=(\d+)/.exec(
      stderr,
    );
  if (mStats) {
    stats.lookups_slow = Number(mStats[1]);
    stats.revalidated = Number(mStats[2]);
    stats.decoded = Number(mStats[3]);
    stats.resets = Number(mStats[4]);
    stats.blocks = Number(mStats[5]);
    stats.block_insns = Number(mStats[6]);
    stats.single_steps = Number(mStats[7]);
    stats.walks_r = Number(mStats[8]);
    stats.walks_w = Number(mStats[9]);
    stats.walks_x = Number(mStats[10]);
    stats.generic = Number(mStats[11]);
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
      topOps.push({ id, name: opNames[id] ?? `op_${id}`, pct: Number(m[2]) });
    }
  }
  return {
    hasStats: Object.keys(stats).length > 0 || Object.keys(jx).length > 0,
    stats,
    jx,
    top_ops: topOps,
  };
}

// ---- Core Time-Attribution Engine --------------------------------------------

/**
 * Compute exact microsecond time-attribution record + folded stacks for one
 * (guest, backend) measurement, conserving total observed wall time.
 */
function attributeRecord(input, costsNs, { includeOpStacks = false } = {}) {
  const guest = sanitizeFrame(input.guest);
  const backend = sanitizeFrame(input.backend);
  const compilerTag = backendCompilerTag(input.backend);

  const harnessLoadUs = Math.max(0, Number(input.harness_load_us ?? 0));
  const harnessInstUs = Math.max(0, Number(input.harness_instantiate_us ?? 0));
  const guestRunUs = Math.max(0, Number(input.guest_run_us ?? 0));
  const compileUs = Math.max(0, Number(input.compile_us ?? 0));
  const instantiateUs = Math.max(0, Number(input.instantiate_us ?? 0));
  const firstCallUs = Math.max(0, Number(input.first_call_us ?? 0));
  const deserializeUs = Math.max(0, Number(input.deserialize_us ?? 0));
  const rawSerializeUs = Math.max(0, Number(input.serialize_us ?? 0));
  const bgAotCpuUs = Math.max(0, Number(input.bg_aot_cpu_us ?? 0));
  const bgDrainWaitUs = Math.max(0, Number(input.bg_aot_drain_wait_us ?? 0));

  // When background AOT serialization is active (`bgAotCpuUs > 0`), `serialize_us`
  // holds off-critical-path worker CPU time; only `bgDrainWaitUs` adds to wall time.
  const syncSerializeUs = bgAotCpuUs > 0 ? 0 : rawSerializeUs;

  // `guest_run_ns` in `kwemu-wasmtime` wraps `kwh_run()`, which includes synchronous
  // `kw_host_jit_compile` calls (compile + instantiate + first_call + deser + sync_ser).
  const jitHostInsideRunUs = compileUs + instantiateUs + firstCallUs + deserializeUs + syncSerializeUs;
  const netExecUs = Math.max(0, guestRunUs - jitHostInsideRunUs);
  const totalWallUs = harnessLoadUs + harnessInstUs + Math.max(guestRunUs, jitHostInsideRunUs) + bgDrainWaitUs;

  // Sub-attribute `netExecUs` when `-Dkwemu-stats` counters are present
  const hasStats = Boolean(input.jx || input.stats);
  let overheadClamped = false;
  let breakdown;

  if (hasStats && backend !== "native") {
    const jx = input.jx ?? {};
    const st = input.stats ?? {};
    const entries = jx.entries ?? 0;
    const handbacks = jx.handbacks ?? 0;
    const regionHops = jx.region_hops ?? 0;
    const chained = jx.chained ?? 0;
    const v2Xfer = jx.v2_xfer ?? 0;
    const walks = (st.walks_r ?? 0) + (st.walks_w ?? 0) + (st.walks_x ?? 0);
    const decoded = st.decoded ?? 0;
    const generic = st.generic ?? 0;
    const nonHbEntries = Math.max(0, entries - handbacks);

    // Winch emits slightly less optimized code (~1.3x per-event cost on hops/chains)
    const backendScale = backend.includes("winch") ? 1.25 : 1.0;

    let handbacksUs = (handbacks * costsNs.handback) / 1000;
    let chainedUs = (chained * costsNs.chained_exit * backendScale) / 1000;
    let regionHopsUs = (regionHops * costsNs.region_hop * backendScale) / 1000;
    let v2XferUs = (v2Xfer * costsNs.v2_xfer * backendScale) / 1000;
    let entryDispatchUs = (nonHbEntries * costsNs.entry_dispatch) / 1000;
    let tlbWalksUs = (walks * costsNs.tlb_walk) / 1000;
    let decodeLookupUs = (decoded * costsNs.decode_lookup) / 1000;
    let genericCallsUs = (generic * costsNs.generic_call) / 1000;

    const rawOverheadUs =
      handbacksUs + chainedUs + regionHopsUs + v2XferUs +
      entryDispatchUs + tlbWalksUs + decodeLookupUs + genericCallsUs;

    const cap = netExecUs * 0.92;
    if (rawOverheadUs > cap && rawOverheadUs > 0) {
      const k = cap / rawOverheadUs;
      handbacksUs *= k;
      chainedUs *= k;
      regionHopsUs *= k;
      v2XferUs *= k;
      entryDispatchUs *= k;
      tlbWalksUs *= k;
      decodeLookupUs *= k;
      genericCallsUs *= k;
      overheadClamped = true;
    }

    const totalOverheadUs =
      handbacksUs + chainedUs + regionHopsUs + v2XferUs +
      entryDispatchUs + tlbWalksUs + decodeLookupUs + genericCallsUs;
    const guestComputeUs = Math.max(0, netExecUs - totalOverheadUs);

    breakdown = {
      has_stats: true,
      overhead_clamped: overheadClamped,
      guest_compute_us: guestComputeUs,
      handbacks_us: handbacksUs,
      region_hops_us: regionHopsUs,
      chained_exits_us: chainedUs,
      v2_xfers_us: v2XferUs,
      entry_dispatch_us: entryDispatchUs,
      tlb_walks_us: tlbWalksUs,
      decode_lookup_us: decodeLookupUs,
      generic_calls_us: genericCallsUs,
    };
  } else {
    breakdown = {
      has_stats: false,
      overhead_clamped: false,
      guest_compute_us: netExecUs,
      handbacks_us: 0,
      region_hops_us: 0,
      chained_exits_us: 0,
      v2_xfers_us: 0,
      entry_dispatch_us: 0,
      tlb_walks_us: 0,
      decode_lookup_us: 0,
      generic_calls_us: 0,
    };
  }

  // Build canonical folded stack lines (`guest;backend;phase;category <microseconds>`)
  const folded = [];
  const emitStack = (phase, category, us) => {
    const rounded = Math.round(us);
    if (rounded >= 1) {
      folded.push({ stack: `${guest};${backend};${phase};${category}`, us: rounded });
    }
  };

  emitStack("startup", "harness_load", harnessLoadUs);
  emitStack("startup", "harness_instantiate", harnessInstUs);
  emitStack("jit_compile", compilerTag, compileUs);
  emitStack("aot_io", "serialize", syncSerializeUs);
  emitStack("aot_io", "bg_drain_wait", bgDrainWaitUs);
  emitStack("aot_io", "deserialize", deserializeUs);
  emitStack("jit_runtime", "instantiate", instantiateUs);
  emitStack("jit_runtime", "first_call", firstCallUs);

  if (breakdown.has_stats) {
    if (includeOpStacks && Array.isArray(input.top_ops) && input.top_ops.length > 0 && breakdown.guest_compute_us >= 10) {
      const top = input.top_ops.slice(0, 8);
      const pctSum = top.reduce((s, o) => s + (o.pct ?? 0), 0);
      let assigned = 0;
      for (const o of top) {
        const share = Math.min(1, (o.pct ?? 0) / Math.max(100, pctSum));
        const us = Math.round(breakdown.guest_compute_us * share);
        if (us >= 1) {
          folded.push({ stack: `${guest};${backend};guest_exec;compute;op_${sanitizeFrame(o.name)}`, us });
          assigned += us;
        }
      }
      const rest = Math.round(breakdown.guest_compute_us) - assigned;
      if (rest >= 1) {
        folded.push({ stack: `${guest};${backend};guest_exec;compute;op_other`, us: rest });
      }
    } else {
      emitStack("guest_exec", "compute", breakdown.guest_compute_us);
    }
    emitStack("guest_exec", "handbacks", breakdown.handbacks_us);
    emitStack("guest_exec", "region_hops", breakdown.region_hops_us);
    emitStack("guest_exec", "chained_exits", breakdown.chained_exits_us);
    emitStack("guest_exec", "v2_xfers", breakdown.v2_xfers_us);
    emitStack("guest_exec", "entry_dispatch", breakdown.entry_dispatch_us);
    emitStack("guest_exec", "tlb_walks", breakdown.tlb_walks_us);
    emitStack("guest_exec", "decode_lookup", breakdown.decode_lookup_us);
    emitStack("guest_exec", "generic_calls", breakdown.generic_calls_us);
  } else {
    emitStack("guest_exec", backend === "native" ? "interpreter_block_tier" : "compute", breakdown.guest_compute_us);
  }

  return {
    guest: input.guest,
    backend: input.backend,
    instret: input.instret ?? 0,
    mips: input.mips ?? 0,
    jit_compiles: input.jit_compiles ?? 0,
    jit_bytes: input.jit_bytes ?? 0,
    aot_cache_hits: input.aot_cache_hits ?? 0,
    aot_cache_misses: input.aot_cache_misses ?? 0,
    total_wall_us: totalWallUs,
    harness_load_us: harnessLoadUs,
    harness_instantiate_us: harnessInstUs,
    compile_us: compileUs,
    sync_serialize_us: syncSerializeUs,
    bg_aot_cpu_us: bgAotCpuUs,
    bg_drain_wait_us: bgDrainWaitUs,
    deserialize_us: deserializeUs,
    instantiate_us: instantiateUs,
    first_call_us: firstCallUs,
    net_exec_us: netExecUs,
    ...breakdown,
    folded,
  };
}

// ---- Input Loaders (Offline Bench / Stats JSON & Live kwemu-wasmtime) --------

function loadStatsIndex(statsPath) {
  const raw = JSON.parse(readFileSync(statsPath, "utf8"));
  const map = new Map(); // `${case}::${backend}` -> row
  for (const row of raw.rows ?? []) {
    map.set(`${row.case}::${row.backend}`, row);
  }
  return { raw, map };
}

function loadFromBenchJson(benchPath, statsIndex, { casesFilter, backendsFilter }) {
  const bench = JSON.parse(readFileSync(benchPath, "utf8"));
  const inputs = [];
  for (const b of bench.benchmarks ?? []) {
    if (casesFilter && !casesFilter.has(b.name)) continue;
    for (const [backendName, rec] of Object.entries(b.backends ?? {})) {
      if (backendsFilter && !backendsFilter.has(backendName)) continue;
      if (!rec || rec.error) continue;
      const statsRow = statsIndex?.map.get(`${b.name}::${statsBackendKey(backendName)}`) ?? null;
      const med = (obj) => (typeof obj === "number" ? obj : obj?.median ?? 0);
      inputs.push({
        guest: b.name,
        backend: backendName,
        instret: rec.instret ?? b.reference_instret ?? 0,
        mips: med(rec.guest_mips),
        jit_compiles: rec.jit_compiles ?? 0,
        jit_bytes: rec.jit_bytes ?? 0,
        aot_cache_hits: rec.aot_cache_hits ?? 0,
        aot_cache_misses: rec.aot_cache_misses ?? 0,
        harness_load_us: med(rec.harness_load_ms) * 1000,
        harness_instantiate_us: med(rec.harness_instantiate_ms) * 1000,
        guest_run_us: med(rec.exec_ms) * 1000,
        compile_us: med(rec.compile_ms) * 1000,
        instantiate_us: med(rec.instantiate_ms) * 1000,
        first_call_us: med(rec.first_call_ms) * 1000,
        serialize_us: med(rec.serialize_ms) * 1000,
        deserialize_us: med(rec.deserialize_ms) * 1000,
        bg_aot_cpu_us: med(rec.bg_aot_cpu_ms) * 1000,
        bg_aot_drain_wait_us: med(rec.bg_aot_drain_wait_ms) * 1000,
        jx: statsRow?.jx ?? null,
        stats: statsRow?.stats ?? null,
        top_ops: statsRow?.top_ops ?? null,
      });
    }
  }
  return { sourceLabel: benchPath, inputs };
}

function loadFromStatsJson(statsPath, { casesFilter, backendsFilter }) {
  const raw = JSON.parse(readFileSync(statsPath, "utf8"));
  const inputs = [];
  for (const row of raw.rows ?? []) {
    if (casesFilter && !casesFilter.has(row.case)) continue;
    if (backendsFilter && !backendsFilter.has(row.backend)) continue;
    inputs.push({
      guest: row.case,
      backend: row.backend,
      instret: row.instret ?? 0,
      mips: row.mips ?? 0,
      jit_compiles: row.jit_compiles ?? 0,
      jit_bytes: row.jit_bytes ?? 0,
      harness_load_us: 0,
      harness_instantiate_us: 0,
      guest_run_us: (row.exec_ms ?? 0) * 1000,
      compile_us: (row.compile_ms ?? 0) * 1000,
      instantiate_us: 0,
      first_call_us: 0,
      serialize_us: 0,
      deserialize_us: 0,
      bg_aot_cpu_us: 0,
      bg_aot_drain_wait_us: 0,
      jx: row.jx ?? null,
      stats: row.stats ?? null,
      top_ops: row.top_ops ?? null,
    });
  }
  return { sourceLabel: statsPath, inputs };
}

function resolveTargetFromManifests(targetName) {
  for (const c of CORE_BENCH_CASES) {
    if (c.name === targetName) return c;
  }
  for (const mpath of [DEFAULT_PATHS.e2eManifest, DEFAULT_PATHS.corpusManifest]) {
    if (!existsSync(mpath)) continue;
    const raw = JSON.parse(readFileSync(mpath, "utf8"));
    for (const c of raw.cases ?? []) {
      if (c.name === targetName) return c;
    }
  }
  throw new Error(`target not found in manifests: ${targetName}`);
}

function runLiveElf({ elfPath, guestName, guestArgs, backends, wasmPath, aotCacheDir, extraFlags }) {
  const opNames = parseOpsEnum();
  const elfAbs = resolve(REPO_ROOT, elfPath);
  if (!existsSync(elfAbs)) throw new Error(`guest ELF not found: ${elfAbs}`);
  if (!existsSync(DEFAULT_PATHS.wasmtimeBin)) {
    throw new Error(`kwemu-wasmtime binary not found: ${DEFAULT_PATHS.wasmtimeBin}`);
  }
  const harnessAbs = resolve(REPO_ROOT, wasmPath);
  if (!existsSync(harnessAbs)) throw new Error(`harness wasm not found: ${harnessAbs}`);

  const tmpDir = mkdtempSync(join(tmpdir(), "kwemu-flame-"));
  const inputs = [];
  try {
    for (const backendName of backends) {
      const preset = WASMTIME_PRESETS[backendName] ?? {
        wtBackend: backendName === "winch" ? "winch" : backendName.startsWith("aot") ? "aot" : "cranelift",
        presetFlags: [],
        isAotCold: backendName === "aot-cold",
        isAotWarm: backendName === "aot-warm",
      };
      const cacheDir = aotCacheDir ? resolve(aotCacheDir) : join(tmpDir, `aot-cache-${sanitizeFrame(backendName)}`);
      if (preset.isAotCold) rmSync(cacheDir, { recursive: true, force: true });
      if (preset.wtBackend === "aot" || preset.isWinchToAot) mkdirSync(cacheDir, { recursive: true });

      const runOnce = () => {
        const jsonOut = join(tmpDir, `${sanitizeFrame(backendName)}.json`);
        const cmdArgs = [
          "run",
          "--backend",
          preset.wtBackend,
          "--wasm",
          harnessAbs,
          "--json-out",
          jsonOut,
          "--quiet-guest",
          ...preset.presetFlags,
        ];
        if (preset.isWinchToAot) cmdArgs.push("--winch-to-aot", cacheDir);
        else if (preset.wtBackend === "aot") cmdArgs.push("--aot-cache", cacheDir);
        cmdArgs.push(...extraFlags, "--", elfAbs, ...guestArgs);

        const p = spawnSync(DEFAULT_PATHS.wasmtimeBin, cmdArgs, {
          cwd: REPO_ROOT,
          encoding: "utf8",
          maxBuffer: 32 * 1024 * 1024,
        });
        if (p.status !== 0) {
          throw new Error(`kwemu-wasmtime (${backendName}) failed (exit ${p.status}): ${p.stderr.slice(0, 500)}`);
        }
        return { report: JSON.parse(readFileSync(jsonOut, "utf8")), stderr: p.stderr };
      };

      // For aot-warm without an existing external cache, run one warmup to populate cache
      if (preset.isAotWarm && !aotCacheDir) runOnce();
      const { report: j, stderr } = runOnce();
      const parsed = parseStderrStats(stderr, opNames);
      const t = j.timing_ns ?? {};
      const jit = j.jit ?? {};

      inputs.push({
        guest: guestName,
        backend: backendName,
        instret: j.instret ?? 0,
        mips: j.mips ?? 0,
        jit_compiles: jit.compiles ?? 0,
        jit_bytes: jit.bytes ?? 0,
        aot_cache_hits: jit.aot_cache_hits ?? 0,
        aot_cache_misses: jit.aot_cache_misses ?? 0,
        harness_load_us: (t.harness_load_ns ?? 0) / 1e3,
        harness_instantiate_us: (t.harness_instantiate_ns ?? 0) / 1e3,
        guest_run_us: (t.guest_run_ns ?? 0) / 1e3,
        compile_us: (t.jit_compile_ns ?? 0) / 1e3,
        instantiate_us: (t.jit_instantiate_ns ?? 0) / 1e3,
        first_call_us: (t.jit_first_call_ns ?? 0) / 1e3,
        serialize_us: (t.jit_serialize_ns ?? 0) / 1e3,
        deserialize_us: (t.jit_deserialize_ns ?? 0) / 1e3,
        bg_aot_cpu_us: (jit.bg_aot_cpu_ms ?? 0) * 1000,
        bg_aot_drain_wait_us: (jit.bg_aot_drain_wait_ms ?? 0) * 1000,
        jx: parsed.hasStats ? parsed.jx : null,
        stats: parsed.hasStats ? parsed.stats : null,
        top_ops: parsed.hasStats ? parsed.top_ops : null,
      });
    }
  } finally {
    rmSync(tmpDir, { recursive: true, force: true });
  }
  return { sourceLabel: `${elfPath} (${backends.join(", ")})`, inputs };
}

// ---- Rendering (Folded Stacks + Terminal/Markdown Breakdown) -----------------

function asciiBar(segments, width = 32) {
  const total = segments.reduce((s, x) => s + x.val, 0);
  if (total <= 0) return ".".repeat(width);
  let out = "";
  for (const seg of segments) {
    const n = Math.round((seg.val / total) * width);
    out += seg.ch.repeat(Math.max(0, n));
  }
  if (out.length < width) out += ".".repeat(width - out.length);
  return out.slice(0, width);
}

function renderMarkdown(records, { sourceLabel, statsSource, topN, costsNs }) {
  const lines = [];
  lines.push(`# kwemu Time-Attribution & Joint Flamegraph Breakdown`);
  lines.push("");
  lines.push(`- **Source**: \`${sourceLabel}\`${statsSource ? ` + \`${statsSource}\`` : ""}`);
  lines.push(`- **Records**: ${records.length} (guest × backend) | **Stats-joined**: ${records.filter((r) => r.has_stats).length}/${records.length}`);
  if (records.some((r) => r.has_stats)) {
    lines.push(
      `- **Attribution Cost Model (ns/event)**: handback=${costsNs.handback}, chained=${costsNs.chained_exit}, region_hop=${costsNs.region_hop}, v2_xfer=${costsNs.v2_xfer}, entry=${costsNs.entry_dispatch}, walk=${costsNs.tlb_walk}, decode=${costsNs.decode_lookup}, generic=${costsNs.generic_call}`,
    );
  }
  lines.push("");

  // Aggregate phase breakdown by backend
  const byBackend = new Map();
  for (const r of records) {
    let agg = byBackend.get(r.backend);
    if (!agg) {
      agg = {
        backend: r.backend,
        count: 0,
        total_us: 0,
        harness_us: 0,
        compile_us: 0,
        ser_deser_us: 0,
        inst_us: 0,
        compute_us: 0,
        handbacks_us: 0,
        hops_us: 0,
        chained_us: 0,
        other_rt_us: 0,
      };
      byBackend.set(r.backend, agg);
    }
    agg.count++;
    agg.total_us += r.total_wall_us;
    agg.harness_us += r.harness_load_us + r.harness_instantiate_us;
    agg.compile_us += r.compile_us;
    agg.ser_deser_us += r.sync_serialize_us + r.bg_drain_wait_us + r.deserialize_us;
    agg.inst_us += r.instantiate_us + r.first_call_us;
    agg.compute_us += r.guest_compute_us;
    agg.handbacks_us += r.handbacks_us;
    agg.hops_us += r.region_hops_us;
    agg.chained_us += r.chained_exits_us;
    agg.other_rt_us += r.v2_xfers_us + r.entry_dispatch_us + r.tlb_walks_us + r.decode_lookup_us + r.generic_calls_us;
  }

  lines.push(`## Aggregate Phase Attribution by Backend`);
  lines.push("");
  lines.push(
    `| Backend | Cases | Total (ms) | Harness | JIT Compile | Ser/Deser | Inst | Guest Compute | Handbacks | RegionHops | Chained | V2/Disp/TLB | Profile \`[C=comp J=jit X=chain H=hop .=other]\` |`,
  );
  lines.push(
    `| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |`,
  );
  const pct = (part, tot) => (tot > 0 ? `${fmt((part / tot) * 100, 1)}%` : "0.0%");
  for (const agg of byBackend.values()) {
    const t = agg.total_us || 1;
    const bar = asciiBar(
      [
        { ch: "C", val: agg.compute_us },
        { ch: "J", val: agg.compile_us + agg.ser_deser_us + agg.inst_us },
        { ch: "X", val: agg.chained_us },
        { ch: "H", val: agg.hops_us },
        { ch: ".", val: agg.harness_us + agg.handbacks_us + agg.other_rt_us },
      ],
      24,
    );
    lines.push(
      `| \`${agg.backend}\` | ${agg.count} | ${fmt(agg.total_us / 1e3, 1)} | ${pct(agg.harness_us, t)} | ${pct(agg.compile_us, t)} | ${pct(agg.ser_deser_us, t)} | ${pct(agg.inst_us, t)} | ${pct(agg.compute_us, t)} | ${pct(agg.handbacks_us, t)} | ${pct(agg.hops_us, t)} | ${pct(agg.chained_us, t)} | ${pct(agg.other_rt_us, t)} | \`${bar}\` |`,
    );
  }
  lines.push("");

  // Detailed per-workload breakdown (sorted by descending total wall time, capped to topN)
  const sorted = [...records].sort((a, b) => b.total_wall_us - a.total_wall_us);
  const shown = sorted.slice(0, topN);
  lines.push(`## Per-Workload Time Attribution (Top ${shown.length} of ${records.length} by Wall Time)`);
  lines.push("");
  lines.push(
    `| Guest | Backend | MIPS | Total (ms) | Harness | JIT Compile | Ser/Deser | Inst | Compute | Handbacks | RegionHops | Chained | V2/Disp/TLB |`,
  );
  lines.push(
    `| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |`,
  );
  const ms = (us) => fmt(us / 1e3, 2);
  for (const r of shown) {
    const harness = r.harness_load_us + r.harness_instantiate_us;
    const serDeser = r.sync_serialize_us + r.bg_drain_wait_us + r.deserialize_us;
    const inst = r.instantiate_us + r.first_call_us;
    const otherRt = r.v2_xfers_us + r.entry_dispatch_us + r.tlb_walks_us + r.decode_lookup_us + r.generic_calls_us;
    lines.push(
      `| ${r.guest} | \`${r.backend}\` | ${fmt(r.mips, 1)} | ${ms(r.total_wall_us)} | ${ms(harness)} | ${ms(r.compile_us)} | ${ms(serDeser)} | ${ms(inst)} | ${ms(r.guest_compute_us)} | ${r.has_stats ? ms(r.handbacks_us) : "-"} | ${r.has_stats ? ms(r.region_hops_us) : "-"} | ${r.has_stats ? ms(r.chained_exits_us) : "-"} | ${r.has_stats ? ms(otherRt) : "-"} |`,
    );
  }
  lines.push("");

  // Actionable hotspot callouts
  const withCompile = records.filter((r) => r.compile_us > 0).sort((a, b) => b.compile_us / Math.max(1, b.total_wall_us) - a.compile_us / Math.max(1, a.total_wall_us));
  const withChain = records.filter((r) => r.chained_exits_us > 0).sort((a, b) => b.chained_exits_us / Math.max(1, b.total_wall_us) - a.chained_exits_us / Math.max(1, a.total_wall_us));
  const withHops = records.filter((r) => r.region_hops_us > 0).sort((a, b) => b.region_hops_us / Math.max(1, b.total_wall_us) - a.region_hops_us / Math.max(1, a.total_wall_us));
  if (withCompile.length || withChain.length || withHops.length) {
    lines.push(`## Top Bottlenecks & Wave 9 Optimization Levers`);
    lines.push("");
    if (withCompile.length) {
      const topC = withCompile.slice(0, 3).map((r) => `\`${r.guest}\`/${r.backend} (${pct(r.compile_us, r.total_wall_us)}, ${ms(r.compile_us)} ms)`).join(", ");
      lines.push(`- **JIT Compile-Bound (AOT / Winch-to-AOT win)**: ${topC}`);
    }
    if (withChain.length) {
      const topX = withChain.slice(0, 3).map((r) => `\`${r.guest}\`/${r.backend} (${pct(r.chained_exits_us, r.total_wall_us)}, ${ms(r.chained_exits_us)} ms)`).join(", ");
      lines.push(`- **Chained-Exit-Bound (Wave 9 Super-Module direct \`return_call\` win)**: ${topX}`);
    }
    if (withHops.length) {
      const topH = withHops.slice(0, 3).map((r) => `\`${r.guest}\`/${r.backend} (${pct(r.region_hops_us, r.total_wall_us)}, ${ms(r.region_hops_us)} ms)`).join(", ");
      lines.push(`- **Region-Hop-Bound (I-Cache cluster + inlined member check win)**: ${topH}`);
    }
    lines.push("");
  }

  return lines.join("\n");
}

function renderFolded(records) {
  const merged = new Map();
  for (const r of records) {
    for (const item of r.folded) {
      merged.set(item.stack, (merged.get(item.stack) ?? 0) + item.us);
    }
  }
  return [...merged.entries()]
    .sort((a, b) => a[0].localeCompare(b[0]))
    .map(([stack, us]) => `${stack} ${us}`)
    .join("\n");
}

// ---- CLI ---------------------------------------------------------------------

function parseCli(argv) {
  const opts = {
    elf: null,
    target: null,
    guestArgs: [],
    wasm: DEFAULT_PATHS.jitWasm,
    aotCache: null,
    extraFlags: [],
    bench: null,
    stats: null,
    cases: null,
    backends: null,
    folded: null,
    md: null,
    json: null,
    format: "markdown", // "markdown" | "folded" | "both"
    top: 30,
    opStacks: false,
    quiet: false,
    costsNs: { ...DEFAULT_COSTS_NS },
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--elf") opts.elf = argv[++i];
    else if (a === "--target") opts.target = argv[++i];
    else if (a === "--args") opts.guestArgs = argv[++i].split(/\s+/).filter(Boolean);
    else if (a === "--wasm") opts.wasm = argv[++i];
    else if (a === "--aot-cache") opts.aotCache = argv[++i];
    else if (a === "--extra-flags") opts.extraFlags.push(...argv[++i].split(/\s+/).filter(Boolean));
    else if (a === "--bench") opts.bench = argv[++i];
    else if (a === "--stats") opts.stats = argv[++i];
    else if (a === "--cases") opts.cases = new Set(argv[++i].split(",").map((s) => s.trim()).filter(Boolean));
    else if (a === "--backends" || a === "--backend") {
      opts.backends = argv[++i].split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a === "--folded" || a === "--out-folded") opts.folded = argv[++i];
    else if (a === "--md" || a === "--out-md") opts.md = argv[++i];
    else if (a === "--json" || a === "--out-json") opts.json = argv[++i];
    else if (a === "--format") opts.format = argv[++i];
    else if (a === "--top") opts.top = Math.max(1, Number(argv[++i]));
    else if (a === "--op-stacks") opts.opStacks = true;
    else if (a === "--quiet") opts.quiet = true;
    else if (a === "--cost-handback-ns") opts.costsNs.handback = Number(argv[++i]);
    else if (a === "--cost-chained-ns") opts.costsNs.chained_exit = Number(argv[++i]);
    else if (a === "--cost-hop-ns") opts.costsNs.region_hop = Number(argv[++i]);
    else if (a === "--cost-v2xfer-ns") opts.costsNs.v2_xfer = Number(argv[++i]);
    else if (a === "--cost-entry-ns") opts.costsNs.entry_dispatch = Number(argv[++i]);
    else if (a === "--cost-walk-ns") opts.costsNs.tlb_walk = Number(argv[++i]);
    else if (a === "--cost-decode-ns") opts.costsNs.decode_lookup = Number(argv[++i]);
    else if (a === "--cost-generic-ns") opts.costsNs.generic_call = Number(argv[++i]);
    else if (a === "--") {
      opts.guestArgs.push(...argv.slice(i + 1));
      break;
    } else if (a === "--help" || a === "-h") {
      console.log(
        [
          "usage: node tools/flamegraph.mjs [mode] [options]",
          "",
          "Modes (pick one or combine --bench + --stats for Joint Flamegraph):",
          "  --bench <file.json>     Read bench-suite.mjs JSON (e.g., bench/v7.json)",
          "  --stats <file.json>     Read stats-profile.mjs JSON (e.g., bench/stats-profile-v7.json)",
          "  --elf <path>            Run a guest ELF live under kwemu-wasmtime",
          "  --target <name>         Run a named manifest target live (e.g., e2e_sqlite, json_parse)",
          "",
          "Options:",
          "  --backends <a,b>        Backend filter / live backends (default live: wasmtime-cranelift)",
          "  --cases <a,b>           Case name filter for offline JSON",
          "  --args \"a b\"            Guest arguments for --elf live mode",
          "  --wasm <path>           Harness .wasm for live mode (supports -Dkwemu-stats harness)",
          "  --aot-cache <dir>       AOT cache directory for live aot runs",
          "  --extra-flags \"...\"     Extra flags forwarded to kwemu-wasmtime",
          "  --folded <out.folded>   Write folded stacks (flamegraph.pl / speedscope / inferno)",
          "  --md <out.md>           Write Markdown time-attribution breakdown",
          "  --json <out.json>       Write structured JSON attribution report",
          "  --format <mode>         Stdout format: markdown (default), folded, or both",
          "  --op-stacks             Break guest_exec;compute into top decoded op stacks when stats exist",
          "  --top <N>               Rows in per-workload table (default: 30)",
          "  --quiet                 Suppress stdout output when writing files",
        ].join("\n"),
      );
      process.exit(0);
    } else if (!a.startsWith("-") && !opts.bench && !opts.stats && !opts.elf) {
      // Auto-detect positional JSON or ELF
      if (a.endsWith(".json")) {
        const probe = JSON.parse(readFileSync(resolve(a), "utf8"));
        if (Array.isArray(probe.benchmarks)) opts.bench = a;
        else if (Array.isArray(probe.rows)) opts.stats = a;
        else throw new Error(`unrecognized JSON schema in ${a}`);
      } else {
        opts.elf = a;
      }
    } else {
      throw new Error(`unknown argument: ${a}`);
    }
  }
  if (!opts.bench && !opts.stats && !opts.elf && !opts.target) {
    throw new Error("provide --bench <json>, --stats <json>, --elf <path>, or --target <name>");
  }
  return opts;
}

function main() {
  const opts = parseCli(process.argv.slice(2));
  let loaded;
  let statsSource = null;

  if (opts.bench) {
    const benchAbs = resolve(opts.bench);
    const statsIdx = opts.stats ? loadStatsIndex(resolve(opts.stats)) : null;
    if (opts.stats) statsSource = resolve(opts.stats);
    loaded = loadFromBenchJson(benchAbs, statsIdx, {
      casesFilter: opts.cases,
      backendsFilter: opts.backends ? new Set(opts.backends) : null,
    });
  } else if (opts.stats) {
    const statsAbs = resolve(opts.stats);
    loaded = loadFromStatsJson(statsAbs, {
      casesFilter: opts.cases,
      backendsFilter: opts.backends ? new Set(opts.backends) : null,
    });
  } else {
    let elfPath = opts.elf;
    let guestName = opts.elf ? basename(opts.elf, ".elf") : opts.target;
    let guestArgs = opts.guestArgs;
    if (opts.target) {
      const tc = resolveTargetFromManifests(opts.target);
      elfPath = tc.elf;
      guestName = tc.name;
      if (guestArgs.length === 0) guestArgs = tc.bench_args ?? tc.verify_args ?? [];
    }
    loaded = runLiveElf({
      elfPath,
      guestName,
      guestArgs,
      backends: opts.backends ?? ["wasmtime-cranelift"],
      wasmPath: opts.wasm,
      aotCacheDir: opts.aotCache,
      extraFlags: opts.extraFlags,
    });
  }

  if (loaded.inputs.length === 0) {
    throw new Error("no matching benchmark records found (check --cases / --backends filters)");
  }

  const records = loaded.inputs.map((inp) =>
    attributeRecord(inp, opts.costsNs, { includeOpStacks: opts.opStacks }),
  );
  const foldedText = renderFolded(records);
  const mdText = renderMarkdown(records, {
    sourceLabel: loaded.sourceLabel,
    statsSource,
    topN: opts.top,
    costsNs: opts.costsNs,
  });

  if (opts.folded) {
    const p = resolve(opts.folded);
    mkdirSync(dirname(p), { recursive: true });
    writeFileSync(p, foldedText + "\n");
  }
  if (opts.md) {
    const p = resolve(opts.md);
    mkdirSync(dirname(p), { recursive: true });
    writeFileSync(p, mdText + "\n");
  }
  if (opts.json) {
    const p = resolve(opts.json);
    mkdirSync(dirname(p), { recursive: true });
    writeFileSync(
      p,
      JSON.stringify(
        {
          version: 1,
          generator: "kwemu/tools/flamegraph.mjs",
          timestamp: new Date().toISOString(),
          source: loaded.sourceLabel,
          stats_source: statsSource,
          costs_ns: opts.costsNs,
          records,
          folded_lines: foldedText.split("\n").filter(Boolean),
        },
        null,
        2,
      ) + "\n",
    );
  }

  if (!opts.quiet) {
    if (opts.format === "folded") console.log(foldedText);
    else if (opts.format === "both") {
      console.log(mdText);
      console.log("## Folded Stacks Preview (first 30 lines)\n\n```text");
      console.log(foldedText.split("\n").slice(0, 30).join("\n"));
      console.log("```");
    } else {
      console.log(mdText);
    }
  }
}

try {
  main();
} catch (e) {
  console.error(`flamegraph error: ${e.message}`);
  process.exit(1);
}
