// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io> and contributors
// Scientific statistics, hypothesis testing, and machine metadata helpers.

import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync } from "node:fs";
import os from "node:os";

/** Compute SHA-256 hex digest of a Buffer / Uint8Array / string. */
export function sha256Hex(data) {
  return createHash("sha256").update(data).digest("hex");
}

/** Linear-interpolated quantile on an already-sorted numeric array (q in [0, 1]). */
export function quantile(sorted, q) {
  if (!sorted.length) return 0;
  if (sorted.length === 1) return sorted[0];
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

/**
 * Full descriptive summary of a sample array.
 * Includes median, mean, min, max, p25, p75, p95, IQR (p75 - p25),
 * MAD (median absolute deviation), and CV% (MAD / median * 100).
 */
export function summarize(values) {
  const nums = values.filter((v) => Number.isFinite(v));
  if (!nums.length) {
    return {
      n: 0,
      min: 0,
      p25: 0,
      median: 0,
      p75: 0,
      p95: 0,
      max: 0,
      mean: 0,
      iqr: 0,
      mad: 0,
      cv_pct: 0,
    };
  }
  const sorted = [...nums].sort((a, b) => a - b);
  const n = sorted.length;
  const min = sorted[0];
  const max = sorted[n - 1];
  const p25 = quantile(sorted, 0.25);
  const median = quantile(sorted, 0.5);
  const p75 = quantile(sorted, 0.75);
  const p95 = quantile(sorted, 0.95);
  const mean = sorted.reduce((s, v) => s + v, 0) / n;
  const iqr = p75 - p25;
  const absDevs = sorted.map((v) => Math.abs(v - median)).sort((a, b) => a - b);
  const mad = quantile(absDevs, 0.5);
  const cv_pct = median !== 0 ? (mad / Math.abs(median)) * 100 : 0;
  return { n, min, p25, median, p75, p95, max, mean, iqr, mad, cv_pct };
}

/** Geometric mean of strictly positive values (returns 0 if empty). */
export function geomean(values) {
  const pos = values.filter((v) => Number.isFinite(v) && v > 0);
  if (!pos.length) return 0;
  const logSum = pos.reduce((s, v) => s + Math.log(v), 0);
  return Math.exp(logSum / pos.length);
}

/** Complementary error function approximation (Abramowitz & Stegun 7.1.26, max err 1.5e-7). */
function erfc(x) {
  const z = Math.abs(x);
  const t = 1 / (1 + 0.5 * z);
  const poly =
    t *
    Math.exp(
      -z * z -
        1.26551223 +
        t *
          (1.00002368 +
            t *
              (0.37409196 +
                t *
                  (0.09678418 +
                    t *
                      (-0.18628806 +
                        t *
                          (0.27886807 +
                            t *
                              (-1.13520398 +
                                t *
                                  (1.48851587 +
                                    t * (-0.82215223 + t * 0.17087277)))))))),
    );
  return x >= 0 ? poly : 2 - poly;
}

/** Exact Mann-Whitney U null CDF P(U <= u) via DP when no ties and n1,n2 are small. */
function exactMannWhitneyTwoSidedP(n1, n2, uMin) {
  const maxU = n1 * n2;
  const k = Math.min(uMin, maxU - uMin);
  // dp[i][s] = number of subsets of size i from {0..n1+n2-1} with inversion count s.
  // Recurrence: P(n1, n2, u) = P(n1-1, n2, u-n2) + P(n1, n2-1, u)
  let dp = Array.from({ length: n2 + 1 }, () => new Float64Array(k + 1));
  for (let b = 0; b <= n2; b++) dp[b][0] = 1;
  for (let a = 1; a <= n1; a++) {
    const next = Array.from({ length: n2 + 1 }, () => new Float64Array(k + 1));
    next[0][0] = 1;
    for (let b = 1; b <= n2; b++) {
      for (let u = 0; u <= k; u++) {
        let ways = next[b - 1][u];
        if (u >= b) ways += dp[b][u - b];
        next[b][u] = ways;
      }
    }
    dp = next;
  }
  let tailCount = 0;
  for (let u = 0; u <= k; u++) tailCount += dp[n2][u];
  // Total combinations C(n1+n2, n1)
  let total = 1;
  for (let i = 1; i <= n1; i++) total = (total * (n2 + i)) / i;
  return Math.min(1, (2 * tailCount) / total);
}

/**
 * Two-sided Mann-Whitney U test comparing samples `a` (baseline) and `b` (candidate).
 * Returns { u, p_value, method, has_ties }.
 */
export function mannWhitneyU(a, b) {
  const xs = a.filter((v) => Number.isFinite(v));
  const ys = b.filter((v) => Number.isFinite(v));
  const n1 = xs.length;
  const n2 = ys.length;
  if (n1 === 0 || n2 === 0) {
    return { u: 0, p_value: 1, method: "none", has_ties: false };
  }

  const combined = [
    ...xs.map((v) => ({ v, g: 0 })),
    ...ys.map((v) => ({ v, g: 1 })),
  ].sort((p, q) => p.v - q.v);

  let r1 = 0;
  let tieTerm = 0;
  let hasTies = false;
  let i = 0;
  while (i < combined.length) {
    let j = i + 1;
    while (j < combined.length && combined[j].v === combined[i].v) j++;
    const count = j - i;
    if (count > 1) {
      hasTies = true;
      tieTerm += count * count * count - count;
    }
    const avgRank = (i + 1 + j) / 2;
    for (let k = i; k < j; k++) {
      if (combined[k].g === 0) r1 += avgRank;
    }
    i = j;
  }

  const u1 = r1 - (n1 * (n1 + 1)) / 2;
  const u2 = n1 * n2 - u1;
  const u = Math.min(u1, u2);

  if (!hasTies && n1 <= 15 && n2 <= 15 && n1 * n2 <= 225) {
    return {
      u,
      p_value: exactMannWhitneyTwoSidedP(n1, n2, Math.round(u)),
      method: "exact",
      has_ties: false,
    };
  }

  const n = n1 + n2;
  const mu = (n1 * n2) / 2;
  const variance =
    ((n1 * n2) / 12) * (n + 1 - (n > 1 ? tieTerm / (n * (n - 1)) : 0));
  if (variance <= 0) {
    return { u, p_value: 1, method: "normal", has_ties: hasTies };
  }
  const sigma = Math.sqrt(variance);
  const z = Math.max(0, Math.abs(u - mu) - 0.5) / sigma;
  const p_value = Math.min(1, erfc(z / Math.SQRT2));
  return { u, p_value, method: "normal", has_ties: hasTies };
}

/** Deterministic PRNG (Mulberry32) for reproducible randomized round interleaving. */
export function mulberry32(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Fisher-Yates shuffle returning a new array. */
export function shuffled(arr, rng) {
  const out = [...arr];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

function runQuick(cmd, args, cwd) {
  const p = spawnSync(cmd, args, { encoding: "utf8", cwd, timeout: 10_000 });
  if (p.error || p.status !== 0) return null;
  return (p.stdout ?? "").trim();
}

/** Collect reproducible machine & toolchain metadata for benchmark JSON reports. */
export function collectMachineMetadata({ repoRoot, wasmtimeBin, zigBin } = {}) {
  const uname = runQuick("uname", ["-a"]) ?? `${os.type()} ${os.release()} ${os.arch()}`;
  let cpuBrand =
    process.platform === "darwin"
      ? runQuick("sysctl", ["-n", "machdep.cpu.brand_string"])
      : null;
  if (!cpuBrand) cpuBrand = os.cpus()[0]?.model ?? "unknown";

  const zigCandidates = [
    zigBin,
    process.env.ZIG,
    "/Users/bigorangeqwq/projects/nanocell-labs/unkernel/vendor/toolchain/zig/zig",
    "zig",
  ].filter(Boolean);
  let zigVersion = null;
  for (const cand of zigCandidates) {
    const v = runQuick(cand, ["version"]);
    if (v) {
      zigVersion = v;
      break;
    }
  }

  const gitCommit = runQuick("git", ["rev-parse", "--short=12", "HEAD"], repoRoot);
  const gitDirty = (runQuick("git", ["status", "--porcelain"], repoRoot) ?? "").length > 0;

  const wasmtimeProbe = {};
  if (wasmtimeBin && existsSync(wasmtimeBin)) {
    for (const backend of ["winch", "cranelift", "aot"]) {
      const raw = runQuick(wasmtimeBin, ["probe", "--backend", backend, "--json"], repoRoot);
      if (raw) {
        try {
          wasmtimeProbe[backend] = JSON.parse(raw);
        } catch {
          wasmtimeProbe[backend] = { raw };
        }
      }
    }
  }

  return {
    timestamp: new Date().toISOString(),
    hostname: os.hostname(),
    uname,
    cpu_brand: cpuBrand,
    platform: process.platform,
    arch: process.arch,
    cpu_count: os.cpus().length,
    total_mem_gib: Number((os.totalmem() / 1024 ** 3).toFixed(2)),
    node_version: process.version,
    zig_version: zigVersion,
    git_commit: gitCommit,
    git_dirty: gitDirty,
    wasmtime_probe: wasmtimeProbe,
  };
}

/** Format a number with fixed decimals or "-" if non-finite. */
export function fmt(n, digits = 2) {
  return Number.isFinite(n) ? n.toFixed(digits) : "-";
}

/** Format byte size into KiB / MiB / B cleanly. */
export function fmtBytes(bytes) {
  if (!Number.isFinite(bytes)) return "-";
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${bytes} B`;
}
