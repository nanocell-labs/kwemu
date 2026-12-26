#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//
// Wave 17 `FileCheck`-style Wasm3 WAT (`wasm-tools print`) + Cranelift `.cwasm`
// Native ARM64 Disassembly (`objdump -d`) Codegen Verification Suite.
//
// Compiles tiny deterministic AArch64 micro-guests, dumps JIT Wasm3 modules and
// `tools/elf-aot` packs, disassembles Cranelift `.cwasm` to ARM64, and asserts
// structural Wasm3 / ARM64 codegen invariants from Wave 1 -> Wave 17.

import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const KWEMU_ROOT = resolve(HERE, "../..");
const ZIG = process.env.ZIG ?? "/Users/bigorangeqwq/projects/nanocell-labs/unkernel/vendor/toolchain/zig/zig";
const WASMTIME_BIN = join(KWEMU_ROOT, "host/wasmtime/target/release/kwemu-wasmtime");
const PACK_MJS = join(KWEMU_ROOT, "tools/elf-aot/pack.mjs");
const WASM_TOOLS = "wasm-tools";
const OBJDUMP = "objdump";

// Tiny deterministic C/asm micro-guests so only 1-3 hot JIT blocks are emitted.
const MICRO_SOURCES = {
  cg_widemul_carry: `
// SPDX-License-Identifier: GPL-2.0-or-later
#include <stdint.h>
#include <stdio.h>

__attribute__((noinline))
static uint64_t hot_widemul(uint64_t a, uint64_t b, int n) {
    uint64_t acc = 0;
    for (int i = 0; i < n; i++) {
        uint64_t ulo, uhi, slo, shi;
        __asm__ volatile(
            "mul %0, %4, %5\\n\\t"
            "umulh %1, %4, %5\\n\\t"
            "mul %2, %4, %5\\n\\t"
            "smulh %3, %4, %5\\n\\t"
            : "=&r"(ulo), "=&r"(uhi), "=&r"(slo), "=&r"(shi)
            : "r"(a), "r"(b));
        acc ^= ulo ^ uhi ^ slo ^ shi;
        a += 0x9e3779b97f4a7c15ULL;
        b ^= 0xbf58476d1ce4e5b9ULL;
    }
    return acc;
}

__attribute__((noinline))
static uint64_t hot_carry(uint64_t a0, uint64_t a1, uint64_t a2, uint64_t b0, uint64_t b1, int n) {
    uint64_t r0 = a0, r1 = a1, r2 = a2;
    for (int i = 0; i < n; i++) {
        __asm__ volatile(
            "adds %0, %0, %3\\n\\t"
            "adcs %1, %1, %4\\n\\t"
            "adc  %2, %2, xzr\\n\\t"
            "subs %0, %0, %4\\n\\t"
            "sbcs %1, %1, %3\\n\\t"
            "sbc  %2, %2, xzr\\n\\t"
            : "+r"(r0), "+r"(r1), "+r"(r2)
            : "r"(b0), "r"(b1)
            : "cc");
        b0 += 7;
        b1 += 13;
    }
    return r0 ^ r1 ^ r2;
}

int main(void) {
    volatile uint64_t r1 = hot_widemul(0x80000001ffffffffULL, 0xdeadbeefcafebabeULL, 25000);
    volatile uint64_t r2 = hot_carry(1, 2, 3, 0xffffffffffffffffULL, 0x8000000000000001ULL, 25000);
    printf("%llx %llx\\n", (unsigned long long)r1, (unsigned long long)r2);
    return 0;
}
`,

  cg_rev_rbit: `
// SPDX-License-Identifier: GPL-2.0-or-later
#include <stdint.h>
#include <stdio.h>

__attribute__((noinline))
static uint64_t hot_rev_rbit(uint64_t v, int n) {
    for (int i = 0; i < n; i++) {
        uint64_t a, b;
        __asm__ volatile(
            "rev %0, %2\\n\\t"
            "rbit %1, %0\\n\\t"
            : "=&r"(a), "=&r"(b)
            : "r"(v));
        v = b + 0x123456789ULL;
    }
    return v;
}

int main(void) {
    volatile uint64_t r = hot_rev_rbit(0x0123456789abcdefULL, 100000);
    printf("%llx\\n", (unsigned long long)r);
    return 0;
}
`,

  cg_rsimd_fp: `
// SPDX-License-Identifier: GPL-2.0-or-later
#include <stdint.h>
#include <stdio.h>

__attribute__((noinline))
static uint64_t hot_rsimd(float *fa, float *fb, float *fc, int8_t *da, int8_t *db, int32_t *dc,
                          uint8_t *ts, uint8_t *ti, uint8_t *to, int n) {
    for (int i = 0; i < n; i++) {
        __asm__ volatile(
            ".arch armv8.2-a+dotprod\\n\\t"
            "ld1 {v0.4s}, [%0]\\n\\t"
            "ld1 {v1.4s}, [%1]\\n\\t"
            "ld1 {v2.4s}, [%2]\\n\\t"
            "fmla v2.4s, v0.4s, v1.4s\\n\\t"
            "fmin v3.4s, v2.4s, v0.4s\\n\\t"
            "st1 {v3.4s}, [%2]\\n\\t"
            "ld1 {v4.16b}, [%3]\\n\\t"
            "ld1 {v5.16b}, [%4]\\n\\t"
            "ld1 {v6.4s}, [%5]\\n\\t"
            "sdot v6.4s, v4.16b, v5.16b\\n\\t"
            "st1 {v6.4s}, [%5]\\n\\t"
            "ld1 {v7.16b}, [%6]\\n\\t"
            "ld1 {v8.16b}, [%7]\\n\\t"
            "tbl v9.16b, {v7.16b}, v8.16b\\n\\t"
            "st1 {v9.16b}, [%8]\\n\\t"
            :
            : "r"(fa), "r"(fb), "r"(fc), "r"(da), "r"(db), "r"(dc), "r"(ts), "r"(ti), "r"(to)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "memory");
    }
    return (uint64_t)(uint32_t)dc[0] ^ (uint64_t)to[0];
}

int main(void) {
    float fa[4] = {1.5f, 2.5f, -1.0f, 0.25f};
    float fb[4] = {0.5f, -0.5f, 2.0f, 4.0f};
    float fc[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    int8_t da[16] = {1,2,3,4,5,6,7,8,-1,-2,-3,-4,1,2,3,4};
    int8_t db[16] = {2,1,2,1,2,1,2,1,2,1,2,1,2,1,2,1};
    int32_t dc[4] = {0,0,0,0};
    uint8_t ts[16] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
    uint8_t ti[16] = {15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0};
    uint8_t to[16] = {0};
    volatile uint64_t r = hot_rsimd(fa, fb, fc, da, db, dc, ts, ti, to, 2000);
    printf("%llx\\n", (unsigned long long)r);
    return 0;
}
`,

  cg_up_atomic: `
// SPDX-License-Identifier: GPL-2.0-or-later
#include <stdint.h>
#include <stdio.h>

__attribute__((noinline))
static uint64_t hot_up_atomics(uint64_t *p, int n) {
    uint64_t acc = 0;
    for (int i = 0; i < n; i++) {
        uint64_t old_v, new_v;
        uint32_t st;
        __asm__ volatile(
            ".arch armv8.1-a\\n\\t"
            "dmb ish\\n\\t"
            "1: ldaxr %0, [%3]\\n\\t"
            "   add %1, %0, #1\\n\\t"
            "   stlxr %w2, %1, [%3]\\n\\t"
            "   cbnz %w2, 1b\\n\\t"
            "mov x9, %1\\n\\t"
            "add x10, %1, #1\\n\\t"
            "casal x9, x10, [%3]\\n\\t"
            "mov x11, #3\\n\\t"
            "ldaddal x11, x12, [%3]\\n\\t"
            : "=&r"(old_v), "=&r"(new_v), "=&r"(st)
            : "r"(p)
            : "x9", "x10", "x11", "x12", "memory");
        acc ^= old_v ^ new_v;
    }
    return acc + *p;
}

int main(void) {
    _Alignas(16) uint64_t cell = 0;
    volatile uint64_t r = hot_up_atomics(&cell, 25000);
    printf("%llx\\n", (unsigned long long)r);
    return 0;
}
`,

  cg_mem1_bounds: `
// SPDX-License-Identifier: GPL-2.0-or-later
#include <stdint.h>
#include <stdio.h>

static uint64_t g_arr[1024];

__attribute__((noinline))
static uint64_t hot_loads(const uint64_t *p, int n) {
    uint64_t sum = 0;
    for (int i = 0; i < n; i++) {
        sum += p[i & 1023] + p[(i + 1) & 1023] + p[(i + 2) & 1023] + p[(i + 3) & 1023];
    }
    return sum;
}

int main(void) {
    for (int i = 0; i < 1024; i++) g_arr[i] = (uint64_t)i * 0x9e3779b97f4a7c15ULL;
    volatile uint64_t r = hot_loads(g_arr, 10000);
    printf("%llx\\n", (unsigned long long)r);
    return 0;
}
`,

  cg_elf_aot_struct: `
// SPDX-License-Identifier: GPL-2.0-or-later
#include <stdint.h>
#include <stdio.h>

static const uint64_t RO_TBL[16] = {
    0x1111, 0x2222, 0x3333, 0x4444, 0x5555, 0x6666, 0x7777, 0x8888,
    0x9999, 0xaaaa, 0xbbbb, 0xcccc, 0xdddd, 0xeeee, 0xffff, 0x1234,
};

// Tiny <= 32-insn pure leaf function for expansion & stack-spill regression bounds!
__attribute__((noinline))
uint64_t pure_leaf_mix(uint64_t a, uint64_t b, uint64_t c) {
    uint64_t x = (a ^ b) + c;
    x = (x << 7) | (x >> 57);
    x ^= (x >> 13);
    return x + (a & 0xffULL);
}

extern uint64_t tail_step(uint64_t n, uint64_t acc);
__asm__(
    ".text\\n"
    ".align 4\\n"
    ".global tail_leaf_end\\n"
    "tail_leaf_end:\\n"
    "  add x0, x1, #7\\n"
    "  ret\\n"
    ".align 4\\n"
    ".global tail_step\\n"
    "tail_step:\\n"
    "  cbz x0, tail_leaf_end\\n"
    "  sub x0, x0, #1\\n"
    "  add x1, x1, x0\\n"
    "  b tail_step\\n"
);

typedef uint64_t (*fn_t)(uint64_t, uint64_t, uint64_t);
__attribute__((noinline)) static uint64_t alt_mix(uint64_t a, uint64_t b, uint64_t c) { return a + b * 3 + c; }

int main(void) {
    fn_t volatile fns[2] = {pure_leaf_mix, alt_mix};
    uint64_t acc = 0;
    for (uint64_t i = 0; i < 1000; i++) {
        fn_t f = fns[i & 1];
        acc ^= f(acc, RO_TBL[i & 15], i);
    }
    acc ^= tail_step(200, acc);
    printf("%llx\\n", (unsigned long long)acc);
    return 0;
}
`,
};

function compileMicro(name, src, workDir) {
  const cPath = join(workDir, `${name}.c`);
  const elfPath = join(workDir, `${name}.elf`);
  writeFileSync(cPath, src);
  const p = spawnSync(ZIG, ["cc", "-target", "aarch64-linux-musl", "-static", "-O2", cPath, "-o", elfPath], {
    encoding: "utf8",
  });
  if (p.status !== 0) {
    throw new Error(`zig cc failed for ${name}:\n${p.stderr}`);
  }
  return elfPath;
}

function dumpJitAndDisasm(elfPath, extraFlags, workDir, tag) {
  const jitDir = join(workDir, `jit_${tag}`);
  const aotDir = join(workDir, `aot_${tag}`);
  const runArgs = [
    "run",
    "--hw-mmu",
    "--backend", "aot",
    "--sync-serialize",
    "--dump-jit", jitDir,
    "--aot-cache", aotDir,
    ...extraFlags,
    elfPath,
  ];
  const r = spawnSync(WASMTIME_BIN, runArgs, { encoding: "utf8", maxBuffer: 32 * 1024 * 1024 });
  if (r.status !== 0) {
    throw new Error(`kwemu-wasmtime failed for ${tag} (exit ${r.status}):\n${r.stderr}`);
  }
  const wasmFiles = existsSync(jitDir)
    ? readdirSync(jitDir).filter((f) => f.endsWith(".wasm")).sort().map((f) => join(jitDir, f))
    : [];

  // Collect all .cwasm files under aotDir recursively (1 subdir deep)
  const cwasmFiles = [];
  if (existsSync(aotDir)) {
    for (const ent of readdirSync(aotDir, { withFileTypes: true })) {
      const full = join(aotDir, ent.name);
      if (ent.isDirectory()) {
        for (const sub of readdirSync(full)) {
          if (sub.endsWith(".cwasm")) cwasmFiles.push(join(full, sub));
        }
      } else if (ent.name.endsWith(".cwasm")) {
        cwasmFiles.push(full);
      }
    }
  }

  const modules = [];
  for (const wf of wasmFiles) {
    const wp = spawnSync(WASM_TOOLS, ["print", wf], { encoding: "utf8", maxBuffer: 32 * 1024 * 1024 });
    if (wp.status !== 0) throw new Error(`wasm-tools print failed on ${wf}: ${wp.stderr}`);
    // Precompile this exact .wasm -> .cwasm so WAT and objdump match 1-to-1!
    const cw = `${wf}.cwasm`;
    const pc = spawnSync(WASMTIME_BIN, ["precompile", "--wasm", wf, "--out", cw], {
      encoding: "utf8",
      maxBuffer: 16 * 1024 * 1024,
    });
    let asm = "";
    if (pc.status === 0 && existsSync(cw)) {
      const od = spawnSync(OBJDUMP, ["-d", cw], { encoding: "utf8", maxBuffer: 32 * 1024 * 1024 });
      if (od.status === 0) asm = od.stdout;
    }
    modules.push({ file: wf, wat: wp.stdout, asm });
  }

  // Fallback: if precompile didn't emit asm (e.g. feature flag diff), also include aotDir cwasms
  let aotAsmAll = "";
  for (const cw of cwasmFiles) {
    const od = spawnSync(OBJDUMP, ["-d", cw], { encoding: "utf8", maxBuffer: 32 * 1024 * 1024 });
    if (od.status === 0) aotAsmAll += `\n; === ${cw} ===\n` + od.stdout;
  }

  return {
    stdout: r.stdout,
    modules,
    allWat: modules.map((m) => m.wat).join("\n"),
    allAsm: modules.map((m) => m.asm).join("\n") + "\n" + aotAsmAll,
  };
}

function check(results, id, desc, ok, detail) {
  results.push({ id, desc, ok: Boolean(ok), detail });
}

export function runCodegenObjdumpChecks() {
  const workDir = mkdtempSync(join(tmpdir(), "kwemu-w17-codegen-"));
  const results = [];

  try {
    // 1. UMULH / SMULH + ADCS / SBCS
    {
      const elf = compileMicro("cg_widemul_carry", MICRO_SOURCES.cg_widemul_carry, workDir);
      const d = dumpJitAndDisasm(elf, [], workDir, "widemul");
      const hasMulWideU = /\bi64\.mul_wide_u\b/.test(d.allWat);
      const hasMulWideS = /\bi64\.mul_wide_s\b/.test(d.allWat);
      const hasArmUmulh = /\bumulh\s+x\d+,\s*x\d+,\s*x\d+/i.test(d.allAsm);
      const hasArmSmulh = /\bsmulh\s+x\d+,\s*x\d+,\s*x\d+/i.test(d.allAsm);
      const hasAdd128 = /\bi64\.add128\b/.test(d.allWat);
      const hasSub128 = /\bi64\.sub128\b/.test(d.allWat);
      check(
        results,
        "CG-1a",
        "UMULH/SMULH -> WAT i64.mul_wide_{u,s} + ARM64 umulh/smulh",
        hasMulWideU && hasMulWideS && hasArmUmulh && hasArmSmulh,
        `wat(wide_u=${hasMulWideU},wide_s=${hasMulWideS}) asm(umulh=${hasArmUmulh},smulh=${hasArmSmulh}) mods=${d.modules.length}`,
      );
      check(
        results,
        "CG-1b",
        "ADCS/SBCS -> WAT i64.add128 / i64.sub128",
        hasAdd128 && hasSub128,
        `wat(add128=${hasAdd128},sub128=${hasSub128})`,
      );
    }

    // 2. REV / RBIT -> i8x16.swizzle / i8x16.relaxed_swizzle (compact <= 20 ops, no 66-op scalar loop)
    {
      const elf = compileMicro("cg_rev_rbit", MICRO_SOURCES.cg_rev_rbit, workDir);
      const d = dumpJitAndDisasm(elf, [], workDir, "rev_rbit");
      const swizzleMatches = d.allWat.match(/\bi8x16\.(?:relaxed_)?swizzle\b/g) ?? [];
      const shuffleMatches = d.allWat.match(/\bi8x16\.shuffle\b/g) ?? [];
      // Find the module containing swizzle and verify it does not use scalar 5-step mask-swap (0x5555555555555555)
      const hasScalarBitSwapConst = /i64\.const\s+6148914691236517205\b|0x5555555555555555/i.test(d.allWat);
      const swizzleMod = d.modules.find((m) => /\bi8x16\.(?:relaxed_)?swizzle\b/.test(m.wat));
      // Count v128/i8x16 ops in the RBIT+REV block (should be compact <= 20 ops for RBIT!)
      const v128OpCount = swizzleMod
        ? (swizzleMod.wat.match(/\b(?:i8x16|v128|i64x2)\.[a-z0-9_]+\b/g) ?? []).length
        : 999;
      check(
        results,
        "CG-2",
        "REV/RBIT -> WAT i8x16.(relaxed_)swizzle (compact <= 20 SIMD ops, 0 scalar 66-op swap)",
        swizzleMatches.length >= 2 && !hasScalarBitSwapConst && v128OpCount <= 20,
        `swizzle=${swizzleMatches.length} shuffle=${shuffleMatches.length} v128_ops=${v128OpCount} scalar_swap=${hasScalarBitSwapConst}`,
      );
    }

    // 3. FMLA / SDOT / TBL / FMIN (--fast-fp) -> relaxed_madd / relaxed_dot / relaxed_swizzle / relaxed_min + ARM64 fmla/sdot/tbl/fmin
    {
      const elf = compileMicro("cg_rsimd_fp", MICRO_SOURCES.cg_rsimd_fp, workDir);
      const d = dumpJitAndDisasm(elf, ["--fast-fp"], workDir, "rsimd_fp");
      const wMadd = /\bf32x4\.relaxed_madd\b/.test(d.allWat);
      const wDot = /\bi32x4\.relaxed_dot_i8x16_i7x16_add_s\b|\bi32x4\.dot_i16x8_s\b/.test(d.allWat);
      const wSwiz = /\bi8x16\.relaxed_swizzle\b|\bi8x16\.swizzle\b/.test(d.allWat);
      const wMin = /\bf32x4\.relaxed_min\b|\bf32x4\.min\b/.test(d.allWat);
      const aFmla = /\bfmla\s+v\d+\.4s/i.test(d.allAsm);
      const aSdot = /\bsdot\s+v\d+\.4s/i.test(d.allAsm);
      const aTbl = /\btbl\s+v\d+\.16b/i.test(d.allAsm);
      const aFmin = /\bfmin(?:nm)?\s+v\d+\.4s/i.test(d.allAsm);
      check(
        results,
        "CG-3",
        "FMLA/SDOT/TBL/FMIN (--fast-fp) -> WAT relaxed_* + ARM64 fmla/sdot/tbl/fmin",
        wMadd && wDot && wSwiz && wMin && aFmla && aSdot && aTbl && aFmin,
        `wat(madd=${wMadd},dot=${wDot},swiz=${wSwiz},min=${wMin}) asm(fmla=${aFmla},sdot=${aSdot},tbl=${aTbl},fmin=${aFmin})`,
      );
    }

    // 4. UP (!CAP_SHARED) DMB/CAS/LDADD/LDAXR+ADD+STLXR -> 0 atomic.* / 0 atomic.fence in WAT & 0 dmb/ldaxr/cas in ARM64
    {
      const elf = compileMicro("cg_up_atomic", MICRO_SOURCES.cg_up_atomic, workDir);
      const d = dumpJitAndDisasm(elf, [], workDir, "up_atomic");
      const watAtomics = d.allWat.match(/\b(?:memory\.atomic\.|i(?:32|64)\.atomic\.)[a-z0-9_.]+\b/g) ?? [];
      const watFences = d.allWat.match(/\batomic\.fence\b/g) ?? [];
      const asmDmb = d.allAsm.match(/^\s*[0-9a-f]+:\s+[0-9a-f]+\s+dmb\b/gim) ?? [];
      const asmLdaxr = d.allAsm.match(/^\s*[0-9a-f]+:\s+[0-9a-f]+\s+ldaxr\b/gim) ?? [];
      const asmCas = d.allAsm.match(/^\s*[0-9a-f]+:\s+[0-9a-f]+\s+cas(?:a|l|al)?\b/gim) ?? [];
      check(
        results,
        "CG-4",
        "UP (!CAP_SHARED) DMB/CAS/LDADD/LLSC -> 0 atomic.*/fence in WAT, 0 dmb/ldaxr/cas in ARM64",
        d.modules.length > 0 && watAtomics.length === 0 && watFences.length === 0 &&
          asmDmb.length === 0 && asmLdaxr.length === 0 && asmCas.length === 0,
        `mods=${d.modules.length} wat(atomic=${watAtomics.length},fence=${watFences.length}) asm(dmb=${asmDmb.length},ldaxr=${asmLdaxr.length},cas=${asmCas.length})`,
      );
    }

    // 5. memory 1 guest loads (offset < 32 MiB) -> 0 b.hs/b.hi/udf Wasm bounds checks in ARM64 hot loop!
    {
      const elf = compileMicro("cg_mem1_bounds", MICRO_SOURCES.cg_mem1_bounds, workDir);
      const d = dumpJitAndDisasm(elf, [], workDir, "mem1_bounds");
      // Pick hot modules that actually emit memory 1 guest loads (`i64.load 1`)
      const mem1Mods = d.modules.filter((m) => /\bi64\.load\s+1\b/.test(m.wat));
      let mem1LoadsFound = 0;
      let boundsBhs = 0;
      let boundsBhi = 0;
      let boundsUdf = 0;
      for (const m of mem1Mods) {
        // Extract ONLY `<wasm[0]::function[0]>:` body (exclude Wasmtime trampolines)
        const fnBodyM = /<wasm\[0\]::function\[0\]>:\n([\s\S]*?)(?=\n[0-9a-f]+ <|$)/.exec(m.asm);
        if (!fnBodyM) continue;
        const lines = fnBodyM[1].split("\n").filter((l) => /^\s*[0-9a-f]+:\s+[0-9a-f]+\s+/.test(l));
        // Find the hot backward loop (`b 0x<hdr>`) containing the `memory 1` guest loads
        // (`ldr x?, [x_mem1, w?, uxtw]`). Exclude epilogue `call_indirect` table bounds checks!
        const pcToIdx = new Map();
        for (let i = 0; i < lines.length; i++) {
          const pm = /^\s*([0-9a-f]+):/.exec(lines[i]);
          if (pm) pcToIdx.set(parseInt(pm[1], 16), i);
        }
        let loopLo = -1;
        let loopHi = -1;
        for (let i = 0; i < lines.length; i++) {
          const bm = /^\s*([0-9a-f]+):\s+[0-9a-f]+\s+b\s+0x([0-9a-f]+)/.exec(lines[i]);
          if (bm) {
            const curPc = parseInt(bm[1], 16);
            const dstPc = parseInt(bm[2], 16);
            if (dstPc < curPc && pcToIdx.has(dstPc)) {
              const candLo = pcToIdx.get(dstPc);
              const loadsInLoop = lines.slice(candLo, i + 1).filter((l) => /\bldr\s+x\d+,\s*\[x\d+,\s*w\d+,\s*uxtw\]/.test(l)).length;
              if (loadsInLoop >= 4) {
                loopLo = candLo;
                loopHi = i;
                mem1LoadsFound += loadsInLoop;
                break;
              }
            }
          }
        }
        if (loopLo >= 0 && loopHi > loopLo) {
          for (let i = loopLo; i <= loopHi; i++) {
            if (/\bb\.hs\b/i.test(lines[i])) boundsBhs++;
            if (/\bb\.hi\b/i.test(lines[i])) boundsBhi++;
            if (/\budf\b/i.test(lines[i])) boundsUdf++;
          }
        }
      }
      check(
        results,
        "CG-5",
        "memory 1 guest load loop -> 0 b.hs/b.hi/udf Wasm bounds checks in ARM64 .cwasm",
        mem1Mods.length > 0 && mem1LoadsFound >= 4 && boundsBhs === 0 && boundsBhi === 0 && boundsUdf === 0,
        `mem1_mods=${mem1Mods.length} mem1_loads=${mem1LoadsFound} loop_b.hs=${boundsBhs} loop_b.hi=${boundsBhi} loop_udf=${boundsUdf}`,
      );
    }

    // 6. elf-aot structural checks (.rodata folding / memory 2 with 0 store 2, return_call/call_ref, tiny leaf expansion & spill bounds)
    {
      const elf = compileMicro("cg_elf_aot_struct", MICRO_SOURCES.cg_elf_aot_struct, workDir);
      const packDir = join(workDir, "elf_aot_pack");
      const pk = spawnSync("node", [PACK_MJS, "--out", packDir, "--no-opt", elf], {
        encoding: "utf8",
        maxBuffer: 32 * 1024 * 1024,
      });
      if (pk.status !== 0) {
        check(results, "CG-6", "elf-aot structural WAT + .cwasm check", false, `pack.mjs failed: ${pk.stderr.slice(0, 200)}`);
      } else {
        const packWasm = readdirSync(packDir).find((f) => f.endsWith(".wasm"));
        const packManifest = readdirSync(packDir).find((f) => f.endsWith(".manifest.json"));
        const wasmPath = join(packDir, packWasm);
        const manifest = JSON.parse(readFileSync(join(packDir, packManifest), "utf8"));
        const wp = spawnSync(WASM_TOOLS, ["print", wasmPath], { encoding: "utf8", maxBuffer: 64 * 1024 * 1024 });
        const wat = wp.stdout;

        // 6a. .rodata memory 2 check: if memory 2 exists, MUST have 0 stores to memory 2!
        const hasMem2 = /\(memory\s+\(;2;\)/.test(wat);
        const storeMem2 = (wat.match(/\b(?:i32|i64|f32|f64|v128)\.store(?:8|16|32)?\s+2\b/g) ?? []).length;
        // 6b. return_call / call_ref presence
        const retCalls = (wat.match(/\breturn_call(?:_indirect|_ref)?\b/g) ?? []).length;
        const callRefs = (wat.match(/\bcall_ref\b/g) ?? []).length;

        // 6c. Precompile pack .wasm -> .cwasm and inspect pure_leaf_mix expansion & stack spills!
        const cwPath = join(packDir, "pack.cwasm");
        const pc = spawnSync(WASMTIME_BIN, ["precompile", "--wasm", wasmPath, "--out", cwPath], {
          encoding: "utf8",
          maxBuffer: 32 * 1024 * 1024,
        });
        let leafAsmInsns = -1;
        let leafSpills = -1;
        let leafNameFound = "";
        if (pc.status === 0 && existsSync(cwPath)) {
          const od = spawnSync(OBJDUMP, ["-d", cwPath], { encoding: "utf8", maxBuffer: 64 * 1024 * 1024 });
          // Find pure_leaf_mix export index in WAT
          const expMatch = wat.match(/\(export\s+"([^"]*pure_leaf_mix[^"]*)"\s+\(func\s+(\d+)\)\)/);
          const fnList = manifest.functions ?? [];
          const leafMeta = fnList.find((f) => (f.name ?? "").includes("pure_leaf_mix"));
          // Map export func index -> disassembly section `<wasm[0]::function[N]>:`
          // Note: Wasm function indices include imports; objdump function[k] is defined-function index (funcIdx - numImports).
          const numImports = (wat.match(/\(import\s+"[^"]+"\s+"[^"]+"\s+\(func\b/g) ?? []).length;
          let targetDefIdx = -1;
          if (expMatch) {
            leafNameFound = expMatch[1];
            targetDefIdx = Number(expMatch[2]) - numImports;
          } else if (leafMeta && leafMeta.export_name) {
            const m2 = wat.match(new RegExp(`\\(export\\s+"${leafMeta.export_name}"\\s+\\(func\\s+(\\d+)\\)\\)`));
            if (m2) {
              leafNameFound = leafMeta.export_name;
              targetDefIdx = Number(m2[1]) - numImports;
            }
          }
          if (targetDefIdx >= 0 && od.status === 0) {
            const reFn = new RegExp(
              `<wasm\\[0\\]::function\\[${targetDefIdx}\\]>:\\n([\\s\\S]*?)(?=\\n[0-9a-f]+ <|$)`,
            );
            const fm = reFn.exec(od.stdout);
            if (fm) {
              const insnLines = fm[1].split("\n").filter((l) => /^\s*[0-9a-f]+:\s+[0-9a-f]+\s+/.test(l));
              leafAsmInsns = insnLines.length;
              // Count stack spills (`str/stur ... [sp` excluding prologue stp callee-saves)
              leafSpills = insnLines.filter((l) => /\b(?:str|stur)\s+[^\n]*\[sp/.test(l)).length;
            }
          }
        }

        check(
          results,
          "CG-6a",
          "elf-aot .rodata / memory 2 immutability (0 store to mem2) & return_call/call_ref",
          storeMem2 === 0 && (retCalls > 0 || callRefs > 0),
          `mem2=${hasMem2} store_mem2=${storeMem2} return_call=${retCalls} call_ref=${callRefs}`,
        );
        check(
          results,
          "CG-6b",
          "elf-aot pure_leaf_mix (<= 32 A64 insns) expansion & stack-spill regression bound",
          leafAsmInsns > 0 && leafAsmInsns <= 96 && leafSpills <= 8,
          `export=${leafNameFound || "not-found"} arm64_insns=${leafAsmInsns} (limit<=96) sp_spills=${leafSpills} (limit<=8)`,
        );
      }
    }
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }

  return results;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const results = runCodegenObjdumpChecks();
  let failed = 0;
  console.log("=== Wave 17 Codegen & objdump Verification Matrix ===");
  for (const r of results) {
    console.log(`${r.ok ? "PASS" : "FAIL"}  ${r.id.padEnd(6)} ${r.desc} | ${r.detail}`);
    if (!r.ok) failed++;
  }
  if (failed > 0) {
    console.error(`${failed}/${results.length} codegen/objdump check(s) FAILED`);
    process.exit(1);
  }
  console.log(`ALL ${results.length}/${results.length} codegen/objdump checks PASSED`);
}
