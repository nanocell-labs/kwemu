// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/*
 * Real-world E2E workload: QuickJS embedded JavaScript engine.
 * Exercises JS bytecode compilation, VM dispatch, JSON parse/stringify,
 * RegExp engine, recursive AST evaluator, TypedArray FFT + sieve + matrix ops,
 * closures/classes/GC pressure, and Map/Set sorting.
 */
#include "e2e_common.h"
#include "quickjs.h"

static const char *kWorkloadJS =
"(function(scale) {\n"
"  'use strict';\n"
"  // Deterministic xorshift32 PRNG (no Date/Math.random)\n"
"  let seed = 0x13579bdf | 0;\n"
"  function nextU32() {\n"
"    let x = seed | 0;\n"
"    x ^= x << 13;\n"
"    x ^= x >>> 17;\n"
"    x ^= x << 5;\n"
"    seed = x | 0;\n"
"    return x >>> 0;\n"
"  }\n"
"  let h1 = 0x811c9dc5 >>> 0;\n"
"  let h2 = 0x9e3779b9 >>> 0;\n"
"  function mix(v) {\n"
"    v = v >>> 0;\n"
"    h1 = Math.imul(h1 ^ v, 0x01000193) >>> 0;\n"
"    h2 = ((h2 << 7) | (h2 >>> 25)) ^ Math.imul(v ^ 0x85ebca6b, 0xc2b2ae35);\n"
"    h2 = h2 >>> 0;\n"
"  }\n"
"  function mixStr(s) {\n"
"    for (let i = 0; i < s.length; i++) mix(s.charCodeAt(i));\n"
"    mix(s.length);\n"
"  }\n"
"\n"
"  // 1. JSON parse/stringify + object graph manipulation\n"
"  const jsonRounds = 18 * scale;\n"
"  for (let r = 0; r < jsonRounds; r++) {\n"
"    const obj = { id: r, tag: 'batch_' + (r % 7), items: [], meta: { ok: true, ratio: (r + 1) * 0.125 } };\n"
"    for (let j = 0; j < 24; j++) {\n"
"      const v = nextU32();\n"
"      obj.items.push({ k: 'k' + (v & 63), val: (v >>> 8) & 1023, flags: [(v & 1) !== 0, (v & 2) !== 0] });\n"
"    }\n"
"    const s = JSON.stringify(obj);\n"
"    const parsed = JSON.parse(s);\n"
"    let acc = 0;\n"
"    for (let j = 0; j < parsed.items.length; j++) {\n"
"      acc = (acc + parsed.items[j].val * (j + 1)) | 0;\n"
"    }\n"
"    mix(s.length);\n"
"    mix(acc);\n"
"  }\n"
"\n"
"  // 2. RegExp compilation + matching + replace\n"
"  const reLog = /^\\[(\\d{4})-(\\d{2})\\]\\s+(INFO|WARN|ERR)\\s+([a-z_]+)=([0-9a-f]+)\\s+ms=(\\d+)$/;\n"
"  const reTok = /([a-zA-Z_][a-zA-Z0-9_]*)|(\\d+)|([+\\-*/=()])/g;\n"
"  const levels = ['INFO', 'WARN', 'ERR'];\n"
"  const keys = ['rpc_lat', 'db_scan', 'cache_hit', 'gc_pause', 'tx_commit'];\n"
"  let reHits = 0;\n"
"  for (let i = 0; i < 160 * scale; i++) {\n"
"    const v = nextU32();\n"
"    const line = '[2026-' + String((i % 12) + 1).padStart(2, '0') + '] ' +\n"
"      levels[v % 3] + ' ' + keys[(v >>> 4) % 5] + '=' + (v & 0xffff).toString(16) + ' ms=' + ((v >>> 16) % 999);\n"
"    const m = reLog.exec(line);\n"
"    if (m) {\n"
"      reHits++;\n"
"      mix(parseInt(m[5], 16) ^ parseInt(m[6], 10));\n"
"    }\n"
"    const expr = 'alpha_' + (i & 7) + ' = (beta + ' + (i * 3) + ') * gamma_2 - ' + (v & 255);\n"
"    let tokCount = 0;\n"
"    reTok.lastIndex = 0;\n"
"    while (reTok.exec(expr) !== null) tokCount++;\n"
"    mix(tokCount);\n"
"  }\n"
"  mix(reHits);\n"
"\n"
"  // 3. Recursive AST builder + tree-walking interpreter + closures\n"
"  class Node {\n"
"    constructor(op, a, b) { this.op = op; this.a = a; this.b = b; }\n"
"  }\n"
"  function buildAst(depth) {\n"
"    if (depth <= 0) {\n"
"      const r = nextU32();\n"
"      return (r & 1) ? new Node('var', r & 7, null) : new Node('lit', ((r >>> 2) % 31) - 15, null);\n"
"    }\n"
"    const ops = ['add', 'sub', 'mul', 'xor', 'max'];\n"
"    const op = ops[nextU32() % ops.length];\n"
"    return new Node(op, buildAst(depth - 1), buildAst(depth - 1));\n"
"  }\n"
"  function evalAst(n, env) {\n"
"    switch (n.op) {\n"
"      case 'lit': return n.a;\n"
"      case 'var': return env[n.a];\n"
"      case 'add': return (evalAst(n.a, env) + evalAst(n.b, env)) | 0;\n"
"      case 'sub': return (evalAst(n.a, env) - evalAst(n.b, env)) | 0;\n"
"      case 'mul': return Math.imul(evalAst(n.a, env), evalAst(n.b, env));\n"
"      case 'xor': return (evalAst(n.a, env) ^ evalAst(n.b, env)) | 0;\n"
"      default: {\n"
"        const x = evalAst(n.a, env), y = evalAst(n.b, env);\n"
"        return x > y ? x : y;\n"
"      }\n"
"    }\n"
"  }\n"
"  const env = new Int32Array(8);\n"
"  for (let t = 0; t < 24 * scale; t++) {\n"
"    const ast = buildAst(5);\n"
"    for (let k = 0; k < 8; k++) env[k] = (nextU32() & 255) - 128;\n"
"    for (let k = 0; k < 6; k++) {\n"
"      env[k & 7] = (env[k & 7] + k + 3) | 0;\n"
"      mix(evalAst(ast, env));\n"
"    }\n"
"  }\n"
"\n"
"  // 4. TypedArray radix-2 FFT + prime sieve + dense matrix multiply\n"
"  const N = 256;\n"
"  const re = new Float64Array(N);\n"
"  const im = new Float64Array(N);\n"
"  for (let rep = 0; rep < 6 * scale; rep++) {\n"
"    for (let i = 0; i < N; i++) {\n"
"      re[i] = Math.sin((i + rep) * 0.17) + 0.5 * Math.cos(i * 0.43);\n"
"      im[i] = 0.25 * Math.sin(i * 0.29 - rep * 0.1);\n"
"    }\n"
"    for (let i = 1, j = 0; i < N; i++) {\n"
"      let bit = N >> 1;\n"
"      for (; j & bit; bit >>= 1) j ^= bit;\n"
"      j ^= bit;\n"
"      if (i < j) {\n"
"        let t = re[i]; re[i] = re[j]; re[j] = t;\n"
"        t = im[i]; im[i] = im[j]; im[j] = t;\n"
"      }\n"
"    }\n"
"    for (let len = 2; len <= N; len <<= 1) {\n"
"      const ang = -2.0 * Math.PI / len;\n"
"      const wlenRe = Math.cos(ang), wlenIm = Math.sin(ang);\n"
"      for (let i = 0; i < N; i += len) {\n"
"        let wRe = 1.0, wIm = 0.0;\n"
"        const half = len >> 1;\n"
"        for (let j = 0; j < half; j++) {\n"
"          const uRe = re[i + j], uIm = im[i + j];\n"
"          const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;\n"
"          const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;\n"
"          re[i + j] = uRe + vRe; im[i + j] = uIm + vIm;\n"
"          re[i + j + half] = uRe - vRe; im[i + j + half] = uIm - vIm;\n"
"          const nwRe = wRe * wlenRe - wIm * wlenIm;\n"
"          wIm = wRe * wlenIm + wIm * wlenRe;\n"
"          wRe = nwRe;\n"
"        }\n"
"      }\n"
"    }\n"
"    let magSum = 0;\n"
"    for (let i = 0; i < N; i++) magSum += re[i] * re[i] + im[i] * im[i];\n"
"    mix(Math.round(magSum * 100) | 0);\n"
"  }\n"
"\n"
"  // Prime sieve in Uint8Array\n"
"  const limit = 4000;\n"
"  const sieve = new Uint8Array(limit + 1);\n"
"  for (let rep = 0; rep < 4 * scale; rep++) {\n"
"    sieve.fill(1);\n"
"    sieve[0] = 0; sieve[1] = 0;\n"
"    for (let p = 2; p * p <= limit; p++) {\n"
"      if (sieve[p]) {\n"
"        for (let m = p * p; m <= limit; m += p) sieve[m] = 0;\n"
"      }\n"
"    }\n"
"    let cnt = 0, psum = 0;\n"
"    for (let i = 2; i <= limit; i++) if (sieve[i]) { cnt++; psum = (psum + i) | 0; }\n"
"    mix(cnt); mix(psum);\n"
"  }\n"
"\n"
"  // 5. Closures, Map/Set, sorting & GC churn\n"
"  const freq = new Map();\n"
"  const uniq = new Set();\n"
"  const fns = [];\n"
"  for (let i = 0; i < 32; i++) {\n"
"    const bias = (i * 17 + 5) | 0;\n"
"    fns.push((x) => (Math.imul(x, bias) ^ (x >>> 3)) | 0);\n"
"  }\n"
"  for (let round = 0; round < 10 * scale; round++) {\n"
"    const arr = [];\n"
"    for (let i = 0; i < 120; i++) {\n"
"      const r = nextU32();\n"
"      const key = 'sym_' + (r % 97);\n"
"      const score = fns[r & 31](r & 0xffff);\n"
"      freq.set(key, (freq.get(key) || 0) + 1);\n"
"      uniq.add(key);\n"
"      arr.push({ key, score, idx: i });\n"
"    }\n"
"    arr.sort((a, b) => (a.score - b.score) || (a.idx - b.idx));\n"
"    for (let i = 0; i < arr.length; i += 5) {\n"
"      mix(arr[i].score);\n"
"      mixStr(arr[i].key);\n"
"    }\n"
"  }\n"
"  mix(freq.size);\n"
"  mix(uniq.size);\n"
"\n"
"  return (h1.toString(16).padStart(8, '0') + h2.toString(16).padStart(8, '0'));\n"
"})(E2E_SCALE);\n";

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);

    JSRuntime *rt = JS_NewRuntime();
    if (!rt) {
        fprintf(stderr, "e2e_quickjs: JS_NewRuntime failed\n");
        return 1;
    }
    JS_SetMemoryLimit(rt, 64 * 1024 * 1024);
    JS_SetMaxStackSize(rt, 2 * 1024 * 1024);

    JSContext *ctx = JS_NewContext(rt);
    if (!ctx) {
        fprintf(stderr, "e2e_quickjs: JS_NewContext failed\n");
        JS_FreeRuntime(rt);
        return 2;
    }

    JSValue global = JS_GetGlobalObject(ctx);
    JS_SetPropertyStr(ctx, global, "E2E_SCALE", JS_NewInt32(ctx, scale));
    JS_FreeValue(ctx, global);

    JSValue val = JS_Eval(ctx, kWorkloadJS, strlen(kWorkloadJS), "workload.js", JS_EVAL_TYPE_GLOBAL);
    if (JS_IsException(val)) {
        JSValue exc = JS_GetException(ctx);
        const char *msg = JS_ToCString(ctx, exc);
        fprintf(stderr, "e2e_quickjs: JS exception: %s\n", msg ? msg : "(null)");
        if (msg) JS_FreeCString(ctx, msg);
        JS_FreeValue(ctx, exc);
        JS_FreeContext(ctx);
        JS_FreeRuntime(rt);
        return 3;
    }

    const char *res_str = JS_ToCString(ctx, val);
    if (!res_str || strlen(res_str) != 16) {
        fprintf(stderr, "e2e_quickjs: unexpected result '%s'\n", res_str ? res_str : "(null)");
        if (res_str) JS_FreeCString(ctx, res_str);
        JS_FreeValue(ctx, val);
        JS_FreeContext(ctx);
        JS_FreeRuntime(rt);
        return 4;
    }

    uint64_t h = fnv_str(fnv_init(), res_str);
    JS_FreeCString(ctx, res_str);
    JS_FreeValue(ctx, val);

    JS_RunGC(rt);
    JS_FreeContext(ctx);
    JS_FreeRuntime(rt);

    print_ok("e2e_quickjs", h);
    return 0;
}
