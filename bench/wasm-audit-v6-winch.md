# Wasm JIT Codegen Audit

- **Directory**: `/tmp/kwemu-v6-winch`
- **Timestamp**: 2026-12-25T23:11:49.444Z
- **Modules**: 570 (3.42 MiB total)
- **Functions**: 570 (code section: 3.38 MiB)
- **Total decoded Wasm instructions**: 1,742,112
- **Memory mode**: 0 memory64 / 570 memory32 (0 shared)

## Module & Code Size Distribution

| Metric | Min | p25 | Median | p75 | p95 | Max | Mean | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Module size (B) | 492 | 1364 | 3515 | 9542 | 20530 | 30532 | 6284.5 | 3582146 |
| Code section (B) | 418 | 1290 | 3441 | 9468 | 20456 | 30458 | 6210.5 | 3539966 |

## Local Variables by Wasm Type

| Wasm Type | Total Locals | Share | Median / Fn | p95 / Fn | Max / Fn |
| --- | ---: | ---: | ---: | ---: | ---: |
| `i32` | 9,435 | 29.9% | 15.0 | 33.0 | 36 |
| `i64` | 19,637 | 62.3% | 34.0 | 52.5 | 69 |
| `f32` | 664 | 2.1% | 0.0 | 10.0 | 30 |
| `f64` | 349 | 1.1% | 0.0 | 3.0 | 15 |
| `v128` | 1,420 | 4.5% | 0.0 | 14.0 | 53 |

## Opcode Category Breakdown

| Category | Count | Share |
| --- | ---: | ---: |
| locals | 599,753 | 34.43% |
| i64_alu | 472,753 | 27.14% |
| i32_alu | 382,360 | 21.95% |
| branches | 168,386 | 9.67% |
| loads | 74,201 | 4.26% |
| stores | 25,928 | 1.49% |
| simd_v128 | 9,977 | 0.57% |
| fp_scalar | 7,344 | 0.42% |
| calls | 1,410 | 0.08% |
| tail_calls | 0 | 0.00% |
| relaxed_simd | 0 | 0.00% |
| wide_mul | 0 | 0.00% |
| atomics | 0 | 0.00% |
| other | 0 | 0.00% |

### Feature & Lowering Counters

| Indicator | Total Ops | Modules Using |
| --- | ---: | ---: |
| simd_ops | 13,677 | 169 / 570 |
| relaxed_simd_ops | 0 | 0 / 570 |
| wide_mul_ops | 0 | 0 / 570 |
| tail_call_ops | 0 | 0 / 570 |
| br_table_ops | 312 | 312 / 570 |
| mem32_addr_wraps | 339 | 98 / 570 |
| total_i32_wraps | 45,493 | 570 / 570 |
| atomic_ops | 0 | 0 / 570 |

## Top 25 Wasm Opcodes

| Rank | Opcode | Count | Share |
| ---: | --- | ---: | ---: |
| 1 | `local.get` | 366,600 | 21.04% |
| 2 | `i64.const` | 223,555 | 12.83% |
| 3 | `local.set` | 186,956 | 10.73% |
| 4 | `i32.const` | 127,976 | 7.35% |
| 5 | `end` | 59,613 | 3.42% |
| 6 | `i32.or` | 51,005 | 2.93% |
| 7 | `i32.shl` | 49,173 | 2.82% |
| 8 | `if` | 47,475 | 2.73% |
| 9 | `local.tee` | 45,963 | 2.64% |
| 10 | `i32.wrap_i64` | 45,493 | 2.61% |
| 11 | `i64.load` | 43,616 | 2.50% |
| 12 | `i64.add` | 39,831 | 2.29% |
| 13 | `br` | 39,762 | 2.28% |
| 14 | `i64.shr_u` | 35,932 | 2.06% |
| 15 | `i32.and` | 32,565 | 1.87% |
| 16 | `i32.add` | 31,239 | 1.79% |
| 17 | `i64.and` | 23,970 | 1.38% |
| 18 | `i64.extend_i32_u` | 22,160 | 1.27% |
| 19 | `i64.ne` | 21,396 | 1.23% |
| 20 | `i32.load` | 20,194 | 1.16% |
| 21 | `i64.xor` | 18,580 | 1.07% |
| 22 | `i64.store` | 15,147 | 0.87% |
| 23 | `i64.eqz` | 14,904 | 0.86% |
| 24 | `i64.lt_s` | 14,846 | 0.85% |
| 25 | `i64.sub` | 11,816 | 0.68% |

## Branch Hint Section Audit (`metadata.code.branch_hint`)

- **Modules with branch hints**: 0 / 570
- **Total hints**: 0
- **Valid modules**: 570 / 570 (0 invalid)
- **Overhead bytes**: 0 B (0.00% of total module bytes)

## Feature Compatibility Matrix (`wasm-tools validate`)

| Profile | Valid | Invalid | Pass Rate | Top Rejection Reason |
| --- | ---: | ---: | ---: | --- |
| Winch-aarch64 (Wasmtime 52+: mem64+simd, no relaxed-simd/tail/wide-mul/threads) | 570 | 0 | 100.0% | - |
| Winch-aarch64 (mem32+simd, no mem64/relaxed-simd/tail/wide-mul/threads) | 570 | 0 | 100.0% | - |
| Cranelift (Wasmtime 52+ full) | 570 | 0 | 100.0% | - |
| V8 (Node 24) | 570 | 0 | 100.0% | - |

