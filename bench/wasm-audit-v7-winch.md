# Wasm JIT Codegen Audit

- **Directory**: `/tmp/kwemu-v7-winch`
- **Timestamp**: 2026-12-26T00:29:28.961Z
- **Modules**: 570 (3.39 MiB total)
- **Functions**: 570 (code section: 3.35 MiB)
- **Total decoded Wasm instructions**: 1,730,590
- **Memory mode**: 0 memory64 / 570 memory32 (0 shared)

## Module & Code Size Distribution

| Metric | Min | p25 | Median | p75 | p95 | Max | Mean | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Module size (B) | 492 | 1364 | 3513 | 9546 | 20381 | 31194 | 6241.2 | 3557458 |
| Code section (B) | 418 | 1290 | 3439 | 9472 | 20307 | 31120 | 6167.2 | 3515278 |

## Local Variables by Wasm Type

| Wasm Type | Total Locals | Share | Median / Fn | p95 / Fn | Max / Fn |
| --- | ---: | ---: | ---: | ---: | ---: |
| `i32` | 9,395 | 29.8% | 15.0 | 33.0 | 40 |
| `i64` | 19,693 | 62.5% | 34.0 | 53.0 | 69 |
| `f32` | 664 | 2.1% | 0.0 | 10.0 | 30 |
| `f64` | 349 | 1.1% | 0.0 | 3.0 | 15 |
| `v128` | 1,420 | 4.5% | 0.0 | 14.0 | 53 |

## Opcode Category Breakdown

| Category | Count | Share |
| --- | ---: | ---: |
| locals | 596,395 | 34.46% |
| i64_alu | 469,143 | 27.11% |
| i32_alu | 378,210 | 21.85% |
| branches | 167,830 | 9.70% |
| loads | 74,201 | 4.29% |
| stores | 25,930 | 1.50% |
| simd_v128 | 10,744 | 0.62% |
| fp_scalar | 6,727 | 0.39% |
| calls | 1,410 | 0.08% |
| tail_calls | 0 | 0.00% |
| relaxed_simd | 0 | 0.00% |
| wide_mul | 0 | 0.00% |
| atomics | 0 | 0.00% |
| other | 0 | 0.00% |

### Feature & Lowering Counters

| Indicator | Total Ops | Modules Using |
| --- | ---: | ---: |
| simd_ops | 14,444 | 169 / 570 |
| relaxed_simd_ops | 0 | 0 / 570 |
| wide_mul_ops | 0 | 0 / 570 |
| tail_call_ops | 0 | 0 / 570 |
| br_table_ops | 312 | 312 / 570 |
| mem32_addr_wraps | 339 | 98 / 570 |
| total_i32_wraps | 47,649 | 570 / 570 |
| atomic_ops | 0 | 0 / 570 |

## Top 25 Wasm Opcodes

| Rank | Opcode | Count | Share |
| ---: | --- | ---: | ---: |
| 1 | `local.get` | 363,829 | 21.02% |
| 2 | `i64.const` | 221,797 | 12.82% |
| 3 | `local.set` | 185,405 | 10.71% |
| 4 | `i32.const` | 125,525 | 7.25% |
| 5 | `end` | 59,404 | 3.43% |
| 6 | `i32.or` | 49,533 | 2.86% |
| 7 | `i32.shl` | 47,817 | 2.76% |
| 8 | `i32.wrap_i64` | 47,649 | 2.75% |
| 9 | `if` | 47,266 | 2.73% |
| 10 | `local.tee` | 46,927 | 2.71% |
| 11 | `i64.load` | 43,616 | 2.52% |
| 12 | `i64.add` | 39,688 | 2.29% |
| 13 | `br` | 39,634 | 2.29% |
| 14 | `i64.shr_u` | 35,737 | 2.07% |
| 15 | `i32.and` | 32,802 | 1.90% |
| 16 | `i32.add` | 31,327 | 1.81% |
| 17 | `i64.and` | 23,353 | 1.35% |
| 18 | `i64.extend_i32_u` | 22,126 | 1.28% |
| 19 | `i64.ne` | 21,470 | 1.24% |
| 20 | `i32.load` | 20,194 | 1.17% |
| 21 | `i64.xor` | 18,537 | 1.07% |
| 22 | `i64.store` | 15,147 | 0.88% |
| 23 | `i64.eqz` | 14,891 | 0.86% |
| 24 | `i64.lt_s` | 14,808 | 0.86% |
| 25 | `i64.sub` | 11,703 | 0.68% |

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

