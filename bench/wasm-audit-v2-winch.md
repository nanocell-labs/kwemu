# Wasm JIT Codegen Audit

- **Directory**: `/tmp/kwemu-v2-winch`
- **Timestamp**: 2026-12-25T20:25:58.623Z
- **Modules**: 614 (3.63 MiB total)
- **Functions**: 614 (code section: 3.59 MiB)
- **Total decoded Wasm instructions**: 1,874,309
- **Memory mode**: 0 memory64 / 614 memory32 (0 shared)

## Module & Code Size Distribution

| Metric | Min | p25 | Median | p75 | p95 | Max | Mean | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Module size (B) | 441 | 1404 | 3569 | 9287 | 19218 | 31184 | 6201.9 | 3807986 |
| Code section (B) | 367 | 1330 | 3495 | 9213 | 19144 | 31110 | 6127.9 | 3762550 |

## Local Variables by Wasm Type

| Wasm Type | Total Locals | Share | Median / Fn | p95 / Fn | Max / Fn |
| --- | ---: | ---: | ---: | ---: | ---: |
| `i32` | 9,807 | 30.0% | 15.0 | 31.0 | 36 |
| `i64` | 20,909 | 64.0% | 34.0 | 51.4 | 71 |
| `f32` | 289 | 0.9% | 0.0 | 3.0 | 23 |
| `f64` | 172 | 0.5% | 0.0 | 3.0 | 15 |
| `v128` | 1,506 | 4.6% | 0.0 | 14.0 | 53 |

## Opcode Category Breakdown

| Category | Count | Share |
| --- | ---: | ---: |
| locals | 641,386 | 34.22% |
| i64_alu | 630,241 | 33.63% |
| i32_alu | 312,205 | 16.66% |
| branches | 167,867 | 8.96% |
| loads | 74,848 | 3.99% |
| stores | 26,927 | 1.44% |
| simd_v128 | 10,415 | 0.56% |
| fp_scalar | 8,889 | 0.47% |
| calls | 1,531 | 0.08% |
| tail_calls | 0 | 0.00% |
| relaxed_simd | 0 | 0.00% |
| wide_mul | 0 | 0.00% |
| atomics | 0 | 0.00% |
| other | 0 | 0.00% |

### Feature & Lowering Counters

| Indicator | Total Ops | Modules Using |
| --- | ---: | ---: |
| simd_ops | 14,184 | 174 / 614 |
| relaxed_simd_ops | 0 | 0 / 614 |
| wide_mul_ops | 0 | 0 / 614 |
| tail_call_ops | 0 | 0 / 614 |
| br_table_ops | 384 | 384 / 614 |
| mem32_addr_wraps | 1,033 | 497 / 614 |
| total_i32_wraps | 51,719 | 614 / 614 |
| atomic_ops | 0 | 0 / 614 |

## Top 25 Wasm Opcodes

| Rank | Opcode | Count | Share |
| ---: | --- | ---: | ---: |
| 1 | `local.get` | 402,132 | 21.45% |
| 2 | `i64.const` | 275,174 | 14.68% |
| 3 | `local.set` | 200,509 | 10.70% |
| 4 | `i32.const` | 97,657 | 5.21% |
| 5 | `end` | 59,702 | 3.19% |
| 6 | `i64.shr_u` | 56,771 | 3.03% |
| 7 | `i32.wrap_i64` | 51,719 | 2.76% |
| 8 | `i64.add` | 47,277 | 2.52% |
| 9 | `if` | 46,917 | 2.50% |
| 10 | `i64.load` | 44,320 | 2.36% |
| 11 | `i64.and` | 42,383 | 2.26% |
| 12 | `br` | 38,989 | 2.08% |
| 13 | `i32.or` | 38,709 | 2.07% |
| 14 | `local.tee` | 38,413 | 2.05% |
| 15 | `i64.extend_i32_u` | 36,513 | 1.95% |
| 16 | `i32.shl` | 32,051 | 1.71% |
| 17 | `i64.shl` | 29,233 | 1.56% |
| 18 | `i32.and` | 27,902 | 1.49% |
| 19 | `i32.add` | 27,673 | 1.48% |
| 20 | `i64.xor` | 24,576 | 1.31% |
| 21 | `i64.or` | 24,375 | 1.30% |
| 22 | `i64.eqz` | 23,040 | 1.23% |
| 23 | `i64.ne` | 20,341 | 1.09% |
| 24 | `i32.load` | 19,721 | 1.05% |
| 25 | `i64.store` | 15,585 | 0.83% |

## Branch Hint Section Audit (`metadata.code.branch_hint`)

- **Modules with branch hints**: 0 / 614
- **Total hints**: 0
- **Valid modules**: 614 / 614 (0 invalid)
- **Overhead bytes**: 0 B (0.00% of total module bytes)

## Feature Compatibility Matrix (`wasm-tools validate`)

| Profile | Valid | Invalid | Pass Rate | Top Rejection Reason |
| --- | ---: | ---: | ---: | --- |
| Winch-aarch64 (Wasmtime 52+: mem64+simd, no relaxed-simd/tail/wide-mul/threads) | 614 | 0 | 100.0% | - |
| Winch-aarch64 (mem32+simd, no mem64/relaxed-simd/tail/wide-mul/threads) | 614 | 0 | 100.0% | - |
| Cranelift (Wasmtime 52+ full) | 614 | 0 | 100.0% | - |
| V8 (Node 24) | 614 | 0 | 100.0% | - |

