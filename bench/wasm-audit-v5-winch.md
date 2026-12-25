# Wasm JIT Codegen Audit

- **Directory**: `/tmp/kwemu-v5-winch`
- **Timestamp**: 2026-12-25T22:28:39.395Z
- **Modules**: 569 (3.43 MiB total)
- **Functions**: 569 (code section: 3.39 MiB)
- **Total decoded Wasm instructions**: 1,749,682
- **Memory mode**: 0 memory64 / 569 memory32 (0 shared)

## Module & Code Size Distribution

| Metric | Min | p25 | Median | p75 | p95 | Max | Mean | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Module size (B) | 497 | 1384 | 3551 | 9605 | 20535 | 31302 | 6318.0 | 3594918 |
| Code section (B) | 423 | 1310 | 3477 | 9531 | 20461 | 31228 | 6244.0 | 3552812 |

## Local Variables by Wasm Type

| Wasm Type | Total Locals | Share | Median / Fn | p95 / Fn | Max / Fn |
| --- | ---: | ---: | ---: | ---: | ---: |
| `i32` | 9,422 | 29.9% | 15.0 | 33.0 | 36 |
| `i64` | 19,661 | 62.4% | 34.0 | 52.6 | 69 |
| `f32` | 664 | 2.1% | 0.0 | 10.0 | 30 |
| `f64` | 349 | 1.1% | 0.0 | 3.0 | 15 |
| `v128` | 1,420 | 4.5% | 0.0 | 14.0 | 53 |

## Opcode Category Breakdown

| Category | Count | Share |
| --- | ---: | ---: |
| locals | 602,507 | 34.44% |
| i64_alu | 476,486 | 27.23% |
| i32_alu | 383,271 | 21.91% |
| branches | 169,079 | 9.66% |
| loads | 74,604 | 4.26% |
| stores | 25,954 | 1.48% |
| simd_v128 | 9,957 | 0.57% |
| fp_scalar | 6,414 | 0.37% |
| calls | 1,410 | 0.08% |
| tail_calls | 0 | 0.00% |
| relaxed_simd | 0 | 0.00% |
| wide_mul | 0 | 0.00% |
| atomics | 0 | 0.00% |
| other | 0 | 0.00% |

### Feature & Lowering Counters

| Indicator | Total Ops | Modules Using |
| --- | ---: | ---: |
| simd_ops | 13,606 | 159 / 569 |
| relaxed_simd_ops | 0 | 0 / 569 |
| wide_mul_ops | 0 | 0 / 569 |
| tail_call_ops | 0 | 0 / 569 |
| br_table_ops | 349 | 349 / 569 |
| mem32_addr_wraps | 598 | 351 / 569 |
| total_i32_wraps | 46,069 | 569 / 569 |
| atomic_ops | 0 | 0 / 569 |

## Top 25 Wasm Opcodes

| Rank | Opcode | Count | Share |
| ---: | --- | ---: | ---: |
| 1 | `local.get` | 368,302 | 21.05% |
| 2 | `i64.const` | 224,978 | 12.86% |
| 3 | `local.set` | 188,035 | 10.75% |
| 4 | `i32.const` | 128,363 | 7.34% |
| 5 | `end` | 59,787 | 3.42% |
| 6 | `i32.or` | 51,037 | 2.92% |
| 7 | `i32.shl` | 49,106 | 2.81% |
| 8 | `if` | 47,637 | 2.72% |
| 9 | `i32.wrap_i64` | 46,069 | 2.63% |
| 10 | `local.tee` | 45,921 | 2.62% |
| 11 | `i64.load` | 43,789 | 2.50% |
| 12 | `i64.add` | 40,025 | 2.29% |
| 13 | `br` | 39,658 | 2.27% |
| 14 | `i64.shr_u` | 36,145 | 2.07% |
| 15 | `i32.and` | 32,074 | 1.83% |
| 16 | `i32.add` | 31,169 | 1.78% |
| 17 | `i64.and` | 25,041 | 1.43% |
| 18 | `i64.extend_i32_u` | 21,861 | 1.25% |
| 19 | `i64.ne` | 21,331 | 1.22% |
| 20 | `i32.load` | 20,175 | 1.15% |
| 21 | `i64.xor` | 18,567 | 1.06% |
| 22 | `i64.eqz` | 15,924 | 0.91% |
| 23 | `i64.store` | 15,223 | 0.87% |
| 24 | `i64.lt_s` | 14,841 | 0.85% |
| 25 | `i64.sub` | 11,805 | 0.67% |

## Branch Hint Section Audit (`metadata.code.branch_hint`)

- **Modules with branch hints**: 0 / 569
- **Total hints**: 0
- **Valid modules**: 569 / 569 (0 invalid)
- **Overhead bytes**: 0 B (0.00% of total module bytes)

## Feature Compatibility Matrix (`wasm-tools validate`)

| Profile | Valid | Invalid | Pass Rate | Top Rejection Reason |
| --- | ---: | ---: | ---: | --- |
| Winch-aarch64 (Wasmtime 52+: mem64+simd, no relaxed-simd/tail/wide-mul/threads) | 569 | 0 | 100.0% | - |
| Winch-aarch64 (mem32+simd, no mem64/relaxed-simd/tail/wide-mul/threads) | 569 | 0 | 100.0% | - |
| Cranelift (Wasmtime 52+ full) | 569 | 0 | 100.0% | - |
| V8 (Node 24) | 569 | 0 | 100.0% | - |

