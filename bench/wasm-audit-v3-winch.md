# Wasm JIT Codegen Audit

- **Directory**: `/tmp/kwemu-v3-winch`
- **Timestamp**: 2026-12-25T21:06:16.455Z
- **Modules**: 569 (3.62 MiB total)
- **Functions**: 569 (code section: 3.58 MiB)
- **Total decoded Wasm instructions**: 1,866,354
- **Memory mode**: 0 memory64 / 569 memory32 (0 shared)

## Module & Code Size Distribution

| Metric | Min | p25 | Median | p75 | p95 | Max | Mean | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Module size (B) | 497 | 1432 | 3736 | 10213 | 22288 | 32424 | 6668.8 | 3794555 |
| Code section (B) | 423 | 1358 | 3662 | 10139 | 22214 | 32350 | 6594.8 | 3752449 |

## Local Variables by Wasm Type

| Wasm Type | Total Locals | Share | Median / Fn | p95 / Fn | Max / Fn |
| --- | ---: | ---: | ---: | ---: | ---: |
| `i32` | 9,535 | 30.7% | 16.0 | 33.0 | 36 |
| `i64` | 19,682 | 63.3% | 34.0 | 52.6 | 70 |
| `f32` | 280 | 0.9% | 0.0 | 3.0 | 23 |
| `f64` | 158 | 0.5% | 0.0 | 3.0 | 15 |
| `v128` | 1,421 | 4.6% | 0.0 | 14.0 | 53 |

## Opcode Category Breakdown

| Category | Count | Share |
| --- | ---: | ---: |
| locals | 638,964 | 34.24% |
| i64_alu | 590,447 | 31.64% |
| i32_alu | 346,065 | 18.54% |
| branches | 170,089 | 9.11% |
| loads | 75,162 | 4.03% |
| stores | 26,542 | 1.42% |
| simd_v128 | 10,298 | 0.55% |
| fp_scalar | 7,346 | 0.39% |
| calls | 1,441 | 0.08% |
| tail_calls | 0 | 0.00% |
| relaxed_simd | 0 | 0.00% |
| wide_mul | 0 | 0.00% |
| atomics | 0 | 0.00% |
| other | 0 | 0.00% |

### Feature & Lowering Counters

| Indicator | Total Ops | Modules Using |
| --- | ---: | ---: |
| simd_ops | 13,951 | 160 / 569 |
| relaxed_simd_ops | 0 | 0 / 569 |
| wide_mul_ops | 0 | 0 / 569 |
| tail_call_ops | 0 | 0 / 569 |
| br_table_ops | 349 | 349 / 569 |
| mem32_addr_wraps | 947 | 457 / 569 |
| total_i32_wraps | 43,509 | 569 / 569 |
| atomic_ops | 0 | 0 / 569 |

## Top 25 Wasm Opcodes

| Rank | Opcode | Count | Share |
| ---: | --- | ---: | ---: |
| 1 | `local.get` | 396,689 | 21.25% |
| 2 | `i64.const` | 260,947 | 13.98% |
| 3 | `local.set` | 193,999 | 10.39% |
| 4 | `i32.const` | 115,709 | 6.20% |
| 5 | `end` | 60,137 | 3.22% |
| 6 | `i64.shr_u` | 49,497 | 2.65% |
| 7 | `local.tee` | 47,997 | 2.57% |
| 8 | `if` | 47,981 | 2.57% |
| 9 | `i64.load` | 44,452 | 2.38% |
| 10 | `i64.add` | 44,148 | 2.37% |
| 11 | `i32.wrap_i64` | 43,509 | 2.33% |
| 12 | `i32.or` | 40,085 | 2.15% |
| 13 | `br` | 39,962 | 2.14% |
| 14 | `i64.and` | 36,716 | 1.97% |
| 15 | `i32.shl` | 33,840 | 1.81% |
| 16 | `i32.and` | 33,502 | 1.80% |
| 17 | `i32.add` | 32,244 | 1.73% |
| 18 | `i64.extend_i32_u` | 31,333 | 1.68% |
| 19 | `i64.shl` | 28,723 | 1.54% |
| 20 | `i64.or` | 24,327 | 1.30% |
| 21 | `i64.xor` | 23,728 | 1.27% |
| 22 | `i64.ne` | 21,229 | 1.14% |
| 23 | `i32.load` | 20,072 | 1.08% |
| 24 | `i64.eqz` | 17,951 | 0.96% |
| 25 | `i64.store` | 15,252 | 0.82% |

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

