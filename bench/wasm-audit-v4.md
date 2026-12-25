# Wasm JIT Codegen Audit

- **Directory**: `/tmp/kwemu-v4-cl`
- **Timestamp**: 2026-12-25T21:46:50.893Z
- **Modules**: 367 (3.39 MiB total)
- **Functions**: 1265 (code section: 3.26 MiB)
- **Total decoded Wasm instructions**: 1,655,955
- **Memory mode**: 0 memory64 / 367 memory32 (0 shared)

## Module & Code Size Distribution

| Metric | Min | p25 | Median | p75 | p95 | Max | Mean | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Module size (B) | 651 | 1674 | 5373 | 17149 | 28015 | 32579 | 9684.4 | 3554181 |
| Code section (B) | 523 | 1524 | 5038 | 16489 | 27249 | 32501 | 9305.5 | 3415114 |

## Local Variables by Wasm Type

| Wasm Type | Total Locals | Share | Median / Fn | p95 / Fn | Max / Fn |
| --- | ---: | ---: | ---: | ---: | ---: |
| `i32` | 14,466 | 28.4% | 11.0 | 28.0 | 40 |
| `i64` | 32,721 | 64.3% | 27.0 | 47.0 | 64 |
| `f32` | 546 | 1.1% | 0.0 | 3.0 | 31 |
| `f64` | 282 | 0.6% | 0.0 | 1.0 | 13 |
| `v128` | 2,855 | 5.6% | 0.0 | 13.0 | 65 |

## Opcode Category Breakdown

| Category | Count | Share |
| --- | ---: | ---: |
| locals | 591,688 | 35.73% |
| i64_alu | 443,600 | 26.79% |
| i32_alu | 333,815 | 20.16% |
| branches | 160,802 | 9.71% |
| loads | 71,061 | 4.29% |
| stores | 32,235 | 1.95% |
| simd_v128 | 9,918 | 0.60% |
| fp_scalar | 5,570 | 0.34% |
| tail_calls | 4,880 | 0.29% |
| calls | 2,236 | 0.14% |
| relaxed_simd | 107 | 0.01% |
| wide_mul | 43 | 0.00% |
| atomics | 0 | 0.00% |
| other | 0 | 0.00% |

### Feature & Lowering Counters

| Indicator | Total Ops | Modules Using |
| --- | ---: | ---: |
| simd_ops | 14,596 | 136 / 367 |
| relaxed_simd_ops | 107 | 18 / 367 |
| wide_mul_ops | 43 | 10 / 367 |
| tail_call_ops | 4,880 | 367 / 367 |
| br_table_ops | 1,008 | 228 / 367 |
| mem32_addr_wraps | 872 | 299 / 367 |
| total_i32_wraps | 42,110 | 367 / 367 |
| atomic_ops | 0 | 0 / 367 |

## Top 25 Wasm Opcodes

| Rank | Opcode | Count | Share |
| ---: | --- | ---: | ---: |
| 1 | `local.get` | 376,549 | 22.74% |
| 2 | `i64.const` | 211,808 | 12.79% |
| 3 | `local.set` | 174,769 | 10.55% |
| 4 | `i32.const` | 111,852 | 6.75% |
| 5 | `end` | 58,232 | 3.52% |
| 6 | `i32.or` | 45,103 | 2.72% |
| 7 | `i32.shl` | 44,296 | 2.67% |
| 8 | `i64.load` | 43,957 | 2.65% |
| 9 | `if` | 43,503 | 2.63% |
| 10 | `i32.wrap_i64` | 42,110 | 2.54% |
| 11 | `local.tee` | 39,213 | 2.37% |
| 12 | `i64.add` | 33,919 | 2.05% |
| 13 | `i64.shr_u` | 33,224 | 2.01% |
| 14 | `br` | 32,907 | 1.99% |
| 15 | `i32.and` | 26,721 | 1.61% |
| 16 | `i32.add` | 25,955 | 1.57% |
| 17 | `i64.and` | 24,232 | 1.46% |
| 18 | `i64.store` | 20,468 | 1.24% |
| 19 | `i64.ne` | 19,142 | 1.16% |
| 20 | `i64.extend_i32_u` | 18,853 | 1.14% |
| 21 | `i32.load` | 16,606 | 1.00% |
| 22 | `i64.xor` | 15,524 | 0.94% |
| 23 | `i64.eqz` | 14,991 | 0.91% |
| 24 | `i64.lt_s` | 14,321 | 0.86% |
| 25 | `i64.sub` | 10,921 | 0.66% |

## Branch Hint Section Audit (`metadata.code.branch_hint`)

- **Modules with branch hints**: 363 / 367
- **Total hints**: 24,858
- **Valid modules**: 367 / 367 (0 invalid)
- **Overhead bytes**: 109.0 KiB (3.14% of total module bytes)

## Feature Compatibility Matrix (`wasm-tools validate`)

| Profile | Valid | Invalid | Pass Rate | Top Rejection Reason |
| --- | ---: | ---: | ---: | --- |
| Winch-aarch64 (Wasmtime 52+: mem64+simd, no relaxed-simd/tail/wide-mul/threads) | 0 | 367 | 0.0% | `error: func 0 failed to validate` (367) |
| Winch-aarch64 (mem32+simd, no mem64/relaxed-simd/tail/wide-mul/threads) | 0 | 367 | 0.0% | `error: func 0 failed to validate` (367) |
| Cranelift (Wasmtime 52+ full) | 367 | 0 | 100.0% | - |
| V8 (Node 24) | 367 | 0 | 100.0% | - |

