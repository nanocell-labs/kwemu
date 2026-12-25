# Wasm JIT Codegen Audit

- **Directory**: `/tmp/kwemu-v6-cl`
- **Timestamp**: 2026-12-25T23:11:48.185Z
- **Modules**: 359 (3.14 MiB total)
- **Functions**: 1214 (code section: 3.01 MiB)
- **Total decoded Wasm instructions**: 1,529,232
- **Memory mode**: 0 memory64 / 359 memory32 (0 shared)

## Module & Code Size Distribution

| Metric | Min | p25 | Median | p75 | p95 | Max | Mean | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Module size (B) | 636 | 1509 | 4888 | 16079 | 26597 | 32690 | 9173.4 | 3293264 |
| Code section (B) | 505 | 1347 | 4611 | 15479 | 25850 | 32613 | 8799.3 | 3158960 |

## Local Variables by Wasm Type

| Wasm Type | Total Locals | Share | Median / Fn | p95 / Fn | Max / Fn |
| --- | ---: | ---: | ---: | ---: | ---: |
| `i32` | 14,036 | 28.0% | 11.0 | 28.0 | 40 |
| `i64` | 31,456 | 62.7% | 27.0 | 48.0 | 64 |
| `f32` | 1,234 | 2.5% | 0.0 | 10.0 | 38 |
| `f64` | 707 | 1.4% | 0.0 | 3.0 | 16 |
| `v128` | 2,770 | 5.5% | 0.0 | 14.0 | 65 |

## Opcode Category Breakdown

| Category | Count | Share |
| --- | ---: | ---: |
| locals | 552,464 | 36.13% |
| i64_alu | 403,386 | 26.38% |
| i32_alu | 299,722 | 19.60% |
| branches | 153,388 | 10.03% |
| loads | 67,778 | 4.43% |
| stores | 30,157 | 1.97% |
| simd_v128 | 8,938 | 0.58% |
| fp_scalar | 6,346 | 0.41% |
| tail_calls | 4,638 | 0.30% |
| calls | 2,135 | 0.14% |
| relaxed_simd | 247 | 0.02% |
| wide_mul | 33 | 0.00% |
| atomics | 0 | 0.00% |
| other | 0 | 0.00% |

### Feature & Lowering Counters

| Indicator | Total Ops | Modules Using |
| --- | ---: | ---: |
| simd_ops | 13,050 | 129 / 359 |
| relaxed_simd_ops | 247 | 18 / 359 |
| wide_mul_ops | 33 | 9 / 359 |
| tail_call_ops | 4,638 | 359 / 359 |
| br_table_ops | 815 | 210 / 359 |
| mem32_addr_wraps | 564 | 248 / 359 |
| total_i32_wraps | 38,926 | 359 / 359 |
| atomic_ops | 0 | 0 / 359 |

## Top 25 Wasm Opcodes

| Rank | Opcode | Count | Share |
| ---: | --- | ---: | ---: |
| 1 | `local.get` | 349,701 | 22.87% |
| 2 | `i64.const` | 194,966 | 12.75% |
| 3 | `local.set` | 164,653 | 10.77% |
| 4 | `i32.const` | 99,784 | 6.53% |
| 5 | `end` | 55,419 | 3.62% |
| 6 | `i64.load` | 42,044 | 2.75% |
| 7 | `if` | 41,478 | 2.71% |
| 8 | `i32.wrap_i64` | 38,926 | 2.55% |
| 9 | `i32.or` | 38,464 | 2.52% |
| 10 | `local.tee` | 37,071 | 2.42% |
| 11 | `i32.shl` | 36,916 | 2.41% |
| 12 | `i64.add` | 31,860 | 2.08% |
| 13 | `br` | 31,685 | 2.07% |
| 14 | `i64.shr_u` | 31,483 | 2.06% |
| 15 | `i32.and` | 25,921 | 1.70% |
| 16 | `i32.add` | 24,543 | 1.60% |
| 17 | `i64.and` | 20,664 | 1.35% |
| 18 | `i64.store` | 19,472 | 1.27% |
| 19 | `i64.ne` | 18,572 | 1.21% |
| 20 | `i64.extend_i32_u` | 16,538 | 1.08% |
| 21 | `i32.load` | 15,863 | 1.04% |
| 22 | `i64.xor` | 13,876 | 0.91% |
| 23 | `i64.eqz` | 12,328 | 0.81% |
| 24 | `i64.lt_s` | 10,897 | 0.71% |
| 25 | `i64.sub` | 10,083 | 0.66% |

## Branch Hint Section Audit (`metadata.code.branch_hint`)

- **Modules with branch hints**: 357 / 359
- **Total hints**: 23,887
- **Valid modules**: 359 / 359 (0 invalid)
- **Overhead bytes**: 104.9 KiB (3.26% of total module bytes)

## Feature Compatibility Matrix (`wasm-tools validate`)

| Profile | Valid | Invalid | Pass Rate | Top Rejection Reason |
| --- | ---: | ---: | ---: | --- |
| Winch-aarch64 (Wasmtime 52+: mem64+simd, no relaxed-simd/tail/wide-mul/threads) | 0 | 359 | 0.0% | `error: func 0 failed to validate` (359) |
| Winch-aarch64 (mem32+simd, no mem64/relaxed-simd/tail/wide-mul/threads) | 0 | 359 | 0.0% | `error: func 0 failed to validate` (359) |
| Cranelift (Wasmtime 52+ full) | 359 | 0 | 100.0% | - |
| V8 (Node 24) | 359 | 0 | 100.0% | - |

