# Wasm JIT Codegen Audit

- **Directory**: `/tmp/kwemu-v5-cl`
- **Timestamp**: 2026-12-25T22:28:38.365Z
- **Modules**: 358 (3.16 MiB total)
- **Functions**: 1210 (code section: 3.03 MiB)
- **Total decoded Wasm instructions**: 1,537,839
- **Memory mode**: 0 memory64 / 358 memory32 (0 shared)

## Module & Code Size Distribution

| Metric | Min | p25 | Median | p75 | p95 | Max | Mean | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Module size (B) | 651 | 1532 | 4924 | 16128 | 26932 | 32705 | 9255.4 | 3313435 |
| Code section (B) | 523 | 1372 | 4637 | 15563 | 26064 | 32628 | 8882.9 | 3180063 |

## Local Variables by Wasm Type

| Wasm Type | Total Locals | Share | Median / Fn | p95 / Fn | Max / Fn |
| --- | ---: | ---: | ---: | ---: | ---: |
| `i32` | 14,006 | 27.9% | 11.0 | 28.0 | 40 |
| `i64` | 31,435 | 62.7% | 27.0 | 48.0 | 64 |
| `f32` | 1,234 | 2.5% | 0.0 | 10.0 | 38 |
| `f64` | 707 | 1.4% | 0.0 | 3.0 | 16 |
| `v128` | 2,770 | 5.5% | 0.0 | 14.0 | 65 |

## Opcode Category Breakdown

| Category | Count | Share |
| --- | ---: | ---: |
| locals | 555,501 | 36.12% |
| i64_alu | 406,953 | 26.46% |
| i32_alu | 300,364 | 19.53% |
| branches | 153,920 | 10.01% |
| loads | 68,295 | 4.44% |
| stores | 30,129 | 1.96% |
| simd_v128 | 9,799 | 0.64% |
| fp_scalar | 5,935 | 0.39% |
| tail_calls | 4,625 | 0.30% |
| calls | 2,132 | 0.14% |
| relaxed_simd | 153 | 0.01% |
| wide_mul | 33 | 0.00% |
| atomics | 0 | 0.00% |
| other | 0 | 0.00% |

### Feature & Lowering Counters

| Indicator | Total Ops | Modules Using |
| --- | ---: | ---: |
| simd_ops | 13,884 | 124 / 358 |
| relaxed_simd_ops | 153 | 18 / 358 |
| wide_mul_ops | 33 | 9 / 358 |
| tail_call_ops | 4,625 | 358 / 358 |
| br_table_ops | 961 | 216 / 358 |
| mem32_addr_wraps | 895 | 290 / 358 |
| total_i32_wraps | 39,775 | 358 / 358 |
| atomic_ops | 0 | 0 / 358 |

## Top 25 Wasm Opcodes

| Rank | Opcode | Count | Share |
| ---: | --- | ---: | ---: |
| 1 | `local.get` | 351,726 | 22.87% |
| 2 | `i64.const` | 196,297 | 12.76% |
| 3 | `local.set` | 165,858 | 10.79% |
| 4 | `i32.const` | 99,999 | 6.50% |
| 5 | `end` | 55,642 | 3.62% |
| 6 | `i64.load` | 42,262 | 2.75% |
| 7 | `if` | 41,593 | 2.70% |
| 8 | `i32.wrap_i64` | 39,775 | 2.59% |
| 9 | `i32.or` | 38,412 | 2.50% |
| 10 | `i32.shl` | 36,852 | 2.40% |
| 11 | `local.tee` | 36,847 | 2.40% |
| 12 | `i64.add` | 32,132 | 2.09% |
| 13 | `i64.shr_u` | 31,754 | 2.06% |
| 14 | `br` | 31,468 | 2.05% |
| 15 | `i32.and` | 25,185 | 1.64% |
| 16 | `i32.add` | 24,471 | 1.59% |
| 17 | `i64.and` | 22,330 | 1.45% |
| 18 | `i64.store` | 19,473 | 1.27% |
| 19 | `i64.ne` | 18,377 | 1.19% |
| 20 | `i64.extend_i32_u` | 16,216 | 1.05% |
| 21 | `i32.load` | 15,847 | 1.03% |
| 22 | `i64.xor` | 13,863 | 0.90% |
| 23 | `i64.eqz` | 13,243 | 0.86% |
| 24 | `i64.lt_s` | 10,892 | 0.71% |
| 25 | `i64.sub` | 10,068 | 0.65% |

## Branch Hint Section Audit (`metadata.code.branch_hint`)

- **Modules with branch hints**: 356 / 358
- **Total hints**: 23,672
- **Valid modules**: 358 / 358 (0 invalid)
- **Overhead bytes**: 104.1 KiB (3.22% of total module bytes)

## Feature Compatibility Matrix (`wasm-tools validate`)

| Profile | Valid | Invalid | Pass Rate | Top Rejection Reason |
| --- | ---: | ---: | ---: | --- |
| Winch-aarch64 (Wasmtime 52+: mem64+simd, no relaxed-simd/tail/wide-mul/threads) | 0 | 358 | 0.0% | `error: func 0 failed to validate` (358) |
| Winch-aarch64 (mem32+simd, no mem64/relaxed-simd/tail/wide-mul/threads) | 0 | 358 | 0.0% | `error: func 0 failed to validate` (358) |
| Cranelift (Wasmtime 52+ full) | 358 | 0 | 100.0% | - |
| V8 (Node 24) | 358 | 0 | 100.0% | - |

