# Wasm JIT Codegen Audit

- **Directory**: `/tmp/kwemu-v1-cl`
- **Timestamp**: 2026-12-25T19:40:21.680Z
- **Modules**: 316 (3.42 MiB total)
- **Functions**: 1029 (code section: 3.32 MiB)
- **Total decoded Wasm instructions**: 1,669,230
- **Memory mode**: 0 memory64 / 316 memory32 (0 shared)

## Module & Code Size Distribution

| Metric | Min | p25 | Median | p75 | p95 | Max | Mean | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Module size (B) | 673 | 1685 | 6483 | 21720 | 30145 | 32459 | 11353.8 | 3587795 |
| Code section (B) | 549 | 1552 | 6186 | 21104 | 29584 | 32280 | 11000.4 | 3476134 |

## Local Variables by Wasm Type

| Wasm Type | Total Locals | Share | Median / Fn | p95 / Fn | Max / Fn |
| --- | ---: | ---: | ---: | ---: | ---: |
| `i32` | 11,008 | 27.9% | 11.0 | 26.6 | 36 |
| `i64` | 26,648 | 67.5% | 28.0 | 50.0 | 69 |
| `f32` | 0 | 0.0% | 0.0 | 0.0 | 0 |
| `f64` | 64 | 0.2% | 0.0 | 0.0 | 9 |
| `v128` | 1,737 | 4.4% | 0.0 | 10.0 | 65 |

## Opcode Category Breakdown

| Category | Count | Share |
| --- | ---: | ---: |
| locals | 646,964 | 38.76% |
| i64_alu | 515,236 | 30.87% |
| i32_alu | 209,441 | 12.55% |
| branches | 131,800 | 7.90% |
| stores | 87,424 | 5.24% |
| loads | 60,276 | 3.61% |
| simd_v128 | 7,599 | 0.46% |
| tail_calls | 6,552 | 0.39% |
| fp_scalar | 2,291 | 0.14% |
| calls | 1,565 | 0.09% |
| relaxed_simd | 52 | 0.00% |
| wide_mul | 30 | 0.00% |
| atomics | 0 | 0.00% |
| other | 0 | 0.00% |

### Feature & Lowering Counters

| Indicator | Total Ops | Modules Using |
| --- | ---: | ---: |
| simd_ops | 12,179 | 139 / 316 |
| relaxed_simd_ops | 52 | 16 / 316 |
| wide_mul_ops | 30 | 7 / 316 |
| tail_call_ops | 6,552 | 316 / 316 |
| br_table_ops | 904 | 191 / 316 |
| mem32_addr_wraps | 1,415 | 255 / 316 |
| total_i32_wraps | 46,302 | 316 / 316 |
| atomic_ops | 0 | 0 / 316 |

## Top 25 Wasm Opcodes

| Rank | Opcode | Count | Share |
| ---: | --- | ---: | ---: |
| 1 | `local.get` | 471,058 | 28.22% |
| 2 | `i64.const` | 222,289 | 13.32% |
| 3 | `local.set` | 147,727 | 8.85% |
| 4 | `i64.store` | 73,748 | 4.42% |
| 5 | `i32.const` | 60,315 | 3.61% |
| 6 | `end` | 49,282 | 2.95% |
| 7 | `i64.shr_u` | 48,447 | 2.90% |
| 8 | `i32.wrap_i64` | 46,302 | 2.77% |
| 9 | `i64.load` | 38,338 | 2.30% |
| 10 | `i64.and` | 37,477 | 2.25% |
| 11 | `i64.add` | 37,362 | 2.24% |
| 12 | `if` | 36,173 | 2.17% |
| 13 | `i64.or` | 28,879 | 1.73% |
| 14 | `i64.shl` | 28,308 | 1.70% |
| 15 | `local.tee` | 27,289 | 1.63% |
| 16 | `i64.extend_i32_u` | 26,686 | 1.60% |
| 17 | `i32.and` | 25,191 | 1.51% |
| 18 | `br` | 24,906 | 1.49% |
| 19 | `i32.add` | 19,349 | 1.16% |
| 20 | `i64.xor` | 19,285 | 1.16% |
| 21 | `i32.or` | 17,818 | 1.07% |
| 22 | `i64.eqz` | 16,557 | 0.99% |
| 23 | `i64.ne` | 14,471 | 0.87% |
| 24 | `i32.load` | 14,074 | 0.84% |
| 25 | `i32.shl` | 9,793 | 0.59% |

## Branch Hint Section Audit (`metadata.code.branch_hint`)

- **Modules with branch hints**: 312 / 316
- **Total hints**: 19,363
- **Valid modules**: 316 / 316 (0 invalid)
- **Overhead bytes**: 86.0 KiB (2.45% of total module bytes)

## Feature Compatibility Matrix (`wasm-tools validate`)

| Profile | Valid | Invalid | Pass Rate | Top Rejection Reason |
| --- | ---: | ---: | ---: | --- |
| Winch-aarch64 (Wasmtime 52+: mem64+simd, no relaxed-simd/tail/wide-mul/threads) | 0 | 316 | 0.0% | `error: func 0 failed to validate` (316) |
| Winch-aarch64 (mem32+simd, no mem64/relaxed-simd/tail/wide-mul/threads) | 0 | 316 | 0.0% | `error: func 0 failed to validate` (316) |
| Cranelift (Wasmtime 52+ full) | 316 | 0 | 100.0% | - |
| V8 (Node 24) | 316 | 0 | 100.0% | - |

