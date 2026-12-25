# Wasm JIT Codegen Audit

- **Directory**: `/tmp/kwemu-v1-winch`
- **Timestamp**: 2026-12-25T19:40:23.128Z
- **Modules**: 585 (3.58 MiB total)
- **Functions**: 585 (code section: 3.54 MiB)
- **Total decoded Wasm instructions**: 1,864,566
- **Memory mode**: 0 memory64 / 585 memory32 (0 shared)

## Module & Code Size Distribution

| Metric | Min | p25 | Median | p75 | p95 | Max | Mean | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Module size (B) | 505 | 1468 | 4314 | 9577 | 19890 | 30979 | 6418.8 | 3754992 |
| Code section (B) | 431 | 1394 | 4240 | 9503 | 19816 | 30905 | 6344.8 | 3711702 |

## Local Variables by Wasm Type

| Wasm Type | Total Locals | Share | Median / Fn | p95 / Fn | Max / Fn |
| --- | ---: | ---: | ---: | ---: | ---: |
| `i32` | 10,567 | 31.8% | 17.0 | 34.0 | 37 |
| `i64` | 20,914 | 62.9% | 35.0 | 55.0 | 69 |
| `f32` | 0 | 0.0% | 0.0 | 0.0 | 0 |
| `f64` | 97 | 0.3% | 0.0 | 1.0 | 8 |
| `v128` | 1,656 | 5.0% | 0.0 | 15.0 | 56 |

## Opcode Category Breakdown

| Category | Count | Share |
| --- | ---: | ---: |
| i64_alu | 665,171 | 35.67% |
| locals | 636,186 | 34.12% |
| i32_alu | 284,794 | 15.27% |
| branches | 160,396 | 8.60% |
| loads | 72,301 | 3.88% |
| stores | 25,757 | 1.38% |
| simd_v128 | 12,402 | 0.67% |
| fp_scalar | 6,232 | 0.33% |
| calls | 1,327 | 0.07% |
| tail_calls | 0 | 0.00% |
| relaxed_simd | 0 | 0.00% |
| wide_mul | 0 | 0.00% |
| atomics | 0 | 0.00% |
| other | 0 | 0.00% |

### Feature & Lowering Counters

| Indicator | Total Ops | Modules Using |
| --- | ---: | ---: |
| simd_ops | 16,612 | 218 / 585 |
| relaxed_simd_ops | 0 | 0 / 585 |
| wide_mul_ops | 0 | 0 / 585 |
| tail_call_ops | 0 | 0 / 585 |
| br_table_ops | 366 | 366 / 585 |
| mem32_addr_wraps | 1,361 | 473 / 585 |
| total_i32_wraps | 55,655 | 585 / 585 |
| atomic_ops | 0 | 0 / 585 |

## Top 25 Wasm Opcodes

| Rank | Opcode | Count | Share |
| ---: | --- | ---: | ---: |
| 1 | `local.get` | 401,812 | 21.55% |
| 2 | `i64.const` | 285,389 | 15.31% |
| 3 | `local.set` | 196,313 | 10.53% |
| 4 | `i32.const` | 84,216 | 4.52% |
| 5 | `i64.shr_u` | 62,395 | 3.35% |
| 6 | `end` | 57,013 | 3.06% |
| 7 | `i32.wrap_i64` | 55,655 | 2.98% |
| 8 | `i64.and` | 47,625 | 2.55% |
| 9 | `i64.add` | 46,623 | 2.50% |
| 10 | `if` | 44,781 | 2.40% |
| 11 | `i64.load` | 42,943 | 2.30% |
| 12 | `i64.shl` | 39,368 | 2.11% |
| 13 | `i64.extend_i32_u` | 38,024 | 2.04% |
| 14 | `local.tee` | 37,741 | 2.02% |
| 15 | `br` | 37,654 | 2.02% |
| 16 | `i32.and` | 35,008 | 1.88% |
| 17 | `i64.or` | 34,299 | 1.84% |
| 18 | `i32.add` | 26,541 | 1.42% |
| 19 | `i64.xor` | 26,507 | 1.42% |
| 20 | `i32.or` | 26,458 | 1.42% |
| 21 | `i64.eqz` | 22,750 | 1.22% |
| 22 | `i64.ne` | 19,639 | 1.05% |
| 23 | `i32.load` | 19,076 | 1.02% |
| 24 | `i64.store` | 15,155 | 0.81% |
| 25 | `i32.shl` | 13,450 | 0.72% |

## Branch Hint Section Audit (`metadata.code.branch_hint`)

- **Modules with branch hints**: 0 / 585
- **Total hints**: 0
- **Valid modules**: 585 / 585 (0 invalid)
- **Overhead bytes**: 0 B (0.00% of total module bytes)

## Feature Compatibility Matrix (`wasm-tools validate`)

| Profile | Valid | Invalid | Pass Rate | Top Rejection Reason |
| --- | ---: | ---: | ---: | --- |
| Winch-aarch64 (Wasmtime 52+: mem64+simd, no relaxed-simd/tail/wide-mul/threads) | 585 | 0 | 100.0% | - |
| Winch-aarch64 (mem32+simd, no mem64/relaxed-simd/tail/wide-mul/threads) | 585 | 0 | 100.0% | - |
| Cranelift (Wasmtime 52+ full) | 585 | 0 | 100.0% | - |
| V8 (Node 24) | 585 | 0 | 100.0% | - |

