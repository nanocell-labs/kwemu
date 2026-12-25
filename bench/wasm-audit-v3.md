# Wasm JIT Codegen Audit

- **Directory**: `/tmp/kwemu-v3-cl`
- **Timestamp**: 2026-12-25T21:06:15.336Z
- **Modules**: 329 (2.96 MiB total)
- **Functions**: 1071 (code section: 2.84 MiB)
- **Total decoded Wasm instructions**: 1,460,788
- **Memory mode**: 0 memory64 / 329 memory32 (0 shared)

## Module & Code Size Distribution

| Metric | Min | p25 | Median | p75 | p95 | Max | Mean | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Module size (B) | 655 | 1551 | 5333 | 16437 | 28049 | 32612 | 9431.5 | 3102950 |
| Code section (B) | 527 | 1399 | 4997 | 15854 | 27081 | 32537 | 9052.4 | 2978229 |

## Local Variables by Wasm Type

| Wasm Type | Total Locals | Share | Median / Fn | p95 / Fn | Max / Fn |
| --- | ---: | ---: | ---: | ---: | ---: |
| `i32` | 11,891 | 29.5% | 11.0 | 26.0 | 36 |
| `i64` | 26,566 | 65.9% | 26.0 | 46.0 | 63 |
| `f32` | 254 | 0.6% | 0.0 | 2.0 | 10 |
| `f64` | 162 | 0.4% | 0.0 | 0.0 | 13 |
| `v128` | 1,464 | 3.6% | 0.0 | 10.0 | 65 |

## Opcode Category Breakdown

| Category | Count | Share |
| --- | ---: | ---: |
| locals | 520,515 | 35.63% |
| i64_alu | 446,507 | 30.57% |
| i32_alu | 249,129 | 17.05% |
| branches | 139,696 | 9.56% |
| loads | 62,139 | 4.25% |
| stores | 26,736 | 1.83% |
| simd_v128 | 5,993 | 0.41% |
| tail_calls | 4,292 | 0.29% |
| fp_scalar | 4,100 | 0.28% |
| calls | 1,598 | 0.11% |
| relaxed_simd | 52 | 0.00% |
| wide_mul | 31 | 0.00% |
| atomics | 0 | 0.00% |
| other | 0 | 0.00% |

### Feature & Lowering Counters

| Indicator | Total Ops | Modules Using |
| --- | ---: | ---: |
| simd_ops | 8,460 | 103 / 329 |
| relaxed_simd_ops | 52 | 16 / 329 |
| wide_mul_ops | 31 | 8 / 329 |
| tail_call_ops | 4,292 | 329 / 329 |
| br_table_ops | 912 | 198 / 329 |
| mem32_addr_wraps | 649 | 264 / 329 |
| total_i32_wraps | 33,744 | 329 / 329 |
| atomic_ops | 0 | 0 / 329 |

## Top 25 Wasm Opcodes

| Rank | Opcode | Count | Share |
| ---: | --- | ---: | ---: |
| 1 | `local.get` | 332,199 | 22.74% |
| 2 | `i64.const` | 202,326 | 13.85% |
| 3 | `local.set` | 152,880 | 10.47% |
| 4 | `i32.const` | 82,862 | 5.67% |
| 5 | `end` | 50,403 | 3.45% |
| 6 | `i64.load` | 39,414 | 2.70% |
| 7 | `i64.shr_u` | 37,637 | 2.58% |
| 8 | `if` | 37,448 | 2.56% |
| 9 | `local.tee` | 34,548 | 2.37% |
| 10 | `i32.wrap_i64` | 33,744 | 2.31% |
| 11 | `i64.add` | 31,060 | 2.13% |
| 12 | `br` | 29,350 | 2.01% |
| 13 | `i64.and` | 28,047 | 1.92% |
| 14 | `i32.or` | 27,886 | 1.91% |
| 15 | `i32.and` | 24,101 | 1.65% |
| 16 | `i32.shl` | 23,791 | 1.63% |
| 17 | `i32.add` | 23,152 | 1.58% |
| 18 | `i64.extend_i32_u` | 21,243 | 1.45% |
| 19 | `i64.shl` | 20,740 | 1.42% |
| 20 | `i64.or` | 19,485 | 1.33% |
| 21 | `i64.store` | 17,588 | 1.20% |
| 22 | `i64.xor` | 16,382 | 1.12% |
| 23 | `i64.ne` | 15,849 | 1.08% |
| 24 | `i32.load` | 14,766 | 1.01% |
| 25 | `i64.eqz` | 13,174 | 0.90% |

## Branch Hint Section Audit (`metadata.code.branch_hint`)

- **Modules with branch hints**: 328 / 329
- **Total hints**: 22,269
- **Valid modules**: 329 / 329 (0 invalid)
- **Overhead bytes**: 97.8 KiB (3.23% of total module bytes)

## Feature Compatibility Matrix (`wasm-tools validate`)

| Profile | Valid | Invalid | Pass Rate | Top Rejection Reason |
| --- | ---: | ---: | ---: | --- |
| Winch-aarch64 (Wasmtime 52+: mem64+simd, no relaxed-simd/tail/wide-mul/threads) | 0 | 329 | 0.0% | `error: func 0 failed to validate` (329) |
| Winch-aarch64 (mem32+simd, no mem64/relaxed-simd/tail/wide-mul/threads) | 0 | 329 | 0.0% | `error: func 0 failed to validate` (329) |
| Cranelift (Wasmtime 52+ full) | 329 | 0 | 100.0% | - |
| V8 (Node 24) | 329 | 0 | 100.0% | - |

