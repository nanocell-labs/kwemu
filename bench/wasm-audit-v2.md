# Wasm JIT Codegen Audit

- **Directory**: `/tmp/kwemu-v2-cl`
- **Timestamp**: 2026-12-25T20:25:57.161Z
- **Modules**: 332 (3.05 MiB total)
- **Functions**: 1084 (code section: 2.94 MiB)
- **Total decoded Wasm instructions**: 1,515,564
- **Memory mode**: 0 memory64 / 332 memory32 (0 shared)

## Module & Code Size Distribution

| Metric | Min | p25 | Median | p75 | p95 | Max | Mean | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Module size (B) | 665 | 1568 | 5452 | 16787 | 28246 | 32105 | 9641.8 | 3201087 |
| Code section (B) | 541 | 1418 | 5151 | 16227 | 27345 | 31132 | 9271.8 | 3078222 |

## Local Variables by Wasm Type

| Wasm Type | Total Locals | Share | Median / Fn | p95 / Fn | Max / Fn |
| --- | ---: | ---: | ---: | ---: | ---: |
| `i32` | 11,853 | 29.1% | 11.0 | 26.0 | 36 |
| `i64` | 26,958 | 66.2% | 26.0 | 46.0 | 62 |
| `f32` | 254 | 0.6% | 0.0 | 2.0 | 10 |
| `f64` | 162 | 0.4% | 0.0 | 0.0 | 13 |
| `v128` | 1,470 | 3.6% | 0.0 | 10.0 | 65 |

## Opcode Category Breakdown

| Category | Count | Share |
| --- | ---: | ---: |
| locals | 538,341 | 35.52% |
| i64_alu | 493,718 | 32.58% |
| i32_alu | 232,607 | 15.35% |
| branches | 144,891 | 9.56% |
| loads | 63,091 | 4.16% |
| stores | 27,098 | 1.79% |
| simd_v128 | 6,014 | 0.40% |
| tail_calls | 4,346 | 0.29% |
| fp_scalar | 3,738 | 0.25% |
| calls | 1,637 | 0.11% |
| relaxed_simd | 52 | 0.00% |
| wide_mul | 31 | 0.00% |
| atomics | 0 | 0.00% |
| other | 0 | 0.00% |

### Feature & Lowering Counters

| Indicator | Total Ops | Modules Using |
| --- | ---: | ---: |
| simd_ops | 8,551 | 106 / 332 |
| relaxed_simd_ops | 52 | 16 / 332 |
| wide_mul_ops | 31 | 8 / 332 |
| tail_call_ops | 4,346 | 332 / 332 |
| br_table_ops | 923 | 201 / 332 |
| mem32_addr_wraps | 654 | 267 / 332 |
| total_i32_wraps | 40,377 | 332 / 332 |
| atomic_ops | 0 | 0 / 332 |

## Top 25 Wasm Opcodes

| Rank | Opcode | Count | Share |
| ---: | --- | ---: | ---: |
| 1 | `local.get` | 345,900 | 22.82% |
| 2 | `i64.const` | 220,588 | 14.55% |
| 3 | `local.set` | 163,134 | 10.76% |
| 4 | `i32.const` | 72,610 | 4.79% |
| 5 | `end` | 52,752 | 3.48% |
| 6 | `i64.shr_u` | 44,437 | 2.93% |
| 7 | `i32.wrap_i64` | 40,377 | 2.66% |
| 8 | `i64.load` | 40,040 | 2.64% |
| 9 | `if` | 38,726 | 2.56% |
| 10 | `i64.add` | 34,735 | 2.29% |
| 11 | `i64.and` | 33,388 | 2.20% |
| 12 | `br` | 30,657 | 2.02% |
| 13 | `local.tee` | 28,409 | 1.87% |
| 14 | `i32.or` | 27,746 | 1.83% |
| 15 | `i64.extend_i32_u` | 25,616 | 1.69% |
| 16 | `i32.shl` | 24,017 | 1.58% |
| 17 | `i64.shl` | 21,792 | 1.44% |
| 18 | `i32.add` | 20,622 | 1.36% |
| 19 | `i32.and` | 20,538 | 1.36% |
| 20 | `i64.or` | 20,089 | 1.33% |
| 21 | `i64.xor` | 17,869 | 1.18% |
| 22 | `i64.store` | 17,813 | 1.18% |
| 23 | `i64.eqz` | 17,323 | 1.14% |
| 24 | `i64.ne` | 15,224 | 1.00% |
| 25 | `i32.load` | 14,987 | 0.99% |

## Branch Hint Section Audit (`metadata.code.branch_hint`)

- **Modules with branch hints**: 332 / 332
- **Total hints**: 21,726
- **Valid modules**: 332 / 332 (0 invalid)
- **Overhead bytes**: 95.8 KiB (3.06% of total module bytes)

## Feature Compatibility Matrix (`wasm-tools validate`)

| Profile | Valid | Invalid | Pass Rate | Top Rejection Reason |
| --- | ---: | ---: | ---: | --- |
| Winch-aarch64 (Wasmtime 52+: mem64+simd, no relaxed-simd/tail/wide-mul/threads) | 0 | 332 | 0.0% | `error: func 0 failed to validate` (332) |
| Winch-aarch64 (mem32+simd, no mem64/relaxed-simd/tail/wide-mul/threads) | 0 | 332 | 0.0% | `error: func 0 failed to validate` (332) |
| Cranelift (Wasmtime 52+ full) | 332 | 0 | 100.0% | - |
| V8 (Node 24) | 332 | 0 | 100.0% | - |

