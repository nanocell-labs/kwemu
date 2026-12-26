# Wasm JIT Codegen Audit

- **Directory**: `/tmp/kwemu-v8-cl-F2sXnc`
- **Timestamp**: 2026-12-26T06:07:46.575Z
- **Modules**: 462 (3.10 MiB total)
- **Functions**: 1373 (code section: 2.95 MiB)
- **Total decoded Wasm instructions**: 1,521,107
- **Memory mode**: 0 memory64 / 462 memory32 (0 shared)
- **Imported memories**: 924 across 462 modules (462 multi-memory: `env.memory` (462), `env.guest_va` (462))
- **Multi-memory ops**: `mem0` = 75,850 (51,497 loads / 24,353 stores, 2,369 SIMD) | `mem1` = 19,765 (20.7% — 13,277 loads / 6,488 stores, 2,194 SIMD)

## Module & Code Size Distribution

| Metric | Min | p25 | Median | p75 | p95 | Max | Mean | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Module size (B) | 483 | 1328 | 2787 | 11785 | 22738 | 32615 | 7030.9 | 3248277 |
| Code section (B) | 335 | 1161 | 2578 | 11187 | 22012 | 32514 | 6698.4 | 3094643 |

## Local Variables by Wasm Type

| Wasm Type | Total Locals | Share | Median / Fn | p95 / Fn | Max / Fn |
| --- | ---: | ---: | ---: | ---: | ---: |
| `i32` | 17,293 | 30.0% | 12.0 | 30.0 | 40 |
| `i64` | 35,148 | 61.1% | 27.0 | 49.0 | 62 |
| `f32` | 1,282 | 2.2% | 0.0 | 9.0 | 38 |
| `f64` | 464 | 0.8% | 0.0 | 3.0 | 14 |
| `v128` | 3,365 | 5.8% | 0.0 | 12.4 | 65 |

## Opcode Category Breakdown

| Category | Count | Share |
| --- | ---: | ---: |
| locals | 559,781 | 36.80% |
| i32_alu | 377,581 | 24.82% |
| i64_alu | 318,308 | 20.93% |
| branches | 148,540 | 9.77% |
| loads | 64,774 | 4.26% |
| stores | 30,841 | 2.03% |
| simd_v128 | 9,782 | 0.64% |
| fp_scalar | 5,516 | 0.36% |
| tail_calls | 4,522 | 0.30% |
| calls | 1,131 | 0.07% |
| relaxed_simd | 287 | 0.02% |
| wide_mul | 32 | 0.00% |
| other | 12 | 0.00% |
| atomics | 0 | 0.00% |

### Feature & Lowering Counters

| Indicator | Total Ops | Modules Using |
| --- | ---: | ---: |
| simd_ops | 14,345 | 154 / 462 |
| relaxed_simd_ops | 287 | 18 / 462 |
| wide_mul_ops | 32 | 18 / 462 |
| tail_call_ops | 4,522 | 462 / 462 |
| br_table_ops | 791 | 238 / 462 |
| mem0_ops | 75,850 | 462 / 462 |
| mem1_ops | 19,765 | 456 / 462 |
| mem1_simd_ops | 2,194 | 141 / 462 |
| mem32_addr_wraps | 407 | 288 / 462 |
| total_i32_wraps | 39,283 | 462 / 462 |
| atomic_ops | 0 | 0 / 462 |

## Top 25 Wasm Opcodes

| Rank | Opcode | Count | Share |
| ---: | --- | ---: | ---: |
| 1 | `local.get` | 358,839 | 23.59% |
| 2 | `local.set` | 163,644 | 10.76% |
| 3 | `i64.const` | 156,601 | 10.30% |
| 4 | `i32.const` | 128,195 | 8.43% |
| 5 | `i32.or` | 55,778 | 3.67% |
| 6 | `end` | 54,410 | 3.58% |
| 7 | `if` | 40,364 | 2.65% |
| 8 | `i32.wrap_i64` | 39,283 | 2.58% |
| 9 | `local.tee` | 36,205 | 2.38% |
| 10 | `i32.and` | 35,252 | 2.32% |
| 11 | `i32.shl` | 35,027 | 2.30% |
| 12 | `i64.load` | 33,767 | 2.22% |
| 13 | `br` | 29,674 | 1.95% |
| 14 | `i64.add` | 24,590 | 1.62% |
| 15 | `i64.store` | 19,332 | 1.27% |
| 16 | `i64.shr_u` | 19,262 | 1.27% |
| 17 | `i32.add` | 18,629 | 1.22% |
| 18 | `i32.shr_u` | 17,835 | 1.17% |
| 19 | `i64.extend_i32_u` | 17,070 | 1.12% |
| 20 | `i32.xor` | 15,444 | 1.02% |
| 21 | `i64.and` | 12,588 | 0.83% |
| 22 | `i64.lt_s` | 12,174 | 0.80% |
| 23 | `i64.eqz` | 11,590 | 0.76% |
| 24 | `i64.sub` | 11,121 | 0.73% |
| 25 | `i64.ne` | 10,079 | 0.66% |

## Branch Hint Section Audit (`metadata.code.branch_hint`)

- **Modules with branch hints**: 460 / 462
- **Total hints**: 23,641
- **Valid modules**: 462 / 462 (0 invalid)
- **Overhead bytes**: 106.9 KiB (3.37% of total module bytes)

## Feature Compatibility Matrix (`wasm-tools validate`)

| Profile | Valid | Invalid | Pass Rate | Top Rejection Reason |
| --- | ---: | ---: | ---: | --- |
| Winch-aarch64 (Wasmtime 52+: mem64+multi-mem+simd, no relaxed-simd/tail/wide-mul/threads) | 0 | 462 | 0.0% | `error: func 0 failed to validate` (462) |
| Winch-aarch64 (mem32+multi-mem+simd, no mem64/relaxed-simd/tail/wide-mul/threads) | 0 | 462 | 0.0% | `error: func 0 failed to validate` (462) |
| Cranelift (Wasmtime 52+ full + multi-memory) | 462 | 0 | 100.0% | - |
| V8 (Node 24 + multi-memory) | 462 | 0 | 100.0% | - |

