# Wasm JIT Codegen Audit

- **Directory**: `/tmp/kwemu-v8-winch-nyJAV4`
- **Timestamp**: 2026-12-26T06:07:47.912Z
- **Modules**: 619 (3.04 MiB total)
- **Functions**: 619 (code section: 2.98 MiB)
- **Total decoded Wasm instructions**: 1,573,129
- **Memory mode**: 0 memory64 / 619 memory32 (0 shared)
- **Imported memories**: 1,238 across 619 modules (619 multi-memory: `env.memory` (619), `env.guest_va` (619))
- **Multi-memory ops**: `mem0` = 62,002 (45,672 loads / 16,330 stores, 1,668 SIMD) | `mem1` = 23,459 (27.4% — 15,578 loads / 7,881 stores, 2,344 SIMD)

## Module & Code Size Distribution

| Metric | Min | p25 | Median | p75 | p95 | Max | Mean | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Module size (B) | 423 | 1250 | 2405 | 7176 | 16885 | 31787 | 5150.7 | 3188303 |
| Code section (B) | 328 | 1155 | 2310 | 7081 | 16790 | 31692 | 5055.7 | 3129498 |

## Local Variables by Wasm Type

| Wasm Type | Total Locals | Share | Median / Fn | p95 / Fn | Max / Fn |
| --- | ---: | ---: | ---: | ---: | ---: |
| `i32` | 11,288 | 32.0% | 17.0 | 33.1 | 44 |
| `i64` | 21,132 | 60.0% | 33.0 | 55.0 | 68 |
| `f32` | 721 | 2.0% | 0.0 | 10.0 | 25 |
| `f64` | 257 | 0.7% | 0.0 | 3.0 | 14 |
| `v128` | 1,842 | 5.2% | 0.0 | 14.0 | 54 |

## Opcode Category Breakdown

| Category | Count | Share |
| --- | ---: | ---: |
| locals | 552,337 | 35.11% |
| i32_alu | 434,617 | 27.63% |
| i64_alu | 333,581 | 21.20% |
| branches | 152,038 | 9.66% |
| loads | 61,250 | 3.89% |
| stores | 24,211 | 1.54% |
| simd_v128 | 9,808 | 0.62% |
| fp_scalar | 4,888 | 0.31% |
| calls | 386 | 0.02% |
| other | 13 | 0.00% |
| tail_calls | 0 | 0.00% |
| relaxed_simd | 0 | 0.00% |
| wide_mul | 0 | 0.00% |
| atomics | 0 | 0.00% |

### Feature & Lowering Counters

| Indicator | Total Ops | Modules Using |
| --- | ---: | ---: |
| simd_ops | 13,820 | 172 / 619 |
| relaxed_simd_ops | 0 | 0 / 619 |
| wide_mul_ops | 0 | 0 / 619 |
| tail_call_ops | 0 | 0 / 619 |
| br_table_ops | 293 | 293 / 619 |
| mem0_ops | 62,002 | 619 / 619 |
| mem1_ops | 23,459 | 611 / 619 |
| mem1_simd_ops | 2,344 | 162 / 619 |
| mem32_addr_wraps | 256 | 97 / 619 |
| total_i32_wraps | 41,849 | 619 / 619 |
| atomic_ops | 0 | 0 / 619 |

## Top 25 Wasm Opcodes

| Rank | Opcode | Count | Share |
| ---: | --- | ---: | ---: |
| 1 | `local.get` | 342,949 | 21.80% |
| 2 | `local.set` | 168,598 | 10.72% |
| 3 | `i64.const` | 161,318 | 10.25% |
| 4 | `i32.const` | 147,875 | 9.40% |
| 5 | `i32.or` | 65,592 | 4.17% |
| 6 | `end` | 54,923 | 3.49% |
| 7 | `if` | 43,695 | 2.78% |
| 8 | `i32.wrap_i64` | 41,849 | 2.66% |
| 9 | `i32.shl` | 41,493 | 2.64% |
| 10 | `local.tee` | 40,493 | 2.57% |
| 11 | `i32.and` | 40,407 | 2.57% |
| 12 | `br` | 34,417 | 2.19% |
| 13 | `i64.load` | 28,047 | 1.78% |
| 14 | `i64.add` | 27,468 | 1.75% |
| 15 | `i32.add` | 21,176 | 1.35% |
| 16 | `i32.shr_u` | 20,592 | 1.31% |
| 17 | `i64.extend_i32_u` | 20,033 | 1.27% |
| 18 | `i32.xor` | 17,978 | 1.14% |
| 19 | `i64.shr_u` | 17,760 | 1.13% |
| 20 | `i64.lt_s` | 14,894 | 0.95% |
| 21 | `i64.store` | 13,456 | 0.86% |
| 22 | `i64.eqz` | 13,290 | 0.84% |
| 23 | `i64.and` | 12,681 | 0.81% |
| 24 | `i64.sub` | 11,883 | 0.76% |
| 25 | `i32.load8_u` | 10,511 | 0.67% |

## Branch Hint Section Audit (`metadata.code.branch_hint`)

- **Modules with branch hints**: 0 / 619
- **Total hints**: 0
- **Valid modules**: 619 / 619 (0 invalid)
- **Overhead bytes**: 0 B (0.00% of total module bytes)

## Feature Compatibility Matrix (`wasm-tools validate`)

| Profile | Valid | Invalid | Pass Rate | Top Rejection Reason |
| --- | ---: | ---: | ---: | --- |
| Winch-aarch64 (Wasmtime 52+: mem64+multi-mem+simd, no relaxed-simd/tail/wide-mul/threads) | 619 | 0 | 100.0% | - |
| Winch-aarch64 (mem32+multi-mem+simd, no mem64/relaxed-simd/tail/wide-mul/threads) | 619 | 0 | 100.0% | - |
| Cranelift (Wasmtime 52+ full + multi-memory) | 619 | 0 | 100.0% | - |
| V8 (Node 24 + multi-memory) | 619 | 0 | 100.0% | - |

