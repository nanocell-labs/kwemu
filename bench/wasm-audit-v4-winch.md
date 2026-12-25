# Wasm JIT Codegen Audit

- **Directory**: `/tmp/kwemu-v4-winch`
- **Timestamp**: 2026-12-25T21:46:51.999Z
- **Modules**: 569 (3.58 MiB total)
- **Functions**: 569 (code section: 3.54 MiB)
- **Total decoded Wasm instructions**: 1,838,537
- **Memory mode**: 0 memory64 / 569 memory32 (0 shared)

## Module & Code Size Distribution

| Metric | Min | p25 | Median | p75 | p95 | Max | Mean | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Module size (B) | 497 | 1420 | 3695 | 10163 | 21992 | 31317 | 6603.9 | 3757625 |
| Code section (B) | 423 | 1346 | 3621 | 10089 | 21918 | 31243 | 6529.9 | 3715519 |

## Local Variables by Wasm Type

| Wasm Type | Total Locals | Share | Median / Fn | p95 / Fn | Max / Fn |
| --- | ---: | ---: | ---: | ---: | ---: |
| `i32` | 9,410 | 30.4% | 15.0 | 33.0 | 36 |
| `i64` | 19,685 | 63.6% | 34.0 | 52.6 | 70 |
| `f32` | 280 | 0.9% | 0.0 | 3.0 | 23 |
| `f64` | 158 | 0.5% | 0.0 | 3.0 | 15 |
| `v128` | 1,421 | 4.6% | 0.0 | 14.0 | 53 |

## Opcode Category Breakdown

| Category | Count | Share |
| --- | ---: | ---: |
| locals | 626,149 | 34.06% |
| i64_alu | 505,303 | 27.48% |
| i32_alu | 417,003 | 22.68% |
| branches | 170,089 | 9.25% |
| loads | 75,162 | 4.09% |
| stores | 26,542 | 1.44% |
| simd_v128 | 10,222 | 0.56% |
| fp_scalar | 6,626 | 0.36% |
| calls | 1,441 | 0.08% |
| tail_calls | 0 | 0.00% |
| relaxed_simd | 0 | 0.00% |
| wide_mul | 0 | 0.00% |
| atomics | 0 | 0.00% |
| other | 0 | 0.00% |

### Feature & Lowering Counters

| Indicator | Total Ops | Modules Using |
| --- | ---: | ---: |
| simd_ops | 13,875 | 160 / 569 |
| relaxed_simd_ops | 0 | 0 / 569 |
| wide_mul_ops | 0 | 0 / 569 |
| tail_call_ops | 0 | 0 / 569 |
| br_table_ops | 349 | 349 / 569 |
| mem32_addr_wraps | 598 | 351 / 569 |
| total_i32_wraps | 47,927 | 569 / 569 |
| atomic_ops | 0 | 0 / 569 |

## Top 25 Wasm Opcodes

| Rank | Opcode | Count | Share |
| ---: | --- | ---: | ---: |
| 1 | `local.get` | 385,523 | 20.97% |
| 2 | `i64.const` | 235,240 | 12.79% |
| 3 | `local.set` | 192,653 | 10.48% |
| 4 | `i32.const` | 140,297 | 7.63% |
| 5 | `end` | 60,137 | 3.27% |
| 6 | `i32.or` | 58,085 | 3.16% |
| 7 | `i32.shl` | 57,958 | 3.15% |
| 8 | `if` | 47,981 | 2.61% |
| 9 | `i32.wrap_i64` | 47,927 | 2.61% |
| 10 | `local.tee` | 47,694 | 2.59% |
| 11 | `i64.load` | 44,103 | 2.40% |
| 12 | `i64.add` | 41,140 | 2.24% |
| 13 | `br` | 39,962 | 2.17% |
| 14 | `i64.shr_u` | 36,913 | 2.01% |
| 15 | `i32.and` | 33,178 | 1.80% |
| 16 | `i32.add` | 32,244 | 1.75% |
| 17 | `i64.and` | 26,543 | 1.44% |
| 18 | `i64.extend_i32_u` | 24,889 | 1.35% |
| 19 | `i64.ne` | 21,400 | 1.16% |
| 20 | `i32.load` | 20,421 | 1.11% |
| 21 | `i64.xor` | 20,330 | 1.11% |
| 22 | `i64.lt_s` | 19,009 | 1.03% |
| 23 | `i64.eqz` | 17,756 | 0.97% |
| 24 | `i64.store` | 15,252 | 0.83% |
| 25 | `i64.sub` | 12,307 | 0.67% |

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

