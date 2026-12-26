# Wasm JIT Codegen Audit

- **Directory**: `/tmp/kwemu-v7-cl`
- **Timestamp**: 2026-12-26T00:29:27.741Z
- **Modules**: 359 (3.11 MiB total)
- **Functions**: 1214 (code section: 2.98 MiB)
- **Total decoded Wasm instructions**: 1,512,794
- **Memory mode**: 0 memory64 / 359 memory32 (0 shared)

## Module & Code Size Distribution

| Metric | Min | p25 | Median | p75 | p95 | Max | Mean | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Module size (B) | 636 | 1505 | 4836 | 16007 | 26124 | 32364 | 9078.7 | 3259240 |
| Code section (B) | 505 | 1345 | 4559 | 15390 | 25379 | 32287 | 8710.4 | 3127040 |

## Local Variables by Wasm Type

| Wasm Type | Total Locals | Share | Median / Fn | p95 / Fn | Max / Fn |
| --- | ---: | ---: | ---: | ---: | ---: |
| `i32` | 13,968 | 27.8% | 11.0 | 28.0 | 40 |
| `i64` | 31,516 | 62.8% | 27.0 | 48.0 | 64 |
| `f32` | 1,234 | 2.5% | 0.0 | 10.0 | 38 |
| `f64` | 707 | 1.4% | 0.0 | 3.0 | 16 |
| `v128` | 2,770 | 5.5% | 0.0 | 14.0 | 65 |

## Opcode Category Breakdown

| Category | Count | Share |
| --- | ---: | ---: |
| locals | 547,247 | 36.17% |
| i64_alu | 398,849 | 26.37% |
| i32_alu | 294,219 | 19.45% |
| branches | 151,997 | 10.05% |
| loads | 67,778 | 4.48% |
| stores | 30,162 | 1.99% |
| simd_v128 | 9,034 | 0.60% |
| fp_scalar | 6,455 | 0.43% |
| tail_calls | 4,638 | 0.31% |
| calls | 2,135 | 0.14% |
| relaxed_simd | 247 | 0.02% |
| wide_mul | 33 | 0.00% |
| atomics | 0 | 0.00% |
| other | 0 | 0.00% |

### Feature & Lowering Counters

| Indicator | Total Ops | Modules Using |
| --- | ---: | ---: |
| simd_ops | 13,146 | 129 / 359 |
| relaxed_simd_ops | 247 | 18 / 359 |
| wide_mul_ops | 33 | 9 / 359 |
| tail_call_ops | 4,638 | 359 / 359 |
| br_table_ops | 815 | 210 / 359 |
| mem32_addr_wraps | 564 | 248 / 359 |
| total_i32_wraps | 40,155 | 359 / 359 |
| atomic_ops | 0 | 0 / 359 |

## Top 25 Wasm Opcodes

| Rank | Opcode | Count | Share |
| ---: | --- | ---: | ---: |
| 1 | `local.get` | 346,100 | 22.88% |
| 2 | `i64.const` | 193,088 | 12.76% |
| 3 | `local.set` | 162,870 | 10.77% |
| 4 | `i32.const` | 97,391 | 6.44% |
| 5 | `end` | 54,699 | 3.62% |
| 6 | `i64.load` | 42,044 | 2.78% |
| 7 | `if` | 40,881 | 2.70% |
| 8 | `i32.wrap_i64` | 40,155 | 2.65% |
| 9 | `i32.or` | 37,241 | 2.46% |
| 10 | `local.tee` | 37,238 | 2.46% |
| 11 | `i32.shl` | 35,638 | 2.36% |
| 12 | `i64.add` | 31,786 | 2.10% |
| 13 | `br` | 31,580 | 2.09% |
| 14 | `i64.shr_u` | 31,229 | 2.06% |
| 15 | `i32.and` | 25,923 | 1.71% |
| 16 | `i32.add` | 24,543 | 1.62% |
| 17 | `i64.and` | 19,885 | 1.31% |
| 18 | `i64.store` | 19,472 | 1.29% |
| 19 | `i64.ne` | 18,634 | 1.23% |
| 20 | `i64.extend_i32_u` | 16,226 | 1.07% |
| 21 | `i32.load` | 15,863 | 1.05% |
| 22 | `i64.xor` | 13,876 | 0.92% |
| 23 | `i64.eqz` | 11,953 | 0.79% |
| 24 | `i64.lt_s` | 10,897 | 0.72% |
| 25 | `i64.sub` | 10,045 | 0.66% |

## Branch Hint Section Audit (`metadata.code.branch_hint`)

- **Modules with branch hints**: 357 / 359
- **Total hints**: 23,363
- **Valid modules**: 359 / 359 (0 invalid)
- **Overhead bytes**: 102.9 KiB (3.23% of total module bytes)

## Feature Compatibility Matrix (`wasm-tools validate`)

| Profile | Valid | Invalid | Pass Rate | Top Rejection Reason |
| --- | ---: | ---: | ---: | --- |
| Winch-aarch64 (Wasmtime 52+: mem64+simd, no relaxed-simd/tail/wide-mul/threads) | 0 | 359 | 0.0% | `error: func 0 failed to validate` (359) |
| Winch-aarch64 (mem32+simd, no mem64/relaxed-simd/tail/wide-mul/threads) | 0 | 359 | 0.0% | `error: func 0 failed to validate` (359) |
| Cranelift (Wasmtime 52+ full) | 359 | 0 | 100.0% | - |
| V8 (Node 24) | 359 | 0 | 100.0% | - |

