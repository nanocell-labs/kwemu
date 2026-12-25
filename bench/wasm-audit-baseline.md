# Wasm JIT Codegen Audit

- **Directory**: `/tmp/kwemu-audit-cl`
- **Timestamp**: 2026-12-25T18:23:51.345Z
- **Modules**: 304 (2.29 MiB total)
- **Functions**: 304 (code section: 2.19 MiB)
- **Total decoded Wasm instructions**: 1,128,873
- **Memory mode**: 304 memory64 / 0 memory32 (0 shared)

## Module & Code Size Distribution

| Metric | Min | p25 | Median | p75 | p95 | Max | Mean | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Module size (B) | 394 | 1335 | 4965 | 12300 | 23418 | 32037 | 7884.6 | 2396929 |
| Code section (B) | 282 | 1195 | 4686 | 11775 | 22654 | 31717 | 7553.0 | 2296097 |

## Local Variables by Wasm Type

| Wasm Type | Total Locals | Share | Median / Fn | p95 / Fn | Max / Fn |
| --- | ---: | ---: | ---: | ---: | ---: |
| `i32` | 7,005 | 23.1% | 16.0 | 32.0 | 33 |
| `i64` | 21,431 | 70.7% | 70.0 | 85.0 | 94 |
| `f32` | 0 | 0.0% | 0.0 | 0.0 | 0 |
| `f64` | 68 | 0.2% | 0.0 | 3.0 | 10 |
| `v128` | 1,825 | 6.0% | 0.0 | 16.0 | 65 |

## Opcode Category Breakdown

| Category | Count | Share |
| --- | ---: | ---: |
| i64_alu | 444,296 | 39.36% |
| locals | 404,802 | 35.86% |
| branches | 111,221 | 9.85% |
| i32_alu | 91,216 | 8.08% |
| loads | 48,782 | 4.32% |
| stores | 15,871 | 1.41% |
| simd_v128 | 9,207 | 0.82% |
| fp_scalar | 2,493 | 0.22% |
| calls | 895 | 0.08% |
| relaxed_simd | 57 | 0.01% |
| wide_mul | 33 | 0.00% |
| tail_calls | 0 | 0.00% |
| atomics | 0 | 0.00% |
| other | 0 | 0.00% |

### Feature & Lowering Counters

| Indicator | Total Ops | Modules Using |
| --- | ---: | ---: |
| simd_ops | 11,905 | 133 / 304 |
| relaxed_simd_ops | 57 | 14 / 304 |
| wide_mul_ops | 33 | 9 / 304 |
| tail_call_ops | 0 | 0 / 304 |
| br_table_ops | 182 | 182 / 304 |
| mem32_addr_wraps | 0 | 0 / 304 |
| total_i32_wraps | 16,048 | 299 / 304 |
| atomic_ops | 0 | 0 / 304 |

## Top 25 Wasm Opcodes

| Rank | Opcode | Count | Share |
| ---: | --- | ---: | ---: |
| 1 | `local.get` | 245,974 | 21.79% |
| 2 | `i64.const` | 192,887 | 17.09% |
| 3 | `local.set` | 133,079 | 11.79% |
| 4 | `i64.add` | 41,631 | 3.69% |
| 5 | `end` | 39,475 | 3.50% |
| 6 | `i64.load` | 37,187 | 3.29% |
| 7 | `i64.and` | 32,171 | 2.85% |
| 8 | `if` | 31,810 | 2.82% |
| 9 | `i64.shl` | 30,711 | 2.72% |
| 10 | `i64.shr_u` | 30,319 | 2.69% |
| 11 | `br` | 29,849 | 2.64% |
| 12 | `i64.extend_i32_u` | 29,593 | 2.62% |
| 13 | `i64.or` | 28,664 | 2.54% |
| 14 | `local.tee` | 25,558 | 2.26% |
| 15 | `i32.const` | 24,965 | 2.21% |
| 16 | `i32.wrap_i64` | 16,048 | 1.42% |
| 17 | `i64.ne` | 14,343 | 1.27% |
| 18 | `i64.eqz` | 13,198 | 1.17% |
| 19 | `i32.xor` | 9,388 | 0.83% |
| 20 | `i64.store` | 8,868 | 0.79% |
| 21 | `i32.and` | 8,626 | 0.76% |
| 22 | `i64.sub` | 6,785 | 0.60% |
| 23 | `i64.xor` | 6,720 | 0.60% |
| 24 | `i32.or` | 6,260 | 0.55% |
| 25 | `i64.eq` | 6,215 | 0.55% |

## Branch Hint Section Audit (`metadata.code.branch_hint`)

- **Modules with branch hints**: 303 / 304
- **Total hints**: 16,957
- **Valid modules**: 304 / 304 (0 invalid)
- **Overhead bytes**: 76.5 KiB (3.27% of total module bytes)

## Feature Compatibility Matrix (`wasm-tools validate`)

| Profile | Valid | Invalid | Pass Rate | Top Rejection Reason |
| --- | ---: | ---: | ---: | --- |
| Winch-aarch64 (Wasmtime 53: mem64+simd, no relaxed-simd/tail/wide-mul/threads) | 281 | 23 | 92.4% | `error: func 0 failed to validate` (23) |
| Winch-aarch64 (mem32+simd, no mem64/relaxed-simd/tail/wide-mul/threads) | 0 | 304 | 0.0% | `error: memory64 must be enabled for 64-bit memories (at offset 0x1d)` (304) |
| Cranelift (Wasmtime 53 full) | 304 | 0 | 100.0% | - |
| V8 (Node 24) | 304 | 0 | 100.0% | - |

