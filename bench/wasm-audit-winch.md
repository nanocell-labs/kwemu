# Wasm JIT Codegen Audit

- **Directory**: `/tmp/kwemu-audit-winch`
- **Timestamp**: 2026-12-25T18:23:53.574Z
- **Modules**: 626 (2.93 MiB total)
- **Functions**: 626 (code section: 2.89 MiB)
- **Total decoded Wasm instructions**: 1,482,783
- **Memory mode**: 626 memory64 / 0 memory32 (0 shared)

## Module & Code Size Distribution

| Metric | Min | p25 | Median | p75 | p95 | Max | Mean | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Module size (B) | 191 | 1370 | 4171 | 6680 | 13375 | 32150 | 4910.6 | 3074057 |
| Code section (B) | 117 | 1296 | 4097 | 6606 | 13301 | 32076 | 4836.6 | 3027733 |

## Local Variables by Wasm Type

| Wasm Type | Total Locals | Share | Median / Fn | p95 / Fn | Max / Fn |
| --- | ---: | ---: | ---: | ---: | ---: |
| `i32` | 8,647 | 17.4% | 8.0 | 24.0 | 25 |
| `i64` | 37,924 | 76.3% | 60.0 | 76.0 | 83 |
| `f32` | 0 | 0.0% | 0.0 | 0.0 | 0 |
| `f64` | 180 | 0.4% | 0.0 | 3.0 | 8 |
| `v128` | 2,963 | 6.0% | 0.0 | 16.0 | 57 |

## Opcode Category Breakdown

| Category | Count | Share |
| --- | ---: | ---: |
| i64_alu | 574,857 | 38.77% |
| locals | 540,221 | 36.43% |
| branches | 134,491 | 9.07% |
| i32_alu | 121,680 | 8.21% |
| loads | 67,247 | 4.54% |
| stores | 24,506 | 1.65% |
| simd_v128 | 13,391 | 0.90% |
| fp_scalar | 4,923 | 0.33% |
| calls | 1,467 | 0.10% |
| tail_calls | 0 | 0.00% |
| relaxed_simd | 0 | 0.00% |
| wide_mul | 0 | 0.00% |
| atomics | 0 | 0.00% |
| other | 0 | 0.00% |

### Feature & Lowering Counters

| Indicator | Total Ops | Modules Using |
| --- | ---: | ---: |
| simd_ops | 17,830 | 225 / 626 |
| relaxed_simd_ops | 0 | 0 / 626 |
| wide_mul_ops | 0 | 0 / 626 |
| tail_call_ops | 0 | 0 / 626 |
| br_table_ops | 420 | 420 / 626 |
| mem32_addr_wraps | 0 | 0 / 626 |
| total_i32_wraps | 21,566 | 615 / 626 |
| atomic_ops | 0 | 0 / 626 |

## Top 25 Wasm Opcodes

| Rank | Opcode | Count | Share |
| ---: | --- | ---: | ---: |
| 1 | `local.get` | 329,817 | 22.24% |
| 2 | `i64.const` | 249,000 | 16.79% |
| 3 | `local.set` | 176,499 | 11.90% |
| 4 | `i64.add` | 53,219 | 3.59% |
| 5 | `i64.load` | 51,228 | 3.45% |
| 6 | `end` | 48,119 | 3.25% |
| 7 | `i64.and` | 41,503 | 2.80% |
| 8 | `i64.shl` | 41,260 | 2.78% |
| 9 | `i64.shr_u` | 39,101 | 2.64% |
| 10 | `i64.extend_i32_u` | 39,089 | 2.64% |
| 11 | `i64.or` | 37,765 | 2.55% |
| 12 | `if` | 37,472 | 2.53% |
| 13 | `br` | 34,255 | 2.31% |
| 14 | `local.tee` | 33,528 | 2.26% |
| 15 | `i32.const` | 33,261 | 2.24% |
| 16 | `i32.wrap_i64` | 21,566 | 1.45% |
| 17 | `i64.ne` | 18,247 | 1.23% |
| 18 | `i64.eqz` | 18,023 | 1.22% |
| 19 | `i64.store` | 14,986 | 1.01% |
| 20 | `i32.xor` | 12,201 | 0.82% |
| 21 | `i32.and` | 11,907 | 0.80% |
| 22 | `i64.sub` | 9,189 | 0.62% |
| 23 | `i64.xor` | 8,893 | 0.60% |
| 24 | `i32.or` | 8,708 | 0.59% |
| 25 | `block` | 6,601 | 0.45% |

## Branch Hint Section Audit (`metadata.code.branch_hint`)

- **Modules with branch hints**: 0 / 626
- **Total hints**: 0
- **Valid modules**: 626 / 626 (0 invalid)
- **Overhead bytes**: 0 B (0.00% of total module bytes)

## Feature Compatibility Matrix (`wasm-tools validate`)

| Profile | Valid | Invalid | Pass Rate | Top Rejection Reason |
| --- | ---: | ---: | ---: | --- |
| Winch-aarch64 (Wasmtime 53: mem64+simd, no relaxed-simd/tail/wide-mul/threads) | 626 | 0 | 100.0% | - |
| Winch-aarch64 (mem32+simd, no mem64/relaxed-simd/tail/wide-mul/threads) | 0 | 626 | 0.0% | `error: memory64 must be enabled for 64-bit memories (at offset 0x1d)` (626) |
| Cranelift (Wasmtime 53 full) | 626 | 0 | 100.0% | - |
| V8 (Node 24) | 626 | 0 | 100.0% | - |

