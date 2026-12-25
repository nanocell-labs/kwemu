# kwemu Scientific Benchmark Report

## Environment & Methodology

- **Timestamp**: 2026-12-25T23:11:42.191Z
- **CPU**: Apple M5 (darwin/arm64, 10 cores, 16 GiB RAM)
- **OS**: `Darwin BigOrangeQWQdeMacBook-Air.local 27.2.0 Darwin Kernel Version 27.2.0: Wed Oct 14 23:48:06 PDT 2026; root:xnu-13432.41.4~25/RELEASE_ARM64_T8142 arm64`
- **Node**: v24.24.0 | **Zig**: 0.16.0 | **Commit**: `0a57335a28f5-dirty`
- **Methodology**: 1 warmup + 3 timed rounds per benchmark, **interleaved randomized backend order** per round (PRNG seed `20260401`), exact `exit_status` / `stdout_sha256` / `instret` verified on every run.

## Aggregate Summary (Geometric Mean Across 9 Benchmarks)

| Backend | Geomean MIPS | vs native | vs cranelift | Median CV% | Total JIT Compiles | Total JIT Bytes | Median Compile (ms) | Median us/KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wasmtime-winch` | **563.1** | - | - | 0.79% | 956 | 5.33 MiB | 256.3 | 47.6 |
| `wasmtime-winch-to-aot` | **511.2** | - | - | 0.18% | 956 | 5.33 MiB | 292.6 | 54.2 |
| `wasmtime-aot-warm-wc` | **1804.7** | - | - | 0.52% | 956 | 5.33 MiB | 0.0 | 0.0 |
| `wasmtime-aot-warm` | **1943.1** | - | - | 0.81% | 724 | 5.26 MiB | 0.0 | 0.0 |

## Per-Benchmark Guest MIPS (Median [IQR, CV%])

| Benchmark | Minsns | wasmtime-winch | wasmtime-winch-to-aot | wasmtime-aot-warm-wc | wasmtime-aot-warm |
| --- | ---: | ---: | ---: | ---: | ---: |
| e2e_sqlite | 297.5 | 290.0 (0.8%) | 269.1 (0.0%) | 904.4 (0.5%) | 858.7 (0.7%) |
| e2e_quickjs | 396.5 | 320.6 (0.1%) | 302.0 (0.5%) | 993.2 (0.1%) | 964.5 (0.5%) |
| e2e_zstd | 319.7 | 726.5 (1.3%) | 645.4 (0.5%) | 2284.8 (2.3%) | 2163.2 (0.8%) |
| e2e_compiler_vm | 268.4 | 730.1 (0.3%) | 648.0 (0.3%) | 2250.3 (0.5%) | 2368.8 (6.0%) |
| e2e_http_crypto_pipeline | 339.0 | 828.4 (1.1%) | 763.3 (0.2%) | 2815.0 (2.6%) | 2830.7 (2.0%) |
| e2e_graphics_png | 267.6 | 687.2 (1.9%) | 623.6 (1.2%) | 2112.3 (2.2%) | 2965.9 (0.2%) |
| e2e_kv_engine | 393.9 | 721.9 (1.5%) | 648.3 (0.1%) | 2262.8 (0.5%) | 2373.2 (4.0%) |
| e2e_transformer | 261.9 | 503.8 (0.0%) | 446.4 (0.1%) | 1680.6 (0.5%) | 2281.0 (3.4%) |
| e2e_chess | 517.6 | 557.1 (0.2%) | 509.0 (0.1%) | 1944.3 (1.1%) | 2047.7 (0.1%) |

## JIT Compile & AOT Cache Breakdown (Medians per Benchmark)

| Benchmark | Backend | Exec (ms) | Compile (ms) | Inst (ms) | 1stCall (ms) | Ser (ms) | Deser (ms) | Compiles | JIT Bytes | us/KiB | AOT Hits/Misses |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| e2e_sqlite | `wasmtime-winch` | 1026.8 | 61.93 | 0.25 | 0.00 | 0.00 | 0.00 | 239 | 1.34 MiB | 45.1 | - |
| e2e_sqlite | `wasmtime-winch-to-aot` | 1106.7 | 69.44 | 0.32 | 0.00 | 2541.75 | 0.00 | 239 | 1.34 MiB | 50.6 | bg:240/240 (0.1ms) |
| e2e_sqlite | `wasmtime-aot-warm-wc` | 329.8 | 0.00 | 0.22 | 0.00 | 0.00 | 0.08 | 239 | 1.34 MiB | 0.0 | 239/0 |
| e2e_sqlite | `wasmtime-aot-warm` | 347.3 | 0.00 | 0.18 | 0.00 | 0.00 | 0.05 | 176 | 1.37 MiB | 0.0 | 176/0 |
| e2e_quickjs | `wasmtime-winch` | 1237.9 | 70.52 | 0.27 | 0.00 | 0.00 | 0.00 | 267 | 1.61 MiB | 42.8 | - |
| e2e_quickjs | `wasmtime-winch-to-aot` | 1313.8 | 81.94 | 0.38 | 0.00 | 3058.04 | 0.00 | 267 | 1.61 MiB | 49.8 | bg:268/268 (9.2ms) |
| e2e_quickjs | `wasmtime-aot-warm-wc` | 400.1 | 0.00 | 0.25 | 0.00 | 0.00 | 0.07 | 267 | 1.61 MiB | 0.0 | 267/0 |
| e2e_quickjs | `wasmtime-aot-warm` | 412.0 | 0.00 | 0.19 | 0.00 | 0.00 | 0.04 | 188 | 1.47 MiB | 0.0 | 188/0 |
| e2e_zstd | `wasmtime-winch` | 440.9 | 34.14 | 0.13 | 0.00 | 0.00 | 0.00 | 119 | 717.9 KiB | 47.6 | - |
| e2e_zstd | `wasmtime-winch-to-aot` | 496.2 | 38.92 | 0.20 | 0.00 | 1338.37 | 0.00 | 119 | 717.9 KiB | 54.2 | bg:120/120 (20.0ms) |
| e2e_zstd | `wasmtime-aot-warm-wc` | 140.6 | 0.00 | 0.13 | 0.00 | 0.00 | 0.04 | 119 | 717.9 KiB | 0.0 | 119/0 |
| e2e_zstd | `wasmtime-aot-warm` | 148.5 | 0.00 | 0.08 | 0.00 | 0.00 | 0.02 | 70 | 575.4 KiB | 0.0 | 70/0 |
| e2e_compiler_vm | `wasmtime-winch` | 368.5 | 11.00 | 0.05 | 0.00 | 0.00 | 0.00 | 37 | 242.5 KiB | 45.4 | - |
| e2e_compiler_vm | `wasmtime-winch-to-aot` | 415.1 | 12.00 | 0.06 | 0.00 | 666.52 | 0.00 | 37 | 242.5 KiB | 49.5 | bg:38/38 (0.1ms) |
| e2e_compiler_vm | `wasmtime-aot-warm-wc` | 120.0 | 0.00 | 0.04 | 0.00 | 0.00 | 0.02 | 37 | 242.5 KiB | 0.0 | 37/0 |
| e2e_compiler_vm | `wasmtime-aot-warm` | 114.0 | 0.00 | 0.04 | 0.00 | 0.00 | 0.01 | 35 | 247.4 KiB | 0.0 | 35/0 |
| e2e_http_crypto_pipeline | `wasmtime-winch` | 410.2 | 15.41 | 0.08 | 0.00 | 0.00 | 0.00 | 60 | 263.1 KiB | 58.6 | - |
| e2e_http_crypto_pipeline | `wasmtime-winch-to-aot` | 445.0 | 16.51 | 0.10 | 0.00 | 698.23 | 0.00 | 60 | 263.2 KiB | 62.7 | bg:61/61 (0.1ms) |
| e2e_http_crypto_pipeline | `wasmtime-aot-warm-wc` | 121.1 | 0.00 | 0.06 | 0.00 | 0.00 | 0.02 | 60 | 263.2 KiB | 0.0 | 60/0 |
| e2e_http_crypto_pipeline | `wasmtime-aot-warm` | 120.5 | 0.00 | 0.05 | 0.00 | 0.00 | 0.01 | 50 | 275.7 KiB | 0.0 | 50/0 |
| e2e_graphics_png | `wasmtime-winch` | 390.3 | 14.08 | 0.05 | 0.00 | 0.00 | 0.00 | 40 | 294.2 KiB | 47.9 | - |
| e2e_graphics_png | `wasmtime-winch-to-aot` | 430.0 | 16.11 | 0.08 | 0.00 | 706.17 | 0.00 | 40 | 294.1 KiB | 54.8 | bg:41/41 (0.1ms) |
| e2e_graphics_png | `wasmtime-aot-warm-wc` | 127.4 | 0.00 | 0.05 | 0.00 | 0.00 | 0.01 | 40 | 294.1 KiB | 0.0 | 40/0 |
| e2e_graphics_png | `wasmtime-aot-warm` | 90.9 | 0.00 | 0.03 | 0.00 | 0.00 | 0.01 | 28 | 276.5 KiB | 0.0 | 28/0 |
| e2e_kv_engine | `wasmtime-winch` | 546.6 | 16.43 | 0.08 | 0.00 | 0.00 | 0.00 | 69 | 285.8 KiB | 57.5 | - |
| e2e_kv_engine | `wasmtime-winch-to-aot` | 608.6 | 19.02 | 0.13 | 0.00 | 779.86 | 0.00 | 69 | 286.0 KiB | 66.5 | bg:70/70 (5.3ms) |
| e2e_kv_engine | `wasmtime-aot-warm-wc` | 174.8 | 0.00 | 0.07 | 0.00 | 0.00 | 0.02 | 69 | 286.0 KiB | 0.0 | 69/0 |
| e2e_kv_engine | `wasmtime-aot-warm` | 166.7 | 0.00 | 0.06 | 0.00 | 0.00 | 0.02 | 63 | 343.6 KiB | 0.0 | 63/0 |
| e2e_transformer | `wasmtime-winch` | 520.7 | 20.01 | 0.09 | 0.00 | 0.00 | 0.00 | 81 | 345.9 KiB | 57.9 | - |
| e2e_transformer | `wasmtime-winch-to-aot` | 587.5 | 24.60 | 0.15 | 0.00 | 743.24 | 0.00 | 81 | 346.0 KiB | 71.1 | bg:82/82 (0.1ms) |
| e2e_transformer | `wasmtime-aot-warm-wc` | 156.6 | 0.00 | 0.08 | 0.00 | 0.00 | 0.02 | 81 | 346.0 KiB | 0.0 | 81/0 |
| e2e_transformer | `wasmtime-aot-warm` | 115.6 | 0.00 | 0.08 | 0.00 | 0.00 | 0.02 | 75 | 403.7 KiB | 0.0 | 75/0 |
| e2e_chess | `wasmtime-winch` | 930.1 | 12.80 | 0.05 | 0.00 | 0.00 | 0.00 | 44 | 290.9 KiB | 44.0 | - |
| e2e_chess | `wasmtime-winch-to-aot` | 1017.9 | 14.06 | 0.07 | 0.00 | 798.98 | 0.00 | 44 | 291.2 KiB | 48.3 | bg:45/45 (0.1ms) |
| e2e_chess | `wasmtime-aot-warm-wc` | 266.9 | 0.00 | 0.06 | 0.00 | 0.00 | 0.01 | 44 | 291.2 KiB | 0.0 | 44/0 |
| e2e_chess | `wasmtime-aot-warm` | 253.4 | 0.00 | 0.04 | 0.00 | 0.00 | 0.01 | 39 | 358.3 KiB | 0.0 | 39/0 |

