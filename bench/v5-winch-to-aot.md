# kwemu Scientific Benchmark Report

## Environment & Methodology

- **Timestamp**: 2026-12-25T22:27:27.029Z
- **CPU**: Apple M5 (darwin/arm64, 10 cores, 16 GiB RAM)
- **OS**: `Darwin BigOrangeQWQdeMacBook-Air.local 27.2.0 Darwin Kernel Version 27.2.0: Wed Oct 14 23:48:06 PDT 2026; root:xnu-13432.41.4~25/RELEASE_ARM64_T8142 arm64`
- **Node**: v24.24.0 | **Zig**: 0.16.0 | **Commit**: `8b2464adc145-dirty`
- **Methodology**: 1 warmup + 3 timed rounds per benchmark, **interleaved randomized backend order** per round (PRNG seed `20260401`), exact `exit_status` / `stdout_sha256` / `instret` verified on every run.

## Aggregate Summary (Geometric Mean Across 9 Benchmarks)

| Backend | Geomean MIPS | vs native | vs cranelift | Median CV% | Total JIT Compiles | Total JIT Bytes | Median Compile (ms) | Median us/KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wasmtime-winch` | **560.4** | - | - | 0.41% | 954 | 5.35 MiB | 254.8 | 46.9 |
| `wasmtime-winch-to-aot` | **504.9** | - | - | 0.07% | 954 | 5.35 MiB | 301.9 | 56.7 |
| `wasmtime-aot-warm-wc` | **1757.9** | - | - | 0.59% | 954 | 5.35 MiB | 0.0 | 0.0 |
| `wasmtime-aot-warm` | **1841.7** | - | - | 1.31% | 723 | 5.30 MiB | 0.0 | 0.0 |

## Per-Benchmark Guest MIPS (Median [IQR, CV%])

| Benchmark | Minsns | wasmtime-winch | wasmtime-winch-to-aot | wasmtime-aot-warm-wc | wasmtime-aot-warm |
| --- | ---: | ---: | ---: | ---: | ---: |
| e2e_sqlite | 297.5 | 288.6 (0.1%) | 255.6 (0.0%) | 851.9 (0.3%) | 832.6 (1.5%) |
| e2e_quickjs | 396.5 | 313.8 (0.4%) | 289.7 (0.1%) | 941.4 (0.1%) | 940.7 (0.5%) |
| e2e_zstd | 319.7 | 732.2 (0.0%) | 651.4 (0.1%) | 2310.0 (4.6%) | 2149.8 (1.3%) |
| e2e_compiler_vm | 268.4 | 738.6 (1.1%) | 638.1 (0.1%) | 2195.6 (0.2%) | 2313.0 (4.1%) |
| e2e_http_crypto_pipeline | 339.0 | 820.3 (1.9%) | 746.7 (0.0%) | 2757.9 (1.3%) | 2724.8 (0.0%) |
| e2e_graphics_png | 267.6 | 684.1 (1.5%) | 629.9 (1.4%) | 2085.0 (2.8%) | 2820.6 (1.2%) |
| e2e_kv_engine | 393.9 | 725.4 (0.3%) | 649.8 (0.3%) | 2230.0 (0.7%) | 2251.6 (0.7%) |
| e2e_transformer | 261.9 | 496.8 (1.2%) | 440.0 (0.2%) | 1645.4 (0.6%) | 1908.9 (1.3%) |
| e2e_chess | 517.6 | 550.7 (0.0%) | 514.9 (0.8%) | 1868.3 (0.4%) | 1894.7 (2.4%) |

## JIT Compile & AOT Cache Breakdown (Medians per Benchmark)

| Benchmark | Backend | Exec (ms) | Compile (ms) | Inst (ms) | 1stCall (ms) | Ser (ms) | Deser (ms) | Compiles | JIT Bytes | us/KiB | AOT Hits/Misses |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| e2e_sqlite | `wasmtime-winch` | 1032.0 | 61.13 | 0.24 | 0.00 | 0.00 | 0.00 | 238 | 1.34 MiB | 44.6 | - |
| e2e_sqlite | `wasmtime-winch-to-aot` | 1164.8 | 70.75 | 0.35 | 0.00 | 1163.30 | 0.00 | 238 | 1.34 MiB | 51.6 | bg:239/239 (0.2ms) |
| e2e_sqlite | `wasmtime-aot-warm-wc` | 350.0 | 0.00 | 0.23 | 0.00 | 0.00 | 0.07 | 238 | 1.34 MiB | 0.0 | 238/0 |
| e2e_sqlite | `wasmtime-aot-warm` | 358.1 | 0.00 | 0.16 | 0.00 | 0.00 | 0.05 | 176 | 1.38 MiB | 0.0 | 176/0 |
| e2e_quickjs | `wasmtime-winch` | 1264.5 | 70.83 | 0.27 | 0.00 | 0.00 | 0.00 | 266 | 1.61 MiB | 42.9 | - |
| e2e_quickjs | `wasmtime-winch-to-aot` | 1369.7 | 84.73 | 0.40 | 0.00 | 1377.94 | 0.00 | 266 | 1.61 MiB | 51.4 | bg:267/267 (6.6ms) |
| e2e_quickjs | `wasmtime-aot-warm-wc` | 422.0 | 0.00 | 0.28 | 0.00 | 0.00 | 0.09 | 266 | 1.61 MiB | 0.0 | 266/0 |
| e2e_quickjs | `wasmtime-aot-warm` | 422.4 | 0.00 | 0.19 | 0.00 | 0.00 | 0.05 | 187 | 1.48 MiB | 0.0 | 187/0 |
| e2e_zstd | `wasmtime-winch` | 437.5 | 34.19 | 0.13 | 0.00 | 0.00 | 0.00 | 119 | 720.0 KiB | 47.5 | - |
| e2e_zstd | `wasmtime-winch-to-aot` | 491.8 | 40.84 | 0.20 | 0.00 | 783.65 | 0.00 | 119 | 720.1 KiB | 56.7 | bg:120/120 (10.9ms) |
| e2e_zstd | `wasmtime-aot-warm-wc` | 139.2 | 0.00 | 0.13 | 0.00 | 0.00 | 0.03 | 119 | 720.1 KiB | 0.0 | 119/0 |
| e2e_zstd | `wasmtime-aot-warm` | 149.5 | 0.00 | 0.08 | 0.00 | 0.00 | 0.02 | 70 | 578.7 KiB | 0.0 | 70/0 |
| e2e_compiler_vm | `wasmtime-winch` | 364.3 | 10.79 | 0.04 | 0.00 | 0.00 | 0.00 | 37 | 243.7 KiB | 44.3 | - |
| e2e_compiler_vm | `wasmtime-winch-to-aot` | 421.6 | 12.27 | 0.07 | 0.00 | 408.84 | 0.00 | 37 | 243.6 KiB | 50.4 | bg:38/38 (0.2ms) |
| e2e_compiler_vm | `wasmtime-aot-warm-wc` | 123.0 | 0.00 | 0.04 | 0.00 | 0.00 | 0.02 | 37 | 243.6 KiB | 0.0 | 37/0 |
| e2e_compiler_vm | `wasmtime-aot-warm` | 116.8 | 0.00 | 0.04 | 0.00 | 0.00 | 0.01 | 35 | 248.8 KiB | 0.0 | 35/0 |
| e2e_http_crypto_pipeline | `wasmtime-winch` | 414.2 | 14.57 | 0.07 | 0.00 | 0.00 | 0.00 | 60 | 264.3 KiB | 55.1 | - |
| e2e_http_crypto_pipeline | `wasmtime-winch-to-aot` | 454.9 | 18.60 | 0.10 | 0.00 | 446.69 | 0.00 | 60 | 264.4 KiB | 70.3 | bg:61/61 (0.2ms) |
| e2e_http_crypto_pipeline | `wasmtime-aot-warm-wc` | 123.7 | 0.00 | 0.07 | 0.00 | 0.00 | 0.03 | 60 | 264.4 KiB | 0.0 | 60/0 |
| e2e_http_crypto_pipeline | `wasmtime-aot-warm` | 125.2 | 0.00 | 0.06 | 0.00 | 0.00 | 0.02 | 50 | 278.5 KiB | 0.0 | 50/0 |
| e2e_graphics_png | `wasmtime-winch` | 392.1 | 14.08 | 0.05 | 0.00 | 0.00 | 0.00 | 40 | 300.0 KiB | 46.9 | - |
| e2e_graphics_png | `wasmtime-winch-to-aot` | 425.7 | 17.13 | 0.08 | 0.00 | 435.40 | 0.00 | 40 | 299.9 KiB | 57.1 | bg:41/41 (0.2ms) |
| e2e_graphics_png | `wasmtime-aot-warm-wc` | 129.1 | 0.00 | 0.05 | 0.00 | 0.00 | 0.01 | 40 | 299.9 KiB | 0.0 | 40/0 |
| e2e_graphics_png | `wasmtime-aot-warm` | 95.6 | 0.00 | 0.03 | 0.00 | 0.00 | 0.01 | 28 | 278.1 KiB | 0.0 | 28/0 |
| e2e_kv_engine | `wasmtime-winch` | 544.0 | 16.50 | 0.08 | 0.00 | 0.00 | 0.00 | 69 | 287.0 KiB | 57.5 | - |
| e2e_kv_engine | `wasmtime-winch-to-aot` | 607.2 | 19.27 | 0.13 | 0.00 | 476.85 | 0.00 | 69 | 287.2 KiB | 67.1 | bg:70/70 (2.0ms) |
| e2e_kv_engine | `wasmtime-aot-warm-wc` | 177.4 | 0.00 | 0.08 | 0.00 | 0.00 | 0.02 | 69 | 287.2 KiB | 0.0 | 69/0 |
| e2e_kv_engine | `wasmtime-aot-warm` | 175.7 | 0.00 | 0.07 | 0.00 | 0.00 | 0.02 | 63 | 345.8 KiB | 0.0 | 63/0 |
| e2e_transformer | `wasmtime-winch` | 528.0 | 19.76 | 0.09 | 0.00 | 0.00 | 0.00 | 81 | 351.2 KiB | 56.3 | - |
| e2e_transformer | `wasmtime-winch-to-aot` | 596.1 | 24.29 | 0.14 | 0.00 | 521.83 | 0.00 | 81 | 351.3 KiB | 69.1 | bg:82/82 (0.2ms) |
| e2e_transformer | `wasmtime-aot-warm-wc` | 159.9 | 0.00 | 0.09 | 0.00 | 0.00 | 0.02 | 81 | 351.3 KiB | 0.0 | 81/0 |
| e2e_transformer | `wasmtime-aot-warm` | 138.0 | 0.00 | 0.08 | 0.00 | 0.00 | 0.03 | 75 | 407.8 KiB | 0.0 | 75/0 |
| e2e_chess | `wasmtime-winch` | 940.8 | 12.91 | 0.05 | 0.00 | 0.00 | 0.00 | 44 | 291.8 KiB | 44.3 | - |
| e2e_chess | `wasmtime-winch-to-aot` | 1006.1 | 13.99 | 0.08 | 0.00 | 440.21 | 0.00 | 44 | 292.1 KiB | 47.9 | bg:45/45 (0.2ms) |
| e2e_chess | `wasmtime-aot-warm-wc` | 277.8 | 0.00 | 0.05 | 0.00 | 0.00 | 0.01 | 44 | 292.1 KiB | 0.0 | 44/0 |
| e2e_chess | `wasmtime-aot-warm` | 273.9 | 0.00 | 0.04 | 0.00 | 0.00 | 0.01 | 39 | 360.8 KiB | 0.0 | 39/0 |

