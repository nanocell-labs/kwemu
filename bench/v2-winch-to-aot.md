# kwemu Scientific Benchmark Report

## Environment & Methodology

- **Timestamp**: 2026-12-25T20:25:51.488Z
- **CPU**: Apple M5 (darwin/arm64, 10 cores, 16 GiB RAM)
- **OS**: `Darwin BigOrangeQWQdeMacBook-Air.local 27.2.0 Darwin Kernel Version 27.2.0: Wed Oct 14 23:48:06 PDT 2026; root:xnu-13432.41.4~25/RELEASE_ARM64_T8142 arm64`
- **Node**: v24.24.0 | **Zig**: 0.16.0 | **Commit**: `91845bd41316-dirty`
- **Methodology**: 1 warmup + 3 timed rounds per benchmark, **interleaved randomized backend order** per round (PRNG seed `20260401`), exact `exit_status` / `stdout_sha256` / `instret` verified on every run.

## Aggregate Summary (Geometric Mean Across 9 Benchmarks)

| Backend | Geomean MIPS | vs native | vs cranelift | Median CV% | Total JIT Compiles | Total JIT Bytes | Median Compile (ms) | Median us/KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wasmtime-winch` | **514.9** | - | - | 0.37% | 1019 | 5.54 MiB | 269.2 | 47.1 |
| `wasmtime-winch-to-aot` | **464.2** | - | - | 0.75% | 1019 | 5.54 MiB | 345.7 | 58.1 |
| `wasmtime-aot-warm-wc` | **1611.8** | - | - | 0.72% | 1019 | 5.54 MiB | 0.0 | 0.0 |
| `wasmtime-aot-warm` | **1677.0** | - | - | 2.37% | 704 | 5.22 MiB | 0.0 | 0.0 |

## Per-Benchmark Guest MIPS (Median [IQR, CV%])

| Benchmark | Minsns | wasmtime-winch | wasmtime-winch-to-aot | wasmtime-aot-warm-wc | wasmtime-aot-warm |
| --- | ---: | ---: | ---: | ---: | ---: |
| e2e_sqlite | 297.5 | 277.3 (0.4%) | 245.6 (1.0%) | 819.8 (0.7%) | 786.4 (2.6%) |
| e2e_quickjs | 396.5 | 304.8 (0.8%) | 270.9 (0.3%) | 935.2 (0.0%) | 908.6 (0.0%) |
| e2e_zstd | 319.7 | 674.0 (0.0%) | 587.2 (2.5%) | 2083.7 (0.7%) | 2022.7 (2.4%) |
| e2e_compiler_vm | 268.4 | 546.2 (0.9%) | 479.0 (0.8%) | 1563.5 (3.1%) | 2154.6 (3.7%) |
| e2e_http_crypto_pipeline | 339.0 | 795.6 (0.0%) | 732.8 (1.2%) | 2530.8 (4.1%) | 2718.5 (2.2%) |
| e2e_graphics_png | 267.6 | 646.5 (0.4%) | 601.1 (0.3%) | 1979.8 (0.1%) | 2368.2 (2.7%) |
| e2e_kv_engine | 393.9 | 671.1 (0.2%) | 596.8 (1.2%) | 2124.4 (0.4%) | 2281.1 (2.1%) |
| e2e_transformer | 261.9 | 475.3 (0.3%) | 428.2 (0.4%) | 1597.0 (2.2%) | 1323.2 (2.7%) |
| e2e_chess | 517.6 | 497.9 (0.4%) | 474.7 (0.4%) | 1729.3 (0.2%) | 1733.6 (2.2%) |

## JIT Compile & AOT Cache Breakdown (Medians per Benchmark)

| Benchmark | Backend | Exec (ms) | Compile (ms) | Inst (ms) | 1stCall (ms) | Ser (ms) | Deser (ms) | Compiles | JIT Bytes | us/KiB | AOT Hits/Misses |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| e2e_sqlite | `wasmtime-winch` | 1073.9 | 64.22 | 0.28 | 0.00 | 0.00 | 0.00 | 260 | 1.33 MiB | 47.1 | - |
| e2e_sqlite | `wasmtime-winch-to-aot` | 1212.4 | 79.22 | 0.47 | 0.00 | 1332.47 | 0.00 | 260 | 1.33 MiB | 58.1 | bg:261/261 (0.1ms) |
| e2e_sqlite | `wasmtime-aot-warm-wc` | 363.6 | 0.00 | 0.23 | 0.00 | 0.00 | 8.87 | 260 | 1.33 MiB | 0.0 | 260/0 |
| e2e_sqlite | `wasmtime-aot-warm` | 379.0 | 0.00 | 0.17 | 0.00 | 0.00 | 6.50 | 175 | 1.37 MiB | 0.0 | 175/0 |
| e2e_quickjs | `wasmtime-winch` | 1302.0 | 77.21 | 0.31 | 0.00 | 0.00 | 0.00 | 297 | 1.69 MiB | 44.6 | - |
| e2e_quickjs | `wasmtime-winch-to-aot` | 1464.8 | 100.27 | 0.56 | 0.00 | 1547.64 | 0.00 | 297 | 1.69 MiB | 58.0 | bg:298/298 (7.4ms) |
| e2e_quickjs | `wasmtime-aot-warm-wc` | 424.7 | 0.00 | 0.26 | 0.00 | 0.00 | 8.03 | 297 | 1.69 MiB | 0.0 | 297/0 |
| e2e_quickjs | `wasmtime-aot-warm` | 437.2 | 0.00 | 0.17 | 0.00 | 0.00 | 6.60 | 182 | 1.46 MiB | 0.0 | 182/0 |
| e2e_zstd | `wasmtime-winch` | 475.2 | 36.84 | 0.14 | 0.00 | 0.00 | 0.00 | 126 | 772.6 KiB | 47.7 | - |
| e2e_zstd | `wasmtime-winch-to-aot` | 545.3 | 50.31 | 0.25 | 0.00 | 1051.05 | 0.00 | 126 | 772.6 KiB | 65.1 | bg:127/127 (80.1ms) |
| e2e_zstd | `wasmtime-aot-warm-wc` | 154.1 | 0.00 | 0.12 | 0.00 | 0.00 | 4.73 | 126 | 772.6 KiB | 0.0 | 126/0 |
| e2e_zstd | `wasmtime-aot-warm` | 158.7 | 0.00 | 0.06 | 0.00 | 0.00 | 2.44 | 65 | 579.3 KiB | 0.0 | 65/0 |
| e2e_compiler_vm | `wasmtime-winch` | 492.2 | 10.56 | 0.04 | 0.00 | 0.00 | 0.00 | 37 | 248.3 KiB | 42.5 | - |
| e2e_compiler_vm | `wasmtime-winch-to-aot` | 561.1 | 13.75 | 0.09 | 0.00 | 737.75 | 0.00 | 37 | 248.3 KiB | 55.4 | bg:38/38 (53.5ms) |
| e2e_compiler_vm | `wasmtime-aot-warm-wc` | 172.4 | 0.00 | 0.04 | 0.00 | 0.00 | 1.41 | 37 | 248.3 KiB | 0.0 | 37/0 |
| e2e_compiler_vm | `wasmtime-aot-warm` | 125.3 | 0.00 | 0.03 | 0.00 | 0.00 | 1.15 | 34 | 273.5 KiB | 0.0 | 34/0 |
| e2e_http_crypto_pipeline | `wasmtime-winch` | 427.0 | 14.62 | 0.07 | 0.00 | 0.00 | 0.00 | 59 | 272.7 KiB | 53.6 | - |
| e2e_http_crypto_pipeline | `wasmtime-winch-to-aot` | 463.5 | 18.01 | 0.11 | 0.00 | 754.47 | 0.00 | 59 | 272.8 KiB | 66.0 | bg:60/60 (142.7ms) |
| e2e_http_crypto_pipeline | `wasmtime-aot-warm-wc` | 134.6 | 0.00 | 0.05 | 0.00 | 0.00 | 2.13 | 59 | 272.8 KiB | 0.0 | 59/0 |
| e2e_http_crypto_pipeline | `wasmtime-aot-warm` | 125.4 | 0.00 | 0.05 | 0.00 | 0.00 | 1.94 | 52 | 295.2 KiB | 0.0 | 52/0 |
| e2e_graphics_png | `wasmtime-winch` | 414.7 | 14.40 | 0.05 | 0.00 | 0.00 | 0.00 | 42 | 316.2 KiB | 45.5 | - |
| e2e_graphics_png | `wasmtime-winch-to-aot` | 446.0 | 17.61 | 0.10 | 0.00 | 735.34 | 0.00 | 42 | 316.1 KiB | 55.7 | bg:43/43 (151.5ms) |
| e2e_graphics_png | `wasmtime-aot-warm-wc` | 135.8 | 0.00 | 0.04 | 0.00 | 0.00 | 1.54 | 42 | 316.1 KiB | 0.0 | 42/0 |
| e2e_graphics_png | `wasmtime-aot-warm` | 113.7 | 0.00 | 0.03 | 0.00 | 0.00 | 1.16 | 30 | 257.8 KiB | 0.0 | 30/0 |
| e2e_kv_engine | `wasmtime-winch` | 587.9 | 17.16 | 0.08 | 0.00 | 0.00 | 0.00 | 72 | 305.0 KiB | 56.2 | - |
| e2e_kv_engine | `wasmtime-winch-to-aot` | 661.0 | 23.59 | 0.16 | 0.00 | 806.90 | 0.00 | 72 | 305.2 KiB | 77.3 | bg:73/73 (0.8ms) |
| e2e_kv_engine | `wasmtime-aot-warm-wc` | 186.1 | 0.00 | 0.07 | 0.00 | 0.00 | 2.66 | 72 | 305.2 KiB | 0.0 | 72/0 |
| e2e_kv_engine | `wasmtime-aot-warm` | 173.3 | 0.00 | 0.06 | 0.00 | 0.00 | 2.29 | 64 | 343.5 KiB | 0.0 | 64/0 |
| e2e_transformer | `wasmtime-winch` | 551.8 | 20.37 | 0.08 | 0.00 | 0.00 | 0.00 | 79 | 342.7 KiB | 59.4 | - |
| e2e_transformer | `wasmtime-winch-to-aot` | 612.4 | 25.13 | 0.13 | 0.00 | 796.94 | 0.00 | 79 | 342.8 KiB | 73.3 | bg:80/80 (0.1ms) |
| e2e_transformer | `wasmtime-aot-warm-wc` | 164.7 | 0.00 | 0.07 | 0.00 | 0.00 | 2.92 | 79 | 342.8 KiB | 0.0 | 79/0 |
| e2e_transformer | `wasmtime-aot-warm` | 198.6 | 0.00 | 0.06 | 0.00 | 0.00 | 2.34 | 65 | 344.9 KiB | 0.0 | 65/0 |
| e2e_chess | `wasmtime-winch` | 1040.5 | 13.84 | 0.06 | 0.00 | 0.00 | 0.00 | 47 | 320.0 KiB | 43.3 | - |
| e2e_chess | `wasmtime-winch-to-aot` | 1091.3 | 17.78 | 0.12 | 0.00 | 747.07 | 0.00 | 47 | 320.1 KiB | 55.5 | bg:48/48 (0.1ms) |
| e2e_chess | `wasmtime-aot-warm-wc` | 300.0 | 0.00 | 0.05 | 0.00 | 0.00 | 1.75 | 47 | 320.1 KiB | 0.0 | 47/0 |
| e2e_chess | `wasmtime-aot-warm` | 299.3 | 0.00 | 0.03 | 0.00 | 0.00 | 1.46 | 37 | 351.0 KiB | 0.0 | 37/0 |

