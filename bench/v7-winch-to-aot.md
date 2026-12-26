# kwemu Scientific Benchmark Report

## Environment & Methodology

- **Timestamp**: 2026-12-26T00:29:21.958Z
- **CPU**: Apple M5 (darwin/arm64, 10 cores, 16 GiB RAM)
- **OS**: `Darwin BigOrangeQWQdeMacBook-Air.local 27.2.0 Darwin Kernel Version 27.2.0: Wed Oct 14 23:48:06 PDT 2026; root:xnu-13432.41.4~25/RELEASE_ARM64_T8142 arm64`
- **Node**: v24.24.0 | **Zig**: 0.16.0 | **Commit**: `0523a4cf70f2-dirty`
- **Methodology**: 1 warmup + 3 timed rounds per benchmark, **interleaved randomized backend order** per round (PRNG seed `20260401`), exact `exit_status` / `stdout_sha256` / `instret` verified on every run.

## Aggregate Summary (Geometric Mean Across 9 Benchmarks)

| Backend | Geomean MIPS | vs native | vs cranelift | Median CV% | Total JIT Compiles | Total JIT Bytes | Median Compile (ms) | Median us/KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wasmtime-winch` | **563.9** | - | - | 0.77% | 956 | 5.30 MiB | 255.1 | 47.6 |
| `wasmtime-winch-to-aot` | **509.1** | - | - | 0.47% | 956 | 5.30 MiB | 291.2 | 52.9 |
| `wasmtime-aot-warm-wc` | **1797.2** | - | - | 1.25% | 956 | 5.30 MiB | 0.0 | 0.0 |
| `wasmtime-aot-warm` | **1936.1** | - | - | 0.93% | 724 | 5.21 MiB | 0.0 | 0.0 |

## Per-Benchmark Guest MIPS (Median [IQR, CV%])

| Benchmark | Minsns | wasmtime-winch | wasmtime-winch-to-aot | wasmtime-aot-warm-wc | wasmtime-aot-warm |
| --- | ---: | ---: | ---: | ---: | ---: |
| e2e_sqlite | 297.5 | 293.4 (0.2%) | 263.4 (0.3%) | 892.6 (1.3%) | 898.8 (0.4%) |
| e2e_quickjs | 396.5 | 320.9 (0.2%) | 299.1 (1.4%) | 974.3 (1.3%) | 966.3 (1.6%) |
| e2e_zstd | 319.7 | 731.4 (0.9%) | 657.4 (0.3%) | 2293.0 (0.6%) | 2220.1 (0.2%) |
| e2e_compiler_vm | 268.4 | 721.0 (0.9%) | 649.6 (1.0%) | 2250.9 (1.0%) | 2290.0 (0.9%) |
| e2e_http_crypto_pipeline | 339.0 | 841.9 (0.8%) | 751.2 (0.6%) | 2804.9 (5.6%) | 2821.1 (0.3%) |
| e2e_graphics_png | 267.6 | 679.6 (0.2%) | 626.8 (0.1%) | 2089.3 (2.4%) | 2960.1 (0.6%) |
| e2e_kv_engine | 393.9 | 733.9 (1.0%) | 644.5 (0.5%) | 2241.8 (0.6%) | 2315.5 (1.2%) |
| e2e_transformer | 261.9 | 497.6 (0.9%) | 438.4 (0.3%) | 1690.3 (3.1%) | 2253.8 (1.7%) |
| e2e_chess | 517.6 | 555.4 (0.3%) | 513.3 (0.5%) | 1962.2 (1.0%) | 1986.8 (2.1%) |

## JIT Compile & AOT Cache Breakdown (Medians per Benchmark)

| Benchmark | Backend | Exec (ms) | Compile (ms) | Inst (ms) | 1stCall (ms) | Ser (ms) | Deser (ms) | Compiles | JIT Bytes | us/KiB | AOT Hits/Misses |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| e2e_sqlite | `wasmtime-winch` | 1015.2 | 61.29 | 0.25 | 0.00 | 0.00 | 0.00 | 239 | 1.33 MiB | 45.0 | - |
| e2e_sqlite | `wasmtime-winch-to-aot` | 1130.5 | 70.38 | 0.33 | 0.00 | 2487.16 | 0.00 | 239 | 1.33 MiB | 51.7 | bg:240/240 (0.1ms) |
| e2e_sqlite | `wasmtime-aot-warm-wc` | 334.1 | 0.00 | 0.24 | 0.00 | 0.00 | 0.07 | 239 | 1.33 MiB | 0.0 | 239/0 |
| e2e_sqlite | `wasmtime-aot-warm` | 331.8 | 0.00 | 0.17 | 0.00 | 0.00 | 0.04 | 176 | 1.35 MiB | 0.0 | 176/0 |
| e2e_quickjs | `wasmtime-winch` | 1236.7 | 70.53 | 0.28 | 0.00 | 0.00 | 0.00 | 267 | 1.60 MiB | 43.0 | - |
| e2e_quickjs | `wasmtime-winch-to-aot` | 1326.7 | 81.53 | 0.38 | 0.00 | 2952.08 | 0.00 | 267 | 1.60 MiB | 49.7 | bg:268/268 (7.9ms) |
| e2e_quickjs | `wasmtime-aot-warm-wc` | 407.8 | 0.00 | 0.27 | 0.00 | 0.00 | 5.53 | 267 | 1.60 MiB | 0.0 | 267/0 |
| e2e_quickjs | `wasmtime-aot-warm` | 411.1 | 0.00 | 0.20 | 0.00 | 0.00 | 0.05 | 188 | 1.46 MiB | 0.0 | 188/0 |
| e2e_zstd | `wasmtime-winch` | 438.0 | 33.92 | 0.13 | 0.00 | 0.00 | 0.00 | 119 | 712.3 KiB | 47.6 | - |
| e2e_zstd | `wasmtime-winch-to-aot` | 487.2 | 37.83 | 0.19 | 0.00 | 1350.06 | 0.00 | 119 | 712.3 KiB | 53.1 | bg:120/120 (11.9ms) |
| e2e_zstd | `wasmtime-aot-warm-wc` | 140.2 | 0.00 | 0.13 | 0.00 | 0.00 | 0.04 | 119 | 712.3 KiB | 0.0 | 119/0 |
| e2e_zstd | `wasmtime-aot-warm` | 144.7 | 0.00 | 0.08 | 0.00 | 0.00 | 0.02 | 70 | 571.3 KiB | 0.0 | 70/0 |
| e2e_compiler_vm | `wasmtime-winch` | 373.2 | 10.80 | 0.05 | 0.00 | 0.00 | 0.00 | 37 | 240.6 KiB | 44.9 | - |
| e2e_compiler_vm | `wasmtime-winch-to-aot` | 414.1 | 11.87 | 0.06 | 0.00 | 678.41 | 0.00 | 37 | 240.5 KiB | 49.3 | bg:38/38 (0.1ms) |
| e2e_compiler_vm | `wasmtime-aot-warm-wc` | 120.0 | 0.00 | 0.05 | 0.00 | 0.00 | 0.01 | 37 | 240.5 KiB | 0.0 | 37/0 |
| e2e_compiler_vm | `wasmtime-aot-warm` | 118.0 | 0.00 | 0.04 | 0.00 | 0.00 | 0.01 | 35 | 244.9 KiB | 0.0 | 35/0 |
| e2e_http_crypto_pipeline | `wasmtime-winch` | 403.6 | 14.54 | 0.07 | 0.00 | 0.00 | 0.00 | 60 | 259.6 KiB | 56.0 | - |
| e2e_http_crypto_pipeline | `wasmtime-winch-to-aot` | 452.2 | 16.80 | 0.10 | 0.00 | 703.75 | 0.00 | 60 | 259.6 KiB | 64.7 | bg:61/61 (0.1ms) |
| e2e_http_crypto_pipeline | `wasmtime-aot-warm-wc` | 121.5 | 0.00 | 0.06 | 0.00 | 0.00 | 0.03 | 60 | 259.6 KiB | 0.0 | 60/0 |
| e2e_http_crypto_pipeline | `wasmtime-aot-warm` | 121.0 | 0.00 | 0.06 | 0.00 | 0.00 | 0.02 | 50 | 273.2 KiB | 0.0 | 50/0 |
| e2e_graphics_png | `wasmtime-winch` | 394.7 | 14.35 | 0.05 | 0.00 | 0.00 | 0.00 | 40 | 293.2 KiB | 48.9 | - |
| e2e_graphics_png | `wasmtime-winch-to-aot` | 427.8 | 15.52 | 0.08 | 0.00 | 704.65 | 0.00 | 40 | 293.1 KiB | 52.9 | bg:41/41 (0.1ms) |
| e2e_graphics_png | `wasmtime-aot-warm-wc` | 128.8 | 0.00 | 0.06 | 0.00 | 0.00 | 0.01 | 40 | 293.1 KiB | 0.0 | 40/0 |
| e2e_graphics_png | `wasmtime-aot-warm` | 91.1 | 0.00 | 0.03 | 0.00 | 0.00 | 0.01 | 28 | 271.1 KiB | 0.0 | 28/0 |
| e2e_kv_engine | `wasmtime-winch` | 537.7 | 16.17 | 0.08 | 0.00 | 0.00 | 0.00 | 69 | 284.8 KiB | 56.8 | - |
| e2e_kv_engine | `wasmtime-winch-to-aot` | 612.1 | 18.85 | 0.12 | 0.00 | 760.22 | 0.00 | 69 | 284.9 KiB | 66.1 | bg:70/70 (5.1ms) |
| e2e_kv_engine | `wasmtime-aot-warm-wc` | 176.5 | 0.00 | 0.09 | 0.00 | 0.00 | 0.03 | 69 | 284.9 KiB | 0.0 | 69/0 |
| e2e_kv_engine | `wasmtime-aot-warm` | 170.9 | 0.00 | 0.07 | 0.00 | 0.00 | 0.02 | 63 | 341.7 KiB | 0.0 | 63/0 |
| e2e_transformer | `wasmtime-winch` | 527.2 | 20.42 | 0.09 | 0.00 | 0.00 | 0.00 | 81 | 344.8 KiB | 59.2 | - |
| e2e_transformer | `wasmtime-winch-to-aot` | 598.2 | 24.59 | 0.14 | 0.00 | 812.62 | 0.00 | 81 | 344.9 KiB | 71.3 | bg:82/82 (0.1ms) |
| e2e_transformer | `wasmtime-aot-warm-wc` | 155.6 | 0.00 | 0.09 | 0.00 | 0.00 | 0.03 | 81 | 344.9 KiB | 0.0 | 81/0 |
| e2e_transformer | `wasmtime-aot-warm` | 117.0 | 0.00 | 0.09 | 0.00 | 0.00 | 0.02 | 75 | 397.3 KiB | 0.0 | 75/0 |
| e2e_chess | `wasmtime-winch` | 932.8 | 13.07 | 0.06 | 0.00 | 0.00 | 0.00 | 44 | 287.6 KiB | 45.4 | - |
| e2e_chess | `wasmtime-winch-to-aot` | 1009.3 | 13.88 | 0.07 | 0.00 | 788.31 | 0.00 | 44 | 287.9 KiB | 48.2 | bg:45/45 (0.1ms) |
| e2e_chess | `wasmtime-aot-warm-wc` | 264.5 | 0.00 | 0.05 | 0.00 | 0.00 | 0.01 | 44 | 287.9 KiB | 0.0 | 44/0 |
| e2e_chess | `wasmtime-aot-warm` | 261.2 | 0.00 | 0.05 | 0.00 | 0.00 | 0.01 | 39 | 359.8 KiB | 0.0 | 39/0 |

