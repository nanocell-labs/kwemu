# kwemu Scientific Benchmark Report

## Environment & Methodology

- **Timestamp**: 2026-12-25T21:46:45.141Z
- **CPU**: Apple M5 (darwin/arm64, 10 cores, 16 GiB RAM)
- **OS**: `Darwin BigOrangeQWQdeMacBook-Air.local 27.2.0 Darwin Kernel Version 27.2.0: Wed Oct 14 23:48:06 PDT 2026; root:xnu-13432.41.4~25/RELEASE_ARM64_T8142 arm64`
- **Node**: v24.24.0 | **Zig**: 0.16.0 | **Commit**: `1621f818c65f-dirty`
- **Methodology**: 1 warmup + 3 timed rounds per benchmark, **interleaved randomized backend order** per round (PRNG seed `20260401`), exact `exit_status` / `stdout_sha256` / `instret` verified on every run.

## Aggregate Summary (Geometric Mean Across 9 Benchmarks)

| Backend | Geomean MIPS | vs native | vs cranelift | Median CV% | Total JIT Compiles | Total JIT Bytes | Median Compile (ms) | Median us/KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wasmtime-winch` | **551.8** | - | - | 0.36% | 952 | 5.56 MiB | 259.0 | 46.1 |
| `wasmtime-winch-to-aot` | **498.8** | - | - | 0.53% | 952 | 5.56 MiB | 308.7 | 54.8 |
| `wasmtime-aot-warm-wc` | **1747.0** | - | - | 0.95% | 952 | 5.56 MiB | 0.0 | 0.0 |
| `wasmtime-aot-warm` | **1800.5** | - | - | 0.69% | 728 | 5.74 MiB | 0.0 | 0.0 |

## Per-Benchmark Guest MIPS (Median [IQR, CV%])

| Benchmark | Minsns | wasmtime-winch | wasmtime-winch-to-aot | wasmtime-aot-warm-wc | wasmtime-aot-warm |
| --- | ---: | ---: | ---: | ---: | ---: |
| e2e_sqlite | 297.5 | 286.3 (0.1%) | 257.3 (1.7%) | 863.9 (0.9%) | 834.7 (0.6%) |
| e2e_quickjs | 396.5 | 311.6 (0.0%) | 287.8 (0.1%) | 972.5 (0.4%) | 935.7 (0.4%) |
| e2e_zstd | 319.7 | 737.8 (0.7%) | 645.4 (0.5%) | 2298.1 (0.6%) | 2061.7 (0.6%) |
| e2e_compiler_vm | 268.4 | 696.3 (0.4%) | 627.6 (0.0%) | 2149.8 (0.1%) | 2146.3 (2.8%) |
| e2e_http_crypto_pipeline | 339.0 | 847.6 (0.8%) | 747.9 (2.1%) | 2615.9 (0.8%) | 2670.4 (0.1%) |
| e2e_graphics_png | 267.6 | 657.9 (1.1%) | 589.6 (1.1%) | 1963.4 (2.6%) | 2843.1 (0.7%) |
| e2e_kv_engine | 393.9 | 715.7 (0.2%) | 657.9 (0.9%) | 2288.0 (1.0%) | 2214.0 (3.4%) |
| e2e_transformer | 261.9 | 479.4 (0.4%) | 434.7 (0.2%) | 1705.3 (1.5%) | 1871.9 (2.1%) |
| e2e_chess | 517.6 | 540.6 (0.2%) | 505.3 (0.5%) | 1822.2 (1.2%) | 1828.6 (2.2%) |

## JIT Compile & AOT Cache Breakdown (Medians per Benchmark)

| Benchmark | Backend | Exec (ms) | Compile (ms) | Inst (ms) | 1stCall (ms) | Ser (ms) | Deser (ms) | Compiles | JIT Bytes | us/KiB | AOT Hits/Misses |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| e2e_sqlite | `wasmtime-winch` | 1040.3 | 62.19 | 0.25 | 0.00 | 0.00 | 0.00 | 238 | 1.40 MiB | 43.4 | - |
| e2e_sqlite | `wasmtime-winch-to-aot` | 1157.2 | 74.63 | 0.34 | 0.00 | 1166.65 | 0.00 | 238 | 1.40 MiB | 52.1 | bg:239/239 (0.2ms) |
| e2e_sqlite | `wasmtime-aot-warm-wc` | 345.2 | 0.00 | 0.22 | 0.00 | 0.00 | 0.06 | 238 | 1.40 MiB | 0.0 | 238/0 |
| e2e_sqlite | `wasmtime-aot-warm` | 357.3 | 0.00 | 0.18 | 0.00 | 0.00 | 0.04 | 177 | 1.46 MiB | 0.0 | 177/0 |
| e2e_quickjs | `wasmtime-winch` | 1273.7 | 72.80 | 0.29 | 0.00 | 0.00 | 0.00 | 263 | 1.66 MiB | 42.7 | - |
| e2e_quickjs | `wasmtime-winch-to-aot` | 1378.7 | 86.73 | 0.41 | 0.00 | 1386.84 | 0.00 | 263 | 1.67 MiB | 50.9 | bg:264/264 (6.6ms) |
| e2e_quickjs | `wasmtime-aot-warm-wc` | 408.5 | 0.00 | 0.26 | 0.00 | 0.00 | 0.07 | 263 | 1.67 MiB | 0.0 | 263/0 |
| e2e_quickjs | `wasmtime-aot-warm` | 424.6 | 0.00 | 0.18 | 0.00 | 0.00 | 0.04 | 185 | 1.55 MiB | 0.0 | 185/0 |
| e2e_zstd | `wasmtime-winch` | 434.2 | 33.55 | 0.13 | 0.00 | 0.00 | 0.00 | 118 | 727.3 KiB | 46.1 | - |
| e2e_zstd | `wasmtime-winch-to-aot` | 496.3 | 39.82 | 0.20 | 0.00 | 774.87 | 0.00 | 118 | 727.3 KiB | 54.8 | bg:119/119 (11.0ms) |
| e2e_zstd | `wasmtime-aot-warm-wc` | 139.9 | 0.00 | 0.12 | 0.00 | 0.00 | 0.03 | 118 | 727.3 KiB | 0.0 | 118/0 |
| e2e_zstd | `wasmtime-aot-warm` | 155.9 | 0.00 | 0.08 | 0.00 | 0.00 | 0.02 | 73 | 651.0 KiB | 0.0 | 73/0 |
| e2e_compiler_vm | `wasmtime-winch` | 386.4 | 11.65 | 0.05 | 0.00 | 0.00 | 0.00 | 38 | 282.0 KiB | 41.3 | - |
| e2e_compiler_vm | `wasmtime-winch-to-aot` | 428.7 | 12.70 | 0.07 | 0.00 | 416.15 | 0.00 | 38 | 281.9 KiB | 45.0 | bg:39/39 (0.2ms) |
| e2e_compiler_vm | `wasmtime-aot-warm-wc` | 125.6 | 0.00 | 0.04 | 0.00 | 0.00 | 0.01 | 38 | 281.9 KiB | 0.0 | 38/0 |
| e2e_compiler_vm | `wasmtime-aot-warm` | 125.8 | 0.00 | 0.03 | 0.00 | 0.00 | 0.01 | 32 | 291.2 KiB | 0.0 | 32/0 |
| e2e_http_crypto_pipeline | `wasmtime-winch` | 401.0 | 14.71 | 0.07 | 0.00 | 0.00 | 0.00 | 60 | 274.5 KiB | 53.6 | - |
| e2e_http_crypto_pipeline | `wasmtime-winch-to-aot` | 454.2 | 18.35 | 0.10 | 0.00 | 475.79 | 0.00 | 60 | 274.5 KiB | 66.8 | bg:61/61 (0.2ms) |
| e2e_http_crypto_pipeline | `wasmtime-aot-warm-wc` | 130.4 | 0.00 | 0.06 | 0.00 | 0.00 | 0.02 | 60 | 274.5 KiB | 0.0 | 60/0 |
| e2e_http_crypto_pipeline | `wasmtime-aot-warm` | 127.7 | 0.00 | 0.06 | 0.00 | 0.00 | 0.02 | 52 | 342.4 KiB | 0.0 | 52/0 |
| e2e_graphics_png | `wasmtime-winch` | 407.6 | 13.94 | 0.05 | 0.00 | 0.00 | 0.00 | 40 | 294.9 KiB | 47.3 | - |
| e2e_graphics_png | `wasmtime-winch-to-aot` | 454.8 | 17.21 | 0.08 | 0.00 | 420.32 | 0.00 | 40 | 294.9 KiB | 58.4 | bg:41/41 (0.2ms) |
| e2e_graphics_png | `wasmtime-aot-warm-wc` | 137.0 | 0.00 | 0.05 | 0.00 | 0.00 | 0.02 | 40 | 294.9 KiB | 0.0 | 40/0 |
| e2e_graphics_png | `wasmtime-aot-warm` | 94.8 | 0.00 | 0.03 | 0.00 | 0.00 | 0.01 | 30 | 303.0 KiB | 0.0 | 30/0 |
| e2e_kv_engine | `wasmtime-winch` | 551.3 | 16.31 | 0.08 | 0.00 | 0.00 | 0.00 | 69 | 296.7 KiB | 55.0 | - |
| e2e_kv_engine | `wasmtime-winch-to-aot` | 599.6 | 19.19 | 0.13 | 0.00 | 489.21 | 0.00 | 69 | 296.8 KiB | 64.6 | bg:70/70 (1.9ms) |
| e2e_kv_engine | `wasmtime-aot-warm-wc` | 172.9 | 0.00 | 0.07 | 0.00 | 0.00 | 0.02 | 69 | 296.8 KiB | 0.0 | 69/0 |
| e2e_kv_engine | `wasmtime-aot-warm` | 178.8 | 0.00 | 0.06 | 0.00 | 0.00 | 0.02 | 63 | 342.0 KiB | 0.0 | 63/0 |
| e2e_transformer | `wasmtime-winch` | 547.1 | 20.37 | 0.09 | 0.00 | 0.00 | 0.00 | 81 | 359.2 KiB | 56.7 | - |
| e2e_transformer | `wasmtime-winch-to-aot` | 603.3 | 25.52 | 0.14 | 0.00 | 521.52 | 0.00 | 81 | 359.3 KiB | 71.0 | bg:82/82 (0.2ms) |
| e2e_transformer | `wasmtime-aot-warm-wc` | 154.3 | 0.00 | 0.08 | 0.00 | 0.00 | 0.02 | 81 | 359.3 KiB | 0.0 | 81/0 |
| e2e_transformer | `wasmtime-aot-warm` | 140.7 | 0.00 | 0.07 | 0.00 | 0.00 | 0.02 | 76 | 438.4 KiB | 0.0 | 76/0 |
| e2e_chess | `wasmtime-winch` | 958.4 | 13.50 | 0.06 | 0.00 | 0.00 | 0.00 | 45 | 325.3 KiB | 41.5 | - |
| e2e_chess | `wasmtime-winch-to-aot` | 1025.3 | 14.59 | 0.08 | 0.00 | 439.01 | 0.00 | 45 | 325.4 KiB | 44.8 | bg:46/46 (0.2ms) |
| e2e_chess | `wasmtime-aot-warm-wc` | 284.8 | 0.00 | 0.05 | 0.00 | 0.00 | 0.01 | 45 | 325.4 KiB | 0.0 | 45/0 |
| e2e_chess | `wasmtime-aot-warm` | 283.8 | 0.00 | 0.04 | 0.00 | 0.00 | 0.01 | 40 | 422.5 KiB | 0.0 | 40/0 |

