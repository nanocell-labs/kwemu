# kwemu Scientific Benchmark Report

## Environment & Methodology

- **Timestamp**: 2026-12-26T06:00:42.931Z
- **CPU**: Apple M5 (darwin/arm64, 10 cores, 16 GiB RAM)
- **OS**: `Darwin BigOrangeQWQdeMacBook-Air.local 27.2.0 Darwin Kernel Version 27.2.0: Wed Oct 14 23:48:06 PDT 2026; root:xnu-13432.41.4~25/RELEASE_ARM64_T8142 arm64`
- **Node**: v24.24.0 | **Zig**: 0.16.0 | **Commit**: `c3aa7cea0a96-dirty`
- **Methodology**: 1 warmup + 3 timed rounds per benchmark, **interleaved randomized backend order** per round (PRNG seed `20260401`), exact `exit_status` / `stdout_sha256` / `instret` verified on every run.
- **Hardware MMU (`CAP_HW_MMU`, `memory 1`) active**: `wasmtime-winch`, `wasmtime-winch-to-aot`, `wasmtime-aot-warm-wc`, `wasmtime-aot-warm`

## Aggregate Summary (Geometric Mean Across 9 Benchmarks)

| Backend | Geomean MIPS | vs native | vs cranelift | Median CV% | Total JIT Compiles | Total JIT Bytes | Median Compile (ms) | Median us/KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wasmtime-winch` | **639.8** | - | - | 0.88% | 934 | 4.83 MiB | 234.1 | 47.8 |
| `wasmtime-winch-to-aot` | **588.6** | - | - | 0.32% | 934 | 4.83 MiB | 269.6 | 52.5 |
| `wasmtime-aot-warm-wc` | **2080.3** | - | - | 0.15% | 934 | 4.83 MiB | 0.0 | 0.0 |
| `wasmtime-aot-warm` | **2161.0** | - | - | 1.21% | 698 | 4.74 MiB | 0.0 | 0.0 |

## Per-Benchmark Guest MIPS (Median [IQR, CV%])

| Benchmark | Minsns | wasmtime-winch | wasmtime-winch-to-aot | wasmtime-aot-warm-wc | wasmtime-aot-warm |
| --- | ---: | ---: | ---: | ---: | ---: |
| e2e_sqlite | 297.5 | 321.8 (0.2%) | 307.4 (0.2%) | 973.3 (0.2%) | 929.2 (1.2%) |
| e2e_quickjs | 396.5 | 359.4 (0.2%) | 343.3 (0.3%) | 1122.3 (0.1%) | 1092.3 (0.2%) |
| e2e_zstd | 319.7 | 835.1 (2.0%) | 766.0 (0.2%) | 2701.1 (4.7%) | 2533.2 (2.1%) |
| e2e_compiler_vm | 268.4 | 864.8 (2.1%) | 773.0 (0.5%) | 2781.7 (0.6%) | 2813.6 (3.2%) |
| e2e_http_crypto_pipeline | 339.0 | 927.7 (1.2%) | 868.1 (0.7%) | 3300.3 (0.0%) | 3110.7 (0.1%) |
| e2e_graphics_png | 267.6 | 837.4 (0.9%) | 765.7 (1.8%) | 2408.9 (2.4%) | 3397.9 (1.3%) |
| e2e_kv_engine | 393.9 | 803.3 (0.9%) | 718.8 (0.1%) | 2473.7 (0.9%) | 2575.0 (0.2%) |
| e2e_transformer | 261.9 | 572.0 (0.4%) | 513.0 (0.1%) | 2117.6 (0.1%) | 2475.4 (1.9%) |
| e2e_chess | 517.6 | 602.5 (0.0%) | 553.7 (0.8%) | 2135.0 (0.1%) | 2108.4 (0.4%) |

## JIT Compile & AOT Cache Breakdown (Medians per Benchmark)

| Benchmark | Backend | Exec (ms) | Compile (ms) | Inst (ms) | 1stCall (ms) | Ser (ms) | Deser (ms) | Compiles | JIT Bytes | us/KiB | AOT Hits/Misses |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| e2e_sqlite | `wasmtime-winch` | 925.6 | 55.43 | 0.24 | 0.00 | 0.00 | 0.00 | 229 | 1.18 MiB | 46.0 | - |
| e2e_sqlite | `wasmtime-winch-to-aot` | 968.7 | 68.46 | 0.33 | 0.00 | 2522.70 | 0.00 | 229 | 1.18 MiB | 56.7 | bg:230/230 (1.4ms) |
| e2e_sqlite | `wasmtime-aot-warm-wc` | 306.5 | 0.00 | 0.23 | 0.00 | 0.00 | 0.05 | 229 | 1.18 MiB | 0.0 | 229/0 |
| e2e_sqlite | `wasmtime-aot-warm` | 321.0 | 0.00 | 0.18 | 0.00 | 0.00 | 0.05 | 165 | 1.18 MiB | 0.0 | 165/0 |
| e2e_quickjs | `wasmtime-winch` | 1104.4 | 67.55 | 0.28 | 0.00 | 0.00 | 0.00 | 267 | 1.52 MiB | 43.5 | - |
| e2e_quickjs | `wasmtime-winch-to-aot` | 1155.9 | 75.40 | 0.38 | 0.00 | 3212.22 | 0.00 | 267 | 1.52 MiB | 48.5 | bg:268/268 (7.9ms) |
| e2e_quickjs | `wasmtime-aot-warm-wc` | 354.2 | 0.00 | 0.27 | 0.00 | 0.00 | 0.08 | 267 | 1.52 MiB | 0.0 | 267/0 |
| e2e_quickjs | `wasmtime-aot-warm` | 363.9 | 0.00 | 0.19 | 0.00 | 0.00 | 0.04 | 183 | 1.35 MiB | 0.0 | 183/0 |
| e2e_zstd | `wasmtime-winch` | 383.8 | 31.35 | 0.13 | 0.00 | 0.00 | 0.00 | 116 | 679.0 KiB | 46.2 | - |
| e2e_zstd | `wasmtime-winch-to-aot` | 418.3 | 34.87 | 0.19 | 0.00 | 1351.66 | 0.00 | 116 | 679.5 KiB | 51.3 | bg:117/117 (11.9ms) |
| e2e_zstd | `wasmtime-aot-warm-wc` | 119.2 | 0.00 | 0.14 | 0.00 | 0.00 | 0.03 | 116 | 679.5 KiB | 0.0 | 116/0 |
| e2e_zstd | `wasmtime-aot-warm` | 126.9 | 0.00 | 0.09 | 0.00 | 0.00 | 0.02 | 69 | 548.4 KiB | 0.0 | 69/0 |
| e2e_compiler_vm | `wasmtime-winch` | 311.3 | 9.08 | 0.04 | 0.00 | 0.00 | 0.00 | 35 | 190.7 KiB | 47.6 | - |
| e2e_compiler_vm | `wasmtime-winch-to-aot` | 348.1 | 10.03 | 0.06 | 0.00 | 662.49 | 0.00 | 35 | 190.9 KiB | 52.5 | bg:36/36 (0.1ms) |
| e2e_compiler_vm | `wasmtime-aot-warm-wc` | 97.2 | 0.00 | 0.05 | 0.00 | 0.00 | 0.01 | 35 | 190.9 KiB | 0.0 | 35/0 |
| e2e_compiler_vm | `wasmtime-aot-warm` | 96.2 | 0.00 | 0.04 | 0.00 | 0.00 | 0.01 | 33 | 192.7 KiB | 0.0 | 33/0 |
| e2e_http_crypto_pipeline | `wasmtime-winch` | 366.4 | 13.59 | 0.08 | 0.00 | 0.00 | 0.00 | 59 | 237.8 KiB | 57.1 | - |
| e2e_http_crypto_pipeline | `wasmtime-winch-to-aot` | 391.5 | 15.32 | 0.10 | 0.00 | 705.63 | 0.00 | 59 | 238.1 KiB | 64.3 | bg:60/60 (0.1ms) |
| e2e_http_crypto_pipeline | `wasmtime-aot-warm-wc` | 103.5 | 0.00 | 0.07 | 0.00 | 0.00 | 0.03 | 59 | 238.1 KiB | 0.0 | 59/0 |
| e2e_http_crypto_pipeline | `wasmtime-aot-warm` | 109.8 | 0.00 | 0.06 | 0.00 | 0.00 | 0.01 | 49 | 253.7 KiB | 0.0 | 49/0 |
| e2e_graphics_png | `wasmtime-winch` | 320.5 | 12.85 | 0.05 | 0.00 | 0.00 | 0.00 | 40 | 266.9 KiB | 48.1 | - |
| e2e_graphics_png | `wasmtime-winch-to-aot` | 350.4 | 13.94 | 0.07 | 0.00 | 786.69 | 0.00 | 40 | 267.1 KiB | 52.2 | bg:41/41 (67.3ms) |
| e2e_graphics_png | `wasmtime-aot-warm-wc` | 111.9 | 0.00 | 0.04 | 0.00 | 0.00 | 0.02 | 40 | 267.1 KiB | 0.0 | 40/0 |
| e2e_graphics_png | `wasmtime-aot-warm` | 79.5 | 0.00 | 0.03 | 0.00 | 0.00 | 0.01 | 28 | 262.1 KiB | 0.0 | 28/0 |
| e2e_kv_engine | `wasmtime-winch` | 491.3 | 15.07 | 0.07 | 0.00 | 0.00 | 0.00 | 68 | 263.2 KiB | 57.2 | - |
| e2e_kv_engine | `wasmtime-winch-to-aot` | 549.1 | 17.83 | 0.13 | 0.00 | 831.47 | 0.00 | 68 | 263.6 KiB | 67.6 | bg:69/69 (5.7ms) |
| e2e_kv_engine | `wasmtime-aot-warm-wc` | 160.1 | 0.00 | 0.08 | 0.00 | 0.00 | 0.03 | 68 | 263.6 KiB | 0.0 | 68/0 |
| e2e_kv_engine | `wasmtime-aot-warm` | 153.8 | 0.00 | 0.07 | 0.00 | 0.00 | 0.02 | 62 | 316.7 KiB | 0.0 | 62/0 |
| e2e_transformer | `wasmtime-winch` | 458.8 | 18.34 | 0.09 | 0.00 | 0.00 | 0.00 | 79 | 318.5 KiB | 57.6 | - |
| e2e_transformer | `wasmtime-winch-to-aot` | 511.4 | 21.92 | 0.14 | 0.00 | 781.78 | 0.00 | 79 | 318.9 KiB | 68.7 | bg:80/80 (0.1ms) |
| e2e_transformer | `wasmtime-aot-warm-wc` | 124.5 | 0.00 | 0.09 | 0.00 | 0.00 | 0.02 | 79 | 318.9 KiB | 0.0 | 79/0 |
| e2e_transformer | `wasmtime-aot-warm` | 106.7 | 0.00 | 0.09 | 0.00 | 0.00 | 0.02 | 73 | 395.9 KiB | 0.0 | 73/0 |
| e2e_chess | `wasmtime-winch` | 860.0 | 10.89 | 0.05 | 0.00 | 0.00 | 0.00 | 41 | 227.7 KiB | 47.8 | - |
| e2e_chess | `wasmtime-winch-to-aot` | 935.7 | 11.86 | 0.07 | 0.00 | 722.65 | 0.00 | 41 | 227.9 KiB | 52.0 | bg:42/42 (0.1ms) |
| e2e_chess | `wasmtime-aot-warm-wc` | 243.4 | 0.00 | 0.04 | 0.00 | 0.00 | 0.01 | 41 | 227.9 KiB | 0.0 | 41/0 |
| e2e_chess | `wasmtime-aot-warm` | 246.2 | 0.00 | 0.05 | 0.00 | 0.00 | 0.01 | 36 | 287.7 KiB | 0.0 | 36/0 |

