# kwemu Scientific Benchmark Report

## Environment & Methodology

- **Timestamp**: 2026-12-25T21:06:09.629Z
- **CPU**: Apple M5 (darwin/arm64, 10 cores, 16 GiB RAM)
- **OS**: `Darwin BigOrangeQWQdeMacBook-Air.local 27.2.0 Darwin Kernel Version 27.2.0: Wed Oct 14 23:48:06 PDT 2026; root:xnu-13432.41.4~25/RELEASE_ARM64_T8142 arm64`
- **Node**: v24.24.0 | **Zig**: 0.16.0 | **Commit**: `152ffb279324-dirty`
- **Methodology**: 1 warmup + 3 timed rounds per benchmark, **interleaved randomized backend order** per round (PRNG seed `20260401`), exact `exit_status` / `stdout_sha256` / `instret` verified on every run.

## Aggregate Summary (Geometric Mean Across 9 Benchmarks)

| Backend | Geomean MIPS | vs native | vs cranelift | Median CV% | Total JIT Compiles | Total JIT Bytes | Median Compile (ms) | Median us/KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wasmtime-winch` | **549.0** | - | - | 0.42% | 952 | 5.64 MiB | 269.2 | 46.9 |
| `wasmtime-winch-to-aot` | **435.8** | - | - | 0.72% | 952 | 5.64 MiB | 1174.2 | 344.2 |
| `wasmtime-aot-warm-wc` | **1749.8** | - | - | 0.34% | 952 | 5.64 MiB | 0.0 | 0.0 |
| `wasmtime-aot-warm` | **1700.2** | - | - | 0.42% | 705 | 5.16 MiB | 0.0 | 0.0 |

## Per-Benchmark Guest MIPS (Median [IQR, CV%])

| Benchmark | Minsns | wasmtime-winch | wasmtime-winch-to-aot | wasmtime-aot-warm-wc | wasmtime-aot-warm |
| --- | ---: | ---: | ---: | ---: | ---: |
| e2e_sqlite | 297.5 | 281.1 (0.0%) | 235.5 (0.7%) | 850.9 (0.0%) | 799.4 (2.1%) |
| e2e_quickjs | 396.5 | 312.2 (0.1%) | 271.8 (0.4%) | 953.0 (0.3%) | 895.1 (0.2%) |
| e2e_zstd | 319.7 | 715.5 (0.8%) | 541.4 (1.2%) | 2265.2 (0.2%) | 2081.1 (1.1%) |
| e2e_compiler_vm | 268.4 | 712.7 (0.1%) | 509.3 (2.6%) | 2212.4 (2.0%) | 2155.4 (0.4%) |
| e2e_http_crypto_pipeline | 339.0 | 848.2 (1.4%) | 632.2 (0.2%) | 2734.8 (1.6%) | 2773.1 (4.7%) |
| e2e_graphics_png | 267.6 | 653.1 (1.5%) | 494.7 (1.2%) | 1948.5 (1.2%) | 2488.5 (0.2%) |
| e2e_kv_engine | 393.9 | 709.1 (0.4%) | 575.9 (0.5%) | 2268.9 (0.2%) | 2268.7 (0.3%) |
| e2e_transformer | 261.9 | 482.6 (0.6%) | 384.5 (1.0%) | 1685.7 (2.4%) | 1362.8 (0.0%) |
| e2e_chess | 517.6 | 534.3 (0.2%) | 463.9 (0.0%) | 1857.0 (0.1%) | 1733.7 (1.7%) |

## JIT Compile & AOT Cache Breakdown (Medians per Benchmark)

| Benchmark | Backend | Exec (ms) | Compile (ms) | Inst (ms) | 1stCall (ms) | Ser (ms) | Deser (ms) | Compiles | JIT Bytes | us/KiB | AOT Hits/Misses |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| e2e_sqlite | `wasmtime-winch` | 1059.4 | 64.50 | 0.25 | 0.00 | 0.00 | 0.00 | 237 | 1.40 MiB | 44.9 | - |
| e2e_sqlite | `wasmtime-winch-to-aot` | 1264.3 | 171.05 | 0.40 | 0.00 | 882.57 | 0.00 | 237 | 1.40 MiB | 119.0 | bg:238/238 (0.1ms) |
| e2e_sqlite | `wasmtime-aot-warm-wc` | 350.4 | 0.00 | 0.24 | 0.00 | 0.00 | 0.06 | 237 | 1.40 MiB | 0.0 | 237/0 |
| e2e_sqlite | `wasmtime-aot-warm` | 372.9 | 0.00 | 0.18 | 0.00 | 0.00 | 0.04 | 175 | 1.36 MiB | 0.0 | 175/0 |
| e2e_quickjs | `wasmtime-winch` | 1270.9 | 73.75 | 0.27 | 0.00 | 0.00 | 0.00 | 263 | 1.68 MiB | 42.9 | - |
| e2e_quickjs | `wasmtime-winch-to-aot` | 1460.1 | 183.11 | 0.43 | 0.00 | 1050.92 | 0.00 | 263 | 1.68 MiB | 106.4 | bg:264/264 (6.9ms) |
| e2e_quickjs | `wasmtime-aot-warm-wc` | 416.9 | 0.00 | 0.26 | 0.00 | 0.00 | 0.07 | 263 | 1.68 MiB | 0.0 | 263/0 |
| e2e_quickjs | `wasmtime-aot-warm` | 443.8 | 0.00 | 0.19 | 0.00 | 0.00 | 0.05 | 182 | 1.45 MiB | 0.0 | 182/0 |
| e2e_zstd | `wasmtime-winch` | 447.7 | 36.22 | 0.13 | 0.00 | 0.00 | 0.00 | 119 | 760.3 KiB | 47.6 | - |
| e2e_zstd | `wasmtime-winch-to-aot` | 591.4 | 131.09 | 0.21 | 0.00 | 548.17 | 0.00 | 119 | 760.3 KiB | 172.4 | bg:120/120 (9.9ms) |
| e2e_zstd | `wasmtime-aot-warm-wc` | 141.9 | 0.00 | 0.13 | 0.00 | 0.00 | 0.04 | 119 | 760.3 KiB | 0.0 | 119/0 |
| e2e_zstd | `wasmtime-aot-warm` | 154.4 | 0.00 | 0.07 | 0.00 | 0.00 | 0.02 | 66 | 571.6 KiB | 0.0 | 66/0 |
| e2e_compiler_vm | `wasmtime-winch` | 377.4 | 12.01 | 0.04 | 0.00 | 0.00 | 0.00 | 38 | 284.1 KiB | 42.3 | - |
| e2e_compiler_vm | `wasmtime-winch-to-aot` | 527.9 | 110.95 | 0.09 | 0.00 | 287.92 | 0.00 | 38 | 283.9 KiB | 390.7 | bg:39/39 (0.1ms) |
| e2e_compiler_vm | `wasmtime-aot-warm-wc` | 122.1 | 0.00 | 0.05 | 0.00 | 0.00 | 0.01 | 38 | 283.9 KiB | 0.0 | 38/0 |
| e2e_compiler_vm | `wasmtime-aot-warm` | 125.3 | 0.00 | 0.04 | 0.00 | 0.00 | 0.01 | 34 | 271.4 KiB | 0.0 | 34/0 |
| e2e_http_crypto_pipeline | `wasmtime-winch` | 400.6 | 15.10 | 0.07 | 0.00 | 0.00 | 0.00 | 60 | 277.6 KiB | 54.4 | - |
| e2e_http_crypto_pipeline | `wasmtime-winch-to-aot` | 537.2 | 113.51 | 0.13 | 0.00 | 302.78 | 0.00 | 60 | 277.7 KiB | 408.7 | bg:61/61 (0.1ms) |
| e2e_http_crypto_pipeline | `wasmtime-aot-warm-wc` | 124.6 | 0.00 | 0.06 | 0.00 | 0.00 | 0.02 | 60 | 277.7 KiB | 0.0 | 60/0 |
| e2e_http_crypto_pipeline | `wasmtime-aot-warm` | 123.0 | 0.00 | 0.06 | 0.00 | 0.00 | 0.02 | 52 | 294.1 KiB | 0.0 | 52/0 |
| e2e_graphics_png | `wasmtime-winch` | 410.6 | 14.29 | 0.05 | 0.00 | 0.00 | 0.00 | 40 | 304.3 KiB | 46.9 | - |
| e2e_graphics_png | `wasmtime-winch-to-aot` | 541.8 | 111.69 | 0.09 | 0.00 | 286.24 | 0.00 | 40 | 304.3 KiB | 367.1 | bg:41/41 (0.1ms) |
| e2e_graphics_png | `wasmtime-aot-warm-wc` | 138.1 | 0.00 | 0.05 | 0.00 | 0.00 | 0.01 | 40 | 304.3 KiB | 0.0 | 40/0 |
| e2e_graphics_png | `wasmtime-aot-warm` | 108.3 | 0.00 | 0.03 | 0.00 | 0.00 | 0.01 | 30 | 256.1 KiB | 0.0 | 30/0 |
| e2e_kv_engine | `wasmtime-winch` | 556.5 | 17.62 | 0.08 | 0.00 | 0.00 | 0.00 | 69 | 299.0 KiB | 58.9 | - |
| e2e_kv_engine | `wasmtime-winch-to-aot` | 684.9 | 114.28 | 0.12 | 0.00 | 314.41 | 0.00 | 69 | 299.2 KiB | 382.0 | bg:70/70 (1.9ms) |
| e2e_kv_engine | `wasmtime-aot-warm-wc` | 174.3 | 0.00 | 0.08 | 0.00 | 0.00 | 0.02 | 69 | 299.2 KiB | 0.0 | 69/0 |
| e2e_kv_engine | `wasmtime-aot-warm` | 174.4 | 0.00 | 0.06 | 0.00 | 0.00 | 0.02 | 64 | 341.8 KiB | 0.0 | 64/0 |
| e2e_transformer | `wasmtime-winch` | 543.5 | 21.41 | 0.09 | 0.00 | 0.00 | 0.00 | 81 | 363.7 KiB | 58.9 | - |
| e2e_transformer | `wasmtime-winch-to-aot` | 681.9 | 125.26 | 0.13 | 0.00 | 344.00 | 0.00 | 81 | 363.9 KiB | 344.2 | bg:82/82 (0.1ms) |
| e2e_transformer | `wasmtime-aot-warm-wc` | 156.1 | 0.00 | 0.08 | 0.00 | 0.00 | 0.02 | 81 | 363.9 KiB | 0.0 | 81/0 |
| e2e_transformer | `wasmtime-aot-warm` | 192.9 | 0.00 | 0.08 | 0.00 | 0.00 | 0.02 | 65 | 341.7 KiB | 0.0 | 65/0 |
| e2e_chess | `wasmtime-winch` | 969.6 | 14.29 | 0.06 | 0.00 | 0.00 | 0.00 | 45 | 328.8 KiB | 43.4 | - |
| e2e_chess | `wasmtime-winch-to-aot` | 1116.6 | 113.25 | 0.09 | 0.00 | 291.78 | 0.00 | 45 | 329.0 KiB | 344.2 | bg:46/46 (0.1ms) |
| e2e_chess | `wasmtime-aot-warm-wc` | 279.5 | 0.00 | 0.04 | 0.00 | 0.00 | 0.01 | 45 | 329.0 KiB | 0.0 | 45/0 |
| e2e_chess | `wasmtime-aot-warm` | 299.3 | 0.00 | 0.05 | 0.00 | 0.00 | 0.01 | 37 | 335.2 KiB | 0.0 | 37/0 |

