# kwemu Scientific Benchmark Report

## Environment & Methodology

- **Timestamp**: 2026-12-25T18:49:16.353Z
- **CPU**: Apple M5 (darwin/arm64, 10 cores, 16 GiB RAM)
- **OS**: `Darwin BigOrangeQWQdeMacBook-Air.local 27.2.0 Darwin Kernel Version 27.2.0: Wed Oct 14 23:48:06 PDT 2026; root:xnu-13432.41.4~25/RELEASE_ARM64_T8142 arm64`
- **Node**: v24.24.0 | **Zig**: 0.16.0 | **Commit**: `eb142b038509-dirty`
- **Methodology**: 1 warmup + 3 timed rounds per benchmark, **interleaved randomized backend order** per round (PRNG seed `20260401`), exact `exit_status` / `stdout_sha256` / `instret` verified on every run.

## Aggregate Summary (Geometric Mean Across 17 Benchmarks)

| Backend | Geomean MIPS | vs native | vs cranelift | Median CV% | Total JIT Compiles | Total JIT Bytes | Median Compile (ms) | Median us/KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wasmtime-winch` | **418.7** | - | 0.56x | 1.91% | 1235 | 5.50 MiB | 357.6 | 69.3 |
| `wasmtime-cranelift` | **744.4** | - | 1.00x | 2.19% | 853 | 6.10 MiB | 2721.4 | 435.0 |
| `wasmtime-aot-cold` | **736.7** | - | 0.99x | 1.79% | 853 | 6.11 MiB | 2749.0 | 447.5 |
| `wasmtime-aot-warm` | **1410.0** | - | 1.89x | 0.93% | 853 | 6.11 MiB | 0.0 | 0.0 |

## Geometric Mean MIPS by Suite

| Suite | Cases | `wasmtime-winch` | `wasmtime-cranelift` | `wasmtime-aot-cold` | `wasmtime-aot-warm` |
| --- | ---: | ---: | ---: | ---: | ---: |
| e2e | 9 | 372.0 | 648.6 | 631.8 | 1276.3 |
| corpus | 6 | 358.2 | 577.2 | 581.7 | 1168.8 |
| core | 2 | 1138.5 | 2965.7 | 2987.2 | 3877.2 |

## Per-Benchmark Guest MIPS (Median [IQR, CV%])

| Benchmark | Minsns | wasmtime-winch | wasmtime-cranelift | wasmtime-aot-cold | wasmtime-aot-warm |
| --- | ---: | ---: | ---: | ---: | ---: |
| json_parse | 100.4 | 282.7 (1.9%) | 423.1 (1.1%) | 410.4 (2.2%) | 876.4 (1.3%) |
| huffman | 119.3 | 640.2 (2.2%) | 1144.5 (2.4%) | 1192.8 (0.2%) | 2078.2 (0.1%) |
| bytecode_vm | 102.3 | 301.4 (1.9%) | 646.1 (3.8%) | 660.5 (1.8%) | 1077.7 (2.0%) |
| gemm_lu | 72.8 | 111.5 (0.6%) | 481.1 (1.0%) | 406.0 (11.1%) | 747.8 (9.4%) |
| img_conv_simd | 77.2 | 702.9 (1.3%) | 787.7 (0.4%) | 825.9 (7.2%) | 1477.7 (2.4%) |
| q8_matmul | 55.6 | 494.4 (5.3%) | 312.0 (13.7%) | 357.3 (3.8%) | 1175.1 (0.3%) |
| e2e_sqlite | 297.5 | 240.6 (0.3%) | 314.4 (4.0%) | 304.2 (1.7%) | 753.0 (4.0%) |
| e2e_quickjs | 396.5 | 271.8 (0.8%) | 362.2 (1.5%) | 350.3 (0.4%) | 819.0 (0.2%) |
| e2e_zstd | 319.7 | 534.7 (1.9%) | 739.0 (0.6%) | 788.0 (0.7%) | 1806.0 (0.3%) |
| e2e_compiler_vm | 268.4 | 448.3 (8.0%) | 895.1 (1.7%) | 916.8 (11.8%) | 1954.1 (0.9%) |
| e2e_http_crypto_pipeline | 339.0 | 407.7 (9.4%) | 847.9 (3.0%) | 835.9 (1.6%) | 1634.3 (0.2%) |
| e2e_graphics_png | 267.6 | 286.7 (2.3%) | 504.3 (0.8%) | 550.3 (9.8%) | 1044.0 (9.8%) |
| e2e_kv_engine | 393.9 | 536.0 (0.6%) | 1083.4 (2.2%) | 1072.0 (3.6%) | 1801.5 (0.4%) |
| e2e_transformer | 261.9 | 363.1 (2.5%) | 552.6 (4.0%) | 525.4 (1.7%) | 912.4 (3.2%) |
| e2e_chess | 517.6 | 382.5 (3.0%) | 1054.0 (7.9%) | 804.6 (3.6%) | 1472.2 (0.8%) |
| core/kbench-mem | 65.3 | 881.6 (6.9%) | 2288.9 (0.5%) | 2263.2 (0.3%) | 2950.3 (5.2%) |
| core/kbench-sha | 171.9 | 1470.2 (0.2%) | 3842.5 (2.4%) | 3942.7 (0.0%) | 5095.3 (0.9%) |

## JIT Compile & AOT Cache Breakdown (Medians per Benchmark)

| Benchmark | Backend | Exec (ms) | Compile (ms) | Inst (ms) | 1stCall (ms) | Ser (ms) | Deser (ms) | Compiles | JIT Bytes | us/KiB | AOT Hits/Misses |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| json_parse | `wasmtime-winch` | 355.9 | 19.65 | 0.09 | 0.33 | 0.00 | 0.00 | 80 | 346.2 KiB | 56.8 | - |
| json_parse | `wasmtime-cranelift` | 238.0 | 120.76 | 0.06 | 0.25 | 0.00 | 0.00 | 43 | 429.3 KiB | 281.3 | - |
| json_parse | `wasmtime-aot-cold` | 245.3 | 124.55 | 0.08 | 0.27 | 6.97 | 0.00 | 43 | 430.0 KiB | 289.6 | 0/43 |
| json_parse | `wasmtime-aot-warm` | 115.2 | 0.00 | 0.04 | 0.27 | 0.00 | 1.88 | 43 | 430.0 KiB | 0.0 | 43/0 |
| huffman | `wasmtime-winch` | 187.5 | 8.50 | 0.05 | 0.16 | 0.00 | 0.00 | 32 | 110.1 KiB | 77.2 | - |
| huffman | `wasmtime-cranelift` | 105.2 | 40.13 | 0.05 | 0.15 | 0.00 | 0.00 | 26 | 103.5 KiB | 387.6 | - |
| huffman | `wasmtime-aot-cold` | 100.9 | 37.99 | 0.05 | 0.13 | 4.47 | 0.00 | 26 | 103.7 KiB | 366.5 | 0/26 |
| huffman | `wasmtime-aot-warm` | 58.2 | 0.00 | 0.03 | 0.11 | 0.00 | 1.21 | 26 | 103.7 KiB | 0.0 | 26/0 |
| bytecode_vm | `wasmtime-winch` | 340.4 | 4.66 | 0.03 | 0.11 | 0.00 | 0.00 | 20 | 70.4 KiB | 66.2 | - |
| bytecode_vm | `wasmtime-cranelift` | 159.2 | 49.60 | 0.03 | 0.10 | 0.00 | 0.00 | 19 | 88.9 KiB | 558.2 | - |
| bytecode_vm | `wasmtime-aot-cold` | 155.7 | 49.25 | 0.04 | 0.11 | 3.21 | 0.00 | 19 | 88.8 KiB | 554.3 | 0/19 |
| bytecode_vm | `wasmtime-aot-warm` | 95.6 | 0.00 | 0.02 | 0.10 | 0.00 | 0.81 | 19 | 88.8 KiB | 0.0 | 19/0 |
| gemm_lu | `wasmtime-winch` | 653.8 | 11.98 | 0.05 | 0.16 | 0.00 | 0.00 | 34 | 230.1 KiB | 52.1 | - |
| gemm_lu | `wasmtime-cranelift` | 152.1 | 49.59 | 0.05 | 0.19 | 0.00 | 0.00 | 33 | 173.5 KiB | 285.8 | - |
| gemm_lu | `wasmtime-aot-cold` | 180.1 | 56.16 | 0.07 | 0.20 | 6.02 | 0.00 | 33 | 173.5 KiB | 323.6 | 0/33 |
| gemm_lu | `wasmtime-aot-warm` | 98.0 | 0.00 | 0.03 | 0.17 | 0.00 | 1.47 | 33 | 173.5 KiB | 0.0 | 33/0 |
| img_conv_simd | `wasmtime-winch` | 111.2 | 8.48 | 0.04 | 0.13 | 0.00 | 0.00 | 25 | 93.3 KiB | 90.9 | - |
| img_conv_simd | `wasmtime-cranelift` | 99.1 | 37.02 | 0.04 | 0.13 | 0.00 | 0.00 | 21 | 92.7 KiB | 399.3 | - |
| img_conv_simd | `wasmtime-aot-cold` | 94.5 | 35.96 | 0.05 | 0.13 | 4.00 | 0.00 | 21 | 92.8 KiB | 387.7 | 0/21 |
| img_conv_simd | `wasmtime-aot-warm` | 53.2 | 0.00 | 0.02 | 0.12 | 0.00 | 0.97 | 21 | 92.8 KiB | 0.0 | 21/0 |
| q8_matmul | `wasmtime-winch` | 113.8 | 5.33 | 0.02 | 0.07 | 0.00 | 0.00 | 12 | 68.9 KiB | 77.3 | - |
| q8_matmul | `wasmtime-cranelift` | 179.3 | 123.26 | 0.02 | 0.05 | 0.00 | 0.00 | 6 | 68.2 KiB | 1808.5 | - |
| q8_matmul | `wasmtime-aot-cold` | 156.7 | 102.44 | 0.02 | 0.05 | 1.69 | 0.00 | 6 | 68.0 KiB | 1507.2 | 0/6 |
| q8_matmul | `wasmtime-aot-warm` | 48.2 | 0.00 | 0.01 | 0.04 | 0.00 | 0.45 | 6 | 68.0 KiB | 0.0 | 6/0 |
| e2e_sqlite | `wasmtime-winch` | 1237.7 | 64.66 | 0.33 | 1.14 | 0.00 | 0.00 | 276 | 1.12 MiB | 56.3 | - |
| e2e_sqlite | `wasmtime-cranelift` | 947.1 | 514.66 | 0.29 | 1.01 | 0.00 | 0.00 | 180 | 1.44 MiB | 348.1 | - |
| e2e_sqlite | `wasmtime-aot-cold` | 979.1 | 529.15 | 0.33 | 1.07 | 29.80 | 0.00 | 180 | 1.45 MiB | 357.5 | 0/180 |
| e2e_sqlite | `wasmtime-aot-warm` | 395.9 | 0.00 | 0.18 | 0.90 | 0.00 | 7.82 | 180 | 1.45 MiB | 0.0 | 180/0 |
| e2e_quickjs | `wasmtime-winch` | 1460.1 | 70.84 | 0.36 | 1.21 | 0.00 | 0.00 | 281 | 1.30 MiB | 53.4 | - |
| e2e_quickjs | `wasmtime-cranelift` | 1095.9 | 588.04 | 0.29 | 1.00 | 0.00 | 0.00 | 181 | 1.32 MiB | 435.0 | - |
| e2e_quickjs | `wasmtime-aot-cold` | 1133.2 | 605.49 | 0.34 | 1.09 | 30.29 | 0.00 | 181 | 1.32 MiB | 447.5 | 0/181 |
| e2e_quickjs | `wasmtime-aot-warm` | 485.0 | 0.00 | 0.19 | 0.95 | 0.00 | 8.16 | 181 | 1.32 MiB | 0.0 | 181/0 |
| e2e_zstd | `wasmtime-winch` | 599.0 | 38.33 | 0.16 | 0.58 | 0.00 | 0.00 | 124 | 658.6 KiB | 58.2 | - |
| e2e_zstd | `wasmtime-cranelift` | 433.7 | 234.32 | 0.12 | 0.40 | 0.00 | 0.00 | 62 | 503.4 KiB | 465.5 | - |
| e2e_zstd | `wasmtime-aot-cold` | 406.6 | 218.87 | 0.13 | 0.39 | 10.63 | 0.00 | 62 | 503.6 KiB | 434.6 | 0/62 |
| e2e_zstd | `wasmtime-aot-warm` | 177.8 | 0.00 | 0.07 | 0.34 | 0.00 | 2.58 | 62 | 503.6 KiB | 0.0 | 62/0 |
| e2e_compiler_vm | `wasmtime-winch` | 599.8 | 12.50 | 0.07 | 0.23 | 0.00 | 0.00 | 38 | 192.9 KiB | 64.8 | - |
| e2e_compiler_vm | `wasmtime-cranelift` | 300.8 | 150.48 | 0.06 | 0.22 | 0.00 | 0.00 | 33 | 220.4 KiB | 682.6 | - |
| e2e_compiler_vm | `wasmtime-aot-cold` | 293.8 | 146.50 | 0.07 | 0.22 | 5.88 | 0.00 | 33 | 220.3 KiB | 664.9 | 0/33 |
| e2e_compiler_vm | `wasmtime-aot-warm` | 138.2 | 0.00 | 0.04 | 0.17 | 0.00 | 1.58 | 33 | 220.3 KiB | 0.0 | 33/0 |
| e2e_http_crypto_pipeline | `wasmtime-winch` | 833.3 | 25.53 | 0.19 | 0.44 | 0.00 | 0.00 | 61 | 224.5 KiB | 113.8 | - |
| e2e_http_crypto_pipeline | `wasmtime-cranelift` | 401.2 | 178.09 | 0.17 | 0.39 | 0.00 | 0.00 | 44 | 228.1 KiB | 780.9 | - |
| e2e_http_crypto_pipeline | `wasmtime-aot-cold` | 407.0 | 176.74 | 0.16 | 0.38 | 13.90 | 0.00 | 44 | 228.3 KiB | 774.1 | 0/44 |
| e2e_http_crypto_pipeline | `wasmtime-aot-warm` | 208.5 | 0.00 | 0.07 | 0.27 | 0.00 | 2.96 | 44 | 228.3 KiB | 0.0 | 44/0 |
| e2e_graphics_png | `wasmtime-winch` | 935.2 | 24.90 | 0.18 | 0.36 | 0.00 | 0.00 | 39 | 251.9 KiB | 98.9 | - |
| e2e_graphics_png | `wasmtime-cranelift` | 531.9 | 204.51 | 0.21 | 0.45 | 0.00 | 0.00 | 35 | 404.6 KiB | 505.4 | - |
| e2e_graphics_png | `wasmtime-aot-cold` | 487.6 | 192.94 | 0.16 | 0.42 | 14.19 | 0.00 | 35 | 404.7 KiB | 476.7 | 0/35 |
| e2e_graphics_png | `wasmtime-aot-warm` | 257.5 | 0.00 | 0.08 | 0.31 | 0.00 | 2.95 | 35 | 404.7 KiB | 0.0 | 35/0 |
| e2e_kv_engine | `wasmtime-winch` | 736.0 | 18.88 | 0.11 | 0.33 | 0.00 | 0.00 | 71 | 246.8 KiB | 76.5 | - |
| e2e_kv_engine | `wasmtime-cranelift` | 364.6 | 123.39 | 0.09 | 0.30 | 0.00 | 0.00 | 55 | 316.0 KiB | 390.5 | - |
| e2e_kv_engine | `wasmtime-aot-cold` | 368.5 | 123.20 | 0.10 | 0.31 | 9.41 | 0.00 | 55 | 316.4 KiB | 389.4 | 0/55 |
| e2e_kv_engine | `wasmtime-aot-warm` | 219.4 | 0.00 | 0.06 | 0.28 | 0.00 | 2.56 | 55 | 316.4 KiB | 0.0 | 55/0 |
| e2e_transformer | `wasmtime-winch` | 722.2 | 23.29 | 0.11 | 0.36 | 0.00 | 0.00 | 80 | 336.0 KiB | 69.3 | - |
| e2e_transformer | `wasmtime-cranelift` | 474.8 | 160.20 | 0.13 | 0.40 | 0.00 | 0.00 | 68 | 431.3 KiB | 371.4 | - |
| e2e_transformer | `wasmtime-aot-cold` | 499.5 | 169.94 | 0.16 | 0.45 | 14.30 | 0.00 | 68 | 431.7 KiB | 393.6 | 0/68 |
| e2e_transformer | `wasmtime-aot-warm` | 287.8 | 0.00 | 0.08 | 0.36 | 0.00 | 3.17 | 68 | 431.7 KiB | 0.0 | 68/0 |
| e2e_chess | `wasmtime-winch` | 1354.2 | 16.30 | 0.10 | 0.28 | 0.00 | 0.00 | 51 | 303.2 KiB | 53.8 | - |
| e2e_chess | `wasmtime-cranelift` | 492.1 | 132.21 | 0.07 | 0.22 | 0.00 | 0.00 | 37 | 336.9 KiB | 392.5 | - |
| e2e_chess | `wasmtime-aot-cold` | 644.4 | 165.27 | 0.12 | 0.29 | 9.56 | 0.00 | 37 | 337.3 KiB | 490.0 | 0/37 |
| e2e_chess | `wasmtime-aot-warm` | 352.3 | 0.00 | 0.05 | 0.22 | 0.00 | 1.90 | 37 | 337.3 KiB | 0.0 | 37/0 |
| core/kbench-mem | `wasmtime-winch` | 75.8 | 1.41 | 0.02 | 0.03 | 0.00 | 0.00 | 4 | 4.1 KiB | 344.2 | - |
| core/kbench-mem | `wasmtime-cranelift` | 29.9 | 4.59 | 0.01 | 0.03 | 0.00 | 0.00 | 4 | 4.3 KiB | 1057.6 | - |
| core/kbench-mem | `wasmtime-aot-cold` | 30.2 | 4.65 | 0.01 | 0.03 | 1.19 | 0.00 | 4 | 4.4 KiB | 1068.4 | 0/4 |
| core/kbench-mem | `wasmtime-aot-warm` | 23.7 | 0.00 | 0.01 | 0.03 | 0.00 | 0.30 | 4 | 4.4 KiB | 0.0 | 4/0 |
| core/kbench-sha | `wasmtime-winch` | 118.3 | 2.36 | 0.02 | 0.04 | 0.00 | 0.00 | 7 | 15.9 KiB | 148.8 | - |
| core/kbench-sha | `wasmtime-cranelift` | 45.9 | 10.52 | 0.02 | 0.04 | 0.00 | 0.00 | 6 | 18.0 KiB | 585.7 | - |
| core/kbench-sha | `wasmtime-aot-cold` | 44.7 | 9.92 | 0.02 | 0.04 | 1.40 | 0.00 | 6 | 18.0 KiB | 550.5 | 0/6 |
| core/kbench-sha | `wasmtime-aot-warm` | 34.8 | 0.00 | 0.01 | 0.03 | 0.00 | 0.40 | 6 | 18.0 KiB | 0.0 | 6/0 |

