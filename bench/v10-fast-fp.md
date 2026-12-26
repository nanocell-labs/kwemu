# kwemu Scientific Benchmark Report

## Environment & Methodology

- **Timestamp**: 2026-12-26T12:14:13.161Z
- **CPU**: Apple M5 (darwin/arm64, 10 cores, 16 GiB RAM)
- **OS**: `Darwin BigOrangeQWQdeMacBook-Air.local 27.2.0 Darwin Kernel Version 27.2.0: Wed Oct 14 23:48:06 PDT 2026; root:xnu-13432.41.4~25/RELEASE_ARM64_T8142 arm64`
- **Node**: v24.24.0 | **Zig**: 0.16.0 | **Commit**: `4f1d831622c4-dirty`
- **Methodology**: 1 warmup + 5 timed rounds per benchmark, **interleaved randomized backend order** per round (PRNG seed `20260401`), exact `exit_status` / `stdout_sha256` / `instret` verified on every run.
- **Wasmtime flags**: `--fast-fp`
- **Hardware MMU (`CAP_HW_MMU`, `memory 1`) active**: `wasmtime-cranelift`, `wasmtime-aot-cold`, `wasmtime-aot-warm`

## Aggregate Summary (Geometric Mean Across 7 Benchmarks)

| Backend | Geomean MIPS | vs native | vs cranelift | Median CV% | Total JIT Compiles | Total JIT Bytes | Median Compile (ms) | Median us/KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wasmtime-cranelift` | **1361.5** | - | 1.00x | 2.35% | 179 | 1.02 MiB | 281.9 | 276.5 |
| `wasmtime-aot-cold` | **1323.9** | - | 0.97x | 2.61% | 179 | 1.04 MiB | 294.4 | 291.2 |
| `wasmtime-aot-warm` | **2479.3** | - | 1.82x | 1.71% | 179 | 1.04 MiB | 0.0 | 0.0 |

## Geometric Mean MIPS by Suite

| Suite | Cases | `wasmtime-cranelift` | `wasmtime-aot-cold` | `wasmtime-aot-warm` |
| --- | ---: | ---: | ---: | ---: |
| e2e | 2 | 1546.0 | 1461.1 | 2841.0 |
| corpus | 4 | 1148.4 | 1114.6 | 2144.3 |
| core | 1 | 2085.6 | 2164.0 | 3374.3 |

## Per-Benchmark Guest MIPS (Median [IQR, CV%])

| Benchmark | Minsns | wasmtime-cranelift | wasmtime-aot-cold | wasmtime-aot-warm |
| --- | ---: | ---: | ---: | ---: |
| fft_radix2 | 95.0 | 1615.2 (3.8%) | 1616.1 (3.5%) | 2795.2 (9.6%) |
| gemm_lu | 72.8 | 813.1 (3.5%) | 794.5 (4.4%) | 1872.8 (1.9%) |
| raytrace | 84.6 | 1327.6 (1.8%) | 1239.9 (2.6%) | 2240.0 (2.3%) |
| nbody_mandel | 86.6 | 997.6 (1.0%) | 969.5 (2.0%) | 1803.0 (0.9%) |
| e2e_graphics_png | 267.6 | 1986.9 (2.0%) | 1898.5 (1.4%) | 3439.5 (1.2%) |
| e2e_transformer | 261.9 | 1202.9 (2.4%) | 1124.4 (2.8%) | 2346.7 (1.0%) |
| core/kbench-fp | 136.0 | 2085.6 (3.4%) | 2164.0 (2.2%) | 3374.3 (1.7%) |

## JIT Compile & AOT Cache Breakdown (Medians per Benchmark)

| Benchmark | Backend | Exec (ms) | Compile (ms) | Inst (ms) | 1stCall (ms) | Ser (ms) | Deser (ms) | Compiles | JIT Bytes | us/KiB | AOT Hits/Misses |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fft_radix2 | `wasmtime-cranelift` | 60.0 | 19.17 | 0.03 | 0.00 | 0.00 | 0.00 | 12 | 56.8 KiB | 337.4 | - |
| fft_radix2 | `wasmtime-aot-cold` | 60.2 | 19.30 | 0.03 | 0.00 | 5.52 | 0.00 | 12 | 58.2 KiB | 331.6 | 0/12 |
| fft_radix2 | `wasmtime-aot-warm` | 35.0 | 0.00 | 0.02 | 0.00 | 0.00 | 0.01 | 12 | 58.2 KiB | 0.0 | 12/0 |
| gemm_lu | `wasmtime-cranelift` | 90.7 | 47.77 | 0.06 | 0.00 | 0.00 | 0.00 | 31 | 144.2 KiB | 331.3 | - |
| gemm_lu | `wasmtime-aot-cold` | 92.8 | 48.17 | 0.06 | 0.00 | 16.03 | 0.00 | 31 | 147.4 KiB | 326.8 | 0/31 |
| gemm_lu | `wasmtime-aot-warm` | 39.8 | 0.00 | 0.05 | 0.00 | 0.00 | 0.01 | 31 | 147.4 KiB | 0.0 | 31/0 |
| raytrace | `wasmtime-cranelift` | 65.0 | 21.33 | 0.02 | 0.00 | 0.00 | 0.00 | 7 | 92.3 KiB | 231.1 | - |
| raytrace | `wasmtime-aot-cold` | 69.4 | 23.84 | 0.02 | 0.00 | 3.33 | 0.00 | 7 | 93.6 KiB | 254.8 | 0/7 |
| raytrace | `wasmtime-aot-warm` | 38.7 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 7 | 93.6 KiB | 0.0 | 7/0 |
| nbody_mandel | `wasmtime-cranelift` | 87.9 | 33.45 | 0.05 | 0.00 | 0.00 | 0.00 | 23 | 152.6 KiB | 219.2 | - |
| nbody_mandel | `wasmtime-aot-cold` | 90.4 | 34.95 | 0.05 | 0.00 | 11.35 | 0.00 | 23 | 156.0 KiB | 224.0 | 0/23 |
| nbody_mandel | `wasmtime-aot-warm` | 49.0 | 0.00 | 0.04 | 0.00 | 0.00 | 0.01 | 23 | 156.0 KiB | 0.0 | 23/0 |
| e2e_graphics_png | `wasmtime-cranelift` | 135.7 | 49.61 | 0.05 | 0.00 | 0.00 | 0.00 | 26 | 214.8 KiB | 230.9 | - |
| e2e_graphics_png | `wasmtime-aot-cold` | 142.0 | 51.43 | 0.05 | 0.00 | 13.18 | 0.00 | 26 | 218.6 KiB | 235.3 | 0/26 |
| e2e_graphics_png | `wasmtime-aot-warm` | 78.7 | 0.00 | 0.04 | 0.00 | 0.00 | 0.01 | 26 | 218.6 KiB | 0.0 | 26/0 |
| e2e_transformer | `wasmtime-cranelift` | 218.8 | 93.14 | 0.11 | 0.00 | 0.00 | 0.00 | 72 | 336.8 KiB | 276.5 | - |
| e2e_transformer | `wasmtime-aot-cold` | 233.9 | 100.54 | 0.14 | 0.00 | 35.90 | 0.00 | 72 | 345.3 KiB | 291.2 | 0/72 |
| e2e_transformer | `wasmtime-aot-warm` | 112.6 | 0.00 | 0.09 | 0.00 | 0.00 | 0.02 | 72 | 345.3 KiB | 0.0 | 72/0 |
| core/kbench-fp | `wasmtime-cranelift` | 66.3 | 17.47 | 0.02 | 0.00 | 0.00 | 0.00 | 8 | 45.3 KiB | 385.9 | - |
| core/kbench-fp | `wasmtime-aot-cold` | 64.1 | 16.19 | 0.02 | 0.00 | 4.03 | 0.00 | 8 | 46.1 KiB | 351.1 | 0/8 |
| core/kbench-fp | `wasmtime-aot-warm` | 41.2 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 8 | 46.1 KiB | 0.0 | 8/0 |

