# kwemu Scientific Benchmark Report

## Environment & Methodology

- **Timestamp**: 2026-12-26T08:15:17.554Z
- **CPU**: Apple M5 (darwin/arm64, 10 cores, 16 GiB RAM)
- **OS**: `Darwin BigOrangeQWQdeMacBook-Air.local 27.2.0 Darwin Kernel Version 27.2.0: Wed Oct 14 23:48:06 PDT 2026; root:xnu-13432.41.4~25/RELEASE_ARM64_T8142 arm64`
- **Node**: v24.24.0 | **Zig**: 0.16.0 | **Commit**: `a5f98c8708ec-dirty`
- **Methodology**: 1 warmup + 5 timed rounds per benchmark, **interleaved randomized backend order** per round (PRNG seed `20260401`), exact `exit_status` / `stdout_sha256` / `instret` verified on every run.
- **Wasmtime flags**: `--fast-fp`
- **Hardware MMU (`CAP_HW_MMU`, `memory 1`) active**: `wasmtime-cranelift`, `wasmtime-aot-cold`, `wasmtime-aot-warm`

## Aggregate Summary (Geometric Mean Across 7 Benchmarks)

| Backend | Geomean MIPS | vs native | vs cranelift | Median CV% | Total JIT Compiles | Total JIT Bytes | Median Compile (ms) | Median us/KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wasmtime-cranelift` | **1774.6** | - | 1.00x | 2.18% | 183 | 1020.6 KiB | 203.0 | 205.7 |
| `wasmtime-aot-cold` | **1796.9** | - | 1.01x | 1.27% | 183 | 1022.7 KiB | 200.5 | 201.4 |
| `wasmtime-aot-warm` | **2976.9** | - | 1.68x | 1.84% | 183 | 1022.7 KiB | 0.0 | 0.0 |

## Geometric Mean MIPS by Suite

| Suite | Cases | `wasmtime-cranelift` | `wasmtime-aot-cold` | `wasmtime-aot-warm` |
| --- | ---: | ---: | ---: | ---: |
| e2e | 2 | 2000.9 | 1994.2 | 3292.4 |
| corpus | 4 | 1517.2 | 1554.1 | 2642.1 |
| core | 1 | 2613.0 | 2608.0 | 3922.3 |

## Per-Benchmark Guest MIPS (Median [IQR, CV%])

| Benchmark | Minsns | wasmtime-cranelift | wasmtime-aot-cold | wasmtime-aot-warm |
| --- | ---: | ---: | ---: | ---: |
| fft_radix2 | 95.0 | 2495.8 (8.4%) | 2664.3 (6.1%) | 4028.1 (3.5%) |
| gemm_lu | 72.8 | 1018.0 (2.5%) | 1058.4 (1.4%) | 2184.0 (3.2%) |
| raytrace | 84.6 | 1691.8 (2.2%) | 1692.4 (0.6%) | 2571.9 (3.2%) |
| nbody_mandel | 86.6 | 1232.7 (0.9%) | 1222.2 (1.3%) | 2153.8 (0.6%) |
| e2e_graphics_png | 267.6 | 2455.4 (0.5%) | 2481.9 (0.6%) | 3911.9 (0.3%) |
| e2e_transformer | 261.9 | 1630.6 (1.0%) | 1602.4 (2.7%) | 2771.0 (0.5%) |
| core/kbench-fp | 136.0 | 2613.0 (4.6%) | 2608.0 (1.1%) | 3922.3 (1.8%) |

## JIT Compile & AOT Cache Breakdown (Medians per Benchmark)

| Benchmark | Backend | Exec (ms) | Compile (ms) | Inst (ms) | 1stCall (ms) | Ser (ms) | Deser (ms) | Compiles | JIT Bytes | us/KiB | AOT Hits/Misses |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fft_radix2 | `wasmtime-cranelift` | 38.9 | 12.24 | 0.02 | 0.00 | 0.00 | 0.00 | 12 | 55.5 KiB | 220.3 | - |
| fft_radix2 | `wasmtime-aot-cold` | 36.5 | 11.21 | 0.02 | 0.00 | 3.69 | 0.00 | 12 | 55.7 KiB | 201.4 | 0/12 |
| fft_radix2 | `wasmtime-aot-warm` | 24.3 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 12 | 55.7 KiB | 0.0 | 12/0 |
| gemm_lu | `wasmtime-cranelift` | 72.4 | 34.16 | 0.04 | 0.00 | 0.00 | 0.00 | 31 | 153.8 KiB | 222.1 | - |
| gemm_lu | `wasmtime-aot-cold` | 69.6 | 32.82 | 0.04 | 0.00 | 9.20 | 0.00 | 31 | 154.1 KiB | 213.0 | 0/31 |
| gemm_lu | `wasmtime-aot-warm` | 34.1 | 0.00 | 0.04 | 0.00 | 0.00 | 0.01 | 31 | 154.1 KiB | 0.0 | 31/0 |
| raytrace | `wasmtime-cranelift` | 51.0 | 14.56 | 0.02 | 0.00 | 0.00 | 0.00 | 7 | 95.8 KiB | 152.1 | - |
| raytrace | `wasmtime-aot-cold` | 50.9 | 14.77 | 0.02 | 0.00 | 1.88 | 0.00 | 7 | 95.9 KiB | 154.0 | 0/7 |
| raytrace | `wasmtime-aot-warm` | 33.7 | 0.00 | 0.01 | 0.00 | 0.00 | 0.01 | 7 | 95.9 KiB | 0.0 | 7/0 |
| nbody_mandel | `wasmtime-cranelift` | 71.2 | 26.83 | 0.04 | 0.00 | 0.00 | 0.00 | 25 | 146.2 KiB | 183.4 | - |
| nbody_mandel | `wasmtime-aot-cold` | 71.7 | 26.88 | 0.04 | 0.00 | 6.63 | 0.00 | 25 | 146.6 KiB | 183.4 | 0/25 |
| nbody_mandel | `wasmtime-aot-warm` | 41.0 | 0.00 | 0.03 | 0.00 | 0.00 | 0.01 | 25 | 146.6 KiB | 0.0 | 25/0 |
| e2e_graphics_png | `wasmtime-cranelift` | 109.8 | 36.75 | 0.04 | 0.00 | 0.00 | 0.00 | 28 | 209.2 KiB | 175.7 | - |
| e2e_graphics_png | `wasmtime-aot-cold` | 108.7 | 35.61 | 0.04 | 0.00 | 7.85 | 0.00 | 28 | 209.6 KiB | 169.9 | 0/28 |
| e2e_graphics_png | `wasmtime-aot-warm` | 69.2 | 0.00 | 0.03 | 0.00 | 0.00 | 0.01 | 28 | 209.6 KiB | 0.0 | 28/0 |
| e2e_transformer | `wasmtime-cranelift` | 161.4 | 64.72 | 0.09 | 0.00 | 0.00 | 0.00 | 72 | 314.6 KiB | 205.7 | - |
| e2e_transformer | `wasmtime-aot-cold` | 164.2 | 65.68 | 0.09 | 0.00 | 18.57 | 0.00 | 72 | 315.3 KiB | 208.3 | 0/72 |
| e2e_transformer | `wasmtime-aot-warm` | 95.4 | 0.00 | 0.09 | 0.00 | 0.00 | 0.03 | 72 | 315.3 KiB | 0.0 | 72/0 |
| core/kbench-fp | `wasmtime-cranelift` | 53.0 | 13.71 | 0.02 | 0.00 | 0.00 | 0.00 | 8 | 45.5 KiB | 301.0 | - |
| core/kbench-fp | `wasmtime-aot-cold` | 53.1 | 13.52 | 0.01 | 0.00 | 2.26 | 0.00 | 8 | 45.6 KiB | 296.3 | 0/8 |
| core/kbench-fp | `wasmtime-aot-warm` | 35.4 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 8 | 45.6 KiB | 0.0 | 8/0 |

