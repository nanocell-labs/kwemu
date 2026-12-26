# Benchmark A/B Comparison

- **Baseline**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v9.json` (a5f98c8708ec, 2026-12-26T08:14:07.221Z)
- **Candidate**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v9-fast-fp.json` (a5f98c8708ec, 2026-12-26T08:15:17.554Z)
- **Significance criteria**: Mann-Whitney U `p <= 0.05` (or disjoint IQRs) AND `|delta| >= max(1.5%, 1.5 * max(CV%))`

## Backend Summary

| Backend | Geomean Speedup | Geomean Delta | WIN | REG | Noise (~) | Compile Time Delta | JIT Bytes Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wasmtime-cranelift` | **1.280x** | **+28.01%** | 7 | 0 | 0 | -21.43% | -25.28% |
| `wasmtime-aot-cold` | **1.289x** | **+28.92%** | 7 | 0 | 0 | -21.62% | -25.24% |
| `wasmtime-aot-warm` | **1.263x** | **+26.33%** | 7 | 0 | 0 | - | -25.24% |

## Detailed Results: `wasmtime-cranelift`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| fft_radix2 | 2020.8 | 2495.8 | +23.51% | **WIN** | 0.008 | disjoint | -16.3% | -24.7% |
| gemm_lu | 817.2 | 1018.0 | +24.57% | **WIN** | 0.008 | disjoint | -16.7% | -20.7% |
| raytrace | 1278.5 | 1691.8 | +32.33% | **WIN** | 0.008 | disjoint | -40.3% | -41.2% |
| nbody_mandel | 1087.1 | 1232.7 | +13.39% | **WIN** | 0.008 | disjoint | -22.1% | -33.8% |
| e2e_graphics_png | 1885.3 | 2455.4 | +30.24% | **WIN** | 0.008 | disjoint | -23.9% | -18.0% |
| e2e_transformer | 1387.1 | 1630.6 | +17.55% | **WIN** | 0.008 | disjoint | -20.2% | -18.9% |
| core/kbench-fp | 1639.5 | 2613.0 | +59.38% | **WIN** | 0.008 | disjoint | -5.2% | -36.2% |

## Detailed Results: `wasmtime-aot-cold`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| fft_radix2 | 2001.6 | 2664.3 | +33.11% | **WIN** | 0.008 | disjoint | -24.5% | -24.7% |
| gemm_lu | 806.2 | 1058.4 | +31.28% | **WIN** | 0.008 | disjoint | -20.3% | -20.7% |
| raytrace | 1286.8 | 1692.4 | +31.52% | **WIN** | 0.008 | disjoint | -38.9% | -41.2% |
| nbody_mandel | 1079.9 | 1222.2 | +13.18% | **WIN** | 0.008 | disjoint | -20.3% | -33.8% |
| e2e_graphics_png | 1969.6 | 2481.9 | +26.01% | **WIN** | 0.008 | disjoint | -22.5% | -18.0% |
| e2e_transformer | 1370.5 | 1602.4 | +16.92% | **WIN** | 0.008 | disjoint | -19.2% | -18.9% |
| core/kbench-fp | 1688.6 | 2608.0 | +54.45% | **WIN** | 0.008 | disjoint | -7.6% | -36.1% |

## Detailed Results: `wasmtime-aot-warm`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| fft_radix2 | 2964.6 | 4028.1 | +35.87% | **WIN** | 0.008 | disjoint | - | -24.7% |
| gemm_lu | 1569.1 | 2184.0 | +39.19% | **WIN** | 0.008 | disjoint | - | -20.7% |
| raytrace | 2207.9 | 2571.9 | +16.49% | **WIN** | 0.008 | disjoint | - | -41.2% |
| nbody_mandel | 2001.9 | 2153.8 | +7.59% | **WIN** | 0.008 | disjoint | - | -33.8% |
| e2e_graphics_png | 3407.3 | 3911.9 | +14.81% | **WIN** | 0.008 | disjoint | - | -18.0% |
| e2e_transformer | 2515.9 | 2771.0 | +10.14% | **WIN** | 0.016 | disjoint | - | -18.9% |
| core/kbench-fp | 2289.2 | 3922.3 | +71.34% | **WIN** | 0.008 | disjoint | - | -36.1% |

