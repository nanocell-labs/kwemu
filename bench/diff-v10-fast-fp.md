# Benchmark A/B Comparison

- **Baseline**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v10.json` (4f1d831622c4, 2026-12-26T12:13:11.294Z)
- **Candidate**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v10-fast-fp.json` (4f1d831622c4, 2026-12-26T12:14:13.161Z)
- **Significance criteria**: Mann-Whitney U `p <= 0.05` (or disjoint IQRs) AND `|delta| >= max(1.5%, 1.5 * max(CV%))`

## Backend Summary

| Backend | Geomean Speedup | Geomean Delta | WIN | REG | Noise (~) | Compile Time Delta | JIT Bytes Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wasmtime-cranelift` | **1.383x** | **+38.33%** | 6 | 0 | 1 | -29.11% | -19.72% |
| `wasmtime-aot-cold` | **1.396x** | **+39.62%** | 7 | 0 | 0 | -28.43% | -19.33% |
| `wasmtime-aot-warm` | **1.265x** | **+26.54%** | 4 | 0 | 3 | - | -19.33% |

## Detailed Results: `wasmtime-cranelift`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| fft_radix2 | 1464.8 | 1615.2 | +10.27% | **WIN** | 0.032 | disjoint | -7.5% | -16.7% |
| gemm_lu | 595.8 | 813.1 | +36.47% | **WIN** | 0.008 | disjoint | -22.3% | -16.1% |
| raytrace | 912.4 | 1327.6 | +45.51% | ~ | 0.151 | disjoint | -34.4% | -33.3% |
| nbody_mandel | 665.7 | 997.6 | +49.86% | **WIN** | 0.008 | disjoint | -42.8% | -27.7% |
| e2e_graphics_png | 1309.1 | 1986.9 | +51.78% | **WIN** | 0.008 | disjoint | -37.8% | -15.1% |
| e2e_transformer | 985.4 | 1202.9 | +22.07% | **WIN** | 0.008 | disjoint | -23.9% | -13.1% |
| core/kbench-fp | 1308.0 | 2085.6 | +59.45% | **WIN** | 0.008 | disjoint | -22.0% | -34.5% |

## Detailed Results: `wasmtime-aot-cold`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| fft_radix2 | 1405.9 | 1616.1 | +14.95% | **WIN** | 0.008 | disjoint | -9.5% | -16.3% |
| gemm_lu | 576.3 | 794.5 | +37.86% | **WIN** | 0.008 | disjoint | -24.5% | -15.6% |
| raytrace | 771.4 | 1239.9 | +60.73% | **WIN** | 0.032 | disjoint | -36.6% | -33.0% |
| nbody_mandel | 663.6 | 969.5 | +46.10% | **WIN** | 0.008 | disjoint | -41.4% | -27.2% |
| e2e_graphics_png | 1348.1 | 1898.5 | +40.83% | **WIN** | 0.008 | disjoint | -36.2% | -14.8% |
| e2e_transformer | 932.2 | 1124.4 | +20.62% | **WIN** | 0.008 | disjoint | -20.3% | -12.7% |
| core/kbench-fp | 1322.4 | 2164.0 | +63.64% | **WIN** | 0.008 | disjoint | -27.2% | -34.2% |

## Detailed Results: `wasmtime-aot-warm`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| fft_radix2 | 2345.4 | 2795.2 | +19.18% | ~ | 0.056 | disjoint | - | -16.3% |
| gemm_lu | 1328.5 | 1872.8 | +40.97% | **WIN** | 0.008 | disjoint | - | -15.6% |
| raytrace | 1830.5 | 2240.0 | +22.37% | **WIN** | 0.008 | disjoint | - | -33.0% |
| nbody_mandel | 1703.9 | 1803.0 | +5.82% | ~ | 0.222 | disjoint | - | -27.2% |
| e2e_graphics_png | 2993.4 | 3439.5 | +14.90% | **WIN** | 0.012 | disjoint | - | -14.8% |
| e2e_transformer | 1958.9 | 2346.7 | +19.80% | ~ | 0.095 | disjoint | - | -12.7% |
| core/kbench-fp | 1944.8 | 3374.3 | +73.50% | **WIN** | 0.008 | disjoint | - | -34.2% |

