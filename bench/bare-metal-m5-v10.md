# Bare-Metal Apple Silicon vs kwemu Comparison

- **Timestamp**: 2026-12-26T12:14:36.028Z
- **CPU**: Apple M5 (darwin/arm64)
- **Zig**: 0.16.0 | **Warmup/Rounds**: 2/5
- **Compared report**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v10.json`

## Aggregate Summary (Geometric Mean)

| Scope | Cases | Bare-Metal Eqv. MIPS | kwemu `aot-warm` MIPS | **% of Bare-Metal M5** | Slowdown vs Bare-Metal |
| --- | ---: | ---: | ---: | ---: | ---: |
| All tested | 35 | 19549.7 | 2314.1 | **11.6%** | 8.63× |
| e2e | 9 | 22824.7 | 1932.3 | **8.4%** | 11.88× |
| corpus | 26 | 18529.2 | 2463.1 | **13.0%** | 7.72× |

## Per-Benchmark Breakdown

| Benchmark | Suite | Minsns | Bare-Metal (ms) | Bare-Metal Eqv. MIPS | `aot-warm` (ms) | `aot-warm` MIPS | **% of Bare-Metal** | Slowdown | SHA Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| e2e_sqlite | e2e | 297.5 | 18.76 | 15858 | 348.61 | 855.8 | **5.4%** | 18.58× | EXACT |
| e2e_quickjs | e2e | 396.5 | 15.76 | 25154 | 406.10 | 979.2 | **3.9%** | 25.76× | EXACT |
| e2e_zstd | e2e | 319.7 | 15.03 | 21273 | 167.89 | 1914.6 | **9.0%** | 11.17× | EXACT |
| e2e_compiler_vm | e2e | 268.4 | 11.67 | 23002 | 101.38 | 2672.2 | **11.5%** | 8.69× | EXACT |
| e2e_http_crypto_pipeline | e2e | 339.0 | 11.04 | 30712 | 96.96 | 3530.9 | **11.4%** | 8.78× | EXACT |
| e2e_graphics_png | e2e | 267.6 | 17.89 | 14959 | 90.20 | 2993.4 | **19.8%** | 5.04× | EXACT |
| e2e_kv_engine | e2e | 393.9 | 11.85 | 33253 | 173.70 | 2279.4 | **6.8%** | 14.66× | EXACT |
| e2e_transformer | e2e | 261.9 | 8.62 | 30365 | 134.64 | 1958.9 | **6.4%** | 15.61× | DIFF* |
| e2e_chess | e2e | 517.6 | 27.88 | 18569 | 279.72 | 1856.1 | **10.0%** | 10.03× | EXACT |
| json_parse | corpus | 100.4 | 2.75 | 36545 | 77.31 | 1311.3 | **3.6%** | 28.15× | EXACT |
| regex_nfa | corpus | 120.0 | 1.32 | 90828 | 13.46 | 9571.3 | **9.8%** | 10.19× | EXACT |
| utf8_base64 | corpus | 122.8 | 11.03 | 11132 | 35.37 | 3552.4 | **31.2%** | 3.21× | EXACT |
| lz77_codec | corpus | 99.5 | 4.70 | 21174 | 30.36 | 3360.5 | **15.5%** | 6.46× | EXACT |
| huffman | corpus | 119.3 | 11.03 | 10812 | 45.85 | 2646.7 | **24.1%** | 4.16× | EXACT |
| bwt_rle | corpus | 99.1 | 7.22 | 13722 | 38.26 | 2647.2 | **18.9%** | 5.30× | EXACT |
| chacha_poly | corpus | 118.8 | 7.09 | 16764 | 24.61 | 4991.6 | **28.8%** | 3.47× | EXACT |
| blake2_sip | corpus | 124.2 | 10.73 | 11571 | 31.66 | 4030.4 | **33.9%** | 2.95× | EXACT |
| bignum_rsa | corpus | 86.8 | 4.68 | 18543 | 19.78 | 4588.5 | **23.7%** | 4.23× | EXACT |
| sort_suite | corpus | 128.5 | 10.74 | 11964 | 58.94 | 2216.3 | **18.2%** | 5.49× | EXACT |
| graph_dijkstra | corpus | 114.6 | 11.16 | 10266 | 82.01 | 1411.9 | **13.6%** | 7.35× | EXACT |
| rbtree_hash | corpus | 94.5 | 14.18 | 6666 | 51.89 | 1851.8 | **27.3%** | 3.66× | EXACT |
| bytecode_vm | corpus | 102.3 | 4.18 | 24462 | 41.70 | 2504.5 | **10.0%** | 9.97× | EXACT |
| bf_interp | corpus | 113.5 | 4.29 | 26430 | 48.85 | 2366.9 | **8.8%** | 11.38× | EXACT |
| lisp_eval | corpus | 130.3 | 5.97 | 21835 | 82.12 | 1603.2 | **7.3%** | 13.76× | EXACT |
| fft_radix2 | corpus | 95.0 | 4.35 | 21832 | 41.41 | 2345.4 | **10.5%** | 9.52× | EXACT |
| gemm_lu | corpus | 72.8 | 2.59 | 28064 | 55.70 | 1328.5 | **4.7%** | 21.48× | EXACT |
| raytrace | corpus | 84.6 | 4.61 | 18368 | 47.11 | 1830.5 | **9.8%** | 10.22× | EXACT |
| nbody_mandel | corpus | 86.6 | 5.61 | 15436 | 51.65 | 1703.9 | **10.9%** | 9.21× | EXACT |
| img_conv_simd | corpus | 77.2 | 5.31 | 14553 | 34.57 | 2306.6 | **15.3%** | 6.52× | EXACT |
| q8_matmul | corpus | 55.6 | 1.92 | 29004 | 25.59 | 2274.9 | **7.5%** | 13.34× | EXACT |
| mem_scan_simd | corpus | 95.2 | 1.25 | 76191 | 16.56 | 6174.9 | **7.5%** | 13.26× | EXACT |
| code_footprint | corpus | 85.7 | 13.74 | 6234 | 80.01 | 1083.9 | **17.2%** | 5.82× | EXACT |
| bitfield_w32_o0 | corpus | 84.8 | 5.19 | 16347 | 40.78 | 2143.9 | **12.7%** | 7.86× | EXACT |
| bitfield_w32_o2 | corpus | 82.2 | 6.76 | 12149 | 41.03 | 2059.9 | **16.5%** | 6.07× | EXACT |
| protocol_fsm | corpus | 115.4 | 4.18 | 27590 | 62.51 | 1874.9 | **6.7%** | 14.94× | EXACT |

*(Note: Bare-metal binaries are compiled with the exact same `zig cc` version and `-O2`/`-O3` flags targeting native `aarch64-macos`, timed in-process via `CLOCK_MONOTONIC_RAW` around `main()` to exclude dyld/fork overhead apples-to-apples with kwemu `guest_run_ns`. `DIFF*` may occur only if a workload depends on musl vs macOS libm rounding.)*

