# Bare-Metal Apple Silicon vs kwemu Comparison

- **Timestamp**: 2026-12-26T06:07:26.915Z
- **CPU**: Apple M5 (darwin/arm64)
- **Zig**: 0.16.0 | **Warmup/Rounds**: 2/5
- **Compared report**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v8.json`

## Aggregate Summary (Geometric Mean)

| Scope | Cases | Bare-Metal Eqv. MIPS | kwemu `aot-warm` MIPS | **% of Bare-Metal M5** | Slowdown vs Bare-Metal |
| --- | ---: | ---: | ---: | ---: | ---: |
| All tested | 35 | 19515.8 | 2300.2 | **11.6%** | 8.64× |
| e2e | 9 | 23240.9 | 2037.7 | **8.7%** | 11.47× |
| corpus | 26 | 18370.7 | 2398.7 | **12.8%** | 7.83× |

## Per-Benchmark Breakdown

| Benchmark | Suite | Minsns | Bare-Metal (ms) | Bare-Metal Eqv. MIPS | `aot-warm` (ms) | `aot-warm` MIPS | **% of Bare-Metal** | Slowdown | SHA Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| e2e_sqlite | e2e | 297.5 | 17.23 | 17265 | 319.81 | 932.9 | **5.4%** | 18.56× | EXACT |
| e2e_quickjs | e2e | 396.5 | 15.30 | 25918 | 393.67 | 1009.7 | **3.9%** | 25.73× | EXACT |
| e2e_zstd | e2e | 319.7 | 14.79 | 21617 | 141.08 | 2279.9 | **10.5%** | 9.54× | EXACT |
| e2e_compiler_vm | e2e | 268.4 | 11.66 | 23015 | 105.35 | 2568.3 | **11.1%** | 9.03× | EXACT |
| e2e_http_crypto_pipeline | e2e | 339.0 | 10.93 | 31014 | 112.19 | 3044.6 | **9.7%** | 10.26× | EXACT |
| e2e_graphics_png | e2e | 267.6 | 17.46 | 15321 | 86.62 | 3117.8 | **20.2%** | 4.96× | EXACT |
| e2e_kv_engine | e2e | 393.9 | 11.85 | 33245 | 166.67 | 2376.4 | **7.1%** | 14.07× | EXACT |
| e2e_transformer | e2e | 261.9 | 8.68 | 30162 | 106.07 | 2487.6 | **8.2%** | 12.22× | DIFF* |
| e2e_chess | e2e | 517.6 | 27.75 | 18649 | 265.25 | 1957.3 | **10.5%** | 9.56× | EXACT |
| json_parse | corpus | 100.4 | 2.75 | 36552 | 89.50 | 1130.7 | **3.1%** | 32.59× | EXACT |
| regex_nfa | corpus | 120.0 | 1.33 | 90214 | 12.84 | 9929.2 | **10.4%** | 9.65× | EXACT |
| utf8_base64 | corpus | 122.8 | 11.04 | 11120 | 43.33 | 2887.8 | **25.5%** | 3.92× | EXACT |
| lz77_codec | corpus | 99.5 | 4.74 | 21014 | 31.82 | 3201.0 | **14.9%** | 6.72× | EXACT |
| huffman | corpus | 119.3 | 11.03 | 10812 | 44.57 | 2721.1 | **24.8%** | 4.04× | EXACT |
| bwt_rle | corpus | 99.1 | 7.22 | 13734 | 35.28 | 2872.7 | **20.5%** | 4.89× | EXACT |
| chacha_poly | corpus | 118.8 | 7.06 | 16834 | 31.56 | 3859.1 | **22.4%** | 4.47× | EXACT |
| blake2_sip | corpus | 124.2 | 10.75 | 11554 | 29.09 | 4382.0 | **36.9%** | 2.71× | EXACT |
| bignum_rsa | corpus | 86.8 | 4.35 | 19943 | 22.32 | 4031.0 | **19.5%** | 5.13× | EXACT |
| sort_suite | corpus | 128.5 | 10.52 | 12214 | 56.09 | 2321.9 | **18.8%** | 5.33× | EXACT |
| graph_dijkstra | corpus | 114.6 | 11.21 | 10222 | 76.17 | 1520.0 | **14.7%** | 6.79× | EXACT |
| rbtree_hash | corpus | 94.5 | 14.20 | 6658 | 47.90 | 2005.7 | **29.6%** | 3.37× | EXACT |
| bytecode_vm | corpus | 102.3 | 4.23 | 24192 | 76.27 | 1354.2 | **5.5%** | 18.04× | EXACT |
| bf_interp | corpus | 113.5 | 4.21 | 26949 | 47.17 | 2445.3 | **8.9%** | 11.20× | EXACT |
| lisp_eval | corpus | 130.3 | 5.96 | 21881 | 84.49 | 1556.5 | **7.1%** | 14.18× | EXACT |
| fft_radix2 | corpus | 95.0 | 4.35 | 21864 | 40.20 | 2417.2 | **10.8%** | 9.25× | EXACT |
| gemm_lu | corpus | 72.8 | 3.17 | 22962 | 52.44 | 1412.2 | **6.0%** | 16.55× | EXACT |
| raytrace | corpus | 84.6 | 4.97 | 17043 | 45.65 | 1883.1 | **10.9%** | 9.19× | EXACT |
| nbody_mandel | corpus | 86.6 | 6.04 | 14344 | 44.91 | 1961.7 | **13.4%** | 7.44× | EXACT |
| img_conv_simd | corpus | 77.2 | 5.51 | 14024 | 29.21 | 2733.1 | **18.8%** | 5.31× | EXACT |
| q8_matmul | corpus | 55.6 | 1.91 | 29165 | 22.54 | 2578.2 | **8.5%** | 11.81× | EXACT |
| mem_scan_simd | corpus | 95.2 | 1.27 | 75106 | 25.02 | 3970.7 | **5.1%** | 19.75× | EXACT |
| code_footprint | corpus | 85.7 | 13.68 | 6261 | 80.85 | 1071.0 | **16.9%** | 5.91× | EXACT |
| bitfield_w32_o0 | corpus | 84.8 | 5.19 | 16356 | 39.04 | 2234.1 | **13.3%** | 7.53× | EXACT |
| bitfield_w32_o2 | corpus | 82.2 | 6.76 | 12154 | 34.95 | 2419.1 | **19.3%** | 5.17× | EXACT |
| protocol_fsm | corpus | 115.4 | 3.87 | 29829 | 63.58 | 1837.8 | **6.1%** | 16.43× | EXACT |

*(Note: Bare-metal binaries are compiled with the exact same `zig cc` version and `-O2`/`-O3` flags targeting native `aarch64-macos`, timed in-process via `CLOCK_MONOTONIC_RAW` around `main()` to exclude dyld/fork overhead apples-to-apples with kwemu `guest_run_ns`. `DIFF*` may occur only if a workload depends on musl vs macOS libm rounding.)*

