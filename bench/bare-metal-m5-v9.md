# Bare-Metal Apple Silicon vs kwemu Comparison

- **Timestamp**: 2026-12-26T08:15:59.361Z
- **CPU**: Apple M5 (darwin/arm64)
- **Zig**: 0.16.0 | **Warmup/Rounds**: 2/5
- **Compared report**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v9.json`

## Aggregate Summary (Geometric Mean)

| Scope | Cases | Bare-Metal Eqv. MIPS | kwemu `aot-warm` MIPS | **% of Bare-Metal M5** | Slowdown vs Bare-Metal |
| --- | ---: | ---: | ---: | ---: | ---: |
| All tested | 35 | 19605.0 | 2516.4 | **12.6%** | 7.94× |
| e2e | 9 | 23018.7 | 2090.2 | **9.0%** | 11.08× |
| corpus | 26 | 18545.3 | 2683.4 | **14.1%** | 7.08× |

## Per-Benchmark Breakdown

| Benchmark | Suite | Minsns | Bare-Metal (ms) | Bare-Metal Eqv. MIPS | `aot-warm` (ms) | `aot-warm` MIPS | **% of Bare-Metal** | Slowdown | SHA Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| e2e_sqlite | e2e | 297.5 | 17.46 | 17040 | 322.54 | 924.9 | **5.4%** | 18.47× | EXACT |
| e2e_quickjs | e2e | 396.5 | 16.35 | 24250 | 385.23 | 1031.7 | **4.2%** | 23.56× | EXACT |
| e2e_zstd | e2e | 319.7 | 15.00 | 21314 | 151.95 | 2115.7 | **9.9%** | 10.13× | EXACT |
| e2e_compiler_vm | e2e | 268.4 | 11.59 | 23164 | 102.89 | 2628.9 | **11.3%** | 8.88× | EXACT |
| e2e_http_crypto_pipeline | e2e | 339.0 | 10.91 | 31062 | 97.72 | 3498.0 | **11.2%** | 8.95× | EXACT |
| e2e_graphics_png | e2e | 267.6 | 17.52 | 15274 | 79.34 | 3407.3 | **22.1%** | 4.53× | EXACT |
| e2e_kv_engine | e2e | 393.9 | 11.82 | 33327 | 170.36 | 2324.2 | **6.9%** | 14.41× | EXACT |
| e2e_transformer | e2e | 261.9 | 8.66 | 30235 | 104.92 | 2515.9 | **8.3%** | 12.11× | DIFF* |
| e2e_chess | e2e | 517.6 | 27.83 | 18602 | 252.19 | 2058.6 | **11.0%** | 9.06× | EXACT |
| json_parse | corpus | 100.4 | 2.75 | 36542 | 81.07 | 1249.9 | **3.4%** | 29.52× | EXACT |
| regex_nfa | corpus | 120.0 | 1.44 | 83395 | 12.16 | 10456.4 | **11.8%** | 8.45× | EXACT |
| utf8_base64 | corpus | 122.8 | 11.07 | 11095 | 35.99 | 3484.8 | **30.8%** | 3.25× | EXACT |
| lz77_codec | corpus | 99.5 | 4.70 | 21179 | 28.77 | 3548.3 | **16.3%** | 6.12× | EXACT |
| huffman | corpus | 119.3 | 10.93 | 10912 | 42.32 | 2872.9 | **25.8%** | 3.87× | EXACT |
| bwt_rle | corpus | 99.1 | 7.21 | 13755 | 36.65 | 2760.4 | **19.7%** | 5.09× | EXACT |
| chacha_poly | corpus | 118.8 | 7.09 | 16751 | 28.49 | 4283.4 | **24.9%** | 4.02× | EXACT |
| blake2_sip | corpus | 124.2 | 10.76 | 11541 | 27.74 | 4604.6 | **38.8%** | 2.58× | EXACT |
| bignum_rsa | corpus | 86.8 | 4.35 | 19945 | 20.40 | 4415.1 | **21.3%** | 4.69× | EXACT |
| sort_suite | corpus | 128.5 | 10.53 | 12204 | 52.54 | 2485.3 | **20.0%** | 4.99× | EXACT |
| graph_dijkstra | corpus | 114.6 | 11.18 | 10253 | 77.01 | 1503.0 | **14.5%** | 6.89× | EXACT |
| rbtree_hash | corpus | 94.5 | 14.20 | 6660 | 47.14 | 2037.0 | **30.1%** | 3.32× | EXACT |
| bytecode_vm | corpus | 102.3 | 4.18 | 24479 | 67.27 | 1536.1 | **6.2%** | 16.10× | EXACT |
| bf_interp | corpus | 113.5 | 4.14 | 27376 | 46.34 | 2489.4 | **8.9%** | 11.18× | EXACT |
| lisp_eval | corpus | 130.3 | 5.97 | 21827 | 81.46 | 1614.8 | **7.3%** | 13.64× | EXACT |
| fft_radix2 | corpus | 95.0 | 4.34 | 21877 | 32.83 | 2964.6 | **13.2%** | 7.56× | EXACT |
| gemm_lu | corpus | 72.8 | 2.60 | 27943 | 47.12 | 1569.1 | **5.5%** | 18.10× | EXACT |
| raytrace | corpus | 84.6 | 4.61 | 18358 | 39.06 | 2207.9 | **11.8%** | 8.47× | EXACT |
| nbody_mandel | corpus | 86.6 | 6.04 | 14327 | 43.92 | 2001.9 | **13.8%** | 7.27× | EXACT |
| img_conv_simd | corpus | 77.2 | 5.48 | 14091 | 22.02 | 3635.4 | **24.9%** | 4.02× | EXACT |
| q8_matmul | corpus | 55.6 | 1.90 | 29232 | 17.27 | 3374.5 | **11.0%** | 9.07× | EXACT |
| mem_scan_simd | corpus | 95.2 | 1.24 | 76551 | 12.03 | 8519.3 | **10.3%** | 9.68× | EXACT |
| code_footprint | corpus | 85.7 | 13.72 | 6242 | 73.71 | 1174.9 | **18.6%** | 5.37× | EXACT |
| bitfield_w32_o0 | corpus | 84.8 | 5.18 | 16367 | 36.78 | 2369.1 | **14.1%** | 7.10× | EXACT |
| bitfield_w32_o2 | corpus | 82.2 | 6.79 | 12101 | 33.70 | 2506.5 | **20.2%** | 4.96× | EXACT |
| protocol_fsm | corpus | 115.4 | 3.88 | 29749 | 65.63 | 1779.7 | **5.9%** | 16.92× | EXACT |

*(Note: Bare-metal binaries are compiled with the exact same `zig cc` version and `-O2`/`-O3` flags targeting native `aarch64-macos`, timed in-process via `CLOCK_MONOTONIC_RAW` around `main()` to exclude dyld/fork overhead apples-to-apples with kwemu `guest_run_ns`. `DIFF*` may occur only if a workload depends on musl vs macOS libm rounding.)*

