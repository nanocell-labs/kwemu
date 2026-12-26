# Benchmark A/B Comparison

- **Baseline**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v8.json` (c3aa7cea0a96, 2026-12-26T06:07:05.915Z)
- **Candidate**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v9.json` (a5f98c8708ec, 2026-12-26T08:14:07.221Z)
- **Significance criteria**: Mann-Whitney U `p <= 0.05` (or disjoint IQRs) AND `|delta| >= max(1.5%, 1.5 * max(CV%))`

## Backend Summary

| Backend | Geomean Speedup | Geomean Delta | WIN | REG | Noise (~) | Compile Time Delta | JIT Bytes Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native` | **1.046x** | **+4.58%** | 9 | 0 | 36 | - | - |
| `wasmtime-winch` | **1.085x** | **+8.52%** | 21 | 2 | 22 | -2.51% | -1.49% |
| `wasmtime-cranelift` | **1.118x** | **+11.79%** | 29 | 4 | 12 | -5.52% | +1.86% |
| `wasmtime-aot-cold` | **1.129x** | **+12.87%** | 27 | 4 | 14 | -6.78% | +1.73% |
| `wasmtime-aot-warm` | **1.084x** | **+8.42%** | 15 | 1 | 29 | - | +1.73% |

## Detailed Results: `native`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 786.9 | 797.1 | +1.30% | ~ | 0.295 | overlap | - | - |
| regex_nfa | 1046.1 | 1106.0 | +5.73% | **WIN** | 0.008 | disjoint | - | - |
| utf8_base64 | 931.2 | 980.0 | +5.24% | **WIN** | 0.008 | disjoint | - | - |
| lz77_codec | 910.4 | 930.7 | +2.23% | ~ | 0.310 | overlap | - | - |
| huffman | 825.6 | 865.8 | +4.87% | ~ | 0.095 | disjoint | - | - |
| bwt_rle | 766.6 | 772.5 | +0.77% | ~ | 0.421 | overlap | - | - |
| chacha_poly | 779.3 | 810.4 | +3.99% | **WIN** | 0.016 | disjoint | - | - |
| blake2_sip | 829.8 | 866.0 | +4.36% | **WIN** | 0.008 | disjoint | - | - |
| bignum_rsa | 750.8 | 790.5 | +5.29% | ~ | 0.095 | disjoint | - | - |
| sort_suite | 879.6 | 902.2 | +2.57% | ~ | 0.095 | overlap | - | - |
| graph_dijkstra | 748.4 | 743.8 | -0.61% | ~ | 0.841 | overlap | - | - |
| rbtree_hash | 765.4 | 763.4 | -0.26% | ~ | 0.548 | overlap | - | - |
| bytecode_vm | 559.6 | 554.0 | -1.00% | ~ | 0.548 | overlap | - | - |
| bf_interp | 932.9 | 1025.1 | +9.88% | ~ | 0.249 | overlap | - | - |
| lisp_eval | 783.3 | 807.3 | +3.06% | ~ | 0.421 | disjoint | - | - |
| fft_radix2 | 228.8 | 258.1 | +12.81% | ~ | 0.056 | disjoint | - | - |
| gemm_lu | 259.4 | 286.9 | +10.60% | **WIN** | 0.016 | disjoint | - | - |
| raytrace | 198.5 | 215.3 | +8.46% | ~ | 0.056 | disjoint | - | - |
| nbody_mandel | 249.6 | 263.5 | +5.57% | ~ | 0.095 | disjoint | - | - |
| img_conv_simd | 345.0 | 413.1 | +19.74% | ~ | 0.056 | disjoint | - | - |
| q8_matmul | 181.6 | 197.4 | +8.70% | **WIN** | 0.008 | disjoint | - | - |
| mem_scan_simd | 570.6 | 681.2 | +19.38% | **WIN** | 0.008 | disjoint | - | - |
| code_footprint | 534.0 | 558.5 | +4.59% | ~ | 0.151 | overlap | - | - |
| page_straddle | 620.3 | 699.3 | +12.74% | **WIN** | 0.008 | disjoint | - | - |
| smc_icache | 669.2 | 705.7 | +5.45% | **WIN** | 0.032 | disjoint | - | - |
| bitfield_w32_o0 | 700.2 | 742.8 | +6.08% | ~ | 0.222 | overlap | - | - |
| bitfield_w32_o2 | 809.8 | 837.9 | +3.47% | ~ | 0.421 | overlap | - | - |
| protocol_fsm | 852.0 | 823.2 | -3.38% | ~ | 1.000 | overlap | - | - |
| cpp_stl_eh | 625.8 | 625.1 | -0.11% | ~ | 0.917 | overlap | - | - |
| zig_std_vec | 663.6 | 700.6 | +5.58% | ~ | 0.151 | disjoint | - | - |
| e2e_sqlite | 646.6 | 659.6 | +2.01% | ~ | 0.421 | overlap | - | - |
| e2e_quickjs | 587.0 | 593.5 | +1.11% | ~ | 0.310 | overlap | - | - |
| e2e_zstd | 896.4 | 929.2 | +3.66% | ~ | 0.095 | disjoint | - | - |
| e2e_compiler_vm | 883.6 | 906.2 | +2.56% | ~ | 0.151 | disjoint | - | - |
| e2e_http_crypto_pipeline | 894.8 | 899.6 | +0.54% | ~ | 0.690 | overlap | - | - |
| e2e_graphics_png | 380.1 | 382.2 | +0.55% | ~ | 1.000 | overlap | - | - |
| e2e_kv_engine | 923.4 | 963.4 | +4.33% | ~ | 1.000 | overlap | - | - |
| e2e_transformer | 212.9 | 218.2 | +2.49% | ~ | 0.690 | overlap | - | - |
| e2e_chess | 885.4 | 915.5 | +3.40% | ~ | 0.095 | overlap | - | - |
| core/sieve+fib | 973.3 | 995.9 | +2.32% | ~ | 1.000 | overlap | - | - |
| core/kbench-mem | 996.3 | 1097.7 | +10.18% | ~ | 0.151 | overlap | - | - |
| core/kbench-fib | 758.7 | 777.8 | +2.52% | ~ | 0.421 | overlap | - | - |
| core/kbench-fp | 538.7 | 540.9 | +0.41% | ~ | 0.421 | overlap | - | - |
| core/kbench-sha | 925.0 | 949.7 | +2.67% | ~ | 0.310 | overlap | - | - |
| core/kbench-interp | 639.3 | 670.2 | +4.83% | ~ | 0.548 | overlap | - | - |

## Detailed Results: `wasmtime-winch`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 370.7 | 379.0 | +2.24% | ~ | 0.173 | overlap | -9.5% | -12.4% |
| regex_nfa | 3652.0 | 4095.4 | +12.14% | **WIN** | 0.008 | disjoint | -5.6% | -0.4% |
| utf8_base64 | 1377.4 | 1543.0 | +12.02% | **WIN** | 0.008 | disjoint | -5.6% | -6.7% |
| lz77_codec | 831.4 | 898.2 | +8.03% | **WIN** | 0.016 | disjoint | -4.5% | +0.5% |
| huffman | 874.0 | 970.0 | +10.98% | **WIN** | 0.008 | disjoint | -5.9% | -3.6% |
| bwt_rle | 866.0 | 870.6 | +0.53% | ~ | 0.841 | overlap | +9.7% | +28.9% |
| chacha_poly | 1477.9 | 1663.9 | +12.59% | **WIN** | 0.008 | disjoint | -7.8% | -1.6% |
| blake2_sip | 1538.3 | 1598.8 | +3.93% | ~ | 0.008 | disjoint | -7.1% | -4.8% |
| bignum_rsa | 1138.9 | 1123.3 | -1.37% | ~ | 1.000 | overlap | -3.6% | +0.1% |
| sort_suite | 888.3 | 952.4 | +7.22% | **WIN** | 0.032 | disjoint | -1.0% | +1.9% |
| graph_dijkstra | 557.5 | 580.7 | +4.16% | **WIN** | 0.036 | disjoint | +1.0% | +3.3% |
| rbtree_hash | 722.1 | 710.2 | -1.65% | ~ | 0.095 | disjoint | +1.8% | +4.6% |
| bytecode_vm | 430.9 | 464.3 | +7.75% | **WIN** | 0.016 | disjoint | -2.2% | -5.2% |
| bf_interp | 630.2 | 757.0 | +20.12% | **WIN** | 0.008 | disjoint | -0.2% | +7.6% |
| lisp_eval | 386.1 | 438.9 | +13.68% | **WIN** | 0.008 | disjoint | -18.0% | -6.3% |
| fft_radix2 | 386.2 | 412.1 | +6.71% | ~ | 0.151 | overlap | -11.3% | -2.6% |
| gemm_lu | 212.2 | 234.8 | +10.65% | **WIN** | 0.008 | disjoint | -16.7% | -0.8% |
| raytrace | 261.3 | 284.1 | +8.73% | **WIN** | 0.016 | disjoint | -11.2% | -2.1% |
| nbody_mandel | 250.0 | 280.7 | +12.28% | **WIN** | 0.032 | disjoint | -10.5% | -7.2% |
| img_conv_simd | 947.3 | 1336.1 | +41.04% | **WIN** | 0.008 | disjoint | -15.1% | +7.3% |
| q8_matmul | 591.5 | 756.3 | +27.86% | **WIN** | 0.008 | disjoint | -21.7% | -1.2% |
| mem_scan_simd | 1042.6 | 2376.7 | +127.96% | **WIN** | 0.008 | disjoint | -16.8% | -3.1% |
| code_footprint | 474.9 | 549.3 | +15.67% | **WIN** | 0.008 | disjoint | -14.4% | -11.0% |
| page_straddle | 1935.0 | 2228.9 | +15.19% | **WIN** | 0.008 | disjoint | -24.0% | -7.0% |
| smc_icache | 279.6 | 269.7 | -3.54% | ~ | 0.095 | disjoint | +0.4% | +6.1% |
| bitfield_w32_o0 | 830.9 | 847.4 | +1.99% | ~ | 0.151 | disjoint | +3.4% | +5.9% |
| bitfield_w32_o2 | 1500.8 | 1644.0 | +9.54% | ~ | 0.095 | disjoint | -21.4% | -7.9% |
| protocol_fsm | 461.5 | 543.5 | +17.77% | **WIN** | 0.008 | disjoint | -1.9% | -2.9% |
| cpp_stl_eh | 333.4 | 350.2 | +5.04% | ~ | 0.295 | overlap | -16.5% | -19.8% |
| zig_std_vec | 400.4 | 448.9 | +12.11% | ~ | 0.056 | disjoint | -8.0% | -9.4% |
| e2e_sqlite | 298.0 | 309.9 | +3.99% | ~ | 0.095 | disjoint | -8.3% | -13.2% |
| e2e_quickjs | 342.9 | 352.6 | +2.83% | ~ | 0.151 | overlap | -8.3% | -10.4% |
| e2e_zstd | 833.1 | 769.7 | -7.61% | ~ | 0.222 | overlap | +47.3% | +51.9% |
| e2e_compiler_vm | 785.6 | 814.6 | +3.69% | **WIN** | 0.016 | disjoint | -4.9% | -6.7% |
| e2e_http_crypto_pipeline | 869.6 | 912.8 | +4.97% | ~ | 0.095 | disjoint | -5.1% | -7.2% |
| e2e_graphics_png | 729.8 | 770.8 | +5.62% | ~ | 0.095 | disjoint | -10.6% | -14.9% |
| e2e_kv_engine | 748.7 | 725.7 | -3.07% | ~ | 0.222 | overlap | +8.7% | +9.9% |
| e2e_transformer | 537.1 | 567.7 | +5.70% | ~ | 0.421 | overlap | -10.1% | -8.5% |
| e2e_chess | 585.1 | 539.5 | -7.79% | **REG** | 0.008 | disjoint | +1.7% | +7.2% |
| core/sieve+fib | 1370.2 | 1442.9 | +5.31% | ~ | 0.548 | overlap | +4.2% | -4.0% |
| core/kbench-mem | 1645.2 | 1384.5 | -15.85% | **REG** | 0.008 | disjoint | +27.6% | +45.6% |
| core/kbench-fib | 983.4 | 1107.6 | +12.63% | **WIN** | 0.016 | disjoint | -3.3% | -6.7% |
| core/kbench-fp | 415.7 | 428.1 | +2.98% | ~ | 0.421 | overlap | -2.4% | -0.6% |
| core/kbench-sha | 2040.9 | 2101.0 | +2.94% | ~ | 0.548 | overlap | -7.6% | -4.0% |
| core/kbench-interp | 1390.9 | 1425.7 | +2.50% | ~ | 0.690 | overlap | -10.8% | -8.8% |

## Detailed Results: `wasmtime-cranelift`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 570.2 | 632.8 | +10.98% | **WIN** | 0.008 | disjoint | -13.4% | -11.4% |
| regex_nfa | 4184.7 | 4327.8 | +3.42% | **WIN** | 0.008 | disjoint | +0.4% | -13.6% |
| utf8_base64 | 2106.1 | 2435.6 | +15.65% | **WIN** | 0.008 | disjoint | -8.8% | -6.0% |
| lz77_codec | 1776.6 | 1936.5 | +9.00% | ~ | 0.056 | disjoint | -8.2% | +13.9% |
| huffman | 1558.8 | 1730.5 | +11.01% | **WIN** | 0.008 | disjoint | -13.4% | -2.3% |
| bwt_rle | 1549.1 | 1289.8 | -16.74% | **REG** | 0.016 | disjoint | +39.2% | +36.3% |
| chacha_poly | 2717.0 | 3126.1 | +15.06% | **WIN** | 0.008 | disjoint | -12.4% | +0.9% |
| blake2_sip | 2948.6 | 3186.8 | +8.08% | ~ | 0.095 | overlap | -10.6% | -2.3% |
| bignum_rsa | 2840.9 | 3201.9 | +12.71% | ~ | 0.056 | disjoint | -27.2% | -25.4% |
| sort_suite | 1455.4 | 1578.4 | +8.45% | **WIN** | 0.008 | disjoint | -11.6% | -8.2% |
| graph_dijkstra | 817.4 | 907.5 | +11.02% | **WIN** | 0.016 | disjoint | -16.2% | +2.1% |
| rbtree_hash | 934.7 | 721.1 | -22.85% | **REG** | 0.008 | disjoint | +58.8% | +36.9% |
| bytecode_vm | 863.6 | 947.7 | +9.74% | **WIN** | 0.008 | disjoint | -4.5% | +4.2% |
| bf_interp | 1333.4 | 1648.2 | +23.61% | **WIN** | 0.008 | disjoint | -21.9% | -0.9% |
| lisp_eval | 958.1 | 1228.4 | +28.21% | **WIN** | 0.008 | disjoint | -31.8% | -8.9% |
| fft_radix2 | 1591.4 | 2020.8 | +26.98% | **WIN** | 0.008 | disjoint | -18.1% | +1.9% |
| gemm_lu | 682.4 | 817.2 | +19.75% | **WIN** | 0.008 | disjoint | -17.5% | -0.3% |
| raytrace | 975.0 | 1278.5 | +31.13% | **WIN** | 0.008 | disjoint | -24.5% | -0.6% |
| nbody_mandel | 815.7 | 1087.1 | +33.27% | **WIN** | 0.008 | disjoint | -27.8% | -2.4% |
| img_conv_simd | 1246.6 | 1497.7 | +20.14% | **WIN** | 0.032 | disjoint | -3.4% | +40.5% |
| q8_matmul | 920.9 | 1311.9 | +42.46% | **WIN** | 0.008 | disjoint | -31.8% | -1.8% |
| mem_scan_simd | 2410.6 | 4603.0 | +90.95% | **WIN** | 0.008 | disjoint | -16.2% | +1.2% |
| code_footprint | 534.1 | 689.7 | +29.13% | **WIN** | 0.008 | disjoint | -25.4% | -8.1% |
| page_straddle | 3682.4 | 4521.3 | +22.78% | **WIN** | 0.008 | disjoint | -21.6% | -5.6% |
| smc_icache | 513.5 | 600.1 | +16.86% | **WIN** | 0.016 | disjoint | -10.4% | +3.9% |
| bitfield_w32_o0 | 1477.8 | 1670.4 | +13.03% | **WIN** | 0.032 | disjoint | -9.2% | +11.9% |
| bitfield_w32_o2 | 1423.1 | 1667.6 | +17.18% | **WIN** | 0.008 | disjoint | -40.0% | +1.2% |
| protocol_fsm | 863.2 | 916.0 | +6.12% | ~ | 0.032 | disjoint | -14.0% | +4.0% |
| cpp_stl_eh | 413.7 | 406.9 | -1.64% | ~ | 0.548 | overlap | +4.3% | +1.3% |
| zig_std_vec | 477.3 | 523.1 | +9.60% | **WIN** | 0.008 | disjoint | -6.3% | -14.6% |
| e2e_sqlite | 428.4 | 472.9 | +10.39% | **WIN** | 0.016 | disjoint | -16.2% | -9.9% |
| e2e_quickjs | 492.8 | 509.4 | +3.37% | ~ | 0.295 | overlap | -6.3% | -5.9% |
| e2e_zstd | 1019.3 | 727.6 | -28.62% | **REG** | 0.008 | disjoint | +74.0% | +65.5% |
| e2e_compiler_vm | 1433.0 | 1572.7 | +9.75% | **WIN** | 0.032 | disjoint | -18.0% | -1.8% |
| e2e_http_crypto_pipeline | 1702.7 | 1886.9 | +10.82% | **WIN** | 0.008 | disjoint | -5.9% | +2.8% |
| e2e_graphics_png | 1613.2 | 1885.3 | +16.87% | ~ | 0.056 | disjoint | -19.9% | -2.5% |
| e2e_kv_engine | 1388.0 | 1467.6 | +5.73% | ~ | 0.222 | overlap | -9.5% | -1.7% |
| e2e_transformer | 1166.9 | 1387.1 | +18.87% | ~ | 0.095 | overlap | -20.0% | -2.1% |
| e2e_chess | 1521.9 | 1631.6 | +7.21% | **WIN** | 0.032 | disjoint | -19.2% | -5.3% |
| core/sieve+fib | 2547.4 | 2726.4 | +7.03% | ~ | 0.032 | disjoint | -20.0% | -9.6% |
| core/kbench-mem | 2999.6 | 2567.3 | -14.41% | **REG** | 0.008 | disjoint | +36.5% | +46.0% |
| core/kbench-fib | 2053.8 | 2218.2 | +8.00% | **WIN** | 0.008 | disjoint | -9.7% | -7.1% |
| core/kbench-fp | 1492.7 | 1639.5 | +9.83% | **WIN** | 0.032 | disjoint | -21.1% | -0.1% |
| core/kbench-sha | 4347.3 | 4804.6 | +10.52% | ~ | 0.095 | disjoint | -5.4% | -1.9% |
| core/kbench-interp | 3318.2 | 3613.5 | +8.90% | ~ | 0.151 | disjoint | -14.6% | -8.8% |

## Detailed Results: `wasmtime-aot-cold`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 558.5 | 622.8 | +11.51% | **WIN** | 0.008 | disjoint | -13.0% | -11.3% |
| regex_nfa | 4166.6 | 4184.5 | +0.43% | ~ | 1.000 | overlap | +4.8% | -13.6% |
| utf8_base64 | 2076.8 | 2402.1 | +15.66% | **WIN** | 0.032 | disjoint | -7.5% | -6.0% |
| lz77_codec | 1737.9 | 1948.5 | +12.12% | **WIN** | 0.008 | disjoint | -12.3% | +14.0% |
| huffman | 1495.5 | 1669.0 | +11.60% | **WIN** | 0.008 | disjoint | -15.6% | -2.3% |
| bwt_rle | 1521.1 | 1340.0 | -11.91% | **REG** | 0.008 | disjoint | +30.4% | +36.0% |
| chacha_poly | 2660.2 | 3137.4 | +17.94% | **WIN** | 0.032 | disjoint | -19.4% | +1.0% |
| blake2_sip | 2886.9 | 3015.3 | +4.45% | **WIN** | 0.008 | disjoint | -7.4% | -2.3% |
| bignum_rsa | 2792.2 | 3101.4 | +11.07% | **WIN** | 0.008 | disjoint | -26.4% | -25.4% |
| sort_suite | 1358.1 | 1584.0 | +16.63% | **WIN** | 0.016 | disjoint | -16.5% | -8.2% |
| graph_dijkstra | 814.7 | 839.7 | +3.07% | ~ | 0.310 | overlap | -6.9% | +2.2% |
| rbtree_hash | 889.7 | 742.6 | -16.53% | **REG** | 0.008 | disjoint | +43.8% | +37.3% |
| bytecode_vm | 839.5 | 959.6 | +14.31% | **WIN** | 0.008 | disjoint | -5.3% | +4.2% |
| bf_interp | 1256.9 | 1633.3 | +29.95% | **WIN** | 0.008 | disjoint | -27.0% | -0.9% |
| lisp_eval | 1021.5 | 1240.0 | +21.39% | **WIN** | 0.008 | disjoint | -29.8% | -8.9% |
| fft_radix2 | 1502.6 | 2001.6 | +33.21% | **WIN** | 0.008 | disjoint | -21.5% | +1.9% |
| gemm_lu | 647.9 | 806.2 | +24.43% | **WIN** | 0.008 | disjoint | -20.3% | -0.3% |
| raytrace | 798.6 | 1286.8 | +61.13% | **WIN** | 0.008 | disjoint | -38.7% | -0.6% |
| nbody_mandel | 815.4 | 1079.9 | +32.44% | **WIN** | 0.008 | disjoint | -28.1% | -2.4% |
| img_conv_simd | 1222.6 | 1488.0 | +21.71% | **WIN** | 0.016 | disjoint | -7.4% | +40.3% |
| q8_matmul | 1028.6 | 1312.9 | +27.64% | **WIN** | 0.008 | disjoint | -23.7% | -1.7% |
| mem_scan_simd | 2382.0 | 4505.8 | +89.16% | **WIN** | 0.008 | disjoint | -18.3% | +1.2% |
| code_footprint | 524.7 | 739.1 | +40.86% | **WIN** | 0.008 | disjoint | -30.2% | -8.1% |
| page_straddle | 3658.4 | 4618.9 | +26.25% | **WIN** | 0.008 | disjoint | -22.8% | -5.6% |
| smc_icache | 514.2 | 568.1 | +10.48% | **WIN** | 0.016 | disjoint | -7.5% | +3.8% |
| bitfield_w32_o0 | 1469.8 | 1611.1 | +9.61% | **WIN** | 0.008 | disjoint | -5.8% | +11.9% |
| bitfield_w32_o2 | 1447.7 | 1744.7 | +20.52% | **WIN** | 0.008 | disjoint | -41.0% | +1.3% |
| protocol_fsm | 848.4 | 927.0 | +9.26% | ~ | 0.075 | overlap | -16.7% | +4.0% |
| cpp_stl_eh | 412.0 | 427.5 | +3.76% | ~ | 0.421 | overlap | -0.8% | -0.9% |
| zig_std_vec | 487.3 | 506.3 | +3.90% | ~ | 0.310 | overlap | -0.8% | -14.6% |
| e2e_sqlite | 428.8 | 464.2 | +8.26% | ~ | 0.095 | overlap | -14.7% | -9.9% |
| e2e_quickjs | 493.1 | 516.8 | +4.81% | **WIN** | 0.016 | disjoint | -7.8% | -5.9% |
| e2e_zstd | 941.0 | 711.7 | -24.37% | **REG** | 0.008 | disjoint | +62.2% | +65.5% |
| e2e_compiler_vm | 1353.2 | 1600.4 | +18.27% | **WIN** | 0.032 | disjoint | -24.8% | -4.5% |
| e2e_http_crypto_pipeline | 1742.6 | 1880.6 | +7.92% | ~ | 0.095 | disjoint | -5.4% | +2.8% |
| e2e_graphics_png | 1618.2 | 1969.6 | +21.72% | **WIN** | 0.016 | disjoint | -23.5% | -2.5% |
| e2e_kv_engine | 1445.8 | 1489.1 | +2.99% | ~ | 0.222 | overlap | -7.0% | -1.7% |
| e2e_transformer | 1217.6 | 1370.5 | +12.56% | ~ | 0.151 | disjoint | -14.7% | -1.8% |
| e2e_chess | 1500.8 | 1610.5 | +7.31% | ~ | 0.095 | disjoint | -22.7% | -5.3% |
| core/sieve+fib | 2570.6 | 2700.9 | +5.07% | ~ | 0.151 | overlap | -15.7% | -9.6% |
| core/kbench-mem | 2999.2 | 2473.2 | -17.54% | **REG** | 0.008 | disjoint | +34.7% | +46.0% |
| core/kbench-fib | 2121.5 | 2207.4 | +4.05% | **WIN** | 0.008 | disjoint | -8.1% | -7.1% |
| core/kbench-fp | 1534.8 | 1688.6 | +10.02% | ~ | 0.310 | overlap | -21.0% | -0.1% |
| core/kbench-sha | 4541.6 | 5217.1 | +14.87% | ~ | 0.056 | disjoint | -15.1% | -1.9% |
| core/kbench-interp | 3170.0 | 3475.1 | +9.62% | ~ | 0.095 | disjoint | -18.5% | -8.8% |

## Detailed Results: `wasmtime-aot-warm`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 1130.7 | 1249.9 | +10.54% | **WIN** | 0.008 | disjoint | - | -11.3% |
| regex_nfa | 9929.2 | 10456.4 | +5.31% | **WIN** | 0.008 | disjoint | - | -13.6% |
| utf8_base64 | 2887.8 | 3484.8 | +20.67% | **WIN** | 0.008 | disjoint | - | -6.0% |
| lz77_codec | 3201.0 | 3548.3 | +10.85% | **WIN** | 0.008 | disjoint | - | +14.0% |
| huffman | 2721.1 | 2872.9 | +5.58% | **WIN** | 0.008 | disjoint | - | -2.3% |
| bwt_rle | 2872.7 | 2760.4 | -3.91% | ~ | 0.151 | disjoint | - | +36.0% |
| chacha_poly | 3859.1 | 4283.4 | +10.99% | **WIN** | 0.008 | disjoint | - | +1.0% |
| blake2_sip | 4382.0 | 4604.6 | +5.08% | ~ | 0.222 | overlap | - | -2.3% |
| bignum_rsa | 4031.0 | 4415.1 | +9.53% | ~ | 0.095 | disjoint | - | -25.4% |
| sort_suite | 2321.9 | 2485.3 | +7.04% | ~ | 0.056 | disjoint | - | -8.2% |
| graph_dijkstra | 1520.0 | 1503.0 | -1.12% | ~ | 1.000 | overlap | - | +2.2% |
| rbtree_hash | 2005.7 | 2037.0 | +1.56% | ~ | 0.841 | overlap | - | +37.3% |
| bytecode_vm | 1354.2 | 1536.1 | +13.43% | **WIN** | 0.016 | disjoint | - | +4.2% |
| bf_interp | 2445.3 | 2489.4 | +1.80% | ~ | 0.056 | disjoint | - | -0.9% |
| lisp_eval | 1556.5 | 1614.8 | +3.75% | **WIN** | 0.016 | disjoint | - | -8.9% |
| fft_radix2 | 2417.2 | 2964.6 | +22.65% | ~ | 0.056 | disjoint | - | +1.9% |
| gemm_lu | 1412.2 | 1569.1 | +11.11% | ~ | 0.095 | disjoint | - | -0.3% |
| raytrace | 1883.1 | 2207.9 | +17.25% | **WIN** | 0.008 | disjoint | - | -0.6% |
| nbody_mandel | 1961.7 | 2001.9 | +2.05% | ~ | 0.421 | overlap | - | -2.4% |
| img_conv_simd | 2733.1 | 3635.4 | +33.01% | ~ | 0.095 | disjoint | - | +40.3% |
| q8_matmul | 2578.2 | 3374.5 | +30.89% | ~ | 0.095 | disjoint | - | -1.7% |
| mem_scan_simd | 3970.7 | 8519.3 | +114.55% | **WIN** | 0.008 | disjoint | - | +1.2% |
| code_footprint | 1071.0 | 1174.9 | +9.70% | **WIN** | 0.016 | disjoint | - | -8.1% |
| page_straddle | 6043.4 | 7025.4 | +16.25% | ~ | 0.095 | disjoint | - | -5.6% |
| smc_icache | 1035.7 | 1172.6 | +13.22% | **WIN** | 0.016 | disjoint | - | +3.8% |
| bitfield_w32_o0 | 2234.1 | 2369.1 | +6.04% | ~ | 0.222 | overlap | - | +11.9% |
| bitfield_w32_o2 | 2419.1 | 2506.5 | +3.61% | ~ | 0.690 | overlap | - | +1.3% |
| protocol_fsm | 1837.8 | 1779.7 | -3.16% | ~ | 0.310 | overlap | - | +4.0% |
| cpp_stl_eh | 963.5 | 968.0 | +0.47% | ~ | 0.841 | overlap | - | -0.9% |
| zig_std_vec | 1185.9 | 1259.2 | +6.18% | ~ | 0.421 | overlap | - | -14.6% |
| e2e_sqlite | 932.9 | 924.9 | -0.86% | ~ | 0.841 | overlap | - | -9.9% |
| e2e_quickjs | 1009.7 | 1031.7 | +2.18% | ~ | 0.548 | overlap | - | -5.9% |
| e2e_zstd | 2279.9 | 2115.7 | -7.20% | **REG** | 0.016 | disjoint | - | +65.5% |
| e2e_compiler_vm | 2568.3 | 2628.9 | +2.36% | ~ | 0.421 | overlap | - | -4.5% |
| e2e_http_crypto_pipeline | 3044.6 | 3498.0 | +14.89% | **WIN** | 0.008 | disjoint | - | +2.8% |
| e2e_graphics_png | 3117.8 | 3407.3 | +9.29% | **WIN** | 0.032 | disjoint | - | -2.5% |
| e2e_kv_engine | 2376.4 | 2324.2 | -2.20% | ~ | 0.310 | overlap | - | -1.7% |
| e2e_transformer | 2487.6 | 2515.9 | +1.14% | ~ | 0.310 | disjoint | - | -1.8% |
| e2e_chess | 1957.3 | 2058.6 | +5.18% | ~ | 0.841 | overlap | - | -5.3% |
| core/sieve+fib | 4349.5 | 4306.1 | -1.00% | ~ | 0.841 | overlap | - | -9.6% |
| core/kbench-mem | 3670.9 | 3458.7 | -5.78% | ~ | 0.222 | overlap | - | +46.0% |
| core/kbench-fib | 3263.7 | 3319.1 | +1.70% | **WIN** | 0.012 | disjoint | - | -7.1% |
| core/kbench-fp | 2125.4 | 2289.2 | +7.71% | ~ | 0.310 | overlap | - | -0.1% |
| core/kbench-sha | 7289.9 | 7880.1 | +8.10% | ~ | 0.421 | overlap | - | -1.9% |
| core/kbench-interp | 4154.5 | 4383.8 | +5.52% | ~ | 0.056 | disjoint | - | -8.8% |

