# Benchmark A/B Comparison

- **Baseline**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v7.json` (0523a4cf70f2, 2026-12-26T00:27:56.338Z)
- **Candidate**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v8.json` (c3aa7cea0a96, 2026-12-26T06:07:05.915Z)
- **Significance criteria**: Mann-Whitney U `p <= 0.05` (or disjoint IQRs) AND `|delta| >= max(1.5%, 1.5 * max(CV%))`

## Backend Summary

| Backend | Geomean Speedup | Geomean Delta | WIN | REG | Noise (~) | Compile Time Delta | JIT Bytes Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native` | **1.203x** | **+20.29%** | 37 | 0 | 8 | - | - |
| `wasmtime-winch` | **1.075x** | **+7.46%** | 16 | 7 | 22 | +1.17% | -8.27% |
| `wasmtime-cranelift` | **0.991x** | **-0.87%** | 7 | 16 | 22 | +1.30% | -8.48% |
| `wasmtime-aot-cold` | **0.988x** | **-1.22%** | 9 | 14 | 22 | +1.84% | -8.36% |
| `wasmtime-aot-warm` | **1.079x** | **+7.86%** | 15 | 5 | 25 | - | -8.36% |

## Detailed Results: `native`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 647.2 | 786.9 | +21.59% | **WIN** | 0.012 | disjoint | - | - |
| regex_nfa | 848.5 | 1046.1 | +23.29% | **WIN** | 0.008 | disjoint | - | - |
| utf8_base64 | 744.5 | 931.2 | +25.08% | **WIN** | 0.008 | disjoint | - | - |
| lz77_codec | 715.2 | 910.4 | +27.29% | **WIN** | 0.008 | disjoint | - | - |
| huffman | 692.3 | 825.6 | +19.25% | **WIN** | 0.008 | disjoint | - | - |
| bwt_rle | 658.8 | 766.6 | +16.36% | **WIN** | 0.008 | disjoint | - | - |
| chacha_poly | 659.4 | 779.3 | +18.18% | **WIN** | 0.008 | disjoint | - | - |
| blake2_sip | 690.1 | 829.8 | +20.24% | **WIN** | 0.008 | disjoint | - | - |
| bignum_rsa | 674.5 | 750.8 | +11.31% | **WIN** | 0.016 | disjoint | - | - |
| sort_suite | 698.3 | 879.6 | +25.96% | **WIN** | 0.008 | disjoint | - | - |
| graph_dijkstra | 612.9 | 748.4 | +22.11% | **WIN** | 0.008 | disjoint | - | - |
| rbtree_hash | 642.6 | 765.4 | +19.11% | **WIN** | 0.008 | disjoint | - | - |
| bytecode_vm | 468.9 | 559.6 | +19.34% | **WIN** | 0.008 | disjoint | - | - |
| bf_interp | 752.4 | 932.9 | +23.99% | **WIN** | 0.008 | disjoint | - | - |
| lisp_eval | 603.3 | 783.3 | +29.84% | **WIN** | 0.008 | disjoint | - | - |
| fft_radix2 | 175.8 | 228.8 | +30.15% | **WIN** | 0.008 | disjoint | - | - |
| gemm_lu | 134.9 | 259.4 | +92.29% | **WIN** | 0.008 | disjoint | - | - |
| raytrace | 147.4 | 198.5 | +34.67% | **WIN** | 0.008 | disjoint | - | - |
| nbody_mandel | 166.1 | 249.6 | +50.27% | **WIN** | 0.008 | disjoint | - | - |
| img_conv_simd | 343.6 | 345.0 | +0.41% | ~ | 0.690 | overlap | - | - |
| q8_matmul | 139.4 | 181.6 | +30.27% | **WIN** | 0.008 | disjoint | - | - |
| mem_scan_simd | 493.9 | 570.6 | +15.53% | **WIN** | 0.008 | disjoint | - | - |
| code_footprint | 506.8 | 534.0 | +5.37% | ~ | 1.000 | overlap | - | - |
| page_straddle | 651.1 | 620.3 | -4.73% | ~ | 0.222 | disjoint | - | - |
| smc_icache | 679.7 | 669.2 | -1.54% | ~ | 0.690 | overlap | - | - |
| bitfield_w32_o0 | 631.5 | 700.2 | +10.88% | **WIN** | 0.032 | disjoint | - | - |
| bitfield_w32_o2 | 724.1 | 809.8 | +11.84% | **WIN** | 0.008 | disjoint | - | - |
| protocol_fsm | 671.0 | 852.0 | +26.97% | **WIN** | 0.008 | disjoint | - | - |
| cpp_stl_eh | 546.0 | 625.8 | +14.62% | **WIN** | 0.008 | disjoint | - | - |
| zig_std_vec | 611.6 | 663.6 | +8.50% | **WIN** | 0.008 | disjoint | - | - |
| e2e_sqlite | 560.2 | 646.6 | +15.42% | **WIN** | 0.008 | disjoint | - | - |
| e2e_quickjs | 503.9 | 587.0 | +16.49% | **WIN** | 0.008 | disjoint | - | - |
| e2e_zstd | 757.1 | 896.4 | +18.40% | **WIN** | 0.008 | disjoint | - | - |
| e2e_compiler_vm | 651.7 | 883.6 | +35.58% | **WIN** | 0.008 | disjoint | - | - |
| e2e_http_crypto_pipeline | 777.2 | 894.8 | +15.13% | **WIN** | 0.008 | disjoint | - | - |
| e2e_graphics_png | 288.3 | 380.1 | +31.84% | **WIN** | 0.008 | disjoint | - | - |
| e2e_kv_engine | 755.3 | 923.4 | +22.26% | **WIN** | 0.008 | disjoint | - | - |
| e2e_transformer | 167.3 | 212.9 | +27.26% | **WIN** | 0.008 | disjoint | - | - |
| e2e_chess | 607.3 | 885.4 | +45.79% | **WIN** | 0.008 | disjoint | - | - |
| core/sieve+fib | 960.3 | 973.3 | +1.35% | ~ | 0.841 | overlap | - | - |
| core/kbench-mem | 973.1 | 996.3 | +2.38% | ~ | 0.690 | overlap | - | - |
| core/kbench-fib | 703.2 | 758.7 | +7.89% | ~ | 0.222 | overlap | - | - |
| core/kbench-fp | 351.6 | 538.7 | +53.21% | **WIN** | 0.008 | disjoint | - | - |
| core/kbench-sha | 886.3 | 925.0 | +4.37% | ~ | 0.095 | overlap | - | - |
| core/kbench-interp | 569.4 | 639.3 | +12.28% | **WIN** | 0.008 | disjoint | - | - |

## Detailed Results: `wasmtime-winch`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 343.4 | 370.7 | +7.95% | **WIN** | 0.016 | disjoint | -7.5% | -4.2% |
| regex_nfa | 1024.1 | 3652.0 | +256.61% | **WIN** | 0.008 | disjoint | -7.1% | -4.7% |
| utf8_base64 | 1319.3 | 1377.4 | +4.40% | ~ | 0.032 | disjoint | -12.5% | -11.4% |
| lz77_codec | 769.8 | 831.4 | +8.00% | ~ | 0.095 | disjoint | +3.0% | -3.0% |
| huffman | 828.8 | 874.0 | +5.45% | **WIN** | 0.008 | disjoint | +7.9% | +2.6% |
| bwt_rle | 681.2 | 866.0 | +27.13% | **WIN** | 0.008 | disjoint | -0.8% | -5.2% |
| chacha_poly | 1428.1 | 1477.9 | +3.49% | ~ | 0.095 | disjoint | -21.4% | -14.2% |
| blake2_sip | 1404.6 | 1538.3 | +9.52% | **WIN** | 0.008 | disjoint | -2.8% | -1.3% |
| bignum_rsa | 1178.1 | 1138.9 | -3.33% | ~ | 0.310 | disjoint | +8.4% | +2.4% |
| sort_suite | 817.1 | 888.3 | +8.71% | **WIN** | 0.008 | disjoint | +1.4% | -2.7% |
| graph_dijkstra | 529.2 | 557.5 | +5.35% | **WIN** | 0.012 | disjoint | -1.1% | -7.8% |
| rbtree_hash | 505.2 | 722.1 | +42.93% | **WIN** | 0.008 | disjoint | -14.2% | -21.6% |
| bytecode_vm | 381.7 | 430.9 | +12.89% | **WIN** | 0.008 | disjoint | +1.2% | -6.6% |
| bf_interp | 708.9 | 630.2 | -11.10% | **REG** | 0.008 | disjoint | -4.1% | -16.2% |
| lisp_eval | 355.5 | 386.1 | +8.61% | **WIN** | 0.008 | disjoint | -17.1% | -37.5% |
| fft_radix2 | 347.6 | 386.2 | +11.10% | ~ | 0.222 | overlap | +0.4% | -6.0% |
| gemm_lu | 220.0 | 212.2 | -3.55% | ~ | 0.095 | disjoint | +5.6% | -8.5% |
| raytrace | 258.9 | 261.3 | +0.93% | ~ | 0.690 | overlap | +3.9% | -1.5% |
| nbody_mandel | 243.1 | 250.0 | +2.84% | ~ | 0.548 | overlap | +2.4% | -2.1% |
| img_conv_simd | 1014.4 | 947.3 | -6.61% | ~ | 0.690 | overlap | -10.2% | -38.2% |
| q8_matmul | 620.7 | 591.5 | -4.70% | ~ | 0.151 | disjoint | +4.8% | -21.1% |
| mem_scan_simd | 1294.1 | 1042.6 | -19.43% | **REG** | 0.008 | disjoint | +21.9% | -2.4% |
| code_footprint | 524.2 | 474.9 | -9.40% | ~ | 0.095 | disjoint | +14.9% | -3.2% |
| page_straddle | 476.8 | 1935.0 | +305.83% | **WIN** | 0.008 | disjoint | -11.2% | -48.5% |
| smc_icache | 328.4 | 279.6 | -14.86% | **REG** | 0.012 | disjoint | +11.4% | +3.3% |
| bitfield_w32_o0 | 941.3 | 830.9 | -11.73% | **REG** | 0.008 | disjoint | +28.0% | +0.0% |
| bitfield_w32_o2 | 1793.9 | 1500.8 | -16.34% | **REG** | 0.008 | disjoint | +39.4% | -1.3% |
| protocol_fsm | 464.4 | 461.5 | -0.62% | ~ | 0.753 | overlap | +4.6% | -4.2% |
| cpp_stl_eh | 319.5 | 333.4 | +4.35% | ~ | 0.094 | overlap | +1.0% | -3.2% |
| zig_std_vec | 443.1 | 400.4 | -9.64% | ~ | 0.056 | disjoint | +10.7% | -6.3% |
| e2e_sqlite | 288.8 | 298.0 | +3.19% | **WIN** | 0.008 | disjoint | -5.8% | -11.4% |
| e2e_quickjs | 322.0 | 342.9 | +6.49% | **WIN** | 0.008 | disjoint | -2.2% | -5.3% |
| e2e_zstd | 761.8 | 833.1 | +9.36% | ~ | 0.095 | disjoint | -6.5% | -4.7% |
| e2e_compiler_vm | 730.8 | 785.6 | +7.50% | **WIN** | 0.008 | disjoint | -7.0% | -20.7% |
| e2e_http_crypto_pipeline | 844.4 | 869.6 | +2.98% | ~ | 0.421 | disjoint | +1.0% | -8.4% |
| e2e_graphics_png | 699.9 | 729.8 | +4.27% | **WIN** | 0.032 | disjoint | +2.6% | -9.0% |
| e2e_kv_engine | 729.5 | 748.7 | +2.63% | ~ | 0.310 | overlap | -2.4% | -7.6% |
| e2e_transformer | 496.6 | 537.1 | +8.16% | ~ | 0.056 | disjoint | -4.8% | -7.6% |
| e2e_chess | 560.5 | 585.1 | +4.39% | ~ | 0.151 | disjoint | -8.4% | -20.8% |
| core/sieve+fib | 1321.8 | 1370.2 | +3.66% | ~ | 0.056 | disjoint | +18.4% | -4.4% |
| core/kbench-mem | 1797.3 | 1645.2 | -8.46% | ~ | 0.056 | disjoint | +26.0% | +12.2% |
| core/kbench-fib | 1276.9 | 983.4 | -22.99% | **REG** | 0.008 | disjoint | +24.4% | +2.1% |
| core/kbench-fp | 357.8 | 415.7 | +16.18% | **WIN** | 0.008 | disjoint | -6.6% | -12.9% |
| core/kbench-sha | 2336.6 | 2040.9 | -12.66% | **REG** | 0.008 | disjoint | +15.4% | -9.2% |
| core/kbench-interp | 1281.6 | 1390.9 | +8.53% | ~ | 0.056 | disjoint | +9.1% | -13.7% |

## Detailed Results: `wasmtime-cranelift`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 536.5 | 570.2 | +6.28% | ~ | 0.095 | disjoint | -6.7% | -3.4% |
| regex_nfa | 2405.4 | 4184.7 | +73.97% | **WIN** | 0.008 | disjoint | +2.0% | -1.2% |
| utf8_base64 | 1946.6 | 2106.1 | +8.19% | **WIN** | 0.016 | disjoint | -11.2% | -8.6% |
| lz77_codec | 1687.4 | 1776.6 | +5.29% | ~ | 0.310 | overlap | -0.9% | -2.6% |
| huffman | 1481.7 | 1558.8 | +5.20% | ~ | 0.056 | disjoint | -3.2% | -4.2% |
| bwt_rle | 1351.9 | 1549.1 | +14.59% | ~ | 0.222 | disjoint | -2.4% | -4.6% |
| chacha_poly | 2482.6 | 2717.0 | +9.44% | ~ | 0.056 | disjoint | -21.6% | -9.8% |
| blake2_sip | 2801.5 | 2948.6 | +5.25% | ~ | 0.095 | disjoint | -1.5% | -1.6% |
| bignum_rsa | 2889.7 | 2840.9 | -1.69% | ~ | 0.548 | overlap | +2.7% | +2.6% |
| sort_suite | 1370.7 | 1455.4 | +6.18% | ~ | 0.095 | disjoint | +4.5% | +11.4% |
| graph_dijkstra | 781.7 | 817.4 | +4.57% | **WIN** | 0.016 | disjoint | -4.0% | -7.1% |
| rbtree_hash | 685.5 | 934.7 | +36.35% | **WIN** | 0.008 | disjoint | -14.4% | -13.6% |
| bytecode_vm | 815.1 | 863.6 | +5.95% | **WIN** | 0.008 | disjoint | -3.3% | -12.3% |
| bf_interp | 1492.4 | 1333.4 | -10.65% | **REG** | 0.008 | disjoint | +19.6% | -2.8% |
| lisp_eval | 930.8 | 958.1 | +2.93% | ~ | 0.841 | overlap | -23.8% | -42.4% |
| fft_radix2 | 1611.2 | 1591.4 | -1.23% | ~ | 0.841 | overlap | +1.1% | -6.6% |
| gemm_lu | 619.9 | 682.4 | +10.08% | ~ | 0.151 | disjoint | -16.7% | -10.0% |
| raytrace | 940.7 | 975.0 | +3.65% | ~ | 0.151 | disjoint | -5.8% | -2.7% |
| nbody_mandel | 964.8 | 815.7 | -15.45% | ~ | 0.032 | disjoint | +22.0% | -4.4% |
| img_conv_simd | 1271.7 | 1246.6 | -1.97% | ~ | 0.690 | overlap | -9.8% | -21.5% |
| q8_matmul | 741.7 | 920.9 | +24.16% | **WIN** | 0.008 | disjoint | -30.0% | -7.5% |
| mem_scan_simd | 3284.3 | 2410.6 | -26.60% | **REG** | 0.008 | disjoint | +38.5% | -0.5% |
| code_footprint | 673.7 | 534.1 | -20.72% | **REG** | 0.008 | disjoint | +24.2% | -2.2% |
| page_straddle | 1051.6 | 3682.4 | +250.17% | **WIN** | 0.008 | disjoint | -29.8% | -46.4% |
| smc_icache | 656.4 | 513.5 | -21.77% | **REG** | 0.008 | disjoint | +26.6% | +3.1% |
| bitfield_w32_o0 | 2001.5 | 1477.8 | -26.17% | **REG** | 0.008 | disjoint | +37.2% | +0.3% |
| bitfield_w32_o2 | 1970.1 | 1423.1 | -27.77% | **REG** | 0.008 | disjoint | +39.5% | -1.5% |
| protocol_fsm | 977.9 | 863.2 | -11.73% | **REG** | 0.008 | disjoint | +19.1% | -3.1% |
| cpp_stl_eh | 463.3 | 413.7 | -10.71% | **REG** | 0.008 | disjoint | +10.0% | -5.4% |
| zig_std_vec | 534.4 | 477.3 | -10.68% | **REG** | 0.008 | disjoint | +8.2% | -5.7% |
| e2e_sqlite | 437.5 | 428.4 | -2.08% | ~ | 0.151 | disjoint | +0.2% | -12.6% |
| e2e_quickjs | 490.1 | 492.8 | +0.55% | ~ | 0.548 | overlap | +1.9% | -7.5% |
| e2e_zstd | 984.5 | 1019.3 | +3.53% | ~ | 0.151 | disjoint | -5.6% | -4.1% |
| e2e_compiler_vm | 1409.5 | 1433.0 | +1.67% | ~ | 0.690 | overlap | +1.6% | -23.5% |
| e2e_http_crypto_pipeline | 1811.9 | 1702.7 | -6.03% | **REG** | 0.008 | disjoint | +8.0% | -7.2% |
| e2e_graphics_png | 1798.3 | 1613.2 | -10.29% | ~ | 0.151 | disjoint | +13.3% | -3.4% |
| e2e_kv_engine | 1509.6 | 1388.0 | -8.06% | **REG** | 0.032 | disjoint | +12.7% | -7.4% |
| e2e_transformer | 1201.3 | 1166.9 | -2.86% | ~ | 1.000 | overlap | +2.9% | -0.2% |
| e2e_chess | 1512.1 | 1521.9 | +0.65% | ~ | 0.841 | overlap | -6.5% | -20.1% |
| core/sieve+fib | 3206.1 | 2547.4 | -20.55% | **REG** | 0.008 | disjoint | +47.6% | -4.3% |
| core/kbench-mem | 3893.7 | 2999.6 | -22.96% | **REG** | 0.008 | disjoint | +53.7% | +11.8% |
| core/kbench-fib | 2762.6 | 2053.8 | -25.66% | **REG** | 0.008 | disjoint | +32.9% | +2.0% |
| core/kbench-fp | 1677.0 | 1492.7 | -10.99% | **REG** | 0.008 | disjoint | -13.8% | -21.5% |
| core/kbench-sha | 5635.7 | 4347.3 | -22.86% | **REG** | 0.008 | disjoint | -10.0% | -38.9% |
| core/kbench-interp | 3554.6 | 3318.2 | -6.65% | ~ | 0.151 | disjoint | +20.3% | -13.2% |

## Detailed Results: `wasmtime-aot-cold`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 527.9 | 558.5 | +5.80% | **WIN** | 0.032 | disjoint | -7.8% | -3.3% |
| regex_nfa | 2322.9 | 4166.6 | +79.37% | **WIN** | 0.008 | disjoint | -1.1% | -1.1% |
| utf8_base64 | 2045.3 | 2076.8 | +1.54% | ~ | 0.095 | disjoint | -3.9% | -8.7% |
| lz77_codec | 1694.7 | 1737.9 | +2.55% | ~ | 0.310 | overlap | +0.6% | -2.6% |
| huffman | 1464.5 | 1495.5 | +2.12% | ~ | 0.690 | overlap | +4.2% | -4.1% |
| bwt_rle | 1348.1 | 1521.1 | +12.83% | **WIN** | 0.008 | disjoint | -1.6% | -4.5% |
| chacha_poly | 2401.5 | 2660.2 | +10.77% | ~ | 0.056 | disjoint | -24.6% | -9.7% |
| blake2_sip | 2651.2 | 2886.9 | +8.89% | ~ | 0.095 | disjoint | -12.9% | -1.4% |
| bignum_rsa | 2920.0 | 2792.2 | -4.38% | ~ | 0.222 | overlap | +15.3% | +2.6% |
| sort_suite | 1366.4 | 1358.1 | -0.61% | ~ | 0.548 | overlap | +16.2% | +11.4% |
| graph_dijkstra | 734.8 | 814.7 | +10.87% | **WIN** | 0.016 | disjoint | -9.8% | -7.0% |
| rbtree_hash | 674.6 | 889.7 | +31.89% | **WIN** | 0.008 | disjoint | -11.4% | -13.6% |
| bytecode_vm | 809.8 | 839.5 | +3.67% | ~ | 0.310 | overlap | -4.9% | -12.1% |
| bf_interp | 1499.0 | 1256.9 | -16.15% | **REG** | 0.008 | disjoint | +22.7% | -2.7% |
| lisp_eval | 928.7 | 1021.5 | +9.99% | **WIN** | 0.008 | disjoint | -29.6% | -42.3% |
| fft_radix2 | 1604.5 | 1502.6 | -6.35% | **REG** | 0.008 | disjoint | +8.2% | -6.6% |
| gemm_lu | 609.4 | 647.9 | +6.32% | **WIN** | 0.016 | disjoint | -14.4% | -9.9% |
| raytrace | 901.0 | 798.6 | -11.37% | ~ | 0.690 | overlap | +11.5% | -2.7% |
| nbody_mandel | 950.7 | 815.4 | -14.23% | ~ | 0.032 | disjoint | +17.0% | -4.3% |
| img_conv_simd | 1296.8 | 1222.6 | -5.72% | ~ | 0.151 | disjoint | -3.3% | -21.3% |
| q8_matmul | 778.8 | 1028.6 | +32.07% | **WIN** | 0.016 | disjoint | -33.3% | -7.3% |
| mem_scan_simd | 3099.3 | 2382.0 | -23.14% | **REG** | 0.008 | disjoint | +35.2% | -0.4% |
| code_footprint | 664.3 | 524.7 | -21.01% | **REG** | 0.008 | disjoint | +24.9% | -2.2% |
| page_straddle | 1032.0 | 3658.4 | +254.50% | **WIN** | 0.008 | disjoint | -29.8% | -46.4% |
| smc_icache | 628.6 | 514.2 | -18.20% | **REG** | 0.008 | disjoint | +22.6% | +3.1% |
| bitfield_w32_o0 | 1970.0 | 1469.8 | -25.39% | **REG** | 0.008 | disjoint | +36.8% | +0.2% |
| bitfield_w32_o2 | 1973.6 | 1447.7 | -26.65% | **REG** | 0.008 | disjoint | +38.0% | -1.5% |
| protocol_fsm | 1026.6 | 848.4 | -17.36% | **REG** | 0.008 | disjoint | +26.5% | -3.1% |
| cpp_stl_eh | 463.2 | 412.0 | -11.05% | **REG** | 0.008 | disjoint | +11.4% | -5.4% |
| zig_std_vec | 542.5 | 487.3 | -10.18% | **REG** | 0.008 | disjoint | +9.3% | -5.6% |
| e2e_sqlite | 434.7 | 428.8 | -1.36% | ~ | 0.690 | overlap | +0.2% | -12.4% |
| e2e_quickjs | 483.2 | 493.1 | +2.05% | ~ | 0.548 | overlap | -0.2% | -7.4% |
| e2e_zstd | 995.0 | 941.0 | -5.43% | ~ | 0.151 | disjoint | +3.5% | -4.0% |
| e2e_compiler_vm | 1428.5 | 1353.2 | -5.27% | ~ | 0.310 | overlap | +12.0% | -21.3% |
| e2e_http_crypto_pipeline | 1811.7 | 1742.6 | -3.81% | ~ | 0.222 | disjoint | +7.3% | -7.1% |
| e2e_graphics_png | 1794.6 | 1618.2 | -9.83% | ~ | 0.310 | disjoint | +14.4% | -3.3% |
| e2e_kv_engine | 1475.3 | 1445.8 | -2.00% | ~ | 0.222 | overlap | +5.3% | -7.3% |
| e2e_transformer | 1198.7 | 1217.6 | +1.58% | ~ | 0.841 | overlap | -3.2% | -0.4% |
| e2e_chess | 1503.4 | 1500.8 | -0.17% | ~ | 0.690 | overlap | -6.1% | -20.0% |
| core/sieve+fib | 3105.3 | 2570.6 | -17.22% | **REG** | 0.016 | disjoint | +38.8% | -4.3% |
| core/kbench-mem | 3996.7 | 2999.2 | -24.96% | **REG** | 0.008 | disjoint | +49.1% | +11.8% |
| core/kbench-fib | 2679.8 | 2121.5 | -20.83% | **REG** | 0.008 | disjoint | +32.6% | +2.0% |
| core/kbench-fp | 1647.6 | 1534.8 | -6.85% | ~ | 0.095 | disjoint | -12.3% | -21.4% |
| core/kbench-sha | 5581.0 | 4541.6 | -18.62% | **REG** | 0.016 | disjoint | -10.2% | -38.9% |
| core/kbench-interp | 3494.8 | 3170.0 | -9.29% | ~ | 0.008 | disjoint | +29.5% | -13.0% |

## Detailed Results: `wasmtime-aot-warm`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 1106.9 | 1130.7 | +2.15% | **WIN** | 0.008 | disjoint | - | -3.3% |
| regex_nfa | 3394.9 | 9929.2 | +192.47% | **WIN** | 0.008 | disjoint | - | -1.1% |
| utf8_base64 | 2817.9 | 2887.8 | +2.48% | ~ | 0.222 | overlap | - | -8.7% |
| lz77_codec | 2902.2 | 3201.0 | +10.30% | **WIN** | 0.008 | disjoint | - | -2.6% |
| huffman | 2509.6 | 2721.1 | +8.43% | **WIN** | 0.008 | disjoint | - | -4.1% |
| bwt_rle | 2410.0 | 2872.7 | +19.20% | **WIN** | 0.008 | disjoint | - | -4.5% |
| chacha_poly | 3671.5 | 3859.1 | +5.11% | ~ | 0.548 | overlap | - | -9.7% |
| blake2_sip | 3981.5 | 4382.0 | +10.06% | **WIN** | 0.008 | disjoint | - | -1.4% |
| bignum_rsa | 4058.1 | 4031.0 | -0.67% | ~ | 1.000 | overlap | - | +2.6% |
| sort_suite | 2086.3 | 2321.9 | +11.29% | **WIN** | 0.016 | disjoint | - | +11.4% |
| graph_dijkstra | 1340.5 | 1520.0 | +13.39% | **WIN** | 0.016 | disjoint | - | -7.0% |
| rbtree_hash | 1265.7 | 2005.7 | +58.47% | **WIN** | 0.008 | disjoint | - | -13.6% |
| bytecode_vm | 1190.2 | 1354.2 | +13.78% | **WIN** | 0.008 | disjoint | - | -12.1% |
| bf_interp | 2342.3 | 2445.3 | +4.40% | ~ | 0.690 | overlap | - | -2.7% |
| lisp_eval | 1388.0 | 1556.5 | +12.14% | **WIN** | 0.008 | disjoint | - | -42.3% |
| fft_radix2 | 2384.6 | 2417.2 | +1.37% | ~ | 0.548 | overlap | - | -6.6% |
| gemm_lu | 1297.6 | 1412.2 | +8.83% | ~ | 0.421 | disjoint | - | -9.9% |
| raytrace | 1701.3 | 1883.1 | +10.69% | **WIN** | 0.032 | disjoint | - | -2.7% |
| nbody_mandel | 1958.7 | 1961.7 | +0.15% | ~ | 1.000 | overlap | - | -4.3% |
| img_conv_simd | 2957.6 | 2733.1 | -7.59% | ~ | 0.151 | disjoint | - | -21.3% |
| q8_matmul | 2422.1 | 2578.2 | +6.44% | ~ | 0.056 | disjoint | - | -7.3% |
| mem_scan_simd | 4454.7 | 3970.7 | -10.86% | ~ | 0.056 | disjoint | - | -0.4% |
| code_footprint | 1077.7 | 1071.0 | -0.62% | ~ | 0.548 | overlap | - | -2.2% |
| page_straddle | 1247.6 | 6043.4 | +384.40% | **WIN** | 0.008 | disjoint | - | -46.4% |
| smc_icache | 1274.4 | 1035.7 | -18.73% | **REG** | 0.008 | disjoint | - | +3.1% |
| bitfield_w32_o0 | 2670.7 | 2234.1 | -16.35% | **REG** | 0.032 | disjoint | - | +0.2% |
| bitfield_w32_o2 | 2961.6 | 2419.1 | -18.32% | **REG** | 0.008 | disjoint | - | -1.5% |
| protocol_fsm | 1747.6 | 1837.8 | +5.16% | ~ | 0.841 | overlap | - | -3.1% |
| cpp_stl_eh | 992.1 | 963.5 | -2.88% | ~ | 1.000 | overlap | - | -5.4% |
| zig_std_vec | 1247.7 | 1185.9 | -4.95% | ~ | 0.548 | overlap | - | -5.6% |
| e2e_sqlite | 858.2 | 932.9 | +8.70% | ~ | 0.151 | disjoint | - | -12.4% |
| e2e_quickjs | 961.5 | 1009.7 | +5.01% | **WIN** | 0.032 | disjoint | - | -7.4% |
| e2e_zstd | 2199.8 | 2279.9 | +3.64% | ~ | 0.095 | disjoint | - | -4.0% |
| e2e_compiler_vm | 2287.1 | 2568.3 | +12.30% | **WIN** | 0.016 | disjoint | - | -21.3% |
| e2e_http_crypto_pipeline | 3004.5 | 3044.6 | +1.33% | ~ | 0.690 | overlap | - | -7.1% |
| e2e_graphics_png | 3019.6 | 3117.8 | +3.25% | ~ | 0.151 | overlap | - | -3.3% |
| e2e_kv_engine | 2293.4 | 2376.4 | +3.62% | ~ | 0.151 | disjoint | - | -7.3% |
| e2e_transformer | 2287.5 | 2487.6 | +8.75% | ~ | 0.690 | overlap | - | -0.4% |
| e2e_chess | 1975.5 | 1957.3 | -0.92% | ~ | 0.841 | overlap | - | -20.0% |
| core/sieve+fib | 4205.0 | 4349.5 | +3.44% | ~ | 0.690 | overlap | - | -4.3% |
| core/kbench-mem | 4957.2 | 3670.9 | -25.95% | **REG** | 0.008 | disjoint | - | +11.8% |
| core/kbench-fib | 4127.7 | 3263.7 | -20.93% | **REG** | 0.008 | disjoint | - | +2.0% |
| core/kbench-fp | 2331.5 | 2125.4 | -8.84% | ~ | 0.421 | overlap | - | -21.4% |
| core/kbench-sha | 7674.1 | 7289.9 | -5.01% | ~ | 0.690 | overlap | - | -38.9% |
| core/kbench-interp | 4166.8 | 4154.5 | -0.30% | ~ | 0.841 | overlap | - | -13.0% |

