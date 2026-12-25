# Benchmark A/B Comparison

- **Baseline**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v4.json` (1621f818c65f, 2026-12-25T21:45:17.740Z)
- **Candidate**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v5.json` (8b2464adc145, 2026-12-25T22:26:00.725Z)
- **Significance criteria**: Mann-Whitney U `p <= 0.05` (or disjoint IQRs) AND `|delta| >= max(1.5%, 1.5 * max(CV%))`

## Backend Summary

| Backend | Geomean Speedup | Geomean Delta | WIN | REG | Noise (~) | Compile Time Delta | JIT Bytes Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native` | **1.093x** | **+9.31%** | 13 | 0 | 32 | - | - |
| `wasmtime-winch` | **1.002x** | **+0.19%** | 3 | 0 | 42 | +0.32% | -3.51% |
| `wasmtime-cranelift` | **1.014x** | **+1.42%** | 10 | 2 | 33 | -3.03% | -7.27% |
| `wasmtime-aot-cold` | **1.013x** | **+1.31%** | 11 | 2 | 32 | -3.30% | -7.19% |
| `wasmtime-aot-warm` | **1.002x** | **+0.15%** | 6 | 0 | 39 | - | -7.19% |

## Detailed Results: `native`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 595.4 | 634.6 | +6.58% | **WIN** | 0.008 | disjoint | - | - |
| regex_nfa | 296.4 | 887.6 | +199.46% | **WIN** | 0.008 | disjoint | - | - |
| utf8_base64 | 748.7 | 766.3 | +2.35% | ~ | 0.222 | disjoint | - | - |
| lz77_codec | 730.8 | 746.9 | +2.20% | ~ | 0.548 | overlap | - | - |
| huffman | 546.8 | 707.5 | +29.39% | **WIN** | 0.008 | disjoint | - | - |
| bwt_rle | 475.5 | 671.9 | +41.30% | **WIN** | 0.008 | disjoint | - | - |
| chacha_poly | 670.2 | 670.5 | +0.04% | ~ | 1.000 | overlap | - | - |
| blake2_sip | 699.1 | 701.3 | +0.31% | ~ | 0.841 | overlap | - | - |
| bignum_rsa | 682.5 | 676.4 | -0.89% | ~ | 0.690 | overlap | - | - |
| sort_suite | 712.7 | 710.9 | -0.25% | ~ | 0.690 | overlap | - | - |
| graph_dijkstra | 631.7 | 629.6 | -0.33% | ~ | 1.000 | overlap | - | - |
| rbtree_hash | 643.6 | 645.4 | +0.28% | ~ | 0.690 | overlap | - | - |
| bytecode_vm | 466.0 | 472.9 | +1.48% | ~ | 0.421 | overlap | - | - |
| bf_interp | 609.2 | 756.8 | +24.23% | **WIN** | 0.008 | disjoint | - | - |
| lisp_eval | 611.8 | 607.8 | -0.65% | ~ | 1.000 | overlap | - | - |
| fft_radix2 | 180.2 | 179.4 | -0.44% | ~ | 1.000 | overlap | - | - |
| gemm_lu | 130.4 | 135.6 | +3.99% | **WIN** | 0.008 | disjoint | - | - |
| raytrace | 151.0 | 148.8 | -1.46% | ~ | 0.600 | overlap | - | - |
| nbody_mandel | 165.8 | 168.4 | +1.57% | ~ | 1.000 | overlap | - | - |
| img_conv_simd | 340.7 | 339.4 | -0.38% | ~ | 0.421 | overlap | - | - |
| q8_matmul | 142.6 | 141.3 | -0.91% | ~ | 0.548 | overlap | - | - |
| mem_scan_simd | 533.3 | 516.5 | -3.15% | ~ | 0.116 | overlap | - | - |
| code_footprint | 504.3 | 487.9 | -3.25% | ~ | 0.548 | overlap | - | - |
| page_straddle | 645.1 | 642.7 | -0.37% | ~ | 0.548 | disjoint | - | - |
| smc_icache | 689.0 | 680.1 | -1.29% | ~ | 0.548 | disjoint | - | - |
| bitfield_w32_o0 | 631.8 | 650.0 | +2.88% | ~ | 0.421 | overlap | - | - |
| bitfield_w32_o2 | 731.0 | 731.7 | +0.10% | ~ | 0.690 | overlap | - | - |
| protocol_fsm | 682.2 | 677.3 | -0.72% | ~ | 0.421 | overlap | - | - |
| cpp_stl_eh | 545.6 | 556.6 | +2.02% | ~ | 1.000 | overlap | - | - |
| zig_std_vec | 600.1 | 606.4 | +1.05% | ~ | 1.000 | overlap | - | - |
| e2e_sqlite | 431.0 | 550.0 | +27.61% | **WIN** | 0.008 | disjoint | - | - |
| e2e_quickjs | 445.1 | 502.8 | +12.96% | **WIN** | 0.008 | disjoint | - | - |
| e2e_zstd | 643.1 | 743.1 | +15.55% | **WIN** | 0.008 | disjoint | - | - |
| e2e_compiler_vm | 662.2 | 651.2 | -1.66% | ~ | 0.402 | disjoint | - | - |
| e2e_http_crypto_pipeline | 781.1 | 775.6 | -0.70% | ~ | 0.841 | overlap | - | - |
| e2e_graphics_png | 286.9 | 278.7 | -2.86% | ~ | 0.548 | overlap | - | - |
| e2e_kv_engine | 761.2 | 759.4 | -0.24% | ~ | 0.841 | overlap | - | - |
| e2e_transformer | 169.1 | 169.5 | +0.24% | ~ | 0.917 | overlap | - | - |
| e2e_chess | 532.8 | 608.4 | +14.19% | **WIN** | 0.008 | disjoint | - | - |
| core/sieve+fib | 976.5 | 965.3 | -1.15% | ~ | 0.841 | overlap | - | - |
| core/kbench-mem | 460.3 | 913.8 | +98.52% | **WIN** | 0.012 | disjoint | - | - |
| core/kbench-fib | 482.3 | 775.9 | +60.87% | **WIN** | 0.008 | disjoint | - | - |
| core/kbench-fp | 347.9 | 346.5 | -0.40% | ~ | 0.690 | overlap | - | - |
| core/kbench-sha | 689.4 | 899.8 | +30.52% | **WIN** | 0.008 | disjoint | - | - |
| core/kbench-interp | 591.4 | 582.0 | -1.59% | ~ | 0.222 | disjoint | - | - |

## Detailed Results: `wasmtime-winch`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 342.1 | 343.2 | +0.32% | ~ | 0.421 | overlap | +1.3% | -3.9% |
| regex_nfa | 992.2 | 1037.2 | +4.54% | ~ | 0.095 | disjoint | +3.0% | +0.9% |
| utf8_base64 | 1260.9 | 1284.5 | +1.87% | ~ | 0.222 | overlap | +0.2% | -2.2% |
| lz77_codec | 761.1 | 763.1 | +0.26% | ~ | 0.690 | overlap | +0.4% | -4.9% |
| huffman | 801.1 | 813.3 | +1.52% | ~ | 0.548 | overlap | -2.3% | -4.9% |
| bwt_rle | 643.2 | 676.5 | +5.18% | **WIN** | 0.032 | disjoint | +2.9% | -5.4% |
| chacha_poly | 1450.0 | 1441.2 | -0.61% | ~ | 0.690 | overlap | +1.6% | -4.1% |
| blake2_sip | 1456.2 | 1468.0 | +0.81% | ~ | 0.142 | overlap | +8.1% | -4.1% |
| bignum_rsa | 985.3 | 971.6 | -1.39% | ~ | 0.151 | disjoint | +5.8% | -0.1% |
| sort_suite | 780.3 | 811.3 | +3.97% | ~ | 0.056 | disjoint | -1.6% | -6.1% |
| graph_dijkstra | 522.8 | 515.0 | -1.49% | ~ | 0.548 | overlap | +2.5% | -4.0% |
| rbtree_hash | 505.7 | 504.4 | -0.26% | ~ | 1.000 | overlap | -0.4% | -2.1% |
| bytecode_vm | 387.5 | 379.9 | -1.96% | ~ | 0.841 | overlap | +2.7% | -3.9% |
| bf_interp | 609.0 | 606.0 | -0.49% | ~ | 0.841 | overlap | -4.2% | -14.2% |
| lisp_eval | 352.8 | 349.4 | -0.96% | ~ | 1.000 | overlap | -3.0% | -3.9% |
| fft_radix2 | 356.2 | 360.9 | +1.32% | ~ | 0.690 | overlap | -4.4% | -4.0% |
| gemm_lu | 215.8 | 218.3 | +1.16% | ~ | 1.000 | overlap | -1.0% | -1.4% |
| raytrace | 261.0 | 265.7 | +1.80% | ~ | 0.421 | overlap | +0.4% | -3.9% |
| nbody_mandel | 235.3 | 245.3 | +4.25% | ~ | 0.310 | overlap | -3.8% | -4.4% |
| img_conv_simd | 1016.0 | 1013.3 | -0.27% | ~ | 0.841 | overlap | -1.3% | -0.9% |
| q8_matmul | 617.5 | 617.3 | -0.03% | ~ | 1.000 | overlap | +5.1% | -0.8% |
| mem_scan_simd | 1316.5 | 1329.2 | +0.96% | ~ | 0.222 | disjoint | +1.7% | -0.6% |
| code_footprint | 506.4 | 525.7 | +3.81% | ~ | 0.095 | disjoint | +2.6% | -1.2% |
| page_straddle | 481.6 | 461.6 | -4.15% | ~ | 0.095 | overlap | -3.5% | -1.4% |
| smc_icache | 338.2 | 330.6 | -2.25% | ~ | 0.310 | disjoint | +2.4% | -0.0% |
| bitfield_w32_o0 | 915.2 | 929.1 | +1.52% | ~ | 0.690 | overlap | +0.1% | -0.7% |
| bitfield_w32_o2 | 1782.1 | 1681.2 | -5.66% | ~ | 0.222 | overlap | +3.4% | -0.1% |
| protocol_fsm | 470.9 | 450.5 | -4.33% | ~ | 0.690 | overlap | -0.3% | -2.1% |
| cpp_stl_eh | 330.4 | 329.0 | -0.42% | ~ | 1.000 | overlap | -0.2% | -3.8% |
| zig_std_vec | 441.2 | 442.2 | +0.23% | ~ | 1.000 | overlap | +1.1% | -3.4% |
| e2e_sqlite | 286.9 | 285.1 | -0.63% | ~ | 0.421 | overlap | -0.6% | -4.3% |
| e2e_quickjs | 315.1 | 314.9 | -0.06% | ~ | 0.600 | overlap | +0.3% | -3.2% |
| e2e_zstd | 761.7 | 757.8 | -0.51% | ~ | 0.690 | overlap | -0.1% | -1.0% |
| e2e_compiler_vm | 700.0 | 718.7 | +2.67% | ~ | 0.095 | overlap | -6.1% | -13.6% |
| e2e_http_crypto_pipeline | 839.3 | 850.4 | +1.32% | ~ | 1.000 | overlap | -2.4% | -3.7% |
| e2e_graphics_png | 654.9 | 701.9 | +7.18% | **WIN** | 0.008 | disjoint | +2.3% | +1.7% |
| e2e_kv_engine | 732.6 | 723.3 | -1.27% | ~ | 0.548 | overlap | -1.3% | -3.2% |
| e2e_transformer | 485.1 | 491.6 | +1.34% | ~ | 0.095 | disjoint | +1.6% | -2.2% |
| e2e_chess | 541.0 | 549.2 | +1.52% | **WIN** | 0.016 | disjoint | -6.8% | -10.3% |
| core/sieve+fib | 1305.7 | 1305.7 | +0.00% | ~ | 0.600 | overlap | +6.0% | -1.3% |
| core/kbench-mem | 1831.3 | 1729.6 | -5.55% | ~ | 0.094 | disjoint | +12.6% | -1.2% |
| core/kbench-fib | 1352.4 | 1291.9 | -4.47% | ~ | 0.151 | disjoint | +15.4% | -3.3% |
| core/kbench-fp | 368.1 | 364.0 | -1.11% | ~ | 0.917 | overlap | -3.8% | -4.8% |
| core/kbench-sha | 2400.5 | 2390.8 | -0.40% | ~ | 1.000 | overlap | -5.3% | -2.2% |
| core/kbench-interp | 1246.1 | 1255.1 | +0.72% | ~ | 0.548 | overlap | -1.2% | -7.3% |

## Detailed Results: `wasmtime-cranelift`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 474.8 | 515.0 | +8.47% | **WIN** | 0.012 | disjoint | -13.5% | -8.5% |
| regex_nfa | 2264.5 | 2385.1 | +5.33% | **WIN** | 0.008 | disjoint | -12.6% | -28.9% |
| utf8_base64 | 1940.6 | 2011.5 | +3.65% | **WIN** | 0.008 | disjoint | +1.6% | -2.0% |
| lz77_codec | 1625.5 | 1674.1 | +2.99% | ~ | 0.095 | disjoint | -4.7% | -4.3% |
| huffman | 1439.7 | 1464.4 | +1.72% | ~ | 0.222 | overlap | -2.5% | -4.7% |
| bwt_rle | 1305.6 | 1330.3 | +1.89% | ~ | 0.151 | disjoint | -0.6% | -5.8% |
| chacha_poly | 2568.8 | 2490.2 | -3.06% | ~ | 0.222 | disjoint | +1.7% | -9.1% |
| blake2_sip | 2810.8 | 2754.0 | -2.02% | ~ | 0.016 | disjoint | +1.6% | -6.0% |
| bignum_rsa | 2659.0 | 2790.4 | +4.94% | ~ | 0.151 | overlap | -0.9% | -17.3% |
| sort_suite | 1274.7 | 1329.2 | +4.28% | ~ | 0.151 | overlap | -8.8% | -11.4% |
| graph_dijkstra | 744.0 | 747.8 | +0.51% | ~ | 1.000 | overlap | -2.3% | -7.8% |
| rbtree_hash | 683.6 | 674.2 | -1.38% | ~ | 0.690 | overlap | +2.8% | -1.3% |
| bytecode_vm | 683.1 | 738.2 | +8.07% | **WIN** | 0.012 | disjoint | -17.3% | -16.7% |
| bf_interp | 1359.4 | 1377.6 | +1.34% | ~ | 0.008 | disjoint | +0.1% | -4.6% |
| lisp_eval | 844.3 | 885.6 | +4.89% | **WIN** | 0.008 | disjoint | -16.8% | -21.8% |
| fft_radix2 | 1192.4 | 1276.1 | +7.02% | ~ | 0.310 | overlap | -9.8% | -4.0% |
| gemm_lu | 587.0 | 630.6 | +7.43% | **WIN** | 0.008 | disjoint | -10.9% | -2.9% |
| raytrace | 822.9 | 833.0 | +1.23% | ~ | 0.151 | disjoint | -4.8% | -5.8% |
| nbody_mandel | 855.9 | 891.3 | +4.14% | ~ | 0.056 | disjoint | -7.5% | -3.5% |
| img_conv_simd | 1243.5 | 1233.6 | -0.80% | ~ | 0.548 | overlap | +1.0% | -2.2% |
| q8_matmul | 637.2 | 613.3 | -3.75% | ~ | 0.421 | overlap | +4.5% | -0.7% |
| mem_scan_simd | 2993.6 | 3116.3 | +4.10% | ~ | 0.310 | overlap | -9.0% | -20.3% |
| code_footprint | 638.9 | 631.4 | -1.17% | ~ | 0.690 | overlap | -0.8% | -1.1% |
| page_straddle | 1019.7 | 1047.8 | +2.76% | ~ | 0.222 | disjoint | -3.3% | -1.3% |
| smc_icache | 630.5 | 616.4 | -2.24% | ~ | 0.310 | overlap | +1.3% | +0.0% |
| bitfield_w32_o0 | 1943.4 | 1893.9 | -2.55% | ~ | 0.310 | overlap | -1.7% | -0.6% |
| bitfield_w32_o2 | 1854.4 | 1837.5 | -0.91% | ~ | 0.548 | overlap | +1.5% | -0.1% |
| protocol_fsm | 1018.4 | 966.9 | -5.06% | **REG** | 0.032 | disjoint | +6.6% | -3.8% |
| cpp_stl_eh | 441.6 | 445.3 | +0.84% | ~ | 0.841 | overlap | -3.8% | -7.1% |
| zig_std_vec | 532.8 | 504.5 | -5.31% | **REG** | 0.032 | disjoint | +11.7% | -1.0% |
| e2e_sqlite | 419.6 | 416.2 | -0.81% | ~ | 0.548 | overlap | -0.4% | -5.3% |
| e2e_quickjs | 470.7 | 469.2 | -0.32% | ~ | 1.000 | overlap | -0.1% | -4.6% |
| e2e_zstd | 958.7 | 972.4 | +1.43% | ~ | 0.056 | disjoint | -5.9% | -11.1% |
| e2e_compiler_vm | 1298.8 | 1347.4 | +3.74% | ~ | 0.310 | disjoint | +0.5% | -14.6% |
| e2e_http_crypto_pipeline | 1677.0 | 1744.8 | +4.04% | **WIN** | 0.008 | disjoint | -8.8% | -18.7% |
| e2e_graphics_png | 1664.7 | 1684.2 | +1.17% | ~ | 0.151 | disjoint | -5.9% | -8.2% |
| e2e_kv_engine | 1433.4 | 1449.3 | +1.11% | ~ | 0.421 | overlap | -0.6% | +1.1% |
| e2e_transformer | 1032.6 | 1059.3 | +2.59% | **WIN** | 0.016 | disjoint | -1.5% | -7.0% |
| e2e_chess | 1392.6 | 1477.2 | +6.07% | **WIN** | 0.008 | disjoint | -5.6% | -14.7% |
| core/sieve+fib | 3173.8 | 3102.9 | -2.23% | ~ | 1.000 | overlap | +1.4% | -1.1% |
| core/kbench-mem | 4387.1 | 4322.3 | -1.48% | ~ | 0.151 | disjoint | -3.3% | -1.1% |
| core/kbench-fib | 2838.5 | 2748.3 | -3.18% | ~ | 0.548 | overlap | +1.5% | -3.1% |
| core/kbench-fp | 1228.8 | 1316.6 | +7.15% | **WIN** | 0.032 | disjoint | -16.3% | -18.4% |
| core/kbench-sha | 5423.2 | 5402.3 | -0.39% | ~ | 0.841 | overlap | -2.0% | -2.4% |
| core/kbench-interp | 3580.9 | 3587.9 | +0.20% | ~ | 0.841 | overlap | -2.0% | -7.0% |

## Detailed Results: `wasmtime-aot-cold`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 466.4 | 508.6 | +9.05% | **WIN** | 0.008 | disjoint | -14.0% | -8.5% |
| regex_nfa | 2120.9 | 2354.7 | +11.02% | **WIN** | 0.008 | disjoint | -14.5% | -28.8% |
| utf8_base64 | 1923.1 | 2047.1 | +6.45% | **WIN** | 0.032 | disjoint | +0.8% | -2.0% |
| lz77_codec | 1634.1 | 1651.5 | +1.06% | ~ | 0.310 | disjoint | -2.5% | -4.3% |
| huffman | 1431.9 | 1431.5 | -0.03% | ~ | 1.000 | overlap | -0.2% | -4.7% |
| bwt_rle | 1247.8 | 1275.6 | +2.23% | ~ | 0.151 | disjoint | -1.5% | -5.8% |
| chacha_poly | 2491.5 | 2426.6 | -2.60% | ~ | 0.151 | disjoint | +0.5% | -9.1% |
| blake2_sip | 2731.6 | 2801.9 | +2.57% | ~ | 0.095 | overlap | -3.2% | -6.0% |
| bignum_rsa | 2786.1 | 2758.0 | -1.01% | ~ | 0.548 | overlap | +4.7% | -17.2% |
| sort_suite | 1286.8 | 1352.5 | +5.11% | **WIN** | 0.008 | disjoint | -9.3% | -11.4% |
| graph_dijkstra | 716.0 | 729.4 | +1.87% | ~ | 0.548 | overlap | -2.2% | -7.8% |
| rbtree_hash | 674.1 | 671.9 | -0.33% | ~ | 0.841 | overlap | +1.8% | -1.3% |
| bytecode_vm | 676.4 | 705.5 | +4.30% | **WIN** | 0.008 | disjoint | -14.8% | -16.7% |
| bf_interp | 1323.1 | 1358.1 | +2.65% | ~ | 0.548 | overlap | -2.1% | -4.6% |
| lisp_eval | 894.0 | 890.2 | -0.43% | ~ | 0.841 | overlap | -9.7% | -21.8% |
| fft_radix2 | 1232.1 | 1244.5 | +1.01% | ~ | 0.222 | overlap | -2.1% | -4.0% |
| gemm_lu | 561.0 | 625.9 | +11.57% | **WIN** | 0.008 | disjoint | -14.6% | -2.9% |
| raytrace | 784.7 | 820.9 | +4.61% | ~ | 0.310 | overlap | -9.7% | -5.7% |
| nbody_mandel | 849.0 | 899.1 | +5.90% | ~ | 0.095 | disjoint | -7.3% | -3.5% |
| img_conv_simd | 1218.8 | 1225.5 | +0.55% | ~ | 0.530 | overlap | +0.3% | -2.2% |
| q8_matmul | 652.9 | 671.2 | +2.80% | ~ | 0.056 | disjoint | -3.0% | -0.7% |
| mem_scan_simd | 3060.3 | 2956.6 | -3.39% | ~ | 0.690 | overlap | +0.8% | -20.2% |
| code_footprint | 625.9 | 648.6 | +3.63% | ~ | 0.690 | overlap | -6.2% | -1.1% |
| page_straddle | 1056.1 | 1043.3 | -1.21% | ~ | 0.690 | overlap | -1.5% | -1.3% |
| smc_icache | 613.6 | 609.4 | -0.68% | ~ | 0.841 | overlap | +1.1% | +0.0% |
| bitfield_w32_o0 | 1866.7 | 1940.5 | +3.95% | ~ | 0.690 | overlap | -2.6% | -0.6% |
| bitfield_w32_o2 | 1780.2 | 1651.4 | -7.24% | ~ | 0.548 | overlap | +5.7% | -0.1% |
| protocol_fsm | 982.3 | 955.3 | -2.75% | **REG** | 0.032 | disjoint | +4.5% | -3.8% |
| cpp_stl_eh | 435.2 | 449.0 | +3.17% | ~ | 0.834 | overlap | -3.9% | -5.2% |
| zig_std_vec | 515.5 | 507.9 | -1.47% | ~ | 0.310 | overlap | +1.0% | -1.0% |
| e2e_sqlite | 415.4 | 413.6 | -0.43% | ~ | 1.000 | overlap | -0.9% | -5.3% |
| e2e_quickjs | 471.4 | 466.0 | -1.15% | ~ | 0.151 | disjoint | -0.4% | -4.6% |
| e2e_zstd | 933.3 | 959.8 | +2.84% | **WIN** | 0.008 | disjoint | -5.5% | -11.1% |
| e2e_compiler_vm | 1306.3 | 1320.4 | +1.08% | ~ | 0.222 | disjoint | +3.4% | -14.5% |
| e2e_http_crypto_pipeline | 1650.2 | 1727.9 | +4.71% | **WIN** | 0.016 | disjoint | -9.6% | -18.7% |
| e2e_graphics_png | 1648.4 | 1694.1 | +2.77% | **WIN** | 0.008 | disjoint | -8.7% | -8.2% |
| e2e_kv_engine | 1477.5 | 1421.2 | -3.81% | ~ | 0.056 | disjoint | +5.0% | +1.1% |
| e2e_transformer | 1022.6 | 1048.4 | +2.52% | ~ | 0.548 | overlap | -1.4% | -7.0% |
| e2e_chess | 1376.3 | 1430.9 | +3.97% | **WIN** | 0.032 | disjoint | -4.5% | -14.6% |
| core/sieve+fib | 3079.7 | 3044.4 | -1.15% | ~ | 0.095 | disjoint | +1.9% | -1.1% |
| core/kbench-mem | 4282.3 | 3944.3 | -7.89% | ~ | 0.095 | disjoint | +4.1% | -1.1% |
| core/kbench-fib | 2747.5 | 2574.5 | -6.30% | ~ | 0.095 | disjoint | +4.9% | -3.1% |
| core/kbench-fp | 1274.7 | 1329.1 | +4.27% | **WIN** | 0.008 | disjoint | -12.5% | -18.5% |
| core/kbench-sha | 5402.6 | 5432.5 | +0.55% | ~ | 0.421 | disjoint | -0.9% | -2.3% |
| core/kbench-interp | 3714.7 | 3645.1 | -1.87% | **REG** | 0.008 | disjoint | -2.8% | -7.0% |

## Detailed Results: `wasmtime-aot-warm`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 1101.9 | 1072.4 | -2.68% | ~ | 0.548 | overlap | - | -8.5% |
| regex_nfa | 3394.9 | 3572.5 | +5.23% | **WIN** | 0.008 | disjoint | - | -28.8% |
| utf8_base64 | 2615.0 | 2794.9 | +6.88% | **WIN** | 0.008 | disjoint | - | -2.0% |
| lz77_codec | 2916.3 | 2902.6 | -0.47% | ~ | 0.548 | overlap | - | -4.3% |
| huffman | 2544.8 | 2469.2 | -2.97% | ~ | 0.310 | disjoint | - | -4.7% |
| bwt_rle | 2397.4 | 2341.1 | -2.35% | ~ | 0.690 | overlap | - | -5.8% |
| chacha_poly | 3779.4 | 3625.9 | -4.06% | ~ | 0.056 | disjoint | - | -9.1% |
| blake2_sip | 3991.1 | 4056.8 | +1.65% | ~ | 0.690 | overlap | - | -6.0% |
| bignum_rsa | 4054.6 | 4071.4 | +0.41% | ~ | 0.690 | overlap | - | -17.2% |
| sort_suite | 2068.2 | 2080.8 | +0.61% | ~ | 0.310 | overlap | - | -11.4% |
| graph_dijkstra | 1276.3 | 1277.7 | +0.11% | ~ | 1.000 | overlap | - | -7.8% |
| rbtree_hash | 1240.0 | 1249.4 | +0.76% | ~ | 1.000 | overlap | - | -1.3% |
| bytecode_vm | 1075.9 | 1037.9 | -3.53% | ~ | 0.690 | overlap | - | -16.7% |
| bf_interp | 2044.3 | 2148.6 | +5.10% | **WIN** | 0.032 | disjoint | - | -4.6% |
| lisp_eval | 1340.9 | 1349.7 | +0.66% | ~ | 1.000 | overlap | - | -21.8% |
| fft_radix2 | 1642.5 | 1707.5 | +3.96% | ~ | 0.310 | overlap | - | -4.0% |
| gemm_lu | 1209.0 | 1246.8 | +3.13% | ~ | 0.548 | overlap | - | -2.9% |
| raytrace | 1493.4 | 1459.1 | -2.30% | ~ | 0.841 | overlap | - | -5.7% |
| nbody_mandel | 1684.9 | 1864.5 | +10.66% | ~ | 0.310 | overlap | - | -3.5% |
| img_conv_simd | 3013.0 | 2892.6 | -4.00% | ~ | 0.690 | overlap | - | -2.2% |
| q8_matmul | 1993.5 | 1973.5 | -1.00% | ~ | 0.421 | disjoint | - | -0.7% |
| mem_scan_simd | 4276.9 | 4279.1 | +0.05% | ~ | 0.841 | overlap | - | -20.2% |
| code_footprint | 1072.5 | 1113.4 | +3.81% | **WIN** | 0.032 | disjoint | - | -1.1% |
| page_straddle | 1228.9 | 1230.3 | +0.11% | ~ | 1.000 | overlap | - | -1.3% |
| smc_icache | 1286.3 | 1281.7 | -0.36% | ~ | 0.548 | overlap | - | +0.0% |
| bitfield_w32_o0 | 2448.4 | 2384.8 | -2.60% | ~ | 0.548 | overlap | - | -0.6% |
| bitfield_w32_o2 | 2842.4 | 2811.8 | -1.08% | ~ | 0.841 | overlap | - | -0.1% |
| protocol_fsm | 1764.0 | 1686.9 | -4.37% | ~ | 0.151 | disjoint | - | -3.8% |
| cpp_stl_eh | 969.6 | 958.3 | -1.17% | ~ | 0.421 | overlap | - | -5.2% |
| zig_std_vec | 1200.8 | 1163.5 | -3.11% | ~ | 0.095 | disjoint | - | -1.0% |
| e2e_sqlite | 849.7 | 848.0 | -0.20% | ~ | 0.548 | overlap | - | -5.3% |
| e2e_quickjs | 925.9 | 927.6 | +0.18% | ~ | 0.841 | overlap | - | -4.6% |
| e2e_zstd | 2079.5 | 2168.4 | +4.28% | ~ | 0.151 | overlap | - | -11.1% |
| e2e_compiler_vm | 2151.7 | 2249.2 | +4.53% | **WIN** | 0.008 | disjoint | - | -14.5% |
| e2e_http_crypto_pipeline | 2867.8 | 2857.8 | -0.35% | ~ | 0.841 | overlap | - | -18.7% |
| e2e_graphics_png | 2924.0 | 2823.2 | -3.45% | ~ | 0.690 | overlap | - | -8.2% |
| e2e_kv_engine | 2193.2 | 2195.8 | +0.12% | ~ | 1.000 | overlap | - | +1.1% |
| e2e_transformer | 1895.9 | 1945.3 | +2.61% | **WIN** | 0.032 | disjoint | - | -7.0% |
| e2e_chess | 1817.2 | 1899.6 | +4.53% | ~ | 0.056 | disjoint | - | -14.6% |
| core/sieve+fib | 4068.8 | 4177.5 | +2.67% | ~ | 1.000 | overlap | - | -1.1% |
| core/kbench-mem | 5206.5 | 4863.5 | -6.59% | ~ | 0.151 | disjoint | - | -1.1% |
| core/kbench-fib | 4326.1 | 4322.0 | -0.09% | ~ | 0.421 | overlap | - | -3.1% |
| core/kbench-fp | 2099.3 | 2147.5 | +2.30% | ~ | 0.421 | disjoint | - | -18.5% |
| core/kbench-sha | 7683.3 | 7430.2 | -3.29% | ~ | 0.222 | overlap | - | -2.3% |
| core/kbench-interp | 4328.3 | 4116.9 | -4.88% | ~ | 0.310 | overlap | - | -7.0% |

