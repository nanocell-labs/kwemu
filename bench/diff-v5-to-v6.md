# Benchmark A/B Comparison

- **Baseline**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v5.json` (8b2464adc145, 2026-12-25T22:26:00.725Z)
- **Candidate**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v6.json` (0a57335a28f5, 2026-12-25T23:10:17.338Z)
- **Significance criteria**: Mann-Whitney U `p <= 0.05` (or disjoint IQRs) AND `|delta| >= max(1.5%, 1.5 * max(CV%))`

## Backend Summary

| Backend | Geomean Speedup | Geomean Delta | WIN | REG | Noise (~) | Compile Time Delta | JIT Bytes Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native` | **0.993x** | **-0.71%** | 0 | 1 | 44 | - | - |
| `wasmtime-winch` | **1.003x** | **+0.32%** | 3 | 0 | 42 | +0.80% | -0.38% |
| `wasmtime-cranelift` | **1.034x** | **+3.41%** | 20 | 2 | 23 | -4.48% | -0.78% |
| `wasmtime-aot-cold` | **1.042x** | **+4.21%** | 17 | 0 | 28 | -5.01% | -0.81% |
| `wasmtime-aot-warm` | **1.035x** | **+3.49%** | 13 | 0 | 32 | - | -0.81% |

## Detailed Results: `native`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 634.6 | 640.3 | +0.90% | ~ | 0.841 | overlap | - | - |
| regex_nfa | 887.6 | 867.5 | -2.26% | ~ | 0.222 | overlap | - | - |
| utf8_base64 | 766.3 | 741.6 | -3.22% | **REG** | 0.032 | disjoint | - | - |
| lz77_codec | 746.9 | 714.1 | -4.39% | ~ | 0.151 | overlap | - | - |
| huffman | 707.5 | 694.9 | -1.78% | ~ | 0.151 | disjoint | - | - |
| bwt_rle | 671.9 | 677.6 | +0.85% | ~ | 1.000 | overlap | - | - |
| chacha_poly | 670.5 | 666.0 | -0.67% | ~ | 0.151 | overlap | - | - |
| blake2_sip | 701.3 | 686.5 | -2.11% | ~ | 0.095 | overlap | - | - |
| bignum_rsa | 676.4 | 660.5 | -2.35% | ~ | 0.421 | disjoint | - | - |
| sort_suite | 710.9 | 694.2 | -2.35% | ~ | 0.056 | disjoint | - | - |
| graph_dijkstra | 629.6 | 618.6 | -1.75% | ~ | 0.548 | overlap | - | - |
| rbtree_hash | 645.4 | 631.5 | -2.15% | ~ | 0.310 | overlap | - | - |
| bytecode_vm | 472.9 | 464.3 | -1.82% | ~ | 0.151 | disjoint | - | - |
| bf_interp | 756.8 | 750.8 | -0.79% | ~ | 0.310 | overlap | - | - |
| lisp_eval | 607.8 | 611.4 | +0.59% | ~ | 0.753 | overlap | - | - |
| fft_radix2 | 179.4 | 176.4 | -1.67% | ~ | 0.841 | overlap | - | - |
| gemm_lu | 135.6 | 134.0 | -1.18% | ~ | 0.548 | overlap | - | - |
| raytrace | 148.8 | 148.6 | -0.13% | ~ | 1.000 | overlap | - | - |
| nbody_mandel | 168.4 | 160.5 | -4.69% | ~ | 0.222 | disjoint | - | - |
| img_conv_simd | 339.4 | 338.2 | -0.35% | ~ | 0.841 | overlap | - | - |
| q8_matmul | 141.3 | 140.5 | -0.57% | ~ | 0.841 | overlap | - | - |
| mem_scan_simd | 516.5 | 519.1 | +0.50% | ~ | 0.675 | overlap | - | - |
| code_footprint | 487.9 | 496.8 | +1.82% | ~ | 0.841 | overlap | - | - |
| page_straddle | 642.7 | 638.2 | -0.70% | ~ | 0.548 | overlap | - | - |
| smc_icache | 680.1 | 683.3 | +0.47% | ~ | 1.000 | overlap | - | - |
| bitfield_w32_o0 | 650.0 | 658.0 | +1.23% | ~ | 0.421 | overlap | - | - |
| bitfield_w32_o2 | 731.7 | 741.3 | +1.31% | ~ | 0.151 | disjoint | - | - |
| protocol_fsm | 677.3 | 665.8 | -1.70% | ~ | 0.421 | overlap | - | - |
| cpp_stl_eh | 556.6 | 549.6 | -1.26% | ~ | 0.841 | overlap | - | - |
| zig_std_vec | 606.4 | 609.8 | +0.56% | ~ | 0.421 | overlap | - | - |
| e2e_sqlite | 550.0 | 552.5 | +0.45% | ~ | 0.841 | overlap | - | - |
| e2e_quickjs | 502.8 | 502.3 | -0.10% | ~ | 1.000 | overlap | - | - |
| e2e_zstd | 743.1 | 751.7 | +1.16% | ~ | 0.548 | overlap | - | - |
| e2e_compiler_vm | 651.2 | 649.1 | -0.32% | ~ | 0.530 | overlap | - | - |
| e2e_http_crypto_pipeline | 775.6 | 775.7 | +0.01% | ~ | 1.000 | overlap | - | - |
| e2e_graphics_png | 278.7 | 282.6 | +1.40% | ~ | 0.548 | overlap | - | - |
| e2e_kv_engine | 759.4 | 759.9 | +0.07% | ~ | 1.000 | overlap | - | - |
| e2e_transformer | 169.5 | 167.4 | -1.24% | ~ | 0.310 | overlap | - | - |
| e2e_chess | 608.4 | 606.2 | -0.36% | ~ | 0.008 | disjoint | - | - |
| core/sieve+fib | 965.3 | 959.8 | -0.57% | ~ | 0.690 | overlap | - | - |
| core/kbench-mem | 913.8 | 988.6 | +8.19% | ~ | 0.151 | disjoint | - | - |
| core/kbench-fib | 775.9 | 731.0 | -5.79% | ~ | 0.095 | disjoint | - | - |
| core/kbench-fp | 346.5 | 341.7 | -1.39% | ~ | 0.600 | overlap | - | - |
| core/kbench-sha | 899.8 | 887.0 | -1.42% | ~ | 0.548 | overlap | - | - |
| core/kbench-interp | 582.0 | 574.0 | -1.37% | ~ | 0.421 | overlap | - | - |

## Detailed Results: `wasmtime-winch`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 343.2 | 349.6 | +1.86% | ~ | 0.222 | overlap | -0.9% | +2.1% |
| regex_nfa | 1037.2 | 1030.3 | -0.67% | ~ | 0.310 | overlap | +1.7% | -1.2% |
| utf8_base64 | 1284.5 | 1275.6 | -0.69% | ~ | 0.690 | overlap | +3.9% | -0.6% |
| lz77_codec | 763.1 | 754.2 | -1.17% | ~ | 0.548 | overlap | +5.4% | -0.2% |
| huffman | 813.3 | 816.3 | +0.37% | ~ | 1.000 | overlap | -0.8% | -0.4% |
| bwt_rle | 676.5 | 692.6 | +2.38% | ~ | 0.095 | disjoint | +0.9% | -0.4% |
| chacha_poly | 1441.2 | 1464.2 | +1.60% | ~ | 0.421 | overlap | +0.9% | -0.2% |
| blake2_sip | 1468.0 | 1462.5 | -0.37% | ~ | 0.841 | overlap | -4.1% | -0.6% |
| bignum_rsa | 971.6 | 1002.6 | +3.19% | ~ | 0.151 | disjoint | -4.6% | -0.7% |
| sort_suite | 811.3 | 827.7 | +2.02% | ~ | 0.310 | overlap | -0.2% | -0.5% |
| graph_dijkstra | 515.0 | 530.2 | +2.95% | ~ | 0.421 | overlap | -2.2% | -0.4% |
| rbtree_hash | 504.4 | 513.4 | +1.78% | ~ | 0.151 | disjoint | +0.1% | -0.1% |
| bytecode_vm | 379.9 | 390.2 | +2.71% | ~ | 0.222 | overlap | -3.5% | -1.1% |
| bf_interp | 606.0 | 644.1 | +6.29% | **WIN** | 0.016 | disjoint | -2.3% | -0.4% |
| lisp_eval | 349.4 | 346.9 | -0.72% | ~ | 0.690 | overlap | +2.3% | -0.2% |
| fft_radix2 | 360.9 | 366.4 | +1.52% | ~ | 0.841 | overlap | +1.2% | -0.3% |
| gemm_lu | 218.3 | 219.9 | +0.73% | ~ | 0.222 | disjoint | -3.4% | -1.0% |
| raytrace | 265.7 | 257.6 | -3.05% | ~ | 0.690 | overlap | +0.3% | -0.7% |
| nbody_mandel | 245.3 | 249.4 | +1.67% | ~ | 0.548 | overlap | +1.2% | -0.5% |
| img_conv_simd | 1013.3 | 1011.2 | -0.21% | ~ | 0.841 | overlap | -0.9% | -0.3% |
| q8_matmul | 617.3 | 616.0 | -0.21% | ~ | 0.690 | overlap | -3.0% | -1.7% |
| mem_scan_simd | 1329.2 | 1303.7 | -1.92% | ~ | 0.310 | overlap | +0.6% | -0.4% |
| code_footprint | 525.7 | 524.6 | -0.21% | ~ | 1.000 | overlap | -1.0% | -1.8% |
| page_straddle | 461.6 | 464.0 | +0.52% | ~ | 0.310 | overlap | +4.5% | -0.6% |
| smc_icache | 330.6 | 321.4 | -2.78% | ~ | 0.151 | disjoint | +2.6% | -0.9% |
| bitfield_w32_o0 | 929.1 | 936.2 | +0.76% | ~ | 0.222 | overlap | -1.0% | -1.1% |
| bitfield_w32_o2 | 1681.2 | 1619.7 | -3.66% | ~ | 0.841 | overlap | +10.0% | +0.8% |
| protocol_fsm | 450.5 | 458.3 | +1.73% | ~ | 0.421 | overlap | +0.6% | -0.4% |
| cpp_stl_eh | 329.0 | 319.5 | -2.89% | ~ | 0.421 | overlap | +4.8% | -0.3% |
| zig_std_vec | 442.2 | 434.1 | -1.83% | ~ | 0.310 | overlap | +5.2% | -0.4% |
| e2e_sqlite | 285.1 | 287.7 | +0.91% | ~ | 0.421 | overlap | +0.1% | +0.0% |
| e2e_quickjs | 314.9 | 319.8 | +1.56% | ~ | 0.421 | overlap | +0.9% | -0.2% |
| e2e_zstd | 757.8 | 760.7 | +0.38% | ~ | 0.600 | overlap | +2.0% | -0.3% |
| e2e_compiler_vm | 718.7 | 744.7 | +3.62% | **WIN** | 0.008 | disjoint | -2.6% | -0.5% |
| e2e_http_crypto_pipeline | 850.4 | 868.5 | +2.13% | **WIN** | 0.016 | disjoint | -0.2% | -0.5% |
| e2e_graphics_png | 701.9 | 702.6 | +0.10% | ~ | 1.000 | overlap | +0.3% | -1.9% |
| e2e_kv_engine | 723.3 | 742.6 | +2.67% | ~ | 0.222 | overlap | -2.0% | -0.4% |
| e2e_transformer | 491.6 | 501.1 | +1.93% | ~ | 0.310 | disjoint | -2.9% | -1.5% |
| e2e_chess | 549.2 | 556.5 | +1.33% | ~ | 0.008 | disjoint | +1.2% | -0.3% |
| core/sieve+fib | 1305.7 | 1281.9 | -1.82% | ~ | 0.690 | overlap | -6.5% | -0.6% |
| core/kbench-mem | 1729.6 | 1715.9 | -0.79% | ~ | 1.000 | overlap | -8.2% | -0.5% |
| core/kbench-fib | 1291.9 | 1250.8 | -3.18% | ~ | 0.421 | overlap | +5.5% | -2.8% |
| core/kbench-fp | 364.0 | 358.4 | -1.54% | ~ | 0.600 | overlap | -0.8% | -1.4% |
| core/kbench-sha | 2390.8 | 2341.9 | -2.05% | ~ | 1.000 | overlap | +8.1% | -1.3% |
| core/kbench-interp | 1255.1 | 1236.5 | -1.48% | ~ | 0.151 | overlap | +3.1% | -0.6% |

## Detailed Results: `wasmtime-cranelift`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 515.0 | 539.1 | +4.68% | **WIN** | 0.012 | disjoint | -4.4% | -0.7% |
| regex_nfa | 2385.1 | 2395.8 | +0.45% | ~ | 0.690 | overlap | -6.1% | -1.1% |
| utf8_base64 | 2011.5 | 2016.3 | +0.24% | ~ | 0.841 | overlap | -4.8% | -1.1% |
| lz77_codec | 1674.1 | 1677.6 | +0.21% | ~ | 0.690 | overlap | -1.5% | -0.6% |
| huffman | 1464.4 | 1470.6 | +0.42% | ~ | 0.310 | overlap | -3.8% | -0.6% |
| bwt_rle | 1330.3 | 1347.0 | +1.26% | ~ | 0.095 | overlap | -6.1% | -0.8% |
| chacha_poly | 2490.2 | 2596.4 | +4.26% | ~ | 0.151 | disjoint | -9.1% | -0.1% |
| blake2_sip | 2754.0 | 2773.8 | +0.72% | ~ | 0.548 | overlap | -2.8% | -0.4% |
| bignum_rsa | 2790.4 | 2910.6 | +4.31% | ~ | 0.548 | overlap | -10.6% | -2.4% |
| sort_suite | 1329.2 | 1362.2 | +2.48% | ~ | 0.151 | disjoint | -6.0% | -0.7% |
| graph_dijkstra | 747.8 | 783.5 | +4.77% | **WIN** | 0.008 | disjoint | -5.5% | -0.8% |
| rbtree_hash | 674.2 | 683.5 | +1.38% | ~ | 0.548 | overlap | -2.3% | -0.3% |
| bytecode_vm | 738.2 | 806.2 | +9.21% | **WIN** | 0.012 | disjoint | -4.2% | +1.6% |
| bf_interp | 1377.6 | 1453.4 | +5.50% | **WIN** | 0.032 | disjoint | -3.7% | -0.5% |
| lisp_eval | 885.6 | 919.9 | +3.87% | **WIN** | 0.032 | disjoint | -4.2% | -0.7% |
| fft_radix2 | 1276.1 | 1550.9 | +21.53% | **WIN** | 0.008 | disjoint | -5.8% | -0.1% |
| gemm_lu | 630.6 | 685.7 | +8.74% | **WIN** | 0.008 | disjoint | -10.2% | -1.7% |
| raytrace | 833.0 | 902.1 | +8.30% | **WIN** | 0.008 | disjoint | -2.9% | -0.2% |
| nbody_mandel | 891.3 | 910.8 | +2.19% | ~ | 0.056 | disjoint | -2.9% | -0.3% |
| img_conv_simd | 1233.6 | 1291.5 | +4.69% | **WIN** | 0.016 | disjoint | -8.3% | -0.3% |
| q8_matmul | 613.3 | 738.2 | +20.37% | **WIN** | 0.008 | disjoint | -15.5% | -9.6% |
| mem_scan_simd | 3116.3 | 3293.2 | +5.68% | ~ | 0.095 | disjoint | -9.1% | -0.8% |
| code_footprint | 631.4 | 660.9 | +4.67% | ~ | 0.056 | disjoint | -9.4% | -2.8% |
| page_straddle | 1047.8 | 1017.7 | -2.87% | ~ | 0.310 | overlap | +4.6% | -0.9% |
| smc_icache | 616.4 | 662.0 | +7.40% | **WIN** | 0.016 | disjoint | -12.3% | -0.8% |
| bitfield_w32_o0 | 1893.9 | 1946.3 | +2.77% | ~ | 0.690 | overlap | -5.2% | -1.5% |
| bitfield_w32_o2 | 1837.5 | 1623.2 | -11.66% | **REG** | 0.032 | disjoint | +9.2% | +0.5% |
| protocol_fsm | 966.9 | 959.0 | -0.82% | ~ | 0.690 | overlap | +1.2% | -1.0% |
| cpp_stl_eh | 445.3 | 454.5 | +2.07% | ~ | 0.690 | overlap | -2.3% | -0.6% |
| zig_std_vec | 504.5 | 500.1 | -0.87% | ~ | 0.841 | overlap | -3.6% | -0.6% |
| e2e_sqlite | 416.2 | 433.4 | +4.13% | **WIN** | 0.008 | disjoint | -3.6% | -1.0% |
| e2e_quickjs | 469.2 | 483.4 | +3.03% | **WIN** | 0.008 | disjoint | -3.9% | -0.6% |
| e2e_zstd | 972.4 | 996.3 | +2.46% | **WIN** | 0.016 | disjoint | -0.4% | -0.6% |
| e2e_compiler_vm | 1347.4 | 1394.4 | +3.49% | **WIN** | 0.016 | disjoint | -4.6% | -0.6% |
| e2e_http_crypto_pipeline | 1744.8 | 1778.9 | +1.95% | **WIN** | 0.008 | disjoint | -3.9% | -1.0% |
| e2e_graphics_png | 1684.2 | 1784.8 | +5.97% | **WIN** | 0.008 | disjoint | -5.5% | -0.6% |
| e2e_kv_engine | 1449.3 | 1510.4 | +4.22% | **WIN** | 0.032 | disjoint | -4.8% | -0.6% |
| e2e_transformer | 1059.3 | 1190.4 | +12.38% | **WIN** | 0.008 | disjoint | -6.7% | -1.0% |
| e2e_chess | 1477.2 | 1488.3 | +0.75% | ~ | 0.421 | overlap | -2.5% | -0.7% |
| core/sieve+fib | 3102.9 | 3215.7 | +3.64% | ~ | 0.310 | disjoint | -9.1% | -0.4% |
| core/kbench-mem | 4322.3 | 4001.5 | -7.42% | **REG** | 0.012 | disjoint | -0.2% | -0.5% |
| core/kbench-fib | 2748.3 | 2701.0 | -1.72% | ~ | 0.548 | overlap | -1.5% | -2.5% |
| core/kbench-fp | 1316.6 | 1416.7 | +7.60% | **WIN** | 0.016 | disjoint | -4.3% | -0.5% |
| core/kbench-sha | 5402.3 | 5561.9 | +2.95% | ~ | 0.056 | disjoint | -7.8% | -1.6% |
| core/kbench-interp | 3587.9 | 3609.4 | +0.60% | ~ | 0.841 | overlap | -2.0% | -0.5% |

## Detailed Results: `wasmtime-aot-cold`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 508.6 | 517.1 | +1.67% | **WIN** | 0.008 | disjoint | -2.4% | -0.7% |
| regex_nfa | 2354.7 | 2368.3 | +0.58% | ~ | 0.310 | overlap | -6.1% | -1.2% |
| utf8_base64 | 2047.1 | 1947.3 | -4.88% | ~ | 0.421 | overlap | +1.8% | -1.2% |
| lz77_codec | 1651.5 | 1686.3 | +2.11% | ~ | 0.222 | overlap | -2.9% | -0.6% |
| huffman | 1431.5 | 1452.3 | +1.45% | ~ | 0.310 | disjoint | -6.0% | -0.6% |
| bwt_rle | 1275.6 | 1325.7 | +3.93% | ~ | 0.548 | disjoint | -7.2% | -0.8% |
| chacha_poly | 2426.6 | 2505.5 | +3.25% | ~ | 0.421 | disjoint | -3.8% | -0.1% |
| blake2_sip | 2801.9 | 2784.1 | -0.64% | ~ | 0.841 | overlap | -4.0% | -0.4% |
| bignum_rsa | 2758.0 | 2886.3 | +4.65% | ~ | 0.310 | overlap | -5.2% | -2.5% |
| sort_suite | 1352.5 | 1404.7 | +3.86% | ~ | 0.690 | overlap | -8.1% | -0.7% |
| graph_dijkstra | 729.4 | 771.7 | +5.80% | **WIN** | 0.016 | disjoint | -6.2% | -0.8% |
| rbtree_hash | 671.9 | 679.4 | +1.12% | ~ | 0.028 | disjoint | -2.5% | -0.3% |
| bytecode_vm | 705.5 | 810.3 | +14.85% | **WIN** | 0.008 | disjoint | -5.6% | +1.5% |
| bf_interp | 1358.1 | 1437.3 | +5.83% | **WIN** | 0.008 | disjoint | -5.5% | -0.5% |
| lisp_eval | 890.2 | 937.2 | +5.28% | **WIN** | 0.008 | disjoint | -4.3% | -0.8% |
| fft_radix2 | 1244.5 | 1546.6 | +24.27% | **WIN** | 0.008 | disjoint | -9.4% | -0.1% |
| gemm_lu | 625.9 | 679.5 | +8.56% | **WIN** | 0.008 | disjoint | -9.6% | -1.7% |
| raytrace | 820.9 | 862.6 | +5.08% | ~ | 0.310 | disjoint | +2.6% | -0.2% |
| nbody_mandel | 899.1 | 919.6 | +2.28% | ~ | 0.095 | disjoint | -1.9% | -0.4% |
| img_conv_simd | 1225.5 | 1302.2 | +6.26% | **WIN** | 0.008 | disjoint | -10.1% | -0.3% |
| q8_matmul | 671.2 | 771.2 | +14.90% | **WIN** | 0.008 | disjoint | -10.6% | -9.7% |
| mem_scan_simd | 2956.6 | 3256.2 | +10.13% | ~ | 0.222 | overlap | -15.3% | -0.8% |
| code_footprint | 648.6 | 680.6 | +4.93% | **WIN** | 0.016 | disjoint | -8.4% | -2.9% |
| page_straddle | 1043.3 | 1033.2 | -0.97% | ~ | 0.548 | overlap | -2.2% | -0.9% |
| smc_icache | 609.4 | 636.8 | +4.50% | ~ | 0.421 | overlap | -11.8% | -0.8% |
| bitfield_w32_o0 | 1940.5 | 1842.1 | -5.07% | ~ | 0.690 | overlap | +1.4% | -1.5% |
| bitfield_w32_o2 | 1651.4 | 1689.6 | +2.31% | ~ | 0.548 | overlap | -3.3% | +0.5% |
| protocol_fsm | 955.3 | 1008.1 | +5.53% | **WIN** | 0.008 | disjoint | -2.1% | -1.0% |
| cpp_stl_eh | 449.0 | 465.4 | +3.65% | ~ | 0.142 | disjoint | -6.7% | -0.6% |
| zig_std_vec | 507.9 | 510.2 | +0.45% | ~ | 0.690 | overlap | -0.8% | -0.6% |
| e2e_sqlite | 413.6 | 430.3 | +4.04% | **WIN** | 0.008 | disjoint | -4.7% | -1.0% |
| e2e_quickjs | 466.0 | 486.2 | +4.33% | **WIN** | 0.008 | disjoint | -4.5% | -0.6% |
| e2e_zstd | 959.8 | 968.9 | +0.95% | ~ | 0.310 | disjoint | +0.7% | -0.6% |
| e2e_compiler_vm | 1320.4 | 1420.5 | +7.58% | **WIN** | 0.008 | disjoint | -8.9% | -0.6% |
| e2e_http_crypto_pipeline | 1727.9 | 1807.8 | +4.62% | **WIN** | 0.008 | disjoint | -6.4% | -1.0% |
| e2e_graphics_png | 1694.1 | 1721.6 | +1.62% | ~ | 0.008 | disjoint | -1.7% | -0.6% |
| e2e_kv_engine | 1421.2 | 1491.2 | +4.93% | ~ | 0.095 | overlap | -6.3% | -0.6% |
| e2e_transformer | 1048.4 | 1185.5 | +13.08% | **WIN** | 0.008 | disjoint | -7.4% | -1.0% |
| e2e_chess | 1430.9 | 1519.3 | +6.18% | ~ | 0.056 | disjoint | -5.6% | -0.7% |
| core/sieve+fib | 3044.4 | 3127.9 | +2.74% | ~ | 0.548 | overlap | -3.7% | -0.4% |
| core/kbench-mem | 3944.3 | 3931.6 | -0.32% | ~ | 0.421 | overlap | -6.9% | -0.5% |
| core/kbench-fib | 2574.5 | 2578.0 | +0.14% | ~ | 0.600 | overlap | -4.9% | -2.6% |
| core/kbench-fp | 1329.1 | 1423.1 | +7.07% | **WIN** | 0.016 | disjoint | -10.2% | -0.5% |
| core/kbench-sha | 5432.5 | 5491.6 | +1.09% | ~ | 0.008 | disjoint | -8.9% | -1.7% |
| core/kbench-interp | 3645.1 | 3686.1 | +1.12% | ~ | 0.310 | overlap | +3.2% | -0.6% |

## Detailed Results: `wasmtime-aot-warm`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 1072.4 | 1116.3 | +4.09% | ~ | 0.222 | disjoint | - | -0.7% |
| regex_nfa | 3572.5 | 3509.8 | -1.76% | ~ | 0.222 | overlap | - | -1.2% |
| utf8_base64 | 2794.9 | 2806.3 | +0.41% | ~ | 0.841 | overlap | - | -1.2% |
| lz77_codec | 2902.6 | 2903.9 | +0.04% | ~ | 0.841 | overlap | - | -0.6% |
| huffman | 2469.2 | 2494.9 | +1.04% | ~ | 0.421 | disjoint | - | -0.6% |
| bwt_rle | 2341.1 | 2339.2 | -0.08% | ~ | 0.690 | overlap | - | -0.8% |
| chacha_poly | 3625.9 | 3618.0 | -0.22% | ~ | 0.841 | overlap | - | -0.1% |
| blake2_sip | 4056.8 | 3968.2 | -2.18% | ~ | 0.421 | overlap | - | -0.4% |
| bignum_rsa | 4071.4 | 4079.9 | +0.21% | ~ | 0.841 | overlap | - | -2.5% |
| sort_suite | 2080.8 | 2093.1 | +0.59% | ~ | 0.841 | overlap | - | -0.7% |
| graph_dijkstra | 1277.7 | 1343.0 | +5.11% | **WIN** | 0.008 | disjoint | - | -0.8% |
| rbtree_hash | 1249.4 | 1265.8 | +1.31% | ~ | 0.690 | overlap | - | -0.3% |
| bytecode_vm | 1037.9 | 1196.7 | +15.30% | **WIN** | 0.008 | disjoint | - | +1.5% |
| bf_interp | 2148.6 | 2267.4 | +5.53% | ~ | 0.151 | disjoint | - | -0.5% |
| lisp_eval | 1349.7 | 1395.6 | +3.40% | ~ | 0.222 | disjoint | - | -0.8% |
| fft_radix2 | 1707.5 | 2303.4 | +34.90% | **WIN** | 0.008 | disjoint | - | -0.1% |
| gemm_lu | 1246.8 | 1329.1 | +6.60% | **WIN** | 0.008 | disjoint | - | -1.7% |
| raytrace | 1459.1 | 1605.4 | +10.03% | **WIN** | 0.008 | disjoint | - | -0.2% |
| nbody_mandel | 1864.5 | 1807.4 | -3.06% | ~ | 0.548 | overlap | - | -0.4% |
| img_conv_simd | 2892.6 | 2955.2 | +2.16% | ~ | 0.548 | overlap | - | -0.3% |
| q8_matmul | 1973.5 | 2416.9 | +22.47% | **WIN** | 0.008 | disjoint | - | -9.7% |
| mem_scan_simd | 4279.1 | 4448.1 | +3.95% | ~ | 0.548 | overlap | - | -0.8% |
| code_footprint | 1113.4 | 1110.3 | -0.28% | ~ | 1.000 | overlap | - | -2.9% |
| page_straddle | 1230.3 | 1213.6 | -1.36% | ~ | 0.690 | overlap | - | -0.9% |
| smc_icache | 1281.7 | 1235.9 | -3.57% | ~ | 0.841 | overlap | - | -0.8% |
| bitfield_w32_o0 | 2384.8 | 2608.9 | +9.40% | **WIN** | 0.016 | disjoint | - | -1.5% |
| bitfield_w32_o2 | 2811.8 | 2696.5 | -4.10% | ~ | 0.421 | overlap | - | +0.5% |
| protocol_fsm | 1686.9 | 1756.9 | +4.15% | **WIN** | 0.008 | disjoint | - | -1.0% |
| cpp_stl_eh | 958.3 | 992.7 | +3.59% | **WIN** | 0.008 | disjoint | - | -0.6% |
| zig_std_vec | 1163.5 | 1245.4 | +7.04% | **WIN** | 0.016 | disjoint | - | -0.6% |
| e2e_sqlite | 848.0 | 849.3 | +0.15% | ~ | 0.600 | overlap | - | -1.0% |
| e2e_quickjs | 927.6 | 950.4 | +2.46% | ~ | 0.056 | disjoint | - | -0.6% |
| e2e_zstd | 2168.4 | 2196.6 | +1.30% | ~ | 0.690 | overlap | - | -0.6% |
| e2e_compiler_vm | 2249.2 | 2296.0 | +2.08% | ~ | 0.421 | overlap | - | -0.6% |
| e2e_http_crypto_pipeline | 2857.8 | 2914.1 | +1.97% | ~ | 0.151 | disjoint | - | -1.0% |
| e2e_graphics_png | 2823.2 | 3020.2 | +6.98% | ~ | 0.095 | overlap | - | -0.6% |
| e2e_kv_engine | 2195.8 | 2302.8 | +4.87% | **WIN** | 0.016 | disjoint | - | -0.6% |
| e2e_transformer | 1945.3 | 2270.4 | +16.71% | **WIN** | 0.008 | disjoint | - | -1.0% |
| e2e_chess | 1899.6 | 1987.6 | +4.63% | ~ | 0.222 | disjoint | - | -0.7% |
| core/sieve+fib | 4177.5 | 4235.5 | +1.39% | ~ | 0.095 | disjoint | - | -0.4% |
| core/kbench-mem | 4863.5 | 4879.7 | +0.33% | ~ | 1.000 | overlap | - | -0.5% |
| core/kbench-fib | 4322.0 | 4132.0 | -4.40% | ~ | 0.095 | disjoint | - | -2.6% |
| core/kbench-fp | 2147.5 | 2274.9 | +5.93% | **WIN** | 0.016 | disjoint | - | -0.5% |
| core/kbench-sha | 7430.2 | 7218.3 | -2.85% | ~ | 0.690 | overlap | - | -1.7% |
| core/kbench-interp | 4116.9 | 4141.7 | +0.60% | ~ | 0.841 | overlap | - | -0.6% |

