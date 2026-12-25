# Benchmark A/B Comparison

- **Baseline**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v3.json` (152ffb279324, 2026-12-25T21:04:37.417Z)
- **Candidate**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v4.json` (1621f818c65f, 2026-12-25T21:45:17.740Z)
- **Significance criteria**: Mann-Whitney U `p <= 0.05` (or disjoint IQRs) AND `|delta| >= max(1.5%, 1.5 * max(CV%))`

## Backend Summary

| Backend | Geomean Speedup | Geomean Delta | WIN | REG | Noise (~) | Compile Time Delta | JIT Bytes Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native` | **0.974x** | **-2.62%** | 0 | 2 | 43 | - | - |
| `wasmtime-winch` | **1.025x** | **+2.51%** | 9 | 0 | 36 | -3.94% | -1.12% |
| `wasmtime-cranelift` | **1.047x** | **+4.69%** | 15 | 3 | 27 | +0.06% | +10.38% |
| `wasmtime-aot-cold` | **1.041x** | **+4.12%** | 17 | 3 | 25 | +0.59% | +10.30% |
| `wasmtime-aot-warm` | **1.070x** | **+6.97%** | 14 | 2 | 29 | - | +10.30% |

## Detailed Results: `native`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 593.1 | 595.4 | +0.39% | ~ | 0.421 | overlap | - | - |
| regex_nfa | 855.6 | 296.4 | -65.36% | **REG** | 0.008 | disjoint | - | - |
| utf8_base64 | 742.4 | 748.7 | +0.85% | ~ | 0.690 | overlap | - | - |
| lz77_codec | 714.4 | 730.8 | +2.30% | ~ | 1.000 | overlap | - | - |
| huffman | 549.0 | 546.8 | -0.40% | ~ | 0.548 | overlap | - | - |
| bwt_rle | 465.9 | 475.5 | +2.06% | ~ | 0.690 | overlap | - | - |
| chacha_poly | 667.5 | 670.2 | +0.40% | ~ | 0.841 | overlap | - | - |
| blake2_sip | 698.5 | 699.1 | +0.09% | ~ | 0.841 | overlap | - | - |
| bignum_rsa | 681.5 | 682.5 | +0.15% | ~ | 0.421 | disjoint | - | - |
| sort_suite | 713.7 | 712.7 | -0.14% | ~ | 0.841 | overlap | - | - |
| graph_dijkstra | 620.4 | 631.7 | +1.82% | ~ | 1.000 | overlap | - | - |
| rbtree_hash | 638.1 | 643.6 | +0.86% | ~ | 1.000 | overlap | - | - |
| bytecode_vm | 474.1 | 466.0 | -1.71% | ~ | 0.151 | disjoint | - | - |
| bf_interp | 748.4 | 609.2 | -18.60% | **REG** | 0.008 | disjoint | - | - |
| lisp_eval | 610.4 | 611.8 | +0.23% | ~ | 0.841 | overlap | - | - |
| fft_radix2 | 180.9 | 180.2 | -0.39% | ~ | 0.753 | overlap | - | - |
| gemm_lu | 130.6 | 130.4 | -0.15% | ~ | 0.690 | overlap | - | - |
| raytrace | 151.5 | 151.0 | -0.33% | ~ | 0.841 | overlap | - | - |
| nbody_mandel | 166.9 | 165.8 | -0.66% | ~ | 0.753 | overlap | - | - |
| img_conv_simd | 342.8 | 340.7 | -0.61% | ~ | 0.753 | overlap | - | - |
| q8_matmul | 142.9 | 142.6 | -0.21% | ~ | 1.000 | overlap | - | - |
| mem_scan_simd | 503.8 | 533.3 | +5.86% | ~ | 0.222 | overlap | - | - |
| code_footprint | 502.3 | 504.3 | +0.40% | ~ | 0.841 | overlap | - | - |
| page_straddle | 646.7 | 645.1 | -0.25% | ~ | 0.690 | overlap | - | - |
| smc_icache | 683.6 | 689.0 | +0.79% | ~ | 0.398 | overlap | - | - |
| bitfield_w32_o0 | 678.9 | 631.8 | -6.94% | ~ | 0.310 | overlap | - | - |
| bitfield_w32_o2 | 752.8 | 731.0 | -2.90% | ~ | 0.310 | disjoint | - | - |
| protocol_fsm | 674.3 | 682.2 | +1.17% | ~ | 0.095 | disjoint | - | - |
| cpp_stl_eh | 557.7 | 545.6 | -2.17% | ~ | 0.841 | overlap | - | - |
| zig_std_vec | 620.2 | 600.1 | -3.24% | ~ | 0.690 | overlap | - | - |
| e2e_sqlite | 431.3 | 431.0 | -0.07% | ~ | 0.841 | overlap | - | - |
| e2e_quickjs | 444.1 | 445.1 | +0.23% | ~ | 0.249 | overlap | - | - |
| e2e_zstd | 649.5 | 643.1 | -0.99% | ~ | 0.222 | disjoint | - | - |
| e2e_compiler_vm | 663.1 | 662.2 | -0.14% | ~ | 1.000 | overlap | - | - |
| e2e_http_crypto_pipeline | 783.3 | 781.1 | -0.28% | ~ | 0.841 | overlap | - | - |
| e2e_graphics_png | 279.6 | 286.9 | +2.61% | ~ | 0.548 | overlap | - | - |
| e2e_kv_engine | 755.5 | 761.2 | +0.75% | ~ | 0.421 | overlap | - | - |
| e2e_transformer | 168.5 | 169.1 | +0.36% | ~ | 1.000 | overlap | - | - |
| e2e_chess | 534.8 | 532.8 | -0.37% | ~ | 0.222 | overlap | - | - |
| core/sieve+fib | 964.9 | 976.5 | +1.20% | ~ | 0.548 | overlap | - | - |
| core/kbench-mem | 435.4 | 460.3 | +5.72% | ~ | 0.530 | overlap | - | - |
| core/kbench-fib | 483.8 | 482.3 | -0.31% | ~ | 1.000 | overlap | - | - |
| core/kbench-fp | 343.6 | 347.9 | +1.25% | ~ | 0.548 | overlap | - | - |
| core/kbench-sha | 690.9 | 689.4 | -0.22% | ~ | 1.000 | overlap | - | - |
| core/kbench-interp | 585.9 | 591.4 | +0.94% | ~ | 0.690 | overlap | - | - |

## Detailed Results: `wasmtime-winch`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 330.8 | 342.1 | +3.42% | **WIN** | 0.032 | disjoint | -5.5% | -1.1% |
| regex_nfa | 985.0 | 992.2 | +0.73% | ~ | 0.548 | overlap | -4.7% | -1.2% |
| utf8_base64 | 1228.5 | 1260.9 | +2.64% | ~ | 0.056 | disjoint | +1.8% | -0.9% |
| lz77_codec | 736.2 | 761.1 | +3.38% | ~ | 0.095 | overlap | -8.1% | -1.2% |
| huffman | 764.1 | 801.1 | +4.84% | ~ | 0.095 | overlap | -1.3% | -1.6% |
| bwt_rle | 634.3 | 643.2 | +1.40% | ~ | 0.690 | overlap | -4.6% | -1.4% |
| chacha_poly | 1391.8 | 1450.0 | +4.18% | ~ | 0.095 | disjoint | -1.3% | -1.5% |
| blake2_sip | 1439.5 | 1456.2 | +1.16% | ~ | 0.402 | overlap | -4.4% | -0.6% |
| bignum_rsa | 957.3 | 985.3 | +2.92% | ~ | 0.151 | disjoint | -2.3% | -0.5% |
| sort_suite | 752.7 | 780.3 | +3.67% | ~ | 0.222 | overlap | -3.1% | -2.0% |
| graph_dijkstra | 530.6 | 522.8 | -1.47% | ~ | 0.841 | overlap | -1.3% | -1.3% |
| rbtree_hash | 506.5 | 505.7 | -0.16% | ~ | 0.841 | overlap | -0.7% | -1.7% |
| bytecode_vm | 382.5 | 387.5 | +1.31% | ~ | 0.310 | overlap | -0.8% | -0.6% |
| bf_interp | 605.2 | 609.0 | +0.63% | ~ | 0.690 | overlap | -4.7% | -1.1% |
| lisp_eval | 345.0 | 352.8 | +2.26% | ~ | 0.310 | overlap | -1.9% | -1.2% |
| fft_radix2 | 327.7 | 356.2 | +8.70% | **WIN** | 0.016 | disjoint | -0.7% | -1.2% |
| gemm_lu | 201.6 | 215.8 | +7.04% | **WIN** | 0.008 | disjoint | +0.7% | -0.7% |
| raytrace | 248.1 | 261.0 | +5.20% | **WIN** | 0.016 | disjoint | +2.4% | +1.9% |
| nbody_mandel | 216.7 | 235.3 | +8.58% | **WIN** | 0.008 | disjoint | -4.7% | -1.4% |
| img_conv_simd | 989.7 | 1016.0 | +2.66% | ~ | 0.295 | disjoint | +0.5% | -0.4% |
| q8_matmul | 615.6 | 617.5 | +0.31% | ~ | 0.841 | overlap | -3.8% | +0.7% |
| mem_scan_simd | 1157.7 | 1316.5 | +13.72% | **WIN** | 0.008 | disjoint | -1.3% | -0.9% |
| code_footprint | 512.8 | 506.4 | -1.25% | ~ | 0.690 | overlap | -3.4% | -0.9% |
| page_straddle | 476.3 | 481.6 | +1.11% | ~ | 0.690 | overlap | +4.1% | -1.3% |
| smc_icache | 327.4 | 338.2 | +3.30% | ~ | 0.151 | disjoint | -5.2% | -0.4% |
| bitfield_w32_o0 | 931.9 | 915.2 | -1.79% | ~ | 0.690 | overlap | +5.1% | -0.7% |
| bitfield_w32_o2 | 1741.0 | 1782.1 | +2.36% | ~ | 0.690 | overlap | -3.9% | -0.7% |
| protocol_fsm | 456.7 | 470.9 | +3.11% | ~ | 0.421 | overlap | -0.2% | -1.0% |
| cpp_stl_eh | 324.7 | 330.4 | +1.76% | ~ | 0.421 | overlap | -6.9% | +0.7% |
| zig_std_vec | 444.3 | 441.2 | -0.70% | ~ | 0.841 | overlap | -4.5% | -1.3% |
| e2e_sqlite | 281.0 | 286.9 | +2.10% | **WIN** | 0.008 | disjoint | -2.6% | -0.3% |
| e2e_quickjs | 311.3 | 315.1 | +1.22% | ~ | 0.016 | disjoint | -4.7% | -0.9% |
| e2e_zstd | 738.8 | 761.7 | +3.10% | ~ | 0.310 | overlap | -5.3% | -4.3% |
| e2e_compiler_vm | 690.0 | 700.0 | +1.45% | ~ | 0.095 | disjoint | -7.0% | -0.7% |
| e2e_http_crypto_pipeline | 846.3 | 839.3 | -0.83% | ~ | 0.917 | overlap | -3.6% | -1.1% |
| e2e_graphics_png | 642.4 | 654.9 | +1.95% | ~ | 0.222 | overlap | -3.9% | -3.1% |
| e2e_kv_engine | 722.7 | 732.6 | +1.37% | ~ | 0.095 | disjoint | -3.0% | -0.8% |
| e2e_transformer | 481.3 | 485.1 | +0.79% | ~ | 0.421 | overlap | -4.8% | -1.2% |
| e2e_chess | 532.9 | 541.0 | +1.52% | **WIN** | 0.032 | disjoint | -4.6% | -1.1% |
| core/sieve+fib | 1315.5 | 1305.7 | -0.74% | ~ | 0.548 | overlap | -3.6% | -1.4% |
| core/kbench-mem | 1762.6 | 1831.3 | +3.90% | ~ | 0.142 | disjoint | -4.3% | -1.3% |
| core/kbench-fib | 1336.4 | 1352.4 | +1.20% | ~ | 0.008 | disjoint | -2.7% | -0.9% |
| core/kbench-fp | 330.2 | 368.1 | +11.48% | **WIN** | 0.008 | disjoint | -2.7% | -3.3% |
| core/kbench-sha | 2395.6 | 2400.5 | +0.20% | ~ | 0.841 | overlap | +1.0% | -0.8% |
| core/kbench-interp | 1230.4 | 1246.1 | +1.28% | ~ | 0.295 | overlap | +2.5% | -0.5% |

## Detailed Results: `wasmtime-cranelift`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 474.4 | 474.8 | +0.08% | ~ | 0.841 | overlap | +7.0% | +8.1% |
| regex_nfa | 2316.9 | 2264.5 | -2.26% | ~ | 0.421 | overlap | +8.6% | +43.2% |
| utf8_base64 | 1934.3 | 1940.6 | +0.33% | ~ | 0.841 | overlap | -6.1% | -0.9% |
| lz77_codec | 1543.3 | 1625.5 | +5.33% | ~ | 0.056 | disjoint | -5.2% | -1.0% |
| huffman | 1380.8 | 1439.7 | +4.27% | ~ | 0.310 | overlap | -5.3% | +0.1% |
| bwt_rle | 1279.9 | 1305.6 | +2.01% | ~ | 0.421 | overlap | -2.6% | +0.3% |
| chacha_poly | 2461.0 | 2568.8 | +4.38% | ~ | 0.151 | disjoint | -0.9% | +67.6% |
| blake2_sip | 2768.6 | 2810.8 | +1.52% | ~ | 0.095 | disjoint | +0.4% | +22.9% |
| bignum_rsa | 2895.6 | 2659.0 | -8.17% | ~ | 0.095 | disjoint | +7.6% | +20.2% |
| sort_suite | 1352.1 | 1274.7 | -5.72% | **REG** | 0.032 | disjoint | +9.6% | +10.3% |
| graph_dijkstra | 730.8 | 744.0 | +1.81% | ~ | 0.421 | overlap | +0.1% | +8.0% |
| rbtree_hash | 657.6 | 683.6 | +3.95% | ~ | 0.056 | disjoint | -7.4% | +2.7% |
| bytecode_vm | 726.8 | 683.1 | -6.01% | **REG** | 0.008 | disjoint | +12.1% | +12.8% |
| bf_interp | 1297.2 | 1359.4 | +4.79% | ~ | 0.310 | overlap | -5.5% | +2.6% |
| lisp_eval | 833.7 | 844.3 | +1.27% | ~ | 0.690 | overlap | +5.6% | +11.9% |
| fft_radix2 | 1165.6 | 1192.4 | +2.30% | ~ | 0.056 | disjoint | +15.2% | +45.3% |
| gemm_lu | 500.8 | 587.0 | +17.21% | **WIN** | 0.008 | disjoint | +9.2% | +27.7% |
| raytrace | 692.9 | 822.9 | +18.76% | **WIN** | 0.008 | disjoint | -13.4% | +9.7% |
| nbody_mandel | 785.3 | 855.9 | +8.99% | **WIN** | 0.008 | disjoint | +19.7% | +54.7% |
| img_conv_simd | 968.3 | 1243.5 | +28.42% | **WIN** | 0.008 | disjoint | -7.0% | +2.3% |
| q8_matmul | 530.4 | 637.2 | +20.14% | **WIN** | 0.008 | disjoint | -15.6% | +17.0% |
| mem_scan_simd | 2493.6 | 2993.6 | +20.05% | **WIN** | 0.008 | disjoint | +32.9% | +88.8% |
| code_footprint | 611.3 | 638.9 | +4.51% | ~ | 0.151 | disjoint | -4.7% | -0.5% |
| page_straddle | 1023.1 | 1019.7 | -0.33% | ~ | 0.841 | overlap | -1.7% | -1.1% |
| smc_icache | 604.0 | 630.5 | +4.39% | ~ | 0.056 | disjoint | -1.5% | -0.3% |
| bitfield_w32_o0 | 1897.5 | 1943.4 | +2.42% | ~ | 0.841 | overlap | +2.0% | -0.4% |
| bitfield_w32_o2 | 1815.5 | 1854.4 | +2.14% | ~ | 0.056 | disjoint | -4.8% | -0.5% |
| protocol_fsm | 927.0 | 1018.4 | +9.86% | **WIN** | 0.008 | disjoint | -10.6% | +1.3% |
| cpp_stl_eh | 395.3 | 441.6 | +11.71% | **WIN** | 0.012 | disjoint | -9.6% | -1.4% |
| zig_std_vec | 501.0 | 532.8 | +6.35% | ~ | 0.095 | overlap | -2.4% | -2.7% |
| e2e_sqlite | 413.3 | 419.6 | +1.52% | **WIN** | 0.047 | disjoint | +1.6% | +7.1% |
| e2e_quickjs | 460.2 | 470.7 | +2.28% | **WIN** | 0.032 | disjoint | -0.4% | +7.3% |
| e2e_zstd | 978.4 | 958.7 | -2.01% | **REG** | 0.008 | disjoint | +6.2% | +13.9% |
| e2e_compiler_vm | 1228.9 | 1298.8 | +5.69% | ~ | 0.151 | disjoint | -9.5% | +7.2% |
| e2e_http_crypto_pipeline | 1641.7 | 1677.0 | +2.15% | **WIN** | 0.008 | disjoint | +0.3% | +16.4% |
| e2e_graphics_png | 1454.8 | 1664.7 | +14.43% | **WIN** | 0.008 | disjoint | -11.5% | +18.3% |
| e2e_kv_engine | 1426.2 | 1433.4 | +0.50% | ~ | 0.548 | overlap | -3.3% | +0.0% |
| e2e_transformer | 870.1 | 1032.6 | +18.68% | **WIN** | 0.012 | disjoint | +9.0% | +28.3% |
| e2e_chess | 1400.7 | 1392.6 | -0.58% | ~ | 0.690 | overlap | +9.0% | +26.1% |
| core/sieve+fib | 3167.3 | 3173.8 | +0.21% | ~ | 0.690 | overlap | +2.8% | -1.0% |
| core/kbench-mem | 4396.5 | 4387.1 | -0.21% | ~ | 0.690 | overlap | +1.5% | -1.2% |
| core/kbench-fib | 2629.2 | 2838.5 | +7.96% | ~ | 0.151 | disjoint | -6.2% | -0.8% |
| core/kbench-fp | 1175.4 | 1228.8 | +4.54% | **WIN** | 0.016 | disjoint | +12.6% | +20.2% |
| core/kbench-sha | 5387.0 | 5423.2 | +0.67% | ~ | 1.000 | overlap | -1.4% | -0.6% |
| core/kbench-interp | 3497.7 | 3580.9 | +2.38% | **WIN** | 0.032 | disjoint | -6.0% | -0.5% |

## Detailed Results: `wasmtime-aot-cold`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 478.5 | 466.4 | -2.53% | ~ | 0.421 | disjoint | +10.1% | +8.1% |
| regex_nfa | 2272.1 | 2120.9 | -6.65% | ~ | 0.056 | disjoint | +8.8% | +43.2% |
| utf8_base64 | 1940.2 | 1923.1 | -0.88% | ~ | 0.841 | overlap | -6.2% | -0.9% |
| lz77_codec | 1593.3 | 1634.1 | +2.56% | ~ | 0.310 | overlap | -4.7% | -1.0% |
| huffman | 1421.7 | 1431.9 | +0.72% | ~ | 0.690 | overlap | -1.7% | +0.2% |
| bwt_rle | 1232.4 | 1247.8 | +1.25% | ~ | 0.841 | overlap | -1.8% | +0.3% |
| chacha_poly | 2453.9 | 2491.5 | +1.53% | ~ | 0.310 | disjoint | +4.3% | +67.7% |
| blake2_sip | 2762.1 | 2731.6 | -1.10% | ~ | 0.421 | overlap | +2.0% | +22.9% |
| bignum_rsa | 2829.3 | 2786.1 | -1.53% | ~ | 0.151 | disjoint | +0.0% | +20.2% |
| sort_suite | 1332.7 | 1286.8 | -3.44% | **REG** | 0.032 | disjoint | +8.1% | +10.3% |
| graph_dijkstra | 716.5 | 716.0 | -0.07% | ~ | 1.000 | overlap | -1.8% | +8.0% |
| rbtree_hash | 659.8 | 674.1 | +2.17% | ~ | 0.151 | disjoint | -5.5% | +2.7% |
| bytecode_vm | 730.2 | 676.4 | -7.37% | **REG** | 0.008 | disjoint | +11.3% | +12.8% |
| bf_interp | 1320.0 | 1323.1 | +0.23% | ~ | 1.000 | overlap | +0.6% | +2.6% |
| lisp_eval | 825.1 | 894.0 | +8.35% | **WIN** | 0.032 | disjoint | -3.7% | +11.9% |
| fft_radix2 | 1152.6 | 1232.1 | +6.90% | **WIN** | 0.008 | disjoint | +10.6% | +45.4% |
| gemm_lu | 507.0 | 561.0 | +10.65% | **WIN** | 0.008 | disjoint | +17.9% | +27.7% |
| raytrace | 693.3 | 784.7 | +13.18% | **WIN** | 0.008 | disjoint | -8.4% | +9.7% |
| nbody_mandel | 764.1 | 849.0 | +11.11% | **WIN** | 0.008 | disjoint | +15.5% | +54.6% |
| img_conv_simd | 971.1 | 1218.8 | +25.51% | **WIN** | 0.012 | disjoint | -6.5% | +2.2% |
| q8_matmul | 542.0 | 652.9 | +20.46% | **WIN** | 0.008 | disjoint | -14.8% | +17.2% |
| mem_scan_simd | 2509.0 | 3060.3 | +21.97% | **WIN** | 0.008 | disjoint | +28.9% | +88.3% |
| code_footprint | 626.4 | 625.9 | -0.08% | ~ | 0.841 | overlap | +1.6% | -0.5% |
| page_straddle | 1031.0 | 1056.1 | +2.43% | ~ | 0.151 | overlap | -2.8% | -1.1% |
| smc_icache | 596.3 | 613.6 | +2.90% | ~ | 0.548 | overlap | -3.7% | -0.3% |
| bitfield_w32_o0 | 1853.6 | 1866.7 | +0.71% | ~ | 1.000 | overlap | -0.6% | -0.4% |
| bitfield_w32_o2 | 1704.3 | 1780.2 | +4.45% | ~ | 0.421 | overlap | -4.0% | -0.5% |
| protocol_fsm | 924.3 | 982.3 | +6.28% | **WIN** | 0.008 | disjoint | -8.9% | +1.3% |
| cpp_stl_eh | 389.9 | 435.2 | +11.62% | **WIN** | 0.008 | disjoint | -8.7% | -3.4% |
| zig_std_vec | 505.8 | 515.5 | +1.92% | ~ | 0.222 | disjoint | +4.0% | -2.7% |
| e2e_sqlite | 407.9 | 415.4 | +1.84% | ~ | 0.094 | disjoint | +0.8% | +7.1% |
| e2e_quickjs | 456.2 | 471.4 | +3.33% | **WIN** | 0.016 | disjoint | -0.7% | +7.3% |
| e2e_zstd | 972.5 | 933.3 | -4.03% | **REG** | 0.008 | disjoint | +6.5% | +13.9% |
| e2e_compiler_vm | 1264.7 | 1306.3 | +3.29% | ~ | 0.095 | disjoint | -5.6% | +7.3% |
| e2e_http_crypto_pipeline | 1618.8 | 1650.2 | +1.94% | **WIN** | 0.032 | disjoint | -0.1% | +16.4% |
| e2e_graphics_png | 1436.3 | 1648.4 | +14.77% | **WIN** | 0.008 | disjoint | -9.8% | +18.3% |
| e2e_kv_engine | 1413.9 | 1477.5 | +4.50% | **WIN** | 0.008 | disjoint | -7.6% | +0.0% |
| e2e_transformer | 884.0 | 1022.6 | +15.68% | **WIN** | 0.008 | disjoint | +11.3% | +28.3% |
| e2e_chess | 1402.0 | 1376.3 | -1.83% | ~ | 0.222 | disjoint | +10.6% | +26.1% |
| core/sieve+fib | 3015.4 | 3079.7 | +2.13% | ~ | 0.421 | overlap | -3.3% | -1.0% |
| core/kbench-mem | 4071.5 | 4282.3 | +5.18% | ~ | 0.421 | overlap | -3.8% | -1.2% |
| core/kbench-fib | 2768.6 | 2747.5 | -0.76% | ~ | 0.841 | overlap | -1.5% | -0.8% |
| core/kbench-fp | 1192.0 | 1274.7 | +6.94% | **WIN** | 0.032 | disjoint | +10.1% | +20.3% |
| core/kbench-sha | 5287.1 | 5402.6 | +2.18% | ~ | 0.151 | disjoint | -3.1% | -0.6% |
| core/kbench-interp | 3456.7 | 3714.7 | +7.46% | **WIN** | 0.008 | disjoint | -3.7% | -0.5% |

## Detailed Results: `wasmtime-aot-warm`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 1036.5 | 1101.9 | +6.31% | ~ | 0.095 | disjoint | - | +8.1% |
| regex_nfa | 3584.4 | 3394.9 | -5.29% | ~ | 0.690 | overlap | - | +43.2% |
| utf8_base64 | 2713.4 | 2615.0 | -3.63% | **REG** | 0.016 | disjoint | - | -0.9% |
| lz77_codec | 2850.9 | 2916.3 | +2.29% | ~ | 0.421 | overlap | - | -1.0% |
| huffman | 2451.7 | 2544.8 | +3.80% | ~ | 0.095 | disjoint | - | +0.2% |
| bwt_rle | 2325.0 | 2397.4 | +3.11% | ~ | 0.421 | overlap | - | +0.3% |
| chacha_poly | 3466.7 | 3779.4 | +9.02% | **WIN** | 0.008 | disjoint | - | +67.7% |
| blake2_sip | 3985.9 | 3991.1 | +0.13% | ~ | 0.841 | overlap | - | +22.9% |
| bignum_rsa | 4175.1 | 4054.6 | -2.89% | ~ | 0.421 | disjoint | - | +20.2% |
| sort_suite | 2102.7 | 2068.2 | -1.64% | ~ | 0.056 | disjoint | - | +10.3% |
| graph_dijkstra | 1306.1 | 1276.3 | -2.28% | ~ | 0.690 | overlap | - | +8.0% |
| rbtree_hash | 1246.4 | 1240.0 | -0.51% | ~ | 1.000 | overlap | - | +2.7% |
| bytecode_vm | 1116.8 | 1075.9 | -3.66% | ~ | 0.222 | disjoint | - | +12.8% |
| bf_interp | 2067.8 | 2044.3 | -1.14% | ~ | 0.548 | overlap | - | +2.6% |
| lisp_eval | 1356.3 | 1340.9 | -1.14% | ~ | 1.000 | overlap | - | +11.9% |
| fft_radix2 | 1514.0 | 1642.5 | +8.49% | ~ | 0.056 | disjoint | - | +45.4% |
| gemm_lu | 833.4 | 1209.0 | +45.07% | **WIN** | 0.008 | disjoint | - | +27.7% |
| raytrace | 1249.0 | 1493.4 | +19.57% | **WIN** | 0.008 | disjoint | - | +9.7% |
| nbody_mandel | 1344.6 | 1684.9 | +25.31% | **WIN** | 0.008 | disjoint | - | +54.6% |
| img_conv_simd | 1876.8 | 3013.0 | +60.54% | **WIN** | 0.008 | disjoint | - | +2.2% |
| q8_matmul | 1550.3 | 1993.5 | +28.59% | **WIN** | 0.008 | disjoint | - | +17.2% |
| mem_scan_simd | 3115.7 | 4276.9 | +37.27% | **WIN** | 0.008 | disjoint | - | +88.3% |
| code_footprint | 1118.9 | 1072.5 | -4.15% | **REG** | 0.008 | disjoint | - | -0.5% |
| page_straddle | 1237.8 | 1228.9 | -0.72% | ~ | 0.690 | overlap | - | -1.1% |
| smc_icache | 1223.7 | 1286.3 | +5.12% | ~ | 0.690 | overlap | - | -0.3% |
| bitfield_w32_o0 | 2552.0 | 2448.4 | -4.06% | ~ | 0.151 | overlap | - | -0.4% |
| bitfield_w32_o2 | 2837.3 | 2842.4 | +0.18% | ~ | 1.000 | overlap | - | -0.5% |
| protocol_fsm | 1625.6 | 1764.0 | +8.51% | **WIN** | 0.032 | disjoint | - | +1.3% |
| cpp_stl_eh | 842.5 | 969.6 | +15.09% | **WIN** | 0.008 | disjoint | - | -3.4% |
| zig_std_vec | 1105.5 | 1200.8 | +8.62% | **WIN** | 0.008 | disjoint | - | -2.7% |
| e2e_sqlite | 811.4 | 849.7 | +4.72% | **WIN** | 0.008 | disjoint | - | +7.1% |
| e2e_quickjs | 904.2 | 925.9 | +2.40% | ~ | 0.151 | disjoint | - | +7.3% |
| e2e_zstd | 2113.1 | 2079.5 | -1.59% | ~ | 0.690 | overlap | - | +13.9% |
| e2e_compiler_vm | 2123.1 | 2151.7 | +1.35% | ~ | 0.222 | disjoint | - | +7.3% |
| e2e_http_crypto_pipeline | 2716.6 | 2867.8 | +5.57% | ~ | 0.095 | disjoint | - | +16.4% |
| e2e_graphics_png | 2546.5 | 2924.0 | +14.82% | **WIN** | 0.008 | disjoint | - | +18.3% |
| e2e_kv_engine | 2172.0 | 2193.2 | +0.98% | ~ | 0.841 | overlap | - | +0.0% |
| e2e_transformer | 1358.8 | 1895.9 | +39.53% | **WIN** | 0.008 | disjoint | - | +28.3% |
| e2e_chess | 1785.8 | 1817.2 | +1.76% | ~ | 0.151 | overlap | - | +26.1% |
| core/sieve+fib | 4162.0 | 4068.8 | -2.24% | ~ | 0.690 | overlap | - | -1.0% |
| core/kbench-mem | 5196.4 | 5206.5 | +0.19% | ~ | 0.841 | overlap | - | -1.2% |
| core/kbench-fib | 4403.6 | 4326.1 | -1.76% | ~ | 0.690 | overlap | - | -0.8% |
| core/kbench-fp | 1825.1 | 2099.3 | +15.02% | **WIN** | 0.008 | disjoint | - | +20.3% |
| core/kbench-sha | 7423.1 | 7683.3 | +3.51% | ~ | 0.222 | overlap | - | -0.6% |
| core/kbench-interp | 3931.3 | 4328.3 | +10.10% | ~ | 0.151 | disjoint | - | -0.5% |

