# Benchmark A/B Comparison

- **Baseline**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/baseline.json` (a7d989dfecf0, 2026-12-25T18:35:26.941Z)
- **Candidate**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v10.json` (4f1d831622c4, 2026-12-26T12:13:11.294Z)
- **Significance criteria**: Mann-Whitney U `p <= 0.05` (or disjoint IQRs) AND `|delta| >= max(1.5%, 1.5 * max(CV%))`

## Backend Summary

| Backend | Geomean Speedup | Geomean Delta | WIN | REG | Noise (~) | Compile Time Delta | JIT Bytes Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native` | **1.313x** | **+31.26%** | 33 | 0 | 12 | - | - |
| `wasmtime-winch` | **1.967x** | **+96.74%** | 44 | 1 | 0 | -12.15% | +0.20% |
| `wasmtime-cranelift` | **2.138x** | **+113.76%** | 42 | 1 | 2 | -45.91% | +8.75% |
| `wasmtime-aot-cold` | **2.193x** | **+119.31%** | 44 | 1 | 0 | -46.35% | +10.79% |
| `wasmtime-aot-warm` | **2.190x** | **+119.03%** | 42 | 0 | 3 | - | +10.79% |

## Detailed Results: `native`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 449.2 | 792.9 | +76.51% | **WIN** | 0.008 | disjoint | - | - |
| regex_nfa | 562.2 | 1047.6 | +86.34% | **WIN** | 0.008 | disjoint | - | - |
| utf8_base64 | 555.0 | 940.0 | +69.37% | **WIN** | 0.008 | disjoint | - | - |
| lz77_codec | 509.1 | 917.2 | +80.16% | **WIN** | 0.008 | disjoint | - | - |
| huffman | 513.0 | 841.3 | +64.00% | **WIN** | 0.008 | disjoint | - | - |
| bwt_rle | 477.0 | 754.0 | +58.07% | **WIN** | 0.008 | disjoint | - | - |
| chacha_poly | 448.9 | 784.2 | +74.69% | **WIN** | 0.008 | disjoint | - | - |
| blake2_sip | 481.2 | 800.2 | +66.29% | **WIN** | 0.008 | disjoint | - | - |
| bignum_rsa | 464.0 | 755.3 | +62.78% | **WIN** | 0.008 | disjoint | - | - |
| sort_suite | 531.9 | 849.8 | +59.77% | **WIN** | 0.008 | disjoint | - | - |
| graph_dijkstra | 482.3 | 731.4 | +51.65% | **WIN** | 0.008 | disjoint | - | - |
| rbtree_hash | 600.6 | 749.7 | +24.83% | **WIN** | 0.008 | disjoint | - | - |
| bytecode_vm | 454.4 | 513.1 | +12.92% | **WIN** | 0.008 | disjoint | - | - |
| bf_interp | 691.9 | 950.8 | +37.42% | **WIN** | 0.008 | disjoint | - | - |
| lisp_eval | 583.8 | 804.7 | +37.84% | **WIN** | 0.008 | disjoint | - | - |
| fft_radix2 | 153.6 | 232.5 | +51.37% | **WIN** | 0.008 | disjoint | - | - |
| gemm_lu | 128.9 | 253.4 | +96.59% | **WIN** | 0.008 | disjoint | - | - |
| raytrace | 133.2 | 174.0 | +30.63% | **WIN** | 0.008 | disjoint | - | - |
| nbody_mandel | 152.6 | 232.6 | +52.42% | **WIN** | 0.008 | disjoint | - | - |
| img_conv_simd | 290.5 | 309.1 | +6.40% | **WIN** | 0.032 | disjoint | - | - |
| q8_matmul | 127.9 | 159.3 | +24.55% | **WIN** | 0.008 | disjoint | - | - |
| mem_scan_simd | 423.0 | 503.9 | +19.13% | **WIN** | 0.008 | disjoint | - | - |
| code_footprint | 448.1 | 482.1 | +7.59% | ~ | 0.222 | overlap | - | - |
| page_straddle | 578.8 | 537.6 | -7.12% | ~ | 0.095 | disjoint | - | - |
| smc_icache | 574.5 | 593.7 | +3.34% | ~ | 0.690 | overlap | - | - |
| bitfield_w32_o0 | 600.0 | 610.4 | +1.73% | ~ | 0.548 | overlap | - | - |
| bitfield_w32_o2 | 600.7 | 668.4 | +11.27% | ~ | 0.222 | disjoint | - | - |
| protocol_fsm | 625.1 | 730.4 | +16.85% | ~ | 0.151 | disjoint | - | - |
| cpp_stl_eh | 520.3 | 541.2 | +4.02% | ~ | 0.548 | overlap | - | - |
| zig_std_vec | 548.8 | 498.1 | -9.24% | ~ | 0.095 | disjoint | - | - |
| e2e_sqlite | 541.7 | 603.2 | +11.35% | **WIN** | 0.008 | disjoint | - | - |
| e2e_quickjs | 480.9 | 555.7 | +15.55% | **WIN** | 0.008 | disjoint | - | - |
| e2e_zstd | 718.5 | 887.7 | +23.55% | **WIN** | 0.008 | disjoint | - | - |
| e2e_compiler_vm | 618.1 | 829.1 | +34.14% | **WIN** | 0.008 | disjoint | - | - |
| e2e_http_crypto_pipeline | 758.8 | 836.6 | +10.25% | ~ | 0.151 | disjoint | - | - |
| e2e_graphics_png | 269.0 | 359.8 | +33.75% | **WIN** | 0.008 | disjoint | - | - |
| e2e_kv_engine | 735.0 | 887.9 | +20.80% | **WIN** | 0.008 | disjoint | - | - |
| e2e_transformer | 155.9 | 196.4 | +25.98% | **WIN** | 0.012 | disjoint | - | - |
| e2e_chess | 579.7 | 828.5 | +42.92% | **WIN** | 0.008 | disjoint | - | - |
| core/sieve+fib | 791.3 | 855.8 | +8.15% | ~ | 0.548 | overlap | - | - |
| core/kbench-mem | 769.3 | 846.2 | +10.00% | **WIN** | 0.016 | disjoint | - | - |
| core/kbench-fib | 536.6 | 718.2 | +33.84% | **WIN** | 0.008 | disjoint | - | - |
| core/kbench-fp | 321.6 | 501.1 | +55.81% | **WIN** | 0.008 | disjoint | - | - |
| core/kbench-sha | 681.1 | 797.0 | +17.02% | ~ | 0.056 | disjoint | - | - |
| core/kbench-interp | 552.0 | 599.5 | +8.61% | ~ | 0.421 | overlap | - | - |

## Detailed Results: `wasmtime-winch`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 148.2 | 376.8 | +154.25% | **WIN** | 0.008 | disjoint | -50.2% | -11.4% |
| regex_nfa | 446.1 | 3859.3 | +765.12% | **WIN** | 0.008 | disjoint | -44.5% | -5.2% |
| utf8_base64 | 373.6 | 1499.3 | +301.31% | **WIN** | 0.008 | disjoint | -64.7% | -55.9% |
| lz77_codec | 337.9 | 873.0 | +158.36% | **WIN** | 0.008 | disjoint | -31.2% | +8.5% |
| huffman | 455.8 | 902.9 | +98.09% | **WIN** | 0.008 | disjoint | -19.1% | +25.6% |
| bwt_rle | 366.7 | 810.9 | +121.13% | **WIN** | 0.008 | disjoint | -22.6% | +74.6% |
| chacha_poly | 761.1 | 1598.2 | +109.99% | **WIN** | 0.008 | disjoint | -60.0% | -4.6% |
| blake2_sip | 897.4 | 1468.8 | +63.67% | **WIN** | 0.008 | disjoint | -41.5% | -6.7% |
| bignum_rsa | 546.4 | 1195.8 | +118.85% | **WIN** | 0.008 | disjoint | -55.7% | -27.8% |
| sort_suite | 402.7 | 887.9 | +120.49% | **WIN** | 0.008 | disjoint | -38.8% | -10.1% |
| graph_dijkstra | 210.3 | 535.8 | +154.78% | **WIN** | 0.008 | disjoint | -42.3% | +14.7% |
| rbtree_hash | 321.3 | 671.3 | +108.93% | **WIN** | 0.008 | disjoint | -27.6% | -5.8% |
| bytecode_vm | 215.5 | 464.3 | +115.45% | **WIN** | 0.008 | disjoint | +6.6% | +8.7% |
| bf_interp | 248.9 | 768.4 | +208.72% | **WIN** | 0.008 | disjoint | +24.7% | +115.3% |
| lisp_eval | 218.3 | 410.5 | +88.04% | **WIN** | 0.008 | disjoint | -28.0% | -13.2% |
| fft_radix2 | 165.0 | 384.2 | +132.85% | **WIN** | 0.012 | disjoint | -26.2% | -8.1% |
| gemm_lu | 102.8 | 203.5 | +97.96% | **WIN** | 0.008 | disjoint | -20.3% | -17.5% |
| raytrace | 143.3 | 251.3 | +75.37% | **WIN** | 0.008 | disjoint | -30.0% | -22.7% |
| nbody_mandel | 130.9 | 244.7 | +86.94% | **WIN** | 0.008 | disjoint | -38.9% | -40.4% |
| img_conv_simd | 643.7 | 863.9 | +34.21% | **WIN** | 0.008 | disjoint | -10.0% | -12.6% |
| q8_matmul | 246.7 | 535.4 | +117.02% | **WIN** | 0.008 | disjoint | -36.4% | -53.8% |
| mem_scan_simd | 744.2 | 1691.3 | +127.26% | **WIN** | 0.008 | disjoint | -2.8% | +13.1% |
| code_footprint | 326.2 | 425.7 | +30.50% | **WIN** | 0.008 | disjoint | -11.4% | -1.8% |
| page_straddle | 350.7 | 1670.9 | +376.45% | **WIN** | 0.008 | disjoint | -42.2% | -44.6% |
| smc_icache | 224.1 | 205.3 | -8.39% | **REG** | 0.016 | disjoint | +14.1% | +61.5% |
| bitfield_w32_o0 | 388.5 | 742.6 | +91.15% | **WIN** | 0.008 | disjoint | -15.8% | +6.9% |
| bitfield_w32_o2 | 480.2 | 1347.2 | +180.55% | **WIN** | 0.008 | disjoint | -21.0% | -22.6% |
| protocol_fsm | 263.3 | 463.9 | +76.19% | **WIN** | 0.008 | disjoint | -17.0% | -14.4% |
| cpp_stl_eh | 203.7 | 272.5 | +33.78% | **WIN** | 0.008 | disjoint | -19.2% | -22.4% |
| zig_std_vec | 275.8 | 326.1 | +18.24% | **WIN** | 0.008 | disjoint | -0.4% | -2.0% |
| e2e_sqlite | 149.0 | 276.2 | +85.37% | **WIN** | 0.008 | disjoint | -21.7% | -11.2% |
| e2e_quickjs | 183.1 | 320.6 | +75.10% | **WIN** | 0.008 | disjoint | -10.6% | +6.9% |
| e2e_zstd | 456.6 | 678.2 | +48.53% | **WIN** | 0.008 | disjoint | +18.2% | +55.7% |
| e2e_compiler_vm | 344.0 | 733.4 | +113.20% | **WIN** | 0.008 | disjoint | -0.8% | +3.0% |
| e2e_http_crypto_pipeline | 505.8 | 816.1 | +61.35% | **WIN** | 0.008 | disjoint | -7.9% | +5.8% |
| e2e_graphics_png | 421.3 | 678.4 | +61.03% | **WIN** | 0.008 | disjoint | -24.6% | -33.4% |
| e2e_kv_engine | 414.2 | 636.6 | +53.69% | **WIN** | 0.008 | disjoint | -1.3% | +15.4% |
| e2e_transformer | 328.9 | 497.6 | +51.29% | **WIN** | 0.008 | disjoint | -24.1% | -18.5% |
| e2e_chess | 265.5 | 505.6 | +90.43% | **WIN** | 0.008 | disjoint | +6.0% | +17.0% |
| core/sieve+fib | 793.7 | 1220.9 | +53.82% | **WIN** | 0.008 | disjoint | +7.6% | +23.9% |
| core/kbench-mem | 888.3 | 1122.8 | +26.40% | **WIN** | 0.008 | disjoint | +38.5% | +99.8% |
| core/kbench-fib | 684.1 | 1005.8 | +47.03% | **WIN** | 0.008 | disjoint | -3.2% | -12.9% |
| core/kbench-fp | 183.4 | 372.2 | +102.94% | **WIN** | 0.008 | disjoint | -29.7% | -30.6% |
| core/kbench-sha | 1536.5 | 1897.2 | +23.48% | **WIN** | 0.008 | disjoint | -9.3% | +2.9% |
| core/kbench-interp | 580.5 | 1224.2 | +110.89% | **WIN** | 0.008 | disjoint | -85.0% | -86.0% |

## Detailed Results: `wasmtime-cranelift`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 188.3 | 590.9 | +213.81% | **WIN** | 0.008 | disjoint | -69.1% | +35.7% |
| regex_nfa | 777.9 | 3492.6 | +348.98% | **WIN** | 0.008 | disjoint | -64.1% | -12.6% |
| utf8_base64 | 717.6 | 2315.2 | +222.63% | **WIN** | 0.008 | disjoint | -63.0% | +2.4% |
| lz77_codec | 470.0 | 1888.1 | +301.72% | **WIN** | 0.008 | disjoint | -73.6% | -16.0% |
| huffman | 257.8 | 1544.9 | +499.26% | **WIN** | 0.008 | disjoint | -62.5% | +4.2% |
| bwt_rle | 522.7 | 1205.3 | +130.59% | **WIN** | 0.008 | disjoint | -39.5% | +71.1% |
| chacha_poly | 840.6 | 3092.0 | +267.83% | **WIN** | 0.008 | disjoint | -81.1% | +16.4% |
| blake2_sip | 1304.8 | 2737.4 | +109.79% | **WIN** | 0.008 | disjoint | -59.4% | +27.3% |
| bignum_rsa | 1214.7 | 2852.3 | +134.82% | **WIN** | 0.008 | disjoint | -72.1% | -33.0% |
| sort_suite | 575.3 | 1386.6 | +141.02% | **WIN** | 0.008 | disjoint | -65.1% | +4.3% |
| graph_dijkstra | 252.4 | 751.1 | +197.58% | **WIN** | 0.008 | disjoint | -59.5% | +11.4% |
| rbtree_hash | 351.3 | 634.1 | +80.50% | **WIN** | 0.008 | disjoint | -38.1% | +8.9% |
| bytecode_vm | 372.7 | 1742.1 | +367.43% | **WIN** | 0.008 | disjoint | -79.8% | -59.8% |
| bf_interp | 447.6 | 1483.6 | +231.46% | **WIN** | 0.008 | disjoint | -4.4% | +114.4% |
| lisp_eval | 350.0 | 1112.0 | +217.71% | **WIN** | 0.008 | disjoint | -75.6% | -30.1% |
| fft_radix2 | 652.2 | 1464.8 | +124.59% | **WIN** | 0.008 | disjoint | -47.7% | +42.9% |
| gemm_lu | 254.2 | 595.8 | +134.38% | **WIN** | 0.008 | disjoint | -55.3% | +2.3% |
| raytrace | 421.1 | 912.4 | +116.67% | **WIN** | 0.008 | disjoint | -58.7% | +20.2% |
| nbody_mandel | 302.4 | 665.7 | +120.14% | **WIN** | 0.008 | disjoint | -64.8% | -13.9% |
| img_conv_simd | 542.0 | 918.4 | +69.45% | **WIN** | 0.008 | disjoint | -37.9% | +63.6% |
| q8_matmul | 202.7 | 953.1 | +370.20% | **WIN** | 0.008 | disjoint | -77.1% | -29.0% |
| mem_scan_simd | 1465.8 | 3272.8 | +123.28% | **WIN** | 0.008 | disjoint | +28.2% | +98.5% |
| code_footprint | 440.0 | 462.0 | +5.00% | ~ | 0.222 | overlap | +16.7% | +38.7% |
| page_straddle | 609.8 | 3393.4 | +456.48% | **WIN** | 0.008 | disjoint | -59.1% | -42.6% |
| smc_icache | 469.9 | 456.5 | -2.85% | ~ | 0.151 | disjoint | +37.1% | +60.1% |
| bitfield_w32_o0 | 764.6 | 1431.7 | +87.25% | **WIN** | 0.008 | disjoint | -60.0% | -2.7% |
| bitfield_w32_o2 | 796.3 | 1552.2 | +94.93% | **WIN** | 0.008 | disjoint | -74.1% | -10.7% |
| protocol_fsm | 482.4 | 683.0 | +41.58% | **WIN** | 0.008 | disjoint | -9.1% | +7.8% |
| cpp_stl_eh | 193.4 | 319.8 | +65.36% | **WIN** | 0.012 | disjoint | -46.6% | +21.0% |
| zig_std_vec | 269.7 | 350.3 | +29.89% | **WIN** | 0.008 | disjoint | -23.8% | +13.0% |
| e2e_sqlite | 192.7 | 342.9 | +77.94% | **WIN** | 0.008 | disjoint | -49.9% | -13.8% |
| e2e_quickjs | 243.0 | 423.4 | +74.24% | **WIN** | 0.008 | disjoint | -43.0% | +9.1% |
| e2e_zstd | 502.0 | 571.6 | +13.86% | **WIN** | 0.008 | disjoint | -2.5% | +59.0% |
| e2e_compiler_vm | 744.1 | 1534.0 | +106.16% | **WIN** | 0.008 | disjoint | -61.7% | -13.7% |
| e2e_http_crypto_pipeline | 842.9 | 1511.8 | +79.36% | **WIN** | 0.008 | disjoint | -36.4% | +13.3% |
| e2e_graphics_png | 693.6 | 1309.1 | +88.74% | **WIN** | 0.008 | disjoint | -55.4% | -10.2% |
| e2e_kv_engine | 717.9 | 1089.0 | +51.69% | **WIN** | 0.008 | disjoint | -16.7% | +22.7% |
| e2e_transformer | 488.3 | 985.4 | +101.80% | **WIN** | 0.008 | disjoint | -42.6% | +25.7% |
| e2e_chess | 593.6 | 1274.3 | +114.67% | **WIN** | 0.008 | disjoint | -46.7% | +0.3% |
| core/sieve+fib | 1435.0 | 2374.6 | +65.48% | **WIN** | 0.008 | disjoint | -44.5% | +35.7% |
| core/kbench-mem | 2593.1 | 2086.4 | -19.54% | **REG** | 0.008 | disjoint | +76.4% | +102.6% |
| core/kbench-fib | 1500.1 | 1937.3 | +29.14% | **WIN** | 0.008 | disjoint | -15.2% | -12.0% |
| core/kbench-fp | 780.0 | 1308.0 | +67.69% | **WIN** | 0.008 | disjoint | -62.7% | -19.0% |
| core/kbench-sha | 3054.2 | 4161.7 | +36.26% | **WIN** | 0.008 | disjoint | -45.6% | -23.9% |
| core/kbench-interp | 2091.9 | 2819.9 | +34.80% | **WIN** | 0.008 | disjoint | -55.6% | -32.3% |

## Detailed Results: `wasmtime-aot-cold`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 188.6 | 580.1 | +207.58% | **WIN** | 0.008 | disjoint | -68.0% | +38.4% |
| regex_nfa | 757.9 | 3432.9 | +352.95% | **WIN** | 0.008 | disjoint | -65.2% | -11.1% |
| utf8_base64 | 712.6 | 2306.6 | +223.69% | **WIN** | 0.008 | disjoint | -65.2% | +4.0% |
| lz77_codec | 452.4 | 1863.5 | +311.91% | **WIN** | 0.008 | disjoint | -73.2% | -14.0% |
| huffman | 262.9 | 1489.3 | +466.49% | **WIN** | 0.008 | disjoint | -60.9% | +6.4% |
| bwt_rle | 517.1 | 1153.7 | +123.11% | **WIN** | 0.008 | disjoint | -38.6% | +73.1% |
| chacha_poly | 827.6 | 3039.3 | +267.24% | **WIN** | 0.008 | disjoint | -81.2% | +17.7% |
| blake2_sip | 1238.0 | 2641.4 | +113.36% | **WIN** | 0.008 | disjoint | -59.2% | +29.7% |
| bignum_rsa | 1179.2 | 2776.6 | +135.46% | **WIN** | 0.008 | disjoint | -70.3% | -31.9% |
| sort_suite | 557.1 | 1432.1 | +157.06% | **WIN** | 0.008 | disjoint | -65.2% | +7.2% |
| graph_dijkstra | 252.3 | 741.7 | +193.98% | **WIN** | 0.008 | disjoint | -58.2% | +13.2% |
| rbtree_hash | 331.8 | 655.2 | +97.47% | **WIN** | 0.008 | disjoint | -41.1% | +10.2% |
| bytecode_vm | 371.8 | 1645.9 | +342.68% | **WIN** | 0.008 | disjoint | -78.4% | -59.2% |
| bf_interp | 464.4 | 1412.7 | +204.20% | **WIN** | 0.008 | disjoint | +12.6% | +116.6% |
| lisp_eval | 351.9 | 1098.1 | +212.05% | **WIN** | 0.008 | disjoint | -75.3% | -29.4% |
| fft_radix2 | 591.5 | 1405.9 | +137.68% | **WIN** | 0.008 | disjoint | -51.7% | +45.2% |
| gemm_lu | 268.6 | 576.3 | +114.56% | **WIN** | 0.008 | disjoint | -50.2% | +3.4% |
| raytrace | 378.7 | 771.4 | +103.70% | **WIN** | 0.008 | disjoint | -55.9% | +20.9% |
| nbody_mandel | 281.5 | 663.6 | +135.74% | **WIN** | 0.008 | disjoint | -65.7% | -12.7% |
| img_conv_simd | 507.5 | 947.9 | +86.78% | **WIN** | 0.008 | disjoint | -44.3% | +66.0% |
| q8_matmul | 207.1 | 972.5 | +369.58% | **WIN** | 0.008 | disjoint | -77.7% | -28.0% |
| mem_scan_simd | 1385.3 | 3213.5 | +131.97% | **WIN** | 0.008 | disjoint | +23.4% | +107.5% |
| code_footprint | 427.8 | 470.1 | +9.89% | **WIN** | 0.008 | disjoint | +11.8% | +44.4% |
| page_straddle | 605.0 | 3603.3 | +495.59% | **WIN** | 0.008 | disjoint | -62.6% | -41.5% |
| smc_icache | 354.8 | 429.5 | +21.05% | **WIN** | 0.008 | disjoint | +39.1% | +75.9% |
| bitfield_w32_o0 | 732.6 | 1427.1 | +94.80% | **WIN** | 0.008 | disjoint | -60.5% | +0.8% |
| bitfield_w32_o2 | 802.7 | 1607.9 | +100.31% | **WIN** | 0.008 | disjoint | -73.3% | -9.8% |
| protocol_fsm | 457.9 | 717.9 | +56.78% | **WIN** | 0.008 | disjoint | -20.6% | +9.8% |
| cpp_stl_eh | 189.9 | 310.5 | +63.51% | **WIN** | 0.008 | disjoint | -40.9% | +23.3% |
| zig_std_vec | 252.9 | 355.3 | +40.49% | **WIN** | 0.008 | disjoint | -28.0% | +15.3% |
| e2e_sqlite | 190.5 | 365.4 | +91.81% | **WIN** | 0.008 | disjoint | -52.1% | -12.1% |
| e2e_quickjs | 239.4 | 427.4 | +78.53% | **WIN** | 0.008 | disjoint | -42.4% | +11.0% |
| e2e_zstd | 471.7 | 568.5 | +20.52% | **WIN** | 0.008 | disjoint | -7.6% | +61.4% |
| e2e_compiler_vm | 713.3 | 1456.4 | +104.18% | **WIN** | 0.008 | disjoint | -61.9% | -12.8% |
| e2e_http_crypto_pipeline | 802.4 | 1531.7 | +90.89% | **WIN** | 0.008 | disjoint | -39.0% | +15.4% |
| e2e_graphics_png | 748.8 | 1348.1 | +80.03% | **WIN** | 0.008 | disjoint | -50.2% | -9.2% |
| e2e_kv_engine | 722.4 | 1150.3 | +59.23% | **WIN** | 0.008 | disjoint | -15.4% | +25.4% |
| e2e_transformer | 444.1 | 932.2 | +109.91% | **WIN** | 0.008 | disjoint | -45.7% | +27.8% |
| e2e_chess | 577.1 | 1214.3 | +110.41% | **WIN** | 0.008 | disjoint | -46.6% | +1.8% |
| core/sieve+fib | 1340.9 | 2365.5 | +76.41% | **WIN** | 0.012 | disjoint | -51.3% | +37.7% |
| core/kbench-mem | 2413.0 | 2301.8 | -4.61% | **REG** | 0.016 | disjoint | +60.0% | +112.8% |
| core/kbench-fib | 1421.4 | 1903.3 | +33.90% | **WIN** | 0.008 | disjoint | -11.3% | -7.5% |
| core/kbench-fp | 791.1 | 1322.4 | +67.16% | **WIN** | 0.008 | disjoint | -62.5% | -18.2% |
| core/kbench-sha | 3051.2 | 4433.9 | +45.32% | **WIN** | 0.008 | disjoint | -51.4% | -21.1% |
| core/kbench-interp | 2121.7 | 2812.4 | +32.55% | **WIN** | 0.008 | disjoint | -59.2% | -31.0% |

## Detailed Results: `wasmtime-aot-warm`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 455.0 | 1311.3 | +188.20% | **WIN** | 0.008 | disjoint | - | +38.4% |
| regex_nfa | 1486.0 | 9571.3 | +544.10% | **WIN** | 0.008 | disjoint | - | -11.1% |
| utf8_base64 | 1027.3 | 3552.4 | +245.80% | **WIN** | 0.008 | disjoint | - | +4.0% |
| lz77_codec | 759.4 | 3360.5 | +342.52% | **WIN** | 0.008 | disjoint | - | -14.0% |
| huffman | 376.8 | 2646.7 | +602.42% | **WIN** | 0.008 | disjoint | - | +6.4% |
| bwt_rle | 854.6 | 2647.2 | +209.76% | **WIN** | 0.008 | disjoint | - | +73.1% |
| chacha_poly | 1864.3 | 4991.6 | +167.75% | **WIN** | 0.008 | disjoint | - | +17.7% |
| blake2_sip | 2133.5 | 4030.4 | +88.91% | **WIN** | 0.008 | disjoint | - | +29.7% |
| bignum_rsa | 2930.1 | 4588.5 | +56.60% | **WIN** | 0.008 | disjoint | - | -31.9% |
| sort_suite | 968.8 | 2216.3 | +128.77% | **WIN** | 0.008 | disjoint | - | +7.2% |
| graph_dijkstra | 430.0 | 1411.9 | +228.35% | **WIN** | 0.008 | disjoint | - | +13.2% |
| rbtree_hash | 844.0 | 1851.8 | +119.41% | **WIN** | 0.008 | disjoint | - | +10.2% |
| bytecode_vm | 617.8 | 2504.5 | +305.39% | **WIN** | 0.008 | disjoint | - | -59.2% |
| bf_interp | 585.2 | 2366.9 | +304.46% | **WIN** | 0.008 | disjoint | - | +116.6% |
| lisp_eval | 580.8 | 1603.2 | +176.03% | **WIN** | 0.008 | disjoint | - | -29.4% |
| fft_radix2 | 1059.9 | 2345.4 | +121.29% | **WIN** | 0.008 | disjoint | - | +45.2% |
| gemm_lu | 601.7 | 1328.5 | +120.79% | **WIN** | 0.008 | disjoint | - | +3.4% |
| raytrace | 757.6 | 1830.5 | +141.62% | **WIN** | 0.008 | disjoint | - | +20.9% |
| nbody_mandel | 804.8 | 1703.9 | +111.72% | **WIN** | 0.008 | disjoint | - | -12.7% |
| img_conv_simd | 1292.7 | 2306.6 | +78.43% | **WIN** | 0.008 | disjoint | - | +66.0% |
| q8_matmul | 490.6 | 2274.9 | +363.70% | **WIN** | 0.008 | disjoint | - | -28.0% |
| mem_scan_simd | 2037.0 | 6174.9 | +203.14% | **WIN** | 0.008 | disjoint | - | +107.5% |
| code_footprint | 796.6 | 1083.9 | +36.07% | **WIN** | 0.008 | disjoint | - | +44.4% |
| page_straddle | 884.0 | 5175.8 | +485.50% | **WIN** | 0.008 | disjoint | - | -41.5% |
| smc_icache | 781.1 | 857.6 | +9.79% | ~ | 0.095 | disjoint | - | +75.9% |
| bitfield_w32_o0 | 1394.6 | 2143.9 | +53.73% | **WIN** | 0.012 | disjoint | - | +0.8% |
| bitfield_w32_o2 | 1598.7 | 2059.9 | +28.85% | **WIN** | 0.008 | disjoint | - | -9.8% |
| protocol_fsm | 920.4 | 1874.9 | +103.70% | **WIN** | 0.008 | disjoint | - | +9.8% |
| cpp_stl_eh | 519.4 | 763.8 | +47.05% | **WIN** | 0.008 | disjoint | - | +23.3% |
| zig_std_vec | 644.2 | 865.4 | +34.34% | **WIN** | 0.008 | disjoint | - | +15.3% |
| e2e_sqlite | 452.4 | 855.8 | +89.17% | **WIN** | 0.008 | disjoint | - | -12.1% |
| e2e_quickjs | 515.9 | 979.2 | +89.80% | **WIN** | 0.008 | disjoint | - | +11.0% |
| e2e_zstd | 1353.8 | 1914.6 | +41.42% | **WIN** | 0.008 | disjoint | - | +61.4% |
| e2e_compiler_vm | 1490.6 | 2672.2 | +79.27% | **WIN** | 0.008 | disjoint | - | -12.8% |
| e2e_http_crypto_pipeline | 1463.6 | 3530.9 | +141.25% | **WIN** | 0.008 | disjoint | - | +15.4% |
| e2e_graphics_png | 1523.5 | 2993.4 | +96.48% | **WIN** | 0.012 | disjoint | - | -9.2% |
| e2e_kv_engine | 1177.9 | 2279.4 | +93.51% | **WIN** | 0.008 | disjoint | - | +25.4% |
| e2e_transformer | 894.1 | 1958.9 | +119.09% | **WIN** | 0.008 | disjoint | - | +27.8% |
| e2e_chess | 814.2 | 1856.1 | +127.97% | **WIN** | 0.008 | disjoint | - | +1.8% |
| core/sieve+fib | 2526.2 | 3522.5 | +39.44% | **WIN** | 0.008 | disjoint | - | +37.7% |
| core/kbench-mem | 3461.4 | 2928.8 | -15.39% | ~ | 0.421 | overlap | - | +112.8% |
| core/kbench-fib | 2333.4 | 2883.8 | +23.59% | **WIN** | 0.008 | disjoint | - | -7.5% |
| core/kbench-fp | 1362.1 | 1944.8 | +42.78% | **WIN** | 0.008 | disjoint | - | -18.2% |
| core/kbench-sha | 4736.6 | 6588.5 | +39.10% | ~ | 0.056 | disjoint | - | -21.1% |
| core/kbench-interp | 3102.6 | 3386.9 | +9.16% | **WIN** | 0.008 | disjoint | - | -31.0% |

