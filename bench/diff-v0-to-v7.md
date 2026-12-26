# Benchmark A/B Comparison

- **Baseline**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/baseline.json` (a7d989dfecf0, 2026-12-25T18:35:26.941Z)
- **Candidate**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v7.json` (0523a4cf70f2, 2026-12-26T00:27:56.338Z)
- **Significance criteria**: Mann-Whitney U `p <= 0.05` (or disjoint IQRs) AND `|delta| >= max(1.5%, 1.5 * max(CV%))`

## Backend Summary

| Backend | Geomean Speedup | Geomean Delta | WIN | REG | Noise (~) | Compile Time Delta | JIT Bytes Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native` | **1.169x** | **+16.92%** | 37 | 0 | 8 | - | - |
| `wasmtime-winch` | **1.925x** | **+92.49%** | 45 | 0 | 0 | -26.22% | +13.12% |
| `wasmtime-cranelift` | **2.353x** | **+135.32%** | 45 | 0 | 0 | -59.43% | +18.94% |
| `wasmtime-aot-cold` | **2.407x** | **+140.73%** | 45 | 0 | 0 | -59.69% | +18.41% |
| `wasmtime-aot-warm` | **2.106x** | **+110.58%** | 45 | 0 | 0 | - | +18.41% |

## Detailed Results: `native`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 449.2 | 647.2 | +44.08% | **WIN** | 0.008 | disjoint | - | - |
| regex_nfa | 562.2 | 848.5 | +50.92% | **WIN** | 0.008 | disjoint | - | - |
| utf8_base64 | 555.0 | 744.5 | +34.14% | **WIN** | 0.008 | disjoint | - | - |
| lz77_codec | 509.1 | 715.2 | +40.48% | **WIN** | 0.008 | disjoint | - | - |
| huffman | 513.0 | 692.3 | +34.95% | **WIN** | 0.008 | disjoint | - | - |
| bwt_rle | 477.0 | 658.8 | +38.11% | **WIN** | 0.008 | disjoint | - | - |
| chacha_poly | 448.9 | 659.4 | +46.89% | **WIN** | 0.008 | disjoint | - | - |
| blake2_sip | 481.2 | 690.1 | +43.41% | **WIN** | 0.008 | disjoint | - | - |
| bignum_rsa | 464.0 | 674.5 | +45.37% | **WIN** | 0.008 | disjoint | - | - |
| sort_suite | 531.9 | 698.3 | +31.28% | **WIN** | 0.008 | disjoint | - | - |
| graph_dijkstra | 482.3 | 612.9 | +27.08% | **WIN** | 0.008 | disjoint | - | - |
| rbtree_hash | 600.6 | 642.6 | +6.99% | **WIN** | 0.008 | disjoint | - | - |
| bytecode_vm | 454.4 | 468.9 | +3.19% | ~ | 0.151 | overlap | - | - |
| bf_interp | 691.9 | 752.4 | +8.74% | **WIN** | 0.032 | disjoint | - | - |
| lisp_eval | 583.8 | 603.3 | +3.34% | ~ | 0.095 | disjoint | - | - |
| fft_radix2 | 153.6 | 175.8 | +14.45% | **WIN** | 0.008 | disjoint | - | - |
| gemm_lu | 128.9 | 134.9 | +4.65% | **WIN** | 0.016 | disjoint | - | - |
| raytrace | 133.2 | 147.4 | +10.66% | ~ | 0.095 | disjoint | - | - |
| nbody_mandel | 152.6 | 166.1 | +8.85% | **WIN** | 0.008 | disjoint | - | - |
| img_conv_simd | 290.5 | 343.6 | +18.28% | **WIN** | 0.008 | disjoint | - | - |
| q8_matmul | 127.9 | 139.4 | +8.99% | **WIN** | 0.008 | disjoint | - | - |
| mem_scan_simd | 423.0 | 493.9 | +16.76% | **WIN** | 0.008 | disjoint | - | - |
| code_footprint | 448.1 | 506.8 | +13.10% | **WIN** | 0.008 | disjoint | - | - |
| page_straddle | 578.8 | 651.1 | +12.49% | **WIN** | 0.008 | disjoint | - | - |
| smc_icache | 574.5 | 679.7 | +18.31% | **WIN** | 0.008 | disjoint | - | - |
| bitfield_w32_o0 | 600.0 | 631.5 | +5.25% | ~ | 0.056 | disjoint | - | - |
| bitfield_w32_o2 | 600.7 | 724.1 | +20.54% | **WIN** | 0.008 | disjoint | - | - |
| protocol_fsm | 625.1 | 671.0 | +7.34% | **WIN** | 0.016 | disjoint | - | - |
| cpp_stl_eh | 520.3 | 546.0 | +4.94% | **WIN** | 0.016 | disjoint | - | - |
| zig_std_vec | 548.8 | 611.6 | +11.44% | **WIN** | 0.008 | disjoint | - | - |
| e2e_sqlite | 541.7 | 560.2 | +3.42% | ~ | 0.016 | disjoint | - | - |
| e2e_quickjs | 480.9 | 503.9 | +4.78% | **WIN** | 0.008 | disjoint | - | - |
| e2e_zstd | 718.5 | 757.1 | +5.37% | **WIN** | 0.008 | disjoint | - | - |
| e2e_compiler_vm | 618.1 | 651.7 | +5.44% | **WIN** | 0.032 | disjoint | - | - |
| e2e_http_crypto_pipeline | 758.8 | 777.2 | +2.42% | **WIN** | 0.008 | disjoint | - | - |
| e2e_graphics_png | 269.0 | 288.3 | +7.17% | **WIN** | 0.008 | disjoint | - | - |
| e2e_kv_engine | 735.0 | 755.3 | +2.76% | ~ | 0.095 | disjoint | - | - |
| e2e_transformer | 155.9 | 167.3 | +7.31% | **WIN** | 0.008 | disjoint | - | - |
| e2e_chess | 579.7 | 607.3 | +4.76% | **WIN** | 0.008 | disjoint | - | - |
| core/sieve+fib | 791.3 | 960.3 | +21.36% | **WIN** | 0.008 | disjoint | - | - |
| core/kbench-mem | 769.3 | 973.1 | +26.49% | **WIN** | 0.008 | disjoint | - | - |
| core/kbench-fib | 536.6 | 703.2 | +31.05% | **WIN** | 0.008 | disjoint | - | - |
| core/kbench-fp | 321.6 | 351.6 | +9.33% | ~ | 0.095 | disjoint | - | - |
| core/kbench-sha | 681.1 | 886.3 | +30.13% | **WIN** | 0.008 | disjoint | - | - |
| core/kbench-interp | 552.0 | 569.4 | +3.15% | ~ | 0.222 | overlap | - | - |

## Detailed Results: `wasmtime-winch`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 148.2 | 343.4 | +131.71% | **WIN** | 0.008 | disjoint | -45.9% | +10.8% |
| regex_nfa | 446.1 | 1024.1 | +129.57% | **WIN** | 0.008 | disjoint | -44.3% | +2.8% |
| utf8_base64 | 373.6 | 1319.3 | +253.13% | **WIN** | 0.008 | disjoint | -62.4% | -46.1% |
| lz77_codec | 337.9 | 769.8 | +127.82% | **WIN** | 0.008 | disjoint | -42.0% | +12.9% |
| huffman | 455.8 | 828.8 | +81.83% | **WIN** | 0.008 | disjoint | -37.2% | +29.4% |
| bwt_rle | 366.7 | 681.2 | +85.76% | **WIN** | 0.008 | disjoint | -38.2% | +39.9% |
| chacha_poly | 761.1 | 1428.1 | +87.64% | **WIN** | 0.008 | disjoint | -45.5% | +21.8% |
| blake2_sip | 897.4 | 1404.6 | +56.52% | **WIN** | 0.008 | disjoint | -44.7% | +1.3% |
| bignum_rsa | 546.4 | 1178.1 | +115.61% | **WIN** | 0.008 | disjoint | -60.2% | -22.5% |
| sort_suite | 402.7 | 817.1 | +102.91% | **WIN** | 0.008 | disjoint | -47.8% | -5.2% |
| graph_dijkstra | 210.3 | 529.2 | +151.64% | **WIN** | 0.008 | disjoint | -43.4% | +24.5% |
| rbtree_hash | 321.3 | 505.2 | +57.24% | **WIN** | 0.008 | disjoint | -21.6% | +24.4% |
| bytecode_vm | 215.5 | 381.7 | +77.12% | **WIN** | 0.008 | disjoint | +0.1% | +38.2% |
| bf_interp | 248.9 | 708.9 | +184.81% | **WIN** | 0.008 | disjoint | +25.5% | +134.5% |
| lisp_eval | 218.3 | 355.5 | +62.85% | **WIN** | 0.008 | disjoint | -17.4% | +50.6% |
| fft_radix2 | 165.0 | 347.6 | +110.67% | **WIN** | 0.012 | disjoint | -28.1% | +3.9% |
| gemm_lu | 102.8 | 220.0 | +114.01% | **WIN** | 0.008 | disjoint | -30.3% | -8.3% |
| raytrace | 143.3 | 258.9 | +80.67% | **WIN** | 0.008 | disjoint | -35.6% | -13.9% |
| nbody_mandel | 130.9 | 243.1 | +85.71% | **WIN** | 0.008 | disjoint | -39.6% | -31.9% |
| img_conv_simd | 643.7 | 1014.4 | +57.59% | **WIN** | 0.008 | disjoint | -21.8% | +33.6% |
| q8_matmul | 246.7 | 620.7 | +151.60% | **WIN** | 0.008 | disjoint | -48.8% | -39.8% |
| mem_scan_simd | 744.2 | 1294.1 | +73.89% | **WIN** | 0.008 | disjoint | -28.4% | +19.9% |
| code_footprint | 326.2 | 524.2 | +60.70% | **WIN** | 0.008 | disjoint | -33.2% | +4.3% |
| page_straddle | 350.7 | 476.8 | +35.96% | **WIN** | 0.008 | disjoint | -33.8% | +17.4% |
| smc_icache | 224.1 | 328.4 | +46.54% | **WIN** | 0.012 | disjoint | -21.7% | +47.5% |
| bitfield_w32_o0 | 388.5 | 941.3 | +142.29% | **WIN** | 0.008 | disjoint | -50.8% | +3.1% |
| bitfield_w32_o2 | 480.2 | 1793.9 | +273.57% | **WIN** | 0.008 | disjoint | -39.8% | -15.0% |
| protocol_fsm | 263.3 | 464.4 | +76.38% | **WIN** | 0.008 | disjoint | -36.8% | -6.9% |
| cpp_stl_eh | 203.7 | 319.5 | +56.85% | **WIN** | 0.008 | disjoint | -29.7% | +4.4% |
| zig_std_vec | 275.8 | 443.1 | +60.66% | **WIN** | 0.008 | disjoint | -26.1% | +18.5% |
| e2e_sqlite | 149.0 | 288.8 | +93.83% | **WIN** | 0.008 | disjoint | -20.2% | +17.7% |
| e2e_quickjs | 183.1 | 322.0 | +75.86% | **WIN** | 0.008 | disjoint | -14.5% | +27.0% |
| e2e_zstd | 456.6 | 761.8 | +66.84% | **WIN** | 0.008 | disjoint | -20.7% | +10.1% |
| e2e_compiler_vm | 344.0 | 730.8 | +112.44% | **WIN** | 0.008 | disjoint | -9.1% | +41.6% |
| e2e_http_crypto_pipeline | 505.8 | 844.4 | +66.94% | **WIN** | 0.008 | disjoint | -18.7% | +25.2% |
| e2e_graphics_png | 421.3 | 699.9 | +66.13% | **WIN** | 0.008 | disjoint | -27.4% | -11.8% |
| e2e_kv_engine | 414.2 | 729.5 | +76.12% | **WIN** | 0.008 | disjoint | -21.6% | +22.8% |
| e2e_transformer | 328.9 | 496.6 | +50.99% | **WIN** | 0.008 | disjoint | -22.5% | -1.7% |
| e2e_chess | 265.5 | 560.5 | +111.11% | **WIN** | 0.008 | disjoint | -5.8% | +27.7% |
| core/sieve+fib | 793.7 | 1321.8 | +66.54% | **WIN** | 0.008 | disjoint | -24.7% | +38.4% |
| core/kbench-mem | 888.3 | 1797.3 | +102.33% | **WIN** | 0.008 | disjoint | -25.9% | +22.2% |
| core/kbench-fib | 684.1 | 1276.9 | +86.65% | **WIN** | 0.008 | disjoint | -27.2% | -8.2% |
| core/kbench-fp | 183.4 | 357.8 | +95.09% | **WIN** | 0.008 | disjoint | -31.8% | -19.3% |
| core/kbench-sha | 1536.5 | 2336.6 | +52.07% | **WIN** | 0.008 | disjoint | -21.2% | +19.4% |
| core/kbench-interp | 580.5 | 1281.6 | +120.78% | **WIN** | 0.008 | disjoint | -85.2% | -76.3% |

## Detailed Results: `wasmtime-cranelift`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 188.3 | 536.5 | +184.92% | **WIN** | 0.008 | disjoint | -67.8% | +48.9% |
| regex_nfa | 777.9 | 2405.4 | +209.22% | **WIN** | 0.008 | disjoint | -73.7% | -2.1% |
| utf8_base64 | 717.6 | 1946.6 | +171.27% | **WIN** | 0.008 | disjoint | -64.4% | +15.0% |
| lz77_codec | 470.0 | 1687.4 | +259.02% | **WIN** | 0.008 | disjoint | -70.4% | -17.6% |
| huffman | 257.8 | 1481.7 | +474.75% | **WIN** | 0.008 | disjoint | -61.5% | +16.1% |
| bwt_rle | 522.7 | 1351.9 | +158.64% | **WIN** | 0.008 | disjoint | -58.8% | +30.1% |
| chacha_poly | 840.6 | 2482.6 | +195.34% | **WIN** | 0.008 | disjoint | -80.4% | +40.2% |
| blake2_sip | 1304.8 | 2801.5 | +114.71% | **WIN** | 0.008 | disjoint | -63.9% | +27.4% |
| bignum_rsa | 1214.7 | 2889.7 | +137.89% | **WIN** | 0.008 | disjoint | -75.8% | +6.7% |
| sort_suite | 575.3 | 1370.7 | +138.26% | **WIN** | 0.008 | disjoint | -66.5% | +0.5% |
| graph_dijkstra | 252.4 | 781.7 | +209.71% | **WIN** | 0.008 | disjoint | -63.2% | +16.2% |
| rbtree_hash | 351.3 | 685.5 | +95.13% | **WIN** | 0.008 | disjoint | -59.0% | +3.3% |
| bytecode_vm | 372.7 | 815.1 | +118.70% | **WIN** | 0.008 | disjoint | -51.5% | -3.9% |
| bf_interp | 447.6 | 1492.4 | +233.42% | **WIN** | 0.008 | disjoint | -9.0% | +137.2% |
| lisp_eval | 350.0 | 930.8 | +165.94% | **WIN** | 0.008 | disjoint | -65.3% | +17.5% |
| fft_radix2 | 652.2 | 1611.2 | +147.04% | **WIN** | 0.008 | disjoint | -55.5% | +62.4% |
| gemm_lu | 254.2 | 619.9 | +143.86% | **WIN** | 0.008 | disjoint | -56.6% | +28.6% |
| raytrace | 421.1 | 940.7 | +123.39% | **WIN** | 0.008 | disjoint | -56.4% | +46.3% |
| nbody_mandel | 302.4 | 964.8 | +219.05% | **WIN** | 0.008 | disjoint | -76.5% | -3.4% |
| img_conv_simd | 542.0 | 1271.7 | +134.63% | **WIN** | 0.008 | disjoint | -54.0% | +47.9% |
| q8_matmul | 202.7 | 741.7 | +265.91% | **WIN** | 0.008 | disjoint | -64.6% | -21.5% |
| mem_scan_simd | 1465.8 | 3284.3 | +124.06% | **WIN** | 0.008 | disjoint | -19.8% | +97.6% |
| code_footprint | 440.0 | 673.7 | +53.11% | **WIN** | 0.008 | disjoint | -27.4% | +53.9% |
| page_straddle | 609.8 | 1051.6 | +72.45% | **WIN** | 0.008 | disjoint | -43.4% | +14.4% |
| smc_icache | 469.9 | 656.4 | +39.69% | **WIN** | 0.008 | disjoint | -8.9% | +49.4% |
| bitfield_w32_o0 | 764.6 | 2001.5 | +161.77% | **WIN** | 0.008 | disjoint | -76.5% | +2.1% |
| bitfield_w32_o2 | 796.3 | 1970.1 | +147.41% | **WIN** | 0.008 | disjoint | -65.5% | -0.9% |
| protocol_fsm | 482.4 | 977.9 | +102.72% | **WIN** | 0.008 | disjoint | -51.2% | +18.8% |
| cpp_stl_eh | 193.4 | 463.3 | +139.56% | **WIN** | 0.008 | disjoint | -62.5% | +29.7% |
| zig_std_vec | 269.7 | 534.4 | +98.15% | **WIN** | 0.008 | disjoint | -48.6% | +47.8% |
| e2e_sqlite | 192.7 | 437.5 | +127.04% | **WIN** | 0.008 | disjoint | -62.7% | +4.6% |
| e2e_quickjs | 243.0 | 490.1 | +101.69% | **WIN** | 0.008 | disjoint | -55.0% | +24.0% |
| e2e_zstd | 502.0 | 984.5 | +96.12% | **WIN** | 0.008 | disjoint | -55.0% | +5.3% |
| e2e_compiler_vm | 744.1 | 1409.5 | +89.42% | **WIN** | 0.008 | disjoint | -56.8% | +21.9% |
| e2e_http_crypto_pipeline | 842.9 | 1811.9 | +114.96% | **WIN** | 0.008 | disjoint | -60.5% | +27.8% |
| e2e_graphics_png | 693.6 | 1798.3 | +159.27% | **WIN** | 0.008 | disjoint | -70.2% | -3.8% |
| e2e_kv_engine | 717.9 | 1509.6 | +110.28% | **WIN** | 0.008 | disjoint | -55.2% | +50.7% |
| e2e_transformer | 488.3 | 1201.3 | +146.02% | **WIN** | 0.008 | disjoint | -53.8% | +28.7% |
| e2e_chess | 593.6 | 1512.1 | +154.73% | **WIN** | 0.008 | disjoint | -64.2% | +15.9% |
| core/sieve+fib | 1435.0 | 3206.1 | +123.42% | **WIN** | 0.008 | disjoint | -64.9% | +31.7% |
| core/kbench-mem | 2593.1 | 3893.7 | +50.16% | **WIN** | 0.008 | disjoint | -28.4% | +24.0% |
| core/kbench-fib | 1500.1 | 2762.6 | +84.16% | **WIN** | 0.008 | disjoint | -37.5% | -6.8% |
| core/kbench-fp | 780.0 | 1677.0 | +115.00% | **WIN** | 0.008 | disjoint | -64.6% | +6.7% |
| core/kbench-sha | 3054.2 | 5635.7 | +84.52% | **WIN** | 0.008 | disjoint | -43.2% | +27.9% |
| core/kbench-interp | 2091.9 | 3554.6 | +69.92% | **WIN** | 0.008 | disjoint | -31.8% | +12.9% |

## Detailed Results: `wasmtime-aot-cold`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 188.6 | 527.9 | +179.90% | **WIN** | 0.008 | disjoint | -66.6% | +48.4% |
| regex_nfa | 757.9 | 2322.9 | +206.49% | **WIN** | 0.008 | disjoint | -74.1% | -2.6% |
| utf8_base64 | 712.6 | 2045.3 | +187.02% | **WIN** | 0.008 | disjoint | -68.7% | +14.5% |
| lz77_codec | 452.4 | 1694.7 | +274.60% | **WIN** | 0.008 | disjoint | -70.5% | -18.0% |
| huffman | 262.9 | 1464.5 | +457.06% | **WIN** | 0.008 | disjoint | -61.9% | +15.2% |
| bwt_rle | 517.1 | 1348.1 | +160.70% | **WIN** | 0.008 | disjoint | -59.0% | +29.3% |
| chacha_poly | 827.6 | 2401.5 | +190.18% | **WIN** | 0.008 | disjoint | -78.6% | +39.7% |
| blake2_sip | 1238.0 | 2651.2 | +114.15% | **WIN** | 0.008 | disjoint | -58.7% | +26.8% |
| bignum_rsa | 1179.2 | 2920.0 | +147.63% | **WIN** | 0.008 | disjoint | -78.0% | +6.5% |
| sort_suite | 557.1 | 1366.4 | +145.27% | **WIN** | 0.008 | disjoint | -66.7% | +0.7% |
| graph_dijkstra | 252.3 | 734.8 | +191.24% | **WIN** | 0.008 | disjoint | -61.0% | +15.2% |
| rbtree_hash | 331.8 | 674.6 | +103.32% | **WIN** | 0.008 | disjoint | -59.1% | +2.9% |
| bytecode_vm | 371.8 | 809.8 | +117.81% | **WIN** | 0.008 | disjoint | -48.1% | -4.8% |
| bf_interp | 464.4 | 1499.0 | +222.78% | **WIN** | 0.008 | disjoint | +3.5% | +136.3% |
| lisp_eval | 351.9 | 928.7 | +163.91% | **WIN** | 0.008 | disjoint | -64.8% | +16.6% |
| fft_radix2 | 591.5 | 1604.5 | +171.26% | **WIN** | 0.008 | disjoint | -60.4% | +62.1% |
| gemm_lu | 268.6 | 609.4 | +126.88% | **WIN** | 0.008 | disjoint | -52.9% | +28.0% |
| raytrace | 378.7 | 901.0 | +137.92% | **WIN** | 0.008 | disjoint | -58.5% | +46.0% |
| nbody_mandel | 281.5 | 950.7 | +237.73% | **WIN** | 0.008 | disjoint | -77.0% | -3.5% |
| img_conv_simd | 507.5 | 1296.8 | +155.53% | **WIN** | 0.008 | disjoint | -58.3% | +46.8% |
| q8_matmul | 207.1 | 778.8 | +276.05% | **WIN** | 0.008 | disjoint | -67.0% | -21.9% |
| mem_scan_simd | 1385.3 | 3099.3 | +123.73% | **WIN** | 0.008 | disjoint | -18.3% | +97.5% |
| code_footprint | 427.8 | 664.3 | +55.28% | **WIN** | 0.008 | disjoint | -31.9% | +54.4% |
| page_straddle | 605.0 | 1032.0 | +70.58% | **WIN** | 0.008 | disjoint | -43.8% | +13.9% |
| smc_icache | 354.8 | 628.6 | +77.17% | **WIN** | 0.008 | disjoint | -10.8% | +50.7% |
| bitfield_w32_o0 | 732.6 | 1970.0 | +168.91% | **WIN** | 0.008 | disjoint | -76.7% | +1.8% |
| bitfield_w32_o2 | 802.7 | 1973.6 | +145.87% | **WIN** | 0.008 | disjoint | -64.8% | -0.8% |
| protocol_fsm | 457.9 | 1026.6 | +124.20% | **WIN** | 0.008 | disjoint | -55.9% | +18.3% |
| cpp_stl_eh | 189.9 | 463.2 | +143.92% | **WIN** | 0.008 | disjoint | -62.8% | +29.2% |
| zig_std_vec | 252.9 | 542.5 | +114.51% | **WIN** | 0.008 | disjoint | -52.6% | +47.0% |
| e2e_sqlite | 190.5 | 434.7 | +128.19% | **WIN** | 0.008 | disjoint | -62.7% | +4.0% |
| e2e_quickjs | 239.4 | 483.2 | +101.84% | **WIN** | 0.008 | disjoint | -53.7% | +23.4% |
| e2e_zstd | 471.7 | 995.0 | +110.94% | **WIN** | 0.008 | disjoint | -58.0% | +4.6% |
| e2e_compiler_vm | 713.3 | 1428.5 | +100.27% | **WIN** | 0.008 | disjoint | -59.0% | +21.0% |
| e2e_http_crypto_pipeline | 802.4 | 1811.7 | +125.79% | **WIN** | 0.008 | disjoint | -60.7% | +27.3% |
| e2e_graphics_png | 748.8 | 1794.6 | +139.66% | **WIN** | 0.008 | disjoint | -67.5% | -4.0% |
| e2e_kv_engine | 722.4 | 1475.3 | +104.22% | **WIN** | 0.008 | disjoint | -52.7% | +50.2% |
| e2e_transformer | 444.1 | 1198.7 | +169.92% | **WIN** | 0.008 | disjoint | -57.7% | +28.4% |
| e2e_chess | 577.1 | 1503.4 | +160.51% | **WIN** | 0.008 | disjoint | -65.6% | +15.4% |
| core/sieve+fib | 1340.9 | 3105.3 | +131.58% | **WIN** | 0.012 | disjoint | -67.6% | +31.2% |
| core/kbench-mem | 2413.0 | 3996.7 | +65.63% | **WIN** | 0.008 | disjoint | -24.9% | +24.1% |
| core/kbench-fib | 1421.4 | 2679.8 | +88.53% | **WIN** | 0.008 | disjoint | -36.4% | -6.7% |
| core/kbench-fp | 791.1 | 1647.6 | +108.27% | **WIN** | 0.008 | disjoint | -64.5% | +6.0% |
| core/kbench-sha | 3051.2 | 5581.0 | +82.91% | **WIN** | 0.008 | disjoint | -43.1% | +27.5% |
| core/kbench-interp | 2121.7 | 3494.8 | +64.72% | **WIN** | 0.008 | disjoint | -36.1% | +12.0% |

## Detailed Results: `wasmtime-aot-warm`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 455.0 | 1106.9 | +143.27% | **WIN** | 0.008 | disjoint | - | +48.4% |
| regex_nfa | 1486.0 | 3394.9 | +128.46% | **WIN** | 0.008 | disjoint | - | -2.6% |
| utf8_base64 | 1027.3 | 2817.9 | +174.30% | **WIN** | 0.008 | disjoint | - | +14.5% |
| lz77_codec | 759.4 | 2902.2 | +282.17% | **WIN** | 0.008 | disjoint | - | -18.0% |
| huffman | 376.8 | 2509.6 | +566.03% | **WIN** | 0.008 | disjoint | - | +15.2% |
| bwt_rle | 854.6 | 2410.0 | +182.00% | **WIN** | 0.008 | disjoint | - | +29.3% |
| chacha_poly | 1864.3 | 3671.5 | +96.94% | **WIN** | 0.008 | disjoint | - | +39.7% |
| blake2_sip | 2133.5 | 3981.5 | +86.62% | **WIN** | 0.008 | disjoint | - | +26.8% |
| bignum_rsa | 2930.1 | 4058.1 | +38.50% | **WIN** | 0.008 | disjoint | - | +6.5% |
| sort_suite | 968.8 | 2086.3 | +115.35% | **WIN** | 0.008 | disjoint | - | +0.7% |
| graph_dijkstra | 430.0 | 1340.5 | +211.74% | **WIN** | 0.008 | disjoint | - | +15.2% |
| rbtree_hash | 844.0 | 1265.7 | +49.96% | **WIN** | 0.008 | disjoint | - | +2.9% |
| bytecode_vm | 617.8 | 1190.2 | +92.65% | **WIN** | 0.008 | disjoint | - | -4.8% |
| bf_interp | 585.2 | 2342.3 | +300.26% | **WIN** | 0.008 | disjoint | - | +136.3% |
| lisp_eval | 580.8 | 1388.0 | +138.98% | **WIN** | 0.008 | disjoint | - | +16.6% |
| fft_radix2 | 1059.9 | 2384.6 | +124.98% | **WIN** | 0.008 | disjoint | - | +62.1% |
| gemm_lu | 601.7 | 1297.6 | +115.66% | **WIN** | 0.008 | disjoint | - | +28.0% |
| raytrace | 757.6 | 1701.3 | +124.56% | **WIN** | 0.008 | disjoint | - | +46.0% |
| nbody_mandel | 804.8 | 1958.7 | +143.38% | **WIN** | 0.008 | disjoint | - | -3.5% |
| img_conv_simd | 1292.7 | 2957.6 | +128.79% | **WIN** | 0.008 | disjoint | - | +46.8% |
| q8_matmul | 490.6 | 2422.1 | +393.70% | **WIN** | 0.008 | disjoint | - | -21.9% |
| mem_scan_simd | 2037.0 | 4454.7 | +118.69% | **WIN** | 0.008 | disjoint | - | +97.5% |
| code_footprint | 796.6 | 1077.7 | +35.29% | **WIN** | 0.008 | disjoint | - | +54.4% |
| page_straddle | 884.0 | 1247.6 | +41.13% | **WIN** | 0.008 | disjoint | - | +13.9% |
| smc_icache | 781.1 | 1274.4 | +63.15% | **WIN** | 0.008 | disjoint | - | +50.7% |
| bitfield_w32_o0 | 1394.6 | 2670.7 | +91.50% | **WIN** | 0.008 | disjoint | - | +1.8% |
| bitfield_w32_o2 | 1598.7 | 2961.6 | +85.25% | **WIN** | 0.008 | disjoint | - | -0.8% |
| protocol_fsm | 920.4 | 1747.6 | +89.87% | **WIN** | 0.008 | disjoint | - | +18.3% |
| cpp_stl_eh | 519.4 | 992.1 | +91.01% | **WIN** | 0.008 | disjoint | - | +29.2% |
| zig_std_vec | 644.2 | 1247.7 | +93.68% | **WIN** | 0.008 | disjoint | - | +47.0% |
| e2e_sqlite | 452.4 | 858.2 | +89.70% | **WIN** | 0.008 | disjoint | - | +4.0% |
| e2e_quickjs | 515.9 | 961.5 | +86.37% | **WIN** | 0.008 | disjoint | - | +23.4% |
| e2e_zstd | 1353.8 | 2199.8 | +62.49% | **WIN** | 0.008 | disjoint | - | +4.6% |
| e2e_compiler_vm | 1490.6 | 2287.1 | +53.43% | **WIN** | 0.008 | disjoint | - | +21.0% |
| e2e_http_crypto_pipeline | 1463.6 | 3004.5 | +105.28% | **WIN** | 0.008 | disjoint | - | +27.3% |
| e2e_graphics_png | 1523.5 | 3019.6 | +98.20% | **WIN** | 0.008 | disjoint | - | -4.0% |
| e2e_kv_engine | 1177.9 | 2293.4 | +94.70% | **WIN** | 0.008 | disjoint | - | +50.2% |
| e2e_transformer | 894.1 | 2287.5 | +155.84% | **WIN** | 0.008 | disjoint | - | +28.4% |
| e2e_chess | 814.2 | 1975.5 | +142.63% | **WIN** | 0.008 | disjoint | - | +15.4% |
| core/sieve+fib | 2526.2 | 4205.0 | +66.46% | **WIN** | 0.008 | disjoint | - | +31.2% |
| core/kbench-mem | 3461.4 | 4957.2 | +43.21% | **WIN** | 0.008 | disjoint | - | +24.1% |
| core/kbench-fib | 2333.4 | 4127.7 | +76.90% | **WIN** | 0.008 | disjoint | - | -6.7% |
| core/kbench-fp | 1362.1 | 2331.5 | +71.17% | **WIN** | 0.008 | disjoint | - | +6.0% |
| core/kbench-sha | 4736.6 | 7674.1 | +62.02% | **WIN** | 0.008 | disjoint | - | +27.5% |
| core/kbench-interp | 3102.6 | 4166.8 | +34.30% | **WIN** | 0.008 | disjoint | - | +12.0% |

