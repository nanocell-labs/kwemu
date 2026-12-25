# Benchmark A/B Comparison

- **Baseline**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/baseline.json` (a7d989dfecf0, 2026-12-25T18:35:26.941Z)
- **Candidate**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v6.json` (0a57335a28f5, 2026-12-25T23:10:17.338Z)
- **Significance criteria**: Mann-Whitney U `p <= 0.05` (or disjoint IQRs) AND `|delta| >= max(1.5%, 1.5 * max(CV%))`

## Backend Summary

| Backend | Geomean Speedup | Geomean Delta | WIN | REG | Noise (~) | Compile Time Delta | JIT Bytes Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native` | **1.170x** | **+17.02%** | 38 | 0 | 7 | - | - |
| `wasmtime-winch` | **1.909x** | **+90.86%** | 45 | 0 | 0 | -25.64% | +13.73% |
| `wasmtime-cranelift` | **2.321x** | **+132.10%** | 45 | 0 | 0 | -58.81% | +20.06% |
| `wasmtime-aot-cold` | **2.386x** | **+138.62%** | 45 | 0 | 0 | -59.31% | +19.52% |
| `wasmtime-aot-warm` | **2.084x** | **+108.40%** | 45 | 0 | 0 | - | +19.52% |

## Detailed Results: `native`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 449.2 | 640.3 | +42.54% | **WIN** | 0.008 | disjoint | - | - |
| regex_nfa | 562.2 | 867.5 | +54.30% | **WIN** | 0.008 | disjoint | - | - |
| utf8_base64 | 555.0 | 741.6 | +33.62% | **WIN** | 0.008 | disjoint | - | - |
| lz77_codec | 509.1 | 714.1 | +40.27% | **WIN** | 0.008 | disjoint | - | - |
| huffman | 513.0 | 694.9 | +35.46% | **WIN** | 0.008 | disjoint | - | - |
| bwt_rle | 477.0 | 677.6 | +42.05% | **WIN** | 0.008 | disjoint | - | - |
| chacha_poly | 448.9 | 666.0 | +48.36% | **WIN** | 0.008 | disjoint | - | - |
| blake2_sip | 481.2 | 686.5 | +42.66% | **WIN** | 0.008 | disjoint | - | - |
| bignum_rsa | 464.0 | 660.5 | +42.35% | **WIN** | 0.008 | disjoint | - | - |
| sort_suite | 531.9 | 694.2 | +30.51% | **WIN** | 0.008 | disjoint | - | - |
| graph_dijkstra | 482.3 | 618.6 | +28.26% | **WIN** | 0.008 | disjoint | - | - |
| rbtree_hash | 600.6 | 631.5 | +5.14% | **WIN** | 0.008 | disjoint | - | - |
| bytecode_vm | 454.4 | 464.3 | +2.18% | ~ | 0.310 | overlap | - | - |
| bf_interp | 691.9 | 750.8 | +8.51% | **WIN** | 0.032 | disjoint | - | - |
| lisp_eval | 583.8 | 611.4 | +4.73% | ~ | 0.056 | disjoint | - | - |
| fft_radix2 | 153.6 | 176.4 | +14.84% | **WIN** | 0.016 | disjoint | - | - |
| gemm_lu | 128.9 | 134.0 | +3.96% | **WIN** | 0.008 | disjoint | - | - |
| raytrace | 133.2 | 148.6 | +11.56% | ~ | 0.095 | disjoint | - | - |
| nbody_mandel | 152.6 | 160.5 | +5.18% | **WIN** | 0.008 | disjoint | - | - |
| img_conv_simd | 290.5 | 338.2 | +16.42% | **WIN** | 0.008 | disjoint | - | - |
| q8_matmul | 127.9 | 140.5 | +9.85% | **WIN** | 0.016 | disjoint | - | - |
| mem_scan_simd | 423.0 | 519.1 | +22.72% | **WIN** | 0.012 | disjoint | - | - |
| code_footprint | 448.1 | 496.8 | +10.87% | **WIN** | 0.008 | disjoint | - | - |
| page_straddle | 578.8 | 638.2 | +10.26% | **WIN** | 0.032 | disjoint | - | - |
| smc_icache | 574.5 | 683.3 | +18.94% | **WIN** | 0.008 | disjoint | - | - |
| bitfield_w32_o0 | 600.0 | 658.0 | +9.67% | **WIN** | 0.008 | disjoint | - | - |
| bitfield_w32_o2 | 600.7 | 741.3 | +23.41% | **WIN** | 0.008 | disjoint | - | - |
| protocol_fsm | 625.1 | 665.8 | +6.51% | **WIN** | 0.032 | disjoint | - | - |
| cpp_stl_eh | 520.3 | 549.6 | +5.63% | **WIN** | 0.016 | disjoint | - | - |
| zig_std_vec | 548.8 | 609.8 | +11.12% | **WIN** | 0.008 | disjoint | - | - |
| e2e_sqlite | 541.7 | 552.5 | +1.99% | ~ | 0.222 | overlap | - | - |
| e2e_quickjs | 480.9 | 502.3 | +4.45% | ~ | 0.056 | disjoint | - | - |
| e2e_zstd | 718.5 | 751.7 | +4.62% | **WIN** | 0.008 | disjoint | - | - |
| e2e_compiler_vm | 618.1 | 649.1 | +5.02% | **WIN** | 0.008 | disjoint | - | - |
| e2e_http_crypto_pipeline | 758.8 | 775.7 | +2.23% | **WIN** | 0.008 | disjoint | - | - |
| e2e_graphics_png | 269.0 | 282.6 | +5.06% | **WIN** | 0.008 | disjoint | - | - |
| e2e_kv_engine | 735.0 | 759.9 | +3.39% | **WIN** | 0.032 | disjoint | - | - |
| e2e_transformer | 155.9 | 167.4 | +7.38% | **WIN** | 0.008 | disjoint | - | - |
| e2e_chess | 579.7 | 606.2 | +4.57% | **WIN** | 0.008 | disjoint | - | - |
| core/sieve+fib | 791.3 | 959.8 | +21.29% | **WIN** | 0.016 | disjoint | - | - |
| core/kbench-mem | 769.3 | 988.6 | +28.51% | **WIN** | 0.008 | disjoint | - | - |
| core/kbench-fib | 536.6 | 731.0 | +36.23% | **WIN** | 0.008 | disjoint | - | - |
| core/kbench-fp | 321.6 | 341.7 | +6.25% | ~ | 0.056 | disjoint | - | - |
| core/kbench-sha | 681.1 | 887.0 | +30.23% | **WIN** | 0.008 | disjoint | - | - |
| core/kbench-interp | 552.0 | 574.0 | +3.99% | ~ | 0.222 | overlap | - | - |

## Detailed Results: `wasmtime-winch`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 148.2 | 349.6 | +135.90% | **WIN** | 0.008 | disjoint | -46.2% | +12.1% |
| regex_nfa | 446.1 | 1030.3 | +130.96% | **WIN** | 0.008 | disjoint | -43.4% | +5.4% |
| utf8_base64 | 373.6 | 1275.6 | +241.43% | **WIN** | 0.008 | disjoint | -61.7% | -45.8% |
| lz77_codec | 337.9 | 754.2 | +123.20% | **WIN** | 0.008 | disjoint | -39.1% | +13.3% |
| huffman | 455.8 | 816.3 | +79.09% | **WIN** | 0.008 | disjoint | -36.1% | +29.6% |
| bwt_rle | 366.7 | 692.6 | +88.87% | **WIN** | 0.008 | disjoint | -37.0% | +40.0% |
| chacha_poly | 761.1 | 1464.2 | +92.38% | **WIN** | 0.008 | disjoint | -44.6% | +22.8% |
| blake2_sip | 897.4 | 1462.5 | +62.97% | **WIN** | 0.008 | disjoint | -47.4% | +6.5% |
| bignum_rsa | 546.4 | 1002.6 | +83.49% | **WIN** | 0.008 | disjoint | -60.0% | -20.3% |
| sort_suite | 402.7 | 827.7 | +105.54% | **WIN** | 0.008 | disjoint | -48.0% | -5.2% |
| graph_dijkstra | 210.3 | 530.2 | +152.12% | **WIN** | 0.008 | disjoint | -42.7% | +24.5% |
| rbtree_hash | 321.3 | 513.4 | +59.79% | **WIN** | 0.008 | disjoint | -20.7% | +25.6% |
| bytecode_vm | 215.5 | 390.2 | +81.07% | **WIN** | 0.008 | disjoint | +4.3% | +43.8% |
| bf_interp | 248.9 | 644.1 | +158.78% | **WIN** | 0.008 | disjoint | +21.0% | +118.9% |
| lisp_eval | 218.3 | 346.9 | +58.91% | **WIN** | 0.008 | disjoint | -16.6% | +52.2% |
| fft_radix2 | 165.0 | 366.4 | +122.06% | **WIN** | 0.012 | disjoint | -27.8% | +3.6% |
| gemm_lu | 102.8 | 219.9 | +113.91% | **WIN** | 0.008 | disjoint | -30.3% | -7.6% |
| raytrace | 143.3 | 257.6 | +79.76% | **WIN** | 0.008 | disjoint | -35.0% | -18.7% |
| nbody_mandel | 130.9 | 249.4 | +90.53% | **WIN** | 0.008 | disjoint | -38.7% | -31.3% |
| img_conv_simd | 643.7 | 1011.2 | +57.09% | **WIN** | 0.008 | disjoint | -21.0% | +35.5% |
| q8_matmul | 246.7 | 616.0 | +149.70% | **WIN** | 0.008 | disjoint | -49.7% | -39.8% |
| mem_scan_simd | 744.2 | 1303.7 | +75.18% | **WIN** | 0.008 | disjoint | -26.1% | +20.3% |
| code_footprint | 326.2 | 524.6 | +60.82% | **WIN** | 0.008 | disjoint | -32.1% | +4.6% |
| page_straddle | 350.7 | 464.0 | +32.31% | **WIN** | 0.008 | disjoint | -30.4% | +17.3% |
| smc_icache | 224.1 | 321.4 | +43.42% | **WIN** | 0.008 | disjoint | -20.5% | +47.5% |
| bitfield_w32_o0 | 388.5 | 936.2 | +140.98% | **WIN** | 0.008 | disjoint | -50.3% | +3.7% |
| bitfield_w32_o2 | 480.2 | 1619.7 | +237.30% | **WIN** | 0.008 | disjoint | -30.6% | -4.8% |
| protocol_fsm | 263.3 | 458.3 | +74.06% | **WIN** | 0.008 | disjoint | -35.3% | -6.1% |
| cpp_stl_eh | 203.7 | 319.5 | +56.85% | **WIN** | 0.008 | disjoint | -28.8% | +5.2% |
| zig_std_vec | 275.8 | 434.1 | +57.40% | **WIN** | 0.008 | disjoint | -21.5% | +18.5% |
| e2e_sqlite | 149.0 | 287.7 | +93.09% | **WIN** | 0.008 | disjoint | -19.8% | +18.7% |
| e2e_quickjs | 183.1 | 319.8 | +74.66% | **WIN** | 0.008 | disjoint | -13.1% | +27.5% |
| e2e_zstd | 456.6 | 760.7 | +66.60% | **WIN** | 0.008 | disjoint | -21.2% | +11.0% |
| e2e_compiler_vm | 344.0 | 744.7 | +116.48% | **WIN** | 0.008 | disjoint | -10.0% | +42.8% |
| e2e_http_crypto_pipeline | 505.8 | 868.5 | +71.71% | **WIN** | 0.008 | disjoint | -21.3% | +26.9% |
| e2e_graphics_png | 421.3 | 702.6 | +66.77% | **WIN** | 0.008 | disjoint | -27.6% | -11.5% |
| e2e_kv_engine | 414.2 | 742.6 | +79.29% | **WIN** | 0.008 | disjoint | -22.7% | +23.3% |
| e2e_transformer | 328.9 | 501.1 | +52.36% | **WIN** | 0.008 | disjoint | -24.6% | -1.4% |
| e2e_chess | 265.5 | 556.5 | +109.60% | **WIN** | 0.008 | disjoint | -3.9% | +29.1% |
| core/sieve+fib | 793.7 | 1281.9 | +61.51% | **WIN** | 0.008 | disjoint | -27.4% | +38.9% |
| core/kbench-mem | 888.3 | 1715.9 | +93.17% | **WIN** | 0.008 | disjoint | -30.9% | +22.4% |
| core/kbench-fib | 684.1 | 1250.8 | +82.84% | **WIN** | 0.008 | disjoint | -21.5% | -8.2% |
| core/kbench-fp | 183.4 | 358.4 | +95.42% | **WIN** | 0.008 | disjoint | -34.9% | -19.8% |
| core/kbench-sha | 1536.5 | 2341.9 | +52.42% | **WIN** | 0.008 | disjoint | -16.2% | +28.7% |
| core/kbench-interp | 580.5 | 1236.5 | +113.01% | **WIN** | 0.008 | disjoint | -84.6% | -76.4% |

## Detailed Results: `wasmtime-cranelift`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 188.3 | 539.1 | +186.30% | **WIN** | 0.008 | disjoint | -67.8% | +50.9% |
| regex_nfa | 777.9 | 2395.8 | +207.98% | **WIN** | 0.008 | disjoint | -73.8% | +0.3% |
| utf8_base64 | 717.6 | 2016.3 | +180.98% | **WIN** | 0.008 | disjoint | -66.7% | +16.0% |
| lz77_codec | 470.0 | 1677.6 | +256.94% | **WIN** | 0.008 | disjoint | -70.2% | -17.3% |
| huffman | 257.8 | 1470.6 | +470.44% | **WIN** | 0.008 | disjoint | -62.1% | +16.5% |
| bwt_rle | 522.7 | 1347.0 | +157.70% | **WIN** | 0.008 | disjoint | -58.6% | +30.4% |
| chacha_poly | 840.6 | 2596.4 | +208.87% | **WIN** | 0.008 | disjoint | -81.4% | +40.3% |
| blake2_sip | 1304.8 | 2773.8 | +112.58% | **WIN** | 0.008 | disjoint | -63.0% | +28.2% |
| bignum_rsa | 1214.7 | 2910.6 | +139.61% | **WIN** | 0.008 | disjoint | -77.1% | +7.0% |
| sort_suite | 575.3 | 1362.2 | +136.78% | **WIN** | 0.008 | disjoint | -66.6% | +0.8% |
| graph_dijkstra | 252.4 | 783.5 | +210.42% | **WIN** | 0.008 | disjoint | -63.9% | +16.2% |
| rbtree_hash | 351.3 | 683.5 | +94.56% | **WIN** | 0.008 | disjoint | -58.5% | +4.3% |
| bytecode_vm | 372.7 | 806.2 | +116.31% | **WIN** | 0.008 | disjoint | -50.8% | -3.1% |
| bf_interp | 447.6 | 1453.4 | +224.71% | **WIN** | 0.008 | disjoint | -4.0% | +154.1% |
| lisp_eval | 350.0 | 919.9 | +162.83% | **WIN** | 0.008 | disjoint | -64.1% | +18.6% |
| fft_radix2 | 652.2 | 1550.9 | +137.80% | **WIN** | 0.008 | disjoint | -53.2% | +64.9% |
| gemm_lu | 254.2 | 685.7 | +169.75% | **WIN** | 0.008 | disjoint | -63.2% | +24.6% |
| raytrace | 421.1 | 902.1 | +114.22% | **WIN** | 0.008 | disjoint | -52.2% | +47.3% |
| nbody_mandel | 302.4 | 910.8 | +201.19% | **WIN** | 0.008 | disjoint | -74.0% | -1.4% |
| img_conv_simd | 542.0 | 1291.5 | +138.28% | **WIN** | 0.008 | disjoint | -55.1% | +48.1% |
| q8_matmul | 202.7 | 738.2 | +264.18% | **WIN** | 0.008 | disjoint | -64.6% | -21.5% |
| mem_scan_simd | 1465.8 | 3293.2 | +124.67% | **WIN** | 0.008 | disjoint | -18.3% | +97.6% |
| code_footprint | 440.0 | 660.9 | +50.20% | **WIN** | 0.008 | disjoint | -27.9% | +54.4% |
| page_straddle | 609.8 | 1017.7 | +66.89% | **WIN** | 0.008 | disjoint | -40.4% | +14.3% |
| smc_icache | 469.9 | 662.0 | +40.88% | **WIN** | 0.008 | disjoint | -5.2% | +49.4% |
| bitfield_w32_o0 | 764.6 | 1946.3 | +154.55% | **WIN** | 0.008 | disjoint | -75.6% | +5.8% |
| bitfield_w32_o2 | 796.3 | 1623.2 | +103.84% | **WIN** | 0.008 | disjoint | -56.8% | +10.0% |
| protocol_fsm | 482.4 | 959.0 | +98.80% | **WIN** | 0.008 | disjoint | -50.9% | +19.9% |
| cpp_stl_eh | 193.4 | 454.5 | +135.01% | **WIN** | 0.008 | disjoint | -61.9% | +30.9% |
| zig_std_vec | 269.7 | 500.1 | +85.43% | **WIN** | 0.008 | disjoint | -45.4% | +48.6% |
| e2e_sqlite | 192.7 | 433.4 | +124.91% | **WIN** | 0.008 | disjoint | -62.2% | +5.8% |
| e2e_quickjs | 243.0 | 483.4 | +98.93% | **WIN** | 0.008 | disjoint | -54.2% | +25.0% |
| e2e_zstd | 502.0 | 996.3 | +98.47% | **WIN** | 0.008 | disjoint | -55.8% | +6.1% |
| e2e_compiler_vm | 744.1 | 1394.4 | +87.39% | **WIN** | 0.008 | disjoint | -56.2% | +23.2% |
| e2e_http_crypto_pipeline | 842.9 | 1778.9 | +111.05% | **WIN** | 0.008 | disjoint | -60.1% | +29.0% |
| e2e_graphics_png | 693.6 | 1784.8 | +157.32% | **WIN** | 0.008 | disjoint | -69.6% | -1.9% |
| e2e_kv_engine | 717.9 | 1510.4 | +110.39% | **WIN** | 0.008 | disjoint | -55.0% | +51.5% |
| e2e_transformer | 488.3 | 1190.4 | +143.78% | **WIN** | 0.008 | disjoint | -53.1% | +30.8% |
| e2e_chess | 593.6 | 1488.3 | +150.72% | **WIN** | 0.008 | disjoint | -63.8% | +15.4% |
| core/sieve+fib | 1435.0 | 3215.7 | +124.09% | **WIN** | 0.008 | disjoint | -65.1% | +32.1% |
| core/kbench-mem | 2593.1 | 4001.5 | +54.31% | **WIN** | 0.012 | disjoint | -25.8% | +24.1% |
| core/kbench-fib | 1500.1 | 2701.0 | +80.05% | **WIN** | 0.008 | disjoint | -35.9% | -6.8% |
| core/kbench-fp | 780.0 | 1416.7 | +81.63% | **WIN** | 0.008 | disjoint | -42.6% | +9.7% |
| core/kbench-sha | 3054.2 | 5561.9 | +82.11% | **WIN** | 0.008 | disjoint | -43.1% | +29.3% |
| core/kbench-interp | 2091.9 | 3609.4 | +72.54% | **WIN** | 0.008 | disjoint | -33.3% | +12.6% |

## Detailed Results: `wasmtime-aot-cold`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 188.6 | 517.1 | +174.18% | **WIN** | 0.008 | disjoint | -66.2% | +50.4% |
| regex_nfa | 757.9 | 2368.3 | +212.48% | **WIN** | 0.008 | disjoint | -74.6% | -0.2% |
| utf8_base64 | 712.6 | 1947.3 | +173.27% | **WIN** | 0.008 | disjoint | -66.6% | +15.4% |
| lz77_codec | 452.4 | 1686.3 | +272.75% | **WIN** | 0.008 | disjoint | -70.7% | -17.7% |
| huffman | 262.9 | 1452.3 | +452.42% | **WIN** | 0.008 | disjoint | -61.8% | +15.6% |
| bwt_rle | 517.1 | 1325.7 | +156.37% | **WIN** | 0.008 | disjoint | -58.1% | +29.5% |
| chacha_poly | 827.6 | 2505.5 | +202.74% | **WIN** | 0.008 | disjoint | -81.0% | +39.8% |
| blake2_sip | 1238.0 | 2784.1 | +124.89% | **WIN** | 0.008 | disjoint | -64.7% | +27.6% |
| bignum_rsa | 1179.2 | 2886.3 | +144.77% | **WIN** | 0.008 | disjoint | -76.1% | +6.8% |
| sort_suite | 557.1 | 1404.7 | +152.15% | **WIN** | 0.008 | disjoint | -67.2% | +0.9% |
| graph_dijkstra | 252.3 | 771.7 | +205.87% | **WIN** | 0.008 | disjoint | -63.5% | +15.3% |
| rbtree_hash | 331.8 | 679.4 | +104.76% | **WIN** | 0.008 | disjoint | -59.1% | +3.8% |
| bytecode_vm | 371.8 | 810.3 | +117.94% | **WIN** | 0.008 | disjoint | -48.0% | -4.0% |
| bf_interp | 464.4 | 1437.3 | +209.50% | **WIN** | 0.008 | disjoint | +8.3% | +153.1% |
| lisp_eval | 351.9 | 937.2 | +166.33% | **WIN** | 0.008 | disjoint | -64.0% | +17.6% |
| fft_radix2 | 591.5 | 1546.6 | +161.47% | **WIN** | 0.008 | disjoint | -57.7% | +64.5% |
| gemm_lu | 268.6 | 679.5 | +152.98% | **WIN** | 0.008 | disjoint | -60.5% | +23.9% |
| raytrace | 378.7 | 862.6 | +127.78% | **WIN** | 0.008 | disjoint | -53.7% | +47.0% |
| nbody_mandel | 281.5 | 919.6 | +226.68% | **WIN** | 0.008 | disjoint | -75.4% | -1.5% |
| img_conv_simd | 507.5 | 1302.2 | +156.59% | **WIN** | 0.008 | disjoint | -58.4% | +47.0% |
| q8_matmul | 207.1 | 771.2 | +272.38% | **WIN** | 0.008 | disjoint | -66.7% | -21.9% |
| mem_scan_simd | 1385.3 | 3256.2 | +135.05% | **WIN** | 0.008 | disjoint | -20.7% | +97.6% |
| code_footprint | 427.8 | 680.6 | +59.09% | **WIN** | 0.008 | disjoint | -33.1% | +54.9% |
| page_straddle | 605.0 | 1033.2 | +70.78% | **WIN** | 0.008 | disjoint | -44.5% | +13.8% |
| smc_icache | 354.8 | 636.8 | +79.48% | **WIN** | 0.008 | disjoint | -9.5% | +50.7% |
| bitfield_w32_o0 | 732.6 | 1842.1 | +151.45% | **WIN** | 0.008 | disjoint | -74.9% | +5.4% |
| bitfield_w32_o2 | 802.7 | 1689.6 | +110.49% | **WIN** | 0.008 | disjoint | -57.8% | +10.0% |
| protocol_fsm | 457.9 | 1008.1 | +120.16% | **WIN** | 0.008 | disjoint | -54.6% | +19.3% |
| cpp_stl_eh | 189.9 | 465.4 | +145.08% | **WIN** | 0.008 | disjoint | -63.0% | +30.4% |
| zig_std_vec | 252.9 | 510.2 | +101.74% | **WIN** | 0.008 | disjoint | -49.0% | +47.7% |
| e2e_sqlite | 190.5 | 430.3 | +125.88% | **WIN** | 0.008 | disjoint | -62.5% | +5.2% |
| e2e_quickjs | 239.4 | 486.2 | +103.09% | **WIN** | 0.008 | disjoint | -54.1% | +24.4% |
| e2e_zstd | 471.7 | 968.9 | +105.41% | **WIN** | 0.008 | disjoint | -57.0% | +5.4% |
| e2e_compiler_vm | 713.3 | 1420.5 | +99.14% | **WIN** | 0.008 | disjoint | -58.2% | +22.2% |
| e2e_http_crypto_pipeline | 802.4 | 1807.8 | +125.30% | **WIN** | 0.008 | disjoint | -60.8% | +28.5% |
| e2e_graphics_png | 748.8 | 1721.6 | +129.91% | **WIN** | 0.008 | disjoint | -65.6% | -2.2% |
| e2e_kv_engine | 722.4 | 1491.2 | +106.42% | **WIN** | 0.008 | disjoint | -53.3% | +51.0% |
| e2e_transformer | 444.1 | 1185.5 | +166.94% | **WIN** | 0.008 | disjoint | -57.0% | +30.5% |
| e2e_chess | 577.1 | 1519.3 | +163.26% | **WIN** | 0.008 | disjoint | -65.8% | +14.9% |
| core/sieve+fib | 1340.9 | 3127.9 | +133.27% | **WIN** | 0.012 | disjoint | -67.1% | +31.6% |
| core/kbench-mem | 2413.0 | 3931.6 | +62.93% | **WIN** | 0.008 | disjoint | -25.9% | +24.2% |
| core/kbench-fib | 1421.4 | 2578.0 | +81.37% | **WIN** | 0.008 | disjoint | -33.2% | -6.7% |
| core/kbench-fp | 791.1 | 1423.1 | +79.89% | **WIN** | 0.008 | disjoint | -45.5% | +9.1% |
| core/kbench-sha | 3051.2 | 5491.6 | +79.98% | **WIN** | 0.008 | disjoint | -43.5% | +28.9% |
| core/kbench-interp | 2121.7 | 3686.1 | +73.73% | **WIN** | 0.008 | disjoint | -36.6% | +11.7% |

## Detailed Results: `wasmtime-aot-warm`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 455.0 | 1116.3 | +145.34% | **WIN** | 0.008 | disjoint | - | +50.4% |
| regex_nfa | 1486.0 | 3509.8 | +136.19% | **WIN** | 0.008 | disjoint | - | -0.2% |
| utf8_base64 | 1027.3 | 2806.3 | +173.17% | **WIN** | 0.008 | disjoint | - | +15.4% |
| lz77_codec | 759.4 | 2903.9 | +282.39% | **WIN** | 0.008 | disjoint | - | -17.7% |
| huffman | 376.8 | 2494.9 | +562.13% | **WIN** | 0.008 | disjoint | - | +15.6% |
| bwt_rle | 854.6 | 2339.2 | +173.72% | **WIN** | 0.008 | disjoint | - | +29.5% |
| chacha_poly | 1864.3 | 3618.0 | +94.07% | **WIN** | 0.008 | disjoint | - | +39.8% |
| blake2_sip | 2133.5 | 3968.2 | +85.99% | **WIN** | 0.008 | disjoint | - | +27.6% |
| bignum_rsa | 2930.1 | 4079.9 | +39.24% | **WIN** | 0.008 | disjoint | - | +6.8% |
| sort_suite | 968.8 | 2093.1 | +116.05% | **WIN** | 0.008 | disjoint | - | +0.9% |
| graph_dijkstra | 430.0 | 1343.0 | +212.33% | **WIN** | 0.008 | disjoint | - | +15.3% |
| rbtree_hash | 844.0 | 1265.8 | +49.98% | **WIN** | 0.008 | disjoint | - | +3.8% |
| bytecode_vm | 617.8 | 1196.7 | +93.70% | **WIN** | 0.008 | disjoint | - | -4.0% |
| bf_interp | 585.2 | 2267.4 | +287.46% | **WIN** | 0.008 | disjoint | - | +153.1% |
| lisp_eval | 580.8 | 1395.6 | +140.29% | **WIN** | 0.008 | disjoint | - | +17.6% |
| fft_radix2 | 1059.9 | 2303.4 | +117.32% | **WIN** | 0.008 | disjoint | - | +64.5% |
| gemm_lu | 601.7 | 1329.1 | +120.89% | **WIN** | 0.008 | disjoint | - | +23.9% |
| raytrace | 757.6 | 1605.4 | +111.91% | **WIN** | 0.008 | disjoint | - | +47.0% |
| nbody_mandel | 804.8 | 1807.4 | +124.58% | **WIN** | 0.008 | disjoint | - | -1.5% |
| img_conv_simd | 1292.7 | 2955.2 | +128.61% | **WIN** | 0.008 | disjoint | - | +47.0% |
| q8_matmul | 490.6 | 2416.9 | +392.64% | **WIN** | 0.008 | disjoint | - | -21.9% |
| mem_scan_simd | 2037.0 | 4448.1 | +118.37% | **WIN** | 0.008 | disjoint | - | +97.6% |
| code_footprint | 796.6 | 1110.3 | +39.38% | **WIN** | 0.008 | disjoint | - | +54.9% |
| page_straddle | 884.0 | 1213.6 | +37.29% | **WIN** | 0.008 | disjoint | - | +13.8% |
| smc_icache | 781.1 | 1235.9 | +58.23% | **WIN** | 0.008 | disjoint | - | +50.7% |
| bitfield_w32_o0 | 1394.6 | 2608.9 | +87.07% | **WIN** | 0.008 | disjoint | - | +5.4% |
| bitfield_w32_o2 | 1598.7 | 2696.5 | +68.67% | **WIN** | 0.008 | disjoint | - | +10.0% |
| protocol_fsm | 920.4 | 1756.9 | +90.88% | **WIN** | 0.008 | disjoint | - | +19.3% |
| cpp_stl_eh | 519.4 | 992.7 | +91.12% | **WIN** | 0.008 | disjoint | - | +30.4% |
| zig_std_vec | 644.2 | 1245.4 | +93.33% | **WIN** | 0.008 | disjoint | - | +47.7% |
| e2e_sqlite | 452.4 | 849.3 | +87.73% | **WIN** | 0.008 | disjoint | - | +5.2% |
| e2e_quickjs | 515.9 | 950.4 | +84.22% | **WIN** | 0.008 | disjoint | - | +24.4% |
| e2e_zstd | 1353.8 | 2196.6 | +62.25% | **WIN** | 0.008 | disjoint | - | +5.4% |
| e2e_compiler_vm | 1490.6 | 2296.0 | +54.03% | **WIN** | 0.008 | disjoint | - | +22.2% |
| e2e_http_crypto_pipeline | 1463.6 | 2914.1 | +99.10% | **WIN** | 0.008 | disjoint | - | +28.5% |
| e2e_graphics_png | 1523.5 | 3020.2 | +98.24% | **WIN** | 0.008 | disjoint | - | -2.2% |
| e2e_kv_engine | 1177.9 | 2302.8 | +95.50% | **WIN** | 0.008 | disjoint | - | +51.0% |
| e2e_transformer | 894.1 | 2270.4 | +153.93% | **WIN** | 0.008 | disjoint | - | +30.5% |
| e2e_chess | 814.2 | 1987.6 | +144.12% | **WIN** | 0.008 | disjoint | - | +14.9% |
| core/sieve+fib | 2526.2 | 4235.5 | +67.66% | **WIN** | 0.008 | disjoint | - | +31.6% |
| core/kbench-mem | 3461.4 | 4879.7 | +40.97% | **WIN** | 0.008 | disjoint | - | +24.2% |
| core/kbench-fib | 2333.4 | 4132.0 | +77.08% | **WIN** | 0.008 | disjoint | - | -6.7% |
| core/kbench-fp | 1362.1 | 2274.9 | +67.01% | **WIN** | 0.008 | disjoint | - | +9.1% |
| core/kbench-sha | 4736.6 | 7218.3 | +52.39% | **WIN** | 0.008 | disjoint | - | +28.9% |
| core/kbench-interp | 3102.6 | 4141.7 | +33.49% | **WIN** | 0.008 | disjoint | - | +11.7% |

