# Benchmark A/B Comparison

- **Baseline**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/baseline.json` (a7d989dfecf0, 2026-12-25T18:35:26.941Z)
- **Candidate**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v8.json` (c3aa7cea0a96, 2026-12-26T06:07:05.915Z)
- **Significance criteria**: Mann-Whitney U `p <= 0.05` (or disjoint IQRs) AND `|delta| >= max(1.5%, 1.5 * max(CV%))`

## Backend Summary

| Backend | Geomean Speedup | Geomean Delta | WIN | REG | Noise (~) | Compile Time Delta | JIT Bytes Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native` | **1.406x** | **+40.65%** | 44 | 0 | 1 | - | - |
| `wasmtime-winch` | **2.068x** | **+106.84%** | 45 | 0 | 0 | -25.36% | +3.76% |
| `wasmtime-cranelift` | **2.333x** | **+133.27%** | 44 | 0 | 1 | -58.91% | +8.86% |
| `wasmtime-aot-cold` | **2.378x** | **+137.79%** | 45 | 0 | 0 | -58.95% | +8.51% |
| `wasmtime-aot-warm` | **2.271x** | **+127.14%** | 44 | 0 | 1 | - | +8.51% |

## Detailed Results: `native`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 449.2 | 786.9 | +75.18% | **WIN** | 0.012 | disjoint | - | - |
| regex_nfa | 562.2 | 1046.1 | +86.07% | **WIN** | 0.008 | disjoint | - | - |
| utf8_base64 | 555.0 | 931.2 | +67.78% | **WIN** | 0.008 | disjoint | - | - |
| lz77_codec | 509.1 | 910.4 | +78.83% | **WIN** | 0.008 | disjoint | - | - |
| huffman | 513.0 | 825.6 | +60.94% | **WIN** | 0.008 | disjoint | - | - |
| bwt_rle | 477.0 | 766.6 | +60.71% | **WIN** | 0.008 | disjoint | - | - |
| chacha_poly | 448.9 | 779.3 | +73.60% | **WIN** | 0.008 | disjoint | - | - |
| blake2_sip | 481.2 | 829.8 | +72.44% | **WIN** | 0.008 | disjoint | - | - |
| bignum_rsa | 464.0 | 750.8 | +61.81% | **WIN** | 0.008 | disjoint | - | - |
| sort_suite | 531.9 | 879.6 | +65.37% | **WIN** | 0.008 | disjoint | - | - |
| graph_dijkstra | 482.3 | 748.4 | +55.17% | **WIN** | 0.008 | disjoint | - | - |
| rbtree_hash | 600.6 | 765.4 | +27.44% | **WIN** | 0.008 | disjoint | - | - |
| bytecode_vm | 454.4 | 559.6 | +23.15% | **WIN** | 0.008 | disjoint | - | - |
| bf_interp | 691.9 | 932.9 | +34.83% | **WIN** | 0.008 | disjoint | - | - |
| lisp_eval | 583.8 | 783.3 | +34.17% | **WIN** | 0.008 | disjoint | - | - |
| fft_radix2 | 153.6 | 228.8 | +48.96% | **WIN** | 0.008 | disjoint | - | - |
| gemm_lu | 128.9 | 259.4 | +101.24% | **WIN** | 0.008 | disjoint | - | - |
| raytrace | 133.2 | 198.5 | +49.02% | **WIN** | 0.008 | disjoint | - | - |
| nbody_mandel | 152.6 | 249.6 | +63.56% | **WIN** | 0.008 | disjoint | - | - |
| img_conv_simd | 290.5 | 345.0 | +18.76% | **WIN** | 0.008 | disjoint | - | - |
| q8_matmul | 127.9 | 181.6 | +41.99% | **WIN** | 0.008 | disjoint | - | - |
| mem_scan_simd | 423.0 | 570.6 | +34.89% | **WIN** | 0.008 | disjoint | - | - |
| code_footprint | 448.1 | 534.0 | +19.17% | **WIN** | 0.008 | disjoint | - | - |
| page_straddle | 578.8 | 620.3 | +7.17% | ~ | 0.151 | overlap | - | - |
| smc_icache | 574.5 | 669.2 | +16.48% | **WIN** | 0.008 | disjoint | - | - |
| bitfield_w32_o0 | 600.0 | 700.2 | +16.70% | **WIN** | 0.008 | disjoint | - | - |
| bitfield_w32_o2 | 600.7 | 809.8 | +34.81% | **WIN** | 0.008 | disjoint | - | - |
| protocol_fsm | 625.1 | 852.0 | +36.30% | **WIN** | 0.008 | disjoint | - | - |
| cpp_stl_eh | 520.3 | 625.8 | +20.28% | **WIN** | 0.008 | disjoint | - | - |
| zig_std_vec | 548.8 | 663.6 | +20.92% | **WIN** | 0.008 | disjoint | - | - |
| e2e_sqlite | 541.7 | 646.6 | +19.36% | **WIN** | 0.008 | disjoint | - | - |
| e2e_quickjs | 480.9 | 587.0 | +22.06% | **WIN** | 0.008 | disjoint | - | - |
| e2e_zstd | 718.5 | 896.4 | +24.76% | **WIN** | 0.008 | disjoint | - | - |
| e2e_compiler_vm | 618.1 | 883.6 | +42.95% | **WIN** | 0.008 | disjoint | - | - |
| e2e_http_crypto_pipeline | 758.8 | 894.8 | +17.92% | **WIN** | 0.008 | disjoint | - | - |
| e2e_graphics_png | 269.0 | 380.1 | +41.30% | **WIN** | 0.008 | disjoint | - | - |
| e2e_kv_engine | 735.0 | 923.4 | +25.63% | **WIN** | 0.008 | disjoint | - | - |
| e2e_transformer | 155.9 | 212.9 | +36.56% | **WIN** | 0.008 | disjoint | - | - |
| e2e_chess | 579.7 | 885.4 | +52.73% | **WIN** | 0.008 | disjoint | - | - |
| core/sieve+fib | 791.3 | 973.3 | +23.00% | **WIN** | 0.032 | disjoint | - | - |
| core/kbench-mem | 769.3 | 996.3 | +29.51% | **WIN** | 0.008 | disjoint | - | - |
| core/kbench-fib | 536.6 | 758.7 | +41.39% | **WIN** | 0.008 | disjoint | - | - |
| core/kbench-fp | 321.6 | 538.7 | +67.51% | **WIN** | 0.008 | disjoint | - | - |
| core/kbench-sha | 681.1 | 925.0 | +35.81% | **WIN** | 0.008 | disjoint | - | - |
| core/kbench-interp | 552.0 | 639.3 | +15.82% | **WIN** | 0.008 | disjoint | - | - |

## Detailed Results: `wasmtime-winch`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 148.2 | 370.7 | +150.13% | **WIN** | 0.008 | disjoint | -50.0% | +6.1% |
| regex_nfa | 446.1 | 3652.0 | +718.65% | **WIN** | 0.008 | disjoint | -48.3% | -2.0% |
| utf8_base64 | 373.6 | 1377.4 | +268.68% | **WIN** | 0.008 | disjoint | -67.1% | -52.3% |
| lz77_codec | 337.9 | 831.4 | +146.05% | **WIN** | 0.008 | disjoint | -40.3% | +9.6% |
| huffman | 455.8 | 874.0 | +91.75% | **WIN** | 0.008 | disjoint | -32.2% | +32.7% |
| bwt_rle | 366.7 | 866.0 | +136.16% | **WIN** | 0.008 | disjoint | -38.7% | +32.6% |
| chacha_poly | 761.1 | 1477.9 | +94.18% | **WIN** | 0.008 | disjoint | -57.1% | +4.5% |
| blake2_sip | 897.4 | 1538.3 | +71.42% | **WIN** | 0.008 | disjoint | -46.2% | -0.0% |
| bignum_rsa | 546.4 | 1138.9 | +108.44% | **WIN** | 0.008 | disjoint | -56.8% | -20.6% |
| sort_suite | 402.7 | 888.3 | +120.59% | **WIN** | 0.008 | disjoint | -47.1% | -7.7% |
| graph_dijkstra | 210.3 | 557.5 | +165.10% | **WIN** | 0.012 | disjoint | -44.0% | +14.8% |
| rbtree_hash | 321.3 | 722.1 | +124.74% | **WIN** | 0.008 | disjoint | -32.7% | -2.5% |
| bytecode_vm | 215.5 | 430.9 | +99.95% | **WIN** | 0.008 | disjoint | +1.4% | +29.1% |
| bf_interp | 248.9 | 630.2 | +153.19% | **WIN** | 0.008 | disjoint | +20.3% | +96.6% |
| lisp_eval | 218.3 | 386.1 | +76.87% | **WIN** | 0.008 | disjoint | -31.5% | -5.9% |
| fft_radix2 | 165.0 | 386.2 | +134.06% | **WIN** | 0.012 | disjoint | -27.8% | -2.4% |
| gemm_lu | 102.8 | 212.2 | +106.42% | **WIN** | 0.008 | disjoint | -26.4% | -16.1% |
| raytrace | 143.3 | 261.3 | +82.34% | **WIN** | 0.008 | disjoint | -33.0% | -15.2% |
| nbody_mandel | 130.9 | 250.0 | +90.99% | **WIN** | 0.008 | disjoint | -38.1% | -33.3% |
| img_conv_simd | 643.7 | 947.3 | +47.16% | **WIN** | 0.008 | disjoint | -29.8% | -17.5% |
| q8_matmul | 246.7 | 591.5 | +139.76% | **WIN** | 0.008 | disjoint | -46.4% | -52.5% |
| mem_scan_simd | 744.2 | 1042.6 | +40.10% | **WIN** | 0.008 | disjoint | -12.6% | +17.1% |
| code_footprint | 326.2 | 474.9 | +45.59% | **WIN** | 0.008 | disjoint | -23.2% | +1.0% |
| page_straddle | 350.7 | 1935.0 | +451.75% | **WIN** | 0.008 | disjoint | -41.2% | -39.6% |
| smc_icache | 224.1 | 279.6 | +24.77% | **WIN** | 0.008 | disjoint | -12.7% | +52.3% |
| bitfield_w32_o0 | 388.5 | 830.9 | +113.87% | **WIN** | 0.008 | disjoint | -37.0% | +3.1% |
| bitfield_w32_o2 | 480.2 | 1500.8 | +212.54% | **WIN** | 0.008 | disjoint | -16.1% | -16.0% |
| protocol_fsm | 263.3 | 461.5 | +75.28% | **WIN** | 0.008 | disjoint | -33.9% | -10.8% |
| cpp_stl_eh | 203.7 | 333.4 | +63.67% | **WIN** | 0.012 | disjoint | -29.0% | +1.1% |
| zig_std_vec | 275.8 | 400.4 | +45.18% | **WIN** | 0.008 | disjoint | -18.2% | +11.0% |
| e2e_sqlite | 149.0 | 298.0 | +100.00% | **WIN** | 0.008 | disjoint | -24.8% | +4.3% |
| e2e_quickjs | 183.1 | 342.9 | +87.27% | **WIN** | 0.008 | disjoint | -16.4% | +20.2% |
| e2e_zstd | 456.6 | 833.1 | +82.46% | **WIN** | 0.008 | disjoint | -25.8% | +5.0% |
| e2e_compiler_vm | 344.0 | 785.6 | +128.37% | **WIN** | 0.008 | disjoint | -15.5% | +12.3% |
| e2e_http_crypto_pipeline | 505.8 | 869.6 | +71.93% | **WIN** | 0.008 | disjoint | -17.9% | +14.7% |
| e2e_graphics_png | 421.3 | 729.8 | +73.23% | **WIN** | 0.008 | disjoint | -25.6% | -19.7% |
| e2e_kv_engine | 414.2 | 748.7 | +80.76% | **WIN** | 0.008 | disjoint | -23.5% | +13.5% |
| e2e_transformer | 328.9 | 537.1 | +63.30% | **WIN** | 0.008 | disjoint | -26.2% | -9.2% |
| e2e_chess | 265.5 | 585.1 | +120.38% | **WIN** | 0.008 | disjoint | -13.7% | +1.1% |
| core/sieve+fib | 793.7 | 1370.2 | +72.63% | **WIN** | 0.008 | disjoint | -10.8% | +32.3% |
| core/kbench-mem | 888.3 | 1645.2 | +85.21% | **WIN** | 0.008 | disjoint | -6.6% | +37.2% |
| core/kbench-fib | 684.1 | 983.4 | +43.75% | **WIN** | 0.008 | disjoint | -9.5% | -6.3% |
| core/kbench-fp | 183.4 | 415.7 | +126.66% | **WIN** | 0.008 | disjoint | -36.3% | -29.7% |
| core/kbench-sha | 1536.5 | 2040.9 | +32.83% | **WIN** | 0.008 | disjoint | -9.1% | +8.4% |
| core/kbench-interp | 580.5 | 1390.9 | +139.60% | **WIN** | 0.008 | disjoint | -83.8% | -79.6% |

## Detailed Results: `wasmtime-cranelift`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 188.3 | 570.2 | +202.81% | **WIN** | 0.008 | disjoint | -69.9% | +43.9% |
| regex_nfa | 777.9 | 4184.7 | +437.95% | **WIN** | 0.008 | disjoint | -73.2% | -3.3% |
| utf8_base64 | 717.6 | 2106.1 | +193.49% | **WIN** | 0.008 | disjoint | -68.4% | +5.1% |
| lz77_codec | 470.0 | 1776.6 | +278.00% | **WIN** | 0.008 | disjoint | -70.6% | -19.8% |
| huffman | 257.8 | 1558.8 | +504.65% | **WIN** | 0.008 | disjoint | -62.7% | +11.2% |
| bwt_rle | 522.7 | 1549.1 | +196.37% | **WIN** | 0.008 | disjoint | -59.8% | +24.1% |
| chacha_poly | 840.6 | 2717.0 | +223.22% | **WIN** | 0.008 | disjoint | -84.7% | +26.5% |
| blake2_sip | 1304.8 | 2948.6 | +125.98% | **WIN** | 0.008 | disjoint | -64.4% | +25.4% |
| bignum_rsa | 1214.7 | 2840.9 | +133.88% | **WIN** | 0.008 | disjoint | -75.2% | +9.4% |
| sort_suite | 575.3 | 1455.4 | +152.98% | **WIN** | 0.008 | disjoint | -65.0% | +11.9% |
| graph_dijkstra | 252.4 | 817.4 | +223.85% | **WIN** | 0.008 | disjoint | -64.7% | +7.9% |
| rbtree_hash | 351.3 | 934.7 | +166.07% | **WIN** | 0.008 | disjoint | -64.9% | -10.7% |
| bytecode_vm | 372.7 | 863.6 | +131.71% | **WIN** | 0.008 | disjoint | -53.1% | -15.8% |
| bf_interp | 447.6 | 1333.4 | +197.90% | **WIN** | 0.008 | disjoint | +8.8% | +130.6% |
| lisp_eval | 350.0 | 958.1 | +173.74% | **WIN** | 0.008 | disjoint | -73.5% | -32.3% |
| fft_radix2 | 652.2 | 1591.4 | +144.00% | **WIN** | 0.008 | disjoint | -55.0% | +51.6% |
| gemm_lu | 254.2 | 682.4 | +168.45% | **WIN** | 0.008 | disjoint | -63.8% | +15.7% |
| raytrace | 421.1 | 975.0 | +131.54% | **WIN** | 0.008 | disjoint | -58.9% | +42.4% |
| nbody_mandel | 302.4 | 815.7 | +169.74% | **WIN** | 0.008 | disjoint | -71.3% | -7.6% |
| img_conv_simd | 542.0 | 1246.6 | +130.00% | **WIN** | 0.008 | disjoint | -58.6% | +16.1% |
| q8_matmul | 202.7 | 920.9 | +354.32% | **WIN** | 0.008 | disjoint | -75.2% | -27.4% |
| mem_scan_simd | 1465.8 | 2410.6 | +64.46% | **WIN** | 0.008 | disjoint | +11.1% | +96.5% |
| code_footprint | 440.0 | 534.1 | +21.39% | **WIN** | 0.008 | disjoint | -9.8% | +50.5% |
| page_straddle | 609.8 | 3682.4 | +503.87% | **WIN** | 0.008 | disjoint | -60.2% | -38.7% |
| smc_icache | 469.9 | 513.5 | +9.28% | ~ | 0.222 | overlap | +15.3% | +54.1% |
| bitfield_w32_o0 | 764.6 | 1477.8 | +93.28% | **WIN** | 0.008 | disjoint | -67.8% | +2.5% |
| bitfield_w32_o2 | 796.3 | 1423.1 | +78.71% | **WIN** | 0.008 | disjoint | -51.8% | -2.4% |
| protocol_fsm | 482.4 | 863.2 | +78.94% | **WIN** | 0.008 | disjoint | -41.9% | +15.1% |
| cpp_stl_eh | 193.4 | 413.7 | +113.91% | **WIN** | 0.008 | disjoint | -58.7% | +22.6% |
| zig_std_vec | 269.7 | 477.3 | +76.97% | **WIN** | 0.008 | disjoint | -44.4% | +39.5% |
| e2e_sqlite | 192.7 | 428.4 | +122.31% | **WIN** | 0.008 | disjoint | -62.6% | -8.5% |
| e2e_quickjs | 243.0 | 492.8 | +102.80% | **WIN** | 0.008 | disjoint | -54.1% | +14.8% |
| e2e_zstd | 502.0 | 1019.3 | +103.05% | **WIN** | 0.008 | disjoint | -57.5% | +1.0% |
| e2e_compiler_vm | 744.1 | 1433.0 | +92.58% | **WIN** | 0.008 | disjoint | -56.2% | -6.8% |
| e2e_http_crypto_pipeline | 842.9 | 1702.7 | +102.00% | **WIN** | 0.008 | disjoint | -57.4% | +18.6% |
| e2e_graphics_png | 693.6 | 1613.2 | +132.58% | **WIN** | 0.008 | disjoint | -66.3% | -7.1% |
| e2e_kv_engine | 717.9 | 1388.0 | +93.34% | **WIN** | 0.008 | disjoint | -49.5% | +39.6% |
| e2e_transformer | 488.3 | 1166.9 | +138.97% | **WIN** | 0.008 | disjoint | -52.5% | +28.5% |
| e2e_chess | 593.6 | 1521.9 | +156.38% | **WIN** | 0.008 | disjoint | -66.5% | -7.3% |
| core/sieve+fib | 1435.0 | 2547.4 | +77.52% | **WIN** | 0.008 | disjoint | -48.2% | +26.0% |
| core/kbench-mem | 2593.1 | 2999.6 | +15.68% | **WIN** | 0.008 | disjoint | +10.1% | +38.7% |
| core/kbench-fib | 1500.1 | 2053.8 | +36.91% | **WIN** | 0.008 | disjoint | -16.9% | -4.9% |
| core/kbench-fp | 780.0 | 1492.7 | +91.37% | **WIN** | 0.008 | disjoint | -69.5% | -16.3% |
| core/kbench-sha | 3054.2 | 4347.3 | +42.34% | **WIN** | 0.008 | disjoint | -48.9% | -21.9% |
| core/kbench-interp | 2091.9 | 3318.2 | +58.62% | **WIN** | 0.008 | disjoint | -18.0% | -2.0% |

## Detailed Results: `wasmtime-aot-cold`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 188.6 | 558.5 | +196.13% | **WIN** | 0.008 | disjoint | -69.2% | +43.5% |
| regex_nfa | 757.9 | 4166.6 | +449.76% | **WIN** | 0.008 | disjoint | -74.4% | -3.7% |
| utf8_base64 | 712.6 | 2076.8 | +191.44% | **WIN** | 0.008 | disjoint | -70.0% | +4.5% |
| lz77_codec | 452.4 | 1737.9 | +284.15% | **WIN** | 0.008 | disjoint | -70.3% | -20.1% |
| huffman | 262.9 | 1495.5 | +468.85% | **WIN** | 0.008 | disjoint | -60.3% | +10.5% |
| bwt_rle | 517.1 | 1521.1 | +194.16% | **WIN** | 0.008 | disjoint | -59.6% | +23.4% |
| chacha_poly | 827.6 | 2660.2 | +221.44% | **WIN** | 0.008 | disjoint | -83.9% | +26.1% |
| blake2_sip | 1238.0 | 2886.9 | +133.19% | **WIN** | 0.008 | disjoint | -64.0% | +25.1% |
| bignum_rsa | 1179.2 | 2792.2 | +136.79% | **WIN** | 0.008 | disjoint | -74.6% | +9.3% |
| sort_suite | 557.1 | 1358.1 | +143.78% | **WIN** | 0.008 | disjoint | -61.2% | +12.1% |
| graph_dijkstra | 252.3 | 814.7 | +222.91% | **WIN** | 0.008 | disjoint | -64.8% | +7.2% |
| rbtree_hash | 331.8 | 889.7 | +168.14% | **WIN** | 0.008 | disjoint | -63.7% | -11.1% |
| bytecode_vm | 371.8 | 839.5 | +125.79% | **WIN** | 0.008 | disjoint | -50.6% | -16.3% |
| bf_interp | 464.4 | 1256.9 | +170.65% | **WIN** | 0.008 | disjoint | +27.0% | +129.9% |
| lisp_eval | 351.9 | 1021.5 | +190.28% | **WIN** | 0.008 | disjoint | -75.2% | -32.8% |
| fft_radix2 | 591.5 | 1502.6 | +154.03% | **WIN** | 0.008 | disjoint | -57.1% | +51.3% |
| gemm_lu | 268.6 | 647.9 | +141.21% | **WIN** | 0.008 | disjoint | -59.7% | +15.3% |
| raytrace | 378.7 | 798.6 | +110.88% | **WIN** | 0.008 | disjoint | -53.7% | +42.1% |
| nbody_mandel | 281.5 | 815.4 | +189.66% | **WIN** | 0.008 | disjoint | -73.1% | -7.7% |
| img_conv_simd | 507.5 | 1222.6 | +140.91% | **WIN** | 0.008 | disjoint | -59.6% | +15.6% |
| q8_matmul | 207.1 | 1028.6 | +396.67% | **WIN** | 0.008 | disjoint | -78.0% | -27.6% |
| mem_scan_simd | 1385.3 | 2382.0 | +71.95% | **WIN** | 0.008 | disjoint | +10.4% | +96.7% |
| code_footprint | 427.8 | 524.7 | +22.65% | **WIN** | 0.008 | disjoint | -14.9% | +50.9% |
| page_straddle | 605.0 | 3658.4 | +504.69% | **WIN** | 0.008 | disjoint | -60.6% | -38.9% |
| smc_icache | 354.8 | 514.2 | +44.93% | **WIN** | 0.008 | disjoint | +9.3% | +55.4% |
| bitfield_w32_o0 | 732.6 | 1469.8 | +100.63% | **WIN** | 0.008 | disjoint | -68.1% | +2.0% |
| bitfield_w32_o2 | 802.7 | 1447.7 | +80.35% | **WIN** | 0.008 | disjoint | -51.4% | -2.3% |
| protocol_fsm | 457.9 | 848.4 | +85.28% | **WIN** | 0.008 | disjoint | -44.2% | +14.6% |
| cpp_stl_eh | 189.9 | 412.0 | +116.96% | **WIN** | 0.008 | disjoint | -58.6% | +22.2% |
| zig_std_vec | 252.9 | 487.3 | +92.68% | **WIN** | 0.008 | disjoint | -48.2% | +38.8% |
| e2e_sqlite | 190.5 | 428.8 | +125.09% | **WIN** | 0.008 | disjoint | -62.7% | -8.9% |
| e2e_quickjs | 239.4 | 493.1 | +105.97% | **WIN** | 0.008 | disjoint | -53.8% | +14.2% |
| e2e_zstd | 471.7 | 941.0 | +99.49% | **WIN** | 0.008 | disjoint | -56.5% | +0.4% |
| e2e_compiler_vm | 713.3 | 1353.2 | +89.71% | **WIN** | 0.008 | disjoint | -54.1% | -4.8% |
| e2e_http_crypto_pipeline | 802.4 | 1742.6 | +117.17% | **WIN** | 0.008 | disjoint | -57.9% | +18.2% |
| e2e_graphics_png | 748.8 | 1618.2 | +116.11% | **WIN** | 0.008 | disjoint | -62.9% | -7.3% |
| e2e_kv_engine | 722.4 | 1445.8 | +100.14% | **WIN** | 0.008 | disjoint | -50.2% | +39.2% |
| e2e_transformer | 444.1 | 1217.6 | +174.17% | **WIN** | 0.008 | disjoint | -59.0% | +28.0% |
| e2e_chess | 577.1 | 1500.8 | +160.06% | **WIN** | 0.008 | disjoint | -67.7% | -7.7% |
| core/sieve+fib | 1340.9 | 2570.6 | +91.71% | **WIN** | 0.012 | disjoint | -55.0% | +25.6% |
| core/kbench-mem | 2413.0 | 2999.2 | +24.29% | **WIN** | 0.008 | disjoint | +11.9% | +38.8% |
| core/kbench-fib | 1421.4 | 2121.5 | +49.25% | **WIN** | 0.008 | disjoint | -15.7% | -4.9% |
| core/kbench-fp | 791.1 | 1534.8 | +94.01% | **WIN** | 0.008 | disjoint | -68.8% | -16.6% |
| core/kbench-sha | 3051.2 | 4541.6 | +48.85% | **WIN** | 0.008 | disjoint | -48.9% | -22.0% |
| core/kbench-interp | 2121.7 | 3170.0 | +49.41% | **WIN** | 0.008 | disjoint | -17.2% | -2.6% |

## Detailed Results: `wasmtime-aot-warm`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 455.0 | 1130.7 | +148.51% | **WIN** | 0.008 | disjoint | - | +43.5% |
| regex_nfa | 1486.0 | 9929.2 | +568.18% | **WIN** | 0.008 | disjoint | - | -3.7% |
| utf8_base64 | 1027.3 | 2887.8 | +181.11% | **WIN** | 0.008 | disjoint | - | +4.5% |
| lz77_codec | 759.4 | 3201.0 | +321.52% | **WIN** | 0.008 | disjoint | - | -20.1% |
| huffman | 376.8 | 2721.1 | +622.16% | **WIN** | 0.008 | disjoint | - | +10.5% |
| bwt_rle | 854.6 | 2872.7 | +236.15% | **WIN** | 0.008 | disjoint | - | +23.4% |
| chacha_poly | 1864.3 | 3859.1 | +107.00% | **WIN** | 0.008 | disjoint | - | +26.1% |
| blake2_sip | 2133.5 | 4382.0 | +105.39% | **WIN** | 0.008 | disjoint | - | +25.1% |
| bignum_rsa | 2930.1 | 4031.0 | +37.57% | **WIN** | 0.008 | disjoint | - | +9.3% |
| sort_suite | 968.8 | 2321.9 | +139.67% | **WIN** | 0.008 | disjoint | - | +12.1% |
| graph_dijkstra | 430.0 | 1520.0 | +253.49% | **WIN** | 0.008 | disjoint | - | +7.2% |
| rbtree_hash | 844.0 | 2005.7 | +137.64% | **WIN** | 0.008 | disjoint | - | -11.1% |
| bytecode_vm | 617.8 | 1354.2 | +119.20% | **WIN** | 0.008 | disjoint | - | -16.3% |
| bf_interp | 585.2 | 2445.3 | +317.86% | **WIN** | 0.008 | disjoint | - | +129.9% |
| lisp_eval | 580.8 | 1556.5 | +167.99% | **WIN** | 0.008 | disjoint | - | -32.8% |
| fft_radix2 | 1059.9 | 2417.2 | +128.06% | **WIN** | 0.008 | disjoint | - | +51.3% |
| gemm_lu | 601.7 | 1412.2 | +134.70% | **WIN** | 0.008 | disjoint | - | +15.3% |
| raytrace | 757.6 | 1883.1 | +148.56% | **WIN** | 0.008 | disjoint | - | +42.1% |
| nbody_mandel | 804.8 | 1961.7 | +143.75% | **WIN** | 0.008 | disjoint | - | -7.7% |
| img_conv_simd | 1292.7 | 2733.1 | +111.43% | **WIN** | 0.008 | disjoint | - | +15.6% |
| q8_matmul | 490.6 | 2578.2 | +425.52% | **WIN** | 0.008 | disjoint | - | -27.6% |
| mem_scan_simd | 2037.0 | 3970.7 | +94.93% | **WIN** | 0.008 | disjoint | - | +96.7% |
| code_footprint | 796.6 | 1071.0 | +34.45% | **WIN** | 0.008 | disjoint | - | +50.9% |
| page_straddle | 884.0 | 6043.4 | +583.64% | **WIN** | 0.008 | disjoint | - | -38.9% |
| smc_icache | 781.1 | 1035.7 | +32.60% | **WIN** | 0.016 | disjoint | - | +55.4% |
| bitfield_w32_o0 | 1394.6 | 2234.1 | +60.20% | **WIN** | 0.008 | disjoint | - | +2.0% |
| bitfield_w32_o2 | 1598.7 | 2419.1 | +51.32% | **WIN** | 0.008 | disjoint | - | -2.3% |
| protocol_fsm | 920.4 | 1837.8 | +99.67% | **WIN** | 0.008 | disjoint | - | +14.6% |
| cpp_stl_eh | 519.4 | 963.5 | +85.50% | **WIN** | 0.008 | disjoint | - | +22.2% |
| zig_std_vec | 644.2 | 1185.9 | +84.09% | **WIN** | 0.008 | disjoint | - | +38.8% |
| e2e_sqlite | 452.4 | 932.9 | +106.21% | **WIN** | 0.008 | disjoint | - | -8.9% |
| e2e_quickjs | 515.9 | 1009.7 | +95.72% | **WIN** | 0.008 | disjoint | - | +14.2% |
| e2e_zstd | 1353.8 | 2279.9 | +68.41% | **WIN** | 0.008 | disjoint | - | +0.4% |
| e2e_compiler_vm | 1490.6 | 2568.3 | +72.30% | **WIN** | 0.008 | disjoint | - | -4.8% |
| e2e_http_crypto_pipeline | 1463.6 | 3044.6 | +108.02% | **WIN** | 0.008 | disjoint | - | +18.2% |
| e2e_graphics_png | 1523.5 | 3117.8 | +104.65% | **WIN** | 0.008 | disjoint | - | -7.3% |
| e2e_kv_engine | 1177.9 | 2376.4 | +101.75% | **WIN** | 0.008 | disjoint | - | +39.2% |
| e2e_transformer | 894.1 | 2487.6 | +178.22% | **WIN** | 0.008 | disjoint | - | +28.0% |
| e2e_chess | 814.2 | 1957.3 | +140.40% | **WIN** | 0.008 | disjoint | - | -7.7% |
| core/sieve+fib | 2526.2 | 4349.5 | +72.18% | **WIN** | 0.008 | disjoint | - | +25.6% |
| core/kbench-mem | 3461.4 | 3670.9 | +6.05% | ~ | 0.056 | disjoint | - | +38.8% |
| core/kbench-fib | 2333.4 | 3263.7 | +39.87% | **WIN** | 0.008 | disjoint | - | -4.9% |
| core/kbench-fp | 1362.1 | 2125.4 | +56.04% | **WIN** | 0.008 | disjoint | - | -16.6% |
| core/kbench-sha | 4736.6 | 7289.9 | +53.91% | **WIN** | 0.016 | disjoint | - | -22.0% |
| core/kbench-interp | 3102.6 | 4154.5 | +33.90% | **WIN** | 0.008 | disjoint | - | -2.6% |

