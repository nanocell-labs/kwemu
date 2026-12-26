# Benchmark A/B Comparison

- **Baseline**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/baseline.json` (a7d989dfecf0, 2026-12-25T18:35:26.941Z)
- **Candidate**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v9.json` (a5f98c8708ec, 2026-12-26T08:14:07.221Z)
- **Significance criteria**: Mann-Whitney U `p <= 0.05` (or disjoint IQRs) AND `|delta| >= max(1.5%, 1.5 * max(CV%))`

## Backend Summary

| Backend | Geomean Speedup | Geomean Delta | WIN | REG | Noise (~) | Compile Time Delta | JIT Bytes Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native` | **1.471x** | **+47.09%** | 44 | 0 | 1 | - | - |
| `wasmtime-winch` | **2.245x** | **+124.47%** | 45 | 0 | 0 | -27.23% | +2.22% |
| `wasmtime-cranelift` | **2.608x** | **+160.77%** | 44 | 0 | 1 | -61.18% | +10.88% |
| `wasmtime-aot-cold` | **2.684x** | **+168.40%** | 44 | 0 | 1 | -61.74% | +10.39% |
| `wasmtime-aot-warm` | **2.463x** | **+146.26%** | 44 | 0 | 1 | - | +10.39% |

## Detailed Results: `native`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 449.2 | 797.1 | +77.45% | **WIN** | 0.008 | disjoint | - | - |
| regex_nfa | 562.2 | 1106.0 | +96.73% | **WIN** | 0.008 | disjoint | - | - |
| utf8_base64 | 555.0 | 980.0 | +76.58% | **WIN** | 0.008 | disjoint | - | - |
| lz77_codec | 509.1 | 930.7 | +82.81% | **WIN** | 0.008 | disjoint | - | - |
| huffman | 513.0 | 865.8 | +68.77% | **WIN** | 0.008 | disjoint | - | - |
| bwt_rle | 477.0 | 772.5 | +61.95% | **WIN** | 0.008 | disjoint | - | - |
| chacha_poly | 448.9 | 810.4 | +80.53% | **WIN** | 0.008 | disjoint | - | - |
| blake2_sip | 481.2 | 866.0 | +79.97% | **WIN** | 0.008 | disjoint | - | - |
| bignum_rsa | 464.0 | 790.5 | +70.37% | **WIN** | 0.008 | disjoint | - | - |
| sort_suite | 531.9 | 902.2 | +69.62% | **WIN** | 0.008 | disjoint | - | - |
| graph_dijkstra | 482.3 | 743.8 | +54.22% | **WIN** | 0.008 | disjoint | - | - |
| rbtree_hash | 600.6 | 763.4 | +27.11% | **WIN** | 0.008 | disjoint | - | - |
| bytecode_vm | 454.4 | 554.0 | +21.92% | **WIN** | 0.008 | disjoint | - | - |
| bf_interp | 691.9 | 1025.1 | +48.16% | **WIN** | 0.008 | disjoint | - | - |
| lisp_eval | 583.8 | 807.3 | +38.28% | **WIN** | 0.008 | disjoint | - | - |
| fft_radix2 | 153.6 | 258.1 | +68.03% | **WIN** | 0.008 | disjoint | - | - |
| gemm_lu | 128.9 | 286.9 | +122.58% | **WIN** | 0.008 | disjoint | - | - |
| raytrace | 133.2 | 215.3 | +61.64% | **WIN** | 0.008 | disjoint | - | - |
| nbody_mandel | 152.6 | 263.5 | +72.67% | **WIN** | 0.008 | disjoint | - | - |
| img_conv_simd | 290.5 | 413.1 | +42.20% | **WIN** | 0.008 | disjoint | - | - |
| q8_matmul | 127.9 | 197.4 | +54.34% | **WIN** | 0.008 | disjoint | - | - |
| mem_scan_simd | 423.0 | 681.2 | +61.04% | **WIN** | 0.008 | disjoint | - | - |
| code_footprint | 448.1 | 558.5 | +24.64% | **WIN** | 0.008 | disjoint | - | - |
| page_straddle | 578.8 | 699.3 | +20.82% | **WIN** | 0.008 | disjoint | - | - |
| smc_icache | 574.5 | 705.7 | +22.84% | **WIN** | 0.008 | disjoint | - | - |
| bitfield_w32_o0 | 600.0 | 742.8 | +23.80% | **WIN** | 0.008 | disjoint | - | - |
| bitfield_w32_o2 | 600.7 | 837.9 | +39.49% | **WIN** | 0.008 | disjoint | - | - |
| protocol_fsm | 625.1 | 823.2 | +31.69% | **WIN** | 0.008 | disjoint | - | - |
| cpp_stl_eh | 520.3 | 625.1 | +20.14% | **WIN** | 0.008 | disjoint | - | - |
| zig_std_vec | 548.8 | 700.6 | +27.66% | **WIN** | 0.008 | disjoint | - | - |
| e2e_sqlite | 541.7 | 659.6 | +21.76% | **WIN** | 0.008 | disjoint | - | - |
| e2e_quickjs | 480.9 | 593.5 | +23.41% | **WIN** | 0.008 | disjoint | - | - |
| e2e_zstd | 718.5 | 929.2 | +29.32% | **WIN** | 0.008 | disjoint | - | - |
| e2e_compiler_vm | 618.1 | 906.2 | +46.61% | **WIN** | 0.008 | disjoint | - | - |
| e2e_http_crypto_pipeline | 758.8 | 899.6 | +18.56% | **WIN** | 0.008 | disjoint | - | - |
| e2e_graphics_png | 269.0 | 382.2 | +42.08% | **WIN** | 0.008 | disjoint | - | - |
| e2e_kv_engine | 735.0 | 963.4 | +31.07% | **WIN** | 0.008 | disjoint | - | - |
| e2e_transformer | 155.9 | 218.2 | +39.96% | **WIN** | 0.008 | disjoint | - | - |
| e2e_chess | 579.7 | 915.5 | +57.93% | **WIN** | 0.008 | disjoint | - | - |
| core/sieve+fib | 791.3 | 995.9 | +25.86% | ~ | 0.095 | overlap | - | - |
| core/kbench-mem | 769.3 | 1097.7 | +42.69% | **WIN** | 0.008 | disjoint | - | - |
| core/kbench-fib | 536.6 | 777.8 | +44.95% | **WIN** | 0.008 | disjoint | - | - |
| core/kbench-fp | 321.6 | 540.9 | +68.19% | **WIN** | 0.008 | disjoint | - | - |
| core/kbench-sha | 681.1 | 949.7 | +39.44% | **WIN** | 0.008 | disjoint | - | - |
| core/kbench-interp | 552.0 | 670.2 | +21.41% | **WIN** | 0.008 | disjoint | - | - |

## Detailed Results: `wasmtime-winch`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 148.2 | 379.0 | +155.74% | **WIN** | 0.008 | disjoint | -54.7% | -7.0% |
| regex_nfa | 446.1 | 4095.4 | +818.05% | **WIN** | 0.008 | disjoint | -51.2% | -2.4% |
| utf8_base64 | 373.6 | 1543.0 | +313.01% | **WIN** | 0.008 | disjoint | -69.0% | -55.5% |
| lz77_codec | 337.9 | 898.2 | +165.82% | **WIN** | 0.008 | disjoint | -42.9% | +10.1% |
| huffman | 455.8 | 970.0 | +112.81% | **WIN** | 0.008 | disjoint | -36.2% | +27.9% |
| bwt_rle | 366.7 | 870.6 | +137.41% | **WIN** | 0.008 | disjoint | -32.8% | +70.9% |
| chacha_poly | 761.1 | 1663.9 | +118.62% | **WIN** | 0.008 | disjoint | -60.5% | +2.8% |
| blake2_sip | 897.4 | 1598.8 | +78.16% | **WIN** | 0.008 | disjoint | -50.0% | -4.8% |
| bignum_rsa | 546.4 | 1123.3 | +105.58% | **WIN** | 0.008 | disjoint | -58.4% | -20.5% |
| sort_suite | 402.7 | 952.4 | +136.50% | **WIN** | 0.008 | disjoint | -47.6% | -6.0% |
| graph_dijkstra | 210.3 | 580.7 | +176.13% | **WIN** | 0.008 | disjoint | -43.5% | +18.6% |
| rbtree_hash | 321.3 | 710.2 | +121.04% | **WIN** | 0.008 | disjoint | -31.6% | +2.0% |
| bytecode_vm | 215.5 | 464.3 | +115.45% | **WIN** | 0.008 | disjoint | -0.9% | +22.3% |
| bf_interp | 248.9 | 757.0 | +204.14% | **WIN** | 0.008 | disjoint | +20.1% | +111.5% |
| lisp_eval | 218.3 | 438.9 | +101.05% | **WIN** | 0.008 | disjoint | -43.8% | -11.9% |
| fft_radix2 | 165.0 | 412.1 | +149.76% | **WIN** | 0.012 | disjoint | -36.0% | -4.9% |
| gemm_lu | 102.8 | 234.8 | +128.40% | **WIN** | 0.008 | disjoint | -38.7% | -16.8% |
| raytrace | 143.3 | 284.1 | +98.26% | **WIN** | 0.008 | disjoint | -40.5% | -17.0% |
| nbody_mandel | 130.9 | 280.7 | +114.44% | **WIN** | 0.008 | disjoint | -44.6% | -38.1% |
| img_conv_simd | 643.7 | 1336.1 | +107.57% | **WIN** | 0.008 | disjoint | -40.4% | -11.5% |
| q8_matmul | 246.7 | 756.3 | +206.57% | **WIN** | 0.008 | disjoint | -58.0% | -53.1% |
| mem_scan_simd | 744.2 | 2376.7 | +219.36% | **WIN** | 0.008 | disjoint | -27.4% | +13.4% |
| code_footprint | 326.2 | 549.3 | +68.39% | **WIN** | 0.008 | disjoint | -34.3% | -10.1% |
| page_straddle | 350.7 | 2228.9 | +535.56% | **WIN** | 0.008 | disjoint | -55.4% | -43.8% |
| smc_icache | 224.1 | 269.7 | +20.35% | **WIN** | 0.008 | disjoint | -12.4% | +61.6% |
| bitfield_w32_o0 | 388.5 | 847.4 | +118.12% | **WIN** | 0.008 | disjoint | -34.9% | +9.2% |
| bitfield_w32_o2 | 480.2 | 1644.0 | +242.36% | **WIN** | 0.008 | disjoint | -34.0% | -22.6% |
| protocol_fsm | 263.3 | 543.5 | +106.42% | **WIN** | 0.008 | disjoint | -35.2% | -13.4% |
| cpp_stl_eh | 203.7 | 350.2 | +71.92% | **WIN** | 0.008 | disjoint | -40.7% | -18.9% |
| zig_std_vec | 275.8 | 448.9 | +62.76% | **WIN** | 0.008 | disjoint | -24.8% | +0.6% |
| e2e_sqlite | 149.0 | 309.9 | +107.99% | **WIN** | 0.008 | disjoint | -31.0% | -9.4% |
| e2e_quickjs | 183.1 | 352.6 | +92.57% | **WIN** | 0.008 | disjoint | -23.4% | +7.8% |
| e2e_zstd | 456.6 | 769.7 | +68.57% | **WIN** | 0.008 | disjoint | +9.2% | +59.5% |
| e2e_compiler_vm | 344.0 | 814.6 | +136.80% | **WIN** | 0.008 | disjoint | -19.7% | +4.7% |
| e2e_http_crypto_pipeline | 505.8 | 912.8 | +80.47% | **WIN** | 0.008 | disjoint | -22.1% | +6.4% |
| e2e_graphics_png | 421.3 | 770.8 | +82.96% | **WIN** | 0.008 | disjoint | -33.5% | -31.7% |
| e2e_kv_engine | 414.2 | 725.7 | +75.21% | **WIN** | 0.008 | disjoint | -16.8% | +24.7% |
| e2e_transformer | 328.9 | 567.7 | +72.61% | **WIN** | 0.008 | disjoint | -33.7% | -16.9% |
| e2e_chess | 265.5 | 539.5 | +103.20% | **WIN** | 0.008 | disjoint | -12.3% | +8.4% |
| core/sieve+fib | 793.7 | 1442.9 | +81.79% | **WIN** | 0.008 | disjoint | -7.1% | +27.0% |
| core/kbench-mem | 888.3 | 1384.5 | +55.86% | **WIN** | 0.008 | disjoint | +19.1% | +99.8% |
| core/kbench-fib | 684.1 | 1107.6 | +61.91% | **WIN** | 0.008 | disjoint | -12.5% | -12.5% |
| core/kbench-fp | 183.4 | 428.1 | +133.42% | **WIN** | 0.008 | disjoint | -37.8% | -30.1% |
| core/kbench-sha | 1536.5 | 2101.0 | +36.74% | **WIN** | 0.008 | disjoint | -15.9% | +4.0% |
| core/kbench-interp | 580.5 | 1425.7 | +145.60% | **WIN** | 0.008 | disjoint | -85.6% | -81.4% |

## Detailed Results: `wasmtime-cranelift`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 188.3 | 632.8 | +236.06% | **WIN** | 0.008 | disjoint | -74.0% | +27.6% |
| regex_nfa | 777.9 | 4327.8 | +456.34% | **WIN** | 0.008 | disjoint | -73.1% | -16.4% |
| utf8_base64 | 717.6 | 2435.6 | +239.41% | **WIN** | 0.008 | disjoint | -71.2% | -1.2% |
| lz77_codec | 470.0 | 1936.5 | +312.02% | **WIN** | 0.008 | disjoint | -73.0% | -8.6% |
| huffman | 257.8 | 1730.5 | +571.26% | **WIN** | 0.008 | disjoint | -67.7% | +8.7% |
| bwt_rle | 522.7 | 1289.8 | +146.76% | **WIN** | 0.008 | disjoint | -44.0% | +69.1% |
| chacha_poly | 840.6 | 3126.1 | +271.89% | **WIN** | 0.008 | disjoint | -86.6% | +27.7% |
| blake2_sip | 1304.8 | 3186.8 | +144.24% | **WIN** | 0.008 | disjoint | -68.2% | +22.6% |
| bignum_rsa | 1214.7 | 3201.9 | +163.60% | **WIN** | 0.008 | disjoint | -81.9% | -18.3% |
| sort_suite | 575.3 | 1578.4 | +174.36% | **WIN** | 0.008 | disjoint | -69.0% | +2.7% |
| graph_dijkstra | 252.4 | 907.5 | +259.55% | **WIN** | 0.008 | disjoint | -70.4% | +10.3% |
| rbtree_hash | 351.3 | 721.1 | +105.27% | **WIN** | 0.008 | disjoint | -44.2% | +22.2% |
| bytecode_vm | 372.7 | 947.7 | +154.28% | **WIN** | 0.008 | disjoint | -55.2% | -12.2% |
| bf_interp | 447.6 | 1648.2 | +268.23% | **WIN** | 0.008 | disjoint | -15.0% | +128.4% |
| lisp_eval | 350.0 | 1228.4 | +250.97% | **WIN** | 0.008 | disjoint | -81.9% | -38.3% |
| fft_radix2 | 652.2 | 2020.8 | +209.84% | **WIN** | 0.008 | disjoint | -63.1% | +54.5% |
| gemm_lu | 254.2 | 817.2 | +221.48% | **WIN** | 0.008 | disjoint | -70.2% | +15.4% |
| raytrace | 421.1 | 1278.5 | +203.61% | **WIN** | 0.008 | disjoint | -69.0% | +41.5% |
| nbody_mandel | 302.4 | 1087.1 | +259.49% | **WIN** | 0.008 | disjoint | -79.3% | -9.8% |
| img_conv_simd | 542.0 | 1497.7 | +176.33% | **WIN** | 0.008 | disjoint | -60.0% | +63.1% |
| q8_matmul | 202.7 | 1311.9 | +547.21% | **WIN** | 0.008 | disjoint | -83.1% | -28.7% |
| mem_scan_simd | 1465.8 | 4603.0 | +214.03% | **WIN** | 0.008 | disjoint | -6.9% | +98.9% |
| code_footprint | 440.0 | 689.7 | +56.75% | **WIN** | 0.008 | disjoint | -32.7% | +38.3% |
| page_straddle | 609.8 | 4521.3 | +641.44% | **WIN** | 0.008 | disjoint | -68.8% | -42.1% |
| smc_icache | 469.9 | 600.1 | +27.71% | **WIN** | 0.008 | disjoint | +3.4% | +60.1% |
| bitfield_w32_o0 | 764.6 | 1670.4 | +118.47% | **WIN** | 0.008 | disjoint | -70.7% | +14.6% |
| bitfield_w32_o2 | 796.3 | 1667.6 | +109.42% | **WIN** | 0.008 | disjoint | -71.1% | -1.2% |
| protocol_fsm | 482.4 | 916.0 | +89.88% | **WIN** | 0.008 | disjoint | -50.0% | +19.7% |
| cpp_stl_eh | 193.4 | 406.9 | +110.39% | **WIN** | 0.008 | disjoint | -57.0% | +24.2% |
| zig_std_vec | 269.7 | 523.1 | +93.96% | **WIN** | 0.008 | disjoint | -47.9% | +19.2% |
| e2e_sqlite | 192.7 | 472.9 | +145.41% | **WIN** | 0.008 | disjoint | -68.7% | -17.6% |
| e2e_quickjs | 243.0 | 509.4 | +109.63% | **WIN** | 0.012 | disjoint | -57.0% | +8.0% |
| e2e_zstd | 502.0 | 727.6 | +44.94% | **WIN** | 0.008 | disjoint | -26.1% | +67.2% |
| e2e_compiler_vm | 744.1 | 1572.7 | +111.36% | **WIN** | 0.008 | disjoint | -64.1% | -8.5% |
| e2e_http_crypto_pipeline | 842.9 | 1886.9 | +123.86% | **WIN** | 0.008 | disjoint | -59.9% | +21.9% |
| e2e_graphics_png | 693.6 | 1885.3 | +171.81% | **WIN** | 0.008 | disjoint | -73.0% | -9.5% |
| e2e_kv_engine | 717.9 | 1467.6 | +104.43% | **WIN** | 0.008 | disjoint | -54.3% | +37.2% |
| e2e_transformer | 488.3 | 1387.1 | +184.07% | **WIN** | 0.008 | disjoint | -62.0% | +25.8% |
| e2e_chess | 593.6 | 1631.6 | +174.87% | **WIN** | 0.008 | disjoint | -72.9% | -12.3% |
| core/sieve+fib | 1435.0 | 2726.4 | +89.99% | **WIN** | 0.008 | disjoint | -58.6% | +13.9% |
| core/kbench-mem | 2593.1 | 2567.3 | -0.99% | ~ | 1.000 | overlap | +50.3% | +102.5% |
| core/kbench-fib | 1500.1 | 2218.2 | +47.87% | **WIN** | 0.008 | disjoint | -24.9% | -11.6% |
| core/kbench-fp | 780.0 | 1639.5 | +110.19% | **WIN** | 0.008 | disjoint | -75.9% | -16.4% |
| core/kbench-sha | 3054.2 | 4804.6 | +57.31% | **WIN** | 0.008 | disjoint | -51.6% | -23.4% |
| core/kbench-interp | 2091.9 | 3613.5 | +72.74% | **WIN** | 0.008 | disjoint | -29.9% | -10.7% |

## Detailed Results: `wasmtime-aot-cold`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 188.6 | 622.8 | +230.22% | **WIN** | 0.008 | disjoint | -73.2% | +27.2% |
| regex_nfa | 757.9 | 4184.5 | +452.12% | **WIN** | 0.008 | disjoint | -73.2% | -16.8% |
| utf8_base64 | 712.6 | 2402.1 | +237.09% | **WIN** | 0.008 | disjoint | -72.2% | -1.8% |
| lz77_codec | 452.4 | 1948.5 | +330.70% | **WIN** | 0.008 | disjoint | -74.0% | -9.0% |
| huffman | 262.9 | 1669.0 | +534.84% | **WIN** | 0.008 | disjoint | -66.5% | +8.0% |
| bwt_rle | 517.1 | 1340.0 | +159.14% | **WIN** | 0.008 | disjoint | -47.4% | +67.9% |
| chacha_poly | 827.6 | 3137.4 | +279.10% | **WIN** | 0.008 | disjoint | -87.0% | +27.3% |
| blake2_sip | 1238.0 | 3015.3 | +143.56% | **WIN** | 0.008 | disjoint | -66.7% | +22.2% |
| bignum_rsa | 1179.2 | 3101.4 | +163.01% | **WIN** | 0.008 | disjoint | -81.3% | -18.4% |
| sort_suite | 557.1 | 1584.0 | +184.33% | **WIN** | 0.008 | disjoint | -67.6% | +2.9% |
| graph_dijkstra | 252.3 | 839.7 | +232.82% | **WIN** | 0.008 | disjoint | -67.3% | +9.5% |
| rbtree_hash | 331.8 | 742.6 | +123.81% | **WIN** | 0.008 | disjoint | -47.8% | +22.1% |
| bytecode_vm | 371.8 | 959.6 | +158.10% | **WIN** | 0.008 | disjoint | -53.2% | -12.8% |
| bf_interp | 464.4 | 1633.3 | +251.70% | **WIN** | 0.008 | disjoint | -7.3% | +127.8% |
| lisp_eval | 351.9 | 1240.0 | +252.37% | **WIN** | 0.008 | disjoint | -82.6% | -38.8% |
| fft_radix2 | 591.5 | 2001.6 | +238.39% | **WIN** | 0.008 | disjoint | -66.4% | +54.2% |
| gemm_lu | 268.6 | 806.2 | +200.15% | **WIN** | 0.008 | disjoint | -67.8% | +14.9% |
| raytrace | 378.7 | 1286.8 | +239.79% | **WIN** | 0.008 | disjoint | -71.6% | +41.2% |
| nbody_mandel | 281.5 | 1079.9 | +283.62% | **WIN** | 0.008 | disjoint | -80.6% | -9.9% |
| img_conv_simd | 507.5 | 1488.0 | +193.20% | **WIN** | 0.008 | disjoint | -62.6% | +62.2% |
| q8_matmul | 207.1 | 1312.9 | +533.94% | **WIN** | 0.008 | disjoint | -83.2% | -28.9% |
| mem_scan_simd | 1385.3 | 4505.8 | +225.26% | **WIN** | 0.008 | disjoint | -9.9% | +99.1% |
| code_footprint | 427.8 | 739.1 | +72.77% | **WIN** | 0.008 | disjoint | -40.6% | +38.7% |
| page_straddle | 605.0 | 4618.9 | +663.45% | **WIN** | 0.008 | disjoint | -69.6% | -42.4% |
| smc_icache | 354.8 | 568.1 | +60.12% | **WIN** | 0.008 | disjoint | +1.2% | +61.3% |
| bitfield_w32_o0 | 732.6 | 1611.1 | +119.92% | **WIN** | 0.008 | disjoint | -70.0% | +14.1% |
| bitfield_w32_o2 | 802.7 | 1744.7 | +117.35% | **WIN** | 0.008 | disjoint | -71.3% | -1.1% |
| protocol_fsm | 457.9 | 927.0 | +102.45% | **WIN** | 0.008 | disjoint | -53.5% | +19.2% |
| cpp_stl_eh | 189.9 | 427.5 | +125.12% | **WIN** | 0.008 | disjoint | -58.9% | +21.1% |
| zig_std_vec | 252.9 | 506.3 | +100.20% | **WIN** | 0.008 | disjoint | -48.6% | +18.5% |
| e2e_sqlite | 190.5 | 464.2 | +143.67% | **WIN** | 0.008 | disjoint | -68.2% | -17.9% |
| e2e_quickjs | 239.4 | 516.8 | +115.87% | **WIN** | 0.008 | disjoint | -57.4% | +7.5% |
| e2e_zstd | 471.7 | 711.7 | +50.88% | **WIN** | 0.008 | disjoint | -29.5% | +66.2% |
| e2e_compiler_vm | 713.3 | 1600.4 | +124.37% | **WIN** | 0.008 | disjoint | -65.5% | -9.1% |
| e2e_http_crypto_pipeline | 802.4 | 1880.6 | +134.37% | **WIN** | 0.008 | disjoint | -60.2% | +21.5% |
| e2e_graphics_png | 748.8 | 1969.6 | +163.03% | **WIN** | 0.008 | disjoint | -71.6% | -9.6% |
| e2e_kv_engine | 722.4 | 1489.1 | +106.13% | **WIN** | 0.008 | disjoint | -53.6% | +36.8% |
| e2e_transformer | 444.1 | 1370.5 | +208.60% | **WIN** | 0.008 | disjoint | -65.0% | +25.6% |
| e2e_chess | 577.1 | 1610.5 | +179.07% | **WIN** | 0.008 | disjoint | -75.0% | -12.6% |
| core/sieve+fib | 1340.9 | 2700.9 | +101.42% | **WIN** | 0.012 | disjoint | -62.1% | +13.5% |
| core/kbench-mem | 2413.0 | 2473.2 | +2.49% | ~ | 0.310 | overlap | +50.7% | +102.7% |
| core/kbench-fib | 1421.4 | 2207.4 | +55.30% | **WIN** | 0.008 | disjoint | -22.5% | -11.6% |
| core/kbench-fp | 791.1 | 1688.6 | +113.45% | **WIN** | 0.008 | disjoint | -75.4% | -16.7% |
| core/kbench-sha | 3051.2 | 5217.1 | +70.99% | **WIN** | 0.008 | disjoint | -56.6% | -23.5% |
| core/kbench-interp | 2121.7 | 3475.1 | +63.79% | **WIN** | 0.008 | disjoint | -32.5% | -11.2% |

## Detailed Results: `wasmtime-aot-warm`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 455.0 | 1249.9 | +174.70% | **WIN** | 0.008 | disjoint | - | +27.2% |
| regex_nfa | 1486.0 | 10456.4 | +603.66% | **WIN** | 0.008 | disjoint | - | -16.8% |
| utf8_base64 | 1027.3 | 3484.8 | +239.22% | **WIN** | 0.008 | disjoint | - | -1.8% |
| lz77_codec | 759.4 | 3548.3 | +367.25% | **WIN** | 0.008 | disjoint | - | -9.0% |
| huffman | 376.8 | 2872.9 | +662.45% | **WIN** | 0.008 | disjoint | - | +8.0% |
| bwt_rle | 854.6 | 2760.4 | +223.00% | **WIN** | 0.008 | disjoint | - | +67.9% |
| chacha_poly | 1864.3 | 4283.4 | +129.76% | **WIN** | 0.008 | disjoint | - | +27.3% |
| blake2_sip | 2133.5 | 4604.6 | +115.82% | **WIN** | 0.008 | disjoint | - | +22.2% |
| bignum_rsa | 2930.1 | 4415.1 | +50.68% | **WIN** | 0.008 | disjoint | - | -18.4% |
| sort_suite | 968.8 | 2485.3 | +156.53% | **WIN** | 0.008 | disjoint | - | +2.9% |
| graph_dijkstra | 430.0 | 1503.0 | +249.53% | **WIN** | 0.008 | disjoint | - | +9.5% |
| rbtree_hash | 844.0 | 2037.0 | +141.35% | **WIN** | 0.008 | disjoint | - | +22.1% |
| bytecode_vm | 617.8 | 1536.1 | +148.64% | **WIN** | 0.008 | disjoint | - | -12.8% |
| bf_interp | 585.2 | 2489.4 | +325.39% | **WIN** | 0.008 | disjoint | - | +127.8% |
| lisp_eval | 580.8 | 1614.8 | +178.03% | **WIN** | 0.008 | disjoint | - | -38.8% |
| fft_radix2 | 1059.9 | 2964.6 | +179.71% | **WIN** | 0.008 | disjoint | - | +54.2% |
| gemm_lu | 601.7 | 1569.1 | +160.78% | **WIN** | 0.008 | disjoint | - | +14.9% |
| raytrace | 757.6 | 2207.9 | +191.43% | **WIN** | 0.008 | disjoint | - | +41.2% |
| nbody_mandel | 804.8 | 2001.9 | +148.75% | **WIN** | 0.008 | disjoint | - | -9.9% |
| img_conv_simd | 1292.7 | 3635.4 | +181.23% | **WIN** | 0.008 | disjoint | - | +62.2% |
| q8_matmul | 490.6 | 3374.5 | +587.83% | **WIN** | 0.008 | disjoint | - | -28.9% |
| mem_scan_simd | 2037.0 | 8519.3 | +318.23% | **WIN** | 0.008 | disjoint | - | +99.1% |
| code_footprint | 796.6 | 1174.9 | +47.49% | **WIN** | 0.008 | disjoint | - | +38.7% |
| page_straddle | 884.0 | 7025.4 | +694.73% | **WIN** | 0.008 | disjoint | - | -42.4% |
| smc_icache | 781.1 | 1172.6 | +50.12% | **WIN** | 0.008 | disjoint | - | +61.3% |
| bitfield_w32_o0 | 1394.6 | 2369.1 | +69.88% | **WIN** | 0.008 | disjoint | - | +14.1% |
| bitfield_w32_o2 | 1598.7 | 2506.5 | +56.78% | **WIN** | 0.008 | disjoint | - | -1.1% |
| protocol_fsm | 920.4 | 1779.7 | +93.36% | **WIN** | 0.008 | disjoint | - | +19.2% |
| cpp_stl_eh | 519.4 | 968.0 | +86.37% | **WIN** | 0.008 | disjoint | - | +21.1% |
| zig_std_vec | 644.2 | 1259.2 | +95.47% | **WIN** | 0.008 | disjoint | - | +18.5% |
| e2e_sqlite | 452.4 | 924.9 | +104.44% | **WIN** | 0.008 | disjoint | - | -17.9% |
| e2e_quickjs | 515.9 | 1031.7 | +99.98% | **WIN** | 0.008 | disjoint | - | +7.5% |
| e2e_zstd | 1353.8 | 2115.7 | +56.28% | **WIN** | 0.008 | disjoint | - | +66.2% |
| e2e_compiler_vm | 1490.6 | 2628.9 | +76.37% | **WIN** | 0.008 | disjoint | - | -9.1% |
| e2e_http_crypto_pipeline | 1463.6 | 3498.0 | +139.00% | **WIN** | 0.008 | disjoint | - | +21.5% |
| e2e_graphics_png | 1523.5 | 3407.3 | +123.65% | **WIN** | 0.008 | disjoint | - | -9.6% |
| e2e_kv_engine | 1177.9 | 2324.2 | +97.32% | **WIN** | 0.008 | disjoint | - | +36.8% |
| e2e_transformer | 894.1 | 2515.9 | +181.39% | **WIN** | 0.008 | disjoint | - | +25.6% |
| e2e_chess | 814.2 | 2058.6 | +152.84% | **WIN** | 0.008 | disjoint | - | -12.6% |
| core/sieve+fib | 2526.2 | 4306.1 | +70.46% | **WIN** | 0.008 | disjoint | - | +13.5% |
| core/kbench-mem | 3461.4 | 3458.7 | -0.08% | ~ | 0.841 | overlap | - | +102.7% |
| core/kbench-fib | 2333.4 | 3319.1 | +42.24% | **WIN** | 0.012 | disjoint | - | -11.6% |
| core/kbench-fp | 1362.1 | 2289.2 | +68.06% | **WIN** | 0.008 | disjoint | - | -16.7% |
| core/kbench-sha | 4736.6 | 7880.1 | +66.37% | **WIN** | 0.008 | disjoint | - | -23.5% |
| core/kbench-interp | 3102.6 | 4383.8 | +41.29% | **WIN** | 0.008 | disjoint | - | -11.2% |

