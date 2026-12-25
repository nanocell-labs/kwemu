# Benchmark A/B Comparison

- **Baseline**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/baseline.json` (a7d989dfecf0, 2026-12-25T18:35:26.941Z)
- **Candidate**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v2.json` (91845bd41316, 2026-12-25T20:24:17.087Z)
- **Significance criteria**: Mann-Whitney U `p <= 0.05` (or disjoint IQRs) AND `|delta| >= max(1.5%, 1.5 * max(CV%))`

## Backend Summary

| Backend | Geomean Speedup | Geomean Delta | WIN | REG | Noise (~) | Compile Time Delta | JIT Bytes Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native` | **1.049x** | **+4.94%** | 22 | 10 | 13 | - | - |
| `wasmtime-winch` | **1.759x** | **+75.85%** | 45 | 0 | 0 | -21.80% | +18.90% |
| `wasmtime-cranelift` | **2.069x** | **+106.86%** | 45 | 0 | 0 | -54.85% | +19.27% |
| `wasmtime-aot-cold` | **2.128x** | **+112.76%** | 45 | 0 | 0 | -55.39% | +18.75% |
| `wasmtime-aot-warm` | **1.840x** | **+84.00%** | 45 | 0 | 0 | - | +18.75% |

## Detailed Results: `native`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 449.2 | 596.7 | +32.84% | **WIN** | 0.008 | disjoint | - | - |
| regex_nfa | 562.2 | 296.8 | -47.21% | **REG** | 0.008 | disjoint | - | - |
| utf8_base64 | 555.0 | 739.4 | +33.23% | **WIN** | 0.008 | disjoint | - | - |
| lz77_codec | 509.1 | 712.9 | +40.03% | **WIN** | 0.008 | disjoint | - | - |
| huffman | 513.0 | 550.8 | +7.37% | ~ | 0.056 | disjoint | - | - |
| bwt_rle | 477.0 | 464.4 | -2.64% | ~ | 0.095 | disjoint | - | - |
| chacha_poly | 448.9 | 669.9 | +49.23% | **WIN** | 0.008 | disjoint | - | - |
| blake2_sip | 481.2 | 697.0 | +44.85% | **WIN** | 0.008 | disjoint | - | - |
| bignum_rsa | 464.0 | 661.4 | +42.54% | **WIN** | 0.008 | disjoint | - | - |
| sort_suite | 531.9 | 509.9 | -4.14% | ~ | 0.222 | disjoint | - | - |
| graph_dijkstra | 482.3 | 628.8 | +30.38% | **WIN** | 0.008 | disjoint | - | - |
| rbtree_hash | 600.6 | 626.8 | +4.36% | **WIN** | 0.008 | disjoint | - | - |
| bytecode_vm | 454.4 | 455.1 | +0.15% | ~ | 1.000 | overlap | - | - |
| bf_interp | 691.9 | 594.1 | -14.13% | **REG** | 0.016 | disjoint | - | - |
| lisp_eval | 583.8 | 520.7 | -10.81% | **REG** | 0.016 | disjoint | - | - |
| fft_radix2 | 153.6 | 173.4 | +12.89% | **WIN** | 0.008 | disjoint | - | - |
| gemm_lu | 128.9 | 130.2 | +1.01% | ~ | 0.095 | disjoint | - | - |
| raytrace | 133.2 | 149.1 | +11.94% | ~ | 0.095 | disjoint | - | - |
| nbody_mandel | 152.6 | 166.0 | +8.78% | **WIN** | 0.008 | disjoint | - | - |
| img_conv_simd | 290.5 | 342.2 | +17.80% | ~ | 0.151 | disjoint | - | - |
| q8_matmul | 127.9 | 142.6 | +11.49% | **WIN** | 0.008 | disjoint | - | - |
| mem_scan_simd | 423.0 | 490.2 | +15.89% | **WIN** | 0.008 | disjoint | - | - |
| code_footprint | 448.1 | 513.3 | +14.55% | **WIN** | 0.008 | disjoint | - | - |
| page_straddle | 578.8 | 646.4 | +11.68% | **WIN** | 0.032 | disjoint | - | - |
| smc_icache | 574.5 | 689.2 | +19.97% | **WIN** | 0.008 | disjoint | - | - |
| bitfield_w32_o0 | 600.0 | 619.9 | +3.32% | ~ | 0.310 | overlap | - | - |
| bitfield_w32_o2 | 600.7 | 702.4 | +16.93% | **WIN** | 0.008 | disjoint | - | - |
| protocol_fsm | 625.1 | 677.3 | +8.35% | ~ | 0.151 | disjoint | - | - |
| cpp_stl_eh | 520.3 | 558.2 | +7.28% | ~ | 0.151 | disjoint | - | - |
| zig_std_vec | 548.8 | 595.5 | +8.51% | **WIN** | 0.012 | disjoint | - | - |
| e2e_sqlite | 541.7 | 431.3 | -20.38% | **REG** | 0.012 | disjoint | - | - |
| e2e_quickjs | 480.9 | 445.4 | -7.38% | **REG** | 0.008 | disjoint | - | - |
| e2e_zstd | 718.5 | 651.1 | -9.38% | **REG** | 0.008 | disjoint | - | - |
| e2e_compiler_vm | 618.1 | 653.3 | +5.69% | **WIN** | 0.008 | disjoint | - | - |
| e2e_http_crypto_pipeline | 758.8 | 787.1 | +3.73% | **WIN** | 0.008 | disjoint | - | - |
| e2e_graphics_png | 269.0 | 286.1 | +6.36% | **WIN** | 0.008 | disjoint | - | - |
| e2e_kv_engine | 735.0 | 492.7 | -32.97% | **REG** | 0.008 | disjoint | - | - |
| e2e_transformer | 155.9 | 168.1 | +7.83% | **WIN** | 0.008 | disjoint | - | - |
| e2e_chess | 579.7 | 534.5 | -7.80% | **REG** | 0.008 | disjoint | - | - |
| core/sieve+fib | 791.3 | 960.2 | +21.34% | **WIN** | 0.008 | disjoint | - | - |
| core/kbench-mem | 769.3 | 479.3 | -37.70% | **REG** | 0.008 | disjoint | - | - |
| core/kbench-fib | 536.6 | 501.5 | -6.54% | **REG** | 0.008 | disjoint | - | - |
| core/kbench-fp | 321.6 | 343.0 | +6.65% | ~ | 0.095 | disjoint | - | - |
| core/kbench-sha | 681.1 | 685.9 | +0.70% | ~ | 0.690 | overlap | - | - |
| core/kbench-interp | 552.0 | 589.0 | +6.70% | ~ | 0.016 | disjoint | - | - |

## Detailed Results: `wasmtime-winch`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 148.2 | 314.3 | +112.08% | **WIN** | 0.008 | disjoint | -41.6% | +17.5% |
| regex_nfa | 446.1 | 973.8 | +118.29% | **WIN** | 0.008 | disjoint | -49.8% | +7.9% |
| utf8_base64 | 373.6 | 1203.2 | +222.06% | **WIN** | 0.008 | disjoint | -54.6% | -22.6% |
| lz77_codec | 337.9 | 718.3 | +112.58% | **WIN** | 0.008 | disjoint | -39.1% | +18.4% |
| huffman | 455.8 | 762.4 | +67.27% | **WIN** | 0.008 | disjoint | -34.2% | +39.7% |
| bwt_rle | 366.7 | 627.1 | +71.01% | **WIN** | 0.008 | disjoint | -39.1% | +24.8% |
| chacha_poly | 761.1 | 1339.9 | +76.05% | **WIN** | 0.008 | disjoint | -45.3% | +18.6% |
| blake2_sip | 897.4 | 1388.4 | +54.71% | **WIN** | 0.008 | disjoint | -45.6% | +12.7% |
| bignum_rsa | 546.4 | 947.9 | +73.48% | **WIN** | 0.008 | disjoint | -58.5% | -19.1% |
| sort_suite | 402.7 | 763.7 | +89.64% | **WIN** | 0.008 | disjoint | -43.9% | +2.6% |
| graph_dijkstra | 210.3 | 513.3 | +144.08% | **WIN** | 0.008 | disjoint | -40.7% | +35.1% |
| rbtree_hash | 321.3 | 453.9 | +41.27% | **WIN** | 0.012 | disjoint | -21.6% | +18.3% |
| bytecode_vm | 215.5 | 351.9 | +63.29% | **WIN** | 0.008 | disjoint | -19.8% | +9.7% |
| bf_interp | 248.9 | 611.1 | +145.52% | **WIN** | 0.008 | disjoint | +32.4% | +162.9% |
| lisp_eval | 218.3 | 324.5 | +48.65% | **WIN** | 0.008 | disjoint | -28.7% | +26.8% |
| fft_radix2 | 165.0 | 310.7 | +88.30% | **WIN** | 0.012 | disjoint | -10.8% | +38.0% |
| gemm_lu | 102.8 | 187.5 | +82.39% | **WIN** | 0.008 | disjoint | -22.5% | +5.3% |
| raytrace | 143.3 | 241.6 | +68.60% | **WIN** | 0.008 | disjoint | -32.7% | -14.7% |
| nbody_mandel | 130.9 | 208.7 | +59.43% | **WIN** | 0.008 | disjoint | -33.2% | -25.6% |
| img_conv_simd | 643.7 | 988.1 | +53.50% | **WIN** | 0.008 | disjoint | -20.9% | +35.5% |
| q8_matmul | 246.7 | 587.5 | +138.14% | **WIN** | 0.008 | disjoint | -47.3% | -38.3% |
| mem_scan_simd | 744.2 | 1024.9 | +37.72% | **WIN** | 0.008 | disjoint | -18.5% | +20.4% |
| code_footprint | 326.2 | 464.3 | +42.34% | **WIN** | 0.008 | disjoint | +6.4% | +35.8% |
| page_straddle | 350.7 | 477.0 | +36.01% | **WIN** | 0.008 | disjoint | -28.6% | +21.0% |
| smc_icache | 224.1 | 303.0 | +35.21% | **WIN** | 0.008 | disjoint | -18.9% | +52.7% |
| bitfield_w32_o0 | 388.5 | 679.4 | +74.88% | **WIN** | 0.008 | disjoint | -36.6% | +24.1% |
| bitfield_w32_o2 | 480.2 | 1492.9 | +210.89% | **WIN** | 0.008 | disjoint | -27.2% | -0.1% |
| protocol_fsm | 263.3 | 413.7 | +57.12% | **WIN** | 0.008 | disjoint | -24.6% | -1.7% |
| cpp_stl_eh | 203.7 | 302.2 | +48.36% | **WIN** | 0.008 | disjoint | -20.2% | +18.5% |
| zig_std_vec | 275.8 | 402.1 | +45.79% | **WIN** | 0.008 | disjoint | -16.3% | +21.8% |
| e2e_sqlite | 149.0 | 277.7 | +86.38% | **WIN** | 0.008 | disjoint | -17.1% | +17.8% |
| e2e_quickjs | 183.1 | 302.8 | +65.37% | **WIN** | 0.008 | disjoint | -5.8% | +34.0% |
| e2e_zstd | 456.6 | 691.5 | +51.45% | **WIN** | 0.008 | disjoint | -16.7% | +19.4% |
| e2e_compiler_vm | 344.0 | 545.4 | +58.55% | **WIN** | 0.008 | disjoint | -9.6% | +46.2% |
| e2e_http_crypto_pipeline | 505.8 | 793.0 | +56.78% | **WIN** | 0.008 | disjoint | -18.0% | +31.6% |
| e2e_graphics_png | 421.3 | 642.1 | +52.41% | **WIN** | 0.008 | disjoint | -23.5% | -4.9% |
| e2e_kv_engine | 414.2 | 680.2 | +64.22% | **WIN** | 0.008 | disjoint | -18.4% | +31.6% |
| e2e_transformer | 328.9 | 468.2 | +42.35% | **WIN** | 0.008 | disjoint | -23.9% | -2.3% |
| e2e_chess | 265.5 | 499.7 | +88.21% | **WIN** | 0.008 | disjoint | +2.5% | +42.0% |
| core/sieve+fib | 793.7 | 1302.4 | +64.09% | **WIN** | 0.008 | disjoint | -27.2% | +43.1% |
| core/kbench-mem | 888.3 | 1815.8 | +104.41% | **WIN** | 0.012 | disjoint | -35.3% | +27.8% |
| core/kbench-fib | 684.1 | 1277.8 | +86.79% | **WIN** | 0.008 | disjoint | -30.6% | +0.1% |
| core/kbench-fp | 183.4 | 334.3 | +82.28% | **WIN** | 0.008 | disjoint | -31.9% | -11.3% |
| core/kbench-sha | 1536.5 | 2384.3 | +55.18% | **WIN** | 0.008 | disjoint | -23.8% | +35.3% |
| core/kbench-interp | 580.5 | 1206.7 | +107.87% | **WIN** | 0.008 | disjoint | -85.2% | -74.1% |

## Detailed Results: `wasmtime-cranelift`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 188.3 | 474.7 | +152.10% | **WIN** | 0.008 | disjoint | -63.5% | +54.5% |
| regex_nfa | 777.9 | 2301.4 | +195.85% | **WIN** | 0.008 | disjoint | -70.4% | +0.8% |
| utf8_base64 | 717.6 | 1914.0 | +166.72% | **WIN** | 0.008 | disjoint | -62.3% | +20.5% |
| lz77_codec | 470.0 | 1550.2 | +229.83% | **WIN** | 0.008 | disjoint | -66.1% | -11.8% |
| huffman | 257.8 | 1414.2 | +448.56% | **WIN** | 0.008 | disjoint | -57.5% | +23.3% |
| bwt_rle | 522.7 | 1269.3 | +142.84% | **WIN** | 0.008 | disjoint | -54.3% | +39.6% |
| chacha_poly | 840.6 | 2468.3 | +193.64% | **WIN** | 0.008 | disjoint | -80.4% | -7.8% |
| blake2_sip | 1304.8 | 2752.2 | +110.93% | **WIN** | 0.008 | disjoint | -62.0% | +11.6% |
| bignum_rsa | 1214.7 | 2736.1 | +125.25% | **WIN** | 0.008 | disjoint | -74.9% | +9.9% |
| sort_suite | 575.3 | 1370.4 | +138.21% | **WIN** | 0.008 | disjoint | -64.3% | +4.4% |
| graph_dijkstra | 252.4 | 705.2 | +179.40% | **WIN** | 0.008 | disjoint | -59.7% | +18.1% |
| rbtree_hash | 351.3 | 656.2 | +86.79% | **WIN** | 0.012 | disjoint | -55.1% | +3.4% |
| bytecode_vm | 372.7 | 739.5 | +98.42% | **WIN** | 0.008 | disjoint | -44.4% | +1.6% |
| bf_interp | 447.6 | 1332.1 | +197.61% | **WIN** | 0.008 | disjoint | +3.9% | +163.0% |
| lisp_eval | 350.0 | 861.2 | +146.06% | **WIN** | 0.008 | disjoint | -58.2% | +37.9% |
| fft_radix2 | 652.2 | 1153.6 | +76.88% | **WIN** | 0.008 | disjoint | -51.7% | +19.1% |
| gemm_lu | 254.2 | 486.7 | +91.46% | **WIN** | 0.008 | disjoint | -58.5% | +2.0% |
| raytrace | 421.1 | 698.6 | +65.90% | **WIN** | 0.008 | disjoint | -40.1% | +44.8% |
| nbody_mandel | 302.4 | 783.9 | +159.23% | **WIN** | 0.008 | disjoint | -75.9% | -33.0% |
| img_conv_simd | 542.0 | 970.3 | +79.02% | **WIN** | 0.008 | disjoint | -47.4% | +48.6% |
| q8_matmul | 202.7 | 487.1 | +140.31% | **WIN** | 0.008 | disjoint | -48.0% | -24.8% |
| mem_scan_simd | 1465.8 | 2071.4 | +41.32% | **WIN** | 0.008 | disjoint | -10.5% | +33.7% |
| code_footprint | 440.0 | 589.0 | +33.86% | **WIN** | 0.008 | disjoint | -13.1% | +62.1% |
| page_straddle | 609.8 | 969.5 | +58.99% | **WIN** | 0.008 | disjoint | -33.1% | +18.7% |
| smc_icache | 469.9 | 578.2 | +23.05% | **WIN** | 0.008 | disjoint | +18.2% | +53.6% |
| bitfield_w32_o0 | 764.6 | 1667.1 | +118.04% | **WIN** | 0.008 | disjoint | -69.7% | +9.9% |
| bitfield_w32_o2 | 796.3 | 1463.2 | +83.75% | **WIN** | 0.008 | disjoint | -51.5% | +13.1% |
| protocol_fsm | 482.4 | 938.9 | +94.63% | **WIN** | 0.008 | disjoint | -49.0% | +24.7% |
| cpp_stl_eh | 193.4 | 365.0 | +88.73% | **WIN** | 0.008 | disjoint | -51.3% | +45.7% |
| zig_std_vec | 269.7 | 449.4 | +66.63% | **WIN** | 0.008 | disjoint | -42.1% | +54.9% |
| e2e_sqlite | 192.7 | 412.0 | +113.80% | **WIN** | 0.008 | disjoint | -60.7% | +6.2% |
| e2e_quickjs | 243.0 | 460.8 | +89.63% | **WIN** | 0.008 | disjoint | -51.7% | +23.9% |
| e2e_zstd | 502.0 | 970.2 | +93.27% | **WIN** | 0.008 | disjoint | -56.7% | +6.8% |
| e2e_compiler_vm | 744.1 | 1266.4 | +70.19% | **WIN** | 0.008 | disjoint | -50.6% | +36.2% |
| e2e_http_crypto_pipeline | 842.9 | 1634.6 | +93.93% | **WIN** | 0.008 | disjoint | -53.9% | +38.1% |
| e2e_graphics_png | 693.6 | 1452.2 | +109.37% | **WIN** | 0.008 | disjoint | -61.1% | -8.5% |
| e2e_kv_engine | 717.9 | 1422.5 | +98.15% | **WIN** | 0.008 | disjoint | -50.8% | +51.5% |
| e2e_transformer | 488.3 | 878.1 | +79.83% | **WIN** | 0.008 | disjoint | -54.0% | +11.8% |
| e2e_chess | 593.6 | 1368.6 | +130.56% | **WIN** | 0.008 | disjoint | -63.9% | +13.1% |
| core/sieve+fib | 1435.0 | 3145.4 | +119.19% | **WIN** | 0.008 | disjoint | -62.3% | +34.8% |
| core/kbench-mem | 2593.1 | 4362.5 | +68.23% | **WIN** | 0.008 | disjoint | -23.2% | +28.8% |
| core/kbench-fib | 1500.1 | 2612.6 | +74.16% | **WIN** | 0.008 | disjoint | -29.8% | +0.8% |
| core/kbench-fp | 780.0 | 1185.2 | +51.95% | **WIN** | 0.008 | disjoint | -36.2% | +13.4% |
| core/kbench-sha | 3054.2 | 5362.2 | +75.57% | **WIN** | 0.008 | disjoint | -35.6% | +36.3% |
| core/kbench-interp | 2091.9 | 3517.0 | +68.12% | **WIN** | 0.008 | disjoint | -28.2% | +22.9% |

## Detailed Results: `wasmtime-aot-cold`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 188.6 | 473.2 | +150.90% | **WIN** | 0.008 | disjoint | -62.8% | +54.0% |
| regex_nfa | 757.9 | 2222.4 | +193.23% | **WIN** | 0.008 | disjoint | -70.5% | +0.3% |
| utf8_base64 | 712.6 | 1909.1 | +167.91% | **WIN** | 0.008 | disjoint | -64.2% | +20.0% |
| lz77_codec | 452.4 | 1557.8 | +244.34% | **WIN** | 0.008 | disjoint | -66.5% | -12.2% |
| huffman | 262.9 | 1380.0 | +424.91% | **WIN** | 0.008 | disjoint | -56.7% | +22.3% |
| bwt_rle | 517.1 | 1241.3 | +140.05% | **WIN** | 0.008 | disjoint | -52.6% | +38.6% |
| chacha_poly | 827.6 | 2464.1 | +197.74% | **WIN** | 0.008 | disjoint | -81.3% | -8.1% |
| blake2_sip | 1238.0 | 2766.7 | +123.48% | **WIN** | 0.008 | disjoint | -62.5% | +11.1% |
| bignum_rsa | 1179.2 | 2700.6 | +129.02% | **WIN** | 0.008 | disjoint | -75.4% | +9.7% |
| sort_suite | 557.1 | 1346.0 | +141.61% | **WIN** | 0.008 | disjoint | -63.4% | +4.6% |
| graph_dijkstra | 252.3 | 726.7 | +188.03% | **WIN** | 0.008 | disjoint | -60.6% | +17.2% |
| rbtree_hash | 331.8 | 658.8 | +98.55% | **WIN** | 0.008 | disjoint | -56.1% | +3.0% |
| bytecode_vm | 371.8 | 718.7 | +93.30% | **WIN** | 0.008 | disjoint | -41.3% | +0.8% |
| bf_interp | 464.4 | 1331.4 | +186.69% | **WIN** | 0.008 | disjoint | +18.0% | +162.0% |
| lisp_eval | 351.9 | 848.1 | +141.01% | **WIN** | 0.008 | disjoint | -57.4% | +36.8% |
| fft_radix2 | 591.5 | 1102.7 | +86.42% | **WIN** | 0.008 | disjoint | -54.8% | +18.8% |
| gemm_lu | 268.6 | 490.0 | +82.43% | **WIN** | 0.008 | disjoint | -56.0% | +1.4% |
| raytrace | 378.7 | 699.8 | +84.79% | **WIN** | 0.008 | disjoint | -45.2% | +44.5% |
| nbody_mandel | 281.5 | 758.5 | +169.45% | **WIN** | 0.008 | disjoint | -76.2% | -33.1% |
| img_conv_simd | 507.5 | 963.1 | +89.77% | **WIN** | 0.008 | disjoint | -49.8% | +47.6% |
| q8_matmul | 207.1 | 533.7 | +157.70% | **WIN** | 0.008 | disjoint | -53.5% | -25.3% |
| mem_scan_simd | 1385.3 | 2032.7 | +46.73% | **WIN** | 0.008 | disjoint | -8.5% | +33.9% |
| code_footprint | 427.8 | 568.8 | +32.96% | **WIN** | 0.008 | disjoint | -12.3% | +62.7% |
| page_straddle | 605.0 | 1010.0 | +66.94% | **WIN** | 0.008 | disjoint | -36.7% | +18.2% |
| smc_icache | 354.8 | 549.7 | +54.93% | **WIN** | 0.008 | disjoint | +13.2% | +54.9% |
| bitfield_w32_o0 | 732.6 | 1644.9 | +124.53% | **WIN** | 0.008 | disjoint | -70.0% | +9.5% |
| bitfield_w32_o2 | 802.7 | 1607.8 | +100.30% | **WIN** | 0.008 | disjoint | -54.6% | +13.2% |
| protocol_fsm | 457.9 | 913.2 | +99.43% | **WIN** | 0.008 | disjoint | -49.3% | +24.2% |
| cpp_stl_eh | 189.9 | 377.9 | +99.00% | **WIN** | 0.008 | disjoint | -52.8% | +45.1% |
| zig_std_vec | 252.9 | 454.3 | +79.64% | **WIN** | 0.008 | disjoint | -44.9% | +54.1% |
| e2e_sqlite | 190.5 | 411.8 | +116.17% | **WIN** | 0.008 | disjoint | -61.1% | +5.6% |
| e2e_quickjs | 239.4 | 458.6 | +91.56% | **WIN** | 0.008 | disjoint | -51.4% | +23.3% |
| e2e_zstd | 471.7 | 963.9 | +104.35% | **WIN** | 0.008 | disjoint | -58.4% | +6.1% |
| e2e_compiler_vm | 713.3 | 1259.2 | +76.53% | **WIN** | 0.008 | disjoint | -52.9% | +35.1% |
| e2e_http_crypto_pipeline | 802.4 | 1617.2 | +101.55% | **WIN** | 0.008 | disjoint | -53.3% | +37.5% |
| e2e_graphics_png | 748.8 | 1455.3 | +94.35% | **WIN** | 0.008 | disjoint | -57.4% | -8.8% |
| e2e_kv_engine | 722.4 | 1478.6 | +104.68% | **WIN** | 0.012 | disjoint | -50.6% | +50.9% |
| e2e_transformer | 444.1 | 881.6 | +98.51% | **WIN** | 0.008 | disjoint | -57.5% | +11.5% |
| e2e_chess | 577.1 | 1338.9 | +132.00% | **WIN** | 0.008 | disjoint | -64.6% | +12.6% |
| core/sieve+fib | 1340.9 | 2994.6 | +123.33% | **WIN** | 0.012 | disjoint | -64.1% | +34.3% |
| core/kbench-mem | 2413.0 | 4022.0 | +66.68% | **WIN** | 0.008 | disjoint | -18.4% | +28.9% |
| core/kbench-fib | 1421.4 | 2646.5 | +86.19% | **WIN** | 0.008 | disjoint | -27.8% | +0.9% |
| core/kbench-fp | 791.1 | 1215.4 | +53.63% | **WIN** | 0.008 | disjoint | -38.5% | +12.8% |
| core/kbench-sha | 3051.2 | 5436.7 | +78.18% | **WIN** | 0.008 | disjoint | -36.6% | +35.9% |
| core/kbench-interp | 2121.7 | 3582.8 | +68.86% | **WIN** | 0.008 | disjoint | -34.0% | +22.0% |

## Detailed Results: `wasmtime-aot-warm`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 455.0 | 979.8 | +115.34% | **WIN** | 0.008 | disjoint | - | +54.0% |
| regex_nfa | 1486.0 | 3407.2 | +129.29% | **WIN** | 0.008 | disjoint | - | +0.3% |
| utf8_base64 | 1027.3 | 2700.2 | +162.84% | **WIN** | 0.008 | disjoint | - | +20.0% |
| lz77_codec | 759.4 | 2766.1 | +264.25% | **WIN** | 0.008 | disjoint | - | -12.2% |
| huffman | 376.8 | 2456.2 | +551.86% | **WIN** | 0.008 | disjoint | - | +22.3% |
| bwt_rle | 854.6 | 2170.9 | +154.03% | **WIN** | 0.008 | disjoint | - | +38.6% |
| chacha_poly | 1864.3 | 3575.9 | +91.81% | **WIN** | 0.008 | disjoint | - | -8.1% |
| blake2_sip | 2133.5 | 4026.8 | +88.74% | **WIN** | 0.008 | disjoint | - | +11.1% |
| bignum_rsa | 2930.1 | 3735.4 | +27.48% | **WIN** | 0.008 | disjoint | - | +9.7% |
| sort_suite | 968.8 | 2064.3 | +113.08% | **WIN** | 0.008 | disjoint | - | +4.6% |
| graph_dijkstra | 430.0 | 1247.6 | +190.14% | **WIN** | 0.008 | disjoint | - | +17.2% |
| rbtree_hash | 844.0 | 1232.5 | +46.03% | **WIN** | 0.008 | disjoint | - | +3.0% |
| bytecode_vm | 617.8 | 1114.8 | +80.45% | **WIN** | 0.008 | disjoint | - | +0.8% |
| bf_interp | 585.2 | 2066.1 | +253.06% | **WIN** | 0.008 | disjoint | - | +162.0% |
| lisp_eval | 580.8 | 1309.1 | +125.40% | **WIN** | 0.008 | disjoint | - | +36.8% |
| fft_radix2 | 1059.9 | 1485.0 | +40.11% | **WIN** | 0.008 | disjoint | - | +18.8% |
| gemm_lu | 601.7 | 790.5 | +31.38% | **WIN** | 0.008 | disjoint | - | +1.4% |
| raytrace | 757.6 | 1255.3 | +65.69% | **WIN** | 0.008 | disjoint | - | +44.5% |
| nbody_mandel | 804.8 | 1337.5 | +66.19% | **WIN** | 0.008 | disjoint | - | -33.1% |
| img_conv_simd | 1292.7 | 1923.2 | +48.77% | **WIN** | 0.008 | disjoint | - | +47.6% |
| q8_matmul | 490.6 | 1553.2 | +216.59% | **WIN** | 0.008 | disjoint | - | -25.3% |
| mem_scan_simd | 2037.0 | 2804.6 | +37.68% | **WIN** | 0.008 | disjoint | - | +33.9% |
| code_footprint | 796.6 | 1060.4 | +33.12% | **WIN** | 0.008 | disjoint | - | +62.7% |
| page_straddle | 884.0 | 1216.7 | +37.64% | **WIN** | 0.008 | disjoint | - | +18.2% |
| smc_icache | 781.1 | 1134.2 | +45.21% | **WIN** | 0.008 | disjoint | - | +54.9% |
| bitfield_w32_o0 | 1394.6 | 2289.5 | +64.17% | **WIN** | 0.008 | disjoint | - | +9.5% |
| bitfield_w32_o2 | 1598.7 | 2533.7 | +58.49% | **WIN** | 0.008 | disjoint | - | +13.2% |
| protocol_fsm | 920.4 | 1701.7 | +84.89% | **WIN** | 0.008 | disjoint | - | +24.2% |
| cpp_stl_eh | 519.4 | 820.5 | +57.97% | **WIN** | 0.008 | disjoint | - | +45.1% |
| zig_std_vec | 644.2 | 1056.5 | +64.00% | **WIN** | 0.008 | disjoint | - | +54.1% |
| e2e_sqlite | 452.4 | 815.6 | +80.28% | **WIN** | 0.008 | disjoint | - | +5.6% |
| e2e_quickjs | 515.9 | 904.7 | +75.36% | **WIN** | 0.008 | disjoint | - | +23.3% |
| e2e_zstd | 1353.8 | 2032.5 | +50.13% | **WIN** | 0.008 | disjoint | - | +6.1% |
| e2e_compiler_vm | 1490.6 | 2104.0 | +41.15% | **WIN** | 0.008 | disjoint | - | +35.1% |
| e2e_http_crypto_pipeline | 1463.6 | 2703.7 | +84.73% | **WIN** | 0.008 | disjoint | - | +37.5% |
| e2e_graphics_png | 1523.5 | 2557.1 | +67.84% | **WIN** | 0.008 | disjoint | - | -8.8% |
| e2e_kv_engine | 1177.9 | 2218.4 | +88.34% | **WIN** | 0.008 | disjoint | - | +50.9% |
| e2e_transformer | 894.1 | 1384.0 | +54.79% | **WIN** | 0.008 | disjoint | - | +11.5% |
| e2e_chess | 814.2 | 1751.1 | +115.07% | **WIN** | 0.008 | disjoint | - | +12.6% |
| core/sieve+fib | 2526.2 | 4119.7 | +63.08% | **WIN** | 0.008 | disjoint | - | +34.3% |
| core/kbench-mem | 3461.4 | 5129.7 | +48.20% | **WIN** | 0.008 | disjoint | - | +28.9% |
| core/kbench-fib | 2333.4 | 4230.9 | +81.32% | **WIN** | 0.008 | disjoint | - | +0.9% |
| core/kbench-fp | 1362.1 | 1826.8 | +34.12% | **WIN** | 0.008 | disjoint | - | +12.8% |
| core/kbench-sha | 4736.6 | 7465.2 | +57.61% | **WIN** | 0.008 | disjoint | - | +35.9% |
| core/kbench-interp | 3102.6 | 4162.1 | +34.15% | **WIN** | 0.008 | disjoint | - | +22.0% |

