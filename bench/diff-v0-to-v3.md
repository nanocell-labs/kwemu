# Benchmark A/B Comparison

- **Baseline**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/baseline.json` (a7d989dfecf0, 2026-12-25T18:35:26.941Z)
- **Candidate**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v3.json` (152ffb279324, 2026-12-25T21:04:37.417Z)
- **Significance criteria**: Mann-Whitney U `p <= 0.05` (or disjoint IQRs) AND `|delta| >= max(1.5%, 1.5 * max(CV%))`

## Backend Summary

| Backend | Geomean Speedup | Geomean Delta | WIN | REG | Noise (~) | Compile Time Delta | JIT Bytes Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native` | **1.107x** | **+10.72%** | 26 | 6 | 13 | - | - |
| `wasmtime-winch` | **1.852x** | **+85.24%** | 45 | 0 | 0 | -23.45% | +19.66% |
| `wasmtime-cranelift` | **2.114x** | **+111.39%** | 45 | 0 | 0 | -55.55% | +18.22% |
| `wasmtime-aot-cold` | **2.171x** | **+117.07%** | 45 | 0 | 0 | -55.97% | +17.71% |
| `wasmtime-aot-warm` | **1.880x** | **+87.97%** | 45 | 0 | 0 | - | +17.71% |

## Detailed Results: `native`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 449.2 | 593.1 | +32.03% | ~ | 0.151 | disjoint | - | - |
| regex_nfa | 562.2 | 855.6 | +52.19% | **WIN** | 0.008 | disjoint | - | - |
| utf8_base64 | 555.0 | 742.4 | +33.77% | **WIN** | 0.008 | disjoint | - | - |
| lz77_codec | 509.1 | 714.4 | +40.33% | **WIN** | 0.008 | disjoint | - | - |
| huffman | 513.0 | 549.0 | +7.02% | ~ | 0.056 | disjoint | - | - |
| bwt_rle | 477.0 | 465.9 | -2.33% | ~ | 0.151 | disjoint | - | - |
| chacha_poly | 448.9 | 667.5 | +48.70% | **WIN** | 0.008 | disjoint | - | - |
| blake2_sip | 481.2 | 698.5 | +45.16% | **WIN** | 0.008 | disjoint | - | - |
| bignum_rsa | 464.0 | 681.5 | +46.88% | **WIN** | 0.008 | disjoint | - | - |
| sort_suite | 531.9 | 713.7 | +34.18% | **WIN** | 0.008 | disjoint | - | - |
| graph_dijkstra | 482.3 | 620.4 | +28.63% | **WIN** | 0.008 | disjoint | - | - |
| rbtree_hash | 600.6 | 638.1 | +6.24% | **WIN** | 0.008 | disjoint | - | - |
| bytecode_vm | 454.4 | 474.1 | +4.34% | ~ | 0.016 | disjoint | - | - |
| bf_interp | 691.9 | 748.4 | +8.17% | **WIN** | 0.016 | disjoint | - | - |
| lisp_eval | 583.8 | 610.4 | +4.56% | ~ | 0.222 | disjoint | - | - |
| fft_radix2 | 153.6 | 180.9 | +17.77% | **WIN** | 0.008 | disjoint | - | - |
| gemm_lu | 128.9 | 130.6 | +1.32% | ~ | 0.222 | overlap | - | - |
| raytrace | 133.2 | 151.5 | +13.74% | **WIN** | 0.047 | disjoint | - | - |
| nbody_mandel | 152.6 | 166.9 | +9.37% | **WIN** | 0.008 | disjoint | - | - |
| img_conv_simd | 290.5 | 342.8 | +18.00% | **WIN** | 0.008 | disjoint | - | - |
| q8_matmul | 127.9 | 142.9 | +11.73% | **WIN** | 0.008 | disjoint | - | - |
| mem_scan_simd | 423.0 | 503.8 | +19.10% | ~ | 0.310 | overlap | - | - |
| code_footprint | 448.1 | 502.3 | +12.10% | **WIN** | 0.032 | disjoint | - | - |
| page_straddle | 578.8 | 646.7 | +11.73% | **WIN** | 0.008 | disjoint | - | - |
| smc_icache | 574.5 | 683.6 | +18.99% | **WIN** | 0.012 | disjoint | - | - |
| bitfield_w32_o0 | 600.0 | 678.9 | +13.15% | ~ | 0.095 | disjoint | - | - |
| bitfield_w32_o2 | 600.7 | 752.8 | +25.32% | **WIN** | 0.008 | disjoint | - | - |
| protocol_fsm | 625.1 | 674.3 | +7.87% | **WIN** | 0.016 | disjoint | - | - |
| cpp_stl_eh | 520.3 | 557.7 | +7.19% | **WIN** | 0.008 | disjoint | - | - |
| zig_std_vec | 548.8 | 620.2 | +13.01% | ~ | 0.095 | disjoint | - | - |
| e2e_sqlite | 541.7 | 431.3 | -20.38% | **REG** | 0.008 | disjoint | - | - |
| e2e_quickjs | 480.9 | 444.1 | -7.65% | **REG** | 0.008 | disjoint | - | - |
| e2e_zstd | 718.5 | 649.5 | -9.60% | **REG** | 0.008 | disjoint | - | - |
| e2e_compiler_vm | 618.1 | 663.1 | +7.28% | **WIN** | 0.008 | disjoint | - | - |
| e2e_http_crypto_pipeline | 758.8 | 783.3 | +3.23% | **WIN** | 0.008 | disjoint | - | - |
| e2e_graphics_png | 269.0 | 279.6 | +3.94% | **WIN** | 0.008 | disjoint | - | - |
| e2e_kv_engine | 735.0 | 755.5 | +2.79% | ~ | 0.421 | disjoint | - | - |
| e2e_transformer | 155.9 | 168.5 | +8.08% | **WIN** | 0.008 | disjoint | - | - |
| e2e_chess | 579.7 | 534.8 | -7.75% | **REG** | 0.008 | disjoint | - | - |
| core/sieve+fib | 791.3 | 964.9 | +21.94% | **WIN** | 0.016 | disjoint | - | - |
| core/kbench-mem | 769.3 | 435.4 | -43.40% | **REG** | 0.008 | disjoint | - | - |
| core/kbench-fib | 536.6 | 483.8 | -9.84% | **REG** | 0.008 | disjoint | - | - |
| core/kbench-fp | 321.6 | 343.6 | +6.84% | ~ | 0.095 | disjoint | - | - |
| core/kbench-sha | 681.1 | 690.9 | +1.44% | ~ | 0.548 | overlap | - | - |
| core/kbench-interp | 552.0 | 585.9 | +6.14% | ~ | 0.095 | overlap | - | - |

## Detailed Results: `wasmtime-winch`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 148.2 | 330.8 | +123.21% | **WIN** | 0.008 | disjoint | -43.3% | +15.5% |
| regex_nfa | 446.1 | 985.0 | +120.80% | **WIN** | 0.008 | disjoint | -43.3% | +7.1% |
| utf8_base64 | 373.6 | 1228.5 | +228.83% | **WIN** | 0.008 | disjoint | -63.9% | -43.7% |
| lz77_codec | 337.9 | 736.2 | +117.88% | **WIN** | 0.008 | disjoint | -37.4% | +20.8% |
| huffman | 455.8 | 764.1 | +67.64% | **WIN** | 0.008 | disjoint | -33.2% | +39.1% |
| bwt_rle | 366.7 | 634.3 | +72.98% | **WIN** | 0.008 | disjoint | -36.4% | +50.8% |
| chacha_poly | 761.1 | 1391.8 | +82.87% | **WIN** | 0.008 | disjoint | -45.2% | +30.2% |
| blake2_sip | 897.4 | 1439.5 | +60.41% | **WIN** | 0.008 | disjoint | -46.9% | +12.3% |
| bignum_rsa | 546.4 | 957.3 | +75.20% | **WIN** | 0.008 | disjoint | -59.4% | -19.2% |
| sort_suite | 402.7 | 752.7 | +86.91% | **WIN** | 0.008 | disjoint | -45.3% | +3.5% |
| graph_dijkstra | 210.3 | 530.6 | +152.31% | **WIN** | 0.008 | disjoint | -42.0% | +31.9% |
| rbtree_hash | 321.3 | 506.5 | +57.64% | **WIN** | 0.008 | disjoint | -19.9% | +30.6% |
| bytecode_vm | 215.5 | 382.5 | +77.49% | **WIN** | 0.008 | disjoint | +6.0% | +52.3% |
| bf_interp | 248.9 | 605.2 | +143.15% | **WIN** | 0.008 | disjoint | +35.7% | +159.1% |
| lisp_eval | 218.3 | 345.0 | +58.04% | **WIN** | 0.008 | disjoint | -14.3% | +60.7% |
| fft_radix2 | 165.0 | 327.7 | +98.61% | **WIN** | 0.012 | disjoint | -24.8% | +9.5% |
| gemm_lu | 102.8 | 201.6 | +96.11% | **WIN** | 0.008 | disjoint | -27.7% | -4.8% |
| raytrace | 143.3 | 248.1 | +73.13% | **WIN** | 0.008 | disjoint | -36.9% | -16.4% |
| nbody_mandel | 130.9 | 216.7 | +65.55% | **WIN** | 0.008 | disjoint | -34.0% | -26.7% |
| img_conv_simd | 643.7 | 989.7 | +53.75% | **WIN** | 0.012 | disjoint | -19.6% | +37.7% |
| q8_matmul | 246.7 | 615.6 | +149.53% | **WIN** | 0.008 | disjoint | -48.6% | -38.7% |
| mem_scan_simd | 744.2 | 1157.7 | +55.56% | **WIN** | 0.008 | disjoint | -26.8% | +22.6% |
| code_footprint | 326.2 | 512.8 | +57.20% | **WIN** | 0.008 | disjoint | -30.8% | +8.8% |
| page_straddle | 350.7 | 476.3 | +35.81% | **WIN** | 0.008 | disjoint | -33.7% | +21.3% |
| smc_icache | 224.1 | 327.4 | +46.10% | **WIN** | 0.008 | disjoint | -20.2% | +49.4% |
| bitfield_w32_o0 | 388.5 | 931.9 | +139.87% | **WIN** | 0.008 | disjoint | -52.3% | +6.3% |
| bitfield_w32_o2 | 480.2 | 1741.0 | +262.56% | **WIN** | 0.008 | disjoint | -36.5% | -4.8% |
| protocol_fsm | 263.3 | 456.7 | +73.45% | **WIN** | 0.008 | disjoint | -35.3% | -2.7% |
| cpp_stl_eh | 203.7 | 324.7 | +59.40% | **WIN** | 0.008 | disjoint | -26.8% | +9.0% |
| zig_std_vec | 275.8 | 444.3 | +61.09% | **WIN** | 0.008 | disjoint | -22.7% | +24.8% |
| e2e_sqlite | 149.0 | 281.0 | +88.59% | **WIN** | 0.008 | disjoint | -17.2% | +24.4% |
| e2e_quickjs | 183.1 | 311.3 | +70.02% | **WIN** | 0.008 | disjoint | -9.9% | +33.3% |
| e2e_zstd | 456.6 | 738.8 | +61.80% | **WIN** | 0.008 | disjoint | -18.4% | +17.5% |
| e2e_compiler_vm | 344.0 | 690.0 | +100.58% | **WIN** | 0.008 | disjoint | +5.9% | +67.2% |
| e2e_http_crypto_pipeline | 505.8 | 846.3 | +67.32% | **WIN** | 0.008 | disjoint | -16.2% | +33.9% |
| e2e_graphics_png | 421.3 | 642.4 | +52.48% | **WIN** | 0.008 | disjoint | -26.6% | -8.4% |
| e2e_kv_engine | 414.2 | 722.7 | +74.48% | **WIN** | 0.008 | disjoint | -17.6% | +29.0% |
| e2e_transformer | 328.9 | 481.3 | +46.34% | **WIN** | 0.008 | disjoint | -19.8% | +3.7% |
| e2e_chess | 265.5 | 532.9 | +100.72% | **WIN** | 0.008 | disjoint | +6.8% | +46.0% |
| core/sieve+fib | 793.7 | 1315.5 | +65.74% | **WIN** | 0.008 | disjoint | -24.0% | +43.6% |
| core/kbench-mem | 888.3 | 1762.6 | +98.42% | **WIN** | 0.008 | disjoint | -30.1% | +26.1% |
| core/kbench-fib | 684.1 | 1336.4 | +95.35% | **WIN** | 0.008 | disjoint | -33.7% | -1.5% |
| core/kbench-fp | 183.4 | 330.2 | +80.04% | **WIN** | 0.008 | disjoint | -29.8% | -11.8% |
| core/kbench-sha | 1536.5 | 2395.6 | +55.91% | **WIN** | 0.008 | disjoint | -18.9% | +34.4% |
| core/kbench-interp | 580.5 | 1230.4 | +111.96% | **WIN** | 0.012 | disjoint | -85.3% | -74.2% |

## Detailed Results: `wasmtime-cranelift`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 188.3 | 474.4 | +151.94% | **WIN** | 0.008 | disjoint | -63.6% | +53.7% |
| regex_nfa | 777.9 | 2316.9 | +197.84% | **WIN** | 0.008 | disjoint | -70.6% | -0.4% |
| utf8_base64 | 717.6 | 1934.3 | +169.55% | **WIN** | 0.008 | disjoint | -63.4% | +20.8% |
| lz77_codec | 470.0 | 1543.3 | +228.36% | **WIN** | 0.008 | disjoint | -66.5% | -12.2% |
| huffman | 257.8 | 1380.8 | +435.61% | **WIN** | 0.008 | disjoint | -57.3% | +22.8% |
| bwt_rle | 522.7 | 1279.9 | +144.86% | **WIN** | 0.008 | disjoint | -54.4% | +39.2% |
| chacha_poly | 840.6 | 2461.0 | +192.77% | **WIN** | 0.008 | disjoint | -79.7% | -7.9% |
| blake2_sip | 1304.8 | 2768.6 | +112.19% | **WIN** | 0.008 | disjoint | -62.6% | +11.4% |
| bignum_rsa | 1214.7 | 2895.6 | +138.38% | **WIN** | 0.008 | disjoint | -75.9% | +10.3% |
| sort_suite | 575.3 | 1352.1 | +135.03% | **WIN** | 0.008 | disjoint | -64.4% | +3.8% |
| graph_dijkstra | 252.4 | 730.8 | +189.54% | **WIN** | 0.008 | disjoint | -60.9% | +17.6% |
| rbtree_hash | 351.3 | 657.6 | +87.19% | **WIN** | 0.008 | disjoint | -55.4% | +3.2% |
| bytecode_vm | 372.7 | 726.8 | +95.01% | **WIN** | 0.008 | disjoint | -44.6% | +1.5% |
| bf_interp | 447.6 | 1297.2 | +189.81% | **WIN** | 0.008 | disjoint | +5.4% | +160.8% |
| lisp_eval | 350.0 | 833.7 | +138.20% | **WIN** | 0.008 | disjoint | -57.4% | +36.5% |
| fft_radix2 | 652.2 | 1165.6 | +78.72% | **WIN** | 0.008 | disjoint | -52.2% | +18.3% |
| gemm_lu | 254.2 | 500.8 | +97.01% | **WIN** | 0.008 | disjoint | -57.8% | +2.2% |
| raytrace | 421.1 | 692.9 | +64.55% | **WIN** | 0.008 | disjoint | -40.3% | +42.8% |
| nbody_mandel | 302.4 | 785.3 | +159.69% | **WIN** | 0.008 | disjoint | -75.8% | -33.7% |
| img_conv_simd | 542.0 | 968.3 | +78.65% | **WIN** | 0.008 | disjoint | -47.9% | +48.5% |
| q8_matmul | 202.7 | 530.4 | +161.67% | **WIN** | 0.008 | disjoint | -52.5% | -25.2% |
| mem_scan_simd | 1465.8 | 2493.6 | +70.12% | **WIN** | 0.008 | disjoint | -25.7% | +32.4% |
| code_footprint | 440.0 | 611.3 | +38.93% | **WIN** | 0.008 | disjoint | -15.9% | +61.4% |
| page_straddle | 609.8 | 1023.1 | +67.78% | **WIN** | 0.008 | disjoint | -40.0% | +18.1% |
| smc_icache | 469.9 | 604.0 | +28.54% | **WIN** | 0.008 | disjoint | +8.2% | +51.2% |
| bitfield_w32_o0 | 764.6 | 1897.5 | +148.17% | **WIN** | 0.008 | disjoint | -74.3% | +8.4% |
| bitfield_w32_o2 | 796.3 | 1815.5 | +127.99% | **WIN** | 0.008 | disjoint | -59.0% | +10.2% |
| protocol_fsm | 482.4 | 927.0 | +92.16% | **WIN** | 0.008 | disjoint | -49.1% | +24.2% |
| cpp_stl_eh | 193.4 | 395.3 | +104.40% | **WIN** | 0.012 | disjoint | -55.2% | +43.8% |
| zig_std_vec | 269.7 | 501.0 | +85.76% | **WIN** | 0.008 | disjoint | -48.0% | +55.0% |
| e2e_sqlite | 192.7 | 413.3 | +114.48% | **WIN** | 0.008 | disjoint | -61.2% | +5.4% |
| e2e_quickjs | 243.0 | 460.2 | +89.38% | **WIN** | 0.008 | disjoint | -52.1% | +22.9% |
| e2e_zstd | 502.0 | 978.4 | +94.90% | **WIN** | 0.008 | disjoint | -55.5% | +5.3% |
| e2e_compiler_vm | 744.1 | 1228.9 | +65.15% | **WIN** | 0.008 | disjoint | -49.5% | +35.2% |
| e2e_http_crypto_pipeline | 842.9 | 1641.7 | +94.77% | **WIN** | 0.008 | disjoint | -54.7% | +37.5% |
| e2e_graphics_png | 693.6 | 1454.8 | +109.75% | **WIN** | 0.008 | disjoint | -61.4% | -9.1% |
| e2e_kv_engine | 717.9 | 1426.2 | +98.66% | **WIN** | 0.008 | disjoint | -50.8% | +50.7% |
| e2e_transformer | 488.3 | 870.1 | +78.19% | **WIN** | 0.012 | disjoint | -53.2% | +10.7% |
| e2e_chess | 593.6 | 1400.7 | +135.97% | **WIN** | 0.008 | disjoint | -63.9% | +8.0% |
| core/sieve+fib | 1435.0 | 3167.3 | +120.72% | **WIN** | 0.008 | disjoint | -63.2% | +35.4% |
| core/kbench-mem | 2593.1 | 4396.5 | +69.55% | **WIN** | 0.008 | disjoint | -24.4% | +27.7% |
| core/kbench-fib | 1500.1 | 2629.2 | +75.27% | **WIN** | 0.008 | disjoint | -31.6% | -0.5% |
| core/kbench-fp | 780.0 | 1175.4 | +50.69% | **WIN** | 0.008 | disjoint | -36.3% | +12.5% |
| core/kbench-sha | 3054.2 | 5387.0 | +76.38% | **WIN** | 0.008 | disjoint | -36.2% | +35.5% |
| core/kbench-interp | 2091.9 | 3497.7 | +67.20% | **WIN** | 0.008 | disjoint | -26.1% | +22.4% |

## Detailed Results: `wasmtime-aot-cold`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 188.6 | 478.5 | +153.71% | **WIN** | 0.008 | disjoint | -63.4% | +53.2% |
| regex_nfa | 757.9 | 2272.1 | +199.79% | **WIN** | 0.008 | disjoint | -71.0% | -0.9% |
| utf8_base64 | 712.6 | 1940.2 | +172.27% | **WIN** | 0.008 | disjoint | -65.3% | +20.3% |
| lz77_codec | 452.4 | 1593.3 | +252.19% | **WIN** | 0.008 | disjoint | -67.5% | -12.6% |
| huffman | 262.9 | 1421.7 | +440.78% | **WIN** | 0.008 | disjoint | -58.5% | +21.8% |
| bwt_rle | 517.1 | 1232.4 | +138.33% | **WIN** | 0.008 | disjoint | -53.3% | +38.2% |
| chacha_poly | 827.6 | 2453.9 | +196.51% | **WIN** | 0.008 | disjoint | -81.1% | -8.2% |
| blake2_sip | 1238.0 | 2762.1 | +123.11% | **WIN** | 0.008 | disjoint | -62.8% | +10.9% |
| bignum_rsa | 1179.2 | 2829.3 | +139.93% | **WIN** | 0.008 | disjoint | -76.0% | +10.1% |
| sort_suite | 557.1 | 1332.7 | +139.22% | **WIN** | 0.008 | disjoint | -63.5% | +3.9% |
| graph_dijkstra | 252.3 | 716.5 | +183.99% | **WIN** | 0.008 | disjoint | -59.5% | +16.6% |
| rbtree_hash | 331.8 | 659.8 | +98.85% | **WIN** | 0.008 | disjoint | -56.4% | +2.8% |
| bytecode_vm | 371.8 | 730.2 | +96.40% | **WIN** | 0.008 | disjoint | -41.9% | +0.6% |
| bf_interp | 464.4 | 1320.0 | +184.24% | **WIN** | 0.008 | disjoint | +16.3% | +159.9% |
| lisp_eval | 351.9 | 825.1 | +134.47% | **WIN** | 0.008 | disjoint | -56.8% | +35.5% |
| fft_radix2 | 591.5 | 1152.6 | +94.86% | **WIN** | 0.008 | disjoint | -56.9% | +18.0% |
| gemm_lu | 268.6 | 507.0 | +88.76% | **WIN** | 0.008 | disjoint | -56.6% | +1.6% |
| raytrace | 378.7 | 693.3 | +83.07% | **WIN** | 0.008 | disjoint | -45.5% | +42.5% |
| nbody_mandel | 281.5 | 764.1 | +171.44% | **WIN** | 0.008 | disjoint | -76.6% | -33.8% |
| img_conv_simd | 507.5 | 971.1 | +91.35% | **WIN** | 0.008 | disjoint | -50.7% | +47.5% |
| q8_matmul | 207.1 | 542.0 | +161.71% | **WIN** | 0.008 | disjoint | -54.9% | -25.7% |
| mem_scan_simd | 1385.3 | 2509.0 | +81.12% | **WIN** | 0.008 | disjoint | -28.0% | +32.6% |
| code_footprint | 427.8 | 626.4 | +46.42% | **WIN** | 0.008 | disjoint | -23.4% | +62.0% |
| page_straddle | 605.0 | 1031.0 | +70.41% | **WIN** | 0.008 | disjoint | -40.7% | +17.6% |
| smc_icache | 354.8 | 596.3 | +68.07% | **WIN** | 0.008 | disjoint | +5.4% | +52.4% |
| bitfield_w32_o0 | 732.6 | 1853.6 | +153.02% | **WIN** | 0.008 | disjoint | -74.4% | +8.0% |
| bitfield_w32_o2 | 802.7 | 1704.3 | +112.32% | **WIN** | 0.008 | disjoint | -57.0% | +10.2% |
| protocol_fsm | 457.9 | 924.3 | +101.86% | **WIN** | 0.008 | disjoint | -51.3% | +23.7% |
| cpp_stl_eh | 189.9 | 389.9 | +105.32% | **WIN** | 0.008 | disjoint | -54.7% | +43.2% |
| zig_std_vec | 252.9 | 505.8 | +100.00% | **WIN** | 0.008 | disjoint | -51.1% | +54.2% |
| e2e_sqlite | 190.5 | 407.9 | +114.12% | **WIN** | 0.012 | disjoint | -60.6% | +4.8% |
| e2e_quickjs | 239.4 | 456.2 | +90.56% | **WIN** | 0.008 | disjoint | -51.4% | +22.3% |
| e2e_zstd | 471.7 | 972.5 | +106.17% | **WIN** | 0.008 | disjoint | -57.6% | +4.6% |
| e2e_compiler_vm | 713.3 | 1264.7 | +77.30% | **WIN** | 0.008 | disjoint | -53.0% | +34.1% |
| e2e_http_crypto_pipeline | 802.4 | 1618.8 | +101.74% | **WIN** | 0.008 | disjoint | -53.6% | +37.0% |
| e2e_graphics_png | 748.8 | 1436.3 | +91.81% | **WIN** | 0.008 | disjoint | -57.4% | -9.4% |
| e2e_kv_engine | 722.4 | 1413.9 | +95.72% | **WIN** | 0.008 | disjoint | -48.6% | +50.2% |
| e2e_transformer | 444.1 | 884.0 | +99.05% | **WIN** | 0.008 | disjoint | -57.7% | +10.5% |
| e2e_chess | 577.1 | 1402.0 | +142.94% | **WIN** | 0.008 | disjoint | -65.7% | +7.5% |
| core/sieve+fib | 1340.9 | 3015.4 | +124.88% | **WIN** | 0.012 | disjoint | -65.3% | +34.9% |
| core/kbench-mem | 2413.0 | 4071.5 | +68.73% | **WIN** | 0.008 | disjoint | -20.6% | +27.8% |
| core/kbench-fib | 1421.4 | 2768.6 | +94.78% | **WIN** | 0.008 | disjoint | -32.0% | -0.4% |
| core/kbench-fp | 791.1 | 1192.0 | +50.68% | **WIN** | 0.008 | disjoint | -37.0% | +11.8% |
| core/kbench-sha | 3051.2 | 5287.1 | +73.28% | **WIN** | 0.008 | disjoint | -35.4% | +35.2% |
| core/kbench-interp | 2121.7 | 3456.7 | +62.92% | **WIN** | 0.008 | disjoint | -34.3% | +21.4% |

## Detailed Results: `wasmtime-aot-warm`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 455.0 | 1036.5 | +127.80% | **WIN** | 0.008 | disjoint | - | +53.2% |
| regex_nfa | 1486.0 | 3584.4 | +141.21% | **WIN** | 0.008 | disjoint | - | -0.9% |
| utf8_base64 | 1027.3 | 2713.4 | +164.13% | **WIN** | 0.008 | disjoint | - | +20.3% |
| lz77_codec | 759.4 | 2850.9 | +275.41% | **WIN** | 0.008 | disjoint | - | -12.6% |
| huffman | 376.8 | 2451.7 | +550.66% | **WIN** | 0.008 | disjoint | - | +21.8% |
| bwt_rle | 854.6 | 2325.0 | +172.06% | **WIN** | 0.008 | disjoint | - | +38.2% |
| chacha_poly | 1864.3 | 3466.7 | +85.95% | **WIN** | 0.008 | disjoint | - | -8.2% |
| blake2_sip | 2133.5 | 3985.9 | +86.82% | **WIN** | 0.008 | disjoint | - | +10.9% |
| bignum_rsa | 2930.1 | 4175.1 | +42.49% | **WIN** | 0.008 | disjoint | - | +10.1% |
| sort_suite | 968.8 | 2102.7 | +117.04% | **WIN** | 0.008 | disjoint | - | +3.9% |
| graph_dijkstra | 430.0 | 1306.1 | +203.74% | **WIN** | 0.008 | disjoint | - | +16.6% |
| rbtree_hash | 844.0 | 1246.4 | +47.68% | **WIN** | 0.008 | disjoint | - | +2.8% |
| bytecode_vm | 617.8 | 1116.8 | +80.77% | **WIN** | 0.008 | disjoint | - | +0.6% |
| bf_interp | 585.2 | 2067.8 | +253.35% | **WIN** | 0.008 | disjoint | - | +159.9% |
| lisp_eval | 580.8 | 1356.3 | +133.52% | **WIN** | 0.008 | disjoint | - | +35.5% |
| fft_radix2 | 1059.9 | 1514.0 | +42.84% | **WIN** | 0.008 | disjoint | - | +18.0% |
| gemm_lu | 601.7 | 833.4 | +38.51% | **WIN** | 0.008 | disjoint | - | +1.6% |
| raytrace | 757.6 | 1249.0 | +64.86% | **WIN** | 0.008 | disjoint | - | +42.5% |
| nbody_mandel | 804.8 | 1344.6 | +67.07% | **WIN** | 0.008 | disjoint | - | -33.8% |
| img_conv_simd | 1292.7 | 1876.8 | +45.18% | **WIN** | 0.008 | disjoint | - | +47.5% |
| q8_matmul | 490.6 | 1550.3 | +216.00% | **WIN** | 0.008 | disjoint | - | -25.7% |
| mem_scan_simd | 2037.0 | 3115.7 | +52.96% | **WIN** | 0.008 | disjoint | - | +32.6% |
| code_footprint | 796.6 | 1118.9 | +40.46% | **WIN** | 0.008 | disjoint | - | +62.0% |
| page_straddle | 884.0 | 1237.8 | +40.02% | **WIN** | 0.008 | disjoint | - | +17.6% |
| smc_icache | 781.1 | 1223.7 | +56.66% | **WIN** | 0.008 | disjoint | - | +52.4% |
| bitfield_w32_o0 | 1394.6 | 2552.0 | +82.99% | **WIN** | 0.008 | disjoint | - | +8.0% |
| bitfield_w32_o2 | 1598.7 | 2837.3 | +77.48% | **WIN** | 0.008 | disjoint | - | +10.2% |
| protocol_fsm | 920.4 | 1625.6 | +76.62% | **WIN** | 0.008 | disjoint | - | +23.7% |
| cpp_stl_eh | 519.4 | 842.5 | +62.21% | **WIN** | 0.008 | disjoint | - | +43.2% |
| zig_std_vec | 644.2 | 1105.5 | +71.61% | **WIN** | 0.008 | disjoint | - | +54.2% |
| e2e_sqlite | 452.4 | 811.4 | +79.35% | **WIN** | 0.008 | disjoint | - | +4.8% |
| e2e_quickjs | 515.9 | 904.2 | +75.27% | **WIN** | 0.008 | disjoint | - | +22.3% |
| e2e_zstd | 1353.8 | 2113.1 | +56.09% | **WIN** | 0.008 | disjoint | - | +4.6% |
| e2e_compiler_vm | 1490.6 | 2123.1 | +42.43% | **WIN** | 0.008 | disjoint | - | +34.1% |
| e2e_http_crypto_pipeline | 1463.6 | 2716.6 | +85.61% | **WIN** | 0.008 | disjoint | - | +37.0% |
| e2e_graphics_png | 1523.5 | 2546.5 | +67.15% | **WIN** | 0.008 | disjoint | - | -9.4% |
| e2e_kv_engine | 1177.9 | 2172.0 | +84.40% | **WIN** | 0.008 | disjoint | - | +50.2% |
| e2e_transformer | 894.1 | 1358.8 | +51.97% | **WIN** | 0.008 | disjoint | - | +10.5% |
| e2e_chess | 814.2 | 1785.8 | +119.33% | **WIN** | 0.008 | disjoint | - | +7.5% |
| core/sieve+fib | 2526.2 | 4162.0 | +64.75% | **WIN** | 0.008 | disjoint | - | +34.9% |
| core/kbench-mem | 3461.4 | 5196.4 | +50.12% | **WIN** | 0.008 | disjoint | - | +27.8% |
| core/kbench-fib | 2333.4 | 4403.6 | +88.72% | **WIN** | 0.008 | disjoint | - | -0.4% |
| core/kbench-fp | 1362.1 | 1825.1 | +33.99% | **WIN** | 0.008 | disjoint | - | +11.8% |
| core/kbench-sha | 4736.6 | 7423.1 | +56.72% | **WIN** | 0.008 | disjoint | - | +35.2% |
| core/kbench-interp | 3102.6 | 3931.3 | +26.71% | **WIN** | 0.008 | disjoint | - | +21.4% |

