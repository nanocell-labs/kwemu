# Benchmark A/B Comparison

- **Baseline**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/baseline.json` (a7d989dfecf0, 2026-12-25T18:35:26.941Z)
- **Candidate**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v4.json` (1621f818c65f, 2026-12-25T21:45:17.740Z)
- **Significance criteria**: Mann-Whitney U `p <= 0.05` (or disjoint IQRs) AND `|delta| >= max(1.5%, 1.5 * max(CV%))`

## Backend Summary

| Backend | Geomean Speedup | Geomean Delta | WIN | REG | Noise (~) | Compile Time Delta | JIT Bytes Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native` | **1.078x** | **+7.82%** | 27 | 8 | 10 | - | - |
| `wasmtime-winch` | **1.899x** | **+89.89%** | 45 | 0 | 0 | -26.46% | +18.31% |
| `wasmtime-cranelift` | **2.213x** | **+121.32%** | 45 | 0 | 0 | -55.53% | +30.50% |
| `wasmtime-aot-cold` | **2.260x** | **+126.02%** | 45 | 0 | 0 | -55.71% | +29.83% |
| `wasmtime-aot-warm` | **2.011x** | **+101.07%** | 45 | 0 | 0 | - | +29.83% |

## Detailed Results: `native`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 449.2 | 595.4 | +32.55% | **WIN** | 0.008 | disjoint | - | - |
| regex_nfa | 562.2 | 296.4 | -47.28% | **REG** | 0.008 | disjoint | - | - |
| utf8_base64 | 555.0 | 748.7 | +34.90% | **WIN** | 0.008 | disjoint | - | - |
| lz77_codec | 509.1 | 730.8 | +43.55% | **WIN** | 0.008 | disjoint | - | - |
| huffman | 513.0 | 546.8 | +6.59% | ~ | 0.095 | disjoint | - | - |
| bwt_rle | 477.0 | 475.5 | -0.31% | ~ | 0.421 | overlap | - | - |
| chacha_poly | 448.9 | 670.2 | +49.30% | **WIN** | 0.008 | disjoint | - | - |
| blake2_sip | 481.2 | 699.1 | +45.28% | **WIN** | 0.008 | disjoint | - | - |
| bignum_rsa | 464.0 | 682.5 | +47.09% | **WIN** | 0.008 | disjoint | - | - |
| sort_suite | 531.9 | 712.7 | +33.99% | **WIN** | 0.008 | disjoint | - | - |
| graph_dijkstra | 482.3 | 631.7 | +30.98% | **WIN** | 0.008 | disjoint | - | - |
| rbtree_hash | 600.6 | 643.6 | +7.16% | **WIN** | 0.008 | disjoint | - | - |
| bytecode_vm | 454.4 | 466.0 | +2.55% | ~ | 0.173 | overlap | - | - |
| bf_interp | 691.9 | 609.2 | -11.95% | **REG** | 0.016 | disjoint | - | - |
| lisp_eval | 583.8 | 611.8 | +4.80% | ~ | 0.151 | overlap | - | - |
| fft_radix2 | 153.6 | 180.2 | +17.32% | **WIN** | 0.008 | disjoint | - | - |
| gemm_lu | 128.9 | 130.4 | +1.16% | ~ | 0.151 | overlap | - | - |
| raytrace | 133.2 | 151.0 | +13.36% | ~ | 0.056 | disjoint | - | - |
| nbody_mandel | 152.6 | 165.8 | +8.65% | **WIN** | 0.008 | disjoint | - | - |
| img_conv_simd | 290.5 | 340.7 | +17.28% | **WIN** | 0.008 | disjoint | - | - |
| q8_matmul | 127.9 | 142.6 | +11.49% | **WIN** | 0.008 | disjoint | - | - |
| mem_scan_simd | 423.0 | 533.3 | +26.08% | **WIN** | 0.008 | disjoint | - | - |
| code_footprint | 448.1 | 504.3 | +12.54% | **WIN** | 0.008 | disjoint | - | - |
| page_straddle | 578.8 | 645.1 | +11.45% | **WIN** | 0.032 | disjoint | - | - |
| smc_icache | 574.5 | 689.0 | +19.93% | **WIN** | 0.008 | disjoint | - | - |
| bitfield_w32_o0 | 600.0 | 631.8 | +5.30% | ~ | 0.151 | disjoint | - | - |
| bitfield_w32_o2 | 600.7 | 731.0 | +21.69% | **WIN** | 0.008 | disjoint | - | - |
| protocol_fsm | 625.1 | 682.2 | +9.13% | **WIN** | 0.008 | disjoint | - | - |
| cpp_stl_eh | 520.3 | 545.6 | +4.86% | **WIN** | 0.008 | disjoint | - | - |
| zig_std_vec | 548.8 | 600.1 | +9.35% | **WIN** | 0.008 | disjoint | - | - |
| e2e_sqlite | 541.7 | 431.0 | -20.44% | **REG** | 0.008 | disjoint | - | - |
| e2e_quickjs | 480.9 | 445.1 | -7.44% | **REG** | 0.008 | disjoint | - | - |
| e2e_zstd | 718.5 | 643.1 | -10.49% | **REG** | 0.008 | disjoint | - | - |
| e2e_compiler_vm | 618.1 | 662.2 | +7.13% | **WIN** | 0.008 | disjoint | - | - |
| e2e_http_crypto_pipeline | 758.8 | 781.1 | +2.94% | **WIN** | 0.008 | disjoint | - | - |
| e2e_graphics_png | 269.0 | 286.9 | +6.65% | **WIN** | 0.008 | disjoint | - | - |
| e2e_kv_engine | 735.0 | 761.2 | +3.56% | **WIN** | 0.032 | disjoint | - | - |
| e2e_transformer | 155.9 | 169.1 | +8.47% | **WIN** | 0.008 | disjoint | - | - |
| e2e_chess | 579.7 | 532.8 | -8.09% | **REG** | 0.008 | disjoint | - | - |
| core/sieve+fib | 791.3 | 976.5 | +23.40% | **WIN** | 0.008 | disjoint | - | - |
| core/kbench-mem | 769.3 | 460.3 | -40.17% | **REG** | 0.012 | disjoint | - | - |
| core/kbench-fib | 536.6 | 482.3 | -10.12% | **REG** | 0.016 | disjoint | - | - |
| core/kbench-fp | 321.6 | 347.9 | +8.18% | ~ | 0.095 | disjoint | - | - |
| core/kbench-sha | 681.1 | 689.4 | +1.22% | ~ | 0.690 | overlap | - | - |
| core/kbench-interp | 552.0 | 591.4 | +7.14% | ~ | 0.016 | disjoint | - | - |

## Detailed Results: `wasmtime-winch`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 148.2 | 342.1 | +130.84% | **WIN** | 0.008 | disjoint | -46.4% | +14.2% |
| regex_nfa | 446.1 | 992.2 | +122.42% | **WIN** | 0.008 | disjoint | -46.0% | +5.8% |
| utf8_base64 | 373.6 | 1260.9 | +237.50% | **WIN** | 0.008 | disjoint | -63.2% | -44.2% |
| lz77_codec | 337.9 | 761.1 | +125.24% | **WIN** | 0.008 | disjoint | -42.5% | +19.3% |
| huffman | 455.8 | 801.1 | +75.76% | **WIN** | 0.008 | disjoint | -34.0% | +36.8% |
| bwt_rle | 366.7 | 643.2 | +75.40% | **WIN** | 0.008 | disjoint | -39.3% | +48.7% |
| chacha_poly | 761.1 | 1450.0 | +90.51% | **WIN** | 0.008 | disjoint | -46.0% | +28.2% |
| blake2_sip | 897.4 | 1456.2 | +62.27% | **WIN** | 0.012 | disjoint | -49.3% | +11.7% |
| bignum_rsa | 546.4 | 985.3 | +80.33% | **WIN** | 0.008 | disjoint | -60.3% | -19.6% |
| sort_suite | 402.7 | 780.3 | +93.77% | **WIN** | 0.008 | disjoint | -47.0% | +1.5% |
| graph_dijkstra | 210.3 | 522.8 | +148.60% | **WIN** | 0.008 | disjoint | -42.8% | +30.2% |
| rbtree_hash | 321.3 | 505.7 | +57.39% | **WIN** | 0.008 | disjoint | -20.5% | +28.4% |
| bytecode_vm | 215.5 | 387.5 | +79.81% | **WIN** | 0.008 | disjoint | +5.1% | +51.3% |
| bf_interp | 248.9 | 609.0 | +144.68% | **WIN** | 0.008 | disjoint | +29.3% | +156.2% |
| lisp_eval | 218.3 | 352.8 | +61.61% | **WIN** | 0.008 | disjoint | -16.0% | +58.8% |
| fft_radix2 | 165.0 | 356.2 | +115.88% | **WIN** | 0.012 | disjoint | -25.3% | +8.2% |
| gemm_lu | 102.8 | 215.8 | +109.92% | **WIN** | 0.008 | disjoint | -27.1% | -5.4% |
| raytrace | 143.3 | 261.0 | +82.14% | **WIN** | 0.008 | disjoint | -35.4% | -14.8% |
| nbody_mandel | 130.9 | 235.3 | +79.76% | **WIN** | 0.008 | disjoint | -37.1% | -27.8% |
| img_conv_simd | 643.7 | 1016.0 | +57.84% | **WIN** | 0.008 | disjoint | -19.2% | +37.1% |
| q8_matmul | 246.7 | 617.5 | +150.30% | **WIN** | 0.008 | disjoint | -50.6% | -38.3% |
| mem_scan_simd | 744.2 | 1316.5 | +76.90% | **WIN** | 0.008 | disjoint | -27.8% | +21.5% |
| code_footprint | 326.2 | 506.4 | +55.24% | **WIN** | 0.008 | disjoint | -33.2% | +7.9% |
| page_straddle | 350.7 | 481.6 | +37.33% | **WIN** | 0.008 | disjoint | -31.0% | +19.7% |
| smc_icache | 224.1 | 338.2 | +50.91% | **WIN** | 0.008 | disjoint | -24.4% | +48.8% |
| bitfield_w32_o0 | 388.5 | 915.2 | +135.57% | **WIN** | 0.008 | disjoint | -49.9% | +5.5% |
| bitfield_w32_o2 | 480.2 | 1782.1 | +271.12% | **WIN** | 0.008 | disjoint | -39.0% | -5.5% |
| protocol_fsm | 263.3 | 470.9 | +78.85% | **WIN** | 0.008 | disjoint | -35.5% | -3.6% |
| cpp_stl_eh | 203.7 | 330.4 | +62.20% | **WIN** | 0.008 | disjoint | -31.9% | +9.7% |
| zig_std_vec | 275.8 | 441.2 | +59.97% | **WIN** | 0.008 | disjoint | -26.2% | +23.2% |
| e2e_sqlite | 149.0 | 286.9 | +92.55% | **WIN** | 0.008 | disjoint | -19.4% | +23.9% |
| e2e_quickjs | 183.1 | 315.1 | +72.09% | **WIN** | 0.008 | disjoint | -14.2% | +32.0% |
| e2e_zstd | 456.6 | 761.7 | +66.82% | **WIN** | 0.008 | disjoint | -22.7% | +12.4% |
| e2e_compiler_vm | 344.0 | 700.0 | +103.49% | **WIN** | 0.008 | disjoint | -1.6% | +66.0% |
| e2e_http_crypto_pipeline | 505.8 | 839.3 | +65.94% | **WIN** | 0.008 | disjoint | -19.2% | +32.4% |
| e2e_graphics_png | 421.3 | 654.9 | +55.45% | **WIN** | 0.008 | disjoint | -29.5% | -11.3% |
| e2e_kv_engine | 414.2 | 732.6 | +76.87% | **WIN** | 0.008 | disjoint | -20.0% | +28.0% |
| e2e_transformer | 328.9 | 485.1 | +47.49% | **WIN** | 0.008 | disjoint | -23.6% | +2.4% |
| e2e_chess | 265.5 | 541.0 | +103.77% | **WIN** | 0.008 | disjoint | +1.9% | +44.4% |
| core/sieve+fib | 793.7 | 1305.7 | +64.51% | **WIN** | 0.008 | disjoint | -26.8% | +41.5% |
| core/kbench-mem | 888.3 | 1831.3 | +106.16% | **WIN** | 0.012 | disjoint | -33.2% | +24.5% |
| core/kbench-fib | 684.1 | 1352.4 | +97.69% | **WIN** | 0.008 | disjoint | -35.5% | -2.4% |
| core/kbench-fp | 183.4 | 368.1 | +100.71% | **WIN** | 0.008 | disjoint | -31.8% | -14.6% |
| core/kbench-sha | 1536.5 | 2400.5 | +56.23% | **WIN** | 0.008 | disjoint | -18.1% | +33.3% |
| core/kbench-interp | 580.5 | 1246.1 | +114.66% | **WIN** | 0.008 | disjoint | -84.9% | -74.4% |

## Detailed Results: `wasmtime-cranelift`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 188.3 | 474.8 | +152.15% | **WIN** | 0.008 | disjoint | -61.0% | +66.1% |
| regex_nfa | 777.9 | 2264.5 | +191.10% | **WIN** | 0.008 | disjoint | -68.1% | +42.6% |
| utf8_base64 | 717.6 | 1940.6 | +170.43% | **WIN** | 0.008 | disjoint | -65.6% | +19.7% |
| lz77_codec | 470.0 | 1625.5 | +245.85% | **WIN** | 0.008 | disjoint | -68.3% | -13.1% |
| huffman | 257.8 | 1439.7 | +458.46% | **WIN** | 0.008 | disjoint | -59.5% | +23.0% |
| bwt_rle | 522.7 | 1305.6 | +149.78% | **WIN** | 0.008 | disjoint | -55.6% | +39.6% |
| chacha_poly | 840.6 | 2568.8 | +205.59% | **WIN** | 0.008 | disjoint | -79.8% | +54.4% |
| blake2_sip | 1304.8 | 2810.8 | +115.42% | **WIN** | 0.008 | disjoint | -62.5% | +37.0% |
| bignum_rsa | 1214.7 | 2659.0 | +118.90% | **WIN** | 0.008 | disjoint | -74.1% | +32.5% |
| sort_suite | 575.3 | 1274.7 | +121.57% | **WIN** | 0.008 | disjoint | -61.0% | +14.5% |
| graph_dijkstra | 252.4 | 744.0 | +194.77% | **WIN** | 0.008 | disjoint | -60.9% | +27.0% |
| rbtree_hash | 351.3 | 683.6 | +94.59% | **WIN** | 0.008 | disjoint | -58.7% | +6.0% |
| bytecode_vm | 372.7 | 683.1 | +83.28% | **WIN** | 0.008 | disjoint | -37.9% | +14.5% |
| bf_interp | 447.6 | 1359.4 | +203.71% | **WIN** | 0.008 | disjoint | -0.3% | +167.6% |
| lisp_eval | 350.0 | 844.3 | +141.23% | **WIN** | 0.008 | disjoint | -55.0% | +52.7% |
| fft_radix2 | 652.2 | 1192.4 | +82.83% | **WIN** | 0.008 | disjoint | -45.0% | +71.9% |
| gemm_lu | 254.2 | 587.0 | +130.92% | **WIN** | 0.008 | disjoint | -53.9% | +30.5% |
| raytrace | 421.1 | 822.9 | +95.42% | **WIN** | 0.008 | disjoint | -48.3% | +56.6% |
| nbody_mandel | 302.4 | 855.9 | +183.04% | **WIN** | 0.008 | disjoint | -71.1% | +2.6% |
| img_conv_simd | 542.0 | 1243.5 | +129.43% | **WIN** | 0.008 | disjoint | -51.5% | +51.9% |
| q8_matmul | 202.7 | 637.2 | +214.36% | **WIN** | 0.008 | disjoint | -59.9% | -12.5% |
| mem_scan_simd | 1465.8 | 2993.6 | +104.23% | **WIN** | 0.008 | disjoint | -1.2% | +149.8% |
| code_footprint | 440.0 | 638.9 | +45.20% | **WIN** | 0.008 | disjoint | -19.9% | +60.6% |
| page_straddle | 609.8 | 1019.7 | +67.22% | **WIN** | 0.008 | disjoint | -41.0% | +16.8% |
| smc_icache | 469.9 | 630.5 | +34.18% | **WIN** | 0.008 | disjoint | +6.6% | +50.7% |
| bitfield_w32_o0 | 764.6 | 1943.4 | +154.17% | **WIN** | 0.008 | disjoint | -73.8% | +8.0% |
| bitfield_w32_o2 | 796.3 | 1854.4 | +132.88% | **WIN** | 0.008 | disjoint | -61.0% | +9.6% |
| protocol_fsm | 482.4 | 1018.4 | +111.11% | **WIN** | 0.008 | disjoint | -54.5% | +25.8% |
| cpp_stl_eh | 193.4 | 441.6 | +128.34% | **WIN** | 0.008 | disjoint | -59.5% | +41.8% |
| zig_std_vec | 269.7 | 532.8 | +97.55% | **WIN** | 0.008 | disjoint | -49.3% | +50.9% |
| e2e_sqlite | 192.7 | 419.6 | +117.75% | **WIN** | 0.008 | disjoint | -60.6% | +12.9% |
| e2e_quickjs | 243.0 | 470.7 | +93.70% | **WIN** | 0.008 | disjoint | -52.3% | +31.8% |
| e2e_zstd | 502.0 | 958.7 | +90.98% | **WIN** | 0.008 | disjoint | -52.8% | +20.0% |
| e2e_compiler_vm | 744.1 | 1298.8 | +74.55% | **WIN** | 0.008 | disjoint | -54.3% | +45.0% |
| e2e_http_crypto_pipeline | 842.9 | 1677.0 | +98.96% | **WIN** | 0.008 | disjoint | -54.5% | +60.2% |
| e2e_graphics_png | 693.6 | 1664.7 | +140.01% | **WIN** | 0.008 | disjoint | -65.8% | +7.5% |
| e2e_kv_engine | 717.9 | 1433.4 | +99.67% | **WIN** | 0.008 | disjoint | -52.4% | +50.8% |
| e2e_transformer | 488.3 | 1032.6 | +111.47% | **WIN** | 0.008 | disjoint | -49.0% | +42.1% |
| e2e_chess | 593.6 | 1392.6 | +134.60% | **WIN** | 0.008 | disjoint | -60.7% | +36.1% |
| core/sieve+fib | 1435.0 | 3173.8 | +121.17% | **WIN** | 0.008 | disjoint | -62.1% | +34.0% |
| core/kbench-mem | 2593.1 | 4387.1 | +69.18% | **WIN** | 0.008 | disjoint | -23.2% | +26.1% |
| core/kbench-fib | 1500.1 | 2838.5 | +89.22% | **WIN** | 0.008 | disjoint | -35.9% | -1.3% |
| core/kbench-fp | 780.0 | 1228.8 | +57.54% | **WIN** | 0.008 | disjoint | -28.3% | +35.1% |
| core/kbench-sha | 3054.2 | 5423.2 | +77.57% | **WIN** | 0.008 | disjoint | -37.1% | +34.6% |
| core/kbench-interp | 2091.9 | 3580.9 | +71.18% | **WIN** | 0.008 | disjoint | -30.5% | +21.7% |

## Detailed Results: `wasmtime-aot-cold`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 188.6 | 466.4 | +147.30% | **WIN** | 0.008 | disjoint | -59.7% | +65.6% |
| regex_nfa | 757.9 | 2120.9 | +179.84% | **WIN** | 0.008 | disjoint | -68.4% | +41.9% |
| utf8_base64 | 712.6 | 1923.1 | +169.87% | **WIN** | 0.008 | disjoint | -67.4% | +19.2% |
| lz77_codec | 452.4 | 1634.1 | +261.21% | **WIN** | 0.008 | disjoint | -69.0% | -13.4% |
| huffman | 262.9 | 1431.9 | +444.66% | **WIN** | 0.008 | disjoint | -59.2% | +22.0% |
| bwt_rle | 517.1 | 1247.8 | +141.31% | **WIN** | 0.008 | disjoint | -54.2% | +38.7% |
| chacha_poly | 827.6 | 2491.5 | +201.05% | **WIN** | 0.008 | disjoint | -80.3% | +53.9% |
| blake2_sip | 1238.0 | 2731.6 | +120.65% | **WIN** | 0.008 | disjoint | -62.1% | +36.3% |
| bignum_rsa | 1179.2 | 2786.1 | +136.27% | **WIN** | 0.008 | disjoint | -76.0% | +32.3% |
| sort_suite | 557.1 | 1286.8 | +130.98% | **WIN** | 0.008 | disjoint | -60.6% | +14.7% |
| graph_dijkstra | 252.3 | 716.0 | +183.79% | **WIN** | 0.008 | disjoint | -60.2% | +26.0% |
| rbtree_hash | 331.8 | 674.1 | +103.16% | **WIN** | 0.008 | disjoint | -58.8% | +5.5% |
| bytecode_vm | 371.8 | 676.4 | +81.93% | **WIN** | 0.008 | disjoint | -35.4% | +13.6% |
| bf_interp | 464.4 | 1323.1 | +184.91% | **WIN** | 0.008 | disjoint | +17.0% | +166.6% |
| lisp_eval | 351.9 | 894.0 | +154.05% | **WIN** | 0.008 | disjoint | -58.4% | +51.5% |
| fft_radix2 | 591.5 | 1232.1 | +108.30% | **WIN** | 0.008 | disjoint | -52.3% | +71.6% |
| gemm_lu | 268.6 | 561.0 | +108.86% | **WIN** | 0.008 | disjoint | -48.8% | +29.8% |
| raytrace | 378.7 | 784.7 | +107.21% | **WIN** | 0.008 | disjoint | -50.1% | +56.3% |
| nbody_mandel | 281.5 | 849.0 | +201.60% | **WIN** | 0.008 | disjoint | -72.9% | +2.4% |
| img_conv_simd | 507.5 | 1218.8 | +140.16% | **WIN** | 0.012 | disjoint | -53.9% | +50.8% |
| q8_matmul | 207.1 | 652.9 | +215.26% | **WIN** | 0.008 | disjoint | -61.6% | -12.9% |
| mem_scan_simd | 1385.3 | 3060.3 | +120.91% | **WIN** | 0.008 | disjoint | -7.2% | +149.6% |
| code_footprint | 427.8 | 625.9 | +46.31% | **WIN** | 0.008 | disjoint | -22.1% | +61.2% |
| page_straddle | 605.0 | 1056.1 | +74.56% | **WIN** | 0.008 | disjoint | -42.4% | +16.3% |
| smc_icache | 354.8 | 613.6 | +72.94% | **WIN** | 0.008 | disjoint | +1.5% | +51.9% |
| bitfield_w32_o0 | 732.6 | 1866.7 | +154.80% | **WIN** | 0.008 | disjoint | -74.6% | +7.6% |
| bitfield_w32_o2 | 802.7 | 1780.2 | +121.78% | **WIN** | 0.008 | disjoint | -58.7% | +9.6% |
| protocol_fsm | 457.9 | 982.3 | +114.52% | **WIN** | 0.008 | disjoint | -55.7% | +25.3% |
| cpp_stl_eh | 189.9 | 435.2 | +129.17% | **WIN** | 0.008 | disjoint | -58.7% | +38.4% |
| zig_std_vec | 252.9 | 515.5 | +103.84% | **WIN** | 0.008 | disjoint | -49.1% | +50.0% |
| e2e_sqlite | 190.5 | 415.4 | +118.06% | **WIN** | 0.008 | disjoint | -60.3% | +12.3% |
| e2e_quickjs | 239.4 | 471.4 | +96.91% | **WIN** | 0.008 | disjoint | -51.7% | +31.2% |
| e2e_zstd | 471.7 | 933.3 | +97.86% | **WIN** | 0.008 | disjoint | -54.8% | +19.2% |
| e2e_compiler_vm | 713.3 | 1306.3 | +83.13% | **WIN** | 0.008 | disjoint | -55.6% | +43.8% |
| e2e_http_crypto_pipeline | 802.4 | 1650.2 | +105.66% | **WIN** | 0.008 | disjoint | -53.7% | +59.5% |
| e2e_graphics_png | 748.8 | 1648.4 | +120.14% | **WIN** | 0.008 | disjoint | -61.6% | +7.2% |
| e2e_kv_engine | 722.4 | 1477.5 | +104.53% | **WIN** | 0.008 | disjoint | -52.5% | +50.3% |
| e2e_transformer | 444.1 | 1022.6 | +130.26% | **WIN** | 0.008 | disjoint | -52.9% | +41.7% |
| e2e_chess | 577.1 | 1376.3 | +138.49% | **WIN** | 0.008 | disjoint | -62.0% | +35.6% |
| core/sieve+fib | 1340.9 | 3079.7 | +129.67% | **WIN** | 0.012 | disjoint | -66.4% | +33.5% |
| core/kbench-mem | 2413.0 | 4282.3 | +77.47% | **WIN** | 0.008 | disjoint | -23.6% | +26.2% |
| core/kbench-fib | 1421.4 | 2747.5 | +93.30% | **WIN** | 0.008 | disjoint | -33.0% | -1.2% |
| core/kbench-fp | 791.1 | 1274.7 | +61.13% | **WIN** | 0.008 | disjoint | -30.7% | +34.5% |
| core/kbench-sha | 3051.2 | 5402.6 | +77.06% | **WIN** | 0.008 | disjoint | -37.4% | +34.3% |
| core/kbench-interp | 2121.7 | 3714.7 | +75.08% | **WIN** | 0.008 | disjoint | -36.8% | +20.8% |

## Detailed Results: `wasmtime-aot-warm`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 455.0 | 1101.9 | +142.18% | **WIN** | 0.008 | disjoint | - | +65.6% |
| regex_nfa | 1486.0 | 3394.9 | +128.46% | **WIN** | 0.008 | disjoint | - | +41.9% |
| utf8_base64 | 1027.3 | 2615.0 | +154.55% | **WIN** | 0.008 | disjoint | - | +19.2% |
| lz77_codec | 759.4 | 2916.3 | +284.03% | **WIN** | 0.008 | disjoint | - | -13.4% |
| huffman | 376.8 | 2544.8 | +575.37% | **WIN** | 0.008 | disjoint | - | +22.0% |
| bwt_rle | 854.6 | 2397.4 | +180.53% | **WIN** | 0.008 | disjoint | - | +38.7% |
| chacha_poly | 1864.3 | 3779.4 | +102.72% | **WIN** | 0.008 | disjoint | - | +53.9% |
| blake2_sip | 2133.5 | 3991.1 | +87.07% | **WIN** | 0.008 | disjoint | - | +36.3% |
| bignum_rsa | 2930.1 | 4054.6 | +38.38% | **WIN** | 0.008 | disjoint | - | +32.3% |
| sort_suite | 968.8 | 2068.2 | +113.48% | **WIN** | 0.008 | disjoint | - | +14.7% |
| graph_dijkstra | 430.0 | 1276.3 | +196.81% | **WIN** | 0.008 | disjoint | - | +26.0% |
| rbtree_hash | 844.0 | 1240.0 | +46.92% | **WIN** | 0.008 | disjoint | - | +5.5% |
| bytecode_vm | 617.8 | 1075.9 | +74.15% | **WIN** | 0.008 | disjoint | - | +13.6% |
| bf_interp | 585.2 | 2044.3 | +249.33% | **WIN** | 0.008 | disjoint | - | +166.6% |
| lisp_eval | 580.8 | 1340.9 | +130.87% | **WIN** | 0.008 | disjoint | - | +51.5% |
| fft_radix2 | 1059.9 | 1642.5 | +54.97% | **WIN** | 0.008 | disjoint | - | +71.6% |
| gemm_lu | 601.7 | 1209.0 | +100.93% | **WIN** | 0.008 | disjoint | - | +29.8% |
| raytrace | 757.6 | 1493.4 | +97.12% | **WIN** | 0.008 | disjoint | - | +56.3% |
| nbody_mandel | 804.8 | 1684.9 | +109.36% | **WIN** | 0.008 | disjoint | - | +2.4% |
| img_conv_simd | 1292.7 | 3013.0 | +133.08% | **WIN** | 0.008 | disjoint | - | +50.8% |
| q8_matmul | 490.6 | 1993.5 | +306.34% | **WIN** | 0.008 | disjoint | - | -12.9% |
| mem_scan_simd | 2037.0 | 4276.9 | +109.96% | **WIN** | 0.008 | disjoint | - | +149.6% |
| code_footprint | 796.6 | 1072.5 | +34.63% | **WIN** | 0.008 | disjoint | - | +61.2% |
| page_straddle | 884.0 | 1228.9 | +39.02% | **WIN** | 0.008 | disjoint | - | +16.3% |
| smc_icache | 781.1 | 1286.3 | +64.68% | **WIN** | 0.008 | disjoint | - | +51.9% |
| bitfield_w32_o0 | 1394.6 | 2448.4 | +75.56% | **WIN** | 0.008 | disjoint | - | +7.6% |
| bitfield_w32_o2 | 1598.7 | 2842.4 | +77.79% | **WIN** | 0.008 | disjoint | - | +9.6% |
| protocol_fsm | 920.4 | 1764.0 | +91.66% | **WIN** | 0.008 | disjoint | - | +25.3% |
| cpp_stl_eh | 519.4 | 969.6 | +86.68% | **WIN** | 0.008 | disjoint | - | +38.4% |
| zig_std_vec | 644.2 | 1200.8 | +86.40% | **WIN** | 0.008 | disjoint | - | +50.0% |
| e2e_sqlite | 452.4 | 849.7 | +87.82% | **WIN** | 0.008 | disjoint | - | +12.3% |
| e2e_quickjs | 515.9 | 925.9 | +79.47% | **WIN** | 0.008 | disjoint | - | +31.2% |
| e2e_zstd | 1353.8 | 2079.5 | +53.60% | **WIN** | 0.008 | disjoint | - | +19.2% |
| e2e_compiler_vm | 1490.6 | 2151.7 | +44.35% | **WIN** | 0.008 | disjoint | - | +43.8% |
| e2e_http_crypto_pipeline | 1463.6 | 2867.8 | +95.94% | **WIN** | 0.008 | disjoint | - | +59.5% |
| e2e_graphics_png | 1523.5 | 2924.0 | +91.93% | **WIN** | 0.008 | disjoint | - | +7.2% |
| e2e_kv_engine | 1177.9 | 2193.2 | +86.20% | **WIN** | 0.008 | disjoint | - | +50.3% |
| e2e_transformer | 894.1 | 1895.9 | +112.05% | **WIN** | 0.008 | disjoint | - | +41.7% |
| e2e_chess | 814.2 | 1817.2 | +123.19% | **WIN** | 0.008 | disjoint | - | +35.6% |
| core/sieve+fib | 2526.2 | 4068.8 | +61.06% | **WIN** | 0.008 | disjoint | - | +33.5% |
| core/kbench-mem | 3461.4 | 5206.5 | +50.42% | **WIN** | 0.008 | disjoint | - | +26.2% |
| core/kbench-fib | 2333.4 | 4326.1 | +85.40% | **WIN** | 0.008 | disjoint | - | -1.2% |
| core/kbench-fp | 1362.1 | 2099.3 | +54.12% | **WIN** | 0.008 | disjoint | - | +34.5% |
| core/kbench-sha | 4736.6 | 7683.3 | +62.21% | **WIN** | 0.008 | disjoint | - | +34.3% |
| core/kbench-interp | 3102.6 | 4328.3 | +39.51% | **WIN** | 0.008 | disjoint | - | +20.8% |

