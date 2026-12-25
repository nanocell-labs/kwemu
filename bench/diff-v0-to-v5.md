# Benchmark A/B Comparison

- **Baseline**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/baseline.json` (a7d989dfecf0, 2026-12-25T18:35:26.941Z)
- **Candidate**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v5.json` (8b2464adc145, 2026-12-25T22:26:00.725Z)
- **Significance criteria**: Mann-Whitney U `p <= 0.05` (or disjoint IQRs) AND `|delta| >= max(1.5%, 1.5 * max(CV%))`

## Backend Summary

| Backend | Geomean Speedup | Geomean Delta | WIN | REG | Noise (~) | Compile Time Delta | JIT Bytes Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native` | **1.179x** | **+17.85%** | 39 | 0 | 6 | - | - |
| `wasmtime-winch` | **1.902x** | **+90.24%** | 45 | 0 | 0 | -26.23% | +14.16% |
| `wasmtime-cranelift` | **2.244x** | **+124.45%** | 45 | 0 | 0 | -56.87% | +21.01% |
| `wasmtime-aot-cold` | **2.290x** | **+128.97%** | 45 | 0 | 0 | -57.17% | +20.50% |
| `wasmtime-aot-warm` | **2.014x** | **+101.37%** | 45 | 0 | 0 | - | +20.50% |

## Detailed Results: `native`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 449.2 | 634.6 | +41.27% | **WIN** | 0.008 | disjoint | - | - |
| regex_nfa | 562.2 | 887.6 | +57.88% | **WIN** | 0.008 | disjoint | - | - |
| utf8_base64 | 555.0 | 766.3 | +38.07% | **WIN** | 0.008 | disjoint | - | - |
| lz77_codec | 509.1 | 746.9 | +46.71% | **WIN** | 0.008 | disjoint | - | - |
| huffman | 513.0 | 707.5 | +37.91% | **WIN** | 0.008 | disjoint | - | - |
| bwt_rle | 477.0 | 671.9 | +40.86% | **WIN** | 0.008 | disjoint | - | - |
| chacha_poly | 448.9 | 670.5 | +49.37% | **WIN** | 0.008 | disjoint | - | - |
| blake2_sip | 481.2 | 701.3 | +45.74% | **WIN** | 0.008 | disjoint | - | - |
| bignum_rsa | 464.0 | 676.4 | +45.78% | **WIN** | 0.008 | disjoint | - | - |
| sort_suite | 531.9 | 710.9 | +33.65% | **WIN** | 0.008 | disjoint | - | - |
| graph_dijkstra | 482.3 | 629.6 | +30.54% | **WIN** | 0.008 | disjoint | - | - |
| rbtree_hash | 600.6 | 645.4 | +7.46% | **WIN** | 0.032 | disjoint | - | - |
| bytecode_vm | 454.4 | 472.9 | +4.07% | ~ | 0.095 | disjoint | - | - |
| bf_interp | 691.9 | 756.8 | +9.38% | **WIN** | 0.016 | disjoint | - | - |
| lisp_eval | 583.8 | 607.8 | +4.11% | ~ | 0.095 | disjoint | - | - |
| fft_radix2 | 153.6 | 179.4 | +16.80% | **WIN** | 0.008 | disjoint | - | - |
| gemm_lu | 128.9 | 135.6 | +5.20% | **WIN** | 0.008 | disjoint | - | - |
| raytrace | 133.2 | 148.8 | +11.71% | ~ | 0.056 | disjoint | - | - |
| nbody_mandel | 152.6 | 168.4 | +10.35% | **WIN** | 0.008 | disjoint | - | - |
| img_conv_simd | 290.5 | 339.4 | +16.83% | **WIN** | 0.008 | disjoint | - | - |
| q8_matmul | 127.9 | 141.3 | +10.48% | **WIN** | 0.008 | disjoint | - | - |
| mem_scan_simd | 423.0 | 516.5 | +22.10% | **WIN** | 0.008 | disjoint | - | - |
| code_footprint | 448.1 | 487.9 | +8.88% | **WIN** | 0.032 | disjoint | - | - |
| page_straddle | 578.8 | 642.7 | +11.04% | **WIN** | 0.008 | disjoint | - | - |
| smc_icache | 574.5 | 680.1 | +18.38% | **WIN** | 0.008 | disjoint | - | - |
| bitfield_w32_o0 | 600.0 | 650.0 | +8.33% | **WIN** | 0.016 | disjoint | - | - |
| bitfield_w32_o2 | 600.7 | 731.7 | +21.81% | **WIN** | 0.008 | disjoint | - | - |
| protocol_fsm | 625.1 | 677.3 | +8.35% | **WIN** | 0.008 | disjoint | - | - |
| cpp_stl_eh | 520.3 | 556.6 | +6.98% | **WIN** | 0.016 | disjoint | - | - |
| zig_std_vec | 548.8 | 606.4 | +10.50% | **WIN** | 0.032 | disjoint | - | - |
| e2e_sqlite | 541.7 | 550.0 | +1.53% | ~ | 0.151 | disjoint | - | - |
| e2e_quickjs | 480.9 | 502.8 | +4.55% | **WIN** | 0.032 | disjoint | - | - |
| e2e_zstd | 718.5 | 743.1 | +3.42% | **WIN** | 0.016 | disjoint | - | - |
| e2e_compiler_vm | 618.1 | 651.2 | +5.36% | **WIN** | 0.012 | disjoint | - | - |
| e2e_http_crypto_pipeline | 758.8 | 775.6 | +2.21% | **WIN** | 0.008 | disjoint | - | - |
| e2e_graphics_png | 269.0 | 278.7 | +3.61% | **WIN** | 0.008 | disjoint | - | - |
| e2e_kv_engine | 735.0 | 759.4 | +3.32% | **WIN** | 0.016 | disjoint | - | - |
| e2e_transformer | 155.9 | 169.5 | +8.72% | **WIN** | 0.008 | disjoint | - | - |
| e2e_chess | 579.7 | 608.4 | +4.95% | **WIN** | 0.008 | disjoint | - | - |
| core/sieve+fib | 791.3 | 965.3 | +21.99% | **WIN** | 0.008 | disjoint | - | - |
| core/kbench-mem | 769.3 | 913.8 | +18.78% | **WIN** | 0.008 | disjoint | - | - |
| core/kbench-fib | 536.6 | 775.9 | +44.60% | **WIN** | 0.008 | disjoint | - | - |
| core/kbench-fp | 321.6 | 346.5 | +7.74% | ~ | 0.095 | disjoint | - | - |
| core/kbench-sha | 681.1 | 899.8 | +32.11% | **WIN** | 0.008 | disjoint | - | - |
| core/kbench-interp | 552.0 | 582.0 | +5.43% | ~ | 0.151 | overlap | - | - |

## Detailed Results: `wasmtime-winch`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 148.2 | 343.2 | +131.58% | **WIN** | 0.008 | disjoint | -45.7% | +9.7% |
| regex_nfa | 446.1 | 1037.2 | +132.50% | **WIN** | 0.008 | disjoint | -44.4% | +6.7% |
| utf8_base64 | 373.6 | 1284.5 | +243.82% | **WIN** | 0.008 | disjoint | -63.2% | -45.5% |
| lz77_codec | 337.9 | 763.1 | +125.84% | **WIN** | 0.008 | disjoint | -42.2% | +13.6% |
| huffman | 455.8 | 813.3 | +78.43% | **WIN** | 0.008 | disjoint | -35.6% | +30.1% |
| bwt_rle | 366.7 | 676.5 | +84.48% | **WIN** | 0.008 | disjoint | -37.5% | +40.6% |
| chacha_poly | 761.1 | 1441.2 | +89.36% | **WIN** | 0.008 | disjoint | -45.1% | +23.0% |
| blake2_sip | 897.4 | 1468.0 | +63.58% | **WIN** | 0.008 | disjoint | -45.2% | +7.1% |
| bignum_rsa | 546.4 | 971.6 | +77.82% | **WIN** | 0.008 | disjoint | -58.0% | -19.7% |
| sort_suite | 402.7 | 811.3 | +101.47% | **WIN** | 0.008 | disjoint | -47.8% | -4.8% |
| graph_dijkstra | 210.3 | 515.0 | +144.89% | **WIN** | 0.008 | disjoint | -41.4% | +25.0% |
| rbtree_hash | 321.3 | 504.4 | +56.99% | **WIN** | 0.008 | disjoint | -20.8% | +25.8% |
| bytecode_vm | 215.5 | 379.9 | +76.29% | **WIN** | 0.008 | disjoint | +8.0% | +45.4% |
| bf_interp | 248.9 | 606.0 | +143.47% | **WIN** | 0.008 | disjoint | +23.9% | +119.9% |
| lisp_eval | 218.3 | 349.4 | +60.05% | **WIN** | 0.008 | disjoint | -18.5% | +52.6% |
| fft_radix2 | 165.0 | 360.9 | +118.73% | **WIN** | 0.012 | disjoint | -28.6% | +3.8% |
| gemm_lu | 102.8 | 218.3 | +112.35% | **WIN** | 0.008 | disjoint | -27.9% | -6.7% |
| raytrace | 143.3 | 265.7 | +85.42% | **WIN** | 0.008 | disjoint | -35.1% | -18.1% |
| nbody_mandel | 130.9 | 245.3 | +87.39% | **WIN** | 0.008 | disjoint | -39.5% | -30.9% |
| img_conv_simd | 643.7 | 1013.3 | +57.42% | **WIN** | 0.008 | disjoint | -20.2% | +35.9% |
| q8_matmul | 246.7 | 617.3 | +150.22% | **WIN** | 0.008 | disjoint | -48.1% | -38.7% |
| mem_scan_simd | 744.2 | 1329.2 | +78.61% | **WIN** | 0.008 | disjoint | -26.5% | +20.7% |
| code_footprint | 326.2 | 525.7 | +61.16% | **WIN** | 0.008 | disjoint | -31.5% | +6.6% |
| page_straddle | 350.7 | 461.6 | +31.62% | **WIN** | 0.008 | disjoint | -33.5% | +18.0% |
| smc_icache | 224.1 | 330.6 | +47.52% | **WIN** | 0.008 | disjoint | -22.5% | +48.8% |
| bitfield_w32_o0 | 388.5 | 929.1 | +139.15% | **WIN** | 0.008 | disjoint | -49.8% | +4.8% |
| bitfield_w32_o2 | 480.2 | 1681.2 | +250.10% | **WIN** | 0.008 | disjoint | -36.9% | -5.6% |
| protocol_fsm | 263.3 | 450.5 | +71.10% | **WIN** | 0.008 | disjoint | -35.7% | -5.7% |
| cpp_stl_eh | 203.7 | 329.0 | +61.51% | **WIN** | 0.008 | disjoint | -32.0% | +5.5% |
| zig_std_vec | 275.8 | 442.2 | +60.33% | **WIN** | 0.008 | disjoint | -25.4% | +19.0% |
| e2e_sqlite | 149.0 | 285.1 | +91.34% | **WIN** | 0.008 | disjoint | -19.9% | +18.6% |
| e2e_quickjs | 183.1 | 314.9 | +71.98% | **WIN** | 0.008 | disjoint | -13.9% | +27.8% |
| e2e_zstd | 456.6 | 757.8 | +65.97% | **WIN** | 0.008 | disjoint | -22.8% | +11.3% |
| e2e_compiler_vm | 344.0 | 718.7 | +108.92% | **WIN** | 0.008 | disjoint | -7.6% | +43.4% |
| e2e_http_crypto_pipeline | 505.8 | 850.4 | +68.13% | **WIN** | 0.008 | disjoint | -21.1% | +27.5% |
| e2e_graphics_png | 421.3 | 701.9 | +66.60% | **WIN** | 0.008 | disjoint | -27.8% | -9.7% |
| e2e_kv_engine | 414.2 | 723.3 | +74.63% | **WIN** | 0.008 | disjoint | -21.1% | +23.8% |
| e2e_transformer | 328.9 | 491.6 | +49.47% | **WIN** | 0.008 | disjoint | -22.4% | +0.1% |
| e2e_chess | 265.5 | 549.2 | +106.85% | **WIN** | 0.008 | disjoint | -5.0% | +29.5% |
| core/sieve+fib | 793.7 | 1305.7 | +64.51% | **WIN** | 0.008 | disjoint | -22.4% | +39.7% |
| core/kbench-mem | 888.3 | 1729.6 | +94.71% | **WIN** | 0.008 | disjoint | -24.7% | +23.0% |
| core/kbench-fib | 684.1 | 1291.9 | +88.85% | **WIN** | 0.008 | disjoint | -25.6% | -5.6% |
| core/kbench-fp | 183.4 | 364.0 | +98.47% | **WIN** | 0.008 | disjoint | -34.3% | -18.7% |
| core/kbench-sha | 1536.5 | 2390.8 | +55.60% | **WIN** | 0.008 | disjoint | -22.4% | +30.4% |
| core/kbench-interp | 580.5 | 1255.1 | +116.21% | **WIN** | 0.008 | disjoint | -85.1% | -76.2% |

## Detailed Results: `wasmtime-cranelift`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 188.3 | 515.0 | +173.50% | **WIN** | 0.012 | disjoint | -66.3% | +52.0% |
| regex_nfa | 777.9 | 2385.1 | +206.61% | **WIN** | 0.008 | disjoint | -72.1% | +1.5% |
| utf8_base64 | 717.6 | 2011.5 | +180.31% | **WIN** | 0.008 | disjoint | -65.0% | +17.3% |
| lz77_codec | 470.0 | 1674.1 | +256.19% | **WIN** | 0.008 | disjoint | -69.8% | -16.8% |
| huffman | 257.8 | 1464.4 | +468.04% | **WIN** | 0.008 | disjoint | -60.6% | +17.2% |
| bwt_rle | 522.7 | 1330.3 | +154.51% | **WIN** | 0.008 | disjoint | -55.9% | +31.5% |
| chacha_poly | 840.6 | 2490.2 | +196.24% | **WIN** | 0.008 | disjoint | -79.5% | +40.4% |
| blake2_sip | 1304.8 | 2754.0 | +111.07% | **WIN** | 0.008 | disjoint | -61.9% | +28.7% |
| bignum_rsa | 1214.7 | 2790.4 | +129.72% | **WIN** | 0.008 | disjoint | -74.4% | +9.7% |
| sort_suite | 575.3 | 1329.2 | +131.04% | **WIN** | 0.008 | disjoint | -64.4% | +1.5% |
| graph_dijkstra | 252.4 | 747.8 | +196.28% | **WIN** | 0.008 | disjoint | -61.8% | +17.1% |
| rbtree_hash | 351.3 | 674.2 | +91.92% | **WIN** | 0.008 | disjoint | -57.5% | +4.6% |
| bytecode_vm | 372.7 | 738.2 | +98.07% | **WIN** | 0.012 | disjoint | -48.6% | -4.6% |
| bf_interp | 447.6 | 1377.6 | +207.77% | **WIN** | 0.008 | disjoint | -0.3% | +155.3% |
| lisp_eval | 350.0 | 885.6 | +153.03% | **WIN** | 0.008 | disjoint | -62.5% | +19.4% |
| fft_radix2 | 652.2 | 1276.1 | +95.66% | **WIN** | 0.008 | disjoint | -50.4% | +65.0% |
| gemm_lu | 254.2 | 630.6 | +148.07% | **WIN** | 0.008 | disjoint | -59.0% | +26.7% |
| raytrace | 421.1 | 833.0 | +97.82% | **WIN** | 0.008 | disjoint | -50.8% | +47.6% |
| nbody_mandel | 302.4 | 891.3 | +194.74% | **WIN** | 0.008 | disjoint | -73.2% | -1.0% |
| img_conv_simd | 542.0 | 1233.6 | +127.60% | **WIN** | 0.008 | disjoint | -51.1% | +48.5% |
| q8_matmul | 202.7 | 613.3 | +202.57% | **WIN** | 0.008 | disjoint | -58.1% | -13.1% |
| mem_scan_simd | 1465.8 | 3116.3 | +112.60% | **WIN** | 0.008 | disjoint | -10.1% | +99.1% |
| code_footprint | 440.0 | 631.4 | +43.50% | **WIN** | 0.008 | disjoint | -20.5% | +58.8% |
| page_straddle | 609.8 | 1047.8 | +71.83% | **WIN** | 0.008 | disjoint | -43.0% | +15.3% |
| smc_icache | 469.9 | 616.4 | +31.18% | **WIN** | 0.008 | disjoint | +8.1% | +50.7% |
| bitfield_w32_o0 | 764.6 | 1893.9 | +147.70% | **WIN** | 0.008 | disjoint | -74.2% | +7.4% |
| bitfield_w32_o2 | 796.3 | 1837.5 | +130.75% | **WIN** | 0.008 | disjoint | -60.4% | +9.4% |
| protocol_fsm | 482.4 | 966.9 | +100.44% | **WIN** | 0.008 | disjoint | -51.5% | +21.0% |
| cpp_stl_eh | 193.4 | 445.3 | +130.25% | **WIN** | 0.008 | disjoint | -61.0% | +31.7% |
| zig_std_vec | 269.7 | 504.5 | +87.06% | **WIN** | 0.008 | disjoint | -43.3% | +49.4% |
| e2e_sqlite | 192.7 | 416.2 | +115.98% | **WIN** | 0.008 | disjoint | -60.8% | +6.8% |
| e2e_quickjs | 243.0 | 469.2 | +93.09% | **WIN** | 0.008 | disjoint | -52.4% | +25.8% |
| e2e_zstd | 502.0 | 972.4 | +93.71% | **WIN** | 0.008 | disjoint | -55.6% | +6.6% |
| e2e_compiler_vm | 744.1 | 1347.4 | +81.08% | **WIN** | 0.008 | disjoint | -54.0% | +23.9% |
| e2e_http_crypto_pipeline | 842.9 | 1744.8 | +107.00% | **WIN** | 0.008 | disjoint | -58.5% | +30.3% |
| e2e_graphics_png | 693.6 | 1684.2 | +142.82% | **WIN** | 0.008 | disjoint | -67.8% | -1.3% |
| e2e_kv_engine | 717.9 | 1449.3 | +101.88% | **WIN** | 0.008 | disjoint | -52.7% | +52.5% |
| e2e_transformer | 488.3 | 1059.3 | +116.94% | **WIN** | 0.008 | disjoint | -49.7% | +32.1% |
| e2e_chess | 593.6 | 1477.2 | +148.85% | **WIN** | 0.008 | disjoint | -62.9% | +16.2% |
| core/sieve+fib | 1435.0 | 3102.9 | +116.23% | **WIN** | 0.008 | disjoint | -61.6% | +32.6% |
| core/kbench-mem | 2593.1 | 4322.3 | +66.68% | **WIN** | 0.008 | disjoint | -25.7% | +24.7% |
| core/kbench-fib | 1500.1 | 2748.3 | +83.21% | **WIN** | 0.008 | disjoint | -34.9% | -4.3% |
| core/kbench-fp | 780.0 | 1316.6 | +68.79% | **WIN** | 0.008 | disjoint | -40.0% | +10.2% |
| core/kbench-sha | 3054.2 | 5402.3 | +76.88% | **WIN** | 0.008 | disjoint | -38.3% | +31.5% |
| core/kbench-interp | 2091.9 | 3587.9 | +71.51% | **WIN** | 0.008 | disjoint | -31.9% | +13.2% |

## Detailed Results: `wasmtime-aot-cold`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 188.6 | 508.6 | +169.67% | **WIN** | 0.008 | disjoint | -65.3% | +51.5% |
| regex_nfa | 757.9 | 2354.7 | +210.69% | **WIN** | 0.008 | disjoint | -73.0% | +0.9% |
| utf8_base64 | 712.6 | 2047.1 | +187.27% | **WIN** | 0.008 | disjoint | -67.2% | +16.8% |
| lz77_codec | 452.4 | 1651.5 | +265.05% | **WIN** | 0.008 | disjoint | -69.8% | -17.2% |
| huffman | 262.9 | 1431.5 | +444.50% | **WIN** | 0.008 | disjoint | -59.3% | +16.3% |
| bwt_rle | 517.1 | 1275.6 | +146.68% | **WIN** | 0.008 | disjoint | -54.9% | +30.6% |
| chacha_poly | 827.6 | 2426.6 | +193.21% | **WIN** | 0.008 | disjoint | -80.2% | +39.9% |
| blake2_sip | 1238.0 | 2801.9 | +126.32% | **WIN** | 0.008 | disjoint | -63.3% | +28.1% |
| bignum_rsa | 1179.2 | 2758.0 | +133.89% | **WIN** | 0.008 | disjoint | -74.8% | +9.5% |
| sort_suite | 557.1 | 1352.5 | +142.78% | **WIN** | 0.008 | disjoint | -64.3% | +1.6% |
| graph_dijkstra | 252.3 | 729.4 | +189.10% | **WIN** | 0.008 | disjoint | -61.1% | +16.2% |
| rbtree_hash | 331.8 | 671.9 | +102.50% | **WIN** | 0.008 | disjoint | -58.0% | +4.1% |
| bytecode_vm | 371.8 | 705.5 | +89.75% | **WIN** | 0.008 | disjoint | -44.9% | -5.4% |
| bf_interp | 464.4 | 1358.1 | +192.44% | **WIN** | 0.008 | disjoint | +14.6% | +154.4% |
| lisp_eval | 351.9 | 890.2 | +152.97% | **WIN** | 0.008 | disjoint | -62.4% | +18.5% |
| fft_radix2 | 591.5 | 1244.5 | +110.40% | **WIN** | 0.008 | disjoint | -53.3% | +64.7% |
| gemm_lu | 268.6 | 625.9 | +133.02% | **WIN** | 0.008 | disjoint | -56.2% | +26.0% |
| raytrace | 378.7 | 820.9 | +116.77% | **WIN** | 0.008 | disjoint | -54.9% | +47.3% |
| nbody_mandel | 281.5 | 899.1 | +219.40% | **WIN** | 0.008 | disjoint | -74.9% | -1.2% |
| img_conv_simd | 507.5 | 1225.5 | +141.48% | **WIN** | 0.008 | disjoint | -53.7% | +47.4% |
| q8_matmul | 207.1 | 671.2 | +224.09% | **WIN** | 0.008 | disjoint | -62.8% | -13.6% |
| mem_scan_simd | 1385.3 | 2956.6 | +113.43% | **WIN** | 0.008 | disjoint | -6.5% | +99.1% |
| code_footprint | 427.8 | 648.6 | +51.61% | **WIN** | 0.008 | disjoint | -27.0% | +59.4% |
| page_straddle | 605.0 | 1043.3 | +72.45% | **WIN** | 0.008 | disjoint | -43.3% | +14.8% |
| smc_icache | 354.8 | 609.4 | +71.76% | **WIN** | 0.008 | disjoint | +2.6% | +51.9% |
| bitfield_w32_o0 | 732.6 | 1940.5 | +164.88% | **WIN** | 0.008 | disjoint | -75.2% | +7.0% |
| bitfield_w32_o2 | 802.7 | 1651.4 | +105.73% | **WIN** | 0.008 | disjoint | -56.3% | +9.5% |
| protocol_fsm | 457.9 | 955.3 | +108.63% | **WIN** | 0.008 | disjoint | -53.7% | +20.6% |
| cpp_stl_eh | 189.9 | 449.0 | +136.44% | **WIN** | 0.012 | disjoint | -60.3% | +31.2% |
| zig_std_vec | 252.9 | 507.9 | +100.83% | **WIN** | 0.008 | disjoint | -48.6% | +48.6% |
| e2e_sqlite | 190.5 | 413.6 | +117.11% | **WIN** | 0.008 | disjoint | -60.6% | +6.3% |
| e2e_quickjs | 239.4 | 466.0 | +94.65% | **WIN** | 0.008 | disjoint | -51.9% | +25.1% |
| e2e_zstd | 471.7 | 959.8 | +103.48% | **WIN** | 0.008 | disjoint | -57.3% | +6.0% |
| e2e_compiler_vm | 713.3 | 1320.4 | +85.11% | **WIN** | 0.008 | disjoint | -54.1% | +22.9% |
| e2e_http_crypto_pipeline | 802.4 | 1727.9 | +115.34% | **WIN** | 0.008 | disjoint | -58.1% | +29.8% |
| e2e_graphics_png | 748.8 | 1694.1 | +126.24% | **WIN** | 0.008 | disjoint | -65.0% | -1.6% |
| e2e_kv_engine | 722.4 | 1421.2 | +96.73% | **WIN** | 0.008 | disjoint | -50.2% | +51.9% |
| e2e_transformer | 444.1 | 1048.4 | +136.07% | **WIN** | 0.008 | disjoint | -53.6% | +31.8% |
| e2e_chess | 577.1 | 1430.9 | +147.95% | **WIN** | 0.008 | disjoint | -63.8% | +15.7% |
| core/sieve+fib | 1340.9 | 3044.4 | +127.04% | **WIN** | 0.012 | disjoint | -65.8% | +32.1% |
| core/kbench-mem | 2413.0 | 3944.3 | +63.46% | **WIN** | 0.008 | disjoint | -20.5% | +24.8% |
| core/kbench-fib | 1421.4 | 2574.5 | +81.12% | **WIN** | 0.008 | disjoint | -29.7% | -4.2% |
| core/kbench-fp | 791.1 | 1329.1 | +68.01% | **WIN** | 0.008 | disjoint | -39.3% | +9.6% |
| core/kbench-sha | 3051.2 | 5432.5 | +78.04% | **WIN** | 0.008 | disjoint | -38.0% | +31.2% |
| core/kbench-interp | 2121.7 | 3645.1 | +71.80% | **WIN** | 0.008 | disjoint | -38.5% | +12.3% |

## Detailed Results: `wasmtime-aot-warm`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 455.0 | 1072.4 | +135.69% | **WIN** | 0.008 | disjoint | - | +51.5% |
| regex_nfa | 1486.0 | 3572.5 | +140.41% | **WIN** | 0.008 | disjoint | - | +0.9% |
| utf8_base64 | 1027.3 | 2794.9 | +172.06% | **WIN** | 0.008 | disjoint | - | +16.8% |
| lz77_codec | 759.4 | 2902.6 | +282.22% | **WIN** | 0.008 | disjoint | - | -17.2% |
| huffman | 376.8 | 2469.2 | +555.31% | **WIN** | 0.008 | disjoint | - | +16.3% |
| bwt_rle | 854.6 | 2341.1 | +173.94% | **WIN** | 0.008 | disjoint | - | +30.6% |
| chacha_poly | 1864.3 | 3625.9 | +94.49% | **WIN** | 0.008 | disjoint | - | +39.9% |
| blake2_sip | 2133.5 | 4056.8 | +90.15% | **WIN** | 0.008 | disjoint | - | +28.1% |
| bignum_rsa | 2930.1 | 4071.4 | +38.95% | **WIN** | 0.008 | disjoint | - | +9.5% |
| sort_suite | 968.8 | 2080.8 | +114.78% | **WIN** | 0.008 | disjoint | - | +1.6% |
| graph_dijkstra | 430.0 | 1277.7 | +197.14% | **WIN** | 0.008 | disjoint | - | +16.2% |
| rbtree_hash | 844.0 | 1249.4 | +48.03% | **WIN** | 0.008 | disjoint | - | +4.1% |
| bytecode_vm | 617.8 | 1037.9 | +68.00% | **WIN** | 0.008 | disjoint | - | -5.4% |
| bf_interp | 585.2 | 2148.6 | +267.16% | **WIN** | 0.008 | disjoint | - | +154.4% |
| lisp_eval | 580.8 | 1349.7 | +132.39% | **WIN** | 0.008 | disjoint | - | +18.5% |
| fft_radix2 | 1059.9 | 1707.5 | +61.10% | **WIN** | 0.008 | disjoint | - | +64.7% |
| gemm_lu | 601.7 | 1246.8 | +107.21% | **WIN** | 0.008 | disjoint | - | +26.0% |
| raytrace | 757.6 | 1459.1 | +92.60% | **WIN** | 0.008 | disjoint | - | +47.3% |
| nbody_mandel | 804.8 | 1864.5 | +131.67% | **WIN** | 0.008 | disjoint | - | -1.2% |
| img_conv_simd | 1292.7 | 2892.6 | +123.76% | **WIN** | 0.008 | disjoint | - | +47.4% |
| q8_matmul | 490.6 | 1973.5 | +302.26% | **WIN** | 0.008 | disjoint | - | -13.6% |
| mem_scan_simd | 2037.0 | 4279.1 | +110.07% | **WIN** | 0.008 | disjoint | - | +99.1% |
| code_footprint | 796.6 | 1113.4 | +39.77% | **WIN** | 0.008 | disjoint | - | +59.4% |
| page_straddle | 884.0 | 1230.3 | +39.17% | **WIN** | 0.008 | disjoint | - | +14.8% |
| smc_icache | 781.1 | 1281.7 | +64.09% | **WIN** | 0.008 | disjoint | - | +51.9% |
| bitfield_w32_o0 | 1394.6 | 2384.8 | +71.00% | **WIN** | 0.008 | disjoint | - | +7.0% |
| bitfield_w32_o2 | 1598.7 | 2811.8 | +75.88% | **WIN** | 0.008 | disjoint | - | +9.5% |
| protocol_fsm | 920.4 | 1686.9 | +83.28% | **WIN** | 0.008 | disjoint | - | +20.6% |
| cpp_stl_eh | 519.4 | 958.3 | +84.50% | **WIN** | 0.008 | disjoint | - | +31.2% |
| zig_std_vec | 644.2 | 1163.5 | +80.61% | **WIN** | 0.008 | disjoint | - | +48.6% |
| e2e_sqlite | 452.4 | 848.0 | +87.44% | **WIN** | 0.008 | disjoint | - | +6.3% |
| e2e_quickjs | 515.9 | 927.6 | +79.80% | **WIN** | 0.008 | disjoint | - | +25.1% |
| e2e_zstd | 1353.8 | 2168.4 | +60.17% | **WIN** | 0.008 | disjoint | - | +6.0% |
| e2e_compiler_vm | 1490.6 | 2249.2 | +50.89% | **WIN** | 0.008 | disjoint | - | +22.9% |
| e2e_http_crypto_pipeline | 1463.6 | 2857.8 | +95.26% | **WIN** | 0.008 | disjoint | - | +29.8% |
| e2e_graphics_png | 1523.5 | 2823.2 | +85.31% | **WIN** | 0.008 | disjoint | - | -1.6% |
| e2e_kv_engine | 1177.9 | 2195.8 | +86.42% | **WIN** | 0.008 | disjoint | - | +51.9% |
| e2e_transformer | 894.1 | 1945.3 | +117.57% | **WIN** | 0.008 | disjoint | - | +31.8% |
| e2e_chess | 814.2 | 1899.6 | +133.31% | **WIN** | 0.008 | disjoint | - | +15.7% |
| core/sieve+fib | 2526.2 | 4177.5 | +65.37% | **WIN** | 0.008 | disjoint | - | +32.1% |
| core/kbench-mem | 3461.4 | 4863.5 | +40.51% | **WIN** | 0.008 | disjoint | - | +24.8% |
| core/kbench-fib | 2333.4 | 4322.0 | +85.22% | **WIN** | 0.008 | disjoint | - | -4.2% |
| core/kbench-fp | 1362.1 | 2147.5 | +57.66% | **WIN** | 0.008 | disjoint | - | +9.6% |
| core/kbench-sha | 4736.6 | 7430.2 | +56.87% | **WIN** | 0.008 | disjoint | - | +31.2% |
| core/kbench-interp | 3102.6 | 4116.9 | +32.69% | **WIN** | 0.008 | disjoint | - | +12.3% |

