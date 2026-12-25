# Benchmark A/B Comparison

- **Baseline**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/baseline.json` (a7d989dfecf0, 2026-12-25T18:35:26.941Z)
- **Candidate**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v1.json` (eb142b038509, 2026-12-25T19:40:15.126Z)
- **Significance criteria**: Mann-Whitney U `p <= 0.05` (or disjoint IQRs) AND `|delta| >= max(1.5%, 1.5 * max(CV%))`

## Backend Summary

| Backend | Geomean Speedup | Geomean Delta | WIN | REG | Noise (~) | Compile Time Delta | JIT Bytes Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native` | **1.147x** | **+14.71%** | 28 | 0 | 17 | - | - |
| `wasmtime-winch` | **1.598x** | **+59.84%** | 45 | 0 | 0 | -20.53% | +19.36% |
| `wasmtime-cranelift` | **1.899x** | **+89.85%** | 44 | 0 | 1 | -50.21% | +33.37% |
| `wasmtime-aot-cold` | **1.959x** | **+95.88%** | 45 | 0 | 0 | -51.07% | +32.68% |
| `wasmtime-aot-warm` | **1.763x** | **+76.26%** | 45 | 0 | 0 | - | +32.68% |

## Detailed Results: `native`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 449.2 | 588.6 | +31.03% | **WIN** | 0.008 | disjoint | - | - |
| regex_nfa | 562.2 | 853.6 | +51.83% | **WIN** | 0.008 | disjoint | - | - |
| utf8_base64 | 555.0 | 724.1 | +30.47% | **WIN** | 0.008 | disjoint | - | - |
| lz77_codec | 509.1 | 719.2 | +41.27% | **WIN** | 0.008 | disjoint | - | - |
| huffman | 513.0 | 691.4 | +34.78% | **WIN** | 0.008 | disjoint | - | - |
| bwt_rle | 477.0 | 662.1 | +38.81% | **WIN** | 0.008 | disjoint | - | - |
| chacha_poly | 448.9 | 657.6 | +46.49% | **WIN** | 0.008 | disjoint | - | - |
| blake2_sip | 481.2 | 680.7 | +41.46% | **WIN** | 0.008 | disjoint | - | - |
| bignum_rsa | 464.0 | 666.2 | +43.58% | **WIN** | 0.008 | disjoint | - | - |
| sort_suite | 531.9 | 698.5 | +31.32% | **WIN** | 0.008 | disjoint | - | - |
| graph_dijkstra | 482.3 | 618.0 | +28.14% | **WIN** | 0.008 | disjoint | - | - |
| rbtree_hash | 600.6 | 637.5 | +6.14% | **WIN** | 0.008 | disjoint | - | - |
| bytecode_vm | 454.4 | 475.6 | +4.67% | ~ | 0.016 | disjoint | - | - |
| bf_interp | 691.9 | 722.7 | +4.45% | ~ | 0.310 | overlap | - | - |
| lisp_eval | 583.8 | 593.4 | +1.64% | ~ | 0.690 | overlap | - | - |
| fft_radix2 | 153.6 | 169.4 | +10.29% | **WIN** | 0.032 | disjoint | - | - |
| gemm_lu | 128.9 | 131.0 | +1.63% | ~ | 0.310 | overlap | - | - |
| raytrace | 133.2 | 148.8 | +11.71% | ~ | 0.095 | disjoint | - | - |
| nbody_mandel | 152.6 | 163.6 | +7.21% | **WIN** | 0.008 | disjoint | - | - |
| img_conv_simd | 290.5 | 328.9 | +13.22% | ~ | 0.151 | disjoint | - | - |
| q8_matmul | 127.9 | 135.1 | +5.63% | ~ | 0.056 | disjoint | - | - |
| mem_scan_simd | 423.0 | 474.1 | +12.08% | **WIN** | 0.008 | disjoint | - | - |
| code_footprint | 448.1 | 489.5 | +9.24% | **WIN** | 0.032 | disjoint | - | - |
| page_straddle | 578.8 | 630.2 | +8.88% | ~ | 0.095 | disjoint | - | - |
| smc_icache | 574.5 | 668.6 | +16.38% | **WIN** | 0.008 | disjoint | - | - |
| bitfield_w32_o0 | 600.0 | 575.0 | -4.17% | ~ | 1.000 | overlap | - | - |
| bitfield_w32_o2 | 600.7 | 691.1 | +15.05% | **WIN** | 0.008 | disjoint | - | - |
| protocol_fsm | 625.1 | 675.3 | +8.03% | **WIN** | 0.016 | disjoint | - | - |
| cpp_stl_eh | 520.3 | 543.6 | +4.48% | ~ | 0.056 | disjoint | - | - |
| zig_std_vec | 548.8 | 584.5 | +6.51% | **WIN** | 0.008 | disjoint | - | - |
| e2e_sqlite | 541.7 | 561.1 | +3.58% | ~ | 0.032 | disjoint | - | - |
| e2e_quickjs | 480.9 | 498.7 | +3.70% | ~ | 0.056 | disjoint | - | - |
| e2e_zstd | 718.5 | 755.3 | +5.12% | **WIN** | 0.016 | disjoint | - | - |
| e2e_compiler_vm | 618.1 | 655.9 | +6.12% | **WIN** | 0.008 | disjoint | - | - |
| e2e_http_crypto_pipeline | 758.8 | 777.3 | +2.44% | ~ | 0.690 | overlap | - | - |
| e2e_graphics_png | 269.0 | 284.5 | +5.76% | **WIN** | 0.008 | disjoint | - | - |
| e2e_kv_engine | 735.0 | 789.2 | +7.37% | **WIN** | 0.016 | disjoint | - | - |
| e2e_transformer | 155.9 | 168.0 | +7.76% | **WIN** | 0.008 | disjoint | - | - |
| e2e_chess | 579.7 | 607.7 | +4.83% | **WIN** | 0.016 | disjoint | - | - |
| core/sieve+fib | 791.3 | 969.6 | +22.53% | ~ | 0.222 | overlap | - | - |
| core/kbench-mem | 769.3 | 857.4 | +11.45% | ~ | 0.095 | disjoint | - | - |
| core/kbench-fib | 536.6 | 633.4 | +18.04% | ~ | 0.056 | disjoint | - | - |
| core/kbench-fp | 321.6 | 365.5 | +13.65% | **WIN** | 0.016 | disjoint | - | - |
| core/kbench-sha | 681.1 | 828.1 | +21.58% | **WIN** | 0.016 | disjoint | - | - |
| core/kbench-interp | 552.0 | 565.0 | +2.36% | ~ | 0.548 | overlap | - | - |

## Detailed Results: `wasmtime-winch`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 148.2 | 309.0 | +108.50% | **WIN** | 0.008 | disjoint | -39.9% | +17.0% |
| regex_nfa | 446.1 | 894.4 | +100.49% | **WIN** | 0.008 | disjoint | -42.5% | +11.8% |
| utf8_base64 | 373.6 | 1136.6 | +204.23% | **WIN** | 0.008 | disjoint | -52.9% | -23.0% |
| lz77_codec | 337.9 | 687.6 | +103.49% | **WIN** | 0.008 | disjoint | -37.6% | +24.3% |
| huffman | 455.8 | 741.0 | +62.57% | **WIN** | 0.008 | disjoint | -30.1% | +42.0% |
| bwt_rle | 366.7 | 625.3 | +70.52% | **WIN** | 0.008 | disjoint | -39.1% | +41.3% |
| chacha_poly | 761.1 | 1286.9 | +69.08% | **WIN** | 0.008 | disjoint | -42.3% | +17.3% |
| blake2_sip | 897.4 | 1371.4 | +52.82% | **WIN** | 0.008 | disjoint | -45.3% | +14.0% |
| bignum_rsa | 546.4 | 891.4 | +63.14% | **WIN** | 0.008 | disjoint | -58.4% | -17.1% |
| sort_suite | 402.7 | 723.8 | +79.74% | **WIN** | 0.008 | disjoint | -44.3% | +3.0% |
| graph_dijkstra | 210.3 | 481.0 | +128.72% | **WIN** | 0.008 | disjoint | -40.0% | +31.6% |
| rbtree_hash | 321.3 | 459.6 | +43.04% | **WIN** | 0.008 | disjoint | -24.8% | +17.1% |
| bytecode_vm | 215.5 | 293.9 | +36.38% | **WIN** | 0.008 | disjoint | +7.9% | +35.3% |
| bf_interp | 248.9 | 507.0 | +103.70% | **WIN** | 0.008 | disjoint | +55.5% | +180.4% |
| lisp_eval | 218.3 | 303.6 | +39.07% | **WIN** | 0.008 | disjoint | -19.3% | +28.5% |
| fft_radix2 | 165.0 | 219.6 | +33.09% | **WIN** | 0.012 | disjoint | -6.3% | +36.8% |
| gemm_lu | 102.8 | 167.1 | +62.55% | **WIN** | 0.008 | disjoint | -19.6% | +4.1% |
| raytrace | 143.3 | 179.7 | +25.40% | **WIN** | 0.008 | disjoint | -28.8% | -14.6% |
| nbody_mandel | 130.9 | 157.6 | +20.40% | **WIN** | 0.008 | disjoint | -31.8% | -26.1% |
| img_conv_simd | 643.7 | 795.1 | +23.52% | **WIN** | 0.008 | disjoint | -6.0% | +35.3% |
| q8_matmul | 246.7 | 550.0 | +122.94% | **WIN** | 0.008 | disjoint | -42.9% | -37.8% |
| mem_scan_simd | 744.2 | 899.4 | +20.85% | **WIN** | 0.008 | disjoint | -13.3% | +21.6% |
| code_footprint | 326.2 | 467.5 | +43.32% | **WIN** | 0.008 | disjoint | -20.5% | +13.4% |
| page_straddle | 350.7 | 452.0 | +28.89% | **WIN** | 0.008 | disjoint | -24.5% | +23.5% |
| smc_icache | 224.1 | 295.9 | +32.04% | **WIN** | 0.008 | disjoint | -16.4% | +53.1% |
| bitfield_w32_o0 | 388.5 | 634.8 | +63.40% | **WIN** | 0.008 | disjoint | -35.1% | +25.0% |
| bitfield_w32_o2 | 480.2 | 1462.2 | +204.50% | **WIN** | 0.008 | disjoint | -23.2% | +0.2% |
| protocol_fsm | 263.3 | 409.4 | +55.49% | **WIN** | 0.008 | disjoint | -23.2% | +10.9% |
| cpp_stl_eh | 203.7 | 296.8 | +45.70% | **WIN** | 0.008 | disjoint | -22.2% | +11.1% |
| zig_std_vec | 275.8 | 388.1 | +40.72% | **WIN** | 0.008 | disjoint | -15.2% | +23.0% |
| e2e_sqlite | 149.0 | 264.8 | +77.72% | **WIN** | 0.008 | disjoint | -15.3% | +21.2% |
| e2e_quickjs | 183.1 | 301.6 | +64.72% | **WIN** | 0.008 | disjoint | -8.9% | +33.0% |
| e2e_zstd | 456.6 | 665.3 | +45.71% | **WIN** | 0.008 | disjoint | -15.6% | +21.2% |
| e2e_compiler_vm | 344.0 | 601.8 | +74.94% | **WIN** | 0.008 | disjoint | -5.4% | +50.2% |
| e2e_http_crypto_pipeline | 505.8 | 706.5 | +39.68% | **WIN** | 0.008 | disjoint | -9.3% | +33.7% |
| e2e_graphics_png | 421.3 | 518.5 | +23.07% | **WIN** | 0.008 | disjoint | -28.5% | -11.1% |
| e2e_kv_engine | 414.2 | 606.7 | +46.48% | **WIN** | 0.008 | disjoint | -18.7% | +26.9% |
| e2e_transformer | 328.9 | 405.7 | +23.35% | **WIN** | 0.008 | disjoint | -21.0% | +2.2% |
| e2e_chess | 265.5 | 493.6 | +85.91% | **WIN** | 0.008 | disjoint | +0.7% | +43.7% |
| core/sieve+fib | 793.7 | 1289.3 | +62.44% | **WIN** | 0.008 | disjoint | -18.9% | +47.9% |
| core/kbench-mem | 888.3 | 1249.1 | +40.62% | **WIN** | 0.008 | disjoint | -20.9% | +29.0% |
| core/kbench-fib | 684.1 | 1001.8 | +46.44% | **WIN** | 0.008 | disjoint | -18.8% | +3.1% |
| core/kbench-fp | 183.4 | 241.7 | +31.79% | **WIN** | 0.008 | disjoint | -30.4% | -9.2% |
| core/kbench-sha | 1536.5 | 2038.0 | +32.64% | **WIN** | 0.008 | disjoint | -10.5% | +31.1% |
| core/kbench-interp | 580.5 | 1167.8 | +101.17% | **WIN** | 0.008 | disjoint | -83.0% | -73.4% |

## Detailed Results: `wasmtime-cranelift`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 188.3 | 450.2 | +139.09% | **WIN** | 0.008 | disjoint | -61.3% | +77.1% |
| regex_nfa | 777.9 | 2190.4 | +181.58% | **WIN** | 0.008 | disjoint | -68.6% | +6.7% |
| utf8_base64 | 717.6 | 1829.6 | +154.96% | **WIN** | 0.008 | disjoint | -59.5% | +31.9% |
| lz77_codec | 470.0 | 1526.1 | +224.70% | **WIN** | 0.008 | disjoint | -66.1% | -8.4% |
| huffman | 257.8 | 1324.8 | +413.89% | **WIN** | 0.008 | disjoint | -55.1% | +29.0% |
| bwt_rle | 522.7 | 1261.6 | +141.36% | **WIN** | 0.008 | disjoint | -59.3% | +30.8% |
| chacha_poly | 840.6 | 2390.0 | +184.32% | **WIN** | 0.008 | disjoint | -80.7% | -3.8% |
| blake2_sip | 1304.8 | 2604.3 | +99.59% | **WIN** | 0.008 | disjoint | -60.0% | +16.6% |
| bignum_rsa | 1214.7 | 2509.0 | +106.55% | **WIN** | 0.008 | disjoint | -71.0% | +26.1% |
| sort_suite | 575.3 | 1331.0 | +131.36% | **WIN** | 0.008 | disjoint | -63.5% | +9.5% |
| graph_dijkstra | 252.4 | 722.3 | +186.17% | **WIN** | 0.012 | disjoint | -60.1% | +28.5% |
| rbtree_hash | 351.3 | 641.3 | +82.55% | **WIN** | 0.008 | disjoint | -53.5% | +7.0% |
| bytecode_vm | 372.7 | 659.1 | +76.84% | **WIN** | 0.008 | disjoint | -42.9% | +0.2% |
| bf_interp | 447.6 | 1222.1 | +173.03% | **WIN** | 0.008 | disjoint | -6.0% | +126.6% |
| lisp_eval | 350.0 | 717.0 | +104.86% | **WIN** | 0.008 | disjoint | -46.3% | +59.9% |
| fft_radix2 | 652.2 | 943.1 | +44.60% | **WIN** | 0.008 | disjoint | -38.5% | +33.7% |
| gemm_lu | 254.2 | 446.3 | +75.57% | **WIN** | 0.008 | disjoint | -55.4% | +0.7% |
| raytrace | 421.1 | 632.5 | +50.20% | **WIN** | 0.008 | disjoint | -32.1% | +45.4% |
| nbody_mandel | 302.4 | 705.8 | +133.40% | **WIN** | 0.008 | disjoint | -73.2% | -29.6% |
| img_conv_simd | 542.0 | 804.0 | +48.34% | **WIN** | 0.008 | disjoint | -39.4% | +29.9% |
| q8_matmul | 202.7 | 437.9 | +116.03% | **WIN** | 0.008 | disjoint | -42.3% | -25.8% |
| mem_scan_simd | 1465.8 | 1970.8 | +34.45% | **WIN** | 0.008 | disjoint | -3.4% | +35.1% |
| code_footprint | 440.0 | 601.8 | +36.77% | **WIN** | 0.008 | disjoint | -22.1% | +53.2% |
| page_straddle | 609.8 | 927.5 | +52.10% | **WIN** | 0.008 | disjoint | -30.5% | +27.2% |
| smc_icache | 469.9 | 526.3 | +12.00% | ~ | 0.151 | overlap | +35.6% | +53.9% |
| bitfield_w32_o0 | 764.6 | 1611.7 | +110.79% | **WIN** | 0.008 | disjoint | -68.9% | +13.4% |
| bitfield_w32_o2 | 796.3 | 1438.4 | +80.64% | **WIN** | 0.008 | disjoint | -47.4% | +15.4% |
| protocol_fsm | 482.4 | 824.2 | +70.85% | **WIN** | 0.008 | disjoint | -38.1% | +69.0% |
| cpp_stl_eh | 193.4 | 335.1 | +73.27% | **WIN** | 0.008 | disjoint | -46.2% | +66.5% |
| zig_std_vec | 269.7 | 434.1 | +60.96% | **WIN** | 0.008 | disjoint | -39.0% | +68.7% |
| e2e_sqlite | 192.7 | 375.8 | +95.02% | **WIN** | 0.008 | disjoint | -54.0% | +30.1% |
| e2e_quickjs | 243.0 | 417.9 | +71.98% | **WIN** | 0.008 | disjoint | -44.7% | +44.7% |
| e2e_zstd | 502.0 | 918.0 | +82.87% | **WIN** | 0.008 | disjoint | -53.2% | +13.7% |
| e2e_compiler_vm | 744.1 | 1143.6 | +53.69% | **WIN** | 0.008 | disjoint | -41.6% | +63.8% |
| e2e_http_crypto_pipeline | 842.9 | 1594.3 | +89.14% | **WIN** | 0.008 | disjoint | -53.4% | +43.3% |
| e2e_graphics_png | 693.6 | 1319.5 | +90.24% | **WIN** | 0.008 | disjoint | -56.4% | -4.8% |
| e2e_kv_engine | 717.9 | 1337.0 | +86.24% | **WIN** | 0.008 | disjoint | -45.5% | +77.2% |
| e2e_transformer | 488.3 | 808.4 | +65.55% | **WIN** | 0.008 | disjoint | -54.6% | +17.5% |
| e2e_chess | 593.6 | 1286.0 | +116.64% | **WIN** | 0.008 | disjoint | -54.3% | +48.8% |
| core/sieve+fib | 1435.0 | 2608.5 | +81.78% | **WIN** | 0.008 | disjoint | -57.9% | +10.3% |
| core/kbench-mem | 2593.1 | 3330.5 | +28.44% | **WIN** | 0.008 | disjoint | -1.0% | +29.9% |
| core/kbench-fib | 1500.1 | 1940.9 | +29.38% | **WIN** | 0.008 | disjoint | -5.9% | +3.6% |
| core/kbench-fp | 780.0 | 1171.0 | +50.13% | **WIN** | 0.008 | disjoint | -36.1% | +13.5% |
| core/kbench-sha | 3054.2 | 4202.6 | +37.60% | **WIN** | 0.008 | disjoint | -17.0% | +42.9% |
| core/kbench-interp | 2091.9 | 3185.1 | +52.26% | **WIN** | 0.008 | disjoint | -12.2% | +26.2% |

## Detailed Results: `wasmtime-aot-cold`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 188.6 | 445.4 | +136.16% | **WIN** | 0.008 | disjoint | -60.4% | +76.5% |
| regex_nfa | 757.9 | 2187.4 | +188.61% | **WIN** | 0.008 | disjoint | -70.3% | +6.1% |
| utf8_base64 | 712.6 | 1879.6 | +163.77% | **WIN** | 0.008 | disjoint | -63.3% | +31.3% |
| lz77_codec | 452.4 | 1516.2 | +235.15% | **WIN** | 0.008 | disjoint | -66.3% | -8.8% |
| huffman | 262.9 | 1358.4 | +416.70% | **WIN** | 0.008 | disjoint | -55.8% | +28.0% |
| bwt_rle | 517.1 | 1325.2 | +156.28% | **WIN** | 0.008 | disjoint | -61.2% | +29.9% |
| chacha_poly | 827.6 | 2481.1 | +199.79% | **WIN** | 0.008 | disjoint | -80.8% | -4.1% |
| blake2_sip | 1238.0 | 2726.6 | +120.24% | **WIN** | 0.008 | disjoint | -60.8% | +16.1% |
| bignum_rsa | 1179.2 | 2718.0 | +130.50% | **WIN** | 0.008 | disjoint | -73.2% | +25.9% |
| sort_suite | 557.1 | 1327.3 | +138.25% | **WIN** | 0.008 | disjoint | -63.2% | +9.7% |
| graph_dijkstra | 252.3 | 706.5 | +180.02% | **WIN** | 0.008 | disjoint | -59.3% | +27.4% |
| rbtree_hash | 331.8 | 635.6 | +91.56% | **WIN** | 0.008 | disjoint | -54.2% | +6.6% |
| bytecode_vm | 371.8 | 660.7 | +77.70% | **WIN** | 0.008 | disjoint | -40.0% | -0.6% |
| bf_interp | 464.4 | 1179.7 | +154.03% | **WIN** | 0.008 | disjoint | +12.4% | +125.8% |
| lisp_eval | 351.9 | 783.6 | +122.68% | **WIN** | 0.008 | disjoint | -50.4% | +58.6% |
| fft_radix2 | 591.5 | 894.4 | +51.21% | **WIN** | 0.008 | disjoint | -41.6% | +33.3% |
| gemm_lu | 268.6 | 439.0 | +63.44% | **WIN** | 0.008 | disjoint | -51.7% | +0.1% |
| raytrace | 378.7 | 571.7 | +50.96% | **WIN** | 0.008 | disjoint | -31.8% | +45.1% |
| nbody_mandel | 281.5 | 686.4 | +143.84% | **WIN** | 0.008 | disjoint | -73.5% | -29.7% |
| img_conv_simd | 507.5 | 833.4 | +64.22% | **WIN** | 0.008 | disjoint | -43.1% | +29.0% |
| q8_matmul | 207.1 | 507.3 | +144.95% | **WIN** | 0.008 | disjoint | -51.0% | -26.3% |
| mem_scan_simd | 1385.3 | 1909.6 | +37.85% | **WIN** | 0.008 | disjoint | +1.1% | +35.2% |
| code_footprint | 427.8 | 602.9 | +40.93% | **WIN** | 0.008 | disjoint | -19.7% | +53.6% |
| page_straddle | 605.0 | 935.0 | +54.55% | **WIN** | 0.008 | disjoint | -34.6% | +26.6% |
| smc_icache | 354.8 | 504.1 | +42.08% | **WIN** | 0.008 | disjoint | +22.5% | +55.1% |
| bitfield_w32_o0 | 732.6 | 1495.1 | +104.08% | **WIN** | 0.008 | disjoint | -66.4% | +12.9% |
| bitfield_w32_o2 | 802.7 | 1503.3 | +87.28% | **WIN** | 0.008 | disjoint | -51.5% | +15.4% |
| protocol_fsm | 457.9 | 815.4 | +78.07% | **WIN** | 0.008 | disjoint | -40.6% | +68.2% |
| cpp_stl_eh | 189.9 | 349.6 | +84.10% | **WIN** | 0.008 | disjoint | -49.2% | +64.2% |
| zig_std_vec | 252.9 | 434.7 | +71.89% | **WIN** | 0.008 | disjoint | -42.4% | +67.7% |
| e2e_sqlite | 190.5 | 366.8 | +92.55% | **WIN** | 0.008 | disjoint | -53.4% | +29.4% |
| e2e_quickjs | 239.4 | 436.0 | +82.12% | **WIN** | 0.008 | disjoint | -46.8% | +43.7% |
| e2e_zstd | 471.7 | 881.3 | +86.83% | **WIN** | 0.008 | disjoint | -53.7% | +12.9% |
| e2e_compiler_vm | 713.3 | 1170.3 | +64.07% | **WIN** | 0.008 | disjoint | -43.8% | +62.4% |
| e2e_http_crypto_pipeline | 802.4 | 1520.6 | +89.51% | **WIN** | 0.008 | disjoint | -50.2% | +42.7% |
| e2e_graphics_png | 748.8 | 1336.9 | +78.54% | **WIN** | 0.008 | disjoint | -52.9% | -5.0% |
| e2e_kv_engine | 722.4 | 1380.8 | +91.14% | **WIN** | 0.008 | disjoint | -46.0% | +76.5% |
| e2e_transformer | 444.1 | 796.0 | +79.24% | **WIN** | 0.008 | disjoint | -57.1% | +17.2% |
| e2e_chess | 577.1 | 1289.5 | +123.44% | **WIN** | 0.008 | disjoint | -55.9% | +48.2% |
| core/sieve+fib | 1340.9 | 2196.2 | +63.79% | **WIN** | 0.012 | disjoint | -57.5% | +9.9% |
| core/kbench-mem | 2413.0 | 3169.7 | +31.36% | **WIN** | 0.008 | disjoint | +7.3% | +30.0% |
| core/kbench-fib | 1421.4 | 1897.9 | +33.52% | **WIN** | 0.008 | disjoint | -1.5% | +3.7% |
| core/kbench-fp | 791.1 | 1225.6 | +54.92% | **WIN** | 0.008 | disjoint | -39.2% | +12.9% |
| core/kbench-sha | 3051.2 | 4544.2 | +48.93% | **WIN** | 0.008 | disjoint | -23.5% | +42.5% |
| core/kbench-interp | 2121.7 | 3025.6 | +42.60% | **WIN** | 0.008 | disjoint | -14.6% | +25.2% |

## Detailed Results: `wasmtime-aot-warm`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 455.0 | 925.0 | +103.30% | **WIN** | 0.008 | disjoint | - | +76.5% |
| regex_nfa | 1486.0 | 3393.2 | +128.34% | **WIN** | 0.008 | disjoint | - | +6.1% |
| utf8_base64 | 1027.3 | 2706.5 | +163.46% | **WIN** | 0.008 | disjoint | - | +31.3% |
| lz77_codec | 759.4 | 2715.5 | +257.58% | **WIN** | 0.008 | disjoint | - | -8.8% |
| huffman | 376.8 | 2383.9 | +532.67% | **WIN** | 0.008 | disjoint | - | +28.0% |
| bwt_rle | 854.6 | 2115.1 | +147.50% | **WIN** | 0.008 | disjoint | - | +29.9% |
| chacha_poly | 1864.3 | 3483.7 | +86.86% | **WIN** | 0.008 | disjoint | - | -4.1% |
| blake2_sip | 2133.5 | 3883.8 | +82.04% | **WIN** | 0.008 | disjoint | - | +16.1% |
| bignum_rsa | 2930.1 | 4082.1 | +39.32% | **WIN** | 0.008 | disjoint | - | +25.9% |
| sort_suite | 968.8 | 2066.2 | +113.27% | **WIN** | 0.008 | disjoint | - | +9.7% |
| graph_dijkstra | 430.0 | 1243.6 | +189.21% | **WIN** | 0.008 | disjoint | - | +27.4% |
| rbtree_hash | 844.0 | 1231.1 | +45.86% | **WIN** | 0.008 | disjoint | - | +6.6% |
| bytecode_vm | 617.8 | 1009.3 | +63.37% | **WIN** | 0.008 | disjoint | - | -0.6% |
| bf_interp | 585.2 | 1908.7 | +226.16% | **WIN** | 0.008 | disjoint | - | +125.8% |
| lisp_eval | 580.8 | 1316.8 | +126.72% | **WIN** | 0.008 | disjoint | - | +58.6% |
| fft_radix2 | 1059.9 | 1314.1 | +23.98% | **WIN** | 0.008 | disjoint | - | +33.3% |
| gemm_lu | 601.7 | 774.1 | +28.65% | **WIN** | 0.016 | disjoint | - | +0.1% |
| raytrace | 757.6 | 1211.8 | +59.95% | **WIN** | 0.008 | disjoint | - | +45.1% |
| nbody_mandel | 804.8 | 1277.3 | +58.71% | **WIN** | 0.008 | disjoint | - | -29.7% |
| img_conv_simd | 1292.7 | 1767.1 | +36.70% | **WIN** | 0.008 | disjoint | - | +29.0% |
| q8_matmul | 490.6 | 1414.0 | +188.22% | **WIN** | 0.008 | disjoint | - | -26.3% |
| mem_scan_simd | 2037.0 | 2812.0 | +38.05% | **WIN** | 0.008 | disjoint | - | +35.2% |
| code_footprint | 796.6 | 1062.8 | +33.42% | **WIN** | 0.008 | disjoint | - | +53.6% |
| page_straddle | 884.0 | 1144.2 | +29.43% | **WIN** | 0.012 | disjoint | - | +26.6% |
| smc_icache | 781.1 | 1034.2 | +32.40% | **WIN** | 0.008 | disjoint | - | +55.1% |
| bitfield_w32_o0 | 1394.6 | 2180.6 | +56.36% | **WIN** | 0.008 | disjoint | - | +12.9% |
| bitfield_w32_o2 | 1598.7 | 2544.0 | +59.13% | **WIN** | 0.008 | disjoint | - | +15.4% |
| protocol_fsm | 920.4 | 1576.8 | +71.32% | **WIN** | 0.008 | disjoint | - | +68.2% |
| cpp_stl_eh | 519.4 | 799.0 | +53.83% | **WIN** | 0.012 | disjoint | - | +64.2% |
| zig_std_vec | 644.2 | 1020.5 | +58.41% | **WIN** | 0.008 | disjoint | - | +67.7% |
| e2e_sqlite | 452.4 | 817.4 | +80.68% | **WIN** | 0.008 | disjoint | - | +29.4% |
| e2e_quickjs | 515.9 | 847.2 | +64.22% | **WIN** | 0.008 | disjoint | - | +43.7% |
| e2e_zstd | 1353.8 | 1985.7 | +46.68% | **WIN** | 0.008 | disjoint | - | +12.9% |
| e2e_compiler_vm | 1490.6 | 2081.8 | +39.66% | **WIN** | 0.008 | disjoint | - | +62.4% |
| e2e_http_crypto_pipeline | 1463.6 | 2705.8 | +84.87% | **WIN** | 0.008 | disjoint | - | +42.7% |
| e2e_graphics_png | 1523.5 | 2393.8 | +57.13% | **WIN** | 0.008 | disjoint | - | -5.0% |
| e2e_kv_engine | 1177.9 | 2121.2 | +80.08% | **WIN** | 0.008 | disjoint | - | +76.5% |
| e2e_transformer | 894.1 | 1214.8 | +35.87% | **WIN** | 0.008 | disjoint | - | +17.2% |
| e2e_chess | 814.2 | 1726.7 | +112.07% | **WIN** | 0.008 | disjoint | - | +48.2% |
| core/sieve+fib | 2526.2 | 3916.2 | +55.02% | **WIN** | 0.008 | disjoint | - | +9.9% |
| core/kbench-mem | 3461.4 | 4255.5 | +22.94% | **WIN** | 0.008 | disjoint | - | +30.0% |
| core/kbench-fib | 2333.4 | 3227.3 | +38.31% | **WIN** | 0.008 | disjoint | - | +3.7% |
| core/kbench-fp | 1362.1 | 1857.3 | +36.36% | **WIN** | 0.008 | disjoint | - | +12.9% |
| core/kbench-sha | 4736.6 | 7406.0 | +56.36% | **WIN** | 0.008 | disjoint | - | +42.5% |
| core/kbench-interp | 3102.6 | 3899.9 | +25.70% | **WIN** | 0.008 | disjoint | - | +25.2% |

