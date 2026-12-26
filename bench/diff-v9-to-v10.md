# Benchmark A/B Comparison

- **Baseline**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v9.json` (a5f98c8708ec, 2026-12-26T08:14:07.221Z)
- **Candidate**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v10.json` (4f1d831622c4, 2026-12-26T12:13:11.294Z)
- **Significance criteria**: Mann-Whitney U `p <= 0.05` (or disjoint IQRs) AND `|delta| >= max(1.5%, 1.5 * max(CV%))`

## Backend Summary

| Backend | Geomean Speedup | Geomean Delta | WIN | REG | Noise (~) | Compile Time Delta | JIT Bytes Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native` | **0.892x** | **-10.76%** | 0 | 34 | 11 | - | - |
| `wasmtime-winch` | **0.876x** | **-12.35%** | 1 | 32 | 12 | +20.72% | -1.98% |
| `wasmtime-cranelift` | **0.820x** | **-18.03%** | 1 | 38 | 6 | +39.32% | -1.93% |
| `wasmtime-aot-cold` | **0.817x** | **-18.29%** | 1 | 40 | 4 | +40.21% | +0.36% |
| `wasmtime-aot-warm` | **0.889x** | **-11.06%** | 2 | 27 | 16 | - | +0.36% |

## Detailed Results: `native`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 797.1 | 792.9 | -0.53% | ~ | 0.310 | overlap | - | - |
| regex_nfa | 1106.0 | 1047.6 | -5.28% | **REG** | 0.008 | disjoint | - | - |
| utf8_base64 | 980.0 | 940.0 | -4.08% | **REG** | 0.008 | disjoint | - | - |
| lz77_codec | 930.7 | 917.2 | -1.45% | ~ | 0.222 | overlap | - | - |
| huffman | 865.8 | 841.3 | -2.83% | ~ | 0.095 | disjoint | - | - |
| bwt_rle | 772.5 | 754.0 | -2.39% | ~ | 0.095 | overlap | - | - |
| chacha_poly | 810.4 | 784.2 | -3.23% | **REG** | 0.008 | disjoint | - | - |
| blake2_sip | 866.0 | 800.2 | -7.60% | **REG** | 0.016 | disjoint | - | - |
| bignum_rsa | 790.5 | 755.3 | -4.45% | ~ | 0.095 | disjoint | - | - |
| sort_suite | 902.2 | 849.8 | -5.81% | **REG** | 0.008 | disjoint | - | - |
| graph_dijkstra | 743.8 | 731.4 | -1.67% | ~ | 0.095 | disjoint | - | - |
| rbtree_hash | 763.4 | 749.7 | -1.79% | **REG** | 0.008 | disjoint | - | - |
| bytecode_vm | 554.0 | 513.1 | -7.38% | **REG** | 0.032 | disjoint | - | - |
| bf_interp | 1025.1 | 950.8 | -7.25% | **REG** | 0.032 | disjoint | - | - |
| lisp_eval | 807.3 | 804.7 | -0.32% | ~ | 0.310 | overlap | - | - |
| fft_radix2 | 258.1 | 232.5 | -9.92% | **REG** | 0.032 | disjoint | - | - |
| gemm_lu | 286.9 | 253.4 | -11.68% | **REG** | 0.016 | disjoint | - | - |
| raytrace | 215.3 | 174.0 | -19.18% | **REG** | 0.032 | disjoint | - | - |
| nbody_mandel | 263.5 | 232.6 | -11.73% | **REG** | 0.016 | disjoint | - | - |
| img_conv_simd | 413.1 | 309.1 | -25.18% | **REG** | 0.008 | disjoint | - | - |
| q8_matmul | 197.4 | 159.3 | -19.30% | **REG** | 0.008 | disjoint | - | - |
| mem_scan_simd | 681.2 | 503.9 | -26.03% | **REG** | 0.008 | disjoint | - | - |
| code_footprint | 558.5 | 482.1 | -13.68% | **REG** | 0.008 | disjoint | - | - |
| page_straddle | 699.3 | 537.6 | -23.12% | **REG** | 0.008 | disjoint | - | - |
| smc_icache | 705.7 | 593.7 | -15.87% | **REG** | 0.008 | disjoint | - | - |
| bitfield_w32_o0 | 742.8 | 610.4 | -17.82% | **REG** | 0.008 | disjoint | - | - |
| bitfield_w32_o2 | 837.9 | 668.4 | -20.23% | **REG** | 0.008 | disjoint | - | - |
| protocol_fsm | 823.2 | 730.4 | -11.27% | **REG** | 0.008 | disjoint | - | - |
| cpp_stl_eh | 625.1 | 541.2 | -13.42% | **REG** | 0.016 | disjoint | - | - |
| zig_std_vec | 700.6 | 498.1 | -28.90% | **REG** | 0.008 | disjoint | - | - |
| e2e_sqlite | 659.6 | 603.2 | -8.55% | **REG** | 0.008 | disjoint | - | - |
| e2e_quickjs | 593.5 | 555.7 | -6.37% | **REG** | 0.008 | disjoint | - | - |
| e2e_zstd | 929.2 | 887.7 | -4.47% | **REG** | 0.008 | disjoint | - | - |
| e2e_compiler_vm | 906.2 | 829.1 | -8.51% | **REG** | 0.008 | disjoint | - | - |
| e2e_http_crypto_pipeline | 899.6 | 836.6 | -7.00% | **REG** | 0.008 | disjoint | - | - |
| e2e_graphics_png | 382.2 | 359.8 | -5.86% | ~ | 0.310 | overlap | - | - |
| e2e_kv_engine | 963.4 | 887.9 | -7.84% | **REG** | 0.016 | disjoint | - | - |
| e2e_transformer | 218.2 | 196.4 | -9.99% | **REG** | 0.036 | disjoint | - | - |
| e2e_chess | 915.5 | 828.5 | -9.50% | **REG** | 0.008 | disjoint | - | - |
| core/sieve+fib | 995.9 | 855.8 | -14.07% | ~ | 0.151 | overlap | - | - |
| core/kbench-mem | 1097.7 | 846.2 | -22.91% | **REG** | 0.016 | disjoint | - | - |
| core/kbench-fib | 777.8 | 718.2 | -7.66% | **REG** | 0.008 | disjoint | - | - |
| core/kbench-fp | 540.9 | 501.1 | -7.36% | **REG** | 0.008 | disjoint | - | - |
| core/kbench-sha | 949.7 | 797.0 | -16.08% | ~ | 0.095 | disjoint | - | - |
| core/kbench-interp | 670.2 | 599.5 | -10.55% | ~ | 0.056 | disjoint | - | - |

## Detailed Results: `wasmtime-winch`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 379.0 | 376.8 | -0.58% | ~ | 0.421 | overlap | +9.9% | -4.7% |
| regex_nfa | 4095.4 | 3859.3 | -5.77% | **REG** | 0.008 | disjoint | +13.7% | -2.9% |
| utf8_base64 | 1543.0 | 1499.3 | -2.83% | ~ | 0.222 | overlap | +13.6% | -1.0% |
| lz77_codec | 898.2 | 873.0 | -2.81% | ~ | 0.310 | disjoint | +20.6% | -1.4% |
| huffman | 970.0 | 902.9 | -6.92% | **REG** | 0.008 | disjoint | +26.8% | -1.8% |
| bwt_rle | 870.6 | 810.9 | -6.86% | ~ | 0.056 | disjoint | +15.1% | +2.1% |
| chacha_poly | 1663.9 | 1598.2 | -3.95% | **REG** | 0.032 | disjoint | +1.2% | -7.2% |
| blake2_sip | 1598.8 | 1468.8 | -8.13% | **REG** | 0.008 | disjoint | +17.0% | -2.0% |
| bignum_rsa | 1123.3 | 1195.8 | +6.45% | **WIN** | 0.032 | disjoint | +6.6% | -9.2% |
| sort_suite | 952.4 | 887.9 | -6.77% | **REG** | 0.016 | disjoint | +16.8% | -4.4% |
| graph_dijkstra | 580.7 | 535.8 | -7.73% | **REG** | 0.008 | disjoint | +2.1% | -3.2% |
| rbtree_hash | 710.2 | 671.3 | -5.48% | **REG** | 0.008 | disjoint | +5.9% | -7.6% |
| bytecode_vm | 464.3 | 464.3 | +0.00% | ~ | 0.463 | overlap | +7.6% | -11.1% |
| bf_interp | 757.0 | 768.4 | +1.51% | ~ | 0.421 | disjoint | +3.8% | +1.8% |
| lisp_eval | 438.9 | 410.5 | -6.47% | ~ | 0.032 | disjoint | +28.1% | -1.5% |
| fft_radix2 | 412.1 | 384.2 | -6.77% | ~ | 0.095 | overlap | +15.3% | -3.4% |
| gemm_lu | 234.8 | 203.5 | -13.33% | **REG** | 0.008 | disjoint | +30.0% | -0.9% |
| raytrace | 284.1 | 251.3 | -11.55% | **REG** | 0.008 | disjoint | +17.8% | -6.9% |
| nbody_mandel | 280.7 | 244.7 | -12.83% | **REG** | 0.016 | disjoint | +10.3% | -3.7% |
| img_conv_simd | 1336.1 | 863.9 | -35.34% | **REG** | 0.008 | disjoint | +51.1% | -1.2% |
| q8_matmul | 756.3 | 535.4 | -29.21% | **REG** | 0.008 | disjoint | +51.5% | -1.5% |
| mem_scan_simd | 2376.7 | 1691.3 | -28.84% | **REG** | 0.008 | disjoint | +33.7% | -0.3% |
| code_footprint | 549.3 | 425.7 | -22.50% | **REG** | 0.008 | disjoint | +34.9% | +9.3% |
| page_straddle | 2228.9 | 1670.9 | -25.03% | **REG** | 0.008 | disjoint | +29.5% | -1.4% |
| smc_icache | 269.7 | 205.3 | -23.88% | **REG** | 0.008 | disjoint | +30.2% | -0.0% |
| bitfield_w32_o0 | 847.4 | 742.6 | -12.37% | ~ | 0.008 | disjoint | +29.3% | -2.1% |
| bitfield_w32_o2 | 1644.0 | 1347.2 | -18.05% | **REG** | 0.032 | disjoint | +19.7% | +0.0% |
| protocol_fsm | 543.5 | 463.9 | -14.65% | **REG** | 0.008 | disjoint | +28.0% | -1.2% |
| cpp_stl_eh | 350.2 | 272.5 | -22.19% | **REG** | 0.008 | disjoint | +36.1% | -4.3% |
| zig_std_vec | 448.9 | 326.1 | -27.36% | **REG** | 0.008 | disjoint | +32.4% | -2.5% |
| e2e_sqlite | 309.9 | 276.2 | -10.87% | **REG** | 0.008 | disjoint | +13.5% | -2.0% |
| e2e_quickjs | 352.6 | 320.6 | -9.08% | **REG** | 0.008 | disjoint | +16.6% | -0.8% |
| e2e_zstd | 769.7 | 678.2 | -11.89% | **REG** | 0.008 | disjoint | +8.2% | -2.4% |
| e2e_compiler_vm | 814.6 | 733.4 | -9.97% | **REG** | 0.008 | disjoint | +23.5% | -1.6% |
| e2e_http_crypto_pipeline | 912.8 | 816.1 | -10.59% | **REG** | 0.016 | disjoint | +18.2% | -0.6% |
| e2e_graphics_png | 770.8 | 678.4 | -11.99% | **REG** | 0.032 | disjoint | +13.4% | -2.5% |
| e2e_kv_engine | 725.7 | 636.6 | -12.28% | **REG** | 0.016 | disjoint | +18.6% | -7.5% |
| e2e_transformer | 567.7 | 497.6 | -12.35% | **REG** | 0.008 | disjoint | +14.4% | -1.9% |
| e2e_chess | 539.5 | 505.6 | -6.28% | **REG** | 0.032 | disjoint | +20.8% | +7.9% |
| core/sieve+fib | 1442.9 | 1220.9 | -15.39% | ~ | 0.095 | disjoint | +15.8% | -2.5% |
| core/kbench-mem | 1384.5 | 1122.8 | -18.90% | **REG** | 0.008 | disjoint | +16.2% | +0.0% |
| core/kbench-fib | 1107.6 | 1005.8 | -9.19% | **REG** | 0.008 | disjoint | +10.7% | -0.5% |
| core/kbench-fp | 428.1 | 372.2 | -13.06% | **REG** | 0.016 | disjoint | +13.1% | -0.7% |
| core/kbench-sha | 2101.0 | 1897.2 | -9.70% | ~ | 0.151 | overlap | +7.8% | -1.0% |
| core/kbench-interp | 1425.7 | 1224.2 | -14.13% | ~ | 0.056 | disjoint | +3.9% | -24.8% |

## Detailed Results: `wasmtime-cranelift`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 632.8 | 590.9 | -6.62% | **REG** | 0.008 | disjoint | +18.7% | +6.4% |
| regex_nfa | 4327.8 | 3492.6 | -19.30% | **REG** | 0.008 | disjoint | +33.3% | +4.6% |
| utf8_base64 | 2435.6 | 2315.2 | -4.94% | **REG** | 0.008 | disjoint | +28.4% | +3.6% |
| lz77_codec | 1936.5 | 1888.1 | -2.50% | ~ | 0.548 | overlap | -2.2% | -8.1% |
| huffman | 1730.5 | 1544.9 | -10.73% | **REG** | 0.008 | disjoint | +16.1% | -4.1% |
| bwt_rle | 1289.8 | 1205.3 | -6.55% | **REG** | 0.032 | disjoint | +8.0% | +1.2% |
| chacha_poly | 3126.1 | 3092.0 | -1.09% | ~ | 0.841 | overlap | +40.7% | -8.8% |
| blake2_sip | 3186.8 | 2737.4 | -14.10% | **REG** | 0.008 | disjoint | +27.8% | +3.8% |
| bignum_rsa | 3201.9 | 2852.3 | -10.92% | ~ | 0.151 | disjoint | +54.6% | -18.0% |
| sort_suite | 1578.4 | 1386.6 | -12.15% | **REG** | 0.008 | disjoint | +12.7% | +1.5% |
| graph_dijkstra | 907.5 | 751.1 | -17.23% | **REG** | 0.008 | disjoint | +37.1% | +1.0% |
| rbtree_hash | 721.1 | 634.1 | -12.06% | **REG** | 0.008 | disjoint | +11.1% | -10.9% |
| bytecode_vm | 947.7 | 1742.1 | +83.82% | **WIN** | 0.008 | disjoint | -54.9% | -54.2% |
| bf_interp | 1648.2 | 1483.6 | -9.99% | **REG** | 0.008 | disjoint | +12.5% | -6.2% |
| lisp_eval | 1228.4 | 1112.0 | -9.48% | ~ | 0.016 | disjoint | +35.3% | +13.4% |
| fft_radix2 | 2020.8 | 1464.8 | -27.51% | **REG** | 0.008 | disjoint | +41.8% | -7.5% |
| gemm_lu | 817.2 | 595.8 | -27.09% | **REG** | 0.008 | disjoint | +50.0% | -11.3% |
| raytrace | 1278.5 | 912.4 | -28.64% | **REG** | 0.008 | disjoint | +33.3% | -15.1% |
| nbody_mandel | 1087.1 | 665.7 | -38.76% | **REG** | 0.008 | disjoint | +69.9% | -4.5% |
| img_conv_simd | 1497.7 | 918.4 | -38.68% | **REG** | 0.008 | disjoint | +55.1% | +0.3% |
| q8_matmul | 1311.9 | 953.1 | -27.35% | **REG** | 0.008 | disjoint | +35.5% | -0.3% |
| mem_scan_simd | 4603.0 | 3272.8 | -28.90% | **REG** | 0.008 | disjoint | +37.6% | -0.2% |
| code_footprint | 689.7 | 462.0 | -33.01% | **REG** | 0.008 | disjoint | +73.4% | +0.3% |
| page_straddle | 4521.3 | 3393.4 | -24.95% | **REG** | 0.008 | disjoint | +31.3% | -0.9% |
| smc_icache | 600.1 | 456.5 | -23.93% | **REG** | 0.008 | disjoint | +32.7% | +0.0% |
| bitfield_w32_o0 | 1670.4 | 1431.7 | -14.29% | **REG** | 0.008 | disjoint | +36.8% | -15.1% |
| bitfield_w32_o2 | 1667.6 | 1552.2 | -6.92% | ~ | 0.032 | disjoint | -10.3% | -9.6% |
| protocol_fsm | 916.0 | 683.0 | -25.44% | **REG** | 0.008 | disjoint | +81.9% | -9.9% |
| cpp_stl_eh | 406.9 | 319.8 | -21.41% | **REG** | 0.012 | disjoint | +24.1% | -2.5% |
| zig_std_vec | 523.1 | 350.3 | -33.03% | **REG** | 0.008 | disjoint | +46.3% | -5.2% |
| e2e_sqlite | 472.9 | 342.9 | -27.49% | **REG** | 0.008 | disjoint | +60.0% | +4.6% |
| e2e_quickjs | 509.4 | 423.4 | -16.88% | **REG** | 0.012 | disjoint | +32.5% | +1.0% |
| e2e_zstd | 727.6 | 571.6 | -21.44% | **REG** | 0.008 | disjoint | +31.9% | -4.9% |
| e2e_compiler_vm | 1572.7 | 1534.0 | -2.46% | ~ | 0.548 | overlap | +6.7% | -5.7% |
| e2e_http_crypto_pipeline | 1886.9 | 1511.8 | -19.88% | **REG** | 0.008 | disjoint | +58.6% | -7.0% |
| e2e_graphics_png | 1885.3 | 1309.1 | -30.56% | **REG** | 0.016 | disjoint | +65.0% | -0.8% |
| e2e_kv_engine | 1467.6 | 1089.0 | -25.80% | **REG** | 0.008 | disjoint | +82.2% | -10.6% |
| e2e_transformer | 1387.1 | 985.4 | -28.96% | **REG** | 0.008 | disjoint | +50.9% | -0.1% |
| e2e_chess | 1631.6 | 1274.3 | -21.90% | **REG** | 0.008 | disjoint | +97.0% | +14.4% |
| core/sieve+fib | 2726.4 | 2374.6 | -12.90% | **REG** | 0.008 | disjoint | +34.0% | +19.1% |
| core/kbench-mem | 2567.3 | 2086.4 | -18.73% | **REG** | 0.008 | disjoint | +17.4% | +0.1% |
| core/kbench-fib | 2218.2 | 1937.3 | -12.66% | **REG** | 0.008 | disjoint | +13.0% | -0.4% |
| core/kbench-fp | 1639.5 | 1308.0 | -20.22% | **REG** | 0.008 | disjoint | +54.8% | -3.1% |
| core/kbench-sha | 4804.6 | 4161.7 | -13.38% | **REG** | 0.008 | disjoint | +12.5% | -0.7% |
| core/kbench-interp | 3613.5 | 2819.9 | -21.96% | **REG** | 0.032 | disjoint | -36.7% | -24.2% |

## Detailed Results: `wasmtime-aot-cold`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 622.8 | 580.1 | -6.86% | **REG** | 0.016 | disjoint | +19.3% | +8.8% |
| regex_nfa | 4184.5 | 3432.9 | -17.96% | **REG** | 0.008 | disjoint | +29.8% | +6.9% |
| utf8_base64 | 2402.1 | 2306.6 | -3.98% | ~ | 0.310 | overlap | +25.4% | +5.9% |
| lz77_codec | 1948.5 | 1863.5 | -4.36% | **REG** | 0.008 | disjoint | +3.0% | -5.6% |
| huffman | 1669.0 | 1489.3 | -10.77% | **REG** | 0.008 | disjoint | +16.7% | -1.4% |
| bwt_rle | 1340.0 | 1153.7 | -13.90% | **REG** | 0.016 | disjoint | +16.7% | +3.1% |
| chacha_poly | 3137.4 | 3039.3 | -3.13% | ~ | 0.151 | disjoint | +45.3% | -7.5% |
| blake2_sip | 3015.3 | 2641.4 | -12.40% | **REG** | 0.008 | disjoint | +22.4% | +6.1% |
| bignum_rsa | 3101.4 | 2776.6 | -10.47% | ~ | 0.016 | disjoint | +58.7% | -16.5% |
| sort_suite | 1584.0 | 1432.1 | -9.59% | **REG** | 0.008 | disjoint | +7.6% | +4.2% |
| graph_dijkstra | 839.7 | 741.7 | -11.67% | **REG** | 0.008 | disjoint | +27.8% | +3.4% |
| rbtree_hash | 742.6 | 655.2 | -11.77% | **REG** | 0.008 | disjoint | +13.0% | -9.8% |
| bytecode_vm | 959.6 | 1645.9 | +71.52% | **WIN** | 0.008 | disjoint | -53.9% | -53.2% |
| bf_interp | 1633.3 | 1412.7 | -13.51% | **REG** | 0.008 | disjoint | +21.5% | -4.9% |
| lisp_eval | 1240.0 | 1098.1 | -11.44% | **REG** | 0.008 | disjoint | +42.0% | +15.3% |
| fft_radix2 | 2001.6 | 1405.9 | -29.76% | **REG** | 0.008 | disjoint | +43.6% | -5.8% |
| gemm_lu | 806.2 | 576.3 | -28.52% | **REG** | 0.008 | disjoint | +54.9% | -10.1% |
| raytrace | 1286.8 | 771.4 | -40.05% | **REG** | 0.008 | disjoint | +55.4% | -14.4% |
| nbody_mandel | 1079.9 | 663.6 | -38.55% | **REG** | 0.008 | disjoint | +77.0% | -3.1% |
| img_conv_simd | 1488.0 | 947.9 | -36.30% | **REG** | 0.008 | disjoint | +48.9% | +2.4% |
| q8_matmul | 1312.9 | 972.5 | -25.93% | **REG** | 0.008 | disjoint | +32.5% | +1.3% |
| mem_scan_simd | 4505.8 | 3213.5 | -28.68% | **REG** | 0.008 | disjoint | +36.9% | +4.2% |
| code_footprint | 739.1 | 470.1 | -36.40% | **REG** | 0.008 | disjoint | +88.3% | +4.1% |
| page_straddle | 4618.9 | 3603.3 | -21.99% | **REG** | 0.008 | disjoint | +23.0% | +1.6% |
| smc_icache | 568.1 | 429.5 | -24.40% | **REG** | 0.008 | disjoint | +37.4% | +9.0% |
| bitfield_w32_o0 | 1611.1 | 1427.1 | -11.42% | **REG** | 0.008 | disjoint | +31.6% | -11.6% |
| bitfield_w32_o2 | 1744.7 | 1607.9 | -7.84% | **REG** | 0.016 | disjoint | -6.9% | -8.8% |
| protocol_fsm | 927.0 | 717.9 | -22.56% | **REG** | 0.008 | disjoint | +71.0% | -7.9% |
| cpp_stl_eh | 427.5 | 310.5 | -27.37% | **REG** | 0.008 | disjoint | +43.9% | +1.9% |
| zig_std_vec | 506.3 | 355.3 | -29.82% | **REG** | 0.008 | disjoint | +40.2% | -2.7% |
| e2e_sqlite | 464.2 | 365.4 | -21.28% | **REG** | 0.008 | disjoint | +50.3% | +7.1% |
| e2e_quickjs | 516.8 | 427.4 | -17.30% | **REG** | 0.008 | disjoint | +35.4% | +3.2% |
| e2e_zstd | 711.7 | 568.5 | -20.12% | **REG** | 0.008 | disjoint | +31.0% | -2.9% |
| e2e_compiler_vm | 1600.4 | 1456.4 | -9.00% | ~ | 0.310 | overlap | +10.3% | -4.0% |
| e2e_http_crypto_pipeline | 1880.6 | 1531.7 | -18.55% | **REG** | 0.008 | disjoint | +53.0% | -5.0% |
| e2e_graphics_png | 1969.6 | 1348.1 | -31.55% | **REG** | 0.008 | disjoint | +75.4% | +0.5% |
| e2e_kv_engine | 1489.1 | 1150.3 | -22.75% | **REG** | 0.008 | disjoint | +82.5% | -8.4% |
| e2e_transformer | 1370.5 | 932.2 | -31.98% | **REG** | 0.008 | disjoint | +55.2% | +1.7% |
| e2e_chess | 1610.5 | 1214.3 | -24.60% | **REG** | 0.008 | disjoint | +114.1% | +16.4% |
| core/sieve+fib | 2700.9 | 2365.5 | -12.42% | **REG** | 0.008 | disjoint | +28.4% | +21.3% |
| core/kbench-mem | 2473.2 | 2301.8 | -6.93% | **REG** | 0.016 | disjoint | +6.2% | +5.0% |
| core/kbench-fib | 2207.4 | 1903.3 | -13.78% | **REG** | 0.008 | disjoint | +14.5% | +4.6% |
| core/kbench-fp | 1688.6 | 1322.4 | -21.69% | **REG** | 0.008 | disjoint | +52.2% | -1.8% |
| core/kbench-sha | 5217.1 | 4433.9 | -15.01% | **REG** | 0.008 | disjoint | +12.0% | +3.1% |
| core/kbench-interp | 3475.1 | 2812.4 | -19.07% | **REG** | 0.008 | disjoint | -39.5% | -22.3% |

## Detailed Results: `wasmtime-aot-warm`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 1249.9 | 1311.3 | +4.91% | ~ | 0.548 | overlap | - | +8.8% |
| regex_nfa | 10456.4 | 9571.3 | -8.46% | **REG** | 0.008 | disjoint | - | +6.9% |
| utf8_base64 | 3484.8 | 3552.4 | +1.94% | ~ | 0.310 | disjoint | - | +5.9% |
| lz77_codec | 3548.3 | 3360.5 | -5.29% | ~ | 0.151 | overlap | - | -5.6% |
| huffman | 2872.9 | 2646.7 | -7.87% | **REG** | 0.016 | disjoint | - | -1.4% |
| bwt_rle | 2760.4 | 2647.2 | -4.10% | **REG** | 0.008 | disjoint | - | +3.1% |
| chacha_poly | 4283.4 | 4991.6 | +16.53% | **WIN** | 0.008 | disjoint | - | -7.5% |
| blake2_sip | 4604.6 | 4030.4 | -12.47% | **REG** | 0.016 | disjoint | - | +6.1% |
| bignum_rsa | 4415.1 | 4588.5 | +3.93% | ~ | 0.151 | disjoint | - | -16.5% |
| sort_suite | 2485.3 | 2216.3 | -10.82% | **REG** | 0.016 | disjoint | - | +4.2% |
| graph_dijkstra | 1503.0 | 1411.9 | -6.06% | **REG** | 0.016 | disjoint | - | +3.4% |
| rbtree_hash | 2037.0 | 1851.8 | -9.09% | **REG** | 0.008 | disjoint | - | -9.8% |
| bytecode_vm | 1536.1 | 2504.5 | +63.04% | **WIN** | 0.008 | disjoint | - | -53.2% |
| bf_interp | 2489.4 | 2366.9 | -4.92% | **REG** | 0.016 | disjoint | - | -4.9% |
| lisp_eval | 1614.8 | 1603.2 | -0.72% | ~ | 0.690 | overlap | - | +15.3% |
| fft_radix2 | 2964.6 | 2345.4 | -20.89% | **REG** | 0.008 | disjoint | - | -5.8% |
| gemm_lu | 1569.1 | 1328.5 | -15.33% | **REG** | 0.008 | disjoint | - | -10.1% |
| raytrace | 2207.9 | 1830.5 | -17.09% | **REG** | 0.008 | disjoint | - | -14.4% |
| nbody_mandel | 2001.9 | 1703.9 | -14.89% | **REG** | 0.016 | disjoint | - | -3.1% |
| img_conv_simd | 3635.4 | 2306.6 | -36.55% | **REG** | 0.008 | disjoint | - | +2.4% |
| q8_matmul | 3374.5 | 2274.9 | -32.59% | **REG** | 0.032 | disjoint | - | +1.3% |
| mem_scan_simd | 8519.3 | 6174.9 | -27.52% | **REG** | 0.008 | disjoint | - | +4.2% |
| code_footprint | 1174.9 | 1083.9 | -7.75% | **REG** | 0.008 | disjoint | - | +4.1% |
| page_straddle | 7025.4 | 5175.8 | -26.33% | **REG** | 0.008 | disjoint | - | +1.6% |
| smc_icache | 1172.6 | 857.6 | -26.86% | **REG** | 0.008 | disjoint | - | +9.0% |
| bitfield_w32_o0 | 2369.1 | 2143.9 | -9.51% | ~ | 0.209 | overlap | - | -11.6% |
| bitfield_w32_o2 | 2506.5 | 2059.9 | -17.82% | **REG** | 0.008 | disjoint | - | -8.8% |
| protocol_fsm | 1779.7 | 1874.9 | +5.35% | ~ | 0.151 | disjoint | - | -7.9% |
| cpp_stl_eh | 968.0 | 763.8 | -21.10% | **REG** | 0.008 | disjoint | - | +1.9% |
| zig_std_vec | 1259.2 | 865.4 | -31.27% | **REG** | 0.008 | disjoint | - | -2.7% |
| e2e_sqlite | 924.9 | 855.8 | -7.47% | ~ | 0.151 | disjoint | - | +7.1% |
| e2e_quickjs | 1031.7 | 979.2 | -5.09% | ~ | 0.056 | disjoint | - | +3.2% |
| e2e_zstd | 2115.7 | 1914.6 | -9.51% | **REG** | 0.008 | disjoint | - | -2.9% |
| e2e_compiler_vm | 2628.9 | 2672.2 | +1.65% | ~ | 0.690 | overlap | - | -4.0% |
| e2e_http_crypto_pipeline | 3498.0 | 3530.9 | +0.94% | ~ | 0.690 | overlap | - | -5.0% |
| e2e_graphics_png | 3407.3 | 2993.4 | -12.15% | **REG** | 0.012 | disjoint | - | +0.5% |
| e2e_kv_engine | 2324.2 | 2279.4 | -1.93% | ~ | 0.222 | overlap | - | -8.4% |
| e2e_transformer | 2515.9 | 1958.9 | -22.14% | **REG** | 0.016 | disjoint | - | +1.7% |
| e2e_chess | 2058.6 | 1856.1 | -9.84% | ~ | 0.056 | disjoint | - | +16.4% |
| core/sieve+fib | 4306.1 | 3522.5 | -18.20% | ~ | 0.056 | disjoint | - | +21.3% |
| core/kbench-mem | 3458.7 | 2928.8 | -15.32% | **REG** | 0.008 | disjoint | - | +5.0% |
| core/kbench-fib | 3319.1 | 2883.8 | -13.12% | **REG** | 0.012 | disjoint | - | +4.6% |
| core/kbench-fp | 2289.2 | 1944.8 | -15.04% | ~ | 0.056 | disjoint | - | -1.8% |
| core/kbench-sha | 7880.1 | 6588.5 | -16.39% | ~ | 0.095 | disjoint | - | +3.1% |
| core/kbench-interp | 4383.8 | 3386.9 | -22.74% | **REG** | 0.008 | disjoint | - | -22.3% |

