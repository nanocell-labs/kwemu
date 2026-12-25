# Benchmark A/B Comparison

- **Baseline**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v1.json` (eb142b038509, 2026-12-25T19:40:15.126Z)
- **Candidate**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v2.json` (91845bd41316, 2026-12-25T20:24:17.087Z)
- **Significance criteria**: Mann-Whitney U `p <= 0.05` (or disjoint IQRs) AND `|delta| >= max(1.5%, 1.5 * max(CV%))`

## Backend Summary

| Backend | Geomean Speedup | Geomean Delta | WIN | REG | Noise (~) | Compile Time Delta | JIT Bytes Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native` | **0.915x** | **-8.51%** | 2 | 16 | 27 | - | - |
| `wasmtime-winch` | **1.100x** | **+10.02%** | 26 | 1 | 18 | -1.60% | -0.39% |
| `wasmtime-cranelift` | **1.090x** | **+8.96%** | 22 | 0 | 23 | -9.32% | -10.57% |
| `wasmtime-aot-cold` | **1.086x** | **+8.62%** | 21 | 0 | 24 | -8.84% | -10.50% |
| `wasmtime-aot-warm` | **1.044x** | **+4.39%** | 10 | 0 | 35 | - | -10.50% |

## Detailed Results: `native`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 588.6 | 596.7 | +1.38% | ~ | 1.000 | overlap | - | - |
| regex_nfa | 853.6 | 296.8 | -65.23% | **REG** | 0.008 | disjoint | - | - |
| utf8_base64 | 724.1 | 739.4 | +2.11% | ~ | 0.222 | disjoint | - | - |
| lz77_codec | 719.2 | 712.9 | -0.88% | ~ | 1.000 | overlap | - | - |
| huffman | 691.4 | 550.8 | -20.34% | **REG** | 0.008 | disjoint | - | - |
| bwt_rle | 662.1 | 464.4 | -29.86% | **REG** | 0.008 | disjoint | - | - |
| chacha_poly | 657.6 | 669.9 | +1.87% | **WIN** | 0.047 | disjoint | - | - |
| blake2_sip | 680.7 | 697.0 | +2.39% | ~ | 0.249 | disjoint | - | - |
| bignum_rsa | 666.2 | 661.4 | -0.72% | ~ | 1.000 | overlap | - | - |
| sort_suite | 698.5 | 509.9 | -27.00% | **REG** | 0.008 | disjoint | - | - |
| graph_dijkstra | 618.0 | 628.8 | +1.75% | ~ | 0.151 | disjoint | - | - |
| rbtree_hash | 637.5 | 626.8 | -1.68% | ~ | 0.222 | overlap | - | - |
| bytecode_vm | 475.6 | 455.1 | -4.31% | **REG** | 0.028 | disjoint | - | - |
| bf_interp | 722.7 | 594.1 | -17.79% | **REG** | 0.008 | disjoint | - | - |
| lisp_eval | 593.4 | 520.7 | -12.25% | **REG** | 0.008 | disjoint | - | - |
| fft_radix2 | 169.4 | 173.4 | +2.36% | ~ | 0.310 | overlap | - | - |
| gemm_lu | 131.0 | 130.2 | -0.61% | ~ | 1.000 | overlap | - | - |
| raytrace | 148.8 | 149.1 | +0.20% | ~ | 0.528 | overlap | - | - |
| nbody_mandel | 163.6 | 166.0 | +1.47% | ~ | 0.690 | overlap | - | - |
| img_conv_simd | 328.9 | 342.2 | +4.04% | ~ | 0.095 | disjoint | - | - |
| q8_matmul | 135.1 | 142.6 | +5.55% | **WIN** | 0.032 | disjoint | - | - |
| mem_scan_simd | 474.1 | 490.2 | +3.40% | ~ | 0.548 | overlap | - | - |
| code_footprint | 489.5 | 513.3 | +4.86% | ~ | 0.310 | overlap | - | - |
| page_straddle | 630.2 | 646.4 | +2.57% | ~ | 0.548 | overlap | - | - |
| smc_icache | 668.6 | 689.2 | +3.08% | ~ | 0.222 | overlap | - | - |
| bitfield_w32_o0 | 575.0 | 619.9 | +7.81% | ~ | 0.222 | overlap | - | - |
| bitfield_w32_o2 | 691.1 | 702.4 | +1.64% | ~ | 0.310 | overlap | - | - |
| protocol_fsm | 675.3 | 677.3 | +0.30% | ~ | 0.548 | overlap | - | - |
| cpp_stl_eh | 543.6 | 558.2 | +2.69% | ~ | 0.548 | overlap | - | - |
| zig_std_vec | 584.5 | 595.5 | +1.88% | ~ | 0.209 | disjoint | - | - |
| e2e_sqlite | 561.1 | 431.3 | -23.13% | **REG** | 0.012 | disjoint | - | - |
| e2e_quickjs | 498.7 | 445.4 | -10.69% | **REG** | 0.008 | disjoint | - | - |
| e2e_zstd | 755.3 | 651.1 | -13.80% | **REG** | 0.008 | disjoint | - | - |
| e2e_compiler_vm | 655.9 | 653.3 | -0.40% | ~ | 1.000 | overlap | - | - |
| e2e_http_crypto_pipeline | 777.3 | 787.1 | +1.26% | ~ | 0.690 | overlap | - | - |
| e2e_graphics_png | 284.5 | 286.1 | +0.56% | ~ | 0.548 | overlap | - | - |
| e2e_kv_engine | 789.2 | 492.7 | -37.57% | **REG** | 0.008 | disjoint | - | - |
| e2e_transformer | 168.0 | 168.1 | +0.06% | ~ | 1.000 | overlap | - | - |
| e2e_chess | 607.7 | 534.5 | -12.05% | **REG** | 0.008 | disjoint | - | - |
| core/sieve+fib | 969.6 | 960.2 | -0.97% | ~ | 1.000 | overlap | - | - |
| core/kbench-mem | 857.4 | 479.3 | -44.10% | **REG** | 0.008 | disjoint | - | - |
| core/kbench-fib | 633.4 | 501.5 | -20.82% | **REG** | 0.008 | disjoint | - | - |
| core/kbench-fp | 365.5 | 343.0 | -6.16% | **REG** | 0.016 | disjoint | - | - |
| core/kbench-sha | 828.1 | 685.9 | -17.17% | **REG** | 0.008 | disjoint | - | - |
| core/kbench-interp | 565.0 | 589.0 | +4.25% | ~ | 0.095 | disjoint | - | - |

## Detailed Results: `wasmtime-winch`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 309.0 | 314.3 | +1.72% | ~ | 0.056 | disjoint | -2.7% | +0.4% |
| regex_nfa | 894.4 | 973.8 | +8.88% | **WIN** | 0.008 | disjoint | -12.8% | -3.5% |
| utf8_base64 | 1136.6 | 1203.2 | +5.86% | **WIN** | 0.008 | disjoint | -3.6% | +0.5% |
| lz77_codec | 687.6 | 718.3 | +4.46% | ~ | 0.056 | disjoint | -2.4% | -4.7% |
| huffman | 741.0 | 762.4 | +2.89% | **WIN** | 0.008 | disjoint | -5.9% | -1.6% |
| bwt_rle | 625.3 | 627.1 | +0.29% | ~ | 0.421 | overlap | -0.0% | -11.7% |
| chacha_poly | 1286.9 | 1339.9 | +4.12% | ~ | 0.056 | disjoint | -5.2% | +1.1% |
| blake2_sip | 1371.4 | 1388.4 | +1.24% | ~ | 0.310 | overlap | -0.6% | -1.1% |
| bignum_rsa | 891.4 | 947.9 | +6.34% | **WIN** | 0.008 | disjoint | -0.3% | -2.4% |
| sort_suite | 723.8 | 763.7 | +5.51% | **WIN** | 0.032 | disjoint | +0.8% | -0.4% |
| graph_dijkstra | 481.0 | 513.3 | +6.72% | **WIN** | 0.008 | disjoint | -1.2% | +2.7% |
| rbtree_hash | 459.6 | 453.9 | -1.24% | ~ | 0.295 | disjoint | +4.2% | +1.1% |
| bytecode_vm | 293.9 | 351.9 | +19.73% | **WIN** | 0.008 | disjoint | -25.7% | -18.9% |
| bf_interp | 507.0 | 611.1 | +20.53% | **WIN** | 0.008 | disjoint | -14.9% | -6.2% |
| lisp_eval | 303.6 | 324.5 | +6.88% | **WIN** | 0.008 | disjoint | -11.7% | -1.3% |
| fft_radix2 | 219.6 | 310.7 | +41.48% | **WIN** | 0.008 | disjoint | -4.9% | +0.9% |
| gemm_lu | 167.1 | 187.5 | +12.21% | **WIN** | 0.032 | disjoint | -3.6% | +1.2% |
| raytrace | 179.7 | 241.6 | +34.45% | **WIN** | 0.008 | disjoint | -5.4% | -0.1% |
| nbody_mandel | 157.6 | 208.7 | +32.42% | **WIN** | 0.008 | disjoint | -2.0% | +0.7% |
| img_conv_simd | 795.1 | 988.1 | +24.27% | **WIN** | 0.008 | disjoint | -15.8% | +0.1% |
| q8_matmul | 550.0 | 587.5 | +6.82% | ~ | 0.095 | disjoint | -7.8% | -0.8% |
| mem_scan_simd | 899.4 | 1024.9 | +13.95% | **WIN** | 0.032 | disjoint | -6.0% | -1.1% |
| code_footprint | 467.5 | 464.3 | -0.68% | ~ | 1.000 | overlap | +33.8% | +19.8% |
| page_straddle | 452.0 | 477.0 | +5.53% | **WIN** | 0.028 | disjoint | -5.4% | -2.0% |
| smc_icache | 295.9 | 303.0 | +2.40% | ~ | 0.151 | disjoint | -3.0% | -0.2% |
| bitfield_w32_o0 | 634.8 | 679.4 | +7.03% | ~ | 0.310 | overlap | -2.3% | -0.7% |
| bitfield_w32_o2 | 1462.2 | 1492.9 | +2.10% | ~ | 0.222 | disjoint | -5.2% | -0.3% |
| protocol_fsm | 409.4 | 413.7 | +1.05% | ~ | 0.310 | overlap | -1.8% | -11.3% |
| cpp_stl_eh | 296.8 | 302.2 | +1.82% | ~ | 0.548 | overlap | +2.6% | +6.6% |
| zig_std_vec | 388.1 | 402.1 | +3.61% | ~ | 0.151 | disjoint | -1.3% | -0.9% |
| e2e_sqlite | 264.8 | 277.7 | +4.87% | **WIN** | 0.008 | disjoint | -2.0% | -2.8% |
| e2e_quickjs | 301.6 | 302.8 | +0.40% | ~ | 0.841 | overlap | +3.4% | +0.7% |
| e2e_zstd | 665.3 | 691.5 | +3.94% | **WIN** | 0.008 | disjoint | -1.2% | -1.4% |
| e2e_compiler_vm | 601.8 | 545.4 | -9.37% | **REG** | 0.008 | disjoint | -4.4% | -2.7% |
| e2e_http_crypto_pipeline | 706.5 | 793.0 | +12.24% | **WIN** | 0.016 | disjoint | -9.6% | -1.6% |
| e2e_graphics_png | 518.5 | 642.1 | +23.84% | **WIN** | 0.008 | disjoint | +6.9% | +7.0% |
| e2e_kv_engine | 606.7 | 680.2 | +12.11% | **WIN** | 0.008 | disjoint | +0.5% | +3.7% |
| e2e_transformer | 405.7 | 468.2 | +15.41% | **WIN** | 0.008 | disjoint | -3.7% | -4.4% |
| e2e_chess | 493.6 | 499.7 | +1.24% | ~ | 0.016 | disjoint | +1.7% | -1.1% |
| core/sieve+fib | 1289.3 | 1302.4 | +1.02% | ~ | 0.690 | overlap | -10.3% | -3.2% |
| core/kbench-mem | 1249.1 | 1815.8 | +45.37% | **WIN** | 0.012 | disjoint | -18.2% | -0.9% |
| core/kbench-fib | 1001.8 | 1277.8 | +27.55% | **WIN** | 0.008 | disjoint | -14.5% | -2.9% |
| core/kbench-fp | 241.7 | 334.3 | +38.31% | **WIN** | 0.008 | disjoint | -2.2% | -2.2% |
| core/kbench-sha | 2038.0 | 2384.3 | +16.99% | **WIN** | 0.008 | disjoint | -14.8% | +3.2% |
| core/kbench-interp | 1167.8 | 1206.7 | +3.33% | ~ | 0.056 | disjoint | -12.5% | -2.7% |

## Detailed Results: `wasmtime-cranelift`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 450.2 | 474.7 | +5.44% | **WIN** | 0.008 | disjoint | -5.7% | -12.7% |
| regex_nfa | 2190.4 | 2301.4 | +5.07% | ~ | 0.032 | disjoint | -5.7% | -5.5% |
| utf8_base64 | 1829.6 | 1914.0 | +4.61% | ~ | 0.095 | overlap | -7.0% | -8.7% |
| lz77_codec | 1526.1 | 1550.2 | +1.58% | ~ | 0.690 | overlap | -0.2% | -3.7% |
| huffman | 1324.8 | 1414.2 | +6.75% | ~ | 0.056 | disjoint | -5.4% | -4.5% |
| bwt_rle | 1261.6 | 1269.3 | +0.61% | ~ | 0.548 | overlap | +12.1% | +6.7% |
| chacha_poly | 2390.0 | 2468.3 | +3.28% | ~ | 0.421 | overlap | +1.2% | -4.2% |
| blake2_sip | 2604.3 | 2752.2 | +5.68% | ~ | 0.056 | disjoint | -5.0% | -4.3% |
| bignum_rsa | 2509.0 | 2736.1 | +9.05% | ~ | 0.095 | disjoint | -13.4% | -12.9% |
| sort_suite | 1331.0 | 1370.4 | +2.96% | ~ | 0.310 | overlap | -2.1% | -4.7% |
| graph_dijkstra | 722.3 | 705.2 | -2.37% | ~ | 1.000 | overlap | +1.1% | -8.1% |
| rbtree_hash | 641.3 | 656.2 | +2.32% | ~ | 0.094 | disjoint | -3.5% | -3.4% |
| bytecode_vm | 659.1 | 739.5 | +12.20% | **WIN** | 0.008 | disjoint | -2.7% | +1.4% |
| bf_interp | 1222.1 | 1332.1 | +9.00% | **WIN** | 0.008 | disjoint | +10.5% | +16.0% |
| lisp_eval | 717.0 | 861.2 | +20.11% | **WIN** | 0.008 | disjoint | -22.1% | -13.7% |
| fft_radix2 | 943.1 | 1153.6 | +22.32% | **WIN** | 0.008 | disjoint | -21.4% | -10.9% |
| gemm_lu | 446.3 | 486.7 | +9.05% | ~ | 0.095 | disjoint | -7.0% | +1.3% |
| raytrace | 632.5 | 698.6 | +10.45% | **WIN** | 0.008 | disjoint | -11.8% | -0.4% |
| nbody_mandel | 705.8 | 783.9 | +11.07% | **WIN** | 0.016 | disjoint | -10.0% | -4.8% |
| img_conv_simd | 804.0 | 970.3 | +20.68% | **WIN** | 0.016 | disjoint | -13.2% | +14.3% |
| q8_matmul | 437.9 | 487.1 | +11.24% | **WIN** | 0.008 | disjoint | -9.8% | +1.4% |
| mem_scan_simd | 1970.8 | 2071.4 | +5.10% | ~ | 0.222 | overlap | -7.3% | -1.0% |
| code_footprint | 601.8 | 589.0 | -2.13% | ~ | 0.548 | overlap | +11.5% | +5.8% |
| page_straddle | 927.5 | 969.5 | +4.53% | ~ | 0.421 | overlap | -3.7% | -6.7% |
| smc_icache | 526.3 | 578.2 | +9.86% | **WIN** | 0.008 | disjoint | -12.8% | -0.2% |
| bitfield_w32_o0 | 1611.7 | 1667.1 | +3.44% | ~ | 0.310 | overlap | -2.7% | -3.1% |
| bitfield_w32_o2 | 1438.4 | 1463.2 | +1.72% | ~ | 0.841 | overlap | -7.9% | -2.0% |
| protocol_fsm | 824.2 | 938.9 | +13.92% | **WIN** | 0.008 | disjoint | -17.5% | -26.2% |
| cpp_stl_eh | 335.1 | 365.0 | +8.92% | **WIN** | 0.008 | disjoint | -9.5% | -12.5% |
| zig_std_vec | 434.1 | 449.4 | +3.52% | ~ | 0.310 | overlap | -5.1% | -8.2% |
| e2e_sqlite | 375.8 | 412.0 | +9.63% | **WIN** | 0.008 | disjoint | -14.7% | -18.4% |
| e2e_quickjs | 417.9 | 460.8 | +10.27% | **WIN** | 0.008 | disjoint | -12.6% | -14.3% |
| e2e_zstd | 918.0 | 970.2 | +5.69% | ~ | 0.056 | disjoint | -7.4% | -6.1% |
| e2e_compiler_vm | 1143.6 | 1266.4 | +10.74% | **WIN** | 0.008 | disjoint | -15.5% | -16.8% |
| e2e_http_crypto_pipeline | 1594.3 | 1634.6 | +2.53% | ~ | 0.016 | disjoint | -1.0% | -3.6% |
| e2e_graphics_png | 1319.5 | 1452.2 | +10.06% | **WIN** | 0.008 | disjoint | -10.7% | -3.9% |
| e2e_kv_engine | 1337.0 | 1422.5 | +6.39% | ~ | 0.151 | disjoint | -9.6% | -14.5% |
| e2e_transformer | 808.4 | 878.1 | +8.62% | **WIN** | 0.008 | disjoint | +1.2% | -4.9% |
| e2e_chess | 1286.0 | 1368.6 | +6.42% | **WIN** | 0.008 | disjoint | -21.0% | -24.0% |
| core/sieve+fib | 2608.5 | 3145.4 | +20.58% | ~ | 0.310 | overlap | -10.5% | +22.1% |
| core/kbench-mem | 3330.5 | 4362.5 | +30.99% | **WIN** | 0.008 | disjoint | -22.4% | -0.9% |
| core/kbench-fib | 1940.9 | 2612.6 | +34.61% | **WIN** | 0.008 | disjoint | -25.4% | -2.8% |
| core/kbench-fp | 1171.0 | 1185.2 | +1.21% | ~ | 1.000 | overlap | -0.2% | -0.1% |
| core/kbench-sha | 4202.6 | 5362.2 | +27.59% | **WIN** | 0.008 | disjoint | -22.4% | -4.6% |
| core/kbench-interp | 3185.1 | 3517.0 | +10.42% | **WIN** | 0.016 | disjoint | -18.2% | -2.6% |

## Detailed Results: `wasmtime-aot-cold`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 445.4 | 473.2 | +6.24% | **WIN** | 0.008 | disjoint | -5.9% | -12.7% |
| regex_nfa | 2187.4 | 2222.4 | +1.60% | ~ | 0.841 | overlap | -0.7% | -5.4% |
| utf8_base64 | 1879.6 | 1909.1 | +1.57% | ~ | 0.841 | overlap | -2.6% | -8.6% |
| lz77_codec | 1516.2 | 1557.8 | +2.74% | ~ | 0.095 | disjoint | -0.6% | -3.7% |
| huffman | 1358.4 | 1380.0 | +1.59% | ~ | 0.095 | disjoint | -2.2% | -4.5% |
| bwt_rle | 1325.2 | 1241.3 | -6.33% | ~ | 0.151 | disjoint | +22.3% | +6.7% |
| chacha_poly | 2481.1 | 2464.1 | -0.69% | ~ | 1.000 | overlap | -2.5% | -4.1% |
| blake2_sip | 2726.6 | 2766.7 | +1.47% | ~ | 0.056 | disjoint | -4.5% | -4.3% |
| bignum_rsa | 2718.0 | 2700.6 | -0.64% | ~ | 0.421 | overlap | -8.4% | -12.8% |
| sort_suite | 1327.3 | 1346.0 | +1.41% | ~ | 0.548 | overlap | -0.4% | -4.7% |
| graph_dijkstra | 706.5 | 726.7 | +2.86% | ~ | 0.095 | disjoint | -3.2% | -8.0% |
| rbtree_hash | 635.6 | 658.8 | +3.65% | **WIN** | 0.008 | disjoint | -4.0% | -3.4% |
| bytecode_vm | 660.7 | 718.7 | +8.78% | ~ | 0.056 | disjoint | -2.1% | +1.3% |
| bf_interp | 1179.7 | 1331.4 | +12.86% | **WIN** | 0.008 | disjoint | +4.9% | +16.0% |
| lisp_eval | 783.6 | 848.1 | +8.23% | **WIN** | 0.008 | disjoint | -14.2% | -13.7% |
| fft_radix2 | 894.4 | 1102.7 | +23.29% | **WIN** | 0.008 | disjoint | -22.5% | -10.9% |
| gemm_lu | 439.0 | 490.0 | +11.62% | **WIN** | 0.008 | disjoint | -9.0% | +1.3% |
| raytrace | 571.7 | 699.8 | +22.41% | **WIN** | 0.008 | disjoint | -19.6% | -0.4% |
| nbody_mandel | 686.4 | 758.5 | +10.50% | ~ | 0.056 | disjoint | -9.9% | -4.8% |
| img_conv_simd | 833.4 | 963.1 | +15.56% | **WIN** | 0.008 | disjoint | -11.9% | +14.4% |
| q8_matmul | 507.3 | 533.7 | +5.20% | ~ | 0.095 | disjoint | -5.1% | +1.4% |
| mem_scan_simd | 1909.6 | 2032.7 | +6.45% | ~ | 0.222 | overlap | -9.6% | -1.0% |
| code_footprint | 602.9 | 568.8 | -5.66% | ~ | 0.690 | overlap | +9.3% | +5.9% |
| page_straddle | 935.0 | 1010.0 | +8.02% | **WIN** | 0.032 | disjoint | -3.3% | -6.7% |
| smc_icache | 504.1 | 549.7 | +9.05% | ~ | 0.056 | disjoint | -7.5% | -0.2% |
| bitfield_w32_o0 | 1495.1 | 1644.9 | +10.02% | ~ | 0.056 | disjoint | -10.8% | -3.1% |
| bitfield_w32_o2 | 1503.3 | 1607.8 | +6.95% | ~ | 0.222 | overlap | -6.3% | -2.0% |
| protocol_fsm | 815.4 | 913.2 | +11.99% | **WIN** | 0.032 | disjoint | -14.6% | -26.2% |
| cpp_stl_eh | 349.6 | 377.9 | +8.09% | ~ | 0.095 | disjoint | -7.1% | -11.6% |
| zig_std_vec | 434.7 | 454.3 | +4.51% | ~ | 0.151 | disjoint | -4.3% | -8.2% |
| e2e_sqlite | 366.8 | 411.8 | +12.27% | **WIN** | 0.008 | disjoint | -16.5% | -18.3% |
| e2e_quickjs | 436.0 | 458.6 | +5.18% | **WIN** | 0.008 | disjoint | -8.6% | -14.2% |
| e2e_zstd | 881.3 | 963.9 | +9.37% | **WIN** | 0.008 | disjoint | -10.2% | -6.1% |
| e2e_compiler_vm | 1170.3 | 1259.2 | +7.60% | ~ | 0.151 | disjoint | -16.3% | -16.8% |
| e2e_http_crypto_pipeline | 1520.6 | 1617.2 | +6.35% | ~ | 0.222 | disjoint | -6.2% | -3.6% |
| e2e_graphics_png | 1336.9 | 1455.3 | +8.86% | **WIN** | 0.008 | disjoint | -9.7% | -3.9% |
| e2e_kv_engine | 1380.8 | 1478.6 | +7.08% | **WIN** | 0.012 | disjoint | -8.6% | -14.5% |
| e2e_transformer | 796.0 | 881.6 | +10.75% | **WIN** | 0.008 | disjoint | -1.0% | -4.9% |
| e2e_chess | 1289.5 | 1338.9 | +3.83% | **WIN** | 0.032 | disjoint | -19.7% | -24.0% |
| core/sieve+fib | 2196.2 | 2994.6 | +36.35% | ~ | 0.421 | overlap | -15.4% | +22.1% |
| core/kbench-mem | 3169.7 | 4022.0 | +26.89% | **WIN** | 0.008 | disjoint | -23.9% | -0.8% |
| core/kbench-fib | 1897.9 | 2646.5 | +39.44% | **WIN** | 0.008 | disjoint | -26.7% | -2.8% |
| core/kbench-fp | 1225.6 | 1215.4 | -0.83% | ~ | 0.841 | overlap | +1.1% | -0.1% |
| core/kbench-sha | 4544.2 | 5436.7 | +19.64% | **WIN** | 0.008 | disjoint | -17.2% | -4.6% |
| core/kbench-interp | 3025.6 | 3582.8 | +18.42% | **WIN** | 0.008 | disjoint | -22.7% | -2.6% |

## Detailed Results: `wasmtime-aot-warm`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 925.0 | 979.8 | +5.92% | **WIN** | 0.008 | disjoint | - | -12.7% |
| regex_nfa | 3393.2 | 3407.2 | +0.41% | ~ | 0.222 | overlap | - | -5.4% |
| utf8_base64 | 2706.5 | 2700.2 | -0.23% | ~ | 0.841 | overlap | - | -8.6% |
| lz77_codec | 2715.5 | 2766.1 | +1.86% | ~ | 0.421 | overlap | - | -3.7% |
| huffman | 2383.9 | 2456.2 | +3.03% | ~ | 0.222 | disjoint | - | -4.5% |
| bwt_rle | 2115.1 | 2170.9 | +2.64% | ~ | 0.421 | overlap | - | +6.7% |
| chacha_poly | 3483.7 | 3575.9 | +2.65% | ~ | 0.548 | overlap | - | -4.1% |
| blake2_sip | 3883.8 | 4026.8 | +3.68% | ~ | 0.310 | overlap | - | -4.3% |
| bignum_rsa | 4082.1 | 3735.4 | -8.49% | ~ | 0.222 | disjoint | - | -12.8% |
| sort_suite | 2066.2 | 2064.3 | -0.09% | ~ | 1.000 | overlap | - | -4.7% |
| graph_dijkstra | 1243.6 | 1247.6 | +0.32% | ~ | 0.690 | overlap | - | -8.0% |
| rbtree_hash | 1231.1 | 1232.5 | +0.11% | ~ | 1.000 | overlap | - | -3.4% |
| bytecode_vm | 1009.3 | 1114.8 | +10.45% | **WIN** | 0.032 | disjoint | - | +1.3% |
| bf_interp | 1908.7 | 2066.1 | +8.25% | ~ | 0.095 | overlap | - | +16.0% |
| lisp_eval | 1316.8 | 1309.1 | -0.58% | ~ | 0.841 | overlap | - | -13.7% |
| fft_radix2 | 1314.1 | 1485.0 | +13.01% | ~ | 0.095 | disjoint | - | -10.9% |
| gemm_lu | 774.1 | 790.5 | +2.12% | ~ | 0.151 | overlap | - | +1.3% |
| raytrace | 1211.8 | 1255.3 | +3.59% | ~ | 0.310 | overlap | - | -0.4% |
| nbody_mandel | 1277.3 | 1337.5 | +4.71% | ~ | 0.222 | overlap | - | -4.8% |
| img_conv_simd | 1767.1 | 1923.2 | +8.83% | ~ | 0.095 | disjoint | - | +14.4% |
| q8_matmul | 1414.0 | 1553.2 | +9.84% | ~ | 0.095 | disjoint | - | +1.4% |
| mem_scan_simd | 2812.0 | 2804.6 | -0.26% | ~ | 0.690 | overlap | - | -1.0% |
| code_footprint | 1062.8 | 1060.4 | -0.23% | ~ | 0.600 | overlap | - | +5.9% |
| page_straddle | 1144.2 | 1216.7 | +6.34% | ~ | 0.209 | overlap | - | -6.7% |
| smc_icache | 1034.2 | 1134.2 | +9.67% | ~ | 0.095 | disjoint | - | -0.2% |
| bitfield_w32_o0 | 2180.6 | 2289.5 | +4.99% | ~ | 0.690 | overlap | - | -3.1% |
| bitfield_w32_o2 | 2544.0 | 2533.7 | -0.40% | ~ | 1.000 | overlap | - | -2.0% |
| protocol_fsm | 1576.8 | 1701.7 | +7.92% | **WIN** | 0.016 | disjoint | - | -26.2% |
| cpp_stl_eh | 799.0 | 820.5 | +2.69% | **WIN** | 0.021 | disjoint | - | -11.6% |
| zig_std_vec | 1020.5 | 1056.5 | +3.53% | ~ | 0.690 | overlap | - | -8.2% |
| e2e_sqlite | 817.4 | 815.6 | -0.22% | ~ | 0.690 | overlap | - | -18.3% |
| e2e_quickjs | 847.2 | 904.7 | +6.79% | **WIN** | 0.008 | disjoint | - | -14.2% |
| e2e_zstd | 1985.7 | 2032.5 | +2.36% | ~ | 0.841 | overlap | - | -6.1% |
| e2e_compiler_vm | 2081.8 | 2104.0 | +1.07% | ~ | 0.421 | overlap | - | -16.8% |
| e2e_http_crypto_pipeline | 2705.8 | 2703.7 | -0.08% | ~ | 1.000 | overlap | - | -3.6% |
| e2e_graphics_png | 2393.8 | 2557.1 | +6.82% | **WIN** | 0.008 | disjoint | - | -3.9% |
| e2e_kv_engine | 2121.2 | 2218.4 | +4.58% | **WIN** | 0.008 | disjoint | - | -14.5% |
| e2e_transformer | 1214.8 | 1384.0 | +13.93% | **WIN** | 0.008 | disjoint | - | -4.9% |
| e2e_chess | 1726.7 | 1751.1 | +1.41% | ~ | 0.310 | overlap | - | -24.0% |
| core/sieve+fib | 3916.2 | 4119.7 | +5.20% | ~ | 0.056 | disjoint | - | +22.1% |
| core/kbench-mem | 4255.5 | 5129.7 | +20.54% | **WIN** | 0.008 | disjoint | - | -0.8% |
| core/kbench-fib | 3227.3 | 4230.9 | +31.10% | **WIN** | 0.008 | disjoint | - | -2.8% |
| core/kbench-fp | 1857.3 | 1826.8 | -1.64% | ~ | 0.841 | overlap | - | -0.1% |
| core/kbench-sha | 7406.0 | 7465.2 | +0.80% | ~ | 0.095 | disjoint | - | -4.6% |
| core/kbench-interp | 3899.9 | 4162.1 | +6.72% | ~ | 0.222 | disjoint | - | -2.6% |

