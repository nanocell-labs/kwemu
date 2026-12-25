# Benchmark A/B Comparison

- **Baseline**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v2.json` (91845bd41316, 2026-12-25T20:24:17.087Z)
- **Candidate**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v3.json` (152ffb279324, 2026-12-25T21:04:37.417Z)
- **Significance criteria**: Mann-Whitney U `p <= 0.05` (or disjoint IQRs) AND `|delta| >= max(1.5%, 1.5 * max(CV%))`

## Backend Summary

| Backend | Geomean Speedup | Geomean Delta | WIN | REG | Noise (~) | Compile Time Delta | JIT Bytes Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native` | **1.055x** | **+5.51%** | 5 | 0 | 40 | - | - |
| `wasmtime-winch` | **1.053x** | **+5.34%** | 21 | 0 | 24 | -2.10% | +0.64% |
| `wasmtime-cranelift` | **1.022x** | **+2.19%** | 7 | 0 | 38 | -1.56% | -0.88% |
| `wasmtime-aot-cold` | **1.020x** | **+2.02%** | 6 | 2 | 37 | -1.29% | -0.87% |
| `wasmtime-aot-warm` | **1.022x** | **+2.16%** | 5 | 0 | 40 | - | -0.87% |

## Detailed Results: `native`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 596.7 | 593.1 | -0.60% | ~ | 0.690 | overlap | - | - |
| regex_nfa | 296.8 | 855.6 | +188.27% | **WIN** | 0.008 | disjoint | - | - |
| utf8_base64 | 739.4 | 742.4 | +0.41% | ~ | 0.421 | overlap | - | - |
| lz77_codec | 712.9 | 714.4 | +0.21% | ~ | 0.841 | overlap | - | - |
| huffman | 550.8 | 549.0 | -0.33% | ~ | 0.841 | overlap | - | - |
| bwt_rle | 464.4 | 465.9 | +0.32% | ~ | 0.690 | overlap | - | - |
| chacha_poly | 669.9 | 667.5 | -0.36% | ~ | 1.000 | overlap | - | - |
| blake2_sip | 697.0 | 698.5 | +0.22% | ~ | 0.690 | overlap | - | - |
| bignum_rsa | 661.4 | 681.5 | +3.04% | ~ | 0.310 | overlap | - | - |
| sort_suite | 509.9 | 713.7 | +39.97% | **WIN** | 0.008 | disjoint | - | - |
| graph_dijkstra | 628.8 | 620.4 | -1.34% | ~ | 0.421 | overlap | - | - |
| rbtree_hash | 626.8 | 638.1 | +1.80% | ~ | 0.310 | overlap | - | - |
| bytecode_vm | 455.1 | 474.1 | +4.17% | **WIN** | 0.016 | disjoint | - | - |
| bf_interp | 594.1 | 748.4 | +25.97% | **WIN** | 0.008 | disjoint | - | - |
| lisp_eval | 520.7 | 610.4 | +17.23% | ~ | 0.151 | disjoint | - | - |
| fft_radix2 | 173.4 | 180.9 | +4.33% | ~ | 0.690 | overlap | - | - |
| gemm_lu | 130.2 | 130.6 | +0.31% | ~ | 1.000 | overlap | - | - |
| raytrace | 149.1 | 151.5 | +1.61% | ~ | 0.690 | overlap | - | - |
| nbody_mandel | 166.0 | 166.9 | +0.54% | ~ | 0.841 | overlap | - | - |
| img_conv_simd | 342.2 | 342.8 | +0.18% | ~ | 0.690 | overlap | - | - |
| q8_matmul | 142.6 | 142.9 | +0.21% | ~ | 0.548 | overlap | - | - |
| mem_scan_simd | 490.2 | 503.8 | +2.77% | ~ | 1.000 | overlap | - | - |
| code_footprint | 513.3 | 502.3 | -2.14% | ~ | 0.421 | overlap | - | - |
| page_straddle | 646.4 | 646.7 | +0.05% | ~ | 0.421 | overlap | - | - |
| smc_icache | 689.2 | 683.6 | -0.81% | ~ | 0.675 | overlap | - | - |
| bitfield_w32_o0 | 619.9 | 678.9 | +9.52% | ~ | 0.310 | overlap | - | - |
| bitfield_w32_o2 | 702.4 | 752.8 | +7.18% | **WIN** | 0.016 | disjoint | - | - |
| protocol_fsm | 677.3 | 674.3 | -0.44% | ~ | 0.548 | overlap | - | - |
| cpp_stl_eh | 558.2 | 557.7 | -0.09% | ~ | 1.000 | overlap | - | - |
| zig_std_vec | 595.5 | 620.2 | +4.15% | ~ | 0.599 | overlap | - | - |
| e2e_sqlite | 431.3 | 431.3 | +0.00% | ~ | 0.833 | overlap | - | - |
| e2e_quickjs | 445.4 | 444.1 | -0.29% | ~ | 0.075 | disjoint | - | - |
| e2e_zstd | 651.1 | 649.5 | -0.25% | ~ | 0.421 | overlap | - | - |
| e2e_compiler_vm | 653.3 | 663.1 | +1.50% | ~ | 0.421 | disjoint | - | - |
| e2e_http_crypto_pipeline | 787.1 | 783.3 | -0.48% | ~ | 0.222 | disjoint | - | - |
| e2e_graphics_png | 286.1 | 279.6 | -2.27% | ~ | 0.222 | overlap | - | - |
| e2e_kv_engine | 492.7 | 755.5 | +53.34% | ~ | 0.056 | disjoint | - | - |
| e2e_transformer | 168.1 | 168.5 | +0.24% | ~ | 0.463 | overlap | - | - |
| e2e_chess | 534.5 | 534.8 | +0.06% | ~ | 0.690 | overlap | - | - |
| core/sieve+fib | 960.2 | 964.9 | +0.49% | ~ | 1.000 | overlap | - | - |
| core/kbench-mem | 479.3 | 435.4 | -9.16% | ~ | 0.056 | disjoint | - | - |
| core/kbench-fib | 501.5 | 483.8 | -3.53% | ~ | 0.548 | overlap | - | - |
| core/kbench-fp | 343.0 | 343.6 | +0.17% | ~ | 0.690 | overlap | - | - |
| core/kbench-sha | 685.9 | 690.9 | +0.73% | ~ | 1.000 | overlap | - | - |
| core/kbench-interp | 589.0 | 585.9 | -0.53% | ~ | 0.548 | overlap | - | - |

## Detailed Results: `wasmtime-winch`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 314.3 | 330.8 | +5.25% | **WIN** | 0.008 | disjoint | -3.0% | -1.7% |
| regex_nfa | 973.8 | 985.0 | +1.15% | ~ | 1.000 | overlap | +12.9% | -0.7% |
| utf8_base64 | 1203.2 | 1228.5 | +2.10% | **WIN** | 0.008 | disjoint | -20.4% | -27.3% |
| lz77_codec | 718.3 | 736.2 | +2.49% | ~ | 0.222 | overlap | +2.8% | +2.0% |
| huffman | 762.4 | 764.1 | +0.22% | ~ | 0.548 | disjoint | +1.6% | -0.4% |
| bwt_rle | 627.1 | 634.3 | +1.15% | ~ | 0.548 | overlap | +4.5% | +20.9% |
| chacha_poly | 1339.9 | 1391.8 | +3.87% | **WIN** | 0.032 | disjoint | +0.1% | +9.7% |
| blake2_sip | 1388.4 | 1439.5 | +3.68% | ~ | 0.056 | disjoint | -2.4% | -0.4% |
| bignum_rsa | 947.9 | 957.3 | +0.99% | ~ | 0.222 | overlap | -2.0% | -0.2% |
| sort_suite | 763.7 | 752.7 | -1.44% | ~ | 0.841 | overlap | -2.5% | +1.0% |
| graph_dijkstra | 513.3 | 530.6 | +3.37% | ~ | 0.310 | overlap | -2.2% | -2.4% |
| rbtree_hash | 453.9 | 506.5 | +11.59% | **WIN** | 0.012 | disjoint | +2.2% | +10.4% |
| bytecode_vm | 351.9 | 382.5 | +8.70% | **WIN** | 0.032 | disjoint | +32.2% | +38.8% |
| bf_interp | 611.1 | 605.2 | -0.97% | ~ | 1.000 | overlap | +2.5% | -1.4% |
| lisp_eval | 324.5 | 345.0 | +6.32% | **WIN** | 0.008 | disjoint | +20.2% | +26.7% |
| fft_radix2 | 310.7 | 327.7 | +5.47% | ~ | 0.095 | disjoint | -15.7% | -20.7% |
| gemm_lu | 187.5 | 201.6 | +7.52% | **WIN** | 0.016 | disjoint | -6.7% | -9.6% |
| raytrace | 241.6 | 248.1 | +2.69% | ~ | 0.095 | disjoint | -6.3% | -2.0% |
| nbody_mandel | 208.7 | 216.7 | +3.83% | ~ | 0.222 | overlap | -1.2% | -1.5% |
| img_conv_simd | 988.1 | 989.7 | +0.16% | ~ | 0.402 | overlap | +1.6% | +1.7% |
| q8_matmul | 587.5 | 615.6 | +4.78% | ~ | 0.222 | disjoint | -2.5% | -0.6% |
| mem_scan_simd | 1024.9 | 1157.7 | +12.96% | **WIN** | 0.032 | disjoint | -10.2% | +1.9% |
| code_footprint | 464.3 | 512.8 | +10.45% | **WIN** | 0.008 | disjoint | -35.0% | -19.9% |
| page_straddle | 477.0 | 476.3 | -0.15% | ~ | 0.841 | overlap | -7.2% | +0.3% |
| smc_icache | 303.0 | 327.4 | +8.05% | ~ | 0.151 | disjoint | -1.7% | -2.2% |
| bitfield_w32_o0 | 679.4 | 931.9 | +37.17% | **WIN** | 0.008 | disjoint | -24.7% | -14.3% |
| bitfield_w32_o2 | 1492.9 | 1741.0 | +16.62% | **WIN** | 0.016 | disjoint | -12.8% | -4.7% |
| protocol_fsm | 413.7 | 456.7 | +10.39% | **WIN** | 0.008 | disjoint | -14.2% | -1.0% |
| cpp_stl_eh | 302.2 | 324.7 | +7.45% | **WIN** | 0.016 | disjoint | -8.3% | -8.0% |
| zig_std_vec | 402.1 | 444.3 | +10.49% | **WIN** | 0.016 | disjoint | -7.6% | +2.5% |
| e2e_sqlite | 277.7 | 281.0 | +1.19% | ~ | 0.008 | disjoint | -0.2% | +5.5% |
| e2e_quickjs | 302.8 | 311.3 | +2.81% | **WIN** | 0.008 | disjoint | -4.3% | -0.5% |
| e2e_zstd | 691.5 | 738.8 | +6.84% | **WIN** | 0.008 | disjoint | -2.1% | -1.6% |
| e2e_compiler_vm | 545.4 | 690.0 | +26.51% | **WIN** | 0.008 | disjoint | +17.1% | +14.4% |
| e2e_http_crypto_pipeline | 793.0 | 846.3 | +6.72% | **WIN** | 0.008 | disjoint | +2.3% | +1.8% |
| e2e_graphics_png | 642.1 | 642.4 | +0.05% | ~ | 0.690 | overlap | -4.1% | -3.7% |
| e2e_kv_engine | 680.2 | 722.7 | +6.25% | **WIN** | 0.008 | disjoint | +1.0% | -2.0% |
| e2e_transformer | 468.2 | 481.3 | +2.80% | **WIN** | 0.008 | disjoint | +5.5% | +6.1% |
| e2e_chess | 499.7 | 532.9 | +6.64% | **WIN** | 0.008 | disjoint | +4.3% | +2.8% |
| core/sieve+fib | 1302.4 | 1315.5 | +1.01% | ~ | 0.690 | overlap | +4.4% | +0.3% |
| core/kbench-mem | 1815.8 | 1762.6 | -2.93% | ~ | 0.675 | overlap | +8.0% | -1.3% |
| core/kbench-fib | 1277.8 | 1336.4 | +4.59% | ~ | 0.222 | disjoint | -4.4% | -1.6% |
| core/kbench-fp | 334.3 | 330.2 | -1.23% | ~ | 0.841 | overlap | +3.1% | -0.6% |
| core/kbench-sha | 2384.3 | 2395.6 | +0.47% | ~ | 0.421 | overlap | +6.3% | -0.7% |
| core/kbench-interp | 1206.7 | 1230.4 | +1.96% | ~ | 0.094 | disjoint | -0.7% | -0.5% |

## Detailed Results: `wasmtime-cranelift`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 474.7 | 474.4 | -0.06% | ~ | 1.000 | overlap | -0.1% | -0.6% |
| regex_nfa | 2301.4 | 2316.9 | +0.67% | ~ | 1.000 | overlap | -0.6% | -1.3% |
| utf8_base64 | 1914.0 | 1934.3 | +1.06% | ~ | 0.548 | overlap | -2.7% | +0.2% |
| lz77_codec | 1550.2 | 1543.3 | -0.45% | ~ | 1.000 | overlap | -1.1% | -0.4% |
| huffman | 1414.2 | 1380.8 | -2.36% | ~ | 0.421 | overlap | +0.5% | -0.4% |
| bwt_rle | 1269.3 | 1279.9 | +0.84% | ~ | 0.310 | overlap | -0.1% | -0.3% |
| chacha_poly | 2468.3 | 2461.0 | -0.30% | ~ | 1.000 | overlap | +4.0% | -0.1% |
| blake2_sip | 2752.2 | 2768.6 | +0.60% | ~ | 0.841 | overlap | -1.6% | -0.1% |
| bignum_rsa | 2736.1 | 2895.6 | +5.83% | ~ | 0.222 | disjoint | -4.3% | +0.3% |
| sort_suite | 1370.4 | 1352.1 | -1.34% | ~ | 0.841 | overlap | -0.5% | -0.6% |
| graph_dijkstra | 705.2 | 730.8 | +3.63% | ~ | 0.548 | overlap | -3.1% | -0.5% |
| rbtree_hash | 656.2 | 657.6 | +0.21% | ~ | 0.295 | disjoint | -0.6% | -0.2% |
| bytecode_vm | 739.5 | 726.8 | -1.72% | ~ | 0.032 | disjoint | -0.4% | -0.1% |
| bf_interp | 1332.1 | 1297.2 | -2.62% | ~ | 0.222 | overlap | +1.4% | -0.8% |
| lisp_eval | 861.2 | 833.7 | -3.19% | ~ | 0.346 | overlap | +1.9% | -1.0% |
| fft_radix2 | 1153.6 | 1165.6 | +1.04% | ~ | 0.151 | overlap | -1.1% | -0.7% |
| gemm_lu | 486.7 | 500.8 | +2.90% | ~ | 0.690 | overlap | +1.6% | +0.2% |
| raytrace | 698.6 | 692.9 | -0.82% | ~ | 0.600 | overlap | -0.3% | -1.4% |
| nbody_mandel | 783.9 | 785.3 | +0.18% | ~ | 0.463 | overlap | +0.2% | -1.1% |
| img_conv_simd | 970.3 | 968.3 | -0.21% | ~ | 1.000 | overlap | -0.9% | -0.0% |
| q8_matmul | 487.1 | 530.4 | +8.89% | ~ | 0.095 | disjoint | -8.8% | -0.5% |
| mem_scan_simd | 2071.4 | 2493.6 | +20.38% | **WIN** | 0.032 | disjoint | -17.0% | -1.0% |
| code_footprint | 589.0 | 611.3 | +3.79% | **WIN** | 0.016 | disjoint | -3.2% | -0.4% |
| page_straddle | 969.5 | 1023.1 | +5.53% | **WIN** | 0.008 | disjoint | -10.4% | -0.5% |
| smc_icache | 578.2 | 604.0 | +4.46% | ~ | 0.095 | disjoint | -8.5% | -1.6% |
| bitfield_w32_o0 | 1667.1 | 1897.5 | +13.82% | **WIN** | 0.032 | disjoint | -15.1% | -1.3% |
| bitfield_w32_o2 | 1463.2 | 1815.5 | +24.08% | **WIN** | 0.008 | disjoint | -15.5% | -2.6% |
| protocol_fsm | 938.9 | 927.0 | -1.27% | ~ | 1.000 | overlap | -0.2% | -0.3% |
| cpp_stl_eh | 365.0 | 395.3 | +8.30% | **WIN** | 0.012 | disjoint | -7.9% | -1.3% |
| zig_std_vec | 449.4 | 501.0 | +11.48% | **WIN** | 0.008 | disjoint | -10.2% | +0.1% |
| e2e_sqlite | 412.0 | 413.3 | +0.32% | ~ | 0.841 | overlap | -1.3% | -0.8% |
| e2e_quickjs | 460.8 | 460.2 | -0.13% | ~ | 0.690 | overlap | -0.8% | -0.8% |
| e2e_zstd | 970.2 | 978.4 | +0.85% | ~ | 1.000 | overlap | +2.6% | -1.3% |
| e2e_compiler_vm | 1266.4 | 1228.9 | -2.96% | ~ | 0.421 | disjoint | +2.4% | -0.8% |
| e2e_http_crypto_pipeline | 1634.6 | 1641.7 | +0.43% | ~ | 0.421 | disjoint | -1.7% | -0.4% |
| e2e_graphics_png | 1452.2 | 1454.8 | +0.18% | ~ | 0.841 | overlap | -0.6% | -0.7% |
| e2e_kv_engine | 1422.5 | 1426.2 | +0.26% | ~ | 0.690 | overlap | -0.1% | -0.5% |
| e2e_transformer | 878.1 | 870.1 | -0.91% | ~ | 0.295 | overlap | +1.9% | -0.9% |
| e2e_chess | 1368.6 | 1400.7 | +2.35% | ~ | 0.548 | overlap | +0.1% | -4.5% |
| core/sieve+fib | 3145.4 | 3167.3 | +0.70% | ~ | 0.421 | overlap | -2.3% | +0.4% |
| core/kbench-mem | 4362.5 | 4396.5 | +0.78% | ~ | 0.310 | overlap | -1.5% | -0.9% |
| core/kbench-fib | 2612.6 | 2629.2 | +0.64% | ~ | 0.548 | overlap | -2.6% | -1.2% |
| core/kbench-fp | 1185.2 | 1175.4 | -0.83% | ~ | 0.548 | overlap | -0.1% | -0.8% |
| core/kbench-sha | 5362.2 | 5387.0 | +0.46% | ~ | 0.841 | overlap | -0.9% | -0.6% |
| core/kbench-interp | 3517.0 | 3497.7 | -0.55% | ~ | 1.000 | overlap | +2.9% | -0.4% |

## Detailed Results: `wasmtime-aot-cold`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 473.2 | 478.5 | +1.12% | ~ | 0.690 | overlap | -1.7% | -0.6% |
| regex_nfa | 2222.4 | 2272.1 | +2.24% | ~ | 0.690 | overlap | -1.6% | -1.3% |
| utf8_base64 | 1909.1 | 1940.2 | +1.63% | ~ | 1.000 | overlap | -3.0% | +0.2% |
| lz77_codec | 1557.8 | 1593.3 | +2.28% | ~ | 0.310 | disjoint | -2.9% | -0.4% |
| huffman | 1380.0 | 1421.7 | +3.02% | ~ | 0.222 | disjoint | -4.1% | -0.4% |
| bwt_rle | 1241.3 | 1232.4 | -0.72% | ~ | 0.841 | overlap | -1.5% | -0.3% |
| chacha_poly | 2464.1 | 2453.9 | -0.41% | ~ | 0.841 | overlap | +0.8% | -0.1% |
| blake2_sip | 2766.7 | 2762.1 | -0.17% | ~ | 1.000 | overlap | -0.8% | -0.1% |
| bignum_rsa | 2700.6 | 2829.3 | +4.77% | **WIN** | 0.008 | disjoint | -2.2% | +0.3% |
| sort_suite | 1346.0 | 1332.7 | -0.99% | ~ | 0.841 | overlap | -0.4% | -0.6% |
| graph_dijkstra | 726.7 | 716.5 | -1.40% | ~ | 0.548 | overlap | +2.9% | -0.5% |
| rbtree_hash | 658.8 | 659.8 | +0.15% | ~ | 0.548 | overlap | -0.7% | -0.2% |
| bytecode_vm | 718.7 | 730.2 | +1.60% | ~ | 0.310 | overlap | -1.2% | -0.1% |
| bf_interp | 1331.4 | 1320.0 | -0.86% | ~ | 0.690 | overlap | -1.4% | -0.8% |
| lisp_eval | 848.1 | 825.1 | -2.71% | ~ | 0.222 | disjoint | +1.6% | -1.0% |
| fft_radix2 | 1102.7 | 1152.6 | +4.53% | **WIN** | 0.016 | disjoint | -4.6% | -0.7% |
| gemm_lu | 490.0 | 507.0 | +3.47% | **WIN** | 0.016 | disjoint | -1.2% | +0.2% |
| raytrace | 699.8 | 693.3 | -0.93% | ~ | 1.000 | overlap | -0.5% | -1.4% |
| nbody_mandel | 758.5 | 764.1 | +0.74% | ~ | 0.841 | overlap | -1.6% | -1.1% |
| img_conv_simd | 963.1 | 971.1 | +0.83% | ~ | 0.222 | disjoint | -1.7% | -0.0% |
| q8_matmul | 533.7 | 542.0 | +1.56% | ~ | 0.310 | overlap | -3.1% | -0.5% |
| mem_scan_simd | 2032.7 | 2509.0 | +23.43% | **WIN** | 0.008 | disjoint | -21.3% | -1.0% |
| code_footprint | 568.8 | 626.4 | +10.13% | ~ | 0.421 | overlap | -12.7% | -0.4% |
| page_straddle | 1010.0 | 1031.0 | +2.08% | ~ | 0.151 | disjoint | -6.4% | -0.5% |
| smc_icache | 549.7 | 596.3 | +8.48% | ~ | 0.151 | disjoint | -7.0% | -1.6% |
| bitfield_w32_o0 | 1644.9 | 1853.6 | +12.69% | **WIN** | 0.008 | disjoint | -14.7% | -1.3% |
| bitfield_w32_o2 | 1607.8 | 1704.3 | +6.00% | ~ | 0.032 | disjoint | -5.3% | -2.6% |
| protocol_fsm | 913.2 | 924.3 | +1.22% | ~ | 0.008 | disjoint | -4.0% | -0.3% |
| cpp_stl_eh | 377.9 | 389.9 | +3.18% | ~ | 0.056 | disjoint | -4.1% | -1.3% |
| zig_std_vec | 454.3 | 505.8 | +11.34% | **WIN** | 0.008 | disjoint | -11.2% | +0.1% |
| e2e_sqlite | 411.8 | 407.9 | -0.95% | ~ | 0.094 | overlap | +1.2% | -0.8% |
| e2e_quickjs | 458.6 | 456.2 | -0.52% | ~ | 0.690 | overlap | -0.0% | -0.8% |
| e2e_zstd | 963.9 | 972.5 | +0.89% | ~ | 0.032 | disjoint | +2.0% | -1.3% |
| e2e_compiler_vm | 1259.2 | 1264.7 | +0.44% | ~ | 0.841 | overlap | -0.1% | -0.8% |
| e2e_http_crypto_pipeline | 1617.2 | 1618.8 | +0.10% | ~ | 1.000 | overlap | -0.8% | -0.4% |
| e2e_graphics_png | 1455.3 | 1436.3 | -1.31% | ~ | 0.056 | disjoint | -0.0% | -0.7% |
| e2e_kv_engine | 1478.6 | 1413.9 | -4.38% | ~ | 0.059 | disjoint | +4.1% | -0.5% |
| e2e_transformer | 881.6 | 884.0 | +0.27% | ~ | 1.000 | overlap | -0.4% | -0.9% |
| e2e_chess | 1338.9 | 1402.0 | +4.71% | ~ | 0.056 | disjoint | -3.1% | -4.5% |
| core/sieve+fib | 2994.6 | 3015.4 | +0.69% | ~ | 1.000 | overlap | -3.5% | +0.4% |
| core/kbench-mem | 4022.0 | 4071.5 | +1.23% | ~ | 0.548 | overlap | -2.7% | -0.9% |
| core/kbench-fib | 2646.5 | 2768.6 | +4.61% | ~ | 1.000 | overlap | -5.7% | -1.2% |
| core/kbench-fp | 1215.4 | 1192.0 | -1.93% | ~ | 0.222 | overlap | +2.4% | -0.8% |
| core/kbench-sha | 5436.7 | 5287.1 | -2.75% | **REG** | 0.008 | disjoint | +2.0% | -0.5% |
| core/kbench-interp | 3582.8 | 3456.7 | -3.52% | **REG** | 0.016 | disjoint | -0.5% | -0.4% |

## Detailed Results: `wasmtime-aot-warm`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 979.8 | 1036.5 | +5.79% | ~ | 0.310 | overlap | - | -0.6% |
| regex_nfa | 3407.2 | 3584.4 | +5.20% | ~ | 1.000 | overlap | - | -1.3% |
| utf8_base64 | 2700.2 | 2713.4 | +0.49% | ~ | 0.548 | overlap | - | +0.2% |
| lz77_codec | 2766.1 | 2850.9 | +3.07% | ~ | 0.222 | overlap | - | -0.4% |
| huffman | 2456.2 | 2451.7 | -0.18% | ~ | 0.690 | overlap | - | -0.4% |
| bwt_rle | 2170.9 | 2325.0 | +7.10% | ~ | 0.056 | disjoint | - | -0.3% |
| chacha_poly | 3575.9 | 3466.7 | -3.05% | ~ | 0.690 | overlap | - | -0.1% |
| blake2_sip | 4026.8 | 3985.9 | -1.02% | ~ | 1.000 | overlap | - | -0.1% |
| bignum_rsa | 3735.4 | 4175.1 | +11.77% | ~ | 0.151 | disjoint | - | +0.3% |
| sort_suite | 2064.3 | 2102.7 | +1.86% | ~ | 0.310 | overlap | - | -0.6% |
| graph_dijkstra | 1247.6 | 1306.1 | +4.69% | ~ | 0.151 | overlap | - | -0.5% |
| rbtree_hash | 1232.5 | 1246.4 | +1.13% | ~ | 0.310 | overlap | - | -0.2% |
| bytecode_vm | 1114.8 | 1116.8 | +0.18% | ~ | 0.548 | overlap | - | -0.1% |
| bf_interp | 2066.1 | 2067.8 | +0.08% | ~ | 0.841 | overlap | - | -0.8% |
| lisp_eval | 1309.1 | 1356.3 | +3.61% | ~ | 0.310 | disjoint | - | -1.0% |
| fft_radix2 | 1485.0 | 1514.0 | +1.95% | ~ | 0.095 | disjoint | - | -0.7% |
| gemm_lu | 790.5 | 833.4 | +5.43% | ~ | 0.151 | disjoint | - | +0.2% |
| raytrace | 1255.3 | 1249.0 | -0.50% | ~ | 0.548 | overlap | - | -1.4% |
| nbody_mandel | 1337.5 | 1344.6 | +0.53% | ~ | 0.548 | overlap | - | -1.1% |
| img_conv_simd | 1923.2 | 1876.8 | -2.41% | ~ | 0.841 | overlap | - | -0.0% |
| q8_matmul | 1553.2 | 1550.3 | -0.19% | ~ | 0.841 | overlap | - | -0.5% |
| mem_scan_simd | 2804.6 | 3115.7 | +11.09% | **WIN** | 0.032 | disjoint | - | -1.0% |
| code_footprint | 1060.4 | 1118.9 | +5.52% | ~ | 0.151 | disjoint | - | -0.4% |
| page_straddle | 1216.7 | 1237.8 | +1.73% | ~ | 0.151 | disjoint | - | -0.5% |
| smc_icache | 1134.2 | 1223.7 | +7.89% | ~ | 0.095 | disjoint | - | -1.6% |
| bitfield_w32_o0 | 2289.5 | 2552.0 | +11.47% | **WIN** | 0.008 | disjoint | - | -1.3% |
| bitfield_w32_o2 | 2533.7 | 2837.3 | +11.98% | **WIN** | 0.032 | disjoint | - | -2.6% |
| protocol_fsm | 1701.7 | 1625.6 | -4.47% | ~ | 0.310 | overlap | - | -0.3% |
| cpp_stl_eh | 820.5 | 842.5 | +2.68% | **WIN** | 0.008 | disjoint | - | -1.3% |
| zig_std_vec | 1056.5 | 1105.5 | +4.64% | ~ | 0.151 | disjoint | - | +0.1% |
| e2e_sqlite | 815.6 | 811.4 | -0.51% | ~ | 0.421 | overlap | - | -0.8% |
| e2e_quickjs | 904.7 | 904.2 | -0.06% | ~ | 1.000 | overlap | - | -0.8% |
| e2e_zstd | 2032.5 | 2113.1 | +3.97% | ~ | 0.016 | disjoint | - | -1.3% |
| e2e_compiler_vm | 2104.0 | 2123.1 | +0.91% | ~ | 0.690 | overlap | - | -0.8% |
| e2e_http_crypto_pipeline | 2703.7 | 2716.6 | +0.48% | ~ | 1.000 | overlap | - | -0.4% |
| e2e_graphics_png | 2557.1 | 2546.5 | -0.41% | ~ | 0.548 | overlap | - | -0.7% |
| e2e_kv_engine | 2218.4 | 2172.0 | -2.09% | ~ | 0.222 | overlap | - | -0.5% |
| e2e_transformer | 1384.0 | 1358.8 | -1.82% | ~ | 0.421 | disjoint | - | -0.9% |
| e2e_chess | 1751.1 | 1785.8 | +1.98% | **WIN** | 0.008 | disjoint | - | -4.5% |
| core/sieve+fib | 4119.7 | 4162.0 | +1.03% | ~ | 0.421 | overlap | - | +0.4% |
| core/kbench-mem | 5129.7 | 5196.4 | +1.30% | ~ | 0.173 | overlap | - | -0.9% |
| core/kbench-fib | 4230.9 | 4403.6 | +4.08% | ~ | 0.095 | disjoint | - | -1.2% |
| core/kbench-fp | 1826.8 | 1825.1 | -0.09% | ~ | 1.000 | overlap | - | -0.8% |
| core/kbench-sha | 7465.2 | 7423.1 | -0.56% | ~ | 0.690 | overlap | - | -0.5% |
| core/kbench-interp | 4162.1 | 3931.3 | -5.55% | ~ | 0.421 | overlap | - | -0.4% |

