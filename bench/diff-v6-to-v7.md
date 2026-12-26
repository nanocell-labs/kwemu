# Benchmark A/B Comparison

- **Baseline**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v6.json` (0a57335a28f5, 2026-12-25T23:10:17.338Z)
- **Candidate**: `/Users/bigorangeqwq/projects/nanocell-labs/kwemu/bench/v7.json` (0523a4cf70f2, 2026-12-26T00:27:56.338Z)
- **Significance criteria**: Mann-Whitney U `p <= 0.05` (or disjoint IQRs) AND `|delta| >= max(1.5%, 1.5 * max(CV%))`

## Backend Summary

| Backend | Geomean Speedup | Geomean Delta | WIN | REG | Noise (~) | Compile Time Delta | JIT Bytes Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native` | **0.999x** | **-0.08%** | 0 | 0 | 45 | - | - |
| `wasmtime-winch` | **1.009x** | **+0.86%** | 3 | 2 | 40 | -0.79% | -0.54% |
| `wasmtime-cranelift` | **1.014x** | **+1.39%** | 5 | 1 | 39 | -1.52% | -0.93% |
| `wasmtime-aot-cold` | **1.009x** | **+0.88%** | 6 | 1 | 38 | -0.93% | -0.93% |
| `wasmtime-aot-warm` | **1.010x** | **+1.05%** | 3 | 0 | 42 | - | -0.93% |

## Detailed Results: `native`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 640.3 | 647.2 | +1.08% | ~ | 0.222 | overlap | - | - |
| regex_nfa | 867.5 | 848.5 | -2.19% | ~ | 0.151 | overlap | - | - |
| utf8_base64 | 741.6 | 744.5 | +0.39% | ~ | 0.690 | overlap | - | - |
| lz77_codec | 714.1 | 715.2 | +0.15% | ~ | 0.690 | overlap | - | - |
| huffman | 694.9 | 692.3 | -0.37% | ~ | 1.000 | overlap | - | - |
| bwt_rle | 677.6 | 658.8 | -2.77% | ~ | 1.000 | overlap | - | - |
| chacha_poly | 666.0 | 659.4 | -0.99% | ~ | 0.421 | overlap | - | - |
| blake2_sip | 686.5 | 690.1 | +0.52% | ~ | 0.841 | overlap | - | - |
| bignum_rsa | 660.5 | 674.5 | +2.12% | ~ | 1.000 | overlap | - | - |
| sort_suite | 694.2 | 698.3 | +0.59% | ~ | 0.690 | overlap | - | - |
| graph_dijkstra | 618.6 | 612.9 | -0.92% | ~ | 1.000 | overlap | - | - |
| rbtree_hash | 631.5 | 642.6 | +1.76% | ~ | 0.753 | overlap | - | - |
| bytecode_vm | 464.3 | 468.9 | +0.99% | ~ | 0.421 | overlap | - | - |
| bf_interp | 750.8 | 752.4 | +0.21% | ~ | 0.421 | overlap | - | - |
| lisp_eval | 611.4 | 603.3 | -1.32% | ~ | 0.753 | overlap | - | - |
| fft_radix2 | 176.4 | 175.8 | -0.34% | ~ | 1.000 | overlap | - | - |
| gemm_lu | 134.0 | 134.9 | +0.67% | ~ | 0.841 | overlap | - | - |
| raytrace | 148.6 | 147.4 | -0.81% | ~ | 0.841 | overlap | - | - |
| nbody_mandel | 160.5 | 166.1 | +3.49% | ~ | 0.095 | disjoint | - | - |
| img_conv_simd | 338.2 | 343.6 | +1.60% | ~ | 0.690 | overlap | - | - |
| q8_matmul | 140.5 | 139.4 | -0.78% | ~ | 0.841 | overlap | - | - |
| mem_scan_simd | 519.1 | 493.9 | -4.85% | ~ | 0.530 | disjoint | - | - |
| code_footprint | 496.8 | 506.8 | +2.01% | ~ | 0.690 | overlap | - | - |
| page_straddle | 638.2 | 651.1 | +2.02% | ~ | 0.151 | overlap | - | - |
| smc_icache | 683.3 | 679.7 | -0.53% | ~ | 0.548 | overlap | - | - |
| bitfield_w32_o0 | 658.0 | 631.5 | -4.03% | ~ | 0.222 | overlap | - | - |
| bitfield_w32_o2 | 741.3 | 724.1 | -2.32% | ~ | 0.056 | disjoint | - | - |
| protocol_fsm | 665.8 | 671.0 | +0.78% | ~ | 0.841 | overlap | - | - |
| cpp_stl_eh | 549.6 | 546.0 | -0.66% | ~ | 0.421 | overlap | - | - |
| zig_std_vec | 609.8 | 611.6 | +0.30% | ~ | 0.841 | overlap | - | - |
| e2e_sqlite | 552.5 | 560.2 | +1.39% | ~ | 0.421 | overlap | - | - |
| e2e_quickjs | 502.3 | 503.9 | +0.32% | ~ | 0.075 | disjoint | - | - |
| e2e_zstd | 751.7 | 757.1 | +0.72% | ~ | 0.548 | overlap | - | - |
| e2e_compiler_vm | 649.1 | 651.7 | +0.40% | ~ | 0.841 | overlap | - | - |
| e2e_http_crypto_pipeline | 775.7 | 777.2 | +0.19% | ~ | 0.841 | overlap | - | - |
| e2e_graphics_png | 282.6 | 288.3 | +2.02% | ~ | 0.690 | overlap | - | - |
| e2e_kv_engine | 759.9 | 755.3 | -0.61% | ~ | 0.056 | disjoint | - | - |
| e2e_transformer | 167.4 | 167.3 | -0.06% | ~ | 0.841 | overlap | - | - |
| e2e_chess | 606.2 | 607.3 | +0.18% | ~ | 0.151 | disjoint | - | - |
| core/sieve+fib | 959.8 | 960.3 | +0.05% | ~ | 1.000 | overlap | - | - |
| core/kbench-mem | 988.6 | 973.1 | -1.57% | ~ | 0.310 | overlap | - | - |
| core/kbench-fib | 731.0 | 703.2 | -3.80% | ~ | 1.000 | overlap | - | - |
| core/kbench-fp | 341.7 | 351.6 | +2.90% | ~ | 1.000 | overlap | - | - |
| core/kbench-sha | 887.0 | 886.3 | -0.08% | ~ | 0.690 | overlap | - | - |
| core/kbench-interp | 574.0 | 569.4 | -0.80% | ~ | 0.548 | overlap | - | - |

## Detailed Results: `wasmtime-winch`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 349.6 | 343.4 | -1.77% | ~ | 0.222 | overlap | +0.6% | -1.2% |
| regex_nfa | 1030.3 | 1024.1 | -0.60% | ~ | 0.841 | overlap | -1.6% | -2.4% |
| utf8_base64 | 1275.6 | 1319.3 | +3.43% | ~ | 0.548 | overlap | -1.9% | -0.6% |
| lz77_codec | 754.2 | 769.8 | +2.07% | ~ | 0.548 | overlap | -4.8% | -0.3% |
| huffman | 816.3 | 828.8 | +1.53% | ~ | 0.222 | overlap | -1.6% | -0.2% |
| bwt_rle | 692.6 | 681.2 | -1.65% | ~ | 0.222 | overlap | -2.0% | -0.1% |
| chacha_poly | 1464.2 | 1428.1 | -2.47% | ~ | 0.310 | disjoint | -1.5% | -0.8% |
| blake2_sip | 1462.5 | 1404.6 | -3.96% | **REG** | 0.008 | disjoint | +5.2% | -4.9% |
| bignum_rsa | 1002.6 | 1178.1 | +17.50% | **WIN** | 0.008 | disjoint | -0.5% | -2.8% |
| sort_suite | 827.7 | 817.1 | -1.28% | ~ | 0.690 | overlap | +0.3% | -0.0% |
| graph_dijkstra | 530.2 | 529.2 | -0.19% | ~ | 0.690 | overlap | -1.2% | +0.0% |
| rbtree_hash | 513.4 | 505.2 | -1.60% | ~ | 0.310 | disjoint | -1.1% | -0.9% |
| bytecode_vm | 390.2 | 381.7 | -2.18% | ~ | 0.310 | overlap | -4.0% | -3.9% |
| bf_interp | 644.1 | 708.9 | +10.06% | **WIN** | 0.008 | disjoint | +3.7% | +7.1% |
| lisp_eval | 346.9 | 355.5 | +2.48% | ~ | 0.421 | overlap | -0.9% | -1.1% |
| fft_radix2 | 366.4 | 347.6 | -5.13% | ~ | 0.222 | overlap | -0.4% | +0.3% |
| gemm_lu | 219.9 | 220.0 | +0.05% | ~ | 1.000 | overlap | +0.1% | -0.7% |
| raytrace | 257.6 | 258.9 | +0.50% | ~ | 1.000 | overlap | -0.9% | +5.9% |
| nbody_mandel | 249.4 | 243.1 | -2.53% | ~ | 0.421 | overlap | -1.4% | -0.8% |
| img_conv_simd | 1011.2 | 1014.4 | +0.32% | ~ | 0.421 | disjoint | -1.0% | -1.4% |
| q8_matmul | 616.0 | 620.7 | +0.76% | ~ | 0.421 | overlap | +1.6% | -0.1% |
| mem_scan_simd | 1303.7 | 1294.1 | -0.74% | ~ | 0.841 | overlap | -3.1% | -0.3% |
| code_footprint | 524.6 | 524.2 | -0.08% | ~ | 1.000 | overlap | -1.5% | -0.3% |
| page_straddle | 464.0 | 476.8 | +2.76% | ~ | 0.056 | disjoint | -4.9% | +0.0% |
| smc_icache | 321.4 | 328.4 | +2.18% | ~ | 0.402 | disjoint | -1.5% | -0.0% |
| bitfield_w32_o0 | 936.2 | 941.3 | +0.54% | ~ | 1.000 | overlap | -1.0% | -0.6% |
| bitfield_w32_o2 | 1619.7 | 1793.9 | +10.76% | ~ | 0.056 | disjoint | -13.3% | -10.7% |
| protocol_fsm | 458.3 | 464.4 | +1.33% | ~ | 0.310 | disjoint | -2.4% | -0.8% |
| cpp_stl_eh | 319.5 | 319.5 | +0.00% | ~ | 1.000 | overlap | -1.3% | -0.7% |
| zig_std_vec | 434.1 | 443.1 | +2.07% | ~ | 0.173 | overlap | -5.9% | -0.1% |
| e2e_sqlite | 287.7 | 288.8 | +0.38% | ~ | 0.548 | overlap | -0.5% | -0.8% |
| e2e_quickjs | 319.8 | 322.0 | +0.69% | ~ | 0.016 | disjoint | -1.6% | -0.4% |
| e2e_zstd | 760.7 | 761.8 | +0.14% | ~ | 1.000 | overlap | +0.7% | -0.8% |
| e2e_compiler_vm | 744.7 | 730.8 | -1.87% | **REG** | 0.032 | disjoint | +1.0% | -0.8% |
| e2e_http_crypto_pipeline | 868.5 | 844.4 | -2.77% | ~ | 0.222 | disjoint | +3.3% | -1.3% |
| e2e_graphics_png | 702.6 | 699.9 | -0.38% | ~ | 1.000 | overlap | +0.2% | -0.3% |
| e2e_kv_engine | 742.6 | 729.5 | -1.76% | ~ | 0.841 | overlap | +1.4% | -0.4% |
| e2e_transformer | 501.1 | 496.6 | -0.90% | ~ | 0.548 | overlap | +2.8% | -0.3% |
| e2e_chess | 556.5 | 560.5 | +0.72% | ~ | 0.008 | disjoint | -2.0% | -1.1% |
| core/sieve+fib | 1281.9 | 1321.8 | +3.11% | ~ | 0.310 | overlap | +3.7% | -0.4% |
| core/kbench-mem | 1715.9 | 1797.3 | +4.74% | ~ | 0.421 | overlap | +7.3% | -0.1% |
| core/kbench-fib | 1250.8 | 1276.9 | +2.09% | ~ | 0.421 | overlap | -7.4% | +0.0% |
| core/kbench-fp | 358.4 | 357.8 | -0.17% | ~ | 0.841 | overlap | +4.8% | +0.7% |
| core/kbench-sha | 2341.9 | 2336.6 | -0.23% | ~ | 0.310 | overlap | -5.9% | -7.2% |
| core/kbench-interp | 1236.5 | 1281.6 | +3.65% | **WIN** | 0.008 | disjoint | -3.5% | +0.3% |

## Detailed Results: `wasmtime-cranelift`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 539.1 | 536.5 | -0.48% | ~ | 0.690 | overlap | +0.1% | -1.3% |
| regex_nfa | 2395.8 | 2405.4 | +0.40% | ~ | 0.310 | disjoint | +0.3% | -2.4% |
| utf8_base64 | 2016.3 | 1946.6 | -3.46% | ~ | 0.095 | disjoint | +6.9% | -0.8% |
| lz77_codec | 1677.6 | 1687.4 | +0.58% | ~ | 0.222 | overlap | -0.6% | -0.4% |
| huffman | 1470.6 | 1481.7 | +0.75% | ~ | 0.917 | overlap | +1.5% | -0.4% |
| bwt_rle | 1347.0 | 1351.9 | +0.36% | ~ | 0.421 | overlap | -0.5% | -0.2% |
| chacha_poly | 2596.4 | 2482.6 | -4.38% | ~ | 0.548 | overlap | +5.0% | -0.1% |
| blake2_sip | 2773.8 | 2801.5 | +1.00% | ~ | 0.690 | overlap | -2.5% | -0.6% |
| bignum_rsa | 2910.6 | 2889.7 | -0.72% | ~ | 0.841 | overlap | +5.4% | -0.3% |
| sort_suite | 1362.2 | 1370.7 | +0.62% | ~ | 1.000 | overlap | +0.3% | -0.3% |
| graph_dijkstra | 783.5 | 781.7 | -0.23% | ~ | 0.690 | overlap | +1.8% | -0.0% |
| rbtree_hash | 683.5 | 685.5 | +0.29% | ~ | 0.421 | overlap | -1.2% | -0.9% |
| bytecode_vm | 806.2 | 815.1 | +1.10% | ~ | 0.421 | disjoint | -1.4% | -0.8% |
| bf_interp | 1453.4 | 1492.4 | +2.68% | **WIN** | 0.032 | disjoint | -5.3% | -6.6% |
| lisp_eval | 919.9 | 930.8 | +1.18% | ~ | 0.151 | overlap | -3.2% | -0.9% |
| fft_radix2 | 1550.9 | 1611.2 | +3.89% | ~ | 0.690 | overlap | -4.8% | -1.5% |
| gemm_lu | 685.7 | 619.9 | -9.60% | **REG** | 0.008 | disjoint | +17.9% | +3.3% |
| raytrace | 902.1 | 940.7 | +4.28% | **WIN** | 0.008 | disjoint | -8.8% | -0.6% |
| nbody_mandel | 910.8 | 964.8 | +5.93% | ~ | 0.095 | overlap | -9.5% | -2.0% |
| img_conv_simd | 1291.5 | 1271.7 | -1.53% | ~ | 0.690 | overlap | +2.4% | -0.1% |
| q8_matmul | 738.2 | 741.7 | +0.47% | ~ | 0.841 | overlap | -0.1% | -0.0% |
| mem_scan_simd | 3293.2 | 3284.3 | -0.27% | ~ | 0.548 | overlap | -1.8% | -0.0% |
| code_footprint | 660.9 | 673.7 | +1.94% | ~ | 0.421 | overlap | +0.7% | -0.3% |
| page_straddle | 1017.7 | 1051.6 | +3.33% | ~ | 0.310 | overlap | -5.0% | +0.0% |
| smc_icache | 662.0 | 656.4 | -0.85% | ~ | 0.917 | overlap | -3.9% | +0.0% |
| bitfield_w32_o0 | 1946.3 | 2001.5 | +2.84% | ~ | 0.008 | disjoint | -3.8% | -3.5% |
| bitfield_w32_o2 | 1623.2 | 1970.1 | +21.37% | **WIN** | 0.008 | disjoint | -20.2% | -9.9% |
| protocol_fsm | 959.0 | 977.9 | +1.97% | ~ | 0.690 | overlap | -0.6% | -0.8% |
| cpp_stl_eh | 454.5 | 463.3 | +1.94% | ~ | 0.310 | overlap | -1.5% | -1.0% |
| zig_std_vec | 500.1 | 534.4 | +6.86% | **WIN** | 0.008 | disjoint | -5.9% | -0.5% |
| e2e_sqlite | 433.4 | 437.5 | +0.95% | ~ | 0.095 | disjoint | -1.4% | -1.1% |
| e2e_quickjs | 483.4 | 490.1 | +1.39% | ~ | 0.548 | overlap | -1.6% | -0.8% |
| e2e_zstd | 996.3 | 984.5 | -1.18% | ~ | 0.310 | overlap | +1.7% | -0.7% |
| e2e_compiler_vm | 1394.4 | 1409.5 | +1.08% | ~ | 0.222 | overlap | -1.5% | -1.0% |
| e2e_http_crypto_pipeline | 1778.9 | 1811.9 | +1.86% | ~ | 0.310 | overlap | -1.0% | -0.9% |
| e2e_graphics_png | 1784.8 | 1798.3 | +0.76% | ~ | 0.841 | overlap | -2.0% | -1.9% |
| e2e_kv_engine | 1510.4 | 1509.6 | -0.05% | ~ | 1.000 | overlap | -0.4% | -0.5% |
| e2e_transformer | 1190.4 | 1201.3 | +0.92% | ~ | 1.000 | overlap | -1.5% | -1.6% |
| e2e_chess | 1488.3 | 1512.1 | +1.60% | ~ | 1.000 | overlap | -1.1% | +0.4% |
| core/sieve+fib | 3215.7 | 3206.1 | -0.30% | ~ | 0.690 | overlap | +0.5% | -0.3% |
| core/kbench-mem | 4001.5 | 3893.7 | -2.69% | ~ | 0.675 | overlap | -3.4% | -0.1% |
| core/kbench-fib | 2701.0 | 2762.6 | +2.28% | ~ | 0.548 | overlap | -2.5% | +0.0% |
| core/kbench-fp | 1416.7 | 1677.0 | +18.37% | **WIN** | 0.008 | disjoint | -38.4% | -2.8% |
| core/kbench-sha | 5561.9 | 5635.7 | +1.33% | ~ | 0.690 | overlap | -0.1% | -1.1% |
| core/kbench-interp | 3609.4 | 3554.6 | -1.52% | ~ | 0.421 | overlap | +2.2% | +0.3% |

## Detailed Results: `wasmtime-aot-cold`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 517.1 | 527.9 | +2.09% | ~ | 0.151 | disjoint | -1.3% | -1.3% |
| regex_nfa | 2368.3 | 2322.9 | -1.92% | ~ | 0.841 | overlap | +1.8% | -2.4% |
| utf8_base64 | 1947.3 | 2045.3 | +5.03% | ~ | 0.222 | overlap | -6.5% | -0.8% |
| lz77_codec | 1686.3 | 1694.7 | +0.50% | ~ | 0.841 | overlap | +0.7% | -0.4% |
| huffman | 1452.3 | 1464.5 | +0.84% | ~ | 0.690 | overlap | -0.2% | -0.4% |
| bwt_rle | 1325.7 | 1348.1 | +1.69% | ~ | 0.548 | overlap | -2.1% | -0.2% |
| chacha_poly | 2505.5 | 2401.5 | -4.15% | ~ | 0.151 | disjoint | +12.2% | -0.1% |
| blake2_sip | 2784.1 | 2651.2 | -4.77% | ~ | 0.095 | disjoint | +17.2% | -0.6% |
| bignum_rsa | 2886.3 | 2920.0 | +1.17% | ~ | 0.548 | overlap | -7.6% | -0.3% |
| sort_suite | 1404.7 | 1366.4 | -2.73% | ~ | 0.690 | overlap | +1.5% | -0.3% |
| graph_dijkstra | 771.7 | 734.8 | -4.78% | ~ | 0.095 | disjoint | +6.8% | -0.0% |
| rbtree_hash | 679.4 | 674.6 | -0.71% | ~ | 0.151 | overlap | -0.0% | -0.9% |
| bytecode_vm | 810.3 | 809.8 | -0.06% | ~ | 0.753 | overlap | -0.1% | -0.8% |
| bf_interp | 1437.3 | 1499.0 | +4.29% | ~ | 0.222 | overlap | -4.4% | -6.6% |
| lisp_eval | 937.2 | 928.7 | -0.91% | ~ | 1.000 | overlap | -2.2% | -0.9% |
| fft_radix2 | 1546.6 | 1604.5 | +3.74% | **WIN** | 0.008 | disjoint | -6.3% | -1.5% |
| gemm_lu | 679.5 | 609.4 | -10.32% | **REG** | 0.008 | disjoint | +19.1% | +3.3% |
| raytrace | 862.6 | 901.0 | +4.45% | **WIN** | 0.008 | disjoint | -10.3% | -0.6% |
| nbody_mandel | 919.6 | 950.7 | +3.38% | ~ | 0.548 | overlap | -6.5% | -2.0% |
| img_conv_simd | 1302.2 | 1296.8 | -0.41% | ~ | 0.841 | overlap | +0.4% | -0.1% |
| q8_matmul | 771.2 | 778.8 | +0.99% | ~ | 0.690 | overlap | -0.7% | -0.0% |
| mem_scan_simd | 3256.2 | 3099.3 | -4.82% | ~ | 0.841 | overlap | +3.0% | -0.0% |
| code_footprint | 680.6 | 664.3 | -2.39% | ~ | 0.151 | overlap | +1.8% | -0.3% |
| page_straddle | 1033.2 | 1032.0 | -0.12% | ~ | 0.841 | overlap | +1.3% | +0.0% |
| smc_icache | 636.8 | 628.6 | -1.29% | ~ | 1.000 | overlap | -1.4% | +0.0% |
| bitfield_w32_o0 | 1842.1 | 1970.0 | +6.94% | **WIN** | 0.008 | disjoint | -7.3% | -3.4% |
| bitfield_w32_o2 | 1689.6 | 1973.6 | +16.81% | **WIN** | 0.008 | disjoint | -16.6% | -9.9% |
| protocol_fsm | 1008.1 | 1026.6 | +1.84% | ~ | 0.600 | overlap | -2.8% | -0.8% |
| cpp_stl_eh | 465.4 | 463.2 | -0.47% | ~ | 0.548 | overlap | +0.4% | -1.0% |
| zig_std_vec | 510.2 | 542.5 | +6.33% | ~ | 0.151 | disjoint | -7.0% | -0.5% |
| e2e_sqlite | 430.3 | 434.7 | +1.02% | ~ | 0.222 | disjoint | -0.6% | -1.1% |
| e2e_quickjs | 486.2 | 483.2 | -0.62% | ~ | 0.293 | overlap | +0.8% | -0.8% |
| e2e_zstd | 968.9 | 995.0 | +2.69% | **WIN** | 0.008 | disjoint | -2.3% | -0.7% |
| e2e_compiler_vm | 1420.5 | 1428.5 | +0.56% | ~ | 0.222 | overlap | -1.9% | -1.0% |
| e2e_http_crypto_pipeline | 1807.8 | 1811.7 | +0.22% | ~ | 0.690 | overlap | +0.1% | -0.9% |
| e2e_graphics_png | 1721.6 | 1794.6 | +4.24% | ~ | 0.173 | disjoint | -5.7% | -1.9% |
| e2e_kv_engine | 1491.2 | 1475.3 | -1.07% | ~ | 1.000 | overlap | +1.4% | -0.5% |
| e2e_transformer | 1185.5 | 1198.7 | +1.11% | ~ | 0.095 | disjoint | -1.5% | -1.6% |
| e2e_chess | 1519.3 | 1503.4 | -1.05% | ~ | 0.548 | overlap | +0.5% | +0.4% |
| core/sieve+fib | 3127.9 | 3105.3 | -0.72% | ~ | 1.000 | overlap | -1.5% | -0.3% |
| core/kbench-mem | 3931.6 | 3996.7 | +1.66% | ~ | 0.421 | overlap | +1.3% | -0.1% |
| core/kbench-fib | 2578.0 | 2679.8 | +3.95% | ~ | 0.548 | overlap | -4.8% | +0.0% |
| core/kbench-fp | 1423.1 | 1647.6 | +15.78% | **WIN** | 0.008 | disjoint | -34.7% | -2.8% |
| core/kbench-sha | 5491.6 | 5581.0 | +1.63% | ~ | 0.690 | overlap | +0.7% | -1.1% |
| core/kbench-interp | 3686.1 | 3494.8 | -5.19% | ~ | 0.095 | disjoint | +0.8% | +0.3% |

## Detailed Results: `wasmtime-aot-warm`

| Benchmark | Before MIPS | After MIPS | Delta | Verdict | p-val | IQR | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: |
| json_parse | 1116.3 | 1106.9 | -0.84% | ~ | 0.548 | overlap | - | -1.3% |
| regex_nfa | 3509.8 | 3394.9 | -3.27% | ~ | 0.548 | overlap | - | -2.4% |
| utf8_base64 | 2806.3 | 2817.9 | +0.41% | ~ | 1.000 | overlap | - | -0.8% |
| lz77_codec | 2903.9 | 2902.2 | -0.06% | ~ | 1.000 | overlap | - | -0.4% |
| huffman | 2494.9 | 2509.6 | +0.59% | ~ | 0.690 | overlap | - | -0.4% |
| bwt_rle | 2339.2 | 2410.0 | +3.03% | ~ | 0.222 | overlap | - | -0.2% |
| chacha_poly | 3618.0 | 3671.5 | +1.48% | ~ | 0.841 | overlap | - | -0.1% |
| blake2_sip | 3968.2 | 3981.5 | +0.34% | ~ | 1.000 | overlap | - | -0.6% |
| bignum_rsa | 4079.9 | 4058.1 | -0.53% | ~ | 0.841 | overlap | - | -0.3% |
| sort_suite | 2093.1 | 2086.3 | -0.32% | ~ | 1.000 | overlap | - | -0.3% |
| graph_dijkstra | 1343.0 | 1340.5 | -0.19% | ~ | 0.690 | overlap | - | -0.0% |
| rbtree_hash | 1265.8 | 1265.7 | -0.01% | ~ | 0.690 | overlap | - | -0.9% |
| bytecode_vm | 1196.7 | 1190.2 | -0.54% | ~ | 0.548 | overlap | - | -0.8% |
| bf_interp | 2267.4 | 2342.3 | +3.30% | **WIN** | 0.016 | disjoint | - | -6.6% |
| lisp_eval | 1395.6 | 1388.0 | -0.54% | ~ | 0.548 | overlap | - | -0.9% |
| fft_radix2 | 2303.4 | 2384.6 | +3.53% | ~ | 0.222 | disjoint | - | -1.5% |
| gemm_lu | 1329.1 | 1297.6 | -2.37% | ~ | 0.310 | disjoint | - | +3.3% |
| raytrace | 1605.4 | 1701.3 | +5.97% | ~ | 0.151 | disjoint | - | -0.6% |
| nbody_mandel | 1807.4 | 1958.7 | +8.37% | ~ | 0.310 | overlap | - | -2.0% |
| img_conv_simd | 2955.2 | 2957.6 | +0.08% | ~ | 1.000 | overlap | - | -0.1% |
| q8_matmul | 2416.9 | 2422.1 | +0.22% | ~ | 0.548 | overlap | - | -0.0% |
| mem_scan_simd | 4448.1 | 4454.7 | +0.15% | ~ | 1.000 | overlap | - | -0.0% |
| code_footprint | 1110.3 | 1077.7 | -2.94% | ~ | 0.310 | disjoint | - | -0.3% |
| page_straddle | 1213.6 | 1247.6 | +2.80% | ~ | 0.151 | overlap | - | +0.0% |
| smc_icache | 1235.9 | 1274.4 | +3.12% | ~ | 0.841 | overlap | - | +0.0% |
| bitfield_w32_o0 | 2608.9 | 2670.7 | +2.37% | ~ | 1.000 | overlap | - | -3.4% |
| bitfield_w32_o2 | 2696.5 | 2961.6 | +9.83% | **WIN** | 0.032 | disjoint | - | -9.9% |
| protocol_fsm | 1756.9 | 1747.6 | -0.53% | ~ | 1.000 | overlap | - | -0.8% |
| cpp_stl_eh | 992.7 | 992.1 | -0.06% | ~ | 0.690 | overlap | - | -1.0% |
| zig_std_vec | 1245.4 | 1247.7 | +0.18% | ~ | 0.690 | overlap | - | -0.5% |
| e2e_sqlite | 849.3 | 858.2 | +1.05% | ~ | 0.421 | overlap | - | -1.1% |
| e2e_quickjs | 950.4 | 961.5 | +1.17% | ~ | 0.421 | overlap | - | -0.8% |
| e2e_zstd | 2196.6 | 2199.8 | +0.15% | ~ | 0.690 | overlap | - | -0.7% |
| e2e_compiler_vm | 2296.0 | 2287.1 | -0.39% | ~ | 0.690 | overlap | - | -1.0% |
| e2e_http_crypto_pipeline | 2914.1 | 3004.5 | +3.10% | ~ | 0.421 | overlap | - | -0.9% |
| e2e_graphics_png | 3020.2 | 3019.6 | -0.02% | ~ | 0.841 | overlap | - | -1.9% |
| e2e_kv_engine | 2302.8 | 2293.4 | -0.41% | ~ | 0.310 | overlap | - | -0.5% |
| e2e_transformer | 2270.4 | 2287.5 | +0.75% | ~ | 0.548 | overlap | - | -1.6% |
| e2e_chess | 1987.6 | 1975.5 | -0.61% | ~ | 0.841 | overlap | - | +0.4% |
| core/sieve+fib | 4235.5 | 4205.0 | -0.72% | ~ | 0.841 | overlap | - | -0.3% |
| core/kbench-mem | 4879.7 | 4957.2 | +1.59% | ~ | 0.548 | overlap | - | -0.1% |
| core/kbench-fib | 4132.0 | 4127.7 | -0.10% | ~ | 0.841 | overlap | - | +0.0% |
| core/kbench-fp | 2274.9 | 2331.5 | +2.49% | ~ | 0.222 | disjoint | - | -2.8% |
| core/kbench-sha | 7218.3 | 7674.1 | +6.31% | **WIN** | 0.032 | disjoint | - | -1.1% |
| core/kbench-interp | 4141.7 | 4166.8 | +0.61% | ~ | 0.421 | disjoint | - | +0.3% |

