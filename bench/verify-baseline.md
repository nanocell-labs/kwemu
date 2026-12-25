# Differential Verification Matrix

- **Timestamp**: 2026-12-25T18:22:52.896Z
- **CPU**: Apple M5 (arm64)
- **Cases**: 52 | **Backends**: native, lockstep, node-v8, wasmtime-winch, wasmtime-cranelift, wasmtime-aot-cold, wasmtime-aot-warm
- **Result**: 364/364 checks PASSED (0 failed)

| Testcase | instret | native | lockstep | node-v8 | wasmtime-winch | wasmtime-cranelift | wasmtime-aot-cold | wasmtime-aot-warm |
| --- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| json_parse | 10.04M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (16/16 hit) |
| regex_nfa | 15.75M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (4/4 hit) |
| utf8_base64 | 12.30M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (8/8 hit) |
| lz77_codec | 7.13M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (12/12 hit) |
| huffman | 19.90M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (16/16 hit) |
| bwt_rle | 9.72M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (14/14 hit) |
| chacha_poly | 14.87M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (6/6 hit) |
| blake2_sip | 12.45M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (7/7 hit) |
| bignum_rsa | 8.17M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (3/3 hit) |
| sort_suite | 25.71M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (25/25 hit) |
| graph_dijkstra | 11.52M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (16/16 hit) |
| rbtree_hash | 14.56M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (14/14 hit) |
| bytecode_vm | 6.45M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (5/5 hit) |
| bf_interp | 15.96M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (6/6 hit) |
| lisp_eval | 14.41M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (11/11 hit) |
| fft_radix2 | 7.92M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (9/9 hit) |
| gemm_lu | 2.28M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (7/7 hit) |
| raytrace | 3.54M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (4/4 hit) |
| nbody_mandel | 4.13M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (3/3 hit) |
| img_conv_simd | 5.31M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (11/11 hit) |
| q8_matmul | 3.48M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (5/5 hit) |
| mem_scan_simd | 7.91M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (5/5 hit) |
| code_footprint | 1.79M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (1/1 hit) |
| page_straddle | 13.55M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (4/4 hit) |
| smc_icache | 2.83M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (11/11 hit) |
| bitfield_w32_o0 | 7.08M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (3/3 hit) |
| bitfield_w32_o2 | 1.37M | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| protocol_fsm | 11.51M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (11/11 hit) |
| cpp_stl_eh | 2.02M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (1/1 hit) |
| zig_std_vec | 4.28M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (5/5 hit) |
| e2e_sqlite | 60.01M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (69/69 hit) |
| e2e_quickjs | 102.55M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (82/82 hit) |
| e2e_zstd | 74.20M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (37/37 hit) |
| e2e_compiler_vm | 27.08M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (10/10 hit) |
| e2e_http_crypto_pipeline | 33.56M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (28/28 hit) |
| e2e_graphics_png | 7.44M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (13/13 hit) |
| e2e_kv_engine | 41.67M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (26/26 hit) |
| e2e_transformer | 87.24M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (48/48 hit) |
| e2e_chess | 62.50M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (30/30 hit) |
| core/hello | 0.01M | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| core/inttest | 1.95M | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| core/simdmovetest | 8.20M | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| core/cryptotest | 0.51M | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| core/atomictest | 0.31M | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| core/lsetest | 74.11M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (16/16 hit) |
| core/simdtest | 41.48M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (38/38 hit) |
| core/fptest | 128.51M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (46/46 hit) |
| core/simdfptest | 22.09M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (25/25 hit) |
| core/dottest | 15.06M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (6/6 hit) |
| core/fp16test | 54.38M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (45/45 hit) |
| core/bench | 6.19M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (3/3 hit) |
| core/kbench | 43.80M | PASS | PASS | PASS | PASS | PASS | PASS | PASS (1/1 hit) |

