# Differential Verification Matrix

- **Timestamp**: 2026-12-26T05:50:23.942Z
- **CPU**: Apple M5 (arm64)
- **Cases**: 52 | **Backends**: native, wasmtime-winch, wasmtime-cranelift, wasmtime-aot-cold, wasmtime-aot-warm
- **Wasmtime flags**: `--no-hw-mmu`
- **Result**: 260/260 checks PASSED (0 failed)

| Testcase | instret | native | wasmtime-winch | wasmtime-cranelift | wasmtime-aot-cold | wasmtime-aot-warm |
| --- | ---: | :---: | :---: | :---: | :---: | :---: |
| json_parse | 10.04M | PASS | PASS | PASS | PASS | PASS (21/21 hit) |
| regex_nfa | 15.75M | PASS | PASS | PASS | PASS | PASS (5/5 hit) |
| utf8_base64 | 12.30M | PASS | PASS | PASS | PASS | PASS (8/8 hit) |
| lz77_codec | 7.13M | PASS | PASS | PASS | PASS | PASS (12/12 hit) |
| huffman | 19.90M | PASS | PASS | PASS | PASS | PASS (17/17 hit) |
| bwt_rle | 9.72M | PASS | PASS | PASS | PASS | PASS (15/15 hit) |
| chacha_poly | 14.87M | PASS | PASS | PASS | PASS | PASS (7/7 hit) |
| blake2_sip | 12.45M | PASS | PASS | PASS | PASS | PASS (7/7 hit) |
| bignum_rsa | 8.17M | PASS | PASS | PASS | PASS | PASS (3/3 hit) |
| sort_suite | 25.71M | PASS | PASS | PASS | PASS | PASS (27/27 hit) |
| graph_dijkstra | 11.52M | PASS | PASS | PASS | PASS | PASS (19/19 hit) |
| rbtree_hash | 14.56M | PASS | PASS | PASS | PASS | PASS (13/13 hit) |
| bytecode_vm | 6.45M | PASS | PASS | PASS | PASS | PASS (6/6 hit) |
| bf_interp | 15.96M | PASS | PASS | PASS | PASS | PASS (6/6 hit) |
| lisp_eval | 14.41M | PASS | PASS | PASS | PASS | PASS (11/11 hit) |
| fft_radix2 | 7.92M | PASS | PASS | PASS | PASS | PASS (11/11 hit) |
| gemm_lu | 2.28M | PASS | PASS | PASS | PASS | PASS (16/16 hit) |
| raytrace | 3.54M | PASS | PASS | PASS | PASS | PASS (7/7 hit) |
| nbody_mandel | 4.13M | PASS | PASS | PASS | PASS | PASS (15/15 hit) |
| img_conv_simd | 5.31M | PASS | PASS | PASS | PASS | PASS (16/16 hit) |
| q8_matmul | 3.48M | PASS | PASS | PASS | PASS | PASS (8/8 hit) |
| mem_scan_simd | 7.91M | PASS | PASS | PASS | PASS | PASS (15/15 hit) |
| code_footprint | 1.79M | PASS | PASS | PASS | PASS | PASS (1/1 hit) |
| page_straddle | 13.55M | PASS | PASS | PASS | PASS | PASS (4/4 hit) |
| smc_icache | 2.83M | PASS | PASS | PASS | PASS | PASS (11/11 hit) |
| bitfield_w32_o0 | 7.08M | PASS | PASS | PASS | PASS | PASS (3/3 hit) |
| bitfield_w32_o2 | 1.37M | PASS | PASS | PASS | PASS | PASS |
| protocol_fsm | 11.51M | PASS | PASS | PASS | PASS | PASS (14/14 hit) |
| cpp_stl_eh | 2.02M | PASS | PASS | PASS | PASS | PASS (2/2 hit) |
| zig_std_vec | 4.28M | PASS | PASS | PASS | PASS | PASS (6/6 hit) |
| e2e_sqlite | 60.01M | PASS | PASS | PASS | PASS | PASS (78/78 hit) |
| e2e_quickjs | 102.55M | PASS | PASS | PASS | PASS | PASS (93/93 hit) |
| e2e_zstd | 74.20M | PASS | PASS | PASS | PASS | PASS (39/39 hit) |
| e2e_compiler_vm | 27.08M | PASS | PASS | PASS | PASS | PASS (10/10 hit) |
| e2e_http_crypto_pipeline | 33.56M | PASS | PASS | PASS | PASS | PASS (29/29 hit) |
| e2e_graphics_png | 7.44M | PASS | PASS | PASS | PASS | PASS (14/14 hit) |
| e2e_kv_engine | 41.67M | PASS | PASS | PASS | PASS | PASS (28/28 hit) |
| e2e_transformer | 87.24M | PASS | PASS | PASS | PASS | PASS (65/65 hit) |
| e2e_chess | 62.50M | PASS | PASS | PASS | PASS | PASS (31/31 hit) |
| core/hello | 0.01M | PASS | PASS | PASS | PASS | PASS |
| core/inttest | 1.95M | PASS | PASS | PASS | PASS | PASS |
| core/simdmovetest | 8.20M | PASS | PASS | PASS | PASS | PASS (2/2 hit) |
| core/cryptotest | 0.51M | PASS | PASS | PASS | PASS | PASS |
| core/atomictest | 0.31M | PASS | PASS | PASS | PASS | PASS |
| core/lsetest | 74.11M | PASS | PASS | PASS | PASS | PASS (23/23 hit) |
| core/simdtest | 41.48M | PASS | PASS | PASS | PASS | PASS (102/102 hit) |
| core/fptest | 128.51M | PASS | PASS | PASS | PASS | PASS (40/40 hit) |
| core/simdfptest | 22.09M | PASS | PASS | PASS | PASS | PASS (61/61 hit) |
| core/dottest | 15.06M | PASS | PASS | PASS | PASS | PASS (9/9 hit) |
| core/fp16test | 54.38M | PASS | PASS | PASS | PASS | PASS (159/159 hit) |
| core/bench | 6.19M | PASS | PASS | PASS | PASS | PASS (3/3 hit) |
| core/kbench | 43.80M | PASS | PASS | PASS | PASS | PASS (1/1 hit) |

