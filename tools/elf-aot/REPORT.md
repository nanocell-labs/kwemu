# Phase 4 Track A: Offline Whole-Function AArch64 ELF -> Wasm AOT Report

- **Runtime**: 100% Stock Wasmtime `52.0.1` (`Engine::precompile_module` -> `.cwasm`, `OptLevel::Speed`)
- **Optimizer**: `wasm-opt version 134` (`-O3 --enable-simd --enable-multimemory --enable-tail-call`)
- **Validator**: `wasm-tools validate --features all` (100% PASS across all 40 emitted modules)

## 1. Whole-Binary Static Analysis (5 Real AArch64 ELFs)

| ELF | Discovery (sym/eh/bl) | Insns | BBs | Loops | Dead `NZCV` Bits | Fused/Dead Flag Ops | `regs.nzcv` Spill Elim | Native `BL` (`call`) | `RET` (`return`) | Tail (`return_call`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `e2e_sqlite.elf` (stripped) | 1584 (0/1511/73) | 234899 | 54269 | 2518 | **64.8%** | **95.4%** | **100.0%** | 8765/10267 (**85.4%**) | 1866 (100%) | 501 |
| `e2e_chess.elf` (stripped) | 62 (0/27/35) | 8435 | 1554 | 99 | **67.4%** | **83.4%** | **100.0%** | 191/197 (**97.0%**) | 116 (100%) | 5 |
| `json_parse.elf` | 108 (107/0/1) | 10463 | 2108 | 136 | **66.2%** | **80.8%** | **100.0%** | 426/434 (**98.2%**) | 170 (100%) | 15 |
| `fft_radix2.elf` | 84 (83/0/1) | 7576 | 1379 | 110 | **65.5%** | **79.5%** | **100.0%** | 192/198 (**97.0%**) | 152 (100%) | 10 |
| `mem_scan_simd.elf` | 80 (79/0/1) | 6516 | 1274 | 96 | **67.4%** | **78.0%** | **100.0%** | 191/197 (**97.0%**) | 131 (100%) | 10 |

## 2. Stock Wasmtime 52.0.1 Execution Benchmark (Ablation vs Bare-Metal M5 & v7 `aot-warm`)

| Lifted ELF Kernel | Bare-Metal M5 | `bb-emu` | `whole-fn` | `whole-fn-abi` | `whole-fn-hoist` | **`whole-fn-hoist+O3`** | **% of M5** | Speedup vs `bb-emu` | v7 `aot-warm` (% M5) | Projected vs v7 | Fault Safe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `fft_radix2 :: fft` | 1.07 ms | 4.75 ms | 3.77 ms | 3.07 ms | 2.43 ms | **2.20 ms** | **48.8%** | **2.16×** | 26.7% | **1.83×** | EXACT |
| `mem_scan_simd :: simd_memcmp` | 10.40 ms | 402.70 ms | 200.74 ms | 164.24 ms | 12.97 ms | **40.63 ms** | **25.6%** | **9.91×** | 15.0% | **1.71×** | EXACT |
| `json_parse :: hash_ast+strlen` | 54.17 ms | 752.30 ms | 278.31 ms | 107.40 ms | 128.51 ms | **169.61 ms** | **31.9%** | **4.44×** | 6.5% | **4.91×** | EXACT |
| `e2e_chess :: bishop_att (.eh_frame)` | 7.57 ms | 296.12 ms | 58.55 ms | 57.48 ms | 65.47 ms | **56.01 ms** | **13.5%** | **5.29×** | 28.9% | **0.47×** | EXACT |
| `e2e_sqlite :: splitmix_prng (.eh_frame)` | 120.81 ms | 255.35 ms | 73.67 ms | 64.53 ms | 28.92 ms | **40.05 ms** | **301.6%** | **6.38×** | 14.1% | **21.39×** | EXACT |

## 3. Wasm & `.cwasm` Code Size + Precompile Latency

| Lifted ELF Kernel | `bb-emu` Wasm | `whole-fn-hoist` Raw | `whole-fn-hoist+O3` | Size Reduction | `.cwasm` Size | Precompile (ms) | Warm Deser (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fft_radix2 :: fft` | 7514 B | 5996 B | **5243 B** | **-30.2%** | 50640 B | 6.98 | 0.197 |
| `mem_scan_simd :: simd_memcmp` | 7177 B | 3113 B | **2442 B** | **-66.0%** | 50536 B | 4.38 | 0.201 |
| `json_parse :: hash_ast+strlen` | 10922 B | 4588 B | **3728 B** | **-65.9%** | 50840 B | 6.97 | 0.191 |
| `e2e_chess :: bishop_att (.eh_frame)` | 11609 B | 3276 B | **1511 B** | **-87.0%** | 50496 B | 2.55 | 0.156 |
| `e2e_sqlite :: splitmix_prng (.eh_frame)` | 1704 B | 1100 B | **715 B** | **-58.0%** | 50536 B | 2.19 | 0.167 |
