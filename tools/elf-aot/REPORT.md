# Wave 18 Whole-ELF AArch64 -> Wasm AOT Benchmark & Parity Report

- **Timestamp**: 2026-12-26T16:50:49.950Z
- **Runtime**: 100% stock `crates.io` `wasmtime = "52.0.1"` (`Engine::precompile_module` -> `.cwasm`, `OptLevel::Speed`, `compiler_inlining(Inlining::Yes)`, `table_lazy_init(false)`, spectre mitigations off, `sign_return_address=false` on aarch64, `native_unwind_info(false)` non-Windows, `generate_address_map(false)`, `wasm_backtrace_max_frames(None)`, `wasm_compact_imports(true)`, `wasm_custom_page_sizes(true)`, `wasm_function_references(true)`, `wasm_exceptions(true)`, `wasm_branch_hinting(true)`, `memory_may_move(false)`, `memory_init_cow(true)`, `relaxed_simd_deterministic(false)`, 4 GiB static reservation + 2 GiB guard + OS `mprotect`, ZERO Wasmtime fork)
- **Wave 18 Upgrades**: Stock Wasmtime 52.0.1 free wins, Kahn Exact Loop-Contiguous Topological Stackifier (stackifying 99% of reducible multi-BB functions!), Dominator-Based Cold / Compact-Signature Region Outlining (`table $coldTbl` non-re-inlineable helpers), Closed-World Interprocedural Field-Sensitive Per-Slot Escape Analysis SROA (9×–24× more promoted scalar/FP stack slots + exact `x29` frame-pointer tracking!), and PGO Monomorphic/Bimorphic `BLR` Devirtualization (`--profile-blr` / `--blr-profile` direct-call PIC guards unlocking Cranelift cross-function inlining!)
- **Manifest Schema**: v2 (`is_pie`, `load_vaddr`, `entry_vaddr`, `func_table`, `g_elf_base`, `g_seg_valid`)
- **Optimizer**: `wasm-opt version 134` (`-O3 --flexible-inline-max-function-size=120`) | **Validator**: `wasm-tools validate --features all` (100% PASS)
- **Baselines**: Bare-Metal Apple M5 & `kwemu` v10 `wasmtime-aot-warm` (`bench/bare-metal-m5-v10.md`), Wave 16 `tools/elf-aot` (`#486`), and v1 `tools/elf-aot`

## 1. Whole-Program End-to-End Execution (`_start` -> `exit_group(0)`)

| Benchmark | Minsns | Bare-Metal M5 | Wave 16 `elf-aot` (% M5) | **Wave 18 Wasm3-AOT (ms)** | **CV%** | **MIPS** | **% of M5** | **vs W16** | **vs v10** | `stdout_sha256` | SMC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `e2e_sqlite.elf` | 297.5 | 18.76 ms | 87.10 ms (21.5%) | **44.59 ms** | 2.9% | **6672** | **42.1%** | **1.95×** | **7.82×** | EXACT | PASS |
| `e2e_quickjs.elf` | 396.5 | 15.76 ms | 113.36 ms (13.9%) | **77.86 ms** | 1.0% | **5092** | **20.2%** | **1.46×** | **5.22×** | EXACT | PASS |
| `e2e_chess.elf` | 517.6 | 27.88 ms | 93.77 ms (29.7%) | **58.43 ms** | 1.8% | **8858** | **47.7%** | **1.60×** | **4.79×** | EXACT | PASS |
| `e2e_zstd.elf` | 319.7 | 15.03 ms | 55.67 ms (27.0%) | **29.59 ms** | 1.1% | **10805** | **50.8%** | **1.88×** | **5.67×** | EXACT | PASS |
| `json_parse.elf` | 100.4 | 2.75 ms | 23.18 ms (11.9%) | **14.18 ms** | 0.5% | **7082** | **19.4%** | **1.64×** | **5.45×** | EXACT | PASS |

## 2. Wave 18 Telemetry (Field-Sensitive SROA + PGO BLR PIC + Cold Outlining)

| Benchmark | Lifted / Total | Pure Native | SROA Fns (`cs` / `loc`) | Dead-SP | PGO BLR PIC (`mono`+`bi`) | Libc SIMD | Addr-Taken `table 0` | `br_table` | W16 → W18 Wasm | `.cwasm` | `dispatch_call` | `fallback` | Interp Insns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `e2e_sqlite.elf` | **1594/1594** (100.0%) | **1594/1594** | 1486 (6620cs / **1092loc**) | 301 | **67** (49m+18b) | 9 | 346/1594 | 31 | 3110 → **2523.2 KiB** | 9398.8 KiB | 2 | **0** | 36 |
| `e2e_quickjs.elf` | **1524/1524** (100.0%) | **1524/1524** | 1480 (7183cs / **564loc**) | 259 | **40** (35m+5b) | 9 | 524/1524 | 310 | 2569 → **2418.2 KiB** | 9979.7 KiB | 65 | **0** | 1422 |
| `e2e_chess.elf` | **66/66** (100.0%) | **66/66** | 57 (147cs / **29loc**) | 12 | **0** (0m+0b) | 3 | 5/66 | 2 | 90 → **84.1 KiB** | 319.6 KiB | 2 | **0** | 36 |
| `e2e_zstd.elf` | **575/575** (100.0%) | **575/575** | 516 (2103cs / **618loc**) | 202 | **3** (2m+1b) | 4 | 66/575 | 10 | 1057 → **959.8 KiB** | 2229.5 KiB | 2 | **0** | 36 |
| `json_parse.elf` | **109/109** (100.0%) | **109/109** | 100 (298cs / **31loc**) | 21 | **1** (1m+0b) | 4 | 10/109 | 3 | 130 → **122.5 KiB** | 505.4 KiB | 0 | **0** | 0 |

## 3. Real Linux Distro PIE (`ET_DYN`) + `.note.gnu.build-id` Verification

| Binary | ELF Type | PIE | Build-ID (`NT_GNU_BUILD_ID`) | Lifted / Total Fns | Pure Native | SROA Fns | `br_table` | Raw → Final Wasm (`opt`) | `wasm-tools validate` |
| --- | :---: | :---: | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `busybox (Alpine static-pie)` | `ET_DYN` | true | `0856dcce34dcd093089577f787e03f7316a85e13` | **2567/2569** (99.9%) | 2567 | 1157 | 44 | 3440.6 → **2822.7 KiB** (`O3`) | PASS |

## 4. Exact Verified `stdout_sha256` Digests

- `e2e_sqlite.elf`: `1d0fb35306880150aa35c8c8c74df855e7bda8b8afdb023d1e6d3e8eb50b29b5` (`OK e2e_sqlite 5ad6bc9587c8a2a4`, exit `0`)
- `e2e_quickjs.elf`: `29511a93fad3ff6d51d0c6acb3c246cbb2ce4ec79c04d8de47bcea2a8c718475` (`OK e2e_quickjs 7c59b8b3f7e4fca6`, exit `0`)
- `e2e_chess.elf`: `c67da854f7e9ba64afe418869872ae13e12b6a6c20ac7633c88b2442d97a9cd8` (`OK e2e_chess de614c627e31b56e`, exit `0`)
- `e2e_zstd.elf`: `1b2083f707c4244087e8c631bd29b5fdfa617df5cf8a18973515fc4a06a309be` (`OK e2e_zstd 955f585f9c73f705`, exit `0`)
- `json_parse.elf`: `0625de72eac524ca5ab4de291ecedf9608e474dcdfe8e5574029a1f14818885f` (`OK json_parse 43d2f2a8dc8c3361`, exit `0`)
