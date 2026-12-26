# Layer 1 Whole-ELF AArch64 -> Wasm AOT End-to-End Benchmark Report

- **Timestamp**: 2026-12-26T11:00:54.078Z
- **Runtime**: 100% stock `crates.io` `wasmtime = "52.0.1"` (`Engine::precompile_module` -> `.cwasm`, `OptLevel::Speed`, ZERO Wasmtime fork)
- **Manifest Schema**: v2 (`is_pie`, `load_vaddr`, `entry_vaddr`, `func_table`, `g_elf_base`, `g_seg_valid`)
- **Optimizer**: `wasm-opt version 134` (`none`) | **Validator**: `wasm-tools validate --features all` (100% PASS)
- **Baselines**: Bare-Metal Apple M5 (`bench/bare-metal-m5-v8.md`) & `kwemu` v9 `wasmtime-aot-warm` (`bench/v9.md`)

## 1. Whole-Program End-to-End Execution (`_start` -> `exit_group(0)`)

| Benchmark | Minsns | Bare-Metal M5 | `kwemu` v9 `aot-warm` (% M5) | **Whole-ELF AOT (ms)** | **CV%** | **Whole-ELF MIPS** | **% of Bare-Metal M5** | **Speedup vs v9** | `stdout_sha256` | SMC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `e2e_sqlite.elf` | 297.5 | 17.23 ms | 322.5 ms (5.3%) | **165.44 ms** | 5.7% | **1798** | **10.4%** | **1.95×** | EXACT | PASS |
| `e2e_quickjs.elf` | 396.5 | 15.30 ms | 385.2 ms (4.0%) | **339.82 ms** | 11.6% | **1167** | **4.5%** | **1.13×** | EXACT | PASS |
| `e2e_chess.elf` | 517.6 | 27.75 ms | 252.2 ms (11.0%) | **139.22 ms** | 2.9% | **3718** | **19.9%** | **1.81×** | EXACT | PASS |
| `e2e_zstd.elf` | 319.7 | 14.79 ms | 152.0 ms (9.7%) | **146.19 ms** | 2.3% | **2187** | **10.1%** | **1.04×** | EXACT | PASS |
| `json_parse.elf` | 100.4 | 2.75 ms | 81.1 ms (3.4%) | **35.64 ms** | 0.4% | **2817** | **7.7%** | **2.28×** | EXACT | PASS |

## 2. Whole-ELF Lifting Coverage, `br_table`, Compilation & Bailout Telemetry

| Benchmark | Lifted / Total Fns | `br_table` | SP-Hoisted Fns | Final Wasm | `.cwasm` | Precompile | Warm Deser | Wasm Entries | `dispatch_call` | `handle_svc` | `fallback` | Interp Insns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `e2e_sqlite.elf` | **1592/1592** (100.0%) | 28 | 999 | 11156.0 KiB | 19789.4 KiB | 4823.6 ms | 2.49 ms | 6441 | 6908 | 1179 | 176397 | 226762 |
| `e2e_quickjs.elf` | **1521/1521** (100.0%) | 310 | 1038 | 9191.0 KiB | 16067.0 KiB | 3309.2 ms | 2.46 ms | 188 | 122 | 493 | 84295 | 3294 |
| `e2e_chess.elf` | **66/66** (100.0%) | 2 | 36 | 249.6 KiB | 458.9 KiB | 84.9 ms | 0.18 ms | 5 | 2 | 3 | 1 | 36 |
| `e2e_zstd.elf` | **574/574** (100.0%) | 10 | 299 | 4430.5 KiB | 7125.5 KiB | 1584.4 ms | 0.98 ms | 2827 | 2100 | 37 | 993296 | 74338 |
| `json_parse.elf` | **109/109** (100.0%) | 3 | 73 | 366.4 KiB | 688.7 KiB | 120.5 ms | 0.17 ms | 1 | 0 | 9 | 3841 | 0 |

## 3. Real Linux Distro PIE (`ET_DYN`) + `.note.gnu.build-id` Verification

| Binary | ELF Type | PIE | Build-ID (`NT_GNU_BUILD_ID`) | Lifted / Total Fns | `br_table` | Final Wasm | `wasm-tools validate` |
| --- | :---: | :---: | --- | ---: | ---: | ---: | :---: |
| `busybox (Alpine static-pie)` | `ET_DYN` | true | `0856dcce34dcd093089577f787e03f7316a85e13` | **2567/2569** (99.9%) | 43 | 8955.5 KiB | PASS |

## 4. Exact Verified `stdout_sha256` Digests

- `e2e_sqlite.elf`: `1d0fb35306880150aa35c8c8c74df855e7bda8b8afdb023d1e6d3e8eb50b29b5` (`OK e2e_sqlite 5ad6bc9587c8a2a4`, exit `0`)
- `e2e_quickjs.elf`: `29511a93fad3ff6d51d0c6acb3c246cbb2ce4ec79c04d8de47bcea2a8c718475` (`OK e2e_quickjs 7c59b8b3f7e4fca6`, exit `0`)
- `e2e_chess.elf`: `c67da854f7e9ba64afe418869872ae13e12b6a6c20ac7633c88b2442d97a9cd8` (`OK e2e_chess de614c627e31b56e`, exit `0`)
- `e2e_zstd.elf`: `1b2083f707c4244087e8c631bd29b5fdfa617df5cf8a18973515fc4a06a309be` (`OK e2e_zstd 955f585f9c73f705`, exit `0`)
- `json_parse.elf`: `0625de72eac524ca5ab4de291ecedf9608e474dcdfe8e5574029a1f14818885f` (`OK json_parse 43d2f2a8dc8c3361`, exit `0`)
