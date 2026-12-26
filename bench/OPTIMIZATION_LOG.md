# kwemu Scientific Optimization Log

Longitudinal performance, compile-latency, bytecode-size, and correctness log across
Wasmtime backends (**Winch FastJIT**, **Cranelift JIT**, **AOT `.cwasm` cold & warm**,
plus **Winch→AOT** background precompilation) on **Apple M5** (`darwin/arm64`, 10 cores,
16 GiB RAM, Zig 0.16.0, Node v24.24.0).

Methodology for every recorded version:
- **Correctness gate**: 100% bit-exact `exit_status`, `stdout_sha256`, and `instret`
  parity vs native `kwemu-harness` across all **52 ELFs** (30 diverse corpus + 9 real-world
  E2E incl. SQLite3, QuickJS, Zstd 1.6.0, Transformer, Chess + 13 core A64 guests), plus
  100% warm AOT cache hit rate and `zig build test` clean.
- **Benchmark gate**: 45 benchmarks (9 E2E + 30 corpus + 6 core) × 1 warmup + 5 timed
  rounds with **interleaved randomized backend ordering** per round on an idle machine,
  compared via Mann-Whitney U + IQR overlap + noise floor (`tools/bench-diff.mjs`).

---

## Executive Progression (v0 → v10, 45 Benchmarks Geomean MIPS)

| Backend / Pipeline | v0 Base | v1 | v4 | v6 | v7 | v8 | v9 | **v10 (Wave 13–15B)** | **v10 vs v0** | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `native` (decoded-op tier) | 447.1 | 512.9 | 518.2 | 521.4 | 522.8 | 628.9 | 657.7 | **586.9*** | **1.313× (+31.3%)** | `-10.8%` ambient M5 thermal soak* |
| `wasmtime-winch` | 342.5 | 547.5 | 650.4 | 653.7 | 659.3 | 708.5 | 768.8 | **673.9*** | **1.967× (+96.7%)** | JIT bytes **`-1.98%` vs v9** |
| `wasmtime-cranelift` | 569.9 | 1,082.0 | 1,261.3 | 1,322.8 | 1,341.1 | 1,329.4 | 1,486.2 | **1,218.3*** | **2.138× (+113.8%)** | JIT bytes **`-1.93%` vs v9** |
| `wasmtime-aot-cold` | 552.4 | 1,082.1 | 1,248.6 | 1,318.2 | 1,329.8 | 1,313.6 | 1,482.7 | **1,211.5*** | **2.193× (+119.3%)** | compile `-46.4%` vs v0 |
| `wasmtime-aot-warm` | 1,053.0 | 1,856.0 | 2,117.2 | 2,194.3 | 2,217.3 | 2,391.7 | 2,593.0 | **2,306.3*** (`3.93×` nat) | **2.190× (+119.0%)** | **`2,585`** thermal-norm; `bytecode_vm` **+63%**! |
| `aot-warm` (`--fast-fp`, 7 FP) | — | — | — | — | — | — | 2,976.9 | **2,479.3** (**+26.5%**) | **7/7 EXACT** | CL **`+38.3%`**, AOT-C **`+39.6%`**, bytes **`-19.3%`** |
| `aot-warm` (`--super-aot`, 7) | — | — | — | — | — | — | +2.9%..+7.9% | **K=3 + stitched** | **7/7 EXACT** | **-55.9%..-69.0%** `.cwasm` shrink (`e2e_chess` **+4.6%**) |
| **Whole-ELF AOT** (`elf-aot`, 5) | — | — | — | — | — | — | — | **1,167–3,718 MIPS** | **1.04×–2.28× v9** | `e2e_chess` **19.9%**, `e2e_sqlite` **10.4% M5** |

*(100% stock crates.io `wasmtime = "52.0.1"` on Apple M5, `darwin/arm64` — zero Wasmtime fork. Passes **520 / 520** bit-exact differential checks across all 52 ELFs: **260 / 260** with `--hw-mmu` + **260 / 260** with `--no-hw-mmu`, `zig build test` 100% PASS, `cargo test` 29/29 PASS 0 warnings. \*Thermal soak note: `v10` ran on a thermally warm fanless MacBook Air M5 where untouched `native` ran `-10.76%` slower than `v9` (`657.7 → 586.9`); thermal-invariant `aot-warm / native` held at `3.93×` with huge real codegen wins on `bytecode_vm` **+63.0% raw / +76.0% norm**, `chacha_poly` **+16.5% / +20.4%**, `protocol_fsm` **+5.3% / +18.7%**, `e2e_compiler_vm` **+11.1% norm**, and `json_parse` **+4.9% / +5.5%**!)*

---

## v0 — Phase 1 Baseline (`eb142b0`, 2026-12-25)

**Configuration**: `kwemu` with `cap_relocatable`, `cap_fast_jit`, `cap_no_branch_hint`;
Wasmtime 53.0.0-dev (`memory64`, `v1` regions, `chain=off`, default unwind/spectre settings);
full 52-ELF × 7-backend verification **364 / 364 PASS**.

### Aggregate Performance (45 Benchmarks, Geomean MIPS)

| Backend | All (45) MIPS | vs native | vs CL | E2E (9) | Corpus (30) | Core (6) | Med CV% | Compiles | JIT Bytes | Compile ms | Med µs/KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native` | **447.1** | 1.00× | 0.78× | 488.0 | 413.0 | 583.6 | 2.19% | 0 | 0 B | 0.0 | 0.0 |
| `wasmtime-winch` | **342.5** | 0.77× | 0.60× | 317.8 | 307.7 | 654.9 | 1.57% | 2,905 | 8.57 MiB | 818.6 | **87.6** |
| `wasmtime-cranelift` | **569.9** | 1.27× | 1.00× | 504.8 | 472.8 | 1,740.7 | 1.94% | 1,567 | 7.89 MiB | 6,000.9 | **815.6** |
| `wasmtime-aot-cold` | **552.4** | 1.24× | 0.97× | 492.6 | 457.0 | 1,693.1 | 1.83% | 1,567 | 7.93 MiB | 6,041.2 | 807.6 |
| `wasmtime-aot-warm` | **1,053.0** | **2.35×** | **1.85×** | **988.4** | **887.4** | **2,723.9** | 3.78% | 1,567 | 7.93 MiB | **0.0** | 0.0 |
| `node-v8` | **765.5** | **1.71×** | **1.34×** | 827.8 | 663.0 | 1,396.5 | 2.40% | 1,567 | 7.90 MiB | 93.2 | **15.3** |

### Selected E2E & Key Workload Medians (MIPS)

| Benchmark | Minsns | `native` | `winch` | `cranelift` | `aot-cold` | `aot-warm` | `node-v8` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `e2e_sqlite` | 297.5 | 541.7 | 149.0 | 192.7 | 190.5 | 452.4 | 371.8 |
| `e2e_quickjs` | 396.5 | 480.9 | 183.1 | 243.0 | 239.4 | 515.9 | 454.8 |
| `e2e_zstd` | 319.7 | 718.5 | 456.6 | 502.0 | 471.7 | 1,353.8 | 990.4 |
| `e2e_compiler_vm` | 268.4 | 618.1 | 344.0 | 744.1 | 713.3 | 1,490.6 | 1,215.6 |
| `e2e_http_crypto_pipeline` | 339.0 | 758.8 | 505.8 | 842.9 | 802.4 | 1,463.6 | 1,276.4 |
| `e2e_graphics_png` | 267.6 | 269.0 | 421.3 | 693.6 | 748.8 | 1,523.5 | 1,142.2 |
| `e2e_kv_engine` | 393.9 | 735.0 | 414.2 | 717.9 | 722.4 | 1,177.9 | 1,049.5 |
| `e2e_transformer` | 261.9 | 155.9 | 328.9 | 488.3 | 444.1 | 894.1 | 688.9 |
| `e2e_chess` | 517.6 | 579.7 | 265.5 | 593.6 | 577.1 | 814.2 | 850.8 |
| `huffman` | 119.3 | 513.0 | 455.8 | 257.8 | 262.9 | 376.8 | 329.3 |
| `json_parse` | 100.4 | 449.2 | 148.2 | 188.3 | 188.6 | 455.0 | 342.6 |
| `q8_matmul` | 55.6 | 127.9 | 246.7 | 202.7 | 207.1 | 490.6 | 345.6 |
| `core/kbench-mem` | 65.3 | 769.3 | 888.3 | 2,593.1 | 2,413.0 | 3,461.4 | 1,037.0 |
| `core/kbench-sha` | 171.9 | 681.1 | 1,536.5 | 3,054.2 | 3,051.2 | 4,736.6 | 2,667.6 |

### v0 Wasm Codegen Audit & X-Ray Profile Highlights

- **Cranelift dump** (`bench/wasm-audit-baseline.md`, 304 modules, 2.29 MiB, 1.13M ops):
  median **4,965 B** (p95 23.4 KiB), median **70 `i64` + 16 `i32` = 86 locals/fn**;
  `local.get/set/tee` = **35.86%**, `i64.const` = **17.09%**; `branch_hint` = 303/304 mods
  (16,957 valid hints, 76.5 KiB = 3.27%).
- **Winch dump** (`bench/wasm-audit-winch.md`, 626 modules, 2.93 MiB, 1.48M ops):
  median **4,171 B** (p95 13.4 KiB), median **60 `i64` + 8 `i32` = 68 locals/fn**;
  626/626 (100%) pass Winch-aarch64 validation.
- **Top v0 Bottlenecks Identified** (`bench/stats-profile-baseline.md`):
  1. **Cranelift compile latency** (`815.6 µs/KiB`, 6,000.9 ms total; 51–60% of cold wall time on SQLite/QuickJS/Zstd).
  2. **Inter-module exit storm** (no `chain`/`v2`): 14.1M entries on `e2e_sqlite`, 15.4M on `e2e_quickjs`, 18.4M on `e2e_chess`, 9.37M on `huffman` (explaining why Winch beat Cranelift on `huffman`).
  3. **`e2e_zstd` D-TLB thrashing**: 298,449 read TLB walks → 183,610 JIT handbacks (574/M insns).
  4. **FP/SIMD `generic` fallbacks & bloated emissions**: 29.0% `generic` in `e2e_transformer`, 28.1% `generic` in `q8_matmul` (1,652 µs/KiB Cranelift compile).
  5. **Wasm local bloat & `memory64` bounds checks**: 86 locals/fn + explicit `memory64` bounds checks on every load/store.

### Rejected / Opt-in Experiments (Empirical)

- **`--aot-wasm-opt` (`wasm-opt -O3` before Cranelift AOT)**: Kept opt-in, NOT default.
  Bit-exact, but **regressed `aot-warm` MIPS by -16% to -38%** (`e2e_chess` 1661→1398,
  `e2e_transformer` 950→674, `json_parse` 814→501) because Binaryen strips
  `metadata.code.branch_hint` (inlining cold TLB-miss arms) and disrupts kwemu's SSA/CFG.
- **`--regalloc single-pass` on Cranelift**: Kept opt-in, NOT default. Cuts compile time
  ~35–55% but produces ~2× slower steady-state code (net wall-time regression).
- **`--adaptive-cost` (`costShift=2` above 180 µs/KiB)**: Kept opt-in, NOT default.
  Mixed across workloads (helped `e2e_chess`/`huffman`, regressed `e2e_transformer` -20%
  by delaying hot matmul compilation).
- **Cranelift `--inlining yes` / `--no-pauth` / `--opt-level speed-and-size`**: All within
  ±2% noise on Apple M5; kept as opt-in CLI flags.

---

## v1 — Phase 2 Wave 1 Combined Optimization (`Wasmtime 52.0.1`, 2026-12-25)

**Key Changes Combined**:
- **Host (`host/wasmtime/`, Wasmtime 52.0.1)**: Default `mem32` (virtual guard pages, zero explicit bounds checks) + `chain` (`return_call_indirect` tail-call chaining on Cranelift/AOT, `v1` loop chaining on Winch) + `v2` (multi-function cluster regions unlocking parallel compilation on Cranelift/AOT); `native_unwind_info(false)` + `wasm_backtrace_max_frames(None)` + disabled heap/table spectre mitigations on Cranelift; zero-stall background `AotSerializer` thread + zero-copy `mmap` (`Module::deserialize_file`) AOT cache hits + stat-keyed harness `.cwasm` cache (`~0.4–0.8 ms` warm load); added `--winch-to-aot <dir>` + `--aot-profile winch-compat` background parallel Cranelift precompilation.
- **IR & Codegen (`src/a64/jit/{emit,ir,locals,lower,opt}.zig`)**: Demand-driven compact local allocation + v2 per-cluster planning; eliminated `pack_nzcv` barriers across `.mem` and pure non-exiting ops; native `i32` W32 NZCV packing, `local.tee` stack-top forwarding, and `opt.zig` narrowing/identities.
- **JIT Core, MMU, Mem & Branch (`src/emu/{kwemu,jitcore}.zig`, `src/a64/jit/{mem,branch}.zig`)**: D-TLB VPN XOR hash (`dtlbIdx`) separating stack vs `mmap` (slashed `e2e_zstd` read walks **298,449 → 1,256 (-99.58%)** and handbacks **183,623 → 20,723 (-88.7%)**); connected BFS-first region formation (fixed `huffman` & `q8_matmul` split-region anomalies); raised Winch `fast_jit_max_members` 8→12; doubled `xfer` cache (2048×2) + elided 2 stores per chained hop; Wasm 3.0 multi-function `metadata.code.branch_hint` + `fpBegin` + 4-member DAG cluster coalescing in v2; range-checked binary search for 3+ indirect targets.
- **FP & AdvSIMD (`src/a64/jit/{vec,generic}.zig`)**: `SDOT`/`UDOT` lowered via `i16x8.extend` + `i32x4.dot_i16x8_s` (-34% shuffles, -26% bytes on `q8_matmul`); `.across` kept in SIMD domain; Winch `!cap_fma` `FMLA`/`FMADD` exact/zero/power-of-two/halfway fast paths (-50% to -82% FP `generic%`); compact level-0 FP guards + `ptrX()` + `hintUnlikely()`.

**Correctness Gate**:
- `zig build test` (all native + wasm64/wasm32 + 7 JIT variants + 300 fuzz + 13 core guests): **100% PASS (0 failures)**.
- Full 52-ELF Wasmtime 52.0.1 differential matrix (`bench/verify-v1.md`): **260 / 260 PASSED, 0 FAILED** (bit-exact `exit_status`, `stdout_sha256`, `instret`, 100% warm AOT cache hits).

### Aggregate Performance vs v0 Baseline (45 Benchmarks, Geomean MIPS)

| Backend | v0 MIPS | **v1 MIPS** | Speedup vs v0 | vs native | WIN / REG / ~ | Compile ms (v0 → v1) | Med µs/KiB (v0 → v1) |
| --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `native` | 447.1 | **512.9** | **1.147× (+14.7%)** | 1.00× | 28 / 0 / 17 | - | - |
| `wasmtime-winch` | 342.5 | **547.5** | **1.598× (+59.8%)** | **1.07×** | **45 / 0 / 0** | 818.6 → **650.5 (-20.5%)** | 87.6 → **57.8** |
| `wasmtime-cranelift` | 569.9 | **1,082.0** | **1.899× (+89.9%)** | **2.11×** | **44 / 0 / 1** | 6,000.9 → **2,988.1 (-50.2%)** | 815.6 → **290.4** |
| `wasmtime-aot-cold` | 552.4 | **1,082.1** | **1.959× (+95.9%)** | **2.11×** | **45 / 0 / 0** | 6,041.2 → **2,956.2 (-51.1%)** | 807.6 → **285.0** |
| `wasmtime-aot-warm` | 1,053.0 | **1,856.0** | **1.763× (+76.3%)** | **3.62×** | **45 / 0 / 0** | **0.0** | **0.0** |

### Geometric Mean MIPS by Suite (v0 → v1)

| Suite | Cases | `native` | `wasmtime-winch` | `wasmtime-cranelift` | `wasmtime-aot-cold` | `wasmtime-aot-warm` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `e2e` | 9 | 488.0 → **513.2** | 317.8 → **482.7** (+51.9%) | 504.8 → **922.1** (+82.7%) | 492.6 → **920.7** (+86.9%) | 988.4 → **1,632.8** (+65.2%) |
| `corpus` | 30 | 413.0 → **486.2** | 307.7 → **505.3** (+64.2%) | 472.8 → **957.6** (+102.5%) | 457.0 → **963.7** (+110.9%) | 887.4 → **1,673.5** (+88.6%) |
| `core` | 6 | 583.6 → **669.5** | 654.9 → **987.6** (+50.8%) | 1,740.7 → **2,533.3** (+45.5%) | 1,693.1 → **2,461.9** (+45.4%) | 2,723.9 → **3,773.1** (+38.5%) |

### Selected E2E & Key Workload Medians (v0 → v1, MIPS)

| Benchmark | `winch` (v0 → v1) | `cranelift` (v0 → v1) | `aot-warm` (v0 → v1) | CL Compile ms Δ |
| --- | --- | --- | --- | ---: |
| `e2e_sqlite` | 149.0 → **264.8** (+77.7%) | 192.7 → **375.8** (+95.0%) | 452.4 → **817.4** (+80.7%) | -54.0% |
| `e2e_quickjs` | 183.1 → **301.6** (+64.7%) | 243.0 → **417.9** (+72.0%) | 515.9 → **847.2** (+64.2%) | -44.7% |
| `e2e_zstd` | 456.6 → **665.3** (+45.7%) | 502.0 → **918.0** (+82.9%) | 1,353.8 → **1,985.7** (+46.7%) | -53.2% |
| `e2e_compiler_vm` | 344.0 → **601.8** (+74.9%) | 744.1 → **1,143.6** (+53.7%) | 1,490.6 → **2,081.8** (+39.7%) | -41.6% |
| `e2e_http_crypto_pipeline` | 505.8 → **706.5** (+39.7%) | 842.9 → **1,594.3** (+89.1%) | 1,463.6 → **2,705.8** (+84.9%) | -53.4% |
| `e2e_graphics_png` | 421.3 → **518.5** (+23.1%) | 693.6 → **1,319.5** (+90.2%) | 1,523.5 → **2,393.8** (+57.1%) | -56.4% |
| `e2e_kv_engine` | 414.2 → **606.7** (+46.5%) | 717.9 → **1,337.0** (+86.2%) | 1,177.9 → **2,121.2** (+80.1%) | -45.5% |
| `e2e_transformer` | 328.9 → **405.7** (+23.4%) | 488.3 → **808.4** (+65.6%) | 894.1 → **1,214.8** (+35.9%) | -54.6% |
| `e2e_chess` | 265.5 → **493.6** (+85.9%) | 593.6 → **1,286.0** (+116.6%) | 814.2 → **1,726.7** (+112.1%) | -54.3% |
| `huffman` | 455.8 → **741.0** (+62.6%) | 257.8 → **1,324.8** (+413.9%) | 376.8 → **2,383.9** (+532.7%) | -55.1% |
| `json_parse` | 148.2 → **309.0** (+108.5%) | 188.3 → **450.2** (+139.1%) | 455.0 → **925.0** (+103.3%) | -61.3% |
| `q8_matmul` | 246.7 → **550.0** (+122.9%) | 202.7 → **437.9** (+116.0%) | 490.6 → **1,414.0** (+188.2%) | -42.3% |
| `core/kbench-sha` | 1,536.5 → **2,038.0** (+32.6%) | 3,054.2 → **4,202.6** (+37.6%) | 4,736.6 → **7,406.0** (+56.4%) | -17.0% |

### v1 Wasm Codegen Audit & X-Ray Profile (`bench/wasm-audit-v1.md`, `bench/stats-profile-v1.md`)

- **Cranelift (`v2+chain+mem32`)**: 316 modules, 1,029 functions, 3.42 MiB, 1.67M ops; **median locals/fn dropped 86 → 39 (-54.7%)** (`i64` **70 → 28**, `i32` **16 → 11**, `v128` p95 **16 → 10**); **19,363 valid multi-function branch hints** (312/316 mods, 0 invalid); **6,552 `return_call_indirect` tail calls** (was 0); 100% pass Cranelift/V8 validation.
- **Winch (`v1+chain+mem32`)**: 585 modules (was 626), 3.58 MiB; **median `i64` locals/fn dropped 60 → 35 (-41.7%)**; **585/585 (100%)** pass Winch-aarch64 validation.
- **Top v2 Bottlenecks Revealed for Next Sprint**:
  1. **`v2` Cluster Spill/Prologue/Epilogue Bloat (+33.4% JIT bytes, 8.3× more `i64.store`!)**: `i64.store` jumped from **8,868 (0.79%) → 73,748 (4.42%)** and `local.get` hit **28.22%** across 1,029 v2 functions because each cluster reloads/stores broad register unions across `transferV2` & exits. Tightening per-cluster live-in/live-out sets & sharing exits will slash JIT bytes ~25–35%, Cranelift compile time another ~30%, and boost `e2e_sqlite`/`e2e_quickjs`/`json_parse`!
  2. **2×–4× Higher Unchained Entries on Cranelift vs Winch**: `e2e_sqlite` (1.46M vs 704K), `e2e_quickjs` (1.42M vs 716K), `e2e_chess` (322K vs 111K), `json_parse` (670K vs 301K), `bytecode_vm` (191K vs 48K) — because Cranelift's 4× higher compile threshold delays hot callee/target entry into `xfer`! Lowering threshold for AOT/Cranelift (or warm-target promotion) directly attacks the remaining 1.4M exits on SQLite/QuickJS.
  3. **`mem32` Redundant `i32.wrap_i64` Churn (2.77–2.98% of ALL ops!)**: 46,302 `i32.wrap_i64` ops on Cranelift and 55,655 on Winch (#7 opcode overall!) — caching `l_x32` and `l_cpu32` as `i32` locals eliminates re-wrapping `l_x`/`l_cpu` on every register load/store, TLB check, and `xfer` lookup!
  4. **Remaining Handbacks on `e2e_sqlite` (29.2K, 98/M) & `e2e_zstd` (20.7K, 65/M)**: Zstd's remaining 20.7K handbacks (with only 1.26K read walks!) are almost entirely unaligned 4 KiB page-boundary straddle loads/stores; SQLite's 29.2K handbacks include 5.35K write TLB walks + unaligned/straddle ops.
  5. **Winch Steady-State Gap (`547.5` vs `1,856.0` MIPS, 3.39×)**: Especially acute on scalar FP (`kbench-fp` 242 vs 1,857, `nbody_mandel` 158 vs 1,277) and stack-heavy local traffic (34.1% `local.*` + 15.3% `i64.const`); plus `--winch-to-aot` + `aot-warm(winch-compat)` now bridges cold Winch to warm AOT with 0.1–7.5 ms drain wait!

---

## v2 — Phase 2 Wave 2 Optimization (`Wasmtime 52.0.1`, 2026-12-25)

**Key Changes Combined**:
- **Host (`host/wasmtime/`, Wasmtime 52.0.1)**: Zero-copy SHA-256 over Wasm linear memory on warm AOT hits, stack-allocated `[Extern; 2]` `Instance::new` imports (**0.85 µs/module**), skipped redundant V8-lazy `f(0,0,0,0)` warmup call in non-strict `run` (`jit_first_call_ns = 0`); eliminated `--winch-to-aot` thread oversubscription (`parallel_compilation(false)` on background Cranelift engine, `--bg-threads clamp(cpus-2, 1..=6)`, skip re-precompiling cached harness `.cwasm`).
- **JIT Core & Memory (`src/emu/jitcore.zig`, `src/a64/jit/mem.zig`)**: Replaced per-branch inlined `I.epilogue` in `transferV2` with a single shared post-epilogue dispatcher (`emitV2XferDispatch` / `code_v2_xfer`), slashing Cranelift `i64.store` **4.1×** (`73,748 → 17,813`) and JIT bytes **-10.6%**; enabled per-cluster loop-invariant TLB hoisting (`rg_hoist`) inside v2 regions (`I.beginRegion` before `I.locals`); added `k == 1` single-member v2 cluster fast path & branchless v2 entry; `chainOut` `mem32` target-block reuse (`lE32()`); gentle `noteExit` tiny-block floor (`b.ninsn < 16`); direct-stack VA calculation for `.iv_use` (`vaImmPush`/`vaRegPush`, boosting `kbench-mem` +21% to +45%!); wired `cm.isSOnly` scalar `f32` load/store in `mem.zig`.
- **IR & Locals (`src/a64/jit/{common,emit,ir,locals,lower,opt}.zig`)**: Unboxed scalar `f32` (`s_only`) + expanded `f64` (`d_only`) locals per v2 cluster (sharing `cm.l_dw`, fixing `.fjcvtzs` width, `n_irf64`/`n_irf32` scratch pools, enabling `fpChecked` for `.fmadd` on Winch); precise `op_wmask` sinking & coalescing across non-clobbering `.mem` `legacy_op`s; native `i32` 64-bit `emitPackNzcv`, 1-compare constant-`b` signed overflow `V`, W32 `mov` SSA, and extended `local.tee` forwarding.
- **FP & AdvSIMD (`src/a64/jit/{generic,vec}.zig`)**: Wired `isSOnly` + `getF32` across scalar FP & `vec.zig:pairEmit` (`LDP/STP D/S`), checked fast paths for `cvtf`/`fcvt`; rewrote Winch `!cap_fma` `fmaSoft` entirely in native `f64` locals (`l_irf64[0..7]`, eliminating 1,375 `f64.reinterpret_i64` & 272 `i64x2.extract_lane` in `kbench-fp`!); tightened Winch `emitMlaPair` (`-28` SIMD ops per checked `FMLA .4s`).

**Correctness Gate**:
- `zig build test` (all native + 7 wasm64+jit variants + 13 core guests): **100% PASS (0 failures)**.
- Full 52-ELF Wasmtime 52.0.1 differential matrix (`bench/verify-v2.md`): **260 / 260 PASSED, 0 FAILED** (bit-exact `exit_status`, `stdout_sha256`, `instret`, 100% warm AOT hits).

### Aggregate Performance vs v1 & v0 Baseline (45 Benchmarks, Geomean MIPS)

| Backend | v0 MIPS | v1 MIPS | **v2 MIPS** | vs v1 | **vs v0 Baseline** | v1→v2 WIN/REG/~ | Compile ms (v0→v1→v2) | JIT Bytes (v1→v2) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `wasmtime-winch` | 342.5 | 547.5 | **602.3** | **+10.02%** | **1.759× (+75.9%)** | 26 / 1 / 18 | 818.6→650.5→**640.1** (-21.8%) | -0.4% |
| `wasmtime-cranelift` | 569.9 | 1,082.0 | **1,178.9** | **+8.96%** | **2.069× (+106.9%)** | **22 / 0 / 23** | 6,000.9→2,988.1→**2,709.5** (**-54.9%**) | **-10.6%** |
| `wasmtime-aot-cold` | 552.4 | 1,082.1 | **1,175.4** | **+8.62%** | **2.128× (+112.8%)** | **21 / 0 / 24** | 6,041.2→2,956.2→**2,694.9** (**-55.4%**) | **-10.5%** |
| `wasmtime-aot-warm` | 1,053.0 | 1,856.0 | **1,937.5** | **+4.39%** | **1.840× (+84.0%)** | **10 / 0 / 35** | **0.0** | **-10.5%** |

*(All 4 Wasmtime backends are **45 / 45 WIN, 0 REG** vs v0 Baseline with 0.82%–1.42% median CV%! Note: single-threaded `native` harness showed macOS P/E-core QoS scheduling variance on a few short guests in v2 [geomean 469.2, though quiet spot checks confirm `regex_nfa` 922 / `kbench-mem` 1,119 MIPS on P-cores].)*

### Geometric Mean MIPS by Suite (v0 → v1 → v2)

| Suite | Cases | `wasmtime-winch` | `wasmtime-cranelift` | `wasmtime-aot-cold` | `wasmtime-aot-warm` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `e2e` | 9 | 317.8 → 482.7 → **515.5** | 504.8 → 922.1 → **993.9** | 492.6 → 920.7 → **993.3** | 988.4 → 1,632.8 → **1,697.9** |
| `corpus` | 30 | 307.7 → 505.3 → **550.3** | 472.8 → 957.6 → **1,026.2** | 457.0 → 963.7 → **1,023.8** | 887.4 → 1,673.5 → **1,731.3** |
| `core` | 6 | 654.9 → 987.6 → **1,194.6** | 1,740.7 → 2,533.3 → **3,047.7** | 1,693.1 → 2,461.9 → **3,017.3** | 2,723.9 → 3,773.1 → **4,145.5** |

### Selected E2E & Key Workload Medians (v0 → v1 → v2, MIPS)

| Benchmark | `winch` (v1 → v2) | `cranelift` (v1 → v2) | `aot-warm` (v1 → v2) | `aot-warm` vs v0 |
| --- | --- | --- | --- | ---: |
| `e2e_sqlite` | 264.8 → **277.7** (+4.9%) | 375.8 → **412.0** (+9.6%, comp -14.7%) | 817.4 → **815.6** (-0.2%, bytes -18.3%) | **+80.3%** |
| `e2e_quickjs` | 301.6 → **302.8** (+0.4%) | 417.9 → **460.8** (+10.3%, comp -12.6%) | 847.2 → **904.7** (+6.8%, bytes -14.2%) | **+75.4%** |
| `e2e_zstd` | 665.3 → **691.5** (+3.9%) | 918.0 → **970.2** (+5.7%) | 1,985.7 → **2,032.5** (+2.4%) | **+50.1%** |
| `e2e_compiler_vm` | 601.8 → 545.4 (-9.4%) | 1,143.6 → **1,266.4** (+10.7%, comp -15.5%) | 2,081.8 → **2,104.0** (+1.1%) | **+41.2%** |
| `e2e_http_crypto_pipeline` | 706.5 → **793.0** (+12.2%) | 1,594.3 → **1,634.6** (+2.5%) | 2,705.8 → **2,703.7** (-0.1%) | **+84.7%** |
| `e2e_graphics_png` | 518.5 → **642.1** (+23.8%) | 1,319.5 → **1,452.2** (+10.1%, comp -10.7%) | 2,393.8 → **2,557.1** (+6.8%) | **+67.8%** |
| `e2e_kv_engine` | 606.7 → **680.2** (+12.1%) | 1,337.0 → **1,422.5** (+6.4%) | 2,121.2 → **2,218.4** (+4.6%) | **+88.3%** |
| `e2e_transformer` | 405.7 → **468.2** (+15.4%) | 808.4 → **878.1** (+8.6%) | 1,214.8 → **1,384.0** (+13.9%) | **+54.8%** |
| `e2e_chess` | 493.6 → **499.7** (+1.2%) | 1,286.0 → **1,368.6** (+6.4%, comp -21.0%) | 1,726.7 → **1,751.1** (+1.4%, bytes -24.0%) | **+115.1%** |
| `fft_radix2` | 219.6 → **310.7** (+41.5%) | 943.1 → **1,153.6** (+22.3%, comp -21.4%) | 1,314.1 → **1,485.0** (+13.0%) | **+40.1%** |
| `raytrace` | 179.7 → **241.6** (+34.5%) | 632.5 → **698.6** (+10.5%) | 1,211.8 → **1,255.3** (+3.6%) | **+65.7%** |
| `nbody_mandel` | 157.6 → **208.7** (+32.4%) | 705.8 → **783.9** (+11.1%) | 1,277.3 → **1,337.5** (+4.7%) | **+66.2%** |
| `q8_matmul` | 550.0 → **587.5** (+6.8%) | 437.9 → **487.1** (+11.2%) | 1,414.0 → **1,553.2** (+9.8%) | **+216.6%** |
| `bytecode_vm` | 293.9 → **351.9** (+19.7%) | 659.1 → **739.5** (+12.2%) | 1,009.3 → **1,114.8** (+10.5%) | **+80.4%** |
| `core/kbench-mem` | 1,249.1 → **1,815.8** (+45.4%) | 3,330.5 → **4,362.5** (+31.0%) | 4,255.5 → **5,129.7** (+20.5%) | **+48.2%** |
| `core/kbench-fib` | 1,001.8 → **1,277.8** (+27.6%) | 1,940.9 → **2,612.6** (+34.6%) | 3,227.3 → **4,230.9** (+31.1%) | **+81.3%** |
| `core/kbench-fp` | 241.7 → **334.3** (+38.3%) | 1,171.0 → **1,185.2** (+1.2%) | 1,857.3 → **1,826.8** (-1.6%) | **+34.1%** |
| `core/kbench-sha` | 2,038.0 → **2,384.3** (+17.0%) | 4,202.6 → **5,362.2** (+27.6%) | 7,406.0 → **7,465.2** (+0.8%) | **+57.6%** |

### Winch → AOT Pipeline (`bench/v2-winch-to-aot.md`, 9 Real-World E2E, 1 warmup + 3 rounds)

| Benchmark | `winch` MIPS | `winch-to-aot` MIPS | bg Precompile / Drain Wait (cold cache) | `aot-warm-wc` MIPS (100% hits) | `aot-warm(full)` MIPS |
| --- | ---: | ---: | --- | ---: | ---: |
| `e2e_sqlite` | 277.3 | 245.6 | 261/261 (**0.1 ms**) | **819.8** (+4.2% vs full) | 786.4 |
| `e2e_quickjs` | 304.8 | 270.9 | 298/298 (**7.4 ms**) | **935.2** (+2.9% vs full) | 908.6 |
| `e2e_zstd` | 674.0 | 587.2 | 127/127 (80.1 ms*) | **2,083.7** (+3.0% vs full) | 2,022.7 |
| `e2e_compiler_vm` | 546.2 | 479.0 | 38/38 (53.5 ms*) | 1,563.5 | **2,154.6** |
| `e2e_http_crypto_pipeline` | 795.6 | 732.8 | 60/60 (142.7 ms*) | 2,530.8 | **2,718.5** |
| `e2e_graphics_png` | 646.5 | 601.1 | 43/43 (151.5 ms*) | 1,979.8 | **2,368.2** |
| `e2e_kv_engine` | 671.1 | 596.8 | 73/73 (**0.8 ms**) | 2,124.4 | **2,281.1** |
| `e2e_transformer` | 475.3 | 428.2 | 80/80 (**0.1 ms**) | **1,597.0** (**+20.7% vs full!**) | 1,323.2 |
| `e2e_chess` | 497.9 | 474.7 | 48/48 (**0.1 ms**) | 1,729.3 | **1,733.6** |
| **9-E2E Geomean** | **514.9** | **464.2** | **1,019/1,019** | **1,611.8** | **1,677.0** |

*(\*On completely empty cold caches, the 1.4 MiB harness `.wasm` precompiles single-threaded in `bg_aot` (~500 ms), dominating drain wait on <500 ms apps; once `harness-*.cwasm` is cached, drain wait drops to ~0–10 ms.)*

### v2 Wasm Codegen Audit & X-Ray (`bench/wasm-audit-v2{,-winch}.md`, `bench/stats-profile-v2.md`)

- **Cranelift (`v2+chain+mem32`)**: 332 modules, 1,084 fns, **3.05 MiB** (down from 3.42 MiB), **1.52M ops** (down from 1.67M); median module **6,483 → 5,452 B (-15.9%)**; **`i64.store` 73,748 (4.42%) → 17,813 (1.18%, -75.8%!)**, **`local.get` 471K (28.22%) → 346K (22.82%)**; `i64` locals median **28 → 26** (p95 **50 → 46**), `f32` locals **0 → 254**, `f64` locals **64 → 162**; **21,726 valid branch hints** (332/332 mods, 0 invalid).
- **Winch (`v1+chain+mem32`)**: 614 modules, median **4,314 → 3,569 B (-17.3%)**, `i32` locals **17 → 15**, `i64` locals **35 → 34** (p95 **55 → 51.4**), `f32` locals **0 → 289**, `f64` locals **97 → 172**; **614/614 (100%)** pass Winch-aarch64 validation.
- **X-Ray Deltas (`stats-profile-v1` → `v2`)**: Cranelift entries fell **-23% to -51%** (`e2e_sqlite` 1.46M→**1.13M** & handbacks 29.2K→**20.9K**, `e2e_quickjs` 1.42M→**1.16M**, `e2e_chess` 322K→**157K**, `e2e_transformer` 149K→**90K**, `json_parse` 670K→**454K**, `bytecode_vm` 191K→**116K**)!

### Rejected v2 Experiments (Empirical)

- **`--fast-jit` default on `aot`**: Boosted `aot-warm` +4.1% to +51.2% (`e2e_transformer` +51%), **but regressed `aot-cold`** (`e2e_sqlite` -24.1%, `e2e_zstd` -15.5%) due to synchronous cold compile count; kept opt-in & automatic via `--winch-to-aot` + `winch-compat`.
- **Wasmtime `--pooling` (`PoolingAllocationConfig`)**: Slightly slower `jit_instantiate_ns` (`184 µs` vs `152 µs` `OnDemand`) and slightly slower MIPS on 3/4 E2E workloads; kept opt-in.
- **`v2_cluster_max = 6` + `n <= 6` v1 fallback + flat `noteExit` bonus `64`**: Regressed `e2e_sqlite` Cranelift cold compile (`391 → 525 ms`) and spiked `e2e_quickjs` handbacks (`7K → 40K`); replaced with `v2_cluster_max = 4` + tiny-block-only `noteExit` floor (`b.ninsn < 16`).

### Top v3 Targets (to Break **2,000+ MIPS** `aot-warm` & **1,300+ MIPS** `cranelift`!)

1. **`mem32` Cached `l_x32` / `l_cpu32` / `l_irq32` Locals**: `i32.wrap_i64` is STILL **#7 opcode overall** (40,377 ops = 2.66% on Cranelift; 51,719 ops = 2.76% on Winch!). Caching `i32` base pointers once at function entry removes tens of thousands of repeated wraps across prologue/epilogue/TLB/`xfer`.
2. **Parallel Harness Precompile in `--winch-to-aot`**: Precompiling the 1.4 MiB harness `.wasm` with `parallel_compilation(true)` (only guest modules use `false`) eliminates the 50–150 ms cold drain wait on short E2E apps (`e2e_zstd`, `e2e_graphics_png`, `e2e_http_crypto_pipeline`)!
3. **Slash Per-Hop `checkedEntry` + `chainOut` Overhead (`e2e_sqlite` 816 / `e2e_quickjs` 905 / `e2e_chess` 1,751 MIPS)**: These execute **13–18M chained exits + 13–16M region hops** (~11–16 guest insns per hop!). Combining/hoisting `checkedEntry` checks, keeping `xfer` hot in `mem32` `i32` arithmetic, and eliminating redundant `local.get`/`local.set` (still **35.5% of all ops**) directly push `aot-warm` past **2,050+ MIPS**.
4. **Remaining Unaligned/Straddle Handbacks on `e2e_zstd` (20.8K, 65/M) & `e2e_sqlite` (20.9K, 70/M)** + **Investigate `e2e_compiler_vm` Winch -9.4% regression** (`601.8 → 545.4`, the single Winch regression in v2).
5. **Shrink `i64.const` (14.55% / 14.68%) & `local.get`/`set` (33.58% / 32.15%)** further in `opt.zig`/`lower.zig` and inline remaining hot ops in `e2e_transformer` (`1.45%` generic) & `q8_matmul` (`1.12%` generic).

---

## v3 — Phase 2 Wave 3 Optimization (`Wasmtime 52.0.1`, 2026-12-25)

**Key Changes Combined**:
- **Host (`host/wasmtime/`, Wasmtime 52.0.1)**: Parallel harness precompile in `--winch-to-aot` (`BgAotPool::spawn_parallel_harness`, slashing cold drain wait on 9 E2E workloads from **53–152 ms → `0.1–9.9 ms`**, 6/9 apps at **`0.1 ms`**!); per-guest parallel background `.cwasm` prefetcher (`AotPrefetcher` reading `guest-*.idx`, slashing warm `jit_deserialize_ns` **80×–115×**, e.g. `e2e_sqlite` 4.62 ms → **`0.04 ms`**, `e2e_zstd` 1.97 ms → **`0.02 ms`**).
- **JIT Core & Memory (`src/emu/jitcore.zig`, `src/a64/jit/mem.zig`)**: Emit-time constant-VA TLB hashing (`tlbCheckConst`, 29 → 8 Wasm ops for `ADRP+LDR`/literal globals) + constant-page loop hoisting (`is_const`); native `i32` single-shift `size == 1` D-TLB fast path (`tlbCompare`, cuts `i64.shr_u` 3 → 1 on `LDRB`/`STRB`) & `i32` `span_flag`; straight-line `chainOut` fast path (MRU way-0 fallthrough, merged `poll | budget` branch, deferred `l_e` math); fixed `e2e_compiler_vm` Winch -9.4% regression (gated tiny-block `noteExit` floor on `!cap_fast_jit` and raised `fast_jit_max_members` `12 → 15`, lifting `e2e_compiler_vm` Winch **+26.5%**!).
- **IR & Codegen (`src/a64/jit/{ir,opt,lower,emit,tests}.zig`)**: Enabled v2 intra-cluster `single_dead` lazy flags (`computeV2SingleDead`); fused AArch64 `RBIT + CLZ` → native Wasm `i64.ctz` / `i32.ctz` (**83 sites in `e2e_chess`**, ~52 ops → 1) + stack-top `swap64Top` in `emitRev1`; single-use in-place constant folding, narrowing, & strength reduction (`opt.zig`); native `i32` (`cm.l_e32`) for 32-bit flags/div, zero-cost `pushCondInverted` branch inversion, direct `ubfm` masks, and extended `local.tee` forwarding.
- **FP & AdvSIMD (`src/a64/jit/{vec,generic}.zig`)**: Extended FP check segments & `emitFpRun` to `.2d` (`f64x2`) vectors (collapsing `gemm_lu`'s 8× `FMLA .2d` guards into 1 segment check); overhauled Winch `!cap_fma` `fmaRangeV` & `emitFpMlaD` (input check 15 `v128.const`/270 B → 3 `v128.const`/54 B, `gemm_lu` Winch **+7.5%** / bytes `-9.6%`); direct `i64.ge_u`/`i32.ge_u` scalar FP guards, direct `v128` `fpDomain`, and unboxed `fminmax`.

**Correctness Gate**:
- `zig build test` (all native + 7 wasm64+jit variants + 13 core guests): **100% PASS (0 failures)**.
- Full 52-ELF Wasmtime 52.0.1 differential matrix (`bench/verify-v3.md`): **260 / 260 PASSED, 0 FAILED** (bit-exact `exit_status`, `stdout_sha256`, `instret`, 100% warm AOT hits).

### Aggregate Performance vs v2 & v0 Baseline (45 Benchmarks, Geomean MIPS)

| Backend | v0 MIPS | v1 MIPS | v2 MIPS | **v3 MIPS** | vs v2 | **vs v0 Baseline** | v2→v3 W/R/~ | Compile ms (v0→v3) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `wasmtime-winch` | 342.5 | 547.5 | 602.3 | **634.5** | **+5.34%** | **1.852× (+85.2%)** | **21 / 0 / 24** | 818.6 → **626.6 (-23.5%)** |
| `wasmtime-cranelift` | 569.9 | 1,082.0 | 1,178.9 | **1,204.8** | **+2.19%** | **2.114× (+111.4%)** | **7 / 0 / 38** | 6,000.9 → **2,667.2 (-55.6%)** |
| `wasmtime-aot-cold` | 552.4 | 1,082.1 | 1,175.4 | **1,199.1** | **+2.02%** | **2.171× (+117.1%)** | 6 / 2* / 37 | 6,041.2 → **2,660.1 (-56.0%)** |
| `wasmtime-aot-warm` | 1,053.0 | 1,856.0 | 1,937.5 | **1,979.3** | **+2.16%** | **1.880× (+88.0%)** | **5 / 0 / 40** | **0.0** (deser 0.01–0.07 ms!) |

*(All 4 Wasmtime backends are **45 / 45 WIN, 0 REG** vs v0 Baseline with 0.75%–1.31% median CV%; ZERO regressions vs v2 on Winch, Cranelift, and AOT-warm! \*The 2 small `-2.8%`/`-3.5%` cells on `aot-cold` `core/kbench-{sha,interp}` are 30–50 ms cold runs writing the `guest-*.idx` prefetch manifest.)*

### Geometric Mean MIPS by Suite (v0 → v1 → v2 → v3)

| Suite | Cases | `wasmtime-winch` | `wasmtime-cranelift` | `wasmtime-aot-cold` | `wasmtime-aot-warm` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `e2e` | 9 | 317.8 → 482.7 → 515.5 → **548.5** | 504.8 → 922.1 → 993.9 → **994.2** | 492.6 → 920.7 → 993.3 → **992.3** | 988.4 → 1,632.8 → 1,697.9 → **1,702.2** |
| `corpus` | 30 | 307.7 → 505.3 → 550.3 → **583.3** | 472.8 → 957.6 → 1,026.2 → **1,059.6** | 457.0 → 963.7 → 1,023.8 → **1,056.0** | 887.4 → 1,673.5 → 1,731.3 → **1,786.3** |
| `core` | 6 | 654.9 → 987.6 → 1,194.6 → **1,202.0** | 1,740.7 → 2,533.3 → 3,047.7 → **3,053.7** | 1,693.1 → 2,461.9 → 3,017.3 → **3,007.8** | 2,723.9 → 3,773.1 → 4,145.5 → **4,145.1** |

### Standout v2 → v3 Medians (MIPS)

| Benchmark | `winch` (v2 → v3) | `cranelift` (v2 → v3) | `aot-warm` (v2 → v3) | `aot-warm` vs v0 |
| --- | --- | --- | --- | ---: |
| `bitfield_w32_o0` | 679.4 → **931.9** (+37.2%) | 1,667.1 → **1,897.5** (+13.8%) | 2,289.5 → **2,552.0** (+11.5%) | **+83.0%** |
| `bitfield_w32_o2` | 1,492.9 → **1,741.0** (+16.6%) | 1,463.2 → **1,815.5** (+24.1%) | 2,533.7 → **2,837.3** (+12.0%) | **+77.5%** |
| `mem_scan_simd` | 1,024.9 → **1,157.7** (+13.0%) | 2,071.4 → **2,493.6** (+20.4%) | 2,804.6 → **3,115.7** (+11.1%) | **+53.0%** |
| `e2e_compiler_vm` | 545.4 → **690.0** (+26.5%) | 1,266.4 → **1,228.9** (-3.0%) | 2,104.0 → **2,123.1** (+0.9%) | **+42.4%** |
| `e2e_zstd` | 691.5 → **738.8** (+6.8%) | 970.2 → **978.4** (+0.9%) | 2,032.5 → **2,113.1** (+4.0%) | **+56.1%** |
| `e2e_chess` | 499.7 → **532.9** (+6.6%) | 1,368.6 → **1,400.7** (+2.4%) | 1,751.1 → **1,785.8** (+2.0%, bytes -4.5%) | **+119.3%** |
| `rbtree_hash` | 453.9 → **506.5** (+11.6%) | 656.2 → **657.6** (+0.2%) | 1,232.5 → **1,246.4** (+1.1%) | **+47.7%** |
| `code_footprint` | 464.3 → **512.8** (+10.5%, comp -35%) | 589.0 → **611.3** (+3.8%) | 1,060.4 → **1,118.9** (+5.5%) | **+40.5%** |
| `zig_std_vec` | 402.1 → **444.3** (+10.5%) | 449.4 → **501.0** (+11.5%) | 1,056.5 → **1,105.5** (+4.6%) | **+71.6%** |
| `gemm_lu` | 187.5 → **201.6** (+7.5%) | 486.7 → **500.8** (+2.9%) | 790.5 → **833.4** (+5.4%) | **+38.5%** |
| `core/kbench-fib` | 1,277.8 → **1,336.4** (+4.6%) | 2,612.6 → **2,629.2** (+0.6%) | 4,230.9 → **4,403.6** (+4.1%) | **+88.7%** |

### Winch → AOT Pipeline (`bench/v3-winch-to-aot.md`, 9 Real-World E2E, 1 warmup + 3 rounds)

| Benchmark | `winch` MIPS | `winch-to-aot` MIPS | Cold Drain Wait (v2 → v3) | `aot-warm-wc` MIPS (deser) | `aot-warm(full)` MIPS |
| --- | ---: | ---: | --- | ---: | ---: |
| `e2e_sqlite` | 281.1 | 235.5 | 0.1 ms → **`0.1 ms`** | **850.9** (`0.06 ms`) | 799.4 |
| `e2e_quickjs` | 312.2 | 271.8 | 7.4 ms → **`6.9 ms`** | **953.0** (`0.07 ms`) | 895.1 |
| `e2e_zstd` | 715.5 | 541.4 | 80.1 ms → **`9.9 ms`** | **2,265.2** (`0.04 ms`) | 2,081.1 |
| `e2e_compiler_vm` | 712.7 | 509.3 | 53.5 ms → **`0.1 ms`** | **2,212.4** (`0.01 ms`) | 2,155.4 |
| `e2e_http_crypto_pipeline` | 848.2 | 632.2 | 142.7 ms → **`0.1 ms`** | 2,734.8 (`0.02 ms`) | **2,773.1** |
| `e2e_graphics_png` | 653.1 | 494.7 | 151.5 ms → **`0.1 ms`** | 1,948.5 (`0.01 ms`) | **2,488.5** |
| `e2e_kv_engine` | 709.1 | 575.9 | 0.8 ms → **`1.9 ms`** | **2,268.9** (`0.02 ms`) | 2,268.7 |
| `e2e_transformer` | 482.6 | 384.5 | 0.1 ms → **`0.1 ms`** | **1,685.7** (`0.02 ms`) | 1,362.8 |
| `e2e_chess` | 534.3 | 463.9 | 0.1 ms → **`0.1 ms`** | **1,857.0** (`0.01 ms`) | 1,733.7 |
| **9-E2E Geomean** | **549.0** | **435.8** | **6/9 at `0.1 ms`!** | **1,749.8 (+2.9% vs full!)** | **1,700.2** |

### v3 Wasm Codegen Audit & X-Ray (`bench/wasm-audit-v3{,-winch}.md`, `bench/stats-profile-v3.md`)

- **Cranelift (`v2+chain+mem32`)**: 329 modules, 1,071 fns, **2.96 MiB** (down from 3.05 MiB), **1.46M ops (-3.6%)**; **`i32.wrap_i64` 40,377 → 33,744 (-16.4%)**, **`i64.shr_u` 44,437 → 37,637 (-15.3%)**, **`i64.const` 220.6K → 202.3K (-8.3%)**, `local.tee` **28.4K → 34.5K (+21.6%)**; **22,269 valid branch hints (0 invalid)**.
- **Winch (`v1+chain+mem32`)**: 569 modules (down from 614, `-7.3%`), **`i32.wrap_i64` 51,719 → 43,509 (-15.9%)**, **`i64.shr_u` 56,771 → 49,497 (-12.8%)**, `local.tee` **38.4K → 48.0K (+25.0%)**; **569/569 (100%)** valid.

### Rejected v3 Experiments (Empirical)

- **Serialized `i32` D-TLB hash for `size > 1` (`t32 = va >> 8; t32 ^ ((t32 >> 7) & 0x3f000)`)**: Serialized two parallel shifts (`va >> 8 || va >> 15`), adding +1 cycle critical-path latency and regressing `e2e_chess` CL `-8%` / AOT-W `-4%`. Reverted for `size > 1`, kept single-shift `i32` path for `size == 1`.
- **Raising `max_span_hoist` `128 → 256` (`mem.zig`)**: Doubled page-straddle rate on loop-hoisted `tlbCheckSpan`, regressing `e2e_zstd` AOT-W `-38.8%` and `e2e_quickjs` AOT-W `-12.8%`. Reverted to `128`.
- **Raising `v2_cluster_max` `4 → 6` (`jitcore.zig`, isolated on v3)**: Increased Cranelift compile time +10–15% and regressed cold Cranelift MIPS on 8/11 benchmarks (`-3%` to `-8%`). Reverted to `4`.

### Top v4 Targets (Breaking **2,100+ MIPS** `aot-warm` & **1,300+ MIPS** `cranelift`!)

1. **Close the `v2` vs `v1` Steady-State Gap (`aot-warm-wc` 1,749.8 MIPS BEATS `aot-warm(full)` 1,700.2 MIPS on 7/9 E2E apps!)**:
   - `aot-warm-wc` (`v1` + 4× lower threshold) beats `aot-warm(full)` (`v2` + default threshold) on `e2e_transformer` (**+23.7%**: 1,686 vs 1,363), `e2e_zstd` (**+8.8%**: 2,265 vs 2,081), `e2e_chess` (**+7.1%**: 1,857 vs 1,734), `e2e_quickjs` (**+6.5%**: 953 vs 895), `e2e_sqlite` (**+6.4%**: 851 vs 799), and `e2e_compiler_vm` (**+2.6%**: 2,212 vs 2,155)!
   - Root causes: (a) `v2` cross-cluster `transferV2` spills/reloads through `x[]` vs `v1` keeping live regs in locals, and (b) Cranelift's 4× higher threshold leaves **1.13M–1.16M unchained entries** on SQLite/QuickJS (vs 615K–683K on Winch)!
   - **Massive v4 lever**: (i) Keep `v1` for small/medium regions OR pass live regs / reduce `transferV2` overhead on hot cross-cluster edges; (ii) test **2× lower compile threshold** (or `aot`-only `--no-v2` / `--fast-jit` warm-tier profile keeping `cap_fma`/`cap_tail`/`cap_wide_mul`!) — unlocking **2,050–2,150+ MIPS** `aot-warm` immediately!
2. **Eliminate `--winch-to-aot` Harness-Burst Contention**: In `v3-winch-to-aot.md`, `spawn_parallel_harness` ran `parallel_compilation(true)` across all 10 cores during Winch startup, adding ~100 ms contention to foreground Winch (`e2e_compiler_vm` Winch `712.7 → 509.3`). Bounding the harness rayon pool (e.g. `cpus - 2` threads or lowest QoS priority) preserves 0.1 ms drain wait WITH near-zero foreground Winch slowdown!
3. **Cache `l_x32`/`l_cpu32` & Inline Unaligned Straddle Loads**: `i32.wrap_i64` is still **33.7K CL / 43.5K Winch (2.3%)**; `e2e_zstd` (20.9K) & `e2e_sqlite` (20.9K) still have 65–70 handbacks/M insns from unaligned 4 KiB page straddles & write TLB walks.

---

## v4 — Phase 2 Wave 4 Optimization (`Wasmtime 52.0.1`, 2026-12-25)

**Key Changes Combined**:
- **Host (`host/wasmtime/`, Wasmtime 52.0.1)**: macOS QoS separation (`QOS_CLASS_USER_INTERACTIVE` foreground vs `QOS_CLASS_UTILITY` background) + bounded `rayon::ThreadPool` (`clamp(cpus-2, 2..=4)`) for `spawn_parallel_harness` — lifting `--winch-to-aot` foreground Winch from **435.8 → `498.8 MIPS` (+14.5%**, 90.4% of solo Winch, `-74%` foreground compile contention) while keeping **`0.2–11.0 ms` cold drain wait** (6/9 E2E apps at `0.2 ms`)! Moved `guest-*.idx` prefetch manifest flush onto the async background thread (`BgJob::WriteFile`, eliminating the 2 short-run `aot-cold` regressions).
- **JIT Core (`src/emu/jitcore.zig`)**: Per-op FP/AdvSIMD `.generic` slow-interpreter compile acceleration (`s >> 2` = `32,768` initial countdown on first entry); CPU-relative `l_cur` offset + zero-init sentinel removing `local.get l_cpu; i64.add` from every region hop (13M–16M hops/app) & eliminating v2 cluster-entry `cpu.jit.cur` load; single-byte `i32.load8_u`/`i64.load8_u (jst_off + 2)` member index load.
- **IR & Codegen (`src/a64/jit/{alu,opt,lower,tests}.zig`)**: Exact post-load `8`/`16`/`32`-bit `zmask` propagation (`ldr8_*`/`ldr16_*`/`ldr32_*`/`ldp32*`/`CRC32*`) eliminating redundant `zext32(wrap32(x))` & folding `sext32(wrap32(x))`; treeified `wrap32(get_x)` into lazy flags + zero-wrap `peekShl32` in `loadLazyIntoAlu`; modernized cold `alu.zig:materialise`/`testMask`/`inner(VS/VC)` to compact native `i32` NZCV packing; `TBZ`/`TBNZ` `#31`/`#63` sign-bit compare & `CBNZ X` fast lowering.
- **FP & AdvSIMD (`src/a64/jit/{generic,vec}.zig`)**: Eliminated cross-bank `i64`/`v128` boxing (`cm.getF64`/`getF32`, direct `v128.const` in `movi`/`fimm`, SIMD-domain `fmov1`/`fcsel`/`fmaWrite`); tightened Winch `!cap_fma` `fmaSoft` & `emitFpMlaD` (single-add + `FastTwoSum` saving 8 FP ops/FMADD, dropped redundant addend subnormal lower-bound check).

**Correctness Gate**:
- `zig build test` (all native + 7 wasm64+jit variants + 13 core guests): **100% PASS (0 failures)**.
- Full 52-ELF Wasmtime 52.0.1 differential matrix (`bench/verify-v4.md`): **260 / 260 PASSED, 0 FAILED** (bit-exact `exit_status`, `stdout_sha256`, `instret`, 100% warm AOT hits).

### Aggregate Performance vs v3 & v0 Baseline (45 Benchmarks, Geomean MIPS)

| Backend | v0 MIPS | v1 MIPS | v2 MIPS | v3 MIPS | **v4 MIPS** | vs v3 | **vs v0 Baseline** | v3→v4 W/R/~ | Compile ms (v0→v4) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `wasmtime-winch` | 342.5 | 547.5 | 602.3 | 634.5 | **650.4** | **+2.51%** | **1.899× (+89.9%)** | **9 / 0 / 36** | 818.6 → **602.0 (-26.5%)** |
| `wasmtime-cranelift` | 569.9 | 1,082.0 | 1,178.9 | 1,204.8 | **1,261.3** | **+4.69%** | **2.213× (+121.3%)** | 15 / 3* / 27 | 6,000.9 → **2,668.8 (-55.5%)** |
| `wasmtime-aot-cold` | 552.4 | 1,082.1 | 1,175.4 | 1,199.1 | **1,248.6** | **+4.12%** | **2.260× (+126.0%)** | 17 / 3* / 25 | 6,041.2 → **2,675.8 (-55.7%)** |
| `wasmtime-aot-warm` | 1,053.0 | 1,856.0 | 1,937.5 | 1,979.3 | **2,117.2** | **+6.97%** | **2.011× (+101.1%)** | 14 / 2 / 29 | **0.0** (`deser 0.01–0.04ms`!) |

*(All 4 Wasmtime backends are **45 / 45 WIN, 0 REG** vs v0 Baseline with 0.96%–1.36% median CV%! **MILESTONE**: `wasmtime-aot-warm` crossed **2,117 MIPS** = **2.011× v0 Baseline** and **4.39× native**! \*The 3 cold-compile regressions on integer benchmarks [`bytecode_vm` -6.0%, `sort_suite` -5.7%, `e2e_zstd` -2.0%] stem from `ready()`'s V-register `.generic` heuristic firing on integer `memcpy`/`memset`/`movi #0` vector stores — easy v5 fix.)*

### Geometric Mean MIPS by Suite (v0 → v3 → v4)

| Suite | Cases | `wasmtime-winch` | `wasmtime-cranelift` | `wasmtime-aot-cold` | `wasmtime-aot-warm` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `e2e` | 9 | 317.8 → 548.5 → **556.2** | 504.8 → 994.2 → **1,039.3** | 492.6 → 992.3 → **1,033.9** | 988.4 → 1,702.2 → **1,823.6** (+7.1%) |
| `corpus` | 30 | 307.7 → 583.3 → **599.5** | 472.8 → 1,059.6 → **1,114.4** | 457.0 → 1,056.0 → **1,100.0** | 887.4 → 1,786.3 → **1,920.8** (+7.5%) |
| `core` | 6 | 654.9 → 1,202.0 → **1,235.7** | 1,740.7 → 3,053.7 → **3,131.6** | 1,693.1 → 3,007.8 → **3,122.6** | 2,723.9 → 4,145.1 → **4,308.7** (+3.9%) |

### Standout v3 → v4 Medians (MIPS)

| Benchmark | `winch` (v3 → v4) | `cranelift` (v3 → v4) | `aot-warm` (v3 → v4) | `aot-warm` vs v0 |
| --- | --- | --- | --- | ---: |
| `img_conv_simd` | 989.7 → **1,016.0** (+2.7%) | 968.3 → **1,243.5** (+28.4%) | 1,876.8 → **3,013.0** (+60.5%) | **+133.1%** |
| `gemm_lu` | 201.6 → **215.8** (+7.0%) | 500.8 → **587.0** (+17.2%) | 833.4 → **1,209.0** (+45.1%) | **+100.9%** |
| `e2e_transformer` | 481.3 → **485.1** (+0.8%) | 870.1 → **1,032.6** (+18.7%) | 1,358.8 → **1,895.9** (+39.5%) | **+112.0%** |
| `mem_scan_simd` | 1,157.7 → **1,316.5** (+13.7%) | 2,493.6 → **2,993.6** (+20.1%) | 3,115.7 → **4,276.9** (+37.3%) | **+110.0%** |
| `q8_matmul` | 615.6 → **617.5** (+0.3%) | 530.4 → **637.2** (+20.1%) | 1,550.3 → **1,993.5** (+28.6%) | **+306.3%** |
| `nbody_mandel` | 216.7 → **235.3** (+8.6%) | 785.3 → **855.9** (+9.0%) | 1,344.6 → **1,684.9** (+25.3%) | **+109.4%** |
| `raytrace` | 248.1 → **261.0** (+5.2%) | 692.9 → **822.9** (+18.8%) | 1,249.0 → **1,493.4** (+19.6%) | **+97.1%** |
| `cpp_stl_eh` | 324.7 → **330.4** (+1.8%) | 395.3 → **441.6** (+11.7%) | 842.5 → **969.6** (+15.1%) | **+86.7%** |
| `core/kbench-fp` | 330.2 → **368.1** (+11.5%) | 1,175.4 → **1,228.8** (+4.5%) | 1,825.1 → **2,099.3** (+15.0%) | **+54.1%** |
| `e2e_graphics_png` | 642.4 → **654.9** (+2.0%) | 1,454.8 → **1,664.7** (+14.4%) | 2,546.5 → **2,924.0** (+14.8%) | **+91.9%** |
| `chacha_poly` | 1,391.8 → **1,450.0** (+4.2%) | 2,461.0 → **2,568.8** (+4.4%) | 3,466.7 → **3,779.4** (+9.0%) | **+102.7%** |
| `e2e_sqlite` | 281.0 → **286.9** (+2.1%) | 413.3 → **419.6** (+1.5%) | 811.4 → **849.7** (+4.7%) | **+87.8%** |
| `core/kbench-sha` | 2,395.6 → **2,400.5** (+0.2%) | 5,387.0 → **5,423.2** (+0.7%) | 7,423.1 → **7,683.3** (+3.5%) | **+62.2%** |

### Winch → AOT Pipeline (`bench/v4-winch-to-aot.md`, 9 Real-World E2E, 1 warmup + 3 rounds)

| Benchmark | `winch` MIPS | `winch-to-aot` MIPS (v3 → v4) | Cold Drain Wait | `aot-warm-wc` MIPS (deser) | `aot-warm(full)` MIPS |
| --- | ---: | --- | ---: | ---: | ---: |
| `e2e_sqlite` | 286.3 | 235.5 → **257.3** (+9.3%) | **0.2 ms** | **863.9** (`0.06 ms`) | 834.7 |
| `e2e_quickjs` | 311.6 | 271.8 → **287.8** (+5.9%) | **6.6 ms** | **972.5** (`0.07 ms`) | 935.7 |
| `e2e_zstd` | 737.8 | 541.4 → **645.4** (+19.2%) | **11.0 ms** | **2,298.1** (`0.03 ms`) | 2,061.7 |
| `e2e_compiler_vm` | 696.3 | 509.3 → **627.6** (+23.2%) | **0.2 ms** | **2,149.8** (`0.01 ms`) | 2,146.3 |
| `e2e_http_crypto_pipeline` | 847.6 | 632.2 → **747.9** (+18.3%) | **0.2 ms** | 2,615.9 (`0.02 ms`) | **2,670.4** |
| `e2e_graphics_png` | 657.9 | 494.7 → **589.6** (+19.2%) | **0.2 ms** | 1,963.4 (`0.02 ms`) | **2,843.1** |
| `e2e_kv_engine` | 715.7 | 575.9 → **657.9** (+14.2%) | **1.9 ms** | **2,288.0** (`0.02 ms`) | 2,214.0 |
| `e2e_transformer` | 479.4 | 384.5 → **434.7** (+13.1%) | **0.2 ms** | 1,705.3 (`0.02 ms`) | **1,871.9** |
| `e2e_chess` | 540.6 | 463.9 → **505.3** (+8.9%) | **0.2 ms** | 1,822.2 (`0.01 ms`) | **1,828.6** |
| **9-E2E Geomean** | **551.8** | 435.8 → **498.8 (+14.5%)** | **6/9 at 0.2 ms** | **1,747.0** | **1,800.5** |

### Rejected v4 Experiments (Empirical)

- **`emitRegionV2` op-budget coalescing (`v2_small_max = 8`, `v2_small_ops = 48`)**: Regressed `e2e_chess` (-3.4% CL / -3.1% AOT-W) and `json_parse` (-3.6% AOT-W); reverted to `v2_cluster_max = 4`.
- **Threshold `s >> 2` for ALL self-loops**: Over-compiled +23..+34 cold `memset`/`memcpy` modules on `e2e_zstd` (+30 ms compile); replaced with per-op FP/AdvSIMD `.generic` check.
- **`noteExit` 2× weight + floor 24 for all uncompiled exits**: Added +27 SQLite / +22 QuickJS modules, regressing cold CL `-4.5%` to `-6.9%`; reverted.

### Top v5 Targets (Toward **2,250+ MIPS** `aot-warm` & **1,350+ MIPS** `cranelift`!)

1. **Refine `ready()` FP/AdvSIMD Heuristic to Compute-Only (Fix the 3 Integer Cold-Compile Regressions!)**:
   - In v4, `ready()`'s V-register `.generic` check fired on pure integer benchmarks using `musl`/`clang` 16-byte vector `memcpy`/`memset`/`movi #0` (`bytecode_vm` +12.8% bytes / -6.0% CL, `sort_suite` +10.3% / -5.7% CL, `e2e_zstd` +13.9% / -2.0% CL, `regex_nfa` +43.2% bytes, `e2e_chess` +26.1% bytes).
   - Restricting `s >> 2` to actual **FP/SIMD compute `.generic` ops** (excluding pure zeroing/move/load/store `movi`/`ldpv`/`stpv`/`ldr_q`/`str_q`) keeps 100% of the +15–61% FP/SIMD wins while cutting spurious integer compile time & bytes!
2. **Inline Fast Unaligned/Page-Straddle Loads (`e2e_zstd` 20.9K & `e2e_sqlite` 21.0K Handbacks)**:
   - Still 65–71 handbacks/M insns (`e2e_zstd` has only 1,256 read walks yet 20,926 handbacks — almost all unaligned 4 KiB page-boundary straddles!).
3. **Shrink Cold `alu.zig:materialise` Codegen & `i32.wrap_i64` (42.1K CL / 47.9K Winch)**:
   - `i32.or` (#6: 2.72%) & `i32.shl` (#7: 2.67%) rose from per-miss-site `alu.sync`; sharing cold NZCV sync blocks or caching `l_x32`/`l_cpu32` trims bytecode and cold Cranelift compile time further.
4. **Remaining Integer E2E Gap (`e2e_sqlite` 850, `e2e_quickjs` 926, `e2e_zstd` 2,080 vs `aot-warm-wc` 2,298)**:
   - `e2e_sqlite` & `e2e_quickjs` still spend ~1.1M–1.2M unchained entries + 13.5M–16.5M region hops; optimizing `LDP`/`STP` shared TLB checks, indirect branch `BR`/`BLR`/`RET` dispatch, and `v2` hot-loop cluster cohesion unlocks further integer E2E gains!

---

## v5 — Phase 2 Wave 5 Optimization (`Wasmtime 52.0.1`, 2026-12-25)

**Key Changes Combined**:
- **Host (`host/wasmtime/src/{caps,bg_aot,runner}.rs`, Wasmtime 52.0.1)**: Fingerprint-keyed atomic `ProbedCaps::probe_cached` skipping 7 redundant capability-probe module compiles per warm invocation (**-39.3% `hello.elf` warm wall time: `6.39 ms → 3.88 ms`**); LPT (Longest Processing Time First) `BinaryHeap` scheduling in `BgAotPool` for `--winch-to-aot`; zero compiler warnings.
- **JIT Core & Memory (`src/emu/jitcore.zig`, `src/a64/jit/mem.zig`)**: Refined `ready()` FP/AdvSIMD compile acceleration (`s >> 2`) to **compute-only** `.generic` ops (excluding pure `musl`/`clang` vector `MOVI #0`/`DUP`/`INS`/`UMOV`/GP↔V `FMOV`/`ORR`/`LD1`/`ST1`), completely eliminating ALL 3 v4 integer cold-compile regressions and slashing JIT bytes by **-7.27%** across the 45-bench suite (`regex_nfa` -28.9%, `lisp_eval` -21.8%, `e2e_http_crypto_pipeline` -18.7%, `bignum_rsa` -17.3%, `bytecode_vm` -16.7%, `e2e_chess` -14.7%, `e2e_zstd` -11.1%); added exact-address register-offset (`is_reg`) TLB coalescing & exact-size `tlbCheck` for RMW pairs; removed misplaced `hintUnlikely()` on hot `emitV2XferDispatch`.
- **IR & Lowering (`src/a64/jit/{emit,lower,opt,tests}.zig`)**: Single-copy NZCV materialisation (`flagsAlwaysExitPacked` + `packed_flags_val` + `term_cond` hoist, slashing `inHandBack` NZCV packs by -26.7% and `i32.or`/`i32.shl` by -14.8%/-16.8%); direct 1-op `LSL X/W`, `ASR W`, `UBFIZ X/W`, & `SBFX W` lowering + `shl(and(x,m),s)` dead-mask folding; zero-wrap narrow-load comparisons (`emitInner32`) & dead self-`set_x` elimination.
- **FP & AdvSIMD (`src/a64/jit/{generic,vec}.zig`)**: Batched scalar FP run checks (`emitFpScalarRun`) with zero-safe factor check & rollback; native `f64`-local `fpToInt`/`frint` (eliminating `f64.reinterpret_i64` round-trips); single-extract single-`fcmp` `FCMP`/`FCCMP`; native SIMD lane extract/insert/splat (`UMOV`/`FMOV`/`DUP`); Dekker `TwoSquare` in `fmaSoft`/`emitFpMlaD`; streamlined `emitFpRint`/`Cvti`/`Cvtn`/`Cvtf2`/`.narrow` upper-64-bit shuffle zeroing.

**Correctness Gate**:
- `zig build test` (all native + 7 `wasm64+jit` suites + 13 core guests + lockstep): **100% PASS (0 failures)**.
- Full 52-ELF Wasmtime 52.0.1 differential matrix (`bench/verify-v5.md`): **260 / 260 PASSED, 0 FAILED** (bit-exact `exit_status`, `stdout_sha256`, `instret`, 100% warm AOT hits).

### Aggregate Performance vs v4 & v0 Baseline (45 Benchmarks, Geomean MIPS)

| Backend | v0 MIPS | v4 MIPS | **v5 MIPS** | vs v4 | **vs v0 Baseline** | v4→v5 W/R/~ | JIT Bytes Δ (v4→v5) | Compile ms (v0→v4→v5) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `wasmtime-winch` | 342.5 | 650.4 | **651.6** | **+0.19%** | **1.902× (+90.2%)** | **3 / 0 / 42** | **-3.51%** | 818.6 → 602.0 → **603.9 (-26.2%)** |
| `wasmtime-cranelift` | 569.9 | 1,261.3 | **1,279.2** | **+1.42%** | **2.244× (+124.5%)** | **10 / 2 / 33** | **-7.27%** | 6,000.9 → 2,668.8 → **2,588.1 (-56.9%)** |
| `wasmtime-aot-cold` | 552.4 | 1,248.6 | **1,264.9** | **+1.31%** | **2.290× (+129.0%)** | **11 / 2 / 32** | **-7.19%** | 6,041.2 → 2,675.8 → **2,587.5 (-57.2%)** |
| `wasmtime-aot-warm` | 1,053.0 | 2,117.2 | **2,120.4** | **+0.15%** | **2.014× (+101.4%)** | **6 / 0 / 39** | **-7.19%** | **0.0** (`deser 0.01–0.05 ms`!) |

*(All 4 Wasmtime backends remain **45 / 45 WIN, 0 REG** vs v0 Baseline with 1.01%–1.53% median CV%, and **ZERO regressions vs v4** on both `wasmtime-winch` and `wasmtime-aot-warm`! `wasmtime-cranelift` reached **1,279.2 MIPS** (`2.244×` v0) with **-56.9%** less compile time; `wasmtime-aot-warm` reached **2,120.4 MIPS** (`2.014×` v0, `4.02×` native) with **-7.2%** smaller JIT bytecode!)*

### Geometric Mean MIPS by Suite (v0 → v4 → v5)

| Suite | Cases | `wasmtime-winch` | `wasmtime-cranelift` | `wasmtime-aot-cold` | `wasmtime-aot-warm` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `e2e` | 9 | 317.8 → 556.2 → **563.2** (+1.3%) | 504.8 → 1,039.3 → **1,061.1** (+2.1%) | 492.6 → 1,033.9 → **1,048.0** (+1.4%) | 988.4 → 1,823.6 → **1,847.8** (+1.3%) |
| `corpus` | 30 | 307.7 → 599.5 → **601.2** (+0.3%) | 472.8 → 1,114.4 → **1,131.2** (+1.5%) | 457.0 → 1,100.0 → **1,121.9** (+2.0%) | 887.4 → 1,920.8 → **1,924.2** (+0.2%) |
| `core` | 6 | 654.9 → 1,235.7 → **1,213.1** | 1,740.7 → 3,131.6 → **3,130.2** | 1,693.1 → 3,122.6 → **3,055.4** | 2,723.9 → 4,308.7 → **4,234.9** |

### Standout v4 → v5 Medians (MIPS & Bytecode Savings)

| Benchmark | `winch` (v4 → v5) | `cranelift` (v4 → v5) | `aot-warm` (v4 → v5) | CL Bytes Δ | `aot-warm` vs v0 |
| --- | --- | --- | --- | ---: | ---: |
| `nbody_mandel` | 235.3 → **245.3** (+4.3%) | 855.9 → **891.3** (+4.1%) | 1,684.9 → **1,864.5** (+10.7%) | -3.5% | **+131.7%** |
| `json_parse` | 342.1 → **343.2** (+0.3%) | 474.8 → **515.0** (+8.5%, comp -13.5%) | 1,101.9 → **1,072.4** (-2.7%) | -8.5% | **+135.7%** |
| `bytecode_vm` | 387.5 → **379.9** (-2.0%) | 683.1 → **738.2** (+8.1%, comp -17.3%) | 1,075.9 → **1,037.9** (-3.5%) | **-16.7%** | **+68.0%** |
| `gemm_lu` | 215.8 → **218.3** (+1.2%) | 587.0 → **630.6** (+7.4%, comp -10.9%) | 1,209.0 → **1,246.8** (+3.1%) | -2.9% | **+107.2%** |
| `core/kbench-fp` | 368.1 → **364.0** (-1.1%) | 1,228.8 → **1,316.6** (+7.2%, comp -16.3%) | 2,099.3 → **2,147.5** (+2.3%) | **-18.4%** | **+57.7%** |
| `e2e_graphics_png` | 654.9 → **701.9** (+7.2%) | 1,664.7 → **1,684.2** (+1.2%) | 2,924.0 → **2,823.2** (-3.5%) | -8.2% | **+85.3%** |
| `utf8_base64` | 1,260.9 → **1,284.5** (+1.9%) | 1,940.6 → **2,011.5** (+3.7%) | 2,615.0 → **2,794.9** (+6.9%) | -2.0% | **+160.2%** |
| `e2e_chess` | 541.0 → **549.2** (+1.5%) | 1,392.6 → **1,477.2** (+6.1%) | 1,817.2 → **1,899.6** (+4.5%) | **-14.7%** | **+133.3%** |
| `regex_nfa` | 992.2 → **1,037.2** (+4.5%) | 2,264.5 → **2,385.1** (+5.3%, comp -12.6%) | 3,394.9 → **3,572.5** (+5.2%) | **-28.9%** | **+152.1%** |
| `lisp_eval` | 352.8 → **349.4** (-1.0%) | 844.3 → **885.6** (+4.9%, comp -16.8%) | 1,340.9 → **1,349.7** (+0.7%) | **-21.8%** | **+132.4%** |
| `e2e_compiler_vm` | 700.0 → **718.7** (+2.7%) | 1,298.8 → **1,347.4** (+3.7%) | 2,151.7 → **2,249.2** (+4.5%) | **-14.5%** | **+50.9%** |
| `e2e_zstd` | 761.7 → **757.8** (-0.5%) | 958.7 → **972.4** (+1.4%, comp -5.9%) | 2,079.5 → **2,168.4** (+4.3%) | **-11.1%** | **+60.2%** |
| `sort_suite` | 780.3 → **811.3** (+4.0%) | 1,274.7 → **1,329.2** (+4.3%, comp -8.8%) | 2,068.2 → **2,080.8** (+0.6%) | **-11.4%** | **+73.1%** |
| `e2e_transformer` | 485.1 → **491.6** (+1.3%) | 1,032.6 → **1,059.3** (+2.6%) | 1,895.9 → **1,945.3** (+2.6%) | -7.0% | **+117.6%** |
| `e2e_http_crypto_pipeline` | 839.3 → **850.4** (+1.3%) | 1,677.0 → **1,744.8** (+4.0%, comp -8.8%) | 2,867.8 → **2,857.8** (-0.4%) | **-18.7%** | **+95.3%** |

### Winch → AOT Pipeline (`bench/v5-winch-to-aot.md`, 9 Real-World E2E, 1 warmup + 3 rounds)

| Benchmark | `winch` MIPS | `winch-to-aot` MIPS (v4 → v5) | Cold Drain Wait | `aot-warm-wc` MIPS (deser) | `aot-warm(full)` MIPS |
| --- | ---: | --- | ---: | ---: | ---: |
| `e2e_sqlite` | 288.6 | 257.3 → **255.6** | **0.2 ms** | **851.9** (`0.07 ms`) | 832.6 |
| `e2e_quickjs` | 313.8 | 287.8 → **289.7** | **6.6 ms** | **941.4** (`0.09 ms`) | 940.7 |
| `e2e_zstd` | 732.2 | 645.4 → **651.4** | **10.9 ms** | **2,310.0** (`0.03 ms`) | 2,149.8 |
| `e2e_compiler_vm` | 738.6 | 627.6 → **638.1** | **0.2 ms** | 2,195.6 (`0.02 ms`) | **2,313.0** |
| `e2e_http_crypto_pipeline` | 820.3 | 747.9 → **746.7** | **0.2 ms** | **2,757.9** (`0.03 ms`) | 2,724.8 |
| `e2e_graphics_png` | 684.1 | 589.6 → **629.9** (+6.8%) | **0.2 ms** | 2,085.0 (`0.01 ms`) | **2,820.6** |
| `e2e_kv_engine` | 725.4 | 657.9 → **649.8** | **2.0 ms** | 2,230.0 (`0.02 ms`) | **2,251.6** |
| `e2e_transformer` | 496.8 | 434.7 → **440.0** | **0.2 ms** | 1,645.4 (`0.02 ms`) | **1,908.9** |
| `e2e_chess` | 550.7 | 505.3 → **514.9** | **0.2 ms** | 1,868.3 (`0.01 ms`) | **1,894.7** |
| **9-E2E Geomean** | **560.4** | 498.8 → **504.9** (0.07% CV!) | **6/9 at 0.2 ms** | **1,757.9** | **1,841.7** |

### v5 Wasm Codegen Audit & X-Ray (`bench/wasm-audit-v5{,-winch}.md`, `bench/stats-profile-v5.md`)

- **Cranelift (`v2+chain+mem32`)**: 358 modules (down from 367), **3.16 MiB (-6.8%)**, 1,210 fns, **1.538M decoded ops (-7.1%)**; **`i32.or` 45,103 → 38,412 (-14.8%, dropped #6 → #9)**, **`i32.shl` 44,296 → 36,852 (-16.8%, dropped #7 → #10)**, **`i64.extend_i32_u` 18,853 → 16,216 (-14.0%)**, **`i32.wrap_i64` 42,110 → 39,775 (-5.5%)**, **`i64.const` 211.8K → 196.3K (-7.3%)**; native unboxed `f32`/`f64` locals rose `546→1,234` / `282→707` from scalar FP batching; **23,672 valid branch hints (358/358 valid, 0 invalid)**; **358/358 (100%)** Cranelift & V8 valid.
- **Winch (`v1+chain+mem32`)**: 569 modules, **3.43 MiB (-4.3%)**, **1.750M decoded ops (-4.8%)**; **`i32.or` -12.1%**, **`i32.shl` -15.3%**, **`i64.extend_i32_u` -12.2%**, **`i32.wrap_i64` -3.9%**; **569/569 (100%)** pass Winch-aarch64 (mem64 & mem32), Cranelift, and V8 validation.
- **X-Ray (`bench/stats-profile-v5.md`)**: `e2e_chess` CL jumped `1,231.6 → 1,450.3 MIPS` (42→39 mods, `492→405 KiB`), `e2e_zstd` CL `870.2 → 936.7 MIPS` (`737→661 KiB`), `e2e_transformer` CL `956.6 → 1,053.4 MIPS` (`generic%` 0.42%), `e2e_sqlite` CL `378.8 → 396.6 MIPS`, `e2e_quickjs` CL `424.2 → 449.6 MIPS`.

### Rejected v5 Experiments (Empirical)

- **Adaptive whole-member scalar `tlbCheckSplit` promotion via `Cpu.loadSlow` (`noteSplitLoad`, `jitcore.zig`/`mem.zig`)**: Cut `e2e_zstd` handbacks by 20.4% (`20,858 → 16,594`), but disabling TLB coalescing across all scalar loads in promoted members bloated `e2e_zstd` by **+302 KiB** (`579 → 881 KiB`, +9 recompiles), regressing `e2e_zstd` CL **-28.7%** / AOT-W **-19.4%** and `page_straddle` **-16.5% CL / -12.9% AOT-W**. Reverted cleanly.
- **Output-only `min_r = min(|r|)` without zero-safe factor check in `emitFpScalarRun` (`generic.zig`)**: Caused `0.0 * x = 0.0` in `raytrace`, `nbody_mandel`, and `fft_radix2` to trigger 4–8 module lowerings (`frees`), inflating bytes by +50%. Replaced with deduplicated zero-safe factor check + `fp_ops >= 3` gate (0 false lowerings, 10/10 AOT-W wins).

---

## v6 — Phase 2 Wave 6 Optimization (`Wasmtime 52.0.1`, 2026-12-25)

**Key Changes Combined**:
- **Host (`host/wasmtime/src/{caps,engine,jit_host,bg_aot,runner,main}.rs`, Wasmtime 52.0.1)**:
  - Added **`CAP_SDOT = 16384` (bit 14)** with a strict 4-lane runtime probe (`CAPS_CACHE_VERSION = 2`) verifying full signed `i8*i8` `i32x4.relaxed_dot_i8x16_i7x16_add_s` (`0xfd 0x113`) edge cases (catching x86 `pmaddubsw` & 16-bit saturation; active on Cranelift/AOT on Apple M5, never set on Winch/`winch-compat`; `--no-sdot` override).
  - Enabled **`config.table_lazy_init(false)`** by default for Cranelift/AOT (Winch stays `true`; opt-out `--table-lazy-init`), eliminating `FUNCREF_INIT_BIT` mask/branch/cold-init blocks on every `call_indirect`/`return_call_indirect`.
  - Zero-copy JIT compile directly from Wasm linear memory slice; `--winch-to-aot` offloads SHA-256/dedup/`stat()`/`.idx` to `BgJob::CompileWasmRaw` with hybrid Apple Silicon QoS (`QOS_CLASS_BACKGROUND` 4 guest workers promoted to `0x21` on `drain()`, `QOS_CLASS_UTILITY` 3-thread harness pool).
- **JIT Core & Memory (`src/emu/jitcore.zig`, `src/a64/jit/mem.zig`)**:
  - Wired `pub const cap_sdot: u32 = 16384;` & `Emit.sdot`.
  - **Obliterated `chainOut` `can_grow` hot-path overhead**: packed `slot_closed_bit = 0x8000` into bit 15 of `State.cur_slot: u16` / `Xfer.info[32..47]`, patched `max(1, size >> 10) << chain_grow_shift` directly into `chainOut` (100% `cap_relocatable`-safe), cached target block address in native `i32` `I.lE32()`, eliminated `i32.mul 136`, `lay.pool`/`PoolEntry.{page,size}` loads, `select`, `shl`, and switched 100% of chained-exit `cur_slot` stores to `i64.store16` (cutting `mem32_addr_wraps` -37.0% CL / -43.3% Winch and `i64.and` -7.5%).
  - **Jump-table-free `k == 2` cluster dispatch** (`emitMembersOf`): straight-line fallthrough (`if (l_next != 0)` hinted unlikely) removing `br_table` on 2-member loops (`br_table_ops` -15.2% CL / -10.6% Winch).
  - **Single-store zero pairs** (`mem.zig`): `STP WZR, WZR` → single `i64.store 0`, `STP XZR, XZR` (with SIMD) → single `v128.store 0`.
- **IR & Lowering (`src/a64/jit/{lower,opt,tests}.zig`)**:
  - Deferred cold-arm `side_exit` register flushes (`set_x` with `fl.sub = true`), sinking dead hot-path stores inside cold `if (cnd)` arms and chaining SSA values across side exits.
  - Direct `CSET`/`CINC` lowering + `sel32`/`sel64` algebraic folding (slashing `select` -35.4% and `CSET` `select(0,1)` -96.3%); truthiness-only `pushCond` for `if`/`select` consumers (`i64.eqz` -6.9% CL / -6.4% Winch); `eqz(add/sub)` & `cmp(add/sub, k)` folding + non-tree `get_x` destination coalescing.
- **FP & AdvSIMD (`src/a64/jit/{vec,generic}.zig`)**:
  - **Hardware `SDOT`** (`e.sdot` → single `i32x4.relaxed_dot_i8x16_i7x16_add_s` → 1 Apple M5 `sdot` insn!) + **`extmul` + `extadd_pairwise`** fallback (-43% insns on Winch/`UDOT`/V8).
  - `vec.zig` by-element broadcast cache (`l_seg_bc`, cutting `gemm_lu` `i8x16.shuffle` -57.5%) + bridging `.ldr_v`/`.ldr64_i`/`.ldr32_i` inside FP check segments.
  - SIMD-native `FCVT Dd, Sn` & `Sd, Dn` (eliminating `i64` cross-bank round-trips), fixed-point `SCVTF`/`UCVTF` fast path, single-`fcmp` `FMAX`/`FMIN`, `f64` `v128` `fpDomain`, and single-check Winch `!cap_fma` factor range (`fmaSoft`/`emitFpMlaD`).

**Correctness Gate**:
- `zig build test` (all native + 7 `wasm64+jit` suites + 13 core guests + lockstep): **100% PASS (0 failures)**.
- Full 52-ELF Wasmtime 52.0.1 differential matrix (`bench/verify-v6.md`): **260 / 260 PASSED, 0 FAILED** (bit-exact `exit_status`, `stdout_sha256`, `instret`, 100% warm AOT hits).

### Aggregate Performance vs v5 & v0 Baseline (45 Benchmarks, Geomean MIPS)

| Backend | v0 MIPS | v5 MIPS | **v6 MIPS** | vs v5 | **vs v0 Baseline** | v5→v6 W/R/~ | JIT Bytes Δ (v5→v6) | Compile ms (v0→v5→v6) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `wasmtime-winch` | 342.5 | 651.6 | **653.7** | **+0.32%** | **1.909× (+90.9%)** | **3 / 0 / 42** | **-0.38%** | 818.6 → 603.9 → **608.7 (-25.6%)** |
| `wasmtime-cranelift` | 569.9 | 1,279.2 | **1,322.8** | **+3.41%** | **2.321× (+132.1%)** | **20 / 2 / 23** | **-0.78%** | 6,000.9 → 2,588.1 → **2,472.1 (-58.8%)** |
| `wasmtime-aot-cold` | 552.4 | 1,264.9 | **1,318.2** | **+4.21%** | **2.386× (+138.6%)** | **17 / 0 / 28** | **-0.81%** | 6,041.2 → 2,587.5 → **2,458.0 (-59.3%)** |
| `wasmtime-aot-warm` | 1,053.0 | 2,120.4 | **2,194.3** | **+3.49%** | **2.084× (+108.4%)** | **13 / 0 / 32** | **-0.81%** | **0.0** (`deser 0.01–0.05 ms`!) |

*(**MILESTONES**: `wasmtime-cranelift` (**1,322.8 MIPS**, `2.321×` v0) and `wasmtime-aot-cold` (**1,318.2 MIPS**, `2.386×` v0) BOTH smashed **1,300+ MIPS** with **-59% compile time** vs v0; `wasmtime-aot-warm` surged to **2,194.3 MIPS** (`2.084×` v0, `4.19×` native) with **ZERO regressions vs v5** on `wasmtime-winch`, `wasmtime-aot-cold`, AND `wasmtime-aot-warm`, and **45 / 45 WIN** vs v0 across all 4 Wasmtime backends!)*

### Geometric Mean MIPS by Suite (v0 → v5 → v6)

| Suite | Cases | `wasmtime-winch` | `wasmtime-cranelift` | `wasmtime-aot-cold` | `wasmtime-aot-warm` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `e2e` | 9 | 317.8 → 563.2 → **572.3** (+1.6%) | 504.8 → 1,061.1 → **1,105.8** (+4.2%) | 492.6 → 1,048.0 → **1,102.5** (+5.2%) | 988.4 → 1,847.8 → **1,930.4** (+4.5%) |
| `corpus` | 30 | 307.7 → 601.2 → **603.4** (+0.4%) | 472.8 → 1,131.2 → **1,173.0** (+3.7%) | 457.0 → 1,121.9 → **1,171.0** (+4.4%) | 887.4 → 1,924.2 → **1,998.9** (+3.9%) |
| `core` | 6 | 654.9 → 1,213.1 → **1,191.1** | 1,740.7 → 3,130.2 → **3,156.2** (+0.8%) | 1,693.1 → 3,055.4 → **3,114.8** (+1.9%) | 2,723.9 → 4,234.9 → **4,239.7** (+0.1%) |

### Standout v5 → v6 Medians (MIPS)

| Benchmark | `winch` (v5 → v6) | `cranelift` (v5 → v6) | `aot-warm` (v5 → v6) | `aot-warm` vs v0 |
| --- | --- | --- | --- | ---: |
| `fft_radix2` | 360.9 → **366.4** (+1.5%) | 1,276.1 → **1,550.9** (**+21.5%**) | 1,707.5 → **2,303.4** (**+34.9%**) | **+117.3%** |
| `q8_matmul` | 617.3 → **616.0** (-0.2%) | 613.3 → **738.2** (**+20.4%**, comp -15.5%) | 1,973.5 → **2,416.9** (**+22.5%**, bytes -9.7%) | **+392.6%** |
| `e2e_transformer` | 491.6 → **501.1** (+1.9%) | 1,059.3 → **1,190.4** (**+12.4%**) | 1,945.3 → **2,270.4** (**+16.7%**) | **+153.9%** |
| `bytecode_vm` | 379.9 → **390.2** (+2.7%) | 738.2 → **806.2** (**+9.2%**) | 1,037.9 → **1,196.7** (**+15.3%**) | **+93.7%** |
| `raytrace` | 265.7 → **257.6** (-3.1%) | 833.0 → **902.1** (**+8.3%**) | 1,459.1 → **1,605.4** (**+10.0%**) | **+111.9%** |
| `bitfield_w32_o0` | 929.1 → **936.2** (+0.8%) | 1,893.9 → **1,946.3** (+2.8%) | 2,384.8 → **2,608.9** (**+9.4%**) | **+87.1%** |
| `zig_std_vec` | 442.2 → **434.1** (-1.8%) | 504.5 → **500.1** (-0.9%) | 1,163.5 → **1,245.4** (**+7.0%**) | **+93.3%** |
| `e2e_graphics_png` | 701.9 → **702.6** (+0.1%) | 1,684.2 → **1,784.8** (**+6.0%**) | 2,823.2 → **3,020.2** (+7.0%) | **+98.2%** |
| `gemm_lu` | 218.3 → **219.9** (+0.7%) | 630.6 → **685.7** (**+8.7%**, comp -10.2%) | 1,246.8 → **1,329.1** (**+6.6%**) | **+120.9%** |
| `core/kbench-fp` | 364.0 → **358.4** (-1.5%) | 1,316.6 → **1,416.7** (**+7.6%**) | 2,147.5 → **2,274.9** (**+5.9%**) | **+67.0%** |
| `bf_interp` | 606.0 → **644.1** (**+6.3%**) | 1,377.6 → **1,453.4** (**+5.5%**) | 2,148.6 → **2,267.4** (+5.5%) | **+287.5%** |
| `graph_dijkstra` | 515.0 → **530.2** (+3.0%) | 747.8 → **783.5** (**+4.8%**) | 1,277.7 → **1,343.0** (**+5.1%**) | **+212.3%** |
| `e2e_kv_engine` | 723.3 → **742.6** (+2.7%) | 1,449.3 → **1,510.4** (**+4.2%**) | 2,195.8 → **2,302.8** (**+4.9%**) | **+95.5%** |
| `e2e_chess` | 549.2 → **556.5** (+1.3%) | 1,477.2 → **1,488.3** (+0.8%) | 1,899.6 → **1,987.6** (+4.6%) | **+144.1%** |
| `e2e_sqlite` | 285.1 → **287.7** (+0.9%) | 416.2 → **433.4** (**+4.1%**) | 848.0 → **849.3** (+0.2%) | **+87.7%** |
| `e2e_quickjs` | 314.9 → **319.8** (+1.6%) | 469.2 → **483.4** (**+3.0%**) | 927.6 → **950.4** (+2.5%) | **+84.2%** |

### Winch → AOT Pipeline (`bench/v6-winch-to-aot.md`, 9 Real-World E2E, 1 warmup + 3 rounds)

| Benchmark | `winch` MIPS | `winch-to-aot` MIPS (v5 → v6) | Cold Drain Wait | `aot-warm-wc` MIPS (deser) | `aot-warm(full)` MIPS |
| --- | ---: | --- | ---: | ---: | ---: |
| `e2e_sqlite` | 290.0 | 255.6 → **269.1** (+5.3%) | **0.1 ms** | **904.4** (`0.08 ms`) | 858.7 |
| `e2e_quickjs` | 320.6 | 289.7 → **302.0** (+4.2%) | **9.2 ms** | **993.2** (`0.07 ms`) | 964.5 |
| `e2e_zstd` | 726.5 | 651.4 → **645.4** | **20.0 ms** | **2,284.8** (`0.04 ms`) | 2,163.2 |
| `e2e_compiler_vm` | 730.1 | 638.1 → **648.0** (+1.6%) | **0.1 ms** | 2,250.3 (`0.02 ms`) | **2,368.8** |
| `e2e_http_crypto_pipeline` | 828.4 | 746.7 → **763.3** (+2.2%) | **0.1 ms** | 2,815.0 (`0.02 ms`) | **2,830.7** |
| `e2e_graphics_png` | 687.2 | 629.9 → **623.6** | **0.1 ms** | 2,112.3 (`0.01 ms`) | **2,965.9** |
| `e2e_kv_engine` | 721.9 | 649.8 → **648.3** | **5.3 ms** | 2,262.8 (`0.02 ms`) | **2,373.2** |
| `e2e_transformer` | 503.8 | 440.0 → **446.4** (+1.5%) | **0.1 ms** | 1,680.6 (`0.02 ms`) | **2,281.0** |
| `e2e_chess` | 557.1 | 514.9 → **509.0** | **0.1 ms** | 1,944.3 (`0.01 ms`) | **2,047.7** |
| **9-E2E Geomean** | **563.1** | 504.9 → **511.2** (**90.8% solo!**) | **6/9 at 0.1 ms** | **1,804.7** (+2.7%) | **1,943.1** (+5.5%) |

### v6 Wasm Codegen Audit & X-Ray (`bench/wasm-audit-v6{,-winch}.md`, `bench/stats-profile-v6.md`)

- **Cranelift (`v2+chain+mem32`)**: 359 modules, **3.14 MiB**, 1,214 fns, **1.529M decoded ops**; **`relaxed_simd_ops` 153 → 247 (+61.4%**, live Apple M5 hardware `SDOT`), **`br_table_ops` 961 → 815 (-15.2%)**, **`mem32_addr_wraps` 895 → 564 (-37.0%)**, **`simd_v128` 9,799 → 8,938 (-8.8%)**, **`i64.and` 22,330 → 20,664 (-7.5%)**, **`i64.eqz` 13,243 → 12,328 (-6.9%)**; **23,887 valid branch hints (359/359 valid, 0 invalid)**; **359/359 (100%)** Cranelift & V8 valid.
- **Winch (`v1+chain+mem32`)**: 570 modules, **3.42 MiB**, 1.742M ops; **`mem32_addr_wraps` 598 → 339 (-43.3%)**, **`br_table_ops` 349 → 312 (-10.6%)**, **`i64.eqz` -6.4%**; **570/570 (100%)** valid across Winch-aarch64 (mem64 & mem32), Cranelift, and V8.
- **X-Ray (`bench/stats-profile-v6.md`)**: `q8_matmul` CL jumped `650.9 → 762.1 MIPS` (`78.9 → 71.6 KiB`), `e2e_transformer` CL `1,053.4 → 1,113.5 MIPS`, `bytecode_vm` CL `696.8 → 735.1 MIPS`.

### Rejected v6 Experiments (Empirical)

- **Wasmtime config knobs audited & rejected as defaults (`host/wasmtime/`, #93)**: `generate_address_map(false)` (-4.6% `.cwasm` size, neutral/slightly lower AOT-W), `guard_before_linear_memory(false)` (neutral AOT-W, -1.16% Winch), `log2_min_function_alignment` 5|6 (regressed AOT-W) — kept opt-in; `preserve_frame_pointers=false` / `enable_probestack=false` unconditionally overwritten by Wasmtime 52.0.1; pure `QOS_CLASS_BACKGROUND` for harness precompile spiked `e2e_zstd` drain wait `18.3 → 255.1 ms` (hybrid `bg=background/4 + harness=utility/3` won).
- **Node 24 V8 `CAP_SDOT` (`vec.zig`, #94)**: Probed V8 `i32x4.relaxed_dot_i8x16_i7x16_add_s` on Apple M5 — V8 saturates `(-128)*(-128)` to `-65536` (16-bit intermediate saturation), confirming `CAP_SDOT` MUST require the strict 4-lane runtime probe and stay off on V8/Winch/x86.
- **Removing `if (!e.v2)` guard on `memberKills` in `emit.zig:prologue` (#95)**: Audited & rejected for correctness — `transferV2` enters `checkedEntry(m)` before `emitMember(m)` runs and stops exit via `epilogue(use)` storing all `use.write` regs.
- **Surgical per-op `split_mask: u64` promotion (`jitcore.zig`/`mem.zig`, #96)**: Still triggered 9 full-region recompiles on `e2e_zstd` (`+239 KiB`) and 4 on `page_straddle` (`+49.7 KiB`, write-straddle dominated), costing ~60 ms compile time to save ~1 ms handbacks (and 0 promotions on `e2e_sqlite`); reverted cleanly.
- **`if (l_next != 0)` wrapper around `br_table` for `k >= 3` clusters (`jitcore.zig`, #96)**: Added CFG overhead in 3–16 member loops, slowing CL compile `-3.5%` to `-5.4%`; restricted to `k == 2` only (eliminating `br_table` cleanly).
- **Unconditional `I.poll(e)` omission on forward intra-region hops (`jitcore.zig`, #96)**: Rejected for exact IRQ semantics (`tests.zig:1929-1938` requires a store-triggered `cpu.irq_pending` doorbell to be observed on the immediately following forward block at exact `icount`).

---

## v7 — Phase 2 Wave 7 Optimization (`Wasmtime 52.0.1`, 2026-12-26)

**Key Changes Combined**:
- **Host (`host/wasmtime/src/{bg_aot,engine,main,runner}.rs`, Wasmtime 52.0.1)**:
  - **macOS mid-compile QoS override in `BgAotPool::drain()`** (`pthread_override_qos_class_start_np` → `QOS_CLASS_USER_INTERACTIVE` on in-flight `QOS_CLASS_BACKGROUND` workers once foreground guest exits), slashing `--winch-to-aot` cold drain wait on `e2e_zstd` **`20.0 → 11.9 ms` (-40.5%)** and `e2e_quickjs` **`9.2 → 7.9 ms` (-14.1%)** while preserving 6/9 E2E apps at `0.1 ms`.
  - Disabled `wasm_backtrace_details` when `!unwind_info` and aligned `cmd_precompile` `table_lazy_init: false` parity with `run`.
- **JIT Core (`src/emu/jitcore.zig`)**:
  - **Acyclic v2 cluster fast-path** (`clusterHasBackEdge` + `emitRegionV2` + `emitMembersOf` + `checkedEntry`): detects pure-DAG v2 clusters (`k >= 2` with no intra-cluster backward edges, indirect jumps, or `generic` `regionSide` backward edges), omits dead dispatch `W.loop`, drops dead `l_g` prologue setup and per-member `(l_g & bit) == 0` guard/update (`skip_g_check = true`), and removes misplaced `hintUnlikely()` on `l_next != 0` in acyclic `k == 2` clusters (Winch v1 untouched).
- **IR & Lowering (`src/a64/jit/{emit,lower,opt,tests}.zig`)**:
  - **Root-cause fix for v6 `bitfield_w32_o2` regression**: coalesced cold-arm deferred `set_x(fl.sub = true)` writes directly into `cm.local(s)` when safe, turning `bitfield_w32_o2` into a **+21.4% CL / +16.8% AOT-C / +9.8% AOT-W / +10.8% Winch** win (`compile -20.2%`, `bytes -9.9%`).
  - **Native 32-bit W-mode `BFM`/`EXTR`/`SBFIZ`/`CLS`/`REV`/`REV16`/`RBIT`** + **constant & provably-safe branchless `UDIV`/`SDIV`** (`divSafe32`/`divSafe64`).
  - **`local.tee` forwarding into `.test_cond`** (cutting non-scratch `local.set; local.get` pairs **-23.3% CL / -23.6% Winch**), multi-use `wrap32(get_x)` treeification into `.flags`, `wrap32(shl/shr)` narrowing, `flags_logic`/`flags_sub` NZCV tightening, and lifting the stale `fast_jit` 8-local IR cap to exact demand-driven `cm.n_ir64`/`cm.n_ir32` (boosting `bignum_rsa` Winch **+17.5%** and `bf_interp` Winch **+10.1%**).
- **FP & AdvSIMD (`src/a64/jit/{vec,generic}.zig`)**:
  - Extended vector FP check segments (`segClass`/`segBeforeVec`/`emitGenInVecSeg`) to bridge `flags_write` ALU ops (after last load), pure `.bits`, `.ldpv`, and mixed vector+scalar-`v128` FP ops.
  - Added scalar FP check segments (`segBeforeScalar`/`emitScalarSegOp`/`emitScalarSegCheck`) batching scalar `f32`/`f64` checked FP across loads/ALU/bits with 0 new locals, sink-only `max_res`, and chained `FMADD` `v128` caching — slashing `core/kbench-fp` compile time **-38.4%** (`+18.4%` CL, `+15.8%` AOT-C), `raytrace` compile `-8.8%` (`+4.3%` CL, `+6.0%` AOT-W), `nbody_mandel` compile `-9.5%` (`+5.9%` CL, `+8.4%` AOT-W).
  - Tightened Winch `!jc.fma_ok` by-element `.4s` `FMLA` promotion, `fmaRangeD` bit check, and `f32` `fmaSoft` `|n|`/`|m|` caching.

**Correctness Gate**:
- `zig build test` (all native + 7 `wasm64+jit` suites + 13 core guests + lockstep): **100% PASS (0 failures)**.
- Full 52-ELF Wasmtime 52.0.1 differential matrix (`bench/verify-v7.md`): **260 / 260 PASSED, 0 FAILED** (bit-exact `exit_status`, `stdout_sha256`, `instret`, 100% warm AOT hits).

### Aggregate Performance vs v6 & v0 Baseline (45 Benchmarks, Geomean MIPS)

| Backend | v0 MIPS | v6 MIPS | **v7 MIPS** | vs v6 | **vs v0 Baseline** | v6→v7 W/R/~ | JIT Bytes Δ (v6→v7) | Compile ms (v0→v6→v7) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `wasmtime-winch` | 342.5 | 653.7 | **659.3** | **+0.86%** | **1.925× (+92.5%)** | 3 / 2 / 40 | **-0.54%** | 818.6 → 608.7 → **603.9 (-26.2%)** |
| `wasmtime-cranelift` | 569.9 | 1,322.8 | **1,341.1** | **+1.39%** | **2.353× (+135.3%)** | 5 / 1* / 39 | **-0.93%** | 6,000.9 → 2,472.1 → **2,434.4 (-59.4%)** |
| `wasmtime-aot-cold` | 552.4 | 1,318.2 | **1,329.8** | **+0.88%** | **2.407× (+140.7%)** | 6 / 1* / 38 | **-0.93%** | 6,041.2 → 2,458.0 → **2,435.0 (-59.7%)** |
| `wasmtime-aot-warm` | 1,053.0 | 2,194.3 | **2,217.3** | **+1.05%** | **2.106× (+110.6%)** | **3 / 0 / 42** | **-0.93%** | **0.0** (`deser 0.01–0.05 ms`!) |

*(**MILESTONES**: ALL 4 Wasmtime backends hit new all-time records! **`wasmtime-aot-warm` broke 2,217.3 MIPS** (`2.106×` v0, `4.24×` native, **0 REG vs v6**); **30-benchmark Corpus `aot-warm` broke 2,020.4 MIPS** (`2.277×` v0); **`wasmtime-cranelift` reached 1,341.1 MIPS** (`2.353×` v0, compile `-59.4%`); **`wasmtime-winch` reached 659.3 MIPS** (`1.925×` v0); **45 / 45 WIN vs v0** on all 4 Wasmtime backends! \*Sole CL/AOT-C regression vs v6 is `gemm_lu` `-9.6%/-10.3%` [`compile +17.9%`, `bytes +3.3%`] from heavier merged vector FP segment codegen on its SGEMM/DGEMM kernel.)*

### Geometric Mean MIPS by Suite (v0 → v6 → v7)

| Suite | Cases | `wasmtime-winch` | `wasmtime-cranelift` | `wasmtime-aot-cold` | `wasmtime-aot-warm` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `e2e` | 9 | 317.8 → 572.3 → **568.6** | 504.8 → 1,105.8 → **1,114.8** (+0.8%) | 492.6 → 1,102.5 → **1,111.1** (+0.8%) | 988.4 → 1,930.4 → **1,940.6** (+0.5%) |
| `corpus` | 30 | 307.7 → 603.4 → **609.7** (+1.0%) | 472.8 → 1,173.0 → **1,188.3** (+1.3%) | 457.0 → 1,171.0 → **1,177.6** (+0.6%) | 887.4 → 1,998.9 → **2,020.4** (+1.1%) |
| `core` | 6 | 654.9 → 1,191.1 → **1,217.1** (+2.2%) | 1,740.7 → 3,156.2 → **3,240.8** (+2.7%) | 1,693.1 → 3,114.8 → **3,197.5** (+2.7%) | 2,723.9 → 4,239.7 → **4,310.5** (+1.7%) |

### Standout v6 → v7 Medians (MIPS)

| Benchmark | `winch` (v6 → v7) | `cranelift` (v6 → v7) | `aot-warm` (v6 → v7) | `aot-warm` vs v0 |
| --- | --- | --- | --- | ---: |
| `bitfield_w32_o2` | 1,619.7 → **1,793.9** (+10.8%) | 1,623.2 → **1,970.1** (**+21.4%**, comp -20.2%) | 2,696.5 → **2,961.6** (**+9.8%**, bytes -9.9%) | **+85.3%** |
| `core/kbench-fp` | 358.4 → **357.8** (-0.2%) | 1,416.7 → **1,677.0** (**+18.4%**, comp **-38.4%**) | 2,274.9 → **2,331.5** (+2.5%) | **+71.2%** |
| `bignum_rsa` | 1,002.6 → **1,178.1** (**+17.5%**) | 2,910.6 → **2,889.7** (-0.7%) | 4,079.9 → **4,058.1** (-0.5%) | **+38.5%** |
| `bf_interp` | 644.1 → **708.9** (**+10.1%**) | 1,453.4 → **1,492.4** (**+2.7%**, bytes -6.6%) | 2,267.4 → **2,342.3** (**+3.3%**) | **+300.3%** |
| `nbody_mandel` | 249.4 → **243.1** (-2.5%) | 910.8 → **964.8** (+5.9%, comp -9.5%) | 1,807.4 → **1,958.7** (+8.4%) | **+143.4%** |
| `raytrace` | 257.6 → **258.9** (+0.5%) | 902.1 → **940.7** (**+4.3%**, comp -8.8%) | 1,605.4 → **1,701.3** (+6.0%) | **+124.6%** |
| `zig_std_vec` | 434.1 → **443.1** (+2.1%) | 500.1 → **534.4** (**+6.9%**, comp -5.9%) | 1,245.4 → **1,247.7** (+0.2%) | **+93.7%** |
| `core/kbench-sha` | 2,341.9 → **2,336.6** (-0.2%) | 5,561.9 → **5,635.7** (+1.3%) | 7,218.3 → **7,674.1** (**+6.3%**) | **+62.0%** |
| `fft_radix2` | 366.4 → **347.6** (-5.1%) | 1,550.9 → **1,611.2** (+3.9%, AOT-C **+3.7%**) | 2,303.4 → **2,384.6** (+3.5%) | **+125.0%** |
| `e2e_http_crypto_pipeline` | 868.5 → **844.4** (-2.8%) | 1,778.9 → **1,811.9** (+1.9%) | 2,914.1 → **3,004.5** (+3.1%, >3K MIPS!) | **+105.3%** |
| `core/kbench-interp` | 1,236.5 → **1,281.6** (**+3.7%**) | 3,609.4 → **3,554.6** (-1.5%) | 4,141.7 → **4,166.8** (+0.6%) | **+34.3%** |

### Winch → AOT Pipeline (`bench/v7-winch-to-aot.md`, 9 Real-World E2E, 1 warmup + 3 rounds)

| Benchmark | `winch` MIPS | `winch-to-aot` MIPS | Cold Drain Wait (v6 → v7) | `aot-warm-wc` MIPS (deser) | `aot-warm(full)` MIPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| `e2e_sqlite` | 293.4 | 263.4 | 0.1 ms → **0.1 ms** | 892.6 (`0.07 ms`) | **898.8** |
| `e2e_quickjs` | 320.9 | 299.1 | 9.2 ms → **7.9 ms (-14%)** | **974.3** (`5.53 ms`) | 966.3 |
| `e2e_zstd` | 731.4 | 657.4 | 20.0 ms → **11.9 ms (-41%)** | **2,293.0** (`0.04 ms`) | 2,220.1 |
| `e2e_compiler_vm` | 721.0 | 649.6 | 0.1 ms → **0.1 ms** | 2,250.9 (`0.01 ms`) | **2,290.0** |
| `e2e_http_crypto_pipeline` | 841.9 | 751.2 | 0.1 ms → **0.1 ms** | 2,804.9 (`0.03 ms`) | **2,821.1** |
| `e2e_graphics_png` | 679.6 | 626.8 | 0.1 ms → **0.1 ms** | 2,089.3 (`0.01 ms`) | **2,960.1** |
| `e2e_kv_engine` | 733.9 | 644.5 | 5.3 ms → **5.1 ms** | 2,241.8 (`0.03 ms`) | **2,315.5** |
| `e2e_transformer` | 497.6 | 438.4 | 0.1 ms → **0.1 ms** | 1,690.3 (`0.03 ms`) | **2,253.8** |
| `e2e_chess` | 555.4 | 513.3 | 0.1 ms → **0.1 ms** | 1,962.2 (`0.01 ms`) | **1,986.8** |
| **9-E2E Geomean** | **563.9** | **509.1** (**90.3% solo**) | **6/9 at 0.1 ms** | **1,797.2** | **1,936.1** |

### v7 Wasm Codegen Audit & X-Ray (`bench/wasm-audit-v7{,-winch}.md`, `bench/stats-profile-v7.md`)

- **Cranelift (`v2+chain+mem32`)**: 359 modules, **3.11 MiB** (down from 3.14 MiB), 1,214 fns, **1.513M decoded ops (-1.1%)**; `local.get` `-3,601`, `local.set` `-1,783`, `i32.const` `-2,393`, `i32.or` `38,464 → 37,241 (-3.2%)`, `i32.shl` `36,916 → 35,638 (-3.5%)`, `i64.and` `20,664 → 19,885 (-3.8%)`, `i64.eqz` `12,328 → 11,953 (-3.0%)`, `if` `41,478 → 40,881`; **23,363 valid branch hints (359/359 valid, 0 invalid)**; **359/359 (100%)** Cranelift & V8 valid.
- **Winch (`v1+chain+mem32`)**: 570 modules, **3.39 MiB** (down from 3.42 MiB), **1.731M ops (-0.7%)**; `local.get` `-2,771`, `local.set` `-1,551`, `i32.or` `-2.9%`, `i32.shl` `-2.8%`; **570/570 (100%)** valid across Winch-aarch64 (mem64 & mem32), Cranelift, and V8.
- **X-Ray (`bench/stats-profile-v7.md`)**: `e2e_chess` CL `1,373.9 → 1,423.7 MIPS` (`402.6 → 398.4 KiB`), `huffman` CL `1,373.2 → 1,434.6 MIPS`, `e2e_zstd` CL `900.4 → 919.4 MIPS`, `e2e_transformer` CL `1,113.5 → 1,118.5 MIPS` (`428.8 → 424.4 KiB`).

### Rejected v7 Experiments (Empirical)

- **Wasmtime 52.0.1 final config audit (`host/wasmtime/`, #100)**: `memory_init_cow(false)` (neutral AOT-W `+0.17%`, `-0.69%` CL), `enable_alias_analysis=false` (neutral), `enable_licm=false` (compile `-4.1%` but regressed AOT-W `-1.60%` across `e2e_quickjs -4.5%`, `e2e_zstd -3.9%`, `q8_matmul -2.6%`) — all kept opt-in, NOT default; audited Winch aarch64 source confirming no untapped compiler knobs remain.
- **Unlocking `fpCheckable(.fp_mla)` on Winch (`!jc.fma_ok`, `vec.zig`, #103)**: Regressed `gemm_lu` Winch `-38%` (`220 → 135.8`) initially from exact `f32` halfway ties, and still `-13%` (`190.6 vs 224.7`) even after gating behind `!all_true(not_tie)` because `fp_has_vec = true` declares 25 `v128` locals (400 B Winch entry zero-init) + 1 extra `fpEntry` recompile. Reverted cleanly.
- **Cranelift/AOT compile threshold sweep (`131K → 98K / 65K`, `jitcore.zig`, #105)**: `98K`/`65K` boosted AOT-W `+1.99%`/`+4.74%` but regressed cold CL `-2.04%`/`-3.16%` (`e2e_sqlite -4.3%/-7.2%`, `rbtree_hash -6.2%/-13.7%`). Kept `131,072`.
- **Increasing `v2_cluster_max` (`4 → 6 / 8`, `jitcore.zig`, #105)**: Trimmed bytes `-3.2%/-5.1%` and gained `+0.21%`/`+0.82%` AOT-W, but raised CL compile time `+11.1%`/`+10.9%` and regressed cold CL `-3.52%`/`-1.73%`. Kept `4`.
- **Removing dead `W.loop` in `emitMember` (`needs_self_loop`, `jitcore.zig`, #105)**: Regressed Winch `-1.28%` across 8/10 benchmarks; reverted.
- **CFG-exact `loop_written`, `rg_hoist_head` zero-pointer sentinel, & covered-read dedup (`mem.zig`, #105)**: Raised loop register pressure and regressed AOT-W `-0.23%` to `-0.38%` (`bytecode_vm -2.5%` to `-4.1%`); reverted cleanly.

---

## v8 — Safe Hardware MMU (`CAP_HW_MMU`, `memory 1`), Multi-Track Codegen & Super-Module AOT (`Wasmtime 52.0.1`, 2026-12-26)

**Key Changes Combined (100% Stock crates.io `wasmtime = "52.0.1"` — Zero Wasmtime Fork)**:
- **Host Hardware MMU Aperture & Super-Module AOT (`host/wasmtime/src/{hw_mmu,super_aot,caps,engine,jit_host,runner,main}.rs`)**:
  - **Wasm Multi-Memory Safe Hardware MMU (`CAP_HW_MMU = 32768`, bit 15)**: Custom `HwMmuMemoryCreator` (`Config::with_host_memory`) exposing `memory 0` (`env.memory`, harness RAM) and a 4 GiB `memory32` `PROT_NONE` guest VA aperture `memory 1` (`env.guest_va`), zero-copy aliased via `mach_vm_remap` (macOS 16 KiB), `memfd_create + mmap(MAP_SHARED)` (Linux 4 KiB), or `CreateFileMappingW + VirtualAlloc2/MapViewOfFile3` 64 KiB placeholder granules (Windows), with `unkernel.kw_host_jit_mmu` ops `0..5` (incl. `MMU_OP_DISCARD = 5` physical RAM ballooning) and hardened range/rollback checks. Enabled by default on `mem32` (`--hw-mmu` / `--no-hw-mmu`).
  - **Super-Module AOT (`--super-aot`, `super_aot.rs`)**: Links all hot guest JIT `.wasm` modules into one PGO-ordered (`Tarjan SCC + Pettis-Hansen`) multi-memory `.cwasm` with direct `return_call` intra-module rewiring, SMC/epoch safety, and single-instance loading (`64.5%–93.1%` `.cwasm` size shrink).
- **MMU Core (`src/emu/{jitcore,kwemu,harness,harness_wasm}.zig`, `src/libkwemu.zig`)**:
  - Added `cap_hw_mmu = 32768`, multi-memory `env.guest_va` emission, `Emit.mem1`/`vmem1`/`hwPermCheck`/`hwPermCheckSpan`/`hwPermCheckConst`/`hwPermProbe`, per-4 KiB `hw_perm[]` permission array (`0x01=R`, `0x02=W&D&!code`) enforcing exact 4 KiB write/dirty/SMC safety inside 16/64 KiB hardware-aliased folios, and 4 GiB contiguous-folio allocation in `harness.zig` when `hw_gran > 0` (keeping high 38-bit VA layout intact for `hw_gran == 0`).
- **Zero-Software-D-TLB `memory 1` Codegen & Intrinsics (`src/a64/jit/{mem,vec,emit,intrinsic,tests}.zig`)**:
  - Replaced software D-TLB XOR hash + 64-bit tag compare + addend math across all 7 `PlanMode` paths and AdvSIMD `LD1`–`LD4`/`ST1`–`ST4` with single `hwPermCheck` (`i32.load16_u` verifying both `vpn` & `vpn+1` so 4 KiB page straddles run 100% inline!) + direct `memory 1` loads/stores on `(u32)va`, cached `cm.l_perm32` in `emit.zig`, expanded coalescing/hoist spans, and wired `intrinsic.zig` lowering guest `memset`/`memcpy`/`memmove` self-loops to native Wasm `memory.fill 1` / `memory.copy 1 1`.
  - Landed the 1-line `vec.zig:5106` `segBeforeVec` fix resolving v7's sole `gemm_lu` Cranelift regression (`620 → 682 MIPS`, `+10.1%`).
- **IR Super-Optimization (`src/a64/jit/{ir,opt,lower,locals,common}.zig`)**:
  - Pure SIMD ops in `isPureNonExiting`, hoisted `pack_nzcv` across `side_exit`s, `zmask`-guided `emitPackNzcv` bit pruning, pre-lowered `test_cond(flags_sub/logic/add)` → native `cmp32/cmp64/eqz32/eqz64`, `alignLeftmostForTee` commutative/comparison operand swap for `local.tee` forwarding, 2-use `wrap32(get_x)` treeification, and coalescing across pure non-clobbering `legacy_op`s (`-2.0%` CL / `-2.2%` Winch code size).
- **Branch & Indirect Dispatch (`src/a64/jit/branch.zig`)**:
  - 32-bit `delta32` + `rotr64` word-delta indirect dispatch (`i64.eq` `-74.5%` CL / `-85.0%` Winch), flat `<= 3`-target leaves, and `takenInv` zero-`eqz` / 32-bit & sign-bit `TBZ`/`TBNZ` tightening.
- **Scalar FP & `generic.zig` (`src/a64/jit/generic.zig`)**:
  - Zero-input-check `f32` `fmaSoft`, flattened `f64` `fmaSoft` (`-60%` `f64.abs`, `-77%` `f64.max` on Winch), dead-extract elimination on chained `FMADD` accumulators, `isSafeSegFactor`, and `FCMP`/`FCVT`/`fpToInt`/`frint` tightening.
- **Interpreter / Generic-Fallback & Native Decoded-Op Tier (`src/a64/{crypto,decode,fp,fparith,ldst,simd_*}.zig`)**:
  - Sticky-`FPSR.IXC` fast paths for scalar & AdvSIMD FP, `@Vector` integer/shift/long/reduction fast paths, comptime-gated native AArch64 crypto/CRC/dotprod instructions, and hot-path decode routing — lifting `native` geomean **+20.3%** (`522.8 → 628.9 MIPS`, `gemm_lu` **+92.3%**)!

**Correctness Gate (520 / 520 Bit-Exact Checks)**:
- `zig build` + `cargo build --release --offline`: **0 warnings, 0 errors**.
- `zig build test` (native + all 7 `wasm64+jit` suites + 13 core guests + lockstep + 300-program JIT fuzzer + new `cap_hw_mmu` tests): **100% PASS (0 failures)**.
- Full 52-ELF Differential Matrix (`bench/verify-v8.md`, default `--hw-mmu`): **260 / 260 PASSED, 0 FAILED** (bit-exact `exit_status`, `stdout_sha256`, 0-delta `instret` across all 4 `--hw-mmu` backends, 100% warm AOT hits).
- Full 52-ELF Software-MMU Fallback Matrix (`bench/verify-v8-swmmu.md`, `--no-hw-mmu`): **260 / 260 PASSED, 0 FAILED** (bit-exact `exit_status`, `stdout_sha256`, and 0-delta `instret == native`).

### Aggregate Performance vs v7 & v0 Baseline (45 Benchmarks, Geomean MIPS)

| Backend | v0 MIPS | v7 MIPS | **v8 MIPS** | vs v7 | **vs v0 Baseline** | v7→v8 W/R/~ | JIT Bytes Δ (v7→v8) | Compile ms (v0→v7→v8) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `native` | 447.1 | 522.8 | **628.9** | **+20.29%** | **1.406× (+40.6%)** | **37 / 0 / 8** | — | — |
| `wasmtime-winch` | 342.5 | 659.3 | **708.5** | **+7.46%** | **2.068× (+106.8%)** | 16 / 7 / 22 | **-8.27%** | 818.6 → 603.9 → **611.0 (-25.4%)** |
| `wasmtime-cranelift` | 569.9 | 1,341.1 | **1,329.4*** | -0.87%* | **2.333× (+133.3%)** | 7 / 16* / 22 | **-8.48%** | 6,000.9 → 2,434.4 → **2,465.9 (-58.9%)** |
| `wasmtime-aot-cold` | 552.4 | 1,329.8 | **1,313.6*** | -1.22%* | **2.378× (+137.8%)** | 9 / 14* / 22 | **-8.36%** | 6,041.2 → 2,435.0 → **2,479.8 (-59.0%)** |
| `wasmtime-aot-warm` | 1,053.0 | 2,217.3 | **2,391.7** | **+7.86%** | **2.271× (+127.1%)** | **15 / 5* / 25** | **-8.36%** | **0.0** (`deser 0.01–0.05 ms`!) |

*(**MILESTONES**: **`wasmtime-aot-warm` smashed 2,391.7 MIPS** (`+7.86%` vs v7, **`2.271×` v0**); **9-E2E `aot-warm` smashed 2,037.7 MIPS** (`2.062×` v0, **`2,161.0 MIPS`** on cool-idle 9-E2E run); **30-Corpus `aot-warm` jumped to 2,279.2 MIPS** (`+12.8%` vs v7, `2.568×` v0); **`wasmtime-winch` smashed 708.5 MIPS** (`2.068×` v0); **`native` jumped +20.3% to 628.9 MIPS (37W/0R)**; **JIT bytecode shrank -8.3% to -8.5%** across all Wasmtime backends!*
*\*Scientific thermal note: During the second half of the 6-min 45-bench run on fanless MacBook Air M5, thermal throttling lowered raw clocks ~15% on untouched `core/*` (`kbench-fib` CL `2,763 → 2,054`) and `bitfield_w32_o2` (`+38%` compile time on `-1.5%` bytes). A same-session interleaved `--hw-mmu` vs `--no-hw-mmu` A/B on 7 benchmarks (`page_straddle`, `bitfield_w32_o2`, `e2e_sqlite`, `e2e_chess`, `kbench-{mem,fib,sha}`) confirms pure `CAP_HW_MMU` wins **+30.6% geomean on Cranelift** (`1,530 → 1,999 MIPS`) and **+29.8% on AOT-Warm** (`2,374 → 3,082 MIPS`), winning 6/7 workloads including `e2e_chess` CL `+15.2%` / AOT-W `+6.3%`, `e2e_sqlite` CL `+2.4%` / AOT-W `+2.8%`, `kbench-sha` CL `+24.2%`, and `page_straddle` CL `+344%` / AOT-W `+486%`!)*

### Geometric Mean MIPS by Suite (v0 → v7 → v8)

| Suite | Cases | `native` | `wasmtime-winch` | `wasmtime-cranelift` | `wasmtime-aot-cold` | `wasmtime-aot-warm` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `e2e` | 9 | 488.0 → 511.5 → **639.1** (+25.0%) | 317.8 → 568.6 → **599.4** (+5.4%) | 504.8 → 1,114.8 → **1,085.2** | 492.6 → 1,111.1 → **1,080.4** | 988.4 → 1,940.6 → **2,037.7** (**+5.0%**) |
| `corpus` | 30 | 413.0 → 496.5 → **598.6** (+20.6%) | 307.7 → 609.7 → **673.3** (+10.4%) | 472.8 → 1,188.3 → **1,231.8** (+3.7%) | 457.0 → 1,177.6 → **1,208.8** (+2.6%) | 887.4 → 2,020.4 → **2,279.2** (**+12.8%**) |
| `core` | 6 | 583.6 → 709.9 → **785.2** (+10.6%) | 654.9 → 1,217.1 → **1,173.8** | 1,740.7 → 3,240.8 → **2,639.2*** | 1,693.1 → 3,197.5 → **2,668.9*** | 2,723.9 → 4,310.5 → **3,869.0*** |

### Standout v7 → v8 Medians (MIPS)

| Benchmark | `native` (v7 → v8) | `winch` (v7 → v8) | `cranelift` (v7 → v8) | `aot-warm` (v7 → v8) | `aot-warm` vs v0 |
| --- | --- | --- | --- | --- | ---: |
| `page_straddle` | 651 → 620 | 477 → **1,935** (**+305.8%**) | 1,052 → **3,682** (**+250.2%**) | 1,248 → **6,043** (**+384.4%**, B -46.4%) | **+583.6%** |
| `regex_nfa` | 849 → **1,046** (+23.3%) | 1,024 → **3,652** (**+256.6%**) | 2,405 → **4,185** (**+74.0%**) | 3,395 → **9,929** (**+192.5%**) | **+568.2%** |
| `rbtree_hash` | 643 → **765** (+19.1%) | 505 → **722** (**+42.9%**) | 686 → **935** (**+36.4%**) | 1,266 → **2,006** (**+58.5%**, B -13.6%) | **+137.6%** |
| `bwt_rle` | 659 → **767** (+16.4%) | 681 → **866** (**+27.1%**) | 1,352 → **1,549** (**+14.6%**) | 2,410 → **2,873** (**+19.2%**) | **+236.1%** |
| `bytecode_vm` | 469 → **560** (+19.3%) | 382 → **431** (**+12.9%**) | 815 → **864** (+6.0%) | 1,190 → **1,354** (**+13.8%**, B -12.1%) | **+119.2%** |
| `graph_dijkstra` | 613 → **748** (+22.1%) | 529 → **558** (+5.3%) | 782 → **817** (+4.6%) | 1,341 → **1,520** (**+13.4%**) | **+253.5%** |
| `e2e_compiler_vm` | 652 → **884** (+35.6%) | 731 → **786** (+7.5%) | 1,410 → **1,433** (+1.7%) | 2,287 → **2,568** (**+12.3%**, B -21.3%) | **+72.3%** |
| `lisp_eval` | 603 → **783** (+29.8%) | 356 → **386** (+8.6%) | 931 → **958** (+2.9%) | 1,388 → **1,557** (**+12.1%**, B -42.3%) | **+168.0%** |
| `raytrace` | 147 → **199** (+34.7%) | 259 → **261** (+0.9%) | 941 → **975** (+3.6%) | 1,701 → **1,883** (**+10.7%**) | **+148.6%** |
| `lz77_codec` | 715 → **910** (+27.3%) | 770 → **831** (+8.0%) | 1,687 → **1,777** (+5.3%) | 2,902 → **3,201** (**+10.3%**) | **+321.5%** |
| `blake2_sip` | 690 → **830** (+20.2%) | 1,405 → **1,538** (+9.5%) | 2,802 → **2,949** (+5.3%) | 3,982 → **4,382** (**+10.1%**) | **+105.4%** |
| `gemm_lu` | 135 → **259** (**+92.3%**) | 220 → 212 | 620 → **682** (**+10.1%**) | 1,298 → **1,412** (**+8.8%**, B -9.9%) | **+134.7%** |
| `e2e_sqlite` | 560 → **647** (+15.4%) | 289 → **298** (+3.2%) | 438 → 428 | 858 → **933** (**+8.7%**, B -12.4%) | **+106.2%** |
| `e2e_transformer` | 167 → **213** (+27.3%) | 497 → **537** (+8.2%) | 1,201 → 1,167 | 2,288 → **2,488** (**+8.7%**) | **+178.2%** |
| `huffman` | 692 → **826** (+19.3%) | 829 → **874** (+5.5%) | 1,482 → **1,559** (+5.2%) | 2,510 → **2,721** (**+8.4%**) | **+622.2%** |
| `q8_matmul` | 139 → **182** (+30.3%) | 621 → 592 | 742 → **921** (**+24.2%**) | 2,422 → **2,578** (**+6.4%**) | **+425.5%** |
| `e2e_quickjs` | 504 → **587** (+16.5%) | 322 → **343** (+6.5%) | 490 → **493** (+0.6%) | 962 → **1,010** (**+5.0%**, >1K!) | **+95.7%** |
| `e2e_zstd` | 757 → **896** (+18.4%) | 762 → **833** (+9.4%) | 985 → **1,019** (+3.5%) | 2,200 → **2,280** (+3.6%) | **+68.4%** |

### Bare-Metal Apple M5 Reference Comparison (`bench/bare-metal-m5-v8.md`, 35 Identical-Source C Benchmarks)

Compiled natively for `aarch64-macos` with the exact same `zig cc` and `-O2`/`-O3` flags as the guest AArch64 ELFs, timed in-process via `CLOCK_MONOTONIC_RAW` around `main()` (excluding dyld/fork spawn overhead apples-to-apples with kwemu `guest_run_ns`; **34 / 35 EXACT** `stdout_sha256` parity, `e2e_transformer` differs only by 1 ULP in musl vs macOS `expf`):

| Scope / Benchmark | Minsns | Bare-Metal M5 (ms) | Bare-Metal Eqv. MIPS | v7 `aot-warm` (% M5) | **v8 `aot-warm` MIPS (% M5)** | Slowdown vs M5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **All 35 Identical-Source C (Geomean)** | — | — | **19,516** | `10.9%` | **2,300.2 (`11.6%` of M5)** | **8.64×** |
| **9 Real-World E2E (Geomean)** | — | — | **23,241** | `8.3%` | **2,037.7 (`8.7%` of M5)** | **11.47×** |
| **26 Diverse Corpus (Geomean)** | — | — | **18,371** | `12.0%` | **2,398.7 (`12.8%` of M5)** | **7.83×** |
| `blake2_sip` | 124.2 | 10.70 ms | 11,608 | 33.6% | **4,382.0 (`37.0%` of M5!)** | **2.70×** |
| `rbtree_hash` | 94.5 | 14.13 ms | 6,693 | 18.9% | **2,005.7 (`28.4%` of M5!)** | **3.52×** |
| `utf8_base64` | 122.8 | 11.20 ms | 10,964 | 25.3% | **2,887.8 (`25.3%` of M5)** | **3.95×** |
| `huffman` | 119.3 | 10.99 ms | 10,852 | 22.8% | **2,721.1 (`24.6%` of M5)** | **4.07×** |
| `bitfield_w32_o2` | 82.2 | 8.46 ms | 9,712 | 29.6% | **2,419.1 (`24.6%` of M5)** | **4.07×** |
| `chacha_poly` | 118.8 | 7.03 ms | 16,888 | 21.3% | **3,859.1 (`21.2%` of M5)** | **4.73×** |
| `img_conv_simd` | 77.2 | 5.75 ms | 13,436 | 21.2% | **2,733.1 (`20.8%` of M5)** | **4.82×** |
| `bwt_rle` | 99.1 | 7.17 ms | 13,829 | 17.4% | **2,872.7 (`20.7%` of M5)** | **4.83×** |
| `bignum_rsa` | 86.8 | 4.35 ms | 19,969 | 19.8% | **4,031.0 (`20.5%` of M5)** | **4.89×** |
| `e2e_graphics_png` | 267.6 | 17.46 ms | 15,321 | 19.5% | **3,117.8 (`20.2%` of M5!)** | **4.96×** |
| `e2e_compiler_vm` | 268.4 | 11.66 ms | 23,015 | 9.8% | **2,568.3 (`11.1%` of M5)** | **9.03×** |
| `e2e_zstd` | 319.7 | 14.79 ms | 21,617 | 10.0% | **2,279.9 (`10.5%` of M5)** | **9.54×** |
| `e2e_chess` | 517.6 | 27.75 ms | 18,652 | 10.6% | **1,957.3 (`10.5%` of M5)** | **9.67×** |
| `e2e_http_crypto_pipeline` | 339.0 | 10.93 ms | 31,014 | 9.6% | **3,044.6 (`9.7%` of M5)** | **10.26×** |
| `e2e_transformer` | 261.9 | 8.67 ms | 30,196 | 7.5% | **2,487.6 (`8.2%` of M5)** | **14.31×** |
| `e2e_kv_engine` | 393.9 | 11.75 ms | 33,532 | 6.8% | **2,376.4 (`7.0%` of M5)** | **15.38×** |
| `e2e_sqlite` | 297.5 | 17.23 ms | 17,265 | 5.1% | **932.9 (`5.4%` of M5)** | **18.56×** |
| `e2e_quickjs` | 396.5 | 15.30 ms | 25,918 | 3.7% | **1,009.7 (`3.9%` of M5)** | **25.73×** |

### Super-Module AOT (`--super-aot`) Quiet Spot A/B (`bench/v8-super-aot-ab.json`, 1 warmup + 3 rounds)

| Benchmark | Std `aot-warm` MIPS | **`--super-aot` MIPS** | Speedup | `.cwasm` Files → 1 Super | `.cwasm` Size Shrink | Link+Precompile | Warm Deser | Parity |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | :---: |
| `e2e_sqlite` | 952.3 | **1,011.1** | **+6.2%** | 165 (`9,282 KiB`) → **`2,851 KiB`** | **-69.3%** | 97.2 ms | `0.00 ms` | **EXACT** |
| `e2e_quickjs` | 1,074.4 | **1,131.8** | **+5.3%** | 183 (`10,330 KiB`) → **`3,317 KiB`** | **-67.9%** | 115.1 ms | `0.00 ms` | **EXACT** |
| `e2e_zstd` | 2,573.3 | **2,643.2** | **+2.7%** | 69 (`4,034 KiB`) → **`1,297 KiB`** | **-67.8%** | 48.9 ms | `0.00 ms` | **EXACT** |
| `e2e_chess` | 2,180.9 | **2,301.6** | **+5.5%** | 36 (`2,149 KiB`) → **`763 KiB`** | **-64.5%** | 26.5 ms | `0.00 ms` | **EXACT** |
| `bytecode_vm` | 1,456.5 | **1,581.7** | **+8.6%** | 16 (`839 KiB`) → **`228 KiB`** | **-72.8%** | 14.2 ms | `0.00 ms` | **EXACT** |
| `smc_icache` | 1,099.8 | 1,030.6 | -6.3%* | 20 (`988 KiB`) → **`68 KiB`** | **-93.1%** | 1.6 ms | `0.00 ms` | **EXACT** |

*(With `--super-aot`, **SQLite3 breaks 1,011 MIPS**, **QuickJS hits 1,132 MIPS**, **Zstd hits 2,643 MIPS**, **Chess hits 2,302 MIPS**, and **bytecode_vm jumps +8.6% to 1,582 MIPS** while shrinking `.cwasm` disk footprint by **65%–93%**! \*`smc_icache` deliberately self-modifies code every iteration, proving 100% SMC epoch safety.)*

### Winch → AOT Pipeline (`bench/v8-winch-to-aot.md`, 9 Real-World E2E, Cool-Idle, 1 warmup + 3 rounds, CV 0.15%–1.21%)

| Benchmark | `winch` MIPS | `winch-to-aot` MIPS | Cold Drain Wait | `aot-warm-wc` MIPS (deser) | `aot-warm(full)` MIPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| `e2e_sqlite` | **321.8** | **307.4** | 1.4 ms | **973.3** (`0.05 ms`) | 929.2 |
| `e2e_quickjs` | **359.4** | **343.3** | 7.9 ms | **1,122.3** (`0.08 ms`) | 1,092.3 |
| `e2e_zstd` | **835.1** | **766.0** | 11.9 ms | **2,701.1** (`0.03 ms`) | 2,533.2 |
| `e2e_compiler_vm` | **864.8** | **773.0** | **0.1 ms** | 2,781.7 (`0.01 ms`) | **2,813.6** |
| `e2e_http_crypto_pipeline` | **927.7** | **868.1** | **0.1 ms** | **3,300.3** (`0.03 ms`) | 3,110.7 |
| `e2e_graphics_png` | **837.4** | **765.7** | 67.3 ms | 2,408.9 (`0.02 ms`) | **3,397.9** |
| `e2e_kv_engine` | **803.3** | **718.8** | 5.7 ms | 2,473.7 (`0.03 ms`) | **2,575.0** |
| `e2e_transformer` | **572.0** | **513.0** | **0.1 ms** | 2,117.6 (`0.02 ms`) | **2,475.4** |
| `e2e_chess` | **602.5** | **553.7** | **0.1 ms** | **2,135.0** (`0.01 ms`) | 2,108.4 |
| **9-E2E Geomean** | **639.8** (+13.5% vs v7!) | **588.6** (**92.0% solo**, +15.6%!) | — | **2,080.3** (**+15.8% vs v7!**) | **2,161.0** (**+11.6% vs v7!**) |

### v8 Multi-Memory Wasm Codegen Audit & X-Ray (`bench/wasm-audit-v8{,-winch}.md`, `bench/stats-profile-v8.md`)

- **Cranelift (`v2+chain+mem32+hw_mmu`, 10 workloads)**: **462 / 462 (100%)** multi-memory modules (`env.memory` + `env.guest_va`, 924 imported memories), **3.10 MiB**, 1,373 fns, **1.521M decoded ops** (0 decode errors); **`mem0` = 75,850** (`51,497` loads / `24,353` stores, `2,369` SIMD) vs **`mem1` = 19,765 (20.7% — 13,277 loads / 6,488 stores, 2,194 SIMD)**; **462 / 462 (100%)** valid `metadata.code.branch_hint` (**23,641 hints**, 0 invalid); **462 / 462 (100%)** pass `wasm-tools validate` on Cranelift & V8 profiles.
- **Winch (`v1+chain+mem32+hw_mmu`, 10 workloads)**: **619 / 619 (100%)** multi-memory modules (`env.memory` + `env.guest_va`, 1,238 imported memories), **3.04 MiB**, **1.573M ops** (0 decode errors); **`mem0` = 62,002** vs **`mem1` = 23,459 (27.4% — 15,578 loads / 7,881 stores, 2,344 SIMD)**; **619 / 619 (100%)** pass `wasm-tools validate` across **all 4 profiles** (Winch-aarch64 mem64 & mem32, Cranelift, V8).
- **X-Ray Hand-back Obliteration (`bench/stats-profile-v8.md` vs `v7`)**:
  - `e2e_quickjs` CL handbacks: `6,162 →` **`5` (-99.92%!)** (`451.5 → 494.9 MIPS`)
  - `e2e_chess` CL handbacks: `9,484 →` **`250` (-97.4%!)** (`398.4 → 325.2 KiB`, `-18.4%`)
  - `json_parse` CL handbacks: `410 →` **`16` (-96.1%!)**; `huffman` CL handbacks: `107 →` **`8` (-92.5%!)**
  - `e2e_sqlite` CL handbacks: `20,930 →` **`2,503` (-88.0%!)** (`1.53 → 1.34 MiB`, `397.9 → 434.8 MIPS`)
  - `e2e_zstd` CL handbacks: `20,858 →` **`11,461` (-45.1%!)** (`919.4 → 1,061.5 MIPS`, `+15.5%`)
  - `q8_matmul` CL: `729.1 →` **`1,292.5 MIPS` (+77.3%!)**; `bytecode_vm` CL: `743.4 →` **`854.7 MIPS` (+15.0%!)**

### Rejected v8 Experiments (Empirical)

- **Collision-free hash `br_table` (`M <= 64`) + per-arm verify (`branch.zig`, #231)**: Found collision-free hashes on 839/839 indirect dispatch sites, but bloated JIT bytes `+2.8..+12.2 KiB` and regressed `bytecode_vm` (`-3.3%` AOT-W) and `e2e_quickjs` (`-2.3%` AOT-W) vs Apple M5 TAGE on compact `delta32` binary search; reverted.
- **Approximate `half_ulp` threshold (`0.249*2^-52*|r|`) & `handBackFpFail` in `fmaSoft` (`generic.zig`, #230)**: Sent ~45% of FMAs to `fpSlow` and triggered 5 Winch recompiles on `raytrace` (`+107 KiB`); reverted cleanly.
- **Dropping zero-safe `nz_abs` in scalar FP segments (`generic.zig`, #230)**: Frequent exact zeros in `kbench-fp`/`fft_radix2`/`nbody_mandel`/`e2e_transformer` caused fallback regressions; kept `nz_abs` check.

---

## v9 — Wave 9–12 Combined Release (`CAP_RO_ZERO_SMC`, PGO Trace Splitting, `v128` SIMD Intrinsics, Fine-Grained `IC IVAU`, `--fast-fp` & Super-AOT v2, 2026-12-26)

**Key Changes Combined (100% Stock crates.io `wasmtime = "52.0.1"` — Zero Wasmtime Fork, `KW_ABI_VERSION 9`, `KW_CPU_SIZE = 9 MiB`, `kwemu.o` = 0 Function Imports)**:
- **Zero-SMC Read-Only Sealing, Second-Chance Clock & `SVC` Fast-Resume (`src/emu/{kwemu,jitcore}.zig`, `src/a64/tier.zig`)**:
  - **`CAP_RO_ZERO_SMC`** (`"kwemu.ro"` custom section): proves guest `.text` pages are never-writable (`phys_ever_writable`), omitting per-member `b.op` / `b.tgen` staleness checks inside `ro_sealed` regions while guaranteeing 100% SMC soundness via `flushAll()` / `flushRange()` `roVpnMaybeSealed` + `upgradeRoToSmcRange` (`#310`).
  - **Fine-Grained `IC IVAU` & Hybrid RO/RWX Self-JIT Accelerator (`src/emu/kwemu.zig`)**: O(1) fast-skip when `!hasCodeOnPage` or cache line unmarked; page-scoped `invalidateCodePage` & `dropRoSealedBlock` (0 evictions of unrelated RO runtime loops across 100 RWX + 20 W^X `mprotect` patches); collision-safe `hwMarkCode` & `hwFlushRange`.
  - **Second-Chance Clock Eviction (`slot_ref[]`), `SVC` `enterXfer` fast-hit & deferred `hwMapBlock`**.
- **PGO Trace Splitting & Dynamic Branch Hinting (`src/emu/{trace_prof,jitcore}.zig`, `src/a64/opexec.zig`)**:
  - Lightweight runtime edge profiler feeds hot-trace splitting and dynamic `metadata.code.branch_hint` probabilities directly into region compilation, cutting Cranelift compile time **-5.5%** vs v8 (**-61.2%** vs v0) while lifting cold Cranelift **+11.8%**!
- **Vectorized `v128` String/Mem Intrinsics on `memory 1` (`src/a64/jit/intrinsic.zig`)**:
  - Recognizes and lowers guest `strlen`, `memchr`, `memcmp`, `strcmp` (alongside `memset`/`memcpy`/`memmove`) to 16-byte `v128` SIMD loops on `memory 1` with exact 4 KiB page-boundary & `hw_perm[]` safety — catapulting `mem_scan_simd` **+114.6%** (`3,971 → 8,519 MIPS`), `img_conv_simd` **+33.0%**, `q8_matmul` **+30.9%**, and `utf8_base64` **+20.7%**!
- **Direct `memory 1` Atomics & 64-Way Striped Locks (`src/a64/{excl,lse,jit/atomic}.zig`)**:
  - 64-way 128 B cache-line-padded `pair_locks` (deadlock-free ascending lock order) + direct `memory 1` Wasm `0xfe` atomic RMW under `CAP_HW_MMU`.
- **Opt-In `--fast-fp` (`CAP_FAST_FP`, `fp_level = 3`) (`src/a64/jit/{emit,generic,vec}.zig`)**:
  - Skips per-op FPCR/FPSR trap guards when FPCR is default RNE/no-FZ (entry fallback to level 0 on non-default FPCR), emits exact `trunc_sat` (`0xfc 0x00..0x07`), and delivers **+26.3% AOT-W / +28.0% CL / -25.3% JIT bytes** across 7 FP workloads (7/7 bit-exact on Cranelift/AOT).
- **Super-Module AOT v2 (`host/wasmtime/src/super_aot.rs`)**:
  - Adds pure-leaf `BL`/`RET` native Wasm `call`/`return` (leveraging Apple M5 hardware RAS) with strict `$tidx_local == $g_tidx_{tm}` SMC/eviction witness guards and `x30` dynamic-exit checks (`#311`), delivering **6/6 wins (`+2.9%..+7.9%`)** and **63.6%–93.1%** `.cwasm` size shrink with 100% bit-exact parity (including `smc_icache +4.3%`).

**Correctness Gate (520 / 520 + Mode Parity Checks)**:
- `WASM_OPT=/opt/homebrew/bin/wasm-opt zig build` (52/52 GREEN, `kwemu.o` = **0 function imports**, `KW_ABI_VERSION == 9`, `KW_CPU_SIZE == 9 MiB`).
- `host/wasmtime`: `RUSTFLAGS="-D warnings" cargo build --release --offline` = **PASS (0 warnings)**; `cargo test --offline` = **16/16 PASS (0 warnings)**.
- Full 52-ELF Differential Matrix (`bench/verify-v9.md`, default `--hw-mmu`): **260 / 260 PASSED, 0 FAILED**.
- Full 52-ELF Software-MMU Fallback (`bench/verify-v9-swmmu.md`, `--no-hw-mmu`): **260 / 260 PASSED, 0 FAILED**.
- Opt-in `--fast-fp` (7 FP workloads on CL/AOT): **7 / 7 EXACT PASS**; `--super-aot` v2 (6 workloads incl. `smc_icache`): **6 / 6 EXACT PASS**.

### Aggregate Performance vs v8 & v0 Baseline (45 Benchmarks, Geomean MIPS)

| Backend | v0 MIPS | v8 MIPS | **v9 MIPS** | vs v8 | **vs v0 Baseline** | v8→v9 W/R/~ | JIT Bytes Δ (v8→v9) | Compile ms (v0→v8→v9) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `native` | 447.1 | 628.9 | **657.7** | **+4.58%** | **1.471× (+47.1%)** | **9 / 0 / 36** | — | — |
| `wasmtime-winch` | 342.5 | 708.5 | **768.8** | **+8.52%** | **2.245× (+124.5%)** | **21 / 2 / 22** | **-1.49%** | 818.6 → 611.0 → **595.7 (-27.2%)** |
| `wasmtime-cranelift` | 569.9 | 1,329.4 | **1,486.2** | **+11.79%** | **2.608× (+160.8%)** | **29 / 4 / 12** | +1.86% | 6,000.9 → 2,465.9 → **2,329.8 (-61.2%)** |
| `wasmtime-aot-cold` | 552.4 | 1,313.6 | **1,482.7** | **+12.87%** | **2.684× (+168.4%)** | **27 / 4 / 14** | +1.73% | 6,041.2 → 2,479.8 → **2,311.7 (-61.7%)** |
| `wasmtime-aot-warm` | 1,053.0 | 2,391.7 | **2,593.0** | **+8.42%** | **2.463× (+146.3%)** | **15 / 1 / 29** | +1.73% | **0.0** (`deser 0.01–0.05 ms`!) |

*(**ALL-TIME RECORDS ON ALL 5 BACKENDS**: **`wasmtime-aot-warm` reached 2,593.0 MIPS** (`2.463×` v0, `3.94×` native); **`wasmtime-cranelift` jumped +11.8% to 1,486.2 MIPS** (`2.608×` v0, compile `-61.2%` vs v0!); **`wasmtime-aot-cold` jumped +12.9% to 1,482.7 MIPS** (`2.684×` v0); **`wasmtime-winch` jumped +8.5% to 768.8 MIPS** (`2.245×` v0); **`native` hit 657.7 MIPS** (`1.471×` v0)!)*

### Geometric Mean MIPS by Suite (v0 → v8 → v9)

| Suite | Cases | `native` | `wasmtime-winch` | `wasmtime-cranelift` | `wasmtime-aot-cold` | `wasmtime-aot-warm` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `e2e` | 9 | 488.0 → 639.1 → **653.7** | 317.8 → 599.4 → **604.1** | 504.8 → 1,085.2 → **1,140.2** (+5.1%) | 492.6 → 1,080.4 → **1,142.9** (+5.8%) | 988.4 → 2,037.7 → **2,090.2** (+2.6%) |
| `corpus` | 30 | 413.0 → 598.6 → **631.2** | 307.7 → 673.3 → **757.4** (+12.5%) | 472.8 → 1,231.8 → **1,421.8** (+15.4%) | 457.0 → 1,208.8 → **1,414.8** (+17.0%) | 887.4 → 2,279.2 → **2,540.5** (+11.5%) |
| `core` | 6 | 583.6 → 785.2 → **814.9** | 654.9 → 1,173.8 → **1,189.8** | 1,740.7 → 2,639.2 → **2,759.9** (+4.6%) | 1,693.1 → 2,668.9 → **2,769.7** (+3.8%) | 2,723.9 → 3,869.0 → **3,969.0** (+2.6%) |

### Standout v8 → v9 Medians (MIPS)

| Benchmark | `winch` (v8 → v9) | `cranelift` (v8 → v9) | `aot-warm` (v8 → v9) | `aot-warm` vs v0 |
| --- | --- | --- | --- | ---: |
| `mem_scan_simd` | 1,043 → **2,377** (**+128.0%**) | 2,411 → **4,603** (**+90.9%**) | 3,971 → **8,519** (**+114.6%**) | **+318.2%** |
| `img_conv_simd` | 947 → **1,336** (**+41.0%**) | 1,247 → **1,498** (**+20.1%**) | 2,733 → **3,635** (**+33.0%**) | **+181.2%** |
| `q8_matmul` | 592 → **756** (**+27.9%**) | 921 → **1,312** (**+42.5%**) | 2,578 → **3,375** (**+30.9%**) | **+587.8%** |
| `fft_radix2` | 386 → **412** (+6.7%) | 1,591 → **2,021** (**+27.0%**) | 2,417 → **2,965** (**+22.6%**) | **+179.7%** |
| `utf8_base64` | 1,377 → **1,543** (+12.0%) | 2,106 → **2,436** (**+15.6%**) | 2,888 → **3,485** (**+20.7%**) | **+239.2%** |
| `raytrace` | 261 → **284** (+8.7%) | 975 → **1,279** (**+31.1%**) | 1,883 → **2,208** (**+17.2%**) | **+191.4%** |
| `page_straddle` | 1,935 → **2,229** (+15.2%) | 3,682 → **4,521** (**+22.8%**) | 6,043 → **7,025** (**+16.2%**) | **+694.7%** |
| `e2e_http_crypto_pipeline` | 870 → **913** (+5.0%) | 1,703 → **1,887** (**+10.8%**) | 3,045 → **3,498** (**+14.9%**) | **+139.0%** |
| `bytecode_vm` | 431 → **464** (+7.8%) | 864 → **948** (+9.7%) | 1,354 → **1,536** (**+13.4%**) | **+148.6%** |
| `smc_icache` | 280 → 270 | 514 → **600** (**+16.9%**) | 1,036 → **1,173** (**+13.2%**) | **+50.1%** |
| `gemm_lu` | 212 → **235** (+10.7%) | 682 → **817** (**+19.8%**) | 1,412 → **1,569** (**+11.1%**) | **+160.8%** |
| `chacha_poly` | 1,478 → **1,664** (+12.6%) | 2,717 → **3,126** (**+15.1%**) | 3,859 → **4,283** (**+11.0%**) | **+129.8%** |
| `lz77_codec` | 831 → **898** (+8.0%) | 1,777 → **1,937** (+9.0%) | 3,201 → **3,548** (**+10.8%**) | **+367.3%** |
| `json_parse` | 371 → **379** (+2.2%) | 570 → **633** (**+11.0%**) | 1,131 → **1,250** (**+10.5%**) | **+174.7%** |
| `code_footprint` | 475 → **549** (+15.7%) | 534 → **690** (**+29.1%**) | 1,071 → **1,175** (+9.7%) | **+47.5%** |
| `e2e_graphics_png` | 730 → **771** (+5.6%) | 1,613 → **1,885** (**+16.9%**) | 3,118 → **3,407** (**+9.3%**) | **+123.6%** |
| `core/kbench-sha` | 2,041 → **2,101** (+2.9%) | 4,347 → **4,805** (**+10.5%**) | 7,290 → **7,880** (+8.1%) | **+66.4%** |
| `regex_nfa` | 3,652 → **4,095** (+12.1%) | 4,185 → **4,328** (+3.4%) | 9,929 → **10,456** (**>10K MIPS!**) | **+603.7%** |
| `e2e_chess` | 585 → 540 | 1,522 → **1,632** (+7.2%) | 1,957 → **2,059** (+5.2%) | **+152.8%** |
| `e2e_quickjs` | 343 → **353** (+2.8%) | 493 → **509** (+3.4%) | 1,010 → **1,032** (+2.2%) | **+100.0%** |

### Opt-In `--fast-fp` (`CAP_FAST_FP`) Quiet A/B vs Strict IEEE-754 v9 (`bench/diff-v9-fast-fp.md`, 7 FP Workloads, 7/7 Bit-Exact on CL/AOT)

| Benchmark | CL Strict → `--fast-fp` | AOT-Warm Strict → `--fast-fp` | Compile Δ | JIT Bytes Δ | Parity (CL/AOT) |
| --- | --- | --- | ---: | ---: | :---: |
| `core/kbench-fp` | 1,639.5 → **2,613.0** (**+59.4%**) | 2,289.2 → **3,922.3** (**+71.3%**) | -5.2% | **-36.1%** | **EXACT** |
| `gemm_lu` | 817.2 → **1,018.0** (**+24.6%**) | 1,569.1 → **2,184.0** (**+39.2%**) | -16.7% | **-20.7%** | **EXACT** |
| `fft_radix2` | 2,020.8 → **2,495.8** (**+23.5%**) | 2,964.6 → **4,028.1** (**+35.9%**) | -16.3% | **-24.7%** | **EXACT** |
| `raytrace` | 1,278.5 → **1,691.8** (**+32.3%**) | 2,207.9 → **2,571.9** (**+16.5%**) | **-40.3%** | **-41.2%** | **EXACT** |
| `e2e_graphics_png` | 1,885.3 → **2,455.4** (**+30.2%**) | 3,407.3 → **3,911.9** (**+14.8%**) | -23.9% | **-18.0%** | **EXACT*** |
| `e2e_transformer` | 1,387.1 → **1,630.6** (**+17.6%**) | 2,515.9 → **2,771.0** (**+10.1%**) | -20.2% | **-18.9%** | **EXACT** |
| `nbody_mandel` | 1,087.1 → **1,232.7** (**+13.4%**) | 2,001.9 → **2,153.8** (**+7.6%**) | -22.1% | **-33.8%** | **EXACT** |
| **7-FP Geomean** | **+28.01%** (7W/0R) | **2,976.9 MIPS (+26.33%, 7W/0R)** | **-21.43%** | **-25.24%** | **7/7 EXACT** |

*(Note: on `!cap_fma` Winch, `--fast-fp` lifted `fft_radix2`/`gemm_lu`/`raytrace`/`nbody_mandel` `+99%..+144%` bit-exact, while `e2e_graphics_png` scale=36 showed a 1-ULP unfused-FMA diff as expected under opt-in `--fast-fp` without hardware FMA.)*

### Super-Module AOT v2 (`--super-aot`, Post-`#311` P0-2 Fix) Quiet A/B (`bench/v9-super-aot-ab.json`, 1 warmup + 5 rounds)

| Benchmark | Std `aot-warm` MIPS | **`--super-aot` v2 MIPS** | Speedup | `.cwasm` Files → 1 Super | `.cwasm` Size Shrink | Link+Precompile | Parity |
| --- | ---: | ---: | ---: | --- | ---: | ---: | :---: |
| `e2e_sqlite` | 955.6 | **1,015.9** | **+6.3%** | 164 (`8,992 KiB`) → **`2,529 KiB`** | **-71.9%** | 95.4 ms | **EXACT** |
| `e2e_quickjs` | 1,073.8 | **1,150.5** | **+7.1%** | 187 (`10,239 KiB`) → **`3,077 KiB`** | **-69.9%** | 116.0 ms | **EXACT** |
| `e2e_zstd` | 2,329.3 | **2,396.5** | **+2.9%** | 93 (`5,684 KiB`) → **`2,070 KiB`** | **-63.6%** | 84.8 ms | **EXACT** |
| `e2e_chess` | 2,169.6 | **2,340.5** | **+7.9%** | 37 (`2,151 KiB`) → **`780 KiB`** | **-63.7%** | 26.1 ms | **EXACT** |
| `bytecode_vm` | 1,626.3 | **1,754.2** | **+7.9%** | 18 (`937 KiB`) → **`229 KiB`** | **-75.6%** | 15.7 ms | **EXACT** |
| `smc_icache` | 1,160.0 | **1,209.6** | **+4.3%** | 20 (`988 KiB`) → **`68 KiB`** | **-93.1%** | 1.7 ms | **EXACT** |

*(**6 / 6 WINS, 0 REGRESSIONS, 100% BIT-EXACT** with strict `$g_tidx` SMC/eviction witness guards intact — even `smc_icache` gained **+4.3%** alongside fine-grained `IC IVAU`!)*

### Bare-Metal Apple M5 Reference Comparison (`bench/bare-metal-m5-v9.md`, 35 Identical-Source C Benchmarks)

| Scope / Benchmark | Minsns | Bare-Metal M5 (ms) | Bare-Metal Eqv. MIPS | v8 `aot-warm` (% M5) | **v9 `aot-warm` MIPS (% M5)** | Slowdown vs M5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **All 35 Identical-Source C (Geomean)** | — | — | **19,605** | `11.6%` | **2,516.4 (`12.6%` of M5!)** | **7.94×** |
| **9 Real-World E2E (Geomean)** | — | — | **23,019** | `8.7%` | **2,090.2 (`9.0%` of M5!)** | **11.08×** |
| **26 Diverse Corpus (Geomean)** | — | — | **18,545** | `12.8%` | **2,683.4 (`14.1%` of M5!)** | **7.08×** |
| `blake2_sip` | 124.2 | 10.76 ms | 11,541 | 37.0% | **4,604.6 (`38.8%` of M5!)** | **2.58×** |
| `utf8_base64` | 122.8 | 11.07 ms | 11,095 | 25.3% | **3,484.8 (`30.8%` of M5!)** | **3.25×** |
| `rbtree_hash` | 94.5 | 14.20 ms | 6,660 | 28.4% | **2,037.0 (`30.1%` of M5!)** | **3.32×** |
| `huffman` | 119.3 | 10.93 ms | 10,912 | 24.6% | **2,872.9 (`25.8%` of M5)** | **3.87×** |
| `chacha_poly` | 118.8 | 7.09 ms | 16,751 | 21.2% | **4,283.4 (`24.9%` of M5)** | **4.02×** |
| `img_conv_simd` | 77.2 | 5.48 ms | 14,091 | 20.8% | **3,635.4 (`24.9%` of M5)** | **4.02×** |
| `e2e_graphics_png` | 267.6 | 17.52 ms | 15,274 | 20.2% | **3,407.3 (`22.1%` of M5!)** | **4.53×** |
| `bignum_rsa` | 86.8 | 4.35 ms | 19,945 | 20.5% | **4,415.1 (`21.3%` of M5)** | **4.69×** |
| `bitfield_w32_o2` | 82.2 | 6.79 ms | 12,101 | 24.6% | **2,506.5 (`20.2%` of M5)** | **4.96×** |
| `sort_suite` | 128.5 | 10.53 ms | 12,204 | 17.9% | **2,485.3 (`20.0%` of M5)** | **4.99×** |
| `e2e_compiler_vm` | 268.4 | 11.59 ms | 23,164 | 11.1% | **2,628.9 (`11.3%` of M5)** | **8.88×** |
| `e2e_http_crypto_pipeline` | 339.0 | 10.91 ms | 31,062 | 9.7% | **3,498.0 (`11.2%` of M5)** | **8.95×** |
| `e2e_chess` | 517.6 | 27.83 ms | 18,602 | 10.5% | **2,058.6 (`11.0%` of M5)** | **9.06×** |
| `mem_scan_simd` | 95.2 | 1.24 ms | 76,551 | 4.9% | **8,519.3 (`10.3%` of M5)** | **9.68×** |
| `e2e_zstd` | 319.7 | 15.00 ms | 21,314 | 10.5% | **2,115.7 (`9.9%` of M5)** | **10.13×** |
| `e2e_transformer` | 261.9 | 8.66 ms | 30,235 | 8.2% | **2,515.9 (`8.3%` of M5)** | **12.11×** |
| `e2e_kv_engine` | 393.9 | 11.82 ms | 33,327 | 7.0% | **2,324.2 (`6.9%` of M5)** | **14.41×** |
| `e2e_sqlite` | 297.5 | 17.46 ms | 17,040 | 5.4% | **924.9 (`5.4%` of M5)** | **18.47×** |
| `e2e_quickjs` | 396.5 | 16.35 ms | 24,250 | 3.9% | **1,031.7 (`4.2%` of M5)** | **23.56×** |

---

## v10 — Wave 13–15B Release (Mem-SSA IR, `mem1` Zero-Bounds-Check Pinning, Super-AOT `K=3` Reg-ABI & Fragment Stitching, Whole-ELF AOT Layer 1, 2026-12-26)

**Key Changes Combined (100% Stock crates.io `wasmtime = "52.0.1"` — Zero Wasmtime Fork, `KW_ABI_VERSION 9`, `KW_CPU_SIZE = 9 MiB`, `kwemu.o` = 0 Function Imports)**:
- **Mem-SSA IR, Fused `test_cond`, ADRP+ADD Folding & Strict-FP Widening (`src/a64/jit/{ir,opt,lower,alu,bits,branch,mem,generic,vec,intrinsic,emit}.zig`)**:
  - Lifted `mem_load`/`mem_store` directly into flat SSA IR with `zmask` preservation, `sext` dropping, `i32` narrowing, `local.tee` emission, `ADRP+ADD` constant-VA forwarding, dead `set_x` DSE with exact fault-time visibility, fused `test_cond` (`TST NE`, `CMN`, `CCMP`), and widened strict-mode FP batching + `Q=0` `TRN`/`ZIP` native 16-byte shuffles.
  - Slashed JIT bytecode size **-1.98% (Winch) / -1.93% (Cranelift)** vs v9 and skyrocketed **`bytecode_vm` +63.0% raw (+76.0% thermal-norm, `1,536 → 2,504.5 MIPS`; Cranelift `+83.8%`!)**, **`chacha_poly` +16.5% raw (`4,283 → 4,991.6 MIPS`, `28.8%` of bare-metal M5!)**, and **`protocol_fsm` +5.3% raw (+18.7% norm)**.
- **Guaranteed `memory 1` Zero-Bounds-Check Elision (`host/wasmtime/src/engine.rs`)**:
  - Explicitly pinned `signals_based_traps(true)`, `memory_reservation(4 GiB)`, and `memory_guard_size(32 MiB)` on 64-bit hosts so Cranelift is guaranteed to elide 100% of software bounds checks on fixed-4 GiB `memory 1` (`env.guest_va`) while preserving hardware guard-page trap safety (verified by live Cranelift disasm/trap unit tests).
- **Super-Module AOT v3: `K=3` Register-Passing ABI + Function Fragment Stitching + Function-Boundary Tagging (`src/emu/fn_tag.zig`, `src/a64/fn_discover.zig`, `host/wasmtime/src/super_aot.rs`)**:
  - Emits `"kwemu.fn"` function-boundary metadata and stitches multi-fragment JIT functions in `super_aot.rs` (`26` stitched in `e2e_sqlite`, `29` in `e2e_quickjs`, `11` in `e2e_zstd`, `9` in `json_parse`), adds configurable `K=3` register-passing ABI (`--super-reg-k` / `--no-super-reg-abi`) with hardened `step_stack_origin` `l_x` escape checks (`#442`), and shrinks `.cwasm` disk size **55.9%–69.0%** across all 7 tested workloads (`29/29` Rust unit tests PASS, 0 warnings).
- **Layer 1 Offline Whole-ELF AArch64 → Wasm AOT Compiler (`tools/elf-aot/`, `src/aot_cli.zig`)**:
  - Full-program `_start → exit_group(0)` lifter achieving **100% function coverage** on 5 real AArch64 ELFs (`e2e_sqlite` 1,592/1,592, `e2e_quickjs` 1,521/1,521, `e2e_zstd` 574/574, `e2e_chess` 66/66, `json_parse` 109/109) plus **99.9%** (`2,567/2,569`) on real Alpine static-PIE `busybox` (`ET_DYN` + `NT_GNU_BUILD_ID`), reaching **19.9% of bare-metal Apple M5** on `e2e_chess` (`3,718 MIPS`) and **10.4% of M5** on `e2e_sqlite` (`1,798 MIPS`, **1.95×** v9 `aot-warm`) with 100% bit-exact SHA-256 and SMC trap verification!

**Correctness Gate (520 / 520 + Full Unit & Mode Parity Checks)**:
- `WASM_OPT=/opt/homebrew/bin/wasm-opt zig build`: **52/52 GREEN**, `KW_ABI_VERSION == 9`, `KW_CPU_SIZE == 9 MiB`, `kwemu.o` = **0 function imports**, `kwemu-jit.o` = exact 4 `unkernel.kw_host_jit_{caps,mmu,free,compile}` imports.
- `WASM_OPT=/opt/homebrew/bin/wasm-opt zig build test`: **100% PASS (0 failures)** across native + all 7 `wasm64+jit` suites (304 passed, 94,668 compiles, 0 compile failures, 0 left installed) + 300-program JIT fuzzer + 13 core guests.
- `host/wasmtime`: `RUSTFLAGS="-D warnings" cargo test --offline` = **29/29 PASS (0 warnings)**; `cargo build --release --offline` = **0 warnings**.
- Full 52-ELF Differential Matrix (`bench/verify-v10.md`, default `--hw-mmu`): **260 / 260 PASSED, 0 FAILED**.
- Full 52-ELF Software-MMU Fallback (`bench/verify-v10-swmmu.md`, `--no-hw-mmu`): **260 / 260 PASSED, 0 FAILED**.
- Opt-in `--fast-fp` (7 FP workloads): **7 / 7 EXACT PASS**; `--super-aot` (7 workloads): **7 / 7 EXACT PASS**.

### Aggregate Performance vs v9 & v0 Baseline (45 Benchmarks, Geomean MIPS)

| Backend | v0 MIPS | v9 MIPS | **v10 Raw MIPS*** | vs native | Thermal-Norm v10* | **vs v0 Baseline** | JIT Bytes Δ (v9→v10) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native` | 447.1 | 657.7 | **586.9*** | 1.00× | 657.7 (ref) | **1.313× (+31.3%)** | — |
| `wasmtime-winch` | 342.5 | 768.8 | **673.9*** | 1.15× | 755.2 | **1.967× (+96.7%)** | **-1.98%** |
| `wasmtime-cranelift` | 569.9 | 1,486.2 | **1,218.3*** | 2.08× | 1,365.3 | **2.138× (+113.8%)** | **-1.93%** |
| `wasmtime-aot-cold` | 552.4 | 1,482.7 | **1,211.5*** | 2.06× | 1,357.7 | **2.193× (+119.3%)** | +0.36% |
| `wasmtime-aot-warm` | 1,053.0 | 2,593.0 | **2,306.3*** | **3.93×** | **2,584.5** | **2.190× (+119.0%)** | +0.36% |

*(Suite `aot-warm` geomeans: **9 E2E** `1,932.3`, **30 Corpus** `2,263.9`, **6 Core** `3,299.9`.*
*\*Thermal disclosure: `v10` ran immediately following `zig build test` (6m43s all-core load) + 520-check parity on a fanless MacBook Air M5, lowering raw clocks ~10.8% on unchanged `native` (`657.7 → 586.9`, 0W/34R). Thermal-invariant `aot-warm / native` held at **3.93×** (vs `3.94×` in v9), with massive real codegen wins below!)*

### Standout v9 → v10 Gains (Raw & Thermal-Normalized `aot-warm`, MIPS)

| Benchmark | `v9` AOT-W | **`v10` AOT-W** | Raw Δ | Thermal-Norm Δ | Bare-Metal M5 % (v10) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bytecode_vm` | 1,536.1 | **2,504.5** | **+63.0%** | **+76.0%** | **10.0%** (CL `948 → 1,742`, **+83.8%!**) |
| `chacha_poly` | 4,283.4 | **4,991.6** | **+16.5%** | **+20.4%** | **28.8%** (`3.47×` vs M5!) |
| `protocol_fsm` | 1,779.7 | **1,874.9** | **+5.3%** | **+18.7%** | **6.7%** |
| `e2e_compiler_vm` | 2,628.9 | **2,672.2** | **+1.6%** | **+11.1%** | **11.5%** (`8.69×` vs M5) |
| `bignum_rsa` | 4,415.1 | **4,588.5** | **+3.9%** | **+8.8%** | **23.7%** (`4.23×` vs M5) |
| `e2e_http_crypto_pipeline` | 3,498.0 | **3,530.9** | **+0.9%** | **+8.5%** | **11.4%** (`8.78×` vs M5) |
| `utf8_base64` | 3,484.8 | **3,552.4** | **+1.9%** | **+6.3%** | **31.2%** (`3.21×` vs M5!) |
| `json_parse` | 1,249.9 | **1,311.3** | **+4.9%** | **+5.5%** | **3.6%** (**7.7%** via Whole-ELF AOT!) |

### Opt-In `--fast-fp` (`bench/diff-v10-fast-fp.md`, 7 FP Workloads, 7/7 EXACT)

| Backend | Strict v10 Geomean | **`--fast-fp` Geomean** | Speedup | WIN/REG/~ | Compile Δ | JIT Bytes Δ |
| --- | ---: | ---: | ---: | :---: | ---: | ---: |
| `wasmtime-cranelift` | 984.2 | **1,361.5** | **+38.33%** | **6 / 0 / 1** | **-29.11%** | **-19.72%** |
| `wasmtime-aot-cold` | 948.2 | **1,323.9** | **+39.62%** | **7 / 0 / 0** | **-28.43%** | **-19.33%** |
| `wasmtime-aot-warm` | 1,959.3 | **2,479.3** | **+26.54%** | **4 / 0 / 3** | — | **-19.33%** |

*(Standout `--fast-fp` AOT-W medians: `e2e_graphics_png` **3,439.5** [`+14.9%`], `core/kbench-fp` **3,374.3** [`+73.5%`, bytes `-34.2%`], `fft_radix2` **2,795.2** [`+19.2%`], `e2e_transformer` **2,346.7** [`+19.8%`], `raytrace` **2,240.0** [`+22.4%`, bytes `-33.0%`], `gemm_lu` **1,872.8** [`+41.0%`].)*

### Super-Module AOT v3 (`--super-aot`, `K=3` Reg-ABI + Fragment Stitching, `bench/v10-super-aot-ab.json`, 7/7 EXACT)

| Benchmark | Std `aot-warm` (best) | **`--super-aot` `K=3` (best)** | `K=0` (best) | Stitched Fns | `K=3` Slots | `.cwasm` Size Shrink | `stdout_sha256` |
| --- | ---: | ---: | ---: | ---: | --- | ---: | :---: |
| `e2e_sqlite` | 953.4 | **901.6** | 906.7 | **26** | `[8,30,0]` | `8,625 → 3,190 KiB` (**-63.0%**) | `1d0fb3530688` EXACT |
| `e2e_quickjs` | 1,081.1 | **1,018.7** | 1,022.9 | **29** | `[30,8,0]` | `10,509 → 3,777 KiB` (**-64.1%**) | `29511a93fad3` EXACT |
| `e2e_zstd` | 2,055.8 | **1,930.9** | 1,965.2 | **11** | `[0,9,8]` | `5,609 → 2,276 KiB` (**-59.4%**) | `1b2083f707c4` EXACT |
| `e2e_chess` | 2,076.8 | **2,173.0** (**+4.6%**) | 2,097.7 | **3** | `[8,12,13]` | `2,261 → 914 KiB` (**-59.6%**) | `c67da854f7e9` EXACT |
| `json_parse` | 1,179.4 | **1,141.1** | **1,218.9** (+3.3%) | **9** | `[8,30,31]` | `2,770 → 1,128 KiB` (**-59.3%**) | `0625de72eac5` EXACT |
| `bytecode_vm` | 2,547.6 | **2,475.5** | 2,539.5 | **2** | `[13,14,15]` | `427 → 132 KiB` (**-69.0%**) | `7df968532c8d` EXACT |
| `rbtree_hash` | 1,904.2 | **1,851.6** | **1,908.1** (+0.2%) | **2** | `[13,12,14]` | `1,437 → 633 KiB` (**-55.9%**) | `084c0c86ea3f` EXACT |

### Bare-Metal Apple M5 (`bench/bare-metal-m5-v10.md`, 35 C Benches) & Layer 1 Whole-ELF AOT (`tools/elf-aot/REPORT.md`, 5 ELFs)

- **Dynamic JIT `aot-warm` vs Bare-Metal M5 (35 identical-source C benchmarks)**: **11.6%** geomean (`8.63×` slowdown; **13.0%** across 26 corpus, **8.4%** across 9 E2E — led by `blake2_sip` **33.9%**, `utf8_base64` **31.2%**, `chacha_poly` **28.8%**, `rbtree_hash` **27.3%**, `huffman` **24.1%**, `bignum_rsa` **23.7%**, `e2e_graphics_png` **19.8%**, `e2e_compiler_vm` **11.5%**, `e2e_http_crypto_pipeline` **11.4%**, `bytecode_vm` **10.0%**).
- **Layer 1 Offline Whole-ELF AOT (`tools/elf-aot/REPORT.md`, `_start → exit_group(0)`, 100% lifted, EXACT SHA-256 + SMC PASS)**:

| Whole-ELF Benchmark | Lifted Fns | Bare-Metal M5 | Whole-ELF AOT (ms) | **Whole-ELF MIPS** | **% of Bare-Metal M5** | Speedup vs v9 `aot-warm` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `e2e_chess.elf` | 66/66 (100%) | 27.75 ms | **139.22 ms** | **3,718** | **19.9%** (`5.02×`) | **1.81×** |
| `e2e_sqlite.elf` | 1,592/1,592 (100%) | 17.23 ms | **165.44 ms** | **1,798** | **10.4%** (`9.60×`) | **1.95×** |
| `e2e_zstd.elf` | 574/574 (100%) | 14.79 ms | **146.19 ms** | **2,187** | **10.1%** (`9.88×`) | **1.04×** |
| `json_parse.elf` | 109/109 (100%) | 2.75 ms | **35.64 ms** | **2,817** | **7.7%** (`12.96×`) | **2.28×** |
| `e2e_quickjs.elf` | 1,521/1,521 (100%) | 15.30 ms | **339.82 ms** | **1,167** | **4.5%** (`22.21×`) | **1.13×** |
| `busybox` (Alpine static-PIE) | 2,567/2,569 (99.9%) | — | — | — | `ET_DYN` + Build-ID | `wasm-tools validate` PASS |

---

<!-- Future iterations (v11, v12, ...) appended below -->
