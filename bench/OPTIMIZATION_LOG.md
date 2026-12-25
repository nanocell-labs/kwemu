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

<!-- Future iterations (v2, v3, ...) appended below -->
