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

<!-- Future iterations (v3, v4, ...) appended below -->
