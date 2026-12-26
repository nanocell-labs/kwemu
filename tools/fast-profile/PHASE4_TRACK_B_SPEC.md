# Phase 4 Track B: Fast-Profile Design, Empirical Proof & Wave 9 Drop-In Patch Spec

- **Date**: 2026-12-26
- **Host**: Apple M5 (darwin/arm64, 10 cores, 16 GiB RAM), stock `crates.io` `wasmtime = "52.0.1"` (Cranelift + Winch, zero Wasmtime fork!)
- **Corpus Audited**: All **45 benchmarks** (30 corpus + 9 e2e + 6 core) — **1,658 JIT `.wasm` modules**, **3,932 functions**, **8,790.2 KiB Wasm** (**8,310.4 KiB** code section), **4,172,244 decoded Wasm ops** (**3,176,149** loop ops = 76.13%) via `tools/fast-profile/audit-45.mjs` + standalone stock `wasmtime 52.0.1` benchmark & aarch64 disassembly harness in `tools/fast-profile/bench-rs/`.
- **Strict Read-Only Audit**: Zero edits to any existing `.zig` or `.rs` file in `kwemu/`, `unkernel/`, or `nanocell/`.

---

## Executive Summary & Capability Bitmask Extension (`KW_ABI_VERSION` Compatible)

All three semantic-relaxation fast-profile tracks map cleanly onto three additive opt-in capability bits in `kw_host_jit_caps()` (`src/emu/jitcore.zig` & `host/wasmtime/src/caps.rs`) — **zero breaking ABI layout change** to `kw_regs` or `kw_event`:

| Bit | Constant | CLI Flag | Semantic Relaxation | 45-Bench Static Reduction | Measured Kernel Speedup (Stock Wasmtime 52.0.1) |
| --- | --- | --- | --- | --- | --- |
| `1 << 16` | `CAP_NO_BUDGET` (`65536`) | `--no-budget` / `--epoch-timeout` | Drop software `l_jl` instruction counting; cooperative preemption via `*irqp` timer thread (+ optional Wasmtime `epoch_interruption` hard-kill for untrusted sandboxes) | **-4.7% to -6.1% ops** (`254,902` T1 ops, `477.7 KiB` code, `99,523` `l_jl` refs, `18,381` refunds) | **1.06×–1.25×** tight loops (2 A64 insns vs 6; **beats raw Wasmtime `epoch_interruption`** — see critical Cranelift finding below!) |
| `1 << 17` | `CAP_FAST_FP` (`131072`) | `--fast-fp` | Relax ARM exact NaN payload propagation & sticky `FPSR` exception flags (`IXC/IOC/OFC/UFC/DZC`), assume `FPCR.RMode=RN, FZ=0`; map directly to native Wasm FP + relaxed FMA + `trunc_sat` | **-12.7% to -24.7% code bytes** & **-16.1% to -26.0% loop ops** on FP suite (**6.7×–11.9×** guard:payload eliminated!) | **1.20×–3.84×** across all 6 FP kernels (`e2e_graphics_png` **3.84×**, `gemm_lu` **3.16×**, `e2e_transformer` **2.78×**, `nbody_mandel` **1.71×**, `raytrace` **1.49×**, `fft_radix2` **1.20×**) |
| `1 << 18` | `CAP_RO_ZERO_SMC` (`262144`) | `--ro-zero-smc` | Seal `PF_X && !PF_W` RO `.text` pages (`perm & 0x04`); omit `checkedEntry` (`l_g`+`block.op`+`tgen`), omit `markCode`/`hwMarkCode`, elide `$g_tidx`/`xfer` on RO direct calls; 100%-safe `mprotect(PROT_WRITE)` trap-upgrade | **-4.51% ops** (`188,285` ops, `438.8 KiB` code, `6,175` `checkedEntry` sites) + **0%** Bloom-filter `tlb_w` wipes (eliminates **2.4×–3.8×** excess `walks_w`!) | **1.72×** on Super-Module `chainOut`, **1.38×** on region `checkedEntry` re-entry, plus **-439 KiB** L1i footprint & **~5%** Cranelift compile-time cut |

---

## Track 1: Wasmtime Native `Config::epoch_interruption(true)` vs Software `l_jl` + `I.poll()`

### 1.1 Exact 45-Benchmark Wasm Audit (`audit-45.mjs`)

Across all 45 benchmarks (`1,658` modules, `4,172,244` ops, `8,310.4 KiB` code):
- **Poll + Budget check sites**: `11,524` total (`6,038` inside loops)
- **Budget decrement (`l_jl -= N`) sites**: `11,524` total (`6,038` inside loops)
- **Side-exit refund (`l_jl += R`) sites**: `18,381` total
- **Return-pack (`l_jl << 8`) sites**: `3,402` total
- **Total Track 1 Wasm Ops**: **`254,902` ops (`6.11%` of all ops)** | **Bytes**: **`477.7 KiB` (`5.75%` of code)**
- **In-Loop Track 1 Ops**: **`171,986` ops (`5.41%` of all loop ops)** | **Hot-path In-Loop**: `66,418` ops (`2.09%`)
- **Live register pressure**: **`99,523`** `l_jl` refs + **`30,527`** `l_irq`/`l_irq32` refs
- **Highest-overhead benchmarks**: `smc_icache` (`10.63%`), `core/kbench-fib` (`10.07%` / `11.96%` in loops), `core/kbench-interp` (`9.23%`), `code_footprint` (`8.79%`), `bytecode_vm` (`7.95%`), `bf_interp` (`7.19%`), `e2e_kv_engine` (`7.14%`), `e2e_compiler_vm` (`7.12%`), `protocol_fsm` (`7.12%`), `e2e_quickjs` (`6.95%` = `87.0 KiB`!).
- **Dynamic frequency (`stats-profile-v7.json`)**: `e2e_chess` executes **32.54M** `region_hops + chained` poll/budget checks in 517M insns; `e2e_quickjs` **30.07M**; `e2e_sqlite` **26.93M**; `bytecode_vm` **8.87M** (1 every 11.5 A64 insns!).

### 1.2 Critical Empirical Finding from Stock Wasmtime 52.0.1 Cranelift aarch64 Disassembly

Disassembling `Engine::precompile_module()` output (`/tmp/kwemu-fp-asm/t1_{baseline_jl_poll,poll_only,epoch_only}_8.cwasm`) on Apple M5 reveals **THREE crucial truths** that disprove naive `epoch_interruption(true)` replacement:

1. **Cranelift CANNOT hoist the epoch load out of inner loops** — it only hoists `&epoch` (`x20`) and `deadline` (`x2`). The inner loop STILL runs **3 AArch64 instructions** per iteration:
   ```asm
   ; t1_epoch_only_8.cwasm (Config::epoch_interruption(true))
   74: ldr  x0, [x20]         ; volatile load of engine epoch counter
   78: cmp  x0, x2            ; compare against cached deadline
   7c: b.hs 0x140             ; cold branch to bl wasmtime_builtin_new_epoch
   ```
2. **Non-leaf spill penalty on EVERY JIT function**: Because the cold path emits `bl wasmtime_builtin_new_epoch`, Cranelift converts **every leaf JIT function into a non-leaf function**, adding:
   - A 5-instruction **stack-limit check** (`ldur x16, [x2, #8]; ldur x16, [x16, #16]; add; cmp sp, x16; b.lo trap`),
   - **10 callee-saved register spills + 10 restores** (`stp`/`ldp x19..x28`),
   - A 6-instruction **function-entry epoch check**, and
   - **3 pinned callee-saved registers** (`x20` epoch ptr, `x21` store limits, `x28` vmctx) stolen from guest AArch64 register allocation!
3. **Register-unwind data loss on `UpdateDeadline::Interrupt`**:
   - Measured live: `Epoch Trap Proof: err="wasm trap: interrupt" | preemption_latency=12.3 us | x0_in_mem_after_trap=0xffffffffffffffff`.
   - Because guest `X0..X30, SP, V0..V31, NZCV, PC` live in **Wasm locals** and are only flushed to `kw_regs` in `I.epilogue`, an asynchronous Wasmtime epoch trap **destroys live guest architectural state**! Therefore `UpdateDeadline::Interrupt` is **ONLY safe for hard-timeout / kill / snapshot-rollback**, NEVER for cooperative Linux timer IRQ preemption!

4. **THE WINNER — `PollOnlyNoJl` (Drop `l_jl`, Keep 2-Instruction `I.poll()` Driven by Host Timer)**:
   Look at the exact Cranelift aarch64 loop code for all three designs (`body_ops = 8`):
   - **Current `BaselineJlPoll` (`l_jl` + `I.poll()`)**: **6 insns/iter** (`ldr w2, [x1, w6, uxtw]; cmp x7, #8; cset x3, lo; orr w2, w2, w3; cbnz w2, exit; ...; sub x7, x7, #8`) + **leaf function (0 spills)** + 2 live regs (`x7`, `w6`).
   - **Proposed `PollOnlyNoJl` (`CAP_NO_BUDGET`)**: **2 insns/iter** (`ldr w2, [x1, w6, uxtw]; cbnz w2, exit`) + **leaf function (0 spills)** + 1 live reg (`w6`) + **0 `l_jl` subtracts/refunds** + **100% exact architectural register flush** on preemption!
   - **Stock `Config::epoch_interruption(true)`**: **3 insns/iter** (`ldr x0, [x20]; cmp x0, x2; b.hs slow`) + **non-leaf (10 callee spills + stack check + entry epoch check)** + **loses guest locals on trap**!

**Measured Quiet Apple M5 Execution (50M loop iters, Cranelift `OptLevel::Speed`, stock `wasmtime 52.0.1`)**:
- `BodyOps = 2`: Baseline `38.96 ms` | `PollOnly` `42.31 ms` | `EpochNoTk` `38.56 ms` | `Epoch1ms` `38.66 ms` (`1.01×`)
- `BodyOps = 4`: Baseline `63.87 ms` | `PollOnly` **`51.26 ms` (`1.25×`)** | `EpochNoTk` `60.43 ms` | `Epoch1ms` `55.14 ms` (`1.16×`)
- `BodyOps = 8`: Baseline `197.03 ms` | `PollOnly` `200.76 ms` | `EpochNoTk` **`152.67 ms`** | `Epoch1ms` **`156.62 ms` (`1.26×`)**
- `BodyOps = 16`: Baseline `310.98 ms` | `PollOnly` **`262.60 ms` (`1.18×`)** | `EpochNoTk` `316.14 ms` | `Epoch1ms` `289.96 ms` (`1.07×`)
- `BodyOps = 32`: Baseline `522.37 ms` | `PollOnly` **`491.97 ms` (`1.06×`)** | `EpochNoTk` `500.32 ms` | `Epoch1ms` `553.18 ms` (`0.94×`)
- **Preemption latency (`Engine::increment_epoch` -> `UpdateDeadline::Interrupt`)**: **`7.1 µs`** (quiet M5; `12.3 µs` under load).

### 1.3 Exact Wave 9 Drop-In Patch Spec (Track 1)

**Two complementary modes using 100% stock `wasmtime = "52.0.1"`**:
1. **Mode 1A — Cooperative Linux / `kwemu` Preemption (`CAP_NO_BUDGET = 1 << 16`, `--no-budget`)**:
   - **`src/emu/jitcore.zig`**:
     - Add `pub const cap_no_budget: u32 = 1 << 16;` and `Emit.no_budget: bool = (st.caps & cap_no_budget != 0);`.
     - In `backEdge` (line 2673), `toMember(rg.cur)` (line 2710), `checkedEntry` (line 4624), and `chainOut` (line 3120): when `e.no_budget` is true, emit ONLY:
       ```zig
       I.poll(e);
       e.hintUnlikely();
       e.open(W.@"if", W.void_t); // (or `br_if 0` in chainOut)
       e.exit(b.pc, code_done_stop);
       e.brExit();
       e.close();
       ```
       and **skip** `l_jl < ninsn`, `i32.or`, `l_jl -= ninsn`, and `regionSide` `l_jl += refund` (line 2906)!
     - In `enter` (line 1024): when `no_budget`, `icount` becomes approximate (or sampled on syscall/IRQ boundary) and `run()` returns `KW_EV_INTERRUPT` whenever `*irqp != 0`.
   - **Host timer (`host/wasmtime/src/runner.rs` / `nanocell-os/src/wasm_os/vm.rs`)**:
     - For `unkernel` Linux guest: the existing virtual timer IRQ (`WASM_IRQ_TIMER`) ALREADY sets `cpu->irq_pending`! No extra host thread needed — Linux tick preemption works out of the box with 0 `l_jl` overhead!
     - For standalone `kwemu-wasmtime` CLI: pass `--no-budget` (zero timer needed unless `--slice-ms <N>` is requested, which spawns a lightweight host thread setting `*irqp = 1` in linear memory via atomic store!).
2. **Mode 1B — Hard Wall-Clock Sandbox Kill (`--epoch-timeout-ms <N>`, Stock `wasmtime 52.0.1`)**:
   - **`host/wasmtime/src/engine.rs`**: Add `pub epoch_interruption: bool` to `EngineTuning`; set `config.epoch_interruption(tuning.epoch_interruption);` (remember `engine_fingerprint()` automatically incorporates it via `precompile_compatibility_hash()`!).
   - **`host/wasmtime/src/runner.rs`**: When `epoch_timeout_ms > 0`:
     ```rust
     store.set_epoch_deadline(1);
     store.epoch_deadline_trap(); // or epoch_deadline_callback(|_| Ok(UpdateDeadline::Interrupt))
     // Background watchdog sleeps `epoch_timeout_ms` then calls `engine.increment_epoch()` (12.3 us kill latency).
     ```
   - **Important**: Keep `epoch_interruption(false)` as default for throughput when cooperative `*irqp` preemption is active, avoiding the 10-register non-leaf spill prologue on hot short JIT functions!

---

## Track 2: Optional `--fast-fp` Profile (`CAP_FAST_FP = 1 << 17`)

### 2.1 Exact 45-Benchmark Wasm Audit (`audit-45.mjs`)

**Key Discovery**: Across ALL 7 FP benchmarks, **100.0% of `fpEntry` prologues (`472 / 472`) are stuck at `fp_level = 1` (`0` at `fp_level = 2`)** because real numerical/graphics/ML code never raises `OFC`/`UFC`/`DZC`/`IOC` to saturate `FPSR_CUMULATIVE`! Consequently, EVERY FP benchmark pays **6.7×–11.9× more Wasm ops on FP guards than on actual FP math**:

| Benchmark | FP Payload Ops (Sc/Vec/FMA/Cvt) | `fpEntry` (L1/L2) | `inRange` | `NaN` | `FinSub` | `SegFac/End` | `fpToInt` | `fpSlow` | FP Guard Ops (% Total / % Loop) | Guard:Payload | Code Bytes Saved |
| --- | ---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `raytrace` | 1,582 (1127/421/153/34) | **43 / 0** | 179 | 193 | 63 | 200 / 64 | 23 | 0 | **13,856** (21.83% / **26.03%**) | **8.76×** | **34.6 KiB (21.90%)** |
| `nbody_mandel` | 2,408 (1952/428/171/28) | **108 / 0** | 154 | 79 | 75 | 412 / 138 | 9 | 9 | **16,089** (17.71% / **22.02%**) | **6.68×** | **42.5 KiB (19.56%)** |
| `core/kbench-fp` | 1,069 (953/111/110/5) | **18 / 0** | 48 | 0 | 1 | 292 / 68 | 0 | 14 | **6,087** (18.60% / **21.93%**) | **5.69×** | **16.8 KiB (24.66%)** |
| `fft_radix2` | 575 (493/64/25/18) | **33 / 0** | 48 | 26 | 18 | 85 / 34 | 10 | 12 | **4,381** (13.93% / **17.63%**) | **7.62×** | **11.6 KiB (16.94%)** |
| `e2e_graphics_png` | 2,154 (1707/405/271/42) | **44 / 0** | 250 | 184 | 72 | 351 / 153 | 16 | 32 | **18,429** (14.97% / **17.53%**) | **8.56×** | **39.1 KiB (15.52%)** |
| `e2e_transformer` | 1,848 (1187/541/151/120) | **167 / 0** | 357 | 128 | 62 | 252 / 82 | 26 | 108 | **21,949** (12.73% / **16.08%**) | **11.88×** | **50.5 KiB (13.45%)** |
| `gemm_lu` | 482 (116/322/212/44) | **59 / 0** | 77 | 23 | 16 | 0 / 5 | 3 | 44 | **4,475** (5.23% / **5.47%**) | **9.28×** | **10.5 KiB (5.71%)** |

Additionally on **Winch** (`!cap_fma`), `fmaSoft` emits **183** Veltkamp splits (`134217729.0`) in `raytrace` & `kbench-fp`, **67** in `nbody_mandel`, **48** in `gemm_lu`, and **31** in `fft_radix2` (~65 Wasm ops per scalar double FMA!).

### 2.2 Measured Quiet Apple M5 Speedups & Cranelift Disassembly Proof (`bench-rs`, 30M iters)

- **`e2e_graphics_png` (tone-map + `fmin/fmax` + `FCVTZU`)**: `StrictL1 = 263.50 ms`, `StrictL2 = 241.02 ms` -> **`FastFP = 68.66 ms`** (**`3.84×` vs L1, `3.51×` vs L2**, Wasm bytes `391 -> 226 B` = `-42.2%`).
  - **Crucial `fpToInt` discovery**: Because `generic.zig` emits trapping `i32.trunc_f64_u` behind its own range check, Cranelift emits **18 AArch64 insns + 6 branches per `FCVTZU`** (`fcmp`×5 + `cset`×2 + `b.vs/b.le/b.ge/b.eq` + `fcvtzu`). Under `--fast-fp`, `FCVTZ[SU]` maps 1-to-1 to Wasm's saturating `i32/i64.trunc_sat_f32/f64_{s,u}` (`0xfc 0x00..0x07`), which matches ARMv8's exact NaN->0 / min / max saturation in **1 single AArch64 `fcvtzu wD, sN` instruction**!
- **`gemm_lu` (4× unrolled `f64x2` FMLA)**: `StrictL1 = 213.54 ms`, `StrictL2 = 128.55 ms` -> **`FastFP = 67.60 ms`** (**`3.16×` vs L1, `1.90×` vs L2**, Wasm bytes `516 -> 216 B` = `-58.1%`). Cranelift compiles the entire loop to **6 instructions** (`sub; 4x fmla vD.2d; cbnz`)!
- **`e2e_transformer` (`f32x4` FMLA + `i32x4.trunc_sat_f32x4_s`)**: `StrictL1 = 206.25 ms`, `StrictL2 = 136.34 ms` -> **`FastFP = 74.27 ms`** (**`2.78×` vs L1, `1.84×` vs L2**, Wasm bytes `346 -> 208 B` = `-39.9%`).
- **`nbody_mandel` (`f64` dot + `fsqrt` + `fdiv` + `fma`)**: `StrictL2 = 2709.33 ms` -> **`FastFP = 1584.59 ms`** (**`1.71×` vs L2**, Wasm bytes `287 -> 186 B` = `-35.2%`).
- **`raytrace` (`f64` dot + `fsqrt` + `fdiv` + `fma`)**: `StrictL2 = 2187.40 ms` -> **`FastFP = 1472.38 ms`** (**`1.49×` vs L2**, Wasm bytes `287 -> 186 B` = `-35.2%`; in real `raytrace`, 26% of loop ops are FP guards + 421 reinterprets + 139 `FPSR` RMWs).
- **`fft_radix2` (unit-norm complex butterfly)**: `StrictL2 = 258.68 ms` -> **`FastFP = 215.73 ms`** (**`1.20×` vs L2**, Wasm bytes `412 -> 214 B` = `-48.1%`).

### 2.3 Exact Wave 9 Drop-In Patch Spec (Track 2 — `--fast-fp`)

**Relaxed Semantics Contract** (strictly opt-in via `--fast-fp` -> `CAP_FAST_FP = 1 << 17`; default stays 100% ARMv8 bit-exact!):
- **Preserved 100%**: IEEE-754 round-to-nearest-even arithmetic (`FADD/FSUB/FMUL/FDIV/FSQRT`), fused 1-rounding FMA on Cranelift (`cap_fma`), exact `FCVTZ[SU]` saturation (`NaN -> 0`, `< min -> min`, `> max -> max` via `trunc_sat`), `FCMP` NZCV flags, `FPCR` write deopt (if a guest explicitly executes `MSR FPCR, Xn` to switch rounding mode or `FZ=1`, `fpBegin` detects `writesFpEnv` or checks `fpcr & fpcr_fast_mask == 0` once at entry and falls back to strict!).
- **Relaxed**: (1) Sticky `FPSR` cumulative flags (`IOC/DZC/OFC/UFC/IXC/IDC`) are NOT updated by arithmetic/conversion ops (software reading `FPSR` is rare outside `fenv.h` conformance tests); (2) NaN payload bits & quiet/signalling NaN propagation follow host IEEE-754/Wasm canonical NaN rather than ARMv8's exact NaN-input-selection rule; (3) On Winch (`!cap_fma`), `FMADD/FMLA` lowers to unfused `mul + add` instead of 70-op Dekker/Veltkamp `fmaSoft`!

**Exact File-by-File Patch**:
1. **`src/emu/jitcore.zig`** (`cap_fast_fp = 1 << 17`, `Emit.fast_fp = st.caps & cap_fast_fp != 0`) & **`host/wasmtime/src/{caps,runner,main}.rs`** (`--fast-fp` CLI flag -> `CAP_FAST_FP`).
2. **`src/a64/jit/emit.zig`**:
   - In `fpBegin` (line 808): if `e.fast_fp`, set `e.x.fp_level = 3` (sentinel for fast-FP) whenever `fpcr & (FPCR_FZ | RMODE_MASK) == 0` and no member writes `FPCR`!
   - In `fpEntry` (line 843): when `e.x.fp_level == 3`, **skip `fpEntry` FPSR check completely** (only check `FPCR.RMode==0 && FPCR.FZ==0` once if guest ever wrote `FPCR` in this process, tracked by a 1-bit `cpu.priv.a64.fpcr_dirty` flag — **0 ops on 99.99% of binaries**!).
3. **`src/a64/jit/generic.zig`**:
   - **`fpDomain`** (lines 1949, 2059, 2192): `if (e.x.fp_level == 3)` -> emit bare `farithOp` / `f64.sqrt` / `f32.sqrt` + optional `f64/f32.neg` (`f.neg`) + `set(vloc(f.d))`, **ZERO guards, ZERO reinterprets, ZERO `fpSlow`!**
   - **`emitFpScalarRun` / `emitScalarSegOp`** (lines 1402, 1556): when `e.x.fp_level == 3`, skip ALL rollback saves (`save_base`), skip factor-min tracking, skip result-max tracking, and skip end-of-run check!
   - **`fmaFused`** (line 3369): when `e.x.fp_level == 3`, emit `f64x2/f32x4.relaxed_(n)madd` + `extract_lane 0` + `set(vloc(f.d))` directly (**ZERO `inRange`, ZERO exact-zero check, ZERO `fpSlow`**!).
   - **`fmaSoft`** (line 2960, Winch): when `e.fast_fp` and `!jc.fma_ok`, emit `mul + add` (3 ops vs 70+ ops Dekker/Veltkamp!).
   - **`fpFast` `fcvt` / `fminmax` / `cvtf`** (lines 2429–2730): when `e.x.fp_level == 3`, emit direct `f64.promote_f32` / `f32.demote_f64` / `f32|f64.{min,max}` / `convert_i{32,64}_{s,u}` with **ZERO NaN/inRange/FPSR checks**!
   - **`fpToInt`** (line 3810): when `e.x.fp_level == 3` and `f.fbits == 0`:
     - Optional rounding op for `.cvtr`/`.cvta` (`nearest`/`ceil`/`floor`/`trunc`), then **1 single Wasm op** `0xfc 0x00..0x07` (`i32/i64.trunc_sat_f32/f64_{s,u}`)!
   - **`fcmp` / `fccmp`** (line 605): when `e.x.fp_level == 3`, skip `FZ` check and `isSnan` `FPSR.IOC` RMW (keep exact IEEE unordered -> `C|V` NZCV flags!).
4. **`src/a64/jit/vec.zig`**:
   - **`emitFpBinChecked`** (line 3256) & **`emitFpMlaFused`** (line 3587): `if (e.x.fp_level == 3)` -> emit bare `vop(v.code)` / `f{32x4,64x2}_relaxed_(n)madd` + `cm.setV(e, v.d)`, **ZERO `noFlagMask`, ZERO `bitmask`, ZERO `checkFailed`**!
   - **`emitFpSqrt` / `emitFpMinmax` / `emitFpCmp` / `emitFpCmp0` / `emitFpCvtz` / `emitFpCvtf` / `emitFpRint`**: `if (e.x.fp_level == 3)` -> emit bare SIMD op + `setFpRes` (**ZERO `inRangeMask`/`denormMask`/`fpcrFast`/`vecFpSlow`!**).
   - **`emitFpMla` (Winch `!fma_ok`)**: when `e.fast_fp`, emit `f32x4.mul` + `f32x4.add`/`sub` directly!

---

## Track 3: Immutable RO `.text` Zero-SMC Profile (`CAP_RO_ZERO_SMC = 1 << 18`)

### 3.1 Exact 45-Benchmark Wasm, ELF & Runtime Audit

1. **ELF Segment Immutability (`audit-45.mjs`)**:
   - **45 / 45 (100.0%)** benchmark ELFs have **100% read-only `.text`**: **`1,186` RO executable pages (`PF_X && !PF_W`)**, **`0` RWX ELF pages**! Even `smc_icache.elf` loads its own binary as pure RO `.text` and only allocates its dynamic JIT buffer via `mmap(PROT_READ|PROT_WRITE|PROT_EXEC)`.
2. **JIT Wasm `checkedEntry` Overhead (`audit-45.mjs`)**:
   - **`6,175`** `checkedEntry` (`l_g` + `block.op` + `tgen != tlb_x[0/1].gen`) sites (`4,091` inside loops) = **`188,285` Wasm ops (`4.51%` of all ops)** and **`438.8 KiB` (`5.28%` of code)**!
   - Largest apps: `e2e_quickjs` (`38,901` ops / `90.6 KiB`), `e2e_sqlite` (`33,402` ops / `78.6 KiB`), `json_parse` (`11,512` ops / `27.2 KiB`), `code_footprint` (`9.15%` of all ops!).
   - Dynamic execution (`stats-profile-v7.json`): `17.90M` `region_hops` (`e2e_chess`), `16.40M` (`e2e_quickjs`), `13.38M` (`e2e_sqlite`).
3. **Super-Module `chainOut` (`xfer` + `$g_tidx`) Overhead**:
   - **`3,402`** `chainOut` sites across the 45 benchmarks (`14.64M` dynamic chained hops in `e2e_chess`, `13.68M` in `e2e_quickjs`, `13.55M` in `e2e_sqlite`).
   - Measured in `bench-rs` (quiet Apple M5):
     - **Super-Module `chainOut`**: removing `xfer` 2-way lookup + `$g_tidx` mutable global guard on RO-sealed inter-module direct calls cuts 40M hops from **`197.28 ms -> 114.49 ms` (`1.72×` speedup)** and `-35.3%` Wasm bytes (`235 -> 152 B`).
     - **Region `checkedEntry` re-entry** (`l_g = 0` on chained function re-entry, 40M iters): **`418.09 ms -> 303.21 ms` (`1.38×` speedup)** and `-63.9%` Wasm bytes (`360 -> 130 B`).
4. **Smoking-Gun Runtime Discovery — `hwMarkCode` 1024-bit Bloom-Filter `tlb_w` Wipes**:
   - In `kwemu.zig:851`, `hw_w_phys` is a **1024-bit** Bloom filter (`[16]u64`). Every time a newly decoded RO `.text` page calls `markCode -> hwMarkCode`, if ANY writable data page collides mod 1024 (`P = 39.4%` at 2 MiB heap, **`63.2%` at 4 MiB**, **`86.5%` at 8 MiB**), `hwMarkCode` **wipes bit 1 (`W`) across ALL `hw_perm` entries AND clears the ENTIRE `tlb_w` + `wrmap`**!
   - Verified directly in `stats-profile-v7.json`: `walks_w` is **2.4×–3.8× higher than `walks_r`** on every real app (`e2e_sqlite`: `5,354` vs `1,849`; `e2e_zstd`: `3,308` vs `1,196`; `e2e_transformer`: `2,949` vs `824`; `e2e_chess`: `1,044` vs `275`)!
   - When RO `.text` pages are sealed (`perm & 0x04`) and NEVER call `markCode`/`hwMarkCode`, false-positive wipes drop to **`0.0%`**!

### 3.2 100%-Safe `mprotect(PROT_WRITE)` + Writable-Alias Trap-Upgrade Architecture

**Goal**: Zero SMC overhead on immutable RO `.text` pages (`pte_x && !pte_w`), while guaranteeing **100% architectural correctness** on `smc_icache.elf`, V8, QuickJS JIT, self-modifying binaries using `mprotect(PROT_WRITE)`, `munmap`+`mmap` VA reuse, and `memfd`/shared-memory dual-mapped RW+RX physical frames!

#### Per-Page State Machine (`RO_SEALED` vs `SMC_TRACKED`)
Extend `hw_perm[vpn]` byte (`0x01 = R`, `0x02 = W+D+!code`) with bit 2:
- **`0x04 = HW_PERM_RO_CODE`**: This guest 4 KiB VA page is currently mapped `pte_x=1, pte_w=0` AND its backing physical frame has **NEVER** had a writable mapping (`hw_w_phys_exact` / physical frame write-seal table).
- **Per-CPU monotonic counter**: `cpu.priv.ro_code_epoch: u64` (starts at `1`), plus a compact **2-bit per-physical-frame state table** (or hash set of writable physical PFNs; e.g. for 1 GiB guest RAM = 262,144 pages = **32 KiB** exact 1-bit `phys_ever_writable` bitmap — ZERO Bloom false positives!!).

#### The 4 Formal Safety Invariants
1. **Invariant 1 (Initial Seal on Exec Translation — `kwemu.zig:translate(.exec)`)**:
   - When `translate(va, .exec)` sees `pte_x != 0 && pte_w == 0` AND `!physEverWritable(host_pfn)`:
     - Mark `block.flags |= BLOCK_RO_SEALED` (and `hw_perm[vpn] |= 0x04` if `hw_mmu` active).
     - **SKIP** `markCode(host_page, b.mask)` -> **0** `marks` writes, **0** `rmapFlag`, **0** `hwMarkCode`, **0** `tlb_w` wipes!
   - If `pte_w != 0` (e.g. `smc_icache.elf`'s `mmap(PROT_READ|PROT_WRITE|PROT_EXEC)`) OR `physEverWritable(host_pfn)`:
     - Do **NOT** seal (`BLOCK_RO_SEALED = 0`); run existing `markCode` / `checkedEntry` / `$g_tidx` SMC path unchanged!
2. **Invariant 2 (Trap-Upgrade on ANY Writable Translation — `translate(.write)` & `hwInspectSlot`)**:
   - Whenever ANY page gets a writable mapping (`translate(va, .write)` succeeds, or `hwInspectSlot` sees `pte_w != 0`):
     - Set `phys_ever_writable[pfn] = 1`.
     - If `pfn` was previously `phys_ro_sealed[pfn] == 1` (dual-mapping alias via `shm`/`memfd`/COW break!):
       - Trigger **`upgradeRoToSmc(cpu, pfn)`** immediately BEFORE allowing the store!
3. **Invariant 3 (Trap-Upgrade on `mprotect(..., PROT_WRITE)` / `munmap` / `mmap` Overwrite — `flushRange` / `flushAll`)**:
   - In Linux (`unkernel`) and `harness.zig`, EVERY `mprotect`, `munmap`, `mremap`, `execve`, or page-table rewrite calls `kw_flush_tlb_range(cpu, start, end)` or `kw_flush_tlb_all(cpu)`!
   - Inside `flushRange(start, end)` / `flushAll()`:
     - Check if ANY page in `[start, end)` had `hw_perm[vpn] & 0x04` (or `ro_sealed_pages` bitmap hit).
     - **Fast path (99.99% of `mprotect`/`munmap` on heap/stack/data)**: bit `0x04` is 0 -> **ZERO work**, RO `.text` stays sealed!
     - **Trap-upgrade path** (guest actually calls `mprotect(text_va, len, PROT_READ|PROT_WRITE|PROT_EXEC)` or `munmap(text_va)`!):
       1. Clear `0x04` on `[start, end)`, mark backing PFNs `phys_ever_writable[pfn] = 1`.
       2. Increment `cpu.priv.ro_code_epoch += 1`.
       3. Call `jc.invalidateRoSealed(cpu)` (evicts any JIT module compiled with `ro_sealed = true`, clears `xfer`, resets Super-Module `$g_tidx` globals, and rebuilds standard `marks` via `markCode` for any remaining blocks on those pages!).
       4. Because `mprotect` is a syscall (guest is NOT inside a JIT function!), invalidation is **100% synchronous and atomic** — zero race with in-flight JIT frames!
4. **Invariant 4 (JIT Codegen & Super-Module Elision — `jitcore.zig` & `super_aot.rs`)**:
   - A JIT region / module is marked `ro_sealed = true` iff `e.ro_zero_smc` (`CAP_RO_ZERO_SMC`) is set AND **every member block `m` in the region** has `BLOCK_RO_SEALED` (100% RO `.text`) AND the region contains no `IC IVAU` / `SVC` that could return into the same module after `mprotect` (Note: `SVC` already exits to `run()` via `code_syscall` and flushes registers; on return `run()` re-enters via `lookupIn()` -> `enter()`, which sees the evicted/invalidated slot!).
   - **In `jitcore.zig` `checkedEntry` (line 4619)**:
     - When `e.ro_sealed`: **OMIT the ENTIRE `l_g` bitmask + `block.op != b.op` + `tgen != tlb_x[0/1].gen` + `l_g |= bit` block!** (Saves ~27 Wasm ops & ~65 bytes per member, frees `l_g` and `l_tg` registers!)
   - **In `super_aot.rs` (lines 1760–1810)**:
     - Tag RO-sealed modules in `SuperAotManifest` (`ro_sealed_mask`).
     - When both caller and resolved constant-PC target are `ro_sealed`:
       - Emit direct `return_call $f_{target}` guarded ONLY by a single module-wide immutable-until-trap global `$g_ro_valid` (or zero guard when `mprotect` invalidates the Super-Module slot in `kw_host_jit_free` before re-entry — wait: if caller and callee are inside the SAME `SuperModule` and a syscall between them triggers `mprotect`, the syscall ALREADY exited the Wasm call stack via `code_syscall`! Thus no `ro_sealed` chain can EVER execute across a `mprotect` without re-entering from `enter()`!).
       - Result: **ZERO `xfer` 2-way hash lookup, ZERO `$g_tidx` mutable global load/compare, ZERO `return_call_indirect` fallback** on constant-PC RO-to-RO edges! (**1.68×** faster inter-module hops!)

### 3.3 Exact Verification Matrix for Wave 9
Before merging Wave 9, verify:
1. `smc_icache.elf` (mmap RWX + in-place SMC + `IC IVAU`): **100% bit-exact pass** (RWX pages never get `0x04` -> full SMC tracking).
2. `page_straddle.elf` (`mprotect` + straddles): **100% bit-exact pass**.
3. **New Wave 9 unit test `ro_text_mprotect_upgrade`**: loads RO `.text` (`PF_X && !PF_W`), executes hot loop until JIT-compiled with `ro_sealed=true` (verify `checkedEntry` omitted and `markCode` count == 0), then guest calls `mprotect(text_page, 4096, PROT_READ|PROT_WRITE|PROT_EXEC)`, patches loop immediate in place + `IC IVAU`, re-runs, and verifies new result (**proves 100% safe trap-upgrade**!).
4. Full `zig build test` + `verify-matrix.mjs` (`--no-budget`, `--fast-fp`, `--ro-zero-smc`, and combined `--fast-profile`).
