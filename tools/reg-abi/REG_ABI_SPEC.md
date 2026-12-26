<!-- SPDX-License-Identifier: MIT -->
<!-- Copyright (C) 2026 nanocell-labs -->

# Wave 11 Track 5: `kwemu` + `Super-AOT` Wasm Multi-Value Register-Passing ABI Proof & Wave 12 Integration Spec

- **Date**: 2026-12-26
- **Host**: Apple M5 (`darwin/arm64`, 10 cores, 16 GiB RAM), **100% stock `crates.io` `wasmtime = "52.0.1"`** (Cranelift `OptLevel::Speed`, `RegallocAlgorithm::Backtracking`, zero Wasmtime fork!)
- **Artifacts in `tools/reg-abi/`** (MIT license, zero edits to `kwemu/src/`, `kwemu/host/`, `unkernel/`, or `nanocell/`):
  - `audit-reg-abi.mjs` + `audit-report.json`: static + dynamic `struct kw_regs` spill/reload audit across real dumped Super-Modules (`e2e_sqlite`, `e2e_chess`, `e2e_quickjs`, `json_parse`).
  - `promote-reg-abi.mjs` + `promote-report.json`: real Wasm-to-Wasm Multi-Value Reg-ABI Promoter (`24 / 24` real promoted Super-Modules `PASS` `wasm-tools validate --features=all` and compile cleanly via stock Wasmtime 52.0.1 Cranelift AOT).
  - `bench-rs/` + `bench-report.json`: standalone stock Wasmtime 52.0.1 Cranelift AArch64 ABI ceiling probe, disassembly harness, and 4-workload × 14-variant executing A/B benchmark (`100%` bit-exact full-run + mid-chain `EV_BUDGET` parity).

---

## 1. Executive Summary & The Five Empirical Discoveries

Even after `CAP_HW_MMU` (`memory 1`), `CAP_RO_ZERO_SMC`, and Super-Module AOT v2 (`#283`, direct `return_call` + native `BL`/`RET` hardware RAS), every inter-region `return_call`, `v2_xfer`, and `BL`/`RET` `call` still uses the legacy `(x, cpu, irqp, jl) -> i64` ABI, spilling **10–12** written ARM64 GPRs to `mem 0` (`struct kw_regs`, offsets `0..248`) on exit and reloading **12–15** GPRs on callee entry — **24.1–28.1 `mem 0` loads+stores per hop**, occurring **16.0M–20.8M times per run** (once every **16.8–24.8 AArch64 instructions**!).

Our empirical Cranelift AArch64 disassembly + live Apple M5 benchmarks uncovered **five decisive architectural laws** that MUST govern Wave 12:

1. **Stock Wasmtime 52.0.1 Cranelift AArch64 `tail` CC Exact Hardware Register Ceiling**:
   - **Inputs**: `x2 = callee_vmctx`, `x3 = caller_vmctx`, **`x4..x7` = ONLY 4 GPR Wasm `i64` parameters** (`0` stack spills!). Parameter 5+ spills onto the native stack (`ldur/stur [sp, #0x10+]`), hitting a **2.15× latency cliff** between `6` params (`1.02 ns/hop`) and `7` params (`2.20 ns/hop`)!
   - **Returns**: **`x2..x7` = 6 GPR Wasm `i64` returns** (`0` stack spills!). Return 7+ spills to memory via `[x8]` (ARM64 indirect return area), hitting a **1.92× latency cliff** between `6` returns (`1.31 ns/call`) and `7` returns (`2.51 ns/call`)!
2. **Legacy 4-Context Params `(x, cpu, irqp, jl)` Starve Register-Passing**:
   - Passing `(x, cpu, irqp, jl)` consumes **ALL 4** hardware GPR arg registers (`x4..x7`), forcing EVERY promoted guest register onto the stack (`K=5 x0..x3,sp` with 4-ctx runs at **`0.989×` geomean** — slower than baseline!).
   - **Solution**: Hoist `(x32, cpu32, irq32)` (and 64-bit cold fallbacks) into **Super-Module Wasm globals** initialized once in the thin legacy entry wrapper `f{j}`. This yields:
     - **`1-ctx` mode** (`jl` in `x4`, **`K=3` guest GPRs in `x5..x7`**): **0 stack-arg spills, 0 stack-return spills!**
     - **`0-ctx` mode** (with `CAP_NO_BUDGET`, **`K=4` guest GPRs in `x4..x7`**): **0 stack-arg spills, 0 stack-return spills!**
3. **Naive `x0..x7 + sp` (`K=9`) Regresses (`0.831×` Geomean), While PGO-Optimal Top-3/4 Crushes Baseline (`1.39×–1.44×` Geomean)**:
   - On real Clang/LLVM AArch64 ELFs, `x4..x7` are cold (adding only `+1.6%`–`+3.8%` edge coverage over `x0..x3`), whereas **`x8, x30, x0, x9, x19, x20, sp`** (and `x12, x13, x22` on `e2e_chess`) dominate **60%–94%** of all edges!
   - Passing `K=9` (`x0..x7,sp`) triggers **56** stack-arg/spill ops + **18** callee-saved `x19..x26` saves + `+22%` AArch64 code bloat (`0.636×` on `chess`, `0.858×` on `quickjs`, `0.969×` on `sqlite`)!
   - **PGO-Optimal Top-3 (`1-ctx, 0 spills`)** hits **`1.388×` geomean** (`1.597×` sqlite, `1.520×` json_parse, `1.289×` quickjs, `1.186×` chess) with **0 stack spills** and **`-7%` to `-11%` AArch64 instructions**!
   - **PGO-Optimal Top-4 (`0-ctx CAP_NO_BUDGET, 0 spills`)** hits **`1.437×` geomean** (`1.615×` sqlite, `1.514×` json_parse, `1.453×` quickjs, `1.202×` chess)!
4. **Reject Hybrid `f64`/`v128` GPR-Smuggling (`d0..d7`)**:
   - Although passing extra `i64` guest registers via `f64.reinterpret_i64` in Apple M5's `d0..d7` FP/SIMD registers achieves **0 stack spills** (`502` insns, `4` callee-saves, `-70%` `kw_regs` traffic), Apple M5's `mov xN, vM.d[0]` / `fmov dM, xN` cross-bank moves incur 3–4 cycles each (`4i+2f = 4.18 ns/hop` vs pure `6i = 1.02 ns/hop` — **4.1× slower**!). Pure `i64` PGO Top-3/4 beats hybrid `3i+5f`/`4i+4f` by **`+20%` to `+49%`** across all 4 workloads!
5. **Uniform PGO Top-K Beats Callee-Specific Live-In/Out Masks**:
   - Wasm `return_call` mandates **identical result types** between caller and callee, preventing specialized masks from returning live-outs through tail-call chains and forcing extra bridge stores/loads whenever caller and callee live-sets diverge (`1.19×` geomean, `0.801×` on `chess` vs **`1.39×–1.44×`** uniform PGO Top-3/4). Moreover, a single shared `$cold_indirect_tramp` helper shrinks hot Wasm ops (`-1.0%` to `-1.3%`) and hot code bytes (`-1.4%` to `-1.8%`) across all 4 real Super-Modules!

---

## 2. Static & Dynamic Audit of Real Dumped Super-Modules (`audit-reg-abi.mjs`)

Real JIT modules were dumped from `kwemu-wasmtime --hw-mmu --ro-zero-smc` and linked via `kwemu-wasmtime super-link` (`e2e_sqlite`, `e2e_chess`, `e2e_quickjs`, `json_parse`), then combined with real dynamic transition counts (`chained + v2_xfer`) from `bench/stats-profile-v8.json`:

| Guest | Funcs (`W/D`) | Pro+Epi Ops % | Pro+Epi Bytes % | Avg GPR `Ld/St`/Fn | Edge `Ld+St` | RAW/Edge | Direct Edges (`v2/rc/bl`) | Dyn Hops (`M`) | A64 Insns/Hop | Dyn `mem0` GPR Ops (`M`) |
| --- | :---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **`e2e_sqlite`** | `480 / 105` | `5.98%` | `7.54%` | `11.9 / 10.1` | **`24.13`** | `7.88` | `1247` (`669/530/48`) | **`17.69 M`** | `16.8` | **`426.8 M`** |
| **`e2e_chess`** | `146 / 24` | `6.29%` | `7.92%` | `15.0 / 11.2` | **`28.07`** | `8.79` | `452` (`108/318/26`) | **`20.85 M`** | `24.8` | **`585.2 M`** |
| **`e2e_quickjs`** | `485 / 102` | `6.12%` | `7.67%` | `13.7 / 11.9` | **`28.04`** | `9.83` | `1242` (`681/523/38`) | **`15.97 M`** | `24.8` | **`447.8 M`** |
| **`json_parse`** | `188 / 29` | `6.72%` | `8.51%` | `12.5 / 10.5` | **`25.28`** | `7.73` | `517` (`211/256/50`) | **`4.10 M`** | `24.5` | **`103.7 M`** |

### 2.1 Top-8 Hottest ARM64 GPRs per Real Super-Module (Edge Load% / Store% / RAW Handoff%)

- **`e2e_sqlite`**: **`x8`** (`87/93/80%`), **`x30`** (`82/84/73%`), **`x0`** (`78/82/67%`), **`x9`** (`70/80/56%`), **`x19`** (`77/70/57%`), **`x21`** (`67/63/46%`), **`sp`** (`74/50/42%`), **`x1`** (`58/64/38%`).
- **`e2e_chess`**: **`x8`** (`80/83/69%`), **`x12`** (`75/73/57%`), **`x9`** (`71/76/54%`), **`x13`** (`71/69/49%`), **`x22`** (`74/62/44%`), **`x10`** (`73/60/45%`), **`x15`** (`64/68/45%`), **`x11`** (`70/61/44%`).
- **`e2e_quickjs`**: **`x30`** (`94/94/89%`), **`x8`** (`89/90/80%`), **`x0`** (`90/88/80%`), **`x1`** (`78/78/64%`), **`x20`** (`79/76/63%`), **`x9`** (`71/74/53%`), **`x19`** (`80/65/55%`), **`sp`** (`75/69/54%`).
- **`json_parse`**: **`x8`** (`93/81/77%`), **`x30`** (`87/85/77%`), **`x0`** (`77/72/58%`), **`x9`** (`75/70/54%`), **`x19`** (`71/69/52%`), **`sp`** (`82/57/49%`), **`x20`** (`64/60/43%`), **`x29`** (`69/55/39%`).

### 2.2 Width-K Sweep (Eliminated GPR `mem 0` Ops/Edge, % of All GPR Edge Traffic, Dynamic Millions Saved)

| ABI Register Set | `e2e_sqlite` | `e2e_chess` | `e2e_quickjs` | `json_parse` |
| --- | ---: | ---: | ---: | ---: |
| `x0..x3` (`K=4`) | `4.2` (`17.5%`, `75M`) | `3.5` (`12.4%`, `72M`) | `5.3` (`18.9%`, `84M`) | `3.6` (`14.2%`, `15M`) |
| `x0..x3 + sp` (`K=5`) | `5.5` (`22.7%`, `97M`) | `4.3` (`15.2%`, `89M`) | `6.7` (`24.0%`, `107M`) | `5.0` (`19.7%`, `20M`) |
| `x0..x7` (`K=8`) | `4.6` (`19.2%`, `82M`) | `4.0` (`14.1%`, `83M`) | `6.4` (`22.7%`, `102M`) | `4.4` (`17.2%`, `18M`) |
| `x0..x7 + sp` (`K=9`) | `5.9` (`24.3%`, `104M`) | `4.8` (`17.0%`, `99M`) | `7.8` (`27.8%`, `125M`) | `5.7` (`22.7%`, `24M`) |
| **PGO-Optimal Top-3 (`K=3`, 0 spill w/ `1-ctx`)** | **`5.0` (`20.9%`, `89M`)** | **`4.6` (`16.3%`, `95M`)** | **`5.5` (`19.5%`, `87M`)** | **`5.0` (`19.6%`, `20M`)** |
| **PGO-Optimal Top-4 (`K=4`, 0 spill w/ `0-ctx`)** | **`6.5` (`27.1%`, `116M`)** | **`6.0` (`21.3%`, `125M`)** | **`7.0` (`25.0%`, `112M`)** | **`6.4` (`25.3%`, `26M`)** |
| **PGO-Optimal Top-5 (`K=5`)** | **`8.0` (`33.2%`, `142M`)** | **`7.3` (`26.2%`, `153M`)** | **`8.6` (`30.5%`, `137M`)** | **`7.8` (`30.8%`, `32M`)** |
| **PGO-Optimal Top-6 (`K=6`)** | **`9.3` (`38.6%`, `165M`)** | **`8.7` (`30.9%`, `181M`)** | **`10.0` (`35.7%`, `160M`)** | **`9.2` (`36.3%`, `38M`)** |
| **PGO-Optimal Top-8 (`K=8`)** | **`11.8` (`48.8%`, `208M`)** | **`11.3` (`40.3%`, `236M`)** | **`12.9` (`46.0%`, `206M`)** | **`11.7` (`46.2%`, `48M`)** |
| Callee Live-In Ceiling (`max 6`) | `9.5` (`39.5%`) | `9.7` (`34.5%`) | `10.3` (`36.8%`) | `9.4` (`37.3%`) |

> **Key Takeaway**: PGO-Optimal **Top-4** eliminates **more** `mem 0` traffic than `x0..x7 + sp` (`K=9`) on `e2e_sqlite` (`27.1%` vs `24.3%`), `e2e_chess` (`21.3%` vs `17.0%`), and `json_parse` (`25.3%` vs `22.7%`) with **5 fewer Wasm parameters** and **0 stack spills**!

---

## 3. Stock Wasmtime 52.0.1 Cranelift AArch64 Probes, Disassembly & Executing A/B Benchmarks

### 3.1 Cranelift AArch64 `tail` CC Hardware Ceiling (`bench-rs` + `objdump -d`)

| Probe | `2` | `4` | `5` | `6` | **`7` (CLIFF!)** | `8` | `9` | `10` | `12` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`return_call` Params (`ns/hop`)** | `0.709` | **`0.656`** (`0` spills) | `0.813` (`1` sp) | `1.021` (`2` sp) | **`2.200`** (`3` sp) | `2.333` | `2.542` | `2.447` | `2.527` |
| **Multi-Value `call`/`ret` (`ns/call`)** | `1.632` | **`0.915`** (`0` in / `0` out) | `1.321` (`1` in / `0` out) | **`1.308`** (`2` in / `0` out) | **`2.510`** (`3` in / `1` `[x8]`) | `2.556` | **`4.033`** | `3.300` | `4.579` |
| **Hybrid `4i + Nf` (`ns/hop`)** | — | — | — | `4.178` (`4i+2f`) | — | `4.750` (`4i+4f`) | — | `4.789` (`4i+6f`) | `5.362` (`4i+8f`) |

**Verified Exact Cranelift AArch64 Disassembly (`objdump -d` on `.cwasm`)**:
```asm
; probe_tail_p4 (4 Wasm i64 params -> ZERO stack spills! x2=vmctx, x3=caller_vmctx, x4..x7=params)
  80: sub  x4, x4, #0x1
  84: add  x5, x5, x6
  88: eor  x6, x6, #0xf
  8c: eor  x7, x7, #0x10
  90: mov  x3, x2
  94: ldp  x29, x30, [sp], #0x10
  98: b    <wasm[0]::function[2]>        ; 0 stack loads, 0 stack stores!

; probe_mv_v6 (6 Wasm i64 returns -> ZERO stack return spills! Returns in x2..x7)
  d4: add  x2, x4, x5    ; ret 0 -> x2
  d8: add  x3, x5, #0x4  ; ret 1 -> x3
  dc: add  x4, x6, #0x7  ; ret 2 -> x4
  e0: add  x5, x0, #0xa  ; ret 3 -> x5
  e4: add  x6, x8, #0xd  ; ret 4 -> x6
  e8: add  x7, x7, #0x10 ; ret 5 -> x7
  f4: ret                ; 0 [x8] return-area stores!

; probe_mv_v7 (7 Wasm i64 returns -> 7th spills to [x8] indirect return area!)
 110: add  x0, x9, #0x13
 114: stur x0, [x8]      ; ret 6 -> MEMORY SPILL!
```

### 3.2 Executing Multi-Region Lifted Call-Chain A/B Benchmarks (Apple M5, 12M Hops, 9 Interleaved Rounds, 100% Bit-Exact Full + `EV_BUDGET` Parity)

Every workload executes 4 chained regions (`R0 -> BL/RET call R1 -> return_call R2 -> BL/RET call R3 -> return_call R0`) using real `struct kw_regs` (`mem 0`) + `guest_va` (`mem 1`), matching our real audit's per-region register sets and `insns/hop`. All 39 generated `.wasm` files pass `wasm-tools validate --features=all` (`39 / 39 PASS`).

| ABI Variant | `sqlite_btree` (`ns/hop`, Spd) | `chess_eval` (`ns/hop`, Spd) | `quickjs_interp` (`ns/hop`, Spd) | `json_parse` (`ns/hop`, Spd) | **4-WL Geomean** | `sqlite` R0..R3 A64 Insns (`sp` / `save` / `kw_regs`) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| **`Baseline (4-ctx, K=0)`** | `6.892` (`1.000×`) | `6.210` (`1.000×`) | `9.543` (`1.000×`) | `7.632` (`1.000×`) | **`1.000×`** | `536` (`0` / `12` / `138`) |
| `RegABI K=4 (4-ctx, x0..x3)` | `7.084` (`0.973×`) | `6.979` (`0.890×`) | `9.583` (`0.996×`) | `7.418` (`1.029×`) | `0.971×` | `535` (`32` / `11` / `101`) |
| `RegABI K=5 (4-ctx, x0..x3,sp)` | `6.288` (`1.096×`) | `7.127` (`0.871×`) | `9.586` (`0.995×`) | `7.573` (`1.008×`) | `0.989×` | `553` (`40` / `11` / `86`) |
| `RegABI K=5 (1-ctx, x0..x3,sp)` | `5.967` (`1.155×`) | `7.192` (`0.863×`) | `7.869` (`1.213×`) | `6.448` (`1.184×`) | `1.094×` | `519` (`16` / `9` / `86`) |
| **`RegABI K=3 PGO-Opt (1-ctx, 0sp)`** | **`4.316` (`1.597×`)** | **`5.238` (`1.186×`)** | **`7.405` (`1.289×`)** | **`5.020` (`1.520×`)** | **`1.388×`** | **`499` (`0` / `7` / `108`)** |
| **`RegABI K=4 PGO-Opt (0-ctx, 0sp)`** | **`4.267` (`1.615×`)** | **`5.167` (`1.202×`)** | **`6.570` (`1.453×`)** | **`5.042` (`1.514×`)** | **`1.437×`** | **`475` (`0` / `9` / `94`)** |
| **`RegABI K=5 PGO-Opt (1-ctx)`** | **`4.285` (`1.608×`)** | `5.769` (`1.076×`) | **`7.125` (`1.339×`)** | **`5.052` (`1.511×`)** | **`1.368×`** | `533` (`16` / `9` / `81`) |
| `RegABI K=6 PGO-Opt (0-ctx)` | `4.455` (`1.547×`) | `5.808` (`1.069×`) | `7.510` (`1.271×`) | `5.199` (`1.468×`) | `1.326×` | `542` (`18` / `12` / `71`) |
| `RegABI K=8 (1-ctx, x0..x7)` | `7.005` (`0.984×`) | `9.644` (`0.644×`) | `11.195` (`0.852×`) | `8.690` (`0.878×`) | `0.830×` | — |
| `RegABI K=9 (1-ctx, x0..x7,sp)` | `7.110` (`0.969×`) | `9.763` (`0.636×`) | `11.117` (`0.858×`) | `8.410` (`0.907×`) | `0.831×` | `654` (`56` / `18` / `86`) |
| `RegABI K=8 PGO-Opt (1-ctx, i64)` | `4.903` (`1.406×`) | `5.466` (`1.136×`) | `7.276` (`1.311×`) | `5.500` (`1.388×`) | `1.306×` | `581` (`46` / `13` / `41`) |
| `RegABI K=8 PGO-Hyb (4i+4f, 0sp)` | `6.352` (`1.085×`) | `7.054` (`0.880×`) | `7.492` (`1.274×`) | `6.573` (`1.161×`) | `1.090×` | `502` (`0` / `4` / `42`) |
| `Callee Live-Mask (max 6, 1-ctx)` | `4.575` (`1.506×`) | `7.755` (`0.801×`) | `7.659` (`1.246×`) | `5.654` (`1.350×`) | `1.193×` | — |

### 3.3 Real Promoted Super-Module Verification (`promote-reg-abi.mjs`, 24 / 24 PASS)

All 4 real dumped Super-Modules promoted across 6 profiles (**24 / 24 `wasm-tools validate --features=all` PASS**, **24 / 24 stock Wasmtime 52.0.1 Cranelift AOT compile PASS**) with thin legacy wrappers + shared `$cold_indirect_tramp`:

| Guest | Profile | Valid | Pro Loads Elim | Epi Stores Elim | Hot Wasm Ops Δ | Hot Code Bytes Δ | Compile (`ms`) |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: |
| **`e2e_sqlite`** | **`K=3 PGO-Opt (1-ctx, 0sp)`** | **PASS** | `1,194` | `1,111` | **`-1.30%`** | **`-1.55%`** | `1,079` |
| **`e2e_sqlite`** | **`K=5 PGO-Opt (1-ctx)`** | **PASS** | `1,892` | `1,749` | **`-0.48%`** | **`-0.97%`** | `1,006` |
| **`e2e_chess`** | **`K=3 PGO-Opt (1-ctx, 0sp)`** | **PASS** | `336` | `297` | **`-1.04%`** | **`-1.43%`** | `265` |
| **`e2e_chess`** | **`K=5 PGO-Opt (1-ctx)`** | **PASS** | `545` | `466` | **`-0.26%`** | **`-0.86%`** | `270` |
| **`e2e_quickjs`** | **`K=3 PGO-Opt (1-ctx, 0sp)`** | **PASS** | `1,256` | `1,207` | **`-1.21%`** | **`-1.44%`** | `925` |
| **`e2e_quickjs`** | **`K=5 PGO-Opt (1-ctx)`** | **PASS** | `1,984` | `1,861` | **`-0.51%`** | **`-0.94%`** | `993` |
| **`json_parse`** | **`K=3 PGO-Opt (1-ctx, 0sp)`** | **PASS** | `462` | `424` | **`-1.27%`** | **`-1.81%`** | `285` |
| **`json_parse`** | **`K=5 PGO-Opt (1-ctx)`** | **PASS** | `721` | `656` | **`-0.31%`** | **`-1.09%`** | `294` |

Disassembly of real promoted `e2e_sqlite_k3_pgo_1ctx.cwasm` (`<wasm[0]::function[1]>`) confirms `x8`, `x30`, and `x0` arrive directly in hardware ARM64 registers `x5`, `x6`, `x7` (`mov x27, x5`), with all 3 `ldr [x20, #0x0 / #0x40 / #0xf0]` loads eliminated.

---

## 4. Projected End-to-End Impact (% of Bare-Metal Apple M5)

Combining our measured per-hop wall-time reduction (`Δns/hop` on stock Wasmtime 52.0.1) with real dynamic inter-function hop counts (`bench/stats-profile-v8.json`: `chained + v2_xfer`) and Apple M5 bare-metal baselines (`bench/bare-metal-m5-v8.json` & `bench/v8-super-aot-ab.json`):

| Guest | Bare M5 MIPS | Current Super-AOT MIPS (`% M5`) | Dyn Hops (`M`) | `Δns/hop` (`K=3` / `K=4 0-ctx`) | Projected `K=3 (1-ctx)` MIPS (`Δ%`, **`% M5`**) | Projected `K=4 (0-ctx)` MIPS (`Δ%`, **`% M5`**) |
| --- | ---: | ---: | ---: | :---: | ---: | ---: |
| **`e2e_sqlite`** | `17,264.9` | `1,011.1` (`5.86%`) | `17.69 M` | `-2.58 / -2.63` | **`1,150` (`+13.8%`, `6.66%` M5)** | **`1,192` (`+17.9%`, `6.90%` M5)** |
| **`e2e_chess`** | `18,649.4` | `2,194.0` (`11.76%`) | `20.85 M` | `-0.97 / -1.04` | **`2,378` (`+8.4%`, `12.75%` M5)** | **`2,418` (`+10.2%`, `12.96%` M5)** |
| **`e2e_quickjs`** | `25,917.7` | `1,070.0` (`4.13%`) | `15.97 M` | `-2.14 / -2.97` | **`1,153` (`+7.8%`, `4.45%` M5)** | **`1,227` (`+14.7%`, `4.73%` M5)** |
| **`json_parse`** | `36,551.7` | `1,130.7` (`3.09%`) | `4.10 M` | `-2.61 / -2.59` | **`1,259` (`+11.4%`, `3.45%` M5)** | **`1,286` (`+13.7%`, `3.52%` M5)** |

*(Conservative direct-edge coverage factor `0.78–0.90` applied for `K=3`; full RO-sealed direct coverage applied for `K=4 0-ctx` combined with `CAP_NO_BUDGET`.)*

---

## 5. Exact Wave 12 Line-by-Line Integration Spec (`KW_ABI_VERSION 9` 100% Preserved)

The rollout splits cleanly into **two orthogonal, additive stages** — **ZERO change to `include/kw_emu.h`, `KW_ABI_VERSION 9`, `struct kw_regs`, or C `kw_run`/`enter()`**:

### Stage A — Super-Module Linker Multi-Value Reg-ABI Pass (`host/wasmtime/src/super_aot.rs`, ~380 LOC, Zero `.zig` Changes Required for Immediate Win!)

1. **Manifest & Options (`super_aot.rs:88-176`)**:
   - Bump `pub const SUPER_MANIFEST_VERSION: u32 = 3;` (auto-refreshes stale v2 `.cwasm` caches).
   - Add to `SuperLinkOptions`:
     ```rust
     /// Enable Multi-Value Register-Passing ABI promotion (default: true).
     pub reg_abi: bool,
     /// Max promoted GPRs (0 = auto: 3 when budget active, 4 when `CAP_NO_BUDGET`).
     pub reg_abi_width: usize,
     ```
   - Add to `SuperLinkStats`:
     `reg_abi_slots: Vec<u8>`, `reg_abi_ctx_params: u8`, `reg_abi_pro_loads_elim: usize`, `reg_abi_epi_stores_elim: usize`, `reg_abi_direct_calls_promoted: usize`, `reg_abi_bl_calls_promoted: usize`.
   - Keep `SuperModuleRuntime::instantiate()` (`super_aot.rs:186-237`) **100% UNCHANGED**! Every exported `f0..f{M-1}` stays exact Wasm type 0 `(i64, i64, i64, i64) -> i64` via thin wrappers, so `env.table` installation, `clear_slot`, `bind_slot`, and `kw_run` work identically!

2. **PGO Register Selection (`select_reg_abi_slots()`, new helper right after PGO layout)**:
   - For each parsed worker function `fi`, extract exact `x_ptr_local` (`local.get 0; i32.wrap_i64; local.set $x32`), depth-0 prologue loads (`offset = slot*8` on `mem 0`), and depth-0 epilogue stores (`offset = slot*8` on `mem 0`), OR read optional `"kwemu.regabi"` custom section from Stage B below.
   - Weight each GPR `slot ∈ 0..31` over all resolved direct edges (`v2_xfer` + `chainOut` `return_call` + `BL` `call`):
     `score[slot] = Σ_edges weight(e) * (src_stores(slot) + dst_loads(slot))`.
   - Select top `K` GPRs respecting Cranelift AArch64's hardware ceiling:
     - `no_budget == false` (`1-ctx` with `jl` in `x4`): **`K = 3`** (`x5, x6, x7` — **0 stack spills, 4 returns in `x2..x5`**!).
     - `no_budget == true` (`0-ctx`, `CAP_NO_BUDGET`): **`K = 4`** (`x4, x5, x6, x7` — **0 stack spills, 5 returns in `x2..x6`**!).
     - Optional `--reg-abi-width 5` for `sqlite`/`quickjs`/`json_parse` (`1-ctx`, `K=5`: 4 in `x4..x7` + 2 in fast L1 stack-forward, all 6 returns in `x2..x7` with 0 `[x8]` spills).

3. **Type, Global & Function Table Construction (`link_super_module()`)**:
   - **Types**: keep all existing types (`type 0 = (i64*4)->i64` for thin wrappers & `env.table`), append:
     - `T_reg`: `(i64 * (ctx_params + K)) -> (i64 * (1 + K))`
     - `T_cold_tramp`: `(i64 * ctx_params, i32, i64 * K) -> (i64 * (1 + K))`
   - **Globals**: append 6 private mutable globals (only in `1-ctx`/`0-ctx` mode): `$g_x32`, `$g_cpu32`, `$g_irq32` (`i32`), `$g_x64`, `$g_cpu64`, `$g_irq64` (`i64`).
   - **Functions**:
     - `0 .. N-1`: internal promoted Reg-ABI functions (`type = T_reg`), preserving **exact internal function indices** so all `return_call` / `call` targets stay unchanged!
     - `N .. N+M-1`: thin exported legacy wrappers `f0..f{M-1}` (`type = 0`).
     - `N+M`: ONE shared `$cold_indirect_tramp` (`type = T_cold_tramp`) — spills `r0..r{K-1}` to `mem 0`, executes `call_indirect (type 0, table 0)`, reloads `r0..r{K-1}` onto the stack after `ret`, and returns `(ret, r0..r{K-1})`!

4. **Internal Function Body Rewriter (`rewrite_func_reg_abi()`)**:
   - **Local Binding**: bind each promoted slot `s ∈ R` whose prologue load writes `$loc` (or epilogue store reads `$loc`) directly to incoming parameter `ctx_params + pos(s)`. Delete the 3-op prologue load (`local.get $x32; i64.load s*8; local.set $loc`) and 3-op epilogue store (`local.get $x32; local.get $loc; i64.store s*8`).
   - **Redundant Guard Elision**: delete leading `local.get 1; i64.eqz; if; i64.const 0; return; end` inside internal workers (thin wrapper `f{j}` already executes `cpu == 0` once on entry!).
   - **`initPtrs` Global Rewrite (`1-ctx`/`0-ctx`)**: rewrite `local.get 0/1/2; i32.wrap_i64; local.set $p32` -> `global.get $g_x32/$g_cpu32/$g_irq32; local.set $p32`, and any remaining cold `local.get 0/1/2` -> `global.get $g_x64/$g_cpu64/$g_irq64`.
   - **Call-Site Promotion**:
     - Direct `return_call $target` (`v2_xfer`, `v2` dispatcher, `chainOut`): strip `local.get 0..2` (in `1-ctx`), append `local.get p_0 .. local.get p_{K-1}`, emit `return_call $target`.
     - Native `BL`/`RET` `call $leaf`: strip `local.get 0..2`, append `local.get p_0 .. local.get p_{K-1}`, emit `call $leaf`, pop `local.set p_{K-1} .. local.set p_0` (leaving `ret_code_jl` on top of stack for existing `CODE_LEAF_RET` check!).
     - Cold `return_call_indirect (type 0)`: strip `local.get 0..2`, append `local.get p_0 .. local.get p_{K-1}`, emit `return_call $cold_indirect_tramp`!
     - Cold `call_indirect (type 0)` (`opexec.jitGeneric`/`jitFp`): emit stack-neutral `K` stores before `call_indirect` and `K` loads into `p_0..p_{K-1}` after `call_indirect`.
     - All `return` and fallthrough `end`: append `local.get p_0 .. local.get p_{K-1}`.
   - **Branch-Hint Remapping**: adjust `metadata.code.branch_hint` offsets using the exact existing `offset_map` recorder in `super_aot.rs` (mapping each original operator byte offset to its emitted offset in `rewrite_func_reg_abi()`).

5. **SMC & Thread Safety Guarantees**:
   - Every `$g_tidx_j` SMC witness global and `$g_leaf_ret_pc` (`LEAF_RET_NONE`) check stays 100% intact. When `clear_slot(slot)` invalidates a writable module, its `$g_tidx_j` guard misses and exits through `$cold_indirect_tramp`, flushing all `K` promoted registers cleanly to `mem 0` before entering the replacement slot or returning to C `kw_run`.
   - Globals `$g_x32..$g_irq64` are **per-`Instance`** (one `SuperModuleRuntime` per `Store`/vCPU thread), so SMP multi-vCPU execution has **zero cross-CPU global sharing**!

---

### Stage B — Native `kwemu` Intra-Region `v2` Reg-ABI + Metadata Section (`src/emu/jitcore.zig`, `src/a64/jit/emit.zig`, `src/a64/jit/locals.zig`, `src/a64/jit/lower.zig`)

Stage B extends Register-Passing ABI to **cold/warm non-Super-AOT `v2` regions** (eliminating `4.1M`–`6.3M` `v2_xfer` cluster-to-cluster spills on first run!) and emits exact metadata for Stage A:

1. **`src/emu/jitcore.zig`**:
   - Add `pub const cap_reg_abi: u32 = 1 << 19;` (524288) and `Emit.reg_abi: bool = (st.caps & cap_reg_abi != 0);`.
   - Add `Emit.reg_abi_slots: [4]u8` and `Emit.reg_abi_n: u8` (populated per v2 module in `emitRegionV2()` by counting `use.read | use.write` across all `nc` clusters and picking the top `K = if (e.no_budget) 4 else 3` GPRs shared by `>= 2` clusters!).
   - In `emitRegionV2()` (`jitcore.zig:4222-4420`):
     - Keep `type 0: (i64*4) -> i64` for exported `f` (func 0) AND `env.table`; add `type 1: (i64*(ctx+K)) -> (i64*(1+K))` for internal cluster functions `1..nc`!
     - Store `x32/cpu32/irq32` (and `x64/cpu64/irq64`) into module-private globals in `f` (func 0), load `reg_abi_slots[0..K]` ONCE in `f`, `call` the target cluster, flush `reg_abi_slots[0..K]` ONCE back to `mem 0` in `f`, and return `ret_code`!
     - In `transferV2()` (`jitcore.zig:2905-2960`): pass `reg_abi_slots[0..K]` directly in `return_call (1 + target_cluster)` — **ZERO `mem 0` spill/reload across every `v2_xfer` edge!**
   - Emit 12-byte custom section `"kwemu.regabi"` (`[0x01, l_x32, mem32_flag, k_n, r0, r1, r2, r3]`) right next to `roSection()` (`jitcore.zig:3340`) so `super_aot.rs` can read exact register-local provenance in `O(1)`.

2. **`src/a64/jit/locals.zig` (`LocalMap.build`)**:
   - Accept `reg_abi_mask: u32` and `reg_abi_slots: []const u8` + `ctx_params: u8`.
   - Bind `map[cm.l_xbase + slot] = ctx_params + i` directly for every promoted `slot = reg_abi_slots[i]`, skipping allocation of a separate declared local for those slots!
   - Shift all remaining declared locals starting at `ctx_params + reg_abi_slots.len`.

3. **`src/a64/jit/emit.zig`**:
   - **`loadRegs()` (`emit.zig:1215`)**: compute `const live = (use.read | use.write) & ~kill.x & ~e.reg_abi_mask;` — skips prologue `i64.load` for all `K` promoted slots!
   - **`epilogue()` (`emit.zig:1244`)**: compute `const store_mask = use.write & ~e.reg_abi_mask;` — skips epilogue `i64.store` for all `K` promoted slots (clusters return them in multi-value results, and `f` flushes them once on final exit to `kw_run`; `chainOut` flushes them ONLY on the cold path when leaving the module!).
   - **`spill()` & `reload()` (`emit.zig:290-320`, used ONLY by `generic()`)**: MUST still spill & reload `e.reg_abi_mask` around `opexec.jitGeneric` / `opexec.jitFp` calls so the reference interpreter sees exact architectural `kw_regs`!

4. **`src/a64/jit/lower.zig`**:
   - **Zero IR changes required!** Because `lower.zig` accesses every guest GPR exclusively through `cm.local(slot)` -> `e.get(l)` / `e.set(l)` -> `e.x.lm.resolve(l)`, binding promoted slots to incoming parameter indices in `locals.zig` automatically redirects every Flat SSA IR `get_x` / `set_x` instruction directly to the hardware ARM64 argument registers `x4..x7`!
   - One invariant check in `simulateIrLocals()` (`lower.zig:147`): `cm.local(inst.aux)` is compared against virtual local indices (`l_xbase + slot`), which are unchanged before `lm.resolve()` — 100% compatible with zero changes!

---

## 6. Verification Checklist for Wave 12

1. `zig build && zig build test` (all 7 `wasm64+jit` test suites + 13 guest ELFs + lockstep parity, `kwemu.o` = 0 host imports).
2. `RUSTFLAGS="-D warnings" cargo test --offline` in `kwemu/host/wasmtime/` (add unit tests covering thin-wrapper legacy parity, `K=3 (1-ctx)` & `K=4 (0-ctx)` `return_call` + `BL`/`RET` multi-value returns, cold `$cold_indirect_tramp` SMC invalidation via `clear_slot`, `EV_BUDGET` mid-chain unwind, and `branch_hint` offset verification).
3. `wasm-tools validate --features=all` on all dumped Super-Modules (`e2e_sqlite`, `e2e_chess`, `e2e_quickjs`, `json_parse`, `e2e_zstd`, `smc_icache`).
4. 7-round interleaved warm Super-AOT benchmark on Apple M5 verifying bit-exact SHA-256 + 0-delta `instret` + `objdump -d` confirmation of 0 stack-arg / stack-return spills.
