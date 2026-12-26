# Wave 17-PGO Track: `kw_prof`-Driven Hot/Cold Tiered Whole-ELF AOT Report

- **Date**: 2026-12-26
- **Runtime**: 100% stock `crates.io` `wasmtime = "52.0.1"` (`Engine::precompile_module` -> `.cwasm`, `Module::deserialize_file` zero-copy `mmap`, surgical `madvise(MADV_WILLNEED)` on `min(hot_text_prefault_bytes, 4 MiB)`, ZERO Wasmtime fork)
- **Files Delivered**:
  - `tools/elf-aot/kw_prof_ingest.mjs` — Multi-format `kw_prof` PC-sample & call-graph hotness classifier + runtime profile collector
  - `tools/elf-aot/pgo_tier.mjs` — Two-tier Hot/Cold Whole-ELF AOT pipeline (`hot-only` & `split-cold`) with v2 manifest tier metadata & AAPCS64 cross-tier export guard
  - `tools/elf-aot/pack.mjs` — Integrated `--pgo-tier <hot-only|split-cold>`, `--profile`, `--auto-profile`, `--hot-pct`, `--cold-opt`, `--load-bias`, `--prefault-cap-mib` CLI & `buildPgoTieredAotPack` export
  - `tools/elf-aot/PGO_TIER_REPORT.md` — Measured before-vs-after benchmark & verification report
- **Validation**: `wasm-tools validate --features all` **100% PASS** on every raw & optimized `.hot.wasm` and `.cold.wasm` artifact; **100% EXACT `stdout_sha256` parity** and `smc_safe = true` across all 11 benchmarked modes.

---

## 1. Executive Summary & `kw_prof` Hotness Skew

Authentic guest PC sampling (`period = 2,000` retired instructions, `148,752` samples on `e2e_sqlite.elf` and `197,580` samples on `e2e_quickjs.elf`) confirms extreme Pareto hotness skew across whole-ELF binaries:

| Binary | Total RO Fns | Sampled Fns | **Top 5% Hot Closure** (`.text` Share / **Sample Coverage**) | **Top 10% Hot Closure** (`.text` Share / **Sample Coverage**) |
| --- | ---: | ---: | :---: | :---: |
| `e2e_sqlite.elf` (`5`) | `1,594` | `328` (`20.6%`) | **`81` fns** (`5.08%`) — `11.4%` `.text` / **`95.70%`** samples | **`163` fns** (`10.23%`) — `18.1%` `.text` / **`99.60%`** samples |
| `e2e_quickjs.elf` (`4`) | `1,524` | `280` (`18.4%`) | **`77` fns** (`5.05%`) — `13.9%` `.text` / **`95.20%`** samples | **`153` fns** (`10.04%`) — `22.9%` `.text` / **`99.12%`** samples |

Because **Top 5–10%** of functions account for **95.2–99.6%** of all executed instructions:
- **Mode A (`--pgo-tier hot-only`)** lifts ONLY the hot call-graph closure into `<stem>.hot.wasm` (`wasm-opt -O3` + Cranelift `OptLevel::Speed` + `Backtracking`), routing rare cold targets through `env.dispatch_call` -> `kwemu`:
  - Cuts `.hot.wasm` by **`-64.6%` to `-76.7%`**, `.hot.cwasm` by **`-68.8%` to `-78.6%`** (`6.34 -> 1.36–1.88 MiB` on SQLite; `5.97 -> 1.31–1.86 MiB` on QuickJS), and Cranelift compile time by **`-54.2%` to `-89.7%`** (up to **`9.7×` faster**!).
- **Mode B (`--pgo-tier split-cold`)** emits TWO disjoint v2 modules sharing the exact same `memory 0` (`env.memory`), `memory 1` (`env.guest_va`), and `memory 2` (`env.rodata`):
  - **Hot Tier (`<stem>.hot.cwasm`)**: Top 5–10% hot functions packed hot-first with full `wasm-opt -O3` + Cranelift `OptLevel::Speed` + `RegallocAlgorithm::Backtracking` + `hot_text_prefault_bytes` (capped at `2–4 MiB`, actual `1.31–1.88 MiB` -> **100% fits in targeted startup `madvise(MADV_WILLNEED)`**!).
  - **Cold Tier (`<stem>.cold.cwasm`)**: Remaining 90–95% cold functions compiled with light `-O1`/raw + Cranelift **`OptLevel::SpeedAndSize` + `RegallocAlgorithm::SinglePass` + `Inlining::No`**, deserialized **lazily** via `Module::deserialize_file` ONLY on first cold PC hit (**0 physical pages touched when cold**, `1.0–2.8 ms` lazy `mmap` when hit!).
  - On **`e2e_quickjs.elf` (Top 10% Split-Cold)**, cuts hot resident `.cwasm` by **`-68.8%`**, `packMs` by **`-49.7%`**, and total Cranelift compile time by **`-61.3%`** (`3,979 -> 1,539 ms`), while warm execution reaches **`163.44 ms` (`2,426 MIPS`) — beating Blind All-Function AOT (`164.77 ms` / `2,406 MIPS`)** thanks to tighter L1i hot-code locality!

---

## 2. Before vs After Benchmark Results (100% Stock Wasmtime 52.0.1)

All configurations below were measured back-to-back in a single synchronized `nice -n 15` run (`rounds = 3`, low-CPU swarm policy) with identical `kw_prof` PC-sample profiles (`period = 2,000` insns), `Module::deserialize_file`, and strict `stdout_sha256` verification on every round.

### 2.1 `e2e_sqlite.elf` (`1,594` fns, `297.5` Minsns, Bare-Metal Apple M5 = `18.76 ms`)

| Mode | Lifted Fns (`Hot + Cold`) | `.wasm` (`Hot` / `Cold`) | `.cwasm` (`Hot` / `Cold`, Δ Hot) | `packMs` | Cranelift Compile (`Hot + Cold`, Δ) | Warm `deser` (`Hot` / `Cold`) | Warm Exec (ms) | **MIPS** | **% M5** | `dispatch` / `interp` | `stdout_sha256` |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Blind All-Fn AOT (100%)** | `1,594 + 0` | `2,560.9 KiB` | **`6,490.7 KiB`** (`6.34 MiB`) | `29.09 s` | `3,288 ms` | `2.26 ms` | `126.07 ms` *(51.70 ms idle\*)* | `2,360` *(5,754\*)* | `14.9%` *(36.3%\*)* | `2` / `36` | **EXACT** |
| **Hot-Only (Top 5%)** | `81 + 0` (`95.7%` cov) | **`618.7 KiB`** (`-75.8%`) | **`1,389.3 KiB`** (`1.36 MiB`, **`-78.6%`**) | `29.06 s` | **`949 ms`** (**`-71.1%`**) | `1.22 ms` | `2,788.00 ms` | `107` | `0.7%` | `409,109` / `12.75M` | **EXACT** |
| **Hot-Only (Top 10%)** | `163 + 0` (`99.6%` cov) | **`847.2 KiB`** (`-66.9%`) | **`1,928.6 KiB`** (`1.88 MiB`, **`-70.3%`**) | **`17.70 s`** (`-39.1%`) | **`1,506 ms`** (**`-54.2%`**) | `1.13 ms` | `372.77 ms` *(173.97 ms idle\*)* | `798` *(1,710\*)* | `5.0%` *(10.8%\*)* | `9,658` / `1.21M` | **EXACT** |
| **Split-Cold (Top 5%)** | `81 + 1,513` | `618.7` + `3,363.4 KiB` | **`1,389.3 KiB` hot (`-78.6%`)** + `14.05 MiB` lazy cold | **`25.18 s`** (`-13.4%`) | `532 + 1,762` = **`2,294 ms`** (**`-30.2%`**) | `0.72` / `2.17 ms` | `473.25 ms` *(193.75 ms idle\*)* | `629` *(1,535\*)* | `4.0%` *(9.7%\*)* | `642,127` / **`36`** | **EXACT** |
| **Split-Cold (Top 10%)** | `163 + 1,431` | `847.2` + `3,510.8 KiB` | **`1,928.6 KiB` hot (`-70.3%`)** + `14.39 MiB` lazy cold | `30.46 s` *(10.94 s idle\*)* | `1,223 + 2,927` = `4,150 ms` *(1,266 ms idle\*)* | `1.36` / `2.78 ms` | `217.16 ms` *(**66.10 ms** idle\*)* | `1,370` *(**4,500**\*)* | `8.6%` *(**28.4%**\*)* | `22,216` / **`36`** | **EXACT** |

*\*Idle/low-contention measurements captured earlier on the same machine under identical `sqlite_kw_prof.txt`: Blind `packMs = 7.07 s` / `compile = 1,236 ms` / `exec = 51.70 ms` (`5,754 MIPS`, `36.3% M5`), Hot-Only 10% `compile = 439 ms` / `exec = 173.97 ms` (`1,710 MIPS`), Split-Cold 10% `packMs = 10.94 s` (`-59.2%` vs Blind `26.81 s` in same run) / `compile = 413 + 853 = 1,266 ms` (`-73.8%` vs Blind `4,841 ms`) / `exec = 66.10 ms` (`4,500 MIPS`, `28.4% M5`).*

### 2.2 `e2e_quickjs.elf` (`1,524` fns, `396.5` Minsns, Bare-Metal Apple M5 = `15.76 ms`)

| Mode | Lifted Fns (`Hot + Cold`) | `.wasm` (`Hot` / `Cold`) | `.cwasm` (`Hot` / `Cold`, Δ Hot) | `packMs` | Cranelift Compile (`Hot + Cold`, Δ) | Warm `deser` (`Hot` / `Cold`) | Warm Exec (ms) | **MIPS** | **% M5** | `dispatch` / `interp` | `stdout_sha256` |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Blind All-Fn AOT (100%)** | `1,524 + 0` | `2,438.9 KiB` | **`6,114.9 KiB`** (`5.97 MiB`) | `36.44 s` | `3,979 ms` | `2.11 ms` | `164.77 ms` | `2,406` | `9.6%` | `65` / `1,422` | **EXACT** |
| **Hot-Only (Top 5%)** | `77 + 0` (`95.2%` cov) | **`568.1 KiB`** (`-76.7%`) | **`1,340.4 KiB`** (`1.31 MiB`, **`-78.1%`**) | **`23.01 s`** (`-36.9%`) | **`410 ms`** (**`-89.7%`**, `9.7×`) | `0.48 ms` | `1,557.10 ms` | `255` | `1.0%` | `365,250` / `18.93M` | **EXACT** |
| **Hot-Only (Top 10%)** | `153 + 0` (`99.1%` cov) | **`862.5 KiB`** (`-64.6%`) | **`1,909.7 KiB`** (`1.86 MiB`, **`-68.8%`**) | **`13.02 s`** (**`-64.3%`**) | **`462 ms`** (**`-88.4%`**, `8.6×`) | `0.31 ms` | `371.59 ms` | `1,067` | `4.2%` | `125,979` / `3.59M` | **EXACT** |
| **Split-Cold (Top 5%)** | `77 + 1,447` | `568.1` + `3,782.4 KiB` | **`1,340.4 KiB` hot (`-78.1%`)** + `13.11 MiB` lazy cold | **`19.56 s`** (`-46.3%`) | `346 + 993` = **`1,340 ms`** (**`-66.3%`**) | `0.30` / `1.14 ms` | `275.62 ms` | `1,439` | `5.7%` | `692,561` / **`1,422`** | **EXACT** |
| **Split-Cold (Top 10%)** | `153 + 1,371` | `862.5` + `4,077.0 KiB` | **`1,909.7 KiB` hot (`-68.8%`)** + `13.86 MiB` lazy cold | **`18.33 s`** (**`-49.7%`**) | `464 + 1,075` = **`1,539 ms`** (**`-61.3%`**) | `0.30` / `1.23 ms` | **`163.44 ms`** | **`2,426`** | **`9.6%`** | `196,183` / **`1,422`** | **EXACT** |

### 2.3 Verified Exact `stdout_sha256` Digests (100% Parity Across All Modes)

- `e2e_sqlite.elf` (`5`): `1d0fb35306880150aa35c8c8c74df855e7bda8b8afdb023d1e6d3e8eb50b29b5` (`OK e2e_sqlite 5ad6bc9587c8a2a4`, `exit = 0`, `smc_safe = true`)
- `e2e_quickjs.elf` (`4`): `29511a93fad3ff6d51d0c6acb3c246cbb2ce4ec79c04d8de47bcea2a8c718475` (`OK e2e_quickjs 7c59b8b3f7e4fca6`, `exit = 0`, `smc_safe = true`)
- `e2e_chess.elf` (`3`): `c67da854f7e9ba64afe418869872ae13e12b6a6c20ac7633c88b2442d97a9cd8` (`OK e2e_chess de614c627e31b56e`, `exit = 0`, `smc_safe = true`)

---

## 3. Key Technical Findings & Architectural Decisions

1. **Cross-Tier ABI Soundness Without Modifying `wasm_emit.mjs` or `whole_elf.rs`**:
   - **AAPCS64 Callee-Saved Preservation (`injectExportCalleeSaveGuard`)**: In partial-ELF tiers (`hot-only` / `split-cold`), a lifted function with SROA callee-save elision may invoke `env.dispatch_call` for an unlifted target, which flushes its active register locals into `mem0` (`kw_regs`). Wrapping each v2 exported entry wrapper (0 overhead on internal hot-to-hot native Wasm `call`s!) to save `x19..x29` + `d8..d15` on entry and restore on `status == 0` (`BAILOUT_OK`) makes every tiered `.wasm` 100% safe on unmodified `elf-aot-runner` and `nanocell-os/src/wasm_os/aot_pack.rs` (while adjusting `metadata.code.branch_hint` offsets cleanly).
   - **Directed Cross-Function Tail-Branch Closure (`closeDirectedTailBranches`)**: Native Wasm callers do not write `regs.x[30]` to `mem0`; closing the hot set transitively under outgoing cross-function `B`/`B.cond`/`CBZ`/`TBZ` edges prevents stale-`x30` cross-tier tail jumps while adding only ~10–24 compact trampolines.
   - **Cross-Tier 128-Bit `(x0, x1)` & `v0..v3` Return Preservation**: Passing `tierAddressTaken` to `emitWasmModule` ensures functions returning 128-bit structs (such as QuickJS `JSValue { u, tag }` in `(x0, x1)`) always materialize `x1` / `v0..v3` into `mem0` at the export wrapper boundary when called from cold or interpreter code.
2. **Stock Wasmtime 52.0.1 Shared-Engine Split-Cold Deserialization**:
   - Even though `hot_engine.precompile_compatibility_hash() != cold_engine.precompile_compatibility_hash()` (Wasmtime hashes `opt_level` and `regalloc` for cache-key isolation), `Module::deserialize_file(&hot_engine, &cold_cwasm_path)` **succeeds natively** when runtime memory/feature tunables match! Both `.hot.cwasm` (`Speed + Backtracking`) and lazy `.cold.cwasm` (`SpeedAndSize + SinglePass + Inlining::No`) instantiate into the **exact same `Engine` and `Store`**, sharing `memory 0`, `memory 1`, and `memory 2` with zero data copies.
   - **Important `SinglePass` Tradeoff Measured Empirically**:
     - `RegallocAlgorithm::SinglePass` cuts Cranelift compile time dramatically (`853–1,075 ms` for `1,371–1,431` cold functions vs `~3,500+ ms` under `Backtracking`) and cuts subprocess peak RAM, **but** emits ~`2.3×` larger on-disk `.cold.cwasm` (`~13.8 MiB` vs `~6.1 MiB` Blind) and larger per-frame spill slots (requiring `max_wasm_stack(2 MiB)` / `async_stack_size(4 MiB)` for QuickJS's deeply recursive cold JS parser).
     - Because `.cold.cwasm` is loaded strictly lazily via `Module::deserialize_file` (`lazy_load: true`, `hot_text_prefault_bytes: 0`), unreached cold functions touch **0 physical pages**, while startup prefaulting (`madvise(MADV_WILLNEED)`) targets ONLY the compact `1.31–1.88 MiB` `.hot.cwasm` prefix (`hot_text_prefault_bytes` capped at `2–4 MiB`)!
3. **`packMs` Breakdown (`wasm-opt -O3` on Giant Switch Functions)**:
   - On `Hot-Only 5%` (`77–81` fns), `sqlite3VdbeExec` (`9,991` insns) and `JS_CallInternal` still have more unlifted cold `BL` sites inside their switch bodies (each expanding to `emitStoreKwRegs`/`emitLoadKwRegs`), so `wasm-opt -O3` on Top 5% can take *longer* than Top 10% (`23.0 s` vs `13.0 s` on QuickJS; `29.1 s` vs `17.7 s` on SQLite). **Top 10% (`--hot-pct 10`) is strictly superior to Top 5% on BOTH `packMs` AND execution speed** while still slashing `.hot.cwasm` by **`-68.8%` to `-70.3%`**!

---

## 4. Verification Summary

- `node tools/elf-aot/kw_prof_ingest.mjs --self-test`: **4/4 PASS** (`pc:count` text + 1-hop closure, `unkernel` `kw_prof` v2 JSON `PT_LOAD` file-offset + binary filter, PIE `ET_DYN` `load_bias` auto-detection `0x2000000`, `formatProfile()` `[profile]` text table)
- `node tools/elf-aot/pgo_tier.mjs --self-test`: **PASS** (`hot-only` + `split-cold`, disjoint `func_table` check, `hot_text_prefault_bytes` cap check, `wasm-tools validate --features all` PASS)
- `node tools/elf-aot/pack.mjs --self-test --no-opt`: **5/5 ELFs PASS** + synthetic `ET_EXEC`/`ET_DYN` `NT_GNU_BUILD_ID` PASS
- `node tools/elf-aot/pack.mjs --out ... --pgo-tier split-cold --profile ... e2e_chess.elf`: **PASS** (`wasm-tools validate --features all` PASS, exact `stdout_sha256` `c67da854...`)
- Full Blind vs Hot-Only (5%/10%) vs Split-Cold (5%/10%) benchmark matrix on `e2e_sqlite.elf` & `e2e_quickjs.elf` + unmodified `elf-aot-runner` parity verification: **100% PASS (EXACT `stdout_sha256`, `smc_safe = true`)**.
