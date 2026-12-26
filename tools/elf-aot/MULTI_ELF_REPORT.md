# Wave 17 Track 2 — Multi-ELF Dynamic `.so` PLT/GOT Cross-Module AOT Linker & Packager Report

- **Date**: 2026-12-26
- **Workspace**: `kwemu/tools/elf-aot/`
- **Deliverables**:
  - `tools/elf-aot/so_plt_resolve.mjs` — Dynamic ELF64 AArch64 section/PHDR parser, recursive `DT_NEEDED` dependency resolver (`--sysroot`, `--lib-path`, `DT_RPATH`/`DT_RUNPATH` with `$ORIGIN`, `--preload`), deterministic AArch64 `.plt`/`.plt.got` instruction decoder (`ADRP`/`LDR`/`ADD`/`BR`, BTI/PAC variants), and ELF64 `STB_GLOBAL`/`STB_WEAK`/`STV_PROTECTED`/`DF_SYMBOLIC`/`DF_BIND_NOW`+`PT_GNU_RELRO` symbol resolver.
  - `tools/elf-aot/multi_elf_link.mjs` — Zero-dependency Wasm3 binary Multi-ELF linker & packager supporting both **(a) single merged `.kw-aot.wasm` bundles** (cross-DSO `BL func@plt` / tail-`B func@plt` lowered to direct native Wasm3 `call` / `return_call`, per-DSO `$g_dso_base_i` + `$g_seg_valid_i` + `$g_plt_bound` globals) and **(b) modular per-DSO packs + cross-DSO v2 manifest** 100% compatible with `nanocell-os/src/wasm_os/aot_pack.rs` (`schema_version = 2`).
  - `tools/elf-aot/pack.mjs` — Integrated `--multi-elf` (`buildMultiElfAotPack`), `--sysroot`, `--lib-path`, `--lib`, `--preload`, `--bind-mode`, `--interposition-safe`, `--link-mode merged|modular|both`, plus explicit stock-Wasmtime-52.0.1 `wasm-opt -O3` flags (`--enable-gc --enable-exception-handling` without Binaryen 134's experimental compact-imports `0x7f`).
- **Runtime / Constraints**: 100% stock `crates.io` `wasmtime = "52.0.1"` + Node v24.24.0 Wasm3 compatible, MIT SPDX headers on all new scripts, zero edits to `elf.mjs`/`cfg_analyze.mjs`/`wasm_emit.mjs`, 100% `wasm-tools validate --features all` PASS (raw & `wasm-opt -O3`).

---

## 1. Architecture: Zero-Bounce Cross-DSO Linking

Dynamically linked AArch64 Linux PIE binaries (`sqlite3` + `libsqlite3.so`, `zstd` + `libzstd.so`, `python3` + `libpython3.so`) route every inter-library call through a 4-instruction `.plt` stub (`ADRP x16; LDR x17, [x16, #off]; ADD x16, ...; BR x17`). Without Multi-ELF linking, every cross-DSO call bounces out of AOT through `env.dispatch_call` / block-level JIT.

Our two-stage pipeline eliminates that boundary completely:

1. **Deterministic PLT/GOT Resolution (`so_plt_resolve.mjs`)**:
   - Decodes actual AArch64 `.plt` / `.plt.got` / `.iplt` instructions (standard 16-byte LLD/GNU ld stubs, BTI/PAC-hardened stubs, compact `-z now` stubs, and section-stripped `PT_LOAD` scans) to compute the exact `got_slot_va = adrp.page + ldr.offset`, joining against `.rela.plt` (`R_AARCH64_JUMP_SLOT`) and `.rela.dyn` (`R_AARCH64_GLOB_DAT`).
   - Resolves symbols across the BFS `DT_NEEDED` closure (`[main, preload..., deps...]`) with exact `STB_GLOBAL` over `STB_WEAK`, `STV_PROTECTED`, `DF_SYMBOLIC`, and `STT_GNU_IFUNC` handling.
   - Assigns an exact binding policy per PLT edge:
     - `direct_call` (`--bind-mode static` or non-interposable `STV_PROTECTED`/`DF_SYMBOLIC`): direct native Wasm3 `call` / `return_call` to target DSO's internal native function (`0` PLT stub, `0` GOT load, `0` JIT bounce, cross-DSO `wasm-opt -O3` inlining enabled!).
     - `relro_witness_call` (`--bind-mode bind_now_guarded` on Full-RELRO `DF_BIND_NOW` + `PT_GNU_RELRO` DSOs): single startup-verified `$g_plt_bound` + `$g_seg_valid_j` witness check followed by native tail-call `return_call` (`0` per-call GOT loads, `100%` `LD_PRELOAD`-safe!).
     - `got_guarded_call` (`--bind-mode guarded` or partial-RELRO lazy DSOs with `--interposition-safe`): runtime GOT equality check `*(u64*)(g_dso_base_i + got_slot_va) == (g_dso_base_j + target_elf_va)` with native `return_call` fast path and clean `env.dispatch_call` slow path when `LD_PRELOAD`/`dlopen` interposes a symbol at runtime.

2. **Wasm3 Binary Multi-DSO Linker (`multi_elf_link.mjs`)**:
   - Lifts DSOs in reverse-topological order (leaf `.so` libraries first) so callers synthesize exact-signature PLT bridges and direct call-site substitution rewrites `call $bridge` directly to `call $target_int_in_dso_j`.
   - Merges all Wasm3 sections (`Type`, `Import`, `Function`, `Table`, `Memory`, `Tag`, `Global`, `Export`, `Element`, `Code`, `Data`), deduplicating shared host imports (`env.memory`, `env.guest_va`, `env.dispatch_call`, `env.handle_svc`, `env.step_fallback`) and remapping private BLR tables/memories cleanly.
   - Exports independent per-DSO PIE relocation & SMC globals:
     - `g_dso_base_0..D-1` (`mut i64`) + backwards-compatible `g_elf_base` (`== g_dso_base_0`)
     - `g_seg_valid_0..D-1` (`mut i32`) + backwards-compatible `g_seg_valid` (`== g_seg_valid_0`)
     - `g_plt_bound` (`mut i32`, init `1`)
   - Strengthens host->Wasm entry wrappers once at module entry (`g_seg_valid_0 & ... & g_seg_valid_{D-1}`) so invalidating ANY DSO's `.text` returns `BAILOUT_SMC (6)` immediately with zero per-call SMC checks inside hot loops.

---

## 2. PLT Resolution & Validation Results (Real AArch64 Dynamic PIE + `.so` Suites)

All dynamic ELFs and `.so` libraries were compiled with `zig cc -target aarch64-linux-musl -O2` (Clang 21 / LLD) or extracted from `unkernel/vendor/build/initramfs/base-test.cpio`. Every merged & modular `.wasm` passed `wasm-tools validate --features all` both before and after `wasm-opt -O3`, and every manifest passed all `nanocell-os/src/wasm_os/aot_pack.rs` v2 schema invariants.

| Workload / DSO Closure | DSOs | Lifted Fns (Insns) | Bundled PLT Resolved | Total PLT (incl. ext `libc`) | Cross-PLT `BL`/`B` Eliminated | Raw -> `-O3` Wasm | `wasm-tools validate` (Raw / `-O3`) | `aot_pack.rs` v2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`bench_pie`** + `libjson_scan.so.1` + `libhash.so.1` + `libcrypto_mix.so.1` (`static`) | 4 | 9 (142) | **10 / 10 (100.0%)** | 10 / 10 (100.0%) | **11** (9 direct callsites) | 5.3 -> **2.7 KiB** | **PASS / PASS** | **PASS** |
| **`sqlite3_dyn_pie`** + **`libsqlite3.so.0`** (`bind_now_guarded`, Full RELRO) | 2 | **1,467** (225,173) | **53 / 53 (100.0%)** (`sqlite3_*`: **10/10**) | 53 / 82 (29 ext `libc.so`) | **567** | 4,050.4 -> **3,335.1 KiB** | **PASS / PASS** | **PASS** |
| **`zstd_dyn_pie`** + **`libzstd.so.1`** (`static`, merged + modular) | 2 | **523** (103,756) | **128 / 128 (100.0%)** (`ZSTD_*`: **5/5**) | 128 / 139 (11 ext `libc.so`) | **345** | 1,548.9 -> **1,142.5 KiB** | **PASS / PASS** | **PASS** |
| **Unkernel `libvulkan_kw.so`** (real on-disk `.so` from `base-test.cpio`) | 1 | lifted full `.so` | 63 / 63 decoded (100%) | 0 / 63 (63 ext `libc.so.6`) | — | 570.2 -> **493.2 KiB** | **PASS / PASS** | **PASS** |
| **Unkernel `kw_drv_video.so`** (real on-disk `.so` from `base-test.cpio`) | 1 | lifted full `.so` | 52 / 52 decoded (100%) | 0 / 52 (52 ext `libc.so.6`) | — | 331.4 -> **292.7 KiB** | **PASS / PASS** | **PASS** |

> **Note on `libsqlite3.so.0` and `libzstd.so.1`**: `100%` of application-to-`.so` PLT stubs (`10/10` `sqlite3_*`, `5/5` `ZSTD_*`) AND `100%` of intra-`.so` interposable PLT stubs (`43/43` inside `libsqlite3.so.0`, `123/123` inside `libzstd.so.1`) resolved deterministically and linked into direct Wasm3 calls/bridges. The only unlinked stubs are external `libc.so` calls (which cleanly fall back to `env.dispatch_call` unless `ld-musl-aarch64.so.1` is also bundled via `--sysroot`).

---

## 3. End-to-End Live Execution Parity & Cross-DSO Overhead Reduction Benchmark

Executed live on Node v24.24.0 Wasm3 engine with all 4 DSOs loaded at independent runtime PIE/DSO base addresses (`g_dso_base_0 = 0x200000`, `g_dso_base_1 = 0x400000`, `g_dso_base_2 = 0x600000`, `g_dso_base_3 = 0x800000`) and verified bit-for-bit against a native Apple M-series AArch64 hardware oracle (`bench_cross_dso_calls(500000) = 0xe7555823e866557f`, `bench_json_pipeline(2000) = 0x94b649b92477b271`, 5-run median):

| Benchmark | Unlinked Modular PLT Bounce (ms / bounces) | Merged `guarded` GOT-Check + `return_call` | Merged `bind_now_guarded` Full-RELRO Witness | Merged `static` Direct Wasm3 `call` + `-O3` | Hardware Parity |
| --- | ---: | ---: | ---: | ---: | :---: |
| **`bench_cross_dso_calls`** (1,000,000 cross-DSO PLT calls: `pie -> libcrypto_mix.so + libhash.so`) | 191.43 ms (`1,000,000` bounces) | **3.88 ms** (**49.3×**, `0` bounces) | **3.86 ms** (**49.6×**, `0` bounces) | **3.84 ms** (**49.9×**, `0` bounces) | **EXACT** (`0xe7555823e866557f`) |
| **`bench_json_pipeline`** (4-DSO `pie -> libjson_scan.so -> libhash.so -> libcrypto_mix.so`, 370k calls) | 65.66 ms (`370,000` bounces) | **1.63 ms** (**40.2×**, `0` bounces) | **1.54 ms** (**42.5×**, `0` bounces) | **1.27 ms** (**51.8×**, `0` bounces) | **EXACT** (`0x94b649b92477b271`) |

### Safety & Correctness Proofs (All PASS)
1. **Symbol Precedence (`STB_GLOBAL` vs `STB_WEAK`, `STV_PROTECTED`)**: `libhash.so.1`'s `STB_GLOBAL policy_mix` deterministically overrode `libcrypto_mix.so.1`'s `STB_WEAK policy_mix`; `protected_rot` (`STV_PROTECTED`) bound directly without interposition overhead.
2. **Per-DSO SMC Invalidation**: Setting `g_seg_valid_2 = 0` (simulating `mprotect(PROT_WRITE)` on `libhash.so.1` alone) caused entering `bench_pie` (DSO 0) to immediately return `BAILOUT_SMC (6)` with exact spilled registers.
3. **Live Runtime `LD_PRELOAD` / GOT Interposition Safety**: Overwriting `bench_pie`'s runtime `.got.plt` slot for `policy_mix` in `memory 1` triggered the `guarded` module's GOT equality check on 10/10 calls, routing cleanly to the interposer and matching a statically `--preload libpreload_interpose.so`-linked bundle bit-for-bit (`0x3ec635c1bd40bef6`).
4. **Cross-DSO Inlining Proof**: Inspecting `wasm-tools print` on the `-O3` merged module confirmed `liba.so.1::overridable_fn` and `libb.so.1::leaf_mix` were directly called and inlined straight across `.so` boundaries into `app_pie`.

---

## 4. Usage Examples

```sh
# 1. Inspect dynamic ELF + .so closure and PLT stub resolutions
node tools/elf-aot/so_plt_resolve.mjs app_pie --sysroot /path/to/alpine --bind-mode bind_now_guarded

# 2. Link a dynamic PIE + .so closure into a single merged .kw-aot.wasm + modular v2 packs
node tools/elf-aot/multi_elf_link.mjs --out out_dir --lib-path ./libs --bind-mode static --link-mode both app_pie

# 3. Same via pack.mjs unified CLI (with optional LD_PRELOAD interposer)
node tools/elf-aot/pack.mjs --out out_dir --multi-elf --lib-path ./libs --preload ./libhook.so --bind-mode guarded app_pie
```
