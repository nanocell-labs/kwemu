# kwemu

Freestanding AArch64 (ARMv8.0-A EL0) software CPU emulator written in Zig, with
an ISA-neutral Sv48 MMU, decoded-op tier, and dynamic WebAssembly JIT compiler
targeting **Wasmtime** (Winch FastJIT, Cranelift JIT, and AOT `.cwasm`) as well
as standard WebAssembly engines (such as Node.js / V8).

## Origin & Attribution

`kwemu` is extracted from and builds directly upon [**unkernel**](https://github.com/pithings/unkernel)
(mirror: [nanocell-labs/unkernel](https://github.com/nanocell-labs/unkernel)),
originally created and authored by **Pooya Parsa** (`<pooya@pi0.io>`).

All original copyright notices, provenance, and SPDX license headers from
`unkernel` are preserved intact and honored across both upstream licenses:

- **Emulator core, AArch64 front end, C ABI header, and C test guests**
  (`src/`, `include/`, `build.zig`, `test/guest/`):
  Licensed under **GPL-2.0-or-later** — Copyright (C) 2026 Pooya Parsa `<pooya@pi0.io>`
  and contributors. See [LICENSE](LICENSE).
- **JavaScript test runners, scientific analysis/benchmark tooling, and Wasmtime host**
  (`test/*.mjs`, `tools/`, `host/wasmtime/`, as marked by `SPDX-License-Identifier: MIT`):
  Licensed under **MIT** — Copyright (C) 2026 Pooya Parsa `<pooya@pi0.io>`
  and contributors. See [LICENSE-MIT](LICENSE-MIT).

## Architecture

- **Guest ISA** (`src/a64/`): AArch64 (A64), ARMv8.0-A EL0, little-endian, FP
  and AdvSIMD, plus optional extensions advertised through `KW_ISA_*`:
  AES, PMULL, SHA1, SHA2, SHA512, SHA3, CRC32, LSE atomics, JSCVT, dot product
  (SDOT/UDOT), RCpc (LDAPR, LDAPUR/STLUR), and FP16.
- **Three execution tiers**:
  1. **Reference interpreter** (`src/a64/decode.zig`, `src/a64/run.zig`): semantic
     oracle executing one instruction at a time.
  2. **Decoded-op tier** (`src/a64/ops.zig`, `src/a64/opexec.zig`, `src/a64/tier.zig`):
     decodes superblocks of up to 64 instructions into compact 16-byte ops.
  3. **WebAssembly JIT** (`src/emu/jitcore.zig`, `src/a64/jit/`): Flat SSA
     micro-op IR + linear optimizer (`ir.zig`, `opt.zig`, `lower.zig`, `locals.zig`)
     compiling hot decoded blocks and multi-block regions to Wasm modules at run
     time via host imports (`unkernel.kw_host_jit_{caps,compile,free}`). Supports
     capability-negotiated emission for single-pass FastJIT (`cap_fast_jit`),
     position-independent AOT caching (`cap_relocatable`), and optional branch
     hint omission (`cap_no_branch_hint`).
- **ISA-neutral core** (`src/emu/`, `src/cpu/`): Sv48 page-table walker, direct-mapped
  data TLBs, 2-way exec TLB, block cache with self-modifying code tracking,
  exact softfloat (`src/cpu/fpu.zig`), and native/wasm64 test harnesses.
- **C ABI contract** (`include/kw_emu.h`, ABI 9): freestanding library with no
  allocator and no global mutable state (except the SMP code epoch); all state
  lives in caller-owned `struct kw_cpu` and `struct kw_regs`.

## Wasmtime Host Backends (`host/wasmtime/`)

The Rust CLI `host/wasmtime/target/release/kwemu-wasmtime` hosts
`kwemu-harness-jit.wasm` (and memory32-lowered builds) across all three Wasmtime
compilation strategies:

1. **`winch` (FastJIT)**: Single-pass baseline compiler (`Strategy::Winch`) with
   live per-feature capability probing on the host CPU and `cap_fast_jit`
   lowering for minimal compile latency.
2. **`cranelift` (JIT)**: Optimizing JIT (`Strategy::Cranelift`, configurable
   `--opt-level speed|speed_and_size|none`) with full SIMD, fused FMA, tail
   calls, wide arithmetic, region v2, and inter-module chaining support.
3. **`aot` (AOT `.cwasm`)**: Precompiled harness modules (`precompile`) plus a
   content-addressed SHA-256 `.cwasm` disk cache (`--aot-cache <dir>`) powered by
   position-independent `cap_relocatable` JIT modules for cold/warm AOT
   benchmarking and near-instant warm startup (`0.01–0.05 ms` deserialization).
4. **`--winch-to-aot` (Tiered Background AOT)**: Executes immediately on Winch
   FastJIT (`~92%` of solo Winch throughput) while a bounded hybrid-QoS LPT
   background thread pool (with mid-compile P-core QoS promotion on `drain()`)
   compiles Cranelift `.cwasm` artifacts to disk for subsequent warm runs.
5. **`--hw-mmu` (`CAP_HW_MMU`, default ON on `mem32`), `--super-aot`, `--fast-fp`, & Whole-ELF / Multi-ELF / PGO AOT (`tools/elf-aot/`)**:
   Zero-software-D-TLB safe hardware MMU built 100% on stock `wasmtime = "52.0.1"`
   Wasm Multi-Memory (`memory 0` = harness RAM, `memory 1` = 4 GiB `env.guest_va`
   fixed static reservation with 32 MiB hardware guard and zero bounds checks via
   `mach_vm_remap` / `memfd_create+mmap` / `VirtualAlloc2+MapViewOfFile3`, per-4 KiB
   `hw_perm[]` enforcement, `CAP_RO_ZERO_SMC`, `CAP_HW_MMU_EXACT`, fine-grained
   `IC IVAU`, Mem-SSA IR, PGO trace splitting, cold-exit sinking & const pooling,
   and `v128` SIMD `strlen`/`memchr`/`memcmp`/`strcmp`/`strcpy` +
   `memory.fill`/`copy` intrinsics), plus Super-Module AOT v3 (`--super-aot`,
   `K=3` Reg-ABI + function fragment stitching + `-56%..-69%` `.cwasm` shrink),
   opt-in `--fast-fp` (`+26%..+40%` on FP), and Layer 1 offline Whole-ELF /
   Multi-ELF / PGO-Tiered AOT (`tools/elf-aot/`, 100% lifted ELFs with
   Kahn loop-contiguous stackifier, field-sensitive SROA, cold outlining, and
   PGO BLR devirtualization reaching **50.8% of bare-metal Apple M5** on
   `e2e_zstd`, **47.7%** on `e2e_chess`, and **42.1%** on `e2e_sqlite`).

### Verified Performance Highlights (Stock Wasmtime 52.0.1, Apple M5, v9–v11 & Wave 18 — 2026-12-26)

Measured across **45 dynamic JIT benchmarks** (9 real-world E2E + 30 diverse corpus + 6 core
guests; 1 warmup + 5 interleaved randomized rounds; **520 / 520** bit-exact
differential parity across all 52 ELFs — **260 / 260** with `--hw-mmu` +
**260 / 260** with `--no-hw-mmu`), **Wave 18 Whole-ELF AOT** (100% lifted `_start → exit_group(0)`
with `wasm-tools validate --features all` PASS, exact `stdout_sha256`, and SMC safety),
**Multi-ELF dynamic `.so` PLT/GOT linking**, and **`kw_prof` Hot/Cold PGO tiering**.
See [`bench/OPTIMIZATION_LOG.md`](bench/OPTIMIZATION_LOG.md),
[`bench/traces/v11-wave16.md`](bench/traces/v11-wave16.md),
[`tools/elf-aot/REPORT.md`](tools/elf-aot/REPORT.md),
[`tools/elf-aot/MULTI_ELF_REPORT.md`](tools/elf-aot/MULTI_ELF_REPORT.md), and
[`tools/elf-aot/PGO_TIER_REPORT.md`](tools/elf-aot/PGO_TIER_REPORT.md) for full reports:

#### 1. Dynamic JIT & AOT Backends (`v9–v11`, 45 Benchmarks)

| Backend | v9 Cool-Idle Geomean | **v10 Geomean** (3.93× nat) | Speedup vs v0 | Key Highlights |
| --- | ---: | ---: | ---: | --- |
| `native` (decoded-op tier) | **657.7** | **586.9*** | **1.31–1.47×** | `*` v10 ran under -10.8% M5 thermal soak |
| `wasmtime-winch` (FastJIT) | **768.8** | **673.9*** | **1.97–2.25×** | JIT bytes `-1.98%` vs v9 |
| `wasmtime-cranelift` (JIT) | **1,486.2** | **1,218.3*** | **2.14–2.61×** | `bytecode_vm` **1,742 MIPS (+83.8% vs v9!)** |
| `wasmtime-aot-cold` (AOT cold) | **1,482.7** | **1,211.5*** | **2.19–2.68×** | compile `-46%..-62%` vs v0 |
| `wasmtime-aot-warm` (AOT warm) | **2,593.0** | **2,306.3*** (`2,585` norm) | **2.19–2.46×** | `bytecode_vm` **2,505 (+63%)**, `chacha_poly` **4,992 (+17%)** |
| `aot-warm` (`--fast-fp`, 7 FP) | **2,976.9** | **2,479.3** (**+26.5%**) | **7/7 EXACT** | CL **`+38.3%`**, AOT-C **`+39.6%`**, bytes **`-19.3%`** |
| **v11 Wave 16 Codegen Trace** (10 E2E/corpus) | — | **-4.5%..-13.8% Wasm KiB** | **-8%..-12% ARM64 insns** | Stack spills `-1.5..-3.0 pp`, `*.const` `-1.5..-2.0 pp` |

#### 2. Wave 18 Offline Whole-ELF AOT (`tools/elf-aot/REPORT.md`, 100% Lifted, Stock Wasmtime 52.0.1)

| Whole-ELF Benchmark | Lifted Fns | Bare-Metal M5 | Wave 16 `elf-aot` | **Wave 18 Wasm3-AOT** | **MIPS** | **% of Bare-Metal M5** | **vs v10 JIT** | Parity / SMC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `e2e_zstd.elf` | 575/575 (100%) | 15.03 ms | 55.67 ms (27.0%) | **29.59 ms** (`1.1%` CV) | **10,805** | **50.8%** (`1.97×`) | **5.67×** | EXACT / PASS |
| `e2e_chess.elf` | 66/66 (100%) | 27.88 ms | 93.77 ms (29.7%) | **58.43 ms** (`1.8%` CV) | **8,858** | **47.7%** (`2.10×`) | **4.79×** | EXACT / PASS |
| `e2e_sqlite.elf` | 1,594/1,594 (100%) | 18.76 ms | 87.10 ms (21.5%) | **44.59 ms** (`2.9%` CV) | **6,672** | **42.1%** (`2.38×`) | **7.82×** | EXACT / PASS |
| `e2e_quickjs.elf` | 1,524/1,524 (100%) | 15.76 ms | 113.36 ms (13.9%) | **77.86 ms** (`1.0%` CV) | **5,092** | **20.2%** (`4.94×`) | **5.22×** | EXACT / PASS |
| `json_parse.elf` | 109/109 (100%) | 2.75 ms | 23.18 ms (11.9%) | **14.18 ms** (`0.5%` CV) | **7,082** | **19.4%** (`5.16×`) | **5.45×** | EXACT / PASS |

- **Multi-ELF Dynamic `.so` PLT/GOT Linking (`tools/elf-aot/MULTI_ELF_REPORT.md`)**: Resolves **100%** of bundled cross-DSO PLT stubs (`sqlite3_dyn_pie + libsqlite3.so.0`, `zstd_dyn_pie + libzstd.so.1`, and 4-DSO pipelines) with `static`, Full-RELRO `bind_now_guarded`, and `LD_PRELOAD`-safe `guarded` modes, cutting cross-DSO call overhead by **40.2×–51.8×** (`191.43 → 3.84 ms` on 1M cross-DSO calls; `65.66 → 1.27 ms` on 4-DSO JSON pipeline; `0` bounces, bit-exact hardware parity).
- **`kw_prof` Hot/Cold PGO Tiering (`tools/elf-aot/PGO_TIER_REPORT.md`)**: Top 5–10% hot closures cover **95.2%–99.6%** of retired instructions, cutting hot `.cwasm` by **-68.8% to -78.6%** (`6.34 → 1.36–1.88 MiB` on SQLite; `5.97 → 1.31–1.86 MiB` on QuickJS) and Cranelift compile time by **-54.2% to -89.7%** (up to **9.7× faster**), while `split-cold` lazy cold deserialization (`0` physical pages touched when cold) matches or beats blind all-function AOT (`e2e_quickjs` **2,426 vs 2,406 MIPS** under contention; **EXACT** SHA-256 across all 11 modes).

**Bare-Metal Apple M5 Reference** (`tools/bare-metal-m5.mjs`, 35 identical-source
C benchmarks compiled natively with `zig cc` at identical `-O2`/`-O3`): dynamic
JIT `aot-warm` reaches **11.6%–12.6% of bare-metal Apple M5** geomean (**13.0%–14.1%**
across 26 corpus, up to **38.8%** on `blake2_sip`, **31.2%** on `utf8_base64`,
**28.8%** on `chacha_poly`, **27.3%–30.1%** on `rbtree_hash`, **22.1%** on
`e2e_graphics_png`), while Wave 18 offline Whole-ELF AOT lifts real applications
to **50.8%** (`e2e_zstd`, **10,805 MIPS**), **47.7%** (`e2e_chess`, **8,858 MIPS**),
**42.1%** (`e2e_sqlite`, **6,672 MIPS**), and **20.2%** (`e2e_quickjs`, **5,092 MIPS**)
of bare-metal M5.

Selected warm AOT (`wasmtime-aot-warm`, v10) guest throughput: `regex_nfa`
**9,571 MIPS** (`10,456` cool), `core/kbench-sha` **6,589 MIPS** (`7,880` cool),
`mem_scan_simd` **6,175 MIPS** (`8,519` cool), `page_straddle` **5,176 MIPS**
(`7,025` cool), `chacha_poly` **4,992 MIPS** (`+16.5%` vs v9!), `bignum_rsa`
**4,589 MIPS**, `blake2_sip` **4,030 MIPS**, `utf8_base64` **3,552 MIPS**,
`e2e_http_crypto_pipeline` **3,531 MIPS**, `lz77_codec` **3,361 MIPS**,
`e2e_graphics_png` **2,993 MIPS** (`3,440` w/ `--fast-fp`), `e2e_compiler_vm`
**2,672 MIPS**, `bytecode_vm` **2,505 MIPS** (`+63.0%` vs v9!), `e2e_kv_engine`
**2,279 MIPS**, `e2e_chess` **1,856 MIPS** (`2,173` w/ `--super-aot`, **8,858**
Wave 18 Whole-ELF AOT), `json_parse` **1,311 MIPS** (**7,082** Wave 18 Whole-ELF AOT),
`e2e_quickjs` **979 MIPS** (**5,092** Wave 18 Whole-ELF AOT), `e2e_sqlite` **856 MIPS**
(**6,672** Wave 18 Whole-ELF AOT).

```sh
cd host/wasmtime && cargo build --release
./host/wasmtime/target/release/kwemu-wasmtime probe --backend winch --json
./host/wasmtime/target/release/kwemu-wasmtime probe --backend cranelift --json
./host/wasmtime/target/release/kwemu-wasmtime run --backend cranelift --json -- \
  zig-out/guest/a64/bench.elf 2000000 3 27
```

## Diverse AArch64 Guest Corpus (`test/guest/corpus/`)

Beyond the core ISA unit guests in `test/guest/a64/`, `test/guest/corpus/`
provides a diverse multi-language corpus of static AArch64 ELF binaries (C at
`-O0`/`-O2`/`-O3`/`-Os`, C++ with STL/vtables/exceptions, Zig with `std` &
`@Vector` SIMD, and inline AArch64 assembly) indexed by
`test/guest/corpus/manifest.json`:

- **Parsers & text**: JSON streaming parser, Thompson NFA/backtracking regex, UTF-8/Base64
- **Compression & encoding**: LZ77/LZSS, canonical Huffman, BWT + MTF + RLE
- **Crypto & hashing**: ChaCha20-Poly1305, BLAKE2s/SipHash/xxHash64/CRC32C, big-integer RSA
- **Algorithms & data structures**: multi-sort suite, Dijkstra/BFS/Tarjan SCC/Union-Find, RB-tree & Robin Hood hash map
- **Interpreters & dispatch**: computed-goto/switch bytecode VM, Brainfuck interpreter, S-expression Lisp with GC
- **Floating-point & graphics**: radix-2 FFT, blocked DGEMM/SGEMM/LU, raytracer, symplectic N-body & Mandelbrot
- **SIMD / NEON & quantized ML**: 2D image convolution/Sobel, quantized int8 GEMV/GEMM (`sdot`), vectorized scans
- **Adversarial JIT / MMU / ABI**: 64+ page code footprint, page-straddling unaligned memory ops, self-modifying code (`DC CVAU` + `IC IVAU` + `ISB`), mixed W32/X64 bitfields (`-O0` and `-O2`), C++ STL/EH, Zig `std` + SIMD

```sh
./test/guest/corpus/build.sh    # compiles all corpus ELFs into zig-out/guest/corpus/
./test/guest/e2e/build.sh       # compiles real-world E2E ELFs (SQLite3, QuickJS, Zstd, ...) into zig-out/guest/e2e/
```

## Real-World E2E AArch64 Suite (`test/guest/e2e/`)

9 large multi-subsystem end-to-end static AArch64 ELFs indexed by
`test/guest/e2e/manifest.json` (real **SQLite3**, **QuickJS**, **Zstandard 1.6.0**,
mini-C compiler+VM, HTTP+crypto pipeline, raytracer+rasterizer+PNG codec,
LSM-tree KV engine, llama2.c-style **Transformer** forward pass, and bitboard
**Chess** alpha-beta search) for full-application verification and benchmarking.

## Scientific Tooling (`tools/`)

Zero-dependency Node 24 ESM scripts (MIT licensed) for codegen auditing,
multi-backend differential verification, statistical benchmarking, and A/B
regression analysis:

- **`tools/wasm-audit.mjs`** — Wasm JIT codegen inspector: decodes every dumped
  `.wasm` module (`--dir <dir>`), reports module/code size distributions,
  per-type local counts (`i32`/`i64`/`f32`/`f64`/`v128`), top-25 opcode
  histograms & category breakdowns, `metadata.code.branch_hint` audits, and
  Winch-aarch64 / Cranelift / V8 compatibility checks via `wasm-tools validate`.
- **`tools/verify-matrix.mjs`** — Multi-backend differential verifier: runs the
  corpus manifest and core guests across `native`, `lockstep`, `node-v8`,
  `wasmtime-winch`, `wasmtime-cranelift`, and `wasmtime-aot` (both cold and warm
  cache), asserting bit-for-bit `exit_status`, `stdout_sha256`, and `instret`
  parity against `native`.
- **`tools/bench-suite.mjs`** — Statistical benchmark runner: runs warmup +
  timed rounds with **interleaved randomized backend ordering** to cancel
  thermal/scheduler drift, verifies output correctness on every run, captures
  full execution/compile/instantiate/AOT timing breakdowns, and outputs JSON +
  Markdown with median, mean, min/max, IQR, CV% (MAD/median), geometric mean
  MIPS, and speedups vs `native` and `wasmtime-cranelift`.
- **`tools/bench-diff.mjs`** — Scientific A/B regression comparator: compares
  two `bench-suite.mjs` JSON reports using Mann-Whitney U tests + IQR overlap +
  noise-floor filtering to classify `WIN`, `REG`, and `~` (noise), plus
  compile-time and JIT bytecode-size deltas.
- **`tools/bare-metal-m5.mjs`** — Native Apple Silicon (`aarch64-macos`)
  reference comparator: compiles the 35 identical-source E2E + corpus C
  benchmarks natively with `zig cc` at matching `-O2`/`-O3`, measures pure
  in-process execution time via `CLOCK_MONOTONIC_RAW`, verifies `stdout_sha256`
  parity, and computes exact `% of bare-metal M5` against `bench/vN.json`.
- **`tools/stats-profile.mjs`** — `-Dkwemu-stats` X-ray profiler: builds an
  instrumented harness into `vendor/build/kwemu-stats/` without clobbering
  `zig-out/` and extracts JIT entries, hand-backs, region hops, chaining counts,
  TLB walks, and top executed A64 decoded ops.

```sh
node tools/verify-matrix.mjs --parallel 4 --json bench/verify.json
node tools/bench-suite.mjs --warmup 1 --rounds 5 --out bench/baseline.json --md bench/baseline.md
node tools/bench-diff.mjs bench/baseline.json bench/after.json
node tools/wasm-audit.mjs --dir /tmp/jit-dump --md bench/wasm-audit-baseline.md --json bench/wasm-audit-baseline.json
```

## Prerequisites

- **Zig 0.16.0**
- **Rust / Cargo** (for the Wasmtime host runner: Winch FastJIT, Cranelift JIT, AOT)
- **Node.js >= 24.20** (for JS harnesses, scientific Wasm audit & benchmark tooling)
- Optional: **wasm-tools** (`cargo install wasm-tools`) for Wasm bytecode validation
- Optional: **Binaryen `wasm-opt` >= 134** with `--table64-lowering` (`WASM_OPT=`)
- Optional: **qemu-aarch64** (`QEMU_AARCH64=`) for differential comparison

## Building

```sh
zig build                       # static libs (wasm64 & native), objects, harnesses, test guests
zig build -Dkwemu-jit=true      # wasm64 libkwemu.a / kwemu.o with the JIT tier enabled
zig build -Dkwemu-jit=true -Dkwemu-atomics=true   # SMP shared-memory build
zig build -Dkwemu-stats=true    # enable block-cache & JIT counters (kw_debug_stats)
```

Outputs in `zig-out/`:
- `lib/libkwemu.a`, `lib/kwemu.o`, `lib/kwemu-jit.o` — wasm64 library & objects
- `lib/native/libkwemu.a` — native static library
- `include/kw_emu.h` — C ABI header
- `bin/kwemu-harness`, `bin/kwemu-harness.wasm`, `bin/kwemu-harness-jit.wasm` — test harnesses
- `bin/kwemu-a64-classify` — instruction coverage classifier
- `guest/a64/*.elf` — static aarch64-linux-musl core test and benchmark guests
- `guest/corpus/*.elf` — diverse corpus ELFs (built via `test/guest/corpus/build.sh`)

## Testing and benchmarking

```sh
zig build test                  # native unit tests, wasm64+JIT unit tests, and A64 guest tests
node test/kwemu-bench.mjs       # native & wasm64 MIPS benchmark table
node test/a64-coverage.mjs      # instruction coverage report over corpora
node test/a64-simd-fuzz.mjs     # differential AdvSIMD / FP / FP16 fuzz against qemu-aarch64
```

## Documentation

Detailed internal design docs live under `.agents/`:
- [`.agents/kwemu.md`](.agents/kwemu.md) — MMU, TLBs, block cache, JIT core, host contract, SMP
- [`.agents/a64.md`](.agents/a64.md) — AArch64 front end layout, conventions, and tests
- [`.agents/a64/isa.md`](.agents/a64/isa.md) — instruction semantics and coverage
- [`.agents/a64/tier.md`](.agents/a64/tier.md) — decoded-op tier
- [`.agents/a64/jit.md`](.agents/a64/jit.md) — A64 JIT lowering and codegen
- [`.agents/a64/performance.md`](.agents/a64/performance.md) — measurements and design trade-offs

## License

- Zig and C sources (`src/`, `include/`, `build.zig`, `test/guest/`): **GPL-2.0-or-later** ([LICENSE](LICENSE))
- MIT-licensed scripts, tools & host (`test/*.mjs`, `tools/`, `host/wasmtime/`): **MIT** ([LICENSE-MIT](LICENSE-MIT))
