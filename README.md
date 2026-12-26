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
   FastJIT (`~90–91%` of solo Winch throughput) while a bounded hybrid-QoS LPT
   background thread pool (with mid-compile P-core QoS promotion on `drain()`)
   compiles Cranelift `.cwasm` artifacts to disk for subsequent warm runs
   (`0.1 ms` cold drain wait on 6/9 E2E workloads).

### Verified Performance Highlights (Wasmtime 52.0.1, Apple M5)

Measured across **45 benchmarks** (9 real-world E2E + 30 diverse corpus + 6 core
guests; 1 warmup + 5 interleaved randomized rounds; **260 / 260** bit-exact
differential parity across all 52 ELFs). See
[`bench/OPTIMIZATION_LOG.md`](bench/OPTIMIZATION_LOG.md) for the full v0 → v7
longitudinal report and per-benchmark tables:

| Backend | 45-Bench Geomean MIPS | 9-E2E Geomean | 30-Corpus Geomean | Speedup vs v0 | Total Compile (45 benches) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `native` (decoded-op tier) | **522.8** | 511.5 | 496.5 | — | 0 ms |
| `wasmtime-winch` (FastJIT) | **659.3** | 568.6 | 609.7 | **1.92× (+92.5%)** | 603.9 ms (`-26.2%`) |
| `wasmtime-cranelift` (JIT) | **1,341.1** | 1,114.8 | 1,188.3 | **2.35× (+135.3%)** | 2,434.4 ms (`-59.4%`) |
| `wasmtime-aot-cold` (AOT cold) | **1,329.8** | 1,111.1 | 1,177.6 | **2.41× (+140.7%)** | 2,435.0 ms (`-59.7%`) |
| `wasmtime-aot-warm` (AOT warm) | **2,217.3** | 1,940.6 | 2,020.4 | **2.11× (+110.6%)** | **0 ms** (`deser 0.01–0.05 ms`) |

Selected warm AOT (`wasmtime-aot-warm`) guest throughput: `core/kbench-sha`
**7,674 MIPS**, `core/kbench-mem` **4,957 MIPS**, `mem_scan_simd` **4,455 MIPS**,
`bignum_rsa` **4,058 MIPS**, `blake2_sip` **3,982 MIPS**, `chacha_poly`
**3,672 MIPS**, `e2e_graphics_png` **3,020 MIPS**, `e2e_http_crypto_pipeline`
**3,005 MIPS**, `bitfield_w32_o2` **2,962 MIPS**, `q8_matmul` **2,422 MIPS**,
`fft_radix2` **2,385 MIPS**, `e2e_kv_engine` **2,293 MIPS**, `e2e_transformer`
**2,288 MIPS**, `e2e_compiler_vm` **2,287 MIPS**, `e2e_zstd` **2,200 MIPS**,
`e2e_chess` **1,976 MIPS**, `e2e_quickjs` **962 MIPS**, `e2e_sqlite` **858 MIPS**.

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
