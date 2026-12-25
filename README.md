# kwemu

Freestanding AArch64 (ARMv8.0-A EL0) software CPU emulator written in Zig, with
an ISA-neutral Sv48 MMU, decoded-op tier, and dynamic WebAssembly JIT compiler
targeting **Wasmtime** (Winch FastJIT, Cranelift JIT, and AOT `.cwasm`) as well
as standard WebAssembly engines.

## Origin & Attribution

`kwemu` is extracted from [**unkernel**](https://github.com/pithings/unkernel)
(mirror: [nanocell-labs/unkernel](https://github.com/nanocell-labs/unkernel)),
originally authored by **Pooya Parsa** (`<pooya@pi0.io>`).

All original copyright notices and SPDX license headers from `unkernel` are
preserved intact:

- **Emulator core, AArch64 front end, C ABI header, and C test guests**
  (`src/`, `include/`, `build.zig`, `test/guest/`):
  Licensed under **GPL-2.0-or-later** — Copyright (C) 2026 Pooya Parsa `<pooya@pi0.io>`
  and contributors. See [LICENSE](LICENSE).
- **JavaScript test runners & host tooling** (`test/a64-test.mjs`,
  `test/a64-coverage.mjs`, `test/a64-simd-fuzz.mjs`, etc., as marked by
  `SPDX-License-Identifier: MIT`):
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
     time via host imports (`unkernel.kw_host_jit_{caps,compile,free}`).
- **ISA-neutral core** (`src/emu/`, `src/cpu/`): Sv48 page-table walker, direct-mapped
  data TLBs, 2-way exec TLB, block cache with self-modifying code tracking,
  exact softfloat (`src/cpu/fpu.zig`), and native/wasm64 test harnesses.
- **C ABI contract** (`include/kw_emu.h`, ABI 9): freestanding library with no
  allocator and no global mutable state (except the SMP code epoch); all state
  lives in caller-owned `struct kw_cpu` and `struct kw_regs`.

## Prerequisites

- **Zig 0.16.0**
- **Rust / Cargo** (for the Wasmtime host runner: Winch FastJIT, Cranelift JIT, AOT)
- **Node.js >= 24.20** (for JS harnesses, scientific Wasm audit & benchmark tooling)
- Optional: **wasm-tools** (`cargo install wasm-tools`) for Wasm bytecode inspection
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
- `guest/a64/*.elf` — static aarch64-linux-musl test and benchmark guests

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
- MIT-licensed scripts & tooling (`test/*.mjs`, `tools/*.mjs`, `host/wasmtime/`): **MIT** ([LICENSE-MIT](LICENSE-MIT))
