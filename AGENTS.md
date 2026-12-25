# AGENTS.md

kwemu is a freestanding AArch64 (ARMv8.0-A EL0 with FP, AdvSIMD, crypto, CRC32,
LSE, JSCVT, dot product, RCpc and FP16) software CPU emulator written in Zig:
an AArch64 front end (`src/a64/`: reference interpreter, decoded-op tier and
wasm JIT) on an ISA-neutral MMU, block cache and JIT core (`src/emu/`,
`src/cpu/`). Its C ABI contract is `include/kw_emu.h` (ABI 9).

Read the relevant doc under `.agents/` before changing an area:

| File | Covers |
| --- | --- |
| [.agents/kwemu.md](.agents/kwemu.md) | ISA-neutral core: MMU and TLBs, block cache, JIT core (regions, invariants, SMP, compile window, host contract), softfloat, measuring, rejected designs |
| [.agents/a64.md](.agents/a64.md) | AArch64 CPU (`src/a64`): layout, group-file conventions, adding instructions, tests |
| [.agents/a64/isa.md](.agents/a64/isa.md) | instruction semantics, optional features, coverage tool |
| [.agents/a64/tier.md](.agents/a64/tier.md) | decoded-op tier: blocks, op format, coherence, op arena |
| [.agents/a64/jit.md](.agents/a64/jit.md) | A64 JIT: locals, family API, NZCV, memory, generic/vec/atomic lowering |
| [.agents/a64/performance.md](.agents/a64/performance.md) | measuring, numbers, rejected designs and levers |

## Building and testing

```sh
zig build                   # wasm64 & native libs, harnesses, classifier, test guests
zig build test              # native unit tests, wasm64+JIT unit tests, and A64 guest tests
node test/kwemu-bench.mjs   # native & wasm64 MIPS benchmarks
```

Requires Zig 0.16.0 and Node.js >= 24.20. Optional: `qemu-aarch64` (`QEMU_AARCH64=`)
for differential comparison and `wasm-opt` >= 134 (`WASM_OPT=`) for the lowered
`wasm32+jit` test mode.

## Easy to break

- Bump `KW_ABI_VERSION` on any layout or semantic change to `include/kw_emu.h`.
- No compiler-rt calls in wasm64 objects (`kwemu.o`, `kwemu-jit.o`): avoid
  variable `u128` shifts/multiplies/divides and copying large structs/arrays
  (>= 64 bytes) by value. `test/a64-test.mjs` enforces that no unexpected
  function imports appear.
- Compiled JIT code must leave architectural state, faults, and `icount`
  bit-for-bit identical to the interpreter.

## Conventions

- New Zig/C files get an SPDX header and copyright line (`GPL-2.0-or-later`);
  MIT JS test scripts use `MIT`.
- Commit messages are imperative sentences, optionally prefixed with an area
  (e.g. `a64/jit: `).
