# kwemu IR Wire Format v1 (`KWIR`)

Thin, zero-allocation binary format for sending an optimized straight-line
`kwemu` SSA `IrBuf` member directly from Zig (`src/a64/jit/ir_wire.zig`) to
the Rust Cranelift host builder (`host/wasmtime/src/ir_clif.rs`), bypassing:

- Wasm stackification (`lower.zig` / `emit.zig`)
- Wasm bytecode rewriting (`optimizeFnBody` / `finalizeFnBody`)
- `wasmparser::Validator`
- `wasmtime_cranelift` de-stackification (`FuncTranslator`)

## Encoding Rules

- All multi-byte integers are **little-endian**.
- Single-pass readable: the host reads each byte **at most once** from
  `memory0` (prevents TOCTOU races on shared memory).
- Every operand reference `Val` (`u16`) must satisfy `Val < current_inst_index`
  (strict SSA topological order, zero cycles, no use-before-def).
- `legacy_op` is **not** accepted in v1; members containing `legacy_op` return
  `UnsupportedOp` and fall back cleanly to the standard Wasm pipeline.

## Layout

### 1. Header (40 bytes)

| Offset | Size | Field | Description |
| ---: | ---: | --- | --- |
| 0 | 4 | `magic` | ASCII `"KWIR"` (`0x5249574B` LE) |
| 4 | 2 | `version` | `1` |
| 6 | 2 | `flags` | bit 0: `is_self_loop`, bit 1: `has_mem`, bit 2: `is_hw_mmu`, bit 3: `no_budget`, bit 4: `partial_handback` |
| 8 | 2 | `n_inst` | Number of instructions (`<= 512`) |
| 10 | 2 | `n_imm` | Number of `u64` immediates (`<= 160`) |
| 12 | 2 | `n_insn` | Retired guest instructions in this member |
| 14 | 2 | `end_pc_offset` | `b.endPc() -% pc_base` (`fallthrough_pc = pc_base + end_pc_offset`) |
| 16 | 8 | `pc_base` | Base virtual PC for `pc_rel` constants |
| 24 | 2 | `start_pc_offset` | `b.pc -% pc_base` (`start_pc = pc_base + start_pc_offset`) |
| 26 | 2 | `handback_op` | Op index `u` to return on fallthrough when `partial_handback` is set |
| 28 | 4 | `hw_perm_off` | Byte offset of `cpu.priv.hw_perm_base` from `cpu` (`hw_va_limit` at `+8`) |
| 32 | 4 | `read_mask` | Bitmask of X0..X30, SP slots read |
| 36 | 4 | `write_mask` | Bitmask of X0..X30, SP slots written |

### 2. Immediate Pool (`n_imm * 8` bytes)

Array of `n_imm` little-endian `u64` values (`imm64[0..n_imm]`).

### 3. Instruction Stream (`n_inst * 12` bytes)

Each instruction matches `ir.Inst` (12 bytes exact):

| Offset | Size | Field |
| ---: | ---: | --- |
| 0 | 1 | `op` (`u8`, matches `ir.Op`) |
| 1 | 1 | `ty` (`u8`, matches `ir.Ty`) |
| 2 | 1 | `fl` (`u8`, matches `ir.InstFlags`) |
| 3 | 1 | `aux` (`u8`) |
| 4 | 2 | `a` (`u16` `Val` or `0xffff` = `no_val`) |
| 6 | 2 | `b` (`u16` `Val` or `0xffff` = `no_val`) |
| 8 | 2 | `c` (`u16` `Val` or `0xffff` = `no_val`) |
| 10 | 2 | `aux16` (`u16`) |

## Safety Contract (Host Verifier)

The host builder rejects any stream with:
1. Bad `magic`, bad `version`, truncated length, or `n_inst > 512` / `n_imm > 160`.
2. Unknown `op` or `ty` enum tag, or `op == legacy_op`.
3. Any operand `Val != no_val` with `Val >= inst_index`.
4. Any `k64` / `pc_rel` / `side_exit` / `term_goto` / `term_cond` with `aux16 >= n_imm`.
5. Any `get_x` / `set_x` with slot not in `0..=31` or `35` (`TPIDR_EL0`).
6. Any `mem_load` / `mem_store` with `size_log2 > 3` (`> 8` bytes).
7. Any type mismatch on operands.
8. Any non-sandboxed raw pointer: memory ops carry logical guest VA only; the host
   emits bounds-checked accesses on `mem0` / `mem1` (`guest_va`).
