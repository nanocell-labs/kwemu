# kwemu IR Wire Format v2 (`KWIR` Multi-Block Region CFG)

Extends `KWIR` v1 (`docs/ir-wire-v1.md`) to compile an entire multi-block `Region`
(`1..=32` members) into a single native Cranelift CLIF `Function` with direct
intra-region CFG branches, eliminating Wasm region dispatch overhead and
inter-member spill/reload storms.

## 1. Binary Layout

All integers are **little-endian**. Single-pass readable (each input byte is
read at most once from `memory0` into an owned snapshot to prevent TOCTOU).

### 1.1 Region Header (32 bytes)

| Offset | Size | Field | Description |
| ---: | ---: | --- | --- |
| 0 | 4 | `magic` | ASCII `"KWIR"` (`0x5249574B` LE) |
| 4 | 2 | `version` | `2` |
| 6 | 2 | `flags` | bit 1: `has_mem`, bit 2: `is_hw_mmu`, bit 3: `no_budget`, bit 5: `ro_sealed` (`CAP_RO_ZERO_SMC`), bit 6: `up`, bit 7: `mem32`, bit 8: `fp_exact`; all other bits `0` |
| 8 | 2 | `n_members` | Member count (`1..=32`) |
| 10 | 2 | `reserved` | Must be `0` |
| 12 | 4 | `hw_perm_off` | Byte offset of `cpu.priv.hw_perm_base` from `cpu` (`hw_va_limit` at `+8`) |
| 16 | 8 | `pc_base` | Region base VA (`member[0].start_pc & ~0xfff`) for `pc_rel` |
| 24 | 4 | `cur_entry_off` | Byte offset of `cpu.priv.jit.cur_entry` from `cpu` |
| 28 | 4 | `cur_off` | Byte offset of `cpu.priv.jit.cur` from `cpu` |

### 1.2 Per-Member Metadata Table (`n_members * 32` bytes)

Contiguous array of `MemberDesc` (32 bytes each) at offset `32`:

| Offset | Size | Field | Description |
| ---: | ---: | --- | --- |
| 0 | 2 | `flags` | bit 0: `is_self_loop`, bit 1: `has_mem`, bit 4: `partial_handback` |
| 2 | 2 | `n_inst` | SSA instructions in member `m` (`<= 512`) |
| 4 | 2 | `n_imm` | `u64` immediates in member `m` (`<= 160`) |
| 6 | 2 | `n_insn` | Retired guest instructions in member `m` (`>= 1`) |
| 8 | 2 | `end_pc_offset` | `end_pc = start_pc + end_pc_offset` (`b.endPc() -% b.pc`) |
| 10 | 2 | `handback_op` | Op index `u < 64` for fallthrough when `partial_handback` is set |
| 12 | 4 | `expected_op` | Final post-tenure `Block.op` (patched by `jitcore.install()` after `cpu.tenure()`; ignored when `ro_sealed`) |
| 16 | 8 | `start_pc` | Member entry guest VA (unique across `0..n_members`) |
| 24 | 4 | `block_off` | `PoolEntry.members[m]` byte offset of `Block` from `cpu` (8B-aligned) |
| 28 | 4 | `stream_off` | Byte offset of member `m` payload from buffer start (strictly contiguous) |

### 1.3 Per-Member IR Streams

For `m = 0..n_members`, starting at `stream_off`:
1. **Immediate pool**: `n_imm * 8` bytes (`imm64[0..n_imm]`, LE `u64`).
2. **Instruction stream**: `n_inst * 12` bytes (identical 12-byte `ir.Inst` encoding as v1).

Total byte length: `32 + n_members * 32 + sum_m(n_imm * 8 + n_inst * 12)`.

## 2. Entry Dispatch (`st.cur_entry` -> CLIF `br_table`)

`jitcore.enter()` / `enterXfer()` set `st.cur = @intFromPtr(b)` and
`st.cur_entry = (b.jx.st >> 16) & 31` before invoking the slot.
`NativeCtx` (validated once in `jit_host.rs` before the native call) extends v1 with:
`cur_entry: u32` (read from `cpu + cur_entry_off`), `cur_ptr: *mut i64` (`&mut cpu.priv.jit.cur`),
and (when `!ro_sealed`) `cpu_ptr: *const u8` + `cpu_len: u64`.

Exact `Block` and `XTlb` struct offsets are registered once by `jitcore.applyCaps()` via
`kw_host_jit_mmu(15, a, b, c)` so the host never hardcodes Zig struct layouts:
- `a = (block_op_off as u64) | ((block_tgen_off as u64) << 32)` (`@offsetOf(Block, "op")`, `@offsetOf(Block, "tgen")`)
- `b = (tlb_x_off as u64) | ((xtlb_sets as u64) << 32)` (`cpu.priv.tlb_x` byte offset, number of 2-way sets, power of 2)
- `c = (sizeof_block as u64) | ((sizeof_xtlb as u64) << 16) | ((xtlb_gen_off as u64) << 32)` (`@sizeOf(Block)`, `@sizeOf(XTlb)`, `@offsetOf(XTlb, "gen")`)

In the CLIF `entry(ctx_ptr: i64, entry_jl: i64)` block:
1. Pre-create per-member CLIF blocks:
   - `member_body[m](cur_jl: i64 [, checked_mask: i32])` — unchecked entry (used by `entry` and after checks pass).
   - `checked_entry[m](cur_jl: i64, prev_cur: i64 [, checked_mask: i32])` — intra-region target for `toMember(t)`.
2. Load `idx = uload32(ctx_ptr + CTX_CUR_ENTRY_OFF)`.
3. If `!ro_sealed`: compute `init_mask = 1i32 << idx` (the entered member was already validated and charged by `run`).
4. Emit CLIF `JumpTable` with `n_members` entries pointing to `member_body[0..n_members]`
   (default target: trap/bailout block returning `(entry_jl << 8) | 66` if `idx >= n_members`),
   and dispatch via `br_table idx, jt`, passing `(entry_jl [, init_mask])`.
   - When `n_members == 1`, elide `br_table` and `jump member_body[0]`.

## 3. Intra-Region `toMember` Transition Semantics

At compile time, the host builds a map `start_pc -> member_idx` (`0..n_members-1`).
For any direct target `pc` in `TermGoto`, `TermCond` (taken or fallthrough `end_pc`),
`SideExit`, or implicit fallthrough:
- If `pc == member[t].start_pc`: emit `toMember(m -> t)`.
- Otherwise: emit an out-of-region exit.

### 3.1 Self-Loop (`t == m`)
Matches `jitcore.toMember` self-edge: no `mb.op` / `tgen` recheck (same member).
1. Poll `*irqp != 0` (when `irqp_ptr != null`).
2. Unless `no_budget`: check `cur_jl <u member[m].n_insn`.
3. If either triggers: store `st.cur = -(m + 1)`, store `x[32] = member[m].start_pc`,
   return `(cur_jl << 8) | 66` (`CODE_DONE_STOP`).
4. Unless `no_budget`: `next_jl = cur_jl - member[m].n_insn`.
5. `jump member_body[m](next_jl [, checked_mask])`.

### 3.2 Cross-Member (`t != m`)
Jump from `member_body[m]` to `checked_entry[t](cur_jl, -(m + 1) [, checked_mask])`:
1. **Interrupt & budget check**: poll `*irqp != 0` and (unless `no_budget`)
   `cur_jl <u member[t].n_insn`. On stop: store `*cur_ptr = prev_cur`,
   `x[32] = member[t].start_pc`, return `(cur_jl << 8) | 66` (`CODE_DONE_STOP`).
2. **Staleness check (`ro_sealed` vs `!ro_sealed`)**:
   - If `ro_sealed` (header bit 5): **omitted completely** (`CAP_RO_ZERO_SMC` guarantees
     host write-protects `.text` and invalidates the slot on any `mprotect`/SMC).
   - If `!ro_sealed`: if `(checked_mask & (1 << t)) == 0`:
     - Load `mb_op = *(u32*)(cpu_ptr + member[t].block_off + block_op_off)` and check `mb_op != member[t].expected_op`.
     - Load `tgen = *(u64*)(cpu_ptr + member[t].block_off + block_tgen_off)`.
     - Compute `xset = (member[t].start_pc >> 12) & (xtlb_sets - 1)` and load both ways:
       `g0 = *(u64*)(cpu_ptr + tlb_x_off + (2 * xset) * sizeof_xtlb + xtlb_gen_off)` and
       `g1 = *(u64*)(cpu_ptr + tlb_x_off + (2 * xset + 1) * sizeof_xtlb + xtlb_gen_off)`.
     - Both checks are required (`(mb_op != expected_op) || (tgen != g0 && tgen != g1)`): fine-grained SMC sets `Block.tgen = no_tgen` (`u64::MAX`) without modifying `Block.op`, while tenured eviction/re-decode changes `Block.op`.
     - If stale: store `*cur_ptr = prev_cur` (`-(m + 1)`), store `x[32] = member[t].start_pc`,
       return `(cur_jl << 8) | 66` (`CODE_DONE_STOP`; `tier.zig` skips `xfer` fast-hit, applies zero refund since `t` was not charged, and runs `cpu.lookupIn` to revalidate/re-decode `member[t]`).
     - Set `checked_mask |= (1 << t)`.
   - Note on cross-region chaining: non-`ro_sealed` targets must chain through `cpu.priv.jit.xfer` (invalidated by `dropXferPc`/`clearXfer` on SMC/TLB flush), NOT direct `TailLink` bypasses that only clear on `kw_host_jit_free`.
3. **Budget decrement**: unless `no_budget`, `next_jl = cur_jl - member[t].n_insn`.
4. **Enter target**: `jump member_body[t](next_jl [, checked_mask])`.

### 3.3 `st.cur` Update Discipline
Never write `st.cur` on hot intra-region hops. On every **region exit** from
`member_body[m]` (hand-back `0..63`, `CODE_DONE = 64`, `CODE_DONE_SIDE = 65`,
`CODE_SYSCALL = 67`), store the tagged negative index `-(m as i64 + 1)` (bit 63 = 1)
to `*ctx.cur_ptr`. `jitcore.lastBlock(cpu)` decodes `-(m + 1)` directly via
`pool(cpu)[cur_slot & cur_slot_mask].members[m]`.

## 4. Region Side-Exit (`code_done_side = 65`)

Matches `jitcore.regionSide(rg, pc, k, b)` for `SideExit` at op index `k` (`wi.aux`)
of member `m` targeting `pc = imms[wi.aux16]`:
1. Flush any deferred cold `set_x` and pack live `NZCV` (if `wi.b != NO_VAL`).
2. **Refund unexecuted instructions**: compute `refund = member[m].n_insn - (k + 1)`.
   Unless `no_budget`, if `refund > 0`: `jl_adj = cur_jl + refund` (else `cur_jl`).
3. **Dispatch**:
   - If `pc == member[t].start_pc` (in-region): transition via `toMember(m -> t)` with `jl_adj`.
   - If out-of-region:
     - If `n_members == 1`: single-block v1 compatibility may return `(cur_jl << 8) | (128 + k)` (`CODE_SIDE + k`, `run` refunds).
     - If `n_members > 1` (region): store `*cur_ptr = -(m + 1)`, store `x[32] = pc`,
       and return `(jl_adj << 8) | 65` (`CODE_DONE_SIDE`; `run` refunds nothing).

## 5. Security Verifier Invariants (Multi-Block CFG)

In addition to all v1 per-instruction invariants (`docs/ir-wire-v1.md`), `decode_and_verify_v2`
must reject the stream before CLIF construction if any check fails:
1. **Header bounds**: `magic != "KWIR"`, `version != 2`, `reserved != 0`, unknown `flags` bits,
   `n_members == 0 || n_members > 32`, or truncated buffer.
2. **Total size & stream contiguity**: for every member `m`, `n_inst <= 512`, `n_imm <= 160`,
   `n_insn >= 1`, `stream_off == running_cursor` (strictly monotonic, zero overlap/gaps),
   `total_inst <= 4096` (bounds CLIF compile time and memory), and `bytes.len() >= final_cursor`.
3. **Unique member PCs**: all `member[m].start_pc` are pairwise distinct (unambiguous CFG resolution).
4. **Member-scoped SSA**: every operand `Val != NO_VAL` satisfies `Val < inst_index` within its
   own member `m` (zero cross-member SSA value references; cross-member state flows exclusively
   through architectural `regs.x`/`v`/`nzcv` in `x_ptr`).
5. **Valid side-exit & hand-back indices**: for every `SideExit` in member `m`,
   `wi.aux < 64` and `(wi.aux as u16) < member[m].n_insn` (guarantees `n_insn - (k + 1) >= 0`,
   preventing unsigned underflow / budget inflation); for `partial_handback`, `handback_op < 64`.
6. **Sandbox pointer bounds**: when `!ro_sealed`, every `member[m].block_off` is 8-byte aligned
   and `block_off + sizeof(Block) <= cpu_len` (verified before emitting any `cpu_ptr` load).
   When `has_mem`, `is_hw_mmu` must be set and `hw_perm_off != 0`.
7. **Non-trapping CFG**: `entry` `br_table` bounds-guards `cur_entry` (`>= n_members` returns
   `CODE_DONE_STOP`); every back-edge (self-loop or cross-member) passes through a poll/budget
   check so infinite guest loops remain cooperatively preemptible.
