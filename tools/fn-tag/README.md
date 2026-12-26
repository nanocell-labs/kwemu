# `"kwemu.fn"` Function-Tagging Spec, Online `FnTracker` & Tiered Budgets

`src/emu/fn_tag.zig` is the standalone, zero-allocation, freestanding-Wasm Zig
module that bridges kwemu's block/region emitter (`src/emu/jitcore.zig`) and
nanocell-os's fragment-to-function reassembly engine (`super_jit.rs` /
`super_aot.rs`).

## 1. `"kwemu.fn"` Wasm Custom Section Wire Format (v1)

The section is appended **after** the Wasm Code section (right next to
`"kwemu.ro"`), so it never shifts code-section offsets, `op_patch` offsets, or
`metadata.code.branch_hint` offsets, and standard Wasm engines ignore it at
zero runtime cost.

### Wasm Custom Section Framing

| Offset | Field | Encoding |
| --- | --- | --- |
| `0` | Section ID | `0x00` (Custom Section) |
| `1..` | `section_size` | `uleb128(1 + 8 + payload_len)` |
| `..` | `name_len` | `0x08` (`uleb128(8)`) |
| `..` | `name` | `"kwemu.fn"` (8 ASCII bytes) |
| `..` | `payload` | `32 + 8 * (n_members + n_internal_exits)` bytes |

### Payload Layout (Little-Endian)

| Offset | Size | Field | Description |
| --- | --- | --- | --- |
| `0` | 4 | `magic` | `"KWFN"` (`[4]u8`) |
| `4` | 1 | `version` | `1` (`u8`) |
| `5` | 1 | `flags` | Bitmask (`u8`, see table below) |
| `6` | 2 | `reserved` | `0` (`u16`, little-endian) |
| `8` | 8 | `fn_entry_pc` | Owning guest function entry PC (`u64`); all fragments of the same function share this value |
| `16` | 8 | `entry_pc` | Entry PC of this compiled block/region (`u64`) |
| `24` | 4 | `insn_count` | Total guest instructions covered by this module (`u32`) |
| `28` | 2 | `n_members` | Count of member block PCs (`u16`, `<= 64`) |
| `30` | 2 | `n_internal_exits` | Count of intra-function exit PCs outside `member_pcs` (`u16`, `<= 64`) |
| `32` | `8 * n_members` | `member_pcs` | `[n_members]u64` (little-endian) |
| `32 + 8 * n_members` | `8 * n_internal_exits` | `internal_exit_pcs` | `[n_internal_exits]u64` (little-endian) |

### Flag Bits (`flags: u8`)

| Bit | Mask | Constant | Meaning |
| --- | --- | --- | --- |
| 0 | `0x01` | `flag_complete_fn` | Contains `fn_entry_pc` and all non-`BL`/non-`RET`/non-tail exits remain inside `member_pcs` |
| 1 | `0x02` | `flag_fragment` | Partial fragment of `fn_entry_pc`; candidate for downstream `super_jit.rs` reassembly |
| 2 | `0x04` | `flag_cold_outline` | Function exceeded tier budget; hot core is kept within budget and cold blocks are outlined |
| 3 | `0x08` | `flag_ro_sealed` | Emitted under `CAP_RO_ZERO_SMC` (RO text page, zero SMC guard overhead) |
| 4..7 | `0xF0` | reserved | `0` in v1 |

## 2. `FnTracker` Footprint & O(1) Lookup Design

`FnTracker` is strictly bounded (`@sizeOf(FnTracker) <= 32 KiB`, verified at
`comptime`) and performs zero heap allocations so it embeds directly inside
`jitcore.State` (`struct kw_cpu`, `KW_CPU_SIZE == 9 MiB`):

- **`call_targets`** (`256 sets x 4 ways = 1,024` `u64` entries, 8 KiB): O(1)
  known `BL` call targets.
- **`block_map`** (`256 sets x 4 ways = 1,024` `BlockAssoc` entries, 16 KiB):
  O(1) dynamic `block_pc -> fn_entry_pc` inheritance map.
- **`ranges`** (`384` sorted non-overlapping `FnRange` entries, 6 KiB): optional
  static ELF `.eh_frame`/`.symtab` `[start_pc, end_pc)` ranges with O(1)
  min/max fast-reject and `<= 9`-probe binary search.

Resolution priority in `resolveFnEntry(pc)`:
1. Static `.eh_frame` / `.symtab` range containing `pc` (`r.start_pc`).
2. Known `BL` call target (`pc` itself).
3. Dynamic `block_map` association (`entry.fn_entry_pc`).
4. Fallback (`pc`).

Tail calls (`B callee` where `callee` is a known function entry or in a
different `.eh_frame` range) are never re-parented to the caller and never
recorded as `internal_exit_pcs`.

## 3. Tiered Function-Size Budget Controller (`FnBudget`)

| Tier | Limit | Action When Exceeded |
| --- | --- | --- |
| `Tier0Winch` | `max_blocks = 16`, `max_wasm_bytes = 12 KiB` | `KeepFragment` (fast single-pass compile; defer merge to Tier-1) |
| `Tier1OnlineCranelift` | `max_insns = 1000`, `max_wasm_bytes = 48 KiB` (`max_fragments_per_fn = 32`) | `HotCoreColdOutline` (protects 256/512 MiB containers from `regalloc2` spikes) |
| `OfflineElfAot` | `max_insns = 4000`, `max_wasm_bytes = 128 KiB` | `HotCoreColdOutline` (splits giant dispatchers like `sqlite3VdbeExec`) |
| `InlineCallee` | `max_insns = 40` (pure leaf/small helpers only) | `RejectInline` (prevents multi-GiB Cranelift inlining blowups) |

## 4. 10-Line `jitcore.zig` Integration Hook

Add `const fn_tag = @import("fn_tag.zig");` and one field
`fn_tracker: fn_tag.FnTracker = fn_tag.FnTracker.init(),` to `jitcore.State`,
call `cpu.priv.jit.fn_tracker.noteCallTarget(target)` on `BL`, and append
`e.fnSection(rg, total_insns, exits)` immediately after `e.roSection()` in both
`emitRegion` and `emitRegionV2`:

```zig
fn fnSection(e: *Emit, rg: *const Region, total_insns: u32, exits: []const fn_tag.ExitEdge) void {
    var pcs: [max_members]u64 = undefined;
    for (0..rg.n) |m| pcs[m] = rg.block(m).pc;
    const extra: u8 = if (e.ro_sealed) fn_tag.flag_ro_sealed else 0;
    const meta = rg.cpu.priv.jit.fn_tracker.classifyAndTrackRegion(
        pcs[0],
        total_insns,
        pcs[0..rg.n],
        exits,
        extra,
    ) catch return;
    const n = fn_tag.encodeFnSection(e.buf[e.pos..buf_size], meta) catch return;
    e.pos += n;
}
```

## 5. 3-Epoch Lifecycle (`Fragment -> Reassemble -> Continuous Fn Merge`)

1. **Epoch 0 — Tag Fragments (Online Tier-0 / Early Tier-1 in `kwemu`)**:
   - `FnTracker` observes `BL` targets (plus optional `.eh_frame` ranges) and
     propagates `fn_entry_pc` across intra-function branches (`B`, `B.cond`,
     `CBZ`/`CBNZ`, `TBZ`/`TBNZ`, `BR`).
   - `jitcore.zig` appends `"kwemu.fn"` to every emitted Wasm module, marking
     closed functions `flag_complete_fn` and partial regions `flag_fragment`
     with their `internal_exit_pcs`.
2. **Epoch 1 — Reassemble by `fn_entry_pc` (Host `super_jit.rs`)**:
   - `SuperJitBuilder` parses `"kwemu.fn"` via `wasmparser::Payload::CustomSection`
     and groups fragments sharing `fn_entry_pc`.
   - Within `Tier1OnlineCranelift` (`<= 1000` insns, `<= 48 KiB`), fragments are
     stitched into **one unified Wasm function** (`loop + br_table`, shared
     locals, zero `chainOut` / `cpu.x[]` round-trip spills between fragments);
     over-budget functions split into Hot-Core + Cold-Outlined (`flag_cold_outline`).
3. **Epoch 2+ — Continuous Iterative `fn` Merge & Unified JIT+AOT**:
   - As newly hot cold-arms arrive in later epochs, `FnCoalesceRegistry`
     re-stitches the growing `fn_entry_pc` group and atomically publishes a new
     `SuperJitPack` (`generation += 1`) alongside any offline whole-ELF AOT
     modules (`seed_aot_module`) into one unified `.super.cwasm`.
