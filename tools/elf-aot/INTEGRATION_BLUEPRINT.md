# Production Integration Blueprint: Whole-ELF AArch64 AOT v2 (`kwemu` + `nanocell-os`)

This blueprint specifies the production **Whole-ELF Function AOT v2** architecture and runtime contract bridging `kwemu/tools/elf-aot/` (`elf.mjs`, `a64_decode.mjs`, `cfg_analyze.mjs`, `wasm_emit.mjs`, `pack.mjs`) with `nanocell-os` (`crates/nanocell-os/src/wasm_os/aot_pack.rs`, `jit.rs`, `mem_pressure.rs`) and `kwemu-wasmtime` (`host/wasmtime/src/super_aot.rs`, `hw_mmu.rs`) on **100% stock `crates.io` `wasmtime = "52.0.1"`** (zero Wasmtime fork), targeting full real-world Linux AArch64 PIE/`ET_DYN` executables and shared libraries (`sqlite3`, `libsqlite3.so`, `busybox`, `python3`, `quickjs`).

---

## 1. End-to-End Whole-ELF AOT v2 Pipeline

```
AArch64 ELF64 (ET_EXEC or PIE/ET_DYN: /usr/bin/sqlite3, libsqlite3.so, busybox, python3, quickjs)
   │
   ▼  [Offline Distro Image Pre-Packing: `kwemu/tools/elf-aot/pack.mjs`]
1. Identity & Segments (`elf.mjs` + `pack.mjs`):
   - Extract `NT_GNU_BUILD_ID` from `PT_NOTE` (deterministic SHA-256 fallback over sorted
     executable `PT_LOAD` (`PF_X`) segments when stripped).
   - Detect `is_pie = (e_type == ET_DYN)`, `load_vaddr` (min `PT_LOAD` `p_vaddr`),
     `entry_vaddr` (`e_entry`), and immutable RO `.text` segments (`PF_X && !PF_W`).
   - Discover functions via `.symtab`/`.dynsym` (`STT_FUNC`) + `.eh_frame` DWARF FDEs + `BL` targets.
2. Whole-Function Analysis (`a64_decode.mjs` + `cfg_analyze.mjs`):
   - Multi-BB CFG, cross-BB NZCV liveness & compare fusion, loop-invariant `hw_perm[]` hoisting,
     and prologue `[sp, #imm]` stack-frame check hoisting (`sp_hoisted`).
   - AArch64 switch jump-table recovery (`.rodata`/`.text` tables feeding `BR xDst`) -> native `br_table`.
   - Per-PC bailout lowering for `SVC` and rare unlifted ops (no whole-function rejection!).
3. Wasm 3.0 Emission (`wasm_emit.mjs`, `abiVersion: 2`):
   - Multi-memory (`env.memory` mem 0 + optional `env.guest_va` mem 1 for `CAP_HW_MMU=1`).
   - Exported runtime globals: `$g_seg_valid: (mut i32)` (init `1`) + `$g_elf_base: (mut i64)` (init `0`).
   - Multi-Value `BL`/`RET` Register-Passing ABI:
       `(x0..x7, sp, regs_ptr, perm_base) -> (val_or_pc: i64, status: i32)`
     (and context-pointer ABI `(regs_ptr, perm_base) -> (val_or_pc: i64, status: i32)`).
   - Internal `funcref` table + fast binary-search `$lookup_pc` for in-Wasm `BLR` (`call_indirect`)
     and indirect tail-`BR` (`return_call_indirect`), with mid-function host helpers for unlifted
     targets / `SVC` / rare ops.
4. Optimization & Packaging:
   - `wasm-opt -O3 --enable-simd --enable-relaxed-simd --enable-multimemory --enable-tail-call`
   - `wasm-tools validate --features all`
   - Emit `pack-<build_id>.wasm` + `pack-<build_id>.manifest.json` (`schema_version = 2`).
   │
   ▼  [Runtime: `nanocell-os/src/wasm_os/aot_pack.rs` (`BuildIdAotRegistry`)]
5. Stock Wasmtime 52.0.1 `Engine::precompile_module` -> `pack-<build_id>-<compat_tag>.kw-aot.cwasm`
   + cryptographic `.kw-aot.meta.json` (`0o600`, `O_NOFOLLOW`, zero-TOCTOU SHA-256 verification,
   automatic self-healing from verified sibling `.wasm` or clean fallback to `kwemu`).
6. Instantiate ONCE per VM/process mapping via `LoadedAotPack::instantiate_with_bindings`:
   - Bind `env.memory`, optional `env.guest_va`, optional `env.table`, and optional v2 host helpers.
   - Set `$g_elf_base = mmap_load_bias` (PIE/`ET_DYN` relocation) and `$g_seg_valid = 1`.
   - Pre-resolve every entry in `func_table` into an `O(1)` `FxHashMap<u64, PreResolvedFunc>`
     keyed by `pc_offset = guest_va - elf_base - pc_base` (0 string formatting or export scans!).
7. Under container memory pressure (`256/512 MiB`), `MemoryPressureCoordinator` (`STAGE_HOST_CACHES`)
   invokes `BuildIdAotRegistry::evict_unused_packs(budget_bytes)` to shed cold `.kw-aot.cwasm` packs.
```

---

## 2. Manifest Schema v2 (`pack-<build_id>.manifest.json`)

`aot_pack.rs` accepts **both `schema_version = 1`** (legacy v1 manifests with `"functions"` / `"byte_len"` / `"elf_entry"`) **and `schema_version = 2`** (Whole-ELF AOT v2 manifests):

```json
{
  "schema_version": 2,
  "build_id": "<lowercase-hex-8..128>",
  "build_id_source": "gnu_build_id | pt_load_exec_sha256",
  "elf_name": "libsqlite3.so",
  "is_pie": true,
  "load_vaddr": 0,
  "pc_base": 0,
  "entry_vaddr": 4608,
  "elf_entry": 4608,
  "abi_mode": "whole-elf-v2",
  "reg_abi": true,
  "witness_global": "g_seg_valid",
  "elf_base_global": "g_elf_base",
  "wasm_file": "pack-<build_id>.wasm",
  "wasm_sha256": "<64-char-lowercase-hex>",
  "wasm_bytes": 123456,
  "raw_wasm_bytes": 165432,
  "wasm_opt_level": "O3",
  "math_imports": ["cos", "sin"],
  "ro_text_ranges": [
    { "vaddr": 0, "offset": 0, "filesz": 983040, "memsz": 983040, "sha256": "..." }
  ],
  "stats": {
    "total_elf_functions": 1584,
    "ro_text_functions": 1584,
    "lifted_functions": 1540,
    "skipped_functions": 44,
    "lifted_insns": 248000,
    "hoisted_loops": 112,
    "hoisted_loop_mem_ops": 418,
    "dead_nzcv_bits_pct": 74.2,
    "br_table_count": 37,
    "native_calls": 4892,
    "sp_hoisted_functions": 1120,
    "sp_hoisted_ops": 19450,
    "bailout_sites": 86
  },
  "func_table": [
    {
      "pc_offset": 4608,
      "guest_va": 4608,
      "size": 1480,
      "byte_len": 1480,
      "export_name": "sqlite3VdbeExec",
      "symbol_name": "sqlite3VdbeExec",
      "discovery_source": "dynsym",
      "entry_regs_mask": 255,
      "uses_fp_regs": true,
      "uses_vec_regs": false,
      "touches_sp": true,
      "insn_count": 370,
      "loop_count": 4,
      "hoisted_loop_mem_ops": 12,
      "has_br_table": true,
      "br_table_count": 1,
      "native_calls": 29,
      "sp_hoisted": true,
      "sp_hoisted_ops": 64,
      "bailout_sites": 3,
      "has_bailout": true
    }
  ]
}
```

### Schema Invariants
- **`func_table` strictly sorted ascending by `pc_offset`** in `schema_version = 2` (enforced by `AotPackManifest::validate()`).
- **Zero-collision v1/v2 compatibility**: `AotPackManifest` accepts `"func_table"` (canonical v2) and `"functions"` (v1 alias), `"entry_vaddr"` and `"elf_entry"`, and per-entry `"size"` and `"byte_len"` simultaneously without duplicate-key deserialization errors.
- **Path-traversal safety**: `build_id` is strictly validated as `8..=128` lowercase hex chars (`[0-9a-f]`), and `wasm_file` must be a single path component.

---

## 3. Exact v2 Runtime ABI Contract

### 3.1 Runtime PIE / `ET_DYN` Relocation (`$g_elf_base`)
- Static `ET_EXEC` binaries bind `elf_base = 0`.
- PIE executables (`/usr/bin/sqlite3`, `/bin/busybox`, `/usr/bin/python3`) and shared libraries (`libsqlite3.so`) are loaded by the Linux kernel at an ASLR `mmap` load bias `elf_base = runtime_load_vaddr - elf_load_vaddr`.
- At `LoadedAotPack::instantiate_with_bindings`, `nanocell-os` writes `elf_base` into the exported mutable `i64` global **`$g_elf_base`** once per process mapping (refusing to instantiate a relocated PIE pack if `$g_elf_base` is missing!).
- Inside lifted Wasm code, `$g_elf_base` is added to:
  - `ADRP` / `ADR` / PC-relative literal pool addresses
  - Jump-table base addresses when materializing indirect targets
  - Saved link register `x30 = return_pc + $g_elf_base` across `BLR` / unlifted `BL`
  - Every bailout `pc` written to `kw_regs.pc` and returned to `kwemu`
- **O(1) PC Dispatch**: `AotPackInstance::lookup_pc(guest_va)` computes:
  ```
  pc_offset = guest_va.checked_sub(elf_base)?.checked_sub(pc_base)?
  ```
  and indexes directly into the instantiation-time pre-resolved `FxHashMap<u64, PreResolvedFunc>` (`~2 ns`, zero string formatting, zero Wasm export table scans, zero heap allocations).

### 3.2 SMC & `mprotect(PROT_WRITE)` / `munmap` Witness (`$g_seg_valid`)
- Every v2 module exports **`$g_seg_valid: (mut i32)`** initialized to `1`.
- Checked at function entry (and **zero** checks needed inside internal `BL` trees while executing inside immutable `PF_X && !PF_W` RO `.text`). If `$g_seg_valid == 0`, the function immediately returns `(entry_pc + $g_elf_base, AOT_STATUS_SMC_INVALIDATED)` (or traps in legacy v1 packs, which `AotPackInstance` classifies as `AotExecResult::SmcInvalidated`).
- **Per-Process Hook (`AotPackInstance::invalidate_va_range`)**: On `mprotect(PROT_WRITE)` or `munmap(va_start, len)`, checks overlap against relocated `[elf_base + r.vaddr, elf_base + r.vaddr + r.memsz)`. On overlap, atomically sets `$g_seg_valid = 0` in that process's `Store` and marks `instance_invalidated = true` without disturbing unrelated processes mapped from the same PIE `.so` at different ASLR bases.
- **Registry-Wide Broadcast (`BuildIdAotRegistry::invalidate_ro_segment_in_store`)**: Also bumps the shared `LoadedAotPack::invalidation_epoch` (`AtomicU64`), so all peer VMs sharing the pack clear their `$g_seg_valid` on their next `sync_witness` / `is_valid_fast` check.

### 3.3 `br_table` Switch Recovery & `[sp]` Frame Hoisting
- **`BR` Jump Tables -> Native Wasm `br_table`**: `cfg_analyze.mjs` recovers Clang/GCC/Zig AArch64 switch patterns (`CMP wIdx, #N; B.HI default; ADRP+ADD table; LDR{B,H,W,SB,SH,SW}; ADD dst, base, off; BR dst`) from immutable `.rodata`/`.text` bytes, folds all target BBs into the function CFG, and emits a single bounds-checked Wasm `br_table` (eliminating `chainOut` region exits in `sqlite3VdbeExec` and `JS_CallInternal`).
- **`[sp, #imm]` Frame Hoisting**: When a function establishes a fixed stack frame at prologue (`sub sp, sp, #frame` / `stp x29, x30, [sp, #-frame]!`), `wasm_emit.mjs` performs a single preheader `hw_perm[]` check covering `[sp .. sp + frame]` at entry and emits unchecked `env.guest_va` loads/stores for all in-frame `[sp, #imm]` accesses (`0` per-access permission checks inside the function body!).
- **Loop-Invariant `hw_perm[]` Hoisting**: Counted loops still emit dual fast/slow bodies (preheader `hw_perm[]` range check -> unchecked fast loop, exact checked slow loop preserving precise faulting `pc` for CoW / demand paging / `SIGSEGV`).

### 3.4 Multi-Value `BL`/`RET`, In-Wasm `BLR` & Mid-Function Re-Entry Helpers
- **Primary v2 Signatures** (Wasmtime `Config::wasm_multi_value(true)` + `wasm_tail_call(true)`):
  - **RegABI** (`whole-fn-abi` / `whole-fn-hoist` / `whole-elf-v2`):
    `(x0..x7: i64, sp: i64, regs_ptr: i32, perm_base: i32) -> (val_or_pc: i64, status: i32)`
  - **MemABI** (`whole-fn` / `bb-emu`):
    `(regs_ptr: i32, perm_base: i32) -> (val_or_pc: i64, status: i32)`
  - Direct `BL` -> native Wasm `call` (Apple M5 / x86-64 hardware RAS); direct `RET` -> native Wasm `return`; direct tail-`B` -> `return_call`.
  - Lifted indirect `BLR` / tail-`BR` -> in-Wasm `$lookup_pc(pc_offset)` binary search into an internal `funcref` table + `call_indirect` / `return_call_indirect` (100% inside Wasm!).
- **Mid-Function Re-Entry Host Helpers (`hostHelpers: true`, default in v2)** — all imported under `"env"` with signature `(param i64 i32 i32) (result i32)`:
  1. `env.dispatch_call(target_pc: i64, regs_ptr: i32, perm_base: i32) -> i32`: invoked only when in-Wasm `BLR`/`BR` lookup misses (e.g. vDSO, JIT page, external `.so` PLT) or on an unlifted `BL`/`B` target (`kw_regs` already has live regs + `x30 = return_pc + $g_elf_base`). Returning `0` reloads registers and **resumes in-place at `pc + 4` inside Wasm**; non-zero unwinds `(kw_regs.pc, status)`.
  2. `env.handle_svc(pc: i64, regs_ptr: i32, perm_base: i32) -> i32`: invoked on `SVC #imm` (`kw_regs` flushed with `pc = svc_pc + $g_elf_base`). Returning `0` reloads `x0`/`x1` and **resumes at `pc + 4` inside Wasm**; non-zero unwinds (e.g. `exit_group`, signal stop).
  3. `env.step_fallback(pc: i64, regs_ptr: i32, perm_base: i32) -> i32`: invoked on any rare unlifted AArch64 instruction (`kw_regs` flushed with `nzcv` + `pc`). Returning `0` reloads and resumes at `pc + 4`; non-zero unwinds.
  - Callers that prefer pure outer-loop `kwemu` handling can bind `AotPackBindings::with_bailout_host_stubs(&mut store)` in one line so all 3 helpers immediately return their corresponding `AOT_STATUS_BAILOUT_*` status code.

### 3.5 Exact Bailout ABI & `AotExecResult` Contract
| Wire `status` (`i32`) | Constant (`aot_pack.rs` / `wasm_emit.mjs`) | `AotExecResult` Variant | `val_or_pc` (`i64`) Meaning |
| --- | --- | --- | --- |
| `0` | `AOT_STATUS_RETURNED` / `BAILOUT_OK` | `Returned(x0)` | Guest `x0` (`x1` & `v0..v3` synced to `kw_regs`) |
| `1` | `AOT_STATUS_BAILOUT_SVC` / `BAILOUT_SVC` | `Bailout { pc, reason: Svc }` | Relocated `pc` of `SVC` insn (`kw_regs` flushed) |
| `2` | `AOT_STATUS_BAILOUT_UNLIFTED_INSN` / `BAILOUT_UNLIFTED` | `Bailout { pc, reason: UnliftedInsn }` | Relocated `pc` of rare unlifted insn |
| `3` | `AOT_STATUS_BAILOUT_INDIRECT_BRANCH` / `BAILOUT_INDIRECT` | `Bailout { pc, reason: IndirectBranch }` | Target VA (`x30` set to `ret_pc + $g_elf_base`) |
| `4` | `AOT_STATUS_BAILOUT_PAGE_FAULT` / `BAILOUT_FAULT` | `Bailout { pc, reason: PageFault }` | Relocated `pc` of faulting load/store |
| `5` | `AOT_STATUS_BAILOUT_EPOCH_INTERRUPT` / `BAILOUT_EPOCH` | `Bailout { pc, reason: EpochInterrupt }` | Relocated `pc` on Wasmtime `Trap::Interrupt` |
| `6` | `AOT_STATUS_SMC_INVALIDATED` / `BAILOUT_SMC` | `SmcInvalidated` | `$g_seg_valid == 0` -> fall back to `kwemu` JIT |
| `7` | `AOT_STATUS_BAILOUT_SYSTEM_OP` | `Bailout { pc, reason: SystemOp }` | Relocated `pc` of privileged/system op |

- **Single-`i64` Tagged Bailout Codec (fallback when Multi-Value is disabled)**:
  Bit 63 (`AOT_BAILOUT_BIT = 1 << 63`) distinguishes bailouts from normal 48-bit user-space return values: `AOT_BAILOUT_BIT | ((status & 0xf) << 59) | (pc & ((1 << 48) - 1))`. `AotExecResult::from_tagged_i64` decodes both tagged returns and plain `pc | (1 << 63)` sentinels cleanly.
- **`struct kw_regs` Offsets in `env.memory` (ABI 9 exact match)**:
  - `x[0..30]`: `0..247` (`KW_REGS_X_OFF = 0`)
  - `sp`: `248` (`KW_REGS_SP_OFF`)
  - `pc`: `256` (`KW_REGS_PC_OFF`)
  - `nzcv`: `264` (`KW_REGS_NZCV_OFF`, `u32`, bits `31..28 = N,Z,C,V`)
  - `fpcr`: `268` (`KW_REGS_FPCR_OFF`, `u32`)
  - `fpsr`: `272` (`KW_REGS_FPSR_OFF`, `u32`)
  - `tpidr_el0`: `280` (`KW_REGS_TPIDR_OFF`, `u64`)
  - `v[0..31]`: `288` (`KW_REGS_V_OFF`, 16 bytes each)
- **Asynchronous Signals / IRQs (`Config::epoch_interruption`)**:
  Wasmtime Cranelift hoists epoch loads out of tight loops (1 compare+branch per backedge). When `store.epoch_deadline_callback` fires `Trap::Interrupt`, `AotPackInstance::call_v2_at_pc` translates it cleanly into `AotExecResult::Bailout { pc, reason: BailoutReason::EpochInterrupt }`.

---

## 4. Container Memory-Pressure Integration (`256 / 512 MiB` LRU Shedding)

`BuildIdAotRegistry` tracks per-pack `.kw-aot.cwasm` byte footprints and monotonic LRU access ticks:
- **`BuildIdAotRegistry::evict_unused_packs(budget_bytes) -> EvictionReport`**:
  Evicts coldest unused packs (`Arc::strong_count == 1`, never disturbing active VM `AotPackInstance` handles) until retained `.kw-aot.cwasm` bytes `<= budget_bytes`. Evicted packs stay indexed on disk and reload transparently on next `resolve()` / `load_pack()`.
- **`MemoryShedder` Implementation (`STAGE_HOST_CACHES`)**:
  `BuildIdAotRegistry` directly implements `nanocell_os::wasm_os::mem_pressure::MemoryShedder` at `STAGE_HOST_CACHES` (Stage 2), so `MemoryPressureCoordinator::register_shedder(Arc::clone(&registry))` automatically trims cold AOT packs under `Soft`/`Hard`/`Critical` container pressure alongside `GlobalJitModuleCache` and `SqliteCowDisk`.

---

## 5. Offline Distro Image Pre-Packing Workflow (Alpine & Debian)

When building Alpine or Debian rootfs EROFS images (`unkernel/kernel/build.sh distro`), pre-pack hot PIE binaries and shared libraries offline so first-boot execution runs at near-native AOT speed with **zero runtime lifting latency**:

### 5.1 Recommended Target Binaries & DSOs
| Distro | High-Value Targets (`ET_DYN` PIE / `.so`) |
| --- | --- |
| **Alpine** | `/bin/busybox`, `/usr/bin/sqlite3`, `/usr/lib/libsqlite3.so.0`, `/usr/bin/python3`, `/usr/lib/libpython3.*.so.*`, `/usr/bin/qjs`, `/lib/ld-musl-aarch64.so.1` |
| **Debian** | `/usr/bin/sqlite3`, `/usr/lib/aarch64-linux-gnu/libsqlite3.so.0`, `/usr/bin/python3`, `/usr/bin/dash`, `/usr/bin/coreutils`, `/usr/bin/jq` |

### 5.2 Offline Pre-Pack Command
```sh
# 1. Extract target ELF binaries from the distro rootfs staging directory and pack into `aot-packs/`:
node kwemu/tools/elf-aot/pack.mjs \
  --out "$CACHE_DIR/aot-packs" \
  --mode whole-elf-v2 \
  "$ROOTFS/usr/bin/sqlite3" \
  "$ROOTFS/usr/lib/libsqlite3.so.0" \
  "$ROOTFS/bin/busybox"

# Outputs per ELF (indexed strictly by NT_GNU_BUILD_ID or PF_X PT_LOAD SHA-256):
#   $CACHE_DIR/aot-packs/pack-<build_id>.wasm
#   $CACHE_DIR/aot-packs/pack-<build_id>.manifest.json   (schema_version = 2)

# 2. Point nanocell-os at the pack directory (or place under `<cache_root>/aot-packs/`):
export NANOCELL_AOT_PACK_DIR="$CACHE_DIR/aot-packs"
```

### 5.3 First-Use Precompilation & Security Guarantees
1. On startup, `nanocell-os` (`jit.rs::configure_aot_pack_registry`) checks `NANOCELL_AOT_PACK_DIR` or `<cache_root>/aot-packs/` with a single `is_dir()` stat (0 ms overhead when absent) and calls `BuildIdAotRegistry::index_dir(&engine)`.
2. On first resolution of a Build-ID for `(host_arch, host_os, engine_compat_tag)`, `BuildIdAotRegistry` verifies `pack-<build_id>.wasm` SHA-256 against `manifest.wasm_sha256`, precompiles with stock Wasmtime 52.0.1 `Engine::precompile_module`, and atomically writes (`0o600`, temp-file + `sync_all` + `rename`) `pack-<build_id>-<compat_tag>.kw-aot.cwasm` + `pack-<build_id>-<compat_tag>.kw-aot.meta.json`.
3. Every subsequent load opens files with `O_NOFOLLOW`, validates regular-file ownership/permissions (`uid == euid`, mode `& 0o077 == 0` on Unix), verifies byte length + SHA-256 in memory before `Module::deserialize` (zero TOCTOU window), and auto-heals corrupt `.cwasm` files from the verified sibling `.wasm` (or cleanly evicts to `kwemu` JIT).

---

## 6. Minimal Hook Plan in `kwemu` + `nanocell-os`

1. **`execve` / `mmap(PROT_EXEC)` ELF Identity Hook**: Extract `ElfBuildId` (`extract_elf_build_id`) from mapped ELF headers (or kernel ELF loader note), look up `(build_id, engine_compat_tag)` in `BuildIdAotRegistry::load_pack`, and instantiate once per process mapping with `AotPackBindings::new(mem0).with_guest_va(mem1).with_elf_base(load_bias)`.
2. **Hot Dispatch Entry (`kw_host_jit_compile` / `kw_run`)**: Before invoking `kwemu`'s dynamic region compiler on `guest_va`, probe `inst.lookup_pc(guest_va)` (`O(1)` `FxHashMap`, ~2 ns). On hit, enter `inst.call_v2_at_pc(...)` directly and match `AotExecResult`:
   - `Returned(x0)` -> commit `x0`, continue at guest `x30`.
   - `Bailout { pc, reason }` -> hand `pc` to `kwemu` for single-step / syscall / fault / indirect target, then re-enter `inst` on the next lifted function entry.
   - `SmcInvalidated` -> seamlessly fall back to `kwemu`'s dynamic JIT.
3. **MMU Invalidation Hook (`hw_mmu.rs` `MMU_OP_PROTECT` / `MMU_OP_UNMAP`)**: Call `inst.invalidate_va_range(&mut store, va, len)` (for per-process `munmap`/`mprotect(PROT_WRITE)`) or `registry.invalidate_ro_segment_in_store(&mut inst, &mut store, va, len)` (for cross-VM SMC broadcast), atomically clearing `$g_seg_valid = 0`.
4. **Memory Pressure Hook (`mem_pressure.rs`)**: Register `Arc<BuildIdAotRegistry>` as a Stage-2 `MemoryShedder` on `MemoryPressureCoordinator`.
