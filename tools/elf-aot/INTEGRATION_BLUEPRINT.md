# Production Integration Blueprint: Whole-Function AArch64 AOT in `kwemu` + `super_aot.rs`

This blueprint specifies how `kwemu` (`src/emu/jitcore.zig`, `src/a64/jit/`) and `kwemu-wasmtime` (`host/wasmtime/src/super_aot.rs`, `host/wasmtime/src/hw_mmu.rs`) can safely adopt **Whole-Function Rosetta-2-Style AArch64 -> Wasm AOT** on **100% stock `crates.io` `wasmtime = "52.0.1"`** while preserving 100% architectural precision (page faults, SMC, signals, syscalls, and instruction budgets).

---

## 1. End-to-End Architecture

```
AArch64 ELF (guest binary / shared lib, RO PF_X && !PF_W segment)
   │
   ▼  [Offline or Background AOT Pipeline]
1. Function Discovery (.symtab STT_FUNC + .eh_frame DWARF FDEs + BL target scan)
2. Multi-BB CFG + Cross-BB NZCV Liveness + Compare Fusion + Loop hw_perm[] Hoisting
3. Wasm 3.0 Emission (multi-memory: env.memory mem 0 + env.guest_va mem 1 + env.table)
   - Register-Passing ABI for internal BL/RET: (param x0..x7 sp regs_ptr perm_base) -> (result x0 status)
   - Native Wasm `call` / `return` / `return_call` (Apple M5 hardware RAS!)
   - Preheader hw_perm[] range check -> unchecked fast loop + exact checked fallback loop
4. Offline `wasm-opt -O3 --enable-simd --enable-relaxed-simd --enable-multimemory --enable-tail-call`
5. Stock Wasmtime 52.0.1 `Engine::precompile_module` -> `elf-aot-<sha256>.cwasm` + JSON manifest
   │
   ▼  [Runtime: super_aot.rs + kwemu CAP_HW_MMU]
6. Instantiate ONCE alongside `SuperModuleRuntime` (sharing `env.memory`, `env.guest_va`, `env.table`).
7. Register entry stubs in `kwemu`'s JIT jump table (`jt`) keyed by guest `pc`, gated by per-segment
   SMC witness global `$g_seg_valid`!
```

---

## 2. Exact Safety Invariants & Fallback Mechanics

### 2.1 Self-Modifying Code (SMC) & `mprotect(PROT_WRITE)` Safety
- **Discovery**: Only functions inside immutable ELF `PT_LOAD` segments (`PF_X && !PF_W`) are eligible for whole-function AOT.
- **Per-Segment Witness Global (`$g_seg_valid_k : (mut i32)`)**:
  - Exported by the AOT Super-Module (`init = 1` when the RO `.text` segment is mapped and verified by SHA-256 against the AOT manifest).
  - Checked at top-level JIT entry (and **zero** checks needed inside internal `BL` calls once inside an active RO-`.text` call tree, because no write to RO `.text` can occur without trapping to the kernel!).
  - **Trap-Upgrade Hook**: In `hw_mmu.rs` / `kwemu.zig`, when the guest executes `mprotect(addr, len, PROT_WRITE)` or `munmap`/`mmap(MAP_FIXED)` overlapping an AOT-backed segment `[seg_start, seg_end)`:
    1. Set `$g_seg_valid_k = 0` atomically in the `Store`.
    2. Evict all JIT table (`jt`) slots pointing into `[seg_start, seg_end)` via `SuperModuleRuntime::clear_slot`.
    3. Any currently executing AOT frame exits cleanly at its next epoch/call boundary, and subsequent execution falls back seamlessly to `kwemu`'s standard basic-block / region JIT with full per-page SMC tracking (`smc_icache.elf`, V8, QuickJS stay 100% exact).

### 2.2 Asynchronous Signals, IRQs & Instruction Budget (`Config::epoch_interruption`)
- Basic-block JIT decrements `l_jl` and calls `poll()` on every loop backedge (significant overhead in tight inner loops).
- Whole-Function AOT replaces software `l_jl` polling inside inner loops with **100% stock Wasmtime 52.0.1 `Config::epoch_interruption(true)`**:
  - Cranelift automatically hoists the epoch-pointer load out of inner loops and emits a single compare+branch (`cmp x_epoch, x_deadline; b.hs trap`) per loop backedge!
  - Configure `store.epoch_deadline_callback(|store| { ... })`:
    - When `irq_pending` is non-zero or a signal is queued, the callback sets a shared flag or returns `UpdateDeadline::Interrupt` / traps cleanly; alternatively, a cold side-exit check at function prologues/epilogues materializes `struct kw_regs` (including exact `pc`, `sp`, `x0..x30`, `v0..v31`) and returns `CODE_DONE_STOP` / `EV_INTERRUPT` to `kw_run`.
    - For exact `icount` deterministic mode (`--strict-icount`), inner loops keep a single `i64` induction-variable-scaled `icount += trip_count * loop_insns` update in the loop epilogue (**1 add per loop**, not 1 per iteration!).

### 2.3 Exact Page-Fault Recovery with Loop-Invariant `hw_perm[]` Hoisting
- Every hoisted counted loop emits **two bodies**:
  1. **Preheader Range Check**: verifies `hi32 == 0`, no 32-bit wraparound, and `hw_perm[vpn] & required_bits == required_bits` for every 4 KiB page `vpn` in `[start_va >> 12 .. (end_va - 1) >> 12]` (e.g., 4 bytes for a 16 KiB FFT array, 8 bytes for a 32 KiB SIMD buffer).
  2. **Fast Path (`$hoist_ok == 1`)**: executes raw `memory 1` (`env.guest_va`) `load`/`store` instructions with **0 `hw_perm[]` checks**! Since the preheader verified every page is mapped with the required R/W permissions and no intervening syscall/callback exists (leaf-loop restriction), a fault is **mathematically impossible** on the fast path.
  3. **Slow Path (`$hoist_ok == 0`)**: executes the checked loop body with per-access `hw_perm[]` checks that materialize `struct kw_regs` at the **exact faulting `pc`** and return `CODE_SIDE` (`KW_EV_FAULT`) to `kwemu` so the kernel can handle demand paging, copy-on-write (`D=0`), stack growth, or `SIGSEGV` identically to hardware!

### 2.4 Hybrid Interop: Direct `BL`, Indirect `BLR`, Tail Calls, & Syscalls (`SVC`)
- **Direct `BL target` (85%–98% of all calls)**:
  - If `target` is in the AOT module's function table -> native Wasm `call $fn_target` with Register-Passing ABI (`x0..x7`, `sp`, `regs_ptr`, `perm_base`) -> `(result x0, status)`.
  - Return value `status == 0` means normal `RET` (stay in native Wasm call stack on Apple M5 hardware RAS!).
  - Return value `status != 0` means the callee hit an asynchronous exit (`SVC` syscall, page fault, budget/signal interrupt, or indirect `BLR` to an unlifted JIT/vDSO address): the callee has ALREADY spilled `struct kw_regs` (with exact guest `pc` and `x30`), so callers simply unwind with `if (status != 0) return (0, status)` back to `kw_run`!
- **Indirect `BLR xN` (e.g. SQLite VFS / C++ vtables) & Unlifted Callees**:
  - Spill caller-live registers to `struct kw_regs`, write `x30 = return_pc` and `pc = xN`, call the `kwemu` re-entry trampoline (or `call_indirect` into `env.table` if `xN` resolves to another AOT function in the `pc -> table_idx` hash table!), and reload on return.
- **Callee-Saved Registers (`x19..x28`, `x29`, `d8..d15`)**:
  - Guest prologues/epilogues (`stp x19, x20, [sp, #...]`) execute directly on the guest stack in `memory 1`, preserving 100% binary compatibility with C++ exceptions (`.eh_frame` unwinder), `setjmp`/`longjmp`, and stack backtraces — while passing hot `x0..x7` + `sp` directly in Wasm params/results with **zero `struct kw_regs` memory traffic**!

---

## 3. Minimal Hook Plan in `kwemu/host/wasmtime/src/super_aot.rs`

1. Extend `SuperAotManifest` with an optional `whole_fn_entries: Vec<WholeFnEntry>` (`{ guest_va, byte_len, segment_sha256, export_idx, witness_global_idx }`).
2. Add a thin `WholeFnAdapter` wrapper export per entry (generated offline alongside the AOT module) that adapts `kwemu`'s `jitcore.zig` `(regs_ptr, cpu_ptr, ...)` region-call ABI into the Register-Passing ABI `(x0..x7, sp, regs_ptr, perm_base) -> (x0, status)` at the top-level transition from `kw_run` into the AOT call tree (paid ONCE per entry into a whole call graph, amortized over millions of internal `BL`/`RET` calls!).
3. In `jit_host.rs` (`kw_host_jit_compile`): before invoking `kwemu`'s region compiler on `pc`, check `WholeFnAotCache::lookup(segment_sha256, pc)` — on hit, bind the precompiled `.cwasm` adapter directly into the JIT `env.table` slot (`O(1)` microseconds, 0 JIT compile time!).
4. In `hw_mmu.rs` (`MMU_OP_PROTECT` / `MMU_OP_UNMAP`): if the modified VA range overlaps any active AOT segment, clear its `$g_seg_valid_k` global and evict its slots via `SuperModuleRuntime::clear_slot`.
