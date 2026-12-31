// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//! kwemu JIT tier, the ISA-neutral core (optional: `-Dkwemu-jit`, wasm64
//! builds only). The ISA's emitter (A64: src/a64/jit/emit.zig)
//! instantiates `Jit(I)` with its ISA hooks `I` (see `Jit`), as
//! kwemu.Cpu.lookupIn does for the block cache.
//!
//! Hot decoded blocks (see `Block` in kwemu.zig) are translated into small
//! wasm modules that the host compiles and installs into a slot of the
//! module's function table; `run` then enters a block through
//! `call_indirect` instead of interpreting its ops. Everything the JIT knows
//! comes from the decoded ops, so the existing block-cache rules (tgen
//! check, revalidation, SMC tracking) decide when compiled code may run.
//!
//! Host imports (wasm import module "unkernel"; only referenced when the
//! JIT is compiled in, so the default object has no such imports):
//!   kw_host_jit_caps() -> u32
//!       bit 0: JIT available; bit 1: the memory is 32-bit (memory64-lowered
//!       module: the generated code imports a 32-bit memory and wraps every
//!       address); bit 2: eager (compile on the first entry; tests);
//!       bit 3: the memory is shared (the generated code declares its
//!       import shared, with the largest maximum of its type); bit 4: the
//!       host also offers the kernel's function table as env.table, which a
//!       module may import to call kwemu functions (`Emit.callTable`).
//!       Bits 5..10: SIMD, fused multiply-add, cheap tail calls, module
//!       format v2, chaining, signed and unsigned wide multiply.
//!       Bits 11..13: relocatable (position-independent of `cpu` for AOT
//!       `.cwasm` caching), fast JIT (single-pass backend such as Winch:
//!       lower threshold, modest regions, compact locals), no branch hints
//!       (omit `metadata.code.branch_hint`).
//!       Called by kw_cpu_init (and kw_host_reset).
//!   kw_host_jit_compile(ptr, len, slot: u32, flags: u32) -> i32
//!       Compile the `len` bytes at `ptr` (a module importing env.memory,
//!       and env.table where bit 4 of the caps says so, and exporting
//!       function "f") and install "f" into table slot `slot`.
//!       0 = installed, < 0 = failed (the slot is left as it was), > 0 =
//!       installed; low bits (0..7) report a compile-cost shift (the compile
//!       threshold becomes the built-in one times 2^(cost - 1), at most
//!       2^`max_cost_shift`, `costShift`; 1 = the built-in one again), and bit
//!       8 (`compile_ret_no_inline` = 0x100) marks an externally-owned AOT /
//!       intrinsic slot that stays closed and is never inlined/absorbed as a
//!       guest member by other regions (`noteExit`/`hotGuest`/`expandRegion`).
//!       flags bit 0 (`compile_warm`): f(x, 0, irqp, jl) returns 0 at once, so
//!       the host may call it to make a lazy engine compile f inside the call.
//!   kw_host_jit_free(slot: u32)
//!       Put the slot's original function back and drop the module.
//!
//! Slots: kwemu owns `npool_max` stub functions; their table indices are the
//! slots. A stub returns "handed back at op 0", so a slot whose code is not
//! installed is harmless. The table never grows.
//!
//! Generated function: f(x, cpu, irqp, jl: i64) -> i64, where x = &regs.x
//! (x[32] is pc in struct kw_regs), irqp = cpu->irq_pending or a zero word, jl =
//! budget for extra self-loop iterations and region members (`run` has
//! already charged the first pass). It returns (jl_left << 8) | code:
//!   0..63    handed back before op k (not executed), registers written back;
//!   64..127  done: the terminator retired (or a stop), pc in x[32];
//!   128 + k  side exit taken at op k, pc in x[32].
//! Guest registers live in wasm locals (loaded on entry, written back at the
//! single exit). Loads and stores inline the data-TLB fast path (`tlbCheck`);
//! a miss (fault, straddle, store into a page holding code, ...) hands the op
//! back to the interpreter. The code depends only on pc and the raw
//! instruction bits (via the ops), never on host addresses (but its CPU's,
//! `tlbAt`) or generations, so a block that is revalidated keeps its slot.
//!
//! A module may hold a region of several blocks, also of several pages (see
//! "regions" below); the code then refers to the block it left from, which
//! it names in cpu.jit.cur (`lastBlock`), and it returns "done" instead of a
//! side exit (having refunded the rest of that block itself).

const std = @import("std");
const builtin = @import("builtin");
const options = @import("kwemu_options");
const kwemu = @import("kwemu.zig");
const core = @import("../cpu/core.zig");
const trace_prof = @import("../a64/jit/trace_prof.zig");
const fn_tag = @import("fn_tag.zig");
const Cpu = kwemu.Cpu;
const Block = kwemu.Block;

pub const enabled = options.jit and builtin.cpu.arch == .wasm64;
/// Comptime IR-only build (`-Dkwemu-jit-ir-only=true`): emits `KWIR` v1 SSA IR
/// exclusively and dead-strips the legacy Wasm bytecode emitters (`lower.emitBody`,
/// `emitRegionV2`, `optimizeFnBody`, `finalizeFnBody`, `opexec.jitFp`/`jitGeneric`).
pub const ir_only = enabled and options.jit_ir_only;
/// Footprint of `fn_tag.FnTracker` in `State` (0 when JIT is disabled or IR-only).
pub const fn_tracker_size: usize = if (enabled and !ir_only) @sizeOf(fn_tag.FnTracker) else 0;

/// Pool entries of the default `struct kw_cpu`, and the most a larger one has
/// (kwemu.zig `Layout`): kwemu owns that many table slots (stub functions).
pub const npool_default: u32 = 1024;
pub const npool_max: u32 = if (enabled)
    npool_default << @intCast(std.math.log2_int(usize, kwemu.cpu_size_max / 3) - std.math.log2_int(usize, kwemu.cpu_size / 3))
else
    0;
pub const npool_words: usize = if (enabled) (npool_max + 63) / 64 else 0;
/// 2-way set-associative transfer cache for chained inter-module exits (`chainOut`).
pub const xfer_sets = 2048;
pub const xfer_ways = 2;
pub const xfer_n = xfer_sets * xfer_ways;
/// `Xfer.info` bit packing:
/// - bits  0..19: `(target Block byte offset from cpu) >> 3` (20 bits, 8B-aligned, covers 8 MiB)
/// - bits 20..24: target member index `entry_m` (`0..31`, avoids `cur -> Block.jx.st` chase in `f0`)
/// - bits 25..31: `ninsn` (`0..127`)
/// - bits 32..47: `slot | (closed ? slot_closed_bit : 0)`
/// - bits 48..63: Wasm table index `tidx`
pub const xfer_boff_mask: u64 = 0xfffff;
pub const xfer_entry_shift: u6 = 20;
pub const xfer_entry_mask: u64 = 31;
pub const xfer_ninsn_shift: u6 = 25;
pub const xfer_ninsn_mask: u64 = 0x7f;
const xfer_log_cap = 256;
pub const Xfer = extern struct {
    pc: u64,
    info: u64,
};
/// Module emit buffer.
pub const buf_size = 32 * 1024;
/// Room for the emission state (`Jit(I).Emit`, the ISA's `EmitExt` with its
/// Flat IR and planner scratch included), which lives in the CPU rather than
/// on the kernel stack (16 KiB, no guard). In `ir_only` mode, all Wasm-only
/// planner/local/family scratch fields are zero-sized (`void`), shrinking
/// `Emit` to just `IrBuf` + header (~17.3 KiB).
pub const emit_size = if (ir_only) 18 * 1024 else 32 * 1024;
/// Largest `jl` passed in (keeps `jl << 8` in 63 bits).
pub const max_jl: u64 = (1 << 55) - 1;
/// Result codes (low 8 bits of `enter`'s result): below code_done, op k
/// was handed back; code_done up to code_side, the pass is done and `run`
/// refunds nothing; from code_side, a side exit at op code - code_side.
/// The done codes say why (only statistics look at that): the terminator
/// left (code_done), a region's side exit left (code_done_side, the region
/// already refunded the rest of its member), or a budget, interrupt or
/// member check stopped the code at a block's start (code_done_stop).
/// code_syscall is done too, but `run` does not go on: the block's last
/// instruction was a system call (A64 SVC), which retired with it, pc is
/// past it, and `run` returns the ISA's syscall event. Compiled code
/// chains only the done codes below it (`chainOut`); statistics count it
/// as a direct terminator. code_retry: nothing of the block at pc ran, and
/// `run` enters that block's own module again at once, with no interrupt
/// or epoch check (an ISA's exit to fill the TLB before a self-loop's pass,
/// A64 mem.zig `loopHead`): nobody sees the state stored there.
pub const code_done = 64;
pub const code_done_side = code_done + 1;
pub const code_done_stop = code_done + 2;
pub const code_syscall = code_done + 3;
pub const code_retry = code_done + 4;
/// Internal to enter: chainOut has charged the next block and set cur_slot.
const code_chain = code_retry + 1;
/// Internal to v2 clusters: transfer to another cluster after the shared epilogue.
const code_v2_xfer = code_chain + 1;
pub const code_side = 128;

pub const cap_available: u32 = 1;
pub const cap_mem32: u32 = 2;
pub const cap_eager: u32 = 4;
pub const cap_shared: u32 = 8;
pub const cap_table: u32 = 16;
/// The engine compiles fixed-width SIMD (v128 locals and instructions):
/// the ISA may emit them (A64: V registers in v128 locals, AdvSIMD and
/// crypto translated inline). A host sets it only after validating a module
/// with SIMD instructions (V8 on x86-64 needs SSE4.1).
pub const cap_simd: u32 = 32;
/// The engine compiles relaxed SIMD and its f32x4/f64x2 relaxed_madd and
/// relaxed_nmadd are fused (one rounding) on this machine: the ISA may emit
/// them for fused multiply-adds (A64: FMADD and FMLA fast paths). Only with
/// cap_simd. A host sets it only after checking, at start-up, operands whose
/// fused and unfused results differ (the spec allows either).
pub const cap_fma: u32 = 64;

/// The most a host's compile cost may raise the compile threshold, as a
/// shift (`costShift`): with a host that compiles 4x slower than an i7-10700K
/// in Node 24 (about 45 us per KiB of module), 2^18 beat 2^17 by 7% on
/// test/app-bench.mjs and 2^19 was worse again (2026-12-01).
pub const max_cost_shift = 1;
/// The engine's tail calls (`return_call`) are cheap (V8, SpiderMonkey; not
/// JavaScriptCore, 3-7.5 ns per hop): v2 member transfers tail-call the
/// target member; without it they call it and return its result, with a
/// depth cap (`v2_depth`).
pub const cap_tail: u32 = 128;
/// Regions use module format v2 (`emitRegionV2`): one wasm function per
/// member, registers in kw_regs at function boundaries. Without it, a
/// region is one function (a `loop` over a `br_table`).
pub const cap_v2: u32 = 256;
/// Transfers between modules bypass `run` (`Emit.chainOut`): tail-call
/// the next module or, in v1 without cap_tail, let `enter` call it.
pub const cap_chain: u32 = 512;
/// The engine compiles both WebAssembly wide multiply instructions.
pub const cap_wide_mul: u32 = 1024;
/// Position-independent modules for AOT `.cwasm` caching & cross-CPU reuse:
/// emitted Wasm never bakes `@intFromPtr(cpu)` (or `cpu.priv.lay.pool` /
/// static epoch addresses) into load/store immediates or constants.
pub const cap_relocatable: u32 = 2048;
/// Single-pass FastJIT backend (e.g. Wasmtime Winch): lowers compile
/// threshold to 1/4 of default, caps regions at `fast_jit_max_members`, and
/// keeps declared local counts compact so single-pass compilation stays fast.
pub const cap_fast_jit: u32 = 4096;
/// Omit the `metadata.code.branch_hint` custom section from emitted modules.
pub const cap_no_branch_hint: u32 = 8192;
/// The engine's `i32x4.relaxed_dot_i8x16_i7x16_add_s` (`0xfd 0x113`) computes
/// exact full signed `i8 * i8` (verified by a host runtime probe; never set
/// on Winch / `winch-compat`).
pub const cap_sdot: u32 = 16384;
/// Hardware 4 KiB-protected multi-memory guest VA aperture (`env.guest_va`,
/// memory 1, `memory32` 4 GiB, only with `cap_mem32`).
pub const cap_hw_mmu: u32 = 32768;
/// Drop software `l_jl` instruction countdown/refund/pack in compiled loops;
/// cooperative preemption relies solely on the 2-insn `I.poll()` (`*irqp`).
pub const cap_no_budget: u32 = 1 << 16; // 65536
/// Relaxed IEEE-754 fast-FP mode (opt-in `--fast-fp`; default stays ARMv8 bit-exact).
pub const cap_fast_fp: u32 = 1 << 17; // 131072
/// Immutable RO `.text` zero-SMC sealing (`pte_x && !pte_w` skips `markCode`
/// and `checkedEntry` `op`/`tgen` checks; traps & upgrades on write/`mprotect`).
pub const cap_ro_zero_smc: u32 = 1 << 18; // 262144
/// Exact 4 KiB hardware-MMU mode (`CAP_HW_MMU_EXACT`, only with `cap_hw_mmu`):
/// enables wider cross-segment/dominator spans, general-reg R+W hoist merging,
/// same-segment `is_reg` delta coalescing, and exact-mode slot tagging
/// (`page_hw_exact`) for safe mixed-page deopt.
pub const cap_hw_mmu_exact: u32 = 1 << 19; // 524288
/// Host compiles eagerly (e.g. Wasmtime/Cranelift) and never calls `f(0,0,0,0)`
/// to warm up a lazy compiler: omit the dead `if (cpu == 0)` warmup shim from
/// `func 0` and private cluster functions, and clear `compile_warm` in flags.
pub const cap_no_warm: u32 = 1 << 20; // 1048576
/// Disable incremental region growth (`findRegion` page-merge & `noteHot`
/// hot-exit growth): every region compiles once upfront via `gatherRegion`,
/// is marked `page_closed`, and omits the per-exit `hits++` / `grow_threshold`
/// growth checks from `chainOut` / `$xfer_exit`. Keeps all growth logic intact
/// for opt-in re-enablement.
pub const cap_no_grow: u32 = 1 << 21; // 2097152
/// Single guest vCPU (UP) runtime guarantee on a shared-memory SMP kernel:
/// keeps `(memory ... shared)` import and atomic loop `irqWord` polls for host
/// I/O/timer threads, while eliding guest SMP `0xfe` atomics/barriers, enabling
/// intra-block `memoSymLoad` CSE, and skipping cross-CPU `a64.epoch_ptr` polling.
pub const cap_up: u32 = 1 << 22; // 4194304
/// Host accepts Phase 2 direct `KWIR` v1 SSA IR streams (bypassing Wasm
/// stackification, bytecode rewriting, wasmparser validation, and CLIF
/// de-stackification) for eligible single-block members.
pub const cap_ir_wire: u32 = 1 << 23; // 8388608
/// Host supports Hardware Guard Page + `SIGBUS`/`SIGSEGV` Trap Table zero-check
/// `HwMmu` loads/stores (`kwemu-clif`). Requires `kwemu.zig` to maintain exact
/// hardware page protections in `memory 1` (`PROT_NONE` for unmapped/partial
/// slots, `PROT_R` for RO/!D/code-marked slots, `PROT_RW` only when every 4 KiB
/// sub-page in the host-granularity slot is contiguous, R|W|A|D, and unmarked).
pub const cap_hw_mmu_guard_page: u32 = 1 << 24; // 16777216
/// Modest region limit for `cap_fast_jit` single-pass backends.
pub const fast_jit_max_members: u32 = 15;
/// Exits that stay in compiled code (`chainOut`) cost little, so a region
/// grows along them only after 2^chain_grow_shift times as many exits as
/// along exits through `run` (each grow compiles the region again).
pub const chain_grow_shift = options.jit_chain_grow_shift;
/// v2 without tail calls: member transfers nested deeper than this leave
/// to `run` instead (a module global counts them).
pub const v2_depth = 64;
/// v2 DAG cluster coalescing limits (Cranelift-friendly coalescing to avoid
/// cross-cluster register spill/reload storms on switch/interpreter regions
/// while keeping modules under `buf_size`).
pub const v2_cluster_max: u8 = 16;
pub const v2_cluster_insns_max: u16 = 512;
/// Maximum guest instructions for an already-compiled RO-sealed callee
/// pulled into a caller's region as a guest member (`expandRegion`).
/// Supports 2-level non-recursive inlining: level-1 mid callee (`<= 28` insns)
/// calling a level-2 pure leaf (`<= 16` insns), bounded strictly by `max_guest_insns`.
const ro_leaf_max_insns: u8 = 24;
const ro_mid_max_insns: u8 = 28;
const ro_leaf2_max_insns: u8 = 16;
const max_guest_callees: usize = 6;
const max_guest_insns: u16 = 84;
/// Size-budgeted small-function Wasm batching (`max(sum(f.size))` in guest
/// instructions): functions whose own reachable CFG already reaches
/// `batch_small_insns_max` compile standalone (avoiding compile-latency stalls
/// and oversized `.cwasm` modules), whereas smaller functions batch warm
/// same-page sibling functions into one multi-function v2 module up to this
/// budget. `region_expand_insns_max` bounds single-function / switch-loop
/// CFG expansion so huge functions don't overflow `buf_size`.
pub const batch_small_insns_max: u32 = 256;
pub const region_expand_insns_max: u32 = 640;
/// v2: a cluster function's jl carries the position of the member to enter
/// (bits 55..62; `max_jl` keeps jl below them) and, from `f`, bit 63: the
/// member was validated and charged by `run` (enter it unchecked).
pub const v2_pos_shift = 55;

/// The host offers env.table (cap_table), so the ISA may translate ops into
/// calls of kwemu functions (A64: `generic` ops). Set by every CPU's
/// `askHost`; all CPUs of a kernel have the same kind of host.
pub var table_ok: bool = false;
/// The host compiles SIMD (cap_simd); set like `table_ok`.
pub var simd_ok: bool = false;
/// The host's relaxed multiply-adds are fused (cap_fma, with cap_simd); set
/// like `table_ok`.
pub var fma_ok: bool = false;
/// The host's `relaxed_dot_i8x16_i7x16_add_s` is exact full signed i8*i8 (cap_sdot, with cap_simd).
pub var sdot_ok: bool = false;
/// The host provides multi-memory hardware MMU aperture (cap_hw_mmu, with cap_mem32).
pub var hw_mmu_ok: bool = false;
/// The host provides exact 4 KiB hardware-MMU semantics (cap_hw_mmu_exact, with cap_hw_mmu).
pub var hw_mmu_exact_ok: bool = false;
/// FP guard hoisting (the ISA's `fpBegin`/`fpEntry`; A64: emit.zig): a
/// module is compiled a level lower after this many failed checks within
/// 2^fp_window_shift retired instructions (of the CPU, not of the module:
/// what bounds the time all its hand-backs take). One failure per 64K
/// instructions or fewer costs less than the level gains, and a burst (a
/// new thread, whose FPSR is clear until its first inexact result) costs
/// less than compiling again: the engine runs a new module in its slow tier
/// at first.
pub const fp_miss_limit = 256;
pub const fp_window_shift = 24;
/// A module below the level that the FP state and its blocks' caps allow is
/// compiled again at that level once the CPU's budget or an interrupt
/// stopped it this many times (`fpSample`). The kernel's slices are 200,000
/// instructions, so it ran for about 1.6M, near what a compile costs.
pub const fp_sample_limit = 8;
/// Blocks remembered with a lowered FP level or a mark (`FpCap`): sets of
/// `fp_cap_ways` by pc.
pub const fp_caps = 1024;
pub const fp_cap_ways = 4;
/// A cap holds for 2^(fp_hold_shift + 2 n) instructions, n = 0 at first and
/// one more (up to fp_backoff_max) each time the block's checks fail again
/// within as long after the cap ran out as it had held.
pub const fp_hold_shift = 28;
pub const fp_backoff_max = 6;
/// Unit of `FpCap.until` and `PoolEntry.fp_hold`: 2^24 instructions, so that
/// 32 bits of them last for months.
pub const fp_time_shift = 24;
/// Another block may take the entry of a marked one this long (2^32
/// instructions, in that unit) after it was marked or its cap ran out: more
/// marked blocks in a set than ways then cost a compile each that often, not
/// one per `span_insns_limit` instructions or `fp_miss_limit` hand-backs.
pub const fp_mark_hold = 1 << (32 - fp_time_shift);
/// PoolEntry.fp_up: the module is never raised (nothing in it relies on a
/// level, or compiling it again did not give a higher one).
const fp_no_raise: u8 = 255;
/// The highest FP level of a block whose module failed its checks.
pub const FpCap = extern struct {
    /// ~pc (0: empty).
    key: u64,
    /// The cap holds before this time (cpu.icount >> fp_time_shift). Without
    /// one (level 2): when the block was marked.
    until: u32,
    level: u8,
    backoff: u8,
    /// Bit 0 (`cap_narrow`): no TLB check in the block covers more than one
    /// access's bytes (`spanHandBack`). Bit 1 (`cap_no_hw_mmu`): compiled with
    /// software D-TLB instead of `memory 1` after repeated `hw_perm == 0`
    /// hand-backs on fragmented 4 KiB pages when `hw_gran > 4096`. Holds as
    /// long as the entry (`fp_mark_hold`).
    narrow: u8 = 0,
    /// 1: an FP op of the block whose result fails its check calls the
    /// interpreter instead of handing back (`fpHandBack`). Holds as `narrow`.
    calls: u8 = 0,

    fn marked(e: *const FpCap) bool {
        return e.narrow != 0 or e.calls != 0;
    }
};
/// A span check across a page end misses on every pass, though each access
/// would hit, and the interpreter runs the rest of the block. Once it ran this
/// many instructions after such hand-backs of a module within
/// 2^fp_window_shift (1/1024 of all), the block that made the last one is
/// compiled again without span checks (`spanHandBack`). Checking each access
/// costs every pass, so a block that crosses only now and then keeps them.
pub const span_insns_limit = 1 << 14;
/// Residual interpreter instructions after `CAP_HW_MMU` hand-backs on hosts
/// with `hw_gran > 4096` (macOS 16 KiB / Windows 64 KiB) before a module
/// hitting fragmented 4 KiB pages (`hw_perm[vpn] == 0`) is recompiled with
/// software D-TLB on `memory 0`. Zero effect when `hw_gran <= 4096`.
pub const hw_mmu_miss_limit = 1 << 11;
const cap_narrow: u8 = 1;
const cap_no_hw_mmu: u8 = 2;
/// Page windows (A64 mem.zig `ivPlan`): a self-loop takes them only with
/// at least this many passes per entry, as the interpreter counted them
/// while its block counted towards the threshold (`ivCount`); a shorter
/// loop pays more for its probes than for the per-access checks.
pub const iv_trip_min = 8;
/// Page-window hand-backs of one module that per-access checks would not
/// have before its loop is compiled again without windows; hand-backs at
/// accesses that windows would take of a loop left without them below
/// `iv_trip_min` before it is compiled again with them (`ivHandBack`).
pub const iv_miss_limit = 16;
pub const iv_up_limit = 16;
/// Entries of State.iv_trips: (pc >> 2) << iv_key_shift (pc below 2^48) |
/// iv_valid | flags | passes per entry (`iv_passes`; all ones: not known).
pub const iv_trips_n = 1024;
pub const iv_key_shift = 18;
pub const iv_valid: u64 = 1 << 17;
pub const iv_passes: u64 = 0x3fff;
/// No windows: they kept handing back (`ivHandBack`).
pub const iv_no: u64 = 1 << 14;
/// Windows although the loop is short: its checks kept handing back.
pub const iv_force: u64 = 1 << 15;
pub inline fn ivKey(pc: u64) u64 {
    return (pc >> 2) << iv_key_shift | iv_valid;
}
pub inline fn ivEntry(st: *State, pc: u64) *u64 {
    return &st.iv_trips[@intCast((pc >> 2) & (iv_trips_n - 1))];
}
/// The entry's flags and passes if it is pc's, else `iv_passes` (not known).
pub inline fn ivFields(st: *State, pc: u64) u64 {
    const v = ivEntry(st, pc).*;
    return if (v & ~(iv_valid - 1) == ivKey(pc)) v & (iv_valid - 1) else iv_passes;
}
/// While b counts towards the threshold, `hits` holds its interpreted
/// entries (low 10 bits) and the instructions they ran, self-loop passes
/// included (high 22 bits), both halved when either would overflow, so that
/// their quotient stays (`insns` per call: no division in the interpreter).
/// The entry count stays at least 1 once counted (it is halved rounding
/// up), so `iv_not_loop`, whose low 10 bits are 0, is no count.
pub inline fn ivCount(b: *Block, entries: u32, insns: u64) void {
    var v: u64 = b.jx.hits & 1023;
    var p: u64 = b.jx.hits >> 10;
    while (v + entries > 1023 or p + insns > (1 << 22) - 1) {
        if (v <= 1 and p == 0) break;
        v = (v + 1) >> 1;
        p >>= 1;
    }
    v += entries;
    p = @min(p + insns, (1 << 22) - 1);
    b.jx.hits = @intCast(p << 10 | v);
}
/// `hits` of a block counting towards the threshold that is no self-loop:
/// decided at its first interpreted entry (`ivEnter`), so that later entries
/// of a block that is not a loop cost one compare of a word that `run` has
/// loaded anyway, not a look at its last op.
pub const iv_not_loop: u32 = 0xffff_fc00;
/// An interpreted entry of b while it counts towards the threshold (with
/// SIMD, for page windows): counted if b is a self-loop (`is_loop` of its
/// last op in `ops`, the ISA's, asked only while `hits` is 0: not yet
/// decided).
pub inline fn ivEnter(b: *Block, comptime is_loop: anytype, ops: anytype) void {
    if (comptime ir_only) return;
    const h = b.jx.hits;
    if (h == iv_not_loop) return;
    if (h == 0 and !is_loop(ops[b.n - 1], b)) {
        b.jx.hits = iv_not_loop;
        return;
    }
    ivCount(b, 1, b.ninsn);
}
/// Most blocks in one compiled region (see "regions" below).
pub const max_members = 32;
/// A region compiled for a page also takes the blocks of that page that have
/// counted at least threshold >> warm_shift towards the compile threshold
/// (`pageWarm`).
const warm_shift = 2;

// Block JIT state (`BlockState.st`): one word, so the per-pass test is a
// single load.
/// Not compiled, and never will be (first op unsupported, compile failed,
/// JIT unavailable).
pub const never: u32 = 0;
/// 1 .. ref_bit-1: interpreted instructions left before the block is
/// compiled. With `compiled` set: member `(st >> member_shift) & 0xff` of
/// the region in pool entry `st & slot_mask`; `ref_bit` is the clock's
/// referenced bit.
pub const compiled: u32 = 1 << 31;
const ref_bit: u32 = 1 << 30;
const member_shift = 16;
const slot_mask: u32 = (1 << member_shift) - 1;

extern "unkernel" fn kw_host_jit_caps() u32;
extern "unkernel" fn kw_host_jit_compile(ptr: [*]const u8, len: usize, slot: u32, flags: u32) i32;
/// kw_host_jit_compile flags: every module returns 0 at once when called
/// with cpu = 0 (see `emitModule`).
const compile_warm: u32 = 1;
/// kw_host_jit_compile return flag bit (ORed into a non-negative return value,
/// e.g. `0x100` or `cost_shift | 0x100`): the host installed an externally-owned
/// AOT / native-intrinsic function into `slot`. Keep `slot` closed and NEVER
/// absorb/inline its blocks into another region (`noteExit`/`hotGuest`/
/// `expandRegion`), so callers keep tail-calling the external slot.
pub const compile_ret_no_inline: i32 = 1 << 8; // 0x100
extern "unkernel" fn kw_host_jit_free(slot: u32) void;
extern "unkernel" fn kw_host_jit_mmu(op: u32, a: u64, b: u64, c: u64) i32;

/// Call the host hardware-MMU aperture import (`unkernel.kw_host_jit_mmu`).
/// Compiled out completely when `!enabled` so non-JIT `kwemu.o` keeps 0 imports.
pub inline fn hostMmu(op: u32, a: u64, b: u64, c: u64) i32 {
    if (enabled) return kw_host_jit_mmu(op, a, b, c);
    return 0;
}

/// Per-block fields. Empty without the JIT, so the default build keeps the
/// block layout it always had.
pub const BlockState = if (enabled) extern struct {
    /// never / countdown / compiled | ref_bit? | pool entry (see above).
    st: u32 = never,
    /// Compiled: times `run` entered this block right after compiled code of
    /// another region left towards it (see `noteExit`). Counting down: its
    /// interpreted entries and self-loop passes (`ivCount`).
    hits: u32 = 0,
} else extern struct {};

/// JIT bookkeeping inside struct kw_cpu (empty without the JIT).
pub const State = if (enabled) extern struct {
    caps: u32,
    /// `st` of a new block: the compile threshold (`never`: JIT unavailable).
    threshold: u32,
    /// *irq_pending stand-in when cpu->irq_pending is NULL.
    zero: u32,
    /// Written by the stubs (their distinct side effect).
    last_stub: u32,
    /// Clock hand over the pool entries.
    hand: u32,
    /// Largest module emitted so far (bytes).
    max_bytes: u32,
    /// Most members per region (`max_members`; tests lower it).
    region_max: u32,
    /// Exits from a region towards a compiled block of another region, per
    /// KiB of the region's module, after which that block joins the region
    /// (`noteHot`; -Dkwemu-jit-grow, tests change it).
    grow_threshold: u32,
    /// Pool entry of the module that runs (or ran last), with bit 15
    /// (`slot_closed_bit`) set if its region is closed: set by `enter` and
    /// by `chainOut`. The v1 loop in `enter` reads it to call the next module,
    /// and `noteExit` uses it to identify the last one. Immediately followed
    /// by `cur_tidx` so the 32-bit word at `cur_slot` equals `Xfer.info >> 32`.
    cur_slot: u16,
    cur_tidx: u16,
    /// Dirty set count in `xfer` (0 = empty, <= xfer_log_cap = listed in `xfer_log`, > = full clear).
    xfer_log_n: u32,
    /// cap_chain is usable: compiled code looks up the next module.
    chain: bool,
    /// Sets written into `xfer` since the last `clearXfer`.
    xfer_log: [xfer_log_cap]u16,
    /// 2-way MRU transfer cache for chained exits (keyed by target pc).
    xfer: [xfer_sets][xfer_ways]Xfer,
    /// 1024-bit VPN Bloom filter of pages present in `xfer` (lets `flushRange`
    /// skip `clearXfer` for data/heap/stack pages).
    xfer_pages: [16]u64,
    /// 4-entry software Return Address Stack (RAS) ring (64 B = 1 cache line)
    /// feeding `chainOut`'s `return_call_indirect` on `RET X30` exits.
    /// `ras_idx` holds the next-write slot in `0..3`; top-of-stack is
    /// `(ras_idx -% 1) & 3`. Cleared (`pc = 1, info = 0`) on every invalidation.
    ras_idx: u32,
    /// Target member index (`0..31`) of the module being entered (`enter`,
    /// `enterXfer`, `chainOut`): lets V2 `func 0` and V1 region entry dispatch
    /// in one L1 load without dereferencing `cur -> Block.jx.st`.
    cur_entry: u32,
    ras: [4]Xfer,
    /// Set by `enter`: the entered block; on return, the block the result
    /// code refers to (a region stores the member it left from).
    cur: u64,
    /// Page base (`b0.pc & ~0xfff`) of the active V2 module, written once in
    /// `func 0` (`emitV2HeaderAndEntry`) so private clusters load `pc_base` in
    /// one L1-hot load (`cur_base`) immune to `transferV2`'s negative `cur`.
    cur_base: u64,
    /// Monotonic counter incremented whenever `xfer` entries are invalidated
    /// (`clearXfer`, `dropXferByVpnRange`, `dropXferByHostPage`), allowing
    /// native KWIR hosts to invalidate cached `TailLink`s / `native_xfer` /
    /// `known_targets` across `setPgd` / `flushAll` / `flushRange` / `hostReset`.
    xfer_epoch: u64,
    /// Regions recompiled with an added block (a block of their page that
    /// got hot / a block they often left towards), and member blocks
    /// compiled.
    grows: u64,
    exit_grows: u64,
    members_total: u64,
    compiles: u64,
    frees: u64,
    /// Calls into compiled code.
    entries: u64,
    /// Calls that ended "handed back at op k" (counted by `handedBack`).
    handbacks: u64,
    /// Host compile failures and oversized modules.
    fails: u64,
    /// Modules emitted again for a shorter prefix (did not fit the buffer).
    shortened: u64,
    /// Blocks whose first op is not supported.
    skips: u64,
    evictions: u64,
    /// AES tables the compiled AES ops read cpu-relative (`AesTab`;
    /// A64's AESE/AESD/AESMC/AESIMC). Zero-sized under `ir_only`.
    aes: if (ir_only) extern struct {} else AesTab,
    /// CRC tables the compiled CRC32/CRC32C ops read cpu-relative
    /// (`CrcTab`; A64's CRC32B/H/W/X, CRC32CB/CH/CW/CX). Zero-sized under `ir_only`.
    crc: if (ir_only) extern struct {} else CrcTab,
    /// Address of the guest registers of the running `run` (A64: `struct
    /// kw_regs`), for the ISA's compile hooks; 0 outside `run`.
    run_regs: u64,
    /// FP level of the module emitted last (the ISA's `fpBegin`), for `install`.
    fp_emit_level: u8,
    /// ... whether it has code that a level makes faster and may take one.
    fp_emit_can: bool,
    /// ... until when its blocks' caps hold (0: none does).
    fp_emit_hold: u32,
    /// Pool entry + 1 of a module to compile again at another FP level
    /// (`fpHandBack`, `fpSample`) or without span checks (`spanHandBack`),
    /// for `fpRelevel` at the start of the next `run`.
    fp_again: u32,
    /// Modules compiled again at a higher FP level.
    fp_raises: u32,
    /// Set by a failed FP check before it hands an op back (`fp_fail_entry`
    /// or `fp_fail_value`); `fpHandBack` clears it.
    fp_flag: u32,
    fp_cap: [fp_caps]FpCap,
    /// The self-loop and group whose page-window probe missed and left to
    /// fill the TLB (A64 mem.zig `loopHead`: pc << 4 | 8 | group; 0: none):
    /// a miss there again, or at an earlier group, before every probe of a
    /// pass hit hands the pass back instead (progress when two windows
    /// evict each other's TLB entry). `run` clears it at every hand-back.
    fill_key: u64,
    /// A self-loop's passes per entry as counted before its first compile,
    /// and what its windows did (`ivKey`), for compiles after `hits` took
    /// its compiled meaning. Zero-sized under `ir_only`.
    iv_trips: if (ir_only) [0]u64 else [iv_trips_n]u64,
    /// Set before a hand-back that the page windows caused, read by
    /// `ivHandBack`.
    iv_flag: u32,
    /// Set (1) before a hand-back by a check over the span of several
    /// accesses that crosses a page end (`Emit.tlbCheckSpan`), read by
    /// `spanHandBack`.
    span_flag: u32,
    /// Set by a hand-back that names an earlier op than the one whose check
    /// failed (`Emit.handBack`): that op + 1. `missedOp` clears it.
    miss_op: u32,
    /// Number of live RO-sealed pool slots that include at least one guest member.
    ro_guest_slots: u32,
    /// Exact 1-bit-per-slot bitmap of pool slots with `page_ro_has_guest` set, so
    /// `dropRoGuests` scans only live guest-bearing slots instead of all `npool` entries.
    ro_guest_bits: [(npool_max + 63) / 64]u64,
    /// Post-`SVC` return PC (`svc_pc + 4`) for fast warmup of tiny libc wrappers.
    last_svc_ret: u64,
    /// Second-chance clock reference byte per pool slot (`enter()` and `chainOut`
    /// emit a branchless store of `1`, `referenced()` performs an O(1) read+clear).
    slot_ref: [npool_max]u8,
    /// Compact 64-bit-word pool bitsets (256 B each for 2048 slots) replacing
    /// 296-byte-stride linear scans across `PoolEntry` in `allocSlot`, `findRegion`,
    /// `releaseAll`, `invalidateRoSealed`, `invalidateRoCross`, and `invalidateExactBlocks`.
    live_bits: [npool_words]u64,
    open_bits: [npool_words]u64,
    ro_sealed_bits: [npool_words]u64,
    ro_cross_bits: [npool_words]u64,
    hw_exact_bits: [npool_words]u64,
    /// Ultra-light 4-bit saturating conditional-branch edge profiler (2048 × 1 B
    /// = 2 KiB; populated during cold warmup in `opexec.zig`, read by region
    /// formation and dynamic Wasm 3.0 branch hinting).
    branch_prof: trace_prof.Table,
    /// Zero-allocation O(1) online function tracker (`fn_tag.FnTracker`, ~30.6 KiB)
    /// stored as 8-byte-aligned words so `State` remains an `extern struct`.
    /// Zero-sized under `ir_only` (only used by Wasm `kwemu.fn` custom section).
    fn_tracker_raw: if (ir_only) [0]u64 else [(@sizeOf(fn_tag.FnTracker) + 7) / 8]u64,
    buf: [buf_size]u8,

    pub inline fn fnTracker(self: *@This()) *fn_tag.FnTracker {
        if (comptime ir_only) unreachable;
        return @ptrCast(&self.fn_tracker_raw);
    }
} else extern struct {};

/// One pool entry: a table slot and the region compiled into it. The entries
/// lie after `Cpu` (kwemu.zig `Layout`).
pub const PoolEntry = if (enabled) extern struct {
    /// Virtual page of the region (of the block it was first compiled
    /// for); | page_closed when it takes no further members.
    page: u64,
    /// The ops (bit k: op k) of a self-loop left without windows below
    /// `iv_trip_min` that windows would take (`ivHandBack`).
    iv_sites: u64,
    /// Block index + 1, 0 = free.
    owner: u32,
    /// Module size in bytes.
    size: u16,
    /// Failed FP checks since `fp_since` (`fpHandBack`), and the FP level
    /// (0: each op guarded).
    fp_miss: u16,
    fp_level: u8,
    /// Page-window hand-backs, and hand-backs at `iv_sites` (`ivHandBack`).
    iv_miss: u8,
    iv_up: u8,
    /// Times it was stopped below the FP level it could have (`fpSample`).
    fp_up: u8,
    /// Low 32 bits of the instruction count >> 8 at the first failed check
    /// that `fp_miss` counts.
    fp_since: u32,
    /// Not raised before this time (FpCap.until): a copy of its blocks'
    /// caps, which other blocks may evict.
    fp_hold: u32,
    /// Instructions the interpreter ran after hand-backs by span checks across
    /// a page end since `span_since` (the instruction count >> 16,
    /// `spanHandBack`).
    span_insns: u16,
    span_since: u16,
    /// Precomputed byte offset `blocks_off + idx * @sizeOf(Block)` of each
    /// region member from `cpu` (0: none, since `blocks_off > 0`). Lets
    /// relocatable Wasm load `boff` in one instruction with zero multiply.
    members: [max_members]u32,
    /// Each member's full 32-bit `op` when it was compiled (its code is that
    /// decode; read by relocatable `checkedEntry` and `noteHot`/`fpRelevelSlot`).
    member_op: [max_members]u32,

    pub inline fn memberCount(self: *const @This()) usize {
        return @intCast(self.owner >> 24);
    }
} else extern struct {};

inline fn poolBitSet(bits: *[npool_words]u64, i: usize) void {
    bits[i >> 6] |= @as(u64, 1) << @intCast(i & 63);
}

inline fn poolBitClear(bits: *[npool_words]u64, i: usize) void {
    bits[i >> 6] &= ~(@as(u64, 1) << @intCast(i & 63));
}

inline fn closePoolSlot(cpu: *Cpu, i: usize) void {
    pool(cpu)[i].page |= page_closed;
    poolBitClear(&cpu.priv.jit.open_bits, i);
}

fn clearPoolBits(st: *State) void {
    const a: [*]volatile u64 = &st.live_bits;
    const b: [*]volatile u64 = &st.open_bits;
    const c: [*]volatile u64 = &st.ro_sealed_bits;
    const d: [*]volatile u64 = &st.ro_cross_bits;
    const e: [*]volatile u64 = &st.hw_exact_bits;
    for (0..npool_words) |w| {
        a[w] = 0;
        b[w] = 0;
        c[w] = 0;
        d[w] = 0;
        e[w] = 0;
    }
}

pub inline fn pool(cpu: *const Cpu) []PoolEntry {
    return @as([*]PoolEntry, @ptrFromInt(@intFromPtr(cpu) + cpu.priv.lay.pool))[0..cpu.priv.lay.npool];
}

/// Room for the `Emit` of the module being emitted (`newEmit`), the last
/// field of struct kw_cpu's private part (kwemu.zig `Priv.emit`), so that no
/// field compiled code addresses moves.
pub const EmitArea = if (enabled) extern struct {
    w: [emit_size / 8]u64,
} else extern struct {};

/// Tables for the compiled AES ops, filled by `init` from core.aes
/// (compiled code may only address cpu-relative data, never the library's
/// own constants). te[x]: MixColumns of the column (S[x], 0, 0, 0); a byte
/// in row r contributes rotl(te[x], 8 r). td[x]: InvMixColumns of (S^-1[x],
/// 0, 0, 0). im[x]: InvMixColumns of (x, 0, 0, 0). s, is: the S-box and its
/// inverse. mc[x]: MixColumns of (x, 0, 0, 0).
pub const AesTab = extern struct {
    te: [256]u32,
    td: [256]u32,
    im: [256]u32,
    s: [256]u8,
    is: [256]u8,
    mc: [256]u32,
};

/// Slicing-by-8 tables for the compiled CRC ops, filled by `init`: t[p][k][b]
/// is the reflected CRC, without inversion, of byte b followed by k zero
/// bytes, for p = 0 CRC-32 (reflected polynomial 0xEDB88320) and p = 1
/// CRC-32C (0x82F63B78).
pub const CrcTab = extern struct {
    t: [2][8][256]u32,
};
pub const crc_polys = [2]u32{ 0xEDB8_8320, 0x82F6_3B78 };

// ---- slots -----------------------------------------------------------------------

pub const JitFn = *const fn (x: u64, cpu: u64, irqp: u64, jl: u64) callconv(.c) u64;

fn Stub(comptime id: u32) type {
    return struct {
        fn f(x: u64, cpu: u64, irqp: u64, jl: u64) callconv(.c) u64 {
            _ = x;
            _ = irqp;
            const off = @offsetOf(Cpu, "priv") + @offsetOf(@FieldType(Cpu, "priv"), "jit") + @offsetOf(State, "last_stub");
            const p: *volatile u32 = @ptrFromInt(cpu + off);
            p.* = id;
            return jl << 8; // handed back at op 0, nothing retired
        }
    };
}

/// The stubs; pool entry i lives in table slot @intFromPtr(stubs[i]).
const stubs: [npool_max]JitFn = blk: {
    @setEvalBranchQuota(20 * npool_max);
    var p: [npool_max]JitFn = undefined;
    for (0..npool_max) |i| p[i] = &Stub(i).f;
    break :blk p;
};

inline fn tableSlot(i: usize) u32 {
    return @intCast(@intFromPtr(stubs[i]));
}

fn blockIndex(cpu: *Cpu, b: *const Block) u32 {
    return @intCast((@intFromPtr(b) - @intFromPtr(cpu.blocks().ptr)) / @sizeOf(Block));
}

/// Precomputed `PoolEntry.members[m]` value for block `b`: byte offset from `cpu`
/// (`blocks_off + idx * @sizeOf(Block)`, always nonzero since `blocks_off > 0`).
pub inline fn memberEntry(cpu: *const Cpu, b: *const Block) u32 {
    return @intCast(@intFromPtr(b) - @intFromPtr(cpu));
}

pub inline fn blockOffsetOfIdx(idx: u32) u32 {
    return @intCast(blocks_off + @as(usize, idx) * @sizeOf(Block));
}

/// Recover the block-table index `idx` from a nonzero `PoolEntry.members[m]` offset.
pub inline fn memberIdx(entry: u32) u32 {
    return @intCast((@as(usize, entry) - blocks_off) / @sizeOf(Block));
}

/// Resolve a nonzero `PoolEntry.members[m]` byte offset back to its `*Block`.
pub inline fn memberBlock(cpu: *const Cpu, entry: u32) *Block {
    return @ptrFromInt(@intFromPtr(cpu) + entry);
}

/// Default compile threshold before `costShift`: 1/4 of the built-in
/// threshold when `cap_fast_jit` is set (single-pass FastJIT compilation is
/// much cheaper than optimizing JITs).
pub inline fn baseThreshold(caps: u32) u32 {
    const base = if (caps & cap_fast_jit != 0)
        @max(@as(u32, 1), options.jit_threshold >> 2)
    else
        options.jit_threshold;
    return std.math.clamp(base, 1, ref_bit - 1);
}

/// Default region growth threshold (exits per KiB) for host capabilities `caps`.
/// Under KWIR (`ir_only` or `cap_ir_wire`), mature and close open regions 4x
/// faster (8,192 vs legacy Wasm's 32,768) so `TailLink` / `native_xfer`
/// patching activates sooner while cold one-shot blocks still never waste compiles.
/// `-Dkwemu-jit-grow=0` disables growth (`maxInt(u32)`).
pub inline fn baseGrowThreshold(caps: u32) u32 {
    if (options.jit_grow == 0) return std.math.maxInt(u32);
    if (ir_only or (caps & cap_ir_wire != 0)) {
        return @min(@as(u32, 8192), options.jit_grow);
    }
    return options.jit_grow;
}

/// Effective region growth threshold for `st`.
/// Under KWIR (`ir_only` or `cap_ir_wire`), clamps the legacy default
/// (`options.jit_grow`, 32,768) down to `8192` while preserving explicit
/// runtime overrides (e.g. unit tests setting `1`, `8`, `1_000_000`, or `maxInt(u32)`).
pub inline fn effGrowThreshold(st: *const State) u32 {
    if ((ir_only or (st.caps & cap_ir_wire != 0)) and st.grow_threshold == options.jit_grow and options.jit_grow > 8192) {
        return 8192;
    }
    return st.grow_threshold;
}

/// Apply host capability bits `caps` to `cpu` and update the cached host flags,
/// compile threshold, region cap, growth threshold, and chaining eligibility.
pub fn applyCaps(cpu: *Cpu, caps: u32) void {
    const st = &cpu.priv.jit;
    st.caps = caps;
    table_ok = st.caps & cap_available != 0 and st.caps & cap_table != 0;
    simd_ok = st.caps & cap_available != 0 and st.caps & cap_simd != 0;
    fma_ok = simd_ok and st.caps & cap_fma != 0;
    sdot_ok = simd_ok and st.caps & cap_sdot != 0;
    hw_mmu_ok = st.caps & cap_available != 0 and st.caps & cap_mem32 != 0 and st.caps & cap_hw_mmu != 0 and cpu.priv.hw_perm_base != 0 and cpu.priv.hw_gran != 0;
    hw_mmu_exact_ok = hw_mmu_ok and st.caps & cap_hw_mmu_exact != 0;
    st.threshold = if (st.caps & cap_available == 0)
        never
    else if (st.caps & cap_eager != 0)
        1
    else
        baseThreshold(st.caps);
    st.region_max = if (ir_only or (st.caps & cap_ir_wire != 0))
        16
    else if (st.caps & cap_fast_jit != 0)
        fast_jit_max_members
    else
        max_members;
    st.grow_threshold = baseGrowThreshold(st.caps);
    if (ir_only or (st.caps & cap_ir_wire != 0)) {
        // Register exact comptime Cpu/State offsets with the host once so
        // native KWIR code can chain directly across regions via `st.xfer`
        // without returning through Wasm `jitcore.zig`.
        const xfer_off: u64 = jit_off + @offsetOf(State, "xfer");
        const cur_slot_off: u64 = jit_off + @offsetOf(State, "cur_slot");
        const cur_entry_off: u64 = jit_off + @offsetOf(State, "cur_entry");
        const cur_off: u64 = jit_off + @offsetOf(State, "cur");
        const slot_ref_off: u64 = jit_off + @offsetOf(State, "slot_ref");
        const grow_thresh_off: u64 = jit_off + @offsetOf(State, "grow_threshold");
        const hw_perm_off: u64 = priv_off + @offsetOf(@FieldType(Cpu, "priv"), "hw_perm_base");
        const block_hits_off: u64 = @offsetOf(Block, "jx") + @offsetOf(BlockState, "hits");
        _ = hostMmu(12, xfer_off | (cur_slot_off << 32), cur_entry_off | (cur_off << 32), slot_ref_off | (grow_thresh_off << 32));
        _ = hostMmu(13, hw_perm_off | (block_hits_off << 32), @as(u64, npool_max) | (@as(u64, chain_grow_shift) << 32), 0);
        _ = hostMmu(
            14,
            (@as(u64, tlb_w_off) << 32) | @as(u64, tlb_r_off),
            (@as(u64, dtlb_len) << 32) | @as(u64, @intFromBool(st.caps & cap_mem32 != 0)),
            0,
        );
        // Register exact `Block` + `XTlb` layout for non-`ro_sealed` `KWIR` v2
        // intra-region staleness checks (`checked_mask` + `Block.op` + `Block.tgen`/`tlb_x`).
        const block_op_off: u64 = @offsetOf(Block, "op");
        const block_tgen_off: u64 = @offsetOf(Block, "tgen");
        const xtlb_gen_off: u64 = @offsetOf(XTlb, "gen");
        _ = hostMmu(
            15,
            block_op_off | (block_tgen_off << 32),
            @as(u64, tlb_x_off) | (@as(u64, xtlb_sets) << 32),
            @as(u64, @sizeOf(Block)) | (@as(u64, @sizeOf(XTlb)) << 16) | (xtlb_gen_off << 32),
        );
        const xfer_epoch_off: u64 = jit_off + @offsetOf(State, "xfer_epoch");
        _ = hostMmu(16, xfer_epoch_off, 0, 0);
    }
    stubRange(cpu);
}

/// Ask the host what it offers and set the compile threshold from it.
fn askHost(cpu: *Cpu) void {
    applyCaps(cpu, kw_host_jit_caps());
}

/// The table indices of the pool's stubs, and with them whether compiled
/// code may enter other modules itself.
fn stubRange(cpu: *Cpu) void {
    const st = &cpu.priv.jit;
    // A chained exit names a pool entry's table index in 16 bits (`enter`;
    // the linker places the stubs in no particular order).
    var hi: u32 = 0;
    for (0..cpu.priv.lay.npool) |i| hi = @max(hi, tableSlot(i));
    const fits = hi <= std.math.maxInt(u16);
    // Only tail calls need the table index. The v1 loop indexes the stubs.
    const required = cap_available | cap_chain | cap_table;
    const can_transfer = if (st.caps & cap_tail != 0) fits else st.caps & cap_v2 == 0;
    st.chain = st.caps & required == required and can_transfer;
}

/// kw_host_jit_compile's result r > 0: the host's compiles are costly, the
/// threshold of blocks decoded from now on is the built-in one times
/// 2^(r - 1), bounded by `max_cost_shift` (an eager host, or none, keeps
/// its own). 0 (old hosts, the test host) changes nothing.
pub fn costShift(st: *State, r: i32) void {
    if (r <= 0 or st.caps & cap_available == 0 or st.caps & cap_eager != 0) return;
    const sh: u5 = @intCast(@min(r - 1, max_cost_shift));
    st.threshold = std.math.clamp(baseThreshold(st.caps) <<| sh, 1, ref_bit - 1);
}

/// kw_host_reset: the host that compiled the slots is gone. Forget every
/// slot without kw_host_jit_free and ask the new host. The caller then
/// drops all blocks (resetCache), which finds no slot left to free.
pub fn forgetHost(cpu: *Cpu) void {
    const st = &cpu.priv.jit;
    // Volatile stores: no memset import in the wasm object.
    const entries: []volatile PoolEntry = pool(cpu);
    for (entries) |*e| {
        e.owner = 0;
        for (0..max_members) |j| e.members[j] = 0;
    }
    // No block may name a slot any more: re-decoding one would free it.
    const bs: []volatile Block = cpu.blocks();
    for (bs) |*b| {
        b.jx.st = never;
        b.jx.hits = 0;
    }
    askHost(cpu);
    st.ro_guest_slots = 0;
    const rgb: [*]volatile u64 = &st.ro_guest_bits;
    for (0..st.ro_guest_bits.len) |i| rgb[i] = 0;
    st.last_svc_ret = 0;
    const sr: [*]volatile u8 = &st.slot_ref;
    for (0..npool_max) |i| sr[i] = 0;
    clearPoolBits(st);
    trace_prof.clearVolatile(&st.branch_prof);
    resetFnTracker(cpu);
    st.xfer_log_n = xfer_log_cap + 1;
    clearXfer(cpu);
}

/// Reset `fn_tag.FnTracker` state using volatile stores (zero external memset imports).
pub fn resetFnTracker(cpu: *Cpu) void {
    if (comptime !enabled or ir_only) return;
    const st = &cpu.priv.jit;
    const w: [*]volatile u64 = &st.fn_tracker_raw;
    for (0..st.fn_tracker_raw.len) |i| w[i] = 0;
    st.fnTracker().min_range_start = std.math.maxInt(u64);
}

pub inline fn xferSet(pc: u64) usize {
    return @intCast(((pc >> 2) ^ (pc >> 13)) & (xfer_sets - 1));
}

/// Sentinel pc for empty `xfer[s][*]`: guaranteed to hash to a different set,
/// so no 64-bit target pc (even an unaligned/non-canonical `BR Xn`) can match.
inline fn emptyXferPc(s: usize) u64 {
    return if (s == 0) std.math.maxInt(u64) ^ 4 else std.math.maxInt(u64);
}

pub inline fn xferHasPage(cpu: *const Cpu, vpn: u64) bool {
    const st = &cpu.priv.jit;
    if (st.xfer_log_n == 0) return false;
    return (st.xfer_pages[@intCast((vpn >> 6) & 15)] & (@as(u64, 1) << @intCast(vpn & 63))) != 0;
}

pub fn clearRas(cpu: *Cpu) void {
    const st = &cpu.priv.jit;
    st.ras_idx = 0;
    const rs: [*]volatile Xfer = &st.ras;
    for (0..4) |i| {
        rs[i].pc = 1;
        rs[i].info = 0;
    }
}

/// Drop `State.ras` entries whose target virtual page lies in `[first, last]`.
pub fn dropRasByVpnRange(cpu: *Cpu, first: u64, last: u64) void {
    const rs = &cpu.priv.jit.ras;
    inline for (0..4) |k| {
        const pc = rs[k].pc;
        if (pc != 1) {
            const vpn = pc >> 12;
            if (vpn >= first and vpn <= last) {
                rs[k].pc = 1;
                rs[k].info = 0;
            }
        }
    }
}

/// Drop `State.ras` entries whose target block lives on physical `host_page`.
pub fn dropRasByHostPage(cpu: *Cpu, host_page: u64) void {
    const rs = &cpu.priv.jit.ras;
    const cpu_addr = @intFromPtr(cpu);
    inline for (0..4) |k| {
        const pc = rs[k].pc;
        if (pc != 1 and rs[k].info != 0) {
            const b: *const Block = @ptrFromInt(cpu_addr + ((rs[k].info & xfer_boff_mask) << 3));
            if (b.pc != pc or (b.host & ~@as(u64, 4095)) == host_page) {
                rs[k].pc = 1;
                rs[k].info = 0;
            }
        }
    }
}

/// Drop any `State.ras` entry targeting `pc`.
pub fn dropRasPc(cpu: *Cpu, pc: u64) void {
    const rs = &cpu.priv.jit.ras;
    inline for (0..4) |k| {
        if (rs[k].pc == pc) {
            rs[k].pc = 1;
            rs[k].info = 0;
        }
    }
}

pub fn clearXfer(cpu: *Cpu) void {
    clearRas(cpu);
    const st = &cpu.priv.jit;
    st.xfer_epoch +%= 1;
    const n = st.xfer_log_n;
    if (n == 0) return;
    const xs: [*]volatile [xfer_ways]Xfer = &st.xfer;
    if (n <= xfer_log_cap) {
        for (st.xfer_log[0..n]) |s| {
            const epc = emptyXferPc(s);
            xs[s][0].pc = epc;
            xs[s][1].pc = epc;
        }
    } else {
        for (0..xfer_sets) |s| {
            const epc = emptyXferPc(s);
            xs[s][0].pc = epc;
            xs[s][1].pc = epc;
        }
    }
    const xp: [*]volatile u64 = &st.xfer_pages;
    for (0..16) |i| xp[i] = 0;
    st.xfer_log_n = 0;
}

/// Mark every live `xfer` (and `ras` / `cur_slot`) entry referencing pool slot
/// `s` with `slot_closed_bit` in place, WITHOUT clearing `st.xfer` or bumping
/// `st.xfer_epoch`. Closing a pool slot never frees or modifies compiled code,
/// so keeping `xfer_epoch` intact preserves live host `TailLink` / `native_xfer`
/// entries across the entire vCPU.
pub fn markXferSlotClosed(cpu: *Cpu, s: u32) void {
    const st = &cpu.priv.jit;
    const closed_mask: u64 = @as(u64, slot_closed_bit) << 32;
    if ((st.cur_slot & cur_slot_mask) == s) {
        st.cur_slot |= @intCast(slot_closed_bit);
    }
    inline for (0..4) |k| {
        if (st.ras[k].pc != 1 and ((st.ras[k].info >> 32) & cur_slot_mask) == s) {
            st.ras[k].info |= closed_mask;
        }
    }
    const n = st.xfer_log_n;
    if (n == 0) return;
    if (n <= xfer_log_cap) {
        for (st.xfer_log[0..n]) |set_idx| {
            const epc = emptyXferPc(set_idx);
            const set = &st.xfer[set_idx];
            inline for (0..xfer_ways) |w| {
                if (set[w].pc != epc and ((set[w].info >> 32) & cur_slot_mask) == s) {
                    set[w].info |= closed_mask;
                }
            }
        }
    } else {
        for (0..xfer_sets) |set_idx| {
            const epc = emptyXferPc(set_idx);
            const set = &st.xfer[set_idx];
            inline for (0..xfer_ways) |w| {
                if (set[w].pc != epc and ((set[w].info >> 32) & cur_slot_mask) == s) {
                    set[w].info |= closed_mask;
                }
            }
        }
    }
}

inline fn dropXfer(cpu: *Cpu, pc: u64) void {
    if (pc != std.math.maxInt(u64)) {
        const s = xferSet(pc);
        const epc = emptyXferPc(s);
        const set = &cpu.priv.jit.xfer[s];
        if (set[0].pc == pc) set[0].pc = epc;
        if (set[1].pc == pc) set[1].pc = epc;
        const rs = &cpu.priv.jit.ras;
        inline for (0..4) |k| {
            if (rs[k].pc == pc) {
                rs[k].pc = 1;
                rs[k].info = 0;
            }
        }
    }
}

/// Called by kw_cpu_init after the block has been zeroed.
pub fn init(cpu: *Cpu) void {
    const st = &cpu.priv.jit;
    askHost(cpu);
    st.ro_guest_slots = 0;
    const rgb: [*]volatile u64 = &st.ro_guest_bits;
    for (0..st.ro_guest_bits.len) |i| rgb[i] = 0;
    st.last_svc_ret = 0;
    const sr: [*]volatile u8 = &st.slot_ref;
    for (0..npool_max) |i| sr[i] = 0;
    clearPoolBits(st);
    trace_prof.clearVolatile(&st.branch_prof);
    resetFnTracker(cpu);
    st.xfer_log_n = xfer_log_cap + 1;
    clearXfer(cpu);
    // `st.threshold`, `st.region_max`, and `st.grow_threshold` are initialized by
    // `askHost(cpu)` -> `applyCaps` above (with `8192` under KWIR and `options.jit_grow`
    // under legacy Wasm, or `maxInt(u32)` when `-Dkwemu-jit-grow=0`).
    // Volatile stores: no memcpy import in the wasm object.
    if (comptime !ir_only) {
        const t: *volatile AesTab = &st.aes;
        const A = core.aes;
        for (0..256) |i| {
            t.te[i] = A.mixColumn(A.sbox[i]);
            t.td[i] = A.invMixColumn(A.inv_sbox[i]);
            t.im[i] = A.invMixColumn(@intCast(i));
            t.s[i] = A.sbox[i];
            t.is[i] = A.inv_sbox[i];
            t.mc[i] = A.mixColumn(@intCast(i));
        }
        const ct: *volatile CrcTab = &st.crc;
        for (crc_polys, 0..) |poly, p| {
            for (0..256) |b| {
                var x: u32 = @intCast(b);
                for (0..8) |_| x = (x >> 1) ^ (poly & (0 -% (x & 1)));
                ct.t[p][0][b] = x;
            }
            for (1..8) |k| for (0..256) |b| {
                const v = ct.t[p][k - 1][b];
                ct.t[p][k][b] = ct.t[p][0][v & 0xff] ^ (v >> 8);
            };
        }
    }
}

/// The pool has more entries than it had (kwemu.zig `Cpu.grow`, which has
/// freed every slot and zeroed the entries).
pub fn poolResized(cpu: *Cpu) void {
    const st = &cpu.priv.jit;
    st.hand = 0;
    st.ro_guest_slots = 0;
    const rgb: [*]volatile u64 = &st.ro_guest_bits;
    for (0..st.ro_guest_bits.len) |i| rgb[i] = 0;
    const sr: [*]volatile u8 = &st.slot_ref;
    for (0..npool_max) |i| sr[i] = 0;
    clearPoolBits(st);
    stubRange(cpu);
}

/// Initial JIT state of a newly decoded block.
pub inline fn newBlock(cpu: *Cpu) BlockState {
    return .{ .st = cpu.priv.jit.threshold };
}

/// Block-table replacement (kwemu lookupSlow): of a set's ways, the one
/// with less to lose: an empty way, else the one with least countdown
/// progress (compiled counts as more than any); `alt` breaks ties by rotating
/// through the ways. On a real eviction (all ways occupied), surviving
/// counting ways lose half their progress, so a block that stopped running
/// does not keep its way for ever.
pub fn victim(cpu: *Cpu, ways: *[kwemu.block_ways]Block, alt: u8) usize {
    const start: usize = alt & (kwemu.block_ways - 1);
    var w: usize = start;
    var min_h: u32 = std.math.maxInt(u32);
    var any_compiled = false;
    for (0..kwemu.block_ways) |k| {
        const i = (start + k) & (kwemu.block_ways - 1);
        const h = heatOf(cpu, &ways[i]);
        if (h == std.math.maxInt(u32)) any_compiled = true;
        if (h < min_h) {
            min_h = h;
            w = i;
        }
    }
    if (min_h == std.math.maxInt(u32)) {
        if (kwemu.stats_on) kwemu.gx(cpu, kwemu.Gx.v_both_compiled, 1);
        return start;
    }
    if (ways[w].pc == std.math.maxInt(u64)) return w; // empty way: not an eviction
    if (kwemu.stats_on and any_compiled and min_h != 0) {
        kwemu.gx(cpu, kwemu.Gx.v_by_compiled, 1);
        kwemu.gx(cpu, kwemu.Gx.v_by_compiled_lost, min_h);
    }
    const thresh = cpu.priv.jit.threshold;
    // Halve only one surviving counting way (matching 2-way's 1-block decay
    // rate so abandoned blocks still age out without starving active ones).
    for (1..kwemu.block_ways) |k| {
        const keep = &ways[(w + k) & (kwemu.block_ways - 1)];
        const s = keep.jx.st;
        if (s != never and s < compiled) {
            kwemu.gx(cpu, kwemu.Gx.v_halved, 1);
            kwemu.gx(cpu, kwemu.Gx.v_halved_lost, (thresh -| s) / 2);
            keep.jx.st = s + (thresh -| s) / 2;
            break;
        }
    }
    return w;
}

fn heatOf(cpu: *Cpu, b: *const Block) u32 {
    if (b.pc == std.math.maxInt(u64)) return 0;
    const s = b.jx.st;
    if (s >= compiled) return std.math.maxInt(u32);
    if (s == never) return 0;
    return cpu.priv.jit.threshold -| s;
}

/// Pool entry + 1 of b's code, 0 = not compiled.
pub inline fn slotOf(b: *const Block) u32 {
    return if (b.jx.st >= compiled) (b.jx.st & slot_mask) + 1 else 0;
}

/// Member index of a compiled block in its region.
pub inline fn memberOf(b: *const Block) usize {
    return (b.jx.st >> member_shift) & 0xff;
}

/// Why a pool entry is freed (Jx.free_why): its region is compiled again
/// with an added block (a block of its page that got hot / a block it was
/// often left towards: `grows`, `exit_grows`), the
/// pool's clock needs the entry, the tenured ring dropped its last home
/// member's ops, or anything else (that block was decoded again or its
/// table entry replaced; a cache reset).
const Why = enum(u8) { grow, exit_grow, clock, ring, other };

/// Give pool entry `i` back to the host and detach it from its blocks.
fn freeSlot(cpu: *Cpu, i: usize, why: Why) void {
    const st = &cpu.priv.jit;
    jx(cpu, Jx.free_why + @intFromEnum(why), 1);
    const e = &pool(cpu)[i];
    if (e.page & page_ro_has_guest != 0) {
        st.ro_guest_slots -|= 1;
        st.ro_guest_bits[i >> 6] &= ~(@as(u64, 1) << @intCast(i & 63));
    }
    const nm = e.memberCount();
    for (e.members[0..nm]) |*m| {
        if (m.* == 0) continue;
        const b = memberBlock(cpu, m.*);
        if (slotOf(b) == i + 1) {
            dropXfer(cpu, b.pc);
            b.jx.st = st.threshold; // recompiled when hot again
            b.jx.hits = 0; // `ivCount` counts anew
        }
        m.* = 0;
    }
    e.page = 0;
    e.owner = 0;
    st.slot_ref[i] = 0;
    poolBitClear(&st.live_bits, i);
    poolBitClear(&st.open_bits, i);
    poolBitClear(&st.ro_sealed_bits, i);
    poolBitClear(&st.ro_cross_bits, i);
    poolBitClear(&st.hw_exact_bits, i);
    clearRas(cpu);
    kw_host_jit_free(tableSlot(i));
    st.frees += 1;
}

/// A block is about to be overwritten: drop its code. A region with other
/// live members stays (unless RO-sealed, which omits `checkedEntry` op checks).
pub inline fn drop(cpu: *Cpu, b: *Block) void {
    if (b.jx.st >= compiled) dropMember(cpu, b, .other);
    if (cpu.priv.jit.ro_guest_slots != 0 and b.op >= cpu.priv.nursery and b.op != kwemu.op_gone) {
        dropRoGuests(cpu, b, .other);
    }
}

/// The tenured ring drops b's ops (kwemu.zig, `tenMakeRoom`): its code goes
/// as in `drop`, and it is compiled again once it has counted to the
/// threshold again.
pub fn evict(cpu: *Cpu, b: *Block) void {
    if (b.jx.st >= compiled) {
        dropMember(cpu, b, .ring);
        b.jx.st = cpu.priv.jit.threshold;
        b.jx.hits = 0; // `ivCount` counts anew
    }
    if (cpu.priv.jit.ro_guest_slots != 0 and b.op >= cpu.priv.nursery and b.op != kwemu.op_gone) {
        dropRoGuests(cpu, b, .ring);
    }
}

noinline fn dropRoGuests(cpu: *Cpu, b: *const Block, why: Why) void {
    const me = memberEntry(cpu, b);
    const st = &cpu.priv.jit;
    const p = pool(cpu);
    for (&st.ro_guest_bits, 0..) |*word_ptr, wi| {
        var w = word_ptr.*;
        if (w == 0) continue;
        while (w != 0) : (w &= w - 1) {
            const i = (wi << 6) | @as(usize, @ctz(w));
            if (i >= p.len) break;
            for (p[i].members) |m| {
                if (m == me) {
                    freeSlot(cpu, i, why);
                    break;
                }
            }
        }
        if (st.ro_guest_slots == 0) return;
    }
}

noinline fn dropMember(cpu: *Cpu, b: *Block, why: Why) void {
    dropXfer(cpu, b.pc);
    const i = b.jx.st & slot_mask;
    const me = memberEntry(cpu, b);
    b.jx.st = never;
    // RO-sealed regions omit `blocks[m].op` checks in `checkedEntry`, and
    // regions with `emitRasPush` (`page_has_ras`) bake home return-site
    // `boff`s into compiled callers for unchecked `State.ras` re-entry.
    // If any member is dropped or evicted, free the whole slot immediately so
    // no surviving caller can push a stale `boff` whose `jx.st >> 16` now
    // dispatches to the wrong member.
    // Likewise, non-`ro_sealed` KWIR v2 regions bake each member's `expected_op`
    // into native code; leaving a partially-evicted slot alive causes permanent
    // `stop66` mismatches, so free the slot immediately to recompile fresh.
    const e = &pool(cpu)[i];
    const st = &cpu.priv.jit;
    if (!ir_only and (st.caps & cap_ir_wire == 0) and e.page & (page_ro_sealed | page_has_ras) == 0) {
        for (e.members[0..e.memberCount()]) |m| {
            if (m != 0 and m != me and slotOf(memberBlock(cpu, m)) == i + 1) return;
        }
    }
    freeSlot(cpu, i, why);
}

/// Free every slot in use (cache reset).
pub fn releaseAll(cpu: *Cpu) void {
    const st = &cpu.priv.jit;
    const nwords = (cpu.priv.lay.npool + 63) / 64;
    for (0..nwords) |w| {
        var bits = st.live_bits[w];
        while (bits != 0) : (bits &= bits - 1) {
            const i = (w << 6) + @ctz(bits);
            freeSlot(cpu, i, .other);
        }
    }
    trace_prof.clearVolatile(&cpu.priv.jit.branch_prof);
    resetFnTracker(cpu);
}

/// Free all JIT slots compiled with `ro_sealed = true` (atomic trap-upgrade
/// on `mprotect(PROT_WRITE)`, `munmap`, or writable alias to a sealed PFN).
pub fn invalidateRoSealed(cpu: *Cpu) void {
    const st = &cpu.priv.jit;
    const nwords = (cpu.priv.lay.npool + 63) / 64;
    for (0..nwords) |w| {
        var bits = st.ro_sealed_bits[w];
        while (bits != 0) : (bits &= bits - 1) {
            const i = (w << 6) + @ctz(bits);
            freeSlot(cpu, i, .other);
        }
    }
    clearXfer(cpu);
}

/// Revalidate every sibling member of a surviving RO-sealed JIT slot (single-page
/// OR cross-page) on `lookupSlow` re-entry after a TLB flush (`setPgd`/`flushAll`/
/// `flushRange`). Checks both current page-table RO+X VA->PA identity (for cross-page
/// siblings) and exact guest instruction bytes via `D.validate`. Drops the slot
/// atomically if any sibling changed or is no longer mapped RO+X at the same PA.
pub fn validateRoSlot(cpu: *Cpu, comptime D: type, b: *Block, gen: u64) bool {
    if (!enabled or b.jx.st < compiled) return true;
    const i = b.jx.st & slot_mask;
    const e = &pool(cpu)[i];
    if (e.owner == 0 or (e.page & page_ro_sealed) == 0) return true;
    const b_vpn = b.pc >> 12;
    for (e.members[0..e.memberCount()]) |m| {
        if (m == 0) continue;
        const mb = memberBlock(cpu, m);
        if (mb == b) continue;
        if (mb.op == kwemu.op_gone) {
            freeSlot(cpu, i, .other);
            return false;
        }
        const same_page = (mb.pc >> 12) == b_vpn;
        if (same_page) {
            if (mb.tgen == gen) continue;
            if (!D.validate(cpu, mb)) {
                freeSlot(cpu, i, .other);
                return false;
            }
            mb.tgen = gen;
            cpu.recordExecBlock(mb.pc, mb.mask);
        } else {
            if (!cpu.checkRoExecHost(mb.pc, mb.host)) {
                freeSlot(cpu, i, .other);
                return false;
            }
            if (!D.validate(cpu, mb)) {
                freeSlot(cpu, i, .other);
                return false;
            }
        }
    }
    return true;
}

pub fn dropRoCrossIfCompiled(cpu: *Cpu, b: *Block) void {
    if (!enabled) return;
    if (b.jx.st >= compiled) {
        const i = b.jx.st & slot_mask;
        const e = &pool(cpu)[i];
        if (e.owner != 0 and (e.page & page_ro_cross) != 0) {
            freeSlot(cpu, i, .other);
        }
    }
    if (cpu.priv.jit.ro_guest_slots != 0) {
        dropRoGuests(cpu, b, .other);
    }
}

pub fn invalidateRoCross(cpu: *Cpu) void {
    const st = &cpu.priv.jit;
    const nwords = (cpu.priv.lay.npool + 63) / 64;
    for (0..nwords) |w| {
        var bits = st.ro_cross_bits[w];
        while (bits != 0) : (bits &= bits - 1) {
            const i = (w << 6) + @ctz(bits);
            freeSlot(cpu, i, .other);
        }
    }
    clearXfer(cpu);
}

/// Second-chance clock: O(1) read+clear of `slot_ref[i]` (set by both
/// `enter()` and branchless `chainOut`, fixing `chainOut`'s clock blind spot).
fn referenced(cpu: *Cpu, i: usize) bool {
    const p = &cpu.priv.jit.slot_ref[i];
    if (p.* == 0) return false;
    p.* = 0;
    return true;
}

/// A free pool entry, evicting one (clock, second chance) if none is free.
fn allocSlot(cpu: *Cpu) usize {
    const st = &cpu.priv.jit;
    const npool: usize = cpu.priv.lay.npool;
    // Fast O(1) free-slot discovery via `live_bits` (avoids 296-byte-stride PoolEntry scan).
    const nwords = (npool + 63) / 64;
    const start_w: usize = (st.hand >> 6) % nwords;
    const start_b: u6 = @intCast(st.hand & 63);
    for (0..nwords + 1) |off| {
        const w = (start_w + off) % nwords;
        var free_m = ~st.live_bits[w];
        if (off == 0) free_m &= (~@as(u64, 0)) << start_b;
        const base = w << 6;
        if (base + 64 > npool) {
            const rem: u6 = @intCast(npool - base);
            free_m &= (@as(u64, 1) << rem) - 1;
        }
        if (free_m != 0) {
            const i = base + @ctz(free_m);
            st.hand = @intCast((i + 1) % npool);
            return i;
        }
    }
    // Pool is 100% live: run second-chance clock eviction.
    var tries: usize = 0;
    while (true) : (tries += 1) {
        const i = st.hand;
        st.hand = @intCast((i + 1) % npool);
        if (referenced(cpu, i) and tries < 2 * npool) continue; // second chance
        freeSlot(cpu, i, .clock);
        st.evictions += 1;
        return i;
    }
}

/// A compile (gathering a region, emitting its module, the host's compile
/// and the slot bookkeeping) is a window in which other CPUs need not wait
/// for this one's TLB flushes (kw_emu.h, "jit_busy / flush_all"):
/// nothing in it runs guest code or reads guest memory or a page table
/// (only struct kw_cpu: decoded ops, exec-TLB generations, the emit
/// buffer). Without atomics (one CPU) nobody sets flush_all, and these
/// are plain stores and loads.
inline fn windowOpen(cpu: *Cpu) void {
    @atomicStore(u32, &cpu.jit_busy, 1, .seq_cst);
}

/// End the window and do the flush another CPU asked for meanwhile, if
/// any. True if it did: every block revalidates, and the one `run` was
/// about to run may be gone, so `run` must look it up again before it runs
/// anything. (An interrupt raised meanwhile is taken where the interpreter
/// takes it, after that block.)
fn windowClose(cpu: *Cpu) bool {
    @atomicStore(u32, &cpu.jit_busy, 0, .seq_cst);
    if (@atomicRmw(u32, &cpu.flush_all, .Xchg, 0, .seq_cst) == 0) return false;
    cpu.flushAll();
    return true;
}

/// What `ready` decided for a pass through a block: interpret it, run its
/// compiled code, or neither: a compile asked `run` to look the block up
/// again first (`windowClose`).
pub const Go = enum { interp, compiled, again };

/// The interpreter's self-loop over b continues while `left >= limit`
/// (instead of `left >= b.ninsn`), so the JIT adds no work to that loop:
/// a compiled block (the interpreter finished a handed-back pass) stops at
/// once and re-enters through `enter`; a block counting towards its
/// threshold stops when the countdown runs out (charged by `loopDone`), so
/// the next pass is compiled; anything else keeps b.ninsn.
pub inline fn loopLimit(b: *const Block, is_compiled: bool, left: u64) u64 {
    if (is_compiled) return std.math.maxInt(u64);
    const s = b.jx.st;
    if (s == never) return b.ninsn;
    return @max(@as(u64, b.ninsn) + 1, left -| s);
}

/// The interpreter leaves b after `n` more instructions in its self-loop.
pub inline fn loopDone(b: *Block, n: u64) void {
    const s = b.jx.st;
    if (s != never and s < compiled) b.jx.st = @intCast(@max(1, s -| n));
}

/// Run `b`'s compiled code (`ready` returned .compiled) with `jl` extra
/// self-loop instructions allowed; returns (jl_left << 8) | code. Not
/// inlined: keeps the indirect call out of the interpreter's hot loop.
/// `run` has charged b in full; a region charges every further member it
/// enters against `jl` the same way, and `code` refers to `lastBlock`.
pub noinline fn enter(cpu: *Cpu, b: *Block, x: [*]u64, jl: u64) u64 {
    if (cpu.priv.hw_jit_entered == 0 and cpu.priv.hw_perm_base != 0) cpu.hwOnFirstJitEnter();
    const s = b.jx.st;
    const slot = s & slot_mask;
    const st = &cpu.priv.jit;
    st.slot_ref[slot] = 1; // referenced (second-chance clock)
    const tidx: u64 = tableSlot(slot);
    const boff: u64 = @intFromPtr(b) - @intFromPtr(cpu);
    const entry_m: u32 = @intCast((s >> member_shift) & xfer_entry_mask);
    const closed_bit: u64 = if (pool(cpu)[slot].page & page_closed != 0) slot_closed_bit else 0;
    const slot_tag: u64 = slot | closed_bit;
    if (tidx < (1 << 16) and boff < (1 << 23) and (boff & 7) == 0 and b.ninsn <= xfer_ninsn_mask) {
        const info = (boff >> 3) | (@as(u64, entry_m) << xfer_entry_shift) | (@as(u64, b.ninsn) << xfer_ninsn_shift) | (slot_tag << 32) | (tidx << 48);
        const xs = xferSet(b.pc);
        const set = &st.xfer[xs];
        if (set[0].pc != b.pc or set[0].info != info) {
            const epc = emptyXferPc(xs);
            const was_empty = set[0].pc == epc and set[1].pc == epc;
            if (set[0].pc == b.pc) {
                set[0].info = info;
            } else {
                set[1] = set[0];
                set[0] = .{ .pc = b.pc, .info = info };
            }
            const vpn = b.pc >> 12;
            st.xfer_pages[@intCast((vpn >> 6) & 15)] |= @as(u64, 1) << @intCast(vpn & 63);
            if (was_empty) {
                const n = st.xfer_log_n;
                if (n < xfer_log_cap) {
                    st.xfer_log[n] = @intCast(xs);
                    st.xfer_log_n = n + 1;
                } else {
                    st.xfer_log_n = xfer_log_cap + 1;
                }
            }
        }
    }
    st.entries += 1;
    std.debug.assert((@intFromPtr(b) >> 63) == 0);
    st.cur = @intFromPtr(b);
    st.cur_entry = @intCast((b.jx.st >> member_shift) & xfer_entry_mask);
    st.cur_base = b.pc & ~@as(u64, 0xfff);
    st.cur_slot = @intCast(slot_tag);
    st.cur_tidx = @intCast(tidx & 0xffff);
    const irqp: u64 = if (cpu.irq_pending) |p| @intFromPtr(p) else @intFromPtr(&st.zero);
    var next = slot;
    var budget = jl;
    while (true) {
        const result = stubs[next](@intFromPtr(x), @intFromPtr(cpu), irqp, budget);
        if (result & 0xff != code_chain) return result;

        next = st.cur_slot & cur_slot_mask;
        budget = result >> 8;
    }
}

/// Fast-resume entry from an already-validated `State.xfer` hit (e.g. post-`SVC #0`
/// or slice return): skips `xfer` rewrite, `xfer_pages` update, and `xfer_log`.
pub noinline fn enterXfer(cpu: *Cpu, b: *Block, slot_tag: u32, x: [*]u64, jl: u64) u64 {
    if (cpu.priv.hw_jit_entered == 0 and cpu.priv.hw_perm_base != 0) cpu.hwOnFirstJitEnter();
    const slot = slot_tag & cur_slot_mask;
    const st = &cpu.priv.jit;
    st.slot_ref[slot] = 1;
    st.entries += 1;
    std.debug.assert((@intFromPtr(b) >> 63) == 0);
    st.cur = @intFromPtr(b);
    st.cur_entry = @intCast((b.jx.st >> member_shift) & xfer_entry_mask);
    st.cur_base = b.pc & ~@as(u64, 0xfff);
    st.cur_slot = @intCast(slot_tag);
    st.cur_tidx = @intCast(tableSlot(slot) & 0xffff);
    const irqp: u64 = if (cpu.irq_pending) |p| @intFromPtr(p) else @intFromPtr(&st.zero);
    var next = slot;
    var budget = jl;
    while (true) {
        const result = stubs[next](@intFromPtr(x), @intFromPtr(cpu), irqp, budget);
        if (result & 0xff != code_chain) return result;

        next = st.cur_slot & cur_slot_mask;
        budget = result >> 8;
    }
}

/// Pool entry of the module whose code returned from `enter` (the entered
/// one, or the last one chained to): the region an exit left (`noteExit`).
pub inline fn lastSlot(cpu: *Cpu) u32 {
    return cpu.priv.jit.cur_slot & cur_slot_mask;
}

/// `enter` returned "handed back" (the interpreter finishes the pass).
pub inline fn handedBack(cpu: *Cpu) void {
    cpu.priv.jit.handbacks += 1;
}

/// The `fp_cap` entries of pc: its page number folded in, so that blocks at
/// the same offset of different pages (page-aligned functions) do not share
/// a set.
pub fn fpCapSet(cpu: *Cpu, pc: u64) *[fp_cap_ways]FpCap {
    const set: usize = @intCast(((pc >> 2) ^ (pc >> 12)) & (fp_caps / fp_cap_ways - 1));
    return cpu.priv.jit.fp_cap[set * fp_cap_ways ..][0..fp_cap_ways];
}

fn fpCapFind(cpu: *Cpu, pc: u64) ?*FpCap {
    for (fpCapSet(cpu, pc)) |*e| if (e.key == ~pc) return e;
    return null;
}

/// An entry of pc's set for the block at pc, which has none: one that holds
/// neither a live cap nor a young mark, the longest unused. Without one:
/// null, or (`force`) the one that ends first, unmarked if one is.
fn fpCapTake(cpu: *Cpu, pc: u64, now: u32, force: bool) ?*FpCap {
    var best: ?*FpCap = null;
    var best_rank: u64 = std.math.maxInt(u64);
    for (fpCapSet(cpu, pc)) |*e| {
        const ends = if (e.key == 0) 0 else @as(u64, e.until) + if (e.marked()) @as(u64, fp_mark_hold) else 0;
        const free = ends <= now;
        if (!free and !force) continue;
        const rank = ends | @as(u64, @intFromBool(!free)) << 40 | @as(u64, @intFromBool(!free and e.marked())) << 41;
        if (rank < best_rank) {
            best = e;
            best_rank = rank;
        }
    }
    const e = best orelse return null;
    e.* = .{ .key = ~pc, .until = now, .level = 2, .backoff = 0 };
    return e;
}

fn fpTime(insns: u64) u32 {
    return @truncate(insns >> fp_time_shift);
}

/// The cap on the FP level of modules that hold the block at pc, if one
/// holds now (as of the start of this `run`, when icount was last added to).
fn fpCapOf(cpu: *Cpu, pc: u64) ?*const FpCap {
    const e = fpCapFind(cpu, pc) orelse return null;
    return if (e.level < 2 and fpTime(cpu.icount) < e.until) e else null;
}

/// Highest FP level a module holding the block at pc may take now: 2 unless
/// a module with it failed its checks often, not long ago.
pub fn fpCap(cpu: *Cpu, pc: u64) u8 {
    return if (fpCapOf(cpu, pc)) |e| e.level else 2;
}

/// `level` lowered to the cap of the block at pc. `hold` then covers the
/// cap's end, unless it is the FP state that allows less.
pub fn fpCapped(cpu: *Cpu, pc: u64, level: u8, hold: *u32) u8 {
    const e = fpCapOf(cpu, pc) orelse return level;
    if (e.level <= level) hold.* = @max(hold.*, e.until);
    return @min(level, e.level);
}

/// Cap the block at pc at `level`. A cap that ran out and is needed again
/// soon holds four times as long, so a block whose values keep failing is
/// compiled a number of times that grows with the logarithm of the time it
/// runs; one whose last cap ran out longer ago than it held starts afresh.
fn fpLower(cpu: *Cpu, pc: u64, level: u8, now: u32) void {
    const e = fpCapFind(cpu, pc) orelse fpCapTake(cpu, pc, now, true).?;
    if (e.level == 2) {
        e.level = level; // new, or made by `fpMark`: the first cap
    } else if (now < e.until) {
        e.level = @min(e.level, level); // another step down of the same try
    } else {
        e.level = level;
        e.backoff = if (now - e.until > fpHold(e.backoff)) 0 else @min(e.backoff + 1, fp_backoff_max);
    }
    e.until = now +| fpHold(e.backoff);
}

fn fpHold(backoff: u8) u32 {
    return @as(u32, 1) << @intCast(fp_hold_shift - fp_time_shift + 2 * @as(u32, backoff));
}

/// The `fp_cap` entry of the block at pc to mark (`narrow`, `calls`), or null
/// while other blocks' young marks and live caps hold its set: blocks of a
/// module could take an entry from each other, and each time compile it.
fn fpMark(cpu: *Cpu, pc: u64, insns: u64) ?*FpCap {
    return fpCapFind(cpu, pc) orelse fpCapTake(cpu, pc, fpTime(insns), false);
}

/// State.fp_flag: the check of the FP state where a member starts, or that
/// of one op's result or of a run's (A64 vec.zig, FP check segments).
pub const fp_fail_entry = 1;
pub const fp_fail_value = 2;

/// After a hand-back from pool entry s in block b, `insns` instructions
/// retired so far: a failed FP check counts against its module; at
/// `fp_miss_limit` of them within 2^fp_window_shift instructions it is
/// compiled again at the start of the next `run` (`fpRelevel`; until then
/// its checks keep handing back). If the last one was a result's, at the
/// level it could have and with b marked to call the interpreter for such
/// results: a lower level's check passes none that a higher one's rejects.
/// If it was the FP state's (or b cannot be marked), one level lower
/// (`fpLower` caps its blocks). True if the
/// hand-back was a failed FP check (which `ivHandBack` must not count: an
/// entry check hands op 0 back, which may be a page-window site).
pub fn fpHandBack(cpu: *Cpu, s: u32, b: *const Block, insns: u64) bool {
    if (comptime ir_only) return false;
    const st = &cpu.priv.jit;
    if (st.fp_flag == 0) return false;
    const value = st.fp_flag == fp_fail_value;
    st.fp_flag = 0;
    const p = &pool(cpu)[s];
    if (p.owner == 0 or p.fp_level == 0) return true;
    const t: u32 = @truncate(insns >> 8);
    if (p.fp_miss == 0 or t -% p.fp_since >= 1 << (fp_window_shift - 8)) {
        p.fp_miss = 0;
        p.fp_since = t;
    }
    p.fp_miss +|= 1;
    if (p.fp_miss < fp_miss_limit or st.fp_again != 0) return true;
    st.fp_again = s + 1;
    if (value and table_ok) if (fpMark(cpu, b.pc, insns)) |e| {
        e.calls = 1;
        return true;
    };
    const lower = if (p.fp_level >= 3) 0 else p.fp_level - 1;
    for (p.members, p.member_op) |m, o| {
        if (m == 0) continue;
        const x = memberBlock(cpu, m);
        if (x.op != o) continue; // the table entry holds another block now
        fpLower(cpu, x.pc, lower, fpTime(insns));
    }
    return true;
}

/// After a hand-back before op `code`: the op whose check failed, which is a
/// later one when the ISA had it name the start of a run of ops that is run
/// again as a whole (A64 vec.zig, FP check segments). What counts per access
/// (`ivHandBack`) takes this op; what resumes, or counts the instructions
/// left to the interpreter, takes `code`.
pub inline fn missedOp(cpu: *Cpu, code: u32) u32 {
    if (comptime ir_only) return code;
    const st = &cpu.priv.jit;
    const m = st.miss_op;
    if (m == 0) return code;
    st.miss_op = 0;
    return m - 1;
}

/// After a hand-back at op `code` (`missedOp`) from pool entry s, b's own module. A
/// hand-back that per-access checks would not have (`iv_flag`: two groups
/// whose fills evict each other's TLB entry, or a vector load's group
/// across the end of a readable page) counts against the module; at `iv_miss_limit` the self-loop keeps no
/// windows (State.iv_trips) and the module is freed. A hand-back at an
/// access that windows would take (`iv_sites`) of a loop left without them
/// counts too; at `iv_up_limit` the loop is compiled again with windows (a
/// cluster check spanning a page end that the accesses themselves do not
/// cross misses on every pass, a window would not). A failed FP check
/// (`fp`, from `fpHandBack`) counts toward neither: an FP entry check
/// hands op 0 back, which may be a window site, and its own count lowers
/// the module's FP level.
pub fn ivHandBack(cpu: *Cpu, s: u32, b: *const Block, code: u32, fp: bool) void {
    if (comptime ir_only) return;
    const st = &cpu.priv.jit;
    const window = st.iv_flag != 0;
    st.iv_flag = 0;
    // The interpreter runs the pass: a fill's retry has made progress.
    st.fill_key = 0;
    // Only a self-loop's own module counts (a region's guest copy of the
    // loop hands its misses back, A64 mem.zig `loopHead`).
    if (fp or pool(cpu)[s].owner == 0 or slotOf(b) != s + 1) return;
    if (window) {
        pool(cpu)[s].iv_miss +|= 1;
        if (pool(cpu)[s].iv_miss < iv_miss_limit) return;
        ivEntry(st, b.pc).* = ivKey(b.pc) | iv_no | (ivFields(st, b.pc) & iv_passes);
        freeSlot(cpu, s, .other);
        return;
    }
    if (pool(cpu)[s].iv_sites >> @intCast(code) & 1 == 0) return;
    pool(cpu)[s].iv_up +|= 1;
    if (pool(cpu)[s].iv_up < iv_up_limit) return;
    ivEntry(st, b.pc).* = ivKey(b.pc) | iv_force | (ivFields(st, b.pc) & iv_passes);
    freeSlot(cpu, s, .other);
}

/// After a hand-back before op `code` from pool entry s in block b, `insns`
/// instructions retired so far: after a span check across a page end
/// (`span_flag`) the instructions left to the interpreter count against the
/// module; at `span_insns_limit` b keeps no span checks and the module is
/// compiled again at the start of the next `run` (`fpRelevel`).
pub fn spanHandBack(cpu: *Cpu, s: u32, b: *const Block, code: u32, insns: u64) bool {
    if (comptime ir_only) return false;
    const st = &cpu.priv.jit;
    if (st.span_flag == 0) return false;
    st.span_flag = 0;
    const p = &pool(cpu)[s];
    if (p.owner == 0) return true; // `ivHandBack` freed it
    const t: u16 = @truncate(insns >> 16);
    if (p.span_insns == 0 or t -% p.span_since >= 1 << (fp_window_shift - 16)) {
        p.span_insns = 0;
        p.span_since = t;
    }
    p.span_insns +|= @intCast(b.ninsn -| code);
    if (p.span_insns < span_insns_limit or st.fp_again != 0) return true;
    const e = fpMark(cpu, b.pc, insns) orelse {
        p.span_insns = 0;
        return true;
    };
    e.narrow |= cap_narrow;
    st.fp_again = s + 1;
    return true;
}

/// Adaptive `CAP_HW_MMU` fallback for coarse host page granularities
/// (`hw_gran > 4096`, e.g. macOS 16 KiB or Windows 64 KiB): when a `memory 1`
/// module repeatedly hands back on a supported guest memory op (`mem_supported`)
/// on fragmented 4 KiB guest pages whose `hw_perm[vpn] == 0`, mark the block
/// `cap_no_hw_mmu` and trigger a `fpRelevel` recompile using the software D-TLB
/// on `memory 0`. No-op on 4 KiB hosts (`hw_gran <= 4096`).
pub fn hwMmuHandBack(cpu: *Cpu, s: u32, b: *const Block, code: u32, insns: u64, fp_fail: bool, mem_supported: bool) void {
    if (cpu.priv.hw_gran <= 4096 or fp_fail or !mem_supported) return;
    const st = &cpu.priv.jit;
    if (st.caps & cap_hw_mmu == 0 or cpu.priv.hw_perm_base == 0) return;
    const p = &pool(cpu)[s];
    if (p.owner == 0 or (p.page & page_no_hw_mmu) != 0) return;
    const t: u16 = @truncate(insns >> 16);
    if (p.span_insns == 0 or t -% p.span_since >= 1 << (fp_window_shift - 16)) {
        p.span_insns = 0;
        p.span_since = t;
    }
    p.span_insns +|= @intCast(@max(@as(u32, 1), b.ninsn -| code));
    if (p.span_insns < hw_mmu_miss_limit or st.fp_again != 0) return;
    const e = fpMark(cpu, b.pc, insns) orelse {
        p.span_insns = 0;
        return;
    };
    e.narrow |= cap_no_hw_mmu;
    st.fp_again = s + 1;
}

/// Whether the block at pc is compiled without span checks.
pub fn narrowChecks(cpu: *Cpu, pc: u64) bool {
    const e = fpCapFind(cpu, pc) orelse return false;
    return (e.narrow & cap_narrow) != 0;
}

/// Whether the block at pc fell back from `memory 1` HW-MMU to software D-TLB
/// (`hw_gran > 4096` fragmented 4 KiB page adaptation).
pub fn hwMmuDisabled(cpu: *Cpu, pc: u64) bool {
    if (cpu.priv.hw_gran <= 4096) return false;
    const e = fpCapFind(cpu, pc) orelse return false;
    return (e.narrow & cap_no_hw_mmu) != 0;
}

/// Whether the FP ops of the block at pc call the interpreter for a result
/// that fails their check.
pub fn fpCalls(cpu: *Cpu, pc: u64) bool {
    const e = fpCapFind(cpu, pc) orelse return false;
    return e.calls != 0;
}

/// The block whose code returned from `enter`: the entered block, or the
/// region member it left from. The result code refers to that block.
/// Under `cap_relocatable`, compiled regions store the tagged 1-based negative
/// member index `-(m + 1)` (bit 63 == 1) in `State.cur` with a single `store`
/// and let `lastBlock` resolve `pool(cpu)[cur_slot].members[m]` here in native
/// Zig (zero `mul`, zero `pool` load inside compiled Wasm exit stubs).
pub inline fn lastBlock(cpu: *Cpu) *Block {
    const v = cpu.priv.jit.cur;
    if (v >> 63 != 0) {
        const m: usize = @intCast((0 -% v) - 1);
        const s = cpu.priv.jit.cur_slot & cur_slot_mask;
        return memberBlock(cpu, pool(cpu)[s].members[m]);
    }
    return @ptrFromInt(@as(usize, @intCast(v)));
}

/// The pool entry `enter` is about to run (for `noteExit`).
pub inline fn slotIndex(b: *const Block) u32 {
    return b.jx.st & slot_mask;
}

// ---- statistics (-Dkwemu-stats) ----------------------------------------------------

/// Indices into Stats.jit.jx.
pub const Jx = struct {
    /// Calls from `run` into compiled code.
    pub const entries = 0;
    /// Compiled passes that handed an op back to the interpreter.
    pub const handbacks = 1;
    /// Compiled passes that left through a side exit (regions' included) /
    /// the terminator (conditional branch, jal, goto) / a jalr terminator.
    /// With exit_stop and handbacks these add up to entries.
    pub const exit_side = 2;
    pub const exit_direct = 3;
    pub const exit_jalr = 4;
    /// The block run next after a compiled pass that left through an exit
    /// (not a stop): 5 + 4 * (left through a jalr terminator) + 2 * (same
    /// page) + (compiled).
    pub const next = 5;
    /// ... of which the same block again / a block that is never compiled.
    pub const next_self = 13;
    pub const next_never = 14;
    /// Region code: branches from one member into another (or itself) /
    /// to a member that was not valid (stale tgen, re-decoded) / to a
    /// member when the budget or a pending interrupt stopped it / to a pc
    /// that is no member (these return to `run`).
    pub const region_hops = 15;
    pub const region_stale = 16;
    pub const region_stop = 17;
    pub const region_out = 18;
    /// The compiled block run next after a compiled pass is a member of the
    /// region that was entered / a self-loop's own module / in another
    /// region (... of which the entered region was closed or full).
    pub const next_same_region = 19;
    pub const next_selfloop = 20;
    pub const next_other_region = 21;
    pub const next_other_full = 22;
    /// Region code: branches from one member towards a member on another
    /// page (counted at the branch site, before the checked entry).
    pub const region_cross = 23;
    /// Compiled passes stopped at a block's start: the budget did not
    /// cover the next pass or member, an interrupt was pending, or a
    /// member's checked entry failed (code_done_stop); or a page-window
    /// probe missed and filled the TLB (code_retry).
    pub const exit_stop = 24;
    /// ... of exit_side: side exits of a region member (code_done_side).
    pub const exit_side_region = 25;
    /// How a compiled pass left (Xr) by the block `run` looked up next
    /// (Nx): next_by + n_nx * reason + class. Counted for every pass but
    /// hand-backs, unless `run` returned first (budget used up, interrupt
    /// pending), so a row adds up to at most its exit counter.
    pub const next_by = 26;
    pub const n_nx = 7;
    /// Lazy state (A64: NZCV) materialised by compiled code, by where
    /// (`Emit.site`): an exit to `run` or a hand-back, a self-loop's or
    /// member's own back edge, a branch to another member, right after a
    /// producer whose result reaches the member's end, before a call of the
    /// interpreter (and MRS NZCV).
    pub const sync_site = next_by + 4 * n_nx;
    pub const n_sites = 5;
    /// Pool entries freed (modules given back to the host), by `Why`.
    pub const free_why = sync_site + n_sites;
    pub const end = free_why + 5;
};

/// -Dkwemu-stats: counters of module format v2 and chaining, in the unused
/// tail of JitStats.hb (indices past every op kind): transfers between
/// modules (`chainOut`), "done" exits that returned to `run` all the
/// same (not compiled, budget, interrupt, ...), and branches between the
/// clusters of a v2 module (`transferV2`).
pub const Cx = struct {
    pub const base = 160;
    pub const chained = 0;
    pub const chain_left = 1;
    pub const v2_xfer = 2;
    /// Loads that crossed a page end and ran on (`tlbCheckSplit`).
    pub const split = 3;
    /// Loads that missed the data TLB within a page and ran on (`Cpu.jitLoadSplit`).
    pub const fill = 4;
    /// A64 page windows: probe misses whose fill at the exit worked, and
    /// those whose fill failed (the pass handed back; Cpu.jitWindowFill).
    pub const iv_fill = 5;
    pub const iv_fill_fail = 6;
};

/// Most bytes of one access through `tlbCheckSplit` (Cpu.jitLoadSplit's
/// buffer).
pub const split_max = 64;

/// Exit reasons of Jx.next_by.
pub const Xr = enum(u32) { side, direct, jalr, stop };

/// Classes of the block run next, in Jx.next_by (the first that holds):
/// the block left, again / never compiled / not compiled yet / compiled:
/// a member of the region left / a self-loop's own module / in another
/// region, and the region left could still grow / ... and the region left
/// is closed or full.
pub const Nx = enum(u32) { self, never, interp, same_region, selfloop, other, other_full };

inline fn jx(cpu: *Cpu, i: usize, n: u64) void {
    if (kwemu.stats_on) cpu.priv.stats.jit.jx[i] += n;
}

// ---- wasm encoding -------------------------------------------------------------------

/// wasm opcodes (imported from standalone Zig package `kwemu-wasm-emit`)
pub const W = @import("kwemu_wasm_emit").W;

/// The generated function's parameters (locals 0..3); every other local is
/// the ISA's (`I.locals`).
pub const l_x = 0;
pub const l_cpu = 1;
pub const l_irq = 2;
pub const l_jl = 3;

pub const priv_off = @offsetOf(Cpu, "priv");
pub const tlb_r_off = priv_off + @offsetOf(@FieldType(Cpu, "priv"), "tlb_r");
pub const tlb_w_off = priv_off + @offsetOf(@FieldType(Cpu, "priv"), "tlb_w");
pub const hw_perm_base_off = priv_off + @offsetOf(@FieldType(Cpu, "priv"), "hw_perm_base");
pub const hw_va_limit_off = priv_off + @offsetOf(@FieldType(Cpu, "priv"), "hw_va_limit");
/// Data-TLB index mask applied to (va >> 8) ^ ((va >> 15) & dtlb_hi_mask): (entries - 1) * 16-byte entries.
const dtlb_len = @typeInfo(@FieldType(@FieldType(Cpu, "priv"), "tlb_r")).array.len;
const dtlb_mask: u64 = (dtlb_len - 1) << 4;
/// Matches kwemu.dtlbIdx: ((vpn >> 15) << 8) << 4 == (va >> 15) & 0x3f000 (VA bits 27..32 -> index bits 8..13).
const dtlb_hi_mask: u64 = dtlb_mask & ~@as(u64, 0xfff);

const blocks_off = kwemu.Layout.blocks;
const tlb_x_off = priv_off + @offsetOf(@FieldType(Cpu, "priv"), "tlb_x");
const XTlb = @typeInfo(@FieldType(@FieldType(Cpu, "priv"), "tlb_x")).array.child;
/// Exec-TLB sets (2 ways each).
const xtlb_sets = @typeInfo(@FieldType(@FieldType(Cpu, "priv"), "tlb_x")).array.len / 2;
pub const jit_off = priv_off + @offsetOf(@FieldType(Cpu, "priv"), "jit");
const lay_pool_off = priv_off + @offsetOf(@FieldType(Cpu, "priv"), "lay") + @offsetOf(kwemu.Layout, "pool");
const pool_members_off = if (enabled) @offsetOf(PoolEntry, "members") else 0;
const pool_member_op_off = if (enabled) @offsetOf(PoolEntry, "member_op") else 0;
const jst_off = @offsetOf(Block, "jx") + @offsetOf(BlockState, "st");
/// Byte offset of `cpu.priv.a64.epoch_ptr` and `seen_epoch` when targeting A64 (`null` for other ISAs).
const a64_epoch_ptr_off: ?u64 = if (@hasField(@FieldType(Cpu, "priv"), "a64") and
    @hasField(@FieldType(@FieldType(Cpu, "priv"), "a64"), "epoch_ptr"))
    priv_off + @offsetOf(@FieldType(Cpu, "priv"), "a64") + @offsetOf(@FieldType(@FieldType(Cpu, "priv"), "a64"), "epoch_ptr")
else
    null;
const a64_seen_epoch_off: ?u64 = if (@hasField(@FieldType(Cpu, "priv"), "a64") and
    @hasField(@FieldType(@FieldType(Cpu, "priv"), "a64"), "seen_epoch"))
    priv_off + @offsetOf(@FieldType(Cpu, "priv"), "a64") + @offsetOf(@FieldType(@FieldType(Cpu, "priv"), "a64"), "seen_epoch")
else
    null;
/// Matches `a64/tier.zig`'s `multi_cpu`: true when cross-CPU code epoch polling is active.
const a64_multi_cpu: bool = core.smp or builtin.is_test;

/// Region locals (`I.l_region` ..+3): `br_table` index of the code to run
/// next (2 m = member m's checked entry, 2 m + 1 = member m itself; see
/// `emitMembers`), the address of the member being run (stored to
/// cpu.jit.cur on exit), the tgen of a member while its checked entry tests
/// it, and the members checked in this run of the function (a bit per
/// position, `checkedEntry`).
pub const n_region_locals = 4;

pub const Error = error{ Unsupported, Overflow };

// ---- regions -------------------------------------------------------------------------
//
// A compiled module holds a region: up to `max_members` decoded blocks
// (members), on any number of pages, not just one block. Guest registers
// stay in wasm locals across the whole region: a member that leaves through
// its terminator (an indirect jump compares its target against every
// member's pc) or a side exit towards a member (itself included) continues
// there inside the module, through a `loop` over a `br_table`. The table has
// two entries per member: its checked entry (the checks below, then the
// member) and the member itself (only for the member `run` entered; an
// indirect jump to the start of the member being run continues in the
// member's own loop). A branch site only sets the index and branches to the
// loop, so a module carries the checks once per member, not once per branch
// site and target. Only exits to other pcs, hand-backs and stops return to
// `run`.
//
// Home and guest members: a block's `st` names one region, its home, and
// `run` enters the block only through that module. A region may also hold
// copies of blocks whose home is another region (guests). A member's code
// depends only on its decoded ops, so a copy is exact as long as the block
// still holds the same decode; the checks below do not look at `st`.
//
// Entering a member: `run` looked the entered block up, so it is valid
// under its page's current exec-TLB fill. A branch to a member m (from any
// member, m itself included) goes through m's checked entry:
//  - blocks[m].op is the op number m had when the module was emitted.
//    Members' ops are in the tenured ring (kwemu.zig, `tenure`), numbered
//    on for good, and a re-decode gives a block nursery ops (another
//    number), so this is "still the same decode".
//  - m is valid under the current fill of its own page: blocks[m].tgen
//    is the generation of one of the two exec-TLB entries of m's page's
//    set, exactly what `lookup` checks. Nothing in compiled code changes
//    the exec TLB or a block (stores into code hand back), so a check made
//    here holds until the function returns: these two are made at the
//    first entry into m in a run of the function only (l_g has a bit per
//    member checked; the entered member's is set), and again after an
//    interpreter call that stored into decoded code or ran IC IVAU
//    (`forgetChecks`).
//  - like `run`: the budget covers all of m (jl >= its instructions) and
//    `I.poll` says nothing stops it (no interrupt pending; on A64 SMP, no
//    code changed by another CPU).
// Then it charges m in full and enters it; a side exit first refunds the
// rest of the member it leaves, so `jl` stays exact. Every member entry
// polls, so the irq word is read at least every 64 instructions. If a check
// fails, the module returns "done" with pc = the member's start, and `run`
// takes over (looks it up, revalidates or re-decodes it). `cpu.jit.cur`
// names the member a hand-back came from (`lastBlock`). Nothing in compiled
// code frees or reuses a slot or rewrites a block (only `run` does, between
// entries), so a region never outlives its members while it runs.
//
// The emitted code depends on pc, the raw instruction bits, cpu-relative
// layout offsets, the members' block-table positions and op indices, never
// on other host addresses, generations or the pool entry: a revalidated member
// keeps its code. Regions are formed when a block gets hot (`compile`):
// that block, the members of an open region of its page that has room
// (replaced; with chaining, only regions with one live home or stale
// code in that block's slot), the blocks of its page that have counted a
// quarter of the threshold (`pageWarm`: otherwise each of them, when hot,
// compiles the region again), then blocks reachable from those through
// branch and call-return targets (`I.targets`) that are already decoded,
// valid under their page's current fill and not compiled elsewhere, on any
// page, in breadth-first order.
// They grow later along hot exits (`noteHot`): a block compiled in another
// region (a self-loop's own module included), on any page, that `run`
// often enters right after the region left joins it as a guest. A member that is re-decoded only loses its own
// entry (`dropMember`); copies of it in other regions fail the op check
// from then on. A region is freed when no home member is left (a member
// re-decoded, or its ops dropped from the tenured ring), when the clock
// evicts it, when it is grown (replaced) or on a cache reset; a nursery
// reset leaves it alone.

/// The blocks of a region being compiled (indices into cpu.blocks();
/// [0] is the block that got hot) and its emission state.
pub const Region = struct {
    cpu: *Cpu,
    n: usize = 0,
    idx: [max_members]u32 = undefined,
    /// Member being emitted, and number of members in the current `emitMembersOf` list.
    cur: usize = 0,
    k: usize = 0,
    /// Nesting levels of the dispatch loop, the optional shared indirect-BR
    /// (`$shared_br`) and shared `RET X30` (`$shared_ret`) dispatch blocks (0
    /// when absent), and the current member's loop.
    top: u32 = 0,
    br_block: u32 = 0,
    ret_block: u32 = 0,
    ret_split: usize = 0,
    self: u32 = 0,
    /// v2 (`emitRegionV2` sets them): per member, its cluster (function 1 +
    /// cluster holds it), its position in that function's `br_table`, and the
    /// cluster currently being emitted (read by `beginRegion`).
    cl: [max_members]u8 = undefined,
    pos: [max_members]u8 = undefined,
    cur_cl: u8 = 0,
    /// Byte offset in `State.buf` of each member's 5-byte padded `b.op`
    /// i32.const in `checkedEntry`, patched after `tenure` succeeds (0 when
    /// `checkedEntry` omitted the op check under `CAP_RO_ZERO_SMC`).
    op_patch: [max_members]usize = @splat(0),
    /// Pool entry being grown/replaced by `install`, if any (used by
    /// `isHomeMember` to identify members that will live at home in this slot).
    grow_slot: ?u32 = null,

    pub fn block(rg: *const Region, m: usize) *const Block {
        return &rg.cpu.blocks()[rg.idx[m]];
    }
    /// Member whose block starts at pc.
    pub fn memberAt(rg: *const Region, pc: u64) ?usize {
        for (0..rg.n) |m| {
            if (rg.block(m).pc == pc) return m;
        }
        return null;
    }
    /// True iff member `m` will be a home member of the newly installed slot
    /// (so `cur.jx.st >> 16` will match `m` on re-entry into this module).
    pub fn isHomeMember(rg: *const Region, m: usize) bool {
        const x = rg.block(m);
        return x.jx.st < compiled or (rg.grow_slot != null and slotOf(x) == rg.grow_slot.? + 1);
    }
};

/// PoolEntry.page flags (upper bits above 36-bit virtual page number):
/// - bit 63: the region takes no further members (`page_closed`).
/// - bit 62: compiled with `ro_sealed = true` (`CAP_RO_ZERO_SMC`).
/// - bit 61: `ro_sealed` region spans > 1 virtual page (`page_ro_cross`).
/// - bit 60: `ro_sealed` region holds at least one guest member (`page_ro_has_guest`).
const page_closed: u64 = 1 << 63;
const page_ro_sealed: u64 = 1 << 62;
const page_ro_cross: u64 = 1 << 61;
const page_ro_has_guest: u64 = 1 << 60;
const page_no_hw_mmu: u64 = 1 << 59;
const page_hw_exact: u64 = 1 << 58;
const page_no_inline: u64 = 1 << 57;
const page_has_ras: u64 = 1 << 56;
const page_flags_mask: u64 = page_closed | page_ro_sealed | page_ro_cross | page_ro_has_guest | page_no_hw_mmu | page_hw_exact | page_no_inline | page_has_ras;

pub inline fn isNoInlineBlock(cpu: *const Cpu, b: *const Block) bool {
    if (b.jx.st < compiled) return false;
    return (pool(cpu)[b.jx.st & slot_mask].page & page_no_inline) != 0;
}

/// Invalidate and deopt every compiled pool slot tagged `page_hw_exact`
/// (e.g. when a coarse host transitions from homogeneous to mixed 4 KiB
/// sub-page protection via `mprotect`). Leaves non-exact slots untouched.
pub fn invalidateExactBlocks(cpu: *Cpu) void {
    if (!enabled) return;
    var dropped = false;
    const st = &cpu.priv.jit;
    const nwords = (cpu.priv.lay.npool + 63) / 64;
    for (0..nwords) |w| {
        var bits = st.hw_exact_bits[w];
        while (bits != 0) : (bits &= bits - 1) {
            const i = (w << 6) + @ctz(bits);
            freeSlot(cpu, i, .other);
            dropped = true;
        }
    }
    if (dropped) clearXfer(cpu);
}
/// Bit 15 of `State.cur_slot` and `Xfer.info[32..47]`: this slot is closed
/// (`page_closed`), letting `chainOut` skip growth checks without loading
/// `PoolEntry`.
pub const slot_closed_bit: u32 = 0x8000;
pub const cur_slot_mask: u32 = 0x7fff;

/// `st` of member m of the region in pool entry i (without ref_bit).
inline fn memberSt(i: usize, m: usize) u32 {
    return compiled | (@as(u32, @intCast(m)) << member_shift) | @as(u32, @intCast(i));
}

/// Whether block c is valid under the current exec-TLB fill of its page
/// (what `lookup` checks).
fn current(cpu: *Cpu, c: *const Block) bool {
    return c.tgen != 0 and c.tgen == cpu.execGenOf(c.pc);
}

fn addMember(rg: *Region, i: u32) void {
    for (rg.idx[0..rg.n]) |j| if (j == i) return;
    rg.idx[rg.n] = i;
    rg.n += 1;
}

/// The JIT for one ISA. `I` is a namespace of hooks; the core calls nothing
/// else of the ISA:
///
///   Op, Use                     the ISA's 16-byte op type; register usage,
///                               with `fn add(*Use, Use)`
///   EmitExt                     the ISA's per-module emission state
///                               (`Emit.x`), default-initialised
///   l_npc, l_code, l_va, l_e    i64 locals the core uses: next pc, result
///                               code, a data address and its TLB entry
///   l_region                    first of `n_region_locals` i64 locals,
///                               declared by `locals` when `region`
///   ops(cpu, b) []const Op      b's ops (b.n of them, terminator last)
///   slots(b) u32                op-arena slots b uses (ops and anything
///                               the ISA keeps after them; `tenure`)
///   supported(o) bool           translated (else handed back before it)
///   blockUse(ops) Use           usage of a translated prefix
///   beginModule(e, cpu, b, rg) (optional)
///                               before anything of a module is emitted
///   beginMember(e, ops)         a block's or member's code starts (ops: its
///                               translated prefix): reset per-member state
///   helperCount(e, use) u32     helper functions the module needs (type
///                               1, after f; the core adds an i32 global)
///   locals(e, region)           the local declarations after the params
///   prologue(e, use), epilogue(e, use)
///                               load / write back the registers (the core
///                               then stores l_npc to x[32])
///   emitHelpers(e)              the helper function bodies
///   emitOp(e, o, k, pc, b, self_loop)
///   nextPc(o, pc) u64           pc of the next op in block order
///   selfLoop(last, b) bool      b's terminator `last` branches to b.pc
///   isBackwardLoopBranch(last, b) bool (optional)
///                               b's terminator `last` is an intra-function
///                               backward branch (loop latch) within 4 KiB
///   targets(o, b) [2]?u64       pcs op o of member b may continue at that
///                               may join its region (branch targets, call
///                               return sites)
///   memberTail(e, rg, b, last)  after member b's terminator: branch to the
///                               members it may continue at (`toMember`,
///                               `targetIf`); falls through to "leave"
///   indirect(last) bool         statistics: an indirect-jump terminator
///   poll(e)                     push an i32, nonzero: stop at this block
///                               or member start (interrupt pending, ...)
///   sync(e)                     before every branch that leaves the
///                               current straight-line code (an exit, a
///                               member transfer, a back edge): make
///                               ISA state that lives in emit-time
///                               knowledge (lazy flags) architectural in
///                               its locals, on that path only
///   syncHead(e) (optional)      instead of sync before a branch back to the
///                               start of the block or member being emitted
///                               (a loop head): may skip state that is dead
///                               there
pub fn Jit(comptime I: type) type {
    return struct {
        const Op = I.Op;
        const Use = I.Use;

        const BranchKind = enum { none, side, term };

        inline fn condBranchKind(o: Op) BranchKind {
            const H = @TypeOf(o.h);
            if (comptime @hasField(H, "bcond") and @hasField(H, "bcond_x") and
                @hasField(H, "cbz") and @hasField(H, "cbz_x") and
                @hasField(H, "tbz") and @hasField(H, "tbz_x"))
            {
                return switch (o.h) {
                    .bcond_x, .cbz_x, .tbz_x => .side,
                    .bcond, .cbz, .tbz => .term,
                    else => .none,
                };
            }
            return .none;
        }

        /// Profile-guided edge priority score (`0..255`) for target `ti` of op `o`
        /// (at index `k` in block `m`): `255` for unconditional edges, `13..255` for
        /// profiled hot conditional edges (`>= 5%`), `1..2` for unprofiled/lukewarm,
        /// `0` for strongly cold (`< 2%` with `>= 8` samples -> excluded!).
        fn edgeScore(prof: *const trace_prof.Table, m: *const Block, o: Op, k: usize, ti: usize) u8 {
            return switch (condBranchKind(o)) {
                .none => 255,
                .side => trace_prof.edgeScore(prof, trace_prof.branchKey(m.pc, m.endPc(), k, false), true),
                .term => trace_prof.edgeScore(prof, trace_prof.branchKey(m.pc, m.endPc(), k, true), ti == 0),
            };
        }

        pub const Emit = struct {
            buf: *[buf_size]u8,
            pos: usize = 0,
            ok: bool = true,
            mem32: bool,
            /// The kernel's memory is shared (cap_shared): the import says so.
            shared: bool = false,
            /// Host guarantees only 1 guest vCPU is active (`cap_up`): elides guest
            /// SMP `0xfe` atomics/fences, enables `memoSymLoad`, and skips cross-CPU
            /// `a64.epoch_ptr` polling even on `-Dkwemu-atomics=true` SMP kernels.
            up: bool = false,
            /// The module imports the kernel's function table (cap_table).
            table: bool = false,
            /// The engine compiles SIMD (cap_simd).
            simd: bool = false,
            /// Host `relaxed_dot_i8x16_i7x16_add_s` computes exact signed i8*i8 (cap_sdot & cap_simd).
            sdot: bool = false,
            wide_mul: bool = false,
            /// Emit position-independent Wasm (cap_relocatable): never bake
            /// `@intFromPtr(cpu)` or absolute guest VAs into load/store offsets or constants.
            relocatable: bool = false,
            /// Emit PC-base-relative guest VAs (`l_pc_base +% (pc -% pc_base)`),
            /// enabled automatically whenever `relocatable` is true so PIE/ASLR
            /// binaries produce byte-for-byte identical Wasm across load addresses.
            pic_pc: bool = false,
            /// 4 KiB page base of member 0 (`b0.pc & ~0xfff`) for `pic_pc` deltas.
            pc_base: u64 = 0,
            /// Raw physical Wasm local index holding runtime `pc_base` (`i64`, 0 if unused).
            pc_base_loc: u32 = 0,
            /// Remapped final Wasm local index of `pc_base` after `finalizeFnBody` (`0xffff` if unused).
            pc_base_final: u16 = 0xffff,
            /// True when the module spans > 1 virtual page (`pc_base` loaded from `PoolEntry.page << 12`).
            pc_base_cross: bool = false,
            /// Temporarily true around non-loop `I.poll(e)` sites (`chainOut`/`$xfer_exit`,
            /// `checkedEntryPrePrologue`, acyclic `checkedEntry`) so `irqWord` emits a
            /// plain aligned `i32.load` instead of `i32.atomic.load` (`LDAR` acquire barrier).
            plain_irq_poll: bool = false,
            /// Single-pass FastJIT mode (cap_fast_jit): compact locals & regions.
            fast_jit: bool = false,
            /// Skip emitting `metadata.code.branch_hint` (cap_no_branch_hint).
            no_branch_hint: bool = false,
            /// Multi-memory hardware MMU guest VA aperture (`memory 1`, cap_hw_mmu & cap_mem32).
            hw_mmu: bool = false,
            /// Exact 4 KiB hardware-MMU mode (`cap_hw_mmu_exact`, with `hw_mmu`).
            hw_mmu_exact: bool = false,
            /// Drop software `l_jl` countdown/refund/pack in loops (`cap_no_budget`).
            no_budget: bool = false,
            /// Relaxed fast-FP mode (`cap_fast_fp`, consumed by `src/a64/jit/`).
            fast_fp: bool = false,
            /// Immutable RO `.text` zero-SMC sealing enabled (`cap_ro_zero_smc`).
            ro_zero_smc: bool = false,
            /// Omit V8 `if (cpu == 0)` warmup shims (`cap_no_warm`).
            no_warm: bool = false,
            /// True while emitting a private v2 cluster function in `mem32` mode
            /// whose finalized params are `(i32, i32, i32, i64, i32 [, v128...])`.
            priv_mem32: bool = false,
            /// Raw physical Wasm local index of the native `i32` dispatch index
            /// (`2 * pos + unchecked`, 0 when unused).
            entry32: u32 = 0,
            /// Raw physical Wasm local index of the prologue-hoisted pointer to
            /// `&pool(cpu)[cur_slot & cur_slot_mask]` (`i32` on `mem32`, `i64` on
            /// `mem64`; 0 when unused), eliminating per-site `mul` + `cur_slot`
            /// loads inside relocatable `emitStaleCheck` and `emitRasPush`.
            pool_ptr: u32 = 0,
            /// True for this module/region iff `ro_zero_smc` and every member block is RO-sealed.
            ro_sealed: bool = false,
            /// True if this module emitted at least one `emitRasPush` (bakes a home
            /// return-site `boff` for unchecked `State.ras` re-entry; sets `page_has_ras`).
            has_ras_push: bool = false,
            /// The module's register usage (what its prologue loads), from
            /// before the prologue on.
            use: ?*const Use = null,
            /// Open blocks/loops/ifs; the exit block is the outermost.
            nest: u32 = 0,
            /// Highest local index the code got, set or teed so far (an ISA
            /// may declare only the locals up to it).
            top: u32 = 0,
            /// Emitting the members of a region (see `emitMembers`).
            rg: ?*Region = null,
            /// The ISA's emission state.
            x: I.EmitExt = .{},
            /// Statistics: which kind of site the next `I.sync` serves
            /// (Jx.sync_site + site).
            site: u8 = 0,
            /// Emitting a v2 region (`emitRegionV2`): member m is function
            /// 1 + m, and a branch to another member stores the running
            /// member's registers and calls that function.
            v2: bool = false,
            /// Tail calls between modules and between v2 members (cap_tail).
            tail: bool = false,
            /// Shared `$fp_fail` trampoline block open at nest 2 (`emitModuleClosed`).
            fp_tramp: bool = false,
            /// Nesting level of a single-block self-loop's `loop` block.
            loop_nest: u32 = 0,
            /// Bitmask of target clusters reached via `transferV2` in the current v2 cluster.
            v2_xfer_mask: u32 = 0,
            /// True if any `transferV2` in the current v2 cluster targets a member at `pos != 0`.
            v2_xfer_has_pos: bool = false,
            /// cap_chain usable (State.chain): `chainOut` at every exit.
            chain: bool = false,
            /// Where the body of function 0 starts (its locals) while that
            /// body is emitted, else 0: only its `if`s are hinted.
            body: usize = 0,
            /// The `if`s of that body hinted unlikely so far. Their offsets in
            /// the body wait as u16 at the end of `buf`, the first one last,
            /// until `hintSection` builds the section from them; a module
            /// whose code grows into them goes without hints.
            nhints: usize = 0,
            /// Bytes of the module's branch hint section.
            hint_len: usize = 0,
            /// `nhints` index where the current function body began (enforces
            /// strictly increasing per-function offsets in `hintAt`).
            fn_hint_start: u16 = 0,
            /// Byte offset (`pos | (consumed << 15)`) and `nest` level of the
            /// innermost open `W.@"if"` (for dynamic `trace_prof` branch hinting).
            last_if_pos: u16 = 0,
            last_if_nest: u8 = 0,
            /// Offsets of reserved 5-byte SLEB `i64.const (max(1, size >> 10) << chain_grow_shift)`
            /// immediates in `chainOut` (`can_grow`), patched once code size is known.
            kb_patch: if (ir_only) void else [max_members]usize = if (ir_only) {} else undefined,
            n_kb_patch: u8 = 0,

            pub fn init(c: *Cpu, region: ?*Region) Emit {
                const st = &c.priv.jit;
                const has_simd = st.caps & cap_simd != 0;
                const has_hw_mmu = st.caps & cap_mem32 != 0 and st.caps & cap_hw_mmu != 0 and c.priv.hw_perm_base != 0 and c.priv.hw_gran != 0;
                return .{
                    .buf = &st.buf,
                    .mem32 = st.caps & cap_mem32 != 0,
                    .shared = st.caps & cap_shared != 0,
                    .up = st.caps & cap_up != 0,
                    .table = st.caps & cap_table != 0,
                    .simd = has_simd,
                    .sdot = has_simd and st.caps & cap_sdot != 0,
                    .wide_mul = st.caps & cap_wide_mul != 0,
                    .relocatable = st.caps & cap_relocatable != 0,
                    .pic_pc = false,
                    .fast_jit = st.caps & cap_fast_jit != 0,
                    .no_branch_hint = st.caps & cap_no_branch_hint != 0,
                    .hw_mmu = has_hw_mmu,
                    .hw_mmu_exact = has_hw_mmu and st.caps & cap_hw_mmu_exact != 0,
                    .no_budget = st.caps & cap_no_budget != 0,
                    .fast_fp = st.caps & cap_fast_fp != 0,
                    .ro_zero_smc = st.caps & cap_ro_zero_smc != 0,
                    .no_warm = st.caps & cap_no_warm != 0,
                    .rg = region,
                    .chain = st.chain,
                    .tail = st.caps & cap_tail != 0,
                };
            }

            pub fn op(e: *Emit, b: u8) void {
                if (b == W.@"else" and e.last_if_nest == e.nest) {
                    e.last_if_pos |= 0x8000;
                }
                if (e.pos < buf_size) {
                    e.buf[e.pos] = b;
                    e.pos += 1;
                } else e.ok = false;
            }
            pub fn ops(e: *Emit, bs: []const u8) void {
                for (bs) |b| e.op(b);
            }
            pub fn uleb(e: *Emit, v0: u64) void {
                var v = v0;
                while (true) {
                    const b: u8 = @truncate(v & 0x7f);
                    v >>= 7;
                    if (v == 0) return e.op(b);
                    e.op(b | 0x80);
                }
            }
            pub fn sleb(e: *Emit, v0: i64) void {
                var v = v0;
                while (true) {
                    const b: u8 = @truncate(@as(u64, @bitCast(v)) & 0x7f);
                    v >>= 7;
                    if ((v == 0 and b & 0x40 == 0) or (v == -1 and b & 0x40 != 0)) return e.op(b);
                    e.op(b | 0x80);
                }
            }
            /// Patch a 5-byte padded signed LEB128 i32 at `at`.
            pub fn patchSleb32(buf: *[buf_size]u8, at: usize, v0: i32) void {
                var v: i64 = v0;
                for (0..5) |i| {
                    const b: u8 = @truncate(@as(u64, @bitCast(v)) & 0x7f);
                    v >>= 7;
                    buf[at + i] = if (i < 4) b | 0x80 else b;
                }
            }
            /// A 5-byte (padded) u32 LEB placeholder; returns its position.
            pub fn reserve(e: *Emit) usize {
                const at = e.pos;
                e.ops(&.{ 0x80, 0x80, 0x80, 0x80, 0x00 });
                return at;
            }
            /// Patch a placeholder with the byte count from after it to the end.
            pub fn patch(e: *Emit, at: usize) void {
                if (!e.ok) return;
                var v: u32 = @intCast(e.pos - at - 5);
                for (0..5) |i| {
                    e.buf[at + i] = @as(u8, @truncate(v & 0x7f)) | (if (i < 4) @as(u8, 0x80) else 0);
                    v >>= 7;
                }
            }
            /// The CPU whose block is being compiled (the owner of `buf`).
            pub fn cpu(e: *const Emit) *Cpu {
                const priv: *@FieldType(Cpu, "priv") = @alignCast(@fieldParentPtr("jit", @as(*State, @alignCast(@fieldParentPtr("buf", e.buf)))));
                return @alignCast(@fieldParentPtr("priv", priv));
            }
            pub fn k64(e: *Emit, v: u64) void {
                e.op(W.i64_const);
                e.sleb(@bitCast(v));
            }
            /// A SIMD instruction (prefix 0xfd, opcode as a u32 LEB).
            pub fn vop(e: *Emit, code: u32) void {
                e.op(0xfd);
                e.uleb(code);
            }
            /// A SIMD lane instruction (extract/replace_lane) with its lane.
            pub fn vlane(e: *Emit, code: u32, lane: u8) void {
                e.vop(code);
                e.op(lane);
            }
            pub fn k32(e: *Emit, v: i32) void {
                e.op(W.i32_const);
                e.sleb(v);
            }
            pub fn get(e: *Emit, l: u32) void {
                const rl = if (@hasDecl(I, "mapLocal")) I.mapLocal(e, l) else l;
                if (rl > e.top) e.top = rl;
                e.op(W.local_get);
                e.uleb(rl);
            }
            pub fn set(e: *Emit, l: u32) void {
                const rl = if (@hasDecl(I, "mapLocal")) I.mapLocal(e, l) else l;
                if (rl > e.top) e.top = rl;
                e.op(W.local_set);
                e.uleb(rl);
            }
            pub fn tee(e: *Emit, l: u32) void {
                const rl = if (@hasDecl(I, "mapLocal")) I.mapLocal(e, l) else l;
                if (rl > e.top) e.top = rl;
                e.op(W.local_tee);
                e.uleb(rl);
            }
            /// Raw physical local access (bypasses `I.mapLocal`, for `e.entry32`).
            pub fn getRaw(e: *Emit, rl: u32) void {
                if (rl > e.top) e.top = rl;
                e.op(W.local_get);
                e.uleb(rl);
            }
            pub fn setRaw(e: *Emit, rl: u32) void {
                if (rl > e.top) e.top = rl;
                e.op(W.local_set);
                e.uleb(rl);
            }
            pub fn teeRaw(e: *Emit, rl: u32) void {
                if (rl > e.top) e.top = rl;
                e.op(W.local_tee);
                e.uleb(rl);
            }
            pub fn hasPtrs(e: *const Emit) bool {
                return e.mem32 and @hasDecl(I, "hasPtrs") and I.hasPtrs(e);
            }
            pub fn ptrX(e: *Emit) void {
                if (e.hasPtrs()) e.get(I.lX32()) else {
                    e.get(l_x);
                    e.addr();
                }
            }
            pub fn ptrCpu(e: *Emit) void {
                if (e.hasPtrs()) e.get(I.lCpu32()) else {
                    e.get(l_cpu);
                    e.addr();
                }
            }
            pub fn ptrIrq(e: *Emit) void {
                if (e.hasPtrs()) e.get(I.lIrq32()) else {
                    e.get(l_irq);
                    e.addr();
                }
            }
            pub fn kf(e: *Emit, v: f64) void {
                e.op(W.f64_const);
                const u: u64 = @bitCast(v);
                for (0..8) |i| e.op(@truncate(u >> @intCast(8 * i)));
            }
            pub fn call(e: *Emit, f: u32) void {
                e.op(W.call);
                e.uleb(f);
            }
            pub fn gget(e: *Emit) void {
                e.ops(&.{ W.global_get, 0 });
            }
            pub fn gset(e: *Emit) void {
                e.ops(&.{ W.global_set, 0 });
            }
            /// local l (i64) as f64 / an f32 held in the low 32 bits, widened.
            pub fn getD(e: *Emit, l: u32) void {
                e.get(l);
                e.op(W.f64_reinterpret);
            }
            pub fn getS(e: *Emit, l: u32) void {
                e.get(l);
                e.ops(&.{ W.i32_wrap, W.f32_reinterpret, W.f64_promote });
            }
            /// The i64 address on the stack becomes a memory address operand.
            pub fn addr(e: *Emit) void {
                if (e.mem32) e.op(W.i32_wrap);
            }
            pub fn mem(e: *Emit, opc: u8, alignment: u8, off: u64) void {
                e.op(opc);
                e.uleb(alignment);
                e.uleb(off);
            }
            /// Memory load/store on memory 1 (`env.guest_va`, Wasm multi-memory memarg).
            pub fn mem1(e: *Emit, opc: u8, alignment: u8, off: u64) void {
                std.debug.assert(e.hw_mmu);
                e.op(opc);
                e.uleb(alignment | 0x40);
                e.uleb(1);
                e.uleb(off);
            }
            /// SIMD memory load/store on memory 1 (`env.guest_va`, Wasm multi-memory memarg).
            /// For lane load/store ops (`v128.{load,store}*_lane`), caller appends `e.op(lane)`.
            pub fn vmem1(e: *Emit, subop: u32, alignment: u8, off: u64) void {
                std.debug.assert(e.hw_mmu);
                e.op(0xfd);
                e.uleb(subop);
                e.uleb(alignment | 0x40);
                e.uleb(1);
                e.uleb(off);
            }
            /// Push the `i32` base pointer of `Cpu.priv.hw_perm` in memory 0.
            /// Uses cached `I.lPerm32()` when available (100% relocatable), else
            /// loads `cpu.priv.hw_perm_base` (or folds constant when !relocatable).
            pub fn ptrPerm32(e: *Emit) void {
                if (e.hasPtrs() and @hasDecl(I, "hasPerm32") and I.hasPerm32(e)) {
                    e.get(I.lPerm32());
                } else if (!e.relocatable and e.cpu().priv.hw_perm_base != 0 and e.cpu().priv.hw_perm_base < (@as(u64, 1) << 31)) {
                    e.k32(@bitCast(@as(u32, @truncate(e.cpu().priv.hw_perm_base))));
                } else {
                    e.ptrCpu();
                    e.mem(W.i32_load, 2, hw_perm_base_off);
                }
            }
            /// Emit the import section: `env.memory` (mem 0), optional `env.guest_va`
            /// (mem 1, memory32 65536..65536 = 4 GiB), optional `env.table` (table 0).
            fn emitImports(e: *Emit) void {
                const table_len: u8 = 14;
                const guest_va_len: u8 = 21;
                const mem_len: u8 = if (e.shared) 0x12 else 0x0f;
                const total_len: u8 = mem_len + (if (e.hw_mmu) guest_va_len else 0) + (if (e.table) table_len else 0);
                const n_imports: u8 = 1 + @as(u8, @intFromBool(e.hw_mmu)) + @as(u8, @intFromBool(e.table));
                e.ops(&.{ 0x02, total_len, n_imports });
                e.ops(&.{ 0x03, 'e', 'n', 'v', 0x06, 'm', 'e', 'm', 'o', 'r', 'y', 0x02 });
                if (e.shared)
                    e.ops(&.{ if (e.mem32) 0x03 else 0x07, 0x00, 0x80, 0x80, if (e.mem32) 0x04 else 0x10 })
                else
                    e.ops(&.{ if (e.mem32) 0x00 else 0x04, 0x00 });
                if (e.hw_mmu) {
                    e.ops(&.{ 0x03, 'e', 'n', 'v', 0x08, 'g', 'u', 'e', 's', 't', '_', 'v', 'a', 0x02, 0x01, 0x80, 0x80, 0x04, 0x80, 0x80, 0x04 });
                }
                if (e.table) {
                    e.ops(&.{ 0x03, 'e', 'n', 'v', 0x05, 't', 'a', 'b', 'l', 'e', 0x01, 0x70 });
                    e.ops(&.{ if (e.mem32) 0x00 else 0x04, 0x00 });
                }
            }
            /// Push *irqp (the CPU's word of pending interrupts). With a shared
            /// memory another CPU sets it (an IPI: a TLB shootdown waits for the
            /// answer), so the load is atomic (i32.atomic.load: a plain load in V8,
            /// a read-modify-write in JavaScriptCore, so each CPU's word needs a
            /// cache line of its own): an engine may hoist a plain load out of a loop
            /// that stores nothing, which would leave a compiled self-loop deaf.
            pub fn irqWord(e: *Emit) void {
                e.ptrIrq();
                if (e.shared and !e.plain_irq_poll) {
                    e.ops(&.{ 0xfe, 0x10 }); // i32.atomic.load
                    e.uleb(2);
                    e.uleb(0);
                } else e.mem(W.i32_load, 2, 0);
            }
            pub fn open(e: *Emit, kind: u8, bt: u8) void {
                if (kind == W.@"if" and e.body != 0 and e.pos < buf_size) {
                    var pos16: u16 = @intCast(e.pos);
                    if (e.nhints > e.fn_hint_start and e.hintOff(e.nhints - 1) == e.pos - e.body) {
                        pos16 |= 0x8000; // already hinted right before `open`
                    }
                    e.last_if_pos = pos16;
                    e.last_if_nest = @intCast(e.nest + 1);
                }
                e.op(kind);
                e.op(bt);
                e.nest += 1;
            }
            pub fn close(e: *Emit) void {
                if (e.last_if_nest == e.nest) {
                    e.last_if_nest = 0;
                }
                e.op(W.end);
                e.nest -= 1;
            }
            /// Branch to the end of the exit block (the epilogue).
            pub fn brExit(e: *Emit) void {
                e.op(W.br);
                e.uleb(e.nest - 1);
            }
            /// Call the kwemu function at table index `f` (type 0: four i64
            /// arguments on the stack, an i64 result) through env.table.
            pub fn callTable(e: *Emit, f: u64) void {
                if (comptime ir_only) unreachable;
                std.debug.assert(e.table);
                if (e.mem32) e.k32(@intCast(f)) else e.k64(f);
                e.op(0x11); // call_indirect
                e.uleb(0); // type 0
                e.uleb(0); // table 0
            }
            /// Leave with pc = npc and result code `code` (branch to the exit
            /// with `brExit`, or fall through to it at the block's end).
            /// Push runtime `pc_base` (`b0.pc & ~0xfff`) onto the stack (requires `e.pic_pc`).
            pub fn emitPcBase(e: *Emit) void {
                std.debug.assert(e.pic_pc and e.pc_base_loc != 0);
                e.getRaw(e.pc_base_loc);
            }
            /// Push `pc_base +% delta` onto the stack under `e.pic_pc`.
            pub fn emitPcDelta(e: *Emit, delta: u64) void {
                std.debug.assert(e.pic_pc and e.pc_base_loc != 0);
                e.getRaw(e.pc_base_loc);
                if (delta != 0) {
                    e.k64(delta);
                    e.op(W.i64_add);
                }
            }
            /// Push guest code address `pc`: under `e.pic_pc`, emits
            /// `pc_base +% (pc -% e.pc_base)` so Wasm is 100% PIE/ASLR-invariant.
            pub fn emitPc(e: *Emit, pc: u64) void {
                if (e.pic_pc) {
                    e.emitPcDelta(pc -% e.pc_base);
                } else {
                    e.k64(pc);
                }
            }
            /// Push `cpu + ((pc >> 12) % xtlb_sets) * (2 * @sizeOf(XTlb))` onto the stack
            /// (`i32` on `mem32`, `i64` on `mem64`) for dynamic exec-TLB gen lookup under `pic_pc`.
            fn emitXtlbGenPtr(e: *Emit, pc: u64) void {
                comptime {
                    std.debug.assert(std.math.isPowerOfTwo(xtlb_sets));
                    std.debug.assert(2 * @sizeOf(XTlb) == 64);
                }
                const mask: u64 = (xtlb_sets - 1) << 6;
                e.emitPc(pc);
                e.k64(6);
                e.op(W.i64_shr_u);
                if (e.mem32) {
                    e.op(W.i32_wrap);
                    e.k32(@intCast(mask));
                    e.op(W.i32_and);
                    e.ptrCpu();
                    e.op(W.i32_add);
                } else {
                    e.k64(mask);
                    e.op(W.i64_and);
                    e.get(l_cpu);
                    e.op(W.i64_add);
                }
            }
            pub fn exit(e: *Emit, npc: u64, code: u64) void {
                if (code >= code_side and e.rg == null) {
                    const cur_blk: ?*const Block = if (@hasField(@TypeOf(e.x), "cur_block")) e.x.cur_block else null;
                    if (cur_blk) |b| {
                        const k: usize = @intCast(code - code_side);
                        const all = I.ops(e.cpu(), b);
                        if (k < all.len and condBranchKind(all[k]) == .side) {
                            const key = trace_prof.branchKey(b.pc, b.endPc(), k, false);
                            e.consumeEnclosingIf(trace_prof.branchHint(&e.cpu().priv.jit.branch_prof, key, false));
                        } else {
                            e.consumeEnclosingIf(.none);
                        }
                    }
                }
                e.site = 0;
                I.sync(e);
                e.emitPc(npc);
                e.set(I.l_npc);
                e.k64(code);
                e.set(I.l_code);
            }
            /// Leave the function: hand op k (at pc) back to the interpreter,
            /// or the earlier op that the ISA goes back to (`handBackStart`:
            /// it has put the registers back, and `missedOp` tells k).
            pub fn handBack(e: *Emit, k: usize, pc: u64) void {
                if (@hasDecl(I, "handBackStart")) if (I.handBackStart(e)) |s| {
                    if (s.k != k) {
                        e.ptrCpu();
                        e.k32(@intCast(k + 1));
                        e.mem(W.i32_store, 2, jit_off + @offsetOf(State, "miss_op"));
                    }
                    if (@hasDecl(I, "restoreColdWo")) I.restoreColdWo(e, s.k);
                    e.exit(s.pc, s.k);
                    e.brExit();
                    return;
                };
                if (@hasDecl(I, "restoreColdWo")) I.restoreColdWo(e, k);
                e.exit(pc, k);
                e.brExit();
            }

            /// Hand op k back via the module's shared FP-value-fail trampoline
            /// block (`fp_tramp`), deduplicating the `fp_flag = 2` store across
            /// all checked FP ops in the module.
            pub fn handBackFpFail(e: *Emit, k: usize, pc: u64) void {
                if (@hasDecl(I, "handBackStart")) if (I.handBackStart(e)) |s| {
                    if (s.k != k) {
                        e.ptrCpu();
                        e.k32(@intCast(k + 1));
                        e.mem(W.i32_store, 2, jit_off + @offsetOf(State, "miss_op"));
                    }
                    if (@hasDecl(I, "restoreColdWo")) I.restoreColdWo(e, s.k);
                    e.exit(s.pc, s.k);
                    if (e.fp_tramp) {
                        e.op(W.br);
                        e.uleb(e.nest - 2);
                    } else {
                        if (@hasDecl(I, "emitFpFailTramp")) I.emitFpFailTramp(e);
                        e.brExit();
                    }
                    return;
                };
                if (@hasDecl(I, "restoreColdWo")) I.restoreColdWo(e, k);
                e.exit(pc, k);
                if (e.fp_tramp) {
                    e.op(W.br);
                    e.uleb(e.nest - 2);
                } else {
                    if (@hasDecl(I, "emitFpFailTramp")) I.emitFpFailTramp(e);
                    e.brExit();
                }
            }

            /// The `if` or `br_if` emitted next is rarely taken (`0x00`): note
            /// it for the module's branch hint section (`hintSectionMulti`).
            pub fn hintUnlikely(e: *Emit) void {
                e.hintAt(e.pos, false);
            }
            /// The `if` or `br_if` emitted next is likely taken (`0x01`).
            pub fn hintLikely(e: *Emit) void {
                e.hintAt(e.pos, true);
            }
            /// Record a Wasm 3.0 branch hint at byte `abs_pos` in `e.buf`
            /// (bit 15 = `likely`, bits 0..14 = offset from `e.body`). Enforces
            /// strictly increasing offsets within the current function body.
            fn hintAt(e: *Emit, abs_pos: usize, likely: bool) void {
                comptime std.debug.assert(buf_size <= 1 << 15);
                if (e.no_branch_hint or e.body == 0 or abs_pos < e.body) return;
                const off = abs_pos - e.body;
                if (off >= 0x8000) return;
                const at = buf_size - 2 * (e.nhints + 1);
                if (at < e.pos) return;
                if (e.nhints > e.fn_hint_start and off <= e.hintOff(e.nhints - 1)) return;
                const packed_v: u16 = @as(u16, @intCast(off)) | (@as(u16, @intFromBool(likely)) << 15);
                std.mem.writeInt(u16, e.buf[at..][0..2], packed_v, .little);
                e.nhints += 1;
            }
            /// Attach a dynamic `trace_prof` hint to the immediately-enclosing
            /// `W.@"if"` (marking it consumed even when `.none` so nested calls
            /// cannot misattribute a later branch's hint to it).
            fn consumeEnclosingIf(e: *Emit, h: trace_prof.Hint) void {
                if (e.last_if_nest == 0 or e.last_if_nest != e.nest) return;
                if ((e.last_if_pos & 0x8000) != 0) return;
                const abs_pos: usize = e.last_if_pos;
                e.last_if_pos |= 0x8000;
                if (h == .none or e.no_branch_hint or e.body == 0) return;
                if (abs_pos < e.pos and e.buf[abs_pos] == W.@"if") {
                    e.hintAt(abs_pos, h == .likely);
                }
            }
            fn hintRaw(e: *const Emit, i: usize) u16 {
                return std.mem.readInt(u16, e.buf[buf_size - 2 * (i + 1) ..][0..2], .little);
            }
            fn hintOff(e: *const Emit, i: usize) usize {
                return e.hintRaw(i) & 0x7fff;
            }
            /// Insert the custom section `metadata.code.branch_hint` (the
            /// branch hinting proposal, part of WebAssembly 3.0) in front of
            /// the code section, whose id byte is at `code_at`. An engine lays
            /// unlikely arms out of the hot path and favours likely arms;
            /// engines that do not know the section skip it, and it is left out
            /// when the buffer has no room for it.
            /// Returns the number of bytes the code section moved by.
            fn hintSection(e: *Emit, code_at: usize) usize {
                const ends = [1]u16{@intCast(e.nhints)};
                return e.hintSectionMulti(code_at, &ends);
            }
            /// Multi-function variant of `hintSection` for both v1 (1 function)
            /// and v2 (`1 + nc` functions). `ends[fi]` is `e.nhints` after
            /// emitting function `fi`.
            fn hintSectionMulti(e: *Emit, code_at: usize, ends: []const u16) usize {
                if (comptime ir_only) unreachable;
                const name = "metadata.code.branch_hint";
                const n = e.nhints;
                const room = buf_size - 2 * n;
                if (e.no_branch_hint or n == 0 or e.pos > room) return 0;
                var n_funcs: usize = 0;
                var prev: usize = 0;
                for (ends) |end_i| {
                    if (end_i > prev) n_funcs += 1;
                    prev = end_i;
                }
                if (n_funcs == 0) return 0;
                var payload: usize = 1 + name.len + ulebLen(n_funcs);
                prev = 0;
                for (ends, 0..) |end_i, fi| {
                    const cnt = @as(usize, end_i) - prev;
                    if (cnt > 0) {
                        payload += ulebLen(fi) + ulebLen(cnt);
                        for (prev..end_i) |i| payload += ulebLen(e.hintOff(i)) + 2;
                    }
                    prev = end_i;
                }
                const len = 1 + ulebLen(payload) + payload;
                if (e.pos + len > room) return 0;
                std.mem.copyBackwards(u8, e.buf[code_at + len .. e.pos + len], e.buf[code_at..e.pos]);
                const end = e.pos + len;
                e.pos = code_at;
                e.op(0x00);
                e.uleb(payload);
                e.op(name.len);
                e.ops(name);
                e.uleb(n_funcs);
                prev = 0;
                for (ends, 0..) |end_i, fi| {
                    const cnt = @as(usize, end_i) - prev;
                    if (cnt > 0) {
                        e.uleb(fi);
                        e.uleb(cnt);
                        for (prev..end_i) |i| {
                            const raw = e.hintRaw(i);
                            e.uleb(raw & 0x7fff);
                            e.ops(&.{ 0x01, @intCast(raw >> 15) });
                        }
                    }
                    prev = end_i;
                }
                std.debug.assert(e.pos == code_at + len);
                e.pos = end;
                e.hint_len = len;
                return len;
            }
            fn ulebLen(v: usize) usize {
                return if (v < 1 << 7) 1 else if (v < 1 << 14) 2 else 3;
            }

            /// Push the tag of the data-TLB entry for the address in `I.l_va`
            /// (TLB at `tlb_off`) and keep the entry's address (on `mem32` with
            /// native `i32` pointers, in `I.lE32()`) or offset from `tlbAt` in
            /// `I.l_e`. Computing the full `i32` entry address once avoids both
            /// `i32 <-> i64` round-trips and re-materialising the large TLB
            /// base immediate twice on ARM64 hosts.
            /// Push the 32-bit byte offset `dtlbIdx(l_va >> 12) << 4` onto the Wasm stack.
            /// Matches `kwemu.dtlbIdx`: `((va >> 8) ^ ((va >> 15) & dtlb_hi_mask)) & dtlb_mask`.
            fn emitDtlbByteOff32(e: *Emit) void {
                e.get(I.l_va);
                e.k64(8);
                e.op(W.i64_shr_u);
                e.get(I.l_va);
                e.k64(15);
                e.op(W.i64_shr_u);
                e.k64(dtlb_hi_mask);
                e.op(W.i64_and);
                e.op(W.i64_xor);
                e.op(W.i32_wrap);
                e.k32(@intCast(dtlb_mask));
                e.op(W.i32_and);
            }

            fn tlbTag(e: *Emit, tlb_off: u64) void {
                if (e.hasPtrs()) {
                    e.emitDtlbByteOff32();
                    if (e.relocatable) {
                        e.ptrCpu();
                        e.op(W.i32_add);
                        e.tee(I.lE32());
                        e.mem(W.i64_load, 3, tlb_off);
                    } else {
                        e.k32(@bitCast(@as(u32, @truncate(@intFromPtr(e.cpu()) + tlb_off))));
                        e.op(W.i32_add);
                        e.tee(I.lE32());
                        e.mem(W.i64_load, 3, 0);
                    }
                    return;
                }
                const add_cpu = !e.cpuInOffset();
                if (e.mem32) {
                    if (add_cpu) {
                        e.get(l_cpu);
                        e.op(W.i32_wrap);
                    }
                    e.emitDtlbByteOff32();
                    if (add_cpu) e.op(W.i32_add);
                    e.op(W.i64_ext_u);
                } else {
                    if (add_cpu) e.get(l_cpu);
                    e.emitDtlbByteOff32();
                    e.op(W.i64_ext_u);
                    if (add_cpu) e.op(W.i64_add);
                }
                e.tee(I.l_e);
                e.addr();
                e.mem(W.i64_load, 3, e.tlbAt(tlb_off));
            }
            /// The CPU's address goes into the offset immediate of the loads
            /// from TLB entries (`tlbAt`), so that a check adds no `cpu`, when
            /// the offset stays below 2 GiB (and `cap_relocatable` is not set):
            /// V8 on x86-64 puts a larger one in a register of its own. Without
            /// `cap_relocatable`, a module runs only on the CPU it was emitted
            /// for (kwemu.md, Per-CPU code).
            fn cpuInOffset(e: *const Emit) bool {
                return !e.relocatable and @intFromPtr(e.cpu()) + @max(tlb_r_off, tlb_w_off) + 8 < 1 << 31;
            }
            /// The offset immediate of the loads from the TLB at `tlb_off`,
            /// to which `I.l_e` adds the entry's offset (`tlbTag`).
            pub fn tlbAt(e: *const Emit, tlb_off: u64) u64 {
                return if (e.cpuInOffset()) @intFromPtr(e.cpu()) + tlb_off else tlb_off;
            }
            /// Push the matched TLB entry's addend (as `i32` on `mem32`, `i64`
            /// on `mem64`).
            pub fn tlbAddend(e: *Emit, tlb_off: u64) void {
                if (e.hasPtrs()) {
                    e.get(I.lE32());
                    e.mem(W.i32_load, 2, if (e.relocatable) tlb_off + 8 else 8);
                    return;
                }
                e.get(I.l_e);
                e.addr();
                if (e.mem32) {
                    e.mem(W.i32_load, 2, e.tlbAt(tlb_off) + 8);
                } else {
                    e.mem(W.i64_load, 3, e.tlbAt(tlb_off) + 8);
                }
            }
            /// After the tag of the entry matched: push the host address of
            /// `I.l_va` as a memory operand.
            fn tlbHost(e: *Emit, tlb_off: u64) void {
                e.tlbAddend(tlb_off);
                e.get(I.l_va);
                if (e.mem32) {
                    e.op(W.i32_wrap);
                    e.op(W.i32_add);
                } else {
                    e.op(W.i64_add);
                }
            }

            /// Inline data-TLB lookup for an access of `size` bytes at the
            /// address in local `I.l_va`: leaves the host address on the stack
            /// (as a memory operand), or hands op k (at pc) back on a miss
            /// (same test as Cpu.load/storeChk: tag == vpn of the last byte).
            /// `tlb_off`: tlb_r_off or tlb_w_off.
            pub fn tlbCheck(e: *Emit, k: usize, pc: u64, tlb_off: u64, size: u64) void {
                if (comptime ir_only) unreachable;
                e.tlbMiss(tlb_off, size);
                e.handBack(k, pc);
                e.close();
                e.tlbHost(tlb_off);
            }

            /// Push the data-TLB mismatch predicate (`tag != ((l_va + size - 1) >> 12)`)
            /// as an `i32` (nonzero on miss), leaving the entry address in `I.lE32()`
            /// (on `mem32` with `hasPtrs()`) or offset in `I.l_e`.
            fn tlbCompare(e: *Emit, tlb_off: u64, size: u64) void {
                e.tlbTag(tlb_off);
                e.get(I.l_va);
                if (size > 1) {
                    e.k64(size - 1);
                    e.op(W.i64_add);
                }
                e.k64(12);
                e.op(W.i64_shr_u);
                e.op(W.i64_ne);
            }

            /// Compile-time constant virtual address TLB check: hashes `va` at emit
            /// time so runtime emits direct TLB tag load + compare + addend load +
            /// constant VA add (zero `l_va`, zero shifts/masks/wraps).
            pub fn tlbCheckConst(e: *Emit, k: usize, pc: u64, tlb_off: u64, va: u64, size: u64) void {
                const vpn = va >> 12;
                const slot_off: u64 = @as(u64, kwemu.dtlbIdx(vpn)) << 4;
                const end_vpn: u64 = if ((va & 4095) + size <= 4096) vpn else (@as(u64, 1) << 62);
                const use_cpu = e.relocatable or @intFromPtr(e.cpu()) + tlb_off + slot_off + 8 >= (@as(usize, 1) << 31);
                const base_off: u64 = (if (use_cpu) tlb_off else @intFromPtr(e.cpu()) + tlb_off) + slot_off;
                if (use_cpu) e.ptrCpu() else if (e.mem32) e.k32(0) else e.k64(0);
                e.mem(W.i64_load, 3, base_off);
                e.k64(end_vpn);
                e.op(W.i64_ne);
                e.hintUnlikely();
                e.open(W.@"if", W.void_t);
                e.handBack(k, pc);
                e.close();
                if (use_cpu) e.ptrCpu() else if (e.mem32) e.k32(0) else e.k64(0);
                if (e.mem32) {
                    e.mem(W.i32_load, 2, base_off + 8);
                    const va32: u32 = @truncate(va);
                    if (va32 != 0) {
                        e.k32(@bitCast(va32));
                        e.op(W.i32_add);
                    }
                } else {
                    e.mem(W.i64_load, 3, base_off + 8);
                    if (va != 0) {
                        e.k64(va);
                        e.op(W.i64_add);
                    }
                }
            }

            /// PC-base-relative (PIE/ASLR-invariant) constant-offset TLB check for
            /// hoisted `ADRP`/`ADR`/literal global addresses under `e.pic_pc`:
            /// computes `pc_base +% (va -% e.pc_base)` at runtime into `l_va` and
            /// delegates to `tlbCheck`, so region/loop/block TLB hoisting caches
            /// the resolved host pointer with zero baked absolute guest VAs.
            pub fn tlbCheckPic(e: *Emit, k: usize, pc: u64, tlb_off: u64, va: u64, size: u64) void {
                e.emitPc(va);
                e.set(I.l_va);
                e.tlbCheck(k, pc, tlb_off, size);
            }

            /// Opens the `if` of `tlbCheck`'s miss.
            fn tlbMiss(e: *Emit, tlb_off: u64, size: u64) void {
                e.tlbCompare(tlb_off, size);
                e.hintUnlikely();
                e.open(W.@"if", W.void_t);
            }

            /// `tlbCheck` of the `size` bytes that several accesses share: a
            /// miss because they cross a page end is flagged for
            /// `spanHandBack`.
            pub fn tlbCheckSpan(e: *Emit, k: usize, pc: u64, tlb_off: u64, size: u64) void {
                e.tlbMiss(tlb_off, size);
                e.ptrCpu();
                e.get(I.l_va);
                e.op(W.i32_wrap);
                e.k32(4095);
                e.op(W.i32_and);
                e.k32(@intCast(size - 1));
                e.op(W.i32_add);
                e.k32(12);
                e.op(W.i32_shr_u);
                e.mem(W.i32_store, 2, jit_off + @offsetOf(State, "span_flag"));
                e.handBack(k, pc);
                e.close();
                e.tlbHost(tlb_off);
            }

            /// `tlbCheck` for a load of `size` bytes (at most `split_max`)
            /// that runs on after a miss: Cpu.jitLoadSplit fills the TLB and
            /// returns the host address, or copies a straddling access's
            /// bytes from both pages to its buffer, and the code loads from
            /// there; a fault still hands op k back. Without env.table, plain
            /// `tlbCheck`.
            pub fn tlbCheckSplit(e: *Emit, k: usize, pc: u64, size: u64) void {
                if (comptime ir_only) unreachable;
                std.debug.assert(size <= split_max);
                if (!e.table) return e.tlbCheck(k, pc, tlb_r_off, size);
                e.tlbCompare(tlb_r_off, size);
                e.hintUnlikely();
                e.open(W.@"if", if (e.mem32) W.i32_t else W.i64_t);
                e.get(l_x);
                e.get(l_cpu);
                e.get(I.l_va);
                e.k64(size);
                e.callTable(@intFromPtr(&Cpu.jitLoadSplit));
                e.tee(I.l_e);
                e.op(W.i64_eqz);
                e.open(W.@"if", W.void_t);
                e.handBack(k, pc);
                e.close();
                e.get(I.l_e);
                e.addr();
                e.op(W.@"else");
                e.tlbHost(tlb_r_off);
                e.close();
            }

            /// Push `perm_base + (va32 >> 12)` (`i32` address in memory 0), caching
            /// `va32 = i32.wrap_i64(va_loc)` in `I.lE32()` when `hasPtrs()`.
            /// `(va32 >> 12)` is unsigned 20-bit `[0, 0xfffff]` — always in bounds of
            /// `hw_perm[(1<<20)+2]` with zero `& 0xfffff` mask and zero 64-bit shift.
            fn hwPermAddrFromLoc(e: *Emit, va_loc: u32, va_on_stack: bool, hi32_zero: bool) void {
                if (va_on_stack) {
                    if (!hi32_zero) e.tee(va_loc);
                    e.op(W.i32_wrap);
                    if (e.hasPtrs()) e.tee(I.lE32());
                } else {
                    e.get(va_loc);
                    e.op(W.i32_wrap);
                    if (e.hasPtrs()) e.tee(I.lE32());
                }
                e.k32(12);
                e.op(W.i32_shr_u);
                e.ptrPerm32();
                e.op(W.i32_add);
            }

            fn hwGetVa32From(e: *Emit, va_loc: u32) void {
                if (e.hasPtrs()) {
                    e.get(I.lE32());
                } else {
                    e.get(va_loc);
                    e.op(W.i32_wrap);
                }
            }

            /// Fuse an `i32` failure mask on top of stack with `va_loc >= 4 GiB`
            /// purely in the `i32` domain (`fail32 | i32(va_loc >u 0xffff_ffff)`),
            /// avoiding `i32 -> i64 -> i32` round-trips (`i64.extend_i32_u` + `i64.const 0; i64.ne`).
            fn hwPermOrHi32From(e: *Emit, va_loc: u32) void {
                e.get(va_loc);
                e.k64(0xffff_ffff);
                e.op(W.i64_gt_u);
                e.op(W.i32_or);
            }

            fn hwPermCheckImpl(
                e: *Emit,
                k: usize,
                pc: u64,
                is_write: bool,
                size: u64,
                span: u64,
                set_span_flag: bool,
                va_loc: u32,
                va_on_stack: bool,
                hi32_zero: bool,
            ) void {
                std.debug.assert(e.hw_mmu);
                const len = @max(size, span);
                std.debug.assert(len >= 1 and len <= 4096);
                const bit: i32 = if (is_write) 2 else 1;
                // Hot path: for all multi-byte accesses and coalesced spans (`len > 1`),
                // perform a single 16-bit permission load (`hw_perm` is `(1<<20)+2` bytes
                // with a zero guard sentinel at `1<<20`) and branchlessly select `both`
                // vs `bit` on page straddle: `(p16 ^ both) & select(both, bit, crosses) != 0`.
                // Eliminates the second `i32.load16_u` and nested straddle branch with
                // zero false trips on adjacent unmapped guard pages!
                const single_load_straddle = len > 1;
                e.hwPermAddrFromLoc(va_loc, va_on_stack, hi32_zero);
                if (single_load_straddle) {
                    const both: i32 = if (is_write) 0x0202 else 0x0101;
                    e.mem(W.i32_load16_u, 0, 0);
                    e.k32(both);
                    e.op(W.i32_xor);
                    e.k32(both);
                    e.k32(bit);
                    e.hwGetVa32From(va_loc);
                    e.k32(4095);
                    e.op(W.i32_and);
                    e.k32(@intCast(4096 - len));
                    e.op(W.i32_gt_u);
                    e.op(W.select);
                    e.op(W.i32_and);
                } else {
                    e.mem(W.i32_load8_u, 0, 0);
                    e.k32(bit);
                    e.op(W.i32_and);
                    e.k32(bit);
                    e.op(W.i32_xor);
                }
                if (!hi32_zero) e.hwPermOrHi32From(va_loc);
                e.hintUnlikely();
                e.open(W.@"if", W.void_t);
                if (single_load_straddle and set_span_flag) {
                    e.ptrCpu();
                    e.hwGetVa32From(va_loc);
                    e.k32(4095);
                    e.op(W.i32_and);
                    e.k32(@intCast(len - 1));
                    e.op(W.i32_add);
                    e.k32(12);
                    e.op(W.i32_shr_u);
                    e.mem(W.i32_store, 2, jit_off + @offsetOf(State, "span_flag"));
                }
                e.handBack(k, pc);
                e.close();
                e.hwGetVa32From(va_loc);
            }

            /// Fast `hwPermCheck` when the guest VA is already an `i32` on top of
            /// the Wasm operand stack (provably `< 4 GiB`, e.g. from `zext32(v32)`):
            /// ZERO `i32.wrap_i64`, ZERO `hi32` check, ZERO `l_va` write!
            pub fn hwPermCheckVa32(e: *Emit, k: usize, pc: u64, is_write: bool, size: u64, span: u64, set_span_flag: bool) void {
                std.debug.assert(e.hw_mmu and e.hasPtrs());
                const len = @max(size, span);
                std.debug.assert(len >= 1 and len <= 4096);
                const bit: i32 = if (is_write) 2 else 1;
                const single_load_straddle = len > 1;
                e.tee(I.lE32());
                e.k32(12);
                e.op(W.i32_shr_u);
                e.ptrPerm32();
                e.op(W.i32_add);
                if (single_load_straddle) {
                    const both: i32 = if (is_write) 0x0202 else 0x0101;
                    e.mem(W.i32_load16_u, 0, 0);
                    e.k32(both);
                    e.op(W.i32_xor);
                    e.k32(both);
                    e.k32(bit);
                    e.get(I.lE32());
                    e.k32(4095);
                    e.op(W.i32_and);
                    e.k32(@intCast(4096 - len));
                    e.op(W.i32_gt_u);
                    e.op(W.select);
                    e.op(W.i32_and);
                } else {
                    e.mem(W.i32_load8_u, 0, 0);
                    e.k32(bit);
                    e.op(W.i32_and);
                    e.k32(bit);
                    e.op(W.i32_xor);
                }
                e.hintUnlikely();
                e.open(W.@"if", W.void_t);
                if (single_load_straddle and set_span_flag) {
                    e.ptrCpu();
                    e.get(I.lE32());
                    e.k32(4095);
                    e.op(W.i32_and);
                    e.k32(@intCast(len - 1));
                    e.op(W.i32_add);
                    e.k32(12);
                    e.op(W.i32_shr_u);
                    e.mem(W.i32_store, 2, jit_off + @offsetOf(State, "span_flag"));
                }
                e.handBack(k, pc);
                e.close();
                e.get(I.lE32());
            }

            /// Generalized `hwPermCheck` reading directly from `va_loc` (or top of stack
            /// when `va_on_stack`) and omitting the `hi32` test when `hi32_zero`.
            pub fn hwPermCheckVal(
                e: *Emit,
                k: usize,
                pc: u64,
                is_write: bool,
                size: u64,
                span: u64,
                set_span_flag: bool,
                va_loc: u32,
                va_on_stack: bool,
                hi32_zero: bool,
            ) void {
                e.hwPermCheckImpl(k, pc, is_write, size, span, set_span_flag, va_loc, va_on_stack, hi32_zero);
            }

            /// Hardware-MMU permission check for `[I.l_va, I.l_va + max(size, span))`
            /// (`memory 1`). Hands back op `k` at `pc` on miss and leaves `(i32)I.l_va`
            /// on the stack (1:1 contract with `tlbCheck`).
            pub fn hwPermCheck(e: *Emit, k: usize, pc: u64, is_write: bool, size: u64, span: u64) void {
                e.hwPermCheckImpl(k, pc, is_write, size, span, false, I.l_va, false, false);
            }

            /// Coalesced span variant of `hwPermCheck`: sets `span_flag` on a
            /// page-crossing miss so `jc.spanHandBack` can narrow repeated guard-page straddles.
            pub fn hwPermCheckSpan(e: *Emit, k: usize, pc: u64, is_write: bool, span: u64) void {
                e.hwPermCheckImpl(k, pc, is_write, span, span, true, I.l_va, false, false);
            }

            /// Compile-time constant VA hardware-MMU permission check: no `I.l_va`
            /// needed, leaves `i32.const (u32)va` on the stack (1:1 with `tlbCheckConst`).
            pub fn hwPermCheckConst(e: *Emit, k: usize, pc: u64, is_write: bool, va: u64, span: u64) void {
                std.debug.assert(e.hw_mmu);
                std.debug.assert(span >= 1 and span <= 4096);
                const limit: u64 = @as(u64, 1) << 32;
                if (va >= limit or va + span > limit) {
                    e.handBack(k, pc);
                    e.k32(0);
                    return;
                }
                const vpn = va >> 12;
                const crosses = (va & 4095) + span > 4096;
                e.ptrPerm32();
                if (!crosses) {
                    const bit: i32 = if (is_write) 2 else 1;
                    e.mem(W.i32_load8_u, 0, vpn);
                    e.k32(bit);
                    e.op(W.i32_and);
                    e.k32(bit);
                    e.op(W.i32_xor);
                } else {
                    const both: i32 = if (is_write) 0x0202 else 0x0101;
                    e.mem(W.i32_load16_u, 0, vpn);
                    e.k32(both);
                    e.op(W.i32_and);
                    e.k32(both);
                    e.op(W.i32_xor);
                }
                e.hintUnlikely();
                e.open(W.@"if", W.void_t);
                e.handBack(k, pc);
                e.close();
                e.k32(@bitCast(@as(u32, @truncate(va))));
            }

            /// PC-base-relative hardware-MMU permission check (1:1 with `tlbCheckPic`).
            pub fn hwPermCheckPic(e: *Emit, k: usize, pc: u64, is_write: bool, va: u64, span: u64) void {
                e.emitPc(va);
                e.set(I.l_va);
                e.hwPermCheck(k, pc, is_write, span, span);
            }

            /// Non-exiting hardware-MMU permission probe for `[I.l_va, I.l_va + span)`:
            /// pushes `i32` (`0` = permitted in `memory 1`, nonzero = miss; 1:1 with `tlbProbe`).
            pub fn hwPermProbe(e: *Emit, is_write: bool, span: u64) void {
                std.debug.assert(e.hw_mmu);
                std.debug.assert(span >= 1 and span <= 4096);
                const bit: i32 = if (is_write) 2 else 1;
                e.hwPermAddrFromLoc(I.l_va, false, false);
                if (span > 1) {
                    const both: i32 = if (is_write) 0x0202 else 0x0101;
                    e.mem(W.i32_load16_u, 0, 0);
                    e.k32(both);
                    e.op(W.i32_xor);
                    e.k32(both);
                    e.k32(bit);
                    e.hwGetVa32From(I.l_va);
                    e.k32(4095);
                    e.op(W.i32_and);
                    e.k32(@intCast(4096 - span));
                    e.op(W.i32_gt_u);
                    e.op(W.select);
                    e.op(W.i32_and);
                } else {
                    e.mem(W.i32_load8_u, 0, 0);
                    e.k32(bit);
                    e.op(W.i32_and);
                    e.k32(bit);
                    e.op(W.i32_xor);
                }
                e.hwPermOrHi32From(I.l_va);
            }

            /// The test of `tlbCheck` without leaving: pushes an i32, nonzero
            /// when the `size` bytes at `I.l_va` miss the TLB at `tlb_off`;
            /// `I.l_e` then holds the entry (its addend at `tlbAt(tlb_off) + 8`
            /// from there). An `if` on it is a miss arm: `hintUnlikely` it.
            pub fn tlbProbe(e: *Emit, tlb_off: u64, size: u64) void {
                e.tlbCompare(tlb_off, size);
            }

            /// Self-loop back edge: stop (pc = block start, done) when `I.poll`
            /// says so or when the budget does not cover another pass, else
            /// charge the pass and branch to the loop head. The self-loop's
            /// `loop` is the innermost open block when this is emitted at the
            /// terminator's top level (`I.emitOp` with self_loop). In a region
            /// (a self-loop that joined one as a guest) it is the branch to the
            /// running member's own start (`toMember`), whose loop is `rg.self`.
            pub fn backEdge(e: *Emit, b: *const Block) void {
                const all = I.ops(e.cpu(), b);
                if (all.len > 0 and condBranchKind(all[all.len - 1]) == .term) {
                    const key = trace_prof.branchKey(b.pc, b.endPc(), all.len - 1, true);
                    e.consumeEnclosingIf(trace_prof.branchHint(&e.cpu().priv.jit.branch_prof, key, false));
                }
                if (e.rg) |rg| return e.toMember(rg, rg.cur);
                I.poll(e);
                if (!e.no_budget) {
                    e.get(l_jl);
                    e.k64(b.ninsn);
                    e.op(W.i64_lt_u);
                    e.op(W.i32_or);
                }
                e.hintUnlikely();
                e.open(W.@"if", W.void_t);
                e.exit(b.pc, code_done_stop);
                e.brExit();
                e.close();
                if (!e.no_budget) {
                    e.get(l_jl);
                    e.k64(b.ninsn);
                    e.op(W.i64_sub);
                    e.set(l_jl);
                }
                // the loop head: an ISA may know state is dead there
                e.site = 1;
                if (@hasDecl(I, "syncHead")) I.syncHead(e) else I.sync(e);
                e.op(W.br);
                e.uleb(e.nest - e.loop_nest); // the loop
            }

            /// if (l_npc == member t's pc) toMember(t)
            pub fn targetIf(e: *Emit, rg: *Region, t: usize) void {
                e.get(I.l_npc);
                e.emitPc(rg.block(t).pc);
                e.op(W.i64_eq);
                e.open(W.@"if", W.void_t);
                e.toMember(rg, t);
                e.close();
            }

            /// Branch to member t's checked entry. A branch to the start of the
            /// member being run (an indirect jump) needs no op or generation
            /// test, and continues in the member's own loop.
            pub fn toMember(e: *Emit, rg: *Region, t: usize) void {
                const from_member = rg.cur < rg.n;
                if (from_member) {
                    const cur_b = rg.block(rg.cur);
                    const all = I.ops(e.cpu(), cur_b);
                    if (all.len > 0 and condBranchKind(all[all.len - 1]) == .term) {
                        const last = all[all.len - 1];
                        const tk_pc = last.imm;
                        const ft_pc = cur_b.endPc();
                        if (tk_pc != ft_pc) {
                            const target_pc = rg.block(t).pc;
                            const key = trace_prof.branchKey(cur_b.pc, cur_b.endPc(), all.len - 1, true);
                            if (target_pc == tk_pc) {
                                e.consumeEnclosingIf(trace_prof.branchHint(&e.cpu().priv.jit.branch_prof, key, false));
                            } else if (target_pc == ft_pc) {
                                e.consumeEnclosingIf(trace_prof.branchHint(&e.cpu().priv.jit.branch_prof, key, true));
                            }
                        }
                    }
                }
                if (from_member and t == rg.cur) {
                    std.debug.assert(rg.self != 0);
                    const b = rg.block(t);
                    I.poll(e);
                    if (!e.no_budget) {
                        e.get(l_jl);
                        e.k64(b.ninsn);
                        e.op(W.i64_lt_u);
                        e.op(W.i32_or);
                    }
                    e.hintUnlikely();
                    e.open(W.@"if", W.void_t);
                    e.statInc(Jx.region_stop);
                    e.exit(b.pc, code_done_stop);
                    e.brExit();
                    e.close();
                    if (!e.no_budget) {
                        e.get(l_jl);
                        e.k64(b.ninsn);
                        e.op(W.i64_sub);
                        e.set(l_jl);
                    }
                    e.statInc(Jx.region_hops);
                    e.site = 1;
                    if (@hasDecl(I, "syncHead")) I.syncHead(e) else I.sync(e);
                    e.op(W.br);
                    e.uleb(e.nest - rg.self);
                    return;
                }
                if (from_member and (rg.block(t).pc ^ rg.block(rg.cur).pc) >> 12 != 0) e.statInc(Jx.region_cross);
                const cur_cl: u8 = if (from_member) rg.cl[rg.cur] else rg.cur_cl;
                if (e.v2 and rg.cl[t] != cur_cl) return e.transferV2(rg, t);
                const pos_t: usize = if (e.v2) rg.pos[t] else t;
                e.site = 2;
                if (@hasDecl(I, "syncToMember")) I.syncToMember(e, t) else I.sync(e);
                if (from_member) {
                    const pos_cur: usize = if (e.v2) rg.pos[rg.cur] else rg.cur;
                    if (pos_t > pos_cur) {
                        // Structured forward branch directly to member t's checked entry,
                        // bypassing the dispatch loop and br_table indirect jump.
                        const base_nest = if (rg.ret_split != 0) rg.top else @max(rg.top, @max(rg.br_block, rg.ret_block));
                        const extra: u32 = if (rg.ret_split != 0 and pos_t < rg.ret_split) 1 else 0;
                        const nest_target = base_nest + 2 * @as(u32, @intCast(rg.k)) - 2 * @as(u32, @intCast(pos_t)) + extra;
                        e.op(W.br);
                        e.uleb(e.nest - nest_target);
                        return;
                    }
                } else if (rg.ret_split != 0) {
                    // Acyclic `$shared_ret` handler (positioned right before `ret_split`):
                    // every in-cluster call-return target has `pos_t >= ret_split`, so
                    // emit a direct structured forward `br` with zero `loop`!
                    std.debug.assert(pos_t >= rg.ret_split);
                    const nest_target = rg.top + 2 * @as(u32, @intCast(rg.k)) - 2 * @as(u32, @intCast(pos_t));
                    e.op(W.br);
                    e.uleb(e.nest - nest_target);
                    return;
                }
                if (e.entry32 != 0) {
                    e.k32(@intCast(2 * pos_t));
                    e.setRaw(e.entry32);
                } else {
                    e.k64(2 * @as(u64, pos_t));
                    e.set(l_next);
                }
                e.op(W.br);
                e.uleb(e.nest - rg.top);
            }

            /// Code ran that may have changed blocks or exec-TLB entries (an
            /// interpreter call that stored into decoded code or ran IC IVAU):
            /// the next checked entry into every member checks it again.
            pub fn forgetChecks(e: *Emit) void {
                if (e.rg == null or e.ro_sealed) return;
                e.k64(0);
                e.set(l_g);
            }

            /// v2: leave the running member for member t (in another cluster):
            /// make lazy state architectural, record the target cluster/position,
            /// and branch to the cluster's single shared epilogue (`emitV2XferDispatch`)
            /// instead of duplicating `I.epilogue` at every cross-cluster branch site.
            fn transferV2(e: *Emit, rg: *Region, t: usize) void {
                e.statCx(Cx.v2_xfer);
                e.site = 2;
                I.sync(e);
                const tc = rg.cl[t];
                const pos = rg.pos[t];
                e.v2_xfer_mask |= @as(u32, 1) << @intCast(tc);
                if (pos != 0) e.v2_xfer_has_pos = true;
                if (!e.tail) {
                    e.k64(rg.block(t).pc);
                    e.set(I.l_npc);
                }
                e.k64(code_v2_xfer);
                e.set(I.l_code);
                e.k64(@as(u64, tc) | (@as(u64, pos) << 8));
                e.set(l_next);
                e.brExit();
            }

            fn emitV2Call(e: *Emit, tc: u8, vmask: u8, src_v_live: u32) void {
                if (e.priv_mem32) {
                    e.ptrX();
                    e.ptrCpu();
                    e.ptrIrq();
                    e.op(W.i64_ext_u);
                    if (e.v2_xfer_has_pos) {
                        e.get(l_next);
                        e.k64(0xff00);
                        e.op(W.i64_and);
                        e.k64(25);
                        e.op(W.i64_shl);
                        e.op(W.i64_or);
                    }
                    if (e.no_budget) e.k64(0) else e.get(l_jl);
                } else {
                    e.get(l_x);
                    e.get(l_cpu);
                    e.get(l_irq);
                    if (e.no_budget) e.k64(0) else e.get(l_jl);
                    if (e.v2_xfer_has_pos) {
                        e.get(l_next);
                        e.op(W.i32_wrap);
                        e.k32(7);
                        e.op(W.i32_shr_u);
                        e.k32(-2);
                        e.op(W.i32_and);
                    } else {
                        e.k32(0);
                    }
                }
                if (vmask != 0) {
                    if (comptime @hasField(@TypeOf(e.x), "lm")) {
                        const locals_a64 = @import("../a64/jit/locals.zig");
                        for (0..8) |n| {
                            const bit: u8 = @as(u8, 1) << @intCast(n);
                            if (vmask & bit != 0) {
                                if ((src_v_live & bit) != 0) {
                                    e.get(locals_a64.vregLoc(@intCast(n)));
                                } else {
                                    e.ptrX();
                                    e.vop(0x00); // v128.load
                                    e.uleb(3);
                                    e.uleb(locals_a64.vOff(@intCast(n)));
                                }
                            }
                        }
                    }
                }
                if (e.tail) {
                    e.op(W.return_call);
                    e.uleb(1 + @as(u64, tc));
                } else {
                    e.call(1 + @as(u32, tc));
                    e.gget();
                    e.k32(1);
                    e.op(W.i32_sub);
                    e.gset();
                    e.op(W.@"return");
                }
            }

            /// Shared post-epilogue dispatcher for `transferV2` exits in a v2
            /// cluster function (emitted once per cluster instead of per branch).
            /// When `!e.tail` and nesting depth reached `v2_depth`, skips the call
            /// so the caller flushes any remaining promoted V-regs (`tail_epi`)
            /// before returning `code_done_stop`.
            fn emitV2XferDispatch(e: *Emit, nc: u8, cl_vmask: []const u8, src_v_live: u32) void {
                const mask = e.v2_xfer_mask;
                var targets: [max_members]u8 = undefined;
                var nt: usize = 0;
                for (0..nc) |ci| {
                    if (mask & (@as(u32, 1) << @intCast(ci)) != 0) {
                        targets[nt] = @intCast(ci);
                        nt += 1;
                    }
                }
                e.get(I.l_code);
                e.k64(code_v2_xfer);
                e.op(W.i64_eq);
                if (!e.tail) {
                    e.gget();
                    e.k32(v2_depth);
                    e.op(W.i32_lt_u);
                    e.op(W.i32_and);
                }
                e.open(W.@"if", W.void_t);
                // Name the running member in cpu.jit.cur in case target's checkedEntry stops.
                e.storeCur();
                if (!e.tail) {
                    e.gget();
                    e.k32(1);
                    e.op(W.i32_add);
                    e.gset();
                }
                if (nt == 1) {
                    e.emitV2Call(targets[0], cl_vmask[targets[0]], src_v_live);
                } else if (nt == 2) {
                    e.get(l_next);
                    if (e.v2_xfer_has_pos) {
                        e.k64(0xff);
                        e.op(W.i64_and);
                    }
                    e.k64(targets[0]);
                    e.op(W.i64_eq);
                    e.open(W.@"if", W.void_t);
                    e.emitV2Call(targets[0], cl_vmask[targets[0]], src_v_live);
                    e.close();
                    e.emitV2Call(targets[1], cl_vmask[targets[1]], src_v_live);
                } else {
                    for (0..nt) |_| e.open(W.block, W.void_t);
                    e.get(l_next);
                    e.op(W.i32_wrap);
                    if (e.v2_xfer_has_pos) {
                        e.k32(0xff);
                        e.op(W.i32_and);
                    }
                    e.op(W.br_table);
                    e.uleb(nc);
                    for (0..nc) |ci| {
                        var slot: usize = nt - 1;
                        for (targets[0..nt], 0..) |tc, ti| {
                            if (tc == ci) {
                                slot = ti;
                                break;
                            }
                        }
                        e.uleb(slot);
                    }
                    e.uleb(nt - 1);
                    for (targets[0..nt]) |tc| {
                        e.close();
                        e.emitV2Call(tc, cl_vmask[tc], src_v_live);
                    }
                }
                e.close();
            }

            /// Side exit at op k of member b towards pc: refund the rest of b,
            /// then continue at a member or leave ("done": `run` refunds
            /// nothing).
            pub fn regionSide(e: *Emit, rg: *Region, pc: u64, k: usize, b: *const Block) void {
                const all = I.ops(e.cpu(), b);
                if (k < all.len and condBranchKind(all[k]) == .side) {
                    const key = trace_prof.branchKey(b.pc, b.endPc(), k, false);
                    e.consumeEnclosingIf(trace_prof.branchHint(&e.cpu().priv.jit.branch_prof, key, false));
                } else {
                    e.consumeEnclosingIf(.none);
                }
                const refund = b.ninsn - (k + 1);
                if (!e.no_budget and refund > 0) {
                    e.get(l_jl);
                    e.k64(refund);
                    e.op(W.i64_add);
                    e.set(l_jl);
                }
                if (rg.memberAt(pc)) |t| return e.toMember(rg, t);
                e.statInc(Jx.region_out);
                e.exit(pc, code_done_side);
                e.brExit();
            }

            /// At a function's single exit (registers stored, x[32] = l_npc,
            /// cpu.jit.cur named), with cap_chain: if the code is "done" (not
            /// code_syscall) and the transfer cache (`State.xfer`) has l_npc,
            /// go on to its block without returning to `run`: the region need
            /// not grow, the budget covers the block, `I.poll` (interrupts,
            /// the code epoch) says nothing stops it; then charge it, name it
            /// in cpu.jit.cur and cur_slot and transfer to its slot (a tail
            /// call, or with cap_tail clear through `enter`'s loop). Anything
            /// else returns to `run`, which does the rest (lookupSlow, the
            /// threshold, single steps, events). `side_ninsn`: a module of
            /// one block, whose side exits return code_side + k: refund the
            /// rest of the block here first (as `run` would), as a region's
            /// side exits do.
            /// Push linear address (`i32` on `mem32`, `i64` on `mem64`) of the
            /// running module's `PoolEntry` (`&pool(cpu)[cur_slot & cur_slot_mask]`).
            /// Uses zero scratch locals.
            fn emitPoolEntryPtr(e: *Emit) void {
                const cur_slot_off = jit_off + @offsetOf(State, "cur_slot");
                if (e.mem32) {
                    e.ptrCpu();
                    e.ptrCpu();
                    e.mem(W.i32_load, 2, lay_pool_off);
                    e.op(W.i32_add);
                    e.ptrCpu();
                    e.mem(W.i32_load16_u, 1, cur_slot_off);
                    e.k32(@intCast(cur_slot_mask));
                    e.op(W.i32_and);
                    e.k32(@intCast(@sizeOf(PoolEntry)));
                    e.op(W.i32_mul);
                    e.op(W.i32_add);
                } else {
                    e.get(l_cpu);
                    e.get(l_cpu);
                    e.mem(W.i64_load32_u, 2, lay_pool_off);
                    e.op(W.i64_add);
                    e.get(l_cpu);
                    e.mem(W.i64_load16_u, 1, cur_slot_off);
                    e.k64(cur_slot_mask);
                    e.op(W.i64_and);
                    e.k64(@sizeOf(PoolEntry));
                    e.op(W.i64_mul);
                    e.op(W.i64_add);
                }
            }

            /// Push `i64` precomputed block offset from `cpu` (`PoolEntry.members[mc]`)
            /// directly from the prologue-hoisted `e.pool_ptr` local: 1 single load,
            /// zero `mul`, zero `sub`, zero `add`.
            fn emitMemberBoff(e: *Emit, mc: usize) void {
                if (!e.ok) return;
                std.debug.assert(e.pool_ptr != 0);
                e.getRaw(e.pool_ptr);
                e.mem(W.i64_load32_u, 2, pool_members_off + @as(u64, mc) * 4);
            }

            /// Store the running member identity into `cpu.priv.jit.cur`.
            /// Under `cap_relocatable`, `l_cur` holds `-(m + 1)` (bit 63 == 1,
            /// 1-byte SLEB), stored with 1 single `i64.store` (zero `add`, zero
            /// `mul`, zero `pool` load) and decoded natively in `lastBlock(cpu)`.
            fn storeCur(e: *Emit) void {
                e.ptrCpu();
                if (e.relocatable) {
                    e.get(l_cur);
                } else {
                    e.get(l_cpu);
                    e.get(l_cur);
                    e.op(W.i64_add);
                }
                e.mem(W.i64_store, 3, jit_off + @offsetOf(State, "cur"));
            }

            /// Push a home return site (`ret_pc`, packed with the running module's
            /// `(cur_tidx << 16) | cur_slot`) onto the 4-entry L1-hot Software RAS
            /// ring (`State.ras`) right before a cross-region `BL` or `BLR`.
            pub fn emitRasPush(e: *Emit, rg: *const Region, ret_pc: u64) void {
                comptime {
                    std.debug.assert(@offsetOf(State, "cur_slot") % 4 == 0);
                    std.debug.assert(@offsetOf(State, "cur_tidx") == @offsetOf(State, "cur_slot") + 2);
                    std.debug.assert(blocks_off + kwemu.Layout.of(kwemu.cpu_size_max).nblocks * @sizeOf(Block) < (1 << 23));
                    std.debug.assert(@alignOf(Block) >= 8 and blocks_off % 8 == 0);
                }
                if (!e.chain) return;
                const ret_m = rg.memberAt(ret_pc) orelse return;
                if (!rg.isHomeMember(ret_m)) return;
                const ret_b = rg.block(ret_m);
                if (ret_b.ninsn > xfer_ninsn_mask) return;
                const boff: u64 = blocks_off + @as(u64, rg.idx[ret_m]) * @sizeOf(Block);
                if (!e.relocatable and boff >= (1 << 23)) return;
                const info_lo: u64 = (boff >> 3) | (@as(u64, ret_m & xfer_entry_mask) << xfer_entry_shift) | (@as(u64, ret_b.ninsn) << xfer_ninsn_shift);
                e.has_ras_push = true;
                const ras_idx_off = jit_off + @offsetOf(State, "ras_idx");
                const ras_off = jit_off + @offsetOf(State, "ras");
                const cur_slot_off = jit_off + @offsetOf(State, "cur_slot");

                if (!e.ro_sealed) {
                    // Non-RO-sealed regions may have `ret_b` invalidated by fine-grained
                    // SMC (`b.tgen = 0`), page retire (`retireExecPage`/`unmarkPage`), or
                    // `tlb_x` eviction while the caller block stays valid. Verify `ret_b`
                    // is still valid under a live exec-TLB entry before pushing it for
                    // unchecked RAS re-entry.
                    const xset: u64 = tlb_x_off + 2 * ((ret_pc >> 12) % xtlb_sets) * @sizeOf(XTlb) + @offsetOf(XTlb, "gen");
                    if (e.relocatable) {
                        if (!e.ok) return;
                        std.debug.assert(e.pool_ptr != 0);
                        if (e.hasPtrs()) {
                            e.getRaw(e.pool_ptr);
                            e.mem(W.i32_load, 2, pool_members_off + @as(u64, ret_m) * 4);
                            e.ptrCpu();
                            e.op(W.i32_add);
                            e.mem(W.i64_load, 3, @offsetOf(Block, "tgen"));
                        } else {
                            e.get(l_cpu);
                            e.emitMemberBoff(ret_m);
                            e.op(W.i64_add);
                            e.addr();
                            e.mem(W.i64_load, 3, @offsetOf(Block, "tgen"));
                        }
                    } else {
                        e.ptrCpu();
                        e.mem(W.i64_load, 3, boff + @offsetOf(Block, "tgen"));
                    }
                    e.tee(I.l_va);
                    e.op(W.i64_eqz);
                    e.op(W.i32_eqz);
                    if (e.pic_pc) {
                        const xoff = tlb_x_off + @offsetOf(XTlb, "gen");
                        e.get(I.l_va);
                        e.emitXtlbGenPtr(ret_pc);
                        if (e.hasPtrs()) {
                            e.tee(I.lE32());
                            e.mem(W.i64_load, 3, xoff);
                            e.op(W.i64_eq);
                            e.get(I.l_va);
                            e.get(I.lE32());
                            e.mem(W.i64_load, 3, xoff + @sizeOf(XTlb));
                        } else {
                            if (e.mem32) e.op(W.i64_ext_u);
                            e.tee(I.l_e);
                            e.addr();
                            e.mem(W.i64_load, 3, xoff);
                            e.op(W.i64_eq);
                            e.get(I.l_va);
                            e.get(I.l_e);
                            e.addr();
                            e.mem(W.i64_load, 3, xoff + @sizeOf(XTlb));
                        }
                    } else {
                        e.get(I.l_va);
                        e.ptrCpu();
                        e.mem(W.i64_load, 3, xset);
                        e.op(W.i64_eq);
                        e.get(I.l_va);
                        e.ptrCpu();
                        e.mem(W.i64_load, 3, xset + @sizeOf(XTlb));
                    }
                    e.op(W.i64_eq);
                    e.op(W.i32_or);
                    e.op(W.i32_and);
                    e.open(W.@"if", W.void_t);
                }

                if (e.hasPtrs()) {
                    const re = I.lE32();
                    e.ptrCpu();
                    e.ptrCpu();
                    e.mem(W.i32_load, 2, ras_idx_off);
                    e.tee(re);
                    e.k32(1);
                    e.op(W.i32_add);
                    e.k32(3);
                    e.op(W.i32_and);
                    e.mem(W.i32_store, 2, ras_idx_off);

                    e.get(re);
                    e.k32(3);
                    e.op(W.i32_and);
                    e.k32(4);
                    e.op(W.i32_shl);
                    e.ptrCpu();
                    e.op(W.i32_add);
                    e.tee(re);
                    e.emitPc(ret_pc);
                    e.mem(W.i64_store, 3, ras_off);

                    e.get(re);
                    e.ptrCpu();
                    e.mem(W.i64_load32_u, 2, cur_slot_off);
                    e.k64(32);
                    e.op(W.i64_shl);
                    if (e.relocatable) {
                        const meta_bits: u64 = (@as(u64, ret_m & xfer_entry_mask) << xfer_entry_shift) | (@as(u64, ret_b.ninsn) << xfer_ninsn_shift);
                        if (meta_bits != 0) {
                            e.k64(meta_bits);
                            e.op(W.i64_or);
                        }
                        e.emitMemberBoff(ret_m);
                        e.k64(3);
                        e.op(W.i64_shr_u);
                        e.op(W.i64_or);
                    } else {
                        e.k64(info_lo);
                        e.op(W.i64_or);
                    }
                    e.mem(W.i64_store, 3, ras_off + 8);
                } else {
                    e.ptrCpu();
                    e.ptrCpu();
                    e.mem(W.i64_load32_u, 2, ras_idx_off);
                    e.tee(I.l_va);
                    e.k64(1);
                    e.op(W.i64_add);
                    e.k64(3);
                    e.op(W.i64_and);
                    e.mem(W.i64_store32, 2, ras_idx_off);

                    e.get(l_cpu);
                    e.get(I.l_va);
                    e.k64(3);
                    e.op(W.i64_and);
                    e.k64(4);
                    e.op(W.i64_shl);
                    e.op(W.i64_add);
                    e.tee(I.l_e);
                    e.addr();
                    e.emitPc(ret_pc);
                    e.mem(W.i64_store, 3, ras_off);

                    e.get(I.l_e);
                    e.addr();
                    e.ptrCpu();
                    e.mem(W.i64_load32_u, 2, cur_slot_off);
                    e.k64(32);
                    e.op(W.i64_shl);
                    if (e.relocatable) {
                        const meta_bits: u64 = (@as(u64, ret_m & xfer_entry_mask) << xfer_entry_shift) | (@as(u64, ret_b.ninsn) << xfer_ninsn_shift);
                        if (meta_bits != 0) {
                            e.k64(meta_bits);
                            e.op(W.i64_or);
                        }
                        e.emitMemberBoff(ret_m);
                        e.k64(3);
                        e.op(W.i64_shr_u);
                        e.op(W.i64_or);
                    } else {
                        e.k64(info_lo);
                        e.op(W.i64_or);
                    }
                    e.mem(W.i64_store, 3, ras_off + 8);
                }
                if (!e.ro_sealed) e.close();
            }

            pub fn chainOut(e: *Emit, side_ninsn: ?u64, can_grow: bool, has_ret: bool) void {
                e.chainOutImpl(side_ninsn, can_grow, has_ret, false);
            }

            pub fn chainOutImpl(e: *Emit, side_ninsn: ?u64, can_grow: bool, has_ret: bool, skip_code_check: bool) void {
                if (comptime ir_only) unreachable;
                if (!e.chain) return;
                if (side_ninsn) |ni| {
                    e.get(I.l_code);
                    e.k64(code_side);
                    e.op(W.i64_ge_u);
                    e.open(W.@"if", W.void_t);
                    if (!e.no_budget) {
                        e.get(l_jl);
                        e.k64(ni - 1 + code_side);
                        e.op(W.i64_add);
                        e.get(I.l_code);
                        e.op(W.i64_sub);
                        e.set(l_jl);
                    }
                    e.k64(code_done_side);
                    e.set(I.l_code);
                    e.close();
                }
                const lt = l_tg; // a region local of the core, free at the exit
                const xfer_off = jit_off + @offsetOf(State, "xfer");
                const xfer_mask: u64 = (xfer_sets - 1) << 5;
                e.open(W.block, W.void_t); // leave: return to run
                // done or side exit (not stop / syscall / handback); straight-line fast path
                if (!skip_code_check) {
                    e.get(I.l_code);
                    e.k64(code_done);
                    e.op(W.i64_sub);
                    e.k64(code_done_stop - code_done);
                    e.op(W.i64_ge_u);
                    e.hintUnlikely();
                    e.op(W.br_if);
                    e.uleb(0);
                }
                // When this module/cluster can exit via `RET X30`, probe the 1-cache-line
                // 4-entry Software RAS ring first so cross-region `BL`/`BLR` -> `RET X30`
                // hits even on cold return sites and skips the 64 KiB `xfer` hash probe.
                if (has_ret) {
                    const ras_idx_off = jit_off + @offsetOf(State, "ras_idx");
                    const ras_off = jit_off + @offsetOf(State, "ras");
                    e.open(W.block, W.void_t); // $got_lt
                    if (e.hasPtrs()) {
                        const re = I.lE32();
                        e.ptrCpu();
                        e.mem(W.i32_load, 2, ras_idx_off);
                        e.k32(1);
                        e.op(W.i32_sub);
                        e.k32(3);
                        e.op(W.i32_and);
                        e.tee(re);
                        e.op(W.i64_ext_u);
                        e.set(I.l_va);
                        e.get(re);
                        e.k32(4);
                        e.op(W.i32_shl);
                        e.ptrCpu();
                        e.op(W.i32_add);
                        e.tee(re);
                        e.mem(W.i64_load, 3, ras_off);
                        e.get(I.l_npc);
                        e.op(W.i64_eq);
                        e.open(W.@"if", W.void_t);
                        e.get(re);
                        e.mem(W.i64_load, 3, ras_off + 8);
                        e.tee(lt);
                        e.k64(0);
                        e.op(W.i64_ne);
                        e.open(W.@"if", W.void_t);
                        e.ptrCpu();
                        e.get(I.l_va);
                        e.mem(W.i64_store32, 2, ras_idx_off);
                        e.op(W.br);
                        e.uleb(2);
                        e.close();
                        e.close();
                    } else {
                        e.ptrCpu();
                        e.mem(W.i64_load32_u, 2, ras_idx_off);
                        e.k64(1);
                        e.op(W.i64_sub);
                        e.k64(3);
                        e.op(W.i64_and);
                        e.tee(I.l_va);
                        e.k64(4);
                        e.op(W.i64_shl);
                        e.get(l_cpu);
                        e.op(W.i64_add);
                        e.tee(I.l_e);
                        e.addr();
                        e.mem(W.i64_load, 3, ras_off);
                        e.get(I.l_npc);
                        e.op(W.i64_eq);
                        e.open(W.@"if", W.void_t);
                        e.get(I.l_e);
                        e.addr();
                        e.mem(W.i64_load, 3, ras_off + 8);
                        e.tee(lt);
                        e.k64(0);
                        e.op(W.i64_ne);
                        e.open(W.@"if", W.void_t);
                        e.ptrCpu();
                        e.get(I.l_va);
                        e.mem(W.i64_store32, 2, ras_idx_off);
                        e.op(W.br);
                        e.uleb(2);
                        e.close();
                        e.close();
                    }
                }
                const miss_depth: u64 = if (has_ret) 2 else 1;
                // 2-way MRU transfer cache probe (populated by `enter`,
                // invalidated on TLB flush / slot free / code invalidation).
                // Way-0 hit is the MRU straight-line fast path; way-0 miss is hinted unlikely.
                if (e.hasPtrs()) {
                    const xe = I.lE32();
                    const xbase: u64 = if (e.relocatable) xfer_off else 0;
                    e.get(I.l_npc);
                    e.op(W.i32_wrap);
                    e.tee(xe);
                    e.k32(3);
                    e.op(W.i32_shl);
                    e.get(xe);
                    e.k32(8);
                    e.op(W.i32_shr_u);
                    e.op(W.i32_xor);
                    e.k32(@intCast(xfer_mask));
                    e.op(W.i32_and);
                    if (e.relocatable) {
                        e.ptrCpu();
                    } else {
                        e.k32(@bitCast(@as(u32, @truncate(@intFromPtr(e.cpu()) + xfer_off))));
                    }
                    e.op(W.i32_add);
                    e.tee(xe);
                    e.mem(W.i64_load, 3, xbase);
                    e.get(I.l_npc);
                    e.op(W.i64_ne);
                    e.hintUnlikely();
                    e.open(W.@"if", W.i64_t);
                    e.get(xe);
                    e.mem(W.i64_load, 3, xbase + 16);
                    e.get(I.l_npc);
                    e.op(W.i64_ne);
                    e.hintUnlikely();
                    e.op(W.br_if);
                    e.uleb(miss_depth); // miss -> leave (return to run, populates xfer)
                    e.get(xe);
                    e.mem(W.i64_load, 3, xbase + 24);
                    e.op(W.@"else");
                    e.get(xe);
                    e.mem(W.i64_load, 3, xbase + 8);
                    e.close();
                    e.set(lt);
                } else {
                    // l_e = cpu + (((l_npc << 3) ^ (l_npc >> 8)) & ((xfer_sets - 1) << 5))
                    e.get(l_cpu);
                    e.get(I.l_npc);
                    e.k64(3);
                    e.op(W.i64_shl);
                    e.get(I.l_npc);
                    e.k64(8);
                    e.op(W.i64_shr_u);
                    e.op(W.i64_xor);
                    e.k64(xfer_mask);
                    e.op(W.i64_and);
                    e.op(W.i64_add);
                    e.tee(I.l_e);
                    e.addr();
                    e.mem(W.i64_load, 3, xfer_off);
                    e.get(I.l_npc);
                    e.op(W.i64_ne);
                    e.hintUnlikely();
                    e.open(W.@"if", W.i64_t);
                    e.get(I.l_e);
                    e.addr();
                    e.mem(W.i64_load, 3, xfer_off + 16);
                    e.get(I.l_npc);
                    e.op(W.i64_ne);
                    e.hintUnlikely();
                    e.op(W.br_if);
                    e.uleb(miss_depth); // miss -> leave (return to run, populates xfer)
                    e.get(I.l_e);
                    e.addr();
                    e.mem(W.i64_load, 3, xfer_off + 24);
                    e.op(W.@"else");
                    e.get(I.l_e);
                    e.addr();
                    e.mem(W.i64_load, 3, xfer_off + 8);
                    e.close();
                    e.set(lt);
                }
                if (has_ret) e.close(); // $got_lt
                // Hit: lt holds packed target info (boff>>3:20 | entry_m:5 | ninsn:7 | slot:16 | tidx:16)
                if (!e.no_budget) {
                    e.get(lt);
                    e.k64(xfer_ninsn_shift);
                    e.op(W.i64_shr_u);
                    e.k64(xfer_ninsn_mask);
                    e.op(W.i64_and);
                    e.set(I.l_va); // target ninsn
                }
                // Open regions count exit-growth hits on targets of another slot.
                // Keep `l_cur` intact (used by `regionExit` if we fall through to `run`).
                if (can_grow) {
                    const own = l_next;
                    const h = l_g;
                    const hits_off = @offsetOf(Block, "jx") + @offsetOf(BlockState, "hits");
                    // Compute target block address once (native i32 in I.lE32() on hasPtrs(),
                    // else i64 in I.l_e; reused for `hits` and `cur`).
                    if (e.hasPtrs()) {
                        e.ptrCpu();
                        e.get(lt);
                        e.op(W.i32_wrap);
                        e.k32(@intCast(xfer_boff_mask));
                        e.op(W.i32_and);
                        e.k32(3);
                        e.op(W.i32_shl);
                        e.op(W.i32_add);
                        e.set(I.lE32());
                    } else {
                        e.get(l_cpu);
                        e.get(lt);
                        e.k64(xfer_boff_mask);
                        e.op(W.i64_and);
                        e.k64(3);
                        e.op(W.i64_shl);
                        e.op(W.i64_add);
                        e.set(I.l_e);
                    }
                    // `cur_slot` holds slot | (closed ? 0x8000 : 0): a single open +
                    // cross-slot check avoids loading `lay.pool`, `PoolEntry.page`,
                    // and `PoolEntry.size` on every chained exit.
                    e.ptrCpu();
                    e.mem(W.i64_load16_u, 1, jit_off + @offsetOf(State, "cur_slot"));
                    e.tee(own);
                    e.k64(slot_closed_bit);
                    e.op(W.i64_lt_u);
                    e.get(lt);
                    e.k64(32);
                    e.op(W.i64_shr_u);
                    e.k64(cur_slot_mask);
                    e.op(W.i64_and);
                    e.get(own);
                    e.op(W.i64_ne);
                    e.op(W.i32_and);
                    e.open(W.@"if", W.void_t);
                    if (e.hasPtrs()) e.get(I.lE32()) else {
                        e.get(I.l_e);
                        e.addr();
                    }
                    e.mem(W.i64_load32_u, 2, hits_off);
                    e.k64(1);
                    e.op(W.i64_add);
                    e.tee(h);
                    e.ptrCpu();
                    e.mem(W.i64_load32_u, 2, jit_off + @offsetOf(State, "grow_threshold"));
                    e.op(W.i64_const);
                    const kp = e.reserve();
                    if (e.n_kb_patch < max_members) {
                        e.kb_patch[e.n_kb_patch] = kp;
                        e.n_kb_patch += 1;
                    }
                    if (e.ok) Emit.patchSleb32(e.buf, kp, 1 << chain_grow_shift);
                    e.op(W.i64_mul);
                    e.op(W.i64_ge_u);
                    e.hintUnlikely();
                    e.op(W.br_if);
                    e.uleb(1); // leave
                    if (e.hasPtrs()) e.get(I.lE32()) else {
                        e.get(I.l_e);
                        e.addr();
                    }
                    e.get(h);
                    e.mem(W.i64_store32, 2, hits_off);
                    e.close();
                }
                // the budget covers it, nothing stops it (single merged branch;
                // non-loop exit poll uses plain `i32.load` to avoid `LDAR` barrier).
                e.plain_irq_poll = true;
                I.poll(e);
                e.plain_irq_poll = false;
                if (!e.no_budget) {
                    e.get(l_jl);
                    e.get(I.l_va);
                    e.op(W.i64_lt_u);
                    e.op(W.i32_or);
                }
                e.hintUnlikely();
                e.op(W.br_if);
                e.uleb(0);
                // charge, cur, cur_entry, cur_base, cur_slot, slot_ref[slot] = 1, tail-call target
                if (!e.no_budget) {
                    e.get(l_jl);
                    e.get(I.l_va);
                    e.op(W.i64_sub);
                    e.set(l_jl);
                }
                e.ptrCpu();
                if (can_grow) {
                    if (e.hasPtrs()) {
                        e.get(I.lE32());
                        e.op(W.i64_ext_u);
                    } else {
                        e.get(I.l_e);
                    }
                } else {
                    e.get(l_cpu);
                    e.get(lt);
                    e.k64(xfer_boff_mask);
                    e.op(W.i64_and);
                    e.k64(3);
                    e.op(W.i64_shl);
                    e.op(W.i64_add);
                }
                e.mem(W.i64_store, 3, jit_off + @offsetOf(State, "cur"));
                e.ptrCpu();
                e.get(lt);
                e.k64(xfer_entry_shift);
                e.op(W.i64_shr_u);
                e.op(W.i32_wrap);
                e.k32(@intCast(xfer_entry_mask));
                e.op(W.i32_and);
                e.mem(W.i32_store, 2, jit_off + @offsetOf(State, "cur_entry"));
                if (e.relocatable) {
                    e.ptrCpu();
                    e.get(I.l_npc);
                    e.k64(~@as(u64, 0xfff));
                    e.op(W.i64_and);
                    e.mem(W.i64_store, 3, jit_off + @offsetOf(State, "cur_base"));
                }
                e.ptrCpu();
                e.get(lt);
                e.k64(32);
                e.op(W.i64_shr_u);
                e.mem(W.i64_store32, 2, jit_off + @offsetOf(State, "cur_slot"));
                // Branchless second-chance clock mark: slot_ref[(lt >> 32) & cur_slot_mask] = 1
                const slot_ref_off = jit_off + @offsetOf(State, "slot_ref");
                e.ptrCpu();
                e.get(lt);
                e.k64(32);
                e.op(W.i64_shr_u);
                if (e.mem32) {
                    e.op(W.i32_wrap);
                    e.k32(@intCast(cur_slot_mask));
                    e.op(W.i32_and);
                    e.op(W.i32_add);
                } else {
                    e.k64(cur_slot_mask);
                    e.op(W.i64_and);
                    e.op(W.i64_add);
                }
                e.k32(1);
                e.mem(W.i32_store8, 0, slot_ref_off);
                e.statCx(Cx.chained);
                if (e.tail) {
                    e.tailCallSlot(lt);
                } else {
                    // Unwind to enter before the next call so chains use constant stack.
                    if (e.no_budget) {
                        e.k64(code_chain);
                    } else {
                        e.get(l_jl);
                        e.k64(8);
                        e.op(W.i64_shl);
                        e.k64(code_chain);
                        e.op(W.i64_or);
                    }
                    e.op(W.@"return");
                }
                e.close(); // leave
                e.statCx(Cx.chain_left);
            }

            /// Append tiny 12-byte `"kwemu.ro"` custom section (`[1]`) when
            /// `e.ro_sealed == true` so Super-Module AOT (`super_aot.rs`) has exact
            /// per-module RO-sealed provenance (zero runtime cost; ignored by engines).
            fn roSection(e: *Emit) void {
                if (comptime ir_only) unreachable;
                if (!e.ro_sealed or e.pos + 12 > buf_size) return;
                e.ops(&.{ 0x00, 0x0a, 0x08, 'k', 'w', 'e', 'm', 'u', '.', 'r', 'o', 0x01 });
            }

            inline fn sliceHasPc(pcs: []const u64, pc: u64) bool {
                for (pcs) |v| {
                    if (v == pc) return true;
                }
                return false;
            }

            /// Append `"kwemu.fn"` v1 custom section for relocatable / Super-AOT-eligible
            /// modules (`cap_relocatable`), right after `roSection()` so code-section and
            /// `metadata.code.branch_hint` offsets stay 100% untouched. Never overflows
            /// `e.buf` or causes a compile failure.
            noinline fn fnSection(e: *Emit, b: *const Block, rg: ?*const Region, single_u: usize) void {
                if (comptime ir_only) unreachable;
                if (!e.relocatable) return;
                const c_cpu = e.cpu();
                const tr = c_cpu.priv.jit.fnTracker();

                var member_pcs: [max_members]u64 = undefined;
                var n_members: usize = 0;
                if (rg) |r| {
                    n_members = r.n;
                    for (0..r.n) |m| member_pcs[m] = r.block(m).pc;
                } else {
                    n_members = 1;
                    member_pcs[0] = b.pc;
                }
                const mslice = member_pcs[0..n_members];

                const OpT = @typeInfo(@TypeOf(I.ops(c_cpu, b))).pointer.child;
                const H = @FieldType(OpT, "h");

                // Pass 1: note all direct `BL`/`BL_F` call targets first so known callees
                // (including inlined guest RO leaf callees inside `rg`) are never re-parented.
                var guest_callee_mask: u32 = 0;
                for (0..n_members) |m| {
                    const blk = if (rg) |r| r.block(m) else b;
                    const all = I.ops(c_cpu, blk);
                    const max_u = if (rg == null) single_u else all.len;
                    var u: usize = 0;
                    while (u < all.len and u < max_u and I.supported(all[u])) u += 1;
                    for (all[0..u]) |o| {
                        var callee_opt: ?u64 = null;
                        if (comptime @hasField(H, "bl")) {
                            if (o.h == .bl) callee_opt = I.targets(o, blk)[0];
                        }
                        if (callee_opt == null and comptime @hasField(H, "bl_f")) {
                            if (o.h == .bl_f and o.imm != 0) callee_opt = o.imm;
                        }
                        if (callee_opt) |callee| {
                            tr.noteCallTarget(callee);
                            if (rg) |r| {
                                if (r.memberAt(callee)) |cm| {
                                    if (cm != 0) guest_callee_mask |= @as(u32, 1) << @intCast(cm);
                                }
                            }
                        }
                    }
                }

                // Pass 2: collect outgoing control-flow edges and total covered instructions.
                // Overlay `exits` onto `e.x.ir` (dead after code emission) to keep kernel stack small.
                var total_insns: u32 = 0;
                const use_ir_for_exits = comptime @hasField(@TypeOf(e.x), "ir") and
                    @sizeOf([128]fn_tag.ExitEdge) <= @sizeOf(@FieldType(@TypeOf(e.x), "ir")) and
                    @alignOf([128]fn_tag.ExitEdge) <= @alignOf(@FieldType(@TypeOf(e.x), "ir"));
                var exits_fallback: if (use_ir_for_exits) void else [128]fn_tag.ExitEdge = undefined;
                const exits: *[128]fn_tag.ExitEdge = if (use_ir_for_exits) blk_ex: {
                    if (comptime @hasField(@TypeOf(e.x), "ir_cached")) e.x.ir_cached = false;
                    break :blk_ex @ptrCast(@alignCast(&e.x.ir));
                } else &exits_fallback;
                var n_exits: usize = 0;
                const pushExit = struct {
                    fn add(buf: *[128]fn_tag.ExitEdge, n: *usize, edge: fn_tag.ExitEdge) void {
                        for (buf[0..n.*]) |prev| {
                            if (prev.target_pc == edge.target_pc and prev.kind == edge.kind) return;
                        }
                        if (n.* < buf.len) {
                            buf[n.*] = edge;
                            n.* += 1;
                        }
                    }
                }.add;

                for (0..n_members) |m| {
                    const blk = if (rg) |r| r.block(m) else b;
                    const all = I.ops(c_cpu, blk);
                    const max_u = if (rg == null) single_u else all.len;
                    var u: usize = 0;
                    while (u < all.len and u < max_u and I.supported(all[u])) u += 1;
                    total_insns +|= if (u == all.len) blk.ninsn else @intCast(u);
                    // Skip exits of guest RO leaf callees pulled into this caller's region:
                    // their own module already tracks their function ownership and exits.
                    if (m > 0 and (guest_callee_mask & (@as(u32, 1) << @intCast(m))) != 0) continue;

                    var pc = blk.pc;
                    for (all[0..u]) |o| {
                        if (comptime @hasField(H, "bl")) {
                            if (o.h == .bl) {
                                const ts = I.targets(o, blk);
                                if (ts[0]) |callee| pushExit(exits, &n_exits, .{ .target_pc = callee, .kind = .call });
                                if (ts[1]) |ret_pc| {
                                    if (!sliceHasPc(mslice, ret_pc)) {
                                        pushExit(exits, &n_exits, .{ .target_pc = ret_pc, .kind = .call_return });
                                    }
                                }
                                pc = I.nextPc(o, pc);
                                continue;
                            }
                        }
                        if (comptime @hasField(H, "bl_f")) {
                            if (o.h == .bl_f) {
                                if (o.imm != 0) pushExit(exits, &n_exits, .{ .target_pc = o.imm, .kind = .call });
                                const ts = I.targets(o, blk);
                                if (ts[0]) |ret_pc| {
                                    if (!sliceHasPc(mslice, ret_pc)) {
                                        pushExit(exits, &n_exits, .{ .target_pc = ret_pc, .kind = .call_return });
                                    }
                                }
                                pc = I.nextPc(o, pc);
                                continue;
                            }
                        }
                        if (comptime @hasField(H, "blr")) {
                            if (o.h == .blr) {
                                const ts = I.targets(o, blk);
                                if (ts[0]) |ret_pc| {
                                    if (!sliceHasPc(mslice, ret_pc)) {
                                        pushExit(exits, &n_exits, .{ .target_pc = ret_pc, .kind = .call_return });
                                    }
                                }
                                pc = I.nextPc(o, pc);
                                continue;
                            }
                        }
                        if (comptime @hasField(H, "br")) {
                            if (o.h == .br) {
                                if (o.d != 0) {
                                    pushExit(exits, &n_exits, .{ .target_pc = 0, .kind = .ret });
                                } else {
                                    pushExit(exits, &n_exits, .{ .target_pc = 0, .kind = .indirect_branch });
                                }
                                pc = I.nextPc(o, pc);
                                continue;
                            }
                        }
                        if (comptime @hasField(H, "generic")) {
                            if (o.h == .generic) {
                                if ((o.aux() & 0xffe0_001f) == 0xd400_0001) {
                                    pushExit(exits, &n_exits, .{ .target_pc = 0, .kind = .syscall });
                                }
                                pc = I.nextPc(o, pc);
                                continue;
                            }
                        }
                        for (I.targets(o, blk)) |t_opt| {
                            if (t_opt) |tpc| {
                                if (!sliceHasPc(mslice, tpc)) {
                                    pushExit(exits, &n_exits, .{ .target_pc = tpc, .kind = .branch });
                                }
                            }
                        }
                        pc = I.nextPc(o, pc);
                    }
                    if (u < all.len) {
                        const o = all[u];
                        const is_svc = (comptime @hasField(H, "generic")) and o.h == .generic and (o.aux() & 0xffe0_001f) == 0xd400_0001;
                        if (is_svc) {
                            pushExit(exits, &n_exits, .{ .target_pc = 0, .kind = .syscall });
                        } else {
                            pushExit(exits, &n_exits, .{ .target_pc = pc, .kind = .branch });
                        }
                    }
                }

                // If `entry_pc` is not yet owned, adopt any non-callee member's existing
                // tracked function owner so fragments of one function share `fn_entry_pc`.
                const entry_pc = mslice[0];
                if (n_members > 1 and tr.resolveFnEntry(entry_pc) == entry_pc and !tr.isKnownFnEntry(entry_pc)) {
                    for (mslice[1..], 1..) |mpc, m| {
                        if ((guest_callee_mask & (@as(u32, 1) << @intCast(m))) != 0) continue;
                        if (tr.isKnownFnEntry(mpc)) continue;
                        const cand = tr.resolveFnEntry(mpc);
                        if (cand != mpc) {
                            tr.associateBlock(entry_pc, cand);
                            break;
                        }
                    }
                }

                const extra: u8 = if (e.ro_sealed) fn_tag.flag_ro_sealed else 0;
                const meta = tr.classifyAndTrackRegion(
                    entry_pc,
                    total_insns,
                    mslice,
                    exits[0..n_exits],
                    extra,
                ) catch return;
                const need = meta.encodedLen();
                if (e.pos + need > buf_size) return;
                const written = fn_tag.encodeFnSection(e.buf[e.pos..buf_size], meta) catch return;
                e.pos += written;
                e.hint_len += written;
            }

            const AbiExitSite = struct {
                target_pc: u64,
                site_off: u32,
                site_len: u16,
                site_kind: u8,
                site_flags: u8,
            };

            fn classifyAbiExit(c_cpu: *Cpu, b: *const Block, rg: ?*const Region, single_u: usize, target_pc: u64, code_val: i64) u8 {
                if (code_val != code_done) return 0; // side exit -> chain_branch
                const OpT = @typeInfo(@TypeOf(I.ops(c_cpu, b))).pointer.child;
                const H = @FieldType(OpT, "h");
                const n_members: usize = if (rg) |r| r.n else 1;
                var saw_b = false;
                for (0..n_members) |m| {
                    const blk = if (rg) |r| r.block(m) else b;
                    const all = I.ops(c_cpu, blk);
                    const max_u = if (rg == null) single_u else all.len;
                    var u: usize = 0;
                    while (u < all.len and u < max_u and I.supported(all[u])) u += 1;
                    for (all[0..u]) |o| {
                        if (comptime @hasField(H, "bl")) {
                            if (o.h == .bl and o.imm == target_pc) return 1; // direct_bl_call
                        }
                        if (comptime @hasField(H, "b")) {
                            if (o.h == .b and o.imm == target_pc) saw_b = true;
                        }
                    }
                }
                return if (saw_b) 2 else 0; // 2 = tail_call, 0 = chain_branch
            }

            fn isRoTargetPc(e: *const Emit, c_cpu: *const Cpu, b: *const Block, target_pc: u64) bool {
                if (e.ro_sealed and (target_pc >> 12) == (b.pc >> 12)) return true;
                const bset = c_cpu.blockSet(target_pc);
                for (c_cpu.blocks()[bset..][0..kwemu.block_ways]) |*c| {
                    if (c.pc == target_pc and c_cpu.isBlockRoSealed(c)) return true;
                }
                return false;
            }

            /// Append `"kwemu.abi"` v1 custom section for relocatable modules
            /// (`cap_relocatable`), right after `"kwemu.fn"`. Never overflows
            /// `e.buf` or causes a compile failure.
            noinline fn abiSection(
                e: *Emit,
                b: *const Block,
                rg: ?*const Region,
                single_u: usize,
                use: Use,
                is_single_fn: bool,
                fn0_start: usize,
                fn0_end: usize,
            ) void {
                if (comptime ir_only) unreachable;
                if (!e.relocatable) return;
                const c_cpu = e.cpu();

                const gpr_live_in: u32 = if (comptime @hasField(Use, "read")) use.read else 0;
                const gpr_dirty: u32 = if (comptime @hasField(Use, "write")) use.write else 0;

                const inv: u16 = 0xffff;
                const phys_x: u16 = 0;
                const phys_cpu: u16 = 1;
                const phys_irq: u16 = 2;
                const phys_jl: u16 = 3;
                var phys_npc: u16 = inv;
                var phys_code: u16 = inv;
                var phys_nzcv: u16 = inv;
                var phys_tpidr: u16 = inv;
                var gpr_locals: [32]u16 = @splat(inv);
                var vreg_locals: [32]u16 = @splat(inv);
                var n_vreg_locals: u16 = 0;

                if (!e.v2 and is_single_fn) {
                    if (comptime @hasField(@TypeOf(e.x), "lm")) {
                        const cm_a64 = @import("../a64/jit/common.zig");
                        const lm = &e.x.lm;
                        const resolve = struct {
                            fn f(m: *const @TypeOf(e.x.lm), vloc: u32) u16 {
                                if (!m.active) return @intCast(vloc);
                                if (vloc >= m.map.len) return 0xffff;
                                return m.map[vloc];
                            }
                        }.f;
                        phys_npc = resolve(lm, I.l_npc);
                        phys_code = resolve(lm, I.l_code);
                        if (comptime @hasField(Use, "flags_read") and @hasField(Use, "flags_write")) {
                            if (use.flags_read or use.flags_write) phys_nzcv = resolve(lm, cm_a64.l_nzcv);
                        }
                        if (comptime @hasField(Use, "tpidr_read") and @hasField(Use, "tpidr_write")) {
                            if (use.tpidr_read or use.tpidr_write) phys_tpidr = resolve(lm, cm_a64.l_tpidr);
                        }
                        const x_live = gpr_live_in | gpr_dirty;
                        for (0..32) |s| {
                            if ((x_live & (@as(u32, 1) << @intCast(s))) != 0) {
                                gpr_locals[s] = resolve(lm, cm_a64.local(@intCast(s)));
                            }
                        }
                        if (comptime @hasField(Use, "vread") and @hasField(Use, "vwrite")) {
                            const v_live = use.vread | use.vwrite;
                            if (e.simd and v_live != 0) {
                                n_vreg_locals = 32;
                                for (0..32) |vn| {
                                    if ((v_live & (@as(u32, 1) << @intCast(vn))) != 0) {
                                        vreg_locals[vn] = resolve(lm, cm_a64.vloc(@intCast(vn)));
                                    }
                                }
                            }
                        }
                    }
                }

                // Overlay `exit_sites` onto `e.x.ir` (dead after code emission) for zero stack cost.
                const max_abi_exits = 64;
                const use_ir_for_sites = comptime @hasField(@TypeOf(e.x), "ir") and
                    @sizeOf([max_abi_exits]AbiExitSite) <= @sizeOf(@FieldType(@TypeOf(e.x), "ir")) and
                    @alignOf([max_abi_exits]AbiExitSite) <= @alignOf(@FieldType(@TypeOf(e.x), "ir"));
                var sites_fallback: if (use_ir_for_sites) void else [max_abi_exits]AbiExitSite = undefined;
                const sites: *[max_abi_exits]AbiExitSite = if (use_ir_for_sites) blk_s: {
                    if (comptime @hasField(@TypeOf(e.x), "ir_cached")) e.x.ir_cached = false;
                    break :blk_s @ptrCast(@alignCast(&e.x.ir));
                } else &sites_fallback;
                var n_exit_sites: u16 = 0;
                var prologue_end: u32 = 0;
                var epilogue_start: u32 = 0;

                if (!e.v2 and is_single_fn and fn0_end > fn0_start and fn0_end <= e.pos) {
                    const fn_bytes = e.buf[fn0_start..fn0_end];
                    const fn_len = fn_bytes.len;
                    var lp: usize = 0;
                    if (finReadUleb(fn_bytes, &lp, fn_len)) |ng| {
                        var ok_decl = true;
                        for (0..@intCast(@min(ng, 64))) |_| {
                            if (finReadUleb(fn_bytes, &lp, fn_len) == null or lp >= fn_len) {
                                ok_decl = false;
                                break;
                            }
                            lp += 1;
                        }
                        if (ok_decl and ng <= 64) {
                            const code_start = lp;
                            var exit_open: usize = 0;
                            var exit_close_end: usize = 0;
                            var nest: u32 = 0;
                            var sp: usize = code_start;
                            while (sp < fn_len) {
                                const in0 = finDecodeInsn(fn_bytes, sp, fn_len) orelse break;
                                // Match constant-PC or PIC-relative exit sequence inside `$exit`:
                                //   (i64.const <target_pc> | local.get pc_base [; i64.const <delta>; i64.add]);
                                //   local.set l_npc; i64.const <code_val>; local.set l_code; [optional br <nest - 1>]
                                if (exit_open != 0 and exit_close_end == 0 and
                                    phys_npc != inv and phys_code != inv and
                                    n_exit_sites < max_abi_exits)
                                {
                                    var matched_pc: ?struct { target_pc: u64, after_pc: usize } = null;
                                    if (in0.op == W.i64_const) {
                                        matched_pc = .{ .target_pc = @bitCast(in0.val), .after_pc = in0.end };
                                    } else if (e.pic_pc and e.pc_base_final != inv and in0.op == W.local_get and @as(u64, @bitCast(in0.val)) == e.pc_base_final) {
                                        if (finDecodeInsn(fn_bytes, in0.end, fn_len)) |in_a| {
                                            if (in_a.op == W.local_set and @as(u64, @bitCast(in_a.val)) == phys_npc) {
                                                matched_pc = .{ .target_pc = e.pc_base, .after_pc = in0.end };
                                            } else if (in_a.op == W.i64_const) {
                                                if (finDecodeInsn(fn_bytes, in_a.end, fn_len)) |in_b| {
                                                    if (in_b.op == W.i64_add) {
                                                        matched_pc = .{ .target_pc = e.pc_base +% @as(u64, @bitCast(in_a.val)), .after_pc = in_b.end };
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    if (matched_pc) |mp| {
                                        if (finDecodeInsn(fn_bytes, mp.after_pc, fn_len)) |in1| {
                                            if (in1.op == W.local_set and @as(u64, @bitCast(in1.val)) == phys_npc) {
                                                if (finDecodeInsn(fn_bytes, in1.end, fn_len)) |in2| {
                                                    if (in2.op == W.i64_const and in2.val >= code_done and in2.val != code_syscall and in2.val != code_done_stop) {
                                                        if (finDecodeInsn(fn_bytes, in2.end, fn_len)) |in3| {
                                                            if (in3.op == W.local_set and @as(u64, @bitCast(in3.val)) == phys_code) {
                                                                var site_end: usize = in3.end;
                                                                if (finDecodeInsn(fn_bytes, in3.end, fn_len)) |in4| {
                                                                    if (in4.op == W.br and nest > 0 and @as(u64, @bitCast(in4.val)) == nest - 1) {
                                                                        site_end = in4.end;
                                                                    }
                                                                }
                                                                const target_pc: u64 = mp.target_pc;
                                                                const kind = classifyAbiExit(c_cpu, b, rg, single_u, target_pc, in2.val);
                                                                const sflags: u8 = if (isRoTargetPc(e, c_cpu, b, target_pc)) 0x01 else 0x00;
                                                                sites[n_exit_sites] = .{
                                                                    .target_pc = target_pc,
                                                                    .site_off = @intCast(in0.start - code_start),
                                                                    .site_len = @intCast(site_end - in0.start),
                                                                    .site_kind = kind,
                                                                    .site_flags = sflags,
                                                                };
                                                                n_exit_sites += 1;
                                                                sp = site_end;
                                                                continue;
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                sp = in0.end;
                                switch (in0.op) {
                                    W.block, W.loop, W.@"if" => {
                                        if (nest == 0 and in0.op == W.block and in0.imm2 == W.void_t and exit_open == 0) {
                                            exit_open = in0.start;
                                        }
                                        nest += 1;
                                    },
                                    W.end => {
                                        if (nest > 0) {
                                            nest -= 1;
                                            if (nest == 0 and exit_open != 0 and exit_close_end == 0) {
                                                exit_close_end = in0.end;
                                            }
                                        }
                                    },
                                    else => {},
                                }
                            }
                            if (exit_open >= code_start and exit_close_end > exit_open) {
                                prologue_end = @intCast(exit_open - code_start);
                                epilogue_start = @intCast(exit_close_end - code_start);
                            }
                        }
                    }
                }

                const inlineable_callee = !e.v2 and is_single_fn and e.ro_sealed and
                    prologue_end > 0 and epilogue_start > prologue_end and
                    e.pool_ptr == 0;
                var flags: u8 = 0;
                if (e.mem32) flags |= 0x01;
                if (e.hw_mmu) flags |= 0x02;
                if (e.simd) flags |= 0x04;
                if (e.ro_sealed) flags |= 0x08;
                if (e.v2) flags |= 0x10;
                if (e.no_budget) flags |= 0x20;
                if (inlineable_callee) flags |= 0x40;

                const sec_name = "kwemu.abi";
                const payload_len: usize = 116 + 2 * @as(usize, n_vreg_locals) + 16 * @as(usize, n_exit_sites);
                const body_len: usize = 1 + sec_name.len + payload_len;
                var uleb_tmp: [5]u8 = undefined;
                var uleb_len: usize = 0;
                finWriteUleb(&uleb_tmp, &uleb_len, body_len);
                const total_sec_len = 1 + uleb_len + body_len;
                if (e.pos + total_sec_len > buf_size) return;

                const start_pos = e.pos;
                var out = start_pos;
                e.buf[out] = 0x00; // custom section
                out += 1;
                @memcpy(e.buf[out .. out + uleb_len], uleb_tmp[0..uleb_len]);
                out += uleb_len;
                e.buf[out] = sec_name.len;
                out += 1;
                @memcpy(e.buf[out .. out + sec_name.len], sec_name);
                out += sec_name.len;

                // Fixed 116-byte header (little-endian).
                @memcpy(e.buf[out .. out + 4], "KWAB");
                e.buf[out + 4] = 1; // version = 1
                e.buf[out + 5] = flags;
                std.mem.writeInt(u16, e.buf[out + 6 ..][0..2], 0, .little); // reserved
                std.mem.writeInt(u64, e.buf[out + 8 ..][0..8], b.pc, .little);
                std.mem.writeInt(u32, e.buf[out + 16 ..][0..4], gpr_live_in, .little);
                std.mem.writeInt(u32, e.buf[out + 20 ..][0..4], gpr_dirty, .little);
                std.mem.writeInt(u32, e.buf[out + 24 ..][0..4], prologue_end, .little);
                std.mem.writeInt(u32, e.buf[out + 28 ..][0..4], epilogue_start, .little);
                std.mem.writeInt(u16, e.buf[out + 32 ..][0..2], phys_x, .little);
                std.mem.writeInt(u16, e.buf[out + 34 ..][0..2], phys_cpu, .little);
                std.mem.writeInt(u16, e.buf[out + 36 ..][0..2], phys_irq, .little);
                std.mem.writeInt(u16, e.buf[out + 38 ..][0..2], phys_jl, .little);
                std.mem.writeInt(u16, e.buf[out + 40 ..][0..2], phys_npc, .little);
                std.mem.writeInt(u16, e.buf[out + 42 ..][0..2], phys_code, .little);
                std.mem.writeInt(u16, e.buf[out + 44 ..][0..2], phys_nzcv, .little);
                std.mem.writeInt(u16, e.buf[out + 46 ..][0..2], phys_tpidr, .little);
                std.mem.writeInt(u16, e.buf[out + 48 ..][0..2], n_exit_sites, .little);
                std.mem.writeInt(u16, e.buf[out + 50 ..][0..2], n_vreg_locals, .little);
                for (0..32) |s| {
                    std.mem.writeInt(u16, e.buf[out + 52 + 2 * s ..][0..2], gpr_locals[s], .little);
                }
                out += 116;

                for (0..n_vreg_locals) |vn| {
                    std.mem.writeInt(u16, e.buf[out ..][0..2], vreg_locals[vn], .little);
                    out += 2;
                }
                for (sites[0..n_exit_sites]) |site| {
                    std.mem.writeInt(u64, e.buf[out ..][0..8], site.target_pc, .little);
                    std.mem.writeInt(u32, e.buf[out + 8 ..][0..4], site.site_off, .little);
                    std.mem.writeInt(u16, e.buf[out + 12 ..][0..2], site.site_len, .little);
                    e.buf[out + 14] = site.site_kind;
                    e.buf[out + 15] = site.site_flags;
                    out += 16;
                }
                std.debug.assert(out == start_pos + total_sec_len);
                e.pos = out;
                e.hint_len += total_sec_len;
            }


            fn tailCallSlot(e: *Emit, lt: u32) void {
                e.get(l_x);
                e.get(l_cpu);
                if (e.priv_mem32) {
                    e.ptrIrq();
                    e.op(W.i64_ext_u);
                } else {
                    e.get(l_irq);
                }
                e.get(l_jl);
                e.get(lt);
                e.k64(48);
                e.op(W.i64_shr_u);
                if (e.mem32) e.op(W.i32_wrap);
                e.op(0x13); // return_call_indirect
                e.uleb(0); // type 0
                e.uleb(0); // table 0
            }

            /// -Dkwemu-stats: count JitStats.hb[Cx.base + i] (`Cx`).
            pub fn statCx(e: *Emit, i: usize) void {
                if (!kwemu.stats_on) return;
                e.statAt(priv_off + @offsetOf(@FieldType(Cpu, "priv"), "stats") + @offsetOf(kwemu.Stats, "jit") + @offsetOf(kwemu.JitStats, "hb") + 8 * (Cx.base + i));
            }

            /// -Dkwemu-stats: count Stats.jx[i] in the generated code.
            pub fn statInc(e: *Emit, i: usize) void {
                if (!kwemu.stats_on) return;
                e.statAt(priv_off + @offsetOf(@FieldType(Cpu, "priv"), "stats") + @offsetOf(kwemu.Stats, "jit") + @offsetOf(kwemu.JitStats, "jx") + 8 * i);
            }

            fn statAt(e: *Emit, off: u64) void {
                e.get(l_cpu);
                e.addr();
                e.get(l_cpu);
                e.addr();
                e.mem(W.i64_load, 3, off);
                e.k64(1);
                e.op(W.i64_add);
                e.mem(W.i64_store, 3, off);
            }
        };

        const l_next = I.l_region;
        const l_cur = I.l_region + 1;
        const l_tg = I.l_region + 2;
        const l_g = I.l_region + 3;

        /// Compile b (it got hot); true: `run` must look b up again before it
        /// runs anything (`windowClose`).
        noinline fn compile(cpu: *Cpu, b: *Block) bool {
            @branchHint(.cold);
            const st = &cpu.priv.jit;
            if (!I.supported(I.ops(cpu, b)[0])) {
                b.jx.st = never;
                st.skips += 1;
                return false;
            }
            // Compiled blocks' ops live in the tenured ring (kwemu.zig, `Layout`),
            // numbered on for good; when the numbers run out, everything
            // compiled goes (b's ops may go with it: look it up again).
            if (cpu.tenuredWorn()) {
                cpu.resetTenured();
                if (b.op == kwemu.op_gone) return true;
            }
            windowOpen(cpu);
            // An interrupt that is already pending (an IPI sent just before the
            // window opened, whose sender may now be waiting) is taken first: the
            // block runs interpreted this pass, and its next pass compiles it.
            if (cpu.irq_pending) |p| {
                if (p.* != 0) return windowClose(cpu);
            }
            // The ring keeps dropping blocks that get hot again: the caches
            // take the larger layout, and b is gone with every other block.
            const forced = options.cache_grow_after != 0 and st.compiles >= options.cache_grow_after and cpu.cache_size < cpu.priv.grow.max;
            if (cpu.growDue() or forced) {
                // (Another CPU's kernel may clear cache_hold after it took the
                // bytes back: acquire, so that its last accesses to them come
                // before the grown caches write them; read again at the next
                // compile.)
                if (@atomicLoad(u32, &cpu.cache_hold, .acquire) == 0) {
                    cpu.grow();
                    _ = windowClose(cpu);
                    return true;
                }
                cpu.cache_ask = 1;
            }
            var rg: Region = .{ .cpu = cpu };
            gatherRegion(cpu, b, &rg);
            install(cpu, &rg, b.pc >> 12, null, 0);
            // Making room in the tenured ring may have dropped b's ops.
            return windowClose(cpu) or b.op == kwemu.op_gone;
        }

        /// Compile region `rg` (member 0 first) into a free pool entry for virtual
        /// page `page` and make it the home of every member that is not compiled
        /// elsewhere (the others are guests: their code is copied into this module,
        /// but `run` keeps entering them through their own region).
        /// `grow`: rg is the region in pool entry grow.? with a block added. If it
        /// does not fit the buffer, that region stays as it is (closed) instead of
        /// being cut: a cut would drop members, which then run interpreted until
        /// they get hot again; it also stays, closed, if the host refuses the
        /// new module, and is freed only once that is compiled. Otherwise member
        /// 0 is the block that got hot, which is never compiled again if this
        /// fails. Called inside the window
        /// (`windowOpen`).
        fn install(cpu: *Cpu, rg: *Region, page: u64, grow: ?u32, min_grow_n: usize) void {
            const st = &cpu.priv.jit;
            const b: *Block = &cpu.blocks()[rg.idx[0]];
            const hot = grow == null;
            // A module that does not fit the buffer is emitted again with less in
            // it: a region drops the members found last, down to b alone, and then
            // b is emitted for a shorter prefix (the rest is handed back), so a
            // block of many large ops is still compiled. Either way no other block
            // joins this region later (it would only push others out). Every retry
            // emits strictly less, so this ends; a module that did not fit is never
            // handed to the host. The code does not depend on the pool entry, so it
            // is emitted before one is taken.
            // Emit first, and tenure only the members that actually fit in the
            // emit buffer: avoids evicting live tenured blocks for members that
            // overflow and are dropped. Each member's `checkedEntry` reserves a
            // 5-byte i32.const for its op number, patched once tenured.
            var closed = false;
            var limit: usize = b.n;
            var len: usize = 0;
            while (true) {
                const saved_idx = rg.idx;
                len = while (true) {
                    var work_rg = rg.*;
                    work_rg.grow_slot = grow;
                    if (work_rg.n > 1) orderRegionRpo(cpu, &work_rg);
                    const b0 = if (work_rg.n > 1) work_rg.block(0) else b;
                    if (emitModuleClosed(cpu, b0, if (work_rg.n > 1) &work_rg else null, &limit, closed, true)) |n| {
                        if (work_rg.n > 1) {
                            rg.idx = work_rg.idx;
                            rg.op_patch = work_rg.op_patch;
                        }
                        break n;
                    } else |e| switch (e) {
                        error.Unsupported => {
                            if (grow) |g| {
                                closePoolSlot(cpu, g);
                                markXferSlotClosed(cpu, @intCast(g));
                            } else if (hot) {
                                b.jx.st = never;
                            }
                            st.skips += 1;
                            return;
                        },
                        error.Overflow => {
                            closed = true;
                            rg.idx = saved_idx;
                            if (grow) |g| {
                                if (rg.n > min_grow_n) {
                                    const drop_n = @max(@as(usize, 1), (rg.n - min_grow_n) / 2);
                                    rg.n -= drop_n;
                                    continue;
                                }
                                // (`fpRelevel` of a block of its own.)
                                if (rg.n == 1 and limit > 1) {
                                    limit = limit * 3 / 4;
                                    continue;
                                }
                                closePoolSlot(cpu, g);
                                markXferSlotClosed(cpu, @intCast(g));
                                return;
                            }
                            if (rg.n > 1) {
                                rg.n = if (rg.n > 4) rg.n * 3 / 4 else rg.n - 1;
                                st.shortened += 1;
                            } else if (limit > 1) {
                                limit = limit * 3 / 4;
                                st.shortened += 1;
                            } else {
                                b.jx.st = never;
                                st.fails += 1;
                                return;
                            }
                        },
                    }
                };
                for (rg.idx[0..rg.n]) |x| {
                    const m = &cpu.blocks()[x];
                    cpu.tenure(m, I.slots(m));
                }
                if (b.op == kwemu.op_gone) {
                    if (grow) |g| {
                        if (pool(cpu)[g].owner != 0) {
                            closePoolSlot(cpu, g);
                            markXferSlotClosed(cpu, @intCast(g));
                        }
                    }
                    return;
                }
                var kept: usize = 0;
                for (rg.idx[0..rg.n]) |x| {
                    if (cpu.blocks()[x].op == kwemu.op_gone) continue;
                    rg.idx[kept] = x;
                    kept += 1;
                }
                if (kept == rg.n) break;
                // Rare: tenuring a new member evicted an already-tenured member
                // of this region; re-emit once with the surviving members.
                rg.n = kept;
            }
            const patched_ir_wire = rg.n > 1 and @hasDecl(I, "patchIrWireRegionOps") and
                I.patchIrWireRegionOps(cpu, st.buf[0..len], rg);
            if (comptime !ir_only) {
                if (!patched_ir_wire and rg.n > 1) {
                    for (0..rg.n) |m| {
                        if (rg.op_patch[m] != 0) {
                            Emit.patchSleb32(&st.buf, rg.op_patch[m], @bitCast(cpu.blocks()[rg.idx[m]].op));
                        }
                    }
                }
            }
            // (This may take the region being grown, or making room in the
            // tenured ring may have freed it already.)
            const i = allocSlot(cpu);
            // A guest-only module would never be entered (cut down to its
            // guests). The members at home in the region being grown move here.
            var home = false;
            for (rg.idx[0..rg.n]) |x| {
                const m = &cpu.blocks()[x];
                home = home or m.jx.st < compiled or (grow != null and slotOf(m) == grow.? + 1);
            }
            if (!home) {
                if (grow) |g| {
                    if (pool(cpu)[g].owner != 0) {
                        closePoolSlot(cpu, g);
                        markXferSlotClosed(cpu, @intCast(g));
                    }
                }
                return;
            }
            st.max_bytes = @max(st.max_bytes, @as(u32, @intCast(len)));
            // What a region's size decides (`noteHot`) is its code: the branch
            // hints, which an engine may skip, do not count.
            pool(cpu)[i].size = @intCast(if (comptime ir_only) len else len - @as(*const Emit, @ptrCast(&cpu.priv.emit)).hint_len);
            const compile_flags: u32 = if (st.caps & cap_no_warm != 0) 0 else compile_warm;
            const r = kw_host_jit_compile(&st.buf, len, tableSlot(i), compile_flags);
            if (r < 0) {
                if (grow) |g| {
                    closePoolSlot(cpu, g);
                    markXferSlotClosed(cpu, @intCast(g));
                } else if (hot) {
                    b.jx.st = never;
                }
                st.fails += 1;
                return;
            }
            const no_inline = (r & compile_ret_no_inline) != 0;
            const cost_r = r & ~compile_ret_no_inline;
            if (grow) |g| {
                if (pool(cpu)[g].owner != 0) freeSlot(cpu, g, .exit_grow);
                st.exit_grows += 1;
            }
            costShift(st, cost_r);
            pool(cpu)[i].owner = (rg.idx[0] + 1) | (@as(u32, @intCast(rg.n)) << 24);
            pool(cpu)[i].fp_level = if (comptime ir_only) 0 else st.fp_emit_level;
            pool(cpu)[i].fp_miss = 0;
            pool(cpu)[i].span_insns = 0;
            pool(cpu)[i].fp_up = if (comptime ir_only) fp_no_raise else if (!no_inline and st.fp_emit_can) 0 else fp_no_raise;
            pool(cpu)[i].fp_hold = if (comptime ir_only) 0 else st.fp_emit_hold;
            pool(cpu)[i].iv_miss = 0;
            pool(cpu)[i].iv_up = 0;
            pool(cpu)[i].iv_sites = if (comptime !ir_only and @hasDecl(I, "ivSites")) I.ivSites(@ptrCast(&cpu.priv.emit)) else 0;
            // A self-loop's own module takes no members either: `findRegion` would
            // otherwise pull it into the next region of its page (kbench fp's dgemm
            // loop: 457 MIPS as a member, 540 on its own).
            const is_ir_wire = ir_only or (st.caps & cap_ir_wire != 0);
            if (no_inline) closed = true;
            if (st.caps & cap_no_grow != 0) closed = true;
            // One-shot delayed growth under non-KWIR `cap_relocatable`: once a hot
            // region performs its single batched grow, close it (`page_closed`) so it
            // stops Russian-doll recompilations and drops `can_grow` from `$xfer_exit`.
            // Under `is_ir_wire`, allow multi-step growth up to the full 16-member cap.
            if (!is_ir_wire and grow != null and (st.caps & cap_relocatable != 0)) closed = true;
            const b_root = if (rg.n > 0) rg.block(0) else b;
            if (rg.n == 1 and selfLoop(cpu, b_root)) closed = true;
            if (rg.n >= @min(st.region_max, max_members)) closed = true;
            if (is_ir_wire) {
                // Under `cap_ir_wire`, close immediately at install time only when:
                // - already at full region capacity (`>= 16` members, `>= 8 KiB` wire, or
                //   `>= 640` guest insns), OR
                // - containing an indirect `BR` dispatcher/PLT stub (needs immediate
                //   `native_xfer` / 2-way PIC patching rather than open-slot skips), OR
                // - a single-block `v1` slot that can never grow (`selfLoop`,
                //   `isNoInlineBlock`, or `blockHasIndirectBr`).
                if (rg.n >= 16 or pool(cpu)[i].size >= 8192 or regionInsns(rg) >= region_expand_insns_max or regionHasIndirectBr(cpu, rg)) {
                    closed = true;
                } else if (rg.n == 1 and (selfLoop(cpu, b_root) or isNoInlineBlock(cpu, b_root) or blockHasIndirectBr(cpu, b_root))) {
                    closed = true;
                }
            } else if ((st.caps & cap_relocatable != 0) and (pool(cpu)[i].size >= 8192 or rg.n >= 16)) {
                closed = true;
            }
            const em_ptr = @as(*const Emit, @ptrCast(&cpu.priv.emit));
            const em_ro = em_ptr.ro_sealed;
            const em_has_ras = em_ptr.has_ras_push;
            const em_no_hw = !em_ptr.hw_mmu;
            const em_hw_exact = em_ptr.hw_mmu_exact;
            const ro_cross = em_ro and rg.n > 1 and regionCrossPage(rg);
            var has_guest = false;
            for (0..max_members) |m| {
                pool(cpu)[i].members[m] = if (m < rg.n) blockOffsetOfIdx(rg.idx[m]) else 0;
                if (m >= rg.n) continue;
                const x = &cpu.blocks()[rg.idx[m]];
                pool(cpu)[i].member_op[m] = x.op;
                if (x.jx.st < compiled) {
                    x.jx.st = memberSt(i, m);
                    x.jx.hits = 0; // `ivCount`'s; from now on `noteHot`'s
                } else {
                    has_guest = true;
                }
            }
            const ro_guest = has_guest and (em_ro or em_has_ras or ir_only or (st.caps & cap_ir_wire != 0));
            const root_page: u64 = if (rg.n > 0) rg.block(0).pc >> 12 else page;
            pool(cpu)[i].page = (root_page & ~page_flags_mask) |
                (if (closed) page_closed else 0) |
                (if (em_ro) page_ro_sealed else 0) |
                (if (ro_cross) page_ro_cross else 0) |
                (if (ro_guest) page_ro_has_guest else 0) |
                (if (em_no_hw) page_no_hw_mmu else 0) |
                (if (em_hw_exact) page_hw_exact else 0) |
                (if (no_inline) page_no_inline else 0) |
                (if (em_has_ras) page_has_ras else 0);
            poolBitSet(&st.live_bits, i);
            if (!closed) poolBitSet(&st.open_bits, i);
            if (em_ro) poolBitSet(&st.ro_sealed_bits, i);
            if (ro_cross) poolBitSet(&st.ro_cross_bits, i);
            if (em_hw_exact) poolBitSet(&st.hw_exact_bits, i);
            if (ro_guest) {
                st.ro_guest_slots += 1;
                st.ro_guest_bits[i >> 6] |= @as(u64, 1) << @intCast(i & 63);
            }
            st.slot_ref[i] = 1;
            st.members_total += rg.n;
            st.compiles += 1;
        }

        /// `run` is about to enter compiled block `b` right after compiled code of
        /// the region in pool entry `s` left (terminator or side exit) towards it.
        /// Cheap unless b is compiled in another region. True: a grow compiled, and
        /// `run` must look b up again (`windowClose`).
        pub inline fn noteExit(cpu: *Cpu, s: u32, b: *Block) bool {
            const bst = b.jx.st;
            if (bst < compiled) {
                // Compiled code exited directly to a tiny uncompiled block: charge
                // a minimum floor of 16 per JIT->run->interp round-trip so hot short
                // stubs/switch cases enter compiled code & `xfer` sooner without
                // over-compiling large cold blocks. Skip on `cap_fast_jit` (Winch
                // already runs at 1/4 threshold and premature splits hurt v1 loops).
                if (bst > 1 and b.ninsn < 16 and (cpu.priv.jit.caps & cap_fast_jit == 0) and cpu.priv.jit.threshold > 4096) {
                    const bonus: u32 = 16 - b.ninsn;
                    b.jx.st = @max(@as(u32, 1), bst -| bonus);
                }
                return false;
            }
            if (bst & slot_mask == s) return false;
            // External AOT / native-intrinsic slots (`compile_ret_no_inline`) are never
            // absorbed into caller regions; clear `hits` so `chainOut` resumes tail-calling.
            // Under `cap_ir_wire`, if an open caller hit its growth threshold exiting into
            // a `page_no_inline` target, close it so `TailLink` can patch instead of skipping.
            if (pool(cpu)[bst & slot_mask].page & page_no_inline != 0) {
                const is_ir_wire = ir_only or (cpu.priv.jit.caps & cap_ir_wire != 0);
                if (is_ir_wire and (pool(cpu)[s].page & page_closed == 0) and b.jx.hits >= effGrowThreshold(&cpu.priv.jit)) {
                    closePoolSlot(cpu, s);
                    markXferSlotClosed(cpu, s);
                }
                b.jx.hits = 0;
                return false;
            }
            // noteHot's first test, inline: most such exits leave closed regions.
            if (pool(cpu)[s].page & page_closed != 0) return false;
            return noteHot(cpu, s, b);
        }

        /// Region growth along hot exits: a block compiled in another region
        /// (on any page, the region's own included) that `run` entered
        /// `grow_threshold` times per KiB of the region's module right after a
        /// region left towards it, joins the region that left last as a guest
        /// member (it keeps its own module, which `run` still enters). Calls,
        /// returns and jumps into other pages (libc, PLT stubs, functions that
        /// span pages), blocks of the page compiled into other modules, and
        /// self-loops entered from the region (their module stays their home)
        /// then stay inside one module. Closed or full regions are left alone
        /// (`noteExit` tests closed ones before the call).
        /// Compiled, valid, usable block at pc `t` that can join a growing region
        /// as a guest member (excluding self-loops so their own module stays hot).
        fn hotGuest(cpu: *Cpu, t: u64) ?u32 {
            const set = cpu.blockSet(t);
            for (cpu.blocks()[set..][0..kwemu.block_ways], set..) |*c, i| {
                if (c.pc != t) continue;
                if (c.jx.st < compiled or isNoInlineBlock(cpu, c) or !usable(cpu, c) or !current(cpu, c) or selfLoop(cpu, c)) return null;
                return @intCast(i);
            }
            return null;
        }

        /// Growth hysteresis multiplier for a region of `size` bytes and `members`
        /// members: keeps small 1..5 member regions at `max(1, size >> 10)` so
        /// initial merges and unit tests stay snappy, while scaling super-linearly
        /// (`2x` at >= 6 members, `4x` at >= 16 members) to stop Russian-doll
        /// step-by-step recompilation thrash on large modules.
        fn growScale(size: usize, members: usize) u32 {
            const kb: u32 = @max(@as(u32, 1), @as(u32, @intCast(size >> 10)));
            const extra_shift: u5 = if (members >= 16) 2 else if (members >= 6) 1 else 0;
            return kb << extra_shift;
        }

        noinline fn noteHot(cpu: *Cpu, s: u32, b: *Block) bool {
            const st = &cpu.priv.jit;
            // Called on every such exit: only the cheap tests before counting.
            if (st.caps & cap_no_grow != 0) return false;
            if (pool(cpu)[s].page & page_closed != 0) return false;
            const gth = effGrowThreshold(st);
            b.jx.hits += 1;
            if (b.jx.hits < gth) return false;
            const pe = &pool(cpu)[s];
            const cur_n = pe.memberCount();
            const is_ir_wire = ir_only or (st.caps & cap_ir_wire != 0);
            // Under `cap_relocatable` or `cap_ir_wire`, already-large regions
            // (`>= 8 KiB` or `>= 16` members) are already well-formed units: close
            // them rather than tearing them down or skipping `TailLink` patching.
            if (((st.caps & cap_relocatable != 0) or is_ir_wire) and (pe.size >= 8192 or cur_n >= 16)) {
                closePoolSlot(cpu, s);
                markXferSlotClosed(cpu, s);
                return false;
            }
            // A grow recompiles the whole region: scale hysteresis with both
            // module KiB and current member count to prevent multi-step thrash.
            // Under `cap_relocatable` (non-KWIR Wasm one-shot delayed grow), enforce
            // a minimum 2x scale so short-lived processes skip growth while long loops
            // grow once and close. Under `cap_ir_wire`, cap `eff_scale` at 2 so
            // multi-step growth up to 16 members completes quickly without stalling
            // open (and never exceeds `jit_host.rs`'s `kwir_grow_scale`).
            const scale = growScale(pe.size, cur_n);
            const eff_scale = if (is_ir_wire)
                @min(@as(u32, 2), scale)
            else if (st.caps & cap_relocatable != 0)
                @max(@as(u32, 2), scale)
            else
                scale;
            const need = gth *| eff_scale;
            if (b.jx.hits < need) return false;
            b.jx.hits = 0;
            // Already a member with this decode: the region stopped before it
            // (budget, interrupt, indirect branch, or a page revalidated since).
            // Under `cap_ir_wire`, close `s` so it stops skipping `TailLink` patching forever.
            const me = memberEntry(cpu, b);
            for (pe.members[0..cur_n], pe.member_op[0..cur_n]) |m, o| {
                if (m == me and o == b.op) {
                    if (is_ir_wire) {
                        closePoolSlot(cpu, s);
                        markXferSlotClosed(cpu, s);
                    }
                    return false;
                }
            }
            const limit = @min(st.region_max, max_members);
            const max_batch_insns: u32 = 640;
            var rg: Region = .{ .cpu = cpu };
            var total_insns: u32 = 0;
            for (pe.members[0..cur_n]) |m| {
                if (m != 0 and usable(cpu, memberBlock(cpu, m))) {
                    const prev_n = rg.n;
                    addMember(&rg, memberIdx(m));
                    if (rg.n > prev_n) total_insns +|= memberBlock(cpu, m).ninsn;
                }
            }
            if (rg.n == 0 or rg.n >= limit) {
                closePoolSlot(cpu, s); // full: stop counting its exits
                markXferSlotClosed(cpu, s);
                return false;
            }
            const keep_ro = is_ir_wire and (pe.page & page_ro_sealed != 0);
            if (is_ir_wire) {
                // If the hot exit target cannot be merged cleanly (ineligible, self-loop,
                // would strip `ro_sealed`, or exceeds `max_batch_insns`), close `s` now
                // so `TailLink` / `native_xfer` patching activates instead of stalling open.
                const b_eligible = usable(cpu, b) and current(cpu, b) and !isNoInlineBlock(cpu, b) and !selfLoop(cpu, b);
                const ro_mismatch = keep_ro and !cpu.isBlockRoSealed(b);
                if (!b_eligible or ro_mismatch or total_insns >= max_batch_insns or total_insns +| b.ninsn > max_batch_insns) {
                    closePoolSlot(cpu, s);
                    markXferSlotClosed(cpu, s);
                    return false;
                }
            }
            const orig_n = rg.n;
            addMember(&rg, blockIndex(cpu, b));
            if (is_ir_wire and rg.n == orig_n) {
                closePoolSlot(cpu, s);
                markXferSlotClosed(cpu, s);
                return false;
            }
            total_insns +|= b.ninsn;
            const min_grow_n = rg.n;
            // Batched grow: pull all already-warm compiled exits of existing
            // members (`>= need / 16`), transitive compiled direct targets of
            // newly added guests, and warm decoded blocks up to `limit` (capped
            // at ~640 total guest insns to fit comfortably in 32 KiB) in ONE
            // recompilation instead of thrashing 6-7 times step-by-step.
            const prof = &st.branch_prof;
            const warm_hits = @max(@as(u32, 1), if (st.caps & cap_relocatable != 0) need >> 5 else need >> 4);
            for (0..orig_n) |mi| {
                if (rg.n >= limit or total_insns >= max_batch_insns) break;
                const m = rg.block(mi);
                for (I.ops(cpu, m), 0..) |o, k| {
                    for (I.targets(o, m), 0..) |t, ti| {
                        if (rg.n >= limit or total_insns >= max_batch_insns) break;
                        if (t) |pc| {
                            if (edgeScore(prof, m, o, k, ti) == 0) continue;
                            if (hotGuest(cpu, pc)) |ci| {
                                const c = &cpu.blocks()[ci];
                                if (keep_ro and !cpu.isBlockRoSealed(c)) continue;
                                if (c.jx.hits >= warm_hits and total_insns +| c.ninsn <= max_batch_insns) {
                                    c.jx.hits = 0;
                                    const prev_n = rg.n;
                                    addMember(&rg, ci);
                                    if (rg.n > prev_n) total_insns +|= c.ninsn;
                                }
                            }
                        }
                    }
                }
            }
            var q: usize = orig_n;
            while (q < rg.n and rg.n < limit and total_insns < max_batch_insns) : (q += 1) {
                const m = rg.block(q);
                for (I.ops(cpu, m), 0..) |o, k| {
                    for (I.targets(o, m), 0..) |t, ti| {
                        if (rg.n >= limit or total_insns >= max_batch_insns) break;
                        if (t) |pc| {
                            if (edgeScore(prof, m, o, k, ti) == 0) continue;
                            if (hotGuest(cpu, pc)) |ci| {
                                const c = &cpu.blocks()[ci];
                                if (keep_ro and !cpu.isBlockRoSealed(c)) continue;
                                if (total_insns +| c.ninsn <= max_batch_insns) {
                                    c.jx.hits = 0;
                                    const prev_n = rg.n;
                                    addMember(&rg, ci);
                                    if (rg.n > prev_n) total_insns +|= c.ninsn;
                                }
                            }
                        }
                    }
                }
            }
            windowOpen(cpu);
            install(cpu, &rg, pool(cpu)[s].page & ~page_flags_mask, s, min_grow_n);
            // Making room in the tenured ring may have dropped b's ops.
            return windowClose(cpu) or b.op == kwemu.op_gone;
        }

        /// The budget or an interrupt stopped `run` and the module in pool
        /// entry s ran last. These stops sample the running code by its
        /// instructions, so a module that is often here is hot, and what
        /// follows costs compiled code nothing: below the FP level it could
        /// have now, it is noted for `fpRelevel` at the fp_sample_limit-th
        /// stop. (Not compiled here: an interrupt may be waiting.)
        pub fn fpSample(cpu: *Cpu, s: u32) void {
            if (comptime ir_only) return;
            if (!@hasDecl(I, "fpStateLevel") or s >= cpu.priv.lay.npool) return;
            const p = &pool(cpu)[s];
            if (p.owner == 0 or p.fp_up == fp_no_raise or p.fp_level >= I.fpStateLevel(cpu)) return;
            if (fpTime(cpu.icount) < p.fp_hold or cpu.priv.jit.fp_again != 0) return;
            p.fp_up += 1;
            if (p.fp_up < fp_sample_limit) return;
            p.fp_up = 0;
            cpu.priv.jit.fp_again = s + 1;
        }

        /// `run` starts: compile the module that `fpHandBack`, `fpSample` or
        /// `spanHandBack` noted again
        /// at the level that the FP state (maybe another task's
        /// now) and its members' caps allow. It keeps its members: freed
        /// blocks would run interpreted until each is hot again and then
        /// gather into other, often smaller, regions.
        pub inline fn fpRelevel(cpu: *Cpu) void {
            if (cpu.priv.jit.fp_again != 0) fpRelevelSlot(cpu);
        }

        noinline fn fpRelevelSlot(cpu: *Cpu) void {
            @branchHint(.cold);
            const st = &cpu.priv.jit;
            const s = st.fp_again - 1;
            st.fp_again = 0;
            if (s >= cpu.priv.lay.npool) return; // (the pool never shrinks)
            const p = &pool(cpu)[s];
            if (p.owner == 0 or (p.page & page_no_inline) != 0) return;
            if (comptime ir_only) {
                const can_drop_hw = cpu.priv.hw_gran > 4096 and (p.page & page_no_hw_mmu) == 0 and p.span_insns >= hw_mmu_miss_limit;
                if (!can_drop_hw) return;
                var drop_hw = false;
                var rg: Region = .{ .cpu = cpu };
                for (p.members, p.member_op) |m, o| {
                    if (m == 0) continue;
                    const b = memberBlock(cpu, m);
                    if (b.op != o or !usable(cpu, b)) continue;
                    if (hwMmuDisabled(cpu, b.pc)) drop_hw = true;
                    addMember(&rg, memberIdx(m));
                }
                if (!drop_hw) return;
                const n = st.exit_grows;
                if (rg.n != 0) {
                    windowOpen(cpu);
                    install(cpu, &rg, p.page & ~page_flags_mask, s, rg.n);
                    _ = windowClose(cpu);
                }
                if (st.exit_grows != n) {
                    st.exit_grows = n;
                } else if (p.owner != 0) {
                    freeSlot(cpu, s, .other);
                }
                return;
            }
            const old = p.fp_level;
            // (Its blocks were capped, or one was marked `calls`.)
            const lower = p.fp_miss >= fp_miss_limit;
            const narrow = p.span_insns >= span_insns_limit;
            const can_drop_hw = cpu.priv.hw_gran > 4096 and (p.page & page_no_hw_mmu) == 0 and p.span_insns >= hw_mmu_miss_limit;
            // (A module that could not be raised is still lowered.)
            if (!lower and !narrow and !can_drop_hw and p.fp_up == fp_no_raise) return;
            var level = I.fpStateLevel(cpu);
            var hold: u32 = 0;
            var drop_hw = false;
            var rg: Region = .{ .cpu = cpu };
            for (p.members, p.member_op) |m, o| {
                if (m == 0) continue;
                const b = memberBlock(cpu, m);
                if (b.op != o or !usable(cpu, b)) continue; // another block now
                level = fpCapped(cpu, b.pc, level, &hold);
                if (can_drop_hw and hwMmuDisabled(cpu, b.pc)) drop_hw = true;
                addMember(&rg, memberIdx(m));
            }
            const must_recompile = lower or narrow or drop_hw;
            if (!must_recompile and level <= old) {
                p.fp_hold = hold; // a cap from another module with the block
                return;
            }
            const n = st.exit_grows;
            if (rg.n != 0) {
                windowOpen(cpu);
                install(cpu, &rg, p.page & ~page_flags_mask, s, rg.n);
                // `run` has looked no block up yet.
                _ = windowClose(cpu);
            }
            if (st.exit_grows != n) {
                st.exit_grows = n; // no added block
                if (!lower and level > old) st.fp_raises += 1;
            } else if (p.owner != 0 and p.fp_level == old) {
                // It did not fit (a lower level's code is larger) or the host
                // refused it.
                if (must_recompile) freeSlot(cpu, s, .other) else p.fp_up = fp_no_raise;
            }
        }

        /// A decoded block that may be a region member: a self-loop only as a
        /// guest (compiled in its own module).
        fn usable(cpu: *Cpu, b: *const Block) bool {
            return b.pc != std.math.maxInt(u64) and b.op != kwemu.op_gone and I.supported(I.ops(cpu, b)[0]) and
                (b.jx.st >= compiled or !selfLoop(cpu, b));
        }

        /// A pass through `b` is about to run: whether it runs compiled. Counts the
        /// pass towards the threshold and compiles the block once it is hot. One
        /// load and no store for a block that is never compiled.
        pub inline fn ready(cpu: *Cpu, b: *Block) Go {
            const s = b.jx.st;
            if (s >= compiled) return .compiled;
            if (s == never) return .interp;
            if (s > b.ninsn) {
                if (s == cpu.priv.jit.threshold and s >= 16384) {
                    // Fast warmup for tiny libc `SVC #0` pre- and post-syscall wrappers
                    // (`b.ninsn <= 8`): compile in ~150-300 syscalls instead of 43,690!
                    const all = I.ops(cpu, b);
                    const is_svc_stub = b.ninsn <= 8 and (b.pc == cpu.priv.jit.last_svc_ret or
                        (@hasField(@TypeOf(all[0].h), "generic") and @hasDecl(@TypeOf(all[0]), "aux") and
                            all[b.ninsn - 1].h == .generic and (all[b.ninsn - 1].aux() & 0xffe0_001f) == 0xd400_0001));
                    if (is_svc_stub) {
                        const fast_s = @max(@as(u32, 1), s >> 6);
                        b.jx.st = if (fast_s > b.ninsn) fast_s - b.ninsn else 1;
                        return .interp;
                    }
                    // FP/AdvSIMD arithmetic blocks (containing `.generic` ops that touch
                    // V registers) run ~5x slower in the interpreter (~135-170 MIPS vs
                    // ~700 MIPS for integer/memcpy blocks). Start their countdown at
                    // 1/4 of default threshold on optimizing backends (`s > 32768`,
                    // leaving `cap_fast_jit` and integer/memcpy code untouched).
                    if (s > 32768) {
                        const is_fp_slow = if (@hasField(@TypeOf(all[0].h), "generic") and @hasDecl(@TypeOf(all[0]), "aux") and @hasField(Use, "vread") and @hasField(Use, "vwrite")) blk: {
                            for (all, 0..) |o, idx| {
                                if (o.h == .generic) {
                                    const raw: u32 = o.aux();
                                    // Skip pure data-movement / zero-init V ops emitted in integer code:
                                    // MOVI/MVNI, AdvSIMD copy (DUP/INS/UMOV), GP<->V FMOV, MOV Vd,Vn (ORR n==m), LD1/ST1.
                                    if (raw & 0x9ff8_0c00 == 0x0f00_0400) continue; // MOVI / MVNI
                                    if (raw & 0xbfe0_8400 == 0x0e00_0400) continue; // DUP / INS / UMOV / SMOV
                                    if (raw & 0xfffe_fc00 == 0x1e26_0000 or
                                        raw & 0xfffe_fc00 == 0x9e66_0000 or
                                        raw & 0xfffe_fc00 == 0x9eae_0000) continue; // FMOV GP <-> V
                                    if (raw & 0xbfe0_fc00 == 0x0ea0_1c00 and
                                        ((raw >> 5) & 31) == ((raw >> 16) & 31)) continue; // ORR Vd, Vn, Vn (MOV)
                                    if (raw & 0xbf00_0000 == 0x0c00_0000) continue; // LD1 / ST1
                                    const u = I.blockUse(all[idx .. idx + 1]);
                                    if ((u.vread | u.vwrite) != 0) break :blk true;
                                }
                            }
                            break :blk false;
                        } else false;
                        if (is_fp_slow) {
                            const fast_s = s >> 2;
                            b.jx.st = if (fast_s > b.ninsn) fast_s - b.ninsn else 1;
                            return .interp;
                        }
                    }
                }
                b.jx.st = s - b.ninsn;
                return .interp;
            }
            if (compile(cpu, b)) return .again;
            return if (b.jx.st >= compiled) .compiled else .interp;
        }

        /// Statistics: how the compiled pass of `b` that returned `code` left it:
        /// 0 = handed back, else Jx.exit_*.
        pub fn countExit(cpu: *Cpu, b: *const Block, code: u32) u32 {
            jx(cpu, Jx.entries, 1);
            const kind: u32 = if (code < code_done)
                Jx.handbacks
            else if (code >= code_side or code == code_done_side)
                Jx.exit_side
            else if (code == code_done_stop or code == code_retry)
                Jx.exit_stop
            else if (I.indirect(I.ops(cpu, b)[b.n - 1]))
                Jx.exit_jalr
            else
                Jx.exit_direct;
            jx(cpu, kind, 1);
            if (code == code_done_side) jx(cpu, Jx.exit_side_region, 1);
            return if (kind == Jx.handbacks) 0 else kind;
        }

        /// Statistics: block `b` runs after a compiled pass of `from` that left it
        /// the way `kind` (countExit) says.
        pub fn countNext(cpu: *Cpu, kind: u32, from: *const Block, b: *const Block, slot: u32) void {
            const xr: Xr = switch (kind) {
                Jx.exit_side => .side,
                Jx.exit_jalr => .jalr,
                Jx.exit_stop => .stop,
                else => .direct,
            };
            var nx: Nx = if (b == from) .self else if (b.jx.st == never) .never else .interp;
            if (kind != Jx.exit_stop) {
                const same_page = (from.pc ^ b.pc) >> 12 == 0;
                const i = Jx.next + 4 * @as(usize, @intFromBool(kind == Jx.exit_jalr)) + 2 * @as(usize, @intFromBool(same_page)) + @intFromBool(b.jx.st >= compiled);
                jx(cpu, i, 1);
                if (b == from) jx(cpu, Jx.next_self, 1);
                if (b.jx.st == never) jx(cpu, Jx.next_never, 1);
            }
            if (b.jx.st >= compiled) {
                const s = b.jx.st & slot_mask;
                const st = &cpu.priv.jit;
                const nc: Nx = if (s == slot)
                    .same_region
                else if (pool(cpu)[s].members[1] == 0 and selfLoop(cpu, b))
                    .selfloop
                else full: {
                    var n: usize = 0;
                    for (pool(cpu)[slot].members) |m| n += @intFromBool(m != 0);
                    break :full if (pool(cpu)[slot].page & page_closed != 0 or n >= st.region_max) .other_full else .other;
                };
                if (kind != Jx.exit_stop) switch (nc) {
                    .same_region => jx(cpu, Jx.next_same_region, 1),
                    .selfloop => jx(cpu, Jx.next_selfloop, 1),
                    .other => jx(cpu, Jx.next_other_region, 1),
                    .other_full => {
                        jx(cpu, Jx.next_other_region, 1);
                        jx(cpu, Jx.next_other_full, 1);
                    },
                    else => unreachable,
                };
                if (nx != .self) nx = nc;
            }
            jx(cpu, Jx.next_by + Jx.n_nx * @as(usize, @intFromEnum(xr)) + @intFromEnum(nx), 1);
        }

        /// Translate block `b`, at most its first `limit.*` ops, or region `rg`
        /// (whose member 0 is b; members are emitted in full and `limit` only
        /// reports b's translated prefix), into a module in cpu.priv.jit.buf;
        /// returns its length. On error.Overflow, `limit.*` is the number of ops of
        /// b that were emitted.
        pub fn emitModule(cpu: *Cpu, b: *const Block, rg: ?*Region, limit: *usize) Error!usize {
            return emitModuleClosed(cpu, b, rg, limit, false, false);
        }

        /// A fresh Emit in cpu.priv.emit: the emission state (with the
        /// ISA's planner scratch) stays off the kernel stack. One module is
        /// emitted at a time per CPU, as in `buf`.
        fn newEmit(cpu: *Cpu, rg: ?*Region) *Emit {
            comptime std.debug.assert(@sizeOf(Emit) <= emit_size and @alignOf(Emit) <= 8);
            const e: *Emit = @ptrCast(&cpu.priv.emit);
            e.* = Emit.init(cpu, rg);
            return e;
        }

        fn allRoSealed(cpu: *const Cpu, b: *const Block, rg: ?*const Region) bool {
            if (rg) |r| {
                for (0..r.n) |m| {
                    if (!cpu.isBlockRoSealed(r.block(m))) return false;
                }
                return true;
            }
            return cpu.isBlockRoSealed(b);
        }

        fn regionCrossPage(rg: *const Region) bool {
            const p0 = rg.block(0).pc >> 12;
            for (1..rg.n) |m| {
                if (rg.block(m).pc >> 12 != p0) return true;
            }
            return false;
        }

        fn anyHwMmuDisabled(cpu: *Cpu, b: *const Block, rg: ?*const Region) bool {
            if (cpu.priv.hw_gran <= 4096) return false;
            if (rg) |r| {
                for (0..r.n) |m| {
                    if (hwMmuDisabled(cpu, r.block(m).pc)) return true;
                }
                return false;
            }
            return hwMmuDisabled(cpu, b.pc);
        }

        fn blockHasRetX30(cpu: *Cpu, b: *const Block, max_u: usize) bool {
            const all = I.ops(cpu, b);
            var u: usize = 0;
            while (u < all.len and u < max_u and I.supported(all[u])) u += 1;
            if (u != all.len or u == 0) return false;
            const last = all[u - 1];
            if (comptime @hasField(@TypeOf(last.h), "br")) {
                return last.h == .br and last.d != 0 and last.b == 30;
            }
            return false;
        }

        fn emitModuleClosed(cpu: *Cpu, b: *const Block, rg: ?*Region, limit: *usize, closed: bool, allow_ir_wire: bool) Error!usize {
            const all = I.ops(cpu, b);
            var u: usize = 0;
            const lim = if (rg != null) all.len else limit.*;
            while (u < all.len and u < lim and I.supported(all[u])) u += 1;
            if (u == 0) return error.Unsupported;
            limit.* = u;
            cpu.priv.jit.fp_emit_level = 0;
            cpu.priv.jit.fp_emit_can = false;
            cpu.priv.jit.fp_emit_hold = 0;
            if (comptime ir_only) {
                const full_ir = u == all.len;
                const self_loop_ir = rg == null and full_ir and I.selfLoop(all[all.len - 1], b);
                const e_ir = newEmit(cpu, rg);
                const root_pc_ir = if (rg) |r| r.block(0).pc else b.pc;
                e_ir.pc_base = root_pc_ir & ~@as(u64, 0xfff);
                e_ir.pc_base_cross = rg != null and regionCrossPage(rg.?);
                e_ir.pic_pc = true;
                if (e_ir.hw_mmu and anyHwMmuDisabled(cpu, b, rg)) {
                    e_ir.hw_mmu = false;
                    e_ir.hw_mmu_exact = false;
                }
                e_ir.ro_sealed = e_ir.ro_zero_smc and allRoSealed(cpu, b, rg);
                if (rg) |r| {
                    if (@hasDecl(I, "tryEmitIrWireRegion")) {
                        if (I.tryEmitIrWireRegion(e_ir, cpu, r)) |wire_len| {
                            return wire_len;
                        }
                    }
                    return error.Overflow;
                }
                if (@hasDecl(I, "tryEmitIrWire")) {
                    return I.tryEmitIrWire(e_ir, cpu, b, all[0..u], full_ir, self_loop_ir);
                }
                return error.Unsupported;
            }
            if (rg) |r| r.op_patch = @splat(0);
            // Phase 2 fast path: emit `KWIR` v1/v2 flat SSA wire directly when
            // the host advertises `cap_ir_wire` — 100% no-Wasm (bypass Wasm
            // `emitRegionV2` as well).
            if (allow_ir_wire and (cpu.priv.jit.caps & cap_ir_wire != 0)) {
                const full_ir = u == all.len;
                const self_loop_ir = rg == null and full_ir and I.selfLoop(all[all.len - 1], b);
                const e_ir = newEmit(cpu, rg);
                const root_pc_ir = if (rg) |r| r.block(0).pc else b.pc;
                e_ir.pc_base = root_pc_ir & ~@as(u64, 0xfff);
                e_ir.pc_base_cross = rg != null and regionCrossPage(rg.?);
                e_ir.pic_pc = true;
                if (e_ir.hw_mmu and anyHwMmuDisabled(cpu, b, rg)) {
                    e_ir.hw_mmu = false;
                    e_ir.hw_mmu_exact = false;
                }
                e_ir.ro_sealed = e_ir.ro_zero_smc and allRoSealed(cpu, b, rg);
                if (rg) |r| {
                    if (@hasDecl(I, "tryEmitIrWireRegion")) {
                        if (I.tryEmitIrWireRegion(e_ir, cpu, r)) |wire_len| {
                            return wire_len;
                        }
                    }
                    return error.Overflow;
                }
                if (@hasDecl(I, "tryEmitIrWire")) {
                    return I.tryEmitIrWire(e_ir, cpu, b, all[0..u], full_ir, self_loop_ir);
                }
                return error.Unsupported;
            }
            const max_m = @min(cpu.priv.jit.region_max, max_members);
            const eff_closed = closed or (cpu.priv.jit.caps & cap_no_grow != 0);
            if (rg) |r| if (cpu.priv.jit.caps & cap_v2 != 0) {
                if (try emitRegionV2(cpu, r, eff_closed or r.n >= max_m)) |len| return len;
            };
            const full = u == all.len;
            const self_loop = rg == null and full and I.selfLoop(all[all.len - 1], b);
            const can_grow = !eff_closed and !self_loop and (if (rg) |r| r.n < max_m else max_m > 1);

            const e = newEmit(cpu, rg);
            const root_pc = if (rg) |r| r.block(0).pc else b.pc;
            e.pc_base = root_pc & ~@as(u64, 0xfff);
            e.pc_base_cross = rg != null and regionCrossPage(rg.?);
            // Enable PC-base-relative (PIE/ASLR-invariant) codegen on high PIE/DSO
            // addresses (`>= 4 GiB`), keeping full `.rodata` constant folding &
            // `const_page` TLB hoisting on fixed low-VA non-PIE ELFs (`0x400000` etc.).
            e.pic_pc = e.relocatable and root_pc >= (@as(u64, 1) << 32);
            if (e.hw_mmu and anyHwMmuDisabled(cpu, b, rg)) {
                e.hw_mmu = false;
                e.hw_mmu_exact = false;
            }
            e.ro_sealed = e.ro_zero_smc and allRoSealed(cpu, b, rg);
            if (@hasDecl(I, "beginModule")) I.beginModule(e, cpu, b, rg);
            if (@hasDecl(I, "fpBegin")) I.fpBegin(e, cpu, b, rg);
            // b's per-member state (a region's members set their own).
            I.beginMember(e, all[0..u]);
            // A region's prologue and epilogue cover the union over its members:
            // one member may enter another without returning. Every register the
            // code writes is loaded as well: a hand-back writes all of them back,
            // including those the executed part did not reach.
            var use = I.blockUse(all[0..u]);
            if (rg) |r| regionUse(cpu, r, &use);
            const nfn: u32 = 1 + I.helperCount(e, use);

            e.ops(&.{ 0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00 });
            // type 0: (i64 i64 i64 i64) -> i64 (f); type 1: (i64 i64 i64) -> i64 (the helpers)
            e.ops(&.{ 0x01, 0x10, 0x02, 0x60, 0x04, W.i64_t, W.i64_t, W.i64_t, W.i64_t, 0x01, W.i64_t });
            e.ops(&.{ 0x60, 0x03, W.i64_t, W.i64_t, W.i64_t, 0x01, W.i64_t });
            e.emitImports();
            // functions: f (type 0), then the helpers (type 1)
            e.ops(&.{ 0x03, @intCast(1 + nfn), @intCast(nfn), 0x00 });
            for (1..nfn) |_| e.op(0x01);
            // the helpers' status word: global 0, mutable i32 (not exported)
            if (nfn > 1) e.ops(&.{ 0x06, 0x06, 0x01, 0x7f, 0x01, W.i32_const, 0x00, W.end });
            // export "f"
            e.ops(&.{ 0x07, 0x05, 0x01, 0x01, 'f', 0x00, 0x00 });
            const code_at = e.pos;
            e.op(0x0a);
            const code_sec = e.reserve();
            e.uleb(nfn);
            const body = e.reserve();
            const fn_start = e.pos;
            e.body = fn_start;
            e.last_if_nest = 0;
            e.fn_hint_start = 0;
            e.use = &use;
            e.entry32 = 0;
            e.pool_ptr = 0;
            e.pc_base_loc = 0;
            e.priv_mem32 = false;
            if (rg) |r| if (@hasDecl(I, "beginRegion")) I.beginRegion(e, cpu, r, use);
            I.locals(e, rg != null);
            if (rg) |r| {
                e.entry32 = appendI32Local(e, fn_start, 4);
                var all_m: [max_members]u8 = undefined;
                for (0..r.n) |mi| all_m[mi] = @intCast(mi);
                if (needsPoolPtr(e, cpu, r, all_m[0..r.n], true)) {
                    e.pool_ptr = appendLocal(e, fn_start, 4, if (e.mem32) W.i32_t else W.i64_t);
                }
            }
            if (e.pic_pc) {
                e.pc_base_loc = appendLocal(e, fn_start, 4, W.i64_t);
            }
            const orig_cpu32_v1: u16 = if (e.hasPtrs()) @intCast(if (@hasDecl(I, "mapLocal")) I.mapLocal(e, I.lCpu32()) else I.lCpu32()) else 0xffff;

            // cpu == 0 (never from `run`): return at once. The host calls f so
            // inside kw_host_jit_compile, so that an engine that compiles a
            // function only at its first call (V8) does it there, inside the
            // jit_busy window, instead of in `run`'s first call (kw_emu.h).
            // Omitted when host advertises `cap_no_warm` (eager compiler).
            if (!e.no_warm) {
                e.get(l_cpu);
                e.op(W.i64_eqz);
                e.hintUnlikely();
                e.open(W.@"if", W.void_t);
                e.k64(0);
                e.op(W.@"return");
                e.close();
            }
            if (@hasDecl(I, "initPtrs")) I.initPtrs(e);
            if (e.pool_ptr != 0) {
                e.emitPoolEntryPtr();
                e.setRaw(e.pool_ptr);
            }
            if (e.pc_base_loc != 0 and nfn > 1) {
                if (e.pool_ptr != 0) e.getRaw(e.pool_ptr) else e.emitPoolEntryPtr();
                e.mem(W.i64_load, 3, @offsetOf(PoolEntry, "page"));
                e.k64(12);
                e.op(W.i64_shl);
                e.setRaw(e.pc_base_loc);
            }

            var pro_use = use;
            if (comptime @hasField(@TypeOf(e.x), "lm") and @hasField(Use, "read") and @hasField(Use, "write") and @hasField(Use, "vread") and @hasField(Use, "vwrite")) {
                const lower_a64 = @import("../a64/jit/lower.zig");
                var kx: u32 = std.math.maxInt(u32);
                var kv_kill: u32 = std.math.maxInt(u32);
                var kf: bool = true;
                if (rg) |r| {
                    var any_home = false;
                    for (0..r.n) |m| {
                        if (!r.isHomeMember(m)) continue;
                        any_home = true;
                        const mb = r.block(m);
                        const ma = I.ops(cpu, mb);
                        var mu: usize = 0;
                        while (mu < ma.len and I.supported(ma[mu])) mu += 1;
                        if (I.memberHasRoGuards(e, mb, ma[0..mu])) {
                            kx = 0;
                            kv_kill = 0;
                            kf = false;
                            break;
                        }
                        const ek = lower_a64.entryKills(e, ma[0..mu]);
                        kx &= ek.x;
                        kv_kill &= ek.v;
                        kf = kf and ek.flags;
                        if (kx == 0 and kv_kill == 0 and !kf) break;
                    }
                    if (!any_home) {
                        kx = 0;
                        kv_kill = 0;
                        kf = false;
                    }
                } else {
                    const has_ro = I.memberHasRoGuards(e, b, all[0..u]);
                    if (has_ro or self_loop) {
                        // Self-loop `loopHead` IV probes or pre-op-0 `.rodata` guards may
                        // `handBack(0, b.pc)` before op 0 retires.
                        if (has_ro) {
                            kx = 0;
                            kv_kill = 0;
                            kf = false;
                        } else {
                            const ek = lower_a64.entryKills(e, all[0..u]);
                            kx = ek.x;
                            kv_kill = ek.v;
                            kf = ek.flags;
                        }
                    } else {
                        const ek = lower_a64.entryKills(e, all[0..u]);
                        kx = ek.x;
                        kv_kill = ek.v;
                        kf = ek.flags;
                    }
                    // Acyclic single-block: omit ALL write-only registers from the
                    // prologue and restore unwritten ones strictly inside cold `handBack`.
                    if (!self_loop) {
                        const wo = I.computeWriteOnly(e, b, all[0..u]);
                        e.x.wo_cold = .{
                            .x = wo.x & ~kx,
                            .v = wo.v & ~kv_kill,
                            .flags = wo.flags and !kf,
                        };
                        kx |= wo.x;
                        kv_kill |= wo.v;
                        kf = kf or wo.flags;
                    }
                }
                pro_use.read &= ~kx;
                pro_use.write &= ~kx;
                pro_use.vread &= ~kv_kill;
                pro_use.vwrite &= ~kv_kill;
                if (kf) {
                    pro_use.flags_read = false;
                    pro_use.flags_write = false;
                }
            }
            I.prologue(e, pro_use);
            const has_fp_tramp = @hasDecl(I, "hasFpTramp") and I.hasFpTramp(e);
            e.open(W.block, W.void_t); // exit (nest == 1)
            if (has_fp_tramp) {
                e.open(W.block, W.void_t); // shared fp_fail_value trampoline (nest == 2)
                e.fp_tramp = true;
            }
            if (rg) |r| {
                emitMembers(e, cpu, r);
            } else {
                if (@hasDecl(I, "fpEntry")) I.fpEntry(e, b, all[0..u]);
                if (self_loop) {
                    if (@hasDecl(I, "loopPreheader")) I.loopPreheader(e, b, all[0..u]);
                    e.open(W.loop, W.void_t);
                    e.loop_nest = e.nest;
                    if (@hasDecl(I, "loopHead")) I.loopHead(e, b);
                }
                if (@hasDecl(I, "emitBody")) {
                    I.emitBody(e, b, all[0..u], self_loop, full);
                } else {
                    var pc = b.pc;
                    for (all[0..u], 0..) |o, k| {
                        I.emitOp(e, o, k, pc, b, self_loop);
                        pc = I.nextPc(o, pc);
                    }
                    if (!full) e.handBack(u, pc);
                }
                if (self_loop) e.close();
            }
            if (comptime @hasField(@TypeOf(e.x), "wo_cold")) e.x.wo_cold = .{};
            if (has_fp_tramp) {
                e.brExit();
                e.close();
                e.fp_tramp = false;
                if (@hasDecl(I, "emitFpFailTramp")) I.emitFpFailTramp(e);
            }
            e.close();

            // epilogue: write back registers, chain if possible, else store pc/cur and return
            var has_ret = false;
            if (rg) |r| {
                for (0..r.n) |m| {
                    if (blockHasRetX30(cpu, r.block(m), r.block(m).n)) {
                        has_ret = true;
                        break;
                    }
                }
            } else {
                has_ret = blockHasRetX30(cpu, b, u);
            }
            I.epilogue(e, use);
            e.chainOut(if (rg == null) b.ninsn else null, can_grow, has_ret);
            e.ptrX();
            e.get(I.l_npc);
            e.mem(W.i64_store, 3, 32 * 8);
            if (rg != null) regionExit(e);
            if (e.no_budget) {
                e.get(I.l_code);
            } else {
                e.get(l_jl);
                e.k64(8);
                e.op(W.i64_shl);
                e.get(I.l_code);
                e.op(W.i64_or);
            }
            e.op(W.end);
            e.patch(body);
            e.body = 0;
            I.emitHelpers(e);
            var fn0_end: usize = 0;
            if (nfn == 1) {
                finalizeFnBody(e, fn_start, .{
                    .orig_cpu32 = orig_cpu32_v1,
                    .orig_pool_ptr = if (e.pool_ptr != 0) @intCast(e.pool_ptr) else 0xffff,
                    .orig_pc_base = if (e.pc_base_loc != 0) @intCast(e.pc_base_loc) else 0xffff,
                    .pc_base_cross = e.pc_base_cross,
                });
                e.patch(body);
                fn0_end = e.pos;
            }
            e.patch(code_sec);
            if (!e.ok) return error.Overflow;
            if (e.n_kb_patch != 0) {
                const rg_n: usize = if (rg) |r| r.n else 1;
                const kb: i32 = @intCast(growScale(e.pos, rg_n) << chain_grow_shift);
                for (e.kb_patch[0..e.n_kb_patch]) |kp| Emit.patchSleb32(e.buf, kp, kb);
            }
            const moved = e.hintSection(code_at);
            e.roSection();
            e.fnSection(b, rg, u);
            e.abiSection(b, rg, u, use, nfn == 1, fn_start + moved, fn0_end + moved);
            // `install` patches the members' op numbers in afterwards.
            if (rg) |r| for (r.op_patch[0..r.n]) |*at| {
                if (at.* != 0) at.* += moved;
            };
            return e.pos;
        }

        /// Module format v2 for region `rg` (cap_v2). The members are split
        /// into clusters: the strongly connected components of the branches
        /// between them (`I.clusterEdges`: jumps, side exits, fall-throughs,
        /// a call's return site, an indirect jump to every member; not the
        /// callee of a call, nor a return), so a loop stays in one function.
        /// Function 0 is `f`, which calls the cluster function of the member
        /// `run` entered (cpu.jit.cur); function 1 + c is cluster c, a v1
        /// region body over its members (registers in locals, loaded in its
        /// prologue and stored at its exit, a `loop` over a `br_table`, a
        /// checked entry per member). A branch to a member of another cluster
        /// stores the running cluster's registers and calls that cluster's
        /// function (`transferV2`), which enters the member through its
        /// checked entry; jl carries the member's position (`v2_pos_shift`).
        /// A region that is a single cluster is emitted as v1 (null).
        noinline fn computeV2Clusters(cpu: *Cpu, rg: *Region) u8 {
            const n = rg.n;
            // Edges and their transitive closure (n <= max_members bits), plus
            // profile-weighted direct edge weights for hot-cold cluster coalescing.
            const prof = &cpu.priv.jit.branch_prof;
            var reach: [max_members]u32 = undefined;
            var adj: [max_members]u32 = @splat(0);
            var edge_w: [max_members][max_members]u8 = @splat(@splat(0));
            var mem_xm: [max_members]u32 = @splat(0);
            var mem_vm: [max_members]u32 = @splat(0);
            for (0..n) |m| {
                const b = rg.block(m);
                var r: u32 = 0;
                var a_mask: u32 = 0;
                const all = I.ops(cpu, b);
                var u_len: usize = 0;
                for (all, 0..) |o, k| {
                    if (!I.supported(o)) break;
                    u_len = k + 1;
                    const ed = I.clusterEdges(o, b);
                    if (ed.all) r |= if (n == 32) std.math.maxInt(u32) else (@as(u32, 1) << @intCast(n)) - 1;
                    for (ed.t, 0..) |t, ti| if (t) |pc| if (rg.memberAt(pc)) |x| {
                        const xb = @as(u32, 1) << @intCast(x);
                        r |= xb;
                        a_mask |= xb;
                        const sc = @max(@as(u8, 1), edgeScore(prof, b, o, k, ti));
                        if (sc > edge_w[m][x]) edge_w[m][x] = sc;
                    };
                    // Boost cluster affinity between an inlined direct `BL` callee and
                    // its caller's return site so caller + callee + return stay in ONE
                    // v2 cluster (zero X/V register spills across `transferV2`)!
                    if (comptime @hasField(@TypeOf(o.h), "bl")) {
                        if (o.h == .bl) {
                            if (rg.memberAt(o.imm)) |callee_m| {
                                if (rg.memberAt(b.endPc())) |ret_m| {
                                    a_mask |= @as(u32, 1) << @intCast(callee_m);
                                    adj[callee_m] |= @as(u32, 1) << @intCast(ret_m);
                                    if (240 > edge_w[m][callee_m]) edge_w[m][callee_m] = 240;
                                    if (240 > edge_w[callee_m][ret_m]) edge_w[callee_m][ret_m] = 240;
                                }
                            }
                        }
                    }
                }
                reach[m] = r;
                adj[m] |= a_mask;
                if (comptime @hasField(Use, "read") and @hasField(Use, "write")) {
                    const bu = I.blockUse(all[0..u_len]);
                    mem_xm[m] = bu.read | bu.write;
                    if (comptime @hasField(Use, "vread") and @hasField(Use, "vwrite")) {
                        mem_vm[m] = bu.vread | bu.vwrite;
                    }
                }
            }
            for (0..n) |k| {
                if (reach[k] == 0) continue;
                const kb = @as(u32, 1) << @intCast(k);
                for (0..n) |i| {
                    if (reach[i] & kb != 0) reach[i] |= reach[k];
                }
            }
            var nc: u8 = 0;
            var size: [max_members]u8 = undefined;
            var cl_insns: [max_members]u16 = undefined;
            var cl_xm: [max_members]u32 = @splat(0);
            var cl_vm: [max_members]u32 = @splat(0);
            var cl_cyclic: [max_members]bool = @splat(false);
            for (0..n) |m| {
                const me = @as(u32, 1) << @intCast(m);
                const mi: u16 = rg.block(m).ninsn;
                const mx = mem_xm[m];
                const mv = mem_vm[m];
                var c: ?u8 = null;
                for (0..m) |j| {
                    const jb = @as(u32, 1) << @intCast(j);
                    if (reach[m] & jb != 0 and reach[j] & me != 0) {
                        c = rg.cl[j];
                        break;
                    }
                }
                if (c) |x| {
                    rg.cl[m] = x;
                    rg.pos[m] = size[x];
                    size[x] += 1;
                    cl_insns[x] +|= mi;
                    cl_xm[x] |= mx;
                    cl_vm[x] |= mv;
                    cl_cyclic[x] = true; // nontrivial SCC (>= 2 members)
                } else {
                    rg.cl[m] = nc;
                    rg.pos[m] = 0;
                    size[nc] = 1;
                    cl_insns[nc] = mi;
                    cl_xm[nc] = mx;
                    cl_vm[nc] = mv;
                    cl_cyclic[nc] = (reach[m] & me) != 0;
                    nc += 1;
                }
            }
            // SCC-driven natural-loop & hot-straight-trace cluster coalescing:
            // - Keep separate natural loops (nontrivial cyclic SCCs) isolated in
            //   their own small cluster functions (`loop + br`, hot regs stay in
            //   hardware registers with zero Cranelift spill bloat).
            // - Protect natural loops from register-pressure pollution by unrelated
            //   acyclic blocks (only absorb tiny preheader/leaf blocks adding <= 2
            //   regs while total live regs <= 10, or heavy FP/SIMD sharing >= 6 V-regs).
            // - Keep acyclic straight-line traces compact (`<= v2_cluster_max` and
            //   bounded register union so each function stays small and spill-free).
            while (nc > 1) {
                var best_w: u16 = 0;
                var best_a: u8 = 0;
                var best_b: u8 = 0;
                for (0..n) |m| {
                    const ca = rg.cl[m];
                    if (size[ca] >= v2_cluster_max + 2) continue;
                    var emask = adj[m];
                    while (emask != 0) : (emask &= emask - 1) {
                        const x: usize = @ctz(emask);
                        const w_mx: u16 = edge_w[m][x];
                        const cb = rg.cl[x];
                        if (cb == ca) continue;
                        // Never merge two separate natural loops!
                        if (cl_cyclic[ca] and cl_cyclic[cb]) continue;
                        const shared_v: u32 = @popCount(cl_vm[ca] & cl_vm[cb]);
                        const max_sz: u8 = if (shared_v >= 6) v2_cluster_max + 2 else v2_cluster_max;
                        const max_in: u16 = if (shared_v >= 6) 640 else v2_cluster_insns_max;
                        if (size[ca] + size[cb] > max_sz) continue;
                        if (cl_insns[ca] + cl_insns[cb] > max_in) continue;
                        const regs_a: u32 = @popCount(cl_xm[ca]) + @popCount(cl_vm[ca]);
                        const regs_b: u32 = @popCount(cl_xm[cb]) + @popCount(cl_vm[cb]);
                        const union_regs: u32 = @popCount(cl_xm[ca] | cl_xm[cb]) + @popCount(cl_vm[ca] | cl_vm[cb]);
                        if (cl_cyclic[ca] != cl_cyclic[cb]) {
                            const cyc_regs = if (cl_cyclic[ca]) regs_a else regs_b;
                            const dag_sz = if (cl_cyclic[ca]) size[cb] else size[ca];
                            const added = union_regs - cyc_regs;
                            const ok_cyc = (added <= 2 and dag_sz <= 3) or (added <= 3 and union_regs <= 18) or (shared_v >= 6 and union_regs <= 20);
                            if (!ok_cyc) continue;
                        } else {
                            const added = union_regs - @max(regs_a, regs_b);
                            if (union_regs > 20 and added >= 5 and shared_v < 6) continue;
                        }
                        const pair_w: u16 = w_mx + @as(u16, edge_w[x][m]);
                        if (pair_w > best_w) {
                            best_w = pair_w;
                            best_a = ca;
                            best_b = cb;
                        }
                    }
                }
                if (best_w == 0) break;
                const keep: u8 = @min(best_a, best_b);
                const drop_c: u8 = @max(best_a, best_b);
                size[keep] += size[drop_c];
                cl_insns[keep] +|= cl_insns[drop_c];
                cl_xm[keep] |= cl_xm[drop_c];
                cl_vm[keep] |= cl_vm[drop_c];
                cl_cyclic[keep] = cl_cyclic[keep] or cl_cyclic[drop_c];
                for (0..n) |j| {
                    if (rg.cl[j] == drop_c) {
                        rg.cl[j] = keep;
                    } else if (rg.cl[j] > drop_c) {
                        rg.cl[j] -= 1;
                    }
                }
                var ci: usize = drop_c;
                while (ci + 1 < nc) : (ci += 1) {
                    size[ci] = size[ci + 1];
                    cl_insns[ci] = cl_insns[ci + 1];
                    cl_xm[ci] = cl_xm[ci + 1];
                    cl_vm[ci] = cl_vm[ci + 1];
                    cl_cyclic[ci] = cl_cyclic[ci + 1];
                }
                nc -= 1;
            }
            if (nc <= 1) return nc;
            // Recompute per-cluster positions in RPO member order.
            var next_pos: [max_members]u8 = @splat(0);
            for (0..n) |m| {
                const c = rg.cl[m];
                rg.pos[m] = next_pos[c];
                next_pos[c] += 1;
            }
            return nc;
        }

        noinline fn emitV2HeaderAndEntry(
            e: *Emit,
            rg: *const Region,
            n: usize,
            nc: u8,
            cl_vmask: *const [max_members]u8,
            priv_mem32: bool,
            use_xfer_helper: bool,
            code_at_out: *usize,
            code_sec_out: *usize,
            fn_hint_end0: *u16,
        ) void {
            // Build compact Wasm type table and deduplicated per-vmask entry groups
            // in `f` so clusters sharing the same `cl_vmask` share ONE set of `v128.load`s.
            // Type 0: exported `f` and external `call_indirect`/`return_call_indirect`:
            //   (i64, i64, i64, i64) -> i64
            // Type 1: private cluster ABI (`kv == 0`):
            //   priv_mem32: (i32, i32, i32, i64, i32) -> i64
            //   mem64:      (i64, i64, i64, i64, i32) -> i64
            // Type 2+: private cluster ABI with `kv` promoted `v128` Reg-ABI params.
            var kv_type_idx: [9]u8 = @splat(0);
            kv_type_idx[0] = 1;
            var n_types: u8 = 2;
            var uniq_vm: [max_members]u8 = undefined;
            var uniq_cnt: [max_members]u8 = @splat(0);
            var uniq_cls: [max_members][max_members]u8 = undefined;
            var cl_grp: [max_members]u8 = @splat(0);
            var cl_grp_slot: [max_members]u8 = @splat(0);
            var n_uniq_vm: usize = 0;
            var max_shared_kv: u8 = 0;
            for (0..nc) |c| {
                const vm = cl_vmask[c];
                const kv: usize = @popCount(vm);
                if (kv > 0) {
                    if (kv_type_idx[kv] == 0) {
                        kv_type_idx[kv] = n_types;
                        n_types += 1;
                    }
                    var gi: usize = 0;
                    while (gi < n_uniq_vm) : (gi += 1) {
                        if (uniq_vm[gi] == vm) break;
                    }
                    if (gi == n_uniq_vm) {
                        uniq_vm[gi] = vm;
                        uniq_cnt[gi] = 0;
                        n_uniq_vm += 1;
                    }
                    cl_grp[c] = @intCast(gi);
                    cl_grp_slot[c] = uniq_cnt[gi];
                    uniq_cls[gi][uniq_cnt[gi]] = @intCast(c);
                    uniq_cnt[gi] += 1;
                    if (uniq_cnt[gi] >= 2 and kv > max_shared_kv) max_shared_kv = @intCast(kv);
                }
            }

            const p_ty: u8 = if (priv_mem32) W.i32_t else W.i64_t;
            e.ops(&.{ 0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00 });
            // Type section: type 0 = public f, type 1 = private cluster (kv=0), type 2+ = kv>0.
            e.op(0x01);
            const tsec = e.reserve();
            e.uleb(n_types);
            e.ops(&.{ 0x60, 0x04, W.i64_t, W.i64_t, W.i64_t, W.i64_t, 0x01, W.i64_t });
            if (priv_mem32) {
                e.ops(&.{ 0x60, 0x04, W.i32_t, W.i32_t, W.i64_t, W.i64_t, 0x01, W.i64_t });
            } else {
                e.ops(&.{ 0x60, 0x05, p_ty, p_ty, p_ty, W.i64_t, W.i32_t, 0x01, W.i64_t });
            }
            if (n_types > 2) {
                var ti: u8 = 2;
                while (ti < n_types) : (ti += 1) {
                    for (1..9) |kv| {
                        if (kv_type_idx[kv] == ti) {
                            e.op(0x60);
                            if (priv_mem32) {
                                e.uleb(4 + kv);
                                e.ops(&.{ W.i32_t, W.i32_t, W.i64_t, W.i64_t });
                            } else {
                                e.uleb(5 + kv);
                                e.ops(&.{ p_ty, p_ty, p_ty, W.i64_t, W.i32_t });
                            }
                            for (0..kv) |_| e.op(0x7b); // v128
                            e.ops(&.{ 0x01, W.i64_t });
                            break;
                        }
                    }
                }
            }
            e.patch(tsec);
            e.emitImports();
            // Function section: f (type 0), private clusters (type 1 or KV Reg-ABI),
            // and optional shared `$xfer_exit` helper (type 1, 5 GPR params).
            const total_fns: u64 = 1 + @as(u64, nc) + @as(u64, @intFromBool(use_xfer_helper));
            e.op(0x03);
            const fsec = e.reserve();
            e.uleb(total_fns);
            e.op(0x00); // f
            for (0..nc) |c| e.op(kv_type_idx[@popCount(cl_vmask[c])]);
            if (use_xfer_helper) e.op(0x01); // $xfer_exit (type 1)
            e.patch(fsec);
            // without tail calls: global 0, the nesting depth of cluster calls
            if (!e.tail) e.ops(&.{ 0x06, 0x06, 0x01, 0x7f, 0x01, W.i32_const, 0x00, W.end });
            e.ops(&.{ 0x07, 0x05, 0x01, 0x01, 'f', 0x00, 0x00 });
            code_at_out.* = e.pos;
            e.op(0x0a);
            code_sec_out.* = e.reserve();
            e.uleb(total_fns);

            // f: the cpu == 0 call (kw_host_jit_compile, omitted under `cap_no_warm`)
            // calls every cluster the same way so a lazy engine compiles all of them.
            if (comptime @hasField(@TypeOf(e.x), "lm")) e.x.lm.active = false;
            const body = e.reserve();
            e.body = e.pos;
            e.last_if_nest = 0;
            e.fn_hint_start = @intCast(e.nhints);

            // Locals in `f`:
            //   priv_mem32: 4=x32, 5=cpu32, 6=irq32, [l_f_entry], [l_f_cl], [v128...]
            //   !priv_mem32: [l_f_entry], [l_f_cl], [v128...]
            const fast_entry0 = cl_vmask[rg.cl[0]] == 0 and n >= 2;
            const need_entry_loc = n_uniq_vm > 0 or (fast_entry0 and n >= 3);
            const l_f_x32: u32 = 4;
            const l_f_cpu32: u32 = 5;
            const l_f_irq32: u32 = 6;
            const base_i32: u32 = if (priv_mem32) 7 else 4;
            const l_f_entry: u32 = base_i32;
            const l_f_cl: u32 = base_i32 + @as(u32, @intFromBool(need_entry_loc));
            const n_i32_f: u8 = (if (priv_mem32) @as(u8, 3) else 0) +
                @as(u8, @intFromBool(need_entry_loc)) +
                @as(u8, @intFromBool(max_shared_kv > 0));
            const l_f_vbase: u32 = 4 + @as(u32, n_i32_f);
            const ng_f: u8 = @as(u8, @intFromBool(n_i32_f > 0)) +
                @as(u8, @intFromBool(max_shared_kv > 0));
            e.op(ng_f);
            if (n_i32_f > 0) e.ops(&.{ n_i32_f, W.i32_t });
            if (max_shared_kv > 0) e.ops(&.{ max_shared_kv, 0x7b });

            if (!e.no_warm) {
                e.get(l_cpu);
                e.op(W.i64_eqz);
                e.hintUnlikely();
                e.open(W.@"if", W.void_t);
                for (0..nc) |c| {
                    if (priv_mem32) {
                        e.k32(0);
                        e.k32(0);
                        e.k64(0);
                        e.k64(0);
                    } else {
                        e.k64(0);
                        e.k64(0);
                        e.k64(0);
                        e.k64(0);
                        e.k32(0);
                    }
                    const kv: usize = @popCount(cl_vmask[c]);
                    for (0..kv) |_| {
                        e.vop(0x0c); // v128.const 0
                        for (0..16) |_| e.op(0);
                    }
                    e.call(@intCast(1 + c));
                    e.op(W.drop);
                }
                if (use_xfer_helper) {
                    if (priv_mem32) {
                        e.k32(0);
                        e.k32(0);
                        e.k64(0);
                        e.k64(0);
                    } else {
                        e.k64(0);
                        e.k64(0);
                        e.k64(0);
                        e.k64(0);
                        e.k32(0);
                    }
                    e.call(@intCast(1 + nc));
                    e.op(W.drop);
                }
                e.k64(0);
                e.op(W.@"return");
                e.close();
            }
            if (!e.tail) {
                e.k32(0);
                e.gset();
            }
            if (priv_mem32) {
                e.get(l_x);
                e.op(W.i32_wrap);
                e.setRaw(l_f_x32);
                e.get(l_cpu);
                e.op(W.i32_wrap);
                e.setRaw(l_f_cpu32);
                e.get(l_irq);
                e.op(W.i32_wrap);
                e.setRaw(l_f_irq32);
            }

            // `enter`/`enterXfer`/`chainOut` already wrote `cur_base = entry_pc & ~0xfff`.
            // For member 0 and all root-page members (`pg_delta == 0`), `cur_base` is
            // already exact (`e.pc_base`) -> 0 instructions! Only rare non-root-page
            // entries in cross-page PIE regions subtract their compile-time page delta.
            const emitFixCurBase = struct {
                fn go(em: *Emit, pm32: bool, member_pc: u64) void {
                    if (!em.pic_pc or !em.pc_base_cross) return;
                    const pg_delta: u64 = (member_pc & ~@as(u64, 0xfff)) -% em.pc_base;
                    if (pg_delta == 0) return;
                    if (pm32) em.getRaw(5) else {
                        em.get(l_cpu);
                        em.addr();
                    }
                    if (pm32) em.getRaw(5) else {
                        em.get(l_cpu);
                        em.addr();
                    }
                    em.mem(W.i64_load, 3, jit_off + @offsetOf(State, "cur_base"));
                    em.k64(pg_delta);
                    em.op(W.i64_sub);
                    em.mem(W.i64_store, 3, jit_off + @offsetOf(State, "cur_base"));
                }
            }.go;

            const emitCall0 = struct {
                fn go(em: *Emit, pm32: bool, mc: u8, pos_m: u8) void {
                    const entry_val: u64 = 2 * @as(u64, pos_m) + 1;
                    if (pm32) {
                        em.getRaw(4);
                        em.getRaw(5);
                        em.getRaw(6);
                        em.op(W.i64_ext_u);
                        em.k64(entry_val << 32);
                        em.op(W.i64_or);
                        if (em.no_budget) em.k64(0) else em.get(l_jl);
                    } else {
                        em.get(l_x);
                        em.get(l_cpu);
                        em.get(l_irq);
                        if (em.no_budget) em.k64(0) else em.get(l_jl);
                        em.k32(@intCast(entry_val));
                    }
                    if (em.tail) {
                        em.op(W.return_call);
                        em.uleb(1 + @as(u64, mc));
                    } else {
                        em.call(1 + @as(u32, mc));
                        em.op(W.@"return");
                    }
                }
            }.go;

            // Load target member index directly from L1-hot `cpu->jit.cur_entry`
            // (zero `cur -> Block.jx.st` pointer chase into `blocks[]`).
            const emitLoadEntryM = struct {
                fn go(em: *Emit, pm32: bool) void {
                    if (pm32) {
                        em.getRaw(5);
                    } else {
                        em.get(l_cpu);
                        em.addr();
                    }
                    em.mem(W.i32_load, 2, jit_off + @offsetOf(State, "cur_entry"));
                }
            }.go;

            // Fast-path `entry_m == 0` when member 0's cluster has no v128 Reg-ABI params:
            // eliminates the indirect `br_table` jump on the dominant primary entry!
            if (fast_entry0 and n == 2 and cl_vmask[rg.cl[1]] == 0) {
                emitLoadEntryM(e, priv_mem32);
                e.op(W.i32_eqz);
                e.open(W.@"if", W.void_t);
                emitCall0(e, priv_mem32, rg.cl[0], rg.pos[0]);
                e.close();
                emitFixCurBase(e, priv_mem32, rg.block(1).pc);
                emitCall0(e, priv_mem32, rg.cl[1], rg.pos[1]);
                e.op(W.end);
                e.patch(body);
                fn_hint_end0.* = @intCast(e.nhints);
                e.body = 0;
                return;
            }

            const start_m: usize = if (fast_entry0) 1 else 0;
            const table_n: usize = n - start_m;
            for (0..n_uniq_vm) |_| e.open(W.block, W.void_t);
            if (fast_entry0) {
                emitLoadEntryM(e, priv_mem32);
                if (table_n > 1) e.teeRaw(l_f_entry);
                e.op(W.i32_eqz);
                e.open(W.@"if", W.void_t);
                emitCall0(e, priv_mem32, rg.cl[0], rg.pos[0]);
                e.close();
            }
            if (table_n == 1) {
                const m = start_m;
                const mc = rg.cl[m];
                emitFixCurBase(e, priv_mem32, rg.block(m).pc);
                if (cl_vmask[mc] == 0) {
                    emitCall0(e, priv_mem32, mc, rg.pos[m]);
                } else {
                    const gi = cl_grp[mc];
                    e.k32(@intCast(2 * @as(u32, rg.pos[m]) + 1));
                    e.setRaw(l_f_entry);
                    if (uniq_cnt[gi] >= 2) {
                        e.k32(@intCast(cl_grp_slot[mc]));
                        e.setRaw(l_f_cl);
                    }
                    e.op(W.br);
                    e.uleb(gi);
                }
            } else {
                for (0..table_n) |_| e.open(W.block, W.void_t);
                if (fast_entry0) {
                    e.getRaw(l_f_entry);
                    e.k32(1);
                    e.op(W.i32_sub);
                } else {
                    emitLoadEntryM(e, priv_mem32);
                }
                e.op(W.br_table);
                e.uleb(table_n);
                for (0..table_n) |i| e.uleb(i);
                e.uleb(table_n - 1);
                for (start_m..n) |m| {
                    e.close();
                    const mc = rg.cl[m];
                    emitFixCurBase(e, priv_mem32, rg.block(m).pc);
                    if (cl_vmask[mc] == 0) {
                        emitCall0(e, priv_mem32, mc, rg.pos[m]);
                    } else {
                        const gi = cl_grp[mc];
                        e.k32(@intCast(2 * @as(u32, rg.pos[m]) + 1));
                        e.setRaw(l_f_entry);
                        if (uniq_cnt[gi] >= 2) {
                            e.k32(@intCast(cl_grp_slot[mc]));
                            e.setRaw(l_f_cl);
                        }
                        e.op(W.br);
                        e.uleb((n - 1 - m) + @as(usize, gi));
                    }
                }
            }
            // Deduplicated per-vmask v128 Reg-ABI entry trampolines:
            // emits ONE set of `v128.load`s per distinct `cl_vmask` across all clusters.
            for (0..n_uniq_vm) |gi| {
                e.close();
                const vm = uniq_vm[gi];
                const cnt = uniq_cnt[gi];
                const kv: usize = @popCount(vm);
                if (cnt == 1) {
                    const kc = uniq_cls[gi][0];
                    if (priv_mem32) {
                        e.getRaw(l_f_x32);
                        e.getRaw(l_f_cpu32);
                        e.getRaw(l_f_irq32);
                        e.op(W.i64_ext_u);
                        e.getRaw(l_f_entry);
                        e.op(W.i64_ext_u);
                        e.k64(32);
                        e.op(W.i64_shl);
                        e.op(W.i64_or);
                        if (e.no_budget) e.k64(0) else e.get(l_jl);
                    } else {
                        e.get(l_x);
                        e.get(l_cpu);
                        e.get(l_irq);
                        if (e.no_budget) e.k64(0) else e.get(l_jl);
                        e.getRaw(l_f_entry);
                    }
                    if (comptime @hasField(@TypeOf(e.x), "lm")) {
                        const locals_a64 = @import("../a64/jit/locals.zig");
                        for (0..8) |vn| {
                            if (vm & (@as(u8, 1) << @intCast(vn)) != 0) {
                                if (priv_mem32) e.getRaw(l_f_x32) else {
                                    e.get(l_x);
                                    e.addr();
                                }
                                e.vop(0x00); // v128.load
                                e.uleb(3);
                                e.uleb(locals_a64.vOff(@intCast(vn)));
                            }
                        }
                    }
                    if (e.tail) {
                        e.op(W.return_call);
                        e.uleb(1 + @as(u64, kc));
                    } else {
                        e.call(1 + @as(u32, kc));
                        e.op(W.@"return");
                    }
                } else {
                    if (comptime @hasField(@TypeOf(e.x), "lm")) {
                        const locals_a64 = @import("../a64/jit/locals.zig");
                        var vi: u32 = 0;
                        for (0..8) |vn| {
                            if (vm & (@as(u8, 1) << @intCast(vn)) != 0) {
                                if (priv_mem32) e.getRaw(l_f_x32) else {
                                    e.get(l_x);
                                    e.addr();
                                }
                                e.vop(0x00); // v128.load
                                e.uleb(3);
                                e.uleb(locals_a64.vOff(@intCast(vn)));
                                e.setRaw(l_f_vbase + vi);
                                vi += 1;
                            }
                        }
                    }
                    for (0..cnt) |_| e.open(W.block, W.void_t);
                    e.getRaw(l_f_cl);
                    e.op(W.br_table);
                    e.uleb(cnt);
                    for (0..cnt) |si| e.uleb(si);
                    e.uleb(cnt - 1);
                    for (0..cnt) |si| {
                        e.close();
                        const kc = uniq_cls[gi][si];
                        if (priv_mem32) {
                            e.getRaw(l_f_x32);
                            e.getRaw(l_f_cpu32);
                            e.getRaw(l_f_irq32);
                            e.op(W.i64_ext_u);
                            e.getRaw(l_f_entry);
                            e.op(W.i64_ext_u);
                            e.k64(32);
                            e.op(W.i64_shl);
                            e.op(W.i64_or);
                            if (e.no_budget) e.k64(0) else e.get(l_jl);
                        } else {
                            e.get(l_x);
                            e.get(l_cpu);
                            e.get(l_irq);
                            if (e.no_budget) e.k64(0) else e.get(l_jl);
                            e.getRaw(l_f_entry);
                        }
                        for (0..kv) |vi| e.getRaw(l_f_vbase + @as(u32, @intCast(vi)));
                        if (e.tail) {
                            e.op(W.return_call);
                            e.uleb(1 + @as(u64, kc));
                        } else {
                            e.call(1 + @as(u32, kc));
                            e.op(W.@"return");
                        }
                    }
                }
            }
            e.op(W.end);
            e.patch(body);
            fn_hint_end0.* = @intCast(e.nhints);
            e.body = 0;
        }

        fn emitRegionV2(cpu: *Cpu, rg: *Region, closed: bool) Error!?usize {
            if (comptime ir_only) unreachable;
            const n = rg.n;
            const nc = computeV2Clusters(cpu, rg);
            if (nc <= 1) return null;

            const e = newEmit(cpu, rg);
            const root_pc = rg.block(0).pc;
            e.pc_base = root_pc & ~@as(u64, 0xfff);
            e.pc_base_cross = regionCrossPage(rg);
            e.pic_pc = e.relocatable and root_pc >= (@as(u64, 1) << 32);
            if (e.hw_mmu and anyHwMmuDisabled(cpu, rg.block(0), rg)) {
                e.hw_mmu = false;
                e.hw_mmu_exact = false;
            }
            e.ro_sealed = e.ro_zero_smc and allRoSealed(cpu, rg.block(0), rg);
            if (@hasDecl(I, "beginModule")) I.beginModule(e, cpu, rg.block(0), rg);
            if (@hasDecl(I, "fpBegin")) I.fpBegin(e, cpu, rg.block(0), rg);
            e.v2 = true;

            // Precompute per-cluster register usage and exact conservative inter-cluster
            // transfer edges so cross-cluster v128 (`v0..v7`) Reg-ABI signatures and
            // dirty-ownership propagation are exact before emitting the type section.
            var cl_use: [max_members]Use = @splat(.{});
            var cl_in: [max_members]u32 = @splat(0);
            var cl_out: [max_members]u32 = @splat(0);
            var ret_site_cl_mask: u32 = 0;
            for (0..n) |m| {
                const tb = rg.block(m);
                const is_ret_site = if (comptime @hasField(@TypeOf(I.ops(cpu, tb)[0].h), "br")) blk: {
                    if ((tb.pc & 0xfff) == 0) break :blk true;
                    const prev = Cpu.hostRead(u32, tb.host - 4);
                    break :blk (prev & 0xfc00_0000 == 0x9400_0000) or (prev & 0xffff_fc1f == 0xd63f_0000);
                } else true;
                if (is_ret_site) ret_site_cl_mask |= @as(u32, 1) << @intCast(rg.cl[m]);
            }
            const all_cl_mask: u32 = if (nc == 32) std.math.maxInt(u32) else (@as(u32, 1) << @intCast(nc)) - 1;
            for (0..n) |m| {
                const mc = rg.cl[m];
                const b = rg.block(m);
                const all = I.ops(cpu, b);
                var u: usize = 0;
                while (u < all.len and I.supported(all[u])) u += 1;
                cl_use[mc].add(I.blockUse(all[0..u]));
                var pc = b.pc;
                for (all[0..u]) |o| {
                    const ed = I.clusterEdges(o, b);
                    if (ed.all) {
                        cl_out[mc] |= all_cl_mask & ~(@as(u32, 1) << @intCast(mc));
                    } else if (I.indirect(o)) {
                        const is_ret = if (comptime @hasField(@TypeOf(o.h), "br")) (o.h == .br and o.d == 1 and o.b == 30) else false;
                        const targets_m = if (is_ret) ret_site_cl_mask else all_cl_mask;
                        cl_out[mc] |= targets_m & ~(@as(u32, 1) << @intCast(mc));
                    } else {
                        for (ed.t) |t| if (t) |tpc| if (rg.memberAt(tpc)) |x| {
                            if (rg.cl[x] != mc) cl_out[mc] |= @as(u32, 1) << @intCast(rg.cl[x]);
                        };
                    }
                    if (comptime @hasField(@TypeOf(o.h), "bl")) {
                        if (o.h == .bl) {
                            if (rg.memberAt(o.imm)) |x| {
                                if (rg.cl[x] != mc) cl_out[mc] |= @as(u32, 1) << @intCast(rg.cl[x]);
                            }
                        }
                    }
                    if (rg.memberAt(pc +% 4)) |x| {
                        if (rg.cl[x] != mc) cl_out[mc] |= @as(u32, 1) << @intCast(rg.cl[x]);
                    }
                    pc = I.nextPc(o, pc);
                }
                if (rg.memberAt(b.endPc())) |x| {
                    if (rg.cl[x] != mc) cl_out[mc] |= @as(u32, 1) << @intCast(rg.cl[x]);
                }
            }
            for (0..nc) |s| {
                var om = cl_out[s];
                while (om != 0) : (om &= om - 1) {
                    const dst: usize = @ctz(om);
                    cl_in[dst] |= @as(u32, 1) << @intCast(s);
                }
            }

            // Cross-cluster v128 (`v0..v7`) Reg-ABI: promote `v0..v7` registers that
            // are live in cluster `c` AND in all incoming predecessor clusters `s`.
            // Pure-integer clusters (`KV == 0`) keep unchanged `(i64*4)->i64` type 0.
            var cl_vmask: [max_members]u8 = @splat(0);
            var cl_force_v128: [max_members]u8 = @splat(0);
            var cl_vdirty_in: [max_members]u8 = @splat(0);
            if (comptime @hasField(@TypeOf(e.x), "lm") and @hasField(Use, "vread") and @hasField(Use, "vwrite")) {
                if (e.simd) {
                    for (0..nc) |c| {
                        if (cl_in[c] == 0) continue;
                        const dst_v: u8 = @truncate((cl_use[c].vread | cl_use[c].vwrite) & 0xff);
                        if (dst_v == 0) continue;
                        var common_src: u8 = 0xff;
                        var im = cl_in[c];
                        while (im != 0) : (im &= im - 1) {
                            const s: usize = @ctz(im);
                            common_src &= @truncate((cl_use[s].vread | cl_use[s].vwrite) & 0xff);
                        }
                        cl_vmask[c] = dst_v & common_src;
                    }
                    // Exact dirty-ownership fixed point: if predecessor `s` writes `v[n]`
                    // (or holds dirty `v[n]` from an ancestor) and skips storing it on
                    // `transferV2 -> c`, `c` takes ownership of storing `v[n]` on non-xfer exits.
                    var changed = true;
                    while (changed) {
                        changed = false;
                        for (0..nc) |c| {
                            if (cl_vmask[c] == 0) continue;
                            var im = cl_in[c];
                            while (im != 0) : (im &= im - 1) {
                                const s: usize = @ctz(im);
                                const src_dirty: u8 = @as(u8, @truncate(cl_use[s].vwrite & 0xff)) | cl_vdirty_in[s];
                                const pass_dirty: u8 = src_dirty & cl_vmask[c];
                                if ((cl_vdirty_in[c] | pass_dirty) != cl_vdirty_in[c]) {
                                    cl_vdirty_in[c] |= pass_dirty;
                                    changed = true;
                                }
                            }
                        }
                    }
                    for (0..nc) |c| {
                        cl_use[c].vread |= cl_vmask[c];
                        cl_use[c].vwrite |= cl_vdirty_in[c];
                        var fv: u8 = cl_vmask[c];
                        var om = cl_out[c];
                        while (om != 0) : (om &= om - 1) {
                            const dst: usize = @ctz(om);
                            fv |= cl_vmask[dst];
                        }
                        cl_force_v128[c] = fv;
                    }
                }
            }

            const priv_mem32 = e.mem32 and @hasDecl(I, "hasPtrs");
            const use_xfer_helper = e.chain and nc >= 2;
            var code_at: usize = 0;
            var code_sec: usize = 0;
            var fn_hint_end: [max_members + 2]u16 = @splat(0);
            emitV2HeaderAndEntry(e, rg, n, nc, &cl_vmask, priv_mem32, use_xfer_helper, &code_at, &code_sec, &fn_hint_end[0]);

            var any_has_ret = false;
            var list: [max_members]u8 = undefined;
            for (0..nc) |c| {
                var k: usize = 0;
                for (0..n) |m| if (rg.cl[m] == c) {
                    list[k] = @intCast(m);
                    k += 1;
                };
                var use = cl_use[c];
                e.top = 0;
                e.nest = 0;
                e.v2_xfer_mask = 0;
                e.v2_xfer_has_pos = false;
                e.priv_mem32 = priv_mem32;
                if (comptime @hasField(@TypeOf(e.x), "wo_cold")) e.x.wo_cold = .{};
                rg.cur_cl = @intCast(c);
                const body = e.reserve();
                const fn_start = e.pos;
                e.body = fn_start;
                e.last_if_nest = 0;
                e.fn_hint_start = @intCast(e.nhints);
                e.use = &use;
                if (@hasDecl(I, "beginRegion")) I.beginRegion(e, cpu, rg, use);
                if (comptime @hasField(@TypeOf(e.x), "lm")) {
                    e.x.lm.v2_param_vmask = cl_vmask[c];
                    e.x.lm.v2_force_v128 = cl_force_v128[c];
                }
                I.locals(e, true);
                const kv: u8 = @popCount(cl_vmask[c]);
                const orig_x32: u16 = if (priv_mem32 and e.hasPtrs()) @intCast(if (@hasDecl(I, "mapLocal")) I.mapLocal(e, I.lX32()) else I.lX32()) else 0xffff;
                const orig_cpu32: u16 = if (priv_mem32 and e.hasPtrs()) @intCast(if (@hasDecl(I, "mapLocal")) I.mapLocal(e, I.lCpu32()) else I.lCpu32()) else 0xffff;
                const orig_irq32: u16 = if (priv_mem32 and e.hasPtrs()) @intCast(if (@hasDecl(I, "mapLocal")) I.mapLocal(e, I.lIrq32()) else I.lIrq32()) else 0xffff;
                const orig_entry: u32 = appendI32Local(e, fn_start, 4 + @as(u32, kv));
                e.entry32 = orig_entry;
                const need_pool = needsPoolPtr(e, cpu, rg, list[0..k], k > 1 or cl_in[c] != 0);
                e.pool_ptr = if (need_pool) appendLocal(e, fn_start, 4 + @as(u32, kv), if (e.mem32) W.i32_t else W.i64_t) else 0;
                e.pc_base_loc = if (e.pic_pc) appendLocal(e, fn_start, 4 + @as(u32, kv), W.i64_t) else 0;

                if (!e.no_warm) {
                    if (priv_mem32) {
                        e.ptrCpu();
                        e.op(W.i32_eqz);
                    } else {
                        e.get(l_cpu);
                        e.op(W.i64_eqz);
                    }
                    e.hintUnlikely();
                    e.open(W.@"if", W.void_t);
                    e.k64(0);
                    e.op(W.@"return");
                    e.close();
                }
                if (priv_mem32) {
                    if (orig_irq32 != 0xffff) {
                        e.get(l_irq);
                        e.op(W.i32_wrap);
                        e.setRaw(orig_irq32);
                    }
                    e.get(l_irq);
                    e.k64(32);
                    e.op(W.i64_shr_u);
                    e.op(W.i32_wrap);
                    e.setRaw(orig_entry);
                    if (@hasDecl(I, "hasPerm32") and I.hasPerm32(e)) {
                        e.ptrCpu();
                        e.mem(W.i32_load, 2, hw_perm_base_off);
                        e.set(I.lPerm32());
                    }
                } else {
                    if (@hasDecl(I, "initPtrs")) I.initPtrs(e);
                }
                if (e.pool_ptr != 0) {
                    e.emitPoolEntryPtr();
                    e.setRaw(e.pool_ptr);
                }
                // `param 4` (`entry_idx`, emitted via `e.entry32` and remapped to param 4
                // by `finalizeFnBody`) carries `2 * pos + unchecked` directly as an `i32`.
                // Zero `$jl` high-9-bit magic unpack or `max_jl` mask!
                // Only cyclic non-RO-sealed multi-member clusters need `l_g = (entry & 1) << (entry >> 1)`.
                const has_back = k > 1 and clusterHasBackEdge(e, cpu, rg, list[0..k], true);
                if (k > 1 and has_back and !e.ro_sealed) {
                    e.getRaw(orig_entry);
                    e.k32(1);
                    e.op(W.i32_and);
                    e.op(W.i64_ext_u);
                    e.getRaw(orig_entry);
                    e.k32(1);
                    e.op(W.i32_shr_u);
                    e.op(W.i64_ext_u);
                    e.op(W.i64_shl);
                    e.set(l_g);
                }
                // Single-member clusters:
                // - When `cl_in[c] == 0` (entry-only from `f`), `entry32 == 1` always -> omit dead checkedEntry!
                // - When `cl_in[c] != 0`, run checkedEntry BEFORE `I.prologue` with a direct cold bailout
                //   so prologue never loads killed/write-only regs and bailout never loads or stores regs!
                const pre_checked_k1 = (k == 1);
                if (k == 1 and cl_in[c] != 0) {
                    checkedEntryPrePrologue(e, rg, list[0], cl_vdirty_in[c]);
                }
                // Exact `live_in` prologue trimming across ALL clusters:
                // 1) `cl_vmask[c]` V-registers already passed in Wasm v128 params;
                // 2) registers unconditionally killed before read/exit (`entryKills`);
                // 3) for acyclic 1-member clusters, write-only regs restored strictly in cold `handBack`.
                var pro_use = use;
                if (comptime @hasField(Use, "vread") and @hasField(Use, "vwrite")) {
                    pro_use.vread &= ~@as(u32, cl_vmask[c]);
                    pro_use.vwrite &= ~@as(u32, cl_vmask[c]);
                }
                var need_zero_cur_guard = false;
                if (comptime @hasField(@TypeOf(e.x), "lm") and @hasField(Use, "read") and @hasField(Use, "write") and @hasField(Use, "vread") and @hasField(Use, "vwrite")) {
                    const lower_a64 = @import("../a64/jit/lower.zig");
                    var kx: u32 = std.math.maxInt(u32);
                    var kv_kill: u32 = std.math.maxInt(u32);
                    var kf: bool = true;
                    for (list[0..k]) |m| {
                        const mb = rg.block(m);
                        const ma = I.ops(cpu, mb);
                        var mu: usize = 0;
                        while (mu < ma.len and I.supported(ma[mu])) mu += 1;
                        if (I.memberHasRoGuards(e, mb, ma[0..mu])) {
                            kx = 0;
                            kv_kill = 0;
                            kf = false;
                            break;
                        }
                        const ek = lower_a64.entryKills(e, ma[0..mu]);
                        kx &= ek.x;
                        kv_kill &= ek.v;
                        kf = kf and ek.flags;
                        if (kx == 0 and kv_kill == 0 and !kf) break;
                    }
                    kv_kill &= ~@as(u32, cl_vmask[c]);
                    if (k == 1) {
                        const m0 = list[0];
                        if (!memberHasSelfBackEdge(e, cpu, rg, m0)) {
                            const mb = rg.block(m0);
                            const ma = I.ops(cpu, mb);
                            var mu: usize = 0;
                            while (mu < ma.len and I.supported(ma[mu])) mu += 1;
                            var wo = I.computeWriteOnly(e, mb, ma[0..mu]);
                            wo.v &= ~@as(u32, cl_vmask[c]);
                            e.x.wo_cold = .{
                                .x = wo.x & ~kx,
                                .v = wo.v & ~kv_kill,
                                .flags = wo.flags and !kf,
                            };
                            kx |= wo.x;
                            kv_kill |= wo.v;
                            kf = kf or wo.flags;
                        }
                    } else if (cl_in[c] != 0 and (kx != 0 or kv_kill != 0 or kf)) {
                        need_zero_cur_guard = true;
                    }
                    pro_use.read &= ~kx;
                    pro_use.write &= ~kx;
                    pro_use.vread &= ~kv_kill;
                    pro_use.vwrite &= ~kv_kill;
                    if (kf) {
                        pro_use.flags_read = false;
                        pro_use.flags_write = false;
                    }
                }
                I.prologue(e, pro_use);
                const has_fp_tramp = @hasDecl(I, "hasFpTramp") and I.hasFpTramp(e);
                e.open(W.block, W.void_t); // exit (nest == 1)
                if (has_fp_tramp) {
                    e.open(W.block, W.void_t); // shared fp_fail_value trampoline (nest == 2)
                    e.fp_tramp = true;
                }
                emitMembersOf(e, cpu, rg, list[0..k], has_back, pre_checked_k1);
                if (comptime @hasField(@TypeOf(e.x), "wo_cold")) e.x.wo_cold = .{};
                if (has_fp_tramp) {
                    e.brExit();
                    e.close();
                    e.fp_tramp = false;
                    if (@hasDecl(I, "emitFpFailTramp")) I.emitFpFailTramp(e);
                }
                e.close();

                // When `k >= 2` with `cl_in[c] != 0` and non-empty `entryKills`, a
                // `checkedEntry` bailout before any member ran (`l_cur == 0`) leaves
                // killed locals uninitialized: return directly without storing them!
                if (need_zero_cur_guard) {
                    e.get(l_cur);
                    e.op(W.i64_eqz);
                    e.hintUnlikely();
                    e.open(W.@"if", W.void_t);
                    storeVDirtyIn(e, cl_vdirty_in[c]);
                    e.ptrX();
                    e.get(I.l_npc);
                    e.mem(W.i64_store, 3, 32 * 8);
                    if (e.no_budget) {
                        e.get(I.l_code);
                    } else {
                        e.get(l_jl);
                        e.k64(8);
                        e.op(W.i64_shl);
                        e.get(I.l_code);
                        e.op(W.i64_or);
                    }
                    e.op(W.@"return");
                    e.close();
                }

                // Split epilogue around `emitV2XferDispatch` with ZERO static duplication:
                // 1) `common_epi` stores GPRs, TPIDR, NZCV, and V-regs not live-in-param on all xfer targets;
                // 2) `emitV2XferDispatch` tail-calls target cluster passing `cl_vmask[tc]` in v128 params;
                // 3) `tail_epi` stores `shared_vmask` V-regs ONLY on non-xfer exits!
                var shared_vmask: u8 = 0;
                if (e.v2_xfer_mask != 0) {
                    var first_t = true;
                    for (0..nc) |ci| {
                        if (e.v2_xfer_mask & (@as(u32, 1) << @intCast(ci)) != 0) {
                            if (first_t) {
                                shared_vmask = cl_vmask[ci];
                                first_t = false;
                            } else {
                                shared_vmask &= cl_vmask[ci];
                            }
                        }
                    }
                }
                var common_epi = use;
                if (comptime @hasField(Use, "vwrite")) {
                    common_epi.vwrite &= ~@as(u32, shared_vmask);
                }
                I.epilogue(e, common_epi);
                const src_v_live: u32 = if (comptime @hasField(Use, "vread") and @hasField(Use, "vwrite")) (use.vread | use.vwrite) else 0;
                if (e.v2_xfer_mask != 0) e.emitV2XferDispatch(nc, cl_vmask[0..nc], src_v_live);
                if (shared_vmask != 0) {
                    if (comptime @hasField(Use, "vwrite")) {
                        var tail_epi: Use = .{};
                        tail_epi.vwrite = use.vwrite & @as(u32, shared_vmask);
                        if (tail_epi.vwrite != 0) I.epilogue(e, tail_epi);
                    }
                }
                if (!e.tail and e.v2_xfer_mask != 0) {
                    e.get(I.l_code);
                    e.k64(code_v2_xfer);
                    e.op(W.i64_eq);
                    e.hintUnlikely();
                    e.open(W.@"if", W.void_t);
                    e.storeCur();
                    e.ptrX();
                    e.get(I.l_npc);
                    e.mem(W.i64_store, 3, 32 * 8);
                    if (e.no_budget) {
                        e.k64(code_done_stop);
                    } else {
                        e.get(l_jl);
                        e.k64(8);
                        e.op(W.i64_shl);
                        e.k64(code_done_stop);
                        e.op(W.i64_or);
                    }
                    e.op(W.@"return");
                    e.close();
                }
                var cl_has_ret = false;
                for (list[0..k]) |m| {
                    if (blockHasRetX30(cpu, rg.block(m), rg.block(m).n)) {
                        cl_has_ret = true;
                        any_has_ret = true;
                        break;
                    }
                }
                if (use_xfer_helper) {
                    // Delegate the shared ~72-insn external dispatch cache (`chainOut`)
                    // tail to the module-shared `$xfer_exit(x, cpu, irqp, jl, code)` helper!
                    e.ptrX();
                    e.get(I.l_npc);
                    e.mem(W.i64_store, 3, 32 * 8);
                    regionExit(e);
                    if (priv_mem32) {
                        e.ptrX();
                        e.ptrCpu();
                        e.ptrIrq();
                        e.op(W.i64_ext_u);
                        e.get(I.l_code);
                        e.k64(32);
                        e.op(W.i64_shl);
                        e.op(W.i64_or);
                        if (e.no_budget) e.k64(0) else e.get(l_jl);
                    } else {
                        e.get(l_x);
                        e.get(l_cpu);
                        e.get(l_irq);
                        if (e.no_budget) e.k64(0) else e.get(l_jl);
                        e.get(I.l_code);
                        e.op(W.i32_wrap);
                    }
                    if (e.tail) {
                        e.op(W.return_call);
                        e.uleb(1 + @as(u64, nc));
                    } else {
                        e.call(1 + @as(u32, nc));
                    }
                } else {
                    e.chainOut(null, !closed, cl_has_ret);
                    e.ptrX();
                    e.get(I.l_npc);
                    e.mem(W.i64_store, 3, 32 * 8);
                    regionExit(e);
                    if (e.no_budget) {
                        e.get(I.l_code);
                    } else {
                        e.get(l_jl);
                        e.k64(8);
                        e.op(W.i64_shl);
                        e.get(I.l_code);
                        e.op(W.i64_or);
                    }
                }
                e.op(W.end);
                I.emitHelpers(e);
                finalizeFnBody(e, fn_start, .{
                    .v2_priv = true,
                    .priv_mem32 = priv_mem32,
                    .kv = kv,
                    .orig_x32 = orig_x32,
                    .orig_cpu32 = orig_cpu32,
                    .orig_irq32 = orig_irq32,
                    .orig_entry = @intCast(orig_entry),
                    .orig_pool_ptr = if (e.pool_ptr != 0) @intCast(e.pool_ptr) else 0xffff,
                    .orig_pc_base = if (e.pc_base_loc != 0) @intCast(e.pc_base_loc) else 0xffff,
                    .pc_base_cross = e.pc_base_cross,
                });
                e.patch(body);
                fn_hint_end[1 + c] = @intCast(e.nhints);
                e.body = 0;
            }
            if (use_xfer_helper) {
                // Emit ONE private module-shared `$xfer_exit(x, cpu, irqp, jl, code) -> i64`
                // helper (Type 1, 5 GPR params, never exposed in `func 0` entry `br_table`).
                var empty_use: Use = .{};
                e.top = 0;
                e.nest = 0;
                e.v2_xfer_mask = 0;
                e.v2_xfer_has_pos = false;
                e.priv_mem32 = priv_mem32;
                if (comptime @hasField(@TypeOf(e.x), "wo_cold")) e.x.wo_cold = .{};
                rg.cur_cl = nc;
                const body = e.reserve();
                const fn_start = e.pos;
                e.body = fn_start;
                e.last_if_nest = 0;
                e.fn_hint_start = @intCast(e.nhints);
                e.use = &empty_use;
                if (comptime @hasField(@TypeOf(e.x), "lm")) {
                    e.x.lm.v2_param_vmask = 0;
                    e.x.lm.v2_force_v128 = 0;
                }
                I.locals(e, true);
                const orig_x32: u16 = if (priv_mem32 and e.hasPtrs()) @intCast(if (@hasDecl(I, "mapLocal")) I.mapLocal(e, I.lX32()) else I.lX32()) else 0xffff;
                const orig_cpu32: u16 = if (priv_mem32 and e.hasPtrs()) @intCast(if (@hasDecl(I, "mapLocal")) I.mapLocal(e, I.lCpu32()) else I.lCpu32()) else 0xffff;
                const orig_irq32: u16 = if (priv_mem32 and e.hasPtrs()) @intCast(if (@hasDecl(I, "mapLocal")) I.mapLocal(e, I.lIrq32()) else I.lIrq32()) else 0xffff;
                const orig_code: u32 = appendI32Local(e, fn_start, 4);
                e.entry32 = orig_code;
                e.pool_ptr = 0;

                if (!e.no_warm) {
                    if (priv_mem32) {
                        e.ptrCpu();
                        e.op(W.i32_eqz);
                    } else {
                        e.get(l_cpu);
                        e.op(W.i64_eqz);
                    }
                    e.hintUnlikely();
                    e.open(W.@"if", W.void_t);
                    e.k64(0);
                    e.op(W.@"return");
                    e.close();
                }
                if (priv_mem32) {
                    if (orig_irq32 != 0xffff) {
                        e.get(l_irq);
                        e.op(W.i32_wrap);
                        e.setRaw(orig_irq32);
                    }
                    e.get(l_irq);
                    e.k64(32);
                    e.op(W.i64_shr_u);
                    e.op(W.i32_wrap);
                    e.setRaw(orig_code);
                } else {
                    if (@hasDecl(I, "initPtrs")) I.initPtrs(e);
                }
                // Fast-path non-chain exits (`code_done_stop`, `code_syscall`, `handBack`)
                // return immediately without loading `x[32]` (`l_npc`).
                e.getRaw(orig_code);
                e.k32(@intCast(code_done));
                e.op(W.i32_sub);
                e.k32(@intCast(code_done_stop - code_done));
                e.op(W.i32_lt_u);
                e.open(W.@"if", W.void_t);
                e.ptrX();
                e.mem(W.i64_load, 3, 32 * 8);
                e.set(I.l_npc);
                e.chainOutImpl(null, !closed, any_has_ret, true);
                e.close();
                if (e.no_budget) {
                    e.getRaw(orig_code);
                    e.op(W.i64_ext_u);
                } else {
                    e.get(l_jl);
                    e.k64(8);
                    e.op(W.i64_shl);
                    e.getRaw(orig_code);
                    e.op(W.i64_ext_u);
                    e.op(W.i64_or);
                }
                e.op(W.end);
                finalizeFnBody(e, fn_start, .{
                    .v2_priv = true,
                    .priv_mem32 = priv_mem32,
                    .kv = 0,
                    .orig_x32 = orig_x32,
                    .orig_cpu32 = orig_cpu32,
                    .orig_irq32 = orig_irq32,
                    .orig_entry = @intCast(orig_code),
                });
                e.patch(body);
                fn_hint_end[1 + nc] = @intCast(e.nhints);
                e.body = 0;
            }
            e.patch(code_sec);
            if (!e.ok) return error.Overflow;
            if (e.n_kb_patch != 0) {
                const kb: i32 = @intCast(growScale(e.pos, n) << chain_grow_shift);
                for (e.kb_patch[0..e.n_kb_patch]) |kp| Emit.patchSleb32(e.buf, kp, kb);
            }
            const moved = e.hintSectionMulti(code_at, fn_hint_end[0 .. 1 + nc + @as(usize, @intFromBool(use_xfer_helper))]);
            e.roSection();
            e.fnSection(rg.block(0), rg, 0);
            var abi_mod_use: Use = .{};
            for (0..nc) |ci| {
                if (comptime @hasField(Use, "read")) abi_mod_use.read |= cl_use[ci].read;
                if (comptime @hasField(Use, "write")) abi_mod_use.write |= cl_use[ci].write;
            }
            e.abiSection(rg.block(0), rg, 0, abi_mod_use, false, 0, 0);
            for (rg.op_patch[0..rg.n]) |*at| {
                if (at.* != 0) at.* += moved;
            }
            return e.pos;
        }

        fn storeVDirtyIn(e: *Emit, vdirty_in: u8) void {
            if (vdirty_in == 0) return;
            if (comptime @hasField(@TypeOf(e.x), "lm")) {
                const locals_a64 = @import("../a64/jit/locals.zig");
                for (0..8) |vn| {
                    if (vdirty_in & (@as(u8, 1) << @intCast(vn)) != 0) {
                        e.ptrX();
                        e.get(locals_a64.vregLoc(@intCast(vn)));
                        e.vop(0x0b); // v128.store
                        e.uleb(3);
                        e.uleb(locals_a64.vOff(@intCast(vn)));
                    }
                }
            }
        }

        /// True iff the current relocatable function (`list` members) emits any
        /// `emitStaleCheck` (`!ro_sealed`) or `emitRasPush` (`BL`/`BLR` to an
        /// external target with a home return site in `rg`) and therefore needs
        /// the prologue-hoisted `e.pool_ptr` local.
        fn needsPoolPtr(e: *const Emit, cpu: *Cpu, rg: *const Region, list: []const u8, has_checked_entry: bool) bool {
            if (!e.relocatable) return false;
            if (!e.ro_sealed and has_checked_entry) return true;
            if (!e.chain) return false;
            for (list) |m| {
                const b = rg.block(m);
                const all = I.ops(cpu, b);
                var u: usize = 0;
                while (u < all.len and I.supported(all[u])) u += 1;
                for (all[0..u]) |o| {
                    const H = @TypeOf(o.h);
                    const is_call = (comptime @hasField(H, "bl") and @hasField(H, "blr")) and
                        ((o.h == .bl and rg.memberAt(o.imm) == null) or o.h == .blr);
                    if (is_call) {
                        if (rg.memberAt(b.endPc())) |ret_m| {
                            if (rg.isHomeMember(ret_m) and rg.block(ret_m).ninsn < 256) return true;
                        }
                    }
                }
            }
            return false;
        }

        /// Push `i32` nonzero iff member `m` is stale (re-decoded op number or
        /// exec-TLB generation mismatch). Under `cap_relocatable`, reads the
        /// precomputed block offset `members[m]` and full 32-bit `member_op[m]`
        /// directly from the prologue-hoisted `e.pool_ptr` local (zero `mul`,
        /// zero `sub`, zero `rg.idx`/`b.op` immediates).
        fn emitStaleCheck(e: *Emit, rg: *Region, m: usize) void {
            const b = rg.block(m);
            const set: u64 = tlb_x_off + 2 * ((b.pc >> 12) % xtlb_sets) * @sizeOf(XTlb) + @offsetOf(XTlb, "gen");
            if (e.relocatable) {
                if (!e.ok) return;
                std.debug.assert(e.pool_ptr != 0);
                if (e.hasPtrs()) {
                    e.getRaw(e.pool_ptr);
                    e.mem(W.i32_load, 2, pool_members_off + @as(u64, m) * 4);
                    e.ptrCpu();
                    e.op(W.i32_add);
                    e.tee(I.lE32());
                    e.mem(W.i32_load, 2, @offsetOf(Block, "op"));
                    e.getRaw(e.pool_ptr);
                    e.mem(W.i32_load, 2, pool_member_op_off + @as(u64, m) * 4);
                    e.op(W.i32_ne);
                    e.get(I.lE32());
                    e.mem(W.i64_load, 3, @offsetOf(Block, "tgen"));
                } else {
                    e.getRaw(e.pool_ptr);
                    e.mem(W.i64_load32_u, 2, pool_members_off + @as(u64, m) * 4);
                    e.get(l_cpu);
                    e.op(W.i64_add);
                    e.tee(I.l_va);
                    e.addr();
                    e.mem(W.i32_load, 2, @offsetOf(Block, "op"));
                    e.getRaw(e.pool_ptr);
                    e.mem(W.i32_load, 2, pool_member_op_off + @as(u64, m) * 4);
                    e.op(W.i32_ne);
                    e.get(I.l_va);
                    e.addr();
                    e.mem(W.i64_load, 3, @offsetOf(Block, "tgen"));
                }
            } else {
                const at = blocks_off + @as(u64, rg.idx[m]) * @sizeOf(Block);
                e.ptrCpu();
                e.mem(W.i32_load, 2, at + @offsetOf(Block, "op"));
                e.op(W.i32_const);
                rg.op_patch[m] = e.reserve();
                if (e.ok) Emit.patchSleb32(e.buf, rg.op_patch[m], @bitCast(b.op));
                e.op(W.i32_ne);
                e.ptrCpu();
                e.mem(W.i64_load, 3, at + @offsetOf(Block, "tgen"));
            }
            e.tee(l_tg);
            if (e.pic_pc) {
                const xoff = tlb_x_off + @offsetOf(XTlb, "gen");
                e.emitXtlbGenPtr(b.pc);
                if (e.hasPtrs()) {
                    e.tee(I.lE32());
                    e.mem(W.i64_load, 3, xoff);
                    e.op(W.i64_ne);
                    e.get(l_tg);
                    e.get(I.lE32());
                    e.mem(W.i64_load, 3, xoff + @sizeOf(XTlb));
                } else {
                    if (e.mem32) e.op(W.i64_ext_u);
                    e.tee(I.l_e);
                    e.addr();
                    e.mem(W.i64_load, 3, xoff);
                    e.op(W.i64_ne);
                    e.get(l_tg);
                    e.get(I.l_e);
                    e.addr();
                    e.mem(W.i64_load, 3, xoff + @sizeOf(XTlb));
                }
            } else {
                e.ptrCpu();
                e.mem(W.i64_load, 3, set);
                e.op(W.i64_ne);
                e.get(l_tg);
                e.ptrCpu();
                e.mem(W.i64_load, 3, set + @sizeOf(XTlb));
            }
            e.op(W.i64_ne);
            e.op(W.i32_and);
            e.op(W.i32_or);
        }

        /// Pre-prologue `checkedEntry` for a single-member v2 cluster with
        /// incoming cross-cluster transfers (`cl_in[c] != 0`): on poll/budget/stale
        /// failure, stores ONLY dirty incoming v128 params (`vdirty_in`) + `x[32]`
        /// and returns immediately without loading or storing cluster registers.
        fn checkedEntryPrePrologue(e: *Emit, rg: *Region, m: usize, vdirty_in: u8) void {
            const b = rg.block(m);
            e.getRaw(e.entry32);
            e.op(W.i32_eqz);
            e.open(W.@"if", W.void_t);

            e.plain_irq_poll = true;
            I.poll(e);
            e.plain_irq_poll = false;
            if (!e.no_budget) {
                e.get(l_jl);
                e.k64(b.ninsn);
                e.op(W.i64_lt_u);
                e.op(W.i32_or);
            }
            e.hintUnlikely();
            e.open(W.@"if", W.void_t);
            e.statInc(Jx.region_stop);
            storeVDirtyIn(e, vdirty_in);
            e.ptrX();
            e.emitPc(b.pc);
            e.mem(W.i64_store, 3, 32 * 8);
            if (e.no_budget) {
                e.k64(code_done_stop);
            } else {
                e.get(l_jl);
                e.k64(8);
                e.op(W.i64_shl);
                e.k64(code_done_stop);
                e.op(W.i64_or);
            }
            e.op(W.@"return");
            e.close();

            if (!e.ro_sealed) {
                emitStaleCheck(e, rg, m);
                e.hintUnlikely();
                e.open(W.@"if", W.void_t);
                e.statInc(Jx.region_stale);
                storeVDirtyIn(e, vdirty_in);
                e.ptrX();
                e.emitPc(b.pc);
                e.mem(W.i64_store, 3, 32 * 8);
                if (e.no_budget) {
                    e.k64(code_done_stop);
                } else {
                    e.get(l_jl);
                    e.k64(8);
                    e.op(W.i64_shl);
                    e.k64(code_done_stop);
                    e.op(W.i64_or);
                }
                e.op(W.@"return");
                e.close();
            }
            if (!e.no_budget) {
                e.get(l_jl);
                e.k64(b.ninsn);
                e.op(W.i64_sub);
                e.set(l_jl);
            }
            e.statInc(Jx.region_hops);
            e.close();
        }

        /// Index of the decoded block at pc t that may join b's region: valid under
        /// the current fill of its page (on b's page: also on b's host page), not
        /// compiled, compilable, not a self-loop (keeps tight `v1 self_loop`s like
        /// DGEMM/SHA-256 standalone for `ivPlan` and `opt_level = "speed"`).
        fn candidate(cpu: *Cpu, b: *const Block, t: u64) ?u32 {
            const set = cpu.blockSet(t);
            for (cpu.blocks()[set..][0..kwemu.block_ways], set..) |*c, i| {
                if (c.pc != t) continue;
                if ((t ^ b.pc) >> 12 == 0) {
                    if (c.tgen != b.tgen or c.host >> 12 != b.host >> 12) continue;
                } else if (!current(cpu, c)) continue;
                if (c.jx.st == never or c.jx.st >= compiled or !I.supported(I.ops(cpu, c)[0]) or selfLoop(cpu, c)) return null;
                return @intCast(i);
            }
            return null;
        }

        /// A block that branches or jumps back to its own start keeps a module of
        /// its own: as a plain wasm loop that loads only its own registers it is
        /// faster than inside a region, and much cheaper to leave and re-enter
        /// (data-TLB misses hand back to `run` every few passes in loops over large
        /// arrays).
        pub fn selfLoop(cpu: *Cpu, b: *const Block) bool {
            return I.selfLoop(I.ops(cpu, b)[b.n - 1], b);
        }

        /// Whether block `b` has a static control-flow edge (or non-RET indirect
        /// jump) connecting it with any live home member of pool entry `i`.
        fn regionConnects(cpu: *Cpu, i: usize, b: *const Block) bool {
            const b_ops = I.ops(cpu, b);
            for (b_ops) |op| {
                if (I.clusterEdges(op, b).all) return true;
            }
            const pe = &pool(cpu)[i];
            for (pe.members[0..pe.memberCount()]) |m| {
                if (m == 0) continue;
                const o = memberBlock(cpu, m);
                if (slotOf(o) != i + 1) continue;
                for (I.ops(cpu, o)) |op| {
                    if (I.clusterEdges(op, o).all) return true;
                    for (I.targets(op, o)) |t| if (t) |pc| {
                        if (pc == b.pc) return true;
                    };
                }
                for (b_ops) |op| {
                    for (I.targets(op, b)) |t| if (t) |pc| {
                        if (pc == o.pc) return true;
                    };
                }
            }
            return false;
        }

        /// Pool entry of an open region of b's page with room for another member
        /// whose live (home) members on that page are on b's host page. Avoids
        /// merging unrelated multi-block regions (which splits hot loops when
        /// the combined region hits `limit` or overflows `buf_size`).
        fn findRegion(cpu: *Cpu, b: *const Block, limit: usize) ?usize {
            const st = &cpu.priv.jit;
            const target_vpn = b.pc >> 12;
            const entries = pool(cpu);
            const nwords = (cpu.priv.lay.npool + 63) / 64;
            for (0..nwords) |w| {
                var bits = st.open_bits[w];
                while (bits != 0) : (bits &= bits - 1) {
                    const i = (w << 6) + @ctz(bits);
                    const e = &entries[i];
                    const pg = e.page;
                    if ((pg & ~page_flags_mask) != target_vpn) continue;
                    const nm = e.memberCount();
                    if (nm >= limit) continue;
                    var live: usize = 0;
                    var same = true;
                    var stale = false;
                    for (e.members[0..nm]) |m| {
                        if (m == 0) continue;
                        const o = memberBlock(cpu, m);
                        stale = stale or o == b;
                        if (slotOf(o) != i + 1) continue;
                        live += 1;
                        if ((o.pc ^ b.pc) >> 12 == 0) same = same and o.host >> 12 == b.host >> 12;
                    }
                    if (!same or live == 0) continue;
                    if (live > 1 and !stale) {
                        if (st.chain) continue;
                        if (!regionConnects(cpu, i, b)) continue;
                    }
                    return i;
                }
            }
            return null;
        }

        /// Whether already-compiled block `c` is a small, RO-sealed pure leaf callee
        /// (no `BL`/`BLR`, `<= max_insns`) eligible to join a caller's region as a
        /// guest member (`CAP_RO_ZERO_SMC` tracks `page_ro_has_guest` & `ro_guest_slots`).
        /// Under KWIR mode (`ir_only` or `cap_ir_wire`), small leaf self-loops
        /// (e.g. inner char loops of `parse_string`/`parse_int`) are allowed so the
        /// entire leaf helper stays inside the caller's v2 region.
        fn isRoLeafCallee(cpu: *Cpu, c: *const Block, max_insns: u8) bool {
            const kwir_mode = ir_only or (cpu.priv.jit.caps & cap_ir_wire != 0);
            if (c.jx.st < compiled or isNoInlineBlock(cpu, c) or c.ninsn == 0 or c.ninsn > max_insns) return false;
            if (c.op == kwemu.op_gone or !cpu.isBlockRoSealed(c)) return false;
            const all = I.ops(cpu, c);
            if (all.len == 0 or !I.supported(all[0])) return false;
            if (!kwir_mode and I.selfLoop(all[all.len - 1], c)) return false;
            const H = @TypeOf(all[0].h);
            for (all) |o| {
                if (!I.supported(o)) return false;
                if (comptime @hasField(H, "bl") and @hasField(H, "blr")) {
                    if (o.h == .bl or o.h == .blr) return false;
                }
            }
            return true;
        }

        /// Whether already-compiled block `c` is a small, non-recursive RO-sealed
        /// level-1 callee (`<= ro_mid_max_insns`) that may call at most one small
        /// RO-sealed level-2 leaf callee (`<= ro_leaf2_max_insns`) via direct `BL`.
        fn isRoMidCallee(cpu: *Cpu, b: *const Block, c: *const Block, rg: *const Region) bool {
            if (c.jx.st < compiled or isNoInlineBlock(cpu, c) or c.ninsn == 0 or c.ninsn > ro_mid_max_insns) return false;
            if (c.op == kwemu.op_gone or !cpu.isBlockRoSealed(c)) return false;
            const all = I.ops(cpu, c);
            if (all.len == 0 or !I.supported(all[0])) return false;
            if (I.selfLoop(all[all.len - 1], c)) return false;
            const H = @TypeOf(all[0].h);
            var n_bl: u8 = 0;
            for (all) |o| {
                if (!I.supported(o)) return false;
                if (comptime @hasField(H, "bl") and @hasField(H, "blr")) {
                    if (o.h == .blr) return false;
                    if (o.h == .bl) {
                        n_bl += 1;
                        if (n_bl > 1) return false;
                        // Reject direct or region-level recursion.
                        if (o.imm == c.pc or rg.memberAt(o.imm) != null) return false;
                        // Require the nested BL target to already be a valid small RO leaf!
                        if (guestCalleeCandidate(cpu, b, o.imm, rg, false, ro_leaf2_max_insns) == null) return false;
                    }
                }
            }
            return n_bl == 0 or c.ninsn <= ro_mid_max_insns;
        }

        /// Already-compiled small RO callee at pc `t` that may join RO-sealed
        /// block `b`'s region as a guest member.
        fn guestCalleeCandidate(cpu: *Cpu, b: *const Block, t: u64, rg: *const Region, allow_mid: bool, max_leaf_insns: u8) ?u32 {
            const set = cpu.blockSet(t);
            for (cpu.blocks()[set..][0..kwemu.block_ways], set..) |*c, i| {
                if (c.pc != t) continue;
                if ((t ^ b.pc) >> 12 == 0) {
                    if (c.tgen != b.tgen or c.host >> 12 != b.host >> 12) continue;
                } else if (!current(cpu, c)) continue;
                if (isRoLeafCallee(cpu, c, max_leaf_insns)) return @intCast(i);
                if (allow_mid and isRoMidCallee(cpu, b, c, rg)) return @intCast(i);
                return null;
            }
            return null;
        }

        fn regionInsns(rg: *const Region) u32 {
            var total: u32 = 0;
            for (0..rg.n) |m| total +|= rg.block(m).ninsn;
            return total;
        }

        /// Profile-guided trace expansion from `rg.idx[start_q..rg.n)`, bounded
        /// by both `limit` members and `max_insns` total guest instructions:
        /// - Prioritizes hot edges (`>= 5%` with `>= 8` samples, and unconditional
        ///   edges) into the region FIRST in descending probability order;
        /// - Excludes strongly cold edges (`< 2%` with `>= 8` samples, score 0) so
        ///   rare error/slow blocks stay as compact side exits and never bloat the
        ///   32 KiB emit budget or evict hot loops;
        /// - Under `CAP_RO_ZERO_SMC` (non-FastJIT), pulls already-compiled small
        ///   RO direct `BL` callees up to 2 levels deep (caller -> mid <= 28 insns
        ///   -> leaf <= 16 insns + small continuation) as guest members, strictly
        ///   bounded by `max_guest_callees` and `max_guest_insns` so `BL` + `RET`
        ///   lowers to zero-spill intra-cluster jumps without regalloc spill blowup;
        /// - Expands unprofiled (`< 8` samples) / lukewarm (`2%..5%`) edges only
        ///   after hot edges are exhausted (preserving eager-test compatibility).
        fn expandRegion(cpu: *Cpu, b: *const Block, rg: *Region, limit: usize, start_q: usize, max_insns: u32) void {
            const st = &cpu.priv.jit;
            const prof = &st.branch_prof;
            const det_reloc = (st.caps & cap_relocatable != 0);
            const kwir_mode = ir_only or (st.caps & cap_ir_wire != 0);
            const ro_guest_ok = (st.caps & cap_ro_zero_smc != 0) and (st.caps & cap_fast_jit == 0) and cpu.isBlockRoSealed(b);
            const eff_max_guest_callees: usize = if (kwir_mode) 12 else max_guest_callees;
            const eff_max_guest_insns: u16 = if (kwir_mode) 160 else max_guest_insns;
            const cand_cap = 64;
            var c_idx: [cand_cap]u32 = undefined;
            var c_score: [cand_cap]u8 = undefined;
            var c_guest: [cand_cap]bool = undefined;
            var c_depth: [cand_cap]u8 = undefined;
            var c_n: usize = 0;
            var rg_depth: [max_members]u8 = @splat(0);
            var guests_added: usize = 0;
            var guest_insns: u16 = 0;
            var total_insns: u32 = 0;
            for (0..rg.n) |mi| {
                const mb = rg.block(mi);
                total_insns +|= mb.ninsn;
                if (mb.jx.st >= compiled) {
                    rg_depth[mi] = 1;
                    guests_added += 1;
                    guest_insns +|= mb.ninsn;
                }
            }
            var scanned: usize = start_q;
            while (rg.n < limit and total_insns < max_insns) {
                while (scanned < rg.n) : (scanned += 1) {
                    const m = rg.block(scanned);
                    const m_depth = rg_depth[scanned];
                    const m_is_home = m.jx.st < compiled and m_depth == 0;
                    for (I.ops(cpu, m), 0..) |o, k| {
                        const is_direct_bl = comptime @hasField(@TypeOf(o.h), "bl");
                        const op_is_bl = is_direct_bl and o.h == .bl;
                        for (I.targets(o, m), 0..) |t_opt, ti| {
                            const pc = t_opt orelse continue;
                            var sc = edgeScore(prof, m, o, k, ti);
                            if (sc == 0) continue; // Hot-cold split: exclude < 2% cold edge
                            var is_guest = false;
                            var g_depth: u8 = 0;
                            const ci = candidate(cpu, b, pc) orelse blk_g: {
                                if (ro_guest_ok and guests_added < eff_max_guest_callees and guest_insns < eff_max_guest_insns) {
                                    if (m_is_home and op_is_bl and ti == 0) {
                                        if (guestCalleeCandidate(cpu, b, pc, rg, true, ro_leaf_max_insns)) |gi| {
                                            if (guest_insns +| cpu.blocks()[gi].ninsn <= eff_max_guest_insns) {
                                                is_guest = true;
                                                g_depth = 1;
                                                sc = 160; // Below unconditional/hot home edges, above lukewarm/unprofiled
                                                break :blk_g gi;
                                            }
                                        }
                                    } else if (kwir_mode and !op_is_bl and m_depth == 1) {
                                        // Follow internal blocks of an inlined leaf callee (e.g.
                                        // `parse_string` -> `ps_lp` self-loop -> `ps_done` RET)
                                        // even if those blocks already compiled standalone!
                                        if (guestCalleeCandidate(cpu, b, pc, rg, false, ro_leaf_max_insns)) |gi| {
                                            if (guest_insns +| cpu.blocks()[gi].ninsn <= eff_max_guest_insns) {
                                                is_guest = true;
                                                g_depth = 1;
                                                sc = 165;
                                                break :blk_g gi;
                                            }
                                        }
                                    } else if (m_depth == 1 and op_is_bl and (ti == 0 or ti == 1)) {
                                        // Level-2 non-recursive leaf callee (ti == 0) OR small
                                        // post-BL continuation block inside the level-1 callee (ti == 1).
                                        if (guestCalleeCandidate(cpu, b, pc, rg, false, ro_leaf2_max_insns)) |gi| {
                                            if (guest_insns +| cpu.blocks()[gi].ninsn <= eff_max_guest_insns) {
                                                is_guest = true;
                                                g_depth = 2;
                                                sc = 155;
                                                break :blk_g gi;
                                            }
                                        }
                                    }
                                }
                                continue;
                            };
                            var in_rg = false;
                            for (rg.idx[0..rg.n]) |x| {
                                if (x == ci) {
                                    in_rg = true;
                                    break;
                                }
                            }
                            if (in_rg) continue;
                            var found = false;
                            for (0..c_n) |fi| {
                                if (c_idx[fi] == ci) {
                                    if (sc > c_score[fi]) c_score[fi] = sc;
                                    if (!is_guest) {
                                        c_guest[fi] = false;
                                        c_depth[fi] = 0;
                                    } else if (g_depth < c_depth[fi]) {
                                        c_depth[fi] = g_depth;
                                    }
                                    found = true;
                                    break;
                                }
                            }
                            if (!found and c_n < cand_cap) {
                                c_idx[c_n] = ci;
                                c_score[c_n] = sc;
                                c_guest[c_n] = is_guest;
                                c_depth[c_n] = g_depth;
                                c_n += 1;
                            }
                        }
                    }
                }
                var best: ?usize = null;
                var best_sc: u8 = 0;
                var best_pc: u64 = std.math.maxInt(u64);
                for (0..c_n) |fi| {
                    const c_blk = &cpu.blocks()[c_idx[fi]];
                    const c_ni: u32 = c_blk.ninsn;
                    if (total_insns +| c_ni > max_insns) continue;
                    if (c_guest[fi]) {
                        if (guests_added >= eff_max_guest_callees) continue;
                        if (guest_insns +| c_ni > eff_max_guest_insns) continue;
                    }
                    if (c_score[fi] > best_sc or (det_reloc and c_score[fi] == best_sc and c_blk.pc < best_pc)) {
                        best_sc = c_score[fi];
                        best_pc = c_blk.pc;
                        best = fi;
                    }
                }
                const pick = best orelse break;
                const ci = c_idx[pick];
                const is_g = c_guest[pick];
                const gd = c_depth[pick];
                var j = pick;
                while (j + 1 < c_n) : (j += 1) {
                    c_idx[j] = c_idx[j + 1];
                    c_score[j] = c_score[j + 1];
                    c_guest[j] = c_guest[j + 1];
                    c_depth[j] = c_depth[j + 1];
                }
                c_n -= 1;
                const c_ni: u32 = cpu.blocks()[ci].ninsn;
                if (is_g) {
                    guests_added += 1;
                    guest_insns +|= @intCast(c_ni);
                }
                const slot_m = rg.n;
                addMember(rg, ci);
                if (rg.n > slot_m) {
                    rg_depth[slot_m] = gd;
                    total_insns +|= c_ni;
                }
            }
        }

        /// Collect the region for b using profile-guided trace formation,
        /// hot-cold splitting, and size-budgeted small-function batching:
        /// - A large hot function (`>= batch_small_insns_max` guest insns) compiles
        ///   standalone without pulling unrelated sibling functions via `pageWarm`.
        /// - Smaller functions batch warm same-page sibling functions into one
        ///   multi-function Wasm module up to `batch_small_insns_max` insns
        ///   (or `region_expand_insns_max` for indirect-BR switch/VM dispatchers).
        fn gatherRegion(cpu: *Cpu, b: *Block, rg: *Region) void {
            const st = &cpu.priv.jit;
            const limit = @min(st.region_max, max_members);
            rg.idx[0] = blockIndex(cpu, b);
            rg.n = 1;
            if (limit <= 1 or selfLoop(cpu, b)) return;
            if ((ir_only or (st.caps & cap_ir_wire != 0)) and core.smp and (st.caps & cap_up == 0) and !cpu.isBlockRoSealed(b)) return;
            if (st.caps & cap_no_grow == 0) {
                if (findRegion(cpu, b, limit)) |i| {
                    const pe = &pool(cpu)[i];
                    for (pe.members[0..pe.memberCount()]) |m| {
                        if (m != 0 and usable(cpu, memberBlock(cpu, m))) addMember(rg, memberIdx(m));
                    }
                    freeSlot(cpu, i, .grow);
                    st.grows += 1;
                }
            }
            expandRegion(cpu, b, rg, limit, 0, region_expand_insns_max);
            const has_br = (st.caps & cap_fast_jit == 0) and regionHasIndirectBr(cpu, rg);
            const warm_budget: u32 = if (has_br) region_expand_insns_max else batch_small_insns_max;
            if (rg.n < limit and regionInsns(rg) < warm_budget) {
                const q_warm = rg.n;
                pageWarm(cpu, b, rg, limit, warm_budget);
                if (rg.n > q_warm and rg.n < limit) {
                    expandRegion(cpu, b, rg, limit, q_warm, warm_budget);
                }
            }
        }

        /// True if block `blk` ends in a non-RET indirect `BR` (switch table or
        /// bytecode/threaded-interpreter dispatcher).
        fn blockHasIndirectBr(cpu: *Cpu, blk: *const Block) bool {
            const all = I.ops(cpu, blk);
            return all.len > 0 and I.clusterEdges(all[all.len - 1], blk).all;
        }

        /// True if any member currently in `rg` contains a non-RET indirect `BR`
        /// (switch table or bytecode/threaded-interpreter dispatcher).
        fn regionHasIndirectBr(cpu: *Cpu, rg: *const Region) bool {
            for (0..rg.n) |m| {
                if (blockHasIndirectBr(cpu, rg.block(m))) return true;
            }
            return false;
        }

        /// True if block `c` ends in a non-RET indirect `BR` or has a static
        /// target pointing to a member of `rg` (typical switch/VM case handler).
        fn isSwitchHandlerFor(cpu: *Cpu, c: *const Block, rg: *const Region) bool {
            const all = I.ops(cpu, c);
            if (all.len == 0) return false;
            if (I.clusterEdges(all[all.len - 1], c).all) return true;
            for (all) |o| {
                for (I.targets(o, c)) |t_opt| {
                    if (t_opt) |tpc| if (rg.memberAt(tpc) != null) return true;
                }
            }
            return false;
        }

        /// Batch warm blocks of `b`'s page (and, when `rg` contains an indirect
        /// `BR` switch/VM dispatcher, confirmed warm uncompiled switch handlers
        /// on `b`'s page and adjacent pages `±4 KiB`) strictly up to `max_insns`
        /// total guest instructions (`max(sum(f.size))`). Uses coarse heat
        /// buckets with deterministic ascending-PC tie-breaking so minor
        /// run-to-run heat jitter does not shuffle batch membership.
        fn pageWarm(cpu: *Cpu, b: *const Block, rg: *Region, limit: usize, max_insns: u32) void {
            const st = &cpu.priv.jit;
            var cur_insns = regionInsns(rg);
            if (cur_insns >= max_insns) return;
            const batch_v2 = (st.caps & (cap_v2 | cap_chain) == (cap_v2 | cap_chain)) and (st.caps & cap_fast_jit == 0);
            const min = if (batch_v2) (st.threshold >> 6) else (st.threshold >> warm_shift);
            const has_br = (st.caps & cap_fast_jit == 0) and regionHasIndirectBr(cpu, rg);
            const br_min = @max(@as(u32, 1), st.threshold >> 5);
            const base = b.pc & ~@as(u64, 0xfff);
            // Coarse 4-level heat buckets keep relative priority stable across runs
            // while still preferring genuinely hotter blocks over barely-warm ones.
            const bucket_shift: u5 = if (st.threshold >= 16)
                @intCast(@min(@as(u6, 31), (31 - @as(u6, @clz(st.threshold))) -| 2))
            else
                0;

            const cap = max_members;
            var w_idx: [cap]u32 = undefined;
            var w_score: [cap]u32 = undefined;
            var w_n: usize = 0;
            const slots_left = limit -| rg.n;
            if (slots_left == 0) return;
            const want = @min(slots_left, cap);

            const consider = struct {
                fn add(rg_: *const Region, wi: *[cap]u32, ws: *[cap]u32, wn: *usize, want_: usize, idx: u32, sc: u32) void {
                    for (rg_.idx[0..rg_.n]) |x| if (x == idx) return;
                    for (wi[0..wn.*]) |x| if (x == idx) return;
                    if (wn.* < want_) {
                        var pos = wn.*;
                        while (pos > 0 and ws[pos - 1] < sc) : (pos -= 1) {
                            wi[pos] = wi[pos - 1];
                            ws[pos] = ws[pos - 1];
                        }
                        wi[pos] = idx;
                        ws[pos] = sc;
                        wn.* += 1;
                    } else if (sc > ws[want_ - 1]) {
                        var pos = want_ - 1;
                        while (pos > 0 and ws[pos - 1] < sc) : (pos -= 1) {
                            wi[pos] = wi[pos - 1];
                            ws[pos] = ws[pos - 1];
                        }
                        wi[pos] = idx;
                        ws[pos] = sc;
                    }
                }
            }.add;

            // Scan b's own page, plus ±4 KiB pages when `rg` has an indirect BR.
            const pages = if (has_br)
                [_]?u64{ base, if (base >= 4096) base - 4096 else null, base +% 4096 }
            else
                [_]?u64{ base, null, null };

            for (pages, 0..) |pg_opt, pi| {
                const pg = pg_opt orelse continue;
                // Only probe 64-byte cache lines recorded as occupied in `tlb_x`
                // (`@ctz` visits lines in strictly ascending PC order, 100% identical
                // priority & tie-breaking while skipping empty lines!).
                var occ = cpu.execOccMask(pg);
                while (occ != 0) : (occ &= occ - 1) {
                    const bit_idx: u6 = @intCast(@ctz(occ));
                    const start_off: u64 = if (bit_idx < 62)
                        @as(u64, bit_idx - 2) << 6
                    else if (bit_idx == 62)
                        60 << 6
                    else
                        62 << 6;
                    const span: u64 = if (bit_idx < 62) 64 else 128;
                    var pc = pg + start_off;
                    const end = pc + span;
                    while (pc < end) : (pc += 4) {
                        const ci = candidate(cpu, b, pc) orelse continue;
                        const c = &cpu.blocks()[ci];
                        if (cur_insns +| c.ninsn > max_insns) continue;
                        const h = heatOf(cpu, c);
                        const hb = if (bucket_shift > 0) (h >> bucket_shift) else h;
                        if (pi == 0 and h >= min) {
                            const boost: u32 = if (has_br and isSwitchHandlerFor(cpu, c, rg)) 4 else 0;
                            consider(rg, &w_idx, &w_score, &w_n, want, ci, hb +| boost);
                        } else if (has_br and h >= br_min and isSwitchHandlerFor(cpu, c, rg)) {
                            consider(rg, &w_idx, &w_score, &w_n, want, ci, hb +| 4);
                        }
                    }
                }
            }
            for (w_idx[0..w_n]) |ci| {
                if (rg.n >= limit) break;
                const ni: u32 = cpu.blocks()[ci].ninsn;
                if (cur_insns +| ni > max_insns) continue;
                const prev_n = rg.n;
                addMember(rg, ci);
                if (rg.n > prev_n) cur_insns +|= ni;
            }
        }

        /// Reorder `rg.idx[0..rg.n]` canonically: first sort by ascending guest
        /// `pc` (so any permutation of the same member set produces an identical
        /// root & tie-break order), then apply reverse post-order (RPO) over
        /// static edges so non-back-edges go forward (`pos_t > pos_cur` -> direct
        /// structured `br`) and fall-through successors land immediately after
        /// their predecessor (`pos + 1` -> zero-instruction fall-through).
        fn orderRegionRpo(cpu: *Cpu, rg: *Region) void {
            const n = rg.n;
            if (n < 2) return;
            // Canonicalize input member order by ascending guest PC so module
            // layout is independent of discovery/heat/eviction ordering.
            var si_idx: usize = 1;
            while (si_idx < n) : (si_idx += 1) {
                const key_idx = rg.idx[si_idx];
                const key_pc = cpu.blocks()[key_idx].pc;
                var sj = si_idx;
                while (sj > 0 and cpu.blocks()[rg.idx[sj - 1]].pc > key_pc) : (sj -= 1) {
                    rg.idx[sj] = rg.idx[sj - 1];
                }
                rg.idx[sj] = key_idx;
            }
            var edges: [max_members][8]u8 = undefined;
            var n_ed: [max_members]u8 = @splat(0);
            var in_deg: [max_members]u8 = @splat(0);
            const prof = &cpu.priv.jit.branch_prof;
            for (0..n) |m| {
                const blk = rg.block(m);
                const all = I.ops(cpu, blk);
                var u: usize = 0;
                while (u < all.len and I.supported(all[u])) u += 1;
                var seen: u32 = @as(u32, 1) << @intCast(m);
                var fall_m: ?u8 = null;
                var fall_sc: u8 = 0;
                for (all[0..u], 0..) |o, k| {
                    const bk = condBranchKind(o);
                    const is_bl_call = (comptime @hasField(@TypeOf(o.h), "bl")) and o.h == .bl;
                    const ts = I.targets(o, blk);
                    for (ts, 0..) |t_opt, ti| {
                        const pc = t_opt orelse continue;
                        const t = rg.memberAt(pc) orelse continue;
                        const tb = @as(u32, 1) << @intCast(t);
                        if (seen & tb != 0) continue;
                        seen |= tb;
                        in_deg[t] +|= 1;
                        // Place the hottest terminator successor last in DFS so
                        // it lands at `pos + 1` (zero-instruction fall-through in
                        // `branch.zig` & `lower.zig`); default to `blk.end_pc`.
                        // For `BL`, lay out `caller -> callee -> ret_site` so
                        // both the call and leaf `RET` become forward branches.
                        const is_term_edge = bk == .term;
                        const is_static_fall = ti == 1 and pc == blk.endPc();
                        if (is_bl_call) {
                            if (ti == 0) {
                                if (fall_m) |prev_f| {
                                    if (n_ed[m] < 7) {
                                        edges[m][n_ed[m]] = prev_f;
                                        n_ed[m] += 1;
                                    }
                                }
                                fall_m = @intCast(t);
                                fall_sc = 255;
                            } else if (fall_m == null) {
                                fall_m = @intCast(t);
                                fall_sc = 255;
                            } else if (n_ed[m] < 7) {
                                edges[m][n_ed[m]] = @intCast(t);
                                n_ed[m] += 1;
                            }
                        } else if (is_term_edge) {
                            const sc = edgeScore(prof, blk, o, k, ti);
                            // Only override static `blk.end_pc` fall-through when taken
                            // is decisively hotter (>= 67%, >= 2:1 bias), keeping
                            // natural fall-through layout on near-50/50 branches.
                            const prefer = if (fall_m == null)
                                true
                            else if (is_static_fall)
                                !(fall_sc >= 170 and fall_sc > sc)
                            else
                                (sc >= 170 and sc > fall_sc);
                            if (prefer) {
                                if (fall_m) |prev_f| {
                                    if (n_ed[m] < 7) {
                                        edges[m][n_ed[m]] = prev_f;
                                        n_ed[m] += 1;
                                    }
                                }
                                fall_m = @intCast(t);
                                fall_sc = sc;
                            } else if (n_ed[m] < 7) {
                                edges[m][n_ed[m]] = @intCast(t);
                                n_ed[m] += 1;
                            }
                        } else if (is_static_fall) {
                            fall_m = @intCast(t);
                            fall_sc = 255;
                        } else if (n_ed[m] < 7) {
                            edges[m][n_ed[m]] = @intCast(t);
                            n_ed[m] += 1;
                        }
                    }
                }
                if (fall_m) |fm| {
                    edges[m][n_ed[m]] = fm;
                    n_ed[m] += 1;
                }
            }
            var visited: u32 = 0;
            var post: [max_members]u8 = undefined;
            var n_post: usize = 0;
            var stack_m: [max_members]u8 = undefined;
            var stack_i: [max_members]u8 = undefined;
            const dfs = struct {
                fn run(start: usize, vis: *u32, ed: *const [max_members][8]u8, ned: *const [max_members]u8, po: *[max_members]u8, npo: *usize, sm: *[max_members]u8, si: *[max_members]u8) void {
                    const sb = @as(u32, 1) << @intCast(start);
                    if (vis.* & sb != 0) return;
                    vis.* |= sb;
                    var sp: usize = 1;
                    sm[0] = @intCast(start);
                    si[0] = 0;
                    while (sp > 0) {
                        const cur = sm[sp - 1];
                        const ei = si[sp - 1];
                        if (ei < ned[cur]) {
                            si[sp - 1] = ei + 1;
                            const nxt = ed[cur][ei];
                            const nb = @as(u32, 1) << @intCast(nxt);
                            if (vis.* & nb == 0) {
                                vis.* |= nb;
                                sm[sp] = nxt;
                                si[sp] = 0;
                                sp += 1;
                            }
                        } else {
                            po[npo.*] = cur;
                            npo.* += 1;
                            sp -= 1;
                        }
                    }
                }
            };
            if (in_deg[0] == 0) dfs.run(0, &visited, &edges, &n_ed, &post, &n_post, &stack_m, &stack_i);
            for (1..n) |m| {
                if (in_deg[m] == 0) dfs.run(m, &visited, &edges, &n_ed, &post, &n_post, &stack_m, &stack_i);
            }
            for (0..n) |m| {
                dfs.run(m, &visited, &edges, &n_ed, &post, &n_post, &stack_m, &stack_i);
            }
            var new_idx: [max_members]u32 = undefined;
            for (0..n) |i| new_idx[i] = rg.idx[post[n - 1 - i]];
            for (0..n) |i| rg.idx[i] = new_idx[i];
        }

        /// OR the register usage of members 1.. into `use` (member 0 is the block
        /// emitModule was called for).
        fn regionUse(cpu: *Cpu, rg: *const Region, use: *Use) void {
            for (1..rg.n) |m| {
                const all = I.ops(cpu, rg.block(m));
                var u: usize = 0;
                while (u < all.len and I.supported(all[u])) u += 1;
                use.add(I.blockUse(all[0..u]));
            }
        }

        /// True iff op `o` at index `ki` in `all` is a synthetic `.goto` appended
        /// right after `SVC #0` (which emits no code or branch).
        inline fn isSyntheticSvcGoto(all: anytype, ki: usize) bool {
            if (ki == 0) return false;
            const o = all[ki];
            if (comptime @hasDecl(I, "isSvcOp") and @hasField(@TypeOf(o.h), "goto")) {
                return o.h == .goto and I.isSvcOp(all[ki - 1]);
            }
            return false;
        }

        /// Whether any member in `list` can branch backwards to an earlier member
        /// of the same cluster (targeting `rg.top` via `toMember`). When false,
        /// the cluster is a pure DAG: no dispatch `loop` is needed and every
        /// `checkedEntry` executes at most once (making `l_g` unnecessary).
        fn clusterHasBackEdge(e: *Emit, cpu: *Cpu, rg: *const Region, list: []const u8, v2: bool) bool {
            for (list, 0..) |m, pi| {
                const b = rg.block(m);
                const all = I.ops(cpu, b);
                var u: usize = 0;
                while (u < all.len and I.supported(all[u])) u += 1;
                var pc = b.pc;
                for (all[0..u], 0..) |o, ki| {
                    if (isSyntheticSvcGoto(all, ki)) {
                        pc = I.nextPc(o, pc);
                        continue;
                    }
                    if (I.indirect(o) or I.clusterEdges(o, b).all) {
                        const is_ret30 = (comptime @hasDecl(I, "branch") and @hasDecl(I.branch, "isRetX30")) and I.branch.isRetX30(o);
                        if (is_ret30) {
                            for (list[0..pi]) |earlier| {
                                const is_rs = if (comptime @hasDecl(I, "branch") and @hasDecl(I.branch, "isCallReturnSite"))
                                    I.branch.isCallReturnSite(rg.block(earlier))
                                else
                                    true;
                                if (is_rs) return true;
                            }
                        } else if (pi > 0) {
                            return true;
                        }
                    }
                    const dt = if (@hasDecl(I, "directTargets")) I.directTargets(o, b) else I.targets(o, b);
                    for (dt) |t_opt| if (t_opt) |tpc| {
                        if (rg.memberAt(tpc)) |t| {
                            if (v2 and rg.cl[t] != rg.cl[m]) continue;
                            const pt: usize = if (v2) rg.pos[t] else t;
                            if (pt < pi) return true;
                        }
                    };
                    // A generic interpreter call's side-exit (`regionSide(rg, pc +% 4)`) may target an earlier member.
                    const is_gen = if (@hasDecl(I, "isGenericFallback")) I.isGenericFallback(e, o) else true;
                    if (is_gen) {
                        if (rg.memberAt(pc +% 4)) |t| {
                            if (!v2 or rg.cl[t] == rg.cl[m]) {
                                const pt: usize = if (v2) rg.pos[t] else t;
                                if (pt < pi) return true;
                            }
                        }
                    }
                    pc = I.nextPc(o, pc);
                }
            }
            return false;
        }

        /// True iff member `m` actually emits a live intra-member back-edge
        /// (`br` targeting `rg.self`). Only then does `emitMember` open a Wasm
        /// `loop`; acyclic members emit flat code with zero phantom `loop`s.
        fn memberHasSelfBackEdge(e: *Emit, cpu: *Cpu, rg: *const Region, m: usize) bool {
            const b = rg.block(m);
            const all = I.ops(cpu, b);
            var u: usize = 0;
            while (u < all.len and I.supported(all[u])) u += 1;
            if (u == all.len and u > 0 and I.selfLoop(all[u - 1], b)) return true;
            var pc = b.pc;
            for (all[0..u], 0..) |o, ki| {
                if (isSyntheticSvcGoto(all, ki)) {
                    pc = I.nextPc(o, pc);
                    continue;
                }
                if (I.indirect(o) or I.clusterEdges(o, b).all) {
                    const is_ret30 = (comptime @hasDecl(I, "branch") and @hasDecl(I.branch, "isRetX30")) and I.branch.isRetX30(o);
                    if (is_ret30) {
                        if (rg.ret_block == 0) {
                            const is_rs = if (comptime @hasDecl(I, "branch") and @hasDecl(I.branch, "isCallReturnSite"))
                                I.branch.isCallReturnSite(b)
                            else
                                true;
                            if (is_rs) return true;
                        }
                    } else if (rg.br_block == 0) {
                        return true;
                    }
                }
                const dt = if (@hasDecl(I, "directTargets")) I.directTargets(o, b) else I.targets(o, b);
                for (dt) |t_opt| if (t_opt) |tpc| {
                    if (tpc == b.pc) return true;
                };
                if (pc +% 4 == b.pc) {
                    const is_gen = if (@hasDecl(I, "isGenericFallback")) I.isGenericFallback(e, o) else true;
                    if (is_gen) return true;
                }
                pc = I.nextPc(o, pc);
            }
            return false;
        }

        /// The body of a region (inside the exit block): dispatch to the entered
        /// member, then every member, each after its checked entry. The `br_table`
        /// targets are, in order, checked entry 0, member 0, checked entry 1, ...:
        /// a checked entry falls through into its member, and a member never falls
        /// through (every path of it ends in a branch).
        fn emitMembers(e: *Emit, cpu: *Cpu, rg: *Region) void {
            if (comptime ir_only) unreachable;
            var all: [max_members]u8 = undefined;
            for (0..rg.n) |m| all[m] = @intCast(m);
            const has_back = clusterHasBackEdge(e, cpu, rg, all[0..rg.n], false);
            // l_g = 1 << m (entered member is checked), entry32 = 2 * m + 1 (native i32).
            // `emitMember` sets l_cur before any checkedEntry or exit can run.
            e.ptrCpu();
            if (e.entry32 != 0) {
                e.mem(W.i32_load, 2, jit_off + @offsetOf(State, "cur_entry"));
                if (!e.ro_sealed and has_back) {
                    e.teeRaw(e.entry32);
                    e.op(W.i64_ext_u);
                    e.set(l_tg);
                    e.k64(1);
                    e.get(l_tg);
                    e.op(W.i64_shl);
                    e.set(l_g); // the entered member is checked (run looked it up)
                    e.getRaw(e.entry32);
                }
                e.k32(1);
                e.op(W.i32_shl);
                e.k32(1);
                e.op(W.i32_or);
                e.setRaw(e.entry32);
            } else {
                e.mem(W.i64_load32_u, 2, jit_off + @offsetOf(State, "cur_entry"));
                if (!e.ro_sealed and has_back) {
                    e.tee(l_next);
                    e.k64(1);
                    e.get(l_next);
                    e.op(W.i64_shl);
                    e.set(l_g);
                }
                e.k64(1);
                e.op(W.i64_shl);
                e.k64(1);
                e.op(W.i64_or);
                e.set(l_next);
            }
            emitMembersOf(e, cpu, rg, all[0..rg.n], has_back, false);
        }

        /// Number of members in `list` whose full-block terminator is a non-RET
        /// indirect branch (`clusterEdges.all`, i.e. switch/threaded-VM `BR`).
        fn countNonRetIndirect(cpu: *Cpu, rg: *const Region, list: []const u8) usize {
            var cnt: usize = 0;
            for (list) |m| {
                const b = rg.block(m);
                const all = I.ops(cpu, b);
                var u: usize = 0;
                while (u < all.len and I.supported(all[u])) u += 1;
                if (u == all.len and u > 0 and I.clusterEdges(all[u - 1], b).all) cnt += 1;
            }
            return cnt;
        }

        /// Number of members in `list` whose full-block terminator is `RET X30`.
        fn countRetX30(cpu: *Cpu, rg: *const Region, list: []const u8) usize {
            if (comptime !(@hasDecl(I, "branch") and @hasDecl(I.branch, "isRetX30"))) return 0;
            var cnt: usize = 0;
            for (list) |m| {
                const b = rg.block(m);
                const all = I.ops(cpu, b);
                var u: usize = 0;
                while (u < all.len and I.supported(all[u])) u += 1;
                if (u == all.len and u > 0 and I.branch.isRetX30(all[u - 1])) cnt += 1;
            }
            return cnt;
        }

        const PollPlan = struct {
            skip: [max_members]bool = @splat(false),
            back_target: [max_members]bool = @splat(false),
        };

        /// Compute which forward-only, non-looping members in `list` may safely
        /// skip redundant `I.poll(e)` inside `checkedEntry` while still polling
        /// strictly at least once every `<= 48` instructions (`< 64` ABI limit),
        /// on every loop back-edge, on every indirect branch target, and on every
        /// cross-cluster / region entry. Also computes `back_target[pi]` so
        /// non-backedge members inside cyclic clusters can use plain `i32.load`
        /// instead of `i32.atomic.load` (`LDAR`).
        fn computeSkipPoll(e: *Emit, cpu: *Cpu, rg: *const Region, list: []const u8) PollPlan {
            var res: PollPlan = .{};
            if (list.len < 2) return res;
            var has_non_fwd: [max_members]bool = @splat(false);
            var fwd_pred_mask: [max_members]u32 = @splat(0);
            has_non_fwd[0] = true;

            // Mark members targeted from another cluster in v2, or by any indirect branch.
            var any_nonret_ind = false;
            var any_ret_ind = false;
            for (0..rg.n) |m| {
                const b = rg.block(m);
                const all = I.ops(cpu, b);
                var u: usize = 0;
                while (u < all.len and I.supported(all[u])) u += 1;
                const in_list = !e.v2 or rg.cl[m] == rg.cur_cl;
                var pc = b.pc;
                for (all[0..u], 0..) |o, ki| {
                    if (isSyntheticSvcGoto(all, ki)) {
                        pc = I.nextPc(o, pc);
                        continue;
                    }
                    if (I.clusterEdges(o, b).all) {
                        any_nonret_ind = true;
                    } else if (I.indirect(o)) {
                        const is_r = (comptime @hasDecl(I, "branch") and @hasDecl(I.branch, "isRetX30")) and I.branch.isRetX30(o);
                        if (is_r) any_ret_ind = true else any_nonret_ind = true;
                    }
                    const dt = if (@hasDecl(I, "directTargets")) I.directTargets(o, b) else I.targets(o, b);
                    for (dt) |t_opt| if (t_opt) |tpc| {
                        if (rg.memberAt(tpc)) |t| {
                            if (!e.v2 or rg.cl[t] == rg.cur_cl) {
                                const pt: usize = if (e.v2) rg.pos[t] else t;
                                if (!in_list) {
                                    has_non_fwd[pt] = true;
                                } else {
                                    const pm: usize = if (e.v2) rg.pos[m] else m;
                                    if (pm < pt) {
                                        fwd_pred_mask[pt] |= @as(u32, 1) << @intCast(pm);
                                    } else {
                                        has_non_fwd[pt] = true;
                                        res.back_target[pt] = true;
                                    }
                                }
                            }
                        }
                    };
                    const is_gen = if (@hasDecl(I, "isGenericFallback")) I.isGenericFallback(e, o) else true;
                    if (is_gen) {
                        if (rg.memberAt(pc +% 4)) |t| {
                            if (!e.v2 or rg.cl[t] == rg.cur_cl) {
                                const pt: usize = if (e.v2) rg.pos[t] else t;
                                if (!in_list) {
                                    has_non_fwd[pt] = true;
                                } else {
                                    const pm: usize = if (e.v2) rg.pos[m] else m;
                                    if (pm < pt) {
                                        fwd_pred_mask[pt] |= @as(u32, 1) << @intCast(pm);
                                    } else {
                                        has_non_fwd[pt] = true;
                                        res.back_target[pt] = true;
                                    }
                                }
                            }
                        }
                    }
                    pc = I.nextPc(o, pc);
                }
            }
            if (any_nonret_ind) {
                res.back_target = @splat(true);
                return res;
            }
            if (any_ret_ind) {
                for (list, 0..) |m, pi| {
                    const is_ret_site = if (comptime @hasDecl(I, "branch") and @hasDecl(I.branch, "isCallReturnSite"))
                        I.branch.isCallReturnSite(rg.block(m))
                    else
                        true;
                    if (is_ret_site) {
                        has_non_fwd[pi] = true;
                        res.back_target[pi] = true;
                    }
                }
            }
            if (!(e.ro_sealed or !a64_multi_cpu or e.up)) return res;

            var unpolled: [max_members]u16 = @splat(0);
            for (list, 0..) |m, pi| {
                const ni: u16 = rg.block(m).ninsn;
                if (pi == 0 or has_non_fwd[pi] or fwd_pred_mask[pi] == 0) {
                    unpolled[pi] = ni;
                    continue;
                }
                var max_pred: u16 = 0;
                var pm = fwd_pred_mask[pi];
                while (pm != 0) : (pm &= pm - 1) {
                    const p: usize = @ctz(pm);
                    if (unpolled[p] > max_pred) max_pred = unpolled[p];
                }
                if (max_pred +| ni <= 48) {
                    res.skip[pi] = true;
                    unpolled[pi] = max_pred + ni;
                } else {
                    unpolled[pi] = ni;
                }
            }
            return res;
        }

        /// The dispatch loop over the members in `list` (all of a v1 region, or
        /// one v2 cluster, where member list[i] has position i), from `e.entry32`
        /// (native `i32`, zero `i32.wrap_i64` before `br_table`).
        fn emitMembersOf(e: *Emit, cpu: *Cpu, rg: *Region, list: []const u8, has_back: bool, pre_checked_k1: bool) void {
            const k = list.len;
            rg.k = k;
            rg.br_block = 0;
            rg.ret_block = 0;
            rg.ret_split = 0;
            if (k == 1) {
                // Single-member v2 cluster: no dispatch loop or br_table needed.
                // When `pre_checked_k1`, `checkedEntryPrePrologue` already ran (or
                // `cl_in[c] == 0` so `entry32 == 1` always).
                const m = list[0];
                if (@hasDecl(I, "beginCheckedEntry")) I.beginCheckedEntry(e, m);
                if (!pre_checked_k1) {
                    if (e.entry32 != 0) {
                        e.getRaw(e.entry32);
                        e.op(W.i32_eqz);
                    } else {
                        e.get(l_g);
                        e.op(W.i64_eqz);
                    }
                    e.open(W.@"if", W.void_t);
                    checkedEntry(e, rg, m, true, false, true);
                    e.close();
                }
                emitMember(e, cpu, rg, m);
                return;
            }
            const poll_plan = computeSkipPoll(e, cpu, rg, list);
            const skip_poll = poll_plan.skip;
            const back_target = poll_plan.back_target;
            if (has_back) e.open(W.loop, W.void_t);
            rg.top = e.nest;
            const can_shared_ret = (comptime @hasDecl(I, "branch") and @hasDecl(I.branch, "dispatchSharedRet") and @hasDecl(I.branch, "isRetX30") and @hasDecl(I.branch, "hasRetCandidates")) and
                countRetX30(cpu, rg, list) >= 2 and I.branch.hasRetCandidates(rg);
            const use_shared_ret = has_back and can_shared_ret;
            var acyclic_ret_split: usize = 0;
            if (!has_back and can_shared_ret and k >= 3) {
                var max_ret_pos: usize = 0;
                var min_rs_pos: usize = k;
                for (list, 0..) |m, pi| {
                    const mb = rg.block(m);
                    const ma = I.ops(cpu, mb);
                    var mu: usize = 0;
                    while (mu < ma.len and I.supported(ma[mu])) mu += 1;
                    if (mu == ma.len and mu > 0 and I.branch.isRetX30(ma[mu - 1])) {
                        max_ret_pos = pi;
                    }
                    if (min_rs_pos == k and I.branch.isCallReturnSite(mb)) {
                        min_rs_pos = pi;
                    }
                }
                if (min_rs_pos > max_ret_pos) acyclic_ret_split = min_rs_pos;
            }
            const use_shared_br = has_back and (comptime @hasDecl(I, "branch") and @hasDecl(I.branch, "dispatchSharedBr")) and
                countNonRetIndirect(cpu, rg, list) >= 2;
            if (use_shared_ret) {
                e.open(W.block, W.void_t);
                rg.ret_block = e.nest;
            }
            if (use_shared_br) {
                e.open(W.block, W.void_t);
                rg.br_block = e.nest;
            }
            if (k == 2) {
                // 2-member cluster: member 0's checked entry (entry32 == 0) is the
                // sole back-edge target. Replace br_table with a fast native-i32
                // fallthrough + 3-way dispatch so Cranelift threads back-edges directly.
                for (0..3) |_| e.open(W.block, W.void_t);
                if (e.entry32 != 0) {
                    e.getRaw(e.entry32);
                } else {
                    e.get(l_next);
                    e.k64(0);
                    e.op(W.i64_ne);
                }
                if (has_back) e.hintUnlikely();
                e.open(W.@"if", W.void_t);
                if (e.entry32 != 0) {
                    e.getRaw(e.entry32);
                    e.k32(1);
                    e.op(W.i32_eq);
                    e.op(W.br_if);
                    e.uleb(1);
                    e.getRaw(e.entry32);
                    e.k32(2);
                    e.op(W.i32_eq);
                    e.op(W.br_if);
                    e.uleb(2);
                } else {
                    e.get(l_next);
                    e.k64(1);
                    e.op(W.i64_eq);
                    e.op(W.br_if);
                    e.uleb(1);
                    e.get(l_next);
                    e.k64(2);
                    e.op(W.i64_eq);
                    e.op(W.br_if);
                    e.uleb(2);
                }
                e.op(W.br);
                e.uleb(3);
                e.close();
                for (list, 0..) |m, pi| {
                    if (pi > 0) e.close();
                    if (@hasDecl(I, "beginCheckedEntry")) I.beginCheckedEntry(e, m);
                    checkedEntry(e, rg, m, !has_back, skip_poll[pi], !has_back or !back_target[pi]);
                    e.close();
                    emitMember(e, cpu, rg, m);
                }
            } else if (acyclic_ret_split != 0) {
                const s = acyclic_ret_split;
                for (0..2 * (k - s)) |_| e.open(W.block, W.void_t);
                e.open(W.block, W.void_t); // acyclic `$shared_ret`
                rg.ret_block = e.nest;
                rg.ret_split = s;
                for (0..2 * s) |_| e.open(W.block, W.void_t);
                if (e.entry32 != 0) {
                    e.getRaw(e.entry32);
                } else {
                    e.get(l_next);
                    e.op(W.i32_wrap);
                }
                e.op(W.br_table);
                e.uleb(2 * k);
                for (0..2 * k) |i| e.uleb(if (i < 2 * s) i else i + 1);
                e.uleb(if (s < k) 2 * k else 2 * k - 1);
                for (list[0..s], 0..) |m, pi| {
                    e.close();
                    if (@hasDecl(I, "beginCheckedEntry")) I.beginCheckedEntry(e, m);
                    checkedEntry(e, rg, m, true, skip_poll[pi], true);
                    e.close();
                    emitMember(e, cpu, rg, m);
                }
                e.close(); // closes acyclic `$shared_ret`
                rg.ret_block = 0;
                rg.cur = std.math.maxInt(usize);
                I.beginMember(e, &.{});
                if (comptime @hasDecl(I, "branch") and @hasDecl(I.branch, "dispatchSharedRet")) {
                    I.branch.dispatchSharedRet(e, rg);
                }
                e.statInc(Jx.region_out);
                e.brExit();
                for (list[s..k], s..) |m, pi| {
                    e.close();
                    if (@hasDecl(I, "beginCheckedEntry")) I.beginCheckedEntry(e, m);
                    checkedEntry(e, rg, m, true, skip_poll[pi], true);
                    e.close();
                    emitMember(e, cpu, rg, m);
                }
                rg.ret_split = 0;
            } else {
                for (0..2 * k) |_| e.open(W.block, W.void_t);
                if (e.entry32 != 0) {
                    e.getRaw(e.entry32);
                } else {
                    e.get(l_next);
                    e.op(W.i32_wrap);
                }
                e.op(W.br_table);
                e.uleb(2 * k);
                for (0..2 * k) |i| e.uleb(i);
                e.uleb(2 * k - 1);
                for (list, 0..) |m, pi| {
                    e.close();
                    if (@hasDecl(I, "beginCheckedEntry")) I.beginCheckedEntry(e, m);
                    checkedEntry(e, rg, m, !has_back, skip_poll[pi], !has_back or !back_target[pi]);
                    e.close();
                    emitMember(e, cpu, rg, m);
                }
            }
            if (use_shared_br) {
                e.close(); // closes $shared_br
                rg.br_block = 0;
                rg.cur = std.math.maxInt(usize);
                I.beginMember(e, &.{});
                if (comptime @hasDecl(I, "branch") and @hasDecl(I.branch, "dispatchSharedBr")) {
                    I.branch.dispatchSharedBr(e, rg);
                }
                e.statInc(Jx.region_out);
                e.brExit();
            }
            if (use_shared_ret) {
                e.close(); // closes $shared_ret -> e.nest == rg.top
                rg.ret_block = 0;
                rg.cur = std.math.maxInt(usize);
                I.beginMember(e, &.{});
                if (comptime @hasDecl(I, "branch") and @hasDecl(I.branch, "dispatchSharedRet")) {
                    I.branch.dispatchSharedRet(e, rg);
                }
                e.statInc(Jx.region_out);
                e.brExit();
            }
            if (has_back) e.close();
        }

        fn emitMember(e: *Emit, cpu: *Cpu, rg: *Region, m: usize) void {
            const b = rg.block(m);
            const all = I.ops(cpu, b);
            var u: usize = 0;
            while (u < all.len and I.supported(all[u])) u += 1;
            rg.cur = m;
            // A member may be entered first: its own state starts afresh.
            I.beginMember(e, all[0..u]);
            if (e.relocatable) {
                // Store tagged negative 1-based member index `-(m + 1)` (bit 63 == 1,
                // 1-byte SLEB, nonzero so `l_cur == 0` stays the unentered sentinel);
                // `storeCur()` writes it with 1 `i64.store` and `lastBlock()` decodes it.
                e.k64(@bitCast(-@as(i64, @intCast(m + 1))));
            } else {
                e.k64(blocks_off + @as(u64, rg.idx[m]) * @sizeOf(Block));
            }
            e.set(l_cur);
            if (@hasDecl(I, "fpEntry")) I.fpEntry(e, b, all[0..u]);
            // A self-loop (or member with a real intra-member back-edge) branches
            // back to its start through `rg.self`; acyclic members emit flat code
            // with ZERO phantom `loop` wrappers.
            const self_loop = u == all.len and I.selfLoop(all[all.len - 1], b);
            const need_member_loop = memberHasSelfBackEdge(e, cpu, rg, m);
            if (self_loop and @hasDecl(I, "loopPreheader")) I.loopPreheader(e, b, all[0..u]);
            if (need_member_loop) {
                e.open(W.loop, W.void_t);
                rg.self = e.nest;
            } else {
                rg.self = 0;
            }
            if (self_loop and @hasDecl(I, "loopHead")) I.loopHead(e, b);
            if (@hasDecl(I, "emitBody")) {
                I.emitBody(e, b, all[0..u], self_loop, u == all.len);
                if (u == all.len) {
                    if (!I.memberTail(e, rg, b, all[all.len - 1])) {
                        e.statInc(Jx.region_out);
                        e.brExit();
                    }
                }
            } else {
                var pc = b.pc;
                for (all[0..u], 0..) |o, k| {
                    I.emitOp(e, o, k, pc, b, self_loop);
                    pc = I.nextPc(o, pc);
                }
                if (u < all.len) {
                    e.handBack(u, pc);
                } else {
                    // Direct region terminators already branched on every path; indirect
                    // and leaving terminators finish through memberTail + region_out.
                    if (!I.memberTail(e, rg, b, all[all.len - 1])) {
                        e.statInc(Jx.region_out);
                        e.brExit();
                    }
                }
            }
            if (need_member_loop) e.close();
        }

        /// Member m's checked entry (see above): checks, charge, then fall through
        /// into m; or return to `run` with pc = m's start. When `skip_g_check` is
        /// true (1-member v2 cluster or acyclic cluster where a member executes
        /// at most once), omit the redundant `l_g & bit == 0` guard and `l_g |= bit`
        /// update. When `skip_poll` is true (forward-only short linear chain <= 48
        /// insns since last poll), omit redundant `I.poll(e)` while keeping exact
        /// budget checking/charging. Caller invokes `I.beginCheckedEntry` beforehand.
        fn checkedEntry(e: *Emit, rg: *Region, m: usize, skip_g_check: bool, skip_poll: bool, plain_poll: bool) void {
            const b = rg.block(m);
            const bit = @as(u64, 1) << @intCast(if (e.v2) rg.pos[m] else m);
            // At every entry: nothing stops it, the budget covers it.
            if (!skip_poll or !e.no_budget) {
                if (!skip_poll) {
                    e.plain_irq_poll = plain_poll;
                    I.poll(e);
                    e.plain_irq_poll = false;
                }
                if (!e.no_budget) {
                    e.get(l_jl);
                    e.k64(b.ninsn);
                    e.op(W.i64_lt_u);
                    if (!skip_poll) e.op(W.i32_or);
                }
                e.hintUnlikely();
                e.open(W.@"if", W.void_t);
                e.statInc(Jx.region_stop);
                e.exit(b.pc, code_done_stop);
                e.brExit();
                e.close();
            }
            // When `e.ro_sealed` (`CAP_RO_ZERO_SMC`), omit the `l_g` + `op` + `tgen`/`tlb_x` guard.
            if (!e.ro_sealed) {
                // At the first entry into m in this run of the function (l_g, the
                // members checked so far; compiled code changes no block and no
                // exec-TLB entry, and `forgetChecks` clears it after an
                // interpreter call that may have): the same decoded block (its
                // ops have the number they had when this module was emitted;
                // tenured op numbers are never reused), valid under the current
                // fill of its page (its tgen is the generation of one of the two
                // exec-TLB entries of its page's set, like `lookup`).
                if (!skip_g_check) {
                    e.get(l_g);
                    e.k64(bit);
                    e.op(W.i64_and);
                    e.op(W.i64_eqz);
                    e.hintUnlikely();
                    e.open(W.@"if", W.void_t);
                }
                emitStaleCheck(e, rg, m);
                e.hintUnlikely();
                e.open(W.@"if", W.void_t);
                e.statInc(Jx.region_stale);
                e.exit(b.pc, code_done_stop);
                e.brExit();
                e.close();
                if (!skip_g_check) {
                    e.get(l_g);
                    e.k64(bit);
                    e.op(W.i64_or);
                    e.set(l_g);
                    e.close();
                }
            }
            if (!e.no_budget) {
                e.get(l_jl);
                e.k64(b.ninsn);
                e.op(W.i64_sub);
                e.set(l_jl);
            }
            e.statInc(Jx.region_hops);
        }

        /// Epilogue part: name the member the code leaves from.
        fn regionExit(e: *Emit) void {
            if (e.v2) {
                e.get(l_cur);
                e.k64(0);
                e.op(W.i64_ne);
                e.open(W.@"if", W.void_t);
            }
            e.storeCur();
            if (e.v2) e.close();
        }

        // ---- function-body finalizer (private v2 ABI, epoch hoisting, dead-br cleanup) ----

        const FinInsn = struct {
            start: u16,
            end: u16,
            op: u8,
            val: i64 = 0,
            imm2: u32 = 0,
            mem_off: u64 = 0,
        };

        const FinalizeCfg = struct {
            v2_priv: bool = false,
            priv_mem32: bool = false,
            kv: u8 = 0,
            orig_x32: u16 = 0xffff,
            orig_cpu32: u16 = 0xffff,
            orig_irq32: u16 = 0xffff,
            orig_entry: u16 = 0xffff,
            orig_pool_ptr: u16 = 0xffff,
            orig_pc_base: u16 = 0xffff,
            pc_base_cross: bool = false,
        };

        fn finReadUleb(buf: []const u8, pos: *usize, end: usize) ?u64 {
            var v: u64 = 0;
            var sh: u7 = 0;
            while (pos.* < end) {
                const b = buf[pos.*];
                pos.* += 1;
                if (sh < 64) v |= @as(u64, b & 0x7f) << @intCast(sh);
                if (b & 0x80 == 0) return v;
                if (sh >= 63) return null;
                sh += 7;
            }
            return null;
        }

        fn finReadSleb(buf: []const u8, pos: *usize, end: usize) ?i64 {
            var v: u64 = 0;
            var sh: u7 = 0;
            while (pos.* < end) {
                const b = buf[pos.*];
                pos.* += 1;
                if (sh < 64) v |= @as(u64, b & 0x7f) << @intCast(sh);
                if (b & 0x80 == 0) {
                    if (sh + 7 < 64 and (b & 0x40) != 0) {
                        v |= ~@as(u64, 0) << @intCast(sh + 7);
                    }
                    return @bitCast(v);
                }
                if (sh >= 63) return null;
                sh += 7;
            }
            return null;
        }

        fn finWriteUleb(buf: []u8, pos: *usize, v0: u64) void {
            var v = v0;
            while (true) {
                const b: u8 = @truncate(v & 0x7f);
                v >>= 7;
                if (v == 0) {
                    buf[pos.*] = b;
                    pos.* += 1;
                    return;
                }
                buf[pos.*] = b | 0x80;
                pos.* += 1;
            }
        }

        fn finWriteSleb(buf: []u8, pos: *usize, v0: i64) void {
            var v = v0;
            while (true) {
                const b: u8 = @truncate(@as(u64, @bitCast(v)) & 0x7f);
                v >>= 7;
                const done = (v == 0 and (b & 0x40) == 0) or (v == -1 and (b & 0x40) != 0);
                buf[pos.*] = if (done) b else (b | 0x80);
                pos.* += 1;
                if (done) return;
            }
        }

        fn finUlebLen(v0: u32) usize {
            var v = v0;
            var n: usize = 1;
            while (v >= 0x80) : (v >>= 7) n += 1;
            return n;
        }

        fn finSkipMemArg(buf: []const u8, pos: *usize, end: usize) ?struct { flags: u32, off: u64 } {
            const flags = finReadUleb(buf, pos, end) orelse return null;
            if (flags & 0x40 != 0) {
                _ = finReadUleb(buf, pos, end) orelse return null;
            }
            const off = finReadUleb(buf, pos, end) orelse return null;
            return .{ .flags = @truncate(flags), .off = off };
        }

        fn finDecodeInsn(buf: []const u8, pos: usize, end: usize) ?FinInsn {
            if (pos >= end) return null;
            var p = pos + 1;
            const op = buf[pos];
            var val: i64 = 0;
            var imm2: u32 = 0;
            var mem_off: u64 = 0;
            switch (op) {
                0x00, 0x01, 0x05, 0x0b, 0x0f, 0x1a, 0x1b => {},
                0x02, 0x03, 0x04 => {
                    if (p >= end) return null;
                    const bt = buf[p];
                    if (bt != 0x40 and bt != 0x7f and bt != 0x7e and bt != 0x7d and bt != 0x7c and bt != 0x7b) return null;
                    imm2 = bt;
                    p += 1;
                },
                0x0c, 0x0d, 0x10, 0x12, 0x20, 0x21, 0x22, 0x23, 0x24, 0x3f, 0x40 => {
                    val = @bitCast(finReadUleb(buf, &p, end) orelse return null);
                },
                0x0e => {
                    const cnt = finReadUleb(buf, &p, end) orelse return null;
                    if (cnt > 8192) return null;
                    var i: u64 = 0;
                    while (i <= cnt) : (i += 1) {
                        _ = finReadUleb(buf, &p, end) orelse return null;
                    }
                },
                0x11, 0x13 => {
                    _ = finReadUleb(buf, &p, end) orelse return null;
                    _ = finReadUleb(buf, &p, end) orelse return null;
                },
                0x1c => {
                    const n = finReadUleb(buf, &p, end) orelse return null;
                    if (p + n > end) return null;
                    p += @intCast(n);
                },
                0x28...0x3e => {
                    const ma = finSkipMemArg(buf, &p, end) orelse return null;
                    imm2 = ma.flags;
                    mem_off = ma.off;
                },
                0x41 => val = @as(i32, @truncate(finReadSleb(buf, &p, end) orelse return null)),
                0x42 => val = finReadSleb(buf, &p, end) orelse return null,
                0x43 => {
                    if (p + 4 > end) return null;
                    p += 4;
                },
                0x44 => {
                    if (p + 8 > end) return null;
                    p += 8;
                },
                0x45...0xc4 => {},
                0xfc => {
                    const sub = finReadUleb(buf, &p, end) orelse return null;
                    switch (sub) {
                        0...7, 19...22 => {},
                        8, 10 => {
                            _ = finReadUleb(buf, &p, end) orelse return null;
                            _ = finReadUleb(buf, &p, end) orelse return null;
                        },
                        9, 11 => _ = finReadUleb(buf, &p, end) orelse return null,
                        else => return null,
                    }
                },
                0xfd => {
                    const sub = finReadUleb(buf, &p, end) orelse return null;
                    switch (sub) {
                        0x00...0x0b, 0x5c, 0x5d => _ = finSkipMemArg(buf, &p, end) orelse return null,
                        0x0c, 0x0d => {
                            if (p + 16 > end) return null;
                            p += 16;
                        },
                        0x15...0x22 => {
                            if (p >= end) return null;
                            p += 1;
                        },
                        0x54...0x5b => {
                            _ = finSkipMemArg(buf, &p, end) orelse return null;
                            if (p >= end) return null;
                            p += 1;
                        },
                        0x0e...0x14, 0x23...0x53, 0x5e...0x114 => {},
                        else => return null,
                    }
                },
                0xfe => {
                    const sub = finReadUleb(buf, &p, end) orelse return null;
                    if (sub == 0x03) {
                        if (p >= end) return null;
                        p += 1;
                    } else if (sub <= 0x02 or (sub >= 0x10 and sub <= 0x4e)) {
                        _ = finSkipMemArg(buf, &p, end) orelse return null;
                    } else return null;
                },
                else => return null,
            }
            return .{
                .start = @intCast(pos),
                .end = @intCast(p),
                .op = op,
                .val = val,
                .imm2 = imm2,
                .mem_off = mem_off,
            };
        }

        /// Append one local of type `valtype` to the function's local header at
        /// `fn_start..e.pos` and return its physical Wasm local index.
        fn appendLocal(e: *Emit, fn_start: usize, n_params: u32, valtype: u8) u32 {
            if (!e.ok or fn_start >= e.pos) return 0;
            const end = e.pos;
            var p: usize = fn_start;
            const ng = finReadUleb(e.buf, &p, end) orelse return 0;
            if (ng >= 127) {
                e.ok = false;
                return 0;
            }
            var total: u32 = n_params;
            for (0..@intCast(ng)) |_| {
                const cnt = finReadUleb(e.buf, &p, end) orelse return 0;
                if (p >= end) return 0;
                p += 1;
                total += @truncate(cnt);
            }
            e.buf[fn_start] = @intCast(ng + 1);
            e.op(1);
            e.op(valtype);
            return total;
        }

        /// Append one `i32` local declaration to the function's local header at
        /// `fn_start..e.pos` and return its physical Wasm local index.
        fn appendI32Local(e: *Emit, fn_start: usize, n_params: u32) u32 {
            return appendLocal(e, fn_start, n_params, W.i32_t);
        }

        fn matchEpochPtrSeq(buf: []const u8, pos: usize, end: usize, is_mem32: bool, cpu32_old: u16) ?usize {
            const ep_off = a64_epoch_ptr_off orelse return null;
            const in0 = finDecodeInsn(buf, pos, end) orelse return null;
            if (in0.op != W.local_get) return null;
            if (is_mem32) {
                var p = in0.end;
                if (cpu32_old != 0xffff) {
                    if (in0.val != cpu32_old) return null;
                } else {
                    if (in0.val != l_cpu) return null;
                    const iw = finDecodeInsn(buf, p, end) orelse return null;
                    if (iw.op != W.i32_wrap) return null;
                    p = iw.end;
                }
                const il = finDecodeInsn(buf, p, end) orelse return null;
                if (il.op != W.i64_load or (il.imm2 & 0x40) != 0 or il.mem_off != ep_off) return null;
                const iw2 = finDecodeInsn(buf, il.end, end) orelse return null;
                if (iw2.op != W.i32_wrap) return null;
                return iw2.end;
            } else {
                if (in0.val != l_cpu) return null;
                const il = finDecodeInsn(buf, in0.end, end) orelse return null;
                if (il.op != W.i64_load or (il.imm2 & 0x40) != 0 or il.mem_off != ep_off) return null;
                return il.end;
            }
        }

        fn matchSeenEpochSeq(buf: []const u8, pos: usize, end: usize, is_mem32: bool, cpu32_old: u16) ?usize {
            const se_off = a64_seen_epoch_off orelse return null;
            const in0 = finDecodeInsn(buf, pos, end) orelse return null;
            if (in0.op != W.local_get) return null;
            if (is_mem32) {
                var p = in0.end;
                if (cpu32_old != 0xffff) {
                    if (in0.val != cpu32_old) return null;
                } else {
                    if (in0.val != l_cpu) return null;
                    const iw = finDecodeInsn(buf, p, end) orelse return null;
                    if (iw.op != W.i32_wrap) return null;
                    p = iw.end;
                }
                const il = finDecodeInsn(buf, p, end) orelse return null;
                if (il.op != W.i64_load or (il.imm2 & 0x40) != 0 or il.mem_off != se_off) return null;
                return il.end;
            } else {
                if (in0.val != l_cpu) return null;
                const il = finDecodeInsn(buf, in0.end, end) orelse return null;
                if (il.op != W.i64_load or (il.imm2 & 0x40) != 0 or il.mem_off != se_off) return null;
                return il.end;
            }
        }

        /// Single-pass post-`emitHelpers` function-body finalizer:
        /// 1. Transforms private v2 cluster functions to `(i32,i32,i32,i64,i32[,v128...])`
        ///    (on `mem32`) or `(i64,i64,i64,i64,i32[,v128...])` (on `mem64`), deleting
        ///    redundant `l_x32`/`l_cpu32`/`l_irq32`/`orig_entry` locals and remapping
        ///    `orig_entry -> param 4` and `orig_x32/cpu32/irq32 -> params 0/1/2`.
        /// 2. Hoists invariant `a64.epoch_ptr` (`i32.load` on `mem32`, `i64.load` on
        ///    `mem64`) and `a64.seen_epoch` (`i64.load`, when no `call_indirect` is
        ///    present) ONCE before `$exit` into dedicated prologue locals.
        /// 3. Eliminates any unreachable `W.br` immediately following an unconditional
        ///    terminator (`br`, `br_table`, `return`, `return_call[_indirect]`).
        /// Preserves every `metadata.code.branch_hint`, `rg.op_patch`, and `e.kb_patch`.
        noinline fn finalizeFnBody(e: *Emit, fn_start: usize, cfg: FinalizeCfg) void {
            if (comptime ir_only) unreachable;
            if (!e.ok) return;
            const fn_end = e.pos;
            if (fn_end <= fn_start + 2) return;
            const fn_len = fn_end - fn_start;
            if (fn_len > 0x7f00) {
                if (cfg.v2_priv) e.ok = false;
                return;
            }
            const hints_start = buf_size - 2 * e.nhints;
            if (fn_end > hints_start) {
                if (cfg.v2_priv) e.ok = false;
                return;
            }
            const fn_bytes = e.buf[fn_start..fn_end];

            // 1) Parse old local declarations (recording exact valtypes per old index).
            const old_nparams: u32 = 4 + @as(u32, cfg.kv);
            const new_nparams: u32 = (if (cfg.v2_priv and !cfg.priv_mem32) @as(u32, 5) else @as(u32, 4)) + @as(u32, cfg.kv);
            var lp: usize = 0;
            const old_ng = finReadUleb(fn_bytes, &lp, fn_len) orelse {
                if (cfg.v2_priv) e.ok = false;
                return;
            };
            if (old_ng > 14) {
                if (cfg.v2_priv) e.ok = false;
                return;
            }

            var old_ty: [512]u8 = undefined;
            var old_idx: u32 = old_nparams;
            for (0..@intCast(old_ng)) |_| {
                const cnt: u32 = @truncate(finReadUleb(fn_bytes, &lp, fn_len) orelse {
                    if (cfg.v2_priv) e.ok = false;
                    return;
                });
                if (lp >= fn_len or old_idx + cnt > old_ty.len) {
                    if (cfg.v2_priv) e.ok = false;
                    return;
                }
                const ty = fn_bytes[lp];
                lp += 1;
                for (0..cnt) |_| {
                    old_ty[old_idx] = ty;
                    old_idx += 1;
                }
            }
            const code_start = lp;
            const total_old = old_idx;

            // 2) Scan instruction stream to locate `$exit`, live local bitset (`used_loc`),
            //    0-backedge phantom `loop`s, epoch loads, call_indirect, and dead brs.
            var used_loc: [8]u64 = @splat(0);
            var exit_open: usize = 0;
            var ep_cnt: usize = 0;
            var ep_in_loop = false;
            var se_cnt: usize = 0;
            var se_in_loop = false;
            var has_call_indirect = false;
            var dead_br_cnt: usize = 0;
            var ext_cnt: usize = 0;
            var hi_loc_refs: usize = 0;
            var phantom_loop_starts: [32]u16 = undefined;
            var n_phantom_loops: usize = 0;

            var nest: u32 = 0;
            var loop_depth: u32 = 0;
            var is_loop_stk: [96]bool = @splat(false);
            var loop_start_stk: [96]u16 = @splat(0);
            var loop_br_stk: [96]bool = @splat(false);
            var prev_uncond = false;
            var sp: usize = code_start;
            while (sp < fn_len) {
                if (exit_open != 0) {
                    if (matchEpochPtrSeq(fn_bytes, sp, fn_len, e.mem32, cfg.orig_cpu32)) |ep_end| {
                        ep_cnt += 1;
                        if (loop_depth > 0) ep_in_loop = true;
                        prev_uncond = false;
                        sp = ep_end;
                        continue;
                    }
                    if (matchSeenEpochSeq(fn_bytes, sp, fn_len, e.mem32, cfg.orig_cpu32)) |se_end| {
                        se_cnt += 1;
                        if (loop_depth > 0) se_in_loop = true;
                        prev_uncond = false;
                        sp = se_end;
                        continue;
                    }
                }
                const insn = finDecodeInsn(fn_bytes, sp, fn_len) orelse {
                    if (cfg.v2_priv) e.ok = false;
                    return;
                };
                sp = insn.end;
                if (prev_uncond and insn.op == W.br) {
                    dead_br_cnt += 1;
                    continue;
                }
                switch (insn.op) {
                    W.block, W.loop, W.@"if" => {
                        if (nest == 0 and insn.op == W.block and insn.imm2 == W.void_t and exit_open == 0) {
                            exit_open = insn.start;
                        }
                        if (nest < is_loop_stk.len) {
                            is_loop_stk[nest] = (insn.op == W.loop and insn.imm2 == W.void_t);
                            loop_start_stk[nest] = insn.start;
                            loop_br_stk[nest] = false;
                            if (insn.op == W.loop) loop_depth += 1;
                        }
                        nest += 1;
                    },
                    W.end => {
                        if (nest > 0) {
                            nest -= 1;
                            if (nest < is_loop_stk.len and is_loop_stk[nest]) {
                                loop_depth -= 1;
                                if (!loop_br_stk[nest] and n_phantom_loops < phantom_loop_starts.len) {
                                    phantom_loop_starts[n_phantom_loops] = loop_start_stk[nest];
                                    n_phantom_loops += 1;
                                }
                            }
                        }
                    },
                    W.br, W.br_if => {
                        const d: u32 = @truncate(@as(u64, @bitCast(insn.val)));
                        if (d < nest) {
                            const tf = nest - 1 - d;
                            if (tf < loop_br_stk.len) loop_br_stk[tf] = true;
                        }
                    },
                    W.br_table => {
                        var tp: usize = insn.start + 1;
                        const cnt = finReadUleb(fn_bytes, &tp, insn.end) orelse {
                            if (cfg.v2_priv) e.ok = false;
                            return;
                        };
                        var ti: u64 = 0;
                        while (ti <= cnt) : (ti += 1) {
                            const d: u32 = @truncate(finReadUleb(fn_bytes, &tp, insn.end) orelse {
                                if (cfg.v2_priv) e.ok = false;
                                return;
                            });
                            if (d < nest) {
                                const tf = nest - 1 - d;
                                if (tf < loop_br_stk.len) loop_br_stk[tf] = true;
                            }
                        }
                    },
                    0x11 => has_call_indirect = true,
                    W.local_get, W.local_set, W.local_tee => {
                        const oi: u32 = @truncate(@as(u64, @bitCast(insn.val)));
                        if (oi >= total_old) {
                            if (cfg.v2_priv) e.ok = false;
                            return;
                        }
                        used_loc[oi >> 6] |= @as(u64, 1) << @intCast(oi & 63);
                        if (cfg.priv_mem32 and insn.op == W.local_get and oi <= 1) {
                            ext_cnt += 1;
                        } else if (oi >= 120 and oi < 128) {
                            hi_loc_refs += 1;
                        }
                    },
                    else => {},
                }
                prev_uncond = (insn.op == W.br or insn.op == W.br_table or insn.op == W.@"return" or insn.op == W.return_call or insn.op == 0x13);
            }

            // If any epoch sequence matched on `!priv_mem32` with `orig_cpu32`, either the
            // hoisted prologue load or the inline sequence will read `orig_cpu32`.
            if ((ep_cnt > 0 or se_cnt > 0) and !cfg.priv_mem32 and cfg.orig_cpu32 != 0xffff and cfg.orig_cpu32 < total_old) {
                used_loc[cfg.orig_cpu32 >> 6] |= @as(u64, 1) << @intCast(cfg.orig_cpu32 & 63);
            }

            // 2.5) Build compacted local remap table (0 unused declared locals!).
            var remap: [512]u16 = @splat(0xffff);
            for (0..4) |i| remap[i] = @intCast(i);
            for (0..cfg.kv) |i| remap[4 + i] = @intCast((if (cfg.v2_priv and !cfg.priv_mem32) @as(usize, 5) else @as(usize, 4)) + i);

            var new_grp_cnt: [18]u32 = undefined;
            var new_grp_ty: [18]u8 = undefined;
            var new_ng: usize = 0;
            var next_new: u32 = new_nparams;
            var dead_local_cnt: u32 = 0;
            for (old_nparams..total_old) |oi_u| {
                const oi: u32 = @intCast(oi_u);
                if (cfg.priv_mem32 and oi == cfg.orig_x32) {
                    remap[oi] = 0;
                } else if (cfg.priv_mem32 and oi == cfg.orig_cpu32) {
                    remap[oi] = 1;
                } else if (cfg.v2_priv and !cfg.priv_mem32 and oi == cfg.orig_entry) {
                    remap[oi] = 4;
                } else if (((used_loc[oi >> 6] >> @intCast(oi & 63)) & 1) == 0) {
                    dead_local_cnt += 1;
                } else {
                    remap[oi] = @intCast(next_new);
                    next_new += 1;
                    const ty = old_ty[oi];
                    if (new_ng > 0 and new_grp_ty[new_ng - 1] == ty) {
                        new_grp_cnt[new_ng - 1] += 1;
                    } else {
                        new_grp_cnt[new_ng] = 1;
                        new_grp_ty[new_ng] = ty;
                        new_ng += 1;
                    }
                }
            }

            const do_ep = exit_open != 0 and (ep_cnt >= 2 or (ep_cnt == 1 and ep_in_loop));
            const do_se = exit_open != 0 and !has_call_indirect and (se_cnt >= 2 or (se_cnt == 1 and se_in_loop));
            const do_pc_base = cfg.orig_pc_base != 0xffff and ((used_loc[cfg.orig_pc_base >> 6] >> @intCast(cfg.orig_pc_base & 63)) & 1) != 0;
            if (!cfg.v2_priv and !do_ep and !do_se and !do_pc_base and dead_br_cnt == 0 and dead_local_cnt == 0 and n_phantom_loops == 0) return;

            var l_ep: u16 = 0xffff;
            if (do_ep) {
                l_ep = @intCast(next_new);
                next_new += 1;
                const ep_ty: u8 = if (e.mem32) W.i32_t else W.i64_t;
                if (new_ng > 0 and new_grp_ty[new_ng - 1] == ep_ty) {
                    new_grp_cnt[new_ng - 1] += 1;
                } else {
                    new_grp_cnt[new_ng] = 1;
                    new_grp_ty[new_ng] = ep_ty;
                    new_ng += 1;
                }
            }
            var l_se: u16 = 0xffff;
            if (do_se) {
                l_se = @intCast(next_new);
                next_new += 1;
                if (new_ng > 0 and new_grp_ty[new_ng - 1] == W.i64_t) {
                    new_grp_cnt[new_ng - 1] += 1;
                } else {
                    new_grp_cnt[new_ng] = 1;
                    new_grp_ty[new_ng] = W.i64_t;
                    new_ng += 1;
                }
            }

            const uleb_grow: usize = if (new_nparams > old_nparams and dead_local_cnt == 0) hi_loc_refs else 0;
            // 3) Verify tail slack and shift original bytes right for left-to-right rewrite.
            const max_grow: usize = 24 + (if (do_ep) @as(usize, 20) else 0) + (if (do_se) @as(usize, 20) else 0) + (if (do_pc_base) @as(usize, 64) else 0) + ext_cnt + uleb_grow + 16;
            const free_tail = hints_start - fn_end;
            if (free_tail < max_grow) {
                if (cfg.v2_priv) e.ok = false;
                return;
            }
            const slack: usize = @min(free_tail, max_grow + 32);
            const src_start = fn_start + slack;
            const src_end = fn_end + slack;
            std.mem.copyBackwards(u8, e.buf[src_start..src_end], e.buf[fn_start..fn_end]);

            var out: usize = fn_start;
            // Write updated local declaration groups.
            finWriteUleb(e.buf, &out, new_ng);
            for (0..new_ng) |gi| {
                finWriteUleb(e.buf, &out, new_grp_cnt[gi]);
                e.buf[out] = new_grp_ty[gi];
                out += 1;
            }

            const final_cpu32: u16 = if (cfg.priv_mem32) 1 else if (cfg.orig_cpu32 != 0xffff) remap[cfg.orig_cpu32] else 0xffff;
            const final_pc_base: u16 = if (do_pc_base) remap[cfg.orig_pc_base] else 0xffff;
            e.pc_base_final = final_pc_base;
            const final_pool_ptr: u16 = if (cfg.orig_pool_ptr != 0xffff and ((used_loc[cfg.orig_pool_ptr >> 6] >> @intCast(cfg.orig_pool_ptr & 63)) & 1) != 0) remap[cfg.orig_pool_ptr] else 0xffff;

            // Compute safe injection point for `pc_base` init: immediately after any
            // leading `if (cpu == 0) return 0;` warmup guard (and after `local.set pool_ptr`
            // if reusing `final_pool_ptr` on a cross-page module), else right at `code_start`.
            var pc_base_init_rp: usize = code_start;
            var reuse_pool_ptr = false;
            if (do_pc_base) {
                const sb = e.buf[src_start..src_end];
                if (!e.no_warm) {
                    if (finDecodeInsn(sb, code_start, fn_len)) |w0| {
                        if (w0.op == W.local_get) {
                            if (finDecodeInsn(sb, w0.end, fn_len)) |w1| {
                                if (w1.op == W.i64_eqz or w1.op == W.i32_eqz) {
                                    if (finDecodeInsn(sb, w1.end, fn_len)) |w2| {
                                        if (w2.op == W.@"if") {
                                            var wp: usize = w2.end;
                                            var wd: u32 = 1;
                                            while (wp < fn_len and wd > 0) {
                                                const wi = finDecodeInsn(sb, wp, fn_len) orelse break;
                                                wp = wi.end;
                                                if (wi.op == W.block or wi.op == W.loop or wi.op == W.@"if") {
                                                    wd += 1;
                                                } else if (wi.op == W.end) {
                                                    wd -= 1;
                                                }
                                            }
                                            if (wd == 0) pc_base_init_rp = wp;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if (final_pool_ptr != 0xffff) {
                    var pp: usize = pc_base_init_rp;
                    const lim_p: usize = if (exit_open != 0) exit_open else fn_len;
                    while (pp < lim_p) {
                        const pi = finDecodeInsn(sb, pp, fn_len) orelse break;
                        pp = pi.end;
                        if (pi.op == W.local_set and pi.val == cfg.orig_pool_ptr) {
                            pc_base_init_rp = pp;
                            reuse_pool_ptr = true;
                            break;
                        }
                        if (pi.op == W.block or pi.op == W.loop or pi.op == W.@"if") break;
                    }
                }
            }

            var hint_idx: usize = e.fn_hint_start;
            var op_patched: u32 = 0;
            var kb_patched: u32 = 0;
            var rw_nest: u32 = 0;
            var rw_phantom_stk: [96]bool = @splat(false);
            var rp: usize = code_start;
            prev_uncond = false;
            while (rp < fn_len) {
                if (do_pc_base and rp == pc_base_init_rp) {
                    const emitCpuAddr = struct {
                        fn go(buf: []u8, o_p: *usize, is_mem32: bool, is_pm32: bool) void {
                            buf[o_p.*] = W.local_get;
                            o_p.* += 1;
                            buf[o_p.*] = l_cpu;
                            o_p.* += 1;
                            if (is_mem32 and !is_pm32) {
                                buf[o_p.*] = W.i32_wrap;
                                o_p.* += 1;
                            }
                        }
                    }.go;
                    // V2 private clusters and V1 single-page modules load `pc_base` with
                    // ONE single L1-hot `i64.load` from `cpu->jit.cur_base` (published by
                    // `enter`/`enterXfer`/`chainOut`, adjusted in V2 `f0` for non-root pages).
                    // V1 cross-page modules load `PoolEntry.page << 12` (reusing `final_pool_ptr`).
                    if (cfg.v2_priv or !cfg.pc_base_cross) {
                        const cur_base_off = jit_off + @offsetOf(State, "cur_base");
                        emitCpuAddr(e.buf, &out, e.mem32, cfg.priv_mem32);
                        e.buf[out] = W.i64_load;
                        out += 1;
                        finWriteUleb(e.buf, &out, 3);
                        finWriteUleb(e.buf, &out, cur_base_off);
                    } else {
                        if (reuse_pool_ptr) {
                            e.buf[out] = W.local_get;
                            out += 1;
                            finWriteUleb(e.buf, &out, final_pool_ptr);
                        } else {
                            const cur_slot_off = jit_off + @offsetOf(State, "cur_slot");
                            if (e.mem32) {
                                emitCpuAddr(e.buf, &out, true, cfg.priv_mem32);
                                emitCpuAddr(e.buf, &out, true, cfg.priv_mem32);
                                e.buf[out] = W.i32_load;
                                out += 1;
                                finWriteUleb(e.buf, &out, 2);
                                finWriteUleb(e.buf, &out, lay_pool_off);
                                e.buf[out] = W.i32_add;
                                out += 1;
                                emitCpuAddr(e.buf, &out, true, cfg.priv_mem32);
                                e.buf[out] = W.i32_load16_u;
                                out += 1;
                                finWriteUleb(e.buf, &out, 1);
                                finWriteUleb(e.buf, &out, cur_slot_off);
                                e.buf[out] = W.i32_const;
                                out += 1;
                                finWriteSleb(e.buf, &out, @intCast(cur_slot_mask));
                                e.buf[out] = W.i32_and;
                                out += 1;
                                e.buf[out] = W.i32_const;
                                out += 1;
                                finWriteSleb(e.buf, &out, @intCast(@sizeOf(PoolEntry)));
                                e.buf[out] = W.i32_mul;
                                out += 1;
                                e.buf[out] = W.i32_add;
                                out += 1;
                            } else {
                                emitCpuAddr(e.buf, &out, false, false);
                                emitCpuAddr(e.buf, &out, false, false);
                                e.buf[out] = W.i64_load32_u;
                                out += 1;
                                finWriteUleb(e.buf, &out, 2);
                                finWriteUleb(e.buf, &out, lay_pool_off);
                                e.buf[out] = W.i64_add;
                                out += 1;
                                emitCpuAddr(e.buf, &out, false, false);
                                e.buf[out] = W.i64_load16_u;
                                out += 1;
                                finWriteUleb(e.buf, &out, 1);
                                finWriteUleb(e.buf, &out, cur_slot_off);
                                e.buf[out] = W.i64_const;
                                out += 1;
                                finWriteSleb(e.buf, &out, @intCast(cur_slot_mask));
                                e.buf[out] = W.i64_and;
                                out += 1;
                                e.buf[out] = W.i64_const;
                                out += 1;
                                finWriteSleb(e.buf, &out, @intCast(@sizeOf(PoolEntry)));
                                e.buf[out] = W.i64_mul;
                                out += 1;
                                e.buf[out] = W.i64_add;
                                out += 1;
                            }
                        }
                        e.buf[out] = W.i64_load;
                        out += 1;
                        finWriteUleb(e.buf, &out, 3);
                        finWriteUleb(e.buf, &out, @offsetOf(PoolEntry, "page"));
                        e.buf[out] = W.i64_const;
                        out += 1;
                        e.buf[out] = 12;
                        out += 1;
                        e.buf[out] = W.i64_shl;
                        out += 1;
                    }
                    e.buf[out] = W.local_set;
                    out += 1;
                    finWriteUleb(e.buf, &out, final_pc_base);
                    prev_uncond = false;
                }
                if (exit_open != 0 and rp == exit_open + 2) {
                    if (do_ep) {
                        const ep_off = a64_epoch_ptr_off.?;
                        if (e.mem32) {
                            if (final_cpu32 != 0xffff) {
                                e.buf[out] = W.local_get;
                                out += 1;
                                finWriteUleb(e.buf, &out, final_cpu32);
                            } else {
                                e.buf[out] = W.local_get;
                                out += 1;
                                e.buf[out] = l_cpu;
                                out += 1;
                                e.buf[out] = W.i32_wrap;
                                out += 1;
                            }
                            e.buf[out] = W.i32_load;
                            out += 1;
                            finWriteUleb(e.buf, &out, 2);
                            finWriteUleb(e.buf, &out, ep_off);
                        } else {
                            e.buf[out] = W.local_get;
                            out += 1;
                            e.buf[out] = l_cpu;
                            out += 1;
                            e.buf[out] = W.i64_load;
                            out += 1;
                            finWriteUleb(e.buf, &out, 3);
                            finWriteUleb(e.buf, &out, ep_off);
                        }
                        e.buf[out] = W.local_set;
                        out += 1;
                        finWriteUleb(e.buf, &out, l_ep);
                    }
                    if (do_se) {
                        const se_off = a64_seen_epoch_off.?;
                        if (e.mem32) {
                            if (final_cpu32 != 0xffff) {
                                e.buf[out] = W.local_get;
                                out += 1;
                                finWriteUleb(e.buf, &out, final_cpu32);
                            } else {
                                e.buf[out] = W.local_get;
                                out += 1;
                                e.buf[out] = l_cpu;
                                out += 1;
                                e.buf[out] = W.i32_wrap;
                                out += 1;
                            }
                        } else {
                            e.buf[out] = W.local_get;
                            out += 1;
                            e.buf[out] = l_cpu;
                            out += 1;
                        }
                        e.buf[out] = W.i64_load;
                        out += 1;
                        finWriteUleb(e.buf, &out, 3);
                        finWriteUleb(e.buf, &out, se_off);
                        e.buf[out] = W.local_set;
                        out += 1;
                        finWriteUleb(e.buf, &out, l_se);
                    }
                    prev_uncond = false;
                }

                if (do_ep and rp >= exit_open + 2) {
                    if (matchEpochPtrSeq(e.buf[src_start..src_end], rp, fn_len, e.mem32, cfg.orig_cpu32)) |ep_end| {
                        e.buf[out] = W.local_get;
                        out += 1;
                        finWriteUleb(e.buf, &out, l_ep);
                        rp = ep_end;
                        prev_uncond = false;
                        std.debug.assert(out <= src_start + rp);
                        continue;
                    }
                }
                if (do_se and rp >= exit_open + 2) {
                    if (matchSeenEpochSeq(e.buf[src_start..src_end], rp, fn_len, e.mem32, cfg.orig_cpu32)) |se_end| {
                        e.buf[out] = W.local_get;
                        out += 1;
                        finWriteUleb(e.buf, &out, l_se);
                        rp = se_end;
                        prev_uncond = false;
                        std.debug.assert(out <= src_start + rp);
                        continue;
                    }
                }

                const insn = finDecodeInsn(e.buf[src_start..src_end], rp, fn_len).?;
                const old_rel = insn.start;
                const old_abs = fn_start + old_rel;
                rp = insn.end;

                if (prev_uncond and insn.op == W.br) {
                    continue;
                }

                // Update matching branch hint offset (strictly ascending).
                if (hint_idx < e.nhints) {
                    const hat = buf_size - 2 * (hint_idx + 1);
                    const hraw = std.mem.readInt(u16, e.buf[hat..][0..2], .little);
                    if ((hraw & 0x7fff) == old_rel) {
                        const new_rel: u16 = @intCast(out - fn_start);
                        std.mem.writeInt(u16, e.buf[hat..][0..2], new_rel | (hraw & 0x8000), .little);
                        hint_idx += 1;
                    }
                }

                // Update `rg.op_patch` / `e.kb_patch` absolute offsets.
                if (insn.op == W.i32_const) {
                    if (e.rg) |rg| {
                        for (rg.op_patch[0..rg.n], 0..) |*op_p, mi| {
                            const bit = @as(u32, 1) << @intCast(mi);
                            if ((op_patched & bit) == 0 and op_p.* == old_abs + 1) {
                                op_p.* = out + 1;
                                op_patched |= bit;
                            }
                        }
                    }
                } else if (insn.op == W.i64_const) {
                    for (e.kb_patch[0..e.n_kb_patch], 0..) |*kb_p, ki| {
                        const bit = @as(u32, 1) << @intCast(ki);
                        if ((kb_patched & bit) == 0 and kb_p.* == old_abs + 1) {
                            kb_p.* = out + 1;
                            kb_patched |= bit;
                        }
                    }
                }

                if (n_phantom_loops > 0) {
                    if (insn.op == W.block or insn.op == W.loop or insn.op == W.@"if") {
                        var is_ph = false;
                        if (insn.op == W.loop) {
                            for (phantom_loop_starts[0..n_phantom_loops]) |ps| {
                                if (ps == old_rel) {
                                    is_ph = true;
                                    break;
                                }
                            }
                        }
                        if (rw_nest < rw_phantom_stk.len) rw_phantom_stk[rw_nest] = is_ph;
                        rw_nest += 1;
                        if (is_ph) {
                            prev_uncond = false;
                            continue;
                        }
                    } else if (insn.op == W.end) {
                        var is_ph = false;
                        if (rw_nest > 0) {
                            rw_nest -= 1;
                            if (rw_nest < rw_phantom_stk.len) is_ph = rw_phantom_stk[rw_nest];
                        }
                        if (is_ph) {
                            prev_uncond = false;
                            continue;
                        }
                    } else if (insn.op == W.br or insn.op == W.br_if) {
                        const d: u32 = @truncate(@as(u64, @bitCast(insn.val)));
                        var rem: u32 = 0;
                        const lo: u32 = if (d < rw_nest) rw_nest - d else 0;
                        var fi: u32 = lo;
                        while (fi < rw_nest and fi < rw_phantom_stk.len) : (fi += 1) {
                            if (rw_phantom_stk[fi]) rem += 1;
                        }
                        e.buf[out] = insn.op;
                        out += 1;
                        finWriteUleb(e.buf, &out, d - rem);
                        prev_uncond = (insn.op == W.br);
                        std.debug.assert(out <= src_start + rp);
                        continue;
                    } else if (insn.op == W.br_table) {
                        var tp: usize = insn.start + 1;
                        const cnt = finReadUleb(e.buf[src_start..src_end], &tp, insn.end).?;
                        e.buf[out] = W.br_table;
                        out += 1;
                        finWriteUleb(e.buf, &out, cnt);
                        var ti: u64 = 0;
                        while (ti <= cnt) : (ti += 1) {
                            const d: u32 = @truncate(finReadUleb(e.buf[src_start..src_end], &tp, insn.end).?);
                            var rem: u32 = 0;
                            const lo: u32 = if (d < rw_nest) rw_nest - d else 0;
                            var fi: u32 = lo;
                            while (fi < rw_nest and fi < rw_phantom_stk.len) : (fi += 1) {
                                if (rw_phantom_stk[fi]) rem += 1;
                            }
                            finWriteUleb(e.buf, &out, d - rem);
                        }
                        prev_uncond = true;
                        std.debug.assert(out <= src_start + rp);
                        continue;
                    }
                }

                if (insn.op == W.local_get or insn.op == W.local_set or insn.op == W.local_tee) {
                    const oi: u32 = @truncate(@as(u64, @bitCast(insn.val)));
                    if (cfg.priv_mem32 and insn.op == W.local_get and oi <= 1) {
                        e.buf[out] = W.local_get;
                        out += 1;
                        finWriteUleb(e.buf, &out, oi);
                        if (rp < fn_len and e.buf[src_start + rp] == W.i32_wrap) {
                            rp += 1; // peephole `i64.extend_i32_u; i32.wrap_i64` away
                        } else {
                            e.buf[out] = W.i64_ext_u;
                            out += 1;
                        }
                    } else {
                        e.buf[out] = insn.op;
                        out += 1;
                        finWriteUleb(e.buf, &out, remap[oi]);
                    }
                } else {
                    const ilen = insn.end - insn.start;
                    @memcpy(e.buf[out .. out + ilen], e.buf[src_start + insn.start .. src_start + insn.end]);
                    out += ilen;
                }

                prev_uncond = (insn.op == W.br or insn.op == W.br_table or insn.op == W.@"return" or insn.op == W.return_call or insn.op == 0x13);
                std.debug.assert(out <= src_start + rp);
            }

            std.debug.assert(hint_idx == e.nhints);
            e.pos = out;
        }
    };
}

comptime {
    // `l_cur == 0` is the v2 "not yet in a member body" sentinel; member index
    // occupies byte 2 of `BlockState.st` (little-endian Wasm linear memory).
    std.debug.assert(blocks_off > 0);
    std.debug.assert(member_shift == 16);
    if (enabled and !ir_only) {
        std.debug.assert(@alignOf(fn_tag.FnTracker) <= 8);
        std.debug.assert(@sizeOf(fn_tag.FnTracker) <= @sizeOf(@FieldType(State, "fn_tracker_raw")));
    }
    std.debug.assert(npool_max == kwemu.Layout.of(kwemu.cpu_size_max).npool);
    std.debug.assert(npool_max <= cur_slot_mask);
    // TLB index (va >> 8) & dtlb_mask assumes 16-byte entries, a power-of-two
    // count, and read and write TLBs of the same length. On a memory32 kernel
    // `tlbTag` takes it from the low half of va, so the mask ends below bit 24.
    std.debug.assert(dtlb_mask >> 24 == 0);
    std.debug.assert(@sizeOf(@typeInfo(@FieldType(@FieldType(Cpu, "priv"), "tlb_r")).array.child) == 16);
    std.debug.assert(std.math.isPowerOfTwo(@typeInfo(@FieldType(@FieldType(Cpu, "priv"), "tlb_r")).array.len));
    std.debug.assert(@typeInfo(@FieldType(@FieldType(Cpu, "priv"), "tlb_r")).array.len ==
        @typeInfo(@FieldType(@FieldType(Cpu, "priv"), "tlb_w")).array.len);
}
