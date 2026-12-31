// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//! kwemu: the guest CPU emulator as a freestanding library implementing
//! include/kw_emu.h. No allocator and no global mutable state: everything
//! lives in the caller's `struct kw_cpu` (KW_CPU_SIZE bytes or more) and
//! `struct kw_regs`.
//!
//! MMU: walks Sv48-layout page tables straight out of linear memory
//! (`phys_base + pa`), like hardware, and caches successful translations in
//! three direct-mapped TLBs (read / write / exec) inside kw_cpu. The
//! emulator never writes PTEs: A=0 (or D=0 on a store) raises KW_EV_FAULT.
//! Only translations that were fully permitted are cached, so the kernel
//! must call the flush hooks when it downgrades or removes a PTE (as on real
//! hardware); upgrades need no flush. Linear address 0 is valid
//! (phys_base + pa may be 0): all guest-memory pointers are allowzero.
//!
//! Execution: a cache of decoded blocks ("blocks", see the comment above
//! `Block`), ISA-neutral; the ISA (src/a64/tier.zig) decodes, validates and
//! runs them, and implements the C ABI (src/a64/run.zig).

const std = @import("std");
const core = @import("../cpu/core.zig");
const c = @import("kw_h"); // include/kw_emu.h via translate-c

pub const abi_version: u32 = 9;
/// The smallest size of `struct kw_cpu`, and the largest (`Layout`).
pub const cpu_size: usize = 9 << 20;
pub const cpu_size_max: usize = 24 << 20;

pub const Event = extern struct {
    kind: u32 = 0,
    access: u32 = 0,
    addr: u64 = 0,
    insn: u64 = 0,
};

const page_shift = 12;
const page_size: u64 = 1 << page_shift;
const page_mask: u64 = page_size - 1;
/// Exec TLB sets: two ways each, so 8 MiB of code. A program whose hot
/// code is larger keeps refilling entries, and every refill makes the
/// page's blocks stale (a64/performance.md, Exec TLB).
const tlb_bits = 10;
const tlb_n = 1 << tlb_bits;
/// The exec-TLB sets filled since the last `flushAll` are logged (`XLog`),
/// up to this many, as the data TLBs' fills are (`DLog`): `flushAll` then
/// clears only those sets instead of all 2 * tlb_n entries.
pub const xlog_len = 128;
/// The fill log: set indexes, a set logged when its first way is filled;
/// `n` counts those up to xlog_len + 1 (overflowed: the whole exec TLB
/// must be cleared).
const XLog = extern struct { n: u64, e: [xlog_len]u16 };
/// `flushRange` clears the whole TLBs instead for more pages than this.
const flush_range_max = 256;
/// Data TLB entries (read and write each). The JIT derives its index mask
/// from the array length.
const dtlb_bits = 14;
pub const dtlb_n = 1 << dtlb_bits;

/// Direct-mapped data-TLB index for virtual page `vpn` (`va >> page_shift`).
/// Folding `(vpn >> 15) << 8` maps VA bits 27..32 onto index bits 8..13
/// (separating stack near `0x3f_ffff_0000` and mmap near `0x3e_ffff_0000` by
/// 8,192 slots = 32 MiB) while staying a bijection within any 64 MiB range and
/// keeping addresses `dtlb_n * 4096` apart below 128 MiB in the same set.
pub inline fn dtlbIdx(vpn: u64) usize {
    return @intCast((vpn ^ ((vpn >> 15) << 8)) & (dtlb_n - 1));
}
/// The data-TLB fills since the last `flushAll` are logged (`DLog`), up to
/// this many. While the log has not overflowed, every valid data-TLB entry
/// is one of the logged ones, so `flushAll` (every context switch) visits
/// only those instead of 2 * dtlb_n entries.
const dlog_len = 256;
/// The fill log: entry = TLB index | 0x8000 for the write TLB; `n` counts
/// fills up to dlog_len + 1 (overflowed: the whole TLBs must be cleared).
const DLog = extern struct { n: u64, e: [dlog_len]u16 };
/// A reverse map from host page to the valid write-TLB entries that map it,
/// so that `markCode` (a page gets its first marked chunk: about 40K times
/// per run of npm --version, most of them again after nursery resets) and
/// `resetNursery` flag that page's entries without scanning the write TLB.
/// Chains of write-TLB slots by host page: `head[b]` is 1 + the first slot
/// of bucket b (b = host page number modulo dtlb_n), `next[i]` 1 + the slot
/// after slot i in its chain; 0 ends a chain. Invariant: the chain of bucket
/// b holds exactly the valid write-TLB entries whose host page is in b, each
/// once (`translate` links a fill and unlinks the entry it replaces,
/// `flushRange` unlinks, `flushAll` empties every chain). Zeroed memory is
/// the empty map.
const WRmap = extern struct { head: [dtlb_n]u16, next: [dtlb_n]u16 };
/// Unit tests check the reverse map and the write-TLB invariant after every
/// change of marks (`rmapCheck`).
const rmap_check = @import("builtin").is_test;
const invalid_tag = std.math.maxInt(u64);
/// Write-TLB tag flag: the page holds decoded code, so stores must take the
/// slow path (which invalidates the affected blocks). Never matches a vpn.
const code_flag: u64 = 1 << 63;

/// Data TLB entry: host address = va +% add.
const Tlb = extern struct { tag: u64, add: u64 };
/// Exec TLB entry. `gen` is unique per fill (0 = invalid); a block is only
/// trusted on the fast path while the exec entry for its page still has
/// the generation the block was validated under. The exec TLB is 2-way set
/// associative (`tlb_n` sets, entries 2i and 2i+1, the most recently filled
/// first): hot code pages whose vpns collide would otherwise refill each
/// other, and every refill gets a new generation, so all their blocks would
/// be revalidated again and again.
const XTlb = extern struct { tag: u64, add: u64, gen: u64, flags: u64 = 0 };
/// XTlb.flags bit 0: this exec translation is RO-sealed (`CAP_RO_ZERO_SMC`).
const xtlb_ro_sealed: u64 = 1;
/// XTlb.flags bit 1: at least one live block under this exec-TLB generation
/// touches a 64-byte cache line other than its starting line (`b.mask != start_bit`).
const xtlb_has_multiline: u64 = 2;
/// XTlb.flags bits 2..63: occupancy bitmask of starting 64-byte cache lines
/// for blocks validated/decoded under this exec-TLB generation:
///   bits 2..61 -> exact lines 0..59 (16 block-table sets each),
///   bit 62     -> lines 60..61 (32 sets),
///   bit 63     -> lines 62..63 (32 sets).
const xtlb_occ_mask: u64 = ~@as(u64, 3);
/// `hw_perm[vpn]` bit 2: guest 4 KiB VA page is currently RO-sealed code (`pte_x && !pte_w`).
pub const hw_perm_ro_code: u8 = 0x04;

const pte_v: u64 = 1 << 0;
const pte_r: u64 = 1 << 1;
const pte_w: u64 = 1 << 2;
const pte_x: u64 = 1 << 3;
const pte_u: u64 = 1 << 4;
const pte_a: u64 = 1 << 6;
const pte_d: u64 = 1 << 7;
const ppn_mask: u64 = (1 << 44) - 1;

// ---- decoded-block cache ----------------------------------------------------------
//
// A block (a superblock: single entry, side exits) is a run of guest
// instructions inside one page in execution order, decoded by the ISA's
// hooks (`lookupIn`; A64: src/a64/tier.zig) into 16-byte op slots of the
// op arena, one op per instruction, so op index == retired-instruction
// count. Blocks are found through a 2-way set-associative table keyed by
// the virtual pc and are trusted without checks only while
//   block.tgen == exec-TLB[pc page].gen.
// Every exec-TLB fill gets a fresh generation, and kw_flush_tlb_all,
// kw_flush_tlb_range (for that page), kw_set_pgd and a guest's instruction
// cache invalidation (A64 IC IVAU, `icInvalidate`) all retire generations.
// A block whose generation is stale is revalidated before it runs: same
// virtual pc, same host (physical) address and the same raw instruction
// bits (the ISA keeps them with the ops); otherwise it is re-decoded. So
// remapping a VA, COW, page reuse and code rewritten by the kernel can
// never run stale code after the flush the kernel must issue anyway (or
// after the guest's invalidation).
//
// Guest stores are tracked exactly: pages holding decoded code are entered
// in `marks` (a hashed set of physical pages with a 64-byte-chunk bitmap),
// and write-TLB entries of such pages carry `code_flag` so stores take the
// slow path. A store hitting a marked chunk retires the generations of
// every exec mapping of that page and ends the current block right after
// the store, so self-modifying code is seen at the next instruction. A
// page whose stores keep missing its marked chunks loses its marks once no
// exec-TLB entry maps it (`staleMarks`): none of its blocks can then run
// before it is revalidated, which marks it again.
//
// The op arena (`Layout.nops`): blocks are decoded into the nursery; when it is
// full only the nursery is discarded (`resetNursery`): the blocks stay in
// the table with their compile countdown and are decoded again on their
// next use. A block's ops are copied to the tenured ring when it is
// compiled (`tenure`), so compiled code survives nursery resets; the ring
// makes room by dropping its oldest blocks and their code. The table's
// replacement keeps the way with more countdown progress (jitcore.zig,
// `victim`).

/// Block table: 4-way set associative (same 32768-block budget as 16384 x 2,
/// cutting 3-way conflict thrashing that drops region members).
pub const block_ways = 4;
const nsets_default: u32 = 8192;
/// Op arena (16 bytes per op, 6.31 MiB). With 128K ops, node's startup
/// filled it every ~2M instructions (about 270 resets per `npx --version`,
/// each freeing every compiled block); 384K ops cut npx by ~7%.
/// Two parts: the nursery [0, Priv.nursery), where blocks are decoded, and
/// the tenured part after it, where a block's ops are copied when it is
/// compiled (`tenure`). A full nursery is reset without touching compiled
/// code (`resetNursery`); the tenured part is a ring whose oldest blocks
/// make room (their code is dropped).
/// Total op-arena slots at `cpu_size`: automatically gives 100% of remaining
/// bytes after `Cpu`, `blocks`, `pool`, and `victim` to the op arena so any
/// metadata shrinkage immediately grows the nursery.
const nops_default: u32 = @intCast((cpu_size - Layout.grown(0, 0).ops) / @sizeOf(Slot));
/// Fast log of dirty 64 KiB VA chunks mapped into memory 1 (`CAP_HW_MMU`).
const hw_log_cap = 128;
/// Fast log of dirty 64-PFN words in `phys_cur_writable` for O(touched) UP clearing.
const phys_cur_w_log_cap = 128;
/// Direct-mapped cache of active `memory 1` `hw_gran` mappings so A/D upgrades
/// and sub-page `mprotect` updates refresh `hw_perm` in place without OS syscalls.
const hw_cache_n = 2048;
/// Exact 1-bit-per-PFN physical-frame bitmaps covering 2 GiB of linear memory
/// (`524,288` × 4 KiB pages = 64 KiB per bitmap; pages >= 2 GiB fall back safely).
const phys_bitmap_pages: usize = 512 * 1024;
const phys_bitmap_words: usize = phys_bitmap_pages / 64;
/// Exact 1-bit-per-block RO-sealed bitmap covering all `Layout.of(cpu_size_max).nblocks`
/// (`65,536` blocks = 8 KiB).
const block_bitmap_words: usize = (block_ways * (nsets_default << 1)) / 64;
/// The tenured ring's size in ops (the nursery has the rest, 275K): it holds
/// the compiled set of one run of a Bun-based program, and a smaller
/// nursery made npm slower (a64/performance.md, Tenured ring).
pub const ten_default = 128 * 1024;
/// Tenured ops are numbered on from Priv.nursery for good (Block.op; the
/// ring position is that number modulo the ring's size, `opIndex`), so a
/// number names one copy and a module's member check (jitcore.zig,
/// checkedEntry) never mistakes a later copy for the one it was emitted
/// from. Past this number every tenured block is dropped and the numbering
/// starts again (`resetTenured`).
const ten_renumber: u32 = 0xf000_0000;
/// Block.op of a block whose ops were discarded by a nursery or tenured
/// reset: its pc, host and compile countdown stay (a re-decode of the same
/// pc and host takes the countdown over), and it is never revalidated.
pub const op_gone: u32 = std.math.maxInt(u32);
/// Code-page marks: `nmarks` entries in sets of `mark_ways`, keyed by host
/// page (`markChunks`).
pub const nmarks = 4096;
pub const mark_ways = 8;
const no_tgen = std.math.maxInt(u64);

const a64_state = @import("../a64/state.zig");
const a64_tier = @import("../a64/tier.zig");
/// One slot of the op arena; the ISA views the arena as its own 16-byte
/// op type (`opArena`).
pub const Slot = extern struct { lo: u64, hi: u64 };
/// The ISA-neutral JIT core (block state, slots, cache hooks).
const jc = @import("jitcore.zig");

/// Bit 15 of `Block.end_off`: block instructions are contiguous (`pc + 4*k`),
/// enabling O(N/2) u64 `Blocks.validate` and O(1) `pcAt` without reading `Op`.
pub const block_flag_contiguous: u16 = 1 << 15;
/// Bit 14 of `Block.end_off`: warm nursery block already rescued once by ring wrap.
pub const block_flag_rescued: u16 = 1 << 14;
/// Low 13 bits of `Block.end_off`: page offset (`0..4096`) of `end_pc` from `pc & ~0xfff`.
pub const block_end_off_mask: u16 = 0x1fff;

pub const Block = extern struct {
    pc: u64,
    tgen: u64,
    /// Host address of the first instruction.
    host: u64,
    /// 64-byte chunks of the page the block's instructions occupy.
    mask: u64,
    /// JIT tier (-Dkwemu-jit): compile countdown / compiled slot (see
    /// jitcore.zig); empty otherwise.
    jx: jc.BlockState = .{},
    op: u32,
    /// Page offset (`0..4096`) of `end_pc` from `pc & ~0xfff`, plus upper flag bits.
    end_off: u16 = 0,
    /// Ops (incl. a trailing `goto` when the block does not end in a jump).
    n: u8 = 0,
    /// Guest instructions.
    ninsn: u8 = 0,

    pub inline fn endPc(self: *const Block) u64 {
        return (self.pc & ~@as(u64, 0xfff)) +% @as(u64, self.end_off & block_end_off_mask);
    }

    pub inline fn setEndPc(self: *Block, end_pc: u64) void {
        const off: u16 = @intCast(end_pc -% (self.pc & ~@as(u64, 0xfff)));
        self.end_off = (self.end_off & ~block_end_off_mask) | off;
    }

    pub inline fn isContiguous(self: *const Block) bool {
        return (self.end_off & block_flag_contiguous) != 0;
    }
};

comptime {
    std.debug.assert(@sizeOf(Block) == (if (jc.enabled) 48 else 40));
}

/// A page's code mark: `key` is the host page | 1, with the count of stores
/// that missed its marked chunks in `miss_bits` (`codeStore`); `mask` has a
/// bit per 64-byte chunk that holds decoded code (0: the way is free).
const Mark = extern struct { key: u64, mask: u64 };
/// After this many stores into a page that hit none of its marked chunks,
/// `codeStore` checks whether any block of the page can still run
/// (`staleMarks`).
pub const mark_misses = 255;
const miss_one: u64 = 1 << 4;
const miss_bits: u64 = mark_misses * miss_one;
comptime {
    std.debug.assert(miss_bits & 1 == 0 and miss_bits >> page_shift == 0);
}

pub const stats_on = @import("kwemu_options").stats;

/// Room for this many op kinds (the ISA's op enum, A64: ops.H) in the
/// per-op counters below.
pub const max_ops = 192;

pub const Stats = extern struct {
    lookups_slow: u64 = 0,
    revalidated: u64 = 0,
    decoded: u64 = 0,
    resets: u64 = 0,
    blocks: u64 = 0,
    block_insns: u64 = 0,
    single_steps: u64 = 0,
    walks_r: u64 = 0,
    walks_w: u64 = 0,
    walks_x: u64 = 0,
    generic_ops: u64 = 0,
    /// Executed ops per handler (ops.H); with the JIT tier, interpreted
    /// ops only. Room for `max_ops` kinds; A64 keeps further counters in
    /// the unused tail (tier.zig `Ar`). harness.zig reads this layout.
    op_hist: [max_ops]u64 = @splat(0),
    /// JIT tier counters; present only with -Dkwemu-stats, so the layout
    /// of struct kw_cpu without it is what it always was.
    jit: if (stats_on) JitStats else extern struct {} = .{},
};

pub const JitStats = extern struct {
    /// Instructions retired by compiled code, and hand-backs (compiled
    /// code returning "handed back at op k").
    insns: u64 = 0,
    handbacks: u64 = 0,
    /// Hand-backs per handler of the op handed back (ops.H).
    hb: [max_ops]u64 = @splat(0),
    /// A64: why instructions ran outside compiled code (tier.zig `Ax`).
    hb_gen: [40]u64 = @splat(0),
    /// How compiled code is entered and left, regions included (see jc.Jx).
    jx: [64]u64 = @splat(0),
    /// `generic` ops by word with the Rd and Rn fields cleared (A64,
    /// `countGenWord`): `gen_words_n` open-addressed entries of three words
    /// (the key | 1 << 32, executions, of those calls from compiled code);
    /// the last entry counts what finds no free entry.
    gen_words: [3 * gen_words_n]u64 = @splat(0),
};

pub const gen_words_n = 256;

/// -Dkwemu-stats: count one execution of the `generic` op `raw` in
/// JitStats.gen_words, or (`from_jit`) one call of it from compiled code.
pub fn countGenWord(cpu: *Cpu, raw: u32, from_jit: bool) void {
    if (!stats_on) return;
    const t = &cpu.priv.stats.jit.gen_words;
    const key = @as(u64, raw & 0xffff_fc00) | 1 << 32;
    const hash = (raw >> 10) *% 0x9e37_79b1;
    var i: usize = @intCast(hash >> @clz(@as(u32, gen_words_n - 1)));
    var probes: usize = 0;
    while (true) : (probes += 1) {
        if (probes == 16) {
            i = gen_words_n - 1;
            break;
        }
        if (i == gen_words_n - 1) i = 0;
        if (t[3 * i] == key) break;
        if (t[3 * i] == 0) {
            t[3 * i] = key;
            break;
        }
        i += 1;
    }
    t[3 * i + 1 + @intFromBool(from_jit)] += 1;
}

pub inline fn count(cpu: *Cpu, comptime field: []const u8, n: u64) void {
    if (stats_on) @field(cpu.priv.stats, field) += n;
}

/// -Dkwemu-stats: block-cache counters in the unused tail of JitStats.hb
/// (`Gx.base + i`, past every op kind and before jitcore's `Cx`).
pub const Gx = struct {
    pub const base = 100;
    /// Stores that took the code-page path (`codeStore`), those that hit a
    /// marked chunk (the page's exec generations retired, the block ended),
    /// pages whose mark made room in a full set (`markChunks`), and exec-TLB
    /// entries retired by either.
    pub const cs_calls = 0;
    pub const cs_hits = 1;
    pub const mark_evictions = 2;
    pub const cs_retired = 3;
    /// Per nursery reset (summed): full mark sets / marked pages.
    pub const full_at_reset = 4;
    pub const marked_at_reset = 5;
    /// Block-table replacement (jitcore `victim`): a counting block lost its
    /// way to a new block while the other way was compiled, and the
    /// progress it lost; both ways compiled (a compiled block replaced);
    /// survivors halved and the progress halving took.
    pub const v_by_compiled = 6;
    pub const v_by_compiled_lost = 7;
    pub const v_both_compiled = 8;
    pub const v_halved = 9;
    pub const v_halved_lost = 10;
    /// retireAll calls; IC IVAU (icInvalidate) calls.
    pub const retire_all = 11;
    pub const ic_inval = 12;
    /// Interpreted instructions of blocks counting down, by log2 of the
    /// progress the block had made (`cd_n` buckets; A64 tier.zig
    /// countdownHist), and blocks whose progress crossed 2^15 / 2^16.
    pub const cross15 = 13;
    pub const cross16 = 14;
    pub const cd_hist = 15;
    pub const cd_n = 20;
    /// Pages whose stores missed their marked chunks `mark_misses` times
    /// (`staleMarks`): checked, and of those, marks dropped.
    pub const miss_checks = cd_hist + cd_n;
    pub const mark_drops = miss_checks + 1;
    /// While the caches can grow (`Grow`): blocks the tenured ring dropped,
    /// blocks copied to it that it had dropped before, and the most of
    /// those in one window; switches to the larger layout (`grow`), and
    /// `icount` at the last one.
    pub const ring_drops = mark_drops + 1;
    pub const ring_regens = ring_drops + 1;
    pub const window_regens_max = ring_regens + 1;
    pub const grows = window_regens_max + 1;
    pub const grow_icount = grows + 1;
    pub const end = grow_icount + 1;
};

pub inline fn gx(cpu: *Cpu, i: usize, n: u64) void {
    if (stats_on) cpu.priv.stats.jit.hb[Gx.base + i] += n;
}

/// Emulator-private part of struct kw_cpu.
const Priv = extern struct {
    hart: core.Hart,
    fault_addr: u64,
    fault_access: u32,
    /// Set by a store that hit decoded code / by IC IVAU: end the block.
    smc: u32,
    gen: u64,
    /// Next free op of the nursery / end of the nursery (= start of the
    /// tenured ring) / the ring's next free and oldest used op (numbers, see
    /// `ten_renumber`) / its size - 1 (a power of two; tests shrink both
    /// parts).
    ops_used: u64,
    nursery: u64,
    /// FIFO ring nursery state: oldest live record offset, live slots, and
    /// capacity snapshot (detects external `priv.nursery` shrinks in tests).
    nur_tail: u64,
    nur_live: u64,
    nur_cap: u64,
    ten_head: u64,
    ten_tail: u64,
    ten_mask: u64,
    /// Counters, maintained only with -Dkwemu-stats (see `Stats`).
    stats: Stats,
    tlb_r: [dtlb_n]Tlb,
    tlb_w: [dtlb_n]Tlb,
    dlog: DLog,
    wrmap: WRmap,
    xlog: XLog,
    tlb_x: [2 * tlb_n]XTlb,
    marks: [nmarks]Mark,
    /// Where the arrays after `Cpu` lie and how long they are.
    lay: Layout,
    grow: Grow,
    /// The bytes of a compiled load that crossed a page end (`jitLoadSplit`).
    split: if (jc.enabled and !jc.ir_only) [jc.split_max / 8]u64 else [0]u64,
    /// Hardware MMU (`CAP_HW_MMU`, memory 1): base address of the 1 MiB + 2 byte
    /// 4 KiB permission table in memory 0 (`0`: disabled), VA limit (`<= 4 GiB`),
    /// host alias granularity (`4096`/`16384`/`65536`), and dirty-chunk count.
    hw_perm_base: u64,
    hw_va_limit: u64,
    hw_gran: u32,
    hw_log_n: u32,
    /// Coarse 64 KiB dirty bitset (65,536 chunks across 4 GiB = 8 KiB) + fast log
    /// + exact per-PFN `phys_ever_writable` (monotonic, read by `.rodata` folding
    /// guards), `phys_cur_writable` (reclaimed on UP full TLB+HW flush),
    /// `phys_smc_tainted` (permanent for frames upgraded out of `phys_ro_sealed`),
    /// and `phys_ro_sealed` 1-bit bitmaps (2 GiB) + per-block `block_ro_sealed`
    /// bitmap + VA Bloom filter + active `memory 1` slot cache.
    ro_code_epoch: u64,
    ro_has_sealed: u32,
    hw_any_w_mapped: u8,
    hw_jit_entered: u8,
    hw_mapped_any: u8,
    _hw_flags_pad: u8,
    phys_cur_w_log_n: u32,
    _phys_w_pad: u32,
    hw_dirty: if (jc.enabled) [1024]u64 else [0]u64,
    hw_log: if (jc.enabled) [hw_log_cap]u16 else [0]u16,
    phys_cur_w_log: if (jc.enabled) [phys_cur_w_log_cap]u16 else [0]u16,
    phys_ever_writable: if (jc.enabled) [phys_bitmap_words]u64 else [0]u64,
    phys_cur_writable: if (jc.enabled) [phys_bitmap_words]u64 else [0]u64,
    phys_smc_tainted: if (jc.enabled) [phys_bitmap_words]u64 else [0]u64,
    phys_ro_sealed: if (jc.enabled) [phys_bitmap_words]u64 else [0]u64,
    block_ro_sealed: if (jc.enabled) [block_bitmap_words]u64 else [0]u64,
    ro_vpn_bloom: if (jc.enabled) [128]u64 else [0]u64,
    hw_map_cache: if (jc.enabled) [hw_cache_n]u64 else [0]u64,
    /// JIT tier bookkeeping (-Dkwemu-jit); empty otherwise.
    jit: jc.State,
    /// A64 (src/a64): exclusive-monitor extras, enabled features.
    a64: a64_state.Priv,
    /// The JIT's emission state while it emits a module (-Dkwemu-jit; empty
    /// otherwise): off the kernel stack.
    emit: jc.EmitArea,
};

inline fn hostLoad(comptime T: type, addr: u64) T {
    return std.mem.littleToNative(T, @as(*allowzero align(1) const T, @ptrFromInt(@as(usize, @intCast(addr)))).*);
}
inline fn hostStore(comptime T: type, addr: u64, v: T) void {
    @as(*allowzero align(1) T, @ptrFromInt(@as(usize, @intCast(addr)))).* = std.mem.nativeToLittle(T, v);
}
inline fn chunkMask(off: u64, len: u64) u64 {
    const lo: u6 = @intCast(off >> 6);
    const hi: u6 = @intCast((off + len - 1) >> 6);
    const top: u64 = if (hi == 63) std.math.maxInt(u64) else (@as(u64, 2) << hi) - 1;
    return top & ~((@as(u64, 1) << lo) - 1);
}
/// Low bits of pc discarded by `blockSet` (2: AArch64 instructions are 4-byte
/// aligned, so shifting by 1 left set bit 0 zero inside every 32 KiB window).
pub const block_pc_shift: u6 = 2;
/// What `blockSet` shifts pc's high part by: the low part's width in the
/// default block table. The larger table uses the same shift, so that it is
/// a constant.
pub const block_pc_hi_shift: u6 = block_pc_shift + @ctz(@as(u64, nsets_default));

/// The arrays whose length follows the size `kw_cpu_init` was given. They lie
/// after `Cpu` in this order: the block table (4 ways per set), the JIT's
/// pool entries, per block-table set the way the next new block replaces,
/// and the op arena. Offsets are bytes from the cpu.
pub const Layout = extern struct {
    /// Block-table sets - 1.
    set_mask: u32,
    nblocks: u32,
    /// JIT pool entries (jitcore.zig `PoolEntry`).
    npool: u32,
    /// Op slots: the nursery and the tenured ring (`ring`, a power of two).
    nops: u32,
    ring: u32,
    pool: u32,
    victim: u32,
    ops: u32,

    pub const blocks: usize = @sizeOf(Cpu);

    /// The tenured ring is the largest power of two of ops within a third
    /// of the size, and the JIT's pool grows with it (128 ops per entry).
    /// The block table doubles once, at 16 MiB. What is left goes to the
    /// nursery. The exec TLB keeps its size (.agents/a64/performance.md,
    /// Exec TLB).
    pub fn of(size: usize) Layout {
        const log2 = std.math.log2_int;
        const ring_shift: u5 = @intCast(log2(usize, size / 3) - log2(usize, cpu_size / 3));
        const table_shift: u5 = @intCast(@min(1, log2(usize, size / 4) - log2(usize, cpu_size / 4)));
        var l = grown(ring_shift, table_shift);
        // The default size keeps the op arena it always had.
        l.nops = @intCast(nops_default + (size - cpu_size - (l.ops - grown(0, 0).ops)) / @sizeOf(Slot));
        return l;
    }

    fn grown(ring_shift: u5, table_shift: u5) Layout {
        const nsets: u32 = nsets_default << table_shift;
        const npool: u32 = if (jc.enabled) jc.npool_default << ring_shift else 0;
        const pool: u32 = @intCast(blocks + block_ways * nsets * @sizeOf(Block));
        const victim: u32 = pool + npool * @sizeOf(jc.PoolEntry);
        return .{
            .set_mask = nsets - 1,
            .nblocks = block_ways * nsets,
            .npool = npool,
            .nops = 0,
            .ring = @as(u32, ten_default) << ring_shift,
            .pool = pool,
            .victim = victim,
            .ops = std.mem.alignForward(u32, victim + nsets, @alignOf(Slot)),
        };
    }
};

/// Growing the caches at run time. The kernel reserves `max` bytes and the
/// caches start with the layout of `cpu_size` (`Cpu.cache_size`). A
/// program whose hot code the tenured ring cannot hold keeps compiling
/// blocks the ring has just dropped; one whose code fits drops another
/// program's leftovers and never asks for them again. So the ring counts,
/// per `window` blocks it drops, how many blocks arrive that it dropped
/// before (it remembers a dropped block in `Cpu.dropped`), and at
/// `regens_to_grow` or more of them the CPU switches to the layout of `max`
/// (`Cpu.grow`), once and for good (.agents/a64/performance.md, Cache size,
/// has the ratios measured).
pub const Grow = extern struct {
    /// kw_cpu_init's `size`.
    max: u64,
    /// In the current window: blocks dropped, and dropped blocks that came back.
    drops: u32,
    regens: u32,
    /// A window reached `regens_to_grow`: `grow` at the next compile.
    due: u32,
    _: u32 = 0,

    pub const window = 256;
    pub const regens_to_grow = window / 4;
    /// Entries of `Cpu.dropped`: a block comes back a few thousand drops
    /// after its own on a compile, and an entry lasts until another dropped
    /// block takes it.
    pub const dropped_n = 16 * 1024;
};

pub const Cpu = extern struct {
    phys_base: u64,
    pgd: u64,
    irq_pending: ?*const volatile u32,
    budget: u64,
    icount: u64,
    ev: Event,
    /// 1 while kwemu compiles (jitcore.zig windowOpen): another CPU may then set
    /// `flush_all` instead of waiting for this one's flush.
    jit_busy: u32,
    flush_all: u32,
    /// The size whose layout the caches have: `cpu_size` while they can
    /// grow, then kw_cpu_init's `size`.
    cache_size: u64,
    /// Set by the caller while the bytes past `cache_size` are lent out
    /// (kw_emu.h, "Lending the reserve"): `cache_ask` instead of `grow`.
    cache_hold: u32,
    cache_ask: u32,
    priv: Priv,

    // ---- the arrays after the struct (`Layout`) -------------------------------

    inline fn after(self: *const Cpu, comptime T: type, off: usize) [*]T {
        return @ptrFromInt(@intFromPtr(self) + off);
    }

    pub inline fn blocks(self: *const Cpu) []Block {
        return self.after(Block, Layout.blocks)[0..self.priv.lay.nblocks];
    }

    /// Index of way 0 of pc's set (`block_ways` consecutive ways). Uses pc
    /// bits 2..27 cleanly across the sets of the default table.
    pub inline fn blockSet(self: *const Cpu, pc: u64) usize {
        return @intCast((((pc >> block_pc_shift) ^ (pc >> block_pc_hi_shift)) & self.priv.lay.set_mask) * block_ways);
    }

    // ---- TLB ------------------------------------------------------------------

    /// Clear software read/write/exec TLBs, reverse-map chains, transfer cache,
    /// and hardware-MMU mappings without discarding RO-sealed physical-page state.
    fn flushTlbOnly(self: *Cpu) void {
        const d = &self.priv.dlog;
        if (d.n <= dlog_len) {
            // Every valid data-TLB entry was logged at its fill, so clearing
            // the logged ones clears them all, and emptying the reverse-map
            // bucket of each logged write entry that is still valid empties
            // every chain.
            for (d.e[0..@intCast(d.n)]) |x| {
                const i: usize = x & 0x7fff;
                if (x >> 15 != 0) {
                    self.rmapEmpty(i);
                    self.priv.tlb_w[i].tag = invalid_tag;
                } else self.priv.tlb_r[i].tag = invalid_tag;
            }
        } else {
            // Volatile stores: keep LLVM from turning this into a memset call.
            inline for (.{ &self.priv.tlb_r, &self.priv.tlb_w }) |tlb| {
                const p: [*]volatile Tlb = tlb;
                for (0..dtlb_n) |i| p[i].tag = invalid_tag;
            }
            const h: [*]volatile u16 = &self.priv.wrmap.head;
            for (0..dtlb_n) |i| h[i] = 0;
        }
        d.n = 0;
        // Only `translate` fills an exec-TLB entry, and it logs the set.
        const xl = &self.priv.xlog;
        if (xl.n <= xlog_len) {
            for (xl.e[0..@intCast(xl.n)]) |set| {
                for (self.priv.tlb_x[2 * @as(usize, set) ..][0..2]) |*x| {
                    x.tag = invalid_tag;
                    x.gen = 0;
                    x.flags = 0;
                }
            }
        } else {
            const x: [*]volatile XTlb = &self.priv.tlb_x;
            for (0..2 * tlb_n) |i| {
                x[i].tag = invalid_tag;
                x[i].gen = 0;
                x[i].flags = 0;
            }
        }
        xl.n = 0;
        if (jc.enabled) {
            jc.clearXfer(self);
            self.hwFlushAll();
            // Both `tlb_w` and `hw_perm` are now 100% empty on this CPU. On UP
            // (`!core.smp` or `cap_up`), zero live writable mappings exist, so
            // reclaim `phys_cur_writable` (recycled heap/stack frames can now
            // RO-seal cleanly as ELF `.text` pages), while keeping
            // `phys_smc_tainted` (real SMC pages) and `phys_ever_writable`
            // (`.rodata` constant-folding guards) intact.
            if (!core.smp or (self.priv.jit.caps & jc.cap_up != 0)) {
                self.clearPhysCurWritable();
            }
        }
        if (rmap_check) {
            self.rmapCheck();
            for (&self.priv.tlb_x) |*x| if (x.tag != invalid_tag or x.gen != 0) @panic("flushAll: an exec-TLB entry outside the logged sets");
        }
    }

    pub fn flushAll(self: *Cpu) void {
        self.flushTlbOnly();
        if (jc.enabled and self.priv.ro_has_sealed != 0) {
            self.priv.ro_code_epoch +%= 1;
        }
    }

    pub fn flushRange(self: *Cpu, start: u64, end: u64) void {
        if (end <= start) return;
        const first = start >> page_shift;
        const last = (end - 1) >> page_shift;
        if (last - first >= flush_range_max) {
            // Large range (e.g. >= 1 MiB heap/arena `munmap`): flush all TLB
            // entries in O(logged), then upgrade ONLY RO-sealed blocks whose
            // VPN lies in `[first, last]` so non-executable data unmaps never
            // evict unrelated `.text` RO-sealed JIT slots.
            self.flushTlbOnly();
            if (jc.enabled and self.priv.ro_has_sealed != 0) {
                self.priv.ro_code_epoch +%= 1;
            }
            return;
        }
        var vpn = first;
        var xhit = false;
        var ro_hit = false;
        const check_ro = jc.enabled and self.priv.ro_has_sealed != 0;
        const perm_limit = self.priv.hw_va_limit >> page_shift;
        while (true) : (vpn += 1) {
            const i: usize = @intCast(vpn & (tlb_n - 1));
            const d: usize = dtlbIdx(vpn);
            if (self.priv.tlb_r[d].tag == vpn) self.priv.tlb_r[d].tag = invalid_tag;
            if (self.priv.tlb_w[d].tag & ~code_flag == vpn) {
                self.rmapUnlink(d);
                self.priv.tlb_w[d].tag = invalid_tag;
            }
            for (self.priv.tlb_x[2 * i ..][0..2]) |*x| {
                if (x.tag == vpn) {
                    if (x.flags & xtlb_ro_sealed != 0) ro_hit = true;
                    x.tag = invalid_tag;
                    x.gen = 0;
                    x.flags = 0;
                    xhit = true;
                }
            }
            if (check_ro and !ro_hit) {
                if ((self.priv.hw_perm_base != 0 and vpn < perm_limit and
                    (self.hwPerm()[@intCast(vpn)] & hw_perm_ro_code) != 0) or
                    self.roVpnMaybeSealed(vpn))
                {
                    ro_hit = true;
                }
            }
            if (jc.enabled and !xhit and jc.xferHasPage(self, vpn)) xhit = true;
            if (vpn == last) break;
        }
        if (ro_hit and jc.enabled) self.upgradeRoToSmcRange(first, last);
        if ((xhit or ro_hit) and jc.enabled) self.dropXferByVpnRange(first, last);
        if (jc.enabled) {
            jc.clearRas(self);
            self.hwFlushRange(start, end);
        }
        if (rmap_check) self.rmapCheck();
    }

    /// Drop only `State.xfer` entries whose target virtual page lies in
    /// `[first, last]` (page-scoped invalidation for `flushRange` / `mprotect`,
    /// preserving hot RO-runtime transfer entries on unrelated pages).
    fn dropXferByVpnRange(self: *Cpu, first: u64, last: u64) void {
        if (!jc.enabled) return;
        jc.dropRasByVpnRange(self, first, last);
        const st = &self.priv.jit;
        st.xfer_epoch +%= 1;
        const n = st.xfer_log_n;
        if (n == 0) return;
        if (n <= st.xfer_log.len) {
            for (st.xfer_log[0..n]) |s| {
                const epc: u64 = if (s == 0) std.math.maxInt(u64) ^ 4 else std.math.maxInt(u64);
                const set = &st.xfer[s];
                inline for (0..jc.xfer_ways) |w| {
                    const pc = set[w].pc;
                    if (pc != epc) {
                        const vpn = pc >> page_shift;
                        if (vpn >= first and vpn <= last) set[w].pc = epc;
                    }
                }
            }
        } else {
            for (0..jc.xfer_sets) |s| {
                const epc: u64 = if (s == 0) std.math.maxInt(u64) ^ 4 else std.math.maxInt(u64);
                const set = &st.xfer[s];
                inline for (0..jc.xfer_ways) |w| {
                    const pc = set[w].pc;
                    if (pc != epc) {
                        const vpn = pc >> page_shift;
                        if (vpn >= first and vpn <= last) set[w].pc = epc;
                    }
                }
            }
        }
    }

    /// Drop only `State.xfer` entries whose target block lives on physical
    /// `host_page` (PIPT page-scoped invalidation for `codeStore`, `icInvalidate`,
    /// and `upgradeRoToSmcPfn`, keeping unrelated RO-runtime entries hot).
    fn dropXferByHostPage(self: *Cpu, host_page: u64) void {
        if (!jc.enabled) return;
        jc.dropRasByHostPage(self, host_page);
        const st = &self.priv.jit;
        st.xfer_epoch +%= 1;
        const n = st.xfer_log_n;
        if (n == 0) return;
        const cpu_addr = @intFromPtr(self);
        if (n <= st.xfer_log.len) {
            for (st.xfer_log[0..n]) |s| {
                const epc: u64 = if (s == 0) std.math.maxInt(u64) ^ 4 else std.math.maxInt(u64);
                const set = &st.xfer[s];
                inline for (0..jc.xfer_ways) |w| {
                    const pc = set[w].pc;
                    if (pc != epc) {
                        const b: *const Block = @ptrFromInt(cpu_addr + ((set[w].info & jc.xfer_boff_mask) << 3));
                        if (b.pc != pc or (b.host & ~page_mask) == host_page) set[w].pc = epc;
                    }
                }
            }
        } else {
            for (0..jc.xfer_sets) |s| {
                const epc: u64 = if (s == 0) std.math.maxInt(u64) ^ 4 else std.math.maxInt(u64);
                const set = &st.xfer[s];
                inline for (0..jc.xfer_ways) |w| {
                    const pc = set[w].pc;
                    if (pc != epc) {
                        const b: *const Block = @ptrFromInt(cpu_addr + ((set[w].info & jc.xfer_boff_mask) << 3));
                        if (b.pc != pc or (b.host & ~page_mask) == host_page) set[w].pc = epc;
                    }
                }
            }
        }
    }

    // ---- exact per-PFN RO `.text` zero-SMC state (`CAP_RO_ZERO_SMC`) --------

    inline fn physEverWritable(self: *const Cpu, host_page: u64) bool {
        if (!jc.enabled) return true;
        const pfn = host_page >> page_shift;
        if (pfn >= phys_bitmap_pages) return true;
        const w: usize = @intCast(pfn >> 6);
        const bit = @as(u64, 1) << @intCast(pfn & 63);
        return ((self.priv.phys_cur_writable[w] | self.priv.phys_smc_tainted[w]) & bit) != 0;
    }

    inline fn clearPhysCurWritable(self: *Cpu) void {
        if (!jc.enabled) return;
        const n = self.priv.phys_cur_w_log_n;
        if (n == 0) return;
        if (n <= phys_cur_w_log_cap) {
            for (self.priv.phys_cur_w_log[0..n]) |w| {
                self.priv.phys_cur_writable[w] = 0;
            }
        } else {
            const cw: [*]volatile u64 = &self.priv.phys_cur_writable;
            for (0..phys_bitmap_words) |i| cw[i] = 0;
        }
        self.priv.phys_cur_w_log_n = 0;
    }

    inline fn physIsRoSealed(self: *const Cpu, host_page: u64) bool {
        if (!jc.enabled) return false;
        const pfn = host_page >> page_shift;
        if (pfn >= phys_bitmap_pages) return false;
        return (self.priv.phys_ro_sealed[@intCast(pfn >> 6)] & (@as(u64, 1) << @intCast(pfn & 63))) != 0;
    }

    inline fn roBloomBit(h: u64) struct { w: usize, m: u64 } {
        return .{ .w = @intCast((h >> 6) & 127), .m = @as(u64, 1) << @intCast(h & 63) };
    }

    inline fn roVpnMark(self: *Cpu, vpn: u64) void {
        if (!jc.enabled) return;
        const b1 = roBloomBit(vpn);
        const b2 = roBloomBit((vpn >> 13) ^ ((vpn *% 0x9e37_79b9_7f4a_7c15) >> 51));
        const b3 = roBloomBit((vpn >> 26) ^ ((vpn *% 0xbf58_476d_1ce4_e5b9) >> 51));
        self.priv.ro_vpn_bloom[b1.w] |= b1.m;
        self.priv.ro_vpn_bloom[b2.w] |= b2.m;
        self.priv.ro_vpn_bloom[b3.w] |= b3.m;
    }

    inline fn roVpnMaybeSealed(self: *const Cpu, vpn: u64) bool {
        if (!jc.enabled) return false;
        const b1 = roBloomBit(vpn);
        if (self.priv.ro_vpn_bloom[b1.w] & b1.m == 0) return false;
        const b2 = roBloomBit((vpn >> 13) ^ ((vpn *% 0x9e37_79b9_7f4a_7c15) >> 51));
        if (self.priv.ro_vpn_bloom[b2.w] & b2.m == 0) return false;
        const b3 = roBloomBit((vpn >> 26) ^ ((vpn *% 0xbf58_476d_1ce4_e5b9) >> 51));
        return (self.priv.ro_vpn_bloom[b3.w] & b3.m) != 0;
    }

    pub inline fn isBlockRoSealed(self: *const Cpu, b: *const Block) bool {
        if (!jc.enabled) return false;
        const idx: usize = @intCast((@intFromPtr(b) - @intFromPtr(self.blocks().ptr)) / @sizeOf(Block));
        return (self.priv.block_ro_sealed[idx >> 6] & (@as(u64, 1) << @intCast(idx & 63))) != 0;
    }

    inline fn setBlockRoSealed(self: *Cpu, b: *const Block, sealed: bool) void {
        if (!jc.enabled) return;
        const idx: usize = @intCast((@intFromPtr(b) - @intFromPtr(self.blocks().ptr)) / @sizeOf(Block));
        const bit = @as(u64, 1) << @intCast(idx & 63);
        if (sealed) {
            self.priv.block_ro_sealed[idx >> 6] |= bit;
        } else {
            self.priv.block_ro_sealed[idx >> 6] &= ~bit;
        }
    }

    inline fn hwMarkDirtyChunk(self: *Cpu, va: u64) void {
        if (!jc.enabled) return;
        const ch: usize = @intCast(va >> 16);
        const word = ch >> 6;
        const bit = @as(u64, 1) << @intCast(ch & 63);
        if (self.priv.hw_dirty[word] & bit == 0) {
            self.priv.hw_dirty[word] |= bit;
            if (self.priv.hw_log_n < hw_log_cap) self.priv.hw_log[self.priv.hw_log_n] = @intCast(ch);
            self.priv.hw_log_n +|= 1;
        }
    }

    inline fn markPhysRoSealed(self: *Cpu, host_page: u64, vpn: u64) void {
        if (!jc.enabled) return;
        const pfn = host_page >> page_shift;
        if (pfn >= phys_bitmap_pages) return;
        self.priv.phys_ro_sealed[@intCast(pfn >> 6)] |= @as(u64, 1) << @intCast(pfn & 63);
        self.priv.ro_has_sealed = 1;
        self.roVpnMark(vpn);
        if (self.priv.hw_perm_base != 0 and (vpn << page_shift) < self.priv.hw_va_limit) {
            self.hwMarkDirtyChunk(vpn << page_shift);
            self.hwPerm()[@intCast(vpn)] |= hw_perm_ro_code;
        }
    }

    /// Record that physical frame `host_page` has (or had) a writable mapping.
    /// If it was previously RO-sealed, atomically upgrade it to full SMC tracking
    /// BEFORE any store executes!
    inline fn markPhysWritable(self: *Cpu, host_page: u64) void {
        if (!jc.enabled) return;
        const pfn = host_page >> page_shift;
        if (pfn >= phys_bitmap_pages) return;
        const w: usize = @intCast(pfn >> 6);
        const bit = @as(u64, 1) << @intCast(pfn & 63);
        self.priv.phys_ever_writable[w] |= bit;
        if (self.priv.phys_cur_writable[w] == 0) {
            if (self.priv.phys_cur_w_log_n < phys_cur_w_log_cap) {
                self.priv.phys_cur_w_log[self.priv.phys_cur_w_log_n] = @intCast(w);
            }
            self.priv.phys_cur_w_log_n +|= 1;
        }
        self.priv.phys_cur_writable[w] |= bit;
        if (self.priv.phys_ro_sealed[w] & bit != 0) {
            self.upgradeRoToSmcPfn(host_page & ~page_mask);
        }
    }

    /// Drop compiled JIT slots referencing `b` (an RO-sealed block transitioning
    /// to SMC tracking) without touching unrelated RO-sealed runtime `.text` slots.
    inline fn dropRoSealedBlock(self: *Cpu, b: *Block) void {
        if (!jc.enabled) return;
        const was_compiled = b.jx.st >= jc.compiled;
        jc.drop(self, b);
        if (was_compiled and self.priv.jit.threshold != jc.never) {
            b.jx.st = self.priv.jit.threshold;
            b.jx.hits = 0;
        }
    }

    /// Atomic page-scoped trap-upgrade for a physical page `host_page` that
    /// transitioned from RO-sealed to SMC-tracked (dual-mapped RW alias, COW
    /// break, `mprotect`, or `IC IVAU`). Evicts ONLY RO-sealed JIT slots that
    /// reference blocks on `host_page` — leaving all unrelated RO-sealed runtime
    /// `.text` slots intact.
    noinline fn upgradeRoToSmcPfn(self: *Cpu, host_page: u64) void {
        @branchHint(.cold);
        if (!jc.enabled) return;
        const pfn = host_page >> page_shift;
        if (pfn < phys_bitmap_pages) {
            const w: usize = @intCast(pfn >> 6);
            const bit = @as(u64, 1) << @intCast(pfn & 63);
            self.priv.phys_ever_writable[w] |= bit;
            self.priv.phys_smc_tainted[w] |= bit;
            self.priv.phys_ro_sealed[w] &= ~bit;
        }
        self.retireExecPage(host_page, true);
        const perm_limit = self.priv.hw_va_limit >> page_shift;
        const bs = self.blocks();
        const nwords = bs.len >> 6;
        var any_mark = false;
        for (0..nwords) |bw| {
            var bits = self.priv.block_ro_sealed[bw];
            while (bits != 0) {
                const bit_idx: u6 = @intCast(@ctz(bits));
                bits &= bits - 1;
                const idx = (bw << 6) | bit_idx;
                const b = &bs[idx];
                if (b.pc == std.math.maxInt(u64) or b.op == op_gone) {
                    self.priv.block_ro_sealed[bw] &= ~(@as(u64, 1) << bit_idx);
                    continue;
                }
                if ((b.host & ~page_mask) != host_page) continue;
                self.priv.block_ro_sealed[bw] &= ~(@as(u64, 1) << bit_idx);
                const bvpn = b.pc >> page_shift;
                if (self.priv.hw_perm_base != 0 and bvpn < perm_limit) {
                    self.hwPerm()[@intCast(bvpn)] &= ~hw_perm_ro_code;
                }
                self.dropRoSealedBlock(b);
                if (self.markChunks(host_page, b.mask)) any_mark = true;
            }
        }
        if (any_mark) {
            self.rmapFlag(host_page);
            if (self.priv.hw_perm_base != 0) self.hwMarkCode(host_page);
            if (rmap_check) self.rmapCheck();
        }
        self.dropXferByHostPage(host_page);
        self.priv.ro_code_epoch +%= 1;
    }

    /// Scan `block_ro_sealed` in O(block_bitmap_words) and atomically upgrade
    /// every RO-sealed physical page having a block with `bvpn in [first, last]`.
    /// Safe for arbitrarily large ranges (e.g. multi-GiB `munmap`) without
    /// walking per-VPN `hw_perm` entries.
    fn pteIsWritable(self: *const Cpu, va: u64) bool {
        if (va >> 48 != 0) return false;
        var table = self.pgd;
        var level: u6 = 3;
        while (true) : (level -= 1) {
            const idx = (va >> (page_shift + 9 * @as(u6, level))) & 511;
            const e = hostLoad(u64, self.phys_base +% table +% idx * 8);
            if (e & pte_v == 0) return false;
            if (e & (pte_r | pte_w | pte_x) != 0) {
                return level == 0 and (e & pte_w != 0);
            }
            if (level == 0) return false;
            table = ((e >> 10) & ppn_mask) << page_shift;
        }
    }

    /// Read-only page-table check for `validateRoSlot`: true iff `va` currently maps
    /// read-only executable (`pte_x | pte_u | pte_a`, `!pte_w`) to exact host address
    /// `expected_host` and its PFN has never been writable.
    pub fn checkRoExecHost(self: *const Cpu, va: u64, expected_host: u64) bool {
        if (va >> 48 != 0) return false;
        var table = self.pgd;
        var level: u6 = 3;
        const pte: u64 = while (true) : (level -= 1) {
            const idx = (va >> (page_shift + 9 * @as(u6, level))) & 511;
            const e = hostLoad(u64, self.phys_base +% table +% idx * 8);
            if (e & pte_v == 0) return false;
            if (e & (pte_r | pte_w | pte_x) != 0) {
                if (level != 0) return false;
                break e;
            }
            if (level == 0) return false;
            table = ((e >> 10) & ppn_mask) << page_shift;
        };
        if (pte & (pte_x | pte_u | pte_a) != (pte_x | pte_u | pte_a)) return false;
        if (pte & pte_w != 0) return false;
        const host_page = self.phys_base +% (((pte >> 10) & ppn_mask) << page_shift);
        if (host_page != (expected_host & ~page_mask)) return false;
        return !self.physEverWritable(host_page);
    }

    noinline fn upgradeRoToSmcRangeBlocks(self: *Cpu, first: u64, last: u64, tlb_flushed_all: bool) void {
        @branchHint(.cold);
        if (!jc.enabled) return;
        const bs = self.blocks();
        const nwords = bs.len >> 6;
        for (0..nwords) |bw| {
            var bits = self.priv.block_ro_sealed[bw];
            while (bits != 0) {
                const bit_idx: u6 = @intCast(@ctz(bits));
                bits &= bits - 1;
                const idx = (bw << 6) | bit_idx;
                const b = &bs[idx];
                if (b.pc == std.math.maxInt(u64) or b.op == op_gone) {
                    self.priv.block_ro_sealed[bw] &= ~(@as(u64, 1) << bit_idx);
                    continue;
                }
                const bvpn = b.pc >> page_shift;
                if (bvpn < first or bvpn > last) continue;
                if (self.pteIsWritable(b.pc)) {
                    if (self.priv.block_ro_sealed[bw] & (@as(u64, 1) << bit_idx) == 0) continue;
                    self.upgradeRoToSmcPfn(b.host & ~page_mask);
                } else if (!tlb_flushed_all) {
                    // Small range unmap/remap where unrelated pages stayed in `tlb_x`:
                    // drop only cross-page RO slots touching this flushed page so no
                    // stale cross-page edge from an unflushed page can reach it.
                    jc.dropRoCrossIfCompiled(self, b);
                }
            }
        }
    }

    /// Atomic page-scoped trap-upgrade for a VA range `[first, last]` flushed by
    /// `mprotect` / `munmap` / `mmap` overwrite. False positives from the
    /// `ro_vpn_bloom` filter do zero evictions and leave unrelated RO-sealed
    /// runtime `.text` slots untouched.
    noinline fn upgradeRoToSmcRange(self: *Cpu, first: u64, last: u64) void {
        @branchHint(.cold);
        if (!jc.enabled) return;
        const perm_limit = self.priv.hw_va_limit >> page_shift;
        if (self.priv.hw_perm_base != 0) {
            const perm = self.hwPerm();
            var vpn = first;
            while (true) : (vpn += 1) {
                if (vpn < perm_limit) perm[@intCast(vpn)] &= ~hw_perm_ro_code;
                if (vpn == last) break;
            }
        }
        self.upgradeRoToSmcRangeBlocks(first, last, false);
    }

    fn clearRoSealedState(self: *Cpu) void {
        if (!jc.enabled) return;
        const bs: [*]volatile u64 = &self.priv.block_ro_sealed;
        for (0..block_bitmap_words) |i| bs[i] = 0;
        const ps: [*]volatile u64 = &self.priv.phys_ro_sealed;
        for (0..phys_bitmap_words) |i| ps[i] = 0;
        const vb: [*]volatile u64 = &self.priv.ro_vpn_bloom;
        for (0..128) |i| vb[i] = 0;
        self.priv.ro_has_sealed = 0;
    }

    // ---- hardware MMU (`CAP_HW_MMU`, memory 1) ------------------------------

    const HwSlotInfo = struct {
        host_base: u64,
        block_prot: u64,
        sub_perm: [16]u8,
    };

    inline fn hwPerm(self: *const Cpu) [*]volatile u8 {
        return @ptrFromInt(@as(usize, @intCast(self.priv.hw_perm_base)));
    }

    inline fn hwCacheIdx(self: *const Cpu, va_base: u64) usize {
        return @intCast((va_base >> @intCast(@ctz(self.priv.hw_gran))) & (hw_cache_n - 1));
    }

    inline fn hwCacheKey(va_base: u64, host_base: u64, prot: u64) u64 {
        return ((va_base >> page_shift) << 44) | (((host_base >> page_shift) & 0xffff_ffff) << 12) | prot;
    }

    /// Inspect the `hw_gran`-aligned VA slot at `va_base` in the current page table.
    /// For `hw_gran == 4096`, uses the single-page fast path.
    /// For `hw_gran > 4096` (e.g. 16 KiB on Apple Silicon), uses majority-bucket
    /// selection across aligned `host_base = host_p - k * 4096` candidates so a
    /// minority of misaligned or fragmented 4 KiB outlier subpages keep
    /// `sub_perm[k] = 0` (routed to SwDtlb) while the aligned majority runs at
    /// full hardware `guest_va` speed.
    fn hwInspectSlot(self: *Cpu, va_base: u64, pref_sub: ?usize) ?HwSlotInfo {
        const g: u64 = self.priv.hw_gran;
        if (g < page_size or g > 16 * page_size) return null;
        if (va_base + g > self.priv.hw_va_limit) return null;
        const n_pages: usize = @intCast(g >> page_shift);
        var table = self.pgd;
        var level: u6 = 3;
        while (level > 0) : (level -= 1) {
            const idx = (va_base >> (page_shift + 9 * @as(u6, level))) & 511;
            const e = hostLoad(u64, self.phys_base +% table +% idx * 8);
            if (e & pte_v == 0 or e & (pte_r | pte_w | pte_x) != 0) return null;
            table = ((e >> 10) & ppn_mask) << page_shift;
        }
        const idx0: usize = @intCast((va_base >> page_shift) & 511);
        const l0_base = self.phys_base +% table;
        var sub_perm: [16]u8 = @splat(0);

        const guard_page_mode = if (comptime jc.enabled) (self.priv.jit.caps & jc.cap_hw_mmu_guard_page != 0) else false;

        // 4 KiB fast path (untouched single-page behavior; exact prot when guard_page_mode).
        if (n_pages == 1) {
            const e = hostLoad(u64, l0_base +% idx0 * 8);
            if (e & pte_v == 0) return null;
            if (e & pte_u == 0) return null;
            if (e & (pte_r | pte_w | pte_x) == 0) return null;
            if (e & (pte_w | pte_r) == pte_w) return null;
            const host_p = self.phys_base +% (((e >> 10) & ppn_mask) << page_shift);
            if (host_p & (g - 1) != 0) return null;
            var p: u8 = 0;
            var any_w = false;
            if (e & (pte_r | pte_a) == (pte_r | pte_a)) p |= 1;
            if (e & pte_w != 0) {
                any_w = true;
                self.markPhysWritable(host_p);
            }
            if (e & (pte_w | pte_a | pte_d) == (pte_w | pte_a | pte_d) and !self.isMarked(host_p)) p |= 2;
            if (guard_page_mode) {
                if (p & 1 == 0) return null;
                sub_perm[0] = p;
                return .{ .host_base = host_p, .block_prot = if (p & 2 != 0) 2 else 1, .sub_perm = sub_perm };
            }
            sub_perm[0] = p;
            return .{ .host_base = host_p, .block_prot = if (any_w) 2 else 1, .sub_perm = sub_perm };
        }

        // Exact hardware-protection invariant for coarse host granularity (`g > 4096`)
        // under `cap_hw_mmu_guard_page`: map the `g`-byte slot ONLY when ALL `n_pages`
        // sub-pages are contiguous, user-readable+accessed; grant `PROT_RW` (2) ONLY
        // when ALL `n_pages` are also writable+dirty+unmarked (else `PROT_R` = 1).
        if (guard_page_mode) {
            var host_base: u64 = 0;
            var all_w = true;
            for (0..n_pages) |k| {
                const e = hostLoad(u64, l0_base +% (idx0 + k) * 8);
                if (e & pte_v == 0) return null;
                if (e & pte_u == 0) return null;
                if (e & (pte_r | pte_w | pte_x) == 0) return null;
                if (e & (pte_w | pte_r) == pte_w) return null;
                if (e & (pte_r | pte_a) != (pte_r | pte_a)) return null;
                const host_p = self.phys_base +% (((e >> 10) & ppn_mask) << page_shift);
                if (k == 0) {
                    if (host_p & (g - 1) != 0) return null;
                    host_base = host_p;
                } else if (host_p != host_base + @as(u64, k) * page_size) {
                    return null;
                }
                if (e & pte_w != 0) {
                    self.markPhysWritable(host_p);
                }
                if (e & (pte_w | pte_a | pte_d) != (pte_w | pte_a | pte_d) or self.isMarked(host_p)) {
                    all_w = false;
                }
            }
            const perm_byte: u8 = if (all_w) 3 else 1;
            for (0..n_pages) |k| sub_perm[k] = perm_byte;
            return .{ .host_base = host_base, .block_prot = if (all_w) 2 else 1, .sub_perm = sub_perm };
        }

        // Coarse host granularity (`g > 4096`): majority-bucket selection.
        const no_cand: u64 = std.math.maxInt(u64);
        var cand: [16]u64 = @splat(no_cand);
        var ptes: [16]u64 = @splat(0);
        var hosts: [16]u64 = @splat(0);
        var has_perm: [16]bool = @splat(false);

        for (0..n_pages) |k| {
            const e = hostLoad(u64, l0_base +% (idx0 + k) * 8);
            if (e & pte_v == 0) continue; // unmapped neighbor: sub_perm[k] stays 0
            if (e & pte_u == 0) continue;
            if (e & (pte_r | pte_w | pte_x) == 0) continue;
            if (e & (pte_w | pte_r) == pte_w) continue;
            const host_p = self.phys_base +% (((e >> 10) & ppn_mask) << page_shift);
            const page_off = @as(u64, k) * page_size;
            if (host_p < page_off) continue;
            const cand_base = host_p - page_off;
            if (cand_base & (g - 1) != 0) continue;
            cand[k] = cand_base;
            ptes[k] = e;
            hosts[k] = host_p;
            has_perm[k] = (e & (pte_r | pte_a) == (pte_r | pte_a)) or
                (e & (pte_w | pte_a | pte_d) == (pte_w | pte_a | pte_d) and !self.isMarked(host_p));
        }

        const cached: u64 = if (comptime jc.enabled) self.priv.hw_map_cache[self.hwCacheIdx(va_base)] else 0;
        const owns_cache = cached != 0 and (cached >> 44) == (va_base >> page_shift);
        const cached_pfn: u64 = (cached >> 12) & 0xffff_ffff;

        var host_base: u64 = 0;
        var have_base = false;
        var best_cnt: u8 = 0;
        var best_cached = false;
        var best_pref = false;

        for (0..n_pages) |k| {
            const cand_base = cand[k];
            if (cand_base == no_cand or !has_perm[k]) continue;
            var cnt: u8 = 0;
            for (0..n_pages) |j| {
                if (cand[j] == cand_base and has_perm[j]) cnt += 1;
            }
            const is_cached = owns_cache and ((cand_base >> page_shift) & 0xffff_ffff) == cached_pfn;
            const is_pref = if (pref_sub) |ps| (ps < n_pages and cand[ps] == cand_base) else false;
            const better = !have_base or
                cnt > best_cnt or
                (cnt == best_cnt and ((is_cached and !best_cached) or (is_cached == best_cached and is_pref and !best_pref)));
            if (better) {
                host_base = cand_base;
                have_base = true;
                best_cnt = cnt;
                best_cached = is_cached;
                best_pref = is_pref;
            }
        }
        if (!have_base) return null;

        var any_w = false;
        for (0..n_pages) |k| {
            if (cand[k] != host_base) continue;
            const e = ptes[k];
            const host_p = hosts[k];
            var p: u8 = 0;
            if (e & (pte_r | pte_a) == (pte_r | pte_a)) p |= 1;
            if (e & pte_w != 0) {
                any_w = true;
                self.markPhysWritable(host_p);
            }
            if (e & (pte_w | pte_a | pte_d) == (pte_w | pte_a | pte_d) and !self.isMarked(host_p)) p |= 2;
            sub_perm[k] = p;
        }
        return .{ .host_base = host_base, .block_prot = if (any_w) 2 else 1, .sub_perm = sub_perm };
    }

    inline fn hwWritePerms(self: *Cpu, va_base: u64, host_base: u64, sub_perm: [16]u8, n_pages: usize) void {
        const perm = self.hwPerm();
        const vpn_base: usize = @intCast(va_base >> page_shift);
        for (0..n_pages) |k| {
            const p = sub_perm[k];
            const prev = perm[vpn_base + k];
            const keep_ro: u8 = if (p & 2 == 0) (prev & hw_perm_ro_code) else 0;
            perm[vpn_base + k] = p | keep_ro;
            if (p & 2 != 0) {
                self.priv.hw_any_w_mapped = 1;
                self.markPhysWritable(host_base + @as(u64, k) * page_size);
            }
        }
    }

    /// Clear all `memory 1` hardware mappings and dirty `hw_perm` bytes in O(mapped).
    fn hwFlushAll(self: *Cpu) void {
        if (!jc.enabled) return;
        self.priv.hw_jit_entered = 0;
        if (self.priv.hw_perm_base == 0 or self.priv.hw_log_n == 0) return;
        if (self.priv.hw_mapped_any != 0) {
            _ = jc.hostMmu(4, 0, 0, 0); // RESET
            self.priv.hw_mapped_any = 0;
        }
        const perm = self.hwPerm();
        const dirty: [*]volatile u64 = &self.priv.hw_dirty;
        const n = self.priv.hw_log_n;
        if (n <= hw_log_cap) {
            for (self.priv.hw_log[0..n]) |ch| {
                const base: usize = @as(usize, ch) << 4;
                for (0..16) |k| perm[base + k] = 0;
                dirty[ch >> 6] = 0;
            }
        } else {
            for (0..1024) |w| {
                var bits = dirty[w];
                if (bits == 0) continue;
                dirty[w] = 0;
                while (bits != 0) {
                    const b: u6 = @intCast(@ctz(bits));
                    bits &= bits - 1;
                    const base: usize = (w * 64 + b) << 4;
                    for (0..16) |k| perm[base + k] = 0;
                }
            }
        }
        self.priv.hw_any_w_mapped = 0;
        const mc: [*]volatile u64 = &self.priv.hw_map_cache;
        for (0..hw_cache_n) |i| mc[i] = 0;
        self.priv.hw_log_n = 0;
    }

    /// Reconcile or unmap `[start, end)` aligned outward to `hw_gran` in `memory 1`.
    /// When the slot's physical `host_base` and `block_prot` are unchanged (e.g.
    /// per-4 KiB A/D upgrades), refreshes `hw_perm` in place with ZERO OS syscalls!
    fn hwFlushRange(self: *Cpu, start: u64, end: u64) void {
        if (!jc.enabled) return;
        if (self.priv.hw_perm_base == 0 or self.priv.hw_gran == 0 or self.priv.hw_log_n == 0) return;
        if (start >= self.priv.hw_va_limit) return;
        const g: u64 = self.priv.hw_gran;
        const n_pages: usize = @intCast(g >> page_shift);
        const eff_end = @min(end, self.priv.hw_va_limit);
        const lo = start & ~(g - 1);
        const hi = @min((eff_end + g - 1) & ~(g - 1), self.priv.hw_va_limit);
        const perm = self.hwPerm();
        var va = lo;
        while (va < hi) : (va += g) {
            const ch: usize = @intCast(va >> 16);
            if (self.priv.hw_dirty[ch >> 6] & (@as(u64, 1) << @intCast(ch & 63)) == 0) continue;
            const vpn_base: usize = @intCast(va >> page_shift);
            var any = false;
            for (0..n_pages) |k| {
                if (perm[vpn_base + k] & 3 != 0) {
                    any = true;
                    break;
                }
            }
            if (!any) continue;
            const cidx = self.hwCacheIdx(va);
            const cached = self.priv.hw_map_cache[cidx];
            const owns_cache = cached != 0 and (cached >> 44) == (va >> page_shift);
            if (owns_cache) {
                if (self.hwInspectSlot(va, null)) |info| {
                    var any_new = false;
                    for (0..n_pages) |k| {
                        if (info.sub_perm[k] != 0) {
                            any_new = true;
                            break;
                        }
                    }
                    if (any_new) {
                        const want = hwCacheKey(va, info.host_base, info.block_prot);
                        if (cached == want) {
                            // Fast path: exact same physical folio & OS prot (A/D upgrade or
                            // sub-page perm change) — refresh `hw_perm` in place, 0 syscalls!
                            self.hwWritePerms(va, info.host_base, info.sub_perm, n_pages);
                            continue;
                        }
                        if ((cached & ~@as(u64, 3)) == (want & ~@as(u64, 3))) {
                            // Same physical folio, OS prot changed (R <-> RW, e.g. JIT
                            // `mprotect(RW <-> RX)`): PROTECT in place without wiping
                            // unrelated slots in `hw_map_cache`.
                            if (jc.hostMmu(3, va, g, info.block_prot) == 1) {
                                self.priv.hw_map_cache[cidx] = want;
                                self.hwWritePerms(va, info.host_base, info.sub_perm, n_pages);
                                continue;
                            }
                        }
                    }
                }
            }
            // Full unmap path (unmapped, remapped to new physical folio, or cache miss).
            // Never wipe an unrelated colliding slot in `hw_map_cache`.
            for (0..n_pages) |k| perm[vpn_base + k] &= hw_perm_ro_code;
            if (owns_cache) self.priv.hw_map_cache[cidx] = 0;
            _ = jc.hostMmu(2, va, g, 0); // UNMAP
            for (0..n_pages) |k| {
                const vpn = (va >> page_shift) + k;
                const d: usize = dtlbIdx(vpn);
                if (self.priv.tlb_r[d].tag == vpn) self.priv.tlb_r[d].tag = invalid_tag;
                if (self.priv.tlb_w[d].tag & ~code_flag == vpn) {
                    self.rmapUnlink(d);
                    self.priv.tlb_w[d].tag = invalid_tag;
                }
            }
        }
    }

    /// Physical page `host_page` just acquired decoded-code marks: clear bit 1
    /// (`W`) ONLY on `hw_perm` entries that alias `host_page` — checked in O(1)
    /// via `phys_ever_writable` and pinpointed via `hw_map_cache` so unrelated
    /// writable data pages (stack, heap, globals) keep both `hw_perm` W and
    /// their `tlb_w` entries intact. Falls back to slot-scoped clearing only on
    /// `hw_map_cache` collisions.
    fn hwMarkCode(self: *Cpu, host_page: u64) void {
        if (!jc.enabled) return;
        if (self.priv.hw_perm_base == 0 or self.priv.hw_gran == 0 or self.priv.hw_log_n == 0 or self.priv.hw_any_w_mapped == 0) return;
        if (!self.physEverWritable(host_page)) return;
        const pfn_exact = host_page >> (page_shift + 32) == 0;
        const target_pfn = (host_page >> page_shift) & 0xffff_ffff;
        const g: u64 = self.priv.hw_gran;
        const n_pages: usize = @intCast(g >> page_shift);
        const perm = self.hwPerm();
        var any_w_left = false;
        const n = self.priv.hw_log_n;
        if (n <= hw_log_cap) {
            for (self.priv.hw_log[0..n]) |ch| {
                if (self.hwMarkCodeChunk(perm, ch, g, n_pages, target_pfn, pfn_exact)) any_w_left = true;
            }
        } else {
            for (0..1024) |w| {
                var bits = self.priv.hw_dirty[w];
                while (bits != 0) {
                    const b: u6 = @intCast(@ctz(bits));
                    bits &= bits - 1;
                    if (self.hwMarkCodeChunk(perm, w * 64 + b, g, n_pages, target_pfn, pfn_exact)) any_w_left = true;
                }
            }
        }
        if (!any_w_left) self.priv.hw_any_w_mapped = 0;
    }

    fn hwMarkCodeChunk(self: *Cpu, perm: [*]volatile u8, ch: usize, g: u64, n_pages: usize, target_pfn: u64, pfn_exact: bool) bool {
        const guard_page_mode = if (comptime jc.enabled) (self.priv.jit.caps & jc.cap_hw_mmu_guard_page != 0) else false;
        const va_chunk: u64 = @as(u64, ch) << 16;
        const chunk_end: u64 = @min(va_chunk + (1 << 16), self.priv.hw_va_limit);
        var any_w_left = false;
        var va = va_chunk;
        while (va < chunk_end) : (va += g) {
            const vpn_base: usize = @intCast(va >> page_shift);
            var slot_has_w = false;
            for (0..n_pages) |k| {
                if (perm[vpn_base + k] & 2 != 0) {
                    slot_has_w = true;
                    break;
                }
            }
            if (!slot_has_w) continue;
            const cidx = self.hwCacheIdx(va);
            const cached = self.priv.hw_map_cache[cidx];
            const owns_cache = cached != 0 and (cached >> 44) == (va >> page_shift);
            if (pfn_exact and owns_cache) {
                const host_base_pfn = (cached >> 12) & 0xffff_ffff;
                if (target_pfn >= host_base_pfn and target_pfn < host_base_pfn + n_pages) {
                    if (guard_page_mode) {
                        // Hardware Guard Page mode: downgrade OS protection of the
                        // whole `g`-byte slot in `memory 1` from `PROT_RW` to `PROT_R`
                        // (or `UNMAP` on error) so zero-check JIT stores trap on SMC!
                        if (jc.hostMmu(3, va, g, 1) == 1) {
                            self.priv.hw_map_cache[cidx] = hwCacheKey(va, host_base_pfn << page_shift, 1);
                            for (0..n_pages) |k| perm[vpn_base + k] &= ~@as(u8, 2);
                        } else {
                            _ = jc.hostMmu(2, va, g, 0);
                            self.priv.hw_map_cache[cidx] = 0;
                            for (0..n_pages) |k| perm[vpn_base + k] &= hw_perm_ro_code;
                        }
                    } else {
                        const k: usize = @intCast(target_pfn - host_base_pfn);
                        perm[vpn_base + k] &= ~@as(u8, 2);
                    }
                }
                for (0..n_pages) |k| {
                    if (perm[vpn_base + k] & 2 != 0) {
                        any_w_left = true;
                        break;
                    }
                }
            } else {
                // Collision in `hw_map_cache`: clear W only for this slot and
                // unlink only its `tlb_w` entries so non-code pages refill cleanly.
                if (guard_page_mode) {
                    if (jc.hostMmu(3, va, g, 1) == 1) {
                        if (owns_cache) {
                            const host_base_pfn = (cached >> 12) & 0xffff_ffff;
                            self.priv.hw_map_cache[cidx] = hwCacheKey(va, host_base_pfn << page_shift, 1);
                        }
                    } else {
                        _ = jc.hostMmu(2, va, g, 0);
                        if (owns_cache) self.priv.hw_map_cache[cidx] = 0;
                    }
                }
                for (0..n_pages) |k| {
                    if (perm[vpn_base + k] & 2 != 0) {
                        perm[vpn_base + k] &= ~@as(u8, 2);
                        const vpn: u64 = vpn_base + k;
                        const d: usize = dtlbIdx(vpn);
                        if (self.priv.tlb_w[d].tag & ~code_flag == vpn) {
                            self.rmapUnlink(d);
                            self.priv.tlb_w[d].tag = invalid_tag;
                        }
                    }
                }
            }
        }
        return any_w_left;
    }

    /// Called once on the first JIT entry (`jc.enter` / `jc.enterXfer`) in this
    /// `pgd`: enables lazy `hwMapBlock()` fills in `translate()` and clears only
    /// the logged software data-TLB entries so hot pages touched during warmup
    /// map into `memory 1` on their first JIT access instead of handing back.
    /// Short interpreted `fork+exec` processes never enter JIT -> 0 OS remaps!
    pub noinline fn hwOnFirstJitEnter(self: *Cpu) void {
        if (!jc.enabled) return;
        self.priv.hw_jit_entered = 1;
        if (self.priv.hw_perm_base == 0 or self.priv.hw_gran == 0) return;
        const d = &self.priv.dlog;
        if (d.n <= dlog_len) {
            for (d.e[0..@intCast(d.n)]) |x| {
                const i: usize = x & 0x7fff;
                if (x >> 15 != 0) {
                    self.rmapEmpty(i);
                    self.priv.tlb_w[i].tag = invalid_tag;
                } else self.priv.tlb_r[i].tag = invalid_tag;
            }
        } else {
            inline for (.{ &self.priv.tlb_r, &self.priv.tlb_w }) |tlb| {
                const p: [*]volatile Tlb = tlb;
                for (0..dtlb_n) |i| p[i].tag = invalid_tag;
            }
            const h: [*]volatile u16 = &self.priv.wrmap.head;
            for (0..dtlb_n) |i| h[i] = 0;
        }
        d.n = 0;
    }

    /// Try to hardware-alias the `hw_gran`-aligned VA slot containing `va` into
    /// `memory 1` and populate per-4 KiB `hw_perm[vpn]` bytes (`0x01`=R, `0x02`=W+D+!code).
    /// On coarse hosts (`hw_gran > 4096`), opportunistically coalesces up to 4
    /// consecutive slots (64 KiB on macOS 16 KiB) with contiguous physical
    /// backing and matching `block_prot` into a single `MMU_OP_MAP` host call.
    noinline fn hwMapBlock(self: *Cpu, va: u64, access: core.Access) void {
        if (!jc.enabled) return;
        const vpn: usize = @intCast(va >> page_shift);
        const perm = self.hwPerm();
        const cur_p = perm[vpn];
        if (access == .read and (cur_p & 1) != 0) return;
        if (access == .write and (cur_p & 2) != 0) return;
        const g: u64 = self.priv.hw_gran;
        const n_pages: usize = @intCast(g >> page_shift);
        const va_base = va & ~(g - 1);
        const fault_sub: usize = @intCast((va >> page_shift) & (n_pages - 1));
        const info = self.hwInspectSlot(va_base, fault_sub) orelse return;
        const cidx = self.hwCacheIdx(va_base);
        const want = hwCacheKey(va_base, info.host_base, info.block_prot);
        const cached = self.priv.hw_map_cache[cidx];
        var slots: [4]HwSlotInfo = undefined;
        slots[0] = info;
        var n_slots: usize = 1;
        if (cached != want) {
            const prot_ok = (cached & ~@as(u64, 3)) == (want & ~@as(u64, 3)) and
                jc.hostMmu(3, va_base, g, info.block_prot) == 1;
            if (!prot_ok) {
                if (g > page_size) {
                    const pmd_base = va_base >> (page_shift + 9);
                    var i: usize = 1;
                    while (i < 4) : (i += 1) {
                        const off = @as(u64, i) * g;
                        const adj_va = va_base + off;
                        if (adj_va + g > self.priv.hw_va_limit) break;
                        if ((adj_va >> (page_shift + 9)) != pmd_base) break;
                        const want_host = std.math.add(u64, info.host_base, off) catch break;
                        const adj_cidx = self.hwCacheIdx(adj_va);
                        const adj_want = hwCacheKey(adj_va, want_host, info.block_prot);
                        if (self.priv.hw_map_cache[adj_cidx] == adj_want) break;
                        const adj_info = self.hwInspectSlot(adj_va, null) orelse break;
                        if (adj_info.host_base != want_host or adj_info.block_prot != info.block_prot) break;
                        slots[i] = adj_info;
                        n_slots = i + 1;
                    }
                }
                var map_ok = jc.hostMmu(1, va_base, info.host_base, ((@as(u64, n_slots) * g) << 8) | info.block_prot) == 1;
                if (!map_ok and n_slots > 1) {
                    n_slots = 1;
                    map_ok = jc.hostMmu(1, va_base, info.host_base, (g << 8) | info.block_prot) == 1;
                }
                if (!map_ok) {
                    if ((cached >> 44) == (va_base >> page_shift)) self.priv.hw_map_cache[cidx] = 0;
                    return;
                }
                self.priv.hw_mapped_any = 1;
            }
            for (0..n_slots) |s| {
                const s_va = va_base + @as(u64, s) * g;
                const s_info = slots[s];
                self.priv.hw_map_cache[self.hwCacheIdx(s_va)] = hwCacheKey(s_va, s_info.host_base, s_info.block_prot);
            }
        }
        for (0..n_slots) |s| {
            const s_va = va_base + @as(u64, s) * g;
            const s_info = slots[s];
            self.hwMarkDirtyChunk(s_va);
            self.hwWritePerms(s_va, s_info.host_base, s_info.sub_perm, n_pages);
        }
    }

    /// Drop a single target `pc` from `State.xfer` and `State.ras` in O(1).
    inline fn dropXferPc(self: *Cpu, pc: u64) void {
        if (!jc.enabled) return;
        jc.dropRasPc(self, pc);
        if (self.priv.jit.xfer_log_n == 0) return;
        const s = jc.xferSet(pc);
        const epc: u64 = if (s == 0) std.math.maxInt(u64) ^ 4 else std.math.maxInt(u64);
        const set = &self.priv.jit.xfer[s];
        if (set[0].pc == pc) set[0].pc = epc;
        if (set[1].pc == pc) set[1].pc = epc;
    }

    /// Bit index in `XTlb.flags` (`2..63`) for a block starting at page offset `off` (`0..4095`).
    inline fn xtlbOccBit(off: u64) u6 {
        const line: u6 = @intCast(off >> 6);
        return if (line < 60) line + 2 else if (line < 62) 62 else 63;
    }

    /// Convert a 64-bit cache-line mask (`0..63`) into the corresponding `XTlb.flags`
    /// occupancy bitmask (`bits 2..63`).
    inline fn linesToOccBits(lines: u64) u64 {
        var occ: u64 = (lines & ((@as(u64, 1) << 60) - 1)) << 2;
        if (lines & (@as(u64, 0b11) << 60) != 0) occ |= @as(u64, 1) << 62;
        if (lines & (@as(u64, 0b11) << 62) != 0) occ |= @as(u64, 1) << 63;
        return occ;
    }

    /// Record block `(pc, mask)` in its live `XTlb` entry's occupancy flags so
    /// `invalidateCodeLines` only scans occupied 16-set line buckets.
    pub inline fn recordExecBlock(self: *Cpu, pc: u64, mask: u64) void {
        const vpn = pc >> page_shift;
        const x = self.priv.tlb_x[2 * @as(usize, @intCast(vpn & (tlb_n - 1))) ..][0..2];
        const e: *XTlb = if (x[0].tag == vpn) &x[0] else if (x[1].tag == vpn) &x[1] else return;
        const off = pc & page_mask;
        const start_line_bit = @as(u64, 1) << @intCast(off >> 6);
        var add_flags: u64 = @as(u64, 1) << xtlbOccBit(off);
        if (mask != start_line_bit) add_flags |= xtlb_has_multiline;
        e.flags |= add_flags;
    }

    /// Occupancy bitmask (`XTlb.flags & xtlb_occ_mask`) of starting 64-byte
    /// cache lines with live blocks under `page_va`'s current exec-TLB entry.
    pub inline fn execOccMask(self: *const Cpu, page_va: u64) u64 {
        const vpn = page_va >> page_shift;
        const x = self.priv.tlb_x[2 * @as(usize, @intCast(vpn & (tlb_n - 1))) ..][0..2];
        if (x[0].tag == vpn and x[0].gen != 0) return x[0].flags & xtlb_occ_mask;
        if (x[1].tag == vpn and x[1].gen != 0) return x[1].flags & xtlb_occ_mask;
        return 0;
    }

    /// Retire every exec-TLB generation: each block is revalidated (same
    /// pc, host address and raw bits) before it runs again. Decoded code
    /// stays in the arena, so blocks that did not change cost one compare
    /// of their raw words.
    pub fn retireAll(self: *Cpu) void {
        gx(self, Gx.retire_all, 1);
        for (&self.priv.tlb_x) |*e| {
            if (e.gen != 0) {
                e.gen = self.newGen();
                e.flags &= xtlb_ro_sealed;
            }
        }
        if (jc.enabled) jc.clearXfer(self);
    }

    /// Whether physical page `host_page` currently holds any trusted decoded
    /// or compiled code on this CPU (either SMC-tracked marks or RO-sealed).
    pub inline fn hasCodeOnPage(self: *Cpu, host_page: u64) bool {
        if (jc.enabled and self.priv.ro_has_sealed != 0 and self.physIsRoSealed(host_page)) return true;
        return self.isMarked(host_page);
    }

    /// A64 IC IVAU (by VA, to the point of unification; the I-cache is PIPT
    /// as CTR_EL0 says): exact 64-byte cache-line (`va & ~63`) invalidation.
    /// Fast-skips in O(1) when the target page has no trusted code or the cache
    /// line has no marked blocks (e.g. fresh JIT buffer sweep before first
    /// execution, already invalidated by `codeStore`, or untouched neighbor
    /// lines). Evicts ONLY blocks intersecting `line_bit`, leaving unmodified
    /// hot blocks on other cache lines of the same 4 KiB page valid & compiled.
    pub fn icInvalidate(self: *Cpu, va: u64) void {
        gx(self, Gx.ic_inval, 1);
        const line_va = va & ~@as(u64, 63);
        const page = self.hostPageOf(line_va) orelse return;
        const line_bit = @as(u64, 1) << @intCast((line_va & page_mask) >> 6);
        if (jc.enabled and self.priv.ro_has_sealed != 0 and self.physIsRoSealed(page)) {
            self.upgradeRoToSmcPfn(page);
            if (self.markOf(page)) |m| m.mask &= ~line_bit;
            self.priv.smc = 1;
            return;
        }
        const m = self.markOf(page) orelse return;
        if (m.mask & line_bit == 0) return;
        m.mask &= ~line_bit;
        self.invalidateCodeLines(page, line_bit);
        self.priv.smc = 1;
    }

    /// Host address of the page mapped at `va` (any permission), without a
    /// fault or a TLB fill; null if it is not mapped. Checks `tlb_x`, `tlb_r`,
    /// and `tlb_w` (O(1) on freshly written JIT buffers) before walking `pgd`.
    fn hostPageOf(self: *Cpu, va: u64) ?u64 {
        const vpn = va >> page_shift;
        const x = self.priv.tlb_x[2 * @as(usize, @intCast(vpn & (tlb_n - 1))) ..][0..2];
        for (x) |e| if (e.tag == vpn) return (vpn << page_shift) +% e.add;
        const d = dtlbIdx(vpn);
        const r = self.priv.tlb_r[d];
        if (r.tag == vpn) return (vpn << page_shift) +% r.add;
        const w = self.priv.tlb_w[d];
        if (w.tag & ~code_flag == vpn) return (vpn << page_shift) +% w.add;
        if (va >> 48 != 0) return null;
        var table = self.pgd;
        var level: u6 = 3;
        while (true) : (level -= 1) {
            const e = hostLoad(u64, self.phys_base +% table +% ((va >> (page_shift + 9 * @as(u6, level))) & 511) * 8);
            if (e & pte_v == 0) return null;
            if (e & (pte_r | pte_w | pte_x) != 0) {
                if (level != 0) return null;
                return self.phys_base +% (((e >> 10) & ppn_mask) << page_shift);
            }
            if (level == 0) return null;
            table = ((e >> 10) & ppn_mask) << page_shift;
        }
    }

    /// Host address of `va` if the read TLB maps all `len` bytes from it
    /// within one page (else null: take the per-access path).
    pub inline fn readFast(self: *Cpu, va: u64, comptime len: u64) ?u64 {
        const e = &self.priv.tlb_r[dtlbIdx(va >> page_shift)];
        return if (e.tag == (va +% (len - 1)) >> page_shift) va +% e.add else null;
    }
    /// Host address of `va` if the write TLB maps all `len` bytes from it
    /// within one page and the page holds no decoded code (else null: take
    /// the per-access path, which tracks stores into code).
    pub inline fn writeFast(self: *Cpu, va: u64, comptime len: u64) ?u64 {
        const e = &self.priv.tlb_w[dtlbIdx(va >> page_shift)];
        return if (e.tag == (va +% (len - 1)) >> page_shift) va +% e.add else null;
    }
    pub inline fn hostRead(comptime T: type, addr: u64) T {
        return hostLoad(T, addr);
    }
    pub inline fn hostWrite(comptime T: type, addr: u64, v: T) void {
        hostStore(T, addr, v);
    }

    inline fn newGen(self: *Cpu) u64 {
        self.priv.gen += 1;
        return self.priv.gen;
    }

    // ---- page-table walk ----------------------------------------------------

    fn fault(self: *Cpu, va: u64, access: core.Access) core.Error {
        @branchHint(.cold);
        self.priv.fault_addr = va;
        self.priv.fault_access = @intFromEnum(access);
        return error.PageFault;
    }

    /// Walk the page table for `va` and fill the TLB. Returns the host
    /// address of the page.
    noinline fn translate(self: *Cpu, va: u64, access: core.Access) core.Error!u64 {
        switch (access) {
            .read => count(self, "walks_r", 1),
            .write => count(self, "walks_w", 1),
            .exec => count(self, "walks_x", 1),
        }
        // User addresses are the whole 48 bits the four levels index (as
        // arm64's TTBR0 with 48-bit VAs): no sign-extended upper half.
        if (va >> 48 != 0) return self.fault(va, access);
        var table = self.pgd;
        var level: u6 = 3;
        const pte: u64 = while (true) : (level -= 1) {
            const idx = (va >> (page_shift + 9 * @as(u6, level))) & 511;
            const e = hostLoad(u64, self.phys_base +% table +% idx * 8);
            if (e & pte_v == 0) return self.fault(va, access);
            if (e & (pte_r | pte_w | pte_x) != 0) {
                if (level != 0) return self.fault(va, access); // no superpages
                break e;
            }
            if (level == 0) return self.fault(va, access);
            table = ((e >> 10) & ppn_mask) << page_shift;
        };
        const need: u64 = switch (access) {
            .read => pte_r | pte_u | pte_a,
            .write => pte_w | pte_u | pte_a | pte_d,
            .exec => pte_x | pte_u | pte_a,
        };
        if (pte & need != need) return self.fault(va, access);
        if (pte & (pte_w | pte_r) == pte_w) return self.fault(va, access); // reserved
        const host = self.phys_base +% (((pte >> 10) & ppn_mask) << page_shift);
        const vpn = va >> page_shift;
        const i: usize = @intCast(vpn & (tlb_n - 1));
        const add = host -% (vpn << page_shift);
        switch (access) {
            .read => {
                const d: u16 = @intCast(dtlbIdx(vpn));
                self.priv.tlb_r[d] = .{ .tag = vpn, .add = add };
                self.logFill(d);
                if (jc.enabled and self.priv.hw_jit_entered != 0 and self.priv.hw_perm_base != 0 and self.priv.hw_gran != 0 and va < self.priv.hw_va_limit)
                    self.hwMapBlock(va, .read);
            },
            .write => {
                if (jc.enabled) self.markPhysWritable(host);
                const d: u16 = @intCast(dtlbIdx(vpn));
                if (self.priv.tlb_w[d].tag != invalid_tag) self.rmapUnlink(d);
                const marked = self.isMarked(host);
                self.priv.tlb_w[d] = .{ .tag = if (marked) vpn | code_flag else vpn, .add = add };
                self.rmapLink(d, host);
                if (rmap_check) self.rmapCheck();
                self.logFill(d | 0x8000);
                if (jc.enabled and !marked and self.priv.hw_jit_entered != 0 and self.priv.hw_perm_base != 0 and self.priv.hw_gran != 0 and va < self.priv.hw_va_limit)
                    self.hwMapBlock(va, .write);
            },
            .exec => {
                const x = self.priv.tlb_x[2 * i ..][0..2];
                if (x[0].tag != invalid_tag) {
                    if (jc.enabled and x[1].tag != invalid_tag) {
                        if (jc.xferHasPage(self, x[1].tag)) {
                            self.dropXferByVpnRange(x[1].tag, x[1].tag);
                        } else {
                            jc.dropRasByVpnRange(self, x[1].tag, x[1].tag);
                        }
                    }
                    x[1] = x[0];
                } else if (x[1].tag == invalid_tag) {
                    // The set's first fill since `flushAll` (or since
                    // `flushRange` emptied it: then it is logged twice).
                    const xl = &self.priv.xlog;
                    if (xl.n < xlog_len) xl.e[@intCast(xl.n)] = @intCast(i);
                    if (xl.n <= xlog_len) xl.n += 1;
                }
                if (jc.enabled and (pte & pte_w != 0)) {
                    self.markPhysWritable(host);
                }
                const ro_seal = jc.enabled and (self.priv.jit.caps & jc.cap_ro_zero_smc != 0) and
                    (pte & pte_w == 0) and !self.physEverWritable(host);
                if (ro_seal) self.markPhysRoSealed(host, vpn);
                x[0] = .{
                    .tag = vpn,
                    .add = add,
                    .gen = self.newGen(),
                    .flags = if (ro_seal) xtlb_ro_sealed else 0,
                };
            },
        }
        return host;
    }

    /// Note a data-TLB fill (`DLog`).
    inline fn logFill(self: *Cpu, x: u16) void {
        const d = &self.priv.dlog;
        if (d.n < dlog_len) d.e[@intCast(d.n)] = x;
        if (d.n <= dlog_len) d.n += 1;
    }

    /// Host address of `va` for a read (no straddle handling).
    inline fn readHost(self: *Cpu, va: u64) core.Error!u64 {
        const vpn = va >> page_shift;
        const e = &self.priv.tlb_r[dtlbIdx(vpn)];
        if (e.tag == vpn) return va +% e.add;
        return (try self.translate(va, .read)) + (va & page_mask);
    }

    /// Host address of `va` for an exec fetch.
    inline fn execHost(self: *Cpu, va: u64) core.Error!u64 {
        const vpn = va >> page_shift;
        const x = self.priv.tlb_x[2 * @as(usize, @intCast(vpn & (tlb_n - 1))) ..][0..2];
        if (x[0].tag == vpn) return va +% x[0].add;
        if (x[1].tag == vpn) return va +% x[1].add;
        return (try self.translate(va, .exec)) + (va & page_mask);
    }

    /// Generation of pc's exec-TLB entry (0 if it has none).
    inline fn execGen(self: *Cpu, pc: u64) u64 {
        const vpn = pc >> page_shift;
        const x = self.priv.tlb_x[2 * @as(usize, @intCast(vpn & (tlb_n - 1))) ..][0..2];
        return if (x[0].tag == vpn) x[0].gen else if (x[1].tag == vpn) x[1].gen else 0;
    }

    /// Whether pc's exec-TLB entry is RO-sealed (`CAP_RO_ZERO_SMC`).
    inline fn execRoSealed(self: *const Cpu, pc: u64) bool {
        if (!jc.enabled) return false;
        const vpn = pc >> page_shift;
        const x = self.priv.tlb_x[2 * @as(usize, @intCast(vpn & (tlb_n - 1))) ..][0..2];
        const f = if (x[0].tag == vpn) x[0].flags else if (x[1].tag == vpn) x[1].flags else 0;
        return (f & xtlb_ro_sealed) != 0;
    }

    /// Generation of the exec-TLB entry of pc's page (0 if it has none).
    pub fn execGenOf(self: *Cpu, pc: u64) u64 {
        return self.execGen(pc);
    }

    /// Host address of `va` for a write of `len` bytes that stays in the
    /// page; handles stores into pages with decoded code.
    fn writeHost(self: *Cpu, va: u64, len: u64) core.Error!u64 {
        const vpn = va >> page_shift;
        const i: usize = dtlbIdx(vpn);
        const e = &self.priv.tlb_w[i];
        if (e.tag == vpn) return va +% e.add;
        if (e.tag != vpn | code_flag) _ = try self.translate(va, .write);
        const host = va +% e.add;
        if (e.tag & code_flag != 0 and !self.codeStore(host, len)) e.tag = vpn; // page has no code left
        return host;
    }

    // ---- write-TLB reverse map (`WRmap`) --------------------------------------

    inline fn rmapBucket(host_page: u64) usize {
        return @intCast((host_page >> page_shift) & (dtlb_n - 1));
    }

    /// Host page of write-TLB entry `e` (valid; the shift drops code_flag).
    inline fn wHostPage(e: Tlb) u64 {
        return (e.tag << page_shift) +% e.add;
    }

    /// Slot `i` was just filled with a mapping of host `page`'s page.
    inline fn rmapLink(self: *Cpu, i: usize, page: u64) void {
        const r = &self.priv.wrmap;
        const b = rmapBucket(page);
        r.next[i] = r.head[b];
        r.head[b] = @intCast(i + 1);
    }

    /// Take valid slot `i` out of its chain (before it is replaced or
    /// invalidated). Chains average under one entry per bucket.
    fn rmapUnlink(self: *Cpu, i: usize) void {
        const r = &self.priv.wrmap;
        var p: *u16 = &r.head[rmapBucket(wHostPage(self.priv.tlb_w[i]))];
        while (p.* != 0) : (p = &r.next[p.* - 1]) {
            if (p.* - 1 == i) {
                p.* = r.next[i];
                return;
            }
        }
        unreachable; // a valid entry is in the chain of its bucket
    }

    /// flushAll with the fill log: empty the chain that holds slot `i` if it
    /// is valid.
    inline fn rmapEmpty(self: *Cpu, i: usize) void {
        const e = self.priv.tlb_w[i];
        if (e.tag != invalid_tag) self.priv.wrmap.head[rmapBucket(wHostPage(e))] = 0;
    }

    /// Set code_flag on every write-TLB entry that maps host `page`.
    inline fn rmapFlag(self: *Cpu, page: u64) void {
        const r = &self.priv.wrmap;
        var p = r.head[rmapBucket(page)];
        while (p != 0) : (p = r.next[p - 1]) {
            const e = &self.priv.tlb_w[p - 1];
            if (e.tag & code_flag == 0 and wHostPage(e.*) == page) e.tag |= code_flag;
        }
    }

    /// Tests: the reverse map holds exactly the valid write entries, each in
    /// the chain of its bucket once, and no valid entry of a marked page
    /// lacks code_flag (the invariant of `markCode`).
    pub fn rmapCheck(self: *Cpu) void {
        const r = &self.priv.wrmap;
        var seen = [_]bool{false} ** dtlb_n;
        for (0..dtlb_n) |b| {
            var p = r.head[b];
            while (p != 0) : (p = r.next[p - 1]) {
                const i = p - 1;
                if (seen[i]) @panic("rmap: slot in two chains or a cycle");
                seen[i] = true;
                const e = self.priv.tlb_w[i];
                if (e.tag == invalid_tag) @panic("rmap: invalid entry in a chain");
                if (rmapBucket(wHostPage(e)) != b) @panic("rmap: entry in the wrong chain");
            }
        }
        for (self.priv.tlb_w, 0..) |e, i| {
            if (e.tag == invalid_tag) continue;
            if (!seen[i]) @panic("rmap: valid entry in no chain");
            if (e.tag & code_flag == 0 and self.isMarked(wHostPage(e))) @panic("rmap: marked page with an unflagged write entry");
        }
    }

    // ---- decoded-code tracking ------------------------------------------------

    /// The ways of the mark set of `host_page`.
    inline fn markSet(self: *Cpu, host_page: u64) *[mark_ways]Mark {
        const i: usize = @intCast((host_page >> page_shift) & (nmarks / mark_ways - 1));
        return self.priv.marks[i * mark_ways ..][0..mark_ways];
    }

    /// The mark of `page` (its key: `page | 1`, miss count aside), or null.
    inline fn markOf(self: *Cpu, page: u64) ?*Mark {
        for (self.markSet(page)) |*m| if (m.key & ~miss_bits == page | 1) return m;
        return null;
    }

    /// Whether the page holding host address `host` has a marked chunk
    /// (pub for the tests).
    pub fn isMarked(self: *Cpu, host: u64) bool {
        const m = self.markOf(host & ~page_mask) orelse return false;
        return m.mask != 0;
    }

    /// Record that `mask` chunks of `page` hold decoded code; stores to a
    /// page that gets its first marked chunk take the slow path from now on
    /// (its write-TLB entries are found through the reverse map, `WRmap`).
    fn markCode(self: *Cpu, page: u64, mask: u64) void {
        if (!self.markChunks(page, mask)) return;
        self.rmapFlag(page);
        if (jc.enabled and self.priv.hw_perm_base != 0) self.hwMarkCode(page);
        if (rmap_check) self.rmapCheck();
    }

    /// The mark part of `markCode`; true if `page` had no marked chunk
    /// before (its write-TLB entries need the flag; later fills check
    /// `isMarked`, and a store clears an entry's flag only when the page has
    /// no marked chunk left). Marks are exact, one per page: a page that
    /// finds its set full takes a way whose page has no marked chunk left,
    /// else another way, and that page's exec-TLB generations are retired
    /// (`unmarkPage`), so none of its blocks runs again before it is
    /// revalidated, which marks it again. (A slot shared by the pages that
    /// hashed to it, as before 2026-12-01, flagged the stores of every page
    /// of the slot, and one of them that hit a shared chunk retired every
    /// exec-TLB generation: ~180K times per run of Firefox's page load.)
    fn markChunks(self: *Cpu, page: u64, mask: u64) bool {
        const set = self.markSet(page);
        const key = page | 1;
        var free: ?*Mark = null;
        for (set) |*m| {
            if (m.key & ~miss_bits == key) {
                const was = m.mask;
                m.mask |= mask;
                return was == 0;
            }
            if (free == null and m.mask == 0) free = m;
        }
        const m = free orelse blk: {
            // Full: a way picked by the low bits of the generation counter.
            const v = &set[@intCast(self.priv.gen & (mark_ways - 1))];
            gx(self, Gx.mark_evictions, 1);
            self.unmarkPage(v.key & ~page_mask);
            break :blk v;
        };
        m.key = key;
        m.mask = mask;
        return true;
    }

    /// Retire the exec-TLB generation of every live mapping of physical `page`
    /// (scanning only `xlog` when it has not overflowed). When `clear_ro_seal`
    /// is true, also clears `xtlb_ro_sealed` and `hw_perm_ro_code`.
    fn retireExecPage(self: *Cpu, page: u64, clear_ro_seal: bool) void {
        const cutoff = self.priv.gen;
        const perm_limit = if (clear_ro_seal and jc.enabled and self.priv.hw_perm_base != 0)
            self.priv.hw_va_limit >> page_shift
        else
            0;
        const xl = &self.priv.xlog;
        if (xl.n <= xlog_len) {
            for (xl.e[0..@intCast(xl.n)]) |set| {
                for (self.priv.tlb_x[2 * @as(usize, set) ..][0..2]) |*e| {
                    if (e.gen != 0 and e.tag != invalid_tag and (e.tag << page_shift) +% e.add == page) {
                        if (clear_ro_seal) {
                            e.flags &= ~xtlb_ro_sealed;
                            if (perm_limit != 0 and e.tag < perm_limit) {
                                self.hwPerm()[@intCast(e.tag)] &= ~hw_perm_ro_code;
                            }
                        }
                        if (e.gen <= cutoff) {
                            gx(self, Gx.cs_retired, 1);
                            e.gen = self.newGen();
                            e.flags &= if (clear_ro_seal) 0 else xtlb_ro_sealed;
                        }
                    }
                }
            }
        } else {
            for (&self.priv.tlb_x) |*e| {
                if (e.gen != 0 and e.tag != invalid_tag and (e.tag << page_shift) +% e.add == page) {
                    if (clear_ro_seal) {
                        e.flags &= ~xtlb_ro_sealed;
                        if (perm_limit != 0 and e.tag < perm_limit) {
                            self.hwPerm()[@intCast(e.tag)] &= ~hw_perm_ro_code;
                        }
                    }
                    gx(self, Gx.cs_retired, 1);
                    e.gen = self.newGen();
                    e.flags &= if (clear_ro_seal) 0 else xtlb_ro_sealed;
                }
            }
        }
    }

    /// Scan the 16 contiguous block-table sets (`64` blocks) that hold all
    /// blocks starting inside 64-byte cache line `line` (`0..63`) of virtual
    /// page `vpn`. Evicts ONLY blocks whose `tgen == gen` and `(b.mask & bits) != 0`
    /// by setting `b.tgen = no_tgen` and dropping their `State.xfer` entry in O(1).
    /// Returns `{ still_live, still_multiline }` for surviving blocks in this line.
    inline fn invalidateLineSets(self: *Cpu, vpn: u64, host_page: u64, line: u6, gen: u64, bits: u64) struct { bool, bool } {
        const line_pc = (vpn << page_shift) | (@as(u64, line) << 6);
        const base_set = (self.blockSet(line_pc) / block_ways) & ~@as(usize, 15);
        const slice = self.blocks().ptr[base_set * block_ways ..][0 .. 16 * block_ways];
        const line_bit = @as(u64, 1) << line;
        var still_live = false;
        var still_multi = false;
        for (slice) |*b| {
            if (b.tgen != gen) continue;
            if (rmap_check) {
                if ((b.pc >> page_shift) != vpn or ((b.pc & page_mask) >> 6) != line or (b.host & ~page_mask) != host_page) {
                    @panic("invalidateLineSets: block outside expected line bucket");
                }
            }
            if (b.mask & bits != 0) {
                b.tgen = no_tgen;
                if (jc.enabled) self.dropXferPc(b.pc);
            } else {
                still_live = true;
                if (b.mask != line_bit) still_multi = true;
            }
        }
        return .{ still_live, still_multi };
    }

    /// Evict ONLY blocks under live `XTlb` entry `e` whose `b.mask` intersects
    /// the 64-byte cache-line bitmask `bits`. Unmodified blocks on other cache
    /// lines of the same 4 KiB page keep `b.tgen == e.gen`, stay compiled in
    /// their JIT slots, and remain hot in `State.xfer`.
    fn invalidateExecEntryLines(self: *Cpu, e: *XTlb, host_page: u64, bits: u64) void {
        const occ_all = e.flags & xtlb_occ_mask;
        if (occ_all == 0) return;
        const vpn = e.tag;
        const gen = e.gen;
        const has_multi = (e.flags & xtlb_has_multiline) != 0;
        const scan_occ = if (has_multi) occ_all else (occ_all & linesToOccBits(bits));
        if (scan_occ == 0) return;
        gx(self, Gx.cs_retired, 1);
        var rem = scan_occ;
        var any_multi_left = false;
        while (rem != 0) {
            const bit_idx: u6 = @intCast(@ctz(rem));
            rem &= rem - 1;
            var bucket_live = false;
            if (bit_idx < 62) {
                const live, const multi = self.invalidateLineSets(vpn, host_page, bit_idx - 2, gen, bits);
                bucket_live = live;
                if (multi) any_multi_left = true;
            } else {
                const l0: u6 = if (bit_idx == 62) 60 else 62;
                const live0, const multi0 = self.invalidateLineSets(vpn, host_page, l0, gen, bits);
                const live1, const multi1 = self.invalidateLineSets(vpn, host_page, l0 + 1, gen, bits);
                bucket_live = live0 or live1;
                if (multi0 or multi1) any_multi_left = true;
            }
            if (!bucket_live) e.flags &= ~(@as(u64, 1) << bit_idx);
        }
        if (has_multi and !any_multi_left) e.flags &= ~xtlb_has_multiline;
    }

    /// Exact 64-byte cache-line code invalidation for physical `page` and chunk
    /// bitmask `bits`: visits every live `XTlb` mapping of `page` (handling VA
    /// aliases cleanly) and invalidates ONLY blocks whose `b.mask & bits != 0`.
    fn invalidateCodeLines(self: *Cpu, page: u64, bits: u64) void {
        const xl = &self.priv.xlog;
        if (xl.n <= xlog_len) {
            for (xl.e[0..@intCast(xl.n)]) |set| {
                for (self.priv.tlb_x[2 * @as(usize, set) ..][0..2]) |*e| {
                    if (e.gen != 0 and e.tag != invalid_tag and (e.tag << page_shift) +% e.add == page) {
                        self.invalidateExecEntryLines(e, page, bits);
                    }
                }
            }
        } else {
            for (&self.priv.tlb_x) |*e| {
                if (e.gen != 0 and e.tag != invalid_tag and (e.tag << page_shift) +% e.add == page) {
                    self.invalidateExecEntryLines(e, page, bits);
                }
            }
        }
    }

    /// Page-scoped code invalidation for physical `page`: retires exec-TLB
    /// generations for mappings of `page` and drops only `State.xfer` entries
    /// pointing to `page`, leaving all unrelated pages (e.g. RO runtime `.text`)
    /// hot and undisturbed.
    fn invalidateCodePage(self: *Cpu, page: u64) void {
        self.retireExecPage(page, false);
        self.dropXferByHostPage(page);
    }

    /// Retire the exec-TLB generations of every mapping of host `page`: its
    /// blocks are revalidated (same raw words) before they run again.
    inline fn unmarkPage(self: *Cpu, page: u64) void {
        self.invalidateCodePage(page);
    }

    /// A store of `len` bytes at host address `host` (in a code-flagged
    /// page). Invalidates ONLY the blocks whose `b.mask` intersects the
    /// written 64-byte chunks, leaving unmodified blocks on other cache lines
    /// of the same 4 KiB page valid & compiled. Returns whether the page still
    /// holds marked code.
    noinline fn codeStore(self: *Cpu, host: u64, len: u64) bool {
        const page = host & ~page_mask;
        gx(self, Gx.cs_calls, 1);
        const m = self.markOf(page) orelse return false;
        const bits = chunkMask(host & page_mask, len);
        if (m.mask & bits != 0) {
            gx(self, Gx.cs_hits, 1);
            m.mask &= ~bits;
            self.invalidateCodeLines(page, bits);
            self.priv.smc = 1;
        } else if (m.mask != 0) {
            if (m.key & miss_bits != miss_bits) m.key += miss_one else self.staleMarks(m, page);
        }
        return m.mask != 0;
    }

    /// `page` missed its marked chunks `mark_misses` times since it was last
    /// checked. If no exec-TLB entry maps it, drop its marks: a frame that
    /// held code of an unmapped mapping or of a process that is gone (the
    /// kernel hands it out again as data, or as a stack) would otherwise
    /// send every store into it down the slow path, and from compiled code
    /// back to `run`, until a nursery reset or a store into a marked chunk.
    ///
    /// Safe without retiring a generation or ending the running block: a
    /// block is trusted (`lookupIn`, the JIT's checked entries and chained
    /// lookups) only while its tgen is the generation of a live exec-TLB
    /// entry of its pc's page; a generation is unique to one fill (or one
    /// retire, which keeps the entry's tag and add), and flushes zero it with
    /// the tag. So that entry maps the block's host page, and a page that no
    /// entry maps holds no trusted block, nor one running now (blocks in
    /// flight, a compiled function's checked members included, were trusted
    /// when they started, and nothing in a block or in compiled code changes
    /// the exec TLB). Each of the page's blocks is revalidated by
    /// `lookupSlow` before it runs again, which marks it again. Marks are
    /// per kw_cpu, and another CPU's stores never consult them (the code
    /// epoch covers those: a64/tier.md, Coherence).
    noinline fn staleMarks(self: *Cpu, m: *Mark, page: u64) void {
        gx(self, Gx.miss_checks, 1);
        const xl = &self.priv.xlog;
        if (xl.n <= xlog_len) {
            for (xl.e[0..@intCast(xl.n)]) |set| {
                for (self.priv.tlb_x[2 * @as(usize, set) ..][0..2]) |*e| {
                    if (e.gen != 0 and e.tag != invalid_tag and (e.tag << page_shift) +% e.add == page) {
                        m.key &= ~miss_bits;
                        return;
                    }
                }
            }
        } else {
            for (&self.priv.tlb_x) |*e| {
                if (e.gen != 0 and e.tag != invalid_tag and (e.tag << page_shift) +% e.add == page) {
                    m.key &= ~miss_bits;
                    return;
                }
            }
        }
        gx(self, Gx.mark_drops, 1);
        m.* = .{ .key = 0, .mask = 0 };
        self.dropXferByHostPage(page);
    }

    /// Drop every decoded block and all compiled code (kw_cpu_init,
    /// kw_set_isa, kw_host_reset, tests).
    pub fn resetCache(self: *Cpu) void {
        self.clearDropped();
        self.dropCache();
    }

    /// The blocks the tenured ring dropped, by `droppedAt`, while the caches
    /// can still grow: in the last bytes of the reserved size, which the
    /// layout in use does not reach.
    fn dropped(self: *Cpu) *[Grow.dropped_n]u32 {
        std.debug.assert(self.cache_size + @sizeOf([Grow.dropped_n]u32) <= self.priv.grow.max);
        return @ptrFromInt(@intFromPtr(self) + self.priv.grow.max - @sizeOf([Grow.dropped_n]u32));
    }

    /// Where `dropped` keeps b, and what it keeps of it (never 0: an empty
    /// entry). A block is its pc and its host address: another program's
    /// code at the same pc is not the block that was dropped, the same
    /// binary's in another process is.
    inline fn droppedAt(b: *const Block) struct { usize, u32 } {
        const key = (b.pc >> block_pc_shift) *% 0x9e37_79b9_7f4a_7c15 ^ (b.host >> block_pc_shift) *% 0xc2b2_ae3d_27d4_eb4f;
        return .{ @intCast(key >> (64 - @ctz(@as(usize, Grow.dropped_n)))), @as(u32, @truncate(key)) | 1 };
    }

    /// (`due` stays: a host reset between the request for the reserve and
    /// the growth must not leave the reserve taken and unused.)
    fn clearDropped(self: *Cpu) void {
        self.priv.grow.drops = 0;
        self.priv.grow.regens = 0;
        if (self.cache_size == self.priv.grow.max) return;
        // Volatile stores: no memset import in the wasm object.
        const tags: [*]volatile u32 = self.dropped();
        for (0..Grow.dropped_n) |i| tags[i] = 0;
    }

    /// The tenured ring drops b's ops.
    fn noteDropped(self: *Cpu, b: *const Block) void {
        const g = &self.priv.grow;
        if (self.cache_size == g.max) return;
        gx(self, Gx.ring_drops, 1);
        const at, const tag = droppedAt(b);
        self.dropped()[at] = tag;
        g.drops += 1;
        if (g.drops < Grow.window) return;
        if (stats_on) {
            const most = &self.priv.stats.jit.hb[Gx.base + Gx.window_regens_max];
            most.* = @max(most.*, g.regens);
        }
        if (g.regens >= Grow.regens_to_grow) g.due = 1;
        g.drops = 0;
        g.regens = 0;
    }

    /// b's ops are copied to the tenured ring.
    fn noteTenured(self: *Cpu, b: *const Block) void {
        const g = &self.priv.grow;
        if (self.cache_size == g.max) return;
        const at, const tag = droppedAt(b);
        if (self.dropped()[at] != tag) return;
        self.dropped()[at] = 0;
        gx(self, Gx.ring_regens, 1);
        g.regens += 1;
    }

    /// Whether the caches should switch to the larger layout now (jitcore.zig `compile`).
    pub inline fn growDue(self: *const Cpu) bool {
        return self.priv.grow.due != 0;
    }

    /// Switch to the layout of the reserved size. Every array after `Cpu`
    /// moves or changes its length (the block table's sets split, compiled
    /// code names pool entries and blocks by their offsets), so every
    /// decoded block and all compiled code go, as in `resetCache`: `run`
    /// calls this between blocks and looks its block up again. It touches
    /// only struct kw_cpu (jitcore.zig, the compile window).
    pub fn grow(self: *Cpu) void {
        std.debug.assert(self.cache_size < self.priv.grow.max);
        gx(self, Gx.grows, 1);
        // (`run` adds a slice's instructions when it returns: as of its start.)
        if (stats_on) self.priv.stats.jit.hb[Gx.base + Gx.grow_icount] = self.icount;
        self.dropCache();
        self.setLayout(@intCast(self.priv.grow.max));
        // The block table and the pool entries now lie where ops did.
        const words: [*]volatile u64 = @ptrFromInt(@intFromPtr(self) + Layout.blocks);
        for (0..(self.priv.lay.ops - Layout.blocks) / 8) |i| words[i] = 0;
        self.dropCache();
        if (jc.enabled) jc.poolResized(self);
    }

    fn setLayout(self: *Cpu, size: usize) void {
        self.cache_size = size;
        self.priv.lay = .of(size);
        self.priv.nursery = self.priv.lay.nops - self.priv.lay.ring;
        self.priv.ten_mask = self.priv.lay.ring - 1;
        self.priv.grow.due = 0;
    }

    fn dropCache(self: *Cpu) void {
        count(self, "resets", 1);
        if (stats_on) for (self.blocks()) |*b| a64_tier.axLost(self, b, true);
        if (jc.enabled) {
            jc.releaseAll(self);
            jc.clearXfer(self);
        }
        // Volatile stores: no memset import in the wasm object.
        const bs: [*]volatile Block = self.blocks().ptr;
        for (0..self.priv.lay.nblocks) |i| {
            bs[i].pc = std.math.maxInt(u64);
            bs[i].tgen = no_tgen;
        }
        self.clearMarks();
        self.clearRoSealedState();
        self.priv.ops_used = 0;
        self.priv.nur_tail = 0;
        self.priv.nur_live = 0;
        self.priv.nur_cap = self.priv.nursery;
        self.priv.ten_head = self.priv.nursery;
        self.priv.ten_tail = self.priv.nursery;
    }

    fn clearMarks(self: *Cpu) void {
        const ms: [*]volatile Mark = &self.priv.marks;
        for (0..nmarks) |i| {
            ms[i].key = 0;
            ms[i].mask = 0;
        }
    }

    /// The nursery is full: discard the ops of every block decoded there.
    /// Compiled blocks keep running (their ops are in the tenured part); the
    /// other blocks stay in the table with their pc, host and compile
    /// countdown (`op_gone`), so a block that is decoded again goes on
    /// counting where it was instead of starting over. (pub for the tests)
    pub noinline fn resetNursery(self: *Cpu) void {
        count(self, "resets", 1);
        if (stats_on) a64_tier.axReset(self);
        if (stats_on) for (0..nmarks / mark_ways) |i| {
            var n: usize = 0;
            for (self.priv.marks[i * mark_ways ..][0..mark_ways]) |m| n += @intFromBool(m.mask != 0);
            gx(self, Gx.marked_at_reset, n);
            if (n == mark_ways) gx(self, Gx.full_at_reset, 1);
        };
        // Code marks are rebuilt from the blocks whose ops stay (tenured
        // blocks) and that are valid under the current exec-TLB fill of
        // their page: any other block is revalidated, and so marked again,
        // before it runs (`staleMarks` says why). Marking every tenured
        // block would bring back the marks of code that is gone (another
        // process's, an unmapped JIT page's) at every reset.
        self.clearMarks();
        const bs: [*]volatile Block = self.blocks().ptr;
        for (0..self.priv.lay.nblocks) |i| {
            if (bs[i].pc == std.math.maxInt(u64) or bs[i].op == op_gone) continue;
            if (bs[i].op < self.priv.nursery) {
                if (jc.enabled) std.debug.assert(bs[i].jx.st < jc.compiled);
                bs[i].op = op_gone;
                bs[i].tgen = no_tgen;
            } else if (bs[i].tgen != 0 and bs[i].tgen == self.execGen(bs[i].pc)) {
                if (!jc.enabled or !self.isBlockRoSealed(&self.blocks()[i])) {
                    _ = self.markChunks(bs[i].host & ~page_mask, bs[i].mask);
                }
            }
        }
        // Stores into the marked pages take the slow path (markCode does
        // this per page).
        for (&self.priv.marks) |*m| {
            if (m.mask != 0) {
                const page = m.key & ~page_mask;
                self.rmapFlag(page);
                if (jc.enabled and self.priv.hw_perm_base != 0) self.hwMarkCode(page);
            }
        }
        if (rmap_check) self.rmapCheck();
        if (jc.enabled) jc.clearXfer(self);
        self.priv.ops_used = 0;
        self.priv.nur_tail = 0;
        self.priv.nur_live = 0;
        self.priv.nur_cap = self.priv.nursery;
    }

    /// Free every compiled module and discard the ops of every block copied
    /// to the tenured ring (they keep pc, host and countdown, as in
    /// `resetNursery`); the numbering starts again. Their code marks stay
    /// until the next nursery reset (marks may cover more than decoded code).
    pub fn resetTenured(self: *Cpu) void {
        if (stats_on) a64_tier.axTenReset(self);
        if (jc.enabled) {
            jc.releaseAll(self);
            jc.clearXfer(self);
        }
        const bs: [*]volatile Block = self.blocks().ptr;
        for (0..self.priv.lay.nblocks) |i| {
            if (bs[i].pc == std.math.maxInt(u64) or bs[i].op == op_gone) continue;
            if (bs[i].op >= self.priv.nursery) {
                bs[i].op = op_gone;
                bs[i].tgen = no_tgen;
            }
        }
        self.priv.ten_head = self.priv.nursery;
        self.priv.ten_tail = self.priv.nursery;
    }

    /// The tenured numbering is close to its end (`ten_renumber`).
    pub inline fn tenuredWorn(self: *const Cpu) bool {
        return self.priv.ten_head >= ten_renumber;
    }

    /// Arena index of the op numbered `op` (Block.op + k).
    pub inline fn opIndex(self: *const Cpu, op: u64) usize {
        const n = self.priv.nursery;
        return @intCast(if (op < n) op else n + ((op - n) & self.priv.ten_mask));
    }

    /// A record of the tenured ring: one slot before a block's ops.
    const TenRecord = extern struct {
        /// Block index (`no_block`: padding up to the ring's end).
        block: u32,
        /// Slots, this one included.
        size: u32,
        _: u64 = 0,
    };
    const no_block = std.math.maxInt(u32);

    fn tenRecord(self: *Cpu, at: u64) *volatile TenRecord {
        return @ptrCast(&self.opArena(Slot)[self.opIndex(at)]);
    }

    inline fn nurRecord(self: *Cpu, at: u64) *volatile TenRecord {
        return @ptrCast(&self.opArena(Slot)[@intCast(at)]);
    }

    /// Evict oldest nursery records at `nur_tail` until at least `need` free
    /// slots exist (`nur_live + need <= nursery`). Warm cold blocks (executed
    /// >= 2 times, below JIT threshold, not yet rescued) get one copy-rescue to
    /// `ops_used` so cold workloads avoid re-decoding and re-marking them!
    noinline fn nurMakeRoom(self: *Cpu, need: u64, skip_b: *const Block, allow_rescue: bool) void {
        const cap = self.priv.nursery;
        var rescues: u8 = 0;
        while (self.priv.nur_live + need > cap) {
            const r_pos = self.priv.nur_tail;
            const r = self.nurRecord(r_pos).*;
            std.debug.assert(r.size > 0 and r.size <= self.priv.nur_live);
            const next_tail = r_pos + r.size;
            self.priv.nur_tail = if (next_tail >= cap) 0 else next_tail;
            self.priv.nur_live -= r.size;
            if (r.block == no_block) continue;
            const ob = &self.blocks()[r.block];
            if (ob.op != r_pos + 1) continue;
            if (ob == skip_b) {
                ob.op = op_gone;
                ob.tgen = no_tgen;
                continue;
            }
            const is_warm = jc.enabled and allow_rescue and rescues < 4 and
                (ob.end_off & block_flag_rescued) == 0 and
                ob.jx.st != jc.never and ob.jx.st < jc.compiled and
                (self.priv.jit.threshold -| ob.jx.st) > ob.ninsn;
            if (is_warm) {
                const head = self.priv.ops_used;
                const sz: u64 = r.size;
                if (head + sz + need <= cap and self.priv.nur_live + sz <= cap) {
                    if (head != r_pos) {
                        // Safe for both disjoint (`head >= r_pos + sz`) and
                        // overlapping (`head < r_pos`, forward copy `dst < src`).
                        const src: [*]const volatile Slot = @ptrCast(&self.opArena(Slot)[@intCast(r_pos + 1)]);
                        const dst: [*]volatile Slot = @ptrCast(&self.opArena(Slot)[@intCast(head + 1)]);
                        for (0..sz - 1) |k| dst[k] = src[k];
                        self.nurRecord(head).* = .{ .block = r.block, .size = r.size };
                        ob.op = @intCast(head + 1);
                    }
                    ob.end_off |= block_flag_rescued;
                    self.priv.ops_used = head + sz;
                    self.priv.nur_live += sz;
                    rescues += 1;
                    continue;
                }
            }
            ob.op = op_gone;
            ob.tgen = no_tgen;
        }
    }

    /// Ensure `need` contiguous slots (`1` record header + `max_slots`) at `ops_used`.
    inline fn nurEnsure(self: *Cpu, need: u64, skip_b: *const Block) void {
        const cap = self.priv.nursery;
        if (self.priv.ops_used + need > cap) {
            const pad = cap - self.priv.ops_used;
            if (pad > 0) {
                if (self.priv.nur_live + pad > cap) self.nurMakeRoom(pad, skip_b, false);
                self.nurRecord(self.priv.ops_used).* = .{ .block = no_block, .size = @intCast(pad) };
                self.priv.nur_live += pad;
            }
            self.priv.ops_used = 0;
        }
        if (self.priv.nur_live + need > cap) self.nurMakeRoom(need, skip_b, true);
    }

    /// Make room for `n` slots at the ring's head: the oldest records go.
    /// Their blocks' ops are discarded (`op_gone`, countdown and table entry
    /// kept, as in `resetNursery`) and their compiled code dropped.
    fn tenMakeRoom(self: *Cpu, n: u64) void {
        std.debug.assert(n <= self.priv.ten_mask + 1);
        while (self.priv.ten_head + n - self.priv.ten_tail > self.priv.ten_mask + 1) {
            const r = self.tenRecord(self.priv.ten_tail);
            if (r.block != no_block) {
                const b = &self.blocks()[r.block];
                if (b.op == self.priv.ten_tail + 1) {
                    self.noteDropped(b);
                    if (stats_on) a64_tier.axTenEvict(self, b);
                    if (jc.enabled) jc.evict(self, b);
                    b.op = op_gone;
                    b.tgen = no_tgen;
                }
            }
            self.priv.ten_tail += r.size;
        }
    }

    /// b is about to be compiled: copy its `slots` arena slots (ops and
    /// whatever the ISA keeps after them) to the tenured ring, unless they
    /// are there already. The nursery copy stays as it is until the next
    /// nursery reset (`run` may still be running it). This may drop the
    /// ring's oldest blocks (`tenMakeRoom`): the caller checks the blocks it
    /// holds for `op_gone`.
    pub fn tenure(self: *Cpu, b: *Block, slots: u32) void {
        if (b.op >= self.priv.nursery) return;
        const need: u64 = slots + 1;
        const size = self.priv.ten_mask + 1;
        // A record does not wrap around the ring's end: pad up to it.
        const at = (self.priv.ten_head - self.priv.nursery) & self.priv.ten_mask;
        if (at + need > size) {
            self.tenMakeRoom(size - at);
            self.tenRecord(self.priv.ten_head).* = .{ .block = no_block, .size = @intCast(size - at) };
            self.priv.ten_head += size - at;
        }
        self.tenMakeRoom(need);
        const head = self.priv.ten_head;
        self.tenRecord(head).* = .{
            .block = @intCast((@intFromPtr(b) - @intFromPtr(self.blocks().ptr)) / @sizeOf(Block)),
            .size = @intCast(need),
        };
        const src: [*]const volatile Slot = @ptrCast(&self.opArena(Slot)[b.op]);
        const dst: [*]volatile Slot = @ptrCast(&self.opArena(Slot)[self.opIndex(head + 1)]);
        for (0..slots) |i| dst[i] = src[i];
        self.priv.ten_head = head + need;
        b.op = @intCast(head + 1);
        self.noteTenured(b);
    }

    // ---- memory interface used by the ISA's instructions ----------------------

    pub inline fn load(self: *Cpu, comptime T: type, va: u64) core.Error!T {
        const e = &self.priv.tlb_r[dtlbIdx(va >> page_shift)];
        if (e.tag == (va +% (@sizeOf(T) - 1)) >> page_shift) return hostLoad(T, va +% e.add);
        return self.loadSlow(T, va);
    }

    noinline fn loadSlow(self: *Cpu, comptime T: type, va: u64) core.Error!T {
        if ((va & page_mask) + @sizeOf(T) <= page_size) return hostLoad(T, try self.readHost(va));
        const b0 = try self.readHost(va);
        const second = (va | page_mask) +% 1;
        const b1 = try self.readHost(second);
        const n0: usize = @intCast(second -% va); // wraps for an access that crosses 2^64
        var buf: [@sizeOf(T)]u8 = undefined;
        for (0..@sizeOf(T)) |k| buf[k] = if (k < n0) hostLoad(u8, b0 + k) else hostLoad(u8, b1 + (k - n0));
        return std.mem.readInt(T, &buf, .little);
    }

    /// A load in compiled code missed the data TLB (jitcore `tlbCheckSplit`).
    /// Within one page: fill the read TLB as the interpreter's load would and
    /// return the host address of va. If its `size` bytes at va cross a page
    /// end and both pages are readable: copy them to priv.split and return
    /// its address. Compiled code loads from there and runs on. A fault
    /// returns 0: compiled code hands the op back, and the interpreter raises
    /// it. Called through env.table (type 0); `x` is unused.
    pub fn jitLoadSplit(x: u64, cpu: u64, va: u64, size: u64) callconv(.c) u64 {
        if (comptime jc.ir_only) unreachable;
        _ = x;
        const self: *Cpu = @ptrFromInt(@as(usize, @intCast(cpu)));
        const second = (va | page_mask) +% 1;
        const n0 = second -% va; // wraps for an access that crosses 2^64
        if (n0 >= size) {
            const host = self.readHost(va) catch return 0;
            if (stats_on and jc.enabled) self.priv.stats.jit.hb[jc.Cx.base + jc.Cx.fill] += 1;
            return host;
        }
        const b0 = self.readHost(va) catch return 0;
        const b1 = self.readHost(second) catch return 0;
        const buf: [*]u8 = @ptrCast(&self.priv.split);
        for (0..@intCast(size)) |k| buf[k] = if (k < n0) hostLoad(u8, b0 + k) else hostLoad(u8, b1 + (k - n0));
        if (stats_on and jc.enabled) self.priv.stats.jit.hb[jc.Cx.base + jc.Cx.split] += 1;
        return @intFromPtr(buf);
    }

    /// A64 page windows (mem.zig `fillExit`): fill the data-TLB entry of an
    /// access of `req & 0xff` bytes at va (a store if `req & 0x100`) as the
    /// interpreter's load or store would; nonzero if it did. 0 for a fault,
    /// a store to a page that holds decoded code (its stores stay the
    /// interpreter's, which tracks them) or an access that crosses a page
    /// end; such a straddle of readable pages counts against the windows
    /// when a vector load is among the accesses (`req & 0x200`), whose own
    /// check would run on through `jitLoadSplit` (`jc.ivHandBack`). Called
    /// through env.table (type 0); `x` is unused.
    pub fn jitWindowFill(x: u64, cpu: u64, va: u64, req: u64) callconv(.c) u64 {
        if (comptime jc.ir_only) unreachable;
        _ = x;
        const self: *Cpu = @ptrFromInt(@as(usize, @intCast(cpu)));
        if (self.windowFill(va, req)) {
            if (stats_on and jc.enabled) self.priv.stats.jit.hb[jc.Cx.base + jc.Cx.iv_fill] += 1;
            return 1;
        }
        if (stats_on and jc.enabled) self.priv.stats.jit.hb[jc.Cx.base + jc.Cx.iv_fill_fail] += 1;
        return 0;
    }

    fn windowFill(self: *Cpu, va: u64, req: u64) bool {
        if ((va & page_mask) + (req & 0xff) > page_size) {
            if (jc.enabled and req & 0x200 != 0) {
                _ = self.readHost(va) catch return false;
                _ = self.readHost((va | page_mask) +% 1) catch return false;
                self.priv.jit.iv_flag = 1;
            }
            return false;
        }
        if (req & 0x100 != 0) {
            const vpn = va >> page_shift;
            const e = &self.priv.tlb_w[dtlbIdx(vpn)];
            if (e.tag != vpn) {
                if (e.tag != vpn | code_flag) _ = self.translate(va, .write) catch return false;
                if (e.tag != vpn) return false;
            }
        } else _ = self.readHost(va) catch return false;
        return true;
    }

    /// Returns true if the store hit decoded code (the block must end).
    pub inline fn storeChk(self: *Cpu, comptime T: type, va: u64, v: T) core.Error!bool {
        const e = &self.priv.tlb_w[dtlbIdx(va >> page_shift)];
        if (e.tag == (va +% (@sizeOf(T) - 1)) >> page_shift) {
            hostStore(T, va +% e.add, v);
            return false;
        }
        try self.storeSlow(T, va, v);
        return self.priv.smc != 0;
    }

    pub inline fn store(self: *Cpu, comptime T: type, va: u64, v: T) core.Error!void {
        _ = try self.storeChk(T, va, v);
    }

    noinline fn storeSlow(self: *Cpu, comptime T: type, va: u64, v: T) core.Error!void {
        const off = va & page_mask;
        if (off + @sizeOf(T) <= page_size) return hostStore(T, try self.writeHost(va, @sizeOf(T)), v);
        // Translate both pages first so a fault leaves memory untouched.
        const second = (va | page_mask) +% 1;
        const n0 = second -% va; // wraps for an access that crosses 2^64
        const b0 = try self.writeHost(va, n0);
        const b1 = try self.writeHost(second, @sizeOf(T) - n0);
        var buf: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &buf, v, .little);
        for (0..@sizeOf(T)) |k| {
            if (k < n0) hostStore(u8, b0 + k, buf[k]) else hostStore(u8, b1 + (k - n0), buf[k]);
        }
    }

    /// The instruction word at `va`, which is 4-byte aligned (the A64
    /// callers check pc first), so it stays in its page.
    pub inline fn fetch(self: *Cpu, va: u64) core.Error!u32 {
        return hostLoad(u32, try self.execHost(va));
    }

    /// For an atomic load (a load-exclusive when CPUs share the memory):
    /// read permission, in-page.
    pub inline fn readPtr(self: *Cpu, comptime T: type, va: u64) core.Error!*allowzero align(1) T {
        return @ptrFromInt(@as(usize, @intCast(try self.readHost(va))));
    }

    /// In-page read-modify-write (aligned atomics). W implies R in a valid PTE.
    pub inline fn rmwPtr(self: *Cpu, comptime T: type, va: u64) core.Error!*allowzero align(1) T {
        return @ptrFromInt(@as(usize, @intCast(try self.writeHost(va, @sizeOf(T)))));
    }

    /// Fault now unless the byte at `va` may be accessed as `access`; fills
    /// the TLB and has no other effect (a write probe does not count as a
    /// store into decoded code). Instructions with several accesses (A64
    /// pairs, structures) probe every page before their first store.
    pub fn probe(self: *Cpu, va: u64, access: core.Access) core.Error!void {
        switch (access) {
            .read => _ = try self.readHost(va),
            .write => {
                const vpn = va >> page_shift;
                if (self.priv.tlb_w[dtlbIdx(vpn)].tag & ~code_flag != vpn) _ = try self.translate(va, .write);
            },
            .exec => _ = try self.execHost(va),
        }
    }

    // ---- block lookup / decode --------------------------------------------------
    //
    // The cache machinery (block table, generations, revalidation, code-page
    // marks, arena resets) is ISA-neutral; what a block's ops are, how they
    // are decoded and how a block is checked against memory comes from a
    // comptime hook type `D` (A64: src/a64/tier.zig `Blocks`):
    //   D.max_slots: u32                 op-arena slots one block may use
    //   D.LookupError: error set         core.Error plus anything D.check returns
    //   D.check(pc) D.LookupError!void   before the exec fetch of a new block
    //   D.validate(cpu, b) bool          same raw instruction bits as decoded
    //   D.decode(cpu, b, pc, host)       fill b.{pc, host, end_pc, op, n,
    //                                    ninsn, mask} and its arena slots,
    //                                    starting at ops_used (advance it)

    /// The block at `pc`, decoded by `D` if no trusted copy is cached.
    pub inline fn lookupIn(self: *Cpu, comptime D: type, pc: u64) D.LookupError!*Block {
        const set = self.blockSet(pc);
        // A generation is unique to one fill, so a block whose tgen equals
        // either entry of pc's exec-TLB set was validated under that live
        // fill of its own page. `lookupSlow` reuses an existing pc way, so pc
        // appears at most once in a set.
        inline for (0..block_ways) |way| {
            const b = &self.blocks().ptr[set + way];
            if (b.pc == pc) {
                const x = self.priv.tlb_x[2 * @as(usize, @intCast((pc >> page_shift) & (tlb_n - 1))) ..][0..2];
                if (b.tgen == x[0].gen or b.tgen == x[1].gen) return b;
                return self.lookupSlow(D, set, pc);
            }
        }
        return self.lookupSlow(D, set, pc);
    }

    noinline fn lookupSlow(self: *Cpu, comptime D: type, set: usize, pc: u64) D.LookupError!*Block {
        count(self, "lookups_slow", 1);
        try D.check(pc);
        const host = try self.execHost(pc);
        const gen = self.execGen(pc);
        const host_page = host & ~page_mask;
        const ro_sealed = jc.enabled and (self.priv.jit.caps & jc.cap_ro_zero_smc != 0) and
            self.execRoSealed(pc) and !self.physEverWritable(host_page);
        if (ro_sealed) self.markPhysRoSealed(host_page, pc >> page_shift);
        const ways = self.blocks().ptr[set..][0..block_ways];
        for (ways) |*b| {
            if (b.pc == pc and b.host == host and b.op != op_gone and D.validate(self, b)) {
                if (jc.enabled and ro_sealed) {
                    _ = jc.validateRoSlot(self, D, b, gen);
                }
                b.tgen = gen;
                self.recordExecBlock(pc, b.mask);
                self.setBlockRoSealed(b, ro_sealed);
                if (!ro_sealed) self.markCode(host_page, b.mask);
                count(self, "revalidated", 1);
                return b;
            }
        }
        count(self, "decoded", 1);
        const v = &self.after(u8, self.priv.lay.victim)[set / block_ways];
        // Reuse a way that already holds this pc (stale copy), else the victim.
        const way: usize = for (ways, 0..) |*b, i| {
            if (b.pc == pc) break i;
        } else blk: {
            const w = if (jc.enabled) jc.victim(self, ways, v.*) else v.*;
            v.* = (v.* + 1) & (block_ways - 1);
            break :blk w;
        };
        const b = &self.blocks().ptr[set + way];
        // Preserve compile countdown across nursery/tenured op discards (`op_gone`),
        // NOT across SMC instruction rewrites (`D.validate` failed above): otherwise
        // repeatedly mutated short-lived SMC trampolines accumulate heat across
        // distinct code generations and thrash the JIT compiler right before eviction.
        const was_gone = b.op == op_gone;
        const use_ring = self.priv.nursery >= 2 * (1 + D.max_slots);
        if (self.priv.nur_cap != self.priv.nursery) {
            self.resetNursery();
        } else if (use_ring) {
            self.nurEnsure(1 + D.max_slots, b);
        } else if (self.priv.ops_used + D.max_slots > self.priv.nursery) {
            self.resetNursery();
        }
        const heat: u32 = if (jc.enabled and was_gone and b.pc == pc and b.host == host and b.jx.st < jc.compiled) b.jx.st else jc.never;
        if (stats_on) a64_tier.axDecode(self, b, pc, host);
        if (stats_on and heat == jc.never) a64_tier.axLost(self, b, false);
        if (jc.enabled) jc.drop(self, b); // its code belongs to the old contents
        if (use_ring) {
            const rec_pos = self.priv.ops_used;
            self.priv.ops_used = rec_pos + 1;
            D.decode(self, b, pc, host);
            const rec_size: u32 = @intCast(self.priv.ops_used - rec_pos);
            self.nurRecord(rec_pos).* = .{ .block = @intCast(set + way), .size = rec_size };
            self.priv.nur_live += rec_size;
        } else {
            D.decode(self, b, pc, host);
        }
        b.tgen = gen;
        self.recordExecBlock(pc, b.mask);
        b.jx = if (jc.enabled) jc.newBlock(self) else .{};
        if (jc.enabled and heat != jc.never) b.jx.st = heat;
        self.setBlockRoSealed(b, ro_sealed);
        if (!ro_sealed) self.markCode(host_page, b.mask);
        return b;
    }

    /// The op arena as `T` (a 16-byte op type of some ISA).
    pub inline fn opArena(self: *const Cpu, comptime T: type) [*]T {
        comptime std.debug.assert(@sizeOf(T) == @sizeOf(Slot) and @alignOf(T) <= @alignOf(Slot));
        return self.after(T, self.priv.lay.ops);
    }
};

comptime {
    // Layout must match include/kw_emu.h exactly.
    std.debug.assert(@sizeOf(usize) == 8); // pointer field in kw_cpu
    // The default size holds what it always did, and every size the nursery
    // of the default at least.
    const default = Layout.of(cpu_size);
    std.debug.assert(default.ops + nops_default * @sizeOf(Slot) <= cpu_size);
    std.debug.assert(default.nops == nops_default and default.ring == ten_default);
    for (cpu_size >> 20..(cpu_size_max >> 20) + 1) |mib| {
        const l = Layout.of(mib << 20);
        std.debug.assert(l.ops + @as(usize, l.nops) * @sizeOf(Slot) <= mib << 20);
        std.debug.assert(l.nops - l.ring >= nops_default - ten_default);
        std.debug.assert(l.npool <= jc.npool_max);
    }
    // Compiled code names a block by its offset from the cpu in 24 bits (jitcore.zig `enter`).
    std.debug.assert(Layout.of(cpu_size_max).pool <= 1 << 24);
    // DLog: 15-bit indices; WRmap: 1 + slot in a u16.
    std.debug.assert(dtlb_bits >= 10 and dtlb_bits <= 14);
    std.debug.assert(dlog_len < 1 << 16);
    std.debug.assert(tlb_bits <= 16); // XLog: set indexes in a u16
    // Cache-line invalidation (`invalidateLineSets`) relies on all 16
    // instructions of a 64-byte line mapping to a contiguous 16-set slice,
    // and all 64 lines of a 4 KiB page mapping to disjoint 16-set slices.
    std.debug.assert(block_pc_shift == 2 and nsets_default >= 1024 and block_pc_hi_shift >= page_shift);
    // harness.zig reads this layout
    std.debug.assert(@sizeOf(Stats) == (11 + 192 + (if (stats_on) 2 + 192 + 40 + 64 + 3 * gen_words_n else 0)) * 8);
    if (stats_on) std.debug.assert(jc.Jx.end <= 64);
    std.debug.assert(cpu_size == c.KW_CPU_SIZE and cpu_size_max == c.KW_CPU_SIZE_MAX);
    std.debug.assert(abi_version == c.KW_ABI_VERSION);
    std.debug.assert(@alignOf(Cpu) == 8);
    std.debug.assert(@sizeOf(Slot) == 16);
    for (.{ "phys_base", "pgd", "irq_pending", "budget", "icount", "ev", "jit_busy", "flush_all", "cache_size", "cache_hold", "cache_ask" }) |f|
        std.debug.assert(@offsetOf(Cpu, f) == @offsetOf(c.struct_kw_cpu, f));
    std.debug.assert(@offsetOf(Cpu, "priv") >= @sizeOf(c.struct_kw_cpu));
    std.debug.assert(@sizeOf(Event) == @sizeOf(c.struct_kw_event));
    for (.{ "kind", "access", "addr", "insn" }) |f|
        std.debug.assert(@offsetOf(Event, f) == @offsetOf(c.struct_kw_event, f));
    // struct kw_regs and the KW_ISA_* bits are checked in src/a64/run.zig.
    for (.{ "budget", "syscall", "fault", "illegal", "breakpoint", "misaligned", "interrupt" }, .{
        c.KW_EV_BUDGET, c.KW_EV_SYSCALL, c.KW_EV_FAULT, c.KW_EV_ILLEGAL, c.KW_EV_BREAKPOINT, c.KW_EV_MISALIGNED, c.KW_EV_INTERRUPT,
    }) |name, v| std.debug.assert(@intFromEnum(@field(core.Kind, name)) == v);
    std.debug.assert(@intFromEnum(core.Access.read) == c.KW_ACCESS_READ);
    std.debug.assert(@intFromEnum(core.Access.write) == c.KW_ACCESS_WRITE);
    std.debug.assert(@intFromEnum(core.Access.exec) == c.KW_ACCESS_EXEC);
}

// ---- C ABI -----------------------------------------------------------------------

/// kw_cpu_init: `size` is whole MiB from `cpu_size` to `cpu_size_max`. The
/// caches start with the layout of `cpu_size`, and only its bytes and
/// `dropped` are written before they grow, so a host commits no memory for
/// the rest until then. A `size` whose ring is no larger than `cpu_size`'s
/// is used in full at once: what `Grow` measures is what the ring cannot hold.
pub fn cpuInit(cpu: *Cpu, size: usize) void {
    std.debug.assert(size >= cpu_size and size <= cpu_size_max and size % (1 << 20) == 0);
    const first = if (Layout.of(size).ring > Layout.of(cpu_size).ring) cpu_size else size;
    const words: [*]volatile u64 = @ptrCast(cpu);
    for (0..first / 8) |i| words[i] = 0;
    cpu.priv.hart = .{}; // no exclusive monitor open
    cpu.priv.gen = 1;
    cpu.priv.ro_code_epoch = 1;
    cpu.priv.grow.max = size;
    cpu.setLayout(first);
    cpu.priv.dlog.n = dlog_len + 1; // every entry may hold anything
    cpu.priv.xlog.n = xlog_len + 1;
    cpu.flushAll();
    cpu.resetCache();
    if (jc.enabled) jc.init(cpu);
}

pub fn setPgd(cpu: *Cpu, pgd: u64) void {
    const pgd_changed = cpu.pgd != pgd;
    cpu.pgd = pgd;
    cpu.flushTlbOnly();
    if (jc.enabled and pgd_changed and cpu.priv.ro_has_sealed != 0) {
        // `flushTlbOnly()` cleared `tlb_x`, `xfer`, and `ras`: both single-page and
        // cross-page RO-sealed slots survive across `switch_mm` and revalidate every
        // sibling's VA->PA mapping and code bytes in `lookupSlow -> validateRoSlot`.
        cpu.priv.ro_code_epoch +%= 1;
    }
    if (jc.enabled) jc.resetFnTracker(cpu);
    cpu.priv.hart.resv = core.no_resv;
}

pub fn clearReservation(cpu: *Cpu) void {
    cpu.priv.hart.resv = core.no_resv;
}

/// kw_host_reset: the memory now belongs to a new module instance, whose
/// table holds the stubs again. Forget compiled code without freeing it,
/// ask the new host for its JIT, then drop every decoded block.
pub fn hostReset(cpu: *Cpu) void {
    if (jc.enabled) {
        cpu.hwFlushAll();
        const ew: [*]volatile u64 = &cpu.priv.phys_ever_writable;
        for (0..phys_bitmap_words) |i| ew[i] = 0;
        const cw: [*]volatile u64 = &cpu.priv.phys_cur_writable;
        for (0..phys_bitmap_words) |i| cw[i] = 0;
        const st: [*]volatile u64 = &cpu.priv.phys_smc_tainted;
        for (0..phys_bitmap_words) |i| st[i] = 0;
        cpu.priv.phys_cur_w_log_n = 0;
        cpu.clearRoSealedState();
        cpu.priv.ro_code_epoch +%= 1;
        jc.forgetHost(cpu);
        if (cpu.priv.hw_perm_base != 0) {
            const perm: [*]u8 = @ptrFromInt(@as(usize, @intCast(cpu.priv.hw_perm_base)));
            _ = setHwMmu(cpu, perm, cpu.priv.hw_va_limit);
        }
    }
    cpu.resetCache();
}

/// Configure the optional Phase-1 hardware MMU (`CAP_HW_MMU`, memory 1).
/// Queries host granularity via `kw_host_jit_mmu(0, ...)` and resets `memory 1`.
/// Returns the active granularity (`4096`/`16384`/`65536`), or `0` if disabled.
pub fn setHwMmu(cpu: *Cpu, perm_ptr: ?[*]u8, va_limit: u64) u32 {
    if (!jc.enabled) return 0;
    cpu.hwFlushAll();
    cpu.priv.hw_perm_base = 0;
    cpu.priv.hw_va_limit = 0;
    cpu.priv.hw_gran = 0;
    cpu.priv.hw_log_n = 0;
    const p = perm_ptr orelse {
        jc.hw_mmu_ok = false;
        return 0;
    };
    const caps = cpu.priv.jit.caps;
    if (caps & jc.cap_hw_mmu == 0 or caps & jc.cap_mem32 == 0) return 0;
    const g_raw = jc.hostMmu(0, 0, 0, 0);
    if (g_raw < 4096 or g_raw > 65536) return 0;
    const g: u32 = @intCast(g_raw);
    if (g & (g - 1) != 0) return 0;
    cpu.priv.hw_perm_base = @intFromPtr(p);
    cpu.priv.hw_va_limit = @min(va_limit, @as(u64, 1) << 32);
    cpu.priv.hw_gran = g;
    jc.hw_mmu_ok = true;
    _ = jc.hostMmu(4, 0, 0, 0); // RESET
    return g;
}

pub fn exportHwMmu() void {
    @export(&kw_set_hw_mmu, .{ .name = "kw_set_hw_mmu" });
    @export(&kw_get_hw_mmu_gran, .{ .name = "kw_get_hw_mmu_gran" });
}

fn kw_set_hw_mmu(cpu: *Cpu, perm_ptr: [*]u8, va_limit: u64) callconv(.c) void {
    _ = setHwMmu(cpu, perm_ptr, va_limit);
}

fn kw_get_hw_mmu_gran(cpu: *const Cpu) callconv(.c) u32 {
    return cpu.priv.hw_gran;
}

/// -Dkwemu-stats with the JIT only (not part of the ABI): the struct kw_cpu
/// whose emit buffer is `buf` (the pointer kw_host_jit_compile receives),
/// so a host can find the cpu to pass to kw_debug_stats. Exported by
/// src/a64/run.zig.
pub fn kw_debug_cpu_of_jit_buf(buf: usize) callconv(.c) usize {
    return buf - (@offsetOf(Cpu, "priv") + @offsetOf(Priv, "jit") + @offsetOf(jc.State, "buf"));
}

// Named for the filter of the wasm64+jit unit tests (build.zig), where the pool has entries.
test "a64 jit: Layout.of scales the caches with struct kw_cpu's size" {
    const t = std.testing;
    // MiB, ring ops, block-table sets.
    for ([_][3]u32{ .{ 9, 128, 8192 }, .{ 11, 128, 8192 }, .{ 12, 256, 8192 }, .{ 16, 256, 16384 }, .{ 23, 256, 16384 }, .{ 24, 512, 16384 } }) |row| {
        const l = Layout.of(@as(usize, row[0]) << 20);
        try t.expectEqual(row[1] * 1024, l.ring);
        try t.expectEqual(row[2], l.set_mask + 1);
        if (jc.enabled) try t.expectEqual(l.ring / 128, l.npool);
    }
}

// Named for the filter of the wasm64+jit unit tests (build.zig), which import it.
test "a64 jit: kw_debug_cpu_of_jit_buf finds the cpu of its emit buffer" {
    if (!jc.enabled) return error.SkipZigTest;
    const cpu = try std.testing.allocator.create(Cpu);
    defer std.testing.allocator.destroy(cpu);
    try std.testing.expectEqual(@intFromPtr(cpu), kw_debug_cpu_of_jit_buf(@intFromPtr(&cpu.priv.jit.buf)));
}

test "a64 jit: CAP_RO_ZERO_SMC exact PFN sealing, mprotect trap-upgrade, writable alias, CAP_NO_BUDGET, and slot_ref clock" {
    if (!jc.enabled) return error.SkipZigTest;
    const t = std.testing;
    const a64_mach = @import("../a64/machine.zig");
    const m = try t.allocator.create(a64_mach.Machine);
    defer t.allocator.destroy(m);
    m.* = try a64_mach.Machine.init(t.allocator);
    defer m.deinit();

    // Enable CAP_RO_ZERO_SMC explicitly on this CPU.
    const orig_caps = m.cpu.priv.jit.caps;
    jc.applyCaps(m.cpu, orig_caps | jc.cap_ro_zero_smc);

    // 1. RO executable `.text` page (pte_r | pte_x, NO pte_w!) with a self-loop + SVC #0.
    const text_va: u64 = 0x10000;
    const text_pa = m.frame();
    const prog = [_]u32{
        0x9100_0400, // 0x10000: add x0, x0, #1
        0xf100_0421, // 0x10004: subs x1, x1, #1
        0x54ff_ffc1, // 0x10008: b.ne 0x10000 (self-loop!)
        0xd400_0001, // 0x1000c: svc #0
    };
    @memcpy(m.bytes(text_pa)[0 .. prog.len * 4], std.mem.sliceAsBytes(&prog));
    m.map(text_va, text_pa, pte_r | pte_x);

    m.regs.pc = text_va;
    m.regs.x[0] = 0;
    m.regs.x[1] = 5;
    try t.expectEqual(@as(u32, a64_mach.EV_SYSCALL), m.run(100_000));
    try t.expectEqual(@as(u64, 5), m.regs.x[0]);

    // Verify RO sealing: physical page is RO-sealed, NEVER marked in `marks`, and slot_ref set!
    const host_page = @intFromPtr(m.bytes(text_pa).ptr);
    try t.expect(m.cpu.physIsRoSealed(host_page));
    try t.expect(!m.cpu.physEverWritable(host_page));
    try t.expect(!m.cpu.isMarked(host_page));
    const blk0 = try m.cpu.lookupIn(a64_tier.Blocks, text_va);
    try t.expect(m.cpu.isBlockRoSealed(blk0));
    try t.expect(blk0.jx.st >= jc.compiled);
    try t.expectEqual(@as(u8, 1), m.cpu.priv.jit.slot_ref[jc.slotIndex(blk0)]);
    const epoch_before = m.cpu.priv.ro_code_epoch;

    // 2. Simulate `mprotect(text_va, 4096, PROT_READ|PROT_WRITE|PROT_EXEC)`:
    // update PTE to add `pte_w` and call `flushRange` (NOT flushAll)!
    const pte_ptr: *u64 = @ptrFromInt(m.cpu.phys_base +% blk_pte_pa: {
        var tb = m.root;
        var level: u6 = 3;
        while (level > 0) : (level -= 1) {
            const e = hostLoad(u64, m.cpu.phys_base +% tb +% ((text_va >> (12 + 9 * level)) & 511) * 8);
            tb = ((e >> 10) & ppn_mask) << 12;
        }
        break :blk_pte_pa tb +% ((text_va >> 12) & 511) * 8;
    });
    pte_ptr.* |= pte_w;
    m.cpu.flushRange(text_va, text_va + 4096);

    // Trap-upgrade must have fired: epoch bumped, block unsealed, PFN marked ever_writable!
    try t.expect(m.cpu.priv.ro_code_epoch > epoch_before);
    try t.expect(!m.cpu.physIsRoSealed(host_page));
    try t.expect(m.cpu.physEverWritable(host_page));
    try t.expect(!m.cpu.isBlockRoSealed(blk0));

    // Patch instruction in place: `add x0, x0, #3` (0x9100_0c00) via guest store!
    try m.cpu.store(u32, text_va, 0x9100_0c00);
    m.cpu.priv.smc = 0;

    // Re-run and verify the patched immediate takes effect (5 * 3 = 15)!
    m.regs.pc = text_va;
    m.regs.x[0] = 0;
    m.regs.x[1] = 5;
    try t.expectEqual(@as(u32, a64_mach.EV_SYSCALL), m.run(100_000));
    try t.expectEqual(@as(u64, 15), m.regs.x[0]);
    try t.expect(!m.cpu.physIsRoSealed(host_page));

    // 3. Writable-alias trap-upgrade WITHOUT `mprotect` on the RX VA!
    const text2_va: u64 = 0x20000;
    const alias_va: u64 = 0x30000;
    const text2_pa = m.frame();
    const prog2 = [_]u32{ 0x9100_0400, 0xd400_0001 }; // add x0, x0, #1; svc #0
    @memcpy(m.bytes(text2_pa)[0 .. prog2.len * 4], std.mem.sliceAsBytes(&prog2));
    m.map(text2_va, text2_pa, pte_r | pte_x);
    m.map(alias_va, text2_pa, pte_r | pte_w);
    const host_page2 = @intFromPtr(m.bytes(text2_pa).ptr);

    m.regs.pc = text2_va;
    m.regs.x[0] = 10;
    try t.expectEqual(@as(u32, a64_mach.EV_SYSCALL), m.run(100_000));
    try t.expectEqual(@as(u64, 11), m.regs.x[0]);
    try t.expect(m.cpu.physIsRoSealed(host_page2));

    // Write through the RW alias VA without flushing `text2_va`!
    const epoch2 = m.cpu.priv.ro_code_epoch;
    try m.cpu.store(u32, alias_va, 0x9100_1400); // add x0, x0, #5
    m.cpu.priv.smc = 0;
    try t.expect(m.cpu.priv.ro_code_epoch > epoch2);
    try t.expect(!m.cpu.physIsRoSealed(host_page2));

    // Re-execute `text2_va`: must see the patched `+5`!
    m.regs.pc = text2_va;
    m.regs.x[0] = 10;
    try t.expectEqual(@as(u32, a64_mach.EV_SYSCALL), m.run(100_000));
    try t.expectEqual(@as(u64, 15), m.regs.x[0]);

    // 4. CAP_NO_BUDGET: self-loop executes cleanly with 0 l_jl countdown & exact regs!
    m.cpu.resetCache();
    jc.applyCaps(m.cpu, orig_caps | jc.cap_ro_zero_smc | jc.cap_no_budget);
    m.regs.pc = text_va;
    m.regs.x[0] = 0;
    m.regs.x[1] = 20;
    try t.expectEqual(@as(u32, a64_mach.EV_SYSCALL), m.run(10)); // even tiny budget=10 completes loop!
    try t.expectEqual(@as(u64, 60), m.regs.x[0]);
}

test "a64 jit: fine-grained IC IVAU O(1) fast-skip, page-scoped RO upgrade, and CAP_HW_MMU hwMarkCode / hwFlushRange" {
    if (!jc.enabled) return error.SkipZigTest;
    const t = std.testing;
    const a64_mach = @import("../a64/machine.zig");
    const m = try t.allocator.create(a64_mach.Machine);
    defer t.allocator.destroy(m);
    m.* = try a64_mach.Machine.init(t.allocator);
    defer m.deinit();

    const orig_caps = m.cpu.priv.jit.caps;
    jc.applyCaps(m.cpu, orig_caps | jc.cap_ro_zero_smc);

    // 1. Two independent RO-sealed pages: runtime page A (0x10000) and page B (0x20000),
    // plus an RWX JIT buffer page C (0x410000, colliding modulo 4 MiB with A in ro_vpn_bloom).
    const va_a: u64 = 0x10000;
    const va_b: u64 = 0x20000;
    const va_c: u64 = 0x410000;
    const pa_a = m.frame();
    const pa_b = m.frame();
    const pa_c = m.frame();
    const prog_a = [_]u32{ 0x9100_0400, 0xd400_0001 }; // add x0, x0, #1; svc #0
    const prog_b = [_]u32{ 0x9100_0800, 0xd400_0001 }; // add x0, x0, #2; svc #0
    const prog_c = [_]u32{ 0x9100_0c00, 0xd400_0001 }; // add x0, x0, #3; svc #0
    @memcpy(m.bytes(pa_a)[0..8], std.mem.sliceAsBytes(&prog_a));
    @memcpy(m.bytes(pa_b)[0..8], std.mem.sliceAsBytes(&prog_b));
    @memcpy(m.bytes(pa_c)[0..8], std.mem.sliceAsBytes(&prog_c));
    m.map(va_a, pa_a, pte_r | pte_x);
    m.map(va_b, pa_b, pte_r | pte_x);
    m.map(va_c, pa_c, pte_r | pte_w | pte_x);

    const host_a = @intFromPtr(m.bytes(pa_a).ptr);
    const host_b = @intFromPtr(m.bytes(pa_b).ptr);
    const host_c = @intFromPtr(m.bytes(pa_c).ptr);

    // O(1) fast-skip on page C before it has any decoded/compiled code!
    try t.expect(!m.cpu.hasCodeOnPage(host_c));
    const gen_before_skip = m.cpu.priv.gen;
    m.cpu.icInvalidate(va_c);
    try t.expectEqual(gen_before_skip, m.cpu.priv.gen);
    try t.expectEqual(@as(u32, 0), m.cpu.priv.smc);

    // Execute A, B (both RO-sealed & compiled) and C (RWX SMC-tracked).
    m.regs.pc = va_a;
    m.regs.x[0] = 0;
    try t.expectEqual(@as(u32, a64_mach.EV_SYSCALL), m.run(1000));
    try t.expectEqual(@as(u64, 1), m.regs.x[0]);

    m.regs.pc = va_b;
    m.regs.x[0] = 0;
    try t.expectEqual(@as(u32, a64_mach.EV_SYSCALL), m.run(1000));
    try t.expectEqual(@as(u64, 2), m.regs.x[0]);

    m.regs.pc = va_c;
    m.regs.x[0] = 0;
    try t.expectEqual(@as(u32, a64_mach.EV_SYSCALL), m.run(1000));
    try t.expectEqual(@as(u64, 3), m.regs.x[0]);

    const blk_a = try m.cpu.lookupIn(a64_tier.Blocks, va_a);
    const blk_b = try m.cpu.lookupIn(a64_tier.Blocks, va_b);
    const slot_a = jc.slotOf(blk_a);
    const tgen_a = blk_a.tgen;
    try t.expect(slot_a != 0);
    try t.expect(jc.slotOf(blk_b) != 0);
    try t.expect(m.cpu.isBlockRoSealed(blk_a));
    try t.expect(m.cpu.isBlockRoSealed(blk_b));
    try t.expect(m.cpu.hasCodeOnPage(host_a));
    try t.expect(m.cpu.hasCodeOnPage(host_c));

    // O(1) fast-skip on an untouched cache line (+64) of marked page C!
    const gen_before_line1 = m.cpu.priv.gen;
    m.cpu.icInvalidate(va_c + 64);
    try t.expectEqual(gen_before_line1, m.cpu.priv.gen);
    try t.expectEqual(@as(u32, 0), m.cpu.priv.smc);

    // Flush range on C (colliding modulo 4 MiB with RO page A in ro_vpn_bloom!):
    // must NOT evict A or bump ro_code_epoch!
    const epoch_before_bloom = m.cpu.priv.ro_code_epoch;
    m.cpu.flushRange(va_c, va_c + 4096);
    try t.expectEqual(epoch_before_bloom, m.cpu.priv.ro_code_epoch);
    try t.expectEqual(slot_a, jc.slotOf(blk_a));
    try t.expectEqual(tgen_a, blk_a.tgen);
    try t.expect(m.cpu.isBlockRoSealed(blk_a));

    // Page-scoped IC IVAU on RO-sealed page B: evicts ONLY B's RO slot,
    // leaving unrelated RO-sealed page A completely untouched!
    const prog_b2 = [_]u32{ 0x9100_1c00, 0xd400_0001 }; // add x0, x0, #7; svc #0
    @memcpy(m.bytes(pa_b)[0..8], std.mem.sliceAsBytes(&prog_b2));
    m.cpu.icInvalidate(va_b);
    m.cpu.priv.smc = 0;
    try t.expect(!m.cpu.physIsRoSealed(host_b));
    try t.expect(m.cpu.physIsRoSealed(host_a));
    try t.expect(m.cpu.isBlockRoSealed(blk_a));
    try t.expectEqual(slot_a, jc.slotOf(blk_a));
    try t.expectEqual(tgen_a, blk_a.tgen);

    m.regs.pc = va_b;
    m.regs.x[0] = 0;
    try t.expectEqual(@as(u32, a64_mach.EV_SYSCALL), m.run(1000));
    try t.expectEqual(@as(u64, 7), m.regs.x[0]);
    try t.expectEqual(slot_a, jc.slotOf(blk_a));

    // 2. CAP_HW_MMU exact `hwMarkCode` & `hwFlushRange` collision preservation:
    // Use a 4 KiB-aligned 2-page contiguous pair for a 16 KiB granule test.
    const perm_buf = try t.allocator.alloc(u8, 4096);
    defer t.allocator.free(perm_buf);
    @memset(perm_buf, 0);

    // Allocate a 16 KiB-aligned host region inside m.mem for two 16 KiB granules.
    const data_va: u64 = 0x80000;
    const jit_va: u64 = 0x84000;
    const collide_va: u64 = jit_va + hw_cache_n * 16384; // same hwCacheIdx as jit_va!
    // Map data_va (RW) and jit_va (RW) + jit_va+4096 (RW neighbor in same 16 KiB granule).
    // Align m.next to 16 KiB so host_base is 16 KiB aligned.
    m.next = std.mem.alignForward(u64, m.next, 16384);
    const data_pa = m.frame();
    _ = m.frame();
    _ = m.frame();
    _ = m.frame();
    const jit_pa0 = m.frame();
    const jit_pa1 = m.frame();
    _ = m.frame();
    _ = m.frame();
    m.map(data_va, data_pa, pte_r | pte_w);
    m.map(jit_va, jit_pa0, pte_r | pte_w);
    m.map(jit_va + 4096, jit_pa1, pte_r | pte_w);

    const data_host = @intFromPtr(m.bytes(data_pa).ptr);
    const jit_host0 = @intFromPtr(m.bytes(jit_pa0).ptr);
    // Only run the exact-PFN check when host addresses are 16 KiB aligned and < 2^44.
    if (data_host & 16383 == 0 and jit_host0 & 16383 == 0 and data_host >> 44 == 0 and jit_host0 >> 44 == 0) {
        m.cpu.priv.hw_perm_base = @intFromPtr(perm_buf.ptr);
        m.cpu.priv.hw_va_limit = 4096 * page_size;
        m.cpu.priv.hw_gran = 16384;
        defer {
            m.cpu.priv.hw_perm_base = 0;
            m.cpu.priv.hw_va_limit = 0;
            m.cpu.priv.hw_gran = 0;
            m.cpu.priv.hw_log_n = 0;
            m.cpu.priv.hw_any_w_mapped = 0;
        }

        // Prime tlb_w on data_va and simulate mapped memory-1 slots in hw_map_cache.
        try m.cpu.store(u32, data_va, 0x1234);
        try m.cpu.store(u32, jit_va, 0x5678);
        m.cpu.hwMarkDirtyChunk(data_va);
        m.cpu.hwMarkDirtyChunk(jit_va);
        perm_buf[@intCast(data_va >> page_shift)] = 3; // R|W
        perm_buf[@intCast(jit_va >> page_shift)] = 3; // R|W
        perm_buf[@intCast((jit_va + 4096) >> page_shift)] = 3; // R|W neighbor
        m.cpu.priv.hw_any_w_mapped = 1;
        m.cpu.priv.hw_map_cache[m.cpu.hwCacheIdx(data_va)] = Cpu.hwCacheKey(data_va, data_host, 2);
        m.cpu.priv.hw_map_cache[m.cpu.hwCacheIdx(jit_va)] = Cpu.hwCacheKey(jit_va, jit_host0, 2);

        // hwMarkCode(jit_host0): clears ONLY jit_va's W bit, keeps data_va W,
        // jit_va+4096 neighbor W, and data_va's tlb_w entry 100% intact!
        m.cpu.hwMarkCode(jit_host0);
        try t.expectEqual(@as(u8, 1), perm_buf[@intCast(jit_va >> page_shift)]);
        try t.expectEqual(@as(u8, 3), perm_buf[@intCast((jit_va + 4096) >> page_shift)]);
        try t.expectEqual(@as(u8, 3), perm_buf[@intCast(data_va >> page_shift)]);
        try t.expectEqual(data_va >> page_shift, m.cpu.priv.tlb_w[dtlbIdx(data_va >> page_shift)].tag);
        try t.expectEqual(@as(u8, 1), m.cpu.priv.hw_any_w_mapped);

        // Flip jit_va PTE from RW -> RX (neighbor jit_va+4096 remains RW, so block_prot stays 2):
        // hwFlushRange refreshes hw_perm[jit_va] = 1 in place with 0 OS syscalls and keeps cache!
        const jit_pte: *u64 = @ptrFromInt(m.cpu.phys_base +% blk_pte_jit: {
            var tb = m.root;
            var level: u6 = 3;
            while (level > 0) : (level -= 1) {
                const e = hostLoad(u64, m.cpu.phys_base +% tb +% ((jit_va >> (12 + 9 * level)) & 511) * 8);
                tb = ((e >> 10) & ppn_mask) << 12;
            }
            break :blk_pte_jit tb +% ((jit_va >> 12) & 511) * 8;
        });
        perm_buf[@intCast(jit_va >> page_shift)] = 3; // simulate pre-mprotect RW
        jit_pte.* = (jit_pte.* & ~pte_w) | pte_x;
        m.cpu.hwFlushRange(jit_va, jit_va + 4096);
        try t.expectEqual(@as(u8, 1), perm_buf[@intCast(jit_va >> page_shift)]);
        try t.expectEqual(@as(u8, 3), perm_buf[@intCast((jit_va + 4096) >> page_shift)]);
        try t.expectEqual(Cpu.hwCacheKey(jit_va, jit_host0, 2), m.cpu.priv.hw_map_cache[m.cpu.hwCacheIdx(jit_va)]);

        // Collision test: place an unrelated slot key (`collide_va`) in `hw_map_cache[cidx]`,
        // then call `hwFlushRange(jit_va, jit_va + 4096)` -> MUST NOT wipe `collide_va`'s slot!
        const other_key = Cpu.hwCacheKey(collide_va, data_host, 1);
        m.cpu.priv.hw_map_cache[m.cpu.hwCacheIdx(jit_va)] = other_key;
        m.cpu.hwFlushRange(jit_va, jit_va + 4096);
        try t.expectEqual(other_key, m.cpu.priv.hw_map_cache[m.cpu.hwCacheIdx(jit_va)]);
        try t.expectEqual(@as(u8, 0), perm_buf[@intCast(jit_va >> page_shift)]);
    }
}

test "a64 jit: flushAll invalidates single-page multi-member RO-sealed slots and flushRange detects RO even with cleared hw_perm" {
    if (!jc.enabled) return error.SkipZigTest;
    const t = std.testing;
    const a64_mach = @import("../a64/machine.zig");
    const m = try t.allocator.create(a64_mach.Machine);
    defer t.allocator.destroy(m);
    m.* = try a64_mach.Machine.init(t.allocator);
    defer m.deinit();

    const orig_caps = m.cpu.priv.jit.caps;
    jc.applyCaps(m.cpu, orig_caps | jc.cap_ro_zero_smc);

    // 1. Single RO page with two blocks: B0 at 0x10000 (`cbnz x2, +0x100; add x0, x0, #10; svc`)
    // and B1 at 0x10100 (`add x0, x0, #1; svc`). Both compile into an RO-sealed single-page
    // region (page_ro_sealed=1, page_ro_cross=0).
    const va: u64 = 0x10000;
    const pa = m.frame();
    const b0_words = [_]u32{
        0xb500_0802, // 0x10000: cbnz x2, +0x100 (64 words -> 0x10100)
        0x9100_2800, // 0x10004: add x0, x0, #10
        0xd400_0001, // 0x10008: svc #0
    };
    const b1_init = [_]u32{
        0x9100_0400, // 0x10100: add x0, x0, #1
        0xd400_0001, // 0x10104: svc #0
    };
    @memcpy(m.bytes(pa)[0 .. b0_words.len * 4], std.mem.sliceAsBytes(&b0_words));
    @memcpy(m.bytes(pa)[0x100 .. 0x100 + b1_init.len * 4], std.mem.sliceAsBytes(&b1_init));
    m.map(va, pa, pte_r | pte_x);
    const host_page = @intFromPtr(m.bytes(pa).ptr);

    // Run B1 directly first so it is decoded/compiled, then run B0 -> B1 so both are RO-sealed.
    m.regs.pc = va + 0x100;
    m.regs.x[0] = 0;
    try t.expectEqual(@as(u32, a64_mach.EV_SYSCALL), m.run(10_000));
    try t.expectEqual(@as(u64, 1), m.regs.x[0]);

    m.regs.pc = va;
    m.regs.x[0] = 0;
    m.regs.x[2] = 1;
    try t.expectEqual(@as(u32, a64_mach.EV_SYSCALL), m.run(10_000));
    try t.expectEqual(@as(u64, 1), m.regs.x[0]);

    const blk0 = try m.cpu.lookupIn(a64_tier.Blocks, va);
    const blk1 = try m.cpu.lookupIn(a64_tier.Blocks, va + 0x100);
    try t.expect(m.cpu.physIsRoSealed(host_page));
    try t.expect(m.cpu.isBlockRoSealed(blk0));
    try t.expect(m.cpu.isBlockRoSealed(blk1));
    try t.expect(jc.slotOf(blk0) != 0);
    try t.expect(jc.slotOf(blk1) != 0);

    // Kernel C rewrites ONLY B1 (leaving B0 byte-identical!) and issues `flushAll()`.
    // `flushAll()` bumps `ro_code_epoch` and flushes `tlb_x`/`xfer`/`ras` in O(1);
    // re-entering unchanged B0 triggers `lookupSlow -> validateRoSlot` which detects
    // the patched sibling B1, drops the stale slot, and executes updated B1 (42, NOT 1)!
    const b1_v2 = [_]u32{ 0x9100_a800, 0xd400_0001 }; // add x0, x0, #42; svc #0
    @memcpy(m.bytes(pa)[0x100 .. 0x100 + b1_v2.len * 4], std.mem.sliceAsBytes(&b1_v2));
    const epoch0 = m.cpu.priv.ro_code_epoch;
    m.cpu.flushAll();
    try t.expect(m.cpu.priv.ro_code_epoch > epoch0);

    // Re-running from unchanged B0 MUST execute updated B1 (42, NOT stale 1)!
    m.regs.pc = va;
    m.regs.x[0] = 0;
    m.regs.x[2] = 1;
    try t.expectEqual(@as(u32, a64_mach.EV_SYSCALL), m.run(10_000));
    try t.expectEqual(@as(u64, 42), m.regs.x[0]);
    try t.expect(m.cpu.physIsRoSealed(host_page));
    try t.expect(jc.slotOf(blk0) != 0);

    // Same check for `flushRange` >= `flush_range_max` pages (O(1) lazy revalidation).
    const b1_v3 = [_]u32{ 0x9101_3400, 0xd400_0001 }; // add x0, x0, #77; svc #0
    @memcpy(m.bytes(pa)[0x100 .. 0x100 + b1_v3.len * 4], std.mem.sliceAsBytes(&b1_v3));
    const epoch1 = m.cpu.priv.ro_code_epoch;
    m.cpu.flushRange(va, va + (flush_range_max + 4) * page_size);
    try t.expect(m.cpu.priv.ro_code_epoch > epoch1);
    m.regs.pc = va;
    m.regs.x[0] = 0;
    m.regs.x[2] = 1;
    try t.expectEqual(@as(u32, a64_mach.EV_SYSCALL), m.run(10_000));
    try t.expectEqual(@as(u64, 77), m.regs.x[0]);

    // 2. Bug B regression: `flushRange` (< `flush_range_max`) MUST still detect and
    // upgrade an RO-sealed page even when `hw_perm[vpn]` was cleared to 0 and `tlb_x`
    // no longer holds the entry!
    const perm_buf = try t.allocator.alloc(u8, 4096);
    defer t.allocator.free(perm_buf);
    @memset(perm_buf, 0);

    const va2: u64 = 0x20000;
    const pa2 = m.frame();
    const prog2 = [_]u32{ 0x9100_1400, 0xd400_0001 }; // add x0, x0, #5; svc #0
    @memcpy(m.bytes(pa2)[0 .. prog2.len * 4], std.mem.sliceAsBytes(&prog2));
    m.map(va2, pa2, pte_r | pte_x);
    const host2 = @intFromPtr(m.bytes(pa2).ptr);

    m.cpu.priv.hw_perm_base = @intFromPtr(perm_buf.ptr);
    m.cpu.priv.hw_va_limit = 4096 * page_size;
    m.cpu.priv.hw_gran = 16384;
    defer {
        m.cpu.priv.hw_perm_base = 0;
        m.cpu.priv.hw_va_limit = 0;
        m.cpu.priv.hw_gran = 0;
        m.cpu.priv.hw_log_n = 0;
        m.cpu.priv.hw_any_w_mapped = 0;
    }

    m.regs.pc = va2;
    m.regs.x[0] = 0;
    try t.expectEqual(@as(u32, a64_mach.EV_SYSCALL), m.run(10_000));
    try t.expectEqual(@as(u64, 5), m.regs.x[0]);
    const blk2 = try m.cpu.lookupIn(a64_tier.Blocks, va2);
    try t.expect(m.cpu.physIsRoSealed(host2));
    try t.expect(m.cpu.isBlockRoSealed(blk2));
    try t.expect(jc.slotOf(blk2) != 0);
    try t.expect((perm_buf[@intCast(va2 >> page_shift)] & hw_perm_ro_code) != 0);

    // Clear `hw_perm[vpn]` and evict `tlb_x` for `va2` (simulating `hw_perm` clear + exec-TLB miss).
    perm_buf[@intCast(va2 >> page_shift)] = 0;
    const xset: usize = @intCast((va2 >> page_shift) & (tlb_n - 1));
    for (m.cpu.priv.tlb_x[2 * xset ..][0..2]) |*x| {
        if (x.tag == va2 >> page_shift) {
            x.tag = invalid_tag;
            x.gen = 0;
            x.flags = 0;
        }
    }

    // `mprotect(va2, 4096, R|W|X)` + small `flushRange`: must STILL detect via `roVpnMaybeSealed`!
    const pte2: *u64 = @ptrFromInt(m.cpu.phys_base +% blk_pte2: {
        var tb = m.root;
        var level: u6 = 3;
        while (level > 0) : (level -= 1) {
            const e = hostLoad(u64, m.cpu.phys_base +% tb +% ((va2 >> (12 + 9 * level)) & 511) * 8);
            tb = ((e >> 10) & ppn_mask) << 12;
        }
        break :blk_pte2 tb +% ((va2 >> 12) & 511) * 8;
    });
    pte2.* |= pte_w;
    m.cpu.flushRange(va2, va2 + 4096);

    try t.expect(!m.cpu.physIsRoSealed(host2));
    try t.expect(m.cpu.physEverWritable(host2));
    try t.expect(!m.cpu.isBlockRoSealed(blk2));
    try t.expectEqual(@as(u32, 0), jc.slotOf(blk2));

    // Patch in place and verify 0 stale code!
    try m.cpu.store(u32, va2, 0x9100_2400); // add x0, x0, #9
    m.cpu.priv.smc = 0;
    m.regs.pc = va2;
    m.regs.x[0] = 0;
    try t.expectEqual(@as(u32, a64_mach.EV_SYSCALL), m.run(10_000));
    try t.expectEqual(@as(u64, 9), m.regs.x[0]);
}

test "a64 jit: 64-byte cache-line IC IVAU and codeStore preserve unmodified hot blocks on same 4 KiB page" {
    if (!jc.enabled) return error.SkipZigTest;
    const t = std.testing;
    const a64_mach = @import("../a64/machine.zig");
    const m = try t.allocator.create(a64_mach.Machine);
    defer t.allocator.destroy(m);
    m.* = try a64_mach.Machine.init(t.allocator);
    defer m.deinit();

    // RWX JIT page with three blocks on distinct 64-byte cache lines of the SAME 4 KiB page:
    //  - Block A at +0x000 (line 0): single-line self-loop (`add x0, x0, #1; subs x1, x1, #1; b.ne -8; svc #0`)
    //  - Block B at +0x100 (line 4): single-line self-loop (`add x0, x0, #10; subs x1, x1, #1; b.ne -8; svc #0`)
    //  - Block C at +0x238 (lines 8 & 9!): crosses 64-byte boundary at +0x240 (`add x0, x0, #2; add x0, x0, #3; svc #0`)
    // Plus a second VA alias (`va_alias`) mapping the same physical page `pa` (PIPT coherence check)
    // and an empty RWX page (`va_empty`) for contiguous IC IVAU sweep fast-skip verification.
    const va: u64 = 0x10000;
    const va_alias: u64 = 0x20000;
    const va_empty: u64 = 0x30000;
    const pa = m.frame();
    const pa_empty = m.frame();

    const prog_a = [_]u32{
        0x9100_0400, // +0x000: add x0, x0, #1
        0xf100_0421, // +0x004: subs x1, x1, #1
        0x54ff_ffc1, // +0x008: b.ne -8
        0xd400_0001, // +0x00c: svc #0
    };
    const prog_b = [_]u32{
        0x9100_2800, // +0x100: add x0, x0, #10
        0xf100_0421, // +0x104: subs x1, x1, #1
        0x54ff_ffc1, // +0x108: b.ne -8
        0xd400_0001, // +0x10c: svc #0
    };
    const prog_c = [_]u32{
        0x9100_0800, // +0x238 (line 8): add x0, x0, #2
        0xd503_201f, // +0x23c (line 8): nop
        0x9100_0c00, // +0x240 (line 9): add x0, x0, #3
        0xd400_0001, // +0x244 (line 9): svc #0
    };
    @memcpy(m.bytes(pa)[0x000 .. 0x000 + prog_a.len * 4], std.mem.sliceAsBytes(&prog_a));
    @memcpy(m.bytes(pa)[0x100 .. 0x100 + prog_b.len * 4], std.mem.sliceAsBytes(&prog_b));
    @memcpy(m.bytes(pa)[0x238 .. 0x238 + prog_c.len * 4], std.mem.sliceAsBytes(&prog_c));
    m.map(va, pa, pte_r | pte_w | pte_x);
    m.map(va_alias, pa, pte_r | pte_w | pte_x);
    m.map(va_empty, pa_empty, pte_r | pte_w | pte_x);

    // Run A, B, C (and B via alias) so all are decoded & compiled (cap_eager in unit tests).
    m.regs.pc = va + 0x000;
    m.regs.x[0] = 0;
    m.regs.x[1] = 5;
    try t.expectEqual(@as(u32, a64_mach.EV_SYSCALL), m.run(10_000));
    try t.expectEqual(@as(u64, 5), m.regs.x[0]);

    m.regs.pc = va + 0x100;
    m.regs.x[0] = 0;
    m.regs.x[1] = 5;
    try t.expectEqual(@as(u32, a64_mach.EV_SYSCALL), m.run(10_000));
    try t.expectEqual(@as(u64, 50), m.regs.x[0]);

    m.regs.pc = va + 0x238;
    m.regs.x[0] = 0;
    try t.expectEqual(@as(u32, a64_mach.EV_SYSCALL), m.run(10_000));
    try t.expectEqual(@as(u64, 5), m.regs.x[0]);

    m.regs.pc = va_alias + 0x000;
    m.regs.x[0] = 0;
    m.regs.x[1] = 3;
    try t.expectEqual(@as(u32, a64_mach.EV_SYSCALL), m.run(10_000));
    try t.expectEqual(@as(u64, 3), m.regs.x[0]);

    m.regs.pc = va_alias + 0x100;
    m.regs.x[0] = 0;
    m.regs.x[1] = 3;
    try t.expectEqual(@as(u32, a64_mach.EV_SYSCALL), m.run(10_000));
    try t.expectEqual(@as(u64, 30), m.regs.x[0]);

    const blk_a = try m.cpu.lookupIn(a64_tier.Blocks, va + 0x000);
    const blk_b = try m.cpu.lookupIn(a64_tier.Blocks, va + 0x100);
    const blk_c = try m.cpu.lookupIn(a64_tier.Blocks, va + 0x238);
    const blk_alias_a = try m.cpu.lookupIn(a64_tier.Blocks, va_alias + 0x000);
    const blk_alias_b = try m.cpu.lookupIn(a64_tier.Blocks, va_alias + 0x100);
    const tgen_b = blk_b.tgen;
    const tgen_c = blk_c.tgen;
    const tgen_alias_b = blk_alias_b.tgen;
    const slot_b = jc.slotOf(blk_b);
    const slot_c = jc.slotOf(blk_c);
    const slot_alias_b = jc.slotOf(blk_alias_b);
    try t.expect(slot_b != 0 and slot_c != 0 and slot_alias_b != 0);
    try t.expectEqual(@as(u64, (@as(u64, 1) << 8) | (@as(u64, 1) << 9)), blk_c.mask);

    // 1. Pure IC IVAU on line 0 (`va + 0x000`): evicts line 0 on BOTH `va` and `va_alias`,
    //    while preserving unmodified hot compiled blocks B (line 4) & C (lines 8..9) and
    //    NEVER bumping `tlb_x` generation!
    const gen_before = m.cpu.priv.gen;
    const patch_a1: u32 = 0x9100_0c00; // add x0, x0, #3
    @memcpy(m.bytes(pa)[0..4], std.mem.asBytes(&patch_a1));
    m.cpu.icInvalidate(va + 0x000);
    m.cpu.priv.smc = 0;

    try t.expectEqual(gen_before, m.cpu.priv.gen);
    try t.expectEqual(no_tgen, blk_a.tgen);
    try t.expectEqual(no_tgen, blk_alias_a.tgen);
    try t.expectEqual(tgen_b, blk_b.tgen);
    try t.expectEqual(slot_b, jc.slotOf(blk_b));
    try t.expectEqual(tgen_c, blk_c.tgen);
    try t.expectEqual(slot_c, jc.slotOf(blk_c));
    try t.expectEqual(tgen_alias_b, blk_alias_b.tgen);
    try t.expectEqual(slot_alias_b, jc.slotOf(blk_alias_b));

    // Re-run B (stays compiled without re-decode) and A (executes patched `+3` on both VAs!).
    m.regs.pc = va + 0x100;
    m.regs.x[0] = 0;
    m.regs.x[1] = 5;
    try t.expectEqual(@as(u32, a64_mach.EV_SYSCALL), m.run(10_000));
    try t.expectEqual(@as(u64, 50), m.regs.x[0]);
    try t.expectEqual(tgen_b, blk_b.tgen);
    try t.expectEqual(slot_b, jc.slotOf(blk_b));

    m.regs.pc = va + 0x000;
    m.regs.x[0] = 0;
    m.regs.x[1] = 5;
    try t.expectEqual(@as(u32, a64_mach.EV_SYSCALL), m.run(10_000));
    try t.expectEqual(@as(u64, 15), m.regs.x[0]);

    m.regs.pc = va_alias + 0x000;
    m.regs.x[0] = 0;
    m.regs.x[1] = 4;
    try t.expectEqual(@as(u32, a64_mach.EV_SYSCALL), m.run(10_000));
    try t.expectEqual(@as(u64, 12), m.regs.x[0]);

    // 2. Guest store (`codeStore`) + IC IVAU on line 0 (`va + 0x000`): evicts line 0 only,
    //    preserving B (line 4) & C (lines 8..9) completely hot & compiled!
    try m.cpu.store(u32, va + 0x000, 0x9100_1c00); // add x0, x0, #7
    m.cpu.priv.smc = 0;
    m.cpu.icInvalidate(va + 0x000); // already cleared by codeStore -> O(1) fast-skip!
    try t.expectEqual(@as(u32, 0), m.cpu.priv.smc);
    try t.expectEqual(gen_before, m.cpu.priv.gen);
    try t.expectEqual(no_tgen, blk_a.tgen);
    try t.expectEqual(tgen_b, blk_b.tgen);
    try t.expectEqual(slot_b, jc.slotOf(blk_b));
    try t.expectEqual(tgen_c, blk_c.tgen);
    try t.expectEqual(slot_c, jc.slotOf(blk_c));

    m.regs.pc = va + 0x000;
    m.regs.x[0] = 0;
    m.regs.x[1] = 5;
    try t.expectEqual(@as(u32, a64_mach.EV_SYSCALL), m.run(10_000));
    try t.expectEqual(@as(u64, 35), m.regs.x[0]);

    // 3. Multi-line block C (lines 8 & 9) invalidated by IC IVAU on its SECOND line (line 9, +0x240):
    //    must faithfully evict C while STILL preserving B on line 4!
    const patch_c2: u32 = 0x9100_2400; // +0x240: add x0, x0, #9
    @memcpy(m.bytes(pa)[0x240..0x244], std.mem.asBytes(&patch_c2));
    m.cpu.icInvalidate(va + 0x240);
    m.cpu.priv.smc = 0;
    try t.expectEqual(gen_before, m.cpu.priv.gen);
    try t.expectEqual(no_tgen, blk_c.tgen);
    try t.expectEqual(tgen_b, blk_b.tgen);
    try t.expectEqual(slot_b, jc.slotOf(blk_b));

    m.regs.pc = va + 0x238;
    m.regs.x[0] = 0;
    try t.expectEqual(@as(u32, a64_mach.EV_SYSCALL), m.run(10_000));
    try t.expectEqual(@as(u64, 11), m.regs.x[0]); // 2 + 9 = 11!

    // 4. Contiguous IC IVAU sweep over an empty RWX page and untouched lines on `va`: O(1) fast-skip!
    var off: u64 = 0;
    while (off < page_size) : (off += 64) {
        m.cpu.icInvalidate(va_empty + off);
        try t.expectEqual(@as(u32, 0), m.cpu.priv.smc);
    }
    off = 10 * 64;
    while (off < page_size) : (off += 64) {
        m.cpu.icInvalidate(va + off);
        try t.expectEqual(@as(u32, 0), m.cpu.priv.smc);
    }
    try t.expectEqual(gen_before, m.cpu.priv.gen);
    try t.expectEqual(tgen_b, blk_b.tgen);
    try t.expectEqual(slot_b, jc.slotOf(blk_b));
}

test "a64 jit: CAP_RO_ZERO_SMC preserves RO-sealed slots across large data flushRange and setPgd switch_mm" {
    if (!jc.enabled) return error.SkipZigTest;
    const t = std.testing;
    const a64_mach = @import("../a64/machine.zig");
    const m = try t.allocator.create(a64_mach.Machine);
    defer t.allocator.destroy(m);
    m.* = try a64_mach.Machine.init(t.allocator);
    defer m.deinit();

    const orig_caps = m.cpu.priv.jit.caps;
    jc.applyCaps(m.cpu, orig_caps | jc.cap_ro_zero_smc);

    // Prepare three address spaces BEFORE running/compiling code (because
    // `Machine.map` calls `flushAll()`, whereas a real OS populates another
    // process's page table without flushing the current CPU's RO-sealed cache):
    //  - Process A (`root_a`): va_code -> pa_code1 (RO), va_x1 -> pa_x1 (RO), va_x2 -> pa_x2_a (RO, +21)
    //  - Process B (`root_b`): va_code -> pa_code1 (RO), va_x1 -> pa_x1 (RO), va_x2 -> pa_x2_b (RO, +99)
    //  - Process C (`root_c`): va_code -> pa_code1 (RWX)
    const va_code: u64 = 0x10000;
    const va_x1: u64 = 0x20000;
    const va_x2: u64 = 0x21000;

    const pa_code1 = m.frame();
    const pa_x1 = m.frame();
    const pa_x2_a = m.frame();
    const pa_x2_b = m.frame();
    const host_code1 = @intFromPtr(m.bytes(pa_code1).ptr);
    const host_x1 = @intFromPtr(m.bytes(pa_x1).ptr);

    const code1 = [_]u32{
        0x9100_0c00, // add x0, x0, #3
        0xd400_0001, // svc #0
    };
    const x1_words = [_]u32{
        0xb500_8002, // cbnz x2, +0x1000 (1024 words -> va_x2)
        0x9100_2800, // add x0, x0, #10
        0xd400_0001, // svc #0
    };
    const x2_a_words = [_]u32{
        0x9100_5400, // add x0, x0, #21
        0xd400_0001, // svc #0
    };
    const x2_b_words = [_]u32{
        0x9101_8c00, // add x0, x0, #99
        0xd400_0001, // svc #0
    };
    @memcpy(m.bytes(pa_code1)[0 .. code1.len * 4], std.mem.sliceAsBytes(&code1));
    @memcpy(m.bytes(pa_x1)[0 .. x1_words.len * 4], std.mem.sliceAsBytes(&x1_words));
    @memcpy(m.bytes(pa_x2_a)[0 .. x2_a_words.len * 4], std.mem.sliceAsBytes(&x2_a_words));
    @memcpy(m.bytes(pa_x2_b)[0 .. x2_b_words.len * 4], std.mem.sliceAsBytes(&x2_b_words));

    const root_a = m.root;
    const root_b = m.frame();
    const root_c = m.frame();

    m.root = root_b;
    m.map(va_code, pa_code1, pte_r | pte_x);
    m.map(va_x1, pa_x1, pte_r | pte_x);
    m.map(va_x2, pa_x2_b, pte_r | pte_x);

    m.root = root_c;
    m.map(va_code, pa_code1, pte_r | pte_w | pte_x);

    m.root = root_a;
    m.map(va_code, pa_code1, pte_r | pte_x);
    m.map(va_x1, pa_x1, pte_r | pte_x);
    m.map(va_x2, pa_x2_a, pte_r | pte_x);
    setPgd(m.cpu, root_a);

    // 1. Compile single-page RO-sealed `.text` at `va_code`, then decode `va_x2`
    //    before running `va_x1` so `expandRegion` compiles `va_x1 -> va_x2` into
    //    a genuine cross-page RO-sealed region (`page_ro_sealed | page_ro_cross`).
    m.regs.pc = va_code;
    m.regs.x[0] = 0;
    try t.expectEqual(@as(u32, a64_mach.EV_SYSCALL), m.run(10_000));
    try t.expectEqual(@as(u64, 3), m.regs.x[0]);

    const blk_x2 = try m.cpu.lookupIn(a64_tier.Blocks, va_x2);
    try t.expectEqual(@as(u32, 0), jc.slotOf(blk_x2));

    m.regs.pc = va_x1;
    m.regs.x[0] = 0;
    m.regs.x[2] = 1;
    try t.expectEqual(@as(u32, a64_mach.EV_SYSCALL), m.run(10_000));
    try t.expectEqual(@as(u64, 21), m.regs.x[0]);

    const blk_code = try m.cpu.lookupIn(a64_tier.Blocks, va_code);
    const blk_x1 = try m.cpu.lookupIn(a64_tier.Blocks, va_x1);
    const slot_code = jc.slotOf(blk_code);
    const slot_x1 = jc.slotOf(blk_x1);
    try t.expect(slot_code != 0);
    try t.expect(slot_x1 != 0);
    try t.expectEqual(slot_x1, jc.slotOf(blk_x2));
    try t.expect(m.cpu.physIsRoSealed(host_code1));
    try t.expect(m.cpu.physIsRoSealed(host_x1));

    // 2. Large non-overlapping data `flushRange` (e.g. 24 MiB heap `munmap` >= flush_range_max):
    //    MUST preserve unrelated `.text` RO-sealed slots & `phys_ro_sealed` (O(1) epoch bump)!
    const epoch_before_data_unmap = m.cpu.priv.ro_code_epoch;
    m.cpu.flushRange(0x1000_0000, 0x1000_0000 + 24 * 1024 * 1024);
    try t.expect(m.cpu.priv.ro_code_epoch > epoch_before_data_unmap);
    try t.expectEqual(slot_code, jc.slotOf(blk_code));
    try t.expectEqual(slot_x1, jc.slotOf(blk_x1));
    try t.expect(m.cpu.physIsRoSealed(host_code1));

    // 3. `setPgd` context switch to Process B (`root_b`):
    //    - Shared single-page RO-sealed `va_code` MUST stay hot in `slot_code`!
    //    - Cross-page RO-sealed `va_x1 -> va_x2` survives `setPgd` in O(1), then
    //      on re-entry `lookupSlow -> validateRoSlot` detects `va_x2 -> pa_x2_b != pa_x2_a`,
    //      drops the stale slot, and Process B sees `pa_x2_b` (+99, NOT stale Process A +21)!
    m.root = root_b;
    setPgd(m.cpu, root_b);

    try t.expectEqual(slot_code, jc.slotOf(blk_code));
    try t.expect(m.cpu.physIsRoSealed(host_code1));

    m.regs.pc = va_code;
    m.regs.x[0] = 0;
    try t.expectEqual(@as(u32, a64_mach.EV_SYSCALL), m.run(10_000));
    try t.expectEqual(@as(u64, 3), m.regs.x[0]);
    try t.expectEqual(slot_code, jc.slotOf(blk_code));

    m.regs.pc = va_x1;
    m.regs.x[0] = 0;
    m.regs.x[2] = 1;
    try t.expectEqual(@as(u32, a64_mach.EV_SYSCALL), m.run(10_000));
    try t.expectEqual(@as(u64, 99), m.regs.x[0]);

    // 4. Large OVERLAPPING `flushRange` (>= flush_range_max) covering `va_x1..`
    //    while NOT covering `va_code`: bumps `ro_code_epoch` in O(1) without falsely
    //    poisoning `phys_ever_writable` on untouched RO pages, while preserving `va_code`!
    const epoch_before_overlap = m.cpu.priv.ro_code_epoch;
    m.cpu.flushRange(va_x1, va_x1 + (flush_range_max + 4) * page_size);
    try t.expect(m.cpu.priv.ro_code_epoch > epoch_before_overlap);
    try t.expect(m.cpu.physIsRoSealed(host_x1));
    try t.expect(!m.cpu.physEverWritable(host_x1));
    try t.expectEqual(slot_code, jc.slotOf(blk_code));
    try t.expect(m.cpu.physIsRoSealed(host_code1));

    // 5. `setPgd` switching to Process C that maps `pa_code1` as RWX (`pte_r | pte_w | pte_x`):
    //    executing from it MUST atomically upgrade `pa_code1` out of RO-sealed mode!
    m.root = root_c;
    setPgd(m.cpu, root_c);
    m.regs.pc = va_code;
    m.regs.x[0] = 0;
    try t.expectEqual(@as(u32, a64_mach.EV_SYSCALL), m.run(10_000));
    try t.expectEqual(@as(u64, 3), m.regs.x[0]);
    try t.expect(!m.cpu.physIsRoSealed(host_code1));
    try t.expect(m.cpu.physEverWritable(host_code1));

    // Restore root_a before teardown.
    m.root = root_a;
    setPgd(m.cpu, root_a);
}

test "a64 jit: hwInspectSlot majority-bucket partial 16 KiB mapping and tie-breaking" {
    const t = std.testing;
    const a64_mach = @import("../a64/machine.zig");
    const m = try t.allocator.create(a64_mach.Machine);
    defer t.allocator.destroy(m);
    m.* = try a64_mach.Machine.init(t.allocator);
    defer m.deinit();

    // Align `m.next` so the next frame has an exact 16 KiB-aligned host address.
    const mem_base = @intFromPtr(m.mem.ptr);
    const align_delta = (16384 - ((mem_base + m.next) & 16383)) & 16383;
    m.next += align_delta;

    // 16 KiB-aligned block A (4 contiguous 4 KiB frames).
    const pa_a0 = m.frame();
    const pa_a1 = m.frame();
    const pa_a2 = m.frame();
    const pa_a3 = m.frame();
    const host_a0 = @intFromPtr(m.bytes(pa_a0).ptr);
    try t.expectEqual(@as(u64, 0), host_a0 & 16383);

    // 16 KiB-aligned block B (4 contiguous 4 KiB frames).
    const pa_b0 = m.frame();
    _ = m.frame();
    const pa_b2 = m.frame();
    const pa_b3 = m.frame();
    const host_b0 = @intFromPtr(m.bytes(pa_b0).ptr);
    try t.expectEqual(@as(u64, 0), host_b0 & 16383);

    m.cpu.priv.hw_va_limit = 4096 * page_size;
    m.cpu.priv.hw_gran = 16384;
    defer {
        m.cpu.priv.hw_va_limit = 0;
        m.cpu.priv.hw_gran = 0;
    }

    // 1. 3 aligned contiguous RO subpages (k=0,1,2 -> pa_a0..pa_a2) + 1 misaligned RW outlier
    //    (k=3 -> pa_b0, where (host_b0 - 3*4096) & 16383 == 4096 != 0):
    //    MUST return host_a0, block_prot == 1 (RO, NOT elevated to RW by outlier!),
    //    and sub_perm == [1, 1, 1, 0]!
    const va1: u64 = 0x100000;
    m.map(va1 + 0 * page_size, pa_a0, pte_r);
    m.map(va1 + 1 * page_size, pa_a1, pte_r);
    m.map(va1 + 2 * page_size, pa_a2, pte_r);
    m.map(va1 + 3 * page_size, pa_b0, pte_r | pte_w); // misaligned RW outlier!
    const info1 = m.cpu.hwInspectSlot(va1, 3) orelse return error.TestUnexpectedResult;
    try t.expectEqual(host_a0, info1.host_base);
    try t.expectEqual(@as(u64, 1), info1.block_prot);
    try t.expectEqual([4]u8{ 1, 1, 1, 0 }, info1.sub_perm[0..4].*);
    // Outlier RW page must NOT have been marked phys_ever_writable by hwInspectSlot.
    if (comptime jc.enabled) {
        if ((host_b0 >> page_shift) < phys_bitmap_pages) {
            try t.expect(!m.cpu.physEverWritable(host_b0));
        }
    }

    // 2. 3 aligned contiguous RO subpages (k=0,1,2 -> pa_a0..pa_a2) + 1 differently-aligned
    //    RW outlier (k=3 -> pa_b3, aligned to host_b0 != host_a0):
    //    Majority bucket host_a0 (count=3 > count=1) MUST still win with block_prot == 1
    //    and sub_perm == [1, 1, 1, 0]!
    const va2: u64 = 0x104000;
    m.map(va2 + 0 * page_size, pa_a0, pte_r);
    m.map(va2 + 1 * page_size, pa_a1, pte_r);
    m.map(va2 + 2 * page_size, pa_a2, pte_r);
    m.map(va2 + 3 * page_size, pa_b3, pte_r | pte_w);
    const info2 = m.cpu.hwInspectSlot(va2, 3) orelse return error.TestUnexpectedResult;
    try t.expectEqual(host_a0, info2.host_base);
    try t.expectEqual(@as(u64, 1), info2.block_prot);
    try t.expectEqual([4]u8{ 1, 1, 1, 0 }, info2.sub_perm[0..4].*);

    // 3. 2-vs-2 tie (k=0,1 -> host_a0 RO; k=2,3 -> host_b0 RW):
    //    - pref_sub == null -> lowest k (host_a0) wins.
    //    - pref_sub == 2 -> faulting subpage (host_b0) wins with block_prot == 2, [0, 0, 3, 3].
    const va3: u64 = 0x108000;
    m.map(va3 + 0 * page_size, pa_a0, pte_r);
    m.map(va3 + 1 * page_size, pa_a1, pte_r);
    m.map(va3 + 2 * page_size, pa_b2, pte_r | pte_w);
    m.map(va3 + 3 * page_size, pa_b3, pte_r | pte_w);
    const info3_lo = m.cpu.hwInspectSlot(va3, null) orelse return error.TestUnexpectedResult;
    try t.expectEqual(host_a0, info3_lo.host_base);
    try t.expectEqual(@as(u64, 1), info3_lo.block_prot);
    try t.expectEqual([4]u8{ 1, 1, 0, 0 }, info3_lo.sub_perm[0..4].*);

    const info3_pref = m.cpu.hwInspectSlot(va3, 2) orelse return error.TestUnexpectedResult;
    try t.expectEqual(host_b0, info3_pref.host_base);
    try t.expectEqual(@as(u64, 2), info3_pref.block_prot);
    try t.expectEqual([4]u8{ 0, 0, 3, 3 }, info3_pref.sub_perm[0..4].*);

    // When `hw_map_cache` already holds `host_b0` for `va3`, a 2-vs-2 tie sticks
    // to `host_b0` even if `pref_sub == 0` (prevents `mach_vm_remap` ping-pong).
    if (comptime jc.enabled) {
        const cidx3 = m.cpu.hwCacheIdx(va3);
        m.cpu.priv.hw_map_cache[cidx3] = Cpu.hwCacheKey(va3, host_b0, 2);
        defer m.cpu.priv.hw_map_cache[cidx3] = 0;
        const info3_cached = m.cpu.hwInspectSlot(va3, 0) orelse return error.TestUnexpectedResult;
        try t.expectEqual(host_b0, info3_cached.host_base);
        try t.expectEqual(@as(u64, 2), info3_cached.block_prot);
        try t.expectEqual([4]u8{ 0, 0, 3, 3 }, info3_cached.sub_perm[0..4].*);
    }

    // 4. All subpages misaligned -> MUST return null.
    const va4: u64 = 0x10c000;
    m.map(va4 + 0 * page_size, pa_a1, pte_r);
    m.map(va4 + 1 * page_size, pa_a2, pte_r);
    m.map(va4 + 2 * page_size, pa_a3, pte_r);
    m.map(va4 + 3 * page_size, pa_a0, pte_r);
    try t.expectEqual(@as(?Cpu.HwSlotInfo, null), m.cpu.hwInspectSlot(va4, 0));

    // 5. 4 KiB fast path (`hw_gran == 4096`) unchanged.
    m.cpu.priv.hw_gran = 4096;
    const info_4k = m.cpu.hwInspectSlot(va1 + 3 * page_size, 0) orelse return error.TestUnexpectedResult;
    try t.expectEqual(host_b0, info_4k.host_base);
    try t.expectEqual(@as(u64, 2), info_4k.block_prot);
    try t.expectEqual(@as(u8, 3), info_4k.sub_perm[0]);
}

test "a64 jit: CAP_RO_ZERO_SMC reclaims recycled writable frames on UP flush while keeping SMC-tainted frames permanent" {
    if (!jc.enabled) return error.SkipZigTest;
    const t = std.testing;
    const a64_mach = @import("../a64/machine.zig");
    const m = try t.allocator.create(a64_mach.Machine);
    defer t.allocator.destroy(m);
    m.* = try a64_mach.Machine.init(t.allocator);
    defer m.deinit();

    const orig_caps = m.cpu.priv.jit.caps;
    jc.applyCaps(m.cpu, orig_caps | jc.cap_up | jc.cap_ro_zero_smc);

    const va_data: u64 = 0x10000;
    const va_text: u64 = 0x20000;
    const pa = m.frame();
    const host_pa = @intFromPtr(m.bytes(pa).ptr);
    const pfn = host_pa >> page_shift;
    const w: usize = @intCast(pfn >> 6);
    const bit = @as(u64, 1) << @intCast(pfn & 63);

    // Prepare Process A (`root_a`, `pa` mapped RW) and Process B (`root_b`, `pa` mapped RX)
    // up front so `Machine.map` flushes happen before the test sequence.
    const root_a = m.root;
    const root_b = m.frame();

    m.root = root_b;
    m.map(va_text, pa, pte_r | pte_x);

    m.root = root_a;
    m.map(va_data, pa, pte_r | pte_w);
    setPgd(m.cpu, root_a);

    // Step 1: Process A writes to `pa` (heap/stack lifetime, NOT executed).
    // `tlb_w` fill sets `phys_cur_writable` -> `physEverWritable(host_pa) == true`,
    // while `phys_smc_tainted` remains 0.
    try m.cpu.store(u32, va_data, 0xdead_beef);
    try t.expect(m.cpu.physEverWritable(host_pa));
    try t.expect(!m.cpu.physIsRoSealed(host_pa));
    if (pfn < phys_bitmap_pages) {
        try t.expectEqual(@as(u64, 0), m.cpu.priv.phys_smc_tainted[w] & bit);
    }

    // Step 2: Frame `pa` is recycled as an RO ELF `.text` page (`add x0, x0, #1; svc #0`)
    // and `setPgd` switches to Process B (`root_b`), flushing all `tlb_w` & `hw_perm`
    // and reclaiming `phys_cur_writable` on UP.
    const prog_v1 = [_]u32{ 0x9100_0400, 0xd400_0001 }; // add x0, x0, #1; svc #0
    @memcpy(m.bytes(pa)[0..8], std.mem.sliceAsBytes(&prog_v1));
    m.root = root_b;
    setPgd(m.cpu, root_b);
    try t.expect(!m.cpu.physEverWritable(host_pa));
    // Monotonic `phys_ever_writable` stays set for `.rodata` constant-folding soundness.
    if (pfn < phys_bitmap_pages) {
        try t.expect((m.cpu.priv.phys_ever_writable[w] & bit) != 0);
    }

    m.regs.pc = va_text;
    m.regs.x[0] = 0;
    try t.expectEqual(@as(u32, a64_mach.EV_SYSCALL), m.run(10_000));
    try t.expectEqual(@as(u64, 1), m.regs.x[0]);

    const blk_b = try m.cpu.lookupIn(a64_tier.Blocks, va_text);
    try t.expect(m.cpu.physIsRoSealed(host_pa));
    try t.expect(m.cpu.isBlockRoSealed(blk_b));
    try t.expect(jc.slotOf(blk_b) != 0);

    // Step 3: Switch back to Process A and write a new instruction (`add x0, x0, #9`)
    // to `pa`. Because `tlb_w` was flushed, Process A's store MUST walk the PTE,
    // call `markPhysWritable` -> `upgradeRoToSmcPfn`, evict Process B's RO-sealed slot,
    // and permanently set `phys_smc_tainted`.
    m.root = root_a;
    setPgd(m.cpu, root_a);
    try t.expect(m.cpu.physIsRoSealed(host_pa));
    try t.expect(jc.slotOf(blk_b) != 0);
    const epoch_before_store = m.cpu.priv.ro_code_epoch;

    try m.cpu.store(u32, va_data, 0x9100_2400); // add x0, x0, #9
    m.cpu.priv.smc = 0;

    try t.expect(m.cpu.priv.ro_code_epoch > epoch_before_store);
    try t.expect(!m.cpu.physIsRoSealed(host_pa));
    try t.expect(!m.cpu.isBlockRoSealed(blk_b));
    try t.expectEqual(@as(u32, 0), jc.slotOf(blk_b));
    try t.expect(m.cpu.physEverWritable(host_pa));
    if (pfn < phys_bitmap_pages) {
        try t.expect((m.cpu.priv.phys_smc_tainted[w] & bit) != 0);
    }

    // Switch back to Process B and issue an explicit `flushAll()`:
    // `phys_smc_tainted` keeps `physEverWritable(host_pa) == true` permanently
    // (preventing `ro_seal <-> upgradeRoToSmcPfn` oscillation), and Process B
    // executes the newly written instruction with zero stale code!
    m.root = root_b;
    setPgd(m.cpu, root_b);
    m.cpu.flushAll();
    try t.expect(m.cpu.physEverWritable(host_pa));
    try t.expect(!m.cpu.physIsRoSealed(host_pa));

    m.regs.pc = va_text;
    m.regs.x[0] = 0;
    try t.expectEqual(@as(u32, a64_mach.EV_SYSCALL), m.run(10_000));
    try t.expectEqual(@as(u64, 9), m.regs.x[0]);
    try t.expect(!m.cpu.physIsRoSealed(host_pa));
    try t.expect(m.cpu.physEverWritable(host_pa));

    // Restore root_a before teardown.
    m.root = root_a;
    setPgd(m.cpu, root_a);
}
