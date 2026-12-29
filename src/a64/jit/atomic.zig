// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa
//! A64 JIT: exclusives, load-acquire/store-release and the LSE atomics
//! inline (`generic` ops in the tier; emit.zig decodes them here before
//! falling back to an interpreter call). Semantics: excl.zig and lse.zig,
//! which these must match exactly, also in the exclusive monitor:
//!
//!   LDAR, STLR (B, H, W, X)          an aligned load / store
//!   LDAPUR, STLUR (FEAT_LRCPC2:      the same at Xn|SP + imm9; the loads
//!   B, H, W, X, SB, SH, SW)          also sign-extend (to X, or to W)
//!   LDXR, LDAXR (B, H, W, X)         load, then open the monitor: Hart.resv
//!                                    = va, Hart.resv_val = the value,
//!                                    Priv.excl_size = bytes, excl_val2 = 0
//!   STXR, STLXR (B, H, W, X)         store if resv == va and excl_size ==
//!                                    bytes (SMP: a compare-and-swap against
//!                                    resv_val), close the monitor, Ws = 0
//!                                    on success, else 1
//!   LDXP, LDAXP (W, X)               load pair, open monitor (W: 64-bit
//!                                    access, excl_size = 8, resv_val = w,
//!                                    excl_val2 = v2; X: two 64-bit loads,
//!                                    excl_size = 16, resv_val = v1,
//!                                    excl_val2 = v2)
//!   STXP, STLXP (W on UP/SMP, X UP)  store pair if resv == va and
//!                                    excl_size == bytes (W SMP: 64-bit CAS),
//!                                    close monitor, Ws = 0 on success else 1
//!   LD<op>, SWP (every size, op)     read-modify-write, Rt = old value
//!   CAS (every size)                 compare-and-swap, Rs = old value
//!   CASP (W on UP/SMP, X on UP)      pair compare-and-swap, Rs:Rs+1 = old
//!   CLREX                            close the monitor (resv = no_resv)
//!   DMB, DSB (SMP builds; on one CPU   c.barrier: a seq_cst read-modify-
//!   the tier makes them nops)          write of Hart.fence_word
//!   ISB                                nothing (the block ends after it,
//!                                    and `run` checks the code epoch)
//!   DC ZVA                           zero the aligned 64 bytes (branch.zig
//!                                    dcZva: one write-TLB check over the
//!                                    block, plain 8-byte stores, as the
//!                                    interpreter's c.store also on SMP)
//!
//! 128-bit STXP/STLXP and 128-bit CASP on SMP (`e.shared` / `CAP_SHARED`) stay
//! interpreter calls because they take `excl.pair_locks` to serialise 128-bit
//! writers across CPUs; in single-thread UP mode (`!e.shared`), they inline
//! cleanly as plain non-atomic `memory 1` / `memory 0` loads and stores.
//!
//! Hardware MMU (`e.hw_mmu`, `env.guest_va` memory 1): every guest access
//! validates `hw_perm[vpn]` via `e.hwPermCheck` (bit 0 = R, bit 1 = W+D+!code
//! for SMC safety) and emits direct `memory 1` (`memidx = 1`) loads, stores,
//! and multi-memory `0xfe` atomic RMW ops (`align | 0x40`, `memidx = 1`).
//! Because every atomic/exclusive/DC ZVA access is naturally aligned (1..64
//! bytes) it never crosses a 4 KiB page boundary, so a single-page `hw_perm`
//! check is exact. CPU-state accesses (`resv*`, `excl_*`, `fence_word`) stay
//! on `memory 0`.
//!
//! Faults: a misaligned address and every data-TLB miss (unmapped, no
//! permission, a page holding decoded code: code_flag in the write TLB)
//! hand the op back before anything is written; the interpreter then
//! raises what it raises (or, for an STXR whose monitor does not hold,
//! fails it without touching memory: the same result). Every form that
//! writes takes the write TLB, also a CAS whose compare fails and an LD<op>
//! into XZR (lse.zig: read-modify-writes need write permission), and an
//! STXR (a store when the monitor holds; when it does not, the hand-back
//! leaves the interpreter to fail it).
//!
//! Atomicity: single-thread UP mode (`!e.shared`, i.e. `!CAP_SHARED`) has no
//! concurrent host threads mutating guest RAM, so even on `-Dkwemu-atomics`
//! binaries every barrier (`DMB`/`DSB`/`ISB`) lowers to 0 Wasm ops (NOP) and
//! every ordered/exclusive/LSE op lowers to plain non-atomic loads and stores
//! (0 `memory.atomic.*`, 0 fences). When `CAP_SHARED` IS set (`e.shared`, true
//! SMP shared memory), every access emits full seq_cst Wasm atomics (`0xfe`),
//! exactly as the interpreter's builtins compile: LDAR/LDXR `i64.atomic.load*`,
//! STLR `i64.atomic.store*`, STXR and CAS `i64.atomic.rmw*.cmpxchg` (the narrow
//! forms wrap the expected value; it is masked here too), LDADD/LDCLR (AND of
//! ~Rs)/LDEOR/LDSET/SWP one `i64.atomic.rmw*` each, the min/max forms a
//! compare-and-swap loop, and DMB/DSB an atomic RMW fence on `Hart.fence_word`.

const std = @import("std");
const builtin = @import("builtin");
const c = @import("../common.zig");
const ops = @import("../ops.zig");
const lse = @import("../lse.zig");
const excl = @import("../excl.zig");
const state = @import("../state.zig");
const core = @import("../../cpu/core.zig");
const kwemu = @import("../../emu/kwemu.zig");
const jc = @import("../../emu/jitcore.zig");
const jit = @import("emit.zig");
const cm = @import("common.zig");
const Use = jit.Use;
const Emit = jit.Emit;
const At = jit.At;
const W = jc.W;

pub const Kind = enum(u8) { ldar, stlr, ldxr, stxr, ldxp, stxp, ldop, cas, casp, clrex, dczva, barrier, isb };

pub const A = struct {
    kind: Kind,
    /// log2 of the access size (for ldxp/stxp/casp: 2 = W pair 8B, 3 = X pair 16B)
    size: u2,
    /// Rt, Rn (31: SP), Rs, Rt2 (register numbers; 31 is XZR for Rt, Rs, Rt2)
    t: u8,
    n: u8,
    s: u8 = 31,
    t2: u8 = 31,
    op: lse.Op = .add,
    /// LDAPUR/STLUR (FEAT_LRCPC2): the signed offset added to Xn|SP, and
    /// how the load extends (excl.unscaled)
    off: i16 = 0,
    ext: excl.Ext = .zext,
    rcpc2: bool = false,
};

/// Test builds: ops emitted inline (the kind test checks it grew).
pub var emitted: usize = 0;
/// Test builds: LL/SC retry loops fused into 1 atomic RMW / CAS (SMP) or plain non-atomic (UP).
pub var llsc_fused: usize = 0;

/// The word's inline form, only for encodings the reference accepts with
/// exactly that meaning (ldst.zig, excl.zig, lse.zig decode).
pub fn decode(raw: u32) ?A {
    const size: u2 = @intCast(raw >> 30);
    const rs: u8 = @intCast((raw >> 16) & 31);
    const t2: u8 = @intCast((raw >> 10) & 31);
    const n: u8 = @intCast((raw >> 5) & 31);
    const t: u8 = @intCast(raw & 31);
    // Load/store exclusive and ordered: size 001000 o2 L o1 Rs o0 Rt2 Rn Rt
    if (raw & 0x3f00_0000 == 0x0800_0000) {
        const o2 = raw & (1 << 23) != 0;
        const is_load = raw & (1 << 22) != 0;
        const o1 = raw & (1 << 21) != 0;
        const o0 = raw & (1 << 15) != 0;
        if (o2) {
            if (o1) return if (t2 == 31) .{ .kind = .cas, .size = size, .t = t, .n = n, .s = rs } else null;
            if (!o0 or rs != 31 or t2 != 31) return null; // LDLAR/STLLR, should-be-one fields
            return .{ .kind = if (is_load) .ldar else .stlr, .size = size, .t = t, .n = n };
        }
        if (o1) {
            // CASP (size 0x, FEAT_LSE): Rt2 == 31, Rs and Rt even; 128-bit SMP gated in `enabled`.
            if (size < 2) {
                if (t2 != 31 or (rs & 1) != 0 or (t & 1) != 0) return null;
                return .{ .kind = .casp, .size = if (size == 1) 3 else 2, .t = t, .n = n, .s = rs };
            }
            // Exclusive pairs (size 10 = W pair, 11 = X pair); 128-bit STXP SMP gated in `enabled`.
            if (is_load) {
                if (rs != 31) return null;
                return .{ .kind = .ldxp, .size = size, .t = t, .t2 = t2, .n = n };
            }
            return .{ .kind = .stxp, .size = size, .t = t, .t2 = t2, .n = n, .s = rs };
        }
        if (t2 != 31) return null;
        if (is_load) return if (rs == 31) .{ .kind = .ldxr, .size = size, .t = t, .n = n } else null;
        return .{ .kind = .stxr, .size = size, .t = t, .n = n, .s = rs };
    }
    if (raw & 0xffff_f0ff == 0xd503_305f) return .{ .kind = .clrex, .size = 0, .t = 31, .n = 31 }; // any CRm
    if (raw & 0xffff_f0df == 0xd503_309f) return .{ .kind = .barrier, .size = 0, .t = 31, .n = 31 }; // DSB, DMB (any option)
    if (raw & 0xffff_f0ff == 0xd503_30df) return .{ .kind = .isb, .size = 0, .t = 31, .n = 31 };
    if (raw & 0xffff_ffe0 == 0xd50b_7420) return .{ .kind = .dczva, .size = 3, .t = t, .n = 31 }; // DC ZVA, Xt
    // LDAPR{B,H} (FEAT_LRCPC): as LDAR (lse.zig atomicOp).
    if (raw & 0x3fff_fc00 == 0x38bf_c000) return .{ .kind = .ldar, .size = size, .t = t, .n = n };
    // LDAPUR*, STLUR* (FEAT_LRCPC2): size 011001 opc 0 imm9 00 Rn Rt, as
    // LDAR/STLR at Xn|SP + imm9 (excl.unscaled).
    if (raw & 0x3f20_0c00 == 0x1900_0000) {
        const off: i16 = @as(i9, @bitCast(@as(u9, @truncate(raw >> 12))));
        const ext: excl.Ext = switch ((raw >> 22) & 3) {
            0 => return .{ .kind = .stlr, .size = size, .t = t, .n = n, .off = off, .rcpc2 = true },
            1 => .zext,
            2 => if (size < 3) .sext64 else return null,
            else => if (size < 2) .sext32 else return null,
        };
        return .{ .kind = .ldar, .size = size, .t = t, .n = n, .off = off, .ext = ext, .rcpc2 = true };
    }
    // Atomic memory operations: size 111 V 00 A R 1 Rs o3 opc 00 Rn Rt (V = 0)
    if (raw & 0x3f20_0c00 == 0x3820_0000) {
        const opc: u4 = @intCast((raw >> 12) & 7);
        const op: lse.Op = if (raw & (1 << 15) == 0) @enumFromInt(opc) else if (opc == 0) .swp else return null;
        return .{ .kind = .ldop, .size = size, .t = t, .n = n, .s = rs, .op = op };
    }
    return null;
}

/// True when guest memory is shared across concurrent guest vCPUs (`CAP_SHARED`
/// AND a multi-vCPU SMP build `core.smp`). On UP kernels (`!core.smp`, e.g.
/// `vmlinux32-up.wasm` running on host `SharedMemory` for host I/O only), only
/// one guest vCPU executes A64 code, so guest atomics/barriers safely elide
/// `0xfe` Wasm atomics and hardware fences while the Wasm memory import and
/// loop `irqWord` still follow `e.shared`. Unit tests keep `builtin.is_test`
/// so both UP and SMP test matrices stay exercised.
inline fn isShared(e: *const Emit) bool {
    return e.shared and !e.up and (core.smp or builtin.is_test);
}

/// Whether the CPU that compiles runs this form (the LSE ones need FEAT_LSE
/// enabled; kw_set_isa drops compiled code when it changes; 128-bit STXP/CASP
/// stay interpreter calls under `CAP_SHARED` so they take `excl.pair_locks`).
pub fn enabled(e: *Emit, a: A) bool {
    return switch (a.kind) {
        .ldop, .cas => c.implemented & c.featureBit(.lse) != 0 and e.cpu().priv.a64.isa & c.featureBit(.lse) != 0,
        .casp => (a.size < 3 or !isShared(e)) and c.implemented & c.featureBit(.lse) != 0 and e.cpu().priv.a64.isa & c.featureBit(.lse) != 0,
        .stxp => a.size < 3 or !isShared(e),
        .ldar, .stlr => !a.rcpc2 or c.implemented & c.featureBit(.lrcpc) != 0 and e.cpu().priv.a64.isa & c.featureBit(.lrcpc) != 0,
        else => true,
    };
}

/// True if this inline atomic form performs a guest memory access (needs `hw_perm`).
pub fn touchesMem(a: A) bool {
    return switch (a.kind) {
        .isb, .barrier, .clrex => false,
        else => true,
    };
}

/// Exact number of `cm.l_t` scratch `i64` locals needed by `emit(e, a, ...)`.
pub fn scratchNeed(e: *const Emit, a: A) u8 {
    return switch (a.kind) {
        .isb, .barrier, .clrex, .ldar, .stlr => 0,
        .dczva => if (e.mem32) 0 else 1,
        .ldxr => 2, // l_old = l_t + 1
        .stxr => if (isShared(e)) 4 else if (e.mem32) 0 else 1,
        .ldxp => 3, // l_v = l_t + 2
        .stxp => if (isShared(e)) 4 else if (e.mem32) 0 else 1,
        .ldop => if (isShared(e))
            (switch (a.op) {
                .add, .clr, .eor, .set, .swp => 0,
                else => 5,
            })
        else
            (switch (a.op) {
                .add, .clr, .eor, .set, .swp => if (a.t != 31) @as(u8, 2) else if (e.mem32) 0 else 1,
                else => 3,
            }),
        .cas => if (isShared(e)) 0 else if (a.s != 31) 2 else if (e.mem32) 0 else 1,
        .casp => if (a.size == 3) 5 else 2,
    };
}

fn xs(r: u8) u8 {
    return if (r == 31) ops.zr else r;
}

pub fn usage(a: A) Use {
    const base = switch (a.kind) {
        .clrex, .dczva, .barrier, .isb => Use{},
        else => cm.rd(a.n), // 31: SP
    };
    return switch (a.kind) {
        .ldar, .ldxr => base.with(cm.wr(xs(a.t))),
        .stlr => base.with(cm.rd(xs(a.t))),
        .stxr => base.with(cm.rd(xs(a.t))).with(cm.wr(xs(a.s))),
        .ldxp => base.with(cm.wr(xs(a.t))).with(cm.wr(xs(a.t2))),
        .stxp => base.with(cm.rd(xs(a.t))).with(cm.rd(xs(a.t2))).with(cm.wr(xs(a.s))),
        .ldop => base.with(cm.rd(xs(a.s))).with(cm.wr(xs(a.t))),
        .cas => base.with(cm.rd(xs(a.s))).with(cm.rd(xs(a.t))).with(cm.wr(xs(a.s))),
        .casp => base.with(cm.rd(xs(a.s))).with(cm.rd(xs(a.s + 1)))
            .with(cm.rd(xs(a.t))).with(cm.rd(xs(a.t + 1)))
            .with(cm.wr(xs(a.s))).with(cm.wr(xs(a.s + 1))),
        .clrex, .barrier, .isb => .{},
        .dczva => cm.rd(xs(a.t)),
    };
}

// ---- emission -----------------------------------------------------------------

const Priv = @FieldType(kwemu.Cpu, "priv");
const hart_off = jc.priv_off + @offsetOf(Priv, "hart");
const resv_off = hart_off + @offsetOf(core.Hart, "resv");
const resv_val_off = hart_off + @offsetOf(core.Hart, "resv_val");
const fence_off = hart_off + @offsetOf(core.Hart, "fence_word");
const a64_off = jc.priv_off + @offsetOf(Priv, "a64");
const excl_size_off = a64_off + @offsetOf(state.Priv, "excl_size");
const excl_val2_off = a64_off + @offsetOf(state.Priv, "excl_val2");

/// One op's scratch (l_t): the host address (when `!e.hasPtrs()`), the old
/// value, the register operand, the compare value, a second/new value.
const l_host = cm.l_t;
const l_old = cm.l_t + 1;
const l_v = cm.l_t + 2;
const l_cmp = cm.l_t + 3;
const l_new = cm.l_t + 4;

/// DC ZVA's block (DCZID_EL0 = 4: 64 bytes).
const zva: u64 = 64;
comptime {
    std.debug.assert(@import("../branch.zig").zva_bytes == zva);
}

fn accessBytes(a: A) u64 {
    return switch (a.kind) {
        .ldxp, .stxp, .casp => if (a.size == 3) 16 else 8,
        else => @as(u64, 1) << a.size,
    };
}

fn mask(size: u2) u64 {
    return if (size == 3) ~@as(u64, 0) else (@as(u64, 1) << (@as(u6, 8) << size)) - 1;
}

/// l_va = Xn|SP (+ the LDAPUR/STLUR offset); hand back unless it is
/// aligned to `bytes`; then the hardware-MMU permission check (`e.hw_mmu`,
/// leaving `(i32)va` for `memory 1`) or the data TLB (write or read) over
/// the access, leaving the address operand on the stack (`i32` on `mem32`,
/// `i64` on `mem64`).
fn address(e: *Emit, a: A, at: At, write: bool) void {
    const bytes = accessBytes(a);
    cm.get(e, a.n);
    if (a.off != 0) {
        e.k64(@bitCast(@as(i64, a.off)));
        e.op(W.i64_add);
    }
    if (bytes > 1) {
        e.tee(cm.l_va);
        e.op(W.i32_wrap);
        e.k32(@intCast(bytes - 1));
        e.op(W.i32_and);
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        e.handBack(at.k, at.pc);
        e.close();
    } else {
        e.set(cm.l_va);
    }
    if (e.hw_mmu) {
        // Naturally aligned 1..16 byte accesses never cross a 4 KiB page
        // boundary; `write == true` requires `hw_perm & 0x02` (W+D+!code).
        e.hwPermCheck(at.k, at.pc, write, 1, 1);
    } else {
        e.tlbCheck(at.k, at.pc, if (write) jc.tlb_w_off else jc.tlb_r_off, bytes);
    }
}

/// Save/load the guest address operand from `address`: stays native `i32` in
/// `cm.l_e32` on `e.hasPtrs()` (avoiding `i64.extend_i32_u` + per-use
/// `i32.wrap_i64`), else `l_host`.
fn hostSet(e: *Emit) void {
    if (e.hasPtrs()) {
        e.set(cm.l_e32);
    } else {
        if (e.mem32) e.op(W.i64_ext_u);
        e.set(l_host);
    }
}
fn host(e: *Emit) void {
    if (e.hasPtrs()) {
        e.get(cm.l_e32);
    } else {
        e.get(l_host);
        e.addr();
    }
}

/// Guest plain load/store: direct `memory 1` under `e.hw_mmu`, else `memory 0`.
inline fn guestMem(e: *Emit, opc: u8, alignment: u8, off: u64) void {
    if (e.hw_mmu) e.mem1(opc, alignment, off) else e.mem(opc, alignment, off);
}

/// A threads-proposal memory instruction (0xfe prefix) on memory 0 (CPU state).
fn atomAt0(e: *Emit, code: u8, size: u2, off: u64) void {
    e.ops(&.{ 0xfe, code });
    e.uleb(size); // atomics take exactly the natural alignment
    e.uleb(off);
}

/// A threads-proposal memory instruction (0xfe prefix) on guest memory:
/// direct `memory 1` (multi-memory memarg `align | 0x40`, `memidx = 1`)
/// under `e.hw_mmu`, else `memory 0`.
fn guestAtom(e: *Emit, code: u8, size: u2) void {
    guestAtomAt(e, code, size, 0);
}
fn guestAtomAt(e: *Emit, code: u8, size: u2, off: u64) void {
    e.ops(&.{ 0xfe, code });
    if (e.hw_mmu) {
        e.uleb(@as(u8, size) | 0x40);
        e.uleb(1);
    } else {
        e.uleb(size); // atomics take exactly the natural alignment
    }
    e.uleb(off);
}

/// Opcodes by size (8, 16, 32, 64 bits; i64 forms, zero-extending).
const at_load = [4]u8{ 0x14, 0x15, 0x16, 0x11 };
const at_store = [4]u8{ 0x1b, 0x1c, 0x1d, 0x18 };
const at_add = [4]u8{ 0x22, 0x23, 0x24, 0x1f };
const at_sub = [4]u8{ 0x29, 0x2a, 0x2b, 0x26 };
const at_and = [4]u8{ 0x30, 0x31, 0x32, 0x2d };
const at_or = [4]u8{ 0x37, 0x38, 0x39, 0x34 };
const at_xor = [4]u8{ 0x3e, 0x3f, 0x40, 0x3b };
const at_xchg = [4]u8{ 0x45, 0x46, 0x47, 0x42 };
const at_cmpxchg = [4]u8{ 0x4c, 0x4d, 0x4e, 0x49 };
const pl_load = [4]u8{ W.i64_load8_u, W.i64_load16_u, W.i64_load32_u, W.i64_load };
const pl_load_s = [4]u8{ W.i64_load8_s, W.i64_load16_s, W.i64_load32_s, W.i64_load };
const pl_store = [4]u8{ W.i64_store8, W.i64_store16, W.i64_store32, W.i64_store };

/// Load 1 << size bytes at the address operand on the stack + `off` (zero-extended).
fn loadAt(e: *Emit, size: u2, off: u64) void {
    if (isShared(e)) guestAtomAt(e, at_load[size], size, off) else guestMem(e, pl_load[size], size, off);
}
fn load(e: *Emit, size: u2) void {
    loadAt(e, size, 0);
}
/// Store the low 1 << size bytes of the i64 on the stack at the address
/// operand under it.
fn store(e: *Emit, size: u2) void {
    if (isShared(e)) guestAtom(e, at_store[size], size) else guestMem(e, pl_store[size], size, 0);
}

fn cpuAddr(e: *Emit) void {
    e.ptrCpu();
}

/// Sign-extend the i64 on top of the stack from 8 << size bits.
fn sextVal(e: *Emit, size: u2) void {
    switch (size) {
        0 => e.op(0xc2), // i64.extend8_s
        1 => e.op(0xc3), // i64.extend16_s
        2 => e.op(0xc4), // i64.extend32_s
        3 => {},
    }
}

/// Mask the i64 on top of the stack to the low 8 << size bits.
fn zextVal(e: *Emit, size: u2) void {
    switch (size) {
        0, 1 => {
            e.k64(mask(size));
            e.op(W.i64_and);
        },
        2 => {
            e.op(W.i32_wrap);
            e.op(W.i64_ext_u);
        },
        3 => {},
    }
}

/// Pack two 32-bit register values `(lo_r & 0xffff_ffff) | (hi_r << 32)` onto the stack.
fn packW(e: *Emit, lo_r: u8, hi_r: u8) void {
    cm.get(e, xs(lo_r));
    if (lo_r != 31) {
        e.op(W.i32_wrap);
        e.op(W.i64_ext_u);
    }
    if (hi_r != 31) {
        cm.get(e, hi_r);
        e.k64(32);
        e.op(W.i64_shl);
        if (lo_r != 31) e.op(W.i64_or) else {
            // lo was 0 pushed by cm.get(zr): drop or avoid pushing 0
            e.op(W.i64_or);
        }
    }
}

/// Emit `resv == cm.l_va and excl_size == bytes` as an i32 on the stack.
fn emitHolds(e: *Emit, bytes: i32) void {
    cpuAddr(e);
    e.mem(W.i64_load, 3, resv_off);
    e.get(cm.l_va);
    e.op(W.i64_eq);
    cpuAddr(e);
    e.mem(W.i32_load, 2, excl_size_off);
    e.k32(bytes);
    e.op(W.i32_eq);
    e.op(W.i32_and);
}

/// Push op(l_old, l_v) (lse.apply; the store truncates to the size).
fn apply(e: *Emit, op: lse.Op, size: u2) void {
    switch (op) {
        .add, .eor, .set => {
            e.get(l_old);
            e.get(l_v);
            e.op(switch (op) {
                .add => W.i64_add,
                .eor => W.i64_xor,
                else => W.i64_or,
            });
        },
        .clr => {
            e.get(l_old);
            e.get(l_v);
            e.k64(~@as(u64, 0));
            e.op(W.i64_xor);
            e.op(W.i64_and);
        },
        .swp => e.get(l_v),
        .smax, .smin, .umax, .umin => {
            e.get(l_old);
            e.get(l_v);
            switch (op) {
                .smax, .smin => {
                    if (size == 2) {
                        e.get(l_old);
                        e.op(W.i32_wrap);
                        e.get(l_v);
                        e.op(W.i32_wrap);
                        e.op(if (op == .smax) 0x4a else 0x48); // i32.gt_s / i32.lt_s
                    } else {
                        e.get(l_old);
                        sextVal(e, size);
                        e.get(l_v);
                        sextVal(e, size);
                        e.op(if (op == .smax) W.i64_gt_s else W.i64_lt_s);
                    }
                },
                else => {
                    if (size == 2) {
                        e.get(l_old);
                        e.op(W.i32_wrap);
                        e.get(l_v);
                        e.op(W.i32_wrap);
                        e.op(if (op == .umax) 0x4b else 0x49); // i32.gt_u / i32.lt_u
                    } else {
                        e.get(l_old); // zero-extended
                        e.get(l_v);
                        if (size < 2) {
                            e.k64(mask(size));
                            e.op(W.i64_and);
                        }
                        e.op(if (op == .umax) W.i64_gt_u else W.i64_lt_u);
                    }
                },
            }
            e.op(W.select); // old if it wins, else v
        },
    }
}

pub fn emit(e: *Emit, a: A, at: At) void {
    if (builtin.is_test) emitted += 1;
    const sz = a.size;
    switch (a.kind) {
        .isb => {},
        .barrier => if (isShared(e)) {
            cpuAddr(e);
            e.k32(0);
            atomAt0(e, 0x1e, 2, fence_off); // i32.atomic.rmw.add (memory 0: Hart.fence_word)
            e.op(W.drop);
        },
        .clrex => {
            cpuAddr(e);
            e.k64(core.no_resv);
            e.mem(W.i64_store, 3, resv_off);
        },
        .dczva => {
            cm.get(e, xs(a.t));
            e.k64(~@as(u64, zva - 1));
            e.op(W.i64_and);
            e.set(cm.l_va);
            if (e.hw_mmu) {
                // 64-byte aligned block never crosses a 4 KiB page boundary;
                // bit 1 enforces W+D+!code (SMC-safe).
                e.hwPermCheck(at.k, at.pc, true, 1, 1);
            } else {
                e.tlbCheck(at.k, at.pc, jc.tlb_w_off, zva);
            }
            hostSet(e);
            var off: u64 = 0;
            while (off < zva) : (off += 8) {
                host(e);
                e.k64(0);
                guestMem(e, W.i64_store, 3, off);
            }
        },
        .ldar => {
            address(e, a, at, false);
            if (!isShared(e) and a.t == 31) {
                e.op(W.drop);
                return;
            }
            if (!isShared(e) and a.ext == .sext64) {
                guestMem(e, pl_load_s[sz], sz, 0);
            } else if (!isShared(e) and a.ext == .sext32) {
                guestMem(e, if (sz == 0) 0x2c else 0x2e, sz, 0); // i32.load8_s / i32.load16_s
                e.op(W.i64_ext_u);
            } else {
                load(e, sz);
                if (a.ext != .zext) {
                    sextVal(e, sz);
                    if (a.ext == .sext32) {
                        e.op(W.i32_wrap);
                        e.op(W.i64_ext_u);
                    }
                }
            }
            cm.set(e, xs(a.t));
        },
        .stlr => {
            address(e, a, at, true);
            cm.get(e, xs(a.t));
            store(e, sz);
        },
        .ldxr => {
            address(e, a, at, false);
            load(e, sz);
            e.set(l_old);
            // excl.open: resv = va, resv_val = v, excl_size = bytes, excl_val2 = 0
            cpuAddr(e);
            e.get(cm.l_va);
            e.mem(W.i64_store, 3, resv_off);
            cpuAddr(e);
            e.get(l_old);
            e.mem(W.i64_store, 3, resv_val_off);
            cpuAddr(e);
            e.k32(@as(i32, 1) << sz);
            e.mem(W.i32_store, 2, excl_size_off);
            cpuAddr(e);
            e.k64(0);
            e.mem(W.i64_store, 3, excl_val2_off);
            if (a.t != 31) {
                e.get(l_old);
                cm.set(e, a.t);
            }
        },
        .stxr => {
            address(e, a, at, true);
            hostSet(e);
            emitHolds(e, @as(i32, 1) << sz);
            e.open(W.@"if", W.i64_t);
            if (isShared(e)) {
                // SMP (`CAP_SHARED`): atomic compare-and-swap against resv_val; status = 0 on match, 1 on fail
                host(e);
                cpuAddr(e);
                e.mem(W.i64_load, 3, resv_val_off);
                zextVal(e, sz);
                e.tee(l_cmp);
                cm.get(e, xs(a.t));
                guestAtom(e, at_cmpxchg[sz], sz);
                e.get(l_cmp);
                e.op(W.i64_ne);
                e.op(W.i64_ext_u);
            } else if (c.smp) {
                // UP (`!CAP_SHARED`) on `-Dkwemu-atomics` build: zero-fence non-atomic
                // value check matching `excl.zig`'s conflicting-store failure semantics.
                host(e);
                guestMem(e, pl_load[sz], sz, 0);
                cpuAddr(e);
                e.mem(W.i64_load, 3, resv_val_off);
                zextVal(e, sz);
                e.op(W.i64_eq);
                e.open(W.@"if", W.i64_t);
                host(e);
                cm.get(e, xs(a.t));
                guestMem(e, pl_store[sz], sz, 0);
                e.k64(0);
                e.op(W.@"else");
                e.k64(1);
                e.close();
            } else {
                host(e);
                cm.get(e, xs(a.t));
                guestMem(e, pl_store[sz], sz, 0);
                e.k64(0);
            }
            e.op(W.@"else");
            e.k64(1);
            e.close();
            // excl.close (leaves Ws status on the stack)
            cpuAddr(e);
            e.k64(core.no_resv);
            e.mem(W.i64_store, 3, resv_off);
            cm.set(e, xs(a.s));
        },
        .ldxp => {
            address(e, a, at, false);
            if (sz == 2) {
                // W pair (8 bytes): one 64-bit load; open(va, 8, w, w >> 32)
                load(e, 3);
                e.tee(l_old);
                e.k64(32);
                e.op(W.i64_shr_u);
                e.set(l_v);
                cpuAddr(e);
                e.get(cm.l_va);
                e.mem(W.i64_store, 3, resv_off);
                cpuAddr(e);
                e.get(l_old);
                e.mem(W.i64_store, 3, resv_val_off);
                cpuAddr(e);
                e.k32(8);
                e.mem(W.i32_store, 2, excl_size_off);
                cpuAddr(e);
                e.get(l_v);
                e.mem(W.i64_store, 3, excl_val2_off);
                if (a.t != 31) {
                    e.get(l_old);
                    e.op(W.i32_wrap);
                    e.op(W.i64_ext_u);
                    cm.set(e, a.t);
                }
                if (a.t2 != 31) {
                    e.get(l_v);
                    cm.set(e, a.t2);
                }
            } else {
                // X pair (16 bytes): two 64-bit loads; open(va, 16, v1, v2)
                hostSet(e);
                host(e);
                loadAt(e, 3, 0);
                e.set(l_old);
                host(e);
                loadAt(e, 3, 8);
                e.set(l_v);
                cpuAddr(e);
                e.get(cm.l_va);
                e.mem(W.i64_store, 3, resv_off);
                cpuAddr(e);
                e.get(l_old);
                e.mem(W.i64_store, 3, resv_val_off);
                cpuAddr(e);
                e.k32(16);
                e.mem(W.i32_store, 2, excl_size_off);
                cpuAddr(e);
                e.get(l_v);
                e.mem(W.i64_store, 3, excl_val2_off);
                if (a.t != 31) {
                    e.get(l_old);
                    cm.set(e, a.t);
                }
                if (a.t2 != 31) {
                    e.get(l_v);
                    cm.set(e, a.t2);
                }
            }
        },
        .stxp => {
            address(e, a, at, true);
            hostSet(e);
            emitHolds(e, if (sz == 3) 16 else 8);
            e.open(W.@"if", W.i64_t);
            if (sz == 2) {
                if (isShared(e)) {
                    host(e);
                    cpuAddr(e);
                    e.mem(W.i64_load, 3, resv_val_off);
                    e.tee(l_cmp);
                    packW(e, a.t, a.t2);
                    guestAtom(e, at_cmpxchg[3], 3);
                    e.get(l_cmp);
                    e.op(W.i64_ne);
                    e.op(W.i64_ext_u);
                } else if (c.smp) {
                    host(e);
                    guestMem(e, W.i64_load, 3, 0);
                    cpuAddr(e);
                    e.mem(W.i64_load, 3, resv_val_off);
                    e.op(W.i64_eq);
                    e.open(W.@"if", W.i64_t);
                    host(e);
                    packW(e, a.t, a.t2);
                    guestMem(e, W.i64_store, 3, 0);
                    e.k64(0);
                    e.op(W.@"else");
                    e.k64(1);
                    e.close();
                } else {
                    host(e);
                    packW(e, a.t, a.t2);
                    guestMem(e, W.i64_store, 3, 0);
                    e.k64(0);
                }
            } else {
                // X pair (16 bytes): UP only (`enabled` leaves `CAP_SHARED` X-pair STXP as a call)
                std.debug.assert(!isShared(e));
                if (c.smp) {
                    host(e);
                    guestMem(e, W.i64_load, 3, 0);
                    cpuAddr(e);
                    e.mem(W.i64_load, 3, resv_val_off);
                    e.op(W.i64_eq);
                    host(e);
                    guestMem(e, W.i64_load, 3, 8);
                    cpuAddr(e);
                    e.mem(W.i64_load, 3, excl_val2_off);
                    e.op(W.i64_eq);
                    e.op(W.i32_and);
                    e.open(W.@"if", W.i64_t);
                    host(e);
                    cm.get(e, xs(a.t));
                    guestMem(e, W.i64_store, 3, 0);
                    host(e);
                    cm.get(e, xs(a.t2));
                    guestMem(e, W.i64_store, 3, 8);
                    e.k64(0);
                    e.op(W.@"else");
                    e.k64(1);
                    e.close();
                } else {
                    host(e);
                    cm.get(e, xs(a.t));
                    guestMem(e, W.i64_store, 3, 0);
                    host(e);
                    cm.get(e, xs(a.t2));
                    guestMem(e, W.i64_store, 3, 8);
                    e.k64(0);
                }
            }
            e.op(W.@"else");
            e.k64(1);
            e.close();
            cpuAddr(e);
            e.k64(core.no_resv);
            e.mem(W.i64_store, 3, resv_off);
            cm.set(e, xs(a.s));
        },
        .ldop => {
            address(e, a, at, true);
            if (!isShared(e)) {
                if (a.op == .swp and a.t == 31) {
                    cm.get(e, xs(a.s));
                    guestMem(e, pl_store[sz], sz, 0);
                    return;
                }
                hostSet(e);
                switch (a.op) {
                    .add, .clr, .eor, .set => {
                        host(e);
                        host(e);
                        guestMem(e, pl_load[sz], sz, 0);
                        if (a.t != 31) e.tee(l_old);
                        cm.get(e, xs(a.s));
                        switch (a.op) {
                            .add => e.op(W.i64_add),
                            .eor => e.op(W.i64_xor),
                            .set => e.op(W.i64_or),
                            .clr => {
                                e.k64(~@as(u64, 0));
                                e.op(W.i64_xor);
                                e.op(W.i64_and);
                            },
                            else => unreachable,
                        }
                        guestMem(e, pl_store[sz], sz, 0);
                        if (a.t != 31) {
                            e.get(l_old);
                            cm.set(e, a.t);
                        }
                    },
                    .swp => {
                        host(e);
                        guestMem(e, pl_load[sz], sz, 0);
                        e.set(l_old);
                        host(e);
                        cm.get(e, xs(a.s));
                        guestMem(e, pl_store[sz], sz, 0);
                        e.get(l_old);
                        cm.set(e, a.t);
                    },
                    else => {
                        cm.get(e, xs(a.s));
                        e.set(l_v);
                        host(e);
                        guestMem(e, pl_load[sz], sz, 0);
                        e.set(l_old);
                        host(e);
                        apply(e, a.op, sz);
                        guestMem(e, pl_store[sz], sz, 0);
                        if (a.t != 31) {
                            e.get(l_old);
                            cm.set(e, a.t);
                        }
                    },
                }
            } else switch (a.op) {
                .add, .clr, .eor, .set, .swp => {
                    cm.get(e, xs(a.s));
                    if (a.op == .clr) {
                        e.k64(~@as(u64, 0));
                        e.op(W.i64_xor);
                    }
                    guestAtom(e, switch (a.op) {
                        .add => at_add[sz],
                        .clr => at_and[sz],
                        .eor => at_xor[sz],
                        .set => at_or[sz],
                        else => at_xchg[sz],
                    }, sz);
                    cm.set(e, xs(a.t));
                },
                else => {
                    // lse.rmwShared: a compare-and-swap loop from an atomic load
                    hostSet(e);
                    cm.get(e, xs(a.s));
                    e.set(l_v);
                    host(e);
                    load(e, sz);
                    e.set(l_old);
                    e.open(W.loop, W.void_t);
                    host(e);
                    e.get(l_old);
                    apply(e, a.op, sz);
                    guestAtom(e, at_cmpxchg[sz], sz);
                    e.tee(l_new);
                    e.get(l_old);
                    e.op(W.i64_ne);
                    e.open(W.@"if", W.void_t);
                    e.get(l_new);
                    e.set(l_old);
                    e.op(W.br);
                    e.uleb(1); // the loop
                    e.close();
                    e.close();
                    if (a.t != 31) {
                        e.get(l_old);
                        cm.set(e, a.t);
                    }
                },
            }
        },
        .cas => {
            address(e, a, at, true);
            if (isShared(e)) {
                cm.get(e, xs(a.s));
                zextVal(e, sz);
                cm.get(e, xs(a.t));
                guestAtom(e, at_cmpxchg[sz], sz);
                cm.set(e, xs(a.s));
            } else {
                hostSet(e);
                host(e);
                guestMem(e, pl_load[sz], sz, 0);
                if (a.s != 31) e.tee(l_old);
                if (a.s == 31) {
                    if (sz == 2) {
                        e.op(W.i32_wrap);
                        e.op(W.i32_eqz);
                    } else {
                        e.op(W.i64_eqz);
                    }
                } else if (sz == 2) {
                    e.op(W.i32_wrap);
                    cm.get(e, a.s);
                    e.op(W.i32_wrap);
                    e.op(W.i32_eq);
                } else {
                    cm.get(e, a.s);
                    zextVal(e, sz);
                    e.op(W.i64_eq);
                }
                e.open(W.@"if", W.void_t);
                host(e);
                cm.get(e, xs(a.t));
                guestMem(e, pl_store[sz], sz, 0);
                e.close();
                if (a.s != 31) {
                    e.get(l_old);
                    cm.set(e, a.s);
                }
            }
        },
        .casp => {
            address(e, a, at, true);
            if (sz == 2) {
                if (isShared(e)) {
                    packW(e, a.s, a.s + 1);
                    packW(e, a.t, a.t + 1);
                    guestAtom(e, at_cmpxchg[3], 3);
                    e.set(l_old);
                } else {
                    hostSet(e);
                    host(e);
                    guestMem(e, W.i64_load, 3, 0);
                    e.tee(l_old);
                    packW(e, a.s, a.s + 1);
                    e.op(W.i64_eq);
                    e.open(W.@"if", W.void_t);
                    host(e);
                    packW(e, a.t, a.t + 1);
                    guestMem(e, W.i64_store, 3, 0);
                    e.close();
                }
                e.get(l_old);
                e.op(W.i32_wrap);
                e.op(W.i64_ext_u);
                cm.set(e, a.s);
                if (a.s + 1 != 31) {
                    e.get(l_old);
                    e.k64(32);
                    e.op(W.i64_shr_u);
                    cm.set(e, a.s + 1);
                }
            } else {
                // X pair (16 bytes): UP only (`enabled` leaves `CAP_SHARED` X-pair CASP as a call)
                std.debug.assert(!isShared(e));
                hostSet(e);
                host(e);
                guestMem(e, W.i64_load, 3, 0);
                e.tee(l_old);
                cm.get(e, a.s);
                e.op(W.i64_eq);
                host(e);
                guestMem(e, W.i64_load, 3, 8);
                e.tee(l_new);
                cm.get(e, xs(a.s + 1));
                e.op(W.i64_eq);
                e.op(W.i32_and);
                e.open(W.@"if", W.void_t);
                host(e);
                cm.get(e, a.t);
                guestMem(e, W.i64_store, 3, 0);
                host(e);
                cm.get(e, xs(a.t + 1));
                guestMem(e, W.i64_store, 3, 8);
                e.close();
                e.get(l_old);
                cm.set(e, a.s);
                if (a.s + 1 != 31) {
                    e.get(l_new);
                    cm.set(e, a.s + 1);
                }
            }
        },
    }
}

// ---- LL/SC retry-loop fusion ------------------------------------------------------
//
// Recognizes classic ARMv8.0 LL/SC retry loops (at block entry as a self-loop
// OR as the tail of a block whose backward `CBNZ`/`CMP+B.NE` targets an interior
// `LDAXR`/`LDXR` in the same block):
//
//   1) XCHG:    L: LD(A)XR r_old, [r_addr]
//                  ST(L)XR r_st, r_val, [r_addr]
//                  CBNZ r_st, L                  (or CMP r_st, #0; B.NE L)
//   2) RMW:     L: LD(A)XR r_old, [r_addr]
//                  (ADD|SUB|AND|ORR|EOR|BIC|MOV) r_new, r_old, (imm|r_val)
//                  ST(L)XR r_st, r_new, [r_addr]
//                  CBNZ r_st, L
//   3) CAS0:    L: LD(A)XR r_old, [r_addr]
//                  CBNZ r_old, out               (musl __lock / __lockfile!)
//                  ST(L)XR r_st, r_val, [r_addr]
//                  CBNZ r_st, L
//   4) CAS:     L: LD(A)XR r_old, [r_addr]
//                  CMP r_old, (imm|r_exp)
//                  B.NE out                      (musl a_cas / __atomic_compare_exchange!)
//                  ST(L)XR r_st, r_val, [r_addr]
//                  CBNZ r_st, L
//
// Lowers the entire retry loop to:
//   - SMP (`CAP_SHARED`): 1 single Wasm `i64.atomic.rmw*.{add,sub,and,or,xor,xchg,cmpxchg}`
//   - UP (`!CAP_SHARED`): 1 plain non-atomic load + op + store (0 fences, 0 atomics, 0 loop)
// while preserving 100% exact alignment/fault hand-back at `L`, return-old-value,
// `r_new` (at exact ALU width), `r_st = 0`, exclusive monitor state (closed on
// success, opened on CAS mismatch), and NZCV flags (exact `CMP` flags on both
// CAS match and mismatch).

pub const LlscKind = enum(u8) { xchg, rmw, cas_cbnz, cas_cmp };
pub const LlscOp = enum(u8) { add, sub, and_, or_, xor, bic, mov };

pub const LlscMatch = struct {
    k_start: u8,
    k_end: u8,
    is_term: bool,
    loop_pc: u64,
    ld: A,
    st: A,
    kind: LlscKind,
    rmw_op: LlscOp = .add,
    op_w32: bool = false,
    r_new: u8 = ops.zr,
    val_is_imm: bool = false,
    val_imm: u64 = 0,
    val_reg: u8 = ops.zr,
    exp_is_imm: bool = false,
    exp_imm: u64 = 0,
    exp_reg: u8 = ops.zr,
    cmp_swapped: bool = false,
    out_pc: u64 = 0,
    cmp_exit_k: u8 = 0,
    br_sets_nzcv: bool = false,
};

const cond_ne_mask: u16 = blk: {
    @setEvalBranchQuota(100_000);
    break :blk ops.condMask(1);
};

/// Try to match an LL/SC retry loop ending at op index `end_i` (either a block
/// terminator `.cbz`/`.bcond` when `end_i == body_ops.len - 1`, OR an interior
/// superblock side-exit `.cbz_x`/`.bcond_x` whose backward target is `pcs[k_start]`!).
fn matchLlscEndingAt(e: *Emit, body_ops: []const ops.Op, pcs: []const u64, min_k: usize, end_i: usize) ?LlscMatch {
    if (end_i < min_k + 2) return null;
    const is_term = end_i + 1 == body_ops.len;
    const last = body_ops[end_i];
    var r_st: u8 = 0;
    var loop_pc: u64 = 0;
    var st_idx: usize = 0;
    var br_sets_nzcv = false;

    if (last.h == .cbz or last.h == .cbz_x) {
        // CBNZ w_st/x_st, loop_pc
        if (last.d != 1 or (last.e != 32 and last.e != 0) or last.a >= 31) return null;
        r_st = last.a;
        loop_pc = last.imm;
        st_idx = end_i - 1;
    } else if (last.h == .bcond or last.h == .bcond_x) {
        // CMP w_st/x_st, #0; B.NE loop_pc
        const m: u16 = @as(u16, last.d) | (@as(u16, last.e) << 8);
        if (m != cond_ne_mask or end_i < min_k + 3) return null;
        const cmp_st = body_ops[end_i - 1];
        if (cmp_st.h != .adds_i or cmp_st.e == 0 or cmp_st.f != 0 or (~cmp_st.imm) != 0) return null;
        if ((cmp_st.d != 32 and cmp_st.d != 0) or cmp_st.b >= 31) return null;
        r_st = cmp_st.b;
        loop_pc = last.imm;
        st_idx = end_i - 2;
        br_sets_nzcv = true;
    } else return null;

    // Locate `loop_pc` within `body_ops[min_k..st_idx]`.
    var k_start: ?usize = null;
    for (min_k..st_idx) |idx| {
        if (pcs[idx] == loop_pc) {
            k_start = idx;
            break;
        }
    }
    const ks = k_start orelse return null;
    if (st_idx <= ks or st_idx - ks > 4) return null;

    // Decode LDAXR/LDXR at `ks` and STLXR/STXR at `st_idx`.
    const ld_op = body_ops[ks];
    const st_op = body_ops[st_idx];
    if (ld_op.h != .generic or st_op.h != .generic) return null;
    const ld = decode(ld_op.aux()) orelse return null;
    const st = decode(st_op.aux()) orelse return null;
    if (ld.kind != .ldxr or st.kind != .stxr) return null;
    if (!enabled(e, ld) or !enabled(e, st)) return null;
    if (st.size != ld.size or st.n != ld.n or st.s != r_st) return null;

    const r_addr = ld.n; // 0..31 (31 = SP)
    const r_old = xs(ld.t); // 0..30 or ops.zr
    const r_st_val = xs(st.t); // 0..30 or ops.zr

    // Disallow constrained-unpredictable / address-clobbering aliases.
    if (r_st == r_addr or r_st == r_st_val) return null;
    if (r_old != ops.zr and r_old == r_addr) return null;

    const mid = body_ops[ks + 1 .. st_idx];
    switch (mid.len) {
        0 => {
            // XCHG: `ld(a)xr r_old, [r_addr]; st(l)xr r_st, r_val, [r_addr]; cbnz r_st, L`
            if (r_st_val == r_old and r_old != ops.zr) return null;
            return .{
                .k_start = @intCast(ks),
                .k_end = @intCast(end_i),
                .is_term = is_term and (last.h == .cbz or last.h == .bcond),
                .loop_pc = loop_pc,
                .ld = ld,
                .st = st,
                .kind = .xchg,
                .val_is_imm = r_st_val == ops.zr,
                .val_imm = 0,
                .val_reg = r_st_val,
                .br_sets_nzcv = br_sets_nzcv,
            };
        },
        1 => {
            const mo = mid[0];
            // Pattern 3: CAS against 0 via `cbnz r_old, out` (musl `__lock` / `__lockfile`)
            if (mo.h == .cbz_x) {
                if (mo.d != 1 or r_old == ops.zr or mo.a != r_old) return null;
                if (ld.size == 3 and mo.e != 0) return null;
                if (mo.e != 0 and mo.e != 32) return null;
                if (r_st_val == r_old) return null;
                return .{
                    .k_start = @intCast(ks),
                    .k_end = @intCast(end_i),
                    .is_term = is_term and (last.h == .cbz or last.h == .bcond),
                    .loop_pc = loop_pc,
                    .ld = ld,
                    .st = st,
                    .kind = .cas_cbnz,
                    .val_is_imm = r_st_val == ops.zr,
                    .val_imm = 0,
                    .val_reg = r_st_val,
                    .exp_is_imm = true,
                    .exp_imm = 0,
                    .out_pc = mo.imm,
                    .cmp_exit_k = @intCast(ks + 1),
                    .br_sets_nzcv = br_sets_nzcv,
                };
            }
            // Pattern 2: RMW `op r_new, r_old, (imm|r_val)` where `r_new == r_st_val`
            if (r_st_val == ops.zr or r_st_val == r_addr) return null;
            switch (mo.h) {
                .mov => {
                    if (mo.a != r_st_val) return null;
                    if (mo.imm != std.math.maxInt(u64) and mo.imm != 0xffff_ffff) return null;
                    const w32 = mo.imm == 0xffff_ffff;
                    if (ld.size == 3 and w32) return null;
                    if (mo.b == r_old) return null;
                    return .{
                        .k_start = @intCast(ks),
                        .k_end = @intCast(end_i),
                        .is_term = is_term and (last.h == .cbz or last.h == .bcond),
                        .loop_pc = loop_pc,
                        .ld = ld,
                        .st = st,
                        .kind = .rmw,
                        .rmw_op = .mov,
                        .op_w32 = w32,
                        .r_new = r_st_val,
                        .val_is_imm = mo.b == ops.zr,
                        .val_imm = 0,
                        .val_reg = mo.b,
                        .br_sets_nzcv = br_sets_nzcv,
                    };
                },
                .add_i => {
                    if (r_old == ops.zr or mo.a != r_st_val or mo.b != r_old) return null;
                    if (mo.d != 0 and mo.d != 32) return null;
                    const w32 = mo.d == 32;
                    if (ld.size == 3 and w32) return null;
                    return .{
                        .k_start = @intCast(ks),
                        .k_end = @intCast(end_i),
                        .is_term = is_term and (last.h == .cbz or last.h == .bcond),
                        .loop_pc = loop_pc,
                        .ld = ld,
                        .st = st,
                        .kind = .rmw,
                        .rmw_op = .add,
                        .op_w32 = w32,
                        .r_new = r_st_val,
                        .val_is_imm = true,
                        .val_imm = mo.imm,
                        .br_sets_nzcv = br_sets_nzcv,
                    };
                },
                .add_rr => {
                    if (r_old == ops.zr or mo.a != r_st_val) return null;
                    const sub = (mo.g & 1) != 0;
                    const w32 = (mo.g & 8) != 0;
                    if (ld.size == 3 and w32) return null;
                    var vreg: u8 = ops.zr;
                    if (!sub) {
                        if (mo.b == r_old and mo.c != r_old) {
                            vreg = mo.c;
                        } else if (mo.c == r_old and mo.b != r_old) {
                            vreg = mo.b;
                        } else return null;
                    } else {
                        if (mo.b == r_old and mo.c != r_old) {
                            vreg = mo.c;
                        } else return null;
                    }
                    return .{
                        .k_start = @intCast(ks),
                        .k_end = @intCast(end_i),
                        .is_term = is_term and (last.h == .cbz or last.h == .bcond),
                        .loop_pc = loop_pc,
                        .ld = ld,
                        .st = st,
                        .kind = .rmw,
                        .rmw_op = if (sub) .sub else .add,
                        .op_w32 = w32,
                        .r_new = r_st_val,
                        .val_is_imm = vreg == ops.zr,
                        .val_imm = 0,
                        .val_reg = vreg,
                        .br_sets_nzcv = br_sets_nzcv,
                    };
                },
                .logic_i => {
                    if (r_old == ops.zr or mo.a != r_st_val or mo.b != r_old) return null;
                    if (mo.d != 0 and mo.d != 32) return null;
                    const w32 = mo.d == 32;
                    if (ld.size == 3 and w32) return null;
                    const lop: LlscOp = switch (mo.e & 3) {
                        1 => .and_,
                        2 => .xor,
                        3 => .or_,
                        else => return null,
                    };
                    return .{
                        .k_start = @intCast(ks),
                        .k_end = @intCast(end_i),
                        .is_term = is_term and (last.h == .cbz or last.h == .bcond),
                        .loop_pc = loop_pc,
                        .ld = ld,
                        .st = st,
                        .kind = .rmw,
                        .rmw_op = lop,
                        .op_w32 = w32,
                        .r_new = r_st_val,
                        .val_is_imm = true,
                        .val_imm = mo.imm,
                        .br_sets_nzcv = br_sets_nzcv,
                    };
                },
                .logic_r => {
                    if (r_old == ops.zr or mo.a != r_st_val) return null;
                    // Only unshifted register operand (`op2(c) == c`).
                    if (mo.d != 0 or mo.e != 0 or mo.imm != std.math.maxInt(u64)) return null;
                    const w32 = (mo.g & 8) != 0;
                    const inv = (mo.g & 4) != 0;
                    if (ld.size == 3 and w32) return null;
                    if (inv) {
                        // BIC: `b & ~c` (only when `b == r_old`)
                        if ((mo.g & 3) != 1 or mo.b != r_old or mo.c == r_old) return null;
                        return .{
                            .k_start = @intCast(ks),
                            .k_end = @intCast(end_i),
                            .is_term = is_term and (last.h == .cbz or last.h == .bcond),
                            .loop_pc = loop_pc,
                            .ld = ld,
                            .st = st,
                            .kind = .rmw,
                            .rmw_op = .bic,
                            .op_w32 = w32,
                            .r_new = r_st_val,
                            .val_is_imm = mo.c == ops.zr,
                            .val_imm = 0,
                            .val_reg = mo.c,
                            .br_sets_nzcv = br_sets_nzcv,
                        };
                    }
                    const lop: LlscOp = switch (mo.g & 3) {
                        1 => .and_,
                        2 => .xor,
                        3 => .or_,
                        else => return null,
                    };
                    const vreg: u8 = if (mo.b == r_old and mo.c != r_old)
                        mo.c
                    else if (mo.c == r_old and mo.b != r_old)
                        mo.b
                    else
                        return null;
                    return .{
                        .k_start = @intCast(ks),
                        .k_end = @intCast(end_i),
                        .is_term = is_term and (last.h == .cbz or last.h == .bcond),
                        .loop_pc = loop_pc,
                        .ld = ld,
                        .st = st,
                        .kind = .rmw,
                        .rmw_op = lop,
                        .op_w32 = w32,
                        .r_new = r_st_val,
                        .val_is_imm = vreg == ops.zr,
                        .val_imm = 0,
                        .val_reg = vreg,
                        .br_sets_nzcv = br_sets_nzcv,
                    };
                },
                else => return null,
            }
        },
        2 => {
            // Pattern 4: CAS `CMP r_old, (imm|r_exp); B.NE out`
            if (r_old == ops.zr or r_st_val == r_old) return null;
            const cmp = mid[0];
            const brx = mid[1];
            if (brx.h != .bcond_x) return null;
            const bm: u16 = @as(u16, brx.d) | (@as(u16, brx.e) << 8);
            if (bm != cond_ne_mask) return null;

            switch (cmp.h) {
                .adds_i => {
                    if (cmp.e == 0 or cmp.f != 0 or cmp.b != r_old) return null; // must be CMP (SUBS to XZR)
                    if (cmp.d != 0 and cmp.d != 32) return null;
                    const w32 = cmp.d == 32;
                    if (ld.size == 3 and w32) return null;
                    if (ld.size <= 2 and !w32) return null;
                    const cw: u6 = @intCast(cmp.d);
                    const exp_imm: u64 = (~cmp.imm) >> cw;
                    if (ld.size < 2 and exp_imm > mask(ld.size)) return null;
                    return .{
                        .k_start = @intCast(ks),
                        .k_end = @intCast(end_i),
                        .is_term = is_term and (last.h == .cbz or last.h == .bcond),
                        .loop_pc = loop_pc,
                        .ld = ld,
                        .st = st,
                        .kind = .cas_cmp,
                        .op_w32 = w32,
                        .val_is_imm = r_st_val == ops.zr,
                        .val_imm = 0,
                        .val_reg = r_st_val,
                        .exp_is_imm = true,
                        .exp_imm = exp_imm,
                        .out_pc = brx.imm,
                        .cmp_exit_k = @intCast(ks + 2),
                        .br_sets_nzcv = br_sets_nzcv,
                    };
                },
                .adds_rr => {
                    const sub = (cmp.g & 1) != 0;
                    const writes = (cmp.g & 2) != 0;
                    const w32 = (cmp.g & 8) != 0;
                    if (!sub or writes) return null; // must be CMP (SUBS to XZR)
                    if (ld.size == 3 and w32) return null;
                    if (ld.size == 2 and !w32) return null;
                    if (ld.size < 2) return null; // narrow reg-CAS could have high bits > mask(size)
                    var exp_reg: u8 = ops.zr;
                    var swapped = false;
                    if (cmp.b == r_old and cmp.c != r_old) {
                        exp_reg = cmp.c;
                    } else if (cmp.c == r_old and cmp.b != r_old) {
                        exp_reg = cmp.b;
                        swapped = true;
                    } else return null;
                    return .{
                        .k_start = @intCast(ks),
                        .k_end = @intCast(end_i),
                        .is_term = is_term and (last.h == .cbz or last.h == .bcond),
                        .loop_pc = loop_pc,
                        .ld = ld,
                        .st = st,
                        .kind = .cas_cmp,
                        .op_w32 = w32,
                        .val_is_imm = r_st_val == ops.zr,
                        .val_imm = 0,
                        .val_reg = r_st_val,
                        .exp_is_imm = exp_reg == ops.zr,
                        .exp_imm = 0,
                        .exp_reg = exp_reg,
                        .cmp_swapped = swapped,
                        .out_pc = brx.imm,
                        .cmp_exit_k = @intCast(ks + 2),
                        .br_sets_nzcv = br_sets_nzcv,
                    };
                },
                else => return null,
            }
        },
        else => return null,
    }
}

/// Find the next non-overlapping LL/SC retry loop in `body_ops[min_k..]` (both
/// self-loop terminators AND interior superblock `.cbz_x`/`.bcond_x` loops!).
pub fn findNextLlsc(e: *Emit, b: *const kwemu.Block, body_ops: []const ops.Op, min_k: usize) ?LlscMatch {
    if (body_ops.len < 3 or body_ops.len > 64 or min_k + 3 > body_ops.len) return null;
    var pcs: [64]u64 = undefined;
    var cur_pc = b.pc;
    for (body_ops, 0..) |op, idx| {
        pcs[idx] = cur_pc;
        cur_pc = ops.nextPc(op, cur_pc);
    }
    var end_i = min_k + 2;
    while (end_i < body_ops.len) : (end_i += 1) {
        const h = body_ops[end_i].h;
        if (h == .cbz or h == .cbz_x or h == .bcond or h == .bcond_x) {
            if (matchLlscEndingAt(e, body_ops, pcs[0..body_ops.len], min_k, end_i)) |m| return m;
        }
    }
    return null;
}

pub fn matchLlscTail(e: *Emit, b: *const kwemu.Block, body_ops: []const ops.Op) ?LlscMatch {
    return findNextLlsc(e, b, body_ops, 0);
}

fn pushLlscVal(e: *Emit, m: LlscMatch) void {
    if (m.val_is_imm) e.k64(m.val_imm) else cm.get(e, m.val_reg);
}

fn emitLlscOp(e: *Emit, m: LlscMatch) void {
    switch (m.rmw_op) {
        .mov => pushLlscVal(e, m),
        .add => {
            e.get(l_old);
            pushLlscVal(e, m);
            e.op(W.i64_add);
        },
        .sub => {
            e.get(l_old);
            pushLlscVal(e, m);
            e.op(W.i64_sub);
        },
        .and_ => {
            e.get(l_old);
            pushLlscVal(e, m);
            e.op(W.i64_and);
        },
        .or_ => {
            e.get(l_old);
            pushLlscVal(e, m);
            e.op(W.i64_or);
        },
        .xor => {
            e.get(l_old);
            pushLlscVal(e, m);
            e.op(W.i64_xor);
        },
        .bic => {
            e.get(l_old);
            pushLlscVal(e, m);
            e.k64(~@as(u64, 0));
            e.op(W.i64_xor);
            e.op(W.i64_and);
        },
    }
}

/// Emit exact `CMP(a, b)` NZCV flags into `cm.l_nzcv` on a CAS mismatch path.
/// Uses `l_v` (A), `l_cmp` (B), `l_old` (R) after `l_old` has been saved.
fn emitCasMismatchNzcv(e: *Emit, m: LlscMatch) void {
    const cw: u6 = if (m.op_w32) 32 else 0;
    // A in l_v, B in l_cmp (both shifted left by cw for W-mode 64-bit compares).
    if (m.cmp_swapped) {
        if (m.exp_is_imm) {
            e.k64(m.exp_imm << cw);
        } else {
            e.get(l_cmp);
            if (cw != 0) {
                e.k64(cw);
                e.op(W.i64_shl);
            }
        }
        e.set(l_v);
        e.get(l_old);
        if (cw != 0) {
            e.k64(cw);
            e.op(W.i64_shl);
        }
        e.set(l_cmp);
    } else {
        e.get(l_old);
        if (cw != 0) {
            e.k64(cw);
            e.op(W.i64_shl);
        }
        e.set(l_v);
        if (m.exp_is_imm) {
            e.k64(m.exp_imm << cw);
            e.set(l_cmp);
        } else if (cw != 0) {
            e.get(l_cmp);
            e.k64(cw);
            e.op(W.i64_shl);
            e.set(l_cmp);
        }
    }
    // R = A - B in l_old
    e.get(l_v);
    e.get(l_cmp);
    e.op(W.i64_sub);
    e.tee(l_old);
    // N (bit 31)
    e.k64(0);
    e.op(W.i64_lt_s);
    e.k32(31);
    e.op(W.i32_shl);
    // Z (bit 30)
    e.get(l_old);
    e.op(W.i64_eqz);
    e.k32(30);
    e.op(W.i32_shl);
    e.op(W.i32_or);
    // C (bit 29) = A >=u B
    e.get(l_v);
    e.get(l_cmp);
    e.op(W.i64_ge_u);
    e.k32(29);
    e.op(W.i32_shl);
    e.op(W.i32_or);
    // V (bit 28) = ((A ^ B) & (A ^ R)) <s 0
    e.get(l_v);
    e.get(l_cmp);
    e.op(W.i64_xor);
    e.get(l_v);
    e.get(l_old);
    e.op(W.i64_xor);
    e.op(W.i64_and);
    e.k64(0);
    e.op(W.i64_lt_s);
    e.k32(28);
    e.op(W.i32_shl);
    e.op(W.i32_or);
    e.op(W.i64_ext_u);
    e.set(cm.l_nzcv);
}

fn emitFallthrough(e: *Emit, b: *const kwemu.Block) void {
    if (e.rg) |rg| {
        if (rg.memberAt(b.end_pc)) |t| {
            e.toMember(rg, t);
        } else {
            e.exit(b.end_pc, jc.code_done);
        }
    } else {
        e.exit(b.end_pc, jc.code_done);
    }
}

pub fn emitLlscTail(e: *Emit, b: *const kwemu.Block, m: LlscMatch, self_loop: bool) void {
    if (builtin.is_test) {
        emitted += 1;
        llsc_fused += 1;
    }
    const sz = m.ld.size;
    const r_old = xs(m.ld.t);
    const r_st = m.st.s;
    const at_ld: At = .{ .k = m.k_start, .pc = m.loop_pc, .b = b, .self_loop = self_loop };

    // Alignment + write-permission check (hand back at `k_start` on fault / RO / code page).
    address(e, m.ld, at_ld, true);

    switch (m.kind) {
        .xchg, .rmw => {
            const need_old = (r_old != ops.zr and r_old != m.r_new and r_old != r_st) or
                (m.kind == .rmw and m.rmw_op != .mov and m.r_new != ops.zr and m.r_new != r_st);
            if (isShared(e)) {
                // SMP (`CAP_SHARED`): 1 single Wasm `i64.atomic.rmw.*`!
                pushLlscVal(e, m);
                if (m.kind == .rmw and m.rmw_op == .bic) {
                    e.k64(~@as(u64, 0));
                    e.op(W.i64_xor);
                }
                const rmw_code = if (m.kind == .xchg or m.rmw_op == .mov)
                    at_xchg[sz]
                else switch (m.rmw_op) {
                    .add => at_add[sz],
                    .sub => at_sub[sz],
                    .and_, .bic => at_and[sz],
                    .or_ => at_or[sz],
                    .xor => at_xor[sz],
                    .mov => at_xchg[sz],
                };
                guestAtom(e, rmw_code, sz);
                if (need_old) e.set(l_old) else e.op(W.drop);
            } else {
                // UP (`!CAP_SHARED`): 1 plain non-atomic load + op + store (0 fences, 0 atomics)!
                if ((m.kind == .xchg or m.rmw_op == .mov) and !need_old) {
                    pushLlscVal(e, m);
                    guestMem(e, pl_store[sz], sz, 0);
                } else {
                    hostSet(e);
                    host(e);
                    guestMem(e, pl_load[sz], sz, 0);
                    e.set(l_old);
                    host(e);
                    if (m.kind == .xchg) pushLlscVal(e, m) else emitLlscOp(e, m);
                    guestMem(e, pl_store[sz], sz, 0);
                }
            }
            if (r_old != ops.zr and r_old != m.r_new and r_old != r_st) {
                e.get(l_old);
                cm.set(e, r_old);
            }
            if (m.kind == .rmw and m.r_new != ops.zr and m.r_new != r_st) {
                emitLlscOp(e, m);
                if (m.op_w32) {
                    e.op(W.i32_wrap);
                    e.op(W.i64_ext_u);
                }
                cm.set(e, m.r_new);
            }
            // STXR succeeded -> r_st = 0, exclusive monitor closed.
            e.k64(0);
            cm.set(e, r_st);
            cpuAddr(e);
            e.k64(core.no_resv);
            e.mem(W.i64_store, 3, resv_off);
            if (m.br_sets_nzcv) {
                e.k64(0x6000_0000);
                e.set(cm.l_nzcv);
            }
            if (m.is_term) emitFallthrough(e, b);
        },
        .cas_cbnz, .cas_cmp => {
            if (isShared(e)) {
                // SMP (`CAP_SHARED`): 1 single Wasm `i64.atomic.rmw*.cmpxchg`!
                if (m.exp_is_imm) {
                    e.k64(m.exp_imm);
                } else {
                    cm.get(e, m.exp_reg);
                    zextVal(e, sz);
                    e.tee(l_cmp);
                }
                pushLlscVal(e, m);
                guestAtom(e, at_cmpxchg[sz], sz);
                e.tee(l_old);
                if (m.exp_is_imm and m.exp_imm == 0) {
                    e.op(W.i64_eqz);
                } else {
                    if (m.exp_is_imm) e.k64(m.exp_imm) else e.get(l_cmp);
                    e.op(W.i64_eq);
                }
                e.open(W.@"if", W.void_t);
            } else {
                // UP (`!CAP_SHARED`): 1 plain non-atomic load + compare + conditional store!
                hostSet(e);
                if (!m.exp_is_imm) {
                    cm.get(e, m.exp_reg);
                    zextVal(e, sz);
                    e.set(l_cmp);
                }
                host(e);
                guestMem(e, pl_load[sz], sz, 0);
                e.tee(l_old);
                if (m.exp_is_imm and m.exp_imm == 0) {
                    e.op(W.i64_eqz);
                } else {
                    if (m.exp_is_imm) e.k64(m.exp_imm) else e.get(l_cmp);
                    e.op(W.i64_eq);
                }
                e.open(W.@"if", W.void_t);
                host(e);
                pushLlscVal(e, m);
                guestMem(e, pl_store[sz], sz, 0);
            }
            // Match arm (CAS succeeded!):
            if (r_old != ops.zr and r_old != r_st) {
                e.get(l_old);
                cm.set(e, r_old);
            }
            e.k64(0);
            cm.set(e, r_st);
            cpuAddr(e);
            e.k64(core.no_resv);
            e.mem(W.i64_store, 3, resv_off);
            if (m.kind == .cas_cmp or m.br_sets_nzcv) {
                e.k64(0x6000_0000); // CMP(old, old) -> Z=1, C=1, N=0, V=0
                e.set(cm.l_nzcv);
            }
            e.op(W.@"else");
            // Mismatch arm (side exit to `m.out_pc`):
            if (r_old != ops.zr) {
                e.get(l_old);
                cm.set(e, r_old);
            }
            // Exact monitor state left open by LDAXR/LDXR before B.NE/CBNZ exited.
            cpuAddr(e);
            e.get(cm.l_va);
            e.mem(W.i64_store, 3, resv_off);
            cpuAddr(e);
            e.get(l_old);
            e.mem(W.i64_store, 3, resv_val_off);
            cpuAddr(e);
            e.k32(@as(i32, 1) << sz);
            e.mem(W.i32_store, 2, excl_size_off);
            cpuAddr(e);
            e.k64(0);
            e.mem(W.i64_store, 3, excl_val2_off);
            if (m.kind == .cas_cmp) emitCasMismatchNzcv(e, m);
            if (e.rg) |rg| {
                e.regionSide(rg, m.out_pc, m.cmp_exit_k, b);
            } else {
                e.exit(m.out_pc, jc.code_side + m.cmp_exit_k);
                e.brExit();
            }
            e.close();
            if (m.is_term) emitFallthrough(e, b);
        },
    }
}

// ---- tests (kindtest.zig) ---------------------------------------------------------
//
// Programs of every inline form, every size, with what makes them differ:
// an address register (x25..x28) set by ADD from a data page base (x20..x22,
// SP), the read-only page (x24: stores and read-modify-writes fault), the
// unmapped one (x23), or the code page (x19: with `rwx_code` stores hit
// decoded code), at an offset that is mostly aligned to the access and
// sometimes not (KW_EV_MISALIGNED), often the same address in a row; then
// LDXR/LDAXR followed by an STXR/STLXR of the same or another size or
// address (passes, fails), a plain STR into the monitored bytes in between,
// CLREX, LDAR/STLR, LDAPUR/STLUR at an offset of the address register
// (every extension), LD<op>/SWP and CAS whose compare is made to pass by an
// LDAR of the same location first; Rs and Rt now and then XZR, the address
// register or each other. kindtest compares the exclusive monitor too.

const kt = @import("kindtest.zig");

fn ldxrW(size: u32, acq: bool, n: u32, t: u32) u32 {
    return (size << 30) | 0x085f_7c00 | (@as(u32, @intFromBool(acq)) << 15) | (n << 5) | t;
}
fn stxrW(size: u32, rel: bool, s: u32, n: u32, t: u32) u32 {
    return (size << 30) | 0x0800_7c00 | (s << 16) | (@as(u32, @intFromBool(rel)) << 15) | (n << 5) | t;
}
fn ldarW(size: u32, n: u32, t: u32) u32 {
    return (size << 30) | 0x08df_fc00 | (n << 5) | t;
}
fn ldaprW(size: u32, n: u32, t: u32) u32 {
    return (size << 30) | 0x38bf_c000 | (n << 5) | t;
}
fn stlrW(size: u32, n: u32, t: u32) u32 {
    return (size << 30) | 0x089f_fc00 | (n << 5) | t;
}
/// LDAPUR/STLUR (FEAT_LRCPC2): size 011001 opc 0 imm9 00 Rn Rt. An offset
/// of a few doublewords either way, now and then any (mostly misaligned).
fn rcpc2W(size: u32, r: std.Random, is_store: bool, n: u32, t: u32) u32 {
    const opc: u32 = if (is_store) 0 else switch (r.uintLessThan(u32, 4)) {
        0 => if (size < 3) 2 else 1, // LDAPURS* to X
        1 => if (size < 2) 3 else 1, // LDAPURSB/SH to W
        else => 1,
    };
    const off: i32 = if (r.uintLessThan(u32, 8) == 0) @as(i32, @intCast(r.uintLessThan(u32, 512))) - 256 else (@as(i32, @intCast(r.uintLessThan(u32, 9))) - 4) * 8;
    const imm9: u32 = @as(u32, @bitCast(off)) & 0x1ff;
    return (size << 30) | 0x1900_0000 | (opc << 22) | (imm9 << 12) | (n << 5) | t;
}
fn casW(size: u32, r: std.Random, s: u32, n: u32, t: u32) u32 {
    return (size << 30) | 0x08a0_7c00 | (r.uintLessThan(u32, 2) << 22) | (s << 16) | (r.uintLessThan(u32, 2) << 15) | (n << 5) | t;
}
fn caspW(x: bool, r: std.Random, s: u32, n: u32, t: u32) u32 {
    return (@as(u32, @intFromBool(x)) << 30) | 0x0820_7c00 | (r.uintLessThan(u32, 2) << 22) | (s << 16) | (r.uintLessThan(u32, 2) << 15) | (n << 5) | t;
}
fn ldxpW(x: bool, acq: bool, n: u32, t: u32, t2: u32) u32 {
    return ((if (x) @as(u32, 3) else 2) << 30) | 0x087f_0000 | (@as(u32, @intFromBool(acq)) << 15) | (t2 << 10) | (n << 5) | t;
}
fn stxpW(x: bool, rel: bool, s: u32, n: u32, t: u32, t2: u32) u32 {
    return ((if (x) @as(u32, 3) else 2) << 30) | 0x0820_0000 | (s << 16) | (@as(u32, @intFromBool(rel)) << 15) | (t2 << 10) | (n << 5) | t;
}
fn lseW(size: u32, r: std.Random, s: u32, n: u32, t: u32) u32 {
    const op = r.uintLessThan(u32, 9); // 8: SWP
    const o3: u32 = if (op == 8) 1 else 0;
    const opc: u32 = if (op == 8) 0 else op;
    return (size << 30) | 0x3820_0000 | (r.uintLessThan(u32, 4) << 22) | (s << 16) | (o3 << 15) | (opc << 12) | (n << 5) | t;
}

/// A register for data (Rt, Rs): mostly 0..18, sometimes XZR or an
/// address register.
fn dataReg(r: std.Random) u32 {
    return switch (r.uintLessThan(u32, 16)) {
        0 => 31,
        1 => 25 + r.uintLessThan(u32, 4),
        else => r.uintLessThan(u32, 19),
    };
}
/// Even register for CASP (0..18 even, or 30 so Rs+1/Rt+1 is XZR).
fn evenReg(r: std.Random) u32 {
    return if (r.uintLessThan(u32, 12) == 0) 30 else r.uintLessThan(u32, 10) * 2;
}

fn genAtomic(r: std.Random, out: []u32, pc: u64) usize {
    _ = pc;
    const size = r.uintLessThan(u32, 4);
    const bytes = @as(u32, 1) << @intCast(size);
    const a: u32 = 25 + r.uintLessThan(u32, 4);
    var i: usize = 0;
    // add xA, xBASE, #off (or keep xA from the last group: the same address)
    if (r.uintLessThan(u32, 4) != 0) {
        const b: u32 = switch (r.uintLessThan(u32, 16)) {
            0 => 23, // unmapped
            1 => 24, // read only
            2 => 19, // code
            3 => 31, // sp
            else => 20 + r.uintLessThan(u32, 3),
        };
        var off = r.uintLessThan(u32, 8) * 8;
        if (r.uintLessThan(u32, 8) == 0) off += 1 + r.uintLessThan(u32, 7); // misaligned for most sizes
        out[i] = 0x9100_0000 | (off << 10) | (b << 5) | a;
        i += 1;
    }
    const n = if (r.uintLessThan(u32, 16) == 0) 31 else a; // sometimes [sp] itself
    switch (r.uintLessThan(u32, 12)) {
        0, 1 => { // LDXR (maybe after LDXP); maybe a plain store or CLREX; STXR
            if (r.uintLessThan(u32, 4) == 0) {
                out[i] = ldxpW(r.boolean(), r.boolean(), n, dataReg(r), dataReg(r));
                i += 1;
            }
            out[i] = ldxrW(size, r.boolean(), n, dataReg(r));
            i += 1;
            switch (r.uintLessThan(u32, 6)) {
                0 => {
                    out[i] = 0xf900_0000 | (dataReg(r) << 0) | (n << 5); // str xT, [xA]
                    out[i] = (out[i] & ~@as(u32, 31)) | r.uintLessThan(u32, 19);
                    i += 1;
                },
                1 => {
                    out[i] = 0xd503_305f | (r.uintLessThan(u32, 16) << 8); // clrex
                    i += 1;
                },
                2 => {
                    out[i] = 0x9100_0400 | (r.uintLessThan(u32, 19) << 5) | r.uintLessThan(u32, 19); // add xT, xT', #1
                    i += 1;
                },
                else => {},
            }
            const ss = if (r.uintLessThan(u32, 4) == 0) r.uintLessThan(u32, 4) else size;
            const nn = if (r.uintLessThan(u32, 6) == 0) 20 + r.uintLessThan(u32, 3) else n;
            out[i] = stxrW(ss, r.boolean(), dataReg(r), nn, dataReg(r));
            i += 1;
        },
        2 => { // LDXP/LDAXP followed by STXP/STLXP (W and X pairs, matching or mismatched)
            const x = r.boolean();
            out[i] = ldxpW(x, r.boolean(), n, dataReg(r), dataReg(r));
            i += 1;
            if (r.uintLessThan(u32, 6) == 0) {
                out[i] = 0xd503_305f; // clrex
                i += 1;
            }
            const sx = if (r.uintLessThan(u32, 5) == 0) !x else x;
            const nn = if (r.uintLessThan(u32, 6) == 0) 20 + r.uintLessThan(u32, 3) else n;
            out[i] = stxpW(sx, r.boolean(), dataReg(r), nn, dataReg(r), dataReg(r));
            i += 1;
        },
        3 => {
            out[i] = switch (r.uintLessThan(u32, 8)) {
                0 => 0xd503_30bf | (r.uintLessThan(u32, 16) << 8), // dmb
                1 => 0xd503_309f | (r.uintLessThan(u32, 16) << 8), // dsb
                2 => 0xd503_30df | (r.uintLessThan(u32, 16) << 8), // isb
                else => stxrW(size, r.boolean(), dataReg(r), n, dataReg(r)), // monitor from before (or closed)
            };
            i += 1;
        },
        4 => {
            out[i] = switch (r.uintLessThan(u32, 4)) {
                0 => 0xd50b_7420 | (if (r.uintLessThan(u32, 8) == 0) r.uintLessThan(u32, 32) else n), // dc zva, xN (any register now and then)
                1 => ldaprW(size, n, dataReg(r)),
                2 => rcpc2W(size, r, false, n, dataReg(r)), // ldapur*
                else => ldarW(size, n, dataReg(r)),
            };
            i += 1;
        },
        5 => {
            out[i] = if (r.boolean()) rcpc2W(size, r, true, n, dataReg(r)) else stlrW(size, n, dataReg(r)); // stlur, stlr
            i += 1;
        },
        6, 7 => {
            out[i] = lseW(size, r, dataReg(r), n, dataReg(r));
            i += 1;
        },
        8, 9 => { // CAS, made to pass half the time by an LDAR of its location
            const s = dataReg(r);
            if (r.boolean() and s != 31) {
                out[i] = ldarW(size, n, s);
                i += 1;
                if (r.boolean()) { // high bits a narrow CAS must ignore
                    out[i] = 0xf2e0_0000 | (r.uintLessThan(u32, 65536) << 5) | s; // movk xS, #imm, lsl 48
                    i += 1;
                }
            }
            out[i] = casW(size, r, s, n, dataReg(r));
            i += 1;
        },
        else => { // CASP (W and X pairs), made to pass half the time by an LDXP of its location
            const x = r.boolean();
            const s = evenReg(r);
            const t = evenReg(r);
            if (r.boolean() and s < 28) {
                out[i] = ldxpW(x, false, n, s, s + 1);
                i += 1;
            }
            out[i] = caspW(x, r, s, n, t);
            i += 1;
        },
    }
    _ = bytes;
    return i;
}

/// A loop now and then (B back to the program's start, so later passes
/// run compiled with a warm TLB and an open monitor from the last pass).
fn genAtomicLoop(r: std.Random, out: []u32, pc: u64) usize {
    if (r.uintLessThan(u32, 24) == 0) {
        const back: i64 = @divExact(@as(i64, @intCast(kt.code_va)) - @as(i64, @intCast(pc)), 4);
        out[0] = 0x1400_0000 | @as(u32, @truncate(@as(u64, @bitCast(back)) & 0x3ff_ffff));
        return 1;
    }
    return genAtomic(r, out, pc);
}

test "a64 jit atomic: decode against the reference" {
    // Every word decode accepts must be one the reference runs as the same
    // instruction; spot-check neighbours that must stay calls.
    try std.testing.expect(decode(0x885f_7c00) != null); // ldxr w0, [x0]
    try std.testing.expect(decode(0x8841_7c00) == null); // Rs != 31
    try std.testing.expect(decode(0x885f_0000) == null); // Rt2 != 31
    try std.testing.expect(decode(0x889f_7c00) == null); // stllr (LOR)
    const ldxp = decode(0xc87f_0441).?; // ldxp x1, x1, [x2]
    try std.testing.expect(ldxp.kind == .ldxp and ldxp.size == 3 and ldxp.t == 1 and ldxp.t2 == 1 and ldxp.n == 2);
    try std.testing.expect(decode(0x887f_8441).?.size == 2); // ldaxp w1, w1, [x2]
    try std.testing.expect(decode(0xc861_0441) == null); // ldxp with Rs != 31
    const stxpw = decode(0x8823_8441).?; // stlxp w3, w1, w1, [x2]
    try std.testing.expect(stxpw.kind == .stxp and stxpw.size == 2 and stxpw.s == 3);
    const stxpx = decode(0xc823_8441).?; // 128-bit stlxp: UP inline, SMP (`CAP_SHARED`) gated in `enabled`
    try std.testing.expect(stxpx.kind == .stxp and stxpx.size == 3 and stxpx.s == 3);
    const caspw = decode(0x0820_7c42).?; // casp w0, w1, w2, w3, [x2]
    try std.testing.expect(caspw.kind == .casp and caspw.size == 2 and caspw.s == 0 and caspw.t == 2 and caspw.n == 2);
    const caspx = decode(0x4820_7c00).?; // 128-bit casp: UP inline, SMP (`CAP_SHARED`) gated in `enabled`
    try std.testing.expect(caspx.kind == .casp and caspx.size == 3 and caspx.s == 0 and caspx.t == 0 and caspx.n == 0);
    try std.testing.expect(decode(0x0821_7c00) == null); // casp odd Rs
    try std.testing.expect(decode(0x0820_7c01) == null); // casp odd Rt
    try std.testing.expect(decode(0x0820_7800) == null); // casp Rt2 != 31
    try std.testing.expect(decode(0xf8e0_0000).?.kind == .ldop); // ldaddal
    try std.testing.expect(decode(0xf8e0_8000).?.op == .swp); // swpal
    try std.testing.expect(decode(0xf8e0_9000) == null); // o3 = 1, opc = 001 (RCWCLR, ...)
    try std.testing.expect(decode(0xf8bf_c000).?.kind == .ldar); // ldapr x0, [x0]
    try std.testing.expect(decode(0x38bf_c3e1).?.size == 0); // ldaprb w1, [sp]
    try std.testing.expect(decode(0xf8a0_c000) == null); // LDAPR with Rs != 31
    try std.testing.expect(decode(0xf8ff_c000) == null); // R = 1
    try std.testing.expect(decode(0xf83f_c000) == null); // A = 0
    try std.testing.expect(decode(0xfce0_0000) == null); // V = 1
    // LDAPUR/STLUR (FEAT_LRCPC2), llvm-mc -mattr=+v8.4a
    const ldapur = decode(0xd950_0041).?; // ldapur x1, [x2, #-256]
    try std.testing.expect(ldapur.kind == .ldar and ldapur.size == 3 and ldapur.off == -256 and ldapur.ext == .zext and ldapur.rcpc2);
    try std.testing.expect(decode(0x994f_f083).?.off == 255); // ldapur w3, [x4, #255]
    try std.testing.expect(decode(0x1980_0107).?.ext == .sext64); // ldapursb x7, [x8]
    try std.testing.expect(decode(0x59c0_0149).?.ext == .sext32); // ldapursh w9, [x10]
    try std.testing.expect(decode(0x9980_418b).?.ext == .sext64); // ldapursw x11, [x12, #4]
    const stlur = decode(0xd91f_81cd).?; // stlur x13, [x14, #-8]
    try std.testing.expect(stlur.kind == .stlr and stlur.off == -8 and stlur.t == 13 and stlur.n == 14);
    try std.testing.expect(decode(0x1900_33ef).?.n == 31); // stlurb w15, [sp, #3]
    try std.testing.expect(decode(0x99c0_0000) == null); // size 10, opc 11
    try std.testing.expect(decode(0xd980_0000) == null); // size 11, opc 10
    try std.testing.expect(decode(0xd9c0_0000) == null); // size 11, opc 11
    try std.testing.expect(decode(0xd940_0400) == null); // bits 11..10 != 00 (FEAT_LRCPC3)
    try std.testing.expect(decode(0xd960_0000) == null); // bit 21 = 1
    try std.testing.expect(decode(0xdd40_0000) == null); // V = 1 (FEAT_LRCPC3 SIMD&FP)
    try std.testing.expect(decode(0xc8e0_fc00).?.kind == .cas); // casal
    try std.testing.expect(decode(0xc8e0_fc00 & ~@as(u32, 0x7c00)) == null); // Rt2 != 31
}

test "a64 jit atomic: exclusives, ordered, LSE" {
    const before = emitted;
    try kt.kind(.generic, genAtomic, .{ .words = 40 });
    try kt.kind(.generic, genAtomic, .{ .warm_tlb = true, .seed = 2, .words = 40 });
    try kt.kind(.generic, genAtomicLoop, .{ .warm_tlb = true, .seed = 3, .words = 60, .budget = 20_000 });
    try kt.kind(.generic, genAtomic, .{ .rwx_code = true, .warm_tlb = true, .seed = 4, .rounds = 100, .words = 40 });
    if (jc.enabled) try std.testing.expect(emitted > before);
}

test "a64 jit atomic: UP !CAP_SHARED elision vs SMP CAP_SHARED atomics" {
    if (!jc.enabled) return;
    const mach = @import("../machine.zig");
    var m = try mach.Machine.init(std.testing.allocator);
    defer m.deinit();

    const dummy_b = std.mem.zeroInit(kwemu.Block, .{
        .pc = kt.code_va,
        .end_pc = kt.code_va + 4,
        .n = 1,
        .ninsn = 1,
    });
    const at: At = .{ .k = 0, .pc = kt.code_va, .b = &dummy_b, .self_loop = false };

    const hasAtomicPrefix = struct {
        fn check(bytes: []const u8) bool {
            for (bytes) |b| if (b == 0xfe) return true;
            return false;
        }
    }.check;

    const words = [_]u32{
        0xd503_3bbf, // dmb ish
        0xd503_3f9f, // dsb sy
        0xd503_3fdf, // isb
        0xc8df_fe80, // ldar x0, [x20]
        0xc89f_fe81, // stlr x1, [x20]
        0xd950_0282, // ldapur x2, [x20, #-256]
        0xd91f_8283, // stlur x3, [x20, #-8]
        0xc85f_7e84, // ldxr x4, [x20]
        0xc805_fe84, // stlxr w5, x4, [x20]
        0x887f_8686, // ldaxp w6, w1, [x20]
        0x8827_8686, // stlxp w7, w6, w1, [x20]
        0xf8e2_0283, // ldaddal x2, x3, [x20]
        0xf8e2_1283, // ldclral x2, x3, [x20]
        0xf8e2_2283, // ldeoral x2, x3, [x20]
        0xf8e2_3283, // ldsetal x2, x3, [x20]
        0xf8e2_4283, // ldsmaxal x2, x3, [x20]
        0xf8e2_8283, // swpal x2, x3, [x20]
        0xc8e6_fe87, // casal x6, x7, [x20]
        0x08e6_fe88, // caspal w6, w7, w8, w9, [x20]
    };

    const stxpx = decode(0xc823_8441).?;
    const caspx = decode(0x4820_7c00).?;

    // 1) UP mode (`!CAP_SHARED`): ZERO 0xfe atomic opcodes, DMB/DSB/ISB emit 0 bytes, 128-bit inlined.
    var e: Emit = .{ .buf = &m.cpu.priv.jit.buf, .mem32 = false, .shared = false, .nest = 1 };
    try std.testing.expect(enabled(&e, stxpx));
    try std.testing.expect(enabled(&e, caspx));
    for (words) |w| {
        const a = decode(w).?;
        try std.testing.expect(enabled(&e, a));
        e.pos = 0;
        e.nest = 1;
        emit(&e, a, at);
        if (a.kind == .barrier or a.kind == .isb) {
            try std.testing.expectEqual(@as(usize, 0), e.pos);
        } else {
            try std.testing.expect(e.pos > 0);
            try std.testing.expect(!hasAtomicPrefix(e.buf[0..e.pos]));
        }
    }
    // 128-bit STXP and CASP also emit 0 atomic opcodes in UP mode.
    for ([_]A{ stxpx, caspx }) |a| {
        e.pos = 0;
        e.nest = 1;
        emit(&e, a, at);
        try std.testing.expect(e.pos > 0);
        try std.testing.expect(!hasAtomicPrefix(e.buf[0..e.pos]));
    }

    // 2) SMP mode (`CAP_SHARED`): full 0xfe atomic opcodes + fence preserved, 128-bit stays call.
    e.shared = true;
    try std.testing.expect(!enabled(&e, stxpx));
    try std.testing.expect(!enabled(&e, caspx));
    for (words) |w| {
        const a = decode(w).?;
        try std.testing.expect(enabled(&e, a));
        e.pos = 0;
        e.nest = 1;
        emit(&e, a, at);
        if (a.kind == .isb) {
            try std.testing.expectEqual(@as(usize, 0), e.pos);
        } else {
            try std.testing.expect(hasAtomicPrefix(e.buf[0..e.pos]));
        }
    }
}

test "a64 jit atomic: LL/SC loop fusion SMP (1 atomic.rmw) vs UP (plain non-atomic) & exact parity" {
    const mach = @import("../machine.zig");
    const tier = @import("../tier.zig");
    const t = std.testing;
    const svc0 = mach.svc0;

    // 1) Bytecode verification on SMP (`CAP_SHARED`) vs UP (`!CAP_SHARED`) for every fused form!
    if (jc.enabled) {
        const Case = struct {
            name: []const u8,
            words: []const u32,
            smp_atomic_op: u8, // expected 0xfe <subop> in SMP mode
        };
        const cases = [_]Case{
            .{
                .name = "xchg32",
                .words = &.{
                    0x885f_fd01, // 0x10000: ldaxr w1, [x8]
                    0x880a_fd09, // 0x10004: stlxr w10, w9, [x8]
                    0x35ff_ffca, // 0x10008: cbnz  w10, 0x10000
                },
                .smp_atomic_op = 0x47, // i64.atomic.rmw32.xchg_u
            },
            .{
                .name = "add32_imm",
                .words = &.{
                    0x885f_fd01, // ldaxr w1, [x8]
                    0x1100_1c22, // add   w2, w1, #7
                    0x880a_fd02, // stlxr w10, w2, [x8]
                    0x35ff_ffaa, // cbnz  w10, 0x10000
                },
                .smp_atomic_op = 0x24, // i64.atomic.rmw32.add_u
            },
            .{
                .name = "add64_reg_swapped",
                .words = &.{
                    0xc85f_fd01, // ldaxr x1, [x8]
                    0x8b01_0122, // add   x2, x9, x1
                    0xc80a_fd02, // stlxr w10, x2, [x8]
                    0x35ff_ffaa, // cbnz  w10, 0x10000
                },
                .smp_atomic_op = 0x1f, // i64.atomic.rmw.add
            },
            .{
                .name = "sub64_reg",
                .words = &.{
                    0xc85f_fd01, // ldaxr x1, [x8]
                    0xcb09_0022, // sub   x2, x1, x9
                    0xc80a_fd02, // stlxr w10, x2, [x8]
                    0x35ff_ffaa, // cbnz  w10, 0x10000
                },
                .smp_atomic_op = 0x26, // i64.atomic.rmw.sub
            },
            .{
                .name = "and32_reg_inplace",
                .words = &.{
                    0x885f_fd0a, // ldaxr w10, [x8]
                    0x0a09_014a, // and   w10, w10, w9
                    0x880b_fd0a, // stlxr w11, w10, [x8]
                    0x35ff_ffab, // cbnz  w11, 0x10000
                },
                .smp_atomic_op = 0x32, // i64.atomic.rmw32.and_u
            },
            .{
                .name = "orr16_imm",
                .words = &.{
                    0x485f_fd01, // ldaxrh w1, [x8]
                    0x3200_0022, // orr    w2, w1, #1
                    0x480a_fd02, // stlxrh w10, w2, [x8]
                    0x35ff_ffaa, // cbnz   w10, 0x10000
                },
                .smp_atomic_op = 0x38, // i64.atomic.rmw16.or_u
            },
            .{
                .name = "eor8_reg",
                .words = &.{
                    0x085f_fd01, // ldaxrb w1, [x8]
                    0x4a09_0022, // eor    w2, w1, w9
                    0x080a_fd02, // stlxrb w10, w2, [x8]
                    0x35ff_ffaa, // cbnz   w10, 0x10000
                },
                .smp_atomic_op = 0x3e, // i64.atomic.rmw8.xor_u
            },
            .{
                .name = "cas32_cbnz_alias",
                .words = &.{
                    0x885f_fd2a, // ldaxr w10, [x9]
                    0x3500_00aa, // cbnz  w10, +20
                    0x880a_fd28, // stlxr w10, w8, [x9]
                    0x35ff_ffaa, // cbnz  w10, 0x10000
                },
                .smp_atomic_op = 0x4e, // i64.atomic.rmw32.cmpxchg_u
            },
            .{
                .name = "cas32_cmp_imm",
                .words = &.{
                    0x885f_fd01, // ldaxr w1, [x8]
                    0x7100_143f, // cmp   w1, #5
                    0x5400_0081, // b.ne  +16
                    0x880a_fd09, // stlxr w10, w9, [x8]
                    0x35ff_ff8a, // cbnz  w10, 0x10000
                },
                .smp_atomic_op = 0x4e, // i64.atomic.rmw32.cmpxchg_u
            },
            .{
                .name = "cas64_cmp_reg",
                .words = &.{
                    0xc85f_fd01, // ldaxr x1, [x8]
                    0xeb02_003f, // cmp   x1, x2
                    0x5400_0081, // b.ne  +16
                    0xc80a_fd09, // stlxr w10, x9, [x8]
                    0x35ff_ff8a, // cbnz  w10, 0x10000
                },
                .smp_atomic_op = 0x49, // i64.atomic.rmw.cmpxchg
            },
        };

        var m = try mach.Machine.init(t.allocator);
        defer m.deinit();
        const pa = m.frame();
        m.map(0x10000, pa, 2 | 8);

        for (cases) |tc| {
            @memset(std.mem.bytesAsSlice(u32, m.bytes(pa)[0..4096]), svc0);
            @memcpy(m.bytes(pa)[0 .. tc.words.len * 4], std.mem.sliceAsBytes(tc.words));
            m.cpu.flushAll();
            const blk = try m.cpu.lookupIn(tier.Blocks, 0x10000);
            const blk_ops = jit.ops(m.cpu, blk);

            // SMP (`CAP_SHARED`): MUST match and emit EXACTLY 1 `0xfe <smp_atomic_op>`!
            var e_smp: Emit = .{ .buf = &m.cpu.priv.jit.buf, .mem32 = false, .shared = true, .nest = 2 };
            const ms = matchLlscTail(&e_smp, blk, blk_ops) orelse return error.TestUnexpectedResult;
            e_smp.pos = 0;
            emitLlscTail(&e_smp, blk, ms, true);
            var n_atom: usize = 0;
            var saw_expected = false;
            var bi: usize = 0;
            while (bi + 1 < e_smp.pos) : (bi += 1) {
                if (e_smp.buf[bi] == 0xfe) {
                    n_atom += 1;
                    if (e_smp.buf[bi + 1] == tc.smp_atomic_op) saw_expected = true;
                    bi += 1;
                }
            }
            try t.expectEqual(@as(usize, 1), n_atom);
            try t.expect(saw_expected);

            // UP (`!CAP_SHARED`): MUST match and emit ZERO `0xfe` atomic opcodes!
            var e_up: Emit = .{ .buf = &m.cpu.priv.jit.buf, .mem32 = false, .shared = false, .nest = 2 };
            const mu = matchLlscTail(&e_up, blk, blk_ops) orelse return error.TestUnexpectedResult;
            e_up.pos = 0;
            emitLlscTail(&e_up, blk, mu, true);
            for (e_up.buf[0..e_up.pos]) |byte| try t.expect(byte != 0xfe);

            // Runtime UP on shared-memory SMP kernel (`CAP_SHARED | CAP_UP`):
            // MUST match and emit ZERO `0xfe` guest atomic opcodes!
            var e_cap_up: Emit = .{ .buf = &m.cpu.priv.jit.buf, .mem32 = false, .shared = true, .up = true, .nest = 2 };
            const mcu = matchLlscTail(&e_cap_up, blk, blk_ops) orelse return error.TestUnexpectedResult;
            e_cap_up.pos = 0;
            emitLlscTail(&e_cap_up, blk, mcu, true);
            for (e_cap_up.buf[0..e_cap_up.pos]) |byte| try t.expect(byte != 0xfe);
        }

        // Runtime `CAP_UP` also elides cross-CPU `a64.epoch_ptr` loads inside `poll()`
        // while keeping the atomic `irqWord` load for host I/O/timer threads.
        var e_poll_smp: Emit = .{ .buf = &m.cpu.priv.jit.buf, .mem32 = false, .shared = true, .up = false };
        jit.poll(&e_poll_smp);
        const smp_poll_len = e_poll_smp.pos;
        var e_poll_up: Emit = .{ .buf = &m.cpu.priv.jit.buf, .mem32 = false, .shared = true, .up = true };
        jit.poll(&e_poll_up);
        const up_poll_len = e_poll_up.pos;
        var up_irq_only: Emit = .{ .buf = &m.cpu.priv.jit.buf, .mem32 = false, .shared = true, .up = true };
        up_irq_only.irqWord();
        try t.expectEqual(up_irq_only.pos, up_poll_len);
        if (tier.multi_cpu) try t.expect(up_poll_len < smp_poll_len);
    }

    // 2) End-to-end JIT vs Reference parity (including prefix-tail LL/SC, CAS match/mismatch,
    //    exact NZCV, exact Hart.resv monitor state, misaligned & RO faults!).
    const prog = [_]u32{
        // Prefix + RMW ADD W (r_new != r_old, swapped operands) at 0x10000 (block tail!)
        0x5280_00eb, // 0x10000: mov   w11, #7
        0x885f_fd0a, // 0x10004: ldaxr w10, [x8]
        0x0b0a_016c, // 0x10008: add   w12, w11, w10
        0x880d_fd0c, // 0x1000c: stlxr w13, w12, [x8]
        0x35ff_ffad, // 0x10010: cbnz  w13, 0x10004
        // XCHG64 at 0x10014
        0xc85f_fd01, // 0x10014: ldaxr x1, [x8]
        0xc803_fd02, // 0x10018: stlxr w3, x2, [x8]
        0x35ff_ffc3, // 0x1001c: cbnz  w3, 0x10014
        // CAS32 CMP reg (tests BOTH match and mismatch!) at 0x10020
        0x885f_fd04, // 0x10020: ldaxr w4, [x8]
        0x6b05_009f, // 0x10024: cmp   w4, w5
        0x5400_00a1, // 0x10028: b.ne  0x1003c (mismatch -> svc)
        0x8807_fd06, // 0x1002c: stlxr w7, w6, [x8]
        0x35ff_ff87, // 0x10030: cbnz  w7, 0x10020
        0x5280_0020, // 0x10034: mov   w0, #1
        svc0, //        0x10038: svc   #0
        0x5280_0040, // 0x1003c: mov   w0, #2
        svc0, //        0x10040: svc   #0
    };

    const m_jit = try t.allocator.create(mach.Machine);
    defer t.allocator.destroy(m_jit);
    m_jit.* = try mach.Machine.init(t.allocator);
    defer m_jit.deinit();
    const m_ref = try t.allocator.create(mach.Machine);
    defer t.allocator.destroy(m_ref);
    m_ref.* = try mach.Machine.init(t.allocator);
    defer m_ref.deinit();

    for ([_]*mach.Machine{ m_jit, m_ref }) |m| {
        const cpa = m.frame();
        const dpa = m.frame();
        const rpa = m.frame();
        @memcpy(m.bytes(cpa)[0 .. prog.len * 4], std.mem.sliceAsBytes(&prog));
        m.map(0x10000, cpa, 2 | 8); // R | X
        m.map(0x40000, dpa, 2 | 4); // R | W
        m.map(0x50000, rpa, 2); // R only (must fault on STXR!)
    }

    const before_fused = llsc_fused;
    // Case A: CAS match (w5 == low32(x2))
    // Case B: CAS mismatch (w5 != low32(x2)) -> verifies mismatch NZCV + open monitor!
    // Case C: misaligned address -> verifies exact EV_MISALIGNED!
    // Case D: RO page -> verifies exact EV_FAULT!
    const scenarios = [_]struct { addr: u64, init: u64, x2: u64, x5: u64, x6: u64 }{
        .{ .addr = 0x40000, .init = 0x1111_2222_0000_0010, .x2 = 0xabcd_0000_1234_5678, .x5 = 0x1234_5678, .x6 = 0x9999_aaaa },
        .{ .addr = 0x40008, .init = 0xffff_ffff_ffff_fff0, .x2 = 0x0000_0000_8000_0001, .x5 = 0x7fff_ffff, .x6 = 0x5555_6666 },
        .{ .addr = 0x40002, .init = 0, .x2 = 1, .x5 = 1, .x6 = 2 }, // misaligned!
        .{ .addr = 0x50000, .init = 0, .x2 = 1, .x5 = 1, .x6 = 2 }, // RO fault!
    };
    for (scenarios) |sc| {
        for ([_]*mach.Machine{ m_jit, m_ref }) |m| {
            if (sc.addr >= 0x40000 and sc.addr < 0x50000 and (sc.addr & 7) == 0) {
                std.mem.writeInt(u64, m.at(sc.addr)[0..8], sc.init, .little);
            }
            m.regs = std.mem.zeroes(mach.Regs);
            m.regs.pc = 0x10000;
            m.regs.x[8] = sc.addr;
            m.regs.x[2] = sc.x2;
            m.regs.x[5] = sc.x5;
            m.regs.x[6] = sc.x6;
            m.cpu.priv.hart.resv = core.no_resv;
            m.cpu.icount = 0;
        }
        const ej = m_jit.run(10_000);
        const er = m_ref.runRef(10_000);
        try t.expectEqual(er, ej);
        try t.expectEqual(m_ref.regs.pc, m_jit.regs.pc);
        try t.expectEqual(m_ref.regs.nzcv, m_jit.regs.nzcv);
        try t.expectEqual(m_ref.cpu.icount, m_jit.cpu.icount);
        try t.expectEqual(m_ref.cpu.priv.hart.resv, m_jit.cpu.priv.hart.resv);
        if (m_ref.cpu.priv.hart.resv != core.no_resv) {
            try t.expectEqual(m_ref.cpu.priv.hart.resv_val, m_jit.cpu.priv.hart.resv_val);
            try t.expectEqual(m_ref.cpu.priv.a64.excl_size, m_jit.cpu.priv.a64.excl_size);
        }
        for (0..16) |r| try t.expectEqual(m_ref.regs.x[r], m_jit.regs.x[r]);
        if (sc.addr >= 0x40000 and sc.addr < 0x50000 and (sc.addr & 7) == 0) {
            try t.expectEqual(
                std.mem.readInt(u64, m_ref.at(sc.addr)[0..8], .little),
                std.mem.readInt(u64, m_jit.at(sc.addr)[0..8], .little),
            );
        }
    }
    if (jc.enabled) try t.expect(llsc_fused > before_fused);
}
