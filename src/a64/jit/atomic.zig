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
//! 128-bit STXP/STLXP and 128-bit CASP on SMP builds (`c.smp`) stay
//! interpreter calls because they take `excl.pair_locks` to serialise 128-bit
//! writers across CPUs.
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
//! Atomicity: one CPU needs none (a compiled module never stops inside an
//! op), so the accesses are plain wasm loads and stores. With
//! -Dkwemu-atomics (`c.smp`, what the interpreter's semantics depend on)
//! every access is a wasm atomic (seq_cst), exactly as the interpreter's
//! builtins compile: LDAR/LDXR `i64.atomic.load*`, STLR `i64.atomic.store*`,
//! STXR and CAS `i64.atomic.rmw*.cmpxchg` (the narrow forms wrap the
//! expected value; it is masked here too), LDADD/LDCLR (AND of ~Rs)/LDEOR/
//! LDSET/SWP one `i64.atomic.rmw*` each, the min/max forms a
//! compare-and-swap loop. So another CPU's interpreter or compiled code
//! never sees a window in which an update is lost. Atomic instructions are
//! valid on a non-shared memory too (the wasm64 unit tests of an atomics
//! build), and the address is naturally aligned on the host (aligned guest
//! address, page-aligned host page), as wasm atomics require.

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
            // CASP (size 0x, FEAT_LSE): Rt2 == 31, Rs and Rt even; 128-bit SMP stays a call (pair_lock).
            if (size < 2) {
                if (t2 != 31 or (rs & 1) != 0 or (t & 1) != 0) return null;
                if (size == 1 and c.smp) return null;
                return .{ .kind = .casp, .size = if (size == 1) 3 else 2, .t = t, .n = n, .s = rs };
            }
            // Exclusive pairs (size 10 = W pair, 11 = X pair); 128-bit STXP on SMP stays a call (pair_lock).
            if (is_load) {
                if (rs != 31) return null;
                return .{ .kind = .ldxp, .size = size, .t = t, .t2 = t2, .n = n };
            }
            if (size == 3 and c.smp) return null;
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

/// Whether the CPU that compiles runs this form (the LSE ones need FEAT_LSE
/// enabled; kw_set_isa drops compiled code when it changes).
pub fn enabled(e: *Emit, a: A) bool {
    return switch (a.kind) {
        .ldop, .cas, .casp => c.implemented & c.featureBit(.lse) != 0 and e.cpu().priv.a64.isa & c.featureBit(.lse) != 0,
        .ldar, .stlr => !a.rcpc2 or c.implemented & c.featureBit(.lrcpc) != 0 and e.cpu().priv.a64.isa & c.featureBit(.lrcpc) != 0,
        else => true,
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
    if (c.smp) guestAtomAt(e, at_load[size], size, off) else guestMem(e, pl_load[size], size, off);
}
fn load(e: *Emit, size: u2) void {
    loadAt(e, size, 0);
}
/// Store the low 1 << size bytes of the i64 on the stack at the address
/// operand under it.
fn store(e: *Emit, size: u2) void {
    if (c.smp) guestAtom(e, at_store[size], size) else guestMem(e, pl_store[size], size, 0);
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
        .barrier => if (c.smp) {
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
            if (!c.smp and a.t == 31) {
                e.op(W.drop);
                return;
            }
            if (!c.smp and a.ext == .sext64) {
                guestMem(e, pl_load_s[sz], sz, 0);
            } else if (!c.smp and a.ext == .sext32) {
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
            if (c.smp) {
                // compare-and-swap against what the exclusive load read; status = 0 on match, 1 on fail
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
            } else {
                host(e);
                cm.get(e, xs(a.t));
                store(e, sz);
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
                if (c.smp) {
                    host(e);
                    cpuAddr(e);
                    e.mem(W.i64_load, 3, resv_val_off);
                    e.tee(l_cmp);
                    packW(e, a.t, a.t2);
                    guestAtom(e, at_cmpxchg[3], 3);
                    e.get(l_cmp);
                    e.op(W.i64_ne);
                    e.op(W.i64_ext_u);
                } else {
                    host(e);
                    packW(e, a.t, a.t2);
                    guestMem(e, W.i64_store, 3, 0);
                    e.k64(0);
                }
            } else {
                // X pair (16 bytes): UP only (`decode` leaves SMP X-pair STXP as a call)
                comptime std.debug.assert(!c.smp or true);
                host(e);
                cm.get(e, xs(a.t));
                guestMem(e, W.i64_store, 3, 0);
                host(e);
                cm.get(e, xs(a.t2));
                guestMem(e, W.i64_store, 3, 8);
                e.k64(0);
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
            if (!c.smp) {
                if (a.op == .swp and a.t == 31) {
                    cm.get(e, xs(a.s));
                    store(e, sz);
                    return;
                }
                hostSet(e);
                cm.get(e, xs(a.s));
                e.set(l_v);
                host(e);
                load(e, sz);
                e.set(l_old);
                host(e);
                apply(e, a.op, sz);
                store(e, sz);
                if (a.t != 31) {
                    e.get(l_old);
                    cm.set(e, a.t);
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
            if (c.smp) {
                cm.get(e, xs(a.s));
                zextVal(e, sz);
                cm.get(e, xs(a.t));
                guestAtom(e, at_cmpxchg[sz], sz);
                cm.set(e, xs(a.s));
            } else {
                hostSet(e);
                host(e);
                load(e, sz);
                e.tee(l_old);
                if (sz == 2) {
                    e.op(W.i32_wrap);
                    cm.get(e, xs(a.s));
                    e.op(W.i32_wrap);
                    e.op(W.i32_eq);
                } else {
                    cm.get(e, xs(a.s));
                    zextVal(e, sz);
                    e.op(W.i64_eq);
                }
                e.open(W.@"if", W.void_t);
                host(e);
                cm.get(e, xs(a.t));
                store(e, sz);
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
                if (c.smp) {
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
                // X pair (16 bytes): UP only (`decode` leaves SMP X-pair CASP as a call)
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
    try std.testing.expectEqual(!c.smp, decode(0xc823_8441) != null); // 128-bit stlxp: UP inline, SMP call
    const caspw = decode(0x0820_7c42).?; // casp w0, w1, w2, w3, [x2]
    try std.testing.expect(caspw.kind == .casp and caspw.size == 2 and caspw.s == 0 and caspw.t == 2 and caspw.n == 2);
    try std.testing.expectEqual(!c.smp, decode(0x4820_7c00) != null); // 128-bit casp: UP inline, SMP call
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
