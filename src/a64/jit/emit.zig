// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//! The A64 JIT: the ISA hooks of the ISA-neutral core (src/emu/jitcore.zig:
//! slot pool, compile policy, module skeleton, regions; this file is its
//! hook namespace `I`, `C = jc.Jit(@This())`) and the dispatch to the op
//! families, one file each so that the JIT streams own disjoint files
//! (a64/jit.md):
//!
//!   alu.zig     moves, ALU immediate and register, logical, CSEL, CCMP,
//!               ADC, and the NZCV model (lazy flags) the others consume
//!   bits.zig    bitfield, extract, variable shifts, multiply, divide,
//!               1-source
//!   mem.zig     every load and store (data-TLB fast path, pairs, Q)
//!   branch.zig  side exits, terminators, followed branches, and the
//!               region hooks (targets, member transfers, self-loops)
//!
//! Each family file declares `kinds` (the op kinds it owns; the comptime
//! check below gives every kind exactly one owner) and implements
//!   supported(o: Op) bool          translated (else handed back before it)
//!   usage(o: Op) Use               slots and flags it reads and writes
//!   emit(e: *Emit, o: Op, at: At)  its code (only called when supported)
//!   Ext                            its part of the module's emission state
//!                                  (e.x.<family>), default-initialised
//!   beginMember(e, o: []const Op)  a block's or member's code starts
//!   sync(e: *Emit)                 before a branch out of straight-line
//!                                  code (jitcore.zig, `I.sync`)
//! `generic` ops (FP, AdvSIMD, system, exclusives, LSE, crypto: what the
//! tier runs through the reference interpreter) become calls of
//! `opexec.jitGeneric` (`opexec.jitFp` for the FP and AdvSIMD arithmetic
//! groups) through the kernel's function table, where the host
//! offers it (jitcore.zig, cap_table; else they are handed back): `generic`
//! below; the frequent ones are translated inline (generic.zig). common.zig
//! has the locals, slot access and Use helpers.

const std = @import("std");
const builtin = @import("builtin");
const O = @import("../ops.zig");
const state = @import("../state.zig");
const kwemu = @import("../../emu/kwemu.zig");
const jc = @import("../../emu/jitcore.zig");
const tier = @import("../tier.zig");
const cm = @import("common.zig");
const c = @import("../common.zig");
const opexec = @import("../opexec.zig");
const gen = @import("generic.zig");
const vec = @import("vec.zig");
const atomic = @import("atomic.zig");
const crc = @import("crc.zig");
const locals_mod = @import("locals.zig");
const ir_mod = @import("ir.zig");
const ir_wire = @import("ir_wire.zig");
const lower = @import("lower.zig");
const intrinsic = @import("intrinsic.zig");
const Cpu = kwemu.Cpu;
const Block = kwemu.Block;
const H = O.H;
const W = jc.W;

pub const alu = @import("alu.zig");
pub const bits = @import("bits.zig");
pub const mem = @import("mem.zig");
pub const branch = @import("branch.zig");

pub const Op = O.Op;
/// The core instantiated for A64: `C.ready`, `C.noteExit`, ... (tier.zig).
pub const C = jc.Jit(@This());
pub const Emit = C.Emit;

/// What translated ops read and write: X0..X30 and SP (bits 0..31 of
/// read/write), V0..V31 (both halves; vread/vwrite), TPIDR_EL0, NZCV. A
/// module's prologue loads the union of what its members read or write
/// (every written slot too: a hand-back writes all of them back), its
/// epilogue stores what they write. common.zig `rd`/`wr` give the bits of
/// any slot.
pub const Use = struct {
    read: u32 = 0,
    write: u32 = 0,
    vread: u32 = 0,
    vwrite: u32 = 0,
    tpidr_read: bool = false,
    tpidr_write: bool = false,
    flags_read: bool = false,
    flags_write: bool = false,

    pub fn add(u: *Use, x: Use) void {
        u.read |= x.read;
        u.write |= x.write;
        u.vread |= x.vread;
        u.vwrite |= x.vwrite;
        u.tpidr_read = u.tpidr_read or x.tpidr_read;
        u.tpidr_write = u.tpidr_write or x.tpidr_write;
        u.flags_read = u.flags_read or x.flags_read;
        u.flags_write = u.flags_write or x.flags_write;
    }
    /// u and x together.
    pub fn with(u: Use, x: Use) Use {
        var r = u;
        r.add(x);
        return r;
    }
};

/// Where an op is: its index k in block b (k instructions of b retired
/// before it), its pc, and whether b is emitted as a self-loop (its
/// terminator branches to b.pc and continues the module's `loop`, or in a
/// region the member's own `loop`; a block compiled whole).
pub const At = struct {
    k: usize,
    pc: u64,
    b: *const Block,
    self_loop: bool,
};

/// The module's A64 emission state (`Emit.x`): one part per family.
/// Under `comptime jc.ir_only`, all Wasm-only planner/local/family fields are
/// zero-sized (`void`), leaving only `ir: ir_mod.IrBuf`.
pub const EmitExt = struct {
    /// Position of the padded local count of the i64 group (`locals`; with
    /// SIMD the v128, i32 and second i64 groups' counts follow at + 6, + 12
    /// and + 18),
    /// patched once the code is emitted.
    locals_at: if (jc.ir_only) void else usize = if (jc.ir_only) {} else 0,
    /// A `generic` call ran last: regs in memory are current and the
    /// register locals are not; the next op of a family (and every exit,
    /// through `sync`) loads them first, so a run of generic ops spills and
    /// reloads once.
    stale: if (jc.ir_only) void else bool = if (jc.ir_only) {} else false,
    member: if (jc.ir_only) void else []const Op = if (jc.ir_only) {} else &.{},
    scalar_end: if (jc.ir_only) void else usize = if (jc.ir_only) {} else 0,
    /// FP level of the module (`fpBegin`): 0 each op guarded, 1 FPCR
    /// default and FPSR.IXC set, 2 also IOC, DZC, OFC, UFC set, 3 opt-in
    /// `cap_fast_fp` (FPCR default, relaxed FPSR/NaN: bare native Wasm FP).
    fp_level: if (jc.ir_only) void else u8 = if (jc.ir_only) {} else 0,
    /// True if any member has a checkable vector FP op (`vec.fpCheckable`):
    /// controls whether `l_fpk`, `l_seg` and `l_segx` are allocated.
    fp_has_vec: if (jc.ir_only) void else bool = if (jc.ir_only) {} else false,
    /// The current member starts with the check of `fp_level` (`fpEntry`):
    /// its FP ops may assume it.
    fp_checked: if (jc.ir_only) void else bool = if (jc.ir_only) {} else false,
    /// ... and an FP op whose result fails its check calls the interpreter
    /// (jitcore.zig `fpHandBack` marked the block) instead of handing back.
    fp_calls: if (jc.ir_only) void else bool = if (jc.ir_only) {} else false,
    /// True if compiling a single-block self-loop module (`beginModule`).
    is_self_loop: if (jc.ir_only) void else bool = if (jc.ir_only) {} else false,
    /// Block currently being compiled (single-block module; set by `beginModule`).
    cur_block: if (jc.ir_only) void else ?*const Block = if (jc.ir_only) {} else null,
    /// Single-block IR pre-plan cached in `e.x.ir` by `locals()` for `emitBody()`.
    ir_cached: if (jc.ir_only) void else bool = if (jc.ir_only) {} else false,
    ir_cached_first_write: if (jc.ir_only) void else u16 = if (jc.ir_only) {} else ir_mod.no_val,
    ir_cached_ops_len: if (jc.ir_only) void else u16 = if (jc.ir_only) {} else 0,
    /// Current v2 cluster index being declared by `locals()` (incremented per cluster).
    v2_cluster: if (jc.ir_only) void else u8 = if (jc.ir_only) {} else 0,
    /// Bitmask of V0..V31 stored as unboxed native `f64` locals instead of `v128`
    /// (`computeScalarRegs`: only touched by scalar double ops / LDR D / STR D).
    d_only: if (jc.ir_only) void else u32 = if (jc.ir_only) {} else 0,
    /// Bitmask of V0..V31 stored as unboxed native `f32` locals instead of `v128`
    /// (`computeScalarRegs`: strictly disjoint from `d_only`).
    s_only: if (jc.ir_only) void else u32 = if (jc.ir_only) {} else 0,
    /// Bitmask of `d_only | s_only` registers already written in the current member prefix
    /// (merged into `cm.l_dw` at exits/member-transfers/back-edges/spills via `syncDw`).
    dw_written: if (jc.ir_only) void else u32 = if (jc.ir_only) {} else 0,
    /// Write-only registers omitted from the prologue of an acyclic single-member
    /// function; restored strictly inside cold `handBack` branches when unwritten.
    wo_cold: if (jc.ir_only) void else EntryKills = if (jc.ir_only) {} else .{},
    lm: if (jc.ir_only) void else locals_mod.LocalMap = if (jc.ir_only) {} else .{},
    ir: ir_mod.IrBuf = .{},
    ro: if (jc.ir_only) void else alu.RoPlan = if (jc.ir_only) {} else .{},
    alu: if (jc.ir_only) void else alu.Ext = if (jc.ir_only) {} else .{},
    alu_rg: if (jc.ir_only) void else alu.RgExt = if (jc.ir_only) {} else .{},
    bits: if (jc.ir_only) void else bits.Ext = if (jc.ir_only) {} else .{},
    mem: if (jc.ir_only) void else mem.Ext = if (jc.ir_only) {} else .{},
    branch: if (jc.ir_only) void else branch.Ext = if (jc.ir_only) {} else .{},
    vec: if (jc.ir_only) void else vec.Ext = if (jc.ir_only) {} else .{},
};

pub const Family = enum { alu, bits, mem, branch, none };

/// The family that owns op kind h (`none`: generic, never translated).
pub fn family(h: H) Family {
    return owner[@intFromEnum(h)];
}

const owner: [@typeInfo(H).@"enum".fields.len]Family = blk: {
    var t: [@typeInfo(H).@"enum".fields.len]Family = @splat(.none);
    var seen: [t.len]bool = @splat(false);
    for (.{ .{ Family.alu, alu.kinds }, .{ Family.bits, bits.kinds }, .{ Family.mem, mem.kinds }, .{ Family.branch, branch.kinds } }) |fk| {
        for (fk[1]) |h| {
            const i = @intFromEnum(h);
            if (seen[i]) @compileError("op kind in two JIT families: " ++ @tagName(h));
            seen[i] = true;
            t[i] = fk[0];
        }
    }
    for (@typeInfo(H).@"enum".fields, 0..) |f, i| {
        if (!seen[i] and !std.mem.eql(u8, f.name, "generic")) @compileError("op kind without a JIT family: " ++ f.name);
    }
    break :blk t;
};

pub fn supported(o: Op) bool {
    return switch (family(o.h)) {
        .alu => alu.supported(o),
        .bits => bits.supported(o),
        .mem => mem.supported(o),
        .branch => branch.supported(o),
        .none => jc.table_ok or gen.decode(o.aux()) != null or atomic.decode(o.aux()) != null or (!jc.ir_only and xzrLoad(o) != null) or vec.decode(o.aux()) != null or crc.decode(o.aux()) != null,
    };
}

/// Whether `o` accesses guest memory (scalar/vector load/store or atomic
/// RMW/CAS). Used by `tier.handleJitHandBack` to avoid false `hwMmuHandBack`
/// downgrades on exact-FP or non-memory partial hand-backs.
pub fn touchesMem(o: Op) bool {
    return switch (family(o.h)) {
        .mem => true,
        .none => if (atomic.decode(o.aux())) |a|
            atomic.touchesMem(a)
        else if (xzrLoad(o) != null)
            true
        else if (vec.decode(o.aux())) |v|
            vec.isMem(v)
        else
            false,
        else => false,
    };
}

pub fn usage(o: Op) Use {
    if (comptime jc.ir_only) unreachable;
    return switch (family(o.h)) {
        .alu => alu.usage(o),
        .bits => bits.usage(o),
        .mem => mem.usage(o),
        .branch => branch.usage(o),
        // A call spills and reloads what the module holds (`generic`).
        .none => if (gen.decode(o.aux())) |f| gen.usage(f) else if (atomic.decode(o.aux())) |a| atomic.usage(a) else if (xzrLoad(o)) |l| mem.usage(l) else if (vec.decode(o.aux())) |v| vec.usage(v) else if (crc.decode(o.aux())) |x| crc.usage(x) else .{},
    };
}

pub const PhaseFn = *const fn (*anyopaque) void;

/// Execute a sequence of compiler pass phases through an indirect slice so
/// neither LLVM nor Binaryen (`wasm-opt -O3` one-caller inlining) merges
/// distinct pass live ranges or giant opcode-family handlers into one Wasm
/// function.
pub noinline fn runPhases(fns: []const PhaseFn, ctx: *anyopaque) void {
    for (fns) |f| f(ctx);
}

const FamilyEmitFn = *const fn (*Emit, Op, At) void;

fn emitOpAlu(e: *Emit, o: Op, at: At) void {
    alu.emit(e, o, at);
}

fn emitOpBits(e: *Emit, o: Op, at: At) void {
    bits.emit(e, o, at);
}

fn emitOpMem(e: *Emit, o: Op, at: At) void {
    if (!alu.emitRoVFold(e, o, at.k)) mem.emit(e, o, at);
}

fn emitOpBranch(e: *Emit, o: Op, at: At) void {
    branch.emit(e, o, at);
}

const NoneKind = enum(u8) {
    fast,
    atomic,
    xzr_load,
    vec,
    crc,
    fallback,
};

const NoneCtx = struct {
    e: *Emit,
    o: Op,
    at: At,
    fast: gen.Fast = undefined,
    aa: atomic.A = undefined,
    zl: Op = undefined,
    vv: vec.V = undefined,
    cc: crc.Crc = undefined,
};

fn emitNoneFast(ctx: *const NoneCtx) void {
    const e = ctx.e;
    const f = ctx.fast;
    const at = ctx.at;
    // Single-block SVC #0 at end of member: omit redundant `br 0` right before `$exit`'s `end`.
    if (f.kind == .svc and e.rg == null and !at.self_loop and !e.fp_tramp and at.k + 1 == e.x.member.len) {
        e.exit(at.pc +% 4, jc.code_syscall);
    } else {
        gen.emit(e, f, at);
    }
}

fn emitNoneAtomic(ctx: *const NoneCtx) void {
    atomic.emit(ctx.e, ctx.aa, ctx.at);
}

fn emitNoneXzrLoad(ctx: *const NoneCtx) void {
    mem.emit(ctx.e, ctx.zl, ctx.at);
}

fn emitNoneVec(ctx: *const NoneCtx) void {
    vec.emit(ctx.e, ctx.vv, ctx.at);
}

fn emitNoneCrc(ctx: *const NoneCtx) void {
    crc.emit(ctx.e, ctx.cc, ctx.at);
}

fn emitNoneFallback(ctx: *const NoneCtx) void {
    if (ctx.e.table) generic(ctx.e, ctx.o, ctx.at) else ctx.e.handBack(ctx.at.k, ctx.at.pc);
}

const none_emit_table = [_]*const fn (*const NoneCtx) void{
    &emitNoneFast,
    &emitNoneAtomic,
    &emitNoneXzrLoad,
    &emitNoneVec,
    &emitNoneCrc,
    &emitNoneFallback,
};

fn emitOpNone(e: *Emit, o: Op, at: At) void {
    var ctx: NoneCtx = .{ .e = e, .o = o, .at = at };
    var kind: NoneKind = .fallback;
    var need_reload = false;
    var skip_flush = false;

    if (gen.decode(o.aux())) |f| {
        ctx.fast = f;
        kind = .fast;
        need_reload = true;
    } else if (atomic.decode(o.aux())) |a| {
        if (atomic.enabled(e, a)) {
            ctx.aa = a;
            kind = .atomic;
            need_reload = true;
        }
    } else if (xzrLoad(o)) |l| {
        ctx.zl = l;
        kind = .xzr_load;
        need_reload = true;
    } else if (vec.decode(o.aux())) |v| {
        if (vec.enabled(e, v)) {
            ctx.vv = v;
            kind = .vec;
            need_reload = true;
            skip_flush = vec.consumes(e, v);
        }
    } else if (crc.decode(o.aux())) |x| {
        if (crc.enabled(e, x)) {
            ctx.cc = x;
            kind = .crc;
            need_reload = true;
        }
    }

    // A pending AESE/AESD is consumed by its AESMC/AESIMC, else written now.
    if (!skip_flush) vec.flush(e);
    if (e.x.stale and need_reload) {
        reload(e);
        e.x.stale = false;
    }
    if (e.x.fp_checked and !e.x.stale) vec.segBefore(e, at);
    defer vec.segAfter(e, at);
    none_emit_table[@intFromEnum(kind)](&ctx);
}

const family_emit_table: [@typeInfo(Family).@"enum".fields.len]FamilyEmitFn = blk: {
    var t: [@typeInfo(Family).@"enum".fields.len]FamilyEmitFn = undefined;
    t[@intFromEnum(Family.alu)] = &emitOpAlu;
    t[@intFromEnum(Family.bits)] = &emitOpBits;
    t[@intFromEnum(Family.mem)] = &emitOpMem;
    t[@intFromEnum(Family.branch)] = &emitOpBranch;
    t[@intFromEnum(Family.none)] = &emitOpNone;
    break :blk t;
};

pub fn emitOp(e: *Emit, o: Op, k: usize, pc: u64, b: *const Block, self_loop: bool) void {
    if (comptime jc.ir_only) unreachable;
    const at: At = .{ .k = k, .pc = pc, .b = b, .self_loop = self_loop };
    const fam = family(o.h);
    if (fam != .none) {
        vec.flush(e);
        if (e.x.stale) {
            reload(e);
            e.x.stale = false;
        }
        if (e.x.fp_checked and !e.x.stale) vec.segBefore(e, at);
        defer vec.segAfter(e, at);
        family_emit_table[@intFromEnum(fam)](e, o, at);
    } else {
        family_emit_table[@intFromEnum(Family.none)](e, o, at);
    }
    const scalar_mask = e.x.d_only | e.x.s_only;
    if (scalar_mask != 0) {
        const uw = usage(o).vwrite & scalar_mask;
        if (uw != 0) e.x.dw_written |= uw;
    }
}

/// A load into XZR (`generic` in the tier, ops.xzrLoad) as its load kind,
/// whose write to XZR mem.zig drops.
pub fn xzrLoadOp(o: Op) ?Op {
    return xzrLoad(o);
}

fn xzrLoad(o: Op) ?Op {
    const l = O.xzrLoad(@truncate(o.aux()), o.imm) orelse return null;
    return if (mem.supported(l)) l else null;
}

/// A `generic` op: the reference interpreter runs it (`opexec.jitGeneric`,
/// or `opexec.jitFp` for the FP and AdvSIMD arithmetic groups, called
/// through env.table). It may read and write any register, so the
/// module's registers are written back before the call (the ones it
/// writes; NZCV synced first) and loaded again after it (all it holds),
/// and NZCV is exact afterwards. The call returns 0: retired, go on; 1: not
/// executed (a fault, a trap, MRS CNTVCT_EL0): hand it back, the
/// interpreter runs it again and raises what it raises; 2: retired, and
/// the block must end after it (it stored into decoded code, IC IVAU):
/// leave as a side exit to the next instruction. Words the reference always
/// traps on (BRK, HVC and the rest of exception generation but SVC, which
/// generic.zig translates; UDF and unallocated space) are handed back
/// without the call.
fn generic(e: *Emit, o: Op, at: At) void {
    if (comptime jc.ir_only) unreachable;
    std.debug.assert(!e.x.vec.seg.on); // (`vec.segClass`: a segment runs no op that cannot be run again)
    if (alwaysTraps(o.aux())) return e.handBack(at.k, at.pc);
    const u = e.use.?.*;
    if (!e.x.stale) spill(e, u);
    e.get(jc.l_x);
    e.get(jc.l_cpu);
    e.k64(o.aux());
    e.emitPc(at.pc);
    // FP and AdvSIMD arithmetic: straight into their group file (jitFp)
    const g = @import("../decode.zig").route(@truncate(o.aux()));
    e.callTable(if (g == .fp or g == .simd_arith) @intFromPtr(&opexec.jitFp) else @intFromPtr(&opexec.jitGeneric));
    e.x.stale = true;
    alu.exactNow(e);
    e.tee(cm.l_t);
    e.op(W.i64_eqz);
    e.op(W.i32_eqz);
    e.hintUnlikely();
    e.open(W.@"if", W.void_t);
    e.get(cm.l_t);
    e.k64(1);
    e.op(W.i64_eq);
    e.open(W.@"if", W.void_t);
    e.handBack(at.k, at.pc); // sync reloads on the way out
    e.close();
    e.forgetChecks();
    if (e.rg) |rg| e.regionSide(rg, at.pc +% 4, at.k, at.b) else {
        e.exit(at.pc +% 4, jc.code_side + at.k);
        e.brExit();
    }
    e.close();
}

/// The reference raises KW_EV_ILLEGAL or KW_EV_BREAKPOINT for `raw` under
/// any state (branch.exception, decode.route).
fn alwaysTraps(raw: u32) bool {
    return raw & 0xff00_0000 == 0xd400_0000 or @import("../decode.zig").route(raw) == .unallocated;
}

/// Write back what the module's code wrote (lazy NZCV first).
fn spill(e: *Emit, u: Use) void {
    e.site = 4;
    syncDw(e);
    alu.sync(e);
    for (0..32) |s| {
        if (u.write & (@as(u32, 1) << @intCast(s)) != 0) store(e, W.i64_store, 3, @intCast(s), cm.local(@intCast(s)));
    }
    for (0..32) |n| {
        if (u.vwrite & (@as(u32, 1) << @intCast(n)) != 0) cm.storeV(e, @intCast(n));
    }
    if (e.simd and (u.vwrite & (e.x.d_only | e.x.s_only)) != 0) {
        e.k32(0);
        e.set(cm.l_dw);
    }
    e.x.dw_written = 0;
    if (u.tpidr_write) store(e, W.i64_store, 3, O.tpidr_slot, cm.local(O.tpidr_slot));
    if (u.flags_write) store(e, W.i64_store32, 2, O.nzcv_slot, cm.l_nzcv);
}

/// Load every register local of the module again (after `generic`).
fn reload(e: *Emit) void {
    const u = e.use.?.*;
    loadRegs(e, u, .{});
}

pub fn reloadIfStale(e: *Emit) void {
    if (!e.x.stale) return;
    reload(e);
    e.x.stale = false;
}

noinline fn emitLlscBody(
    e: *Emit,
    b: *const Block,
    body_ops: []const Op,
    self_loop: bool,
    full: bool,
    first_m: atomic.LlscMatch,
) void {
    if (comptime jc.ir_only) unreachable;
    alu.emitRoGuards(e, b);
    var patched: [64]Op = undefined;
    const eff_ops = alu.applyRoFolds(&e.x.ro, body_ops, &patched, false);
    var pcs: [64]u64 = undefined;
    var cur_pc = b.pc;
    for (body_ops, 0..) |op, idx| {
        pcs[idx] = cur_pc;
        cur_pc = O.nextPc(op, cur_pc);
    }
    const end_pc = cur_pc;
    var cursor: usize = 0;
    var next_m: ?atomic.LlscMatch = first_m;
    while (next_m) |m| {
        if (m.k_start > cursor) {
            for (cursor..m.k_start) |idx| {
                emitOp(e, eff_ops[idx], idx, pcs[idx], b, false);
            }
            vec.flush(e);
            reloadIfStale(e);
            alu.sync(e);
        }
        e.x.alu.loop_lazy_active = false;
        alu.exactNow(e);
        atomic.emitLlscTail(e, b, m, self_loop and m.is_term);
        cursor = @as(usize, m.k_end) + 1;
        if (m.is_term) return;
        next_m = atomic.findNextLlsc(e, b, body_ops, cursor);
    }
    if (cursor < body_ops.len) {
        for (cursor..body_ops.len) |idx| {
            emitOp(e, eff_ops[idx], idx, pcs[idx], b, self_loop);
        }
    }
    if (!full) {
        e.handBack(body_ops.len, end_pc);
    } else if (body_ops.len == 0 or family(body_ops[body_ops.len - 1].h) != .branch) {
        syncDw(e);
    }
}

/// Find the earliest guest op index in `ir` that cannot be encoded in `KWIR` v1
/// (`legacy_op`, or `mem_load`/`mem_store` when `!allow_mem`).
fn firstUnsupportedIrOp(ir: *const ir_mod.IrBuf, allow_mem: bool) ?usize {
    var best: ?usize = null;
    for (ir.insts[0..ir.len]) |inst| {
        if (inst.fl.dead or inst.op == .nop) continue;
        const is_mem_op = inst.op == .mem_load or inst.op == .mem_store or
            inst.op == .mem_load_v or inst.op == .mem_store_v or
            inst.op == .atomic_load or inst.op == .atomic_store or
            inst.op == .atomic_rmw or inst.op == .atomic_cas;
        const bad = inst.op == .legacy_op or (!allow_mem and is_mem_op);
        if (bad) {
            const k: usize = inst.aux;
            if (best == null or k < best.?) best = k;
        }
    }
    return best;
}

/// Compute X0..X30/SP read & write bitmasks directly from an optimized `IrBuf`,
/// avoiding `blockUse` / per-family `usage` dispatch in `KWIR` wire mode.
fn irRegMasks(ir: *const ir_mod.IrBuf) struct { read: u32, write: u32 } {
    var read_mask: u32 = 0;
    var write_mask: u32 = 0;
    for (ir.insts[0..ir.len]) |inst| {
        if (inst.fl.dead or inst.op == .nop) continue;
        if (inst.op == .get_x and inst.aux < 32) {
            read_mask |= @as(u32, 1) << @intCast(inst.aux);
        } else if (inst.op == .set_x and inst.aux < 32) {
            write_mask |= @as(u32, 1) << @intCast(inst.aux);
        }
    }
    return .{ .read = read_mask, .write = write_mask };
}

/// Phase 2 direct `KWIR` v1 emission hook for single-block members (ALU, bits,
/// flags, branches, `self_loop`, partial hand-back, and `hw_mmu` scalar memory).
/// Returns encoded wire length when the block can be compiled directly via
/// Cranelift without touching Wasm; returns `error.Overflow` when `IrBuf` or
/// `e.buf` overflows so `install()` retries with a shorter prefix instead of
/// permanently blacklisting the block, or `error.Unsupported` if op 0 itself
/// cannot be encoded.
pub noinline fn tryEmitIrWire(
    e: *Emit,
    cpu: *Cpu,
    b: *const Block,
    body_ops: []const Op,
    full: bool,
    self_loop: bool,
) jc.Error!usize {
    if (body_ops.len == 0) return error.Unsupported;
    if (self_loop and tier.multi_cpu and !e.up) return error.Unsupported;

    const all = ops(cpu, b);
    var cur_ops = body_ops;
    var cur_full = full;
    var cur_self_loop = self_loop;
    const hw_perm_off: u32 = @intCast(@offsetOf(Cpu, "priv") + @offsetOf(@FieldType(Cpu, "priv"), "hw_perm_base"));
    const allow_mem = true;

    // Try lifting full block first; if a mid-block `legacy_op` (e.g. SVC/FP/SIMD)
    // is encountered at op `k > 0`, truncate to prefix `body_ops[0..k]` with
    // `flag_partial_handback` so ops `0..k-1` still run natively with ZERO Wasm!
    var attempt: u8 = 0;
    while (attempt < 2) : (attempt += 1) {
        if (!lower.buildIrForWire(e, b, cur_ops, cur_self_loop, cur_full)) {
            return if (e.x.ir.overflow) error.Overflow else error.Unsupported;
        }

        const end_pc_off_u64 = b.endPc() -% e.pc_base;
        const start_pc_off_u64 = b.pc -% e.pc_base;
        if (end_pc_off_u64 > std.math.maxInt(u16) or start_pc_off_u64 > std.math.maxInt(u16)) return error.Unsupported;
        if (!cur_full and (cur_ops.len >= 64 or cur_ops.len >= all.len)) return error.Unsupported;

        var flags: u16 = 0;
        if (cur_self_loop) flags |= ir_wire.flag_self_loop;
        if (e.hw_mmu) flags |= ir_wire.flag_hw_mmu;
        if (e.no_budget) flags |= ir_wire.flag_no_budget;
        if (!cur_full) flags |= ir_wire.flag_partial_handback;
        if (e.ro_sealed) flags |= ir_wire.flag_ro_sealed;
        if (e.up) flags |= ir_wire.flag_up;
        if (e.mem32) flags |= ir_wire.flag_mem32;
        if (e.pic_pc) flags |= ir_wire.flag_pic_pc;
        if (e.hw_mmu and (cpu.priv.jit.caps & jc.cap_hw_mmu_guard_page != 0)) {
            flags |= ir_wire.flag_hw_mmu_guard_page;
        }

        const masks = irRegMasks(&e.x.ir);
        if (ir_wire.encode(&e.x.ir, .{
            .flags = flags,
            .n_insn = @intCast(b.ninsn),
            .end_pc_offset = @intCast(end_pc_off_u64),
            .start_pc_offset = @intCast(start_pc_off_u64),
            .handback_op = if (!cur_full) (@as(u16, @intCast(cur_ops.len)) | (@as(u16, @intFromEnum(all[cur_ops.len].h)) << 8)) else 0,
            .hw_perm_off = hw_perm_off,
            .pc_base = e.pc_base,
            .read_mask = masks.read,
            .write_mask = masks.write,
        }, e.buf)) |n| {
            return n;
        } else |err| switch (err) {
            error.UnsupportedOp => {
                if (attempt == 0) {
                    if (firstUnsupportedIrOp(&e.x.ir, allow_mem)) |k| {
                        if (k > 0 and k < cur_ops.len) {
                            cur_ops = cur_ops[0..k];
                            cur_full = false;
                            cur_self_loop = false;
                            continue;
                        }
                    }
                }
                return error.Unsupported;
            },
            error.Overflow, error.BufferTooSmall => return error.Overflow,
        }
    }
    return error.Unsupported;
}

/// Phase 2 `KWIR` v2 multi-block Region CFG encoder (`1..=32` members).
/// Streams compacted per-member IR directly into `e.buf` with zero heap
/// allocations. Supports both RO-sealed regions (`flag_ro_sealed` set) and
/// writable / guest-JIT regions (`flag_ro_sealed` clear; host validates each
/// cross-member transition once per `enter()` via `checked_mask` + `Block.op` +
/// `Block.tgen`/`tlb_x`).
pub noinline fn tryEmitIrWireRegion(
    e: *Emit,
    cpu: *Cpu,
    rg: *const jc.Region,
) ?usize {
    if (rg.n == 0 or rg.n > ir_wire.v2_max_members) return null;
    if (!e.ro_sealed and tier.multi_cpu and !e.up) return null;

    const prefix_len = ir_wire.v2_header_size + rg.n * ir_wire.v2_member_size;
    if (e.buf.len < prefix_len) return null;

    const hw_perm_off: u32 = @intCast(@offsetOf(Cpu, "priv") + @offsetOf(@FieldType(Cpu, "priv"), "hw_perm_base"));
    const cur_entry_off: u32 = @intCast(jc.jit_off + @offsetOf(jc.State, "cur_entry"));
    const cur_off: u32 = @intCast(jc.jit_off + @offsetOf(jc.State, "cur"));
    const allow_mem = true;

    var cur_pos: usize = prefix_len;
    var total_inst: usize = 0;
    var region_has_mem = false;
    var region_has_fp_exact = false;

    for (0..rg.n) |m| {
        const blk = rg.block(m);
        // Uphold `KWIR` v2 unique member `start_pc` invariant across `0..rg.n`.
        for (0..m) |prev| {
            if (rg.block(prev).pc == blk.pc) return null;
        }
        const all = ops(cpu, blk);
        var u: usize = 0;
        while (u < all.len and supported(all[u])) u += 1;
        if (u == 0 or blk.ninsn == 0) return null;

        const end_pc_delta: i64 = @bitCast(blk.endPc() -% blk.pc);
        if (end_pc_delta < std.math.minInt(i16) or end_pc_delta > std.math.maxInt(i16)) return null;
        const end_pc_off_u16: u16 = @bitCast(@as(i16, @intCast(end_pc_delta)));

        var cur_ops = all[0..u];
        var cur_full = (u == all.len);
        var encoded: ?ir_wire.EncodedMember = null;

        var attempt: u8 = 0;
        while (attempt < 2) : (attempt += 1) {
            // In multi-block KWIR v2 regions, pass `self_loop = false` so
            // `lower.buildIrForWire` emits explicit target PCs on `TermGoto`/
            // `TermCond`; the Rust v2 builder resolves both `t == m` and
            // `t != m` uniformly via `pc == member[t].start_pc`.
            if (!lower.buildIrForWire(e, blk, cur_ops, false, cur_full)) return null;

            if (ir_wire.encodeMemberPayload(&e.x.ir, allow_mem, e.buf[cur_pos..])) |em| {
                encoded = em;
                break;
            } else |err| switch (err) {
                error.UnsupportedOp => {
                    if (attempt == 0) {
                        if (firstUnsupportedIrOp(&e.x.ir, allow_mem)) |k| {
                            if (k > 0 and k < cur_ops.len) {
                                cur_ops = cur_ops[0..k];
                                cur_full = false;
                                continue;
                            }
                        }
                    }
                    return null;
                },
                else => return null,
            }
        }

        const em = encoded orelse return null;
        total_inst += em.n_inst;
        if (total_inst > ir_wire.v2_max_total_inst) return null;
        if (em.has_mem) region_has_mem = true;
        if (em.has_fp_exact) region_has_fp_exact = true;

        var m_flags: u16 = 0;
        if (em.has_mem) m_flags |= ir_wire.flag_has_mem;
        if (em.has_fp_exact) m_flags |= ir_wire.flag_fp_exact;
        if (!cur_full) m_flags |= ir_wire.flag_partial_handback;

        if (!cur_full and (cur_ops.len >= 64 or cur_ops.len >= all.len)) return null;

        ir_wire.writeMemberDesc(m, .{
            .flags = m_flags,
            .n_insn = @intCast(blk.ninsn),
            .end_pc_offset = end_pc_off_u16,
            .handback_op = if (!cur_full) (@as(u16, @intCast(cur_ops.len)) | (@as(u16, @intFromEnum(all[cur_ops.len].h)) << 8)) else 0,
            .expected_op = if (e.ro_sealed) 0 else blk.op,
            .start_pc = blk.pc,
            .block_off = if (e.ro_sealed) 0 else jc.blockOffsetOfIdx(rg.idx[m]),
        }, em.n_inst, em.n_imm, @intCast(cur_pos), e.buf);

        cur_pos += em.written;
    }

    var r_flags: u16 = 0;
    if (e.ro_sealed) r_flags |= ir_wire.flag_ro_sealed;
    if (region_has_mem) r_flags |= ir_wire.flag_has_mem;
    if (region_has_fp_exact) r_flags |= ir_wire.flag_fp_exact;
    if (e.hw_mmu) r_flags |= ir_wire.flag_hw_mmu;
    if (e.no_budget) r_flags |= ir_wire.flag_no_budget;
    if (e.up) r_flags |= ir_wire.flag_up;
    if (e.mem32) r_flags |= ir_wire.flag_mem32;
    if (e.pic_pc) r_flags |= ir_wire.flag_pic_pc;
    if (e.ro_sealed and !e.no_budget and (e.cpu().priv.jit.caps & jc.cap_eager == 0)) {
        r_flags |= ir_wire.flag_coalesce_fwd_budget;
    }
    if (e.hw_mmu and (e.cpu().priv.jit.caps & jc.cap_hw_mmu_guard_page != 0)) {
        r_flags |= ir_wire.flag_hw_mmu_guard_page;
    }

    ir_wire.writeRegionHeader(.{
        .flags = r_flags,
        .n_members = @intCast(rg.n),
        .hw_perm_off = hw_perm_off,
        .pc_base = e.pc_base,
        .cur_entry_off = cur_entry_off,
        .cur_off = cur_off,
    }, e.buf);

    return cur_pos;
}

/// Patch post-tenure `Block.op` indices into `KWIR` v2 `MemberDesc.expected_op`
/// fields after `jitcore.install()` finishes tenuring every member of `rg`.
pub fn patchIrWireRegionOps(cpu: *const Cpu, buf: []u8, rg: *const jc.Region) bool {
    if (!ir_wire.isV2Region(buf, rg.n)) return false;
    const r_flags = std.mem.readInt(u16, buf[6..8], .little);
    if ((r_flags & ir_wire.flag_ro_sealed) != 0) return true;
    for (0..rg.n) |m| {
        ir_wire.patchMemberExpectedOp(buf, m, cpu.blocks()[rg.idx[m]].op);
    }
    return true;
}

pub noinline fn emitBody(e: *Emit, b: *const Block, body_ops: []const Op, self_loop: bool, full: bool) void {
    if (comptime jc.ir_only) unreachable;
    // 1) Fuse classic ARMv8.0 LL/SC retry loops (both self-loop terminators AND
    //    interior superblock `.cbz_x`/`.bcond_x` loops!) into 1 Wasm
    //    `atomic.rmw`/`cmpxchg` (SMP) or plain non-atomic load+op+store (UP).
    if (atomic.findNextLlsc(e, b, body_ops, 0)) |first_m| {
        emitLlscBody(e, b, body_ops, self_loop, full, first_m);
        return;
    }
    // 2) Emit once-per-page `.rodata` immutability guards (unless already hoisted into loopPreheader)
    //    and pass `.rodata`-folded `Op` slice to the IR lifter / lowerer.
    alu.emitRoGuards(e, b);
    var patched: [64]Op = undefined;
    const eff_ops = alu.applyRoFolds(&e.x.ro, body_ops, &patched, false);
    lower.emitBody(e, b, eff_ops, self_loop, full);
}

// ---- the core's hooks (jitcore.zig, `Jit`) ----------------------------------------

pub const l_npc = cm.l_npc;
pub const l_code = cm.l_code;
pub const l_va = cm.l_va;
pub const l_e = cm.l_e;
pub const l_region = cm.l_region;

pub inline fn hasPtrs(e: *const Emit) bool {
    return e.x.lm.active;
}
pub inline fn lX32() u32 {
    return cm.l_x32;
}
pub inline fn lCpu32() u32 {
    return cm.l_cpu32;
}
pub inline fn lIrq32() u32 {
    return cm.l_irq32;
}
pub inline fn lE32() u32 {
    return cm.l_e32;
}
pub inline fn hasPerm32(e: *const Emit) bool {
    return e.hw_mmu and e.x.lm.active and e.x.lm.map[cm.l_perm32] != locals_mod.invalid;
}
pub inline fn lPerm32() u32 {
    return cm.l_perm32;
}
pub inline fn mapLocal(e: *const Emit, l: u32) u32 {
    return e.x.lm.resolve(l);
}
pub fn initPtrs(e: *Emit) void {
    if (!e.mem32 or !e.x.lm.active) return;
    e.get(jc.l_x);
    e.op(W.i32_wrap);
    e.set(cm.l_x32);
    e.get(jc.l_cpu);
    e.op(W.i32_wrap);
    e.set(cm.l_cpu32);
    e.get(jc.l_irq);
    e.op(W.i32_wrap);
    e.set(cm.l_irq32);
    if (hasPerm32(e)) {
        e.ptrCpu();
        e.mem(W.i32_load, 2, jc.hw_perm_base_off);
        e.set(cm.l_perm32);
    }
}

pub fn ops(cpu: *Cpu, b: *const Block) []const Op {
    return cpu.opArena(Op)[cpu.opIndex(b.op)..][0..b.n];
}

/// Arena slots of a block: its ops, then its raw words (tier.Blocks).
pub fn slots(b: *const Block) u32 {
    return b.n + (@as(u32, b.ninsn) + 3) / 4;
}

pub const nextPc = O.nextPc;

/// The core's hook in `Emit.handBack`: from inside an FP check segment the
/// segment's first op is handed back.
pub const handBackStart = vec.segHandBack;

pub fn blockUse(o: []const Op) Use {
    if (comptime jc.ir_only) unreachable;
    var u: Use = .{};
    for (o) |x| u.add(usage(x));
    return u;
}

pub fn beginModule(e: *Emit, cpu: *Cpu, b: *const Block, rg: ?*const jc.Region) void {
    if (comptime jc.ir_only) unreachable;
    const all = ops(cpu, b);
    e.x.cur_block = b;
    e.x.ir_cached = false;
    e.x.v2_cluster = 0;
    e.x.is_self_loop = rg == null and all.len > 0 and branch.selfLoop(all[all.len - 1], b);
    const sc = computeScalarRegs(e, cpu, b, rg, null);
    e.x.d_only = sc.d_only;
    e.x.s_only = sc.s_only;
    e.x.dw_written = 0;
    e.x.wo_cold = .{};
    mem.beginModule(e, cpu, b, rg);
}

const ScalarRegs = struct {
    d_only: u32 = 0,
    s_only: u32 = 0,
};

/// Gate for `s_only` and `.movi`/`vec.ldpv`/`vec.stpv` unboxed scalar paths:
/// enabled now that `generic.zig`, `vec.zig`, and `mem.zig` wire `isSOnly` +
/// `movi`/`ldpv`/`stpv` `isDOnly`.
const enable_scalar_ext = true;

/// Find V0..V31 that are ONLY accessed as scalar `f64` (`D`) or scalar `f32` (`S`)
/// across the module (or current v2 cluster): those live in native `f64`/`f32`
/// Wasm locals instead of 16-byte `v128` locals, eliminating boxing/unboxing.
fn computeScalarRegs(e: *Emit, cpu: *Cpu, b: *const Block, rg: ?*const jc.Region, cl_filter: ?u8) ScalarRegs {
    if (!e.simd) return .{};
    var used_d: u32 = 0;
    var bad_d: u32 = 0;
    var used_s: u32 = 0;
    var bad_s: u32 = 0;
    const n = if (rg) |r| r.n else 1;
    for (0..n) |m| {
        if (cl_filter) |cl| if (rg.?.cl[m] != cl) continue;
        const blk = if (rg) |r| r.block(m) else b;
        const all = ops(cpu, blk);
        for (all) |o| {
            if (!supported(o)) break;
            if (mem.isGenericCall(e, o)) continue;
            const u = usage(o);
            const vm = u.vread | u.vwrite;
            if (vm == 0) continue;
            switch (family(o.h)) {
                .mem => switch (o.h) {
                    .ldr_v => {
                        if (o.d == 3) {
                            used_d |= vm;
                            bad_s |= vm;
                        } else if (enable_scalar_ext and o.d == 2) {
                            used_s |= vm;
                            bad_d |= vm;
                        } else {
                            bad_d |= vm;
                            bad_s |= vm;
                        }
                    },
                    .str64_i, .str64_w, .str64_r => {
                        if (cm.isV(o.a) and ((o.a - O.v0_slot) & 1) == 0) {
                            used_d |= vm;
                            bad_s |= vm;
                        } else {
                            bad_d |= vm;
                            bad_s |= vm;
                        }
                    },
                    .str32_i, .str32_w, .str32_r => {
                        if (enable_scalar_ext and cm.isV(o.a) and ((o.a - O.v0_slot) & 1) == 0) {
                            used_s |= vm;
                            bad_d |= vm;
                        } else {
                            bad_d |= vm;
                            bad_s |= vm;
                        }
                    },
                    .stp64, .stp64_w => {
                        for ([_]u8{ o.a, o.c }) |sl| {
                            if (!cm.isV(sl)) continue;
                            const vb = cm.vbit(sl);
                            if (((sl - O.v0_slot) & 1) == 0) {
                                used_d |= vb;
                                bad_s |= vb;
                            } else {
                                bad_d |= vb;
                                bad_s |= vb;
                            }
                        }
                    },
                    .stp32, .stp32_w => {
                        for ([_]u8{ o.a, o.c }) |sl| {
                            if (!cm.isV(sl)) continue;
                            const vb = cm.vbit(sl);
                            if (enable_scalar_ext and ((sl - O.v0_slot) & 1) == 0) {
                                used_s |= vb;
                                bad_d |= vb;
                            } else {
                                bad_d |= vb;
                                bad_s |= vb;
                            }
                        }
                    },
                    else => {
                        bad_d |= vm;
                        bad_s |= vm;
                    },
                },
                .none => {
                    if (gen.decode(o.aux())) |f| {
                        switch (f.kind) {
                            .farith, .fsqrt, .fmov1, .fimm, .fcsel, .fcmp, .fccmp, .fminmax, .fmadd => {
                                if (f.h == 1) {
                                    used_d |= vm;
                                    bad_s |= vm;
                                } else if (enable_scalar_ext and f.h == 0) {
                                    used_s |= vm;
                                    bad_d |= vm;
                                } else {
                                    bad_d |= vm;
                                    bad_s |= vm;
                                }
                            },
                            .fcvt => {
                                const db = @as(u32, 1) << @intCast(f.d);
                                const nb = @as(u32, 1) << @intCast(f.n);
                                if (f.h == 0) {
                                    // FCVT Dd, Sn: d is D (f64), n is S (f32)
                                    used_d |= db;
                                    bad_s |= db;
                                    if (enable_scalar_ext) {
                                        used_s |= nb;
                                        bad_d |= nb;
                                    } else {
                                        bad_d |= nb;
                                        bad_s |= nb;
                                    }
                                } else {
                                    // FCVT Sd, Dn: d is S (f32), n is D (f64)
                                    used_d |= nb;
                                    bad_s |= nb;
                                    if (enable_scalar_ext) {
                                        used_s |= db;
                                        bad_d |= db;
                                    } else {
                                        bad_d |= db;
                                        bad_s |= db;
                                    }
                                }
                            },
                            .movi => {
                                if (enable_scalar_ext and !f.q) {
                                    used_d |= vm;
                                    if (f.k != 0) bad_s |= vm;
                                } else {
                                    bad_d |= vm;
                                    bad_s |= vm;
                                }
                            },
                            .to_x => {
                                if (f.h == 0 and f.shift == 0 and f.mask == ~@as(u64, 0)) {
                                    used_d |= vm;
                                    bad_s |= vm;
                                } else if (enable_scalar_ext and f.h == 0 and f.shift == 0 and f.mask == 0xffff_ffff) {
                                    used_s |= vm;
                                    bad_d |= vm;
                                } else {
                                    bad_d |= vm;
                                    bad_s |= vm;
                                }
                            },
                            .from_x => {
                                if (f.mask == ~@as(u64, 0)) {
                                    used_d |= vm;
                                    bad_s |= vm;
                                } else if (enable_scalar_ext and f.mask == 0xffff_ffff) {
                                    used_s |= vm;
                                    bad_d |= vm;
                                } else {
                                    bad_d |= vm;
                                    bad_s |= vm;
                                }
                            },
                            .fjcvtzs => {
                                used_d |= vm;
                                bad_s |= vm;
                            },
                            .cvtf, .cvtz, .cvta, .cvtr, .frint => {
                                if (!f.vr and f.h == 1) {
                                    used_d |= vm;
                                    bad_s |= vm;
                                } else if (enable_scalar_ext and !f.vr and f.h == 0) {
                                    used_s |= vm;
                                    bad_d |= vm;
                                } else {
                                    bad_d |= vm;
                                    bad_s |= vm;
                                }
                            },
                            else => {
                                bad_d |= vm;
                                bad_s |= vm;
                            },
                        }
                    } else if (vec.decode(o.aux())) |v| {
                        if (enable_scalar_ext and (v.k == .ldpv or v.k == .stpv) and v.size == 3) {
                            used_d |= vm;
                            bad_s |= vm;
                        } else if (enable_scalar_ext and (v.k == .ldpv or v.k == .stpv) and v.size == 2) {
                            used_s |= vm;
                            bad_d |= vm;
                        } else {
                            bad_d |= vm;
                            bad_s |= vm;
                        }
                    } else {
                        bad_d |= vm;
                        bad_s |= vm;
                    }
                },
                else => {
                    bad_d |= vm;
                    bad_s |= vm;
                },
            }
        }
    }
    const d_only = used_d & ~bad_d;
    return .{
        .d_only = d_only,
        .s_only = if (enable_scalar_ext) ((used_s & ~bad_s) & ~d_only) else 0,
    };
}

/// Merge the current member's written `d_only | s_only` registers into `cm.l_dw`
/// so the epilogue/spill zeros their upper bits in guest memory iff they were written.
pub fn syncDw(e: *Emit) void {
    const w = e.x.dw_written & (e.x.d_only | e.x.s_only);
    if (w == 0) return;
    if (e.use) |u| {
        if ((w & u.vwrite) == 0) return;
    }
    e.get(cm.l_dw);
    e.k32(@bitCast(w));
    e.op(W.i32_or);
    e.set(cm.l_dw);
}

const BeginRegionCtx = struct {
    e: *Emit,
    cpu: *Cpu,
    rg: *const jc.Region,
    use: Use,
};

fn beginRegionMemPhase(raw: *anyopaque) void {
    const ctx: *BeginRegionCtx = @ptrCast(@alignCast(raw));
    mem.beginRegion(ctx.e, ctx.cpu, ctx.rg, ctx.use);
}

fn beginRegionAluPhase(raw: *anyopaque) void {
    const ctx: *BeginRegionCtx = @ptrCast(@alignCast(raw));
    alu.beginRegion(ctx.e, ctx.cpu, ctx.rg);
}

pub fn beginRegion(e: *Emit, cpu: *Cpu, rg: *const jc.Region, use: Use) void {
    if (comptime jc.ir_only) unreachable;
    var ctx: BeginRegionCtx = .{ .e = e, .cpu = cpu, .rg = rg, .use = use };
    const phases = [_]PhaseFn{ &beginRegionMemPhase, &beginRegionAluPhase };
    runPhases(&phases, &ctx);
}

/// Intra-cluster `single_dead` analysis for v2 clusters (mirrors `alu.beginRegion`):
/// bit `t` is set iff member `t` is in cluster `cl`, kills NZCV before reading it
/// or leaving (`memberKills.flags`), has exactly 1 incoming static edge across the
/// entire region (from a strictly earlier member `p` in the same cluster `cl`),
/// and cannot be reached by indirect branches (`BR`/`BLR`/`RET`) or `genericCall`.
fn computeV2SingleDead(e: *Emit, cpu: *Cpu, rg: *const jc.Region, cl: u8) u32 {
    if (rg.n < 2 or rg.n > jc.max_members) return 0;
    var k: usize = 0;
    for (0..rg.n) |m| if (rg.cl[m] == cl) {
        k += 1;
    };
    if (k < 2) return 0;

    var in_cnt: [jc.max_members]u8 = @splat(0);
    var src_m: [jc.max_members]u8 = @splat(0);
    var external: [jc.max_members]bool = @splat(false);

    for (0..rg.n) |m| {
        const blk = rg.block(m);
        const all = ops(cpu, blk);
        var u: usize = 0;
        while (u < all.len and supported(all[u])) u += 1;
        var pc = blk.pc;
        for (all[0..u]) |o| {
            // Non-RET indirect branches target all members; RET only targets call
            // return sites (`branch.memberTail`), and a generic call's `regionSide`
            // only targets `pc + 4`.
            if (o.h == .blr or (o.h == .br and !branch.isRetX30(o))) return 0;
            if (branch.isRetX30(o)) {
                for (0..rg.n) |t| if (t != m and branch.isCallReturnSite(rg.block(t))) {
                    in_cnt[t] +|= 2;
                };
            } else if (family(o.h) == .none and mem.isGenericCall(e, o)) {
                if (rg.memberAt(pc +% 4)) |t| if (t != m) {
                    in_cnt[t] +|= 2;
                };
            }
            switch (o.h) {
                .bcond_x, .cbz_x, .tbz_x, .b, .bl, .goto => {
                    if (rg.memberAt(o.imm)) |t| if (t != m) {
                        in_cnt[t] +|= 1;
                        if (rg.cl[m] == cl) src_m[t] = @intCast(m) else external[t] = true;
                    };
                },
                .bcond, .cbz, .tbz => {
                    if (o.imm != blk.pc) {
                        if (rg.memberAt(o.imm)) |t| if (t != m) {
                            in_cnt[t] +|= 1;
                            if (rg.cl[m] == cl) src_m[t] = @intCast(m) else external[t] = true;
                        };
                    }
                    if (rg.memberAt(blk.endPc())) |t| if (t != m) {
                        in_cnt[t] +|= 1;
                        if (rg.cl[m] == cl) src_m[t] = @intCast(m) else external[t] = true;
                    };
                },
                else => {},
            }
            pc = nextPc(o, pc);
        }
    }

    var mask: u32 = 0;
    for (0..rg.n) |t| {
        if (rg.cl[t] != cl or in_cnt[t] != 1 or external[t]) continue;
        const p = src_m[t];
        if (rg.pos[p] >= rg.pos[t]) continue;
        const blk = rg.block(t);
        const all = ops(cpu, blk);
        var u: usize = 0;
        while (u < all.len and supported(all[u])) u += 1;
        if (lower.entryKills(e, all[0..u]).flags) {
            mask |= @as(u32, 1) << @intCast(t);
        }
    }
    return mask;
}

pub fn beginCheckedEntry(e: *Emit, m: usize) void {
    e.x.stale = false;
    e.x.dw_written = 0;
    vec.beginMember(e);
    if (m < jc.max_members and (e.x.alu_rg.single_dead & (@as(u32, 1) << @intCast(m))) != 0) {
        alu.restoreState(e, e.x.alu_rg.saved[m]);
    } else {
        alu.exactNow(e);
    }
}

pub fn syncToMember(e: *Emit, t: usize) void {
    syncDw(e);
    vec.sync(e);
    if (e.x.stale) reload(e);
    if (t < jc.max_members and (e.x.alu_rg.single_dead & (@as(u32, 1) << @intCast(t))) != 0) {
        e.x.alu_rg.saved[t] = alu.saveState(e);
    } else {
        alu.sync(e);
    }
    bits.sync(e);
    mem.sync(e);
    branch.sync(e);
}

const LoopPreheaderCtx = struct {
    e: *Emit,
    b: *const Block,
    o: []const Op,
    handled: bool = false,
};

fn loopPreheaderIntrinsicPhase(raw: *anyopaque) void {
    const ctx: *LoopPreheaderCtx = @ptrCast(@alignCast(raw));
    ctx.handled = intrinsic.tryEmitLoopPreheaderWith(@This(), ctx.e, ctx.b, ctx.o);
}

fn loopPreheaderMemPhase(raw: *anyopaque) void {
    const ctx: *LoopPreheaderCtx = @ptrCast(@alignCast(raw));
    if (ctx.handled) return;
    var mem_buf: [64]Op = undefined;
    const mem_ops = alu.applyRoFolds(&ctx.e.x.ro, ctx.o, &mem_buf, true);
    mem.loopPreheader(ctx.e, ctx.b, mem_ops);
}

pub fn loopPreheader(e: *Emit, b: *const Block, o: []const Op) void {
    e.x.mem.n_iv = 0;
    // Hoist `.rodata` immutability guards out of the self-loop before the loop opens!
    alu.emitRoGuards(e, b);
    var ctx: LoopPreheaderCtx = .{ .e = e, .b = b, .o = o };
    const phases = [_]PhaseFn{ &loopPreheaderIntrinsicPhase, &loopPreheaderMemPhase };
    runPhases(&phases, &ctx);
}
pub const loopHead = mem.loopHead;
pub const ivSites = mem.ivSites;

/// MSR FPCR or MSR FPSR (register), which a module with FP entry checks must
/// not run: they would change what its entry checks established.
fn writesFpEnv(o: Op) bool {
    if (family(o.h) != .none) return false;
    const w: u32 = @truncate(o.aux());
    return w & 0xffff_ffe0 == 0xd51b_4400 or w & 0xffff_ffe0 == 0xd51b_4420;
}

/// An op whose code relies on the member's FP entry check (generic.zig
/// `fpCheckedResult` and `fmaFused`, vec.zig `fpCheckable`); other ops keep their
/// own guards either way.
fn fpChecked(o: Op) bool {
    if (family(o.h) != .none) return false;
    if (gen.decode(o.aux())) |f| return f.kind == .farith or f.kind == .fsqrt or f.kind == .fmadd;
    if (vec.decode(o.aux())) |v| return vec.fpCheckable(v);
    return false;
}

/// An op whose code benefits from the opt-in `cap_fast_fp` (`fp_level = 3`)
/// FPCR-default entry check (direct native Wasm FP + saturating conversions).
fn fpCheckedFast(o: Op) bool {
    if (family(o.h) != .none) return false;
    if (gen.decode(o.aux())) |f| return switch (f.kind) {
        .farith, .fsqrt, .fmadd, .fcvt, .fminmax, .cvtf, .cvtz, .cvta, .cvtr, .fcmp, .fccmp, .frint => true,
        else => false,
    };
    if (vec.decode(o.aux())) |v| return switch (v.k) {
        .fp_bin, .fp_addp, .fp_mla, .fcadd, .fcmla, .fp_minmax, .fp_sqrt, .fp_cmp, .fp_cmp0, .fp_cvtf, .fp_cvtz, .fp_rint, .fp_cvti, .fp_cvtf2, .fp_cvtl, .fp_cvtn, .fp_across => true,
        else => false,
    };
    return false;
}

/// The FP level that the FP state of the running guest allows: 3 under
/// opt-in `cap_fast_fp` with default FPCR, 2 if FPSR holds all five flags,
/// 1 if it holds IXC, else 0; 0 under a rounding mode or FZ, or without SIMD.
pub fn fpStateLevel(cpu: *Cpu) u8 {
    if (!jc.simd_ok or cpu.priv.jit.run_regs == 0) return 0;
    const regs: *const state.Regs = @ptrFromInt(@as(usize, @intCast(cpu.priv.jit.run_regs)));
    if (regs.fpcr & (c.FPCR_FZ | (3 << c.FPCR_RMODE_SHIFT)) != 0) return 0;
    if (cpu.priv.jit.caps & jc.cap_fast_fp != 0) return 3;
    if (regs.fpsr & c.FPSR_IXC == 0) return 0;
    return if (regs.fpsr & c.FPSR_CUMULATIVE == c.FPSR_CUMULATIVE) 2 else 1;
}

/// The module's FP level: what the FP state allows now (a level whose checks
/// would fail at once only costs a recompile), no higher than the caps that
/// failed checks left on its blocks (jc.fpCapped), and 0 with a member that
/// writes FPCR or FPSR. A module below the level that its FP ops could use is
/// raised later (jitcore.zig `fpSample`).
pub fn fpBegin(e: *Emit, cpu: *Cpu, b: *const Block, rg: ?*jc.Region) void {
    if (comptime jc.ir_only) unreachable;
    e.x.fp_level = 0;
    e.x.fp_has_vec = false;
    if (!e.simd) return;
    const st = &cpu.priv.jit;
    var level = fpStateLevel(cpu);
    var can = false;
    var has_vec = false;
    const n = if (rg) |r| r.n else 1;
    for (0..n) |m| {
        const blk = if (rg) |r| r.block(m) else b;
        level = jc.fpCapped(cpu, blk.pc, level, &st.fp_emit_hold);
        for (ops(cpu, blk)) |o| {
            if (writesFpEnv(o)) return;
            if (family(o.h) == .none) {
                if (e.fast_fp and fpCheckedFast(o)) can = true;
                if (gen.decode(o.aux())) |f| {
                    if (f.kind == .farith or f.kind == .fsqrt or f.kind == .fmadd) can = true;
                } else if (vec.decode(o.aux())) |v| {
                    if (vec.fpCheckable(v)) {
                        can = true;
                        has_vec = true;
                    }
                }
            }
        }
    }
    e.x.fp_level = level;
    // Level 3 emits bare native FP with no check segments or level-1 masks.
    e.x.fp_has_vec = if (level == 3) false else has_vec;
    st.fp_emit_level = level;
    st.fp_emit_can = can;
}

/// At the start of a member (or of a one-block module, before its loop):
/// if it has FP ops that can rely on it, check the module's level once; on a
/// failure flag it for `jc.fpHandBack` and hand op 0 back (nothing ran).
pub fn fpEntry(e: *Emit, b: *const Block, o: []const Op) void {
    if (comptime jc.ir_only) unreachable;
    e.x.fp_checked = false;
    if (e.x.fp_level == 0) return;
    if (e.x.fp_level == 3) {
        for (o) |x| {
            if (fpCheckedFast(x)) break;
        } else return;
        e.x.fp_checked = true;
        e.x.fp_calls = false;
        e.ptrX();
        e.mem(W.i32_load, 2, gen.fpcr_off);
        e.k32(@bitCast(c.FPCR_FZ | (3 << c.FPCR_RMODE_SHIFT)));
        e.op(W.i32_and);
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        fpFail(e, jc.fp_fail_entry);
        e.handBack(0, b.pc);
        e.close();
        return;
    }
    for (o) |x| {
        if (fpChecked(x)) break;
    } else return;
    const flags: u64 = if (e.x.fp_level == 2) c.FPSR_CUMULATIVE else c.FPSR_IXC;
    e.x.fp_checked = true;
    e.x.fp_calls = e.table and jc.fpCalls(e.cpu(), b.pc);
    e.ptrX();
    e.mem(W.i64_load, 2, gen.fpcr_off);
    e.k64(c.FPCR_FZ | (3 << c.FPCR_RMODE_SHIFT) | (flags << 32));
    e.op(W.i64_and);
    e.k64(flags << 32);
    e.op(W.i64_ne);
    e.hintUnlikely();
    e.open(W.@"if", W.void_t);
    fpFail(e, jc.fp_fail_entry);
    e.handBack(0, b.pc);
    e.close();
    if (e.x.fp_level == 1) vec.fpConsts(e, o);
}

/// A failed FP guard that hands its op back (`fpEntry`, the ops of a checked
/// member) counts against the module (`jc.fpHandBack`): one whose entry
/// checks keep failing is compiled again one level lower, down to level 0,
/// which keeps each op's own guard with its inline cold path; one whose
/// results do, with calls of the interpreter for them (`fp_calls`).
pub fn fpFail(e: *Emit, what: i32) void {
    if (comptime jc.ir_only) unreachable;
    e.ptrCpu();
    e.k32(what);
    e.mem(W.i32_store, 2, jc.jit_off + @offsetOf(jc.State, "fp_flag"));
}

pub fn hasFpTramp(e: *const Emit) bool {
    return e.x.fp_level == 1 or e.x.fp_level == 2;
}

pub fn emitFpFailTramp(e: *Emit) void {
    fpFail(e, jc.fp_fail_value);
}

pub fn beginMember(e: *Emit, o: []const Op) void {
    if (comptime jc.ir_only) unreachable;
    e.x.member = o;
    e.x.ir_cached = false;
    e.x.scalar_end = 0;
    e.x.stale = false; // a member is entered with its locals current
    e.x.dw_written = 0;
    e.x.ro = .{};
    const cur_b: ?*const Block = if (e.rg) |rg|
        (if (rg.cur < rg.n) rg.block(rg.cur) else null)
    else
        e.x.cur_block;
    if (cur_b) |b| {
        alu.planRoFolds(e, b, o, &e.x.ro);
    }
    var int_buf: [64]Op = undefined;
    var mem_buf: [64]Op = undefined;
    const int_ops = alu.applyRoFolds(&e.x.ro, o, &int_buf, false);
    const mem_ops = alu.applyRoFolds(&e.x.ro, o, &mem_buf, true);
    vec.beginMember(e);
    alu.beginMember(e, int_ops);
    bits.beginMember(e, int_ops);
    mem.beginMember(e, mem_ops);
    branch.beginMember(e, int_ops);
}

pub fn sync(e: *Emit) void {
    if (comptime jc.ir_only) unreachable;
    syncDw(e);
    vec.sync(e); // a pending AESE/AESD (never with stale locals)
    if (e.x.stale) reload(e); // on this path only
    alu.sync(e);
    bits.sync(e);
    mem.sync(e);
    branch.sync(e);
}

/// `sync` before a branch back to the start of the block or member being
/// emitted (a self-loop's back edge; jitcore.zig): alu.zig skips NZCV when
/// the block writes it before anything reads it or can leave.
pub fn syncHead(e: *Emit) void {
    if (comptime jc.ir_only) unreachable;
    syncDw(e);
    vec.sync(e);
    if (e.x.stale) reload(e);
    alu.syncHead(e);
    bits.sync(e);
    mem.sync(e);
    branch.sync(e);
}

/// No helper functions yet.
pub fn helperCount(e: *Emit, use: Use) u32 {
    _ = .{ e, use };
    return 0;
}

/// Scan the function's ops to compute exact scratch & IR local demand before
/// emitting the Wasm locals header (`locals`).
const Demand = struct {
    has_self_loop: bool = false,
    has_mem: bool = false,
    has_atomic_mem: bool = false,
    n_mem: u8 = 0,
    n_t: u8 = 0,
    need_alu: bool = false,
    need_u: bool = false,
    need_w: bool = false,
    n_q: u8 = 0,
    n_irf64: u8 = 0,
    n_irf32: u8 = 0,
};

fn scanMemberDemand(e: *Emit, slice: []const Op, dem: *Demand) void {
    var mem_ops: u16 = 0;
    for (slice) |o| {
        switch (family(o.h)) {
            .mem => {
                dem.has_mem = true;
                mem_ops += 1;
            },
            .alu => {
                if (o.h == .adc and (o.g & 2) != 0) {
                    dem.n_t = @max(dem.n_t, 5);
                    dem.need_alu = true;
                } else if (usage(o).flags_write) {
                    dem.n_t = @max(dem.n_t, 1);
                }
            },
            .bits => {
                switch (o.h) {
                    .umulh, .smulh => dem.n_t = @max(dem.n_t, if (e.wide_mul) @as(u8, 1) else 7),
                    .udiv, .sdiv, .rev1 => dem.n_t = @max(dem.n_t, 1),
                    else => {},
                }
            },
            .branch => {},
            .none => {
                if (gen.decode(o.aux())) |f| {
                    switch (f.kind) {
                        .to_x, .from_x, .ins64, .movi, .fmov1, .fimm, .mrs_fp, .mrs_k, .mrs_nzcv, .svc => {},
                        .logic, .dup => if (!e.simd) {
                            dem.n_t = @max(dem.n_t, 2);
                        },
                        .fcsel => {},
                        .farith, .fsqrt => if (e.x.fp_level != 3) {
                            dem.n_t = 8;
                            if (e.simd) {
                                dem.n_q = @max(dem.n_q, 1);
                                if (f.h == 1 and cm.isDOnly(e, f.d)) dem.n_irf64 = @max(dem.n_irf64, 8);
                                if (f.h == 0 and cm.isSOnly(e, f.d)) dem.n_irf32 = @max(dem.n_irf32, 8);
                            }
                        },
                        .fmadd => if (e.x.fp_level == 3) {
                            if (e.simd and jc.fma_ok and f.n == f.m) dem.n_q = @max(dem.n_q, 1);
                        } else {
                            dem.n_t = 8;
                            dem.need_u = true;
                            if (e.simd) {
                                dem.n_q = @max(dem.n_q, 1);
                                if (f.h == 1 and cm.isDOnly(e, f.d)) dem.n_irf64 = @max(dem.n_irf64, 8);
                                if (f.h == 0 and cm.isSOnly(e, f.d)) dem.n_irf32 = @max(dem.n_irf32, 8);
                            }
                            if (!e.simd or !jc.fma_ok) {
                                dem.n_irf64 = @max(dem.n_irf64, if (f.h == 1) @as(u8, 8) else 3);
                            }
                        },
                        .fcmp, .fccmp => {
                            if (e.x.fp_level != 3) dem.n_t = 8;
                            if (f.h == 1) dem.n_irf64 = @max(dem.n_irf64, 2) else dem.n_irf32 = @max(dem.n_irf32, 2);
                        },
                        .cvtz, .cvta, .cvtr, .frint => if (e.x.fp_level == 3) {
                            if (f.kind == .cvta or (f.kind == .frint and f.rnd == 4)) dem.n_irf64 = @max(dem.n_irf64, 3);
                        } else {
                            dem.n_t = 8;
                            dem.n_irf64 = @max(dem.n_irf64, 3);
                        },
                        .fcvt, .fminmax => if (e.x.fp_level != 3) {
                            dem.n_t = 8;
                            dem.need_u = true;
                        },
                        else => {
                            dem.n_t = 8;
                        },
                    }
                } else if (atomic.decode(o.aux())) |a| {
                    if (atomic.enabled(e, a)) {
                        dem.n_t = @max(dem.n_t, atomic.scratchNeed(e, a));
                        if (atomic.touchesMem(a)) {
                            dem.has_atomic_mem = true;
                            dem.n_mem = @max(dem.n_mem, 1);
                        }
                    } else if (e.table) {
                        dem.n_t = @max(dem.n_t, 1);
                    }
                } else if (xzrLoad(o) != null) {
                    dem.has_mem = true;
                    mem_ops += 1;
                } else if (vec.decode(o.aux())) |v| {
                    if (vec.enabled(e, v)) {
                        dem.n_t = 8;
                        dem.need_u = true;
                        dem.need_w = true;
                        dem.n_q = cm.n_q;
                        if (vec.isMem(v)) {
                            dem.has_mem = true;
                            mem_ops += 1;
                        }
                    } else if (e.table) {
                        dem.n_t = @max(dem.n_t, 1);
                    }
                } else if (crc.decode(o.aux())) |x| {
                    if (crc.enabled(e, x) or e.table) dem.n_t = @max(dem.n_t, 1);
                } else if (e.table) {
                    dem.n_t = @max(dem.n_t, 1);
                }
            },
        }
    }
    if (mem_ops > 0) {
        dem.n_mem = @max(dem.n_mem, @as(u8, @intCast(@min(mem_ops, cm.n_mem))));
    }
}

const LocalsCtx = struct {
    e: *Emit,
    region: bool,
    dem: Demand = .{},
    ir_dem: lower.IrDemand = .{},
    any_llsc: bool = false,
    cl_filter: ?u8 = null,
};

fn localsV2SetupPhase(raw: *anyopaque) void {
    const ctx: *LocalsCtx = @ptrCast(@alignCast(raw));
    const e = ctx.e;
    const rg = e.rg orelse return;
    if (!e.v2) return;
    const c_cpu = rg.cpu;
    const cl = e.x.v2_cluster;
    e.x.v2_cluster += 1;
    const sc = computeScalarRegs(e, c_cpu, rg.block(0), rg, cl);
    e.x.d_only = sc.d_only;
    e.x.s_only = sc.s_only;
    e.x.dw_written = 0;
    e.x.alu_rg.single_dead = computeV2SingleDead(e, c_cpu, rg, cl);
    ctx.cl_filter = cl;
}

fn localsScanDemandPhase(raw: *anyopaque) void {
    const ctx: *LocalsCtx = @ptrCast(@alignCast(raw));
    const e = ctx.e;
    if (e.rg) |rg| {
        const c_cpu = rg.cpu;
        for (0..rg.n) |m| {
            if (ctx.cl_filter) |cl| if (rg.cl[m] != cl) continue;
            const blk = rg.block(m);
            const all = ops(c_cpu, blk);
            var u: usize = 0;
            while (u < all.len and supported(all[u])) u += 1;
            if (u == all.len and branch.selfLoop(all[all.len - 1], blk)) {
                ctx.dem.has_self_loop = true;
            }
            var tmp_ro: alu.RoPlan = .{};
            alu.planRoFolds(e, blk, all[0..u], &tmp_ro);
            var mem_buf: [64]Op = undefined;
            const scan_ops = alu.applyRoFolds(&tmp_ro, all[0..u], &mem_buf, true);
            scanMemberDemand(e, scan_ops, &ctx.dem);
            if (atomic.findNextLlsc(e, blk, all[0..u], 0) != null) {
                ctx.any_llsc = true;
                ctx.dem.n_t = @max(ctx.dem.n_t, 5);
                ctx.dem.need_alu = true;
                ctx.dem.has_atomic_mem = true;
            }
        }
        ctx.ir_dem = lower.planRegion(e, rg, ctx.cl_filter);
    } else {
        const blk = e.x.cur_block.?;
        const all = ops(e.cpu(), blk);
        const full = e.x.member.len == all.len;
        ctx.dem.has_self_loop = full and e.x.is_self_loop;
        var mem_buf: [64]Op = undefined;
        var int_buf: [64]Op = undefined;
        const scan_ops = alu.applyRoFolds(&e.x.ro, e.x.member, &mem_buf, true);
        const plan_ops = alu.applyRoFolds(&e.x.ro, e.x.member, &int_buf, false);
        scanMemberDemand(e, scan_ops, &ctx.dem);
        if (atomic.findNextLlsc(e, blk, e.x.member, 0) != null) {
            ctx.any_llsc = true;
            ctx.dem.n_t = @max(ctx.dem.n_t, 5);
            ctx.dem.need_alu = true;
            ctx.dem.has_atomic_mem = true;
        }
        ctx.ir_dem = lower.planSingle(e, blk, plan_ops, ctx.dem.has_self_loop, full);
    }
}

fn localsBuildEmitPhase(raw: *anyopaque) void {
    const ctx: *LocalsCtx = @ptrCast(@alignCast(raw));
    const e = ctx.e;
    const use = e.use.?.*;
    var dem = ctx.dem;
    const ir_dem = ctx.ir_dem;
    const region = ctx.region;

    if (ctx.any_llsc) {
        dem.n_mem = @max(dem.n_mem, 1);
        e.x.lm.hints.need_alu = true;
        e.x.lm.hints.need_t = true;
    }

    if (ir_dem.fallback) {
        dem.n_t = @max(dem.n_t, 5);
        dem.need_alu = true;
    }
    if (dem.has_self_loop and dem.has_mem and (e.simd or e.hw_mmu)) {
        dem.n_t = @max(dem.n_t, 2);
    }
    const need_flags = use.flags_read or use.flags_write;
    const need_alu = need_flags and (dem.need_alu or (use.flags_write and (dem.has_self_loop or region or dem.has_mem)));
    const need_iv = e.simd and dem.has_self_loop and dem.has_mem;
    const need_hoist = dem.has_mem and ((region and e.x.mem.n_rg_hoist > 0) or dem.has_self_loop);

    e.x.lm.build(use, .{
        .mem32 = e.mem32,
        .need_perm = e.hw_mmu and (dem.has_mem or dem.has_atomic_mem),
        .simd = e.simd,
        .need_region = region or e.chain,
        .need_flags = need_flags,
        .need_alu = need_alu,
        .need_tpidr = use.tpidr_read or use.tpidr_write,
        .has_self_loop = dem.has_self_loop,
        .need_iv = need_iv,
        .need_hoist = need_hoist,
        .n_t = dem.n_t,
        .n_mem = dem.n_mem,
        .need_u = dem.need_u,
        .need_w = dem.need_w,
        .n_q = dem.n_q,
        .fp_level = e.x.fp_level,
        .fp_has_vec = e.x.fp_has_vec,
        .d_only = e.x.d_only,
        .s_only = e.x.s_only,
        .n_ir64 = ir_dem.n64,
        .n_ir32 = ir_dem.n32,
        .n_irf64 = dem.n_irf64,
        .n_irf32 = dem.n_irf32,
    });
}

fn localsEmitDeclPhase(raw: *anyopaque) void {
    const ctx: *LocalsCtx = @ptrCast(@alignCast(raw));
    const e = ctx.e;
    e.x.locals_at = e.pos;
    e.x.lm.emitDecl(e);
}

/// Build dense typed Wasm local declarations for the current function body
/// (`locals.zig`), declaring only live X/V registers and exact demanded scratch/IR locals.
pub fn locals(e: *Emit, region: bool) void {
    if (comptime jc.ir_only) unreachable;
    var ctx: LocalsCtx = .{ .e = e, .region = region };
    const phases = [_]PhaseFn{ &localsV2SetupPhase, &localsScanDemandPhase, &localsBuildEmitPhase, &localsEmitDeclPhase };
    runPhases(&phases, &ctx);
}

pub fn emitHelpers(e: *Emit) void {
    if (comptime jc.ir_only) unreachable;
    optimizeFnBody(e);
}

// ---- shared cold exit sinks & *.const deduplication -------------------------
//
// Runs once per emitted Wasm function body (single-block, v1 region, and every
// v2 cluster function) right at the end of the function body:
//  1. Collapses repeated cold exit stubs inside `$exit` (nest 1) into up to 6
//     shared tail sink blocks (0 new locals, 100% MVP Wasm 1.0):
//       - `$sink_hb`      (result i32): packed `((pc - pc_base) << 8) | code`
//       - `$sink_v2_xfer` (result i32): packed `tc | (pos << 8)` + `l_code = 70`
//       - `$sink_span`    (result i32): packed `(pc_words << 18) | (len_m1 << 6) | k`
//       - `$sink_p0..p2`  (result i32): duplicated straight-line cold-exit
//         flush prefixes (e.g. lazy NZCV materialization / `syncDw`), chaining
//         directly into `$sink_hb` or `$sink_v2_xfer` with the packed exit arg
//         preserved untouched underneath on the Wasm operand stack.
//  2. Deduplicates surviving large `i64.const` / `i32.const` (`|v| >= 8192`,
//     SLEB >= 3 bytes) occurring `>= 3` times into constant-pool locals
//     appended at the end of the local declarations (leaving all existing
//     local indices unchanged) and initialized right before `$exit`.
//  3. Keeps every `metadata.code.branch_hint` offset, `rg.op_patch` offset,
//     and `e.kb_patch` offset 100% exact.

const WasmInsn = struct {
    val: i64 = 0,
    start: u16,
    end: u16,
    imm2: u16 = 0,
    op: u8,

    inline fn memOff(self: WasmInsn) u64 {
        return @bitCast(self.val);
    }
};

comptime {
    std.debug.assert(@sizeOf(WasmInsn) == 16);
}

inline fn readUleb(buf: []const u8, pos: *usize, end: usize) ?u64 {
    const p = pos.*;
    if (p >= end) return null;
    const b0 = buf[p];
    if (b0 < 0x80) {
        pos.* = p + 1;
        return b0;
    }
    return readUlebSlow(buf, pos, end);
}

noinline fn readUlebSlow(buf: []const u8, pos: *usize, end: usize) ?u64 {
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

inline fn readSleb(buf: []const u8, pos: *usize, end: usize) ?i64 {
    const p = pos.*;
    if (p >= end) return null;
    const b0 = buf[p];
    if (b0 < 0x80) {
        pos.* = p + 1;
        const s: i8 = @bitCast(if ((b0 & 0x40) != 0) b0 | 0x80 else b0);
        return s;
    }
    return readSlebSlow(buf, pos, end);
}

noinline fn readSlebSlow(buf: []const u8, pos: *usize, end: usize) ?i64 {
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

const MemArg = struct { flags: u16, off: u64 };

inline fn skipMemArg(buf: []const u8, pos: *usize, end: usize) ?MemArg {
    const p = pos.*;
    if (p + 2 <= end) {
        const b0 = buf[p];
        const b1 = buf[p + 1];
        if (b0 < 0x40 and b1 < 0x80) {
            pos.* = p + 2;
            return .{ .flags = b0, .off = b1 };
        }
    }
    return skipMemArgSlow(buf, pos, end);
}

noinline fn skipMemArgSlow(buf: []const u8, pos: *usize, end: usize) ?MemArg {
    const flags = readUleb(buf, pos, end) orelse return null;
    if (flags & 0x40 != 0) {
        _ = readUleb(buf, pos, end) orelse return null; // memidx
    }
    const off = readUleb(buf, pos, end) orelse return null;
    return .{ .flags = @truncate(flags), .off = off };
}

fn decodeInsn(buf: []const u8, pos: usize, end: usize) ?WasmInsn {
    if (pos >= end) return null;
    var p = pos + 1;
    const op = buf[pos];
    var val: i64 = 0;
    var imm2: u16 = 0;
    switch (op) {
        0x00, 0x01, 0x05, 0x0b, 0x0f, 0x1a, 0x1b => {},
        0x02, 0x03, 0x04 => {
            if (p >= end) return null;
            const bt = buf[p];
            // Only MVP / SIMD single-value or void blocktypes (never typeidx).
            if (bt != 0x40 and bt != 0x7f and bt != 0x7e and bt != 0x7d and bt != 0x7c and bt != 0x7b) return null;
            imm2 = bt;
            p += 1;
        },
        0x0c, 0x0d, 0x10, 0x12, 0x20, 0x21, 0x22, 0x23, 0x24, 0x3f, 0x40 => {
            val = @bitCast(readUleb(buf, &p, end) orelse return null);
        },
        0x0e => { // br_table
            const cnt = readUleb(buf, &p, end) orelse return null;
            if (cnt > 8192) return null;
            var i: u64 = 0;
            while (i <= cnt) : (i += 1) {
                _ = readUleb(buf, &p, end) orelse return null;
            }
        },
        0x11, 0x13 => { // call_indirect, return_call_indirect
            _ = readUleb(buf, &p, end) orelse return null;
            _ = readUleb(buf, &p, end) orelse return null;
        },
        0x1c => { // typed select
            const n = readUleb(buf, &p, end) orelse return null;
            if (p + n > end) return null;
            p += @intCast(n);
        },
        0x28...0x3e => { // loads and stores
            const ma = skipMemArg(buf, &p, end) orelse return null;
            imm2 = ma.flags;
            val = @bitCast(ma.off);
        },
        0x41 => val = @as(i32, @truncate(readSleb(buf, &p, end) orelse return null)),
        0x42 => val = readSleb(buf, &p, end) orelse return null,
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
            const sub = readUleb(buf, &p, end) orelse return null;
            switch (sub) {
                0...7, 19...22 => {},
                8, 10 => {
                    _ = readUleb(buf, &p, end) orelse return null;
                    _ = readUleb(buf, &p, end) orelse return null;
                },
                9, 11 => _ = readUleb(buf, &p, end) orelse return null,
                else => return null,
            }
        },
        0xfd => {
            const sub = readUleb(buf, &p, end) orelse return null;
            switch (sub) {
                0x00...0x0b, 0x5c, 0x5d => _ = skipMemArg(buf, &p, end) orelse return null,
                0x0c, 0x0d => {
                    if (p + 16 > end) return null;
                    p += 16;
                },
                0x15...0x22 => {
                    if (p >= end) return null;
                    p += 1;
                },
                0x54...0x5b => {
                    _ = skipMemArg(buf, &p, end) orelse return null;
                    if (p >= end) return null;
                    p += 1;
                },
                0x0e...0x14, 0x23...0x53, 0x5e...0x114 => {},
                else => return null,
            }
        },
        0xfe => {
            const sub = readUleb(buf, &p, end) orelse return null;
            if (sub == 0x03) {
                if (p >= end) return null;
                p += 1;
            } else if (sub <= 0x02 or (sub >= 0x10 and sub <= 0x4e)) {
                _ = skipMemArg(buf, &p, end) orelse return null;
            } else return null;
        },
        else => return null,
    }
    return .{
        .val = val,
        .start = @intCast(pos),
        .end = @intCast(p),
        .imm2 = imm2,
        .op = op,
    };
}

/// Verify that `buf[start..end]` is a straight-line void statement sequence
/// (no control-flow ops, never underflows the stack, net stack effect 0),
/// so it can execute safely inside a shared cold sink with an `i32` exit arg
/// sitting underneath it on the Wasm operand stack.
fn isVoidStraightLine(buf: []const u8, start: usize, end: usize) bool {
    var p = start;
    var h: i32 = 0;
    while (p < end) {
        const insn = decodeInsn(buf, p, end) orelse return false;
        p = insn.end;
        const need: i32, const delta: i32 = switch (insn.op) {
            0x20, 0x23, 0x41, 0x42, 0x43, 0x44 => .{ 0, 1 },
            0x21, 0x24, 0x1a => .{ 1, -1 },
            0x22 => .{ 1, 0 },
            0x1b => .{ 3, -2 },
            0x28...0x35 => .{ 1, 0 },
            0x36...0x3e => .{ 2, -2 },
            0x45, 0x50, 0x67...0x69, 0x79...0x7b, 0x8b...0x91, 0x99...0x9f, 0xa7...0xc4 => .{ 1, 0 },
            0x46...0x4f, 0x51...0x66, 0x6a...0x78, 0x7c...0x8a, 0x92...0x98, 0xa0...0xa6 => .{ 2, -1 },
            else => return false,
        };
        if (h < need) return false;
        h += delta;
    }
    return h == 0;
}

fn slebLen64(v0: i64) usize {
    var v = v0;
    var n: usize = 0;
    while (true) {
        const b: u8 = @truncate(@as(u64, @bitCast(v)) & 0x7f);
        v >>= 7;
        n += 1;
        if ((v == 0 and b & 0x40 == 0) or (v == -1 and b & 0x40 != 0)) return n;
    }
}

fn ulebLen32(v0: u32) usize {
    var v = v0;
    var n: usize = 1;
    while (v >= 0x80) : (v >>= 7) n += 1;
    return n;
}

fn writeUlebBuf(buf: []u8, pos: *usize, v0: u64) void {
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

fn writeSlebBuf(buf: []u8, pos: *usize, v0: i64) void {
    var v = v0;
    while (true) {
        const b: u8 = @truncate(@as(u64, @bitCast(v)) & 0x7f);
        v >>= 7;
        if ((v == 0 and b & 0x40 == 0) or (v == -1 and b & 0x40 != 0)) {
            buf[pos.*] = b;
            pos.* += 1;
            return;
        }
        buf[pos.*] = b | 0x80;
        pos.* += 1;
    }
}

fn writeK32Buf(buf: []u8, pos: *usize, v: i32) void {
    buf[pos.*] = W.i32_const;
    pos.* += 1;
    writeSlebBuf(buf, pos, v);
}

fn writeK64Buf(buf: []u8, pos: *usize, v: u64) void {
    buf[pos.*] = W.i64_const;
    pos.* += 1;
    writeSlebBuf(buf, pos, @bitCast(v));
}

fn writeLocBuf(buf: []u8, pos: *usize, op: u8, idx: u32) void {
    buf[pos.*] = op;
    pos.* += 1;
    writeUlebBuf(buf, pos, idx);
}

fn readHintRaw(e: *const Emit, i: usize) u16 {
    return std.mem.readInt(u16, e.buf[jc.buf_size - 2 * (i + 1) ..][0..2], .little);
}

fn writeHintRaw(e: *Emit, i: usize, v: u16) void {
    std.mem.writeInt(u16, e.buf[jc.buf_size - 2 * (i + 1) ..][0..2], v, .little);
}

inline fn isPatchedOffFast(sc: *const OptScratch, abs_off: usize) bool {
    if (abs_off < sc.patch_lo or abs_off > sc.patch_hi) return false;
    return isPatchedOff(sc.e, abs_off);
}

inline fn rangeHasPatchFast(sc: *const OptScratch, abs_start: usize, abs_end: usize) bool {
    if (abs_end <= sc.patch_lo or abs_start > sc.patch_hi) return false;
    return rangeHasPatch(sc.e, abs_start, abs_end);
}

fn isPatchedOff(e: *const Emit, abs_off: usize) bool {
    if (e.rg) |rg| {
        for (rg.op_patch[0..rg.n]) |p| if (p == abs_off) return true;
    }
    for (e.kb_patch[0..e.n_kb_patch]) |p| if (p == abs_off) return true;
    return false;
}

fn rangeHasPatch(e: *const Emit, abs_start: usize, abs_end: usize) bool {
    if (e.rg) |rg| {
        for (rg.op_patch[0..rg.n]) |p| if (p >= abs_start and p < abs_end) return true;
    }
    for (e.kb_patch[0..e.n_kb_patch]) |p| if (p >= abs_start and p < abs_end) return true;
    return false;
}

const ColdKind = enum(u8) { hb, v2_xfer, span };

const ColdSite = struct {
    kind: ColdKind,
    start: u16, // relative to fn_start (trailing exit sequence)
    end: u16, // relative to fn_start (past br $exit)
    prefix_start: u16 = 0, // if non-zero, straight-line prefix start before `start`
    pc: u64 = 0,
    code: u16 = 0, // exit code (0..255) or tc_pos for v2_xfer
    extra: u16 = 0, // len_m1 for span
    orig_nest: u8 = 0,
    sink_idx: i8 = -1, // assigned sink index (0..S-1), or -1 if kept inline
    packed_arg: i32 = 0,
};

const SinkKind = enum(u8) { hb, v2_xfer, span, prefix };

const Sink = struct {
    kind: SinkKind,
    chain_to: u8 = 0, // for `.prefix`: outer sink index (hb or v2_xfer)
    prefix_start: u16 = 0, // relative to fn_start
    prefix_end: u16 = 0,
    pc_base: u64 = 0,
};

const ConstEntry = struct {
    val: i64,
    is_i32: bool,
    count: u16,
    local_idx: u16 = 0,
};

const PrefCand = struct {
    start: u16,
    end: u16,
    outer: u8,
    count: u16,
    gain: i32,
};

const opt_max_sites = 224;
const opt_max_nest = 80;
const opt_max_sinks = 6;

/// Scratch storage for `optimizeFnBody`, overlaid onto `e.x.ir` (which is dead
/// once function emission reaches `emitHelpers`) so freestanding Linux kernels
/// with 16 KiB `THREAD_SIZE` never overflow their thread stack.
const OptScratch = struct {
    sites: [opt_max_sites]ColdSite,
    ctab: [96]ConstEntry,
    win: [16]WasmInsn,
    pcands: [32]PrefCand,
    sinks: [opt_max_sinks]Sink,
    prefix_buf: [512]u8,
    blk_body_start: [opt_max_nest]u16,
    blk_kind: [opt_max_nest]u8,
    blk_straight: [opt_max_nest]bool,
    pool64: [8]ConstEntry,
    pool32: [4]ConstEntry,
    e: *Emit,
    fn_start: usize,
    fn_end: usize,
    fn_len: usize,
    free_tail: usize,
    ng: u64,
    total_locals: u32,
    code_start: usize,
    l_npc_id: u32,
    l_code_id: u32,
    l_va_id: u32,
    l_next_id: u32,
    span_flag_off: u64,
    is_v1: bool,
    abort: bool,
    n_sites: usize,
    n_active: usize,
    exit_open: usize,
    exit_close: usize,
    max_seen_nest: u32,
    span_cpu32: u32,
    span_e32: u32,
    span_from_va: bool,
    has_span_locals: bool,
    n_sinks: usize,
    prefix_buf_len: usize,
    n_pool64: usize,
    n_pool32: usize,
    n_ctab: usize,
    patch_lo: usize,
    patch_hi: usize,
    has_op_patch: bool,
    has_kb_patch: bool,
    has_peephole: bool,
};

const Z32Tracker = struct {
    stk: u32 = 0,
    locs: [4]u64 = @splat(0),

    fn resetAll(self: *Z32Tracker) void {
        self.stk = 0;
        self.locs = @splat(0);
    }

    fn getLoc(self: *const Z32Tracker, idx_i64: i64) bool {
        const idx: u64 = @bitCast(idx_i64);
        if (idx >= 256) return false;
        return ((self.locs[@intCast(idx >> 6)] >> @intCast(idx & 63)) & 1) != 0;
    }

    fn setLoc(self: *Z32Tracker, idx_i64: i64, val: bool) void {
        const idx: u64 = @bitCast(idx_i64);
        if (idx >= 256) return;
        const word = &self.locs[@intCast(idx >> 6)];
        const bit = @as(u64, 1) << @intCast(idx & 63);
        if (val) word.* |= bit else word.* &= ~bit;
    }

    noinline fn step(self: *Z32Tracker, insn: WasmInsn, is_patched: bool) void {
        switch (insn.op) {
            0x00, 0x02, 0x03, 0x04, 0x05, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x10, 0x11, 0x12, 0x13 => self.resetAll(),
            0x01 => {},
            0x1a => self.stk >>= 1, // drop
            0x1b => { // select: [val1, val2, cond] -> [res]
                const r = (((self.stk >> 1) & 1) & ((self.stk >> 2) & 1)) != 0;
                self.stk = ((self.stk >> 2) & ~@as(u32, 1)) | @intFromBool(r);
            },
            W.local_get => {
                const is_z = self.getLoc(insn.val);
                self.stk = (self.stk << 1) | @intFromBool(is_z);
            },
            W.local_set => {
                self.setLoc(insn.val, (self.stk & 1) != 0);
                self.stk >>= 1;
            },
            W.local_tee => {
                self.setLoc(insn.val, (self.stk & 1) != 0);
            },
            W.i64_const => {
                const is_z = !is_patched and insn.val >= 0 and insn.val <= 0xffff_ffff;
                self.stk = (self.stk << 1) | @intFromBool(is_z);
            },
            W.i32_const, 0x43, 0x44, W.global_get => {
                self.stk <<= 1;
            },
            W.i64_load8_u, W.i64_load16_u, W.i64_load32_u, W.i64_ext_u => {
                self.stk = (self.stk & ~@as(u32, 1)) | 1;
            },
            0x28...0x30, 0x32, 0x34, 0x45, 0x50, 0x67...0x69, 0x79...0x7b, 0x8b...0x91, 0x99...0x9f, 0xa7...0xac, 0xae...0xc4 => {
                self.stk &= ~@as(u32, 1);
            },
            0x36...0x3e => {
                self.stk >>= 2;
            },
            W.i64_and => {
                const r = ((self.stk & 1) | ((self.stk >> 1) & 1)) != 0;
                self.stk = ((self.stk >> 1) & ~@as(u32, 1)) | @intFromBool(r);
            },
            W.i64_or, W.i64_xor => {
                const r = ((self.stk & 1) & ((self.stk >> 1) & 1)) != 0;
                self.stk = ((self.stk >> 1) & ~@as(u32, 1)) | @intFromBool(r);
            },
            W.i64_shr_u => {
                const r = ((self.stk >> 1) & 1) != 0;
                self.stk = ((self.stk >> 1) & ~@as(u32, 1)) | @intFromBool(r);
            },
            0x46...0x4f, 0x51...0x66, 0x6a...0x78, 0x7c...0x82, 0x86, 0x87, 0x89, 0x8a, 0x92...0x98, 0xa0...0xa6 => {
                self.stk = (self.stk >> 1) & ~@as(u32, 1);
            },
            else => {
                self.stk = 0;
            },
        }
    }
};

/// Advance `pstart` past a per-site leading `l_jl` refund (4 ops) or
/// `span_flag` store (9/10 ops) so that identical trailing architectural
/// flushes (e.g. lazy NZCV materialization) after different refunds/spans
/// still match and share a single cold prefix sink.
fn trimColdPrefixStart(buf: []const u8, start: usize, end: usize, span_flag_off: u64, l_va_id: u32) usize {
    var w: [10]WasmInsn = undefined;
    var n: usize = 0;
    var p = start;
    while (p < end and n < w.len) {
        const insn = decodeInsn(buf, p, end) orelse break;
        w[n] = insn;
        n += 1;
        p = insn.end;
    }
    if (n >= 4 and
        w[0].op == W.local_get and w[0].val == jc.l_jl and
        w[1].op == W.i64_const and
        w[2].op == W.i64_add and
        w[3].op == W.local_set and w[3].val == jc.l_jl)
    {
        return w[3].end;
    }
    if (span_flag_off != 0 and n >= 9 and
        w[0].op == W.local_get and w[1].op == W.local_get and
        w[2].op == W.i32_const and w[2].val == 4095 and
        w[3].op == W.i32_and and
        w[4].op == W.i32_const and
        w[5].op == W.i32_add and
        w[6].op == W.i32_const and w[6].val == 12 and
        w[7].op == W.i32_shr_u and
        w[8].op == W.i32_store and (w[8].imm2 & 0x40) == 0 and w[8].memOff() == span_flag_off)
    {
        return w[8].end;
    }
    if (span_flag_off != 0 and n >= 10 and
        w[0].op == W.local_get and w[1].op == W.local_get and w[1].val == l_va_id and
        w[2].op == W.i32_wrap and
        w[3].op == W.i32_const and w[3].val == 4095 and
        w[4].op == W.i32_and and
        w[5].op == W.i32_const and
        w[6].op == W.i32_add and
        w[7].op == W.i32_const and w[7].val == 12 and
        w[8].op == W.i32_shr_u and
        w[9].op == W.i32_store and (w[9].imm2 & 0x40) == 0 and w[9].memOff() == span_flag_off)
    {
        return w[9].end;
    }
    return start;
}

fn findBestPcBase(sites: []const ColdSite, kind: ColdKind, max_span: u64) struct { base: u64, count: usize } {
    var best_base: u64 = 0;
    var best_cnt: usize = 0;
    for (sites) |s| {
        if (s.kind != kind) continue;
        var cnt: usize = 0;
        for (sites) |t| {
            if (t.kind != kind) continue;
            if (t.pc >= s.pc and t.pc - s.pc <= max_span) cnt += 1;
        }
        if (cnt > best_cnt or (cnt == best_cnt and s.pc < best_base)) {
            best_cnt = cnt;
            best_base = s.pc;
        }
    }
    return .{ .base = best_base, .count = best_cnt };
}

fn findConstInPool(p64: []const ConstEntry, p32: []const ConstEntry, val: i64, is_i32: bool) ?u32 {
    const slice = if (is_i32) p32 else p64;
    for (slice) |ce| {
        if (ce.val == val) return ce.local_idx;
    }
    return null;
}

const OptBrMatchCtx = struct {
    sc: *OptScratch,
    insn: WasmInsn,
    nest: u32,
    win_head: usize,
    win_n: usize,
    n_sites: *usize,
};

inline fn winTail(win: *const [16]WasmInsn, head: usize, len: usize, idx: usize) WasmInsn {
    return win[(head -% len +% idx) & 15];
}

fn optMatchColdSitePhase(raw: *anyopaque) void {
    const m: *OptBrMatchCtx = @ptrCast(@alignCast(raw));
    const sc = m.sc;
    const e = sc.e;
    const fn_start = sc.fn_start;
    const fn_bytes = e.buf[fn_start..sc.fn_end];
    const span_flag_off = sc.span_flag_off;
    const l_next_id = sc.l_next_id;
    const win = &sc.win;
    const wh = m.win_head;
    const win_n = m.win_n;
    const insn = m.insn;
    const nest = m.nest;
    const sites = &sc.sites;
    var matched = false;

    // Pattern 1A: hwPermCheckSpan (13 ops + br)
    if (jc.enabled and e.mem32 and win_n >= 13) {
        const w0 = winTail(win, wh, 13, 0);
        const w1 = winTail(win, wh, 13, 1);
        const w2 = winTail(win, wh, 13, 2);
        const w3 = winTail(win, wh, 13, 3);
        const w4 = winTail(win, wh, 13, 4);
        const w5 = winTail(win, wh, 13, 5);
        const w6 = winTail(win, wh, 13, 6);
        const w7 = winTail(win, wh, 13, 7);
        const w8 = winTail(win, wh, 13, 8);
        const w9 = winTail(win, wh, 13, 9);
        const w10 = winTail(win, wh, 13, 10);
        const w11 = winTail(win, wh, 13, 11);
        const w12 = winTail(win, wh, 13, 12);
        if (w0.op == W.local_get and w1.op == W.local_get and
            w2.op == W.i32_const and w2.val == 4095 and
            w3.op == W.i32_and and
            w4.op == W.i32_const and w4.val >= 0 and w4.val <= 4095 and
            w5.op == W.i32_add and
            w6.op == W.i32_const and w6.val == 12 and
            w7.op == W.i32_shr_u and
            w8.op == W.i32_store and (w8.imm2 & 0x40) == 0 and w8.memOff() == span_flag_off and
            w9.op == W.i64_const and
            w10.op == W.local_set and w10.val == sc.l_npc_id and
            w11.op == W.i64_const and w11.val >= 0 and w11.val < 64 and
            w12.op == W.local_set and w12.val == sc.l_code_id and
            !rangeHasPatchFast(sc, fn_start + w0.start, fn_start + insn.end))
        {
            const pc: u64 = @bitCast(w9.val);
            const c32: u32 = @truncate(@as(u64, @bitCast(w0.val)));
            const e32: u32 = @truncate(@as(u64, @bitCast(w1.val)));
            if ((pc & 3) == 0 and (!sc.has_span_locals or (!sc.span_from_va and sc.span_cpu32 == c32 and sc.span_e32 == e32))) {
                sc.span_cpu32 = c32;
                sc.span_e32 = e32;
                sc.span_from_va = false;
                sc.has_span_locals = true;
                sites[m.n_sites.*] = .{
                    .kind = .span,
                    .start = w0.start,
                    .end = insn.end,
                    .pc = pc,
                    .code = @intCast(w11.val),
                    .extra = @intCast(w4.val),
                    .orig_nest = @intCast(nest),
                };
                m.n_sites.* += 1;
                matched = true;
            }
        }
    }
    // Pattern 1B: tlbCheckSpan on mem32 (`local.get cpu32; local.get l_va; i32.wrap_i64; ...`, 14 ops + br)
    if (!matched and jc.enabled and e.mem32 and e.x.lm.active and e.x.lm.map[cm.l_e32] != locals_mod.invalid and win_n >= 14) {
        const w0 = winTail(win, wh, 14, 0);
        const w1 = winTail(win, wh, 14, 1);
        const w2 = winTail(win, wh, 14, 2);
        const w3 = winTail(win, wh, 14, 3);
        const w4 = winTail(win, wh, 14, 4);
        const w5 = winTail(win, wh, 14, 5);
        const w6 = winTail(win, wh, 14, 6);
        const w7 = winTail(win, wh, 14, 7);
        const w8 = winTail(win, wh, 14, 8);
        const w9 = winTail(win, wh, 14, 9);
        const w10 = winTail(win, wh, 14, 10);
        const w11 = winTail(win, wh, 14, 11);
        const w12 = winTail(win, wh, 14, 12);
        const w13 = winTail(win, wh, 14, 13);
        if (w0.op == W.local_get and w1.op == W.local_get and w1.val == sc.l_va_id and
            w2.op == W.i32_wrap and
            w3.op == W.i32_const and w3.val == 4095 and
            w4.op == W.i32_and and
            w5.op == W.i32_const and w5.val >= 0 and w5.val <= 4095 and
            w6.op == W.i32_add and
            w7.op == W.i32_const and w7.val == 12 and
            w8.op == W.i32_shr_u and
            w9.op == W.i32_store and (w9.imm2 & 0x40) == 0 and w9.memOff() == span_flag_off and
            w10.op == W.i64_const and
            w11.op == W.local_set and w11.val == sc.l_npc_id and
            w12.op == W.i64_const and w12.val >= 0 and w12.val < 64 and
            w13.op == W.local_set and w13.val == sc.l_code_id and
            !rangeHasPatchFast(sc, fn_start + w0.start, fn_start + insn.end))
        {
            const pc: u64 = @bitCast(w10.val);
            const c32: u32 = @truncate(@as(u64, @bitCast(w0.val)));
            const e32: u32 = e.x.lm.map[cm.l_e32];
            if ((pc & 3) == 0 and (!sc.has_span_locals or (sc.span_from_va and sc.span_cpu32 == c32 and sc.span_e32 == e32))) {
                sc.span_cpu32 = c32;
                sc.span_e32 = e32;
                sc.span_from_va = true;
                sc.has_span_locals = true;
                sites[m.n_sites.*] = .{
                    .kind = .span,
                    .start = w0.start,
                    .end = insn.end,
                    .pc = pc,
                    .code = @intCast(w12.val),
                    .extra = @intCast(w5.val),
                    .orig_nest = @intCast(nest),
                };
                m.n_sites.* += 1;
                matched = true;
            }
        }
    }
    // Pattern 2: transferV2 (i64.const 70; set 5; i64.const tc_pos; set l_next; br)
    if (!matched and win_n >= 4) {
        const w0 = winTail(win, wh, 4, 0);
        const w1 = winTail(win, wh, 4, 1);
        const w2 = winTail(win, wh, 4, 2);
        const w3 = winTail(win, wh, 4, 3);
        if (w0.op == W.i64_const and w0.val == jc.code_done + 6 and
            w1.op == W.local_set and w1.val == sc.l_code_id and
            w2.op == W.i64_const and w2.val >= 0 and w2.val <= 0xffff and
            w3.op == W.local_set and w3.val == l_next_id and
            !rangeHasPatchFast(sc, fn_start + w0.start, fn_start + insn.end))
        {
            var pstart: u16 = 0;
            if (sc.blk_straight[nest - 1] and (sc.blk_kind[nest - 1] == W.@"if" or sc.blk_kind[nest - 1] == W.@"else")) {
                const trimmed = trimColdPrefixStart(fn_bytes, sc.blk_body_start[nest - 1], w0.start, span_flag_off, sc.l_va_id);
                if (w0.start > trimmed + 12 and
                    !rangeHasPatchFast(sc, fn_start + trimmed, fn_start + w0.start) and
                    isVoidStraightLine(fn_bytes, trimmed, w0.start))
                {
                    pstart = @intCast(trimmed);
                }
            }
            sites[m.n_sites.*] = .{
                .kind = .v2_xfer,
                .start = w0.start,
                .end = insn.end,
                .prefix_start = pstart,
                .code = @intCast(w2.val),
                .orig_nest = @intCast(nest),
            };
            m.n_sites.* += 1;
            matched = true;
        }
    }
    // Pattern 3: standard exit / handBack (i64.const pc; set 4; i64.const code; set 5; br)
    if (!matched and win_n >= 4) {
        const w0 = winTail(win, wh, 4, 0);
        const w1 = winTail(win, wh, 4, 1);
        const w2 = winTail(win, wh, 4, 2);
        const w3 = winTail(win, wh, 4, 3);
        if (w0.op == W.i64_const and
            w1.op == W.local_set and w1.val == sc.l_npc_id and
            w2.op == W.i64_const and w2.val >= 0 and w2.val < 256 and
            w3.op == W.local_set and w3.val == sc.l_code_id and
            !rangeHasPatchFast(sc, fn_start + w0.start, fn_start + insn.end))
        {
            var pstart: u16 = 0;
            if (sc.blk_straight[nest - 1] and (sc.blk_kind[nest - 1] == W.@"if" or sc.blk_kind[nest - 1] == W.@"else")) {
                const trimmed = trimColdPrefixStart(fn_bytes, sc.blk_body_start[nest - 1], w0.start, span_flag_off, sc.l_va_id);
                if (w0.start > trimmed + 12 and
                    !rangeHasPatchFast(sc, fn_start + trimmed, fn_start + w0.start) and
                    isVoidStraightLine(fn_bytes, trimmed, w0.start))
                {
                    pstart = @intCast(trimmed);
                }
            }
            sites[m.n_sites.*] = .{
                .kind = .hb,
                .start = w0.start,
                .end = insn.end,
                .prefix_start = pstart,
                .pc = @bitCast(w0.val),
                .code = @intCast(w2.val),
                .orig_nest = @intCast(nest),
            };
            m.n_sites.* += 1;
        }
    }
}

const opt_match_phases = [_]PhaseFn{&optMatchColdSitePhase};

inline fn addConstEntry(tab: *[96]ConstEntry, n: *usize, val: i64, is_i32: bool) void {
    if (val >= -8192 and val < 8192) return;
    if (isCheapArm64Imm(val, is_i32)) return;
    for (tab[0..n.*]) |*ce| {
        if (ce.is_i32 == is_i32 and ce.val == val) {
            ce.count +|= 1;
            return;
        }
    }
    if (n.* < tab.len) {
        tab[n.*] = .{ .val = val, .is_i32 = is_i32, .count = 1 };
        n.* += 1;
    }
}

inline fn matchesPeepholeAt(buf: []const u8, insn: WasmInsn, cp: usize, limit: usize, z32_top: bool, is_patched: bool) bool {
    if (cp >= limit) return false;
    const next_op = buf[cp];
    return switch (insn.op) {
        W.i64_ext_u, W.i64_ext_s => next_op == W.i32_wrap,
        W.i32_wrap => z32_top and next_op == W.i64_ext_u,
        W.local_set => blk: {
            if (next_op != W.local_get) break :blk false;
            var np = cp + 1;
            const nval = readUleb(buf, &np, limit) orelse break :blk false;
            break :blk @as(i64, @bitCast(nval)) == insn.val;
        },
        W.i64_const => !is_patched and insn.val == 0 and
            (next_op == W.i64_eq or (next_op == W.i64_ne and cp + 1 < limit and buf[cp + 1] == W.i32_eqz)),
        W.i32_const => !is_patched and insn.val == 0 and
            (next_op == W.i32_eq or (next_op == W.i32_ne and cp + 1 < limit and buf[cp + 1] == W.i32_eqz)),
        else => false,
    };
}

fn optPhaseScan(raw: *anyopaque) void {
    const sc: *OptScratch = @ptrCast(@alignCast(raw));
    if (sc.abort) return;
    const e = sc.e;
    const fn_start = sc.fn_start;
    const fn_len = sc.fn_len;
    const fn_bytes = e.buf[fn_start..sc.fn_end];

    var n_sites: usize = 0;
    var exit_open: usize = 0;
    var exit_close: usize = 0;
    var max_seen_nest: u32 = 0;
    var nest: u32 = 0;
    const blk_kind = &sc.blk_kind;
    const blk_body_start = &sc.blk_body_start;
    const blk_straight = &sc.blk_straight;
    const win = &sc.win;
    var win_head: usize = 0;
    var win_n: usize = 0;
    var z32: Z32Tracker = .{};
    var after_uncond = false;
    var has_peephole = false;
    var n_ctab: usize = 0;

    var p = sc.code_start;
    while (p < fn_len) {
        const insn = decodeInsn(fn_bytes, p, fn_len) orelse {
            sc.abort = true;
            return;
        };
        p = insn.end;
        const was_uncond = after_uncond;
        switch (insn.op) {
            W.block, W.loop, W.@"if" => {
                if (nest >= opt_max_nest) {
                    sc.abort = true;
                    return;
                }
                if (nest == 0 and insn.op == W.block and insn.imm2 == W.void_t and exit_open == 0) {
                    exit_open = insn.start;
                }
                if (nest > 0) blk_straight[nest - 1] = false;
                blk_kind[nest] = if (insn.op == W.@"if" and insn.imm2 == W.void_t) W.@"if" else W.block;
                blk_body_start[nest] = insn.end;
                blk_straight[nest] = (insn.op == W.@"if" and insn.imm2 == W.void_t);
                nest += 1;
                if (nest > max_seen_nest) max_seen_nest = nest;
                win_n = 0;
                z32.resetAll();
                after_uncond = false;
            },
            W.@"else" => {
                if (nest == 0) {
                    sc.abort = true;
                    return;
                }
                blk_straight[nest - 1] = (blk_kind[nest - 1] == W.@"if");
                blk_body_start[nest - 1] = insn.end;
                blk_kind[nest - 1] = W.@"else";
                win_n = 0;
                z32.resetAll();
                after_uncond = false;
            },
            W.end => {
                if (nest == 0) {
                    if (p != fn_len) {
                        sc.abort = true;
                        return;
                    }
                    break;
                }
                nest -= 1;
                if (nest == 0 and exit_open != 0 and exit_close == 0) {
                    exit_close = insn.start;
                }
                win_n = 0;
                z32.resetAll();
                after_uncond = false;
            },
            W.br => {
                if (was_uncond) has_peephole = true;
                const depth: u32 = @truncate(@as(u64, @bitCast(insn.val)));
                const inside_exit = exit_open != 0 and exit_close == 0 and nest >= 1;
                if (inside_exit and depth == nest - 1 and n_sites < opt_max_sites) {
                    var mctx: OptBrMatchCtx = .{
                        .sc = sc,
                        .insn = insn,
                        .nest = nest,
                        .win_head = win_head,
                        .win_n = win_n,
                        .n_sites = &n_sites,
                    };
                    runPhases(&opt_match_phases, &mctx);
                }
                if (nest > 0) blk_straight[nest - 1] = false;
                win_n = 0;
                z32.resetAll();
                after_uncond = true;
            },
            W.br_if, W.br_table, W.@"return", W.call, W.return_call, 0x11, 0x13, 0x00 => {
                if (nest > 0) blk_straight[nest - 1] = false;
                win_n = 0;
                z32.resetAll();
                after_uncond = switch (insn.op) {
                    W.br_table, W.@"return", W.return_call, 0x13, 0x00 => true,
                    else => false,
                };
            },
            else => {
                win[win_head & 15] = insn;
                win_head +%= 1;
                if (win_n < win.len) win_n += 1;
                const is_patched = (insn.op == W.i64_const or insn.op == W.i32_const) and isPatchedOffFast(sc, fn_start + insn.start + 1);
                if (exit_open != 0 and !is_patched and (insn.op == W.i64_const or insn.op == W.i32_const)) {
                    addConstEntry(&sc.ctab, &n_ctab, insn.val, insn.op == W.i32_const);
                }
                if (!has_peephole and matchesPeepholeAt(fn_bytes, insn, p, fn_len, (z32.stk & 1) != 0, is_patched)) {
                    has_peephole = true;
                }
                after_uncond = false;
                z32.step(insn, is_patched);
            },
        }
    }

    if (exit_open == 0 or exit_close == 0) {
        sc.abort = true;
        return;
    }
    sc.n_sites = n_sites;
    sc.exit_open = exit_open;
    sc.exit_close = exit_close;
    sc.max_seen_nest = max_seen_nest;
    sc.n_ctab = n_ctab;
    sc.has_peephole = has_peephole;
}

fn optPhaseSelectSinks(raw: *anyopaque) void {
    const sc: *OptScratch = @ptrCast(@alignCast(raw));
    if (sc.abort) return;
    const fn_bytes = sc.e.buf[sc.fn_start..sc.fn_end];
    const sites = &sc.sites;
    const n_sites = sc.n_sites;
    const sinks = &sc.sinks;
    const prefix_buf = &sc.prefix_buf;
    var n_sinks: usize = 0;
    var prefix_buf_len: usize = 0;

    if (sc.max_seen_nest + opt_max_sinks < 120 and n_sites > 0) {
        // 1) `$sink_hb` (outermost, result i32): packed `((pc - pc_base) << 8) | code`
        const hb_best = findBestPcBase(sites[0..n_sites], .hb, 0x00ff_ffff);
        if (hb_best.count >= 2 and n_sinks < opt_max_sinks) {
            var orig_hb_bytes: usize = 0;
            var new_hb_bytes: usize = 36;
            for (sites[0..n_sites]) |s| {
                if (s.kind != .hb) continue;
                if (s.pc < hb_best.base or s.pc - hb_best.base > 0x00ff_ffff) continue;
                const packed_u: u32 = @truncate(((s.pc - hb_best.base) << 8) | s.code);
                const packed_i: i32 = @bitCast(packed_u);
                orig_hb_bytes += s.end - s.start;
                new_hb_bytes += 1 + slebLen64(packed_i) + 2;
            }
            var pref_bonus: usize = 0;
            if (orig_hb_bytes <= new_hb_bytes) {
                for (sites[0..n_sites], 0..) |s, si_a| {
                    if (s.kind != .hb or s.prefix_start == 0) continue;
                    if (s.pc < hb_best.base or s.pc - hb_best.base > 0x00ff_ffff) continue;
                    const ps = fn_bytes[s.prefix_start..s.start];
                    var dup_before = false;
                    for (sites[0..si_a]) |prev| {
                        if (prev.kind == .hb and prev.prefix_start != 0 and
                            prev.pc >= hb_best.base and prev.pc - hb_best.base <= 0x00ff_ffff and
                            std.mem.eql(u8, fn_bytes[prev.prefix_start..prev.start], ps))
                        {
                            dup_before = true;
                            break;
                        }
                    }
                    if (dup_before) pref_bonus += ps.len -| 8;
                }
            }
            if (orig_hb_bytes + pref_bonus > new_hb_bytes) {
                const hb_sink_idx: i8 = @intCast(n_sinks);
                sinks[n_sinks] = .{ .kind = .hb, .pc_base = hb_best.base };
                n_sinks += 1;
                for (sites[0..n_sites]) |*s| {
                    if (s.kind != .hb) continue;
                    if (s.pc < hb_best.base or s.pc - hb_best.base > 0x00ff_ffff) continue;
                    const packed_u: u32 = @truncate(((s.pc - hb_best.base) << 8) | s.code);
                    s.sink_idx = hb_sink_idx;
                    s.packed_arg = @bitCast(packed_u);
                }
            }
        }

        // 2) `$sink_v2_xfer` (result i32): packed `tc | (pos << 8)`
        var v2_cnt: usize = 0;
        var v2_orig: usize = 0;
        var v2_new: usize = 18;
        for (sites[0..n_sites]) |s| {
            if (s.kind != .v2_xfer) continue;
            v2_cnt += 1;
            v2_orig += s.end - s.start;
            v2_new += 1 + slebLen64(@as(i32, @intCast(s.code))) + 2;
        }
        if (v2_cnt >= 3 and v2_orig > v2_new and n_sinks < opt_max_sinks) {
            const v2_sink_idx: i8 = @intCast(n_sinks);
            sinks[n_sinks] = .{ .kind = .v2_xfer };
            n_sinks += 1;
            for (sites[0..n_sites]) |*s| {
                if (s.kind != .v2_xfer) continue;
                s.sink_idx = v2_sink_idx;
                s.packed_arg = @intCast(s.code);
            }
        }

        // 3) `$sink_span` (result i32): packed `(pc_words << 18) | (len_m1 << 6) | k`
        if (sc.has_span_locals and n_sinks < opt_max_sinks) {
            const sp_best = findBestPcBase(sites[0..n_sites], .span, 0xfffc);
            if (sp_best.count >= 2) {
                var sp_orig: usize = 0;
                var sp_new: usize = 70;
                for (sites[0..n_sites]) |s| {
                    if (s.kind != .span) continue;
                    if (s.pc < sp_best.base or s.pc - sp_best.base > 0xfffc) continue;
                    const pc_w: u32 = @truncate((s.pc - sp_best.base) >> 2);
                    const packed_u: u32 = (pc_w << 18) | (@as(u32, s.extra) << 6) | @as(u32, s.code);
                    sp_orig += s.end - s.start;
                    sp_new += 1 + slebLen64(@as(i32, @bitCast(packed_u))) + 2;
                }
                if (sp_orig > sp_new) {
                    const span_sink_idx: i8 = @intCast(n_sinks);
                    sinks[n_sinks] = .{ .kind = .span, .pc_base = sp_best.base };
                    n_sinks += 1;
                    for (sites[0..n_sites]) |*s| {
                        if (s.kind != .span) continue;
                        if (s.pc < sp_best.base or s.pc - sp_best.base > 0xfffc) continue;
                        const pc_w: u32 = @truncate((s.pc - sp_best.base) >> 2);
                        const packed_u: u32 = (pc_w << 18) | (@as(u32, s.extra) << 6) | @as(u32, s.code);
                        s.sink_idx = span_sink_idx;
                        s.packed_arg = @bitCast(packed_u);
                    }
                }
            }
        }

        // 4) Up to 3 duplicated straight-line cold-exit prefix sinks (`$sink_p0..p2`).
        const pcands = &sc.pcands;
        var n_pcands: usize = 0;
        for (sites[0..n_sites]) |s| {
            if (s.prefix_start == 0 or s.sink_idx < 0) continue;
            const outer: u8 = @intCast(s.sink_idx);
            if (sinks[outer].kind != .hb and sinks[outer].kind != .v2_xfer) continue;
            const pslice = fn_bytes[s.prefix_start..s.start];
            var found = false;
            for (pcands[0..n_pcands]) |*pcand| {
                if (pcand.outer == outer and std.mem.eql(u8, fn_bytes[pcand.start..pcand.end], pslice)) {
                    pcand.count += 1;
                    found = true;
                    break;
                }
            }
            if (!found and n_pcands < pcands.len) {
                pcands[n_pcands] = .{ .start = s.prefix_start, .end = s.start, .outer = outer, .count = 1, .gain = 0 };
                n_pcands += 1;
            }
        }
        for (pcands[0..n_pcands]) |*pcand| {
            if (pcand.count >= 2) {
                const plen: i32 = @intCast(pcand.end - pcand.start);
                pcand.gain = (@as(i32, pcand.count) - 1) * plen - 8;
            }
        }
        while (n_sinks < opt_max_sinks) {
            var best_i: ?usize = null;
            var best_g: i32 = 0;
            for (pcands[0..n_pcands], 0..) |pcand, idx| {
                const plen: usize = pcand.end - pcand.start;
                if (pcand.gain > best_g and prefix_buf_len + plen <= prefix_buf.len) {
                    best_g = pcand.gain;
                    best_i = idx;
                }
            }
            const bi = best_i orelse break;
            const chosen = pcands[bi];
            pcands[bi].gain = 0;
            const pslice = fn_bytes[chosen.start..chosen.end];
            const pb_start = prefix_buf_len;
            @memcpy(prefix_buf[pb_start .. pb_start + pslice.len], pslice);
            prefix_buf_len += pslice.len;
            const p_sink_idx: i8 = @intCast(n_sinks);
            sinks[n_sinks] = .{
                .kind = .prefix,
                .chain_to = chosen.outer,
                .prefix_start = @intCast(pb_start),
                .prefix_end = @intCast(prefix_buf_len),
            };
            n_sinks += 1;
            for (sites[0..n_sites]) |*s| {
                if (s.prefix_start == 0 or s.sink_idx != @as(i8, @intCast(chosen.outer))) continue;
                if (std.mem.eql(u8, fn_bytes[s.prefix_start..s.start], pslice)) {
                    s.start = s.prefix_start;
                    s.sink_idx = p_sink_idx;
                }
            }
        }
    }

    var n_active: usize = 0;
    for (sites[0..n_sites]) |s| {
        if (s.sink_idx >= 0) {
            sites[n_active] = s;
            n_active += 1;
        }
    }
    sc.n_active = n_active;
    sc.n_sinks = n_sinks;
    sc.prefix_buf_len = prefix_buf_len;
}

fn isSingleRun32(x: u32) bool {
    if (x == 0) return false;
    const z = x +% (x & (~x +% 1));
    return (z & (z -% 1)) == 0;
}

fn isSingleRun64(x: u64) bool {
    if (x == 0) return false;
    const z = x +% (x & (~x +% 1));
    return (z & (z -% 1)) == 0;
}

/// True when `val` is a single-instruction ARM64 immediate (arithmetic `imm12` /
/// `imm12 << 12`, logical bitmask immediate, or single `MOVZ`/`MOVN` 16-bit
/// halfword). Keeping these inline avoids long-lived prologue constant-pool
/// locals that increase Cranelift `regalloc2` pressure and block ISLE immediate
/// fusion (e.g. `and w, w, #0x3fff0`).
fn isCheapArm64Imm(val: i64, is_i32: bool) bool {
    if (is_i32) {
        const s: i32 = @truncate(val);
        const a: u32 = @abs(s);
        if (a <= 4095 or ((a & 0xfff) == 0 and (a >> 12) <= 4095)) return true;
        const x: u32 = @bitCast(s);
        const nx = ~x;
        if (x == 0 or nx == 0 or isSingleRun32(x) or isSingleRun32(nx)) return true;
        if ((x & 0x0000_ffff) == 0 or (x & 0xffff_0000) == 0) return true;
        if ((nx & 0x0000_ffff) == 0 or (nx & 0xffff_0000) == 0) return true;
        return false;
    }
    const a: u64 = @abs(val);
    if (a <= 4095 or ((a & 0xfff) == 0 and (a >> 12) <= 4095)) return true;
    const x: u64 = @bitCast(val);
    const nx = ~x;
    if (x == 0 or nx == 0 or isSingleRun64(x) or isSingleRun64(nx)) return true;
    var nz_x: u8 = 0;
    var nz_nx: u8 = 0;
    inline for (0..4) |h| {
        if (((x >> (h * 16)) & 0xffff) != 0) nz_x += 1;
        if (((nx >> (h * 16)) & 0xffff) != 0) nz_nx += 1;
    }
    return nz_x <= 1 or nz_nx <= 1;
}

fn optPhaseConstPool(raw: *anyopaque) void {
    const sc: *OptScratch = @ptrCast(@alignCast(raw));
    if (sc.abort) return;
    const e = sc.e;
    const fn_start = sc.fn_start;
    const fn_len = sc.fn_len;
    const fn_bytes = e.buf[fn_start..sc.fn_end];
    const active_sites = sc.sites[0..sc.n_active];
    const ctab = &sc.ctab;
    var n_ctab: usize = sc.n_ctab;
    var has_peephole = sc.has_peephole;

    // When `n_sinks == 0` (`active_sites` is empty), `optPhaseScan` already collected
    // exact `ctab` and `has_peephole` in a single pass — skip the redundant rescan!
    if (sc.n_sinks > 0) {
        n_ctab = 0;
        has_peephole = false;
        var z32: Z32Tracker = .{};
        var after_uncond = false;
        var si: usize = 0;
        var cp = sc.code_start;
        while (cp < fn_len) {
            while (si < active_sites.len and active_sites[si].end <= cp) si += 1;
            if (si < active_sites.len and cp == active_sites[si].start) {
                cp = active_sites[si].end;
                si += 1;
                z32.resetAll();
                after_uncond = true;
                continue;
            }
            const insn = decodeInsn(fn_bytes, cp, fn_len) orelse break;
            cp = insn.end;
            if (after_uncond and insn.op == W.br) {
                has_peephole = true;
                continue;
            }
            const is_patched = (insn.op == W.i64_const or insn.op == W.i32_const) and isPatchedOffFast(sc, fn_start + insn.start + 1);
            if (insn.start >= sc.exit_open and !is_patched and (insn.op == W.i64_const or insn.op == W.i32_const)) {
                addConstEntry(ctab, &n_ctab, insn.val, insn.op == W.i32_const);
            }
            if (!has_peephole) {
                const limit: usize = if (si < active_sites.len) active_sites[si].start else fn_len;
                if (matchesPeepholeAt(fn_bytes, insn, cp, limit, (z32.stk & 1) != 0, is_patched)) {
                    has_peephole = true;
                }
            }
            after_uncond = switch (insn.op) {
                W.br, W.br_table, W.@"return", W.return_call, 0x13, 0x00 => true,
                else => false,
            };
            z32.step(insn, is_patched);
        }

        for (sc.sinks[0..sc.n_sinks]) |sk| {
            if (sk.kind != .prefix) continue;
            var pp: usize = sk.prefix_start;
            while (pp < sk.prefix_end) {
                const insn = decodeInsn(&sc.prefix_buf, pp, sk.prefix_end) orelse break;
                pp = insn.end;
                if (insn.op == W.i64_const or insn.op == W.i32_const) {
                    addConstEntry(ctab, &n_ctab, insn.val, insn.op == W.i32_const);
                }
            }
        }
    }

    const max_c64: usize = if (e.fast_jit) 4 else 8;
    const max_c32: usize = if (e.fast_jit) 2 else 4;
    var n_pool64: usize = 0;
    var n_pool32: usize = 0;
    var next_local: u32 = sc.total_locals;

    while (n_pool64 < max_c64) {
        var best_i: ?usize = null;
        var best_save: i32 = 0;
        const idx_len: i32 = @intCast(ulebLen32(next_local));
        for (ctab[0..n_ctab], 0..) |ce, idx| {
            if (ce.is_i32 or ce.count < 3) continue;
            const sl: i32 = @intCast(slebLen64(ce.val));
            const save = @as(i32, ce.count) * (1 + sl) - ((1 + sl + 1 + idx_len) + @as(i32, ce.count) * (1 + idx_len));
            if (save > best_save) {
                best_save = save;
                best_i = idx;
            }
        }
        const bi = best_i orelse break;
        sc.pool64[n_pool64] = ctab[bi];
        sc.pool64[n_pool64].local_idx = @intCast(next_local);
        n_pool64 += 1;
        next_local += 1;
        ctab[bi].count = 0;
    }
    while (n_pool32 < max_c32) {
        var best_i: ?usize = null;
        var best_save: i32 = 0;
        const idx_len: i32 = @intCast(ulebLen32(next_local));
        for (ctab[0..n_ctab], 0..) |ce, idx| {
            if (!ce.is_i32 or ce.count < 3) continue;
            const sl: i32 = @intCast(slebLen64(ce.val));
            const save = @as(i32, ce.count) * (1 + sl) - ((1 + sl + 1 + idx_len) + @as(i32, ce.count) * (1 + idx_len));
            if (save > best_save) {
                best_save = save;
                best_i = idx;
            }
        }
        const bi = best_i orelse break;
        sc.pool32[n_pool32] = ctab[bi];
        sc.pool32[n_pool32].local_idx = @intCast(next_local);
        n_pool32 += 1;
        next_local += 1;
        ctab[bi].count = 0;
    }

    sc.n_pool64 = n_pool64;
    sc.n_pool32 = n_pool32;
    sc.has_peephole = has_peephole;
}

const OptSinkEmitCtx = struct {
    sc: *OptScratch,
    out: *usize,
};

fn optEmitSinkBodiesPhase(raw: *anyopaque) void {
    const sctx: *OptSinkEmitCtx = @ptrCast(@alignCast(raw));
    const sc = sctx.sc;
    const out = sctx.out;
    const e = sc.e;
    const n_sinks = sc.n_sinks;
    const p64 = sc.pool64[0..sc.n_pool64];
    const p32 = sc.pool32[0..sc.n_pool32];

    // Normal fall-through from original `$exit` body skips all `n_sinks` sinks.
    e.buf[out.*] = W.br;
    out.* += 1;
    writeUlebBuf(e.buf, out, n_sinks);

    var j_rev: usize = n_sinks;
    while (j_rev > 0) {
        j_rev -= 1;
        e.buf[out.*] = W.end;
        out.* += 1;
        const sk = sc.sinks[j_rev];
        switch (sk.kind) {
            .hb => {
                e.buf[out.*] = W.i64_ext_u;
                out.* += 1;
                writeLocBuf(e.buf, out, W.local_tee, sc.l_npc_id);
                writeK64Buf(e.buf, out, 0xff);
                e.buf[out.*] = W.i64_and;
                out.* += 1;
                writeLocBuf(e.buf, out, W.local_set, sc.l_code_id);
                writeLocBuf(e.buf, out, W.local_get, sc.l_npc_id);
                writeK64Buf(e.buf, out, 8);
                e.buf[out.*] = W.i64_shr_u;
                out.* += 1;
                if (sk.pc_base != 0) {
                    if (findConstInPool(p64, p32, @bitCast(sk.pc_base), false)) |cloc| {
                        writeLocBuf(e.buf, out, W.local_get, cloc);
                    } else {
                        writeK64Buf(e.buf, out, sk.pc_base);
                    }
                    e.buf[out.*] = W.i64_add;
                    out.* += 1;
                }
                writeLocBuf(e.buf, out, W.local_set, sc.l_npc_id);
                if (j_rev > 0) {
                    e.buf[out.*] = W.br;
                    out.* += 1;
                    writeUlebBuf(e.buf, out, j_rev);
                }
            },
            .v2_xfer => {
                e.buf[out.*] = W.i64_ext_u;
                out.* += 1;
                writeLocBuf(e.buf, out, W.local_set, sc.l_next_id);
                writeK64Buf(e.buf, out, jc.code_done + 6);
                writeLocBuf(e.buf, out, W.local_set, sc.l_code_id);
                if (j_rev > 0) {
                    e.buf[out.*] = W.br;
                    out.* += 1;
                    writeUlebBuf(e.buf, out, j_rev);
                }
            },
            .span => {
                // Stack: [i32: (pc_words << 18) | (len_m1 << 6) | k]
                e.buf[out.*] = W.i64_ext_u;
                out.* += 1;
                writeLocBuf(e.buf, out, W.local_set, sc.l_npc_id);
                // Store `(((len_m1 & 4095) + (va & 4095)) >> 12)` into `cpu->span_flag`
                // directly on the stack (no clobber of `span_e32`, never raw `l_va`).
                writeLocBuf(e.buf, out, W.local_get, sc.span_cpu32);
                writeLocBuf(e.buf, out, W.local_get, sc.l_npc_id);
                writeK64Buf(e.buf, out, 6);
                e.buf[out.*] = W.i64_shr_u;
                out.* += 1;
                e.buf[out.*] = W.i32_wrap;
                out.* += 1;
                writeK32Buf(e.buf, out, 4095);
                e.buf[out.*] = W.i32_and;
                out.* += 1;
                if (sc.span_from_va) {
                    writeLocBuf(e.buf, out, W.local_get, sc.l_va_id);
                    e.buf[out.*] = W.i32_wrap;
                    out.* += 1;
                } else {
                    writeLocBuf(e.buf, out, W.local_get, sc.span_e32);
                }
                writeK32Buf(e.buf, out, 4095);
                e.buf[out.*] = W.i32_and;
                out.* += 1;
                e.buf[out.*] = W.i32_add;
                out.* += 1;
                writeK32Buf(e.buf, out, 12);
                e.buf[out.*] = W.i32_shr_u;
                out.* += 1;
                e.buf[out.*] = W.i32_store;
                out.* += 1;
                writeUlebBuf(e.buf, out, 2);
                writeUlebBuf(e.buf, out, sc.span_flag_off);
                writeLocBuf(e.buf, out, W.local_get, sc.l_npc_id);
                writeK64Buf(e.buf, out, 63);
                e.buf[out.*] = W.i64_and;
                out.* += 1;
                writeLocBuf(e.buf, out, W.local_set, sc.l_code_id);
                writeLocBuf(e.buf, out, W.local_get, sc.l_npc_id);
                writeK64Buf(e.buf, out, 18);
                e.buf[out.*] = W.i64_shr_u;
                out.* += 1;
                writeK64Buf(e.buf, out, 2);
                e.buf[out.*] = W.i64_shl;
                out.* += 1;
                if (sk.pc_base != 0) {
                    if (findConstInPool(p64, p32, @bitCast(sk.pc_base), false)) |cloc| {
                        writeLocBuf(e.buf, out, W.local_get, cloc);
                    } else {
                        writeK64Buf(e.buf, out, sk.pc_base);
                    }
                    e.buf[out.*] = W.i64_add;
                    out.* += 1;
                }
                writeLocBuf(e.buf, out, W.local_set, sc.l_npc_id);
                if (j_rev > 0) {
                    e.buf[out.*] = W.br;
                    out.* += 1;
                    writeUlebBuf(e.buf, out, j_rev);
                }
            },
            .prefix => {
                var pp: usize = sk.prefix_start;
                while (pp < sk.prefix_end) {
                    const pi = decodeInsn(&sc.prefix_buf, pp, sk.prefix_end).?;
                    pp = pi.end;
                    if (pi.op == W.i64_const or pi.op == W.i32_const) {
                        if (findConstInPool(p64, p32, pi.val, pi.op == W.i32_const)) |cloc| {
                            writeLocBuf(e.buf, out, W.local_get, cloc);
                            continue;
                        }
                    }
                    const ilen = pi.end - pi.start;
                    @memcpy(e.buf[out.* .. out.* + ilen], sc.prefix_buf[pi.start..pi.end]);
                    out.* += ilen;
                }
                e.buf[out.*] = W.br;
                out.* += 1;
                writeUlebBuf(e.buf, out, j_rev - 1 - sk.chain_to);
            },
        }
    }
}

fn optPhaseRewrite(raw: *anyopaque) void {
    const sc: *OptScratch = @ptrCast(@alignCast(raw));
    if (sc.abort) return;
    const n_sinks = sc.n_sinks;
    const n_pool64 = sc.n_pool64;
    const n_pool32 = sc.n_pool32;
    if (n_sinks == 0 and n_pool64 == 0 and n_pool32 == 0 and !sc.has_peephole) return;

    const e = sc.e;
    const fn_start = sc.fn_start;
    const fn_end = sc.fn_end;
    const fn_len = sc.fn_len;
    const exit_open = sc.exit_open;
    const exit_close = sc.exit_close;
    const active_sites = sc.sites[0..sc.n_active];
    const p64 = sc.pool64[0..n_pool64];
    const p32 = sc.pool32[0..n_pool32];

    const extra_groups: usize = @as(usize, @intFromBool(n_pool64 > 0)) + @as(usize, @intFromBool(n_pool32 > 0));
    const max_prefix_grow: usize = 6 + (n_pool64 + n_pool32) * 14 + n_sinks * 2 + 16;
    const slack: usize = @min(sc.free_tail, max_prefix_grow + 64);
    if (slack < max_prefix_grow) return;

    const src_start = fn_start + slack;
    const src_end = fn_end + slack;
    std.mem.copyBackwards(u8, e.buf[src_start..src_end], e.buf[fn_start..fn_end]);

    var out: usize = fn_start;

    // 1) Emit updated local declarations (original groups + trailing const-pool groups).
    writeUlebBuf(e.buf, &out, sc.ng + extra_groups);
    var ng_skip: usize = 0;
    _ = readUleb(e.buf[src_start..src_end], &ng_skip, fn_len);
    const orig_groups_len = sc.code_start - ng_skip;
    @memcpy(e.buf[out .. out + orig_groups_len], e.buf[src_start + ng_skip .. src_start + sc.code_start]);
    out += orig_groups_len;
    if (n_pool64 > 0) {
        writeUlebBuf(e.buf, &out, n_pool64);
        e.buf[out] = W.i64_t;
        out += 1;
    }
    if (n_pool32 > 0) {
        writeUlebBuf(e.buf, &out, n_pool32);
        e.buf[out] = W.i32_t;
        out += 1;
    }

    // 2) Stream instructions from `src_start + code_start .. src_end` into `e.buf[out..]`.
    var hint_idx: usize = e.fn_hint_start;
    var op_patched: u32 = 0;
    var kb_patched: u32 = 0;
    var si: usize = 0;
    var cur_nest: u32 = 0;
    var in_exit = false;
    var emitted_sinks = false;
    var z32: Z32Tracker = .{};
    var after_uncond = false;

    var rp: usize = sc.code_start;
    while (rp < fn_len) {
        if (rp == exit_open and (n_pool64 > 0 or n_pool32 > 0)) {
            for (p64) |ce| {
                writeK64Buf(e.buf, &out, @bitCast(ce.val));
                writeLocBuf(e.buf, &out, W.local_set, ce.local_idx);
            }
            for (p32) |ce| {
                writeK32Buf(e.buf, &out, @intCast(ce.val));
                writeLocBuf(e.buf, &out, W.local_set, ce.local_idx);
            }
            z32.resetAll();
            after_uncond = false;
        }

        if (si < active_sites.len and rp == active_sites[si].start) {
            const site = active_sites[si];
            si += 1;
            const j: u32 = @intCast(site.sink_idx);
            const depth: u32 = (@as(u32, site.orig_nest) - 1) + (@as(u32, @intCast(n_sinks)) - 1 - j);
            writeK32Buf(e.buf, &out, site.packed_arg);
            e.buf[out] = W.br;
            out += 1;
            writeUlebBuf(e.buf, &out, depth);
            rp = site.end;
            z32.resetAll();
            after_uncond = true;
            continue;
        }

        if (rp == exit_close and n_sinks > 0 and !emitted_sinks) {
            emitted_sinks = true;
            var sctx: OptSinkEmitCtx = .{ .sc = sc, .out = &out };
            const sink_phases = [_]PhaseFn{&optEmitSinkBodiesPhase};
            runPhases(&sink_phases, &sctx);
            z32.resetAll();
            after_uncond = false;
        }

        const src = e.buf[src_start..src_end];
        const insn = decodeInsn(src, rp, fn_len).?;
        const old_rel = insn.start;
        const old_abs = fn_start + old_rel;
        rp = insn.end;

        if (sc.has_peephole) {
            // Dead unreachable trailing `br <n>` right after an unconditional terminator
            // (`br`, `br_table`, `return`, `return_call`, `return_call_indirect`, `unreachable`).
            if (after_uncond and insn.op == W.br) {
                const has_hint_cur = hint_idx < e.nhints and (readHintRaw(e, hint_idx) & 0x7fff) == old_rel;
                if (!has_hint_cur) continue;
            }

            // Sound intra-basic-block peephole pass (strictly shrinking, preserves hints/patches):
            // Check `insn.op` and 1-byte `src[rp]` first so 90%+ of instructions never call `decodeInsn`!
            const limit: usize = if (si < active_sites.len) active_sites[si].start else fn_len;
            if (rp < limit) {
                const next_op = src[rp];
                const may_match = switch (insn.op) {
                    W.i64_ext_u, W.i64_ext_s => next_op == W.i32_wrap,
                    W.i32_wrap => (z32.stk & 1) != 0 and next_op == W.i64_ext_u,
                    W.local_set => next_op == W.local_get,
                    W.i64_const => insn.val == 0 and (next_op == W.i64_eq or next_op == W.i64_ne),
                    W.i32_const => insn.val == 0 and (next_op == W.i32_eq or next_op == W.i32_ne),
                    else => false,
                };
                if (may_match) {
                    const has_hint_here = hint_idx < e.nhints and ((readHintRaw(e, hint_idx) & 0x7fff) == old_rel or (readHintRaw(e, hint_idx) & 0x7fff) == rp);
                    if (!has_hint_here) {
                        if ((insn.op == W.i64_ext_u or insn.op == W.i64_ext_s) and next_op == W.i32_wrap) {
                            rp += 1;
                            z32.stk &= ~@as(u32, 1);
                            after_uncond = false;
                            continue;
                        }
                        if (insn.op == W.i32_wrap and next_op == W.i64_ext_u and (z32.stk & 1) != 0) {
                            rp += 1;
                            after_uncond = false;
                            continue;
                        }
                        if (insn.op == W.local_set and next_op == W.local_get) {
                            var np = rp + 1;
                            if (readUleb(src, &np, limit)) |nval| {
                                if (@as(i64, @bitCast(nval)) == insn.val) {
                                    writeLocBuf(e.buf, &out, W.local_tee, @truncate(@as(u64, @bitCast(insn.val))));
                                    rp = np;
                                    z32.setLoc(insn.val, (z32.stk & 1) != 0);
                                    after_uncond = false;
                                    continue;
                                }
                            }
                        }
                        if ((insn.op == W.i64_const or insn.op == W.i32_const) and insn.val == 0 and !isPatchedOffFast(sc, old_abs + 1)) {
                            const is_i64 = insn.op == W.i64_const;
                            const eq_op: u8 = if (is_i64) W.i64_eq else W.i32_eq;
                            const ne_op: u8 = if (is_i64) W.i64_ne else W.i32_ne;
                            const eqz_op: u8 = if (is_i64) W.i64_eqz else W.i32_eqz;
                            if (next_op == eq_op) {
                                e.buf[out] = eqz_op;
                                out += 1;
                                rp += 1;
                                z32.stk &= ~@as(u32, 1);
                                after_uncond = false;
                                continue;
                            }
                            if (next_op == ne_op and rp + 1 < limit and src[rp + 1] == W.i32_eqz) {
                                const has_hint_third = hint_idx < e.nhints and (readHintRaw(e, hint_idx) & 0x7fff) == rp + 1;
                                if (!has_hint_third) {
                                    e.buf[out] = eqz_op;
                                    out += 1;
                                    rp += 2;
                                    z32.stk &= ~@as(u32, 1);
                                    after_uncond = false;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
        }

        if (hint_idx < e.nhints) {
            const hraw = readHintRaw(e, hint_idx);
            if ((hraw & 0x7fff) == old_rel) {
                const new_rel: u16 = @intCast(out - fn_start);
                writeHintRaw(e, hint_idx, new_rel | (hraw & 0x8000));
                hint_idx += 1;
            }
        }

        var is_patched = false;
        if (sc.has_op_patch and insn.op == W.i32_const and old_abs + 1 >= sc.patch_lo and old_abs + 1 <= sc.patch_hi) {
            if (e.rg) |rg| {
                for (rg.op_patch[0..rg.n], 0..) |*op_p, mi| {
                    const bit = @as(u32, 1) << @intCast(mi);
                    if ((op_patched & bit) == 0 and op_p.* == old_abs + 1) {
                        op_p.* = out + 1;
                        op_patched |= bit;
                        is_patched = true;
                    }
                }
            }
        } else if (sc.has_kb_patch and insn.op == W.i64_const and old_abs + 1 >= sc.patch_lo and old_abs + 1 <= sc.patch_hi) {
            for (e.kb_patch[0..e.n_kb_patch], 0..) |*kb_p, ki| {
                const bit = @as(u32, 1) << @intCast(ki);
                if ((kb_patched & bit) == 0 and kb_p.* == old_abs + 1) {
                    kb_p.* = out + 1;
                    kb_patched |= bit;
                    is_patched = true;
                }
            }
        }

        if (sc.has_peephole) {
            z32.step(insn, is_patched);
            after_uncond = switch (insn.op) {
                W.br, W.br_table, W.@"return", W.return_call, 0x13, 0x00 => true,
                else => false,
            };
        }

        if (!is_patched and old_rel >= exit_open and (insn.op == W.i64_const or insn.op == W.i32_const)) {
            if (findConstInPool(p64, p32, insn.val, insn.op == W.i32_const)) |cloc| {
                writeLocBuf(e.buf, &out, W.local_get, cloc);
                continue;
            }
        }

        if (in_exit and n_sinks > 0 and (insn.op == W.br or insn.op == W.br_if)) {
            const d: u32 = @truncate(@as(u64, @bitCast(insn.val)));
            e.buf[out] = insn.op;
            out += 1;
            writeUlebBuf(e.buf, &out, if (d >= cur_nest - 1) d + n_sinks else d);
            continue;
        }
        if (in_exit and n_sinks > 0 and insn.op == W.br_table) {
            var tp: usize = insn.start + 1;
            const cnt = readUleb(src, &tp, insn.end).?;
            e.buf[out] = W.br_table;
            out += 1;
            writeUlebBuf(e.buf, &out, cnt);
            var ti: u64 = 0;
            while (ti <= cnt) : (ti += 1) {
                const d: u32 = @truncate(readUleb(src, &tp, insn.end).?);
                writeUlebBuf(e.buf, &out, if (d >= cur_nest - 1) d + n_sinks else d);
            }
            continue;
        }

        const ilen = insn.end - insn.start;
        if (ilen == 1) {
            e.buf[out] = insn.op;
            out += 1;
        } else if (ilen == 2) {
            e.buf[out] = src[insn.start];
            e.buf[out + 1] = src[insn.start + 1];
            out += 2;
        } else {
            @memcpy(e.buf[out .. out + ilen], src[insn.start..insn.end]);
            out += ilen;
        }

        switch (insn.op) {
            W.block, W.loop, W.@"if" => {
                cur_nest += 1;
                if (old_rel == exit_open) {
                    in_exit = true;
                    for (0..n_sinks) |_| {
                        e.buf[out] = W.block;
                        e.buf[out + 1] = W.i32_t;
                        out += 2;
                    }
                }
            },
            W.end => {
                if (cur_nest > 0) {
                    cur_nest -= 1;
                    if (old_rel == exit_close) in_exit = false;
                }
            },
            else => {},
        }
        std.debug.assert(out <= src_start + rp);
    }

    std.debug.assert(hint_idx == e.nhints);
    e.pos = out;
    if (sc.is_v1) e.patch(fn_start - 5);
}

noinline fn optimizeFnBody(e: *Emit) void {
    if (!e.ok) return;
    const fn_start = e.x.locals_at;
    const fn_end = e.pos;
    if (fn_start == 0 or fn_end <= fn_start + 16) return;
    const fn_len = fn_end - fn_start;
    if (fn_len > 0x7f00) return;

    const hints_start = jc.buf_size - 2 * e.nhints;
    if (fn_end > hints_start) return;
    const free_tail = hints_start - fn_end;
    if (free_tail < 256) return;

    const fn_bytes = e.buf[fn_start..fn_end];
    var lp: usize = 0;
    const ng = readUleb(fn_bytes, &lp, fn_len) orelse return;
    if (ng > 8) return;
    const extra_params: u32 = if (e.x.lm.active) e.x.lm.v2_n_extra_params else 0;
    var total_locals: u32 = 4 + extra_params; // params 0..3 + optional v2 Reg-ABI params
    for (0..@intCast(ng)) |_| {
        const cnt = readUleb(fn_bytes, &lp, fn_len) orelse return;
        if (lp >= fn_len) return;
        lp += 1; // valtype
        total_locals += @truncate(cnt);
    }
    const code_start = lp;
    if (total_locals > 400 or code_start >= fn_len) return;

    comptime {
        std.debug.assert(@sizeOf(OptScratch) <= @sizeOf(ir_mod.IrBuf));
        std.debug.assert(@alignOf(OptScratch) <= @alignOf(ir_mod.IrBuf));
    }
    e.x.ir_cached = false;
    const sc: *OptScratch = @ptrCast(@alignCast(&e.x.ir));
    sc.e = e;
    sc.fn_start = fn_start;
    sc.fn_end = fn_end;
    sc.fn_len = fn_len;
    sc.free_tail = free_tail;
    sc.ng = ng;
    sc.total_locals = total_locals;
    sc.code_start = code_start;
    sc.l_npc_id = if (e.x.lm.active and e.x.lm.map[cm.l_npc] != locals_mod.invalid)
        e.x.lm.map[cm.l_npc]
    else
        cm.l_npc;
    sc.l_code_id = if (e.x.lm.active and e.x.lm.map[cm.l_code] != locals_mod.invalid)
        e.x.lm.map[cm.l_code]
    else
        cm.l_code;
    sc.l_va_id = if (e.x.lm.active and e.x.lm.map[cm.l_va] != locals_mod.invalid)
        e.x.lm.map[cm.l_va]
    else
        cm.l_va;
    sc.l_next_id = if (e.x.lm.active and e.x.lm.map[cm.l_region] != locals_mod.invalid)
        e.x.lm.map[cm.l_region]
    else
        cm.l_region;
    sc.span_flag_off = if (jc.enabled) jc.jit_off + @offsetOf(jc.State, "span_flag") else 0;
    sc.is_v1 = (e.body == 0);
    sc.abort = false;
    sc.n_sites = 0;
    sc.n_active = 0;
    sc.exit_open = 0;
    sc.exit_close = 0;
    sc.max_seen_nest = 0;
    sc.span_cpu32 = 0;
    sc.span_e32 = 0;
    sc.span_from_va = false;
    sc.has_span_locals = false;
    sc.n_sinks = 0;
    sc.prefix_buf_len = 0;
    sc.n_pool64 = 0;
    sc.n_pool32 = 0;
    sc.n_ctab = 0;
    sc.has_peephole = false;
    var patch_lo: usize = std.math.maxInt(usize);
    var patch_hi: usize = 0;
    var has_op_patch = false;
    var has_kb_patch = false;
    if (e.rg) |rg| {
        for (rg.op_patch[0..rg.n]) |p| {
            if (p >= fn_start and p < fn_end) {
                has_op_patch = true;
                if (p < patch_lo) patch_lo = p;
                if (p > patch_hi) patch_hi = p;
            }
        }
    }
    for (e.kb_patch[0..e.n_kb_patch]) |p| {
        if (p >= fn_start and p < fn_end) {
            has_kb_patch = true;
            if (p < patch_lo) patch_lo = p;
            if (p > patch_hi) patch_hi = p;
        }
    }
    sc.patch_lo = patch_lo;
    sc.patch_hi = patch_hi;
    sc.has_op_patch = has_op_patch;
    sc.has_kb_patch = has_kb_patch;

    const phases = [_]PhaseFn{
        &optPhaseScan,
        &optPhaseSelectSinks,
        &optPhaseConstPool,
        &optPhaseRewrite,
    };
    runPhases(&phases, sc);
}

fn load(e: *Emit, opc: u8, alignment: u8, slot: u8, l: u32) void {
    e.ptrX();
    e.mem(opc, alignment, cm.off(slot));
    e.set(l);
}
fn store(e: *Emit, opc: u8, alignment: u8, slot: u8, l: u32) void {
    e.ptrX();
    e.get(l);
    e.mem(opc, alignment, cm.off(slot));
}

pub const EntryKills = struct {
    x: u32 = 0,
    v: u32 = 0,
    flags: bool = false,
};

/// True iff op `o` falls through to `generic()` (which can emit a `pc +% 4`
/// `regionSide` exit on code-invalidation return value 2).
pub fn isGenericFallback(e: *Emit, o: Op) bool {
    return family(o.h) == .none and mem.isGenericCall(e, o);
}

/// True iff block `blk` with prefix `o` emits `.rodata` immutability guards
/// before op 0 (which may `handBack(0, blk.pc)` before any register write).
pub fn memberHasRoGuards(e: *Emit, blk: *const Block, o: []const Op) bool {
    var tmp_ro: alu.RoPlan = .{};
    alu.planRoFolds(e, blk, o, &tmp_ro);
    return tmp_ro.n_guards > 0;
}

/// Exact write-only registers (never read before being written) guaranteed
/// written before any normal exit (`bcond_x`/`cbz_x`/`tbz_x`/`svc`) or
/// `generic()` spill in an acyclic single-member block `o`.
pub fn computeWriteOnly(e: *Emit, blk: *const Block, o: []const Op) EntryKills {
    if (o.len == 0) return .{};
    if (atomic.findNextLlsc(e, blk, o, 0) != null) return .{};
    var read_x: u32 = 0;
    var write_x: u32 = 0;
    var read_v: u32 = 0;
    var write_v: u32 = 0;
    var read_f = false;
    var write_f = false;
    for (o) |op| {
        if (isGenericFallback(e, op)) break;
        const fam = family(op.h);
        const u = usage(op);
        read_x |= u.read & ~write_x;
        read_v |= u.vread & ~write_v;
        if (u.flags_read and !write_f) read_f = true;
        if (fam == .branch and (op.h == .bcond_x or op.h == .cbz_x or op.h == .tbz_x)) break;
        if (fam == .none) {
            if (gen.decode(op.aux())) |f| {
                if (f.kind == .svc) break;
            }
        }
        write_x |= u.write;
        write_v |= u.vwrite;
        if (u.flags_write) write_f = true;
    }
    return .{
        .x = write_x & ~read_x,
        .v = if (e.x.fp_has_vec) 0 else (write_v & ~read_v),
        .flags = write_f and !read_f,
    };
}

/// Strictly inside a cold `handBack(eff_k, pc)` branch of an acyclic
/// single-member function: reload any write-only register omitted from the
/// prologue that has not yet been written by `e.x.member[0..eff_k]` so the
/// shared epilogue writes back its original untouched value.
pub fn restoreColdWo(e: *Emit, eff_k: usize) void {
    const wo = e.x.wo_cold;
    if (wo.x == 0 and wo.v == 0 and !wo.flags) return;
    const lim = @min(eff_k, e.x.member.len);
    var wx: u32 = 0;
    var wv: u32 = 0;
    var wf = false;
    for (e.x.member[0..lim]) |op| {
        const u = usage(op);
        wx |= u.write;
        wv |= u.vwrite;
        if (u.flags_write) wf = true;
    }
    const need_x = wo.x & ~wx;
    const need_v = wo.v & ~wv;
    const need_f = wo.flags and !wf;
    if (need_x == 0 and need_v == 0 and !need_f) return;
    for (0..32) |s| {
        if (need_x & (@as(u32, 1) << @intCast(s)) != 0) {
            load(e, W.i64_load, 3, @intCast(s), cm.local(@intCast(s)));
        }
    }
    for (0..32) |n| {
        if (need_v & (@as(u32, 1) << @intCast(n)) != 0) cm.loadV(e, @intCast(n));
    }
    if (need_f) load(e, W.i64_load32_u, 2, O.nzcv_slot, cm.l_nzcv);
}

fn loadRegs(e: *Emit, use: Use, kill: EntryKills) void {
    const live = (use.read | use.write) & ~kill.x;
    for (0..32) |s| {
        if (live & (@as(u32, 1) << @intCast(s)) != 0) load(e, W.i64_load, 3, @intCast(s), cm.local(@intCast(s)));
    }
    const vlive = (use.vread | use.vwrite) & ~kill.v;
    for (0..32) |n| {
        if (vlive & (@as(u32, 1) << @intCast(n)) != 0) cm.loadV(e, @intCast(n));
    }
    if (use.tpidr_read or use.tpidr_write) load(e, W.i64_load, 3, O.tpidr_slot, cm.local(O.tpidr_slot));
    // regs.nzcv is the low half of its slot (fpcr the high half).
    if ((use.flags_read or use.flags_write) and !kill.flags) load(e, W.i64_load32_u, 2, O.nzcv_slot, cm.l_nzcv);
}

pub fn prologue(e: *Emit, use: Use) void {
    if (comptime jc.ir_only) unreachable;
    // Exact `entryKills` / `wo_cold` trimming is performed by `jitcore.zig`
    // before calling `prologue` for single-block, v1 region, and v2 clusters.
    loadRegs(e, use, .{});
}

pub fn epilogue(e: *Emit, use: Use) void {
    if (comptime jc.ir_only) unreachable;
    for (0..32) |s| {
        if (use.write & (@as(u32, 1) << @intCast(s)) != 0) store(e, W.i64_store, 3, @intCast(s), cm.local(@intCast(s)));
    }
    for (0..32) |n| {
        if (use.vwrite & (@as(u32, 1) << @intCast(n)) != 0) cm.storeV(e, @intCast(n));
    }
    if (use.tpidr_write) store(e, W.i64_store, 3, O.tpidr_slot, cm.local(O.tpidr_slot));
    if (use.flags_write) store(e, W.i64_store32, 2, O.nzcv_slot, cm.l_nzcv);
    mem.fillExit(e);
}

pub const selfLoop = branch.selfLoop;
pub const targets = branch.targets;
pub const directTargets = branch.directTargets;
pub const isSvcOp = branch.isSvcOp;
pub const clusterEdges = branch.clusterEdges;
pub const memberTail = branch.memberTail;
pub const indirect = branch.indirect;

const a64_off = jc.priv_off + @offsetOf(@FieldType(Cpu, "priv"), "a64");

/// Push an i32, nonzero when compiled code must stop at this block or
/// member start: an interrupt is pending (*irqp), or, where several CPUs
/// exist (tier.multi_cpu), another CPU invalidated code since this one last
/// caught up (tier.zig, code coherence: the global code epoch, through the
/// pointer in a64.epoch_ptr, differs from a64.seen_epoch). Called at every
/// self-loop back edge and checked member entry, which `run` cannot see.
pub fn poll(e: *Emit) void {
    if (comptime jc.ir_only) unreachable;
    e.irqWord();
    if (!tier.multi_cpu or e.up) return;
    if (builtin.is_test or e.relocatable) {
        // Unit tests redirect `a64.epoch_ptr`, and relocatable modules avoid baking static addresses.
        e.ptrCpu();
        e.mem(W.i64_load, 3, a64_off + @offsetOf(state.Priv, "epoch_ptr"));
        e.addr();
        e.mem(W.i64_load, 3, 0);
    } else if (e.mem32) {
        // A plain load on a shared memory too (tier.epochNow says why).
        e.k32(0);
        e.mem(W.i64_load, 3, tier.epochAddr());
    } else {
        e.k64(tier.epochAddr());
        e.mem(W.i64_load, 3, 0);
    }
    e.ptrCpu();
    e.mem(W.i64_load, 3, a64_off + @offsetOf(state.Priv, "seen_epoch"));
    e.op(W.i64_ne);
    e.op(W.i32_or);
}

test {
    _ = gen;
    _ = atomic;
    _ = vec;
    _ = crc;
    _ = alu;
    _ = bits;
    _ = mem;
    _ = branch;
    _ = @import("opt.zig");
}

test "a64 jit: every op kind has one family" {
    inline for (@typeInfo(H).@"enum".fields) |f| {
        const h: H = @enumFromInt(f.value);
        try std.testing.expect((family(h) == .none) == (h == .generic));
    }
}

// ---- `generic` calls (kindtest.zig) -------------------------------------------------

const kt = @import("kindtest.zig");

/// Words that decode to `generic` ops of every class `jitGeneric` meets on
/// the image (scalar FP moves, compares, converts and arithmetic, AdvSIMD
/// DUP/MOVI/UMOV/INS, MRS/MSR of FPCR, FPSR and NZCV, CNTVCT (handed back),
/// DMB, exclusives on the data pages, the unmapped one (a fault: handed
/// back) and misaligned, a reserved FP word (ILLEGAL: handed back)), with
/// CMP and B.cond around them so that lazy flags meet the call and its
/// FCMP, and DC ZVA over the code page when it is writable (a store into
/// decoded code: the block ends after it).
fn genGeneric(r: std.Random, out: []u32, pc: u64) usize {
    _ = pc;
    const d = kt.dst(r);
    const n = kt.anyReg(r) & 31;
    const vd = r.uintLessThan(u32, 32);
    const vn = r.uintLessThan(u32, 32);
    const vm = r.uintLessThan(u32, 32);
    const ex: u32 = 20 + r.uintLessThan(u32, 4); // x20..x22 aligned data, x23 unmapped
    // The words that end a program (faults, ILLEGAL) are rarer.
    const sel = r.uintLessThan(u32, 64);
    out[0] = switch (if (sel < 24) sel else sel % 22) {
        0 => 0x9e67_0000 | (n << 5) | vd, // fmov dN, xN
        1 => 0x9e66_0000 | (vn << 5) | d, // fmov xD, dN
        2 => 0x1e27_0000 | (n << 5) | vd, // fmov sD, wN
        3 => @as(u32, if (r.boolean()) 0x1e60_2800 else 0x1ee0_2800) | (vm << 16) | (vn << 5) | vd, // fadd d, fadd h (FP16: an interpreter call)
        4 => 0x1e20_0800 | (vm << 16) | (vn << 5) | vd, // fmul s
        5 => 0x1e60_2010 | (vm << 16) | (vn << 5), // fcmpe d
        6 => 0x9e62_0000 | (n << 5) | vd, // scvtf dD, xN
        7 => 0x9e78_0000 | (vn << 5) | d, // fcvtzs xD, dN
        8 => 0x1e60_0c00 | (vm << 16) | (r.uintLessThan(u32, 16) << 12) | (vn << 5) | vd, // fcsel d
        9 => 0x4e01_0c00 | (n << 5) | vd, // dup vD.16b, wN
        10 => 0x6f00_e400 | vd, // movi vD.2d, #0
        11 => 0x4e18_3c00 | (vn << 5) | d, // umov xD, vN.d[1]
        12 => 0x4e18_1c00 | (n << 5) | vd, // mov vD.d[1], xN
        13 => 0xd53b_4400 | d, // mrs xD, fpcr
        14 => 0xd51b_4420 | (n & 30), // msr fpsr, xN
        15 => 0xd53b_4200 | d, // mrs xD, nzcv
        16 => 0xd51b_4200 | d, // msr nzcv, xD
        17 => 0xd53b_e040 | d, // mrs xD, cntvct_el0
        18 => 0xd503_3bbf, // dmb ish
        19 => 0xc85f_fc00 | (ex << 5) | d, // ldaxr xD, [xEX]
        20 => 0xc800_fc00 | (r.uintLessThan(u32, 19) << 16) | (ex << 5) | kt.anyReg(r) & 30, // stlxr wS, xT, [xEX]
        21 => 0x885f_7c00 | ((20 + r.uintLessThan(u32, 3)) << 5) | d, // ldxr wD, [x20..22]
        22 => 0x1ea0_2800 | (vm << 16) | (vn << 5) | vd, // fadd, ftype 10: ILLEGAL
        else => 0xd50b_7420 | 19, // dc zva, x19 (the code page)
    };
    var i: usize = 1;
    switch (r.uintLessThan(u32, 4)) {
        0 => { // cmp xN, xM before
            out[i] = out[0];
            out[0] = 0xeb00_001f | (kt.anyReg(r) << 16) | ((kt.anyReg(r) & 30) << 5);
            i += 1;
        },
        1 => { // b.cond over one word after
            out[i] = 0x5400_0040 | r.uintLessThan(u32, 14);
            out[i + 1] = kt.movi(r);
            i += 2;
        },
        2 => {
            out[i] = kt.movi(r);
            i += 1;
        },
        else => {},
    }
    return i;
}

/// The forms generic.zig translates inline, every field at random (so
/// also their reserved and untranslated neighbours, which are calls), with
/// MSR FPCR (FZ set at random: FCMP hands back) and the same CMP / B.cond
/// surroundings as `genGeneric`.
fn genFast(r: std.Random, out: []u32, pc: u64) usize {
    const d = if (r.uintLessThan(u32, 8) == 0) 31 else kt.dst(r);
    const n = kt.anyReg(r);
    const vd = r.uintLessThan(u32, 32);
    const vn = r.uintLessThan(u32, 32);
    const vm = if (r.boolean()) vn else r.uintLessThan(u32, 32);
    const q = r.uintLessThan(u32, 2) << 30;
    out[0] = switch (r.uintLessThan(u32, 14)) {
        0 => 0x1e26_0000 | (vn << 5) | d, // fmov wD, sN
        1 => 0x1e27_0000 | (n << 5) | vd, // fmov sD, wN
        2 => 0x9e66_0000 | (vn << 5) | d, // fmov xD, dN
        3 => 0x9e67_0000 | (n << 5) | vd, // fmov dD, xN
        4 => 0x9eae_0000 | (vn << 5) | d, // fmov xD, vN.d[1]
        5 => 0x9eaf_0000 | (n << 5) | vd, // fmov vD.d[1], xN
        6, 7 => blk: { // DUP (general), INS (general), UMOV: any imm5
            const imm4: u32 = switch (r.uintLessThan(u32, 3)) {
                0 => 1,
                1 => 3,
                else => 7,
            };
            const rn = if (imm4 == 7) vn else n;
            const rd = if (imm4 == 7) d else vd;
            break :blk 0x0e00_0400 | q | (r.uintLessThan(u32, 32) << 16) | (imm4 << 11) | (rn << 5) | rd;
        },
        8 => 0x0f00_0400 | q | (r.uintLessThan(u32, 2) << 29) | (r.uintLessThan(u32, 8) << 16) | (r.uintLessThan(u32, 16) << 12) |
            (if (r.uintLessThan(u32, 16) == 0) @as(u32, 1) << 11 else 0) | (r.uintLessThan(u32, 32) << 5) | vd, // MOVI, MVNI, ORR, BIC, FMOV
        9 => 0x0e20_1c00 | q | (r.uintLessThan(u32, 2) << 29) | (r.uintLessThan(u32, 4) << 22) | (vm << 16) | (vn << 5) | vd, // AND .. BIF
        10, 11 => 0x1e20_2000 | (r.uintLessThan(u32, 2) << 22) | (vm << 16) | (vn << 5) | (r.uintLessThan(u32, 4) << 3), // FCMP(E) S/D, reg or #0
        12 => @as(u32, switch (r.uintLessThan(u32, 4)) { // MRS
            0 => 0xd53b_4400,
            1 => 0xd53b_4420,
            2 => 0xd53b_4200,
            else => 0xd53b_00e0,
        }) | d,
        else => 0xd51b_4400 | n, // msr fpcr, xN
    };
    var i: usize = 1;
    switch (r.uintLessThan(u32, 4)) {
        0 => {
            out[i] = out[0];
            out[0] = 0xeb00_001f | (kt.anyReg(r) << 16) | ((kt.anyReg(r) & 30) << 5);
            i += 1;
        },
        1 => {
            out[i] = 0x5400_0040 | r.uintLessThan(u32, 14);
            out[i + 1] = kt.movi(r);
            i += 2;
        },
        2 => {
            out[i] = kt.movi(r);
            i += 1;
        },
        else => {},
    }
    _ = pc;
    return i;
}

/// Scalar FP that generic.zig translates with a fast path and an
/// interpreter call (FADD, FSUB, FMUL, FDIV, FSQRT, FMAX, FMIN, FMAXNM,
/// FMINNM, FMADD, FMSUB, FNMADD, FNMSUB, SCVTF, UCVTF, FCVTZS, FCVTZU,
/// FCVT) or without one (FMOV, FABS, FNEG, FMOV (immediate),
/// FCSEL), on V0..V7 so that results feed later ops, and the operands
/// they meet: edge FP values put into a register by MOVZ/MOVK and FMOV
/// (zeros, denormals, the smallest and largest normals, values next to
/// powers of two, infinities, quiet and signalling NaNs, either sign; a
/// value of one precision read as the other is mostly a denormal or zero,
/// operands that the fast path takes with a normal result), integers next
/// to 2^24, 2^53, 2^31, 2^63 and 2^64 for the conversions, FPCR with RMode,
/// FZ and DN at random (the fast path needs RNE and no FZ) and FPSR with or
/// without IXC (the hot path needs it set; FMADD, and double
/// FMUL/FDIV/FSQRT with a non-zero result, take the fast path only then),
/// and after half the ops the flags they set (MRS FPSR into a register,
/// then MSR FPSR, XZR). FADD, FSUB, FMUL and FDIV are 3 in 22 picks;
/// SCVTF/UCVTF and FCVTZS/FCVTZU come in both forms (integer in X or in V).
fn genFp(r: std.Random, out: []u32, pc: u64) usize {
    _ = pc;
    const v = struct {
        fn reg(rr: std.Random) u32 {
            return rr.uintLessThan(u32, 8);
        }
    };
    const vd = v.reg(r);
    const vn = v.reg(r);
    const vm = v.reg(r);
    const ftype: u32 = r.uintLessThan(u32, 2) << 22; // single, double
    const x9: u32 = 9;
    switch (r.uintLessThan(u32, 23)) {
        0, 1, 2 => { // an edge value into Vd: top 16 bits by MOVZ, low bits by MOVK
            const dbl = r.boolean();
            const exps = [_]u32{ 0, 1, 2, 3, 579, 580, 581, 0x3fe, 0x3ff, 0x400, 0x41e, 0x41f, 0x433, 0x434, 0x43e, 0x453, 1459, 1460, 1461, 0x7fd, 0x7fe, 0x7ff };
            const sexps = [_]u32{ 0, 1, 2, 3, 0x7e, 0x7f, 0x80, 0x96, 0x97, 0xfd, 0xfe, 0xff };
            const sign: u32 = r.uintLessThan(u32, 2) << 15;
            if (dbl) {
                const e = exps[r.uintLessThan(usize, exps.len)];
                const top: u32 = sign | (e << 4) | switch (r.uintLessThan(u32, 4)) {
                    0 => 0,
                    1 => 8, // quiet bit
                    2 => 15,
                    else => r.uintLessThan(u32, 16),
                };
                out[0] = 0xd2e0_0000 | (top << 5) | x9; // movz x9, #top, lsl 48
                const low: u32 = switch (r.uintLessThan(u32, 4)) {
                    0 => 0,
                    1 => 1,
                    2 => 0xffff,
                    else => r.uintLessThan(u32, 65536),
                };
                out[1] = 0xf280_0000 | (low << 5) | x9; // movk x9, #low
                out[2] = 0x9e67_0000 | (x9 << 5) | vd; // fmov dD, x9
            } else {
                const e = sexps[r.uintLessThan(usize, sexps.len)];
                const top: u32 = sign | (e << 7) | switch (r.uintLessThan(u32, 4)) {
                    0 => 0,
                    1 => 0x40, // quiet bit
                    2 => 0x7f,
                    else => r.uintLessThan(u32, 128),
                };
                out[0] = 0x52a0_0000 | (top << 5) | x9; // movz w9, #top, lsl 16
                const low: u32 = switch (r.uintLessThan(u32, 3)) {
                    0 => 0,
                    1 => 1,
                    else => r.uintLessThan(u32, 65536),
                };
                out[1] = 0x7280_0000 | (low << 5) | x9; // movk w9, #low
                out[2] = 0x1e27_0000 | (x9 << 5) | vd; // fmov sD, w9
            }
            return 3;
        },
        3 => { // an integer next to a precision or range limit into x9
            const tops = [_]u32{ 0x0000, 0x0020, 0x001f, 0x0100, 0x00ff, 0x7fff, 0x8000, 0xffff, 0x4000 };
            out[0] = 0xd2e0_0000 | (tops[r.uintLessThan(usize, tops.len)] << 5) | x9; // movz x9, #t, lsl 48
            out[1] = 0xf280_0000 | (@as(u32, switch (r.uintLessThan(u32, 3)) {
                0 => 0,
                1 => 1,
                else => r.uintLessThan(u32, 65536),
            }) << 5) | x9;
            out[2] = 0xf2a0_0000 | (r.uintLessThan(u32, 65536) << 5) | x9; // movk x9, #r, lsl 16
            return 3;
        },
        4 => { // FPCR: mostly 0, else RMode / FZ / DN at random
            const fc: u32 = if (r.uintLessThan(u32, 3) != 0) 0 else (r.uintLessThan(u32, 8) << 6) | (r.uintLessThan(u32, 2) << 9); // of FPCR >> 16
            out[0] = 0xd2a0_0000 | (fc << 5) | x9; // movz x9, #fc, lsl 16
            out[1] = 0xd51b_4400 | x9; // msr fpcr, x9
            return 2;
        },
        5 => { // FPSR: 0, IXC, or everything
            const fs: u32 = switch (r.uintLessThan(u32, 3)) {
                0 => 0,
                1 => 0x10,
                else => 0x9f,
            };
            out[0] = 0xd280_0000 | (fs << 5) | x9;
            out[1] = 0xd51b_4420 | x9; // msr fpsr, x9
            return 2;
        },
        6, 7, 8 => out[0] = 0x1e20_0800 | ftype | (vm << 16) | (r.uintLessThan(u32, 4) << 12) | (vn << 5) | vd, // fmul, fdiv, fadd, fsub
        9 => out[0] = 0x1e20_4800 | ftype | (vm << 16) | (r.uintLessThan(u32, 4) << 12) | (vn << 5) | vd, // fmax, fmin, fmaxnm, fminnm
        10 => out[0] = 0x1f00_0000 | ftype | (r.uintLessThan(u32, 2) << 21) | (vm << 16) | (r.uintLessThan(u32, 2) << 15) | (v.reg(r) << 10) | (vn << 5) | vd, // fmadd, fmsub, fnmadd, fnmsub
        11 => out[0] = 0x1e20_4000 | ftype | (r.uintLessThan(u32, 4) << 15) | (vn << 5) | vd, // fmov, fabs, fneg, fsqrt
        12 => out[0] = switch (r.uintLessThan(u32, 3)) {
            0 => 0x1e62_4000 | (vn << 5) | vd, // fcvt sD, dN
            1 => 0x1e22_c000 | (vn << 5) | vd, // fcvt dD, sN
            else => 0x1ee2_4000 | (r.uintLessThan(u32, 2) << 15) | (vn << 5) | vd, // fcvt sD, hN / dD, hN
        },
        13 => out[0] = 0x1e20_1000 | ftype | (r.uintLessThan(u32, 256) << 13) | vd, // fmov (immediate)
        14 => { // fcsel after a compare
            out[0] = 0xeb00_001f | (kt.anyReg(r) << 16) | ((kt.anyReg(r) & 30) << 5);
            out[1] = 0x1e20_0c00 | ftype | (vm << 16) | (r.uintLessThan(u32, 16) << 12) | (vn << 5) | vd;
            return 2;
        },
        15 => out[0] = 0x1e22_0000 | (r.uintLessThan(u32, 2) << 31) | ftype | (r.uintLessThan(u32, 2) << 16) | ((if (r.boolean()) x9 else kt.anyReg(r)) << 5) | vd, // scvtf, ucvtf
        // The scalar AdvSIMD forms (the integer in a V register).
        16 => {
            // half the time an integer from x9 (case 3's edge values) first
            if (r.boolean()) {
                out[0] = (if (ftype != 0) @as(u32, 0x9e67_0000) else 0x1e27_0000) | (x9 << 5) | vn; // fmov dN, x9 / sN, w9
                out[1] = 0x5e21_d800 | (r.uintLessThan(u32, 2) << 29) | ftype | (vn << 5) | vd; // scvtf, ucvtf
                return 2;
            }
            out[0] = 0x5e21_d800 | (r.uintLessThan(u32, 2) << 29) | ftype | (vn << 5) | vd;
        },
        17 => out[0] = 0x5ea1_b800 | (r.uintLessThan(u32, 2) << 29) | ftype | (vn << 5) | vd, // fcvtzs, fcvtzu (scalar AdvSIMD)
        18 => out[0] = 0x1e20_0400 | ftype | (vm << 16) | (r.uintLessThan(u32, 16) << 12) | (vn << 5) | r.uintLessThan(u32, 32), // fccmp/e
        19 => out[0] = 0x1e24_0000 | (r.uintLessThan(u32, 2) << 16) | (vn << 5) | kt.anyReg(r), // fcvtas/u Wd, Sn
        22 => out[0] = 0x1e7e_0000 | (vn << 5) | (if (r.boolean()) kt.dst(r) else 31), // fjcvtzs wD, dN
        else => out[0] = 0x1e38_0000 | (r.uintLessThan(u32, 2) << 31) | ftype | (r.uintLessThan(u32, 2) << 16) | (vn << 5) | (if (r.uintLessThan(u32, 8) == 0) 31 else kt.dst(r)), // fcvtzs, fcvtzu (20, 21)
    }
    // Half the time the flags of this op alone: FPSR into a register, then
    // cleared (the end state alone hides a flag that a later op sets too).
    if (r.boolean()) {
        out[1] = 0xd53b_4420 | kt.dst(r); // mrs xD, fpsr
        out[2] = 0xd51b_4420 | 31; // msr fpsr, xzr
        return 3;
    }
    return 1;
}

/// Fused multiply-adds (FMADD, FMSUB, FNMADD, FNMSUB; S and D) over operands
/// whose fused and unfused results differ: the error of a product, x * y -
/// fl(x * y) (FMUL into the addend register, then the FMA), significands
/// at random next to 1 and other powers of two (MOVZ/MOVK, FMOV), exact
/// cancellations of small values (FMOV immediate), signed zeros (FMOV from
/// XZR, FNEG), between `genFp`'s words (edge values with NaN payloads,
/// denormals and infinities, random FPCR, FPSR); FPSR mostly with IXC set,
/// which the hot path needs. After half the FMAs FPSR is read into a
/// register, then set to IXC alone (any other flag an FMA raised shows
/// next time) or cleared.
fn genFma(r: std.Random, out: []u32, pc: u64) usize {
    const vreg = struct {
        fn f(rr: std.Random) u32 {
            return rr.uintLessThan(u32, 8);
        }
    }.f;
    const vd = vreg(r);
    const vn = vreg(r);
    const vm = vreg(r);
    const va = vreg(r);
    const dbl = r.boolean();
    const ftype: u32 = @as(u32, @intFromBool(dbl)) << 22;
    const x9: u32 = 9;
    const fma = 0x1f00_0000 | ftype | (r.uintLessThan(u32, 2) << 21) | (vm << 16) | (r.uintLessThan(u32, 2) << 15) | (va << 10) | (vn << 5);
    var i: usize = 0;
    switch (r.uintLessThan(u32, 12)) {
        0, 1 => return genFp(r, out, pc),
        2 => { // FPSR: IXC, mostly
            out[0] = 0xd280_0000 | ((if (r.uintLessThan(u32, 4) == 0) @as(u32, 0) else 0x10) << 5) | x9;
            out[1] = 0xd51b_4420 | x9; // msr fpsr, x9
            return 2;
        },
        3, 4 => { // a significand at random, exponent next to 0 or at an edge, into Vd
            const sign: u32 = r.uintLessThan(u32, 2) << 15;
            if (dbl) {
                const exps = [_]u32{ 0x3ff, 0x3ff, 0x3fe, 0x400, 0x3c9, 0x001, 0x002, 0x7fe, 0x000 };
                const e = exps[r.uintLessThan(usize, exps.len)];
                out[0] = 0xd2e0_0000 | ((sign | (e << 4) | r.uintLessThan(u32, 16)) << 5) | x9; // movz x9, #top, lsl 48
                out[1] = 0xf2c0_0000 | (r.uintLessThan(u32, 65536) << 5) | x9; // movk x9, #r, lsl 32
                out[2] = 0xf2a0_0000 | (r.uintLessThan(u32, 65536) << 5) | x9; // movk x9, #r, lsl 16
                out[3] = 0x9e67_0000 | (x9 << 5) | vd; // fmov dD, x9
                return 4;
            }
            const exps = [_]u32{ 0x7f, 0x7f, 0x7e, 0x80, 0x66, 0x01, 0x02, 0xfe, 0x00 };
            const e = exps[r.uintLessThan(usize, exps.len)];
            out[0] = 0x52a0_0000 | ((sign | (e << 7) | r.uintLessThan(u32, 128)) << 5) | x9; // movz w9, #top, lsl 16
            out[1] = 0x7280_0000 | (r.uintLessThan(u32, 65536) << 5) | x9; // movk w9, #r
            out[2] = 0x1e27_0000 | (x9 << 5) | vd; // fmov sD, w9
            return 3;
        },
        5 => { // +0.0 or -0.0 into Vd
            out[0] = (if (dbl) @as(u32, 0x9e67_0000) else 0x1e27_0000) | (31 << 5) | vd; // fmov dD, xzr / sD, wzr
            if (r.boolean()) return 1;
            out[1] = 0x1e21_4000 | ftype | (vd << 5) | vd; // fneg
            return 2;
        },
        6 => { // a small exact value (FMOV immediate)
            out[0] = 0x1e20_1000 | ftype | (r.uintLessThan(u32, 256) << 13) | vd;
            return 1;
        },
        7, 8, 9 => { // the product's error: Va = fl(Vn * Vm), then the FMA
            out[0] = 0x1e20_0800 | ftype | (vm << 16) | (vn << 5) | va; // fmul
            i = 1;
        },
        else => {},
    }
    out[i] = fma | vd;
    i += 1;
    if (r.boolean()) {
        out[i] = 0xd53b_4420 | kt.dst(r); // mrs xD, fpsr
        if (r.uintLessThan(u32, 3) == 0) {
            out[i + 1] = 0xd51b_4420 | 31; // msr fpsr, xzr
            return i + 2;
        }
        out[i + 1] = 0xd280_0200 | x9; // movz x9, #0x10 (IXC)
        out[i + 2] = 0xd51b_4420 | x9; // msr fpsr, x9
        return i + 3;
    }
    return i;
}

/// Integer loads into XZR (ops.xzrLoad: generic in the tier, the load kind
/// in the JIT): LDP/LDPSW with Rt or Rt2 = XZR (offset, pre, post), LDR
/// X/W/B/H/SW (unsigned offset, pre, post, register offset) and LDR
/// (literal) into XZR, from a base set by ADD on any data page, the
/// read-only one, the unmapped one, at page ends and misaligned; the
/// other register of a pair now and then the base.
fn genXzrLoad(r: std.Random, out: []u32, pc: u64) usize {
    _ = pc;
    const a: u32 = 25 + r.uintLessThan(u32, 3);
    const b: u32 = switch (r.uintLessThan(u32, 10)) {
        0 => 23,
        1 => 24,
        2 => 31,
        else => 20 + r.uintLessThan(u32, 3),
    };
    const off: u32 = switch (r.uintLessThan(u32, 4)) {
        0 => 4096 - 8 - 64 * r.uintLessThan(u32, 2), // the page end (x21, x22 sit mid-page: 2048 more)
        1 => r.uintLessThan(u32, 64),
        else => 8 * r.uintLessThan(u32, 32),
    };
    out[0] = 0x9100_0000 | ((off & 0xfff) << 10) | (b << 5) | a; // add xA, xB, #off
    const n = if (r.uintLessThan(u32, 8) == 0) 31 else a;
    const other = if (r.uintLessThan(u32, 6) == 0) n else kt.dst(r);
    const imm7 = r.uintLessThan(u32, 8) -% 4 & 0x7f;
    const imm9 = (r.uintLessThan(u32, 64) -% 32) & 0x1ff;
    const pairs = [_]u32{ 0xa940_0000, 0xa8c0_0000, 0xa9c0_0000, 0x2940_0000, 0x28c0_0000, 0x29c0_0000, 0x6940_0000, 0x68c0_0000, 0x69c0_0000 };
    out[1] = switch (r.uintLessThan(u32, 8)) {
        0, 1, 2, 3 => blk: {
            const w = pairs[r.uintLessThan(usize, pairs.len)] | (imm7 << 15) | (n << 5);
            break :blk if (r.boolean()) w | (31 << 10) | other else w | (other << 10) | 31;
        },
        4 => @as(u32, switch (r.uintLessThan(u32, 5)) {
            0 => 0xf940_0000,
            1 => 0xb940_0000,
            2 => 0x3940_0000,
            3 => 0x7940_0000,
            else => 0xb980_0000,
        }) | (r.uintLessThan(u32, 8) << 10) | (n << 5) | 31, // ldr xzr/wzr, [xN, #imm]
        5 => (if (r.boolean()) @as(u32, 0xf840_0400) else 0xf840_0c00) | (imm9 << 12) | (n << 5) | 31, // post, pre
        6 => 0xf860_6800 | (kt.anyReg(r) << 16) | (n << 5) | 31, // ldr xzr, [xN, xM]
        else => 0x5800_0000 | (r.uintLessThan(u32, 64) << 5) | 31, // ldr xzr, literal
    };
    return 2;
}

/// Scalar FP forms off their fast paths (generic.zig `fpSlow`, through
/// opexec.jitFp) over V0..V5 holding mostly NaN, infinite and tiny values
/// (vec.specialFp, FMOV): FADD, FSUB, FMUL, FDIV, FNMUL, FMAX/FMIN(NM),
/// FSQRT, FMADD/FMSUB/FNMADD/FNMSUB, FRINT*, FCVT (S to D, D to S; H to S
/// and D from half edge values under AHP, FZ16, FZ, DN), FCMP/
/// FCMPE (register and #0.0), FCCMP/FCCMPE; FPCR mostly 0 (else FZ, DN or a
/// rounding mode), FPSR mostly IXC alone, read back with NZCV after half
/// the ops and set to IXC again.
fn genFpSpecial(r: std.Random, out: []u32, pc: u64) usize {
    _ = pc;
    const vd = r.uintLessThan(u32, 6);
    const vn = r.uintLessThan(u32, 6);
    const vm = r.uintLessThan(u32, 6);
    const dbl = r.boolean();
    const ftype: u32 = @as(u32, @intFromBool(dbl)) << 22;
    const x9: u32 = 9;
    switch (r.uintLessThan(u32, 18)) {
        0, 1, 2, 3, 4 => {
            vec.specialFp(r, out, dbl);
            out[2] = (if (dbl) @as(u32, 0x9e67_0000) else 0x1e27_0000) | (x9 << 5) | vd; // fmov dD, x9 / sD, w9
            return 3;
        },
        5 => {
            const fc: u32 = if (r.uintLessThan(u32, 4) != 0) 0 else switch (r.uintLessThan(u32, 5)) {
                0 => 1 << 8,
                1 => 1 << 9,
                else => r.uintLessThan(u32, 4) << 6,
            };
            out[0] = 0xd2a0_0000 | (fc << 5) | x9; // movz x9, #fc, lsl 16
            out[1] = 0xd51b_4400 | x9; // msr fpcr, x9
            return 2;
        },
        6 => {
            out[0] = 0xd280_0000 | (@as(u32, switch (r.uintLessThan(u32, 5)) {
                0 => 0,
                1 => 0x9f,
                else => 0x10,
            }) << 5) | x9;
            out[1] = 0xd51b_4420 | x9; // msr fpsr, x9
            return 2;
        },
        7, 8 => out[0] = 0x1e20_0800 | ftype | (vm << 16) | (r.uintLessThan(u32, 4) << 12) | (vn << 5) | vd, // fmul, fdiv, fadd, fsub
        9 => out[0] = 0x1e20_8800 | ftype | (vm << 16) | (vn << 5) | vd, // fnmul
        10 => out[0] = 0x1e20_4800 | ftype | (vm << 16) | (r.uintLessThan(u32, 4) << 12) | (vn << 5) | vd, // fmax, fmin, fmaxnm, fminnm
        11 => out[0] = 0x1e21_c000 | ftype | (vn << 5) | vd, // fsqrt
        12 => out[0] = 0x1f00_0000 | ftype | (r.uintLessThan(u32, 2) << 21) | (vm << 16) | (r.uintLessThan(u32, 2) << 15) | (r.uintLessThan(u32, 6) << 10) | (vn << 5) | vd, // fmadd, fmsub, fnmadd, fnmsub
        13 => out[0] = 0x1e24_4000 | ftype | (([_]u32{ 0, 1, 2, 3, 4, 6, 7 })[r.uintLessThan(usize, 7)] << 15) | (vn << 5) | vd, // frint[npmzaxi]
        14 => {
            if (r.boolean()) {
                out[0] = if (r.boolean()) 0x1e62_4000 | (vn << 5) | vd else 0x1e22_c000 | (vn << 5) | vd; // fcvt sD, dN / dD, sN
            } else { // FPCR (AHP, FZ16, FZ, DN), a half edge value into Vn, fcvt sD/dD, hN, FPSR read
                const fc = vec.pick(r, u32, &.{ 0, 1 << 10, 1 << 3, 1 << 8, 1 << 9, (1 << 10) | (1 << 9), (1 << 10) | (1 << 8) | (1 << 3) });
                const h = vec.pick(r, u32, &.{ 0x0000, 0x0001, 0x03ff, 0x0400, 0x0401, 0x3c00, 0x3555, 0x7bff, 0x7c00, 0x7c01, 0x7dff, 0x7e00, 0x7fff, r.uintLessThan(u32, 0x8000) }) | (r.uintLessThan(u32, 2) << 15);
                out[0] = 0xd2a0_0000 | (fc << 5) | x9; // movz x9, #fc, lsl 16
                out[1] = 0xd51b_4400 | x9; // msr fpcr, x9
                out[2] = 0x5280_0000 | (h << 5) | x9; // movz w9, #h
                out[3] = 0x1e27_0000 | (x9 << 5) | vn; // fmov sN, w9
                out[4] = 0x1ee2_4000 | (r.uintLessThan(u32, 2) << 15) | (vn << 5) | vd; // fcvt sD, hN / dD, hN
                out[5] = 0xd53b_4420 | kt.dst(r); // mrs xD, fpsr
                return 6;
            }
        },
        15, 16 => { // fcmp/fcmpe (register or #0.0), NZCV read
            const zero = r.boolean();
            out[0] = 0x1e20_2000 | ftype | ((if (zero) 0 else vm) << 16) | (vn << 5) | (r.uintLessThan(u32, 2) << 4) | (@as(u32, @intFromBool(zero)) << 3);
            out[1] = 0xd53b_4200 | kt.dst(r); // mrs xD, nzcv
            return 2;
        },
        else => { // fccmp/fccmpe after an integer compare, NZCV read
            out[0] = 0xeb00_001f | (kt.anyReg(r) << 16) | ((kt.anyReg(r) & 30) << 5); // cmp
            out[1] = 0x1e20_0400 | ftype | (vm << 16) | (r.uintLessThan(u32, 16) << 12) | (vn << 5) | (r.uintLessThan(u32, 2) << 4) | r.uintLessThan(u32, 16);
            out[2] = 0xd53b_4200 | kt.dst(r); // mrs xD, nzcv
            return 3;
        },
    }
    if (r.boolean()) {
        out[1] = 0xd53b_4420 | kt.dst(r); // mrs xD, fpsr
        out[2] = 0xd280_0200 | x9; // movz x9, #0x10 (IXC)
        out[3] = 0xd51b_4420 | x9; // msr fpsr, x9
        return 4;
    }
    return 1;
}

test "a64 jit: generic, NaN, infinite and tiny operands" {
    try kt.kind(.generic, genFpSpecial, .{ .rounds = 400, .words = 48 });
    try kt.kind(.generic, genFpSpecial, .{ .seed = 2, .rounds = 400, .words = 48 });
}

test "a64 jit: generic, loads into XZR" {
    try kt.kind(.generic, genXzrLoad, .{});
    try kt.kind(.generic, genXzrLoad, .{ .warm_tlb = true, .seed = 2, .words = 60 });
}

test "a64 jit: generic, scalar FP fast paths" {
    try kt.kind(.generic, genFp, .{ .rounds = 400, .words = 48 });
    try kt.kind(.generic, genFp, .{ .seed = 2, .rounds = 400, .words = 48 });
}

test "a64 jit: generic, fused multiply-add" {
    try kt.kind(.generic, genFma, .{ .rounds = 400, .words = 48 });
    try kt.kind(.generic, genFma, .{ .seed = 2, .rounds = 400, .words = 48 });
}

test "a64 jit: generic, inline forms" {
    try kt.kind(.generic, genFast, .{});
    try kt.kind(.generic, genFast, .{ .seed = 2, .words = 60 });
}

test "a64 jit: generic" {
    try kt.kind(.generic, genGeneric, .{});
    try kt.kind(.generic, genGeneric, .{ .warm_tlb = true, .seed = 2 });
    try kt.kind(.generic, genGeneric, .{ .rwx_code = true, .warm_tlb = true, .seed = 3, .rounds = 100 });
}

/// Scalar FRINTN/P/M/Z/A/X/I, FCVTNS/NU/PS/PU/MS/MU/AS/AU (S/D to W/X),
/// FNMUL and the fixed-point SCVTF/UCVTF/FCVTZS/FCVTZU (#fbits), with their
/// neighbours (FRINT opcode 001101, FCVTA with rmode != 0, FP16 as
/// interpreter calls, dp2 opcode 1001, a W form with scale < 32), on V0..V7 between
/// `genFp`'s words, over values that round differently by mode: FMOV
/// immediates (ties such as 0.5, 2.5, -1.5), values next to 2^23, 2^24,
/// 2^31, 2^32, 2^52, 2^53, 2^63 and 2^64 with a half or other fraction,
/// FPCR with every RMode, FZ and DN, FPSR clear or IXC; after half the ops
/// the flags they set (MRS FPSR, then MSR FPSR, XZR).
fn genFpRound(r: std.Random, out: []u32, pc: u64) usize {
    const vd = r.uintLessThan(u32, 8);
    const vn = r.uintLessThan(u32, 8);
    const vm = r.uintLessThan(u32, 8);
    const ftype: u32 = (if (r.uintLessThan(u32, 32) == 0) @as(u32, 3) else r.uintLessThan(u32, 2)) << 22;
    const xd = if (r.uintLessThan(u32, 8) == 0) 31 else kt.dst(r);
    const sf = kt.sf(r);
    const x9: u32 = 9;
    switch (r.uintLessThan(u32, 16)) {
        0, 1 => return genFp(r, out, pc),
        2 => { // a small exact value (FMOV immediate): halves, quarters, ...
            out[0] = 0x1e20_1000 | (r.uintLessThan(u32, 2) << 22) | (r.uintLessThan(u32, 256) << 13) | vd;
            return 1;
        },
        3 => { // a value next to a rounding or range limit into Vd
            const sign: u32 = r.uintLessThan(u32, 2) << 15;
            if (r.boolean()) {
                const exps = [_]u32{ 0x3fd, 0x3fe, 0x3ff, 0x400, 0x41d, 0x41e, 0x41f, 0x420, 0x432, 0x433, 0x434, 0x43d, 0x43e, 0x43f, 0x440, 0x000, 0x7ff };
                const e = exps[r.uintLessThan(usize, exps.len)];
                const top: u32 = sign | (e << 4) | switch (r.uintLessThan(u32, 4)) {
                    0 => 0,
                    1 => 8,
                    2 => 15,
                    else => r.uintLessThan(u32, 16),
                };
                out[0] = 0xd2e0_0000 | (top << 5) | x9; // movz x9, #top, lsl 48
                const mid: u32 = switch (r.uintLessThan(u32, 4)) {
                    0 => 0,
                    1 => 0x10, // the half of a value next to 2^31
                    2 => 0xffff,
                    else => r.uintLessThan(u32, 65536),
                };
                out[1] = 0xf2a0_0000 | (mid << 5) | x9; // movk x9, #mid, lsl 16
                const low: u32 = switch (r.uintLessThan(u32, 4)) {
                    0 => 0,
                    1 => 1,
                    2 => 0xffff,
                    else => r.uintLessThan(u32, 65536),
                };
                out[2] = 0xf280_0000 | (low << 5) | x9; // movk x9, #low
                out[3] = 0x9e67_0000 | (x9 << 5) | vd; // fmov dD, x9
                return 4;
            }
            const exps = [_]u32{ 0x7d, 0x7e, 0x7f, 0x80, 0x95, 0x96, 0x97, 0x9d, 0x9e, 0x9f, 0xa0, 0xbd, 0xbe, 0xbf, 0xc0, 0x00, 0xff };
            const e = exps[r.uintLessThan(usize, exps.len)];
            const top: u32 = sign | (e << 7) | switch (r.uintLessThan(u32, 4)) {
                0 => 0,
                1 => 0x40,
                2 => 0x7f,
                else => r.uintLessThan(u32, 128),
            };
            out[0] = 0x52a0_0000 | (top << 5) | x9; // movz w9, #top, lsl 16
            const low: u32 = switch (r.uintLessThan(u32, 4)) {
                0 => 0,
                1 => 1,
                2 => 0xffff,
                else => r.uintLessThan(u32, 65536),
            };
            out[1] = 0x7280_0000 | (low << 5) | x9; // movk w9, #low
            out[2] = 0x1e27_0000 | (x9 << 5) | vd; // fmov sD, w9
            return 3;
        },
        4 => { // FPCR: any RMode, FZ, DN
            const fc: u32 = (r.uintLessThan(u32, 8) << 6) | (r.uintLessThan(u32, 2) << 9); // of FPCR >> 16
            out[0] = 0xd2a0_0000 | (fc << 5) | x9; // movz x9, #fc, lsl 16
            out[1] = 0xd51b_4400 | x9; // msr fpcr, x9
            return 2;
        },
        5 => { // FPSR: 0 or IXC
            out[0] = 0xd280_0000 | ((if (r.boolean()) @as(u32, 0) else 0x10) << 5) | x9;
            out[1] = 0xd51b_4420 | x9; // msr fpsr, x9
            return 2;
        },
        6, 7, 8 => { // FRINT*: opcode 001000 .. 001111 (001101 reserved)
            const opc: u32 = if (r.uintLessThan(u32, 16) == 0) 0b001101 else ([_]u32{ 8, 9, 10, 11, 12, 14, 15 })[r.uintLessThan(usize, 7)];
            out[0] = 0x1e20_4000 | ftype | (opc << 15) | (vn << 5) | vd;
        },
        9, 10, 11 => { // FCVT{N,P,M,Z,A}{S,U} to W/X (FCVTA with rmode != 0 reserved)
            const rmode: u32 = if (r.uintLessThan(u32, 3) == 0) 0 else r.uintLessThan(u32, 4);
            const opc: u32 = r.uintLessThan(u32, 2) | (if (r.uintLessThan(u32, 3) == 0 and (rmode == 0 or r.uintLessThan(u32, 8) == 0)) @as(u32, 4) else 0);
            out[0] = 0x1e20_0000 | sf | ftype | (rmode << 19) | (opc << 16) | (vn << 5) | xd;
        },
        12 => out[0] = 0x1e20_0800 | ftype | (vm << 16) | ((if (r.uintLessThan(u32, 16) == 0) @as(u32, 9) else 8) << 12) | (vn << 5) | vd, // fnmul (dp2 opcode 1001 reserved)
        13 => { // SCVTF/UCVTF (fixed point), the integer from x9 half the time
            const scale: u32 = if (sf == 0 and r.uintLessThan(u32, 16) != 0) 32 + r.uintLessThan(u32, 32) else r.uintLessThan(u32, 64);
            out[0] = 0x1e02_0000 | sf | ftype | (r.uintLessThan(u32, 2) << 16) | (scale << 10) | ((if (r.boolean()) x9 else kt.anyReg(r)) << 5) | vd;
        },
        else => { // FCVTZS/FCVTZU (fixed point)
            const scale: u32 = if (sf == 0 and r.uintLessThan(u32, 16) != 0) 32 + r.uintLessThan(u32, 32) else r.uintLessThan(u32, 64);
            out[0] = 0x1e18_0000 | sf | ftype | (r.uintLessThan(u32, 2) << 16) | (scale << 10) | (vn << 5) | xd;
        },
    }
    if (r.boolean()) {
        out[1] = 0xd53b_4420 | kt.dst(r); // mrs xD, fpsr
        out[2] = 0xd51b_4420 | 31; // msr fpsr, xzr
        return 3;
    }
    return 1;
}

test "a64 jit: generic, rounding, directed conversions, FNMUL, fixed point" {
    try kt.kind(.generic, genFpRound, .{ .rounds = 400, .words = 48 });
    try kt.kind(.generic, genFpRound, .{ .seed = 2, .rounds = 400, .words = 48 });
}

test "a64 jit: generic, genFpRound draws every new inline form" {
    // frint: rnd * 2 + h; cvtr: 16 + rnd * 8 + op * 4 + h * 2 + q; cvta:
    // 40 + op * 4 + h * 2 + q; FNMUL: 48 + h; fixed cvtf: 50 + op * 4 + h *
    // 2 + q; fixed cvtz: 58 + the same.
    var seen = [_]u32{0} ** 66;
    var prng = std.Random.DefaultPrng.init(1);
    const r = prng.random();
    var buf: [8]u32 = undefined;
    for (0..20000) |_| {
        const k = genFpRound(r, &buf, kt.code_va);
        for (buf[0..k]) |w| {
            const f = gen.decode(w) orelse continue;
            const shape: usize = @as(usize, f.op & 1) * 4 + @as(usize, f.h) * 2 + @intFromBool(f.q);
            const i: ?usize = switch (f.kind) {
                .frint => @as(usize, f.rnd) * 2 + f.h,
                .cvtr => 16 + @as(usize, f.rnd) * 8 + shape,
                .cvta => 40 + shape,
                .farith => if (f.neg) 48 + @as(usize, f.h) else null,
                .cvtf => if (f.fbits != 0) 50 + shape else null,
                .cvtz => if (f.fbits != 0) 58 + shape else null,
                else => null,
            };
            if (i) |j| seen[j] += 1;
        }
    }
    for (seen, 0..) |n, j| {
        if (j == 10 or j == 11) continue; // frint rnd 5: reserved
        if (n == 0) {
            std.debug.print("genFpRound: form {d} never drawn\n", .{j});
            return error.TestUnexpectedResult;
        }
    }
}

/// FMADD, FMSUB, FNMADD, FNMSUB (S and D) whose exact result is zero from
/// non-zero operands: Va = Vn * Vm by FMUL (exact for short significands,
/// rounded near the ends of the range), FNEG of Va at random, then any of
/// the four forms, so that half the picks cancel exactly; operands with a
/// 1-4 bit significand (MOVZ, FMOV) and exponents from the denormals to the
/// largest (products that underflow leave a tiny non-zero result: the
/// near-cancellation), full significands at exponents whose products lie
/// next to the smallest normal (a residual that rounds to zero, with UFC
/// and IXC), signed zeros, FMOV immediates; `genFma`'s words in
/// between (product errors, edge values, FPCR, FPSR); FPSR with IXC set or
/// clear before the FMA, read after half of them.
fn genFmaZero(r: std.Random, out: []u32, pc: u64) usize {
    const vreg = struct {
        fn f(rr: std.Random) u32 {
            return rr.uintLessThan(u32, 8);
        }
    }.f;
    const vd = vreg(r);
    const vn = vreg(r);
    const vm = vreg(r);
    const va = vreg(r);
    const dbl = r.boolean();
    const ftype: u32 = @as(u32, @intFromBool(dbl)) << 22;
    const x9: u32 = 9;
    switch (r.uintLessThan(u32, 12)) {
        0, 1 => return genFma(r, out, pc),
        2, 3, 4 => { // a short significand at an exponent from the whole range into Vd
            const sign: u32 = r.uintLessThan(u32, 2) << 15;
            if (dbl) {
                const exps = [_]u32{ 0x000, 0x001, 0x002, 0x1ff, 0x200, 0x219, 0x21a, 0x21b, 0x243, 0x244, 0x245, 0x3fe, 0x3ff, 0x400, 0x401, 0x5b4, 0x5b5, 0x7fd, 0x7fe };
                const e = exps[r.uintLessThan(usize, exps.len)];
                out[0] = 0xd2e0_0000 | ((sign | (e << 4) | r.uintLessThan(u32, 16)) << 5) | x9; // movz x9, #top, lsl 48
                out[1] = 0x9e67_0000 | (x9 << 5) | vd; // fmov dD, x9
                return 2;
            }
            const exps = [_]u32{ 0x00, 0x01, 0x02, 0x3f, 0x40, 0x4a, 0x4b, 0x4c, 0x7e, 0x7f, 0x80, 0x81, 0xb3, 0xb4, 0xfd, 0xfe };
            const e = exps[r.uintLessThan(usize, exps.len)];
            out[0] = 0x52a0_0000 | ((sign | (e << 7) | (r.uintLessThan(u32, 16) << 3)) << 5) | x9; // movz w9, #top, lsl 16
            out[1] = 0x1e27_0000 | (x9 << 5) | vd; // fmov sD, w9
            return 2;
        },
        5 => { // a small exact value (FMOV immediate)
            out[0] = 0x1e20_1000 | ftype | (r.uintLessThan(u32, 256) << 13) | vd;
            return 1;
        },
        6 => { // FPSR: IXC or clear
            out[0] = 0xd280_0000 | ((if (r.boolean()) @as(u32, 0) else 0x10) << 5) | x9;
            out[1] = 0xd51b_4420 | x9; // msr fpsr, x9
            return 2;
        },
        7 => { // a full significand at an exponent where two of them multiply to about the smallest normal
            const sign: u32 = r.uintLessThan(u32, 2) << 15;
            if (dbl) {
                const exps = [_]u32{ 0x1f0, 0x1ff, 0x200, 0x210, 0x219, 0x21a, 0x21b, 0x21c, 0x230 };
                const e = exps[r.uintLessThan(usize, exps.len)];
                out[0] = 0xd2e0_0000 | ((sign | (e << 4) | r.uintLessThan(u32, 16)) << 5) | x9; // movz x9, #top, lsl 48
                out[1] = 0xf2c0_0000 | (r.uintLessThan(u32, 65536) << 5) | x9; // movk x9, #r, lsl 32
                out[2] = 0xf280_0000 | (r.uintLessThan(u32, 65536) << 5) | x9; // movk x9, #r
                out[3] = 0x9e67_0000 | (x9 << 5) | vd; // fmov dD, x9
                return 4;
            }
            const exps = [_]u32{ 0x38, 0x3f, 0x40, 0x45, 0x4a, 0x4b, 0x4c, 0x4d, 0x55 };
            const e = exps[r.uintLessThan(usize, exps.len)];
            out[0] = 0x52a0_0000 | ((sign | (e << 7) | r.uintLessThan(u32, 128)) << 5) | x9; // movz w9, #top, lsl 16
            out[1] = 0x7280_0000 | (r.uintLessThan(u32, 65536) << 5) | x9; // movk w9, #r
            out[2] = 0x1e27_0000 | (x9 << 5) | vd; // fmov sD, w9
            return 3;
        },
        else => {},
    }
    // Va = Vn * Vm, negated at random, then one of the four forms.
    var i: usize = 0;
    out[i] = 0x1e20_0800 | ftype | (vm << 16) | (vn << 5) | va; // fmul
    i += 1;
    if (r.boolean()) {
        out[i] = 0x1e21_4000 | ftype | (va << 5) | va; // fneg
        i += 1;
    }
    out[i] = 0x1f00_0000 | ftype | (r.uintLessThan(u32, 2) << 21) | (vm << 16) | (r.uintLessThan(u32, 2) << 15) | (va << 10) | (vn << 5) | vd;
    i += 1;
    if (r.boolean()) {
        out[i] = 0xd53b_4420 | kt.dst(r); // mrs xD, fpsr
        i += 1;
    }
    return i;
}

test "a64 jit: generic, fused multiply-add with exact cancellations" {
    try kt.kind(.generic, genFmaZero, .{ .rounds = 400, .words = 48 });
    try kt.kind(.generic, genFmaZero, .{ .seed = 2, .rounds = 400, .words = 48 });
}

test "a64 jit: shared cold exit sink and large const dedup" {
    // Program with many cold exits sharing live NZCV flags and repeated large
    // constants, exercising `$sink_hb`, `$sink_prefix`, and const-pool dedup.
    const genColdSink = struct {
        fn g(r: std.Random, out: []u32, pc: u64) usize {
            switch (r.uintLessThan(u32, 6)) {
                0 => {
                    // subs x0, x1, x2 (sets live lazy NZCV across following cold exits)
                    out[0] = 0xeb02_0020;
                    return 1;
                },
                1, 2 => {
                    // ldr xD, [xBASE, #off] (each may miss TLB -> cold exit with NZCV sync)
                    const base_r = kt.base(r);
                    const off = r.uintLessThan(u32, 16) * 8;
                    out[0] = 0xf940_0000 | ((off >> 3) << 10) | (base_r << 5) | kt.dst(r);
                    return 1;
                },
                3 => {
                    // b.cond to second page (side exit with NZCV sync)
                    const t = kt.code_va + 4096 + 4 * r.uintLessThan(u64, 64);
                    const off19: u32 = @as(u32, @truncate((t -% pc) >> 2)) & 0x7ffff;
                    out[0] = 0x5400_0000 | (off19 << 5) | r.uintLessThan(u32, 14);
                    return 1;
                },
                4 => {
                    // movz xD, #0x1234, lsl 16 (large constant 0x1234_0000 repeated)
                    out[0] = 0xd2a2_4680 | kt.dst(r);
                    return 1;
                },
                else => {
                    out[0] = kt.movi(r);
                    return 1;
                },
            }
        }
    }.g;
    try kt.kind(.bcond_x, genColdSink, .{ .warm_tlb = true, .rounds = 200, .words = 48 });
    try kt.kind(.bcond_x, genColdSink, .{ .warm_tlb = false, .seed = 2, .rounds = 100, .words = 48 });
}

test "a64 jit: optimizeFnBody peephole eliminates set+get, extend+wrap, z32 wrap+extend, const0 eq/ne+eqz, and dead double br" {
    if (!jc.enabled) return;
    const alloc = std.testing.allocator;
    const buf = try alloc.create([jc.buf_size]u8);
    defer alloc.destroy(buf);
    const e = try alloc.create(Emit);
    defer alloc.destroy(e);
    e.* = .{ .buf = buf, .mem32 = true };
    e.body = 1; // skip v1 body-size patch

    // Reserve 16-byte header prefix so fn_start > 0.
    e.pos = 16;
    e.x.locals_at = e.pos;
    // 1 local group: 140 i64 locals (indices 4..143) to cover both 1-byte and 2-byte LEB128 indices.
    e.buf[e.pos] = 1;
    var lp = e.pos + 1;
    writeUlebBuf(e.buf, &lp, 140);
    e.buf[lp] = W.i64_t;
    e.pos = lp + 1;
    const code_off = e.pos - e.x.locals_at;

    // Open `$exit` void block (nest 1).
    e.open(W.block, W.void_t);

    // 1) `i64.extend_i32_u; i32.wrap_i64` -> nop, and `i64.extend_i32_s; i32.wrap_i64` -> nop.
    e.k32(7);
    e.op(W.i64_ext_u);
    e.op(W.i32_wrap);
    e.op(W.i64_ext_s);
    e.op(W.i32_wrap);
    e.op(W.drop);

    // 2) `slot_7297` pattern + multi-byte LEB local 135 `local.set; local.get` -> `local.tee`.
    e.k32(0);
    e.buf[e.pos] = W.i64_load32_u;
    e.buf[e.pos + 1] = 0; // align=1
    e.buf[e.pos + 2] = 12; // offset=12
    e.pos += 3;
    e.set(20);
    e.get(20);
    e.get(21);
    e.op(W.i64_and);
    e.op(W.i32_wrap);
    e.op(W.i64_ext_u);
    e.set(135);
    e.get(135);
    e.op(W.drop);

    // 3) `i64.const 0; i64.eq` -> `i64.eqz` and `i64.const 0; i64.ne; i32.eqz` -> `i64.eqz`
    //    plus `i32.const 0; i32.eq` -> `i32.eqz` and `i32.const 0; i32.ne; i32.eqz` -> `i32.eqz`.
    e.get(20);
    e.k64(0);
    e.op(W.i64_eq);
    e.op(W.drop);
    e.get(20);
    e.k64(0);
    e.op(W.i64_ne);
    e.op(W.i32_eqz);
    e.op(W.drop);
    e.k32(5);
    e.k32(0);
    e.op(W.i32_eq);
    e.op(W.drop);
    e.k32(5);
    e.k32(0);
    e.op(W.i32_ne);
    e.op(W.i32_eqz);
    e.op(W.drop);

    // 4) Soundness guard A: `i64.add` is NOT known z32, so `i32.wrap_i64; i64.extend_i32_u` MUST remain.
    e.get(20);
    e.k64(@bitCast(@as(i64, -1)));
    e.op(W.i64_add);
    e.op(W.i32_wrap);
    e.op(W.i64_ext_u);
    e.set(16);

    // 5) Soundness guard B: across a control-flow boundary (`block ... end`), `z32` resets,
    //    so `local.get 20; i32.wrap_i64; i64.extend_i32_u` MUST remain.
    //    Also test unreachable double `br` (`br 0; br 0; end`) -> second `br 0` eliminated!
    e.open(W.block, W.void_t);
    e.buf[e.pos] = W.br;
    e.buf[e.pos + 1] = 0;
    e.buf[e.pos + 2] = W.br;
    e.buf[e.pos + 3] = 0;
    e.pos += 4;
    e.close();
    e.get(20);
    e.op(W.i32_wrap);
    e.op(W.i64_ext_u);
    e.set(17);

    // Close `$exit` and function body.
    e.close();
    e.buf[e.pos] = W.end;
    e.pos += 1;

    const before_len = e.pos - e.x.locals_at;
    optimizeFnBody(e);
    const after_len = e.pos - e.x.locals_at;
    try std.testing.expect(after_len < before_len);

    // Decode optimized bytecode and verify exact structural invariants.
    const fn_bytes = e.buf[e.x.locals_at..e.pos];
    var insns: [128]WasmInsn = undefined;
    var n_insns: usize = 0;
    var p: usize = code_off;
    while (p < fn_bytes.len) {
        const insn = decodeInsn(fn_bytes, p, fn_bytes.len) orelse return error.TestUnexpectedResult;
        insns[n_insns] = insn;
        n_insns += 1;
        p = insn.end;
    }

    var adj_set_get: usize = 0;
    var ext_wrap: usize = 0;
    var wrap_ext: usize = 0;
    var double_br: usize = 0;
    var k0_eq_ne: usize = 0;
    var tee_20: usize = 0;
    var tee_135: usize = 0;
    var i64_eqz_cnt: usize = 0;
    var i32_eqz_cnt: usize = 0;
    for (0..n_insns) |i| {
        const cur = insns[i];
        if (cur.op == W.local_tee and cur.val == 20) tee_20 += 1;
        if (cur.op == W.local_tee and cur.val == 135) tee_135 += 1;
        if (cur.op == W.i64_eqz) i64_eqz_cnt += 1;
        if (cur.op == W.i32_eqz) i32_eqz_cnt += 1;
        if (i + 1 < n_insns) {
            const nxt = insns[i + 1];
            if (cur.op == W.local_set and nxt.op == W.local_get and cur.val == nxt.val) adj_set_get += 1;
            if ((cur.op == W.i64_ext_u or cur.op == W.i64_ext_s) and nxt.op == W.i32_wrap) ext_wrap += 1;
            if (cur.op == W.i32_wrap and nxt.op == W.i64_ext_u) wrap_ext += 1;
            if (cur.op == W.br and nxt.op == W.br) double_br += 1;
            if (cur.op == W.i64_const and cur.val == 0 and (nxt.op == W.i64_eq or nxt.op == W.i64_ne)) k0_eq_ne += 1;
            if (cur.op == W.i32_const and cur.val == 0 and (nxt.op == W.i32_eq or nxt.op == W.i32_ne)) k0_eq_ne += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), adj_set_get);
    try std.testing.expectEqual(@as(usize, 0), ext_wrap);
    try std.testing.expectEqual(@as(usize, 0), double_br);
    try std.testing.expectEqual(@as(usize, 0), k0_eq_ne);
    try std.testing.expectEqual(@as(usize, 1), tee_20);
    try std.testing.expectEqual(@as(usize, 1), tee_135);
    try std.testing.expectEqual(@as(usize, 2), i64_eqz_cnt);
    try std.testing.expectEqual(@as(usize, 2), i32_eqz_cnt);
    // Exactly 2 `i32.wrap_i64; i64.extend_i32_u` pairs survive (soundness guards A & B);
    // the z32-redundant pair after `i64.and` was eliminated.
    try std.testing.expectEqual(@as(usize, 2), wrap_ext);
}

test "a64 jit: optimizeFnBody .span sink stores shifted page-cross flag, never raw l_va" {
    if (!jc.enabled) return;
    const alloc = std.testing.allocator;
    const buf = try alloc.create([jc.buf_size]u8);
    defer alloc.destroy(buf);
    const e = try alloc.create(Emit);
    defer alloc.destroy(e);
    e.* = .{ .buf = buf, .mem32 = true };
    e.body = 1;
    e.x.lm.active = true;
    e.x.lm.map = @splat(locals_mod.invalid);
    e.x.lm.map[cm.l_e32] = 12;
    const span_flag_off: u64 = jc.jit_off + @offsetOf(jc.State, "span_flag");

    e.pos = 16;
    e.x.locals_at = e.pos;
    e.buf[e.pos] = 2;
    e.buf[e.pos + 1] = 8;
    e.buf[e.pos + 2] = W.i64_t;
    e.buf[e.pos + 3] = 4;
    e.buf[e.pos + 4] = W.i32_t;
    e.pos += 5;
    const code_off = e.pos - e.x.locals_at;

    e.open(W.block, W.void_t); // $exit (nest 1)
    // Emit 3 Pattern-1B (`tlbCheckSpan` on mem32, `span_from_va = true`) cold sites so `$sink_span` fires.
    for (0..3) |si| {
        e.k32(0);
        e.open(W.@"if", W.void_t);
        writeLocBuf(e.buf, &e.pos, W.local_get, 13); // cpu32
        writeLocBuf(e.buf, &e.pos, W.local_get, cm.l_va);
        e.buf[e.pos] = W.i32_wrap;
        e.pos += 1;
        writeK32Buf(e.buf, &e.pos, 4095);
        e.buf[e.pos] = W.i32_and;
        e.pos += 1;
        writeK32Buf(e.buf, &e.pos, 31); // len_m1 = 31
        e.buf[e.pos] = W.i32_add;
        e.pos += 1;
        writeK32Buf(e.buf, &e.pos, 12);
        e.buf[e.pos] = W.i32_shr_u;
        e.pos += 1;
        e.buf[e.pos] = W.i32_store;
        e.pos += 1;
        writeUlebBuf(e.buf, &e.pos, 2);
        writeUlebBuf(e.buf, &e.pos, span_flag_off);
        writeK64Buf(e.buf, &e.pos, 0x10000 + @as(u64, @intCast(si)) * 4);
        writeLocBuf(e.buf, &e.pos, W.local_set, cm.l_npc);
        writeK64Buf(e.buf, &e.pos, @intCast(si));
        writeLocBuf(e.buf, &e.pos, W.local_set, cm.l_code);
        e.buf[e.pos] = W.br;
        e.buf[e.pos + 1] = 1; // br $exit
        e.pos += 2;
        e.close();
    }
    e.close();
    e.buf[e.pos] = W.end;
    e.pos += 1;

    optimizeFnBody(e);

    const fn_bytes = e.buf[e.x.locals_at..e.pos];
    var insns: [256]WasmInsn = undefined;
    var n_insns: usize = 0;
    var p: usize = code_off;
    while (p < fn_bytes.len) {
        const insn = decodeInsn(fn_bytes, p, fn_bytes.len) orelse return error.TestUnexpectedResult;
        insns[n_insns] = insn;
        n_insns += 1;
        p = insn.end;
    }

    // Exactly ONE `i32.store` to `span_flag_off` should exist (the shared `$sink_span`),
    // and its stored value MUST come directly from `i32.shr_u` (0 or 1), NEVER `i32.wrap_i64`!
    var store_cnt: usize = 0;
    for (0..n_insns) |i| {
        if (insns[i].op == W.i32_store and insns[i].memOff() == span_flag_off) {
            store_cnt += 1;
            try std.testing.expect(i >= 2);
            try std.testing.expectEqual(@as(u8, W.i32_shr_u), insns[i - 1].op);
            try std.testing.expectEqual(@as(u8, W.i32_const), insns[i - 2].op);
            try std.testing.expectEqual(@as(i64, 12), insns[i - 2].val);
        }
    }
    try std.testing.expectEqual(@as(usize, 1), store_cnt);
}

test "a64 jit: lower emits compile-time constant NZCV on CMP/TST EQ edges, not ADDS" {
    if (!jc.enabled) return;
    const alloc = std.testing.allocator;
    const buf = try alloc.create([jc.buf_size]u8);
    defer alloc.destroy(buf);
    const e = try alloc.create(Emit);
    defer alloc.destroy(e);
    var blk = std.mem.zeroes(Block);
    blk.pc = 0x1000;
    blk.setEndPc(0x100c);

    const eq_m = O.condMask(0);
    const eq_d: u8 = @truncate(eq_m);
    const eq_e: u8 = @truncate(eq_m >> 8);
    const Cases = struct {
        ops: [3]Op,
        expect_const: ?i64,
    };
    const cases = [_]Cases{
        // CMP X0, X1; B.EQ 0x2000; NOP -> taken side_exit proves Z=1 on SUBS -> 0x6000_0000
        .{
            .ops = .{
                .{ .h = .adds_rr, .a = O.zr, .b = 0, .c = 1, .g = 1 },
                .{ .h = .bcond_x, .d = eq_d, .e = eq_e, .imm = 0x2000 },
                .{ .h = .nop },
            },
            .expect_const = 0x6000_0000,
        },
        // TST X0, X1; B.EQ 0x2000; NOP -> taken side_exit proves Z=1 on ANDS -> 0x4000_0000
        .{
            .ops = .{
                .{ .h = .ands_r, .a = O.zr, .b = 0, .c = 1, .g = 0, .imm = std.math.maxInt(u64) },
                .{ .h = .bcond_x, .d = eq_d, .e = eq_e, .imm = 0x2000 },
                .{ .h = .nop },
            },
            .expect_const = 0x4000_0000,
        },
        // ADDS X0, X1, X2; B.EQ 0x2000; NOP -> carry varies (0+0 vs -1+1), MUST NOT fold!
        .{
            .ops = .{
                .{ .h = .adds_rr, .a = 0, .b = 1, .c = 2, .g = 2 },
                .{ .h = .bcond_x, .d = eq_d, .e = eq_e, .imm = 0x2000 },
                .{ .h = .nop },
            },
            .expect_const = null,
        },
    };

    for (cases) |tc| {
        e.* = .{ .buf = buf, .mem32 = true };
        e.x.cur_block = &blk;
        e.x.member = &tc.ops;
        e.open(W.block, W.void_t);
        const start = e.pos;
        lower.emitBody(e, &blk, &tc.ops, false, true);
        const end = e.pos;
        try std.testing.expect(e.ok);

        var found_const: ?i64 = null;
        var p = start;
        var prev: ?WasmInsn = null;
        while (p < end) {
            const insn = decodeInsn(e.buf[0..end], p, end) orelse return error.TestUnexpectedResult;
            if (prev) |pr| {
                if (pr.op == W.i64_const and insn.op == W.local_set and insn.val == cm.l_nzcv) {
                    if (pr.val == 0x6000_0000 or pr.val == 0x4000_0000) found_const = pr.val;
                }
            }
            prev = insn;
            p = insn.end;
        }
        try std.testing.expectEqual(tc.expect_const, found_const);
    }
}

test "a64 jit: optimizeFnBody peephole preserves branch hints and kb_patch offsets" {
    if (!jc.enabled) return;
    const alloc = std.testing.allocator;
    const buf = try alloc.create([jc.buf_size]u8);
    defer alloc.destroy(buf);
    const e = try alloc.create(Emit);
    defer alloc.destroy(e);
    e.* = .{ .buf = buf, .mem32 = true };
    e.body = 1;

    e.pos = 16;
    e.x.locals_at = e.pos;
    e.buf[e.pos] = 1;
    e.buf[e.pos + 1] = 16;
    e.buf[e.pos + 2] = W.i64_t;
    e.pos += 3;

    e.open(W.block, W.void_t);
    // Shrinkable prefix right before hinted `if` and patched `i64.const`.
    e.k32(1);
    e.op(W.i64_ext_u);
    e.op(W.i32_wrap);
    e.op(W.i64_ext_u);
    e.set(10);
    e.get(10);
    e.op(W.i64_eqz);
    // Record branch hint on `if` manually (matching `Emit.hint`).
    const old_if_rel: u16 = @intCast(e.pos - e.x.locals_at);
    e.nhints = 1;
    writeHintRaw(e, 0, old_if_rel);
    e.open(W.@"if", W.void_t);
    // Record a patched `i64.const` inside the `if`.
    e.buf[e.pos] = W.i64_const;
    e.kb_patch[0] = e.pos + 1;
    e.n_kb_patch = 1;
    e.pos += 1;
    e.buf[e.pos] = 0x2a; // 42
    e.pos += 1;
    e.op(W.drop);
    e.close();
    e.close();
    e.buf[e.pos] = W.end;
    e.pos += 1;

    const old_patch = e.kb_patch[0];
    optimizeFnBody(e);

    const new_if_rel = readHintRaw(e, 0) & 0x7fff;
    try std.testing.expect(new_if_rel < old_if_rel);
    try std.testing.expectEqual(@as(u8, W.@"if"), e.buf[e.x.locals_at + new_if_rel]);
    try std.testing.expect(e.kb_patch[0] < old_patch);
    try std.testing.expectEqual(@as(u8, W.i64_const), e.buf[e.kb_patch[0] - 1]);
    try std.testing.expectEqual(@as(u8, 0x2a), e.buf[e.kb_patch[0]]);
}

test "a64 jit: optimizeFnBody skips hoisting cheap ARM64 immediates into constant-pool locals" {
    if (!jc.enabled) return;
    // Direct classifier checks
    try std.testing.expect(isCheapArm64Imm(0x3fff0, true));
    try std.testing.expect(isCheapArm64Imm(0x3f000, true));
    try std.testing.expect(isCheapArm64Imm(@as(i64, @as(i32, @bitCast(@as(u32, 0x8000_0000)))), true));
    try std.testing.expect(isCheapArm64Imm(0x8000_0000, false));
    try std.testing.expect(isCheapArm64Imm(-65536, true));
    try std.testing.expect(isCheapArm64Imm(-65536, false));
    try std.testing.expect(isCheapArm64Imm(@as(i64, 1) << 32, false));
    try std.testing.expect(isCheapArm64Imm(0x2000, true));
    try std.testing.expect(isCheapArm64Imm(0xff00, true));
    try std.testing.expect(!isCheapArm64Imm(0x7fff_ffff_ffff_effe, false));
    try std.testing.expect(!isCheapArm64Imm(@as(i64, @as(i32, @bitCast(@as(u32, 0xe5fb_e9db)))), true));

    // End-to-end optimizeFnBody check: cheap immediates stay inline; multi-MOVK constant hoists.
    const alloc = std.testing.allocator;
    const buf = try alloc.create([jc.buf_size]u8);
    defer alloc.destroy(buf);
    const e = try alloc.create(Emit);
    defer alloc.destroy(e);
    e.* = .{ .buf = buf, .mem32 = true };
    e.body = 1;

    e.pos = 16;
    e.x.locals_at = e.pos;
    e.buf[e.pos] = 1;
    e.buf[e.pos + 1] = 8;
    e.buf[e.pos + 2] = W.i64_t;
    e.pos += 3;

    e.open(W.block, W.void_t);
    for (0..4) |_| {
        e.k32(0x3fff0);
        e.op(W.drop);
        e.k32(0x3f000);
        e.op(W.drop);
        e.k64(0x8000_0000);
        e.op(W.drop);
        e.k64(@bitCast(@as(i64, -65536)));
        e.op(W.drop);
        e.k64(@as(u64, 1) << 32);
        e.op(W.drop);
        e.k64(0x7fff_ffff_ffff_effe);
        e.op(W.drop);
    }
    e.close();
    e.buf[e.pos] = W.end;
    e.pos += 1;

    optimizeFnBody(e);

    const fn_bytes = e.buf[e.x.locals_at..e.pos];
    var lp: usize = 0;
    const n_groups: usize = @intCast(readUleb(fn_bytes, &lp, fn_bytes.len) orelse return error.TestUnexpectedResult);
    var total_locals: u32 = 0;
    for (0..n_groups) |_| {
        const cnt: u32 = @intCast(readUleb(fn_bytes, &lp, fn_bytes.len) orelse return error.TestUnexpectedResult);
        total_locals += cnt;
        lp += 1; // type byte
    }
    // Started with 8 locals; ONLY `0x7fff_ffff_ffff_effe` (1 i64 local) should be added -> 9 locals!
    try std.testing.expectEqual(@as(u32, 9), total_locals);

    var cheap_3fff0_cnt: usize = 0;
    var exp_hoisted_cnt: usize = 0;
    var p = lp;
    while (p < fn_bytes.len) {
        const insn = decodeInsn(fn_bytes, p, fn_bytes.len) orelse return error.TestUnexpectedResult;
        if (insn.op == W.i32_const and insn.val == 0x3fff0) cheap_3fff0_cnt += 1;
        if (insn.op == W.i64_const and insn.val == 0x7fff_ffff_ffff_effe) exp_hoisted_cnt += 1;
        p = insn.end;
    }
    try std.testing.expectEqual(@as(usize, 4), cheap_3fff0_cnt);
    // Hoisted constant appears ONCE (in prologue local.set) instead of 4 times!
    try std.testing.expectEqual(@as(usize, 1), exp_hoisted_cnt);
}
