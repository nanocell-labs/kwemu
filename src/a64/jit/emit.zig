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
pub const EmitExt = struct {
    /// Position of the padded local count of the i64 group (`locals`; with
    /// SIMD the v128, i32 and second i64 groups' counts follow at + 6, + 12
    /// and + 18),
    /// patched once the code is emitted.
    locals_at: usize = 0,
    /// A `generic` call ran last: regs in memory are current and the
    /// register locals are not; the next op of a family (and every exit,
    /// through `sync`) loads them first, so a run of generic ops spills and
    /// reloads once.
    stale: bool = false,
    member: []const Op = &.{},
    scalar_end: usize = 0,
    /// FP level of the module (`fpBegin`): 0 each op guarded, 1 FPCR
    /// default and FPSR.IXC set, 2 also IOC, DZC, OFC, UFC set, 3 opt-in
    /// `cap_fast_fp` (FPCR default, relaxed FPSR/NaN: bare native Wasm FP).
    fp_level: u8 = 0,
    /// True if any member has a checkable vector FP op (`vec.fpCheckable`):
    /// controls whether `l_fpk`, `l_seg` and `l_segx` are allocated.
    fp_has_vec: bool = false,
    /// The current member starts with the check of `fp_level` (`fpEntry`):
    /// its FP ops may assume it.
    fp_checked: bool = false,
    /// ... and an FP op whose result fails its check calls the interpreter
    /// (jitcore.zig `fpHandBack` marked the block) instead of handing back.
    fp_calls: bool = false,
    /// True if compiling a single-block self-loop module (`beginModule`).
    is_self_loop: bool = false,
    /// Block currently being compiled (single-block module; set by `beginModule`).
    cur_block: ?*const Block = null,
    /// Single-block IR pre-plan cached in `e.x.ir` by `locals()` for `emitBody()`.
    ir_cached: bool = false,
    ir_cached_first_write: u16 = ir_mod.no_val,
    ir_cached_ops_len: u16 = 0,
    /// Current v2 cluster index being declared by `locals()` (incremented per cluster).
    v2_cluster: u8 = 0,
    /// Bitmask of V0..V31 stored as unboxed native `f64` locals instead of `v128`
    /// (`computeScalarRegs`: only touched by scalar double ops / LDR D / STR D).
    d_only: u32 = 0,
    /// Bitmask of V0..V31 stored as unboxed native `f32` locals instead of `v128`
    /// (`computeScalarRegs`: strictly disjoint from `d_only`).
    s_only: u32 = 0,
    /// Bitmask of `d_only | s_only` registers already written in the current member prefix
    /// (merged into `cm.l_dw` at exits/member-transfers/back-edges/spills via `syncDw`).
    dw_written: u32 = 0,
    lm: locals_mod.LocalMap = .{},
    ir: ir_mod.IrBuf = .{},
    ro: alu.RoPlan = .{},
    alu: alu.Ext = .{},
    alu_rg: alu.RgExt = .{},
    bits: bits.Ext = .{},
    mem: mem.Ext = .{},
    branch: branch.Ext = .{},
    vec: vec.Ext = .{},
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
        .none => jc.table_ok or gen.decode(o.aux()) != null or atomic.decode(o.aux()) != null or xzrLoad(o) != null or vec.decode(o.aux()) != null or crc.decode(o.aux()) != null,
    };
}

pub fn usage(o: Op) Use {
    return switch (family(o.h)) {
        .alu => alu.usage(o),
        .bits => bits.usage(o),
        .mem => mem.usage(o),
        .branch => branch.usage(o),
        // A call spills and reloads what the module holds (`generic`).
        .none => if (gen.decode(o.aux())) |f| gen.usage(f) else if (atomic.decode(o.aux())) |a| atomic.usage(a) else if (xzrLoad(o)) |l| mem.usage(l) else if (vec.decode(o.aux())) |v| vec.usage(v) else if (crc.decode(o.aux())) |x| crc.usage(x) else .{},
    };
}

pub fn emitOp(e: *Emit, o: Op, k: usize, pc: u64, b: *const Block, self_loop: bool) void {
    const at: At = .{ .k = k, .pc = pc, .b = b, .self_loop = self_loop };
    const fast = if (family(o.h) == .none) gen.decode(o.aux()) else null;
    const aa: ?atomic.A = if (family(o.h) == .none and fast == null) atomic.decode(o.aux()) else null;
    const aok = if (aa) |a| atomic.enabled(e, a) else false;
    const zl: ?Op = if (family(o.h) == .none and fast == null and aa == null) xzrLoad(o) else null;
    const vv: ?vec.V = if (family(o.h) == .none and fast == null and aa == null and zl == null) vec.decode(o.aux()) else null;
    const vok = if (vv) |v| vec.enabled(e, v) else false;
    const cc: ?crc.Crc = if (family(o.h) == .none and fast == null and aa == null and zl == null and vv == null) crc.decode(o.aux()) else null;
    const cok = if (cc) |x| crc.enabled(e, x) else false;
    // A pending AESE/AESD is consumed by its AESMC/AESIMC, else written now.
    if (!(vok and vec.consumes(e, vv.?))) vec.flush(e);
    if (e.x.stale and (family(o.h) != .none or fast != null or aok or zl != null or vok or cok)) {
        reload(e);
        e.x.stale = false;
    }
    if (e.x.fp_checked and !e.x.stale) vec.segBefore(e, at);
    defer vec.segAfter(e, at);
    switch (family(o.h)) {
        .alu => alu.emit(e, o, at),
        .bits => bits.emit(e, o, at),
        .mem => if (!alu.emitRoVFold(e, o, k)) mem.emit(e, o, at),
        .branch => branch.emit(e, o, at),
        .none => if (fast) |f| {
            // Single-block SVC #0 at end of member: omit redundant `br 0` right before `$exit`'s `end`.
            if (f.kind == .svc and e.rg == null and !at.self_loop and !e.fp_tramp and at.k + 1 == e.x.member.len) {
                e.exit(at.pc +% 4, jc.code_syscall);
            } else {
                gen.emit(e, f, at);
            }
        } else if (aok) atomic.emit(e, aa.?, at) else if (zl) |l| mem.emit(e, l, at) else if (vok) vec.emit(e, vv.?, at) else if (cok) crc.emit(e, cc.?, at) else if (e.table) generic(e, o, at) else e.handBack(at.k, at.pc),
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
    std.debug.assert(!e.x.vec.seg.on); // (`vec.segClass`: a segment runs no op that cannot be run again)
    if (alwaysTraps(o.aux())) return e.handBack(at.k, at.pc);
    const u = e.use.?.*;
    if (!e.x.stale) spill(e, u);
    e.get(jc.l_x);
    e.get(jc.l_cpu);
    e.k64(o.aux());
    e.k64(at.pc);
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

pub noinline fn emitBody(e: *Emit, b: *const Block, body_ops: []const Op, self_loop: bool, full: bool) void {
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
    var u: Use = .{};
    for (o) |x| u.add(usage(x));
    return u;
}

pub fn beginModule(e: *Emit, cpu: *Cpu, b: *const Block, rg: ?*const jc.Region) void {
    const all = ops(cpu, b);
    e.x.cur_block = b;
    e.x.ir_cached = false;
    e.x.v2_cluster = 0;
    e.x.is_self_loop = rg == null and all.len > 0 and branch.selfLoop(all[all.len - 1], b);
    const sc = computeScalarRegs(e, cpu, b, rg, null);
    e.x.d_only = sc.d_only;
    e.x.s_only = sc.s_only;
    e.x.dw_written = 0;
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

pub fn beginRegion(e: *Emit, cpu: *Cpu, rg: *const jc.Region, use: Use) void {
    mem.beginRegion(e, cpu, rg, use);
    alu.beginRegion(e, cpu, rg);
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
                    if (rg.memberAt(blk.end_pc)) |t| if (t != m) {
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
        if (memberKills(all[0..u]).flags) {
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

pub fn loopPreheader(e: *Emit, b: *const Block, o: []const Op) void {
    e.x.mem.n_iv = 0;
    // Hoist `.rodata` immutability guards out of the self-loop before the loop opens!
    alu.emitRoGuards(e, b);
    if (intrinsic.tryEmitLoopPreheaderWith(@This(), e, b, o)) return;
    var mem_buf: [64]Op = undefined;
    const mem_ops = alu.applyRoFolds(&e.x.ro, o, &mem_buf, true);
    mem.loopPreheader(e, b, mem_ops);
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

/// Build dense typed Wasm local declarations for the current function body
/// (`locals.zig`), declaring only live X/V registers and exact demanded scratch/IR locals.
pub fn locals(e: *Emit, region: bool) void {
    const use = e.use.?.*;
    var dem: Demand = .{};
    var ir_dem: lower.IrDemand = .{};
    var any_llsc = false;

    if (e.rg) |rg| {
        const c_cpu = rg.cpu;
        const cl_filter: ?u8 = if (e.v2) blk: {
            const cl = e.x.v2_cluster;
            e.x.v2_cluster += 1;
            const sc = computeScalarRegs(e, c_cpu, rg.block(0), rg, cl);
            e.x.d_only = sc.d_only;
            e.x.s_only = sc.s_only;
            e.x.dw_written = 0;
            e.x.alu_rg.single_dead = computeV2SingleDead(e, c_cpu, rg, cl);
            break :blk cl;
        } else null;
        for (0..rg.n) |m| {
            if (cl_filter) |cl| if (rg.cl[m] != cl) continue;
            const blk = rg.block(m);
            const all = ops(c_cpu, blk);
            var u: usize = 0;
            while (u < all.len and supported(all[u])) u += 1;
            if (u == all.len and branch.selfLoop(all[all.len - 1], blk)) {
                dem.has_self_loop = true;
            }
            var tmp_ro: alu.RoPlan = .{};
            alu.planRoFolds(e, blk, all[0..u], &tmp_ro);
            var mem_buf: [64]Op = undefined;
            const scan_ops = alu.applyRoFolds(&tmp_ro, all[0..u], &mem_buf, true);
            scanMemberDemand(e, scan_ops, &dem);
            if (atomic.findNextLlsc(e, blk, all[0..u], 0) != null) {
                any_llsc = true;
                dem.n_t = @max(dem.n_t, 5);
                dem.need_alu = true;
                dem.has_atomic_mem = true;
            }
        }
        ir_dem = lower.planRegion(e, rg, cl_filter);
    } else {
        const blk = e.x.cur_block.?;
        const all = ops(e.cpu(), blk);
        const full = e.x.member.len == all.len;
        dem.has_self_loop = full and e.x.is_self_loop;
        var mem_buf: [64]Op = undefined;
        var int_buf: [64]Op = undefined;
        const scan_ops = alu.applyRoFolds(&e.x.ro, e.x.member, &mem_buf, true);
        const plan_ops = alu.applyRoFolds(&e.x.ro, e.x.member, &int_buf, false);
        scanMemberDemand(e, scan_ops, &dem);
        if (atomic.findNextLlsc(e, blk, e.x.member, 0) != null) {
            any_llsc = true;
            dem.n_t = @max(dem.n_t, 5);
            dem.need_alu = true;
            dem.has_atomic_mem = true;
        }
        ir_dem = lower.planSingle(e, blk, plan_ops, dem.has_self_loop, full);
    }

    if (any_llsc) {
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
    e.x.locals_at = e.pos;
    e.x.lm.emitDecl(e);
}

pub fn emitHelpers(e: *Emit) void {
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
    start: u16,
    end: u16,
    op: u8,
    val: i64 = 0,
    imm2: u32 = 0,
    mem_off: u64 = 0,
};

fn readUleb(buf: []const u8, pos: *usize, end: usize) ?u64 {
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

fn readSleb(buf: []const u8, pos: *usize, end: usize) ?i64 {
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

fn skipMemArg(buf: []const u8, pos: *usize, end: usize) ?struct { flags: u32, off: u64 } {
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
    var imm2: u32 = 0;
    var mem_off: u64 = 0;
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
            mem_off = ma.off;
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
        .start = @intCast(pos),
        .end = @intCast(p),
        .op = op,
        .val = val,
        .imm2 = imm2,
        .mem_off = mem_off,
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
};

/// Advance `pstart` past a per-site leading `l_jl` refund (4 ops) or
/// `span_flag` store (9/10 ops) so that identical trailing architectural
/// flushes (e.g. lazy NZCV materialization) after different refunds/spans
/// still match and share a single cold prefix sink.
fn trimColdPrefixStart(buf: []const u8, start: usize, end: usize, span_flag_off: u64) usize {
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
        w[8].op == W.i32_store and (w[8].imm2 & 0x40) == 0 and w[8].mem_off == span_flag_off)
    {
        return w[8].end;
    }
    if (span_flag_off != 0 and n >= 10 and
        w[0].op == W.local_get and w[1].op == W.local_get and w[1].val == cm.l_va and
        w[2].op == W.i32_wrap and
        w[3].op == W.i32_const and w[3].val == 4095 and
        w[4].op == W.i32_and and
        w[5].op == W.i32_const and
        w[6].op == W.i32_add and
        w[7].op == W.i32_const and w[7].val == 12 and
        w[8].op == W.i32_shr_u and
        w[9].op == W.i32_store and (w[9].imm2 & 0x40) == 0 and w[9].mem_off == span_flag_off)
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
    const is_v1 = (e.body == 0);
    const l_next_id: u32 = if (e.x.lm.active and e.x.lm.map[cm.l_region] != locals_mod.invalid)
        e.x.lm.map[cm.l_region]
    else
        cm.l_region;
    const span_flag_off: u64 = if (jc.enabled) jc.jit_off + @offsetOf(jc.State, "span_flag") else 0;

    // Parse local declarations header at fn_bytes[0..code_start].
    var lp: usize = 0;
    const ng = readUleb(fn_bytes, &lp, fn_len) orelse return;
    if (ng > 8) return;
    var total_locals: u32 = 4; // params 0..3
    for (0..@intCast(ng)) |_| {
        const cnt = readUleb(fn_bytes, &lp, fn_len) orelse return;
        if (lp >= fn_len) return;
        lp += 1; // valtype
        total_locals += @truncate(cnt);
    }
    const code_start = lp;
    if (total_locals > 400 or code_start >= fn_len) return;

    // Pass 1: Walk all instructions to find `$exit` (nest 1), cold exit sites,
    // and maximum nesting depth. Use `e.x.ir` as zero-stack scratch (IR is dead
    // at `emitHelpers` time).
    comptime {
        std.debug.assert(@sizeOf(OptScratch) <= @sizeOf(ir_mod.IrBuf));
        std.debug.assert(@alignOf(OptScratch) <= @alignOf(ir_mod.IrBuf));
    }
    e.x.ir_cached = false;
    const sc: *OptScratch = @ptrCast(@alignCast(&e.x.ir));

    const max_sites = opt_max_sites;
    const max_nest = opt_max_nest;
    const sites = &sc.sites;
    var n_sites: usize = 0;

    var exit_open: usize = 0;
    var exit_close: usize = 0;
    var max_seen_nest: u32 = 0;

    var nest: u32 = 0;
    const blk_kind = &sc.blk_kind;
    const blk_body_start = &sc.blk_body_start;
    const blk_straight = &sc.blk_straight;

    const win = &sc.win;
    var win_n: usize = 0;

    var span_cpu32: u32 = 0;
    var span_e32: u32 = 0;
    var span_from_va = false;
    var has_span_locals = false;

    var p = code_start;
    while (p < fn_len) {
        const insn = decodeInsn(fn_bytes, p, fn_len) orelse return;
        p = insn.end;
        switch (insn.op) {
            W.block, W.loop, W.@"if" => {
                if (nest >= max_nest) return;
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
            },
            W.@"else" => {
                if (nest == 0) return;
                blk_straight[nest - 1] = (blk_kind[nest - 1] == W.@"if");
                blk_body_start[nest - 1] = insn.end;
                blk_kind[nest - 1] = W.@"else";
                win_n = 0;
            },
            W.end => {
                if (nest == 0) {
                    // Function closing `end`
                    if (p != fn_len) return;
                    break;
                }
                nest -= 1;
                if (nest == 0 and exit_open != 0 and exit_close == 0) {
                    exit_close = insn.start;
                }
                win_n = 0;
            },
            W.br => {
                const depth: u32 = @truncate(@as(u64, @bitCast(insn.val)));
                const inside_exit = exit_open != 0 and exit_close == 0 and nest >= 1;
                if (inside_exit and depth == nest - 1 and n_sites < max_sites) {
                    // Match trailing cold exit patterns ending at this `br $exit`.
                    var matched = false;
                    // Pattern 1A: hwPermCheckSpan (13 ops + br)
                    if (jc.enabled and e.mem32 and win_n >= 13) {
                        const w = win[win_n - 13 .. win_n];
                        if (w[0].op == W.local_get and w[1].op == W.local_get and
                            w[2].op == W.i32_const and w[2].val == 4095 and
                            w[3].op == W.i32_and and
                            w[4].op == W.i32_const and w[4].val >= 0 and w[4].val <= 4095 and
                            w[5].op == W.i32_add and
                            w[6].op == W.i32_const and w[6].val == 12 and
                            w[7].op == W.i32_shr_u and
                            w[8].op == W.i32_store and (w[8].imm2 & 0x40) == 0 and w[8].mem_off == span_flag_off and
                            w[9].op == W.i64_const and
                            w[10].op == W.local_set and w[10].val == cm.l_npc and
                            w[11].op == W.i64_const and w[11].val >= 0 and w[11].val < 64 and
                            w[12].op == W.local_set and w[12].val == cm.l_code and
                            !rangeHasPatch(e, fn_start + w[0].start, fn_start + insn.end))
                        {
                            const pc: u64 = @bitCast(w[9].val);
                            const c32: u32 = @truncate(@as(u64, @bitCast(w[0].val)));
                            const e32: u32 = @truncate(@as(u64, @bitCast(w[1].val)));
                            if ((pc & 3) == 0 and (!has_span_locals or (!span_from_va and span_cpu32 == c32 and span_e32 == e32))) {
                                span_cpu32 = c32;
                                span_e32 = e32;
                                span_from_va = false;
                                has_span_locals = true;
                                sites[n_sites] = .{
                                    .kind = .span,
                                    .start = w[0].start,
                                    .end = insn.end,
                                    .pc = pc,
                                    .code = @intCast(w[11].val),
                                    .extra = @intCast(w[4].val),
                                    .orig_nest = @intCast(nest),
                                };
                                n_sites += 1;
                                matched = true;
                            }
                        }
                    }
                    // Pattern 1B: tlbCheckSpan on mem32 (`local.get cpu32; local.get l_va; i32.wrap_i64; ...`, 14 ops + br)
                    if (!matched and jc.enabled and e.mem32 and e.x.lm.active and e.x.lm.map[cm.l_e32] != locals_mod.invalid and win_n >= 14) {
                        const w = win[win_n - 14 .. win_n];
                        if (w[0].op == W.local_get and w[1].op == W.local_get and w[1].val == cm.l_va and
                            w[2].op == W.i32_wrap and
                            w[3].op == W.i32_const and w[3].val == 4095 and
                            w[4].op == W.i32_and and
                            w[5].op == W.i32_const and w[5].val >= 0 and w[5].val <= 4095 and
                            w[6].op == W.i32_add and
                            w[7].op == W.i32_const and w[7].val == 12 and
                            w[8].op == W.i32_shr_u and
                            w[9].op == W.i32_store and (w[9].imm2 & 0x40) == 0 and w[9].mem_off == span_flag_off and
                            w[10].op == W.i64_const and
                            w[11].op == W.local_set and w[11].val == cm.l_npc and
                            w[12].op == W.i64_const and w[12].val >= 0 and w[12].val < 64 and
                            w[13].op == W.local_set and w[13].val == cm.l_code and
                            !rangeHasPatch(e, fn_start + w[0].start, fn_start + insn.end))
                        {
                            const pc: u64 = @bitCast(w[10].val);
                            const c32: u32 = @truncate(@as(u64, @bitCast(w[0].val)));
                            const e32: u32 = e.x.lm.map[cm.l_e32];
                            if ((pc & 3) == 0 and (!has_span_locals or (span_from_va and span_cpu32 == c32 and span_e32 == e32))) {
                                span_cpu32 = c32;
                                span_e32 = e32;
                                span_from_va = true;
                                has_span_locals = true;
                                sites[n_sites] = .{
                                    .kind = .span,
                                    .start = w[0].start,
                                    .end = insn.end,
                                    .pc = pc,
                                    .code = @intCast(w[12].val),
                                    .extra = @intCast(w[5].val),
                                    .orig_nest = @intCast(nest),
                                };
                                n_sites += 1;
                                matched = true;
                            }
                        }
                    }
                    // Pattern 2: transferV2 (i64.const 70; set 5; i64.const tc_pos; set l_next; br)
                    if (!matched and win_n >= 4) {
                        const w = win[win_n - 4 .. win_n];
                        if (w[0].op == W.i64_const and w[0].val == jc.code_done + 6 and
                            w[1].op == W.local_set and w[1].val == cm.l_code and
                            w[2].op == W.i64_const and w[2].val >= 0 and w[2].val <= 0xffff and
                            w[3].op == W.local_set and w[3].val == l_next_id and
                            !rangeHasPatch(e, fn_start + w[0].start, fn_start + insn.end))
                        {
                            var pstart: u16 = 0;
                            if (blk_straight[nest - 1] and (blk_kind[nest - 1] == W.@"if" or blk_kind[nest - 1] == W.@"else")) {
                                const trimmed = trimColdPrefixStart(fn_bytes, blk_body_start[nest - 1], w[0].start, span_flag_off);
                                if (w[0].start > trimmed + 12 and
                                    !rangeHasPatch(e, fn_start + trimmed, fn_start + w[0].start) and
                                    isVoidStraightLine(fn_bytes, trimmed, w[0].start))
                                {
                                    pstart = @intCast(trimmed);
                                }
                            }
                            sites[n_sites] = .{
                                .kind = .v2_xfer,
                                .start = w[0].start,
                                .end = insn.end,
                                .prefix_start = pstart,
                                .code = @intCast(w[2].val),
                                .orig_nest = @intCast(nest),
                            };
                            n_sites += 1;
                            matched = true;
                        }
                    }
                    // Pattern 3: standard exit / handBack (i64.const pc; set 4; i64.const code; set 5; br)
                    if (!matched and win_n >= 4) {
                        const w = win[win_n - 4 .. win_n];
                        if (w[0].op == W.i64_const and
                            w[1].op == W.local_set and w[1].val == cm.l_npc and
                            w[2].op == W.i64_const and w[2].val >= 0 and w[2].val < 256 and
                            w[3].op == W.local_set and w[3].val == cm.l_code and
                            !rangeHasPatch(e, fn_start + w[0].start, fn_start + insn.end))
                        {
                            var pstart: u16 = 0;
                            if (blk_straight[nest - 1] and (blk_kind[nest - 1] == W.@"if" or blk_kind[nest - 1] == W.@"else")) {
                                const trimmed = trimColdPrefixStart(fn_bytes, blk_body_start[nest - 1], w[0].start, span_flag_off);
                                if (w[0].start > trimmed + 12 and
                                    !rangeHasPatch(e, fn_start + trimmed, fn_start + w[0].start) and
                                    isVoidStraightLine(fn_bytes, trimmed, w[0].start))
                                {
                                    pstart = @intCast(trimmed);
                                }
                            }
                            sites[n_sites] = .{
                                .kind = .hb,
                                .start = w[0].start,
                                .end = insn.end,
                                .prefix_start = pstart,
                                .pc = @bitCast(w[0].val),
                                .code = @intCast(w[2].val),
                                .orig_nest = @intCast(nest),
                            };
                            n_sites += 1;
                        }
                    }
                }
                if (nest > 0) blk_straight[nest - 1] = false;
                win_n = 0;
            },
            W.br_if, W.br_table, W.@"return", W.call, W.return_call, 0x11, 0x13, 0x00 => {
                if (nest > 0) blk_straight[nest - 1] = false;
                win_n = 0;
            },
            else => {
                if (win_n < win.len) {
                    win[win_n] = insn;
                    win_n += 1;
                } else {
                    for (0..win.len - 1) |wi| win[wi] = win[wi + 1];
                    win[win.len - 1] = insn;
                }
            },
        }
    }

    if (exit_open == 0 or exit_close == 0) return;

    // Decide active shared cold exit sinks (up to 6, requiring max_seen_nest + 6 < 120).
    const max_sinks = opt_max_sinks;
    const sinks = &sc.sinks;
    var n_sinks: usize = 0;
    var hb_sink_idx: i8 = -1;
    var v2_sink_idx: i8 = -1;
    var span_sink_idx: i8 = -1;
    const prefix_buf = &sc.prefix_buf;
    var prefix_buf_len: usize = 0;

    if (max_seen_nest + max_sinks < 120 and n_sites > 0) {
        // 1) `$sink_hb` (outermost, result i32): packed `((pc - pc_base) << 8) | code`
        const hb_best = findBestPcBase(sites[0..n_sites], .hb, 0x00ff_ffff);
        if (hb_best.count >= 2 and n_sinks < max_sinks) {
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
            // Account for duplicate straight-line flush prefixes (e.g. NZCV sync)
            // that can chain into `$sink_hb` so 2..3-site NZCV blocks also sink!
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
                hb_sink_idx = @intCast(n_sinks);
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
        if (v2_cnt >= 3 and v2_orig > v2_new and n_sinks < max_sinks) {
            v2_sink_idx = @intCast(n_sinks);
            sinks[n_sinks] = .{ .kind = .v2_xfer };
            n_sinks += 1;
            for (sites[0..n_sites]) |*s| {
                if (s.kind != .v2_xfer) continue;
                s.sink_idx = v2_sink_idx;
                s.packed_arg = @intCast(s.code);
            }
        }

        // 3) `$sink_span` (result i32): packed `(pc_words << 18) | (len_m1 << 6) | k`
        if (has_span_locals and n_sinks < max_sinks) {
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
                    span_sink_idx = @intCast(n_sinks);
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

        // 4) Up to 3 duplicated straight-line cold-exit prefix sinks (`$sink_p0..p2`),
        //    chaining directly into `$sink_hb` or `$sink_v2_xfer`!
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
        // Pick up to remaining sink slots with highest positive gain.
        while (n_sinks < max_sinks) {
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
                    s.start = s.prefix_start; // absorb prefix into redirected range!
                    s.sink_idx = p_sink_idx;
                }
            }
        }
    }

    // Compact active redirected sites in place (already strictly sorted & non-overlapping).
    var n_active: usize = 0;
    for (sites[0..n_sites]) |s| {
        if (s.sink_idx >= 0) {
            sites[n_active] = s;
            n_active += 1;
        }
    }
    const active_sites = sites[0..n_active];

    // Pass 1B: Count surviving large `i64.const` / `i32.const` (`|v| >= 8192`,
    // SLEB >= 3 bytes) from `exit_open` onwards (skipping redirected cold sites
    // and patched immediates, counting each active prefix sink ONCE).
    const ctab = &sc.ctab;
    var n_ctab: usize = 0;
    const countConst = struct {
        fn add(tab: *[96]ConstEntry, n: *usize, val: i64, is_i32: bool) void {
            if (val >= -8192 and val < 8192) return;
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
    }.add;

    {
        var si: usize = 0;
        var cp = exit_open;
        while (cp < fn_len) {
            while (si < n_active and active_sites[si].end <= cp) si += 1;
            if (si < n_active and cp == active_sites[si].start) {
                cp = active_sites[si].end;
                si += 1;
                continue;
            }
            const insn = decodeInsn(fn_bytes, cp, fn_len) orelse break;
            cp = insn.end;
            if ((insn.op == W.i64_const or insn.op == W.i32_const) and !isPatchedOff(e, fn_start + insn.start + 1)) {
                countConst(ctab, &n_ctab, insn.val, insn.op == W.i32_const);
            }
        }
        // Also count constants inside active prefix sinks (emitted once each).
        for (sinks[0..n_sinks]) |sk| {
            if (sk.kind != .prefix) continue;
            var pp: usize = sk.prefix_start;
            while (pp < sk.prefix_end) {
                const insn = decodeInsn(prefix_buf, pp, sk.prefix_end) orelse break;
                pp = insn.end;
                if (insn.op == W.i64_const or insn.op == W.i32_const) {
                    countConst(ctab, &n_ctab, insn.val, insn.op == W.i32_const);
                }
            }
        }
    }

    // Select profitable deduplicated constants (i64 first, then i32, appended as
    // trailing local groups so existing local indices never shift!).
    const max_c64: usize = if (e.fast_jit) 4 else 8;
    const max_c32: usize = if (e.fast_jit) 2 else 4;
    var pool64: [8]ConstEntry = undefined;
    var n_pool64: usize = 0;
    var pool32: [4]ConstEntry = undefined;
    var n_pool32: usize = 0;

    var next_local: u32 = total_locals;
    while (n_pool64 < max_c64) {
        var best_i: ?usize = null;
        var best_save: i32 = 0;
        const idx_len: i32 = @intCast(ulebLen32(next_local));
        for (ctab[0..n_ctab], 0..) |ce, idx| {
            if (ce.is_i32 or ce.count < 3) continue;
            const sl: i32 = @intCast(slebLen64(ce.val));
            const orig_b: i32 = @as(i32, ce.count) * (1 + sl);
            const new_b: i32 = (1 + sl + 1 + idx_len) + @as(i32, ce.count) * (1 + idx_len);
            const save = orig_b - new_b;
            if (save > best_save) {
                best_save = save;
                best_i = idx;
            }
        }
        const bi = best_i orelse break;
        pool64[n_pool64] = ctab[bi];
        pool64[n_pool64].local_idx = @intCast(next_local);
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
            const orig_b: i32 = @as(i32, ce.count) * (1 + sl);
            const new_b: i32 = (1 + sl + 1 + idx_len) + @as(i32, ce.count) * (1 + idx_len);
            const save = orig_b - new_b;
            if (save > best_save) {
                best_save = save;
                best_i = idx;
            }
        }
        const bi = best_i orelse break;
        pool32[n_pool32] = ctab[bi];
        pool32[n_pool32].local_idx = @intCast(next_local);
        n_pool32 += 1;
        next_local += 1;
        ctab[bi].count = 0;
    }

    if (n_sinks == 0 and n_pool64 == 0 and n_pool32 == 0) return;

    // Calculate maximum prefix growth before exit body shrinks, and verify slack.
    const extra_groups: usize = @as(usize, @intFromBool(n_pool64 > 0)) + @as(usize, @intFromBool(n_pool32 > 0));
    const max_prefix_grow: usize = 6 + (n_pool64 + n_pool32) * 14 + n_sinks * 2 + 16;
    const slack: usize = @min(free_tail, max_prefix_grow + 64);
    if (slack < max_prefix_grow) return;

    // Shift original function bytes right by `slack` so we can stream-rewrite
    // left-to-right into `e.buf[fn_start..]` with zero extra memory!
    const src_start = fn_start + slack;
    const src_end = fn_end + slack;
    std.mem.copyBackwards(u8, e.buf[src_start..src_end], e.buf[fn_start..fn_end]);

    var out: usize = fn_start;

    // 1) Emit updated local declarations (original groups + trailing const-pool groups).
    writeUlebBuf(e.buf, &out, ng + extra_groups);
    // Copy original group entries (after original `ng` uleb).
    var ng_skip: usize = 0;
    _ = readUleb(e.buf[src_start..src_end], &ng_skip, fn_len);
    const orig_groups_len = code_start - ng_skip;
    @memcpy(e.buf[out .. out + orig_groups_len], e.buf[src_start + ng_skip .. src_start + code_start]);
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

    const findConst = struct {
        fn lookup(p64: []const ConstEntry, p32: []const ConstEntry, val: i64, is_i32: bool) ?u32 {
            const slice = if (is_i32) p32 else p64;
            for (slice) |ce| {
                if (ce.val == val) return ce.local_idx;
            }
            return null;
        }
    }.lookup;

    // 2) Stream instructions from `src_start + code_start .. src_end` into `e.buf[out..]`.
    var hint_idx: usize = e.fn_hint_start;
    var op_patched: u32 = 0;
    var kb_patched: u32 = 0;
    var si: usize = 0;
    var cur_nest: u32 = 0;
    var in_exit = false;
    var emitted_sinks = false;

    var rp: usize = code_start;
    while (rp < fn_len) {
        // Insert constant-pool initialization immediately before `$exit` opens.
        if (rp == exit_open and (n_pool64 > 0 or n_pool32 > 0)) {
            for (pool64[0..n_pool64]) |ce| {
                writeK64Buf(e.buf, &out, @bitCast(ce.val));
                writeLocBuf(e.buf, &out, W.local_set, ce.local_idx);
            }
            for (pool32[0..n_pool32]) |ce| {
                writeK32Buf(e.buf, &out, @intCast(ce.val));
                writeLocBuf(e.buf, &out, W.local_set, ce.local_idx);
            }
        }

        // Redirected cold exit site: replace `[site.start .. site.end)` with `i32.const <arg>; br $sink_j`.
        if (si < n_active and rp == active_sites[si].start) {
            const site = active_sites[si];
            si += 1;
            const j: u32 = @intCast(site.sink_idx);
            const depth: u32 = (@as(u32, site.orig_nest) - 1) + (@as(u32, @intCast(n_sinks)) - 1 - j);
            writeK32Buf(e.buf, &out, site.packed_arg);
            e.buf[out] = W.br;
            out += 1;
            writeUlebBuf(e.buf, &out, depth);
            rp = site.end;
            continue;
        }

        // Emit shared cold exit sink bodies immediately before `$exit`'s closing `end`.
        if (rp == exit_close and n_sinks > 0 and !emitted_sinks) {
            emitted_sinks = true;
            // Normal fall-through from original `$exit` body skips all `n_sinks` sinks.
            e.buf[out] = W.br;
            out += 1;
            writeUlebBuf(e.buf, &out, n_sinks);

            // Close and emit sinks from innermost (`n_sinks - 1`) to outermost (`0`).
            var j_rev: usize = n_sinks;
            while (j_rev > 0) {
                j_rev -= 1;
                e.buf[out] = W.end;
                out += 1;
                const sk = sinks[j_rev];
                switch (sk.kind) {
                    .hb => {
                        // Stack: [i32: ((pc - pc_base) << 8) | code]
                        e.buf[out] = W.i64_ext_u;
                        out += 1;
                        writeLocBuf(e.buf, &out, W.local_tee, cm.l_npc);
                        writeK64Buf(e.buf, &out, 0xff);
                        e.buf[out] = W.i64_and;
                        out += 1;
                        writeLocBuf(e.buf, &out, W.local_set, cm.l_code);
                        writeLocBuf(e.buf, &out, W.local_get, cm.l_npc);
                        writeK64Buf(e.buf, &out, 8);
                        e.buf[out] = W.i64_shr_u;
                        out += 1;
                        if (sk.pc_base != 0) {
                            if (findConst(pool64[0..n_pool64], pool32[0..n_pool32], @bitCast(sk.pc_base), false)) |cloc| {
                                writeLocBuf(e.buf, &out, W.local_get, cloc);
                            } else {
                                writeK64Buf(e.buf, &out, sk.pc_base);
                            }
                            e.buf[out] = W.i64_add;
                            out += 1;
                        }
                        writeLocBuf(e.buf, &out, W.local_set, cm.l_npc);
                        if (j_rev > 0) {
                            e.buf[out] = W.br;
                            out += 1;
                            writeUlebBuf(e.buf, &out, j_rev);
                        }
                    },
                    .v2_xfer => {
                        // Stack: [i32: tc | (pos << 8)]
                        e.buf[out] = W.i64_ext_u;
                        out += 1;
                        writeLocBuf(e.buf, &out, W.local_set, l_next_id);
                        writeK64Buf(e.buf, &out, jc.code_done + 6);
                        writeLocBuf(e.buf, &out, W.local_set, cm.l_code);
                        if (j_rev > 0) {
                            e.buf[out] = W.br;
                            out += 1;
                            writeUlebBuf(e.buf, &out, j_rev);
                        }
                    },
                    .span => {
                        // Stack: [i32: (pc_words << 18) | (len_m1 << 6) | k]
                        e.buf[out] = W.i64_ext_u;
                        out += 1;
                        writeLocBuf(e.buf, &out, W.local_tee, cm.l_npc);
                        writeK64Buf(e.buf, &out, 6);
                        e.buf[out] = W.i64_shr_u;
                        out += 1;
                        e.buf[out] = W.i32_wrap;
                        out += 1;
                        writeK32Buf(e.buf, &out, 4095);
                        e.buf[out] = W.i32_and;
                        out += 1;
                        if (span_from_va) {
                            writeLocBuf(e.buf, &out, W.local_get, cm.l_va);
                            e.buf[out] = W.i32_wrap;
                            out += 1;
                        } else {
                            writeLocBuf(e.buf, &out, W.local_get, span_e32);
                        }
                        writeK32Buf(e.buf, &out, 4095);
                        e.buf[out] = W.i32_and;
                        out += 1;
                        e.buf[out] = W.i32_add;
                        out += 1;
                        writeK32Buf(e.buf, &out, 12);
                        e.buf[out] = W.i32_shr_u;
                        out += 1;
                        writeLocBuf(e.buf, &out, W.local_set, span_e32);
                        writeLocBuf(e.buf, &out, W.local_get, span_cpu32);
                        if (span_from_va) {
                            writeLocBuf(e.buf, &out, W.local_get, cm.l_va);
                            e.buf[out] = W.i32_wrap;
                            out += 1;
                        } else {
                            writeLocBuf(e.buf, &out, W.local_get, span_e32);
                        }
                        e.buf[out] = W.i32_store;
                        out += 1;
                        writeUlebBuf(e.buf, &out, 2);
                        writeUlebBuf(e.buf, &out, span_flag_off);
                        writeLocBuf(e.buf, &out, W.local_get, cm.l_npc);
                        writeK64Buf(e.buf, &out, 63);
                        e.buf[out] = W.i64_and;
                        out += 1;
                        writeLocBuf(e.buf, &out, W.local_set, cm.l_code);
                        writeLocBuf(e.buf, &out, W.local_get, cm.l_npc);
                        writeK64Buf(e.buf, &out, 18);
                        e.buf[out] = W.i64_shr_u;
                        out += 1;
                        writeK64Buf(e.buf, &out, 2);
                        e.buf[out] = W.i64_shl;
                        out += 1;
                        if (sk.pc_base != 0) {
                            if (findConst(pool64[0..n_pool64], pool32[0..n_pool32], @bitCast(sk.pc_base), false)) |cloc| {
                                writeLocBuf(e.buf, &out, W.local_get, cloc);
                            } else {
                                writeK64Buf(e.buf, &out, sk.pc_base);
                            }
                            e.buf[out] = W.i64_add;
                            out += 1;
                        }
                        writeLocBuf(e.buf, &out, W.local_set, cm.l_npc);
                        if (j_rev > 0) {
                            e.buf[out] = W.br;
                            out += 1;
                            writeUlebBuf(e.buf, &out, j_rev);
                        }
                    },
                    .prefix => {
                        // Stack: [i32: packed_arg] underneath straight-line void prefix.
                        var pp: usize = sk.prefix_start;
                        while (pp < sk.prefix_end) {
                            const pi = decodeInsn(prefix_buf, pp, sk.prefix_end).?;
                            pp = pi.end;
                            if (pi.op == W.i64_const or pi.op == W.i32_const) {
                                if (findConst(pool64[0..n_pool64], pool32[0..n_pool32], pi.val, pi.op == W.i32_const)) |cloc| {
                                    writeLocBuf(e.buf, &out, W.local_get, cloc);
                                    continue;
                                }
                            }
                            const ilen = pi.end - pi.start;
                            @memcpy(e.buf[out .. out + ilen], prefix_buf[pi.start..pi.end]);
                            out += ilen;
                        }
                        // Chain directly to outer sink `sk.chain_to` (`< j_rev`).
                        e.buf[out] = W.br;
                        out += 1;
                        writeUlebBuf(e.buf, &out, j_rev - 1 - sk.chain_to);
                    },
                }
            }
        }

        const insn = decodeInsn(e.buf[src_start..src_end], rp, fn_len).?;
        const old_rel = insn.start;
        const old_abs = fn_start + old_rel;
        rp = insn.end;

        // Update matching branch hint offset (strictly ascending).
        if (hint_idx < e.nhints) {
            const hraw = readHintRaw(e, hint_idx);
            if ((hraw & 0x7fff) == old_rel) {
                const new_rel: u16 = @intCast(out - fn_start);
                writeHintRaw(e, hint_idx, new_rel | (hraw & 0x8000));
                hint_idx += 1;
            }
        }

        // Update `rg.op_patch` / `e.kb_patch` absolute offsets when copying patched consts.
        var is_patched = false;
        if (insn.op == W.i32_const) {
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
        } else if (insn.op == W.i64_const) {
            for (e.kb_patch[0..e.n_kb_patch], 0..) |*kb_p, ki| {
                const bit = @as(u32, 1) << @intCast(ki);
                if ((kb_patched & bit) == 0 and kb_p.* == old_abs + 1) {
                    kb_p.* = out + 1;
                    kb_patched |= bit;
                    is_patched = true;
                }
            }
        }

        // Constant-pool replacement (for unpatched large constants at/after `exit_open`).
        if (!is_patched and old_rel >= exit_open and (insn.op == W.i64_const or insn.op == W.i32_const)) {
            if (findConst(pool64[0..n_pool64], pool32[0..n_pool32], insn.val, insn.op == W.i32_const)) |cloc| {
                writeLocBuf(e.buf, &out, W.local_get, cloc);
                continue;
            }
        }

        // Adjust branch depths for non-redirected branches targeting `$exit` (or outer).
        if (in_exit and n_sinks > 0 and (insn.op == W.br or insn.op == W.br_if)) {
            const d: u32 = @truncate(@as(u64, @bitCast(insn.val)));
            e.buf[out] = insn.op;
            out += 1;
            writeUlebBuf(e.buf, &out, if (d >= cur_nest - 1) d + n_sinks else d);
            continue;
        }
        if (in_exit and n_sinks > 0 and insn.op == W.br_table) {
            var tp: usize = insn.start + 1;
            const cnt = readUleb(e.buf[src_start..src_end], &tp, insn.end).?;
            e.buf[out] = W.br_table;
            out += 1;
            writeUlebBuf(e.buf, &out, cnt);
            var ti: u64 = 0;
            while (ti <= cnt) : (ti += 1) {
                const d: u32 = @truncate(readUleb(e.buf[src_start..src_end], &tp, insn.end).?);
                writeUlebBuf(e.buf, &out, if (d >= cur_nest - 1) d + n_sinks else d);
            }
            continue;
        }

        // Copy instruction verbatim.
        const ilen = insn.end - insn.start;
        @memcpy(e.buf[out .. out + ilen], e.buf[src_start + insn.start .. src_start + insn.end]);
        out += ilen;

        // Track nesting and open sink blocks immediately after `$exit` opens.
        switch (insn.op) {
            W.block, W.loop, W.@"if" => {
                cur_nest += 1;
                if (old_rel == exit_open) {
                    in_exit = true;
                    for (0..n_sinks) |_| {
                        e.buf[out] = W.block;
                        e.buf[out + 1] = W.i32_t; // all active sinks take packed i32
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
    if (is_v1) e.patch(fn_start - 5);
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

const EntryKills = struct {
    x: u32 = 0,
    flags: bool = false,
};

/// Registers / NZCV unconditionally written by the non-exiting prefix of `o`
/// before any read or possible exit, hand-back, or generic spill.
fn memberKills(o: []const Op) EntryKills {
    var read_x: u32 = 0;
    var kill_x: u32 = 0;
    var read_flags = false;
    var kill_flags = false;
    for (o) |op| {
        const fam = family(op.h);
        if (fam == .alu or fam == .bits) {
            const u = usage(op);
            read_x |= u.read;
            kill_x |= u.write & ~read_x;
            if (u.flags_read) read_flags = true;
            if (u.flags_write and !read_flags) kill_flags = true;
        } else if (fam == .branch and (op.h == .b_f or op.h == .bl_f)) {
            const u = usage(op);
            read_x |= u.read;
            kill_x |= u.write & ~read_x;
        } else {
            if (fam == .branch and op.h == .bl) kill_x |= (@as(u32, 1) << 30) & ~read_x;
            break;
        }
    }
    return .{ .x = kill_x, .flags = kill_flags };
}

fn loadRegs(e: *Emit, use: Use, kill: EntryKills) void {
    const live = (use.read | use.write) & ~kill.x;
    for (0..32) |s| {
        if (live & (@as(u32, 1) << @intCast(s)) != 0) load(e, W.i64_load, 3, @intCast(s), cm.local(@intCast(s)));
    }
    const vlive = use.vread | use.vwrite;
    for (0..32) |n| {
        if (vlive & (@as(u32, 1) << @intCast(n)) != 0) cm.loadV(e, @intCast(n));
    }
    if (use.tpidr_read or use.tpidr_write) load(e, W.i64_load, 3, O.tpidr_slot, cm.local(O.tpidr_slot));
    // regs.nzcv is the low half of its slot (fpcr the high half).
    if ((use.flags_read or use.flags_write) and !kill.flags) load(e, W.i64_load32_u, 2, O.nzcv_slot, cm.l_nzcv);
}

pub fn prologue(e: *Emit, use: Use) void {
    var kill: EntryKills = .{};
    if (!e.v2) {
        if (e.rg) |rg| {
            kill = .{ .x = std.math.maxInt(u32), .flags = true };
            for (0..rg.n) |m| {
                const all = ops(rg.cpu, rg.block(m));
                var u: usize = 0;
                while (u < all.len and supported(all[u])) u += 1;
                const mk = memberKills(all[0..u]);
                kill.x &= mk.x;
                kill.flags = kill.flags and mk.flags;
                if (kill.x == 0 and !kill.flags) break;
            }
        } else {
            kill = memberKills(e.x.member);
        }
    }
    loadRegs(e, use, kill);
}

pub fn epilogue(e: *Emit, use: Use) void {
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
    e.irqWord();
    if (!tier.multi_cpu) return;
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
