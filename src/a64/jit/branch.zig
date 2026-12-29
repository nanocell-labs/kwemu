// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//! A64 JIT, branch family (emit.zig; stream "branches and regions").
//! Semantics: opexec.zig. Every kind is translated: side exits (bcond_x,
//! cbz_x, tbz_x), conditional terminators (bcond, cbz, tbz), followed
//! branches (b_f, bl_f), b, bl, goto, and the indirect ones (br, blr).
//!
//! How each kind leaves (the core's Emit, jitcore.zig):
//!  - side exits: taken -> outside a region `e.exit(target, jc.code_side +
//!    at.k)` + `e.brExit()` (`run` refunds the rest of the block); in a
//!    region (`e.rg != null`) `e.regionSide(rg, target, at.k, at.b)`, which
//!    refunds the rest of the member and continues at a member (through its
//!    checked entry: poll, budget, decode and generation checks) or leaves;
//!  - terminators set l_npc and the code (`e.exit(target, jc.code_done)`, or
//!    a `select` between the target and b.endPc() for a conditional one, the
//!    register for br/blr) and fall through to the block's end; in a region
//!    the core then calls `memberTail`, which branches to the members the
//!    terminator may reach (br/blr compare l_npc with every member's pc; a
//!    target that is no member, misaligned or not,
//!    leaves to `run`, which raises what the interpreter would);
//!  - a terminator whose target is the block's start (`at.self_loop`; a
//!    block compiled on its own, or such a block as a region's guest) is
//!    `e.backEdge(at.b)`: poll (*irqp, and the code epoch where several CPUs
//!    exist), budget, charge, loop (in a region: the member's own loop); a
//!    conditional one only on the taken path, then it leaves to b.endPc()
//!    (in a region: `memberTail`);
//!  - b_f emits nothing, bl_f and bl set x30, blr sets x30 after reading
//!    its target (BLR X30 jumps to the old x30).
//! Conditions come from alu.zig's NZCV model, only through `alu.cond(e,
//! mask)` (a64/jit.md, NZCV); every exit path syncs it first
//! (`e.exit`, `e.backEdge`, `e.toMember` do; the select path calls
//! `jit.sync` itself).
//!
//! The region hooks below (`selfLoop`, `targets`, `memberTail`, `indirect`)
//! only describe where a block may continue.

const std = @import("std");
const ops = @import("../ops.zig");
const kwemu = @import("../../emu/kwemu.zig");
const jc = @import("../../emu/jitcore.zig");
const jit = @import("emit.zig");
const cm = @import("common.zig");
const Op = ops.Op;
const Use = jit.Use;
const Emit = jit.Emit;
const At = jit.At;
const Block = kwemu.Block;
const Region = jc.Region;
const W = jc.W;
const alu = @import("alu.zig");

pub const kinds = [_]ops.H{
    .bcond_x, .cbz_x, .tbz_x, .b_f, .bl_f, .bcond, .cbz, .tbz, .b, .bl, .br, .blr, .goto,
};

/// This family's part of the module's emission state (`e.x.branch`).
pub const Ext = struct {};

pub fn supported(o: Op) bool {
    return switch (o.h) {
        .bcond_x, .cbz_x, .tbz_x, .b_f, .bl_f, .bcond, .cbz, .tbz, .b, .bl, .br, .blr, .goto => true,
        else => false,
    };
}

pub fn usage(o: Op) Use {
    return switch (o.h) {
        .bcond_x, .bcond => .{ .flags_read = true },
        .cbz_x, .tbz_x, .cbz, .tbz => cm.rd(o.a),
        .b_f, .b, .goto => .{},
        .bl_f, .bl => cm.wr(30),
        .br => cm.rd(o.b),
        .blr => cm.rd(o.b).with(cm.wr(30)),
        else => unreachable,
    };
}

/// x30 of a followed BL: (imm & ~0xfff) + d:e (tier.zig, decode).
fn link(o: Op) u64 {
    return (o.imm & ~@as(u64, 0xfff)) +% (@as(u64, o.d) | (@as(u64, o.e) << 8));
}

/// B.cond's condition mask (ops.condMask), in d:e.
fn mask(o: Op) u16 {
    return @as(u16, o.d) | (@as(u16, o.e) << 8);
}

/// Wasm MVP i32 opcodes not re-exported in `jc.W`.
const i32_lt_s: u8 = 0x48;
const i32_lt_u: u8 = 0x49;

/// Push an i32, nonzero when conditional branch o (either form) is taken
/// (or not taken when `invert` is true) (opexec.zig: B.cond, CBZ/CBNZ, TBZ/TBNZ).
fn takenInv(e: *Emit, o: Op, invert: bool) void {
    switch (o.h) {
        .bcond, .bcond_x => {
            // AL and NV (all 16 bits): taken whatever the flags.
            const m = if (invert) ~mask(o) else mask(o);
            if (m == 0xffff) e.k32(1) else if (m == 0) e.k32(0) else alu.cond(e, m);
        },
        .cbz, .cbz_x => {
            // taken = (a & (~0 >> e)) == 0, inverted by d (CBNZ); e = 32: W
            const nz = (o.d != 0) != invert;
            cm.get(e, o.a);
            if (o.e == 32) {
                e.op(W.i32_wrap);
                if (!nz) e.op(W.i32_eqz);
            } else if (nz) {
                e.op(W.i64_eqz);
                e.op(W.i32_eqz);
            } else {
                e.op(W.i64_eqz);
            }
        },
        .tbz, .tbz_x => {
            // taken = bit d of a == e (TBZ: 0, TBNZ: 1)
            const nz = (o.e != 0) != invert;
            const bit: u6 = @intCast(o.d & 63);
            cm.get(e, o.a);
            if (bit == 31) {
                e.op(W.i32_wrap);
                e.k32(0);
                e.op(if (nz) i32_lt_s else W.i32_ge_s);
            } else if (bit == 63) {
                e.k64(0);
                e.op(if (nz) W.i64_lt_s else W.i64_ge_s);
            } else if (bit < 32) {
                e.op(W.i32_wrap);
                e.k32(@bitCast(@as(u32, 1) << @intCast(bit)));
                e.op(W.i32_and);
                if (!nz) e.op(W.i32_eqz);
            } else {
                e.k64(@as(u64, 1) << bit);
                e.op(W.i64_and);
                if (nz) {
                    e.op(W.i64_eqz);
                    e.op(W.i32_eqz);
                } else {
                    e.op(W.i64_eqz);
                }
            }
        },
        else => unreachable,
    }
}

/// True iff `o` is a standard link-register return (`RET X30`).
/// Custom-register `RET Xn` (`n != 30`, e.g. tail-calls / jump tables) is
/// treated like `BR Xn` so intra-region dispatch considers all members.
pub inline fn isRetX30(o: Op) bool {
    return o.h == .br and o.d != 0 and o.b == 30;
}

pub fn emit(e: *Emit, o: Op, at: At) void {
    switch (o.h) {
        .bcond_x, .cbz_x, .tbz_x => {
            takenInv(e, o, false);
            e.open(W.@"if", W.void_t);
            if (e.rg) |rg| e.regionSide(rg, o.imm, at.k, at.b) else {
                e.exit(o.imm, jc.code_side + at.k);
                e.brExit();
            }
            e.close();
        },
        .bcond, .cbz, .tbz => {
            if (at.self_loop) {
                takenInv(e, o, false);
                e.open(W.@"if", W.void_t);
                e.backEdge(at.b);
                e.close();
                if (e.rg) |rg| {
                    if (rg.memberAt(at.b.endPc())) |t| {
                        e.toMember(rg, t);
                    } else {
                        e.exit(at.b.endPc(), jc.code_done);
                    }
                } else {
                    e.exit(at.b.endPc(), jc.code_done);
                }
            } else if (e.rg) |rg| {
                const t_taken = rg.memberAt(o.imm);
                const t_fall = rg.memberAt(at.b.endPc());
                if (t_taken == null and t_fall == null) {
                    jit.sync(e);
                    if (e.pic_pc) {
                        e.k64(o.imm -% e.pc_base);
                        e.k64(at.b.endPc() -% e.pc_base);
                        takenInv(e, o, false);
                        e.op(W.select);
                        e.emitPcBase();
                        e.op(W.i64_add);
                    } else {
                        e.k64(o.imm);
                        e.k64(at.b.endPc());
                        takenInv(e, o, false);
                        e.op(W.select);
                    }
                    e.set(cm.l_npc);
                    e.k64(jc.code_done);
                    e.set(cm.l_code);
                } else if (t_taken != null and t_fall != null) {
                    // Put the immediately-next member (cur + 1) on the fall-through
                    // arm so V8 lowers its forward `br` to a zero-instruction fall-through.
                    const pos_cur: usize = if (e.v2) rg.pos[rg.cur] else rg.cur;
                    const pos_tk: usize = if (e.v2) rg.pos[t_taken.?] else t_taken.?;
                    const same_cl_tk = !e.v2 or rg.cl[t_taken.?] == rg.cl[rg.cur];
                    if (same_cl_tk and pos_tk == pos_cur + 1) {
                        takenInv(e, o, true);
                        e.open(W.@"if", W.void_t);
                        e.toMember(rg, t_fall.?);
                        e.close();
                        e.toMember(rg, t_taken.?);
                    } else {
                        takenInv(e, o, false);
                        e.open(W.@"if", W.void_t);
                        e.toMember(rg, t_taken.?);
                        e.close();
                        e.toMember(rg, t_fall.?);
                    }
                } else if (t_taken) |t| {
                    takenInv(e, o, false);
                    e.open(W.@"if", W.void_t);
                    e.toMember(rg, t);
                    e.close();
                    e.exit(at.b.endPc(), jc.code_done);
                } else {
                    takenInv(e, o, true);
                    e.open(W.@"if", W.void_t);
                    e.toMember(rg, t_fall.?);
                    e.close();
                    e.exit(o.imm, jc.code_done);
                }
            } else {
                jit.sync(e);
                if (e.pic_pc) {
                    e.k64(o.imm -% e.pc_base);
                    e.k64(at.b.endPc() -% e.pc_base);
                    takenInv(e, o, false);
                    e.op(W.select);
                    e.emitPcBase();
                    e.op(W.i64_add);
                } else {
                    e.k64(o.imm);
                    e.k64(at.b.endPc());
                    takenInv(e, o, false);
                    e.op(W.select);
                }
                e.set(cm.l_npc);
                e.k64(jc.code_done);
                e.set(cm.l_code);
            }
        },
        .b_f => {},
        .bl_f => {
            e.emitPc(link(o));
            cm.set(e, 30);
        },
        .b, .bl, .goto => {
            // `tier.zig` appends a synthetic `.goto` after `SVC #0`, which already
            // emitted an unconditional `exit(pc + 4, code_syscall); brExit();`.
            if (o.h == .goto and at.k > 0 and isSvc(jit.ops(e.cpu(), at.b)[at.k - 1])) return;
            if (o.h == .bl) {
                e.emitPc(at.b.endPc());
                cm.set(e, 30);
            }
            if (at.self_loop) {
                e.backEdge(at.b);
            } else if (e.rg) |rg| {
                if (rg.memberAt(o.imm)) |t| {
                    e.toMember(rg, t);
                } else {
                    if (o.h == .bl) e.emitRasPush(rg, at.b.endPc());
                    e.exit(o.imm, jc.code_done);
                }
            } else {
                e.exit(o.imm, jc.code_done);
            }
        },
        .br, .blr => {
            jit.sync(e);
            // The target first: BLR X30 jumps to the old x30.
            cm.get(e, o.b);
            // c.untag: the target and its bit 55 copied over the top byte.
            e.tee(cm.l_npc);
            e.k64(8);
            e.op(W.i64_shl);
            e.k64(8);
            e.op(W.i64_shr_s);
            e.get(cm.l_npc);
            e.op(W.i64_and);
            e.set(cm.l_npc);
            if (o.h == .blr) {
                e.emitPc(at.b.endPc());
                cm.set(e, 30);
                if (e.rg) |rg| e.emitRasPush(rg, at.b.endPc());
            }
            e.k64(jc.code_done);
            e.set(cm.l_code);
        },
        else => unreachable,
    }
}

pub fn beginMember(e: *Emit, o: []const Op) void {
    _ = .{ e, o };
}

pub fn sync(e: *Emit) void {
    _ = e;
}

// ---- region hooks (jitcore.zig, `Jit`) --------------------------------------------

/// b's terminator `last` branches to b's own start (the block keeps a module
/// of its own and becomes a wasm loop when compiled whole).
pub fn selfLoop(last: Op, b: *const Block) bool {
    return switch (last.h) {
        .bcond, .cbz, .tbz, .b, .bl, .goto => last.imm == b.pc,
        else => false,
    };
}

/// True when op `o` is an inline `SVC #0` (generic.zig `.svc`).
pub fn isSvcOp(o: Op) bool {
    return isSvc(o);
}

/// True when op `o` is an inline `SVC #0` (generic.zig `.svc`).
fn isSvc(o: Op) bool {
    return o.h == .generic and (o.aux() & 0xffe0_001f) == 0xd400_0001;
}

/// Actual intra-region branch targets emitted via `toMember`/`regionSide`
/// (unlike `targets`, excludes `bl_f`, `svc`, `blr`, and `bl`'s return site
/// `b.endPc()` which never emit a direct intra-region jump).
pub fn directTargets(o: Op, b: *const Block) [2]?u64 {
    return switch (o.h) {
        .bcond_x, .cbz_x, .tbz_x, .b, .bl, .goto => .{ o.imm, null },
        .bcond, .cbz, .tbz => .{ o.imm, b.endPc() },
        else => .{ null, null },
    };
}

/// Where op o of block b may continue that could join b's region: branch
/// targets, the fall-through of a conditional terminator, call return sites,
/// and the post-SVC continuation block (`b.endPc()`, so syscall return stubs
/// join the caller's region and return directly on re-entry).
pub fn targets(o: Op, b: *const Block) [2]?u64 {
    return switch (o.h) {
        .bcond_x, .cbz_x, .tbz_x, .b, .goto => .{ o.imm, null },
        .bcond, .cbz, .tbz, .bl => .{ o.imm, b.endPc() },
        .bl_f => .{ link(o), null },
        .blr => .{ b.endPc(), null },
        .generic => if (isSvc(o)) .{ b.endPc(), null } else .{ null, null },
        else => .{ null, null },
    };
}

/// Where op o of member b continues, for grouping a v2 region's members into
/// functions (jitcore.zig, `emitRegionV2`): branch targets, side exits, the
/// fall-through of a conditional terminator, a call's return site (where
/// the code goes on after the call), and every member after an indirect
/// jump (an interpreter's dispatch). Not a call's target and not a return
/// (BR X30): those are calls and returns between functions, not loops.
pub const Edges = struct { t: [2]?u64 = .{ null, null }, all: bool = false };
pub fn clusterEdges(o: Op, b: *const Block) Edges {
    return switch (o.h) {
        .bcond_x, .cbz_x, .tbz_x, .b, .goto => .{ .t = .{ o.imm, null } },
        .bcond, .cbz, .tbz => .{ .t = .{ o.imm, b.endPc() } },
        .bl => .{ .t = .{ b.endPc(), o.imm } },
        .blr => .{ .t = .{ b.endPc(), null } },
        .br => .{ .all = !isRetX30(o) },
        else => .{},
    };
}

/// Whether block `tb` starts immediately after a BL or BLR (a plausible RET
/// return site). Page-start blocks (offset 0) return true conservatively.
pub fn isCallReturnSite(tb: *const Block) bool {
    if (tb.pc & 0xfff == 0) return true;
    const prev = kwemu.Cpu.hostRead(u32, tb.host - 4);
    return (prev & 0xfc00_0000 == 0x9400_0000) or (prev & 0xffff_fc1f == 0xd63f_0000);
}

/// Emit a balanced binary-search dispatch over `cands` (sorted by ascending pc).
fn dispatchRange(e: *Emit, rg: *Region, cands: []const u8) void {
    if (cands.len == 0) return;
    if (cands.len <= 3) {
        for (cands) |t| e.targetIf(rg, t);
        return;
    }
    const mid = cands.len / 2;
    const mid_pc = rg.block(cands[mid]).pc;
    e.get(cm.l_npc);
    e.emitPc(mid_pc);
    e.op(W.i64_lt_u);
    e.open(W.@"if", W.void_t);
    dispatchRange(e, rg, cands[0..mid]);
    e.op(W.@"else");
    dispatchRange(e, rg, cands[mid..]);
    e.close();
}

/// Emit a balanced binary-search dispatch using precomputed `i32` delta
/// `cm.l_e32 = (u32)((l_npc - min_pc) >> shift)` (tiny ARM64 imm12 constants,
/// zero 64-bit PC materializations, and `<= 3`-way flat leaves).
/// When `top_on_stack` is true, `cm.l_e32` is already on the Wasm stack (from
/// `e.tee(cm.l_e32)`), avoiding a redundant `local.set` + `local.get` pair.
fn dispatchRangeDelta32(e: *Emit, rg: *Region, min_pc: u64, shift: u2, cands: []const u8, top_on_stack: bool) void {
    if (cands.len == 0) return;
    if (cands.len <= 3) {
        for (cands, 0..) |t, ci| {
            const off32: u32 = @truncate((rg.block(t).pc - min_pc) >> shift);
            if (!(top_on_stack and ci == 0)) e.get(cm.l_e32);
            if (off32 == 0) {
                e.op(W.i32_eqz);
            } else {
                e.k32(@bitCast(off32));
                e.op(W.i32_eq);
            }
            e.open(W.@"if", W.void_t);
            e.toMember(rg, t);
            e.close();
        }
        return;
    }
    const mid = cands.len / 2;
    const mid_off: u32 = @truncate((rg.block(cands[mid]).pc - min_pc) >> shift);
    if (!top_on_stack) e.get(cm.l_e32);
    e.k32(@bitCast(mid_off));
    e.op(i32_lt_u);
    e.open(W.@"if", W.void_t);
    dispatchRangeDelta32(e, rg, min_pc, shift, cands[0..mid], false);
    e.op(W.@"else");
    dispatchRangeDelta32(e, rg, min_pc, shift, cands[mid..], false);
    e.close();
}

/// Dispatch an indirect jump (`BR`/`BLR`/`RET`) to any matching candidate
/// member:
/// - For 1–2 candidates: direct equality checks (`targetIf`).
/// - For 4+ aligned candidates within a compact stride-shifted span: a single
///   `rotr64(l_npc - min_pc, shift)` unsigned bounds+alignment check followed by
///   a native Wasm `br_table` jump table (1 indirect branch instead of a chain
///   of unpredictable binary-search branches in switch/bytecode interpreters).
/// - Otherwise (3 candidates, sparse/wide span, or tight emit buffer): a single
///   unsigned range check `(l_npc - min_pc) <= span` followed by balanced
///   binary search on the 32-bit delta (`rotr64(delta, 2)` for 4–16 KiB spans).
fn dispatchIndirect(e: *Emit, rg: *Region, ret_only: bool) void {
    var cands: [jc.max_members]u8 = undefined;
    var nc: usize = 0;
    for (0..rg.n) |t| {
        if (ret_only and !isCallReturnSite(rg.block(t))) continue;
        cands[nc] = @intCast(t);
        nc += 1;
    }
    if (nc == 0) return;
    if (nc <= 2) {
        for (cands[0..nc]) |t| e.targetIf(rg, t);
        return;
    }
    // Insertion sort by ascending block pc (nc <= max_members).
    var i: usize = 1;
    while (i < nc) : (i += 1) {
        const key = cands[i];
        const key_pc = rg.block(key).pc;
        var j = i;
        while (j > 0 and rg.block(cands[j - 1]).pc > key_pc) : (j -= 1) {
            cands[j] = cands[j - 1];
        }
        cands[j] = key;
    }
    const min_pc = rg.block(cands[0]).pc;
    const max_pc = rg.block(cands[nc - 1]).pc;
    const span = max_pc - min_pc;

    // Dense intra-region jump-table dispatch (`br_table`) for >= 6 aligned
    // candidates with >= 35% table density and at most 64 empty miss holes:
    // `rotr64(l_npc - min_pc, shift)` checks BOTH range and `(1 << shift)`
    // alignment in a single unsigned compare (misaligned or off-stride PCs
    // rotate nonzero low bits into bits 64-shift..63 and fail `<= table_len - 1`).
    // Sparser or smaller sets fall back to the compact `delta32` binary search.
    if (nc >= 6 and span > 0 and (min_pc & 3) == 0) {
        var diff_or: u64 = 0;
        var all_aligned = true;
        for (cands[1..nc]) |t| {
            const d = rg.block(t).pc - min_pc;
            if ((d & 3) != 0) {
                all_aligned = false;
                break;
            }
            diff_or |= d;
        }
        if (all_aligned and diff_or != 0) {
            const shift: u6 = @min(@as(u6, 6), @as(u6, @intCast(@ctz(diff_or))));
            const table_len: u64 = (span >> shift) + 1;
            const dense_ok = (@as(u64, nc) * 100 >= table_len * 35) and (table_len - nc <= 64);
            const max_table: u64 = if (ret_only)
                (if (e.fast_jit) 64 else 256)
            else if (rg.cur >= rg.n)
                (if (e.fast_jit) 512 else 4096)
            else blk_cap: {
                var br_sites: usize = 0;
                for (0..rg.n) |m| {
                    if (e.v2 and rg.cl[m] != rg.cl[rg.cur]) continue;
                    const mb = rg.block(m);
                    const mops = jit.ops(rg.cpu, mb);
                    if (mops.len > 0 and (mops[mops.len - 1].h == .br or mops[mops.len - 1].h == .blr)) {
                        br_sites += 1;
                    }
                }
                const budget: u64 = if (e.fast_jit) 512 else 4096;
                break :blk_cap @max(@as(u64, 64), budget / @max(@as(usize, 1), br_sites));
            };
            if (dense_ok and table_len <= max_table and e.pos + table_len + nc * 16 + 1024 < jc.buf_size) {
                e.get(cm.l_npc);
                e.emitPc(min_pc);
                e.op(W.i64_sub);
                e.k64(shift);
                e.op(W.i64_rotr);
                e.tee(cm.l_e);
                e.k64(table_len - 1);
                e.op(W.i64_le_u);
                e.open(W.@"if", W.void_t);
                // nc + 1 nested blocks: depth 0..nc-1 = cands[0..nc-1], depth nc = miss.
                for (0..nc + 1) |_| e.open(W.block, W.void_t);
                e.get(cm.l_e);
                e.op(W.i32_wrap);
                e.op(W.br_table);
                e.uleb(table_len);
                var ci: usize = 0;
                var slot: u64 = 0;
                while (slot < table_len) : (slot += 1) {
                    if (ci < nc and ((rg.block(cands[ci]).pc - min_pc) >> shift) == slot) {
                        e.uleb(ci);
                        ci += 1;
                    } else {
                        e.uleb(nc);
                    }
                }
                e.uleb(nc);
                for (cands[0..nc]) |t| {
                    e.close();
                    e.toMember(rg, t);
                }
                e.close(); // miss -> falls through out of `if`
                e.close(); // if (delta <= table_len - 1)
                return;
            }
        }
    }

    const use_delta32 = e.hasPtrs() and span <= 0xffff_ffff;
    var use_rotr = false;
    if (use_delta32 and span > 4095 and span <= 16380 and (min_pc & 3) == 0 and (max_pc & 3) == 0) {
        use_rotr = true;
        for (cands[0..nc]) |t| {
            if ((rg.block(t).pc & 3) != 0) {
                use_rotr = false;
                break;
            }
        }
    }
    e.get(cm.l_npc);
    e.emitPc(min_pc);
    e.op(W.i64_sub);
    if (use_rotr) {
        e.k64(2);
        e.op(W.i64_rotr);
    }
    if (use_delta32) e.tee(cm.l_e);
    e.k64(if (use_rotr) span >> 2 else span);
    e.op(W.i64_le_u);
    e.open(W.@"if", W.void_t);
    if (use_delta32) {
        e.get(cm.l_e);
        e.op(W.i32_wrap);
        e.tee(cm.l_e32);
        dispatchRangeDelta32(e, rg, min_pc, if (use_rotr) 2 else 0, cands[0..nc], true);
    } else {
        dispatchRange(e, rg, cands[0..nc]);
    }
    e.close();
}

/// Shared indirect-branch (`BR`/`BLR`) dispatcher emitted once per region/cluster
/// when >= 2 non-RET indirect branch sites exist (`emitMembersOf`'s `$shared_br`),
/// collapsing `O(B * N)` CFG edges and duplicate `br_table`s down to `O(B + N)`.
pub fn dispatchSharedBr(e: *Emit, rg: *Region) void {
    dispatchIndirect(e, rg, false);
}

/// Shared link-register return (`RET X30`) dispatcher emitted once per
/// region/cluster when >= 2 `RET X30` sites exist (`emitMembersOf`'s
/// `$shared_ret`), avoiding copy-pasting the return dispatcher at every `RET`.
pub fn dispatchSharedRet(e: *Emit, rg: *Region) void {
    dispatchIndirect(e, rg, true);
}

/// True iff at least one member in `rg` is a plausible `RET X30` return site.
pub fn hasRetCandidates(rg: *const Region) bool {
    for (0..rg.n) |t| {
        if (isCallReturnSite(rg.block(t))) return true;
    }
    return false;
}

/// After member b's terminator `last`: handle indirect jumps (comparing l_npc
/// with every member; RET only compares with call return sites) and report
/// whether `branch.emit` already left on every path (so `emitMember` can omit
/// the trailing `region_out` + `brExit`).
pub fn memberTail(e: *Emit, rg: *Region, b: *const Block, last: Op) bool {
    switch (last.h) {
        .b, .bl, .goto => return last.imm == b.pc or rg.memberAt(last.imm) != null or
            (last.h == .goto and b.n >= 2 and isSvc(jit.ops(rg.cpu, b)[b.n - 2])),
        .bcond, .cbz, .tbz => {
            if (last.imm == b.pc) return rg.memberAt(b.endPc()) != null;
            return rg.memberAt(last.imm) != null and rg.memberAt(b.endPc()) != null;
        },
        .br => {
            const ret30 = isRetX30(last);
            if (ret30 and rg.ret_block != 0) {
                e.op(W.br);
                e.uleb(e.nest - rg.ret_block);
                return true;
            }
            if (!ret30 and rg.br_block != 0) {
                e.op(W.br);
                e.uleb(e.nest - rg.br_block);
                return true;
            }
            dispatchIndirect(e, rg, ret30);
            return false;
        },
        .blr => {
            if (rg.br_block != 0) {
                e.op(W.br);
                e.uleb(e.nest - rg.br_block);
                return true;
            }
            dispatchIndirect(e, rg, false);
            return false;
        },
        // SVC already emitted unconditional `e.exit(pc + 4, code_syscall); e.brExit();`.
        .generic => return isSvc(last),
        else => return false,
    }
}

/// Statistics: an indirect-jump terminator.
pub fn indirect(last: Op) bool {
    return last.h == .br or last.h == .blr;
}

// ---- tests (kindtest.zig) -----------------------------------------------------------

const kt = @import("kindtest.zig");

/// B or BL (`bl`) from pc to a random word of the second code page (all SVC):
/// a terminator.
fn far(r: std.Random, pc: u64, bl: bool) u32 {
    const t = kt.code_va + 4096 + 4 * r.uintLessThan(u64, 1024);
    const off: u32 = @truncate((t -% pc) >> 2);
    return (if (bl) @as(u32, 0x9400_0000) else 0x1400_0000) | (off & 0x3ff_ffff);
}
/// B or BL a few words forward in the same page: followed (b_f, bl_f).
fn near(r: std.Random, bl: bool) u32 {
    return (if (bl) @as(u32, 0x9400_0000) else 0x1400_0000) | (1 + r.uintLessThan(u32, 3));
}

test "a64 jit branch: b_f" {
    try kt.kind(.b_f, struct {
        fn g(r: std.Random, out: []u32, pc: u64) usize {
            _ = pc;
            out[0] = if (r.boolean()) near(r, false) else kt.movi(r);
            return 1;
        }
    }.g, .{});
}
test "a64 jit branch: bl_f" {
    try kt.kind(.bl_f, struct {
        fn g(r: std.Random, out: []u32, pc: u64) usize {
            _ = pc;
            out[0] = if (r.boolean()) near(r, true) else kt.movi(r);
            return 1;
        }
    }.g, .{});
}
test "a64 jit branch: b" {
    try kt.kind(.b, struct {
        fn g(r: std.Random, out: []u32, pc: u64) usize {
            out[0] = if (r.uintLessThan(u32, 8) == 0) far(r, pc, false) else kt.movi(r);
            return 1;
        }
    }.g, .{});
}
test "a64 jit branch: bl" {
    try kt.kind(.bl, struct {
        fn g(r: std.Random, out: []u32, pc: u64) usize {
            out[0] = if (r.uintLessThan(u32, 8) == 0) far(r, pc, true) else kt.movi(r);
            return 1;
        }
    }.g, .{});
}
test "a64 jit branch: goto (blocks cut at max_block instructions)" {
    try kt.kind(.goto, struct {
        fn g(r: std.Random, out: []u32, pc: u64) usize {
            _ = pc;
            out[0] = kt.movi(r);
            return 1;
        }
    }.g, .{ .words = 150 });
}

// ---- encodings (tests) ----------------------------------------------------------------

fn off19(pc: u64, t: u64) u32 {
    return @as(u32, @truncate((t -% pc) >> 2)) & 0x7ffff;
}
fn encBcond(cond: u32, pc: u64, t: u64) u32 {
    return 0x5400_0000 | (off19(pc, t) << 5) | cond;
}
fn encCbz(sf: bool, nz: bool, rt: u32, pc: u64, t: u64) u32 {
    return (@as(u32, @intFromBool(sf)) << 31) | 0x3400_0000 | (@as(u32, @intFromBool(nz)) << 24) | (off19(pc, t) << 5) | rt;
}
fn encTbz(bit: u32, nz: bool, rt: u32, pc: u64, t: u64) u32 {
    const off14 = @as(u32, @truncate((t -% pc) >> 2)) & 0x3fff;
    return ((bit >> 5) << 31) | 0x3600_0000 | (@as(u32, @intFromBool(nz)) << 24) | ((bit & 31) << 19) | (off14 << 5) | rt;
}
fn encAdr(rd: u32, pc: u64, t: u64) u32 {
    const d: u32 = @truncate(t -% pc);
    return 0x1000_0000 | ((d & 3) << 29) | (((d >> 2) & 0x7ffff) << 5) | rd;
}
fn encB(pc: u64, t: u64) u32 {
    return 0x1400_0000 | (@as(u32, @truncate((t -% pc) >> 2)) & 0x3ff_ffff);
}
fn encBl(pc: u64, t: u64) u32 {
    return 0x9400_0000 | (@as(u32, @truncate((t -% pc) >> 2)) & 0x3ff_ffff);
}
fn encBr(rn: u32) u32 {
    return 0xd61f_0000 | (rn << 5);
}
fn encBlr(rn: u32) u32 {
    return 0xd63f_0000 | (rn << 5);
}
fn encRet(rn: u32) u32 {
    return 0xd65f_0000 | (rn << 5);
}
fn movz(rd: u32, imm: u32) u32 {
    return 0xd280_0000 | ((imm & 0xffff) << 5) | rd;
}
const svc = @import("../machine.zig").svc0;

// ---- per-kind tests -----------------------------------------------------------------

/// ADDS/SUBS (immediate), CMP/CMN among them: changes NZCV inside a program
/// (handed back while alu.zig does not translate it).
fn flagsWord(r: std.Random) u32 {
    const rd: u32 = if (r.boolean()) 31 else kt.dst(r);
    return 0x3100_0000 | kt.sf(r) | (r.uintLessThan(u32, 2) << 30) | (r.uintLessThan(u32, 4096) << 10) | (kt.anyReg(r) << 5) | rd;
}
/// Mostly movi; nop, a flag-setting op, a followed BL now and then.
fn filler(r: std.Random) u32 {
    return switch (r.uintLessThan(u32, 16)) {
        0 => flagsWord(r),
        1 => kt.nop(r),
        2 => near(r, true),
        else => kt.movi(r),
    };
}
/// Target of a conditional branch at pc: the program start (a loop: the
/// first block's terminator), a few words ahead or back, the second code
/// page (all SVC). Side exits and terminators both occur.
fn condTarget(r: std.Random, pc: u64) u64 {
    return switch (r.uintLessThan(u32, 8)) {
        0, 1 => kt.code_va,
        2, 3, 4 => pc +% 4 * (1 + r.uintLessThan(u64, 8)),
        5 => if (pc >= kt.code_va + 16) pc - 4 * (1 + r.uintLessThan(u64, 4)) else pc + 8,
        else => kt.code_va + 4096 + 4 * r.uintLessThan(u64, 1024),
    };
}
/// One conditional branch of family f (0 B.cond, 1 CBZ/CBNZ, 2 TBZ/TBNZ)
/// in four words, else filler.
fn CondGen(comptime f: u2) kt.Gen {
    return struct {
        fn g(r: std.Random, out: []u32, pc: u64) usize {
            if (r.uintLessThan(u32, 4) != 0) {
                out[0] = filler(r);
                return 1;
            }
            const t = condTarget(r, pc);
            out[0] = switch (f) {
                0 => encBcond(r.uintLessThan(u32, 16), pc, t),
                1 => encCbz(r.boolean(), r.boolean(), kt.anyReg(r), pc, t),
                else => encTbz(r.uintLessThan(u32, 64), r.boolean(), kt.anyReg(r), pc, t),
            };
            return 1;
        }
    }.g;
}

test "a64 jit branch: bcond_x" {
    try kt.kind(.bcond_x, CondGen(0), .{ .budget = 20_000 });
}
test "a64 jit branch: bcond" {
    try kt.kind(.bcond, CondGen(0), .{ .budget = 20_000 });
}
test "a64 jit branch: cbz_x" {
    try kt.kind(.cbz_x, CondGen(1), .{ .budget = 20_000 });
}
test "a64 jit branch: cbz" {
    try kt.kind(.cbz, CondGen(1), .{ .budget = 20_000 });
}
test "a64 jit branch: tbz_x" {
    try kt.kind(.tbz_x, CondGen(2), .{ .budget = 20_000 });
}
test "a64 jit branch: tbz" {
    try kt.kind(.tbz, CondGen(2), .{ .budget = 20_000 });
}

/// Target of an indirect branch whose ADR is at pc: the program start, any
/// word of the program, ahead, the second page, a misaligned address.
fn indTarget(r: std.Random, pc: u64) u64 {
    return switch (r.uintLessThan(u32, 8)) {
        0 => kt.code_va,
        1, 2 => kt.code_va + 4 * r.uintLessThan(u64, 24),
        3, 4 => pc + 8 + 4 * r.uintLessThan(u64, 8),
        5 => kt.code_va + 4096 + 4 * r.uintLessThan(u64, 1024),
        6 => pc + 9 + r.uintLessThan(u64, 3), // misaligned
        else => if (pc >= kt.code_va + 16) pc - 4 * (1 + r.uintLessThan(u64, 4)) else pc + 8,
    };
}
/// `orr xN, xN, #M` with M one of bit 60 (OCaml 5's mark of a scanned
/// return address), the whole top byte, or bit 55, which keeps the top
/// byte and faults.
fn encTag(r: std.Random, rn: u32) u32 {
    const masks = [_]u32{ 0xb244_0000, 0xb248_1c00, 0xb249_0000 };
    return masks[r.uintLessThan(usize, masks.len)] | (rn << 5) | rn;
}
/// `adr xN, T; [orr xN, xN, #tag;] br/blr xN` (x16, or x30: BLR X30 jumps to the old x30), RET
/// (x30 random or a link), BR to an unmapped page (x23) or to XZR, else
/// filler (which has followed BLs, so RET also returns to links).
fn genIndirect(r: std.Random, out: []u32, pc: u64) usize {
    switch (r.uintLessThan(u32, 16)) {
        0...3 => {
            const rn: u32 = if (r.boolean()) 16 else 30;
            out[0] = encAdr(rn, pc, indTarget(r, pc));
            var n: usize = 1;
            if (r.boolean()) {
                out[n] = encTag(r, rn);
                n += 1;
            }
            out[n] = if (r.boolean()) encBr(rn) else encBlr(rn);
            return n + 1;
        },
        4 => out[0] = encRet(30),
        5 => out[0] = if (r.boolean()) encBr(23) else encBlr(31),
        else => out[0] = filler(r),
    }
    return 1;
}

test "a64 jit branch: br" {
    try kt.kind(.br, genIndirect, .{ .budget = 20_000 });
}
test "a64 jit branch: blr" {
    try kt.kind(.blr, genIndirect, .{ .budget = 20_000 });
}

// ---- exhaustive conditions, loops, budgets, interrupts, the code epoch ---------------

const mach = @import("../machine.zig");
const Machine = mach.Machine;
const Regs = mach.Regs;
const tier = @import("../tier.zig");
const jt = @import("tests.zig");
const tt = std.testing;
const R: u64 = 2;
const Wr: u64 = 4;
const X: u64 = 8;

/// Two machines, one running kw_run (the JIT with an eager host in the
/// wasm64 unit tests), one the reference loop; code pages at 0x10000 and
/// 0x20000 (unused words SVC), a data page at 0x40000.
const Pair = struct {
    m: [2]Machine,

    fn init() !Pair {
        var p: Pair = .{ .m = .{ try Machine.init(tt.allocator), try Machine.init(tt.allocator) } };
        for (&p.m) |*m| {
            m.map(0x10000, m.frame(), R | X);
            m.map(0x20000, m.frame(), R | X);
            m.mapData(0x40000, 1);
            // Regions grow along the first exit towards another page.
            if (jc.enabled) m.cpu.priv.jit.grow_threshold = 1;
        }
        return p;
    }
    fn deinit(p: *Pair) void {
        for (&p.m) |*m| m.deinit();
    }
    /// New code at 0x10000 and 0x20000 (the rest SVC); drops what was
    /// decoded and compiled.
    fn load(p: *Pair, page0: []const u32, page1: []const u32) void {
        for (&p.m) |*m| {
            for ([_]u64{ 0x10000, 0x20000 }, [_][]const u32{ page0, page1 }) |va, w| {
                const words: []align(1) u32 = std.mem.bytesAsSlice(u32, m.at(va)[0..4096]);
                @memset(words, svc);
                @memcpy(words[0..w.len], w);
            }
            m.cpu.resetCache();
            m.cpu.flushAll();
        }
    }
    /// Run both from `regs`; event, icount, registers, event details and
    /// memory must match. Returns the event.
    fn go(p: *Pair, regs: Regs, budget: u64) !u32 {
        for (&p.m) |*m| {
            m.regs = regs;
            m.cpu.icount = 0;
        }
        const T = &p.m[0];
        const Rf = &p.m[1];
        const et = T.run(budget);
        const er = Rf.runRef(budget);
        var bad = et != er or T.cpu.icount != Rf.cpu.icount or !std.mem.eql(u8, std.mem.asBytes(&T.regs), std.mem.asBytes(&Rf.regs));
        if (et != mach.EV_BUDGET and !std.mem.eql(u8, std.mem.asBytes(&T.cpu.ev), std.mem.asBytes(&Rf.cpu.ev))) bad = true;
        if (!std.mem.eql(u8, T.mem[0..@intCast(T.next)], Rf.mem[0..@intCast(Rf.next)])) bad = true;
        if (bad) {
            std.debug.print("budget {d}: kw_run event {d} icount {d} pc 0x{x}, reference {d} icount {d} pc 0x{x}\n", .{ budget, et, T.cpu.icount, T.regs.pc, er, Rf.cpu.icount, Rf.regs.pc });
            for (0..31) |k| if (T.regs.x[k] != Rf.regs.x[k]) std.debug.print("  x{d}: 0x{x} vs 0x{x}\n", .{ k, T.regs.x[k], Rf.regs.x[k] });
            if (T.regs.nzcv != Rf.regs.nzcv) std.debug.print("  nzcv: 0x{x} vs 0x{x}\n", .{ T.regs.nzcv, Rf.regs.nzcv });
            return error.TestUnexpectedResult;
        }
        return et;
    }
};

/// Whether some module of m's CPU holds a region of several members.
fn regionFormed(m: *Machine) bool {
    if (!jc.enabled) return false;
    for (jc.pool(m.cpu)) |e| {
        if (e.owner != 0 and e.members[1] != 0) return true;
    }
    return false;
}

/// A conditional branch for `forms`: B.cond `cond`, CB(N)Z `sf` `rt`, or
/// TB(N)Z bit `bit` of `rt`.
const CondB = struct {
    h: enum { bcond, cbz, tbz },
    cond: u32 = 0,
    sf: bool = true,
    nz: bool = false,
    rt: u32 = 5,
    bit: u32 = 0,

    fn at(c: CondB, pc: u64, t: u64) u32 {
        return switch (c.h) {
            .bcond => encBcond(c.cond, pc, t),
            .cbz => encCbz(c.sf, c.nz, c.rt, pc, t),
            .tbz => encTbz(c.bit, c.nz, c.rt, pc, t),
        };
    }
};

/// Run conditional branch `c` from `regs` (taken or not: `taken`) in every
/// shape the JIT emits: a side exit, a self-loop's terminator, a terminator
/// that is a block's last instruction (`max_block`; the select), a side
/// exit and a last-instruction terminator in a region on one page (A: movz;
/// br x20 -> B, which branches back to A when taken, else on to C: svc),
/// each against the reference and the expected outcome.
fn forms(p: *Pair, c: CondB, regs0: Regs, is_taken: bool) !void {
    var regs = regs0;
    regs.pc = 0x10000;
    regs.x[20] = 0x10100;
    regs.x[21] = 0x10200;
    var w: [80]u32 = undefined;
    // 0: side exit: taken -> x0 = 2, else x0 = 1.
    p.load(&.{ c.at(0x10000, 0x1000c), movz(0, 1), svc, movz(0, 2), svc }, &.{});
    try tt.expectEqual(@as(u32, mach.EV_SYSCALL), try p.go(regs, 1000));
    try tt.expectEqual(@as(u64, if (is_taken) 2 else 1), p.m[0].regs.x[0]);
    // 1: a self-loop: L: movz x1, #3; cond L; movz x0, #1; svc.
    p.load(&.{ movz(1, 3), c.at(0x10004, 0x10000), movz(0, 1), svc }, &.{});
    try tt.expectEqual(@as(u32, if (is_taken) mach.EV_BUDGET else mach.EV_SYSCALL), try p.go(regs, 101));
    // 2: max_block - 1 movz, then the branch as the block's last
    // instruction (a terminator that is no loop) to 0x10200: taken -> x0 = 2.
    const last = tier.max_block - 1;
    for (0..last) |k| w[k] = movz(1, @intCast(k));
    w[last] = c.at(0x10000 + last * 4, 0x10200);
    w[last + 1] = movz(0, 1);
    w[last + 2] = svc;
    var page: [0x90]u32 = @splat(svc);
    @memcpy(page[0 .. last + 3], w[0 .. last + 3]);
    page[0x80] = movz(0, 2);
    p.load(&page, &.{});
    try tt.expectEqual(@as(u32, mach.EV_SYSCALL), try p.go(regs, 1000));
    try tt.expectEqual(@as(u64, if (is_taken) 2 else 1), p.m[0].regs.x[0]);
    // 3: a region: A (0x10000): movz x1, #1; br x20. B (0x10100): cond A
    // (a side exit); br x21. C (0x10200): svc.
    page = @splat(svc);
    page[0] = movz(1, 1);
    page[1] = encBr(20);
    page[0x40] = c.at(0x10100, 0x10000);
    page[0x41] = encBr(21);
    p.load(&page, &.{});
    try tt.expectEqual(@as(u32, if (is_taken) mach.EV_BUDGET else mach.EV_SYSCALL), try p.go(regs, 301));
    if (is_taken and jc.enabled) try tt.expect(regionFormed(&p.m[0]));
    // 4: the same with B = max_block - 1 movz, then the branch to A as its
    // last instruction (a terminator in a region, through memberTail).
    var big: [0x90]u32 = @splat(svc);
    big[0] = movz(1, 1);
    big[1] = encBr(20);
    for (0..last) |k| big[0x40 + k] = movz(2, @intCast(k));
    big[0x40 + last] = c.at(0x10100 + last * 4, 0x10000);
    p.load(&big, &.{});
    try tt.expectEqual(@as(u32, if (is_taken) mach.EV_BUDGET else mach.EV_SYSCALL), try p.go(regs, 1001));
    if (is_taken and jc.enabled) try tt.expect(regionFormed(&p.m[0]));
}

test "a64 jit branch: indirect targets ignore their top byte" {
    var p = try Pair.init();
    defer p.deinit();
    // BR, BLR and RET to 0x20010 with a tag in the top byte, as OCaml 5
    // marks a scanned return address with bit 60; SVC there.
    for ([_]u32{ encBr(20), encBlr(20), encRet(20), encBlr(30) }) |inst| {
        p.load(&.{inst}, &.{});
        for ([_]u64{ 0x1000_0000_0002_0010, 0xff00_0000_0002_0010 }) |t| {
            var regs: Regs = .{};
            regs.pc = 0x10000;
            regs.x[20] = t;
            regs.x[30] = t;
            try tt.expectEqual(@as(u32, mach.EV_SYSCALL), try p.go(regs, 1000));
            try tt.expectEqual(@as(u64, 0x20014), p.m[0].regs.pc);
        }
        // Bit 55 set: the address is kept whole (TBI1 is clear) and faults,
        // or is misaligned, there.
        for ([_]u64{ 0x1080_0000_0002_0010, 0x0080_0000_0002_0010, 0x0080_0000_0002_0012 }) |t| {
            var regs: Regs = .{};
            regs.pc = 0x10000;
            regs.x[20] = t;
            regs.x[30] = t;
            _ = try p.go(regs, 1000);
            try tt.expectEqual(t, p.m[0].regs.pc);
            try tt.expectEqual(t, p.m[0].cpu.ev.addr);
        }
    }
}

test "a64 jit branch: tagged returns and branches inside a compiled region" {
    var p = try Pair.init();
    defer p.deinit();
    // As OCaml 5 code runs after a minor GC: A calls B, which marks its
    // return address with bit 60 and returns through it; A then loops
    // through a tagged BR in x20 until x1 is 0.
    //   A: 0x10000 subs x1, x1, #1; b.eq C; bl B; br x20     C: svc
    //   B: 0x20000 orr x30, x30, #1 << 60; ret
    const a = [_]u32{
        0xf100_0421, // subs x1, x1, #1
        encBcond(0, 0x10004, 0x10010), // b.eq C
        encBl(0x10008, 0x20000),
        encBr(20),
    };
    p.load(&a, &.{ 0xb244_03de, encRet(30) });
    var regs: Regs = .{};
    regs.pc = 0x10000;
    regs.x[1] = 2000;
    regs.x[20] = 0x0100_0000_0001_0000;
    try tt.expectEqual(@as(u32, mach.EV_SYSCALL), try p.go(regs, 100_000));
    try tt.expectEqual(@as(u64, 0x10014), p.m[0].regs.pc);
    if (jc.enabled) try tt.expect(regionFormed(&p.m[0]));
}

test "a64 jit branch: B.cond, every condition against every NZCV value" {
    var p = try Pair.init();
    defer p.deinit();
    for (0..16) |cond| {
        const m = ops.condMask(@intCast(cond));
        for (0..16) |f| {
            var regs: Regs = .{};
            regs.nzcv = @as(u32, @intCast(f)) << 28;
            try forms(&p, .{ .h = .bcond, .cond = @intCast(cond) }, regs, (m >> @intCast(f)) & 1 != 0);
        }
    }
}

test "a64 jit branch: CBZ/CBNZ, W and X, on edge values" {
    var p = try Pair.init();
    defer p.deinit();
    const vals = [_]u64{ 0, 1, 0x8000_0000, 0xffff_ffff, 1 << 32, 0xffff_ffff_0000_0000, 1 << 63, ~@as(u64, 0) };
    for ([_]bool{ false, true }) |sf| for ([_]bool{ false, true }) |nz| {
        for (vals) |v| {
            var regs: Regs = .{};
            regs.x[5] = v;
            const zero = (if (sf) v else v & 0xffff_ffff) == 0;
            try forms(&p, .{ .h = .cbz, .sf = sf, .nz = nz }, regs, zero != nz);
        }
        // XZR: always zero.
        try forms(&p, .{ .h = .cbz, .sf = sf, .nz = nz, .rt = 31 }, .{}, !nz);
    };
}

test "a64 jit branch: TBZ/TBNZ, every bit index" {
    var p = try Pair.init();
    defer p.deinit();
    for (0..64) |bit| for ([_]bool{ false, true }) |nz| {
        const one = @as(u64, 1) << @intCast(bit);
        for ([_]u64{ one, ~one, 0, ~@as(u64, 0) }) |v| {
            var regs: Regs = .{};
            regs.x[5] = v;
            try forms(&p, .{ .h = .tbz, .bit = @intCast(bit), .nz = nz }, regs, (v & one != 0) == nz);
        }
        if (bit % 16 == 0) try forms(&p, .{ .h = .tbz, .bit = @intCast(bit), .nz = nz, .rt = 31 }, .{}, !nz);
    };
}

/// Loops for the budget, interrupt and epoch tests: page 0, page 1, the
/// registers they start from.
const Loop = struct { p0: []const u32, p1: []const u32, regs: Regs };

/// A self-loop with a side exit that is not taken: L: movz x0, #1; tbnz
/// x5, #0, out; movz x1, #2; cbz x9, L (x5 = x9 = 0).
const self_loop: Loop = .{ .p0 = &.{ movz(0, 1), encTbz(0, true, 5, 0x10004, 0x10100), movz(1, 2), encCbz(true, false, 9, 0x1000c, 0x10000) }, .p1 = &.{}, .regs = .{ .pc = 0x10000 } };
/// A call loop over two pages: A: movz x0, #0; bl F. C (A's return site):
/// movz x2, #3; cbz x0, A (a side exit back to A); svc. F (0x20000):
/// movz x9, #1; ret. A region of A, C and F (BL, RET's member compare, a
/// side exit to a member).
const call_loop: Loop = .{ .p0 = &.{ movz(0, 0), encBl(0x10004, 0x20000), movz(2, 3), encCbz(true, false, 0, 0x1000c, 0x10000), svc }, .p1 = &.{ movz(9, 1), encRet(30) }, .regs = .{ .pc = 0x10000 } };
/// Two blocks on one page that jump to each other: A: movz x1, #1; br x20.
/// B (0x10100): movz x2, #2; br x21 (x20 = B, x21 = A).
const br_loop: Loop = .{ .p0 = &(.{ movz(1, 1), encBr(20) } ++ [_]u32{svc} ** 62 ++ .{ movz(2, 2), encBr(21) }), .p1 = &.{}, .regs = blk: {
    var r: Regs = .{ .pc = 0x10000 };
    r.x[20] = 0x10100;
    r.x[21] = 0x10000;
    break :blk r;
} };

test "a64 jit branch: the budget ends at every position of compiled loops" {
    var p = try Pair.init();
    defer p.deinit();
    for ([_]Loop{ self_loop, call_loop, br_loop }, 0..) |l, i| {
        p.load(l.p0, l.p1);
        // Warm up: compiled, and the regions grown.
        try tt.expectEqual(@as(u32, mach.EV_BUDGET), try p.go(l.regs, 5000));
        if (i > 0 and jc.enabled) try tt.expect(regionFormed(&p.m[0]));
        for (1..100) |budget| _ = try p.go(l.regs, budget);
        for ([_]u64{ 997, 998, 999, 1000, 1001, 4096 }) |budget| _ = try p.go(l.regs, budget);
        if (jc.enabled) try tt.expectEqual(@as(u64, 0), p.m[0].cpu.priv.jit.handbacks);
    }
}

/// A self-loop entered from a region: A: movz x3, #3; cbz x9, L. L
/// (0x10100): subs x3, x3, #1; b.ne L. M (L's end): movz x1, #2; cbz x9, A
/// (x9 = 0). L keeps a module of its own and joins A's region as a guest
/// along A's exits to it (`noteHot`).
const guest_loop: Loop = .{ .p0 = &(.{ movz(3, 3), encCbz(true, false, 9, 0x10004, 0x10100) } ++ [_]u32{svc} ** 62 ++
    .{ 0xf100_0463, encBcond(1, 0x10104, 0x10100), movz(1, 2), encCbz(true, false, 9, 0x1010c, 0x10000) }), .p1 = &.{}, .regs = .{ .pc = 0x10000 } };

/// Whether the block at pc runs as a guest of some region of m's CPU (its
/// code copied into a module that is not its home).
fn guestAt(m: *Machine, pc: u64) bool {
    if (!jc.enabled) return false;
    for (m.cpu.blocks()) |*b| {
        if (b.pc != pc or b.jx.st < jc.compiled) continue;
        const home = b.jx.st & 0xffff;
        const me = jc.memberEntry(m.cpu, b);
        for (jc.pool(m.cpu), 0..) |e, s| {
            if (e.owner == 0 or s == home) continue;
            for (e.members) |x| if (x == me) return true;
        }
    }
    return false;
}

test "a64 jit branch: a self-loop runs inside a region as a guest: exact budgets, epoch stops" {
    var p = try Pair.init();
    defer p.deinit();
    p.load(guest_loop.p0, guest_loop.p1);
    try tt.expectEqual(@as(u32, mach.EV_BUDGET), try p.go(guest_loop.regs, 5000));
    if (jc.enabled) try tt.expect(guestAt(&p.m[0], 0x10100));
    for (1..100) |budget| _ = try p.go(guest_loop.regs, budget);
    for ([_]u64{ 997, 998, 999, 1000, 1001, 4096 }) |budget| _ = try p.go(guest_loop.regs, budget);
    if (!jc.enabled) return;
    try tt.expectEqual(@as(u64, 0), p.m[0].cpu.priv.jit.handbacks);
    // Most passes stay in the region: few entries per 10000 instructions.
    const before = p.m[0].cpu.priv.jit.entries;
    _ = try p.go(guest_loop.regs, 10000);
    try tt.expect(p.m[0].cpu.priv.jit.entries - before < 50);
    // A changed code epoch (a stand-in compiled code reads; `run` reads the
    // real one): every poll stops, and the budget still ends exactly.
    var fake: u64 = p.m[0].cpu.priv.a64.seen_epoch +% 1;
    p.m[0].cpu.priv.a64.epoch_ptr = @intFromPtr(&fake);
    for ([_]u64{ 1, 2, 7, 100, 1000 }) |budget| _ = try p.go(guest_loop.regs, budget);
}

/// The compile hook's stand-in for another CPU (jt.hook.call): at compile
/// number `at`, raise the interrupt (irq), or store `word` at `va` and
/// execute IC IVAU there on CPU `other` (the code epoch).
const Other = struct {
    var at: u32 = 0;
    var irq: u32 = 0;
    var m: ?*Machine = null;
    var other: ?*kwemu.Cpu = null;
    var va: u64 = 0;
    var word: u32 = 0;

    fn call(n: u32) void {
        if (n != at) return;
        if (m) |mm| {
            const p: *align(1) u32 = @ptrCast(mm.at(va).ptr);
            p.* = word;
            tier.icIvau(other.?, va);
        } else irq = 1;
    }
};

test "a64 jit branch: an interrupt raised during a compile stops compiled loops at the next poll" {
    if (!jc.enabled) return error.SkipZigTest;
    defer jt.hook = .{};
    // The self-loop: compile 1 raises it, the first back edge stops.
    // The BR loop: compile 2 (B, which takes A into its region) raises it:
    // B runs once, A's checked entry stops.
    for ([_]Loop{ self_loop, br_loop }, [_]u64{ 4, 4 }) |l, want| {
        var m = try Machine.init(tt.allocator);
        defer m.deinit();
        m.cpu.irq_pending = &Other.irq;
        m.map(0x10000, m.frame(), R | X);
        @memcpy(m.at(0x10000)[0 .. l.p0.len * 4], std.mem.sliceAsBytes(l.p0));
        m.regs = l.regs;
        Other.irq = 0;
        Other.m = null;
        Other.at = if (l.p0.len == 4) 1 else 2;
        jt.hook = .{ .call = &Other.call };
        try tt.expectEqual(@as(u32, mach.EV_INTERRUPT), m.run(100_000));
        try tt.expectEqual(want, m.cpu.icount);
        try tt.expectEqual(@as(u64, 0x10000), m.regs.pc);
    }
    // The call loop: an interrupt raised during any of its compiles is seen
    // within one member (or by `run`) after it.
    for (1..8) |at| {
        var m = try Machine.init(tt.allocator);
        defer m.deinit();
        m.cpu.priv.jit.grow_threshold = 1;
        m.cpu.irq_pending = &Other.irq;
        m.map(0x10000, m.frame(), R | X);
        m.map(0x20000, m.frame(), R | X);
        @memcpy(m.at(0x10000)[0 .. call_loop.p0.len * 4], std.mem.sliceAsBytes(call_loop.p0));
        @memcpy(m.at(0x20000)[0 .. call_loop.p1.len * 4], std.mem.sliceAsBytes(call_loop.p1));
        m.regs = call_loop.regs;
        Other.irq = 0;
        Other.m = null;
        Other.at = @intCast(at);
        jt.hook = .{ .call = &Other.call };
        const ev = m.run(100_000);
        if (jt.hook.compiles < at) {
            try tt.expectEqual(@as(u32, mach.EV_BUDGET), ev);
            continue;
        }
        try tt.expectEqual(@as(u32, mach.EV_INTERRUPT), ev);
        try tt.expect(m.cpu.icount < 64);
    }
}

test "a64 jit branch: compiled loops leave when another CPU rewrites their code (code epoch)" {
    if (!jc.enabled) return error.SkipZigTest;
    defer {
        jt.hook = .{};
        Other.m = null;
    }
    // The other CPU stores SVC over the loop's first instruction and
    // executes IC IVAU during compile `at`; this CPU is then inside the
    // compiled loop, which must see the epoch at its next back edge or
    // checked member entry and leave, so that the SVC runs (pc past it).
    // Without the poll the loop runs until the budget.
    const unconditional: Loop = .{ .p0 = &.{ movz(0, 7), encB(0x10004, 0x10000) }, .p1 = &.{}, .regs = .{ .pc = 0x10000 } };
    for ([_]Loop{ self_loop, unconditional, br_loop }, [_]u32{ 1, 1, 2 }, [_]u64{ 4 + 1, 2 + 1, 4 + 1 }) |l, at, want| {
        var m = try Machine.init(tt.allocator);
        defer m.deinit();
        const other = try m.newCpu();
        defer m.freeCpu(other);
        m.map(0x10000, m.frame(), R | X);
        other.flushAll();
        @memcpy(m.at(0x10000)[0 .. l.p0.len * 4], std.mem.sliceAsBytes(l.p0));
        m.regs = l.regs;
        Other.m = &m;
        Other.other = other;
        Other.va = 0x10000;
        Other.word = svc;
        Other.at = at;
        jt.hook = .{ .call = &Other.call };
        try tt.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(100_000));
        try tt.expectEqual(want, m.cpu.icount);
        try tt.expectEqual(@as(u64, 0x10004), m.regs.pc);
        if (l.p0.len > 4) try tt.expect(regionFormed(&m));
        // The new SVC runs compiled (jitcore.zig, code_syscall).
        try tt.expectEqual(@as(u64, 0), m.cpu.priv.jit.handbacks);
    }
}

test "a64 jit branch: indirect dispatch delta32 (<=4KiB) and rotr64 word-delta (4-16KiB)" {
    var p = try Pair.init();
    defer p.deinit();
    // Map two extra code pages at 0x11000 and 0x12000 so a region spanning
    // 0x10000..0x12100 has span = 0x2100 (8448 B), exercising the `use_rotr`
    // (4096..16380 B) word-delta path alongside the <=4095 B byte-delta path.
    for (&p.m) |*m| {
        m.map(0x11000, m.frame(), R | X);
        m.map(0x12000, m.frame(), R | X);
        @memset(std.mem.bytesAsSlice(u32, m.at(0x11000)[0..4096]), svc);
        @memset(std.mem.bytesAsSlice(u32, m.at(0x12000)[0..4096]), svc);
    }

    // 1) Same-page 6-member indirect switch (span = 0x500 <= 4095 -> byte delta32):
    //    Dispatch at 0x10000: subs x1, x1, #1; b.eq exit(0x10010); br x20
    //    5 target blocks at 0x10100, 0x10200, 0x10300, 0x10400, 0x10500:
    //    movz x0, #(1..5); b 0x10000.
    {
        var page0: [0x160]u32 = @splat(svc);
        page0[0] = 0xf100_0421; // subs x1, x1, #1
        page0[1] = encBcond(0, 0x10004, 0x10010); // b.eq 0x10010 (svc)
        page0[2] = encBr(20);
        const targets_p0 = [_]u64{ 0x10100, 0x10200, 0x10300, 0x10400, 0x10500 };
        for (targets_p0, 0..) |tpc, idx| {
            const wi: usize = @intCast((tpc - 0x10000) >> 2);
            page0[wi] = movz(0, @intCast(idx + 1));
            page0[wi + 1] = encB(tpc + 4, 0x10000);
        }
        p.load(&page0, &.{});
        // Warm up every target into the region.
        for (targets_p0, 0..) |tpc, idx| {
            var regs: Regs = .{ .pc = 0x10000 };
            regs.x[1] = 20;
            regs.x[20] = tpc;
            try tt.expectEqual(@as(u32, mach.EV_SYSCALL), try p.go(regs, 10_000));
            try tt.expectEqual(@as(u64, idx + 1), p.m[0].regs.x[0]);
        }
        if (jc.enabled) try tt.expect(regionFormed(&p.m[0]));
        // Test hits, in-range aligned miss (0x10180 -> svc), misaligned in-range
        // misses (must fault identically to reference!), and out-of-range misses.
        const probes = [_]u64{ 0x10100, 0x10300, 0x10500, 0x10180, 0x10001, 0x10002, 0x10003, 0x10202, 0x20000 };
        for (probes) |tpc| {
            var regs: Regs = .{ .pc = 0x10000 };
            regs.x[1] = 3;
            regs.x[20] = tpc;
            _ = try p.go(regs, 1000);
        }
    }

    // 2) Multi-page 4-member indirect switch (0x10000..0x12100, span = 0x2100 -> rotr64 word-delta):
    {
        var page0: [0x60]u32 = @splat(svc);
        page0[0] = 0xf100_0421; // subs x1, x1, #1
        page0[1] = encBcond(0, 0x10004, 0x10010);
        page0[2] = encBr(20);
        page0[0x40] = movz(0, 11);
        page0[0x41] = encB(0x10104, 0x10000);
        p.load(&page0, &.{});
        for (&p.m) |*m| {
            const p2: []align(1) u32 = std.mem.bytesAsSlice(u32, m.at(0x12000)[0..4096]);
            @memset(p2, svc);
            p2[0] = movz(0, 22);
            p2[1] = encB(0x12004, 0x10000);
            p2[0x40] = movz(0, 33);
            p2[0x41] = encB(0x12104, 0x10000);
            m.cpu.resetCache();
            m.cpu.flushAll();
        }
        const targets_mp = [_]u64{ 0x10100, 0x12000, 0x12100 };
        for (targets_mp) |tpc| {
            var regs: Regs = .{ .pc = 0x10000 };
            regs.x[1] = 20;
            regs.x[20] = tpc;
            try tt.expectEqual(@as(u32, mach.EV_SYSCALL), try p.go(regs, 10_000));
        }
        if (jc.enabled) try tt.expect(regionFormed(&p.m[0]));
        const probes_mp = [_]u64{ 0x10100, 0x12000, 0x12100, 0x11000, 0x10001, 0x10002, 0x10003, 0x12002, 0x20000 };
        for (probes_mp) |tpc| {
            var regs: Regs = .{ .pc = 0x10000 };
            regs.x[1] = 3;
            regs.x[20] = tpc;
            _ = try p.go(regs, 1000);
        }
    }
}

test "a64 jit branch: dense intra-region BR br_table dispatch with >16 members (max_members=32)" {
    var p = try Pair.init();
    defer p.deinit();
    // 20-member region on 0x10000 (1 dispatcher + 19 64-byte-aligned switch
    // handlers at 0x10100..0x10580), exercising both `max_members = 32`
    // (> 16 members) AND dense stride-shifted `br_table` dispatch (`shift = 6`).
    var page0: [0x180]u32 = @splat(svc);
    page0[0] = 0xf100_0421; // 0x10000: subs x1, x1, #1
    page0[1] = encBcond(0, 0x10004, 0x10010); // b.eq 0x10010 (svc)
    page0[2] = encBr(20); // br x20
    const n_handlers = 19;
    var handler_pcs: [n_handlers]u64 = undefined;
    for (0..n_handlers) |idx| {
        const tpc: u64 = 0x10100 + @as(u64, idx) * 0x40;
        handler_pcs[idx] = tpc;
        const wi: usize = @intCast((tpc - 0x10000) >> 2);
        page0[wi] = movz(0, @intCast(idx + 10));
        page0[wi + 1] = encB(tpc + 4, 0x10000);
    }
    p.load(&page0, &.{});
    // Use a modest threshold so all 19 handlers decode and warm up before the
    // dispatcher at 0x10000 compiles, exercising `pageWarm` switch-handler
    // coalescing + `max_members = 32` + `br_table` identically in all JIT modes.
    const saved_thresh = if (jc.enabled) p.m[0].cpu.priv.jit.threshold else 0;
    if (jc.enabled) p.m[0].cpu.priv.jit.threshold = 400;
    defer if (jc.enabled) {
        p.m[0].cpu.priv.jit.threshold = saved_thresh;
    };
    for (handler_pcs, 0..) |tpc, idx| {
        var regs: Regs = .{ .pc = 0x10000 };
        regs.x[1] = 8;
        regs.x[20] = tpc;
        try tt.expectEqual(@as(u32, mach.EV_SYSCALL), try p.go(regs, 10_000));
        try tt.expectEqual(@as(u64, idx + 10), p.m[0].regs.x[0]);
    }
    // Re-run once more so 0x10000 is guaranteed compiled with all 19 handlers.
    for (handler_pcs, 0..) |tpc, idx| {
        var regs: Regs = .{ .pc = 0x10000 };
        regs.x[1] = 8;
        regs.x[20] = tpc;
        try tt.expectEqual(@as(u32, mach.EV_SYSCALL), try p.go(regs, 10_000));
        try tt.expectEqual(@as(u64, idx + 10), p.m[0].regs.x[0]);
    }
    if (jc.enabled) {
        var max_rg: usize = 0;
        for (jc.pool(p.m[0].cpu)) |e| {
            if (e.owner == 0) continue;
            var cnt: usize = 0;
            for (e.members) |m| if (m != 0) {
                cnt += 1;
            };
            if (cnt > max_rg) max_rg = cnt;
        }
        try tt.expect(max_rg > 16);
    }
    // Verify in-range hits, aligned holes, off-stride aligned holes, misaligned
    // targets (must fault identically to reference!), and out-of-range targets.
    const probes = [_]u64{
        handler_pcs[0], handler_pcs[9], handler_pcs[18],
        0x10104, 0x10120, 0x10320, // in-range aligned holes (off-stride & on-stride)
        0x10101, 0x10102, 0x10103, 0x10302, // misaligned in-range
        0x10080, 0x20000, // out-of-range
    };
    for (probes) |tpc| {
        var regs: Regs = .{ .pc = 0x10000 };
        regs.x[1] = 3;
        regs.x[20] = tpc;
        _ = try p.go(regs, 1000);
    }
}

test "a64 jit branch: RO-sealed small leaf BL callee guest inlining and SMC invalidation" {
    if (!jc.enabled) return error.SkipZigTest;
    var p = try Pair.init();
    defer p.deinit();
    const T = &p.m[0];
    const orig_caps = T.cpu.priv.jit.caps;
    jc.applyCaps(T.cpu, (orig_caps | jc.cap_ro_zero_smc) & ~jc.cap_fast_jit);
    defer jc.applyCaps(T.cpu, orig_caps);

    // Page 0 (0x10000, R|X): caller loop: subs x1, x1, #1; b.eq done; bl 0x20000; b 0x10000; done: svc
    // Page 1 (0x20000, R|X): small RO leaf callee: add x0, x0, #7; ret
    const caller = [_]u32{
        0xf100_0421, // 0x10000: subs x1, x1, #1
        encBcond(0, 0x10004, 0x10010), // 0x10004: b.eq 0x10010
        encBl(0x10008, 0x20000), // 0x10008: bl 0x20000
        encB(0x1000c, 0x10000), // 0x1000c: b 0x10000
        svc, // 0x10010: svc #0
    };
    const callee_v1 = [_]u32{
        0x9100_1c00, // 0x20000: add x0, x0, #7
        encRet(30), // 0x20004: ret
    };
    p.load(&caller, &callee_v1);
    // Keep grow_threshold high so guest inclusion MUST come from `expandRegion`
    // (hot RO leaf callee inlining), NOT from `noteHot` exit growth!
    T.cpu.priv.jit.grow_threshold = 1_000_000;

    // 1) Pre-compile the small RO leaf callee into its own home slot first.
    {
        var r: Regs = .{ .pc = 0x20000 };
        r.x[0] = 0;
        r.x[30] = 0x10010; // returns straight to svc
        try tt.expectEqual(@as(u32, mach.EV_SYSCALL), try p.go(r, 1000));
        try tt.expectEqual(@as(u64, 7), T.regs.x[0]);
    }

    // 2) Now run caller: `expandRegion` pulls already-compiled RO leaf callee
    //    (0x20000) in as a guest member (`ro_guest_slots > 0`).
    {
        var r: Regs = .{ .pc = 0x10000 };
        r.x[0] = 0;
        r.x[1] = 11; // 10 calls * 7 = 70
        try tt.expectEqual(@as(u32, mach.EV_SYSCALL), try p.go(r, 100_000));
        try tt.expectEqual(@as(u64, 70), T.regs.x[0]);
        try tt.expect(guestAt(T, 0x20000));
        try tt.expect(T.cpu.priv.jit.ro_guest_slots > 0);
    }

    // 3) SMC invalidation: patch callee to `add x0, x0, #99; ret` and invalidate
    //    RO-sealed slots (as mprotect(PROT_WRITE) / IC IVAU does). Must produce
    //    exact new result (10 * 99 = 990) with zero stale guest execution!
    const callee_v2 = [_]u32{
        0x9101_8c00, // 0x20000: add x0, x0, #99
        encRet(30),
    };
    for (&p.m) |*m| {
        const words: []align(1) u32 = std.mem.bytesAsSlice(u32, m.at(0x20000)[0..4096]);
        @memcpy(words[0..callee_v2.len], &callee_v2);
        m.cpu.flushRange(0x20000, 0x21000);
    }
    try tt.expectEqual(@as(u32, 0), T.cpu.priv.jit.ro_guest_slots);
    {
        var r: Regs = .{ .pc = 0x10000 };
        r.x[0] = 0;
        r.x[1] = 11; // 10 calls * 99 = 990
        try tt.expectEqual(@as(u32, mach.EV_SYSCALL), try p.go(r, 100_000));
        try tt.expectEqual(@as(u64, 990), T.regs.x[0]);
    }
}

test "a64 jit branch: SVC #0 targets continuation block & slims region memberTail" {
    var p = try Pair.init();
    defer p.deinit();
    // Caller calls a tiny syscall wrapper:
    //   0x10000: mov w8, #172; svc #0
    //   0x10008: add x0, x0, #1; ret
    //   0x10010: bl 0x10000; add x0, x0, #10; svc #0
    const page0 = [_]u32{
        0x5280_1588, // 0x10000: mov w8, #172
        svc, //        0x10004: svc #0
        0x9100_0400, // 0x10008: add x0, x0, #1
        encRet(30), // 0x1000c: ret
        encBl(0x10010, 0x10000), // 0x10010: bl 0x10000
        0x9100_2800, // 0x10014: add x0, x0, #10
        svc, //        0x10018: svc #0
    };
    p.load(&page0, &.{});
    const T = &p.m[0];
    const R_m = &p.m[1];

    // Verify `targets` returns `b.endPc()` (0x10008) for the SVC #0 op.
    const blk_svc = try T.cpu.lookupIn(tier.Blocks, 0x10000);
    const ops_svc = jit.ops(T.cpu, blk_svc);
    const ts = targets(ops_svc[ops_svc.len - 1], blk_svc);
    try tt.expectEqual(@as(?u64, 0x10008), ts[0]);
    try tt.expectEqual(@as(?u64, null), ts[1]);

    // Execute full call -> SVC #0 -> kernel sets x0=42 -> post-SVC continuation -> ret -> caller -> SVC #0!
    const r: Regs = .{ .pc = 0x10010 };
    try tt.expectEqual(@as(u32, mach.EV_SYSCALL), try p.go(r, 1000));
    try tt.expectEqual(@as(u64, 0x10008), T.regs.pc);
    try tt.expectEqual(@as(u64, 172), T.regs.x[8]);
    // Kernel sets syscall return x0 = 42 on both machines and resumes at 0x10008.
    T.regs.x[0] = 42;
    R_m.regs.x[0] = 42;
    try tt.expectEqual(@as(u32, mach.EV_SYSCALL), try p.go(T.regs, 1000));
    try tt.expectEqual(@as(u64, 53), T.regs.x[0]); // 42 + 1 + 10
    try tt.expectEqual(R_m.regs.x[0], T.regs.x[0]);
    try tt.expectEqual(R_m.regs.pc, T.regs.pc);
}

test "a64 jit branch: RET X16 (n != 30) dispatches intra-region targets like BR" {
    var p = try Pair.init();
    defer p.deinit();
    // Loop dispatching via `RET X16` (NOT preceded by BL/BLR, so `isCallReturnSite`
    // is false for targets 0x10014 and 0x10020!):
    //   0x10000: subs x1, x1, #1
    //   0x10004: b.eq 0x1002c (done)
    //   0x10008: tbz x1, #0, 0x10018
    //   0x1000c: adr x16, 0x10020
    //   0x10010: ret x16
    //   0x10014: nop (padding)
    //   0x10018: adr x16, 0x10028
    //   0x1001c: ret x16
    //   0x10020: add x0, x0, #3
    //   0x10024: b 0x10000
    //   0x10028: add x0, x0, #5
    //   0x1002c: b 0x10000 (wait: put done at 0x10030)
    //   0x10030: svc #0
    const page0 = [_]u32{
        0xf100_0421, // 0x10000: subs x1, x1, #1
        encBcond(0, 0x10004, 0x10030), // 0x10004: b.eq 0x10030
        encTbz(0, false, 1, 0x10008, 0x10018), // 0x10008: tbz x1, #0, 0x10018
        encAdr(16, 0x1000c, 0x10020), // 0x1000c: adr x16, 0x10020
        encRet(16), // 0x10010: ret x16
        0xd503_201f, // 0x10014: nop
        encAdr(16, 0x10018, 0x10028), // 0x10018: adr x16, 0x10028
        encRet(16), // 0x1001c: ret x16
        0x9100_0c00, // 0x10020: add x0, x0, #3
        encB(0x10024, 0x10000), // 0x10024: b 0x10000
        0x9100_1400, // 0x10028: add x0, x0, #5
        encB(0x1002c, 0x10000), // 0x1002c: b 0x10000
        svc, // 0x10030: svc #0
    };
    p.load(&page0, &.{});
    const T = &p.m[0];
    if (jc.enabled) T.cpu.priv.jit.grow_threshold = 1;
    var r: Regs = .{ .pc = 0x10000 };
    r.x[0] = 0;
    r.x[1] = 201; // 100 odd (+3) + 100 even (+5) = 800
    try tt.expectEqual(@as(u32, mach.EV_SYSCALL), try p.go(r, 100_000));
    try tt.expectEqual(@as(u64, 800), T.regs.x[0]);
    // Verify `clusterEdges` treats `RET X16` as `.all = true`, while `RET X30` is `.all = false`.
    const blk16 = try T.cpu.lookupIn(tier.Blocks, 0x1000c);
    const ops16 = jit.ops(T.cpu, blk16);
    try tt.expect(clusterEdges(ops16[ops16.len - 1], blk16).all);
    try tt.expect(!isRetX30(ops16[ops16.len - 1]));
}

test "a64 jit branch: Software RAS multi-function recursion, BLR, adversarial X30, SMC, and setPgd" {
    var p = try Pair.init();
    defer p.deinit();
    const T = &p.m[0];
    if (jc.enabled) T.cpu.priv.jit.grow_threshold = 1_000_000; // keep cross-page regions separate so BL/BLR->RET uses RAS/xfer!

    // Page 0 (0x10000): recursive mutual caller + BLR call site:
    //   0x10000: sub sp, sp, #16
    //   0x10004: str x30, [sp]
    //   0x10008: cbz x1, 0x10028 (base case)
    //   0x1000c: sub x1, x1, #1
    //   0x10010: bl 0x20000        (cross-page direct BL -> pushes RAS!)
    //   0x10014: adr x16, 0x20014  (cross-page indirect BLR -> pushes RAS!)
    //   0x10018: blr x16
    //   0x1001c: ldr x30, [sp]
    //   0x10020: add sp, sp, #16
    //   0x10024: ret               (RET X30 -> pops RAS!)
    //   0x10028: add x0, x0, #1
    //   0x1002c: ldr x30, [sp]
    //   0x10030: add sp, sp, #16
    //   0x10034: ret
    //   0x10038: bl 0x10000        (entry harness)
    //   0x1003c: svc #0
    const page0 = [_]u32{
        0xd100_43ff, // 0x10000: sub sp, sp, #16
        0xf900_03fe, // 0x10004: str x30, [sp]
        encCbz(true, false, 1, 0x10008, 0x10028), // 0x10008: cbz x1, 0x10028
        0xd100_0421, // 0x1000c: sub x1, x1, #1
        encBl(0x10010, 0x20000), // 0x10010: bl 0x20000
        encAdr(16, 0x10014, 0x20014), // 0x10014: adr x16, 0x20014
        encBlr(16), // 0x10018: blr x16
        0xf940_03fe, // 0x1001c: ldr x30, [sp]
        0x9100_43ff, // 0x10020: add sp, sp, #16
        encRet(30), // 0x10024: ret
        0x9100_0400, // 0x10028: add x0, x0, #1
        0xf940_03fe, // 0x1002c: ldr x30, [sp]
        0x9100_43ff, // 0x10030: add sp, sp, #16
        encRet(30), // 0x10034: ret
        encBl(0x10038, 0x10000), // 0x10038: bl 0x10000
        svc, // 0x1003c: svc #0
    };
    // Page 1 (0x20000): callee A (recursively calls page 0 -> depth > 4!) + callee B (leaf):
    //   0x20000: sub sp, sp, #16
    //   0x20004: str x30, [sp]
    //   0x20008: add x0, x0, #2
    //   0x2000c: bl 0x10000
    //   0x20010: b 0x20020
    //   0x20014: add x0, x0, #10   (BLR target leaf)
    //   0x20018: ret
    //   0x2001c: nop
    //   0x20020: ldr x30, [sp]
    //   0x20024: add sp, sp, #16
    //   0x20028: ret
    const page1 = [_]u32{
        0xd100_43ff, // 0x20000: sub sp, sp, #16
        0xf900_03fe, // 0x20004: str x30, [sp]
        0x9100_0800, // 0x20008: add x0, x0, #2
        encBl(0x2000c, 0x10000), // 0x2000c: bl 0x10000
        encB(0x20010, 0x20020), // 0x20010: b 0x20020
        0x9100_2800, // 0x20014: add x0, x0, #10
        encRet(30), // 0x20018: ret
        0xd503_201f, // 0x2001c: nop
        0xf940_03fe, // 0x20020: ldr x30, [sp]
        0x9100_43ff, // 0x20024: add sp, sp, #16
        encRet(30), // 0x20028: ret
    };
    p.load(&page0, &page1);
    for (&p.m) |*m| m.mapData(0x40000, 1);

    // 1) Deep recursion (depth 8 > 4-entry RAS ring!) exercising RAS push/pop, wraparound, and xfer fallback.
    {
        var r: Regs = .{ .pc = 0x10038, .sp = 0x40f00 };
        r.x[0] = 0;
        r.x[1] = 8; // 8*(2+10) + 1 = 97
        try tt.expectEqual(@as(u32, mach.EV_SYSCALL), try p.go(r, 100_000));
        try tt.expectEqual(@as(u64, 97), T.regs.x[0]);
    }

    // 2) Adversarial RET X30 with X30 = 1 (matches empty RAS sentinel pc = 1!) must NOT jump to garbage!
    {
        var r: Regs = .{ .pc = 0x20014, .sp = 0x40f00 };
        r.x[0] = 0;
        r.x[30] = 1;
        try tt.expectEqual(@as(u32, mach.EV_MISALIGNED), try p.go(r, 1000));
        try tt.expectEqual(@as(u64, 1), T.regs.pc);
    }

    // 3) SMC invalidation on callee leaf (0x20014: add x0, x0, #100; ret) + flushRange clears RAS cleanly!
    {
        var page1_v2 = page1;
        page1_v2[5] = 0x9101_9000; // add x0, x0, #100
        for (&p.m) |*m| {
            const words: []align(1) u32 = std.mem.bytesAsSlice(u32, m.at(0x20000)[0..4096]);
            @memcpy(words[0..page1_v2.len], &page1_v2);
            m.cpu.flushRange(0x20000, 0x21000);
        }
        var r: Regs = .{ .pc = 0x10038, .sp = 0x40f00 };
        r.x[0] = 0;
        r.x[1] = 5; // 5*(2+100) + 1 = 511
        try tt.expectEqual(@as(u32, mach.EV_SYSCALL), try p.go(r, 100_000));
        try tt.expectEqual(@as(u64, 511), T.regs.x[0]);
    }

    // 4) `setPgd` address-space switch clears RAS so no stale cross-PGD tail-call can occur.
    for (&p.m) |*m| kwemu.setPgd(m.cpu, m.cpu.pgd);
    if (jc.enabled) {
        for (T.cpu.priv.jit.ras) |entry| {
            try tt.expectEqual(@as(u64, 1), entry.pc);
            try tt.expectEqual(@as(u64, 0), entry.info);
        }
    }
    {
        var r: Regs = .{ .pc = 0x10038, .sp = 0x40f00 };
        r.x[0] = 0;
        r.x[1] = 3; // 3*(2+100) + 1 = 307
        try tt.expectEqual(@as(u32, mach.EV_SYSCALL), try p.go(r, 100_000));
        try tt.expectEqual(@as(u64, 307), T.regs.x[0]);
    }
}

test "a64 jit branch: Software RAS invalidation on dropMember, fine-grained SMC, and tlb_x eviction" {
    var p = try Pair.init();
    defer p.deinit();
    const T = &p.m[0];
    // Map both pages as R|W|X (non-RO-sealed) so dropMember partial-slot
    // survival and fine-grained 64-byte cache-line SMC are both exercised, and
    // page 1 is not absorbed into page 0 via RO-sealed leaf guest inlining.
    for (&p.m) |*m| {
        m.map(0x10000, m.frame(), R | Wr | X);
        m.map(0x20000, m.frame(), R | Wr | X);
        if (jc.enabled) m.cpu.priv.jit.grow_threshold = 1_000_000;
    }

    // 1) Exact Debian trixie crash mechanism: `dropMember` partial-slot survival.
    //    Page 0 (0x10000):
    //      0x10000 (member 0 sentinel): movz x0, #0xdead; cbz x1, 0x1000c; svc #0
    //      0x1000c (caller A):          movz x0, #0; bl 0x20000
    //      0x10014 (home return B):     add x0, x0, #100; svc #0
    //    Page 1 (0x20000, compiled FIRST into its own separate slot):
    //      0x20000: add x0, x0, #7; ret
    //      0x20008: svc #0 (standalone warmup return target)
    {
        const page0 = [_]u32{
            movz(0, 0xdead), // 0x10000
            encCbz(true, false, 1, 0x10004, 0x1000c), // 0x10004
            svc, // 0x10008
            movz(0, 0), // 0x1000c (caller A)
            encBl(0x10010, 0x20000), // 0x10010
            0x9101_9000, // 0x10014: add x0, x0, #100 (home return B)
            svc, // 0x10018
        };
        const page1 = [_]u32{
            0x9100_1c00, // 0x20000: add x0, x0, #7
            encRet(30), // 0x20004: ret
            svc, // 0x20008: svc #0
        };
        p.load(&page0, &page1);
        // Compile callee 0x20000 FIRST into its own separate slot so page 0's
        // region cannot absorb it and MUST emit a cross-region BL + `emitRasPush`!
        var r_callee: Regs = .{ .pc = 0x20000 };
        r_callee.x[30] = 0x20008;
        try tt.expectEqual(@as(u32, mach.EV_SYSCALL), try p.go(r_callee, 10_000));
        try tt.expectEqual(@as(u64, 7), T.regs.x[0]);

        // Decode all blocks on page 0 first, then allow compilation so 0x10000,
        // 0x1000c, and 0x10014 form one multi-member region in slot S (separate from 0x20000).
        if (jc.enabled) T.cpu.priv.jit.threshold = 100;
        var r: Regs = .{ .pc = 0x10000 };
        r.x[1] = 0;
        try tt.expectEqual(@as(u32, mach.EV_SYSCALL), try p.go(r, 10_000));
        try tt.expectEqual(@as(u64, 107), T.regs.x[0]);
        if (jc.enabled) {
            T.cpu.priv.jit.threshold = 1;
            for (T.cpu.blocks()) |*b| {
                if (b.pc != std.math.maxInt(u64) and b.jx.st < jc.compiled) b.jx.st = 1;
            }
        }
        try tt.expectEqual(@as(u32, mach.EV_SYSCALL), try p.go(r, 10_000));
        try tt.expectEqual(@as(u64, 107), T.regs.x[0]);

        var slot_a_after_drop: u32 = 0;
        if (jc.enabled) {
            const bA = try T.cpu.lookupIn(tier.Blocks, 0x1000c);
            const bB = try T.cpu.lookupIn(tier.Blocks, 0x10014);
            const bC = try T.cpu.lookupIn(tier.Blocks, 0x20000);
            try tt.expect(jc.slotOf(bA) != 0);
            try tt.expectEqual(jc.slotOf(bA), jc.slotOf(bB));
            try tt.expect(jc.slotOf(bC) != 0);
            try tt.expect(jc.slotOf(bC) != jc.slotOf(bA));
            try tt.expect(jc.memberOf(bB) != 0);
            // Simulate 4-way block-cache eviction of ONLY return site B while A stays live!
            jc.drop(T.cpu, bB);
            slot_a_after_drop = jc.slotOf(bA);
        }

        // Re-enter caller A with x1 = 1: if slot S survived with an active
        // `emitRasPush`, caller A pushes stale `boff(bB)` (whose `jx.st == never`
        // => member 0), and `RET X30` jumps into member 0 (`x0 = 0xdead`) instead
        // of `0x10014` (`x0 = 107`)!
        var r2: Regs = .{ .pc = 0x1000c };
        r2.x[1] = 1;
        try tt.expectEqual(@as(u32, mach.EV_SYSCALL), try p.go(r2, 10_000));
        try tt.expectEqual(@as(u64, 107), T.regs.x[0]);
        if (jc.enabled and T.cpu.priv.jit.chain) {
            // Slot holding A MUST have been freed because it emitted `emitRasPush`.
            try tt.expectEqual(@as(u32, 0), slot_a_after_drop);
        }
    }

    // 2) Fine-grained 64-byte cache-line SMC on return site B (cache line 1, 0x10040)
    //    while caller A (cache line 0, 0x10038..0x1003f) stays unmodified in slot S:
    //      2a: SMC on 0x10040 BEFORE caller A executes BL (B.tgen == 0, A.tgen valid).
    //      2b: SMC on 0x10040 INSIDE callee BETWEEN BL (RAS push) and RET X30 (RAS pop).
    {
        var page0: [0x20]u32 = @splat(svc);
        // 0x10000: conditional jump to caller A (0x10038) so `tier.zig` keeps
        // 0x10000 and 0x10038 as distinct blocks in region S (unconditional `B`
        // would be followed as `b_f` into block 0x10000).
        page0[0] = encCbz(true, false, 1, 0x10000, 0x10038);
        // 0x10038 (line 0): movz x0, #0; bl 0x20000 -> return site is 0x10040 (line 1!)
        page0[0x38 / 4] = movz(0, 0);
        page0[0x3c / 4] = encBl(0x1003c, 0x20000);
        // 0x10040 (line 1): add x0, x0, #1; svc #0
        page0[0x40 / 4] = 0x9100_0400; // add x0, x0, #1
        page0[0x44 / 4] = svc;
        // 0x10060 (line 1): guest SMC helper: str w2, [x3]; ic ivau, x3; svc #0
        page0[0x60 / 4] = 0xb900_0062; // str w2, [x3]
        page0[0x64 / 4] = 0xd50b_7523; // ic ivau, x3
        page0[0x68 / 4] = svc;

        const page1 = [_]u32{
            // 0x20000: if x4 != 0, patch [x3] = w2 + ic ivau x3 before returning!
            encCbz(true, false, 4, 0x20000, 0x20010), // cbz x4, 0x20010
            0xb900_0062, // 0x20004: str w2, [x3]
            0xd50b_7523, // 0x20008: ic ivau, x3
            encRet(30), // 0x2000c: ret
            0x9100_1c00, // 0x20010: add x0, x0, #7
            encRet(30), // 0x20014: ret
            svc, // 0x20018: standalone warmup return target
        };
        p.load(&page0, &page1);
        // Compile callee 0x20000 FIRST into its own separate slot!
        var r_c2: Regs = .{ .pc = 0x20000 };
        r_c2.x[30] = 0x20018;
        try tt.expectEqual(@as(u32, mach.EV_SYSCALL), try p.go(r_c2, 10_000));
        try tt.expectEqual(@as(u64, 7), T.regs.x[0]);

        if (jc.enabled) T.cpu.priv.jit.threshold = 100;
        const r: Regs = .{ .pc = 0x10000 };
        try tt.expectEqual(@as(u32, mach.EV_SYSCALL), try p.go(r, 10_000));
        try tt.expectEqual(@as(u64, 8), T.regs.x[0]);
        if (jc.enabled) {
            T.cpu.priv.jit.threshold = 1;
            for (T.cpu.blocks()) |*b| {
                if (b.pc != std.math.maxInt(u64) and b.jx.st < jc.compiled) b.jx.st = 1;
            }
        }
        // Compile region S containing 0x10000, 0x10038 (line 0), and 0x10040 (line 1),
        // separate from callee 0x20000.
        try tt.expectEqual(@as(u32, mach.EV_SYSCALL), try p.go(r, 10_000));
        try tt.expectEqual(@as(u64, 8), T.regs.x[0]);
        if (jc.enabled) {
            const bA = try T.cpu.lookupIn(tier.Blocks, 0x10038);
            const bB = try T.cpu.lookupIn(tier.Blocks, 0x10040);
            const bC = try T.cpu.lookupIn(tier.Blocks, 0x20000);
            try tt.expect(jc.slotOf(bA) != 0);
            try tt.expectEqual(jc.slotOf(bA), jc.slotOf(bB));
            try tt.expect(jc.slotOf(bC) != jc.slotOf(bA));
        }

        // 2a: Modify ONLY 0x10040 (line 1) to `add x0, x0, #77` via guest store + IC IVAU.
        var r_smc: Regs = .{ .pc = 0x10060 };
        r_smc.x[2] = 0x9101_3400; // add x0, x0, #77
        r_smc.x[3] = 0x10040;
        try tt.expectEqual(@as(u32, mach.EV_SYSCALL), try p.go(r_smc, 10_000));

        // Call via untouched line 0 (0x10038) -> 0x20000 -> RET X30 -> 0x10040.
        // Must see new `add x0, x0, #77` (7 + 77 = 84), NOT stale `add x0, x0, #1` (8)!
        const r_call: Regs = .{ .pc = 0x10038 };
        try tt.expectEqual(@as(u32, mach.EV_SYSCALL), try p.go(r_call, 10_000));
        try tt.expectEqual(@as(u64, 84), T.regs.x[0]);

        // Warm up again so the recompiled region S2 has 0x10038 + updated 0x10040.
        try tt.expectEqual(@as(u32, mach.EV_SYSCALL), try p.go(r, 10_000));
        try tt.expectEqual(@as(u64, 84), T.regs.x[0]);

        // 2b: Now callee ITSELF modifies 0x10040 to `add x0, x0, #99` AFTER A pushed
        //     0x10040 onto State.ras, then executes RET X30!
        var r_mid: Regs = .{ .pc = 0x10038 };
        r_mid.x[2] = 0x9101_8c00; // add x0, x0, #99
        r_mid.x[3] = 0x10040;
        r_mid.x[4] = 1;
        try tt.expectEqual(@as(u32, mach.EV_SYSCALL), try p.go(r_mid, 10_000));
        try tt.expectEqual(@as(u64, 99), T.regs.x[0]);
    }

    // 3) `tlb_x` 2-way conflict eviction drops matching `State.ras` entry even when
    //    `xfer_log_n == 0` (`xferHasPage` is false).
    if (jc.enabled) {
        const xtlb_sets: u64 = T.cpu.priv.tlb_x.len / 2;
        const va_evict1 = 0x10000 + xtlb_sets * 4096;
        const va_evict2 = 0x10000 + 2 * xtlb_sets * 4096;
        for (&p.m) |*m| {
            m.map(va_evict1, m.frame(), R | X);
            m.map(va_evict2, m.frame(), R | X);
            const w1: []align(1) u32 = std.mem.bytesAsSlice(u32, m.at(va_evict1)[0..4096]);
            const w2: []align(1) u32 = std.mem.bytesAsSlice(u32, m.at(va_evict2)[0..4096]);
            @memset(w1, svc);
            @memset(w2, svc);
            w1[0] = encB(va_evict1, va_evict2);
            w2[0] = svc;
        }
        // Put 0x10000 into tlb_x, clear xfer (so xferHasPage(0x10) == false),
        // then seed a RAS entry targeting 0x10014.
        _ = try T.cpu.lookupIn(tier.Blocks, 0x10000);
        jc.clearXfer(T.cpu);
        T.cpu.priv.jit.ras[0] = .{ .pc = 0x10014, .info = 0x1234 };
        T.cpu.priv.jit.ras_idx = 1;
        // Execute two colliding exec pages -> evicts 0x10000 from tlb_x set!
        const r_ev: Regs = .{ .pc = va_evict1 };
        try tt.expectEqual(@as(u32, mach.EV_SYSCALL), try p.go(r_ev, 1000));
        // The RAS entry targeting evicted VPN 0x10 MUST be invalidated!
        try tt.expectEqual(@as(u64, 1), T.cpu.priv.jit.ras[0].pc);
        try tt.expectEqual(@as(u64, 0), T.cpu.priv.jit.ras[0].info);
    }
}
