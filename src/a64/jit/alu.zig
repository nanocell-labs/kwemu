// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//! A64 JIT, ALU family (emit.zig; stream "ALU and flags"). Semantics:
//! opexec.zig, field layout: ops.zig. Every kind of the family is
//! translated, each variant resolved at emit time (shift counts, masks and
//! the operation as constants): moves, ADD/SUB and the logical ops
//! (immediate, register, shifted, extended, ROR), their flag-setting forms,
//! CSEL and its aliases, CCMP/CCMN, ADC/SBC(S).
//!
//! NZCV (owned here; consumed by branch.zig, csel, ccmp, adc). The contract
//! the other files rely on:
//!  - common.zig's l_nzcv holds NZCV in bits 31..28 (as regs.nzcv) on every
//!    path that leaves straight-line code: the core calls `sync` before each
//!    exit, member transfer and self-loop back edge, and the epilogue stores
//!    l_nzcv to regs.nzcv when any op of the module has flags_write. So
//!    every exit and hand-back leaves regs.nzcv exact (an event, the next
//!    block or the interpreter may read it).
//!  - `beginMember` starts each block / member with nothing known but
//!    l_nzcv (a member is entered from other members and from `run`).
//!  - A consumer asks `cond(e, mask)` for a condition (`ops.condMask`: bit i
//!    = the condition holds for NZCV = i); anything that needs the whole
//!    word calls `nzcv(e)` (pushes it as an i64). Both emit an expression
//!    only (no state change), so either may be called on any path.
//!  - `sync` emits code only on the path it is called on and must not change
//!    the emit-time state of the path that continues.
//!  - `syncHead` (through emit.zig's, which the core calls instead of
//!    `sync` before a branch back to the start of the block or member being
//!    emitted: a self-loop's back edge) emits nothing when the block needs
//!    no flags at its start (`Ext.head_dead`): l_nzcv may then be stale
//!    there, because nothing reads it and nothing can leave before the
//!    block's first flag write. A page-window probe's exit at the loop head
//!    (mem.zig `loopHead`) leaves before it with the stale value, which is
//!    safe: the pass restarts at op 0 (`run` enters the block again or
//!    hands it back there), and that first flag write comes before any read
//!    or leave.
//!
//! Lazy flags. A flag-setting op does not compute NZCV: it leaves its
//! operands and result in l_alu locals (A in l_fa, B in l_fb or the
//! constant `Ext.bk`, the result R in l_fr; W forms shifted left by 32, as
//! the interpreter computes their flags, so that 64-bit compares give the
//! 32-bit answers) and what they mean in `Ext` (`Kind`: NZCV of A - B, of
//! A + B, or N and Z of a logical result R; for CCMP/CCMN those if l_fc !=
//! 0, else its constant). A consumer computes its condition from them
//! directly (CMP + B.cond is one i64 compare, CSEL a compare and a select,
//! ADC's carry a compare). NZCV is materialised into l_nzcv by `sync` on
//! the path that leaves, or, when a producer's flags reach the end of its
//! member anyway (where it exits or hands back), once right after the
//! producer on the main path (`synced`: no copy on every exit path); not
//! in a block compiled as its own loop, whose back edge may skip them. A
//! backward scan in `beginMember` marks producers whose flags are
//! overwritten before anything reads them or the code can leave (`dead`):
//! they emit only their register result, or nothing (CMP, TST, CCMP).
//! ADCS/SBCS (a variable carry in) compute NZCV exactly into l_nzcv.

const std = @import("std");
const builtin = @import("builtin");
const ops = @import("../ops.zig");
const kwemu = @import("../../emu/kwemu.zig");
const jc = @import("../../emu/jitcore.zig");
const jit = @import("emit.zig");
const cm = @import("common.zig");
const gen = @import("generic.zig");
const vec = @import("vec.zig");
const crc = @import("crc.zig");
const lower = @import("lower.zig");
const Op = ops.Op;
const Use = jit.Use;
const Emit = jit.Emit;
const At = jit.At;
const W = jc.W;

/// Test builds: counts of folded immutable `.rodata` scalar/vector loads.
pub var ro_folded_int: usize = 0;
pub var ro_folded_vec: usize = 0;

// Wasm opcodes not in jc.W (sign-extension and wide-arithmetic proposals).
const i32_lt_s: u8 = 0x48;
const i32_gt_s: u8 = 0x4a;
const i32_le_s: u8 = 0x4c;
const i32_le_u: u8 = 0x4d;
const i64_ext8_s: u8 = 0xc2;
const i64_ext16_s: u8 = 0xc3;
const i64_ext32_s: u8 = 0xc4;
const i64_add128: u8 = 0x13; // 0xfc 0x13 (wasm_wide_arithmetic)
const i64_sub128: u8 = 0x14; // 0xfc 0x14 (wasm_wide_arithmetic)

fn emitAdd128(e: *Emit) void {
    e.op(0xfc);
    e.uleb(i64_add128);
}

fn emitSub128(e: *Emit) void {
    e.op(0xfc);
    e.uleb(i64_sub128);
}

pub const kinds = [_]ops.H{
    .nop,       .movi,   .movk,    .mov,     .add_i,     .adds_i, .logic_i, .ands_i, .addsub_r,
    .addsubs_r, .add_rr, .adds_rr, .logic_r, .logic_ror, .ands_r, .csel,    .ccmp,   .adc,
};

// The lazy-flag locals (common.zig: l_alu + 0..7).
const l_fa = cm.l_alu; // A
const l_fb = cm.l_alu + 1; // B (when not a constant)
const l_fr = cm.l_alu + 2; // R
const l_fc = cm.l_alu + 3; // CCMP/CCMN: its condition held (0 / 1)

/// What the flags are, as far as the emitter knows.
pub const Kind = enum(u8) {
    /// l_nzcv holds them.
    exact,
    /// NZCV of A + B (carry in 0: ADDS, CMN, CCMN).
    add,
    /// NZCV of A - B (A + ~B + 1: SUBS, CMP, CCMP).
    sub,
    /// N and Z of R, C = V = 0 (ANDS, BICS, TST).
    logic,
    /// l_fc holds C in {0, 1} as an i64; N, Z, V are dead (carry-only chain).
    carry,
};

/// This family's part of the module's emission state (`e.x.alu`).
pub const Ext = struct {
    kind: Kind = .exact,
    /// .add / .sub: B is this constant (else it is in l_fb).
    bk: ?u64 = null,
    /// CCMP/CCMN: the flags are those of `kind` when l_fc != 0, else `def`
    /// (bits 3..0 = N, Z, C, V).
    ccmp: bool = false,
    def: u4 = 0,
    /// l_nzcv already holds the flags `kind` describes (sync: nothing to do).
    synced: bool = true,
    /// Bit k: the flags op k of the member writes are dead (overwritten
    /// before anything reads them or the code can leave).
    dead: u64 = 0,
    /// Bit k: only C (not N, Z, or V) of op k's flags is live before the next
    /// unconditional flag overwrite (and no exit, fault or hand-back intervenes).
    carry_only: u64 = 0,
    /// Bit k: op k is a `CMP` (`sub` with `dst == XZR`) whose `l_fr` result is
    /// never read before the next flag overwrite (consumers only compare `A`/`B`).
    no_fr: u64 = 0,
    /// Bit k: op k is a flag-only `CMP`/`TST` whose flags are consumed ONLY by
    /// op k+1 (`.csel`) and dead afterwards — op k emits nothing and op k+1
    /// fuses the compare directly on the Wasm stack (zero lazy-flag locals!).
    fuse_cmp_csel: u64 = 0,
    /// Bit k: op k is a `.movi`/`.movk` whose result is immediately folded into
    /// op k+1 (`.movk` or `.add_i` on the same register) — op k emits nothing.
    const_skip: u64 = 0,
    /// Bit k: no op after op k writes flags (op k's flags reach the
    /// member's end: an exit or a hand-back).
    last: u64 = 0,
    /// Nothing reads the flags or can leave before the member's first flag
    /// write: a branch back to its start need not materialise them.
    head_dead: bool = false,
    /// Loop-carried lazy flags (single-block self-loops where ops before
    /// `loop_lazy_first` never read NZCV, only fault/exit via `sync`): the
    /// back-edge skips `pack_nzcv` and sets `l_fc = 1`, while cold faults/exits
    /// before `loop_lazy_first` pack from `(l_fa, l_fb, l_fr)` iff `l_fc != 0`.
    loop_lazy: bool = false,
    loop_lazy_active: bool = false,
    loop_lazy_kind: Kind = .exact,
    loop_lazy_first: u8 = 0,
};

pub fn supported(o: Op) bool {
    return jit.family(o.h) == .alu;
}

pub fn usage(o: Op) Use {
    const flags: Use = .{ .flags_write = true };
    return switch (o.h) {
        .nop => .{},
        .movi => cm.wr(o.a),
        .movk => cm.rd(o.a).with(cm.wr(o.a)),
        .mov, .add_i, .logic_i => cm.rd(o.b).with(cm.wr(o.a)),
        .adds_i, .ands_i => cm.rd(o.b).with(cm.wr(o.a)).with(flags),
        .addsub_r, .add_rr, .logic_r, .logic_ror => cm.abc(o),
        .addsubs_r, .adds_rr, .ands_r => cm.abc(o).with(flags),
        .csel => cm.abc(o).with(.{ .flags_read = true }),
        .ccmp => cm.rd(o.b).with(cm.rd(o.c)).with(.{ .flags_read = true, .flags_write = true }),
        .adc => cm.abc(o).with(.{ .flags_read = true, .flags_write = o.g & 2 != 0 }),
        else => unreachable,
    };
}

// ---- flag analysis ----------------------------------------------------------------

/// What an op of a translated prefix does to NZCV.
const Fx = enum {
    /// nothing, and it cannot leave
    none,
    /// writes all four flags, reads none
    write,
    /// CCMP/CCMN: reads them only when its own flags are live (else it
    /// emits nothing)
    ccmp,
    /// ADCS/SBCS: reads C whenever it emits anything, writes all four
    adcs,
    /// reads them (CSEL, ADC, B.cond, ...) or may leave the code (a memory
    /// op's hand-back, a side exit, a terminator), where they must be exact
    use,
};

fn vecPure(e: *Emit, raw: u32) bool {
    if (!e.simd) return false;
    const v = vec.decode(raw) orelse return false;
    if (!vec.enabled(e, v)) return false;
    return switch (v.k) {
        .ld1, .st1, .ldn, .stn, .ldlane, .stlane, .ldrep, .ldpv, .stpv => false,
        // A form behind the member's FP entry check hands back on a failed test.
        .fp_bin, .fp_mla => e.table and (e.x.fp_level == 0 or !vec.fpCheckable(v)),
        .fp_addp, .fcadd, .fcmla, .fp_minmax, .fp_sqrt, .fp_cmp, .fp_cmp0, .fp_cvtf, .fp_cvtz, .fp_rint, .fp_cvti, .fp_cvtf2, .fp_cvtl, .fp_cvtn, .fp_across => e.table,
        else => true,
    };
}

fn genPure(raw: u32) bool {
    const f = gen.decode(raw) orelse return false;
    return switch (f.kind) {
        .to_x, .from_x, .ins64, .movi, .logic, .dup, .mrs_fp, .mrs_k, .fmov1, .fimm => true,
        else => false,
    };
}

fn effect(e: *Emit, o: Op) Fx {
    return switch (jit.family(o.h)) {
        .bits => .none,
        .alu => switch (o.h) {
            .adds_i, .ands_i, .addsubs_r, .adds_rr, .ands_r => .write,
            .ccmp => .ccmp,
            .adc => if (o.g & 2 != 0) .adcs else .use,
            .csel => .use,
            else => .none,
        },
        // followed branches: no flags, no exit (ops.zig)
        .branch => if (o.h == .b_f or o.h == .bl_f) .none else .use,
        .none => if (genPure(o.aux()) or vecPure(e, o.aux()) or (if (crc.decode(o.aux())) |x| crc.enabled(e, x) else false)) .none else .use,
        else => .use,
    };
}

/// Snapshot of the emit-time lazy flag state transferred across a single-site
/// forward edge into a `head_dead` member's `checkedEntry` stop paths.
/// Packed to 16 bytes (saving 8 B/member inside `Emit`'s fixed 24 KiB `emit_size`).
pub const LazyState = struct {
    bk_val: u64 = 0,
    kind: Kind = .exact,
    has_bk: bool = false,
    ccmp: bool = false,
    def: u4 = 0,
    synced: bool = true,
};

/// Region-wide NZCV liveness state (computed once in `beginRegion`, preserved
/// across `beginMember` calls).
pub const RgExt = struct {
    /// Bit t = 1 iff member t is `head_dead` and has exactly one incoming
    /// branch site in the region, from a strictly earlier member `src < t`
    /// (with no indirect jumps or generic calls in the region).
    single_dead: u32 = 0,
    saved: [jc.max_members]LazyState = undefined,

    pub fn initInPlace(self: *RgExt) void {
        self.single_dead = 0;
    }
};

pub fn saveState(e: *const Emit) LazyState {
    const x = &e.x.alu;
    return .{
        .bk_val = x.bk orelse 0,
        .kind = x.kind,
        .has_bk = x.bk != null,
        .ccmp = x.ccmp,
        .def = x.def,
        .synced = x.synced,
    };
}

pub fn restoreState(e: *Emit, s: LazyState) void {
    e.x.alu.kind = s.kind;
    e.x.alu.bk = if (s.has_bk) s.bk_val else null;
    e.x.alu.ccmp = s.ccmp;
    e.x.alu.def = s.def;
    e.x.alu.synced = s.synced;
}

/// Region-wide analysis of `single_dead` targets (v1 regions only).
pub fn beginRegion(e: *Emit, cpu: *kwemu.Cpu, rg: *const jc.Region) void {
    e.x.alu_rg.initInPlace();
    if (e.v2 or rg.n < 2 or rg.n > jc.max_members) return;
    const n = rg.n;

    var head_dead: [jc.max_members]bool = @splat(false);
    var sites: [jc.max_members]u8 = @splat(0);
    var src_of: [jc.max_members]u8 = @splat(0xff);

    for (0..n) |m| {
        const blk = rg.block(m);
        const all = jit.ops(cpu, blk);
        var u: usize = 0;
        while (u < all.len and jit.supported(all[u])) u += 1;
        const o = all[0..u];

        // Same forward scan as `beginMember`: first op touching NZCV or leaving writes it.
        for (o) |op| switch (effect(e, op)) {
            .none => {},
            .write => {
                head_dead[m] = true;
                break;
            },
            else => break,
        };

        // Count every incoming branch site to every member t != m.
        var pc = blk.pc;
        for (o) |op| {
            // Non-RET indirect branches target all members; RET only targets call
            // return sites (`branch.memberTail`), and a generic call's `regionSide`
            // only targets `pc + 4`.
            if (op.h == .blr or (op.h == .br and !jit.branch.isRetX30(op))) return;
            if (jit.branch.isRetX30(op)) {
                for (0..n) |t| if (t != m and jit.branch.isCallReturnSite(rg.block(t))) {
                    sites[t] +|= 2;
                };
            } else if (jit.family(op.h) == .none and jit.mem.isGenericCall(e, op)) {
                if (rg.memberAt(pc +% 4)) |t| if (t != m) {
                    sites[t] +|= 2;
                };
            }
            switch (op.h) {
                .bcond_x, .cbz_x, .tbz_x, .b, .bl, .goto => {
                    if (rg.memberAt(op.imm)) |t| if (t != m) {
                        sites[t] +|= 1;
                        src_of[t] = @intCast(m);
                    };
                },
                .bcond, .cbz, .tbz => {
                    if (op.imm != blk.pc) {
                        if (rg.memberAt(op.imm)) |t| if (t != m) {
                            sites[t] +|= 1;
                            src_of[t] = @intCast(m);
                        };
                    }
                    if (rg.memberAt(blk.endPc())) |t| if (t != m) {
                        sites[t] +|= 1;
                        src_of[t] = @intCast(m);
                    };
                },
                else => {},
            }
            pc = ops.nextPc(op, pc);
        }
    }

    var mask: u32 = 0;
    for (1..n) |t| {
        if (head_dead[t] and sites[t] == 1 and src_of[t] < t) {
            mask |= @as(u32, 1) << @intCast(t);
        }
    }
    e.x.alu_rg.single_dead = mask;
}

fn canFuseCmpMask(cmp_op: Op, mask: u16) bool {
    if (mask == 0 or mask == 0xffff) return true;
    const c = condOf(mask) orelse return false;
    return switch (cmp_op.h) {
        .adds_i => cmp_op.f == 0 and cmp_op.e != 0 and (c >> 1 != 3) and (c >> 1 != 2 or (~cmp_op.imm) == 0),
        .adds_rr, .addsubs_r => (cmp_op.g & 2 == 0) and (cmp_op.g & 1 != 0) and (c >> 1 != 3) and (c >> 1 != 2 or cmp_op.c == ops.zr),
        .ands_i => cmp_op.f == 0,
        .ands_r => cmp_op.g & 2 == 0,
        else => false,
    };
}

fn canFuseCmpCsel(cmp_op: Op, csel_op: Op) bool {
    return canFuseCmpMask(cmp_op, @truncate(csel_op.imm));
}

fn canFuseCcmpInner(ccmp_op: Op, mask: u16) bool {
    if (mask == 0 or mask == 0xffff) return true;
    const c = condOf(mask) orelse return false;
    const sub = ccmp_op.imm & (1 << 20) != 0;
    const imm5 = (ccmp_op.imm >> 24) & 31;
    const b_zero = ccmp_op.c == ops.zr and imm5 == 0;
    if (sub) {
        return (c >> 1 != 3) and (c >> 1 != 2 or b_zero);
    }
    // CCMN immediate (`c == ops.zr`): all compares except MI/PL for imm5 != 0 and VS/VC.
    if (ccmp_op.c != ops.zr) return false;
    if (b_zero) return true;
    return (c >> 1 != 2) and (c >> 1 != 3);
}

fn canFuseCcmpChain(chain: []const Op, target_mask: u16) bool {
    if (chain.len == 0) return false;
    if (chain.len == 1) return canFuseCmpMask(chain[0], target_mask);
    const last = chain[chain.len - 1];
    if (last.h != .ccmp) return false;
    if (target_mask == 0 or target_mask == 0xffff) return true;
    const outer_mask: u16 = @truncate(last.imm);
    if (outer_mask == 0) return true;
    if (!canFuseCcmpInner(last, target_mask)) return false;
    if (outer_mask == 0xffff) return true;
    const def: u4 = @intCast((last.imm >> 16) & 15);
    const def_bit = (target_mask >> def) & 1;
    return canFuseCcmpChain(chain[0 .. chain.len - 1], if (def_bit == 0) outer_mask else ~outer_mask);
}

pub fn beginMember(e: *Emit, o: []const Op) void {
    var x: Ext = .{};
    // Backward: are N/Z/V, C, and/or l_fr live after op k?
    // The member ends in an exit or a hand-back where all 4 flags are live.
    var live_nzv = true;
    var live_c = true;
    var live_fr = true;
    var written = false;
    var last_k: ?usize = null;
    // If op k+1 is a fusable `.csel` whose flags are completely dead after it,
    // record its index so an immediately preceding `CMP`/`TST` (+ `CCMP*` chain) fuses.
    var fuse_csel_k: usize = std.math.maxInt(usize);
    var csel_dead_after: u64 = 0;
    var k = o.len;
    while (k > 0) {
        k -= 1;
        const fx = effect(e, o[k]);
        if (fx == .none) {
            fuse_csel_k = std.math.maxInt(usize);
            continue;
        }
        if (k >= 64) {
            live_nzv = true;
            live_c = true;
            live_fr = true;
            fuse_csel_k = std.math.maxInt(usize);
            continue;
        }
        if (fx == .use) {
            const dead_after = !live_nzv and !live_c;
            fuse_csel_k = std.math.maxInt(usize);
            // Pure non-exiting ALU flag consumers that read only C (or no flags)
            // do not force N/Z/V live for preceding carry-chain producers.
            if (o[k].h == .adc) {
                if (o[k].g & 4 != 0) live_c = true;
                continue;
            }
            if (o[k].h == .csel) {
                const mask: u16 = @truncate(o[k].imm);
                const inc = o[k].imm & (1 << 16) != 0;
                const inv = o[k].imm & (1 << 17) != 0;
                if (o[k].a == ops.zr or mask == 0 or mask == 0xffff or (!inc and !inv and o[k].b == o[k].c)) continue;
                if (dead_after and condOf(mask) != null) {
                    fuse_csel_k = k;
                    csel_dead_after |= @as(u64, 1) << @intCast(k);
                }
                if (mask == cond_masks[2] or mask == cond_masks[3]) {
                    live_c = true;
                    continue;
                }
                if (condOf(mask)) |cc| {
                    if (cc >> 1 == 2 or cc >> 1 == 3) live_fr = true;
                } else {
                    live_fr = true;
                }
                live_nzv = true;
                live_c = true;
                continue;
            }
            live_nzv = true;
            live_c = true;
            live_fr = true;
            continue;
        }
        const live = live_nzv or live_c;
        const bit = @as(u64, 1) << @intCast(k);
        if (!live) {
            x.dead |= bit;
        } else if (fx == .write and fuse_csel_k == k + 1 and canFuseCmpCsel(o[k], o[k + 1])) {
            x.fuse_cmp_csel |= bit;
        } else if (!live_nzv) {
            x.carry_only |= bit;
        } else if (fx == .write and !live_fr) {
            const is_cmp = switch (o[k].h) {
                .adds_i => o[k].f == 0 and o[k].e != 0,
                .adds_rr, .addsubs_r => (o[k].g & 2 == 0) and (o[k].g & 1 != 0),
                else => false,
            };
            if (is_cmp) x.no_fr |= bit;
        }
        fuse_csel_k = std.math.maxInt(usize);
        if (!written) {
            x.last |= bit;
            last_k = k;
        }
        written = true;
        switch (fx) {
            .write => {
                live_nzv = false;
                live_c = false;
                live_fr = false;
            },
            .ccmp => {
                // Dead ccmp emits nothing and reads nothing; live ccmp overwrites all 4 flags.
                if (live) {
                    const mask: u16 = @truncate(o[k].imm);
                    if (mask == 0 or mask == 0xffff) {
                        live_nzv = false;
                        live_c = false;
                        live_fr = false;
                    } else if (mask == cond_masks[2] or mask == cond_masks[3]) {
                        live_nzv = false;
                        live_c = true;
                        live_fr = false;
                    } else {
                        live_nzv = true;
                        live_c = true;
                        live_fr = true;
                    }
                }
            },
            .adcs => {
                // ADCS/SBCS reads only C whenever it emits anything, and overwrites all 4 flags.
                live_nzv = false;
                live_c = live or o[k].g & 4 != 0;
                live_fr = false;
            },
            else => unreachable,
        }
    }
    // Forward: the first op that touches NZCV (or may leave) writes it.
    for (o) |op| switch (effect(e, op)) {
        .none => {},
        .write => {
            x.head_dead = true;
            break;
        },
        else => break,
    };
    // Loop-carried lazy flags: for a single-block self-loop where leading ops
    // (before the first flag write) only fault/exit without reading NZCV, defer
    // `pack_nzcv` off the hot back-edge into those leading ops' cold exit arms!
    if (e.rg == null and e.x.is_self_loop and !x.head_dead and last_k != null and o.len > 1 and o.len <= 64) {
        var fw: ?usize = null;
        var prefix_ok = true;
        for (o, 0..) |op, idx| {
            const fx = effect(e, op);
            if (fx == .write) {
                fw = idx;
                break;
            }
            const u = jit.usage(op);
            if (u.flags_read or u.flags_write or jit.mem.isGenericCall(e, op)) {
                prefix_ok = false;
                break;
            }
        }
        const lk = last_k.?;
        if (prefix_ok and fw != null and fw.? > 0 and lk < o.len - 1) {
            const lk_kind: ?Kind = switch (o[lk].h) {
                .adds_i => if (o[lk].e != 0) .sub else .add,
                .adds_rr, .addsubs_r => if (o[lk].g & 1 != 0) .sub else .add,
                .ands_i, .ands_r => .logic,
                else => null,
            };
            var tail_ok = lk_kind != null and jit.family(o[o.len - 1].h) == .branch;
            if (tail_ok) {
                for (o[lk + 1 .. o.len - 1]) |op| {
                    const fam = jit.family(op.h);
                    if (fam != .alu and fam != .bits) {
                        tail_ok = false;
                        break;
                    }
                    if (jit.usage(op).flags_write) {
                        tail_ok = false;
                        break;
                    }
                }
            }
            if (tail_ok) {
                x.loop_lazy = true;
                x.loop_lazy_active = true;
                x.loop_lazy_kind = lk_kind.?;
                x.loop_lazy_first = @intCast(fw.?);
            }
        }
    }
    // Skip eager NZCV materialisation on the hot main path when no op after
    // `last_k` can hand back (zero extra sync copies) and at least one branch
    // target of the terminator is a `single_dead` member (which needs no sync).
    if (last_k) |lk| {
        if (e.rg) |rg| {
            const sd = e.x.alu_rg.single_dead;
            const blk = rg.block(rg.cur);
            if (!e.v2 and sd != 0 and o.len == blk.n and o.len > 0) {
                var ok = true;
                for (o[lk + 1 .. o.len - 1]) |op| {
                    switch (jit.family(op.h)) {
                        .alu, .bits => {},
                        .branch => switch (op.h) {
                            .b_f, .bl_f => {},
                            .bcond_x, .cbz_x, .tbz_x => {
                                const t = rg.memberAt(op.imm) orelse {
                                    ok = false;
                                    break;
                                };
                                if (sd & (@as(u32, 1) << @intCast(t)) == 0) {
                                    ok = false;
                                    break;
                                }
                            },
                            else => {
                                ok = false;
                                break;
                            },
                        },
                        else => {
                            ok = false;
                            break;
                        },
                    }
                }
                if (ok) {
                    const term = o[o.len - 1];
                    const has_dead_target = switch (term.h) {
                        .b, .bl, .goto => term.imm != blk.pc and blk_t: {
                            const t = rg.memberAt(term.imm) orelse break :blk_t false;
                            break :blk_t (sd & (@as(u32, 1) << @intCast(t))) != 0;
                        },
                        .bcond, .cbz, .tbz => term.imm != blk.pc and blk_t: {
                            var any = false;
                            if (rg.memberAt(term.imm)) |t| any = any or (sd & (@as(u32, 1) << @intCast(t)) != 0);
                            if (rg.memberAt(blk.endPc())) |t| any = any or (sd & (@as(u32, 1) << @intCast(t)) != 0);
                            break :blk_t any;
                        },
                        else => false,
                    };
                    if (has_dead_target) x.last = 0;
                }
            }
        }
    }
    // Multi-step `CMP/TST + CCMP* + CSEL` dead-flags chain folding on the direct
    // `alu.emit` path: when a live `CMP`/`TST` is immediately followed by 1+ `.ccmp`
    // ops and a dead-flags `.csel`, skip emitting all producers in `s..c-1` and
    // emit a pure branchless `i32` boolean chain directly in `emitCselCond`.
    if (csel_dead_after != 0) {
        var ci: usize = 2;
        const max_ci = @min(o.len, 64);
        while (ci < max_ci) : (ci += 1) {
            if ((csel_dead_after & (@as(u64, 1) << @intCast(ci))) == 0) continue;
            if (o[ci - 1].h != .ccmp) continue;
            var s: usize = ci - 1;
            while (s > 0 and o[s - 1].h == .ccmp) s -= 1;
            if (s == 0) continue;
            s -= 1;
            if ((x.dead & (@as(u64, 1) << @intCast(s))) != 0) continue;
            const csel_mask: u16 = @truncate(o[ci].imm);
            if (canFuseCcmpChain(o[s..ci], csel_mask)) {
                for (s..ci) |j| x.fuse_cmp_csel |= @as(u64, 1) << @intCast(j);
            }
        }
    }
    // Fold adjacent `MOVZ/ADRP + MOVK (+ MOVK...)` and `ADRP/MOVZ + ADD #imm`
    // chains on the direct `alu.emit` path (neither op can fault or exit).
    const max_c = @min(o.len, 64);
    if (max_c >= 2) {
        var idx: usize = 0;
        while (idx + 1 < max_c) : (idx += 1) {
            const cur = o[idx];
            const nxt = o[idx + 1];
            const is_pic_adr = e.pic_pc and cur.h == .movi and cur.d != 0;
            const is_head = cur.h == .movi or (cur.h == .movk and idx > 0 and (x.const_skip & (@as(u64, 1) << @intCast(idx - 1))) != 0);
            if (!is_head or cur.a >= 31) continue;
            if (!is_pic_adr and nxt.h == .movk and nxt.a == cur.a) {
                x.const_skip |= @as(u64, 1) << @intCast(idx);
            } else if (cur.h == .movi and nxt.h == .add_i and nxt.a == cur.a and nxt.b == cur.a and (nxt.d == 0 or (!is_pic_adr and nxt.d == 32))) {
                x.const_skip |= @as(u64, 1) << @intCast(idx);
            }
        }
    }
    e.x.alu = x;
}

fn isConstSkipK(e: *const Emit, k: usize) bool {
    return k < 64 and e.x.alu.const_skip & (@as(u64, 1) << @intCast(k)) != 0;
}

fn isConstSkip(e: *const Emit, at: At) bool {
    return isConstSkipK(e, at.k);
}

fn isDead(e: *Emit, at: At) bool {
    return at.k < 64 and e.x.alu.dead & (@as(u64, 1) << @intCast(at.k)) != 0;
}

fn isCarryOnly(e: *Emit, at: At) bool {
    return at.k < 64 and e.x.alu.carry_only & (@as(u64, 1) << @intCast(at.k)) != 0;
}

fn isNoFr(e: *Emit, at: At) bool {
    return at.k < 64 and e.x.alu.no_fr & (@as(u64, 1) << @intCast(at.k)) != 0;
}

fn isFuseCmpCselK(e: *const Emit, k: usize) bool {
    return k < 64 and e.x.alu.fuse_cmp_csel & (@as(u64, 1) << @intCast(k)) != 0;
}

fn isFuseCmpCsel(e: *const Emit, at: At) bool {
    return isFuseCmpCselK(e, at.k);
}

/// A live producer set the lazy state: materialise NZCV at once when its
/// flags reach the member's end (every way out would need them), unless the
/// block is compiled as its own loop (whose back edge may skip them,
/// `head_dead`). A self-loop that is a region's guest materialises them as
/// every member does: with lazy flags there, the A64 block fuzz found a stale
/// NZCV written back (seed 12899, KWEMU_JIT_SIMD=0).
fn produced(e: *Emit, at: At, kind: Kind, bk: ?u64, ccmp: bool, def: u4) void {
    e.x.alu.loop_lazy_active = false;
    e.x.alu.kind = kind;
    e.x.alu.bk = bk;
    e.x.alu.ccmp = ccmp;
    e.x.alu.def = def;
    e.x.alu.synced = kind == .exact;
    const last = at.k < 64 and e.x.alu.last & (@as(u64, 1) << @intCast(at.k)) != 0;
    if (last and (!at.self_loop or e.rg != null) and !e.x.alu.synced) {
        e.site = 3;
        materialise(e);
        e.set(cm.l_nzcv);
        e.x.alu.synced = true;
    }
}

/// l_nzcv holds NZCV now (a `generic` call loaded it from regs.nzcv).
pub fn exactNow(e: *Emit) void {
    e.x.alu.kind = .exact;
    e.x.alu.bk = null;
    e.x.alu.ccmp = false;
    e.x.alu.synced = true;
}

pub fn sync(e: *Emit) void {
    if (e.x.alu.loop_lazy_active and e.x.alu.synced) {
        e.get(l_fc);
        e.k64(0);
        e.op(W.i64_ne);
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        const saved = e.x.alu;
        e.x.alu.kind = saved.loop_lazy_kind;
        e.x.alu.bk = null;
        e.x.alu.ccmp = false;
        e.x.alu.synced = false;
        materialise(e);
        e.set(cm.l_nzcv);
        e.x.alu = saved;
        e.close();
        return;
    }
    if (e.x.alu.synced) return;
    materialise(e);
    e.set(cm.l_nzcv);
}

/// `sync` before a branch back to the start of the block or member being
/// emitted (emit.zig `syncHead`).
pub fn syncHead(e: *Emit) void {
    if (e.x.alu.head_dead) return;
    if (e.x.alu.loop_lazy) {
        if (!e.x.alu.synced) {
            e.k64(1);
            e.set(l_fc);
            return;
        }
        e.k64(0);
        e.set(l_fc);
        return;
    }
    sync(e);
}

// ---- conditions and materialisation -----------------------------------------------

const cond_masks: [16]u16 = blk: {
    @setEvalBranchQuota(100_000);
    var t: [16]u16 = undefined;
    for (0..16) |i| t[i] = ops.condMask(@intCast(i));
    break :blk t;
};

fn condOf(mask: u16) ?u4 {
    for (cond_masks, 0..) |m, i| if (m == mask) return @intCast(i);
    return null;
}

fn pushB(e: *Emit) void {
    if (e.x.alu.bk) |k| e.k64(k) else e.get(l_fb);
}

/// Push V in bit 63: (A ^ B) & (A ^ R) for A - B, (A ^ R) & (B ^ R) for
/// A + B.
fn overflow(e: *Emit) void {
    const x = &e.x.alu;
    if (x.kind == .sub) {
        if (x.bk) |k| {
            e.get(l_fa);
            if (k >> 63 != 0) not(e);
        } else {
            e.get(l_fa);
            e.get(l_fb);
            e.op(W.i64_xor);
        }
        e.get(l_fa);
        e.get(l_fr);
        e.op(W.i64_xor);
        e.op(W.i64_and);
    } else {
        e.get(l_fa);
        e.get(l_fr);
        e.op(W.i64_xor);
        if (x.bk) |k| {
            e.get(l_fr);
            if (k >> 63 != 0) not(e);
        } else {
            e.get(l_fb);
            e.get(l_fr);
            e.op(W.i64_xor);
        }
        e.op(W.i64_and);
    }
}

/// Push an i32: the sign bit of the i64 on the stack is set (`set`) or
/// clear.
fn sign(e: *Emit, set: bool) void {
    e.k64(0);
    e.op(if (set) W.i64_lt_s else W.i64_ge_s);
}

/// Push an i32: C of A + B (carry in 0) is set (`set`) or clear.
fn carryAdd(e: *Emit, set: bool) void {
    e.get(l_fr);
    e.get(l_fa);
    e.op(if (set) W.i64_lt_u else W.i64_ge_u);
}

/// Push an i32: R != 0 (`ne`) or R == 0.
fn zero(e: *Emit, ne: bool) void {
    e.get(l_fr);
    if (ne) {
        e.k64(0);
        e.op(W.i64_ne);
    } else e.op(W.i64_eqz);
}

/// Single-compare signed overflow predicate (pushes i32 0/1) for `l_fa +/- kv`
/// when `kv` is a non-zero constant (exact for both 64-bit and <<32 W-mode).
fn constOverflowBool(e: *Emit, sub: bool, kv: u64) void {
    const ks: i64 = @bitCast(kv);
    std.debug.assert(ks != 0);
    e.get(l_fa);
    if (sub) {
        if (ks > 0) {
            e.k64(@bitCast(std.math.minInt(i64) + ks));
            e.op(W.i64_lt_s);
        } else {
            e.k64(@bitCast(std.math.maxInt(i64) + ks));
            e.op(W.i64_gt_s);
        }
    } else {
        if (ks > 0) {
            e.k64(@bitCast(std.math.maxInt(i64) - ks));
            e.op(W.i64_gt_s);
        } else {
            e.k64(@bitCast(std.math.minInt(i64) - ks));
            e.op(W.i64_lt_s);
        }
    }
}

/// Push an i32: condition c (0..13) holds for the lazy state's own flags
/// (CCMP's default aside).
fn inner(e: *Emit, c: u4) void {
    const pos = c & 1 == 0; // even: the condition, odd: its negation
    if (c >> 1 == 2) { // MI / PL: N, the sign of R, whatever the kind
        e.get(l_fr);
        return sign(e, pos);
    }
    const bk_zero = e.x.alu.bk != null and e.x.alu.bk.? == 0;
    switch (e.x.alu.kind) {
        .exact => unreachable,
        .sub => switch (c >> 1) {
            1 => if (bk_zero) e.k32(@intFromBool(pos)) else { // CS / CC
                e.get(l_fa);
                pushB(e);
                e.op(if (pos) W.i64_ge_u else W.i64_lt_u);
            },
            3 => if (bk_zero) e.k32(@intFromBool(!pos)) else if (e.x.alu.bk) |kv| { // VS / VC
                constOverflowBool(e, true, kv);
                if (!pos) e.op(W.i32_eqz);
            } else {
                overflow(e);
                sign(e, pos);
            },
            else => { // compares of A and B
                if (bk_zero and (c == 0 or c == 9)) {
                    e.get(l_fa);
                    e.op(W.i64_eqz);
                } else {
                    e.get(l_fa);
                    pushB(e);
                    e.op(switch (c) {
                        0 => W.i64_eq,
                        1 => W.i64_ne,
                        8 => W.i64_gt_u, // HI: C & !Z
                        9 => W.i64_le_u,
                        10 => W.i64_ge_s, // GE: N == V
                        11 => W.i64_lt_s,
                        12 => W.i64_gt_s,
                        13 => W.i64_le_s,
                        else => unreachable,
                    });
                }
            },
        },
        .add => switch (c >> 1) {
            0 => zero(e, !pos), // EQ / NE
            1 => if (bk_zero) e.k32(@intFromBool(!pos)) else carryAdd(e, pos), // CS / CC
            3 => if (bk_zero) e.k32(@intFromBool(!pos)) else if (e.x.alu.bk) |kv| { // VS / VC
                constOverflowBool(e, false, kv);
                if (!pos) e.op(W.i32_eqz);
            } else {
                overflow(e);
                sign(e, pos);
            },
            4 => if (bk_zero) e.k32(@intFromBool(!pos)) else if (e.x.alu.bk) |kv| { // HI: a >u -k; LS: a <=u -k
                e.get(l_fa);
                e.k64(0 -% kv);
                e.op(if (pos) W.i64_gt_u else W.i64_le_u);
            } else { // HI: C & !Z; LS: !C | Z
                carryAdd(e, pos);
                zero(e, pos);
                e.op(if (pos) W.i32_and else W.i32_or);
            },
            5, 6 => { // GE: N == V; LT; GT: GE & !Z; LE: LT | Z
                if (bk_zero) {
                    e.get(l_fr);
                    if (c >> 1 == 5) {
                        sign(e, !pos);
                    } else {
                        e.k64(0);
                        e.op(if (pos) W.i64_gt_s else W.i64_le_s);
                    }
                } else if (e.x.alu.bk) |kv| {
                    // For a + k (k != 0): N == V iff a >=s (-k) (for k == MIN_INT64, GE/GT are always 0, LT/LE always 1).
                    if (kv == (@as(u64, 1) << 63)) {
                        e.k32(@intFromBool(!pos));
                    } else {
                        e.get(l_fa);
                        e.k64(0 -% kv);
                        e.op(switch (c) {
                            10 => W.i64_ge_s,
                            11 => W.i64_lt_s,
                            12 => W.i64_gt_s,
                            13 => W.i64_le_s,
                            else => unreachable,
                        });
                    }
                } else {
                    e.get(l_fr);
                    overflow(e);
                    e.op(W.i64_xor);
                    sign(e, !pos);
                    if (c >> 1 == 6) {
                        zero(e, pos);
                        e.op(if (pos) W.i32_and else W.i32_or);
                    }
                }
            },
            else => unreachable,
        },
        .logic => switch (c >> 1) {
            0 => zero(e, !pos), // EQ / NE
            1, 3, 4 => e.k32(if (pos) 0 else 1), // C = V = 0: CS, VS, HI never; CC, VC, LS always
            5 => { // GE: N == 0; LT
                e.get(l_fr);
                sign(e, !pos);
            },
            6 => { // GT: R > 0; LE
                e.get(l_fr);
                e.k64(0);
                e.op(if (pos) W.i64_gt_s else W.i64_le_s);
            },
            else => unreachable,
        },
        .carry => switch (c >> 1) {
            1 => { // CS / CC: l_fc holds C in {0, 1}
                e.get(l_fc);
                e.op(if (pos) W.i32_wrap else W.i64_eqz);
            },
            else => unreachable,
        },
    }
}

/// Push an i32 (0 or 1) for a single-flag exact condition c in 0..7 directly
/// from l_nzcv (bits 31..28 = N, Z, C, V), avoiding the 16-bit mask shift.
fn exactFlagCond(e: *Emit, c: u4) void {
    e.get(cm.l_nzcv);
    e.op(W.i32_wrap);
    switch (c) {
        0 => { // EQ: Z == 1 (bit 30)
            e.k32(30);
            e.op(W.i32_shr_u);
            e.k32(1);
            e.op(W.i32_and);
        },
        1 => { // NE: Z == 0 (bit 30)
            e.k32(1 << 30);
            e.op(W.i32_and);
            e.op(W.i32_eqz);
        },
        2 => { // CS: C == 1 (bit 29)
            e.k32(29);
            e.op(W.i32_shr_u);
            e.k32(1);
            e.op(W.i32_and);
        },
        3 => { // CC: C == 0 (bit 29)
            e.k32(1 << 29);
            e.op(W.i32_and);
            e.op(W.i32_eqz);
        },
        4 => { // MI: N == 1 (bit 31)
            e.k32(31);
            e.op(W.i32_shr_u);
        },
        5 => { // PL: N == 0 (bit 31)
            e.k32(0);
            e.op(W.i32_ge_s);
        },
        6 => { // VS: V == 1 (bit 28)
            e.k32(28);
            e.op(W.i32_shr_u);
            e.k32(1);
            e.op(W.i32_and);
        },
        7 => { // VC: V == 0 (bit 28)
            e.k32(1 << 28);
            e.op(W.i32_and);
            e.op(W.i32_eqz);
        },
        else => unreachable,
    }
}

/// Push (mask >> (NZCV >> 28)) & 1 (an i32); `exact`: NZCV from l_nzcv,
/// else `nzcv`. Uses no local but those (a consumer may hold l_t).
fn testMask(e: *Emit, mask: u16, exact: bool) void {
    e.k32(mask);
    if (exact) e.get(cm.l_nzcv) else nzcv(e);
    e.op(W.i32_wrap);
    e.k32(28);
    e.op(W.i32_shr_u);
    e.op(W.i32_shr_u);
    e.k32(1);
    e.op(W.i32_and);
}

/// Push an i32: 1 if the condition with mask `mask` (ops.condMask) holds
/// for the current flags, else 0.
pub fn cond(e: *Emit, mask: u16) void {
    const x = &e.x.alu;
    if (mask == 0xffff) return e.k32(1);
    if (mask == 0) return e.k32(0);
    const c = condOf(mask) orelse {
        // Not a condition code's mask: test it against the whole word.
        return testMask(e, mask, false);
    };
    if (x.kind == .exact) {
        if (c < 8) return exactFlagCond(e, c);
        return testMask(e, mask, true);
    }
    inner(e, c);
    if (x.ccmp) {
        if ((mask >> x.def) & 1 == 0) {
            e.get(l_fc);
            e.op(W.i32_wrap);
            e.op(W.i32_and);
        } else {
            e.get(l_fc);
            e.op(W.i64_eqz);
            e.op(W.i32_or);
        }
    }
}

/// Push the current NZCV word (bits 31..28) as an i64.
pub fn nzcv(e: *Emit) void {
    if (e.x.alu.synced) return e.get(cm.l_nzcv);
    materialise(e);
}

/// Push NZCV (bits 31..28, an i64) computed from the lazy state in compact
/// native `i32` arithmetic with a single trailing `i64.extend_i32_u`.
fn materialise(e: *Emit) void {
    const x = &e.x.alu;
    if (x.kind == .exact) return e.get(cm.l_nzcv);
    if (x.kind == .carry) {
        e.site = 0;
        e.get(l_fc);
        e.k64(29);
        e.op(W.i64_shl);
        return;
    }
    e.statInc(jc.Jx.sync_site + e.site);
    e.site = 0; // a sync no caller named is an exit
    // N (bit 31) in native i32
    e.get(l_fr);
    e.k64(0);
    e.op(W.i64_lt_s);
    e.k32(31);
    e.op(W.i32_shl);
    // Z (bit 30) in native i32
    e.get(l_fr);
    e.op(W.i64_eqz);
    e.k32(30);
    e.op(W.i32_shl);
    e.op(W.i32_or);
    if (x.kind != .logic) {
        if (x.bk != null and x.bk.? == 0) {
            if (x.kind == .sub) {
                e.k32(1 << 29);
                e.op(W.i32_or);
            }
        } else {
            // C (bit 29) in native i32
            if (x.kind == .sub) {
                e.get(l_fa);
                pushB(e);
                e.op(W.i64_ge_u);
            } else carryAdd(e, true);
            e.k32(29);
            e.op(W.i32_shl);
            e.op(W.i32_or);
            // V (bit 28) in native i32 (1 compare when B is constant!)
            if (x.bk) |kv| {
                constOverflowBool(e, x.kind == .sub, kv);
            } else {
                overflow(e);
                e.k64(0);
                e.op(W.i64_lt_s);
            }
            e.k32(28);
            e.op(W.i32_shl);
            e.op(W.i32_or);
        }
    }
    e.op(W.i64_ext_u);
    if (x.ccmp) {
        e.k64(@as(u64, x.def) << 28);
        e.get(l_fc);
        e.op(W.i32_wrap);
        e.op(W.select);
    }
}

// ---- operands ---------------------------------------------------------------------

const ones: u64 = std.math.maxInt(u64);

/// Push ((slot << s1) >>a s2) & mask (ops.zig's operand-2 transform).
fn op2(e: *Emit, slot: u8, s1: u8, s2: u8, mask: u64) void {
    if (slot == ops.zr or mask == 0) return e.k64(0);
    cm.get(e, slot);
    // 64-bit LSR: ((x << 0) >>a n) & (~0 >> n) == x >>u n
    if (s1 == 0 and s2 > 0 and s2 < 64 and mask == (ones >> @intCast(s2))) {
        e.k64(s2);
        e.op(W.i64_shr_u);
        return;
    }
    // 32-bit LSR: ((x << 32) >>a (32 + n)) & (0xffffffff >> n) == zext32(w >>u n)
    if (s1 == 32 and s2 >= 32 and s2 < 64 and mask == (@as(u64, 0xffff_ffff) >> @intCast(s2 - 32))) {
        e.op(W.i32_wrap);
        if (s2 > 32) {
            e.k32(@intCast(s2 - 32));
            e.op(W.i32_shr_u);
        }
        e.op(W.i64_ext_u);
        return;
    }
    // UXTB / UXTH / UXTW (+ optional left shift): ((x << s1) >>a s2) & ((~0 >> s1) << (s1 - s2))
    if (s1 > 0 and s1 < 64 and s1 >= s2 and mask == ((ones >> @intCast(s1)) << @intCast(s1 - s2))) {
        if (s1 == 32) {
            e.op(W.i32_wrap);
            e.op(W.i64_ext_u);
        } else {
            e.k64(ones >> @intCast(s1));
            e.op(W.i64_and);
        }
        shl(e, s1 - s2);
        return;
    }
    // SXTB / SXTH / SXTW (+ optional left shift): ((x << s1) >>a s2) == sext(x) << (s1 - s2)
    if ((s1 == 56 or s1 == 48 or s1 == 32) and s2 <= s1) {
        e.op(switch (s1) {
            56 => i64_ext8_s,
            48 => i64_ext16_s,
            else => i64_ext32_s,
        });
        shl(e, s1 - s2);
        if (mask != ones) {
            e.k64(mask);
            e.op(W.i64_and);
        }
        return;
    }
    if (s1 != 0) {
        e.k64(s1);
        e.op(W.i64_shl);
    }
    if (s2 != 0) {
        e.k64(s2);
        e.op(W.i64_shr_s);
    }
    if (mask != ones) {
        e.k64(mask);
        e.op(W.i64_and);
    }
}

fn shl(e: *Emit, n: u64) void {
    if (n == 0) return;
    e.k64(n);
    e.op(W.i64_shl);
}
fn shrU(e: *Emit, n: u64) void {
    if (n == 0) return;
    e.k64(n);
    e.op(W.i64_shr_u);
}
/// & 0xffffffff for a W form (2 bytes: i32.wrap + i64.extend_i32_u).
fn low32(e: *Emit, w: bool) void {
    if (!w) return;
    e.op(W.i32_wrap);
    e.op(W.i64_ext_u);
}
fn not(e: *Emit) void {
    e.k64(ones);
    e.op(W.i64_xor);
}

/// The wasm op of a logical operation selector (logic_i's e, logic_r's g
/// bits 0..1): 1 AND, 2 EOR, 3 ORR.
fn logicOp(m: u8) u8 {
    return switch (m & 3) {
        1 => W.i64_and,
        2 => W.i64_xor,
        3 => W.i64_or,
        else => unreachable, // the decoder never makes 0
    };
}

/// A flag-setting add or subtract: A (already shifted for a W form) is on
/// the stack, B is `bk` or on the stack above A. Leaves A, B and R in the
/// lazy locals; `dst` (unless XZR) = R >> cw. `ccmp`: CCMP/CCMN with
/// default `def` (l_fc already set).
fn addsFlags(e: *Emit, at: At, sub: bool, bk: ?u64, cw: u6, dst: u8, ccmp: bool, def: u4) void {
    // Pure CMP whose consumers only compare A vs B (never MI/PL/VS/VC or sync):
    // skip computing `l_fa - l_fb` and writing `l_fr`!
    if (sub and !ccmp and dst == ops.zr and isNoFr(e, at)) {
        if (bk == null) e.set(l_fb);
        e.set(l_fa);
        produced(e, at, .sub, bk, false, 0);
        return;
    }
    if (bk) |k| {
        e.tee(l_fa);
        if (k != 0) {
            e.k64(if (sub) 0 -% k else k);
            e.op(W.i64_add);
        }
    } else {
        e.set(l_fb);
        e.tee(l_fa);
        e.get(l_fb);
        e.op(if (sub) W.i64_sub else W.i64_add);
    }
    if (dst != ops.zr) {
        e.tee(l_fr);
        shrU(e, cw);
        cm.set(e, dst);
    } else e.set(l_fr);
    produced(e, at, if (sub) .sub else .add, bk, ccmp, def);
}

fn lo32(e: *Emit, slot: u8) void {
    if (slot == ops.zr) return e.k32(0);
    cm.get(e, slot);
    e.op(W.i32_wrap);
}

fn cmp32Op(c: u4) u8 {
    return switch (c) {
        0 => W.i32_eq,
        1 => W.i32_ne,
        2 => W.i32_ge_u,
        3 => W.i32_lt_u,
        8 => W.i32_gt_u,
        9 => i32_le_u,
        10 => W.i32_ge_s,
        11 => i32_lt_s,
        12 => i32_gt_s,
        13 => i32_le_s,
        else => unreachable,
    };
}

fn cmp64Op(c: u4) u8 {
    return switch (c) {
        0 => W.i64_eq,
        1 => W.i64_ne,
        2 => W.i64_ge_u,
        3 => W.i64_lt_u,
        8 => W.i64_gt_u,
        9 => W.i64_le_u,
        10 => W.i64_ge_s,
        11 => W.i64_lt_s,
        12 => W.i64_gt_s,
        13 => W.i64_le_s,
        else => unreachable,
    };
}

/// If the condition `mask` is statically known true/false from either a fused
/// preceding `CMP`/`TST` or the current lazy-flag state, return it so `.csel`
/// can drop the dead arm and `select`.
fn constCondAt(e: *const Emit, at: At, mask: u16) ?bool {
    if (mask == 0xffff) return true;
    if (mask == 0) return false;
    const c = condOf(mask) orelse return null;
    const pos = c & 1 == 0;
    if (at.k > 0 and isFuseCmpCselK(e, at.k - 1) and at.k <= e.x.member.len) {
        const p = e.x.member[at.k - 1];
        if (p.h == .ccmp) return null;
        switch (p.h) {
            .ands_i, .ands_r => {
                if (c >> 1 == 1 or c >> 1 == 3 or c >> 1 == 4) return !pos;
            },
            .adds_i => {
                if (~p.imm == 0 and c >> 1 == 1) return pos;
            },
            .adds_rr, .addsubs_r => {
                if (p.c == ops.zr and c >> 1 == 1) return pos;
            },
            else => {},
        }
        return null;
    }
    const x = &e.x.alu;
    if (x.ccmp) return null;
    const bk_zero = x.bk != null and x.bk.? == 0;
    return switch (x.kind) {
        .logic => if (c >> 1 == 1 or c >> 1 == 3 or c >> 1 == 4) !pos else null,
        .sub => if (bk_zero and c >> 1 == 1) pos else if (bk_zero and c >> 1 == 3) !pos else null,
        .add => if (bk_zero and (c >> 1 == 1 or c >> 1 == 3 or c >> 1 == 4))
            !pos
        else if (x.bk != null and x.bk.? == (@as(u64, 1) << 63) and (c >> 1 == 5 or c >> 1 == 6))
            !pos
        else
            null,
        else => null,
    };
}

/// Emit direct stack-based `i32` condition for a single flag-only `CMP`/`TST` op `p`.
fn emitDirectCmpCond(e: *Emit, p: Op, mask: u16) void {
    if (mask == 0xffff) return e.k32(1);
    if (mask == 0) return e.k32(0);
    const c = condOf(mask).?;
    const pos = c & 1 == 0;
    switch (p.h) {
        .adds_i, .adds_rr, .addsubs_r => {
            const w32 = if (p.h == .adds_i) p.d == 32 else p.g & 8 != 0;
            const bk: ?u64 = if (p.h == .adds_i) ~p.imm else if (p.c == ops.zr) 0 else null;
            if (w32) {
                const bk32: ?u32 = if (bk) |kv| @truncate(if (p.h == .adds_i) kv >> 32 else kv) else null;
                if (bk32 != null and bk32.? == 0) {
                    if (c >> 1 == 1) return e.k32(@intFromBool(pos));
                    if (c == 0 or c == 9) {
                        lo32(e, p.b);
                        return e.op(W.i32_eqz);
                    }
                    lo32(e, p.b);
                    e.k32(0);
                    return e.op(switch (c) {
                        4 => i32_lt_s,
                        5 => W.i32_ge_s,
                        else => cmp32Op(c),
                    });
                }
                lo32(e, p.b);
                if (bk32) |kv| {
                    e.k32(@bitCast(kv));
                } else if (p.h == .adds_rr) {
                    lo32(e, p.c);
                } else {
                    op2(e, p.c, p.d, p.e, p.imm);
                    e.op(W.i32_wrap);
                }
                return e.op(cmp32Op(c));
            }
            if (bk != null and bk.? == 0) {
                if (c >> 1 == 1) return e.k32(@intFromBool(pos));
                if (c == 0 or c == 9) {
                    cm.get(e, p.b);
                    return e.op(W.i64_eqz);
                }
                cm.get(e, p.b);
                e.k64(0);
                return e.op(switch (c) {
                    4 => W.i64_lt_s,
                    5 => W.i64_ge_s,
                    else => cmp64Op(c),
                });
            }
            cm.get(e, p.b);
            if (bk) |kv| {
                e.k64(kv);
            } else if (p.h == .adds_rr) {
                cm.get(e, p.c);
            } else {
                op2(e, p.c, p.d, p.e, p.imm);
            }
            return e.op(cmp64Op(c));
        },
        .ands_i, .ands_r => {
            if (c >> 1 == 1 or c >> 1 == 3 or c >> 1 == 4) return e.k32(@intFromBool(!pos));
            const w32 = if (p.h == .ands_i) p.d == 32 else p.g & 8 != 0;
            if (w32) {
                lo32(e, p.b);
                if (p.h == .ands_i) {
                    e.k32(@bitCast(@as(u32, @truncate(p.imm))));
                } else {
                    op2(e, p.c, p.d, p.e, p.imm);
                    e.op(W.i32_wrap);
                    if (p.g & 4 != 0) {
                        e.k32(-1);
                        e.op(W.i32_xor);
                    }
                }
                e.op(W.i32_and);
                if (c == 0) return e.op(W.i32_eqz);
                e.k32(0);
                return e.op(switch (c) {
                    1 => W.i32_ne,
                    4, 11 => i32_lt_s,
                    5, 10 => W.i32_ge_s,
                    12 => i32_gt_s,
                    13 => i32_le_s,
                    else => unreachable,
                });
            }
            cm.get(e, p.b);
            if (p.h == .ands_i) {
                e.k64(p.imm);
            } else {
                op2(e, p.c, p.d, p.e, p.imm);
                if (p.g & 4 != 0) not(e);
            }
            e.op(W.i64_and);
            if (c == 0) return e.op(W.i64_eqz);
            e.k64(0);
            return e.op(switch (c) {
                1 => W.i64_ne,
                4, 11 => W.i64_lt_s,
                5, 10 => W.i64_ge_s,
                12 => W.i64_gt_s,
                13 => W.i64_le_s,
                else => unreachable,
            });
        },
        else => unreachable,
    }
}

/// Emit direct stack-based `i32` condition for the inner compare of a `.ccmp` op.
fn emitDirectCcmpInner(e: *Emit, o: Op, mask: u16) void {
    if (mask == 0xffff) return e.k32(1);
    if (mask == 0) return e.k32(0);
    const c = condOf(mask).?;
    const pos = c & 1 == 0;
    const w32 = o.d == 32;
    const sub = o.imm & (1 << 20) != 0;
    const imm5: u64 = (o.imm >> 24) & 31;
    const b_zero = o.c == ops.zr and imm5 == 0;
    if (sub) {
        if (b_zero) {
            if (c >> 1 == 1) return e.k32(@intFromBool(pos));
            if (w32) {
                if (c == 0 or c == 9) {
                    lo32(e, o.b);
                    return e.op(W.i32_eqz);
                }
                lo32(e, o.b);
                e.k32(0);
                return e.op(switch (c) {
                    4 => i32_lt_s,
                    5 => W.i32_ge_s,
                    else => cmp32Op(c),
                });
            }
            if (c == 0 or c == 9) {
                cm.get(e, o.b);
                return e.op(W.i64_eqz);
            }
            cm.get(e, o.b);
            e.k64(0);
            return e.op(switch (c) {
                4 => W.i64_lt_s,
                5 => W.i64_ge_s,
                else => cmp64Op(c),
            });
        }
        if (w32) {
            lo32(e, o.b);
            if (o.c == ops.zr) {
                e.k32(@intCast(imm5));
            } else {
                lo32(e, o.c);
                if (imm5 != 0) {
                    e.k32(@intCast(imm5));
                    e.op(W.i32_add);
                }
            }
            return e.op(cmp32Op(c));
        }
        cm.get(e, o.b);
        if (o.c == ops.zr) {
            e.k64(imm5);
        } else {
            cm.get(e, o.c);
            if (imm5 != 0) {
                e.k64(imm5);
                e.op(W.i64_add);
            }
        }
        return e.op(cmp64Op(c));
    }
    // CCMN with immediate `#imm5` (`o.c == ops.zr`).
    if (b_zero) {
        if (c >> 1 == 1 or c >> 1 == 3 or c >> 1 == 4) return e.k32(@intFromBool(!pos));
        if (w32) {
            lo32(e, o.b);
            if (c == 0) return e.op(W.i32_eqz);
            e.k32(0);
            return e.op(switch (c) {
                1 => W.i32_ne,
                4, 11 => i32_lt_s,
                5, 10 => W.i32_ge_s,
                12 => i32_gt_s,
                13 => i32_le_s,
                else => unreachable,
            });
        }
        cm.get(e, o.b);
        if (c == 0) return e.op(W.i64_eqz);
        e.k64(0);
        return e.op(switch (c) {
            1 => W.i64_ne,
            4, 11 => W.i64_lt_s,
            5, 10 => W.i64_ge_s,
            12 => W.i64_gt_s,
            13 => W.i64_le_s,
            else => unreachable,
        });
    }
    if (w32) {
        lo32(e, o.b);
        e.k32(@bitCast(0 -% @as(u32, @truncate(imm5))));
        return e.op(cmp32Op(c));
    }
    cm.get(e, o.b);
    e.k64(0 -% imm5);
    return e.op(cmp64Op(c));
}

/// Emit a pure branchless `i32` boolean chain for `CMP/TST + CCMP*` directly on
/// the Wasm stack without touching `l_fa`/`l_fb`/`l_fr`/`l_fc`.
fn emitCcmpChainCond(e: *Emit, chain: []const Op, target_mask: u16) void {
    if (chain.len == 1) return emitDirectCmpCond(e, chain[0], target_mask);
    const last = chain[chain.len - 1];
    if (target_mask == 0xffff) return e.k32(1);
    if (target_mask == 0) return e.k32(0);
    const outer_mask: u16 = @truncate(last.imm);
    const def: u4 = @intCast((last.imm >> 16) & 15);
    const def_bit: i32 = @intCast((target_mask >> def) & 1);
    if (outer_mask == 0) return e.k32(def_bit);
    if (outer_mask == 0xffff) return emitDirectCcmpInner(e, last, target_mask);
    if (def_bit == 0) {
        emitCcmpChainCond(e, chain[0 .. chain.len - 1], outer_mask);
        emitDirectCcmpInner(e, last, target_mask);
        e.op(W.i32_and);
    } else {
        emitCcmpChainCond(e, chain[0 .. chain.len - 1], ~outer_mask);
        emitDirectCcmpInner(e, last, target_mask);
        e.op(W.i32_or);
    }
}

/// Push an i32 (0/1) condition for `.csel` at `at`, fusing an immediately
/// preceding flag-only `CMP`/`TST` (or multi-step `CMP/TST + CCMP*` chain)
/// directly onto the stack (including native 32-bit `i32` comparisons for `W`
/// forms and shifted-register operands!).
fn emitCselCond(e: *Emit, at: At, mask: u16) void {
    if (at.k > 0 and isFuseCmpCselK(e, at.k - 1) and at.k <= e.x.member.len) {
        const p = e.x.member[at.k - 1];
        if (p.h == .ccmp) {
            var s: usize = at.k - 1;
            while (s > 0 and isFuseCmpCselK(e, s - 1) and e.x.member[s - 1].h == .ccmp) s -= 1;
            std.debug.assert(s > 0 and isFuseCmpCselK(e, s - 1));
            return emitCcmpChainCond(e, e.x.member[s - 1 .. at.k], mask);
        }
        return emitDirectCmpCond(e, p, mask);
    }
    cond(e, mask);
}

/// The unshifted result v of a logical op is on the stack: R = v << cw in
/// l_fr; `dst` (unless XZR) = v, its low half for a W form.
fn logicFlags(e: *Emit, at: At, cw: u6, dst: u8) void {
    if (dst != ops.zr) {
        e.tee(cm.l_t);
        low32(e, cw != 0);
        cm.set(e, dst);
        e.get(cm.l_t);
    }
    shl(e, cw);
    e.set(l_fr);
    produced(e, at, .logic, null, false, 0);
}

/// Push slot rotated right by n (1..63; W: its low half by 1..31,
/// zero-extended).
fn ror(e: *Emit, slot: u8, n: u8, w: bool) void {
    if (slot == ops.zr) return e.k64(0);
    cm.get(e, slot);
    if (w) {
        e.op(W.i32_wrap);
        e.k32(n);
        e.op(W.i32_rotr);
        e.op(W.i64_ext_u);
    } else {
        e.k64(n);
        e.op(W.i64_rotr);
    }
}

pub fn emit(e: *Emit, o: Op, at: At) void {
    switch (o.h) {
        .nop => {},
        .movi => {
            if (isConstSkip(e, at)) return;
            if (e.pic_pc and o.d != 0) e.emitPc(o.imm) else e.k64(o.imm);
            cm.set(e, o.a);
        },
        .movk => {
            if (isConstSkip(e, at)) return;
            if (at.k > 0 and isConstSkipK(e, at.k - 1) and at.k < e.x.member.len) {
                var head = at.k - 1;
                while (head > 0 and e.x.member[head].h != .movi and isConstSkipK(e, head - 1)) head -= 1;
                if (e.x.member[head].h == .movi and e.x.member[head].a == o.a) {
                    var val = e.x.member[head].imm;
                    for (head + 1 .. at.k + 1) |idx| {
                        const mk = e.x.member[idx];
                        const pc_val = (@as(u64, mk.e) | (@as(u64, mk.f) << 8)) << @intCast(mk.d);
                        val = (val & mk.imm) | pc_val;
                    }
                    e.k64(val);
                    cm.set(e, o.a);
                    return;
                }
            }
            cm.get(e, o.a);
            e.k64(o.imm);
            e.op(W.i64_and);
            e.k64((@as(u64, o.e) | (@as(u64, o.f) << 8)) << @intCast(o.d));
            e.op(W.i64_or);
            cm.set(e, o.a);
        },
        .mov => {
            cm.get(e, o.b);
            if (o.imm == 0xffff_ffff) {
                low32(e, true);
            } else if (o.imm != ones) {
                e.k64(o.imm);
                e.op(W.i64_and);
            }
            cm.set(e, o.a);
        },
        .add_i => {
            if (at.k > 0 and isConstSkipK(e, at.k - 1) and at.k < e.x.member.len) {
                const prev = e.x.member[at.k - 1];
                if (prev.h == .movi and prev.a == o.b) {
                    if (e.pic_pc and prev.d != 0 and o.d == 0) {
                        e.emitPc(prev.imm +% o.imm);
                        cm.set(e, o.a);
                        return;
                    }
                    var val = prev.imm +% o.imm;
                    if (o.d == 32) val &= 0xffff_ffff else if (o.d != 0) val &= ones >> @intCast(o.d);
                    e.k64(val);
                    cm.set(e, o.a);
                    return;
                }
            }
            if (o.imm == 0 and o.d == 0 and o.a == o.b) return;
            cm.get(e, o.b);
            if (o.imm != 0) {
                e.k64(o.imm);
                e.op(W.i64_add);
            }
            if (o.d == 32) {
                low32(e, true);
            } else if (o.d != 0) {
                e.k64(ones >> @intCast(o.d));
                e.op(W.i64_and);
            }
            cm.set(e, o.a);
        },
        .adds_i => {
            // flags of (b << d) + imm + e; a = result >> d (f: Rd is not XZR)
            if (isFuseCmpCsel(e, at)) return;
            const cw: u6 = @intCast(o.d);
            if (isDead(e, at)) {
                if (o.f == 0) return;
                // imm + e is + B or - B, shifted: its low half is 0 for W
                cm.get(e, o.b);
                e.k64((o.imm +% o.e) >> cw);
                e.op(W.i64_add);
                low32(e, cw != 0);
                cm.set(e, o.a);
                return;
            }
            const sub = o.e != 0;
            const bk: u64 = if (sub) ~o.imm else o.imm;
            const dst: u8 = if (o.f != 0) o.a else ops.zr;
            // 64-bit carry-only ADDS/SUBS #imm with wide_mul: emit single add128/sub128
            // and feed C directly into l_fc (Kind.carry) for the next ADC(S)/SBC(S)!
            if (e.wide_mul and cw == 0 and isCarryOnly(e, at)) {
                if (bk == 0) {
                    if (dst != ops.zr) {
                        cm.get(e, o.b);
                        cm.set(e, dst);
                    }
                    e.k64(if (sub) 1 else 0);
                    e.set(l_fc);
                } else {
                    cm.get(e, o.b);
                    e.k64(if (sub) 1 else 0);
                    e.k64(bk);
                    e.k64(0);
                    if (sub) emitSub128(e) else emitAdd128(e);
                    e.set(l_fc);
                    if (dst != ops.zr) cm.set(e, dst) else e.op(W.drop);
                }
                produced(e, at, .carry, null, false, 0);
                return;
            }
            cm.get(e, o.b);
            shl(e, cw);
            addsFlags(e, at, sub, bk, cw, dst, false, 0);
        },
        .logic_i => {
            const wmask = if (o.d != 0) ones >> @intCast(o.d) else ones;
            const op_kind = o.e & 3;
            if (op_kind == 1) {
                const eff = o.imm & wmask;
                if (eff == 0) {
                    e.k64(0);
                    return cm.set(e, o.a);
                }
                cm.get(e, o.b);
                if (eff != ones) {
                    e.k64(eff);
                    e.op(W.i64_and);
                }
                return cm.set(e, o.a);
            }
            if (op_kind == 3 and (o.imm & wmask) == wmask) {
                e.k64(wmask);
                return cm.set(e, o.a);
            }
            cm.get(e, o.b);
            if (o.imm != 0) {
                e.k64(o.imm);
                e.op(logicOp(o.e));
            }
            if (o.d != 0) {
                e.k64(wmask);
                e.op(W.i64_and);
            }
            cm.set(e, o.a);
        },
        .ands_i => {
            // N, Z of b & imm (at d = 0 or 32); a = b & imm (f)
            if (isFuseCmpCsel(e, at)) return;
            const dst: u8 = if (o.f != 0) o.a else ops.zr;
            const dead = isDead(e, at);
            if (dead and dst == ops.zr) return;
            cm.get(e, o.b);
            e.k64(o.imm);
            e.op(W.i64_and);
            if (dead) return cm.set(e, dst);
            logicFlags(e, at, @intCast(o.d), dst);
        },
        .addsub_r, .add_rr => {
            // g: bit 0 SUB, bit 3 W
            const sub = o.g & 1 != 0;
            if (!sub and o.b == ops.zr) {
                if (o.h == .add_rr) cm.get(e, o.c) else op2(e, o.c, o.d, o.e, o.imm);
            } else {
                cm.get(e, o.b);
                if (o.h == .add_rr) cm.get(e, o.c) else op2(e, o.c, o.d, o.e, o.imm);
                e.op(if (sub) W.i64_sub else W.i64_add);
            }
            low32(e, o.g & 8 != 0);
            cm.set(e, o.a);
        },
        .addsubs_r, .adds_rr => {
            // g: bit 0 SUB, bit 1 write a, bit 3 W
            if (isFuseCmpCsel(e, at)) return;
            const g = o.g;
            const cw: u6 = if (g & 8 != 0) 32 else 0;
            const sub = g & 1 != 0;
            const dst: u8 = if (g & 2 != 0) o.a else ops.zr;
            if (isDead(e, at)) {
                if (dst == ops.zr) return;
                cm.get(e, o.b);
                if (o.c != ops.zr) {
                    if (o.h == .adds_rr) cm.get(e, o.c) else op2(e, o.c, o.d, o.e, o.imm);
                    e.op(if (sub) W.i64_sub else W.i64_add);
                }
                low32(e, cw != 0);
                cm.set(e, dst);
                return;
            }
            // 64-bit carry-only ADDS/SUBS with wide_mul: emit single add128/sub128
            // feeding C directly into l_fc (Kind.carry) for the next ADC(S)/SBC(S)!
            if (e.wide_mul and cw == 0 and isCarryOnly(e, at)) {
                if (o.c == ops.zr) {
                    if (dst != ops.zr) {
                        cm.get(e, o.b);
                        cm.set(e, dst);
                    }
                    e.k64(if (sub) 1 else 0);
                    e.set(l_fc);
                } else {
                    cm.get(e, o.b);
                    e.k64(if (sub) 1 else 0);
                    if (o.h == .adds_rr) cm.get(e, o.c) else op2(e, o.c, o.d, o.e, o.imm);
                    e.k64(0);
                    if (sub) emitSub128(e) else emitAdd128(e);
                    e.set(l_fc);
                    if (dst != ops.zr) cm.set(e, dst) else e.op(W.drop);
                }
                produced(e, at, .carry, null, false, 0);
                return;
            }
            cm.get(e, o.b);
            shl(e, cw);
            if (o.c == ops.zr) return addsFlags(e, at, sub, 0, cw, dst, false, 0);
            if (o.h == .adds_rr) cm.get(e, o.c) else op2(e, o.c, o.d, o.e, o.imm);
            shl(e, cw);
            addsFlags(e, at, sub, null, cw, dst, false, 0);
        },
        .logic_r, .logic_ror => {
            // g: bits 0..1 the operation, bit 2 invert operand 2, bit 3 W
            const g = o.g;
            const w = g & 8 != 0;
            const lop = g & 3;
            if (o.b == ops.zr) {
                if (lop == 1) {
                    e.k64(0);
                    return cm.set(e, o.a);
                }
                // MVN / MOV shifted-register alias (`ORN`/`ORR`/`EOR` with XZR): skip `0 op`.
                if (o.h == .logic_r) op2(e, o.c, o.d, o.e, o.imm) else ror(e, o.c, o.d, w);
                if (g & 4 != 0) not(e);
                low32(e, w);
                return cm.set(e, o.a);
            }
            cm.get(e, o.b);
            if (o.h == .logic_r) op2(e, o.c, o.d, o.e, o.imm) else ror(e, o.c, o.d, w);
            if (g & 4 != 0) not(e);
            e.op(logicOp(g));
            low32(e, w);
            cm.set(e, o.a);
        },
        .ands_r => {
            // g: bit 1 write a, bit 2 invert operand 2, bit 3 W
            if (isFuseCmpCsel(e, at)) return;
            const g = o.g;
            const w = g & 8 != 0;
            const dst: u8 = if (g & 2 != 0) o.a else ops.zr;
            const dead = isDead(e, at);
            if (dead and dst == ops.zr) return;
            cm.get(e, o.b);
            op2(e, o.c, o.d, o.e, o.imm);
            if (g & 4 != 0) not(e);
            e.op(W.i64_and);
            if (dead) {
                low32(e, w);
                return cm.set(e, dst);
            }
            logicFlags(e, at, if (w) 32 else 0, dst);
        },
        .csel => {
            // a = cond ? b : (c ^ inv) + inc; imm: 0..15 mask, 16 inc, 17 inv, 18 W
            if (o.a == ops.zr) return;
            const mask: u16 = @truncate(o.imm);
            const inc = o.imm & (1 << 16) != 0;
            const inv = o.imm & (1 << 17) != 0;
            const w = o.imm & (1 << 18) != 0;
            // Constant-condition (including statically-known lazy flags) or identical-arm fast paths.
            const kc = constCondAt(e, at, mask);
            if (kc == true or (!inc and !inv and o.b == o.c)) {
                cm.get(e, o.b);
                low32(e, w);
                return cm.set(e, o.a);
            }
            if (kc == false) {
                if (o.c == ops.zr) {
                    const fv: u64 = (if (inv) ones else @as(u64, 0)) +% @intFromBool(inc);
                    e.k64(if (w) fv & 0xffff_ffff else fv);
                } else if (w) {
                    if (inv and inc) {
                        e.k32(0);
                        lo32(e, o.c);
                        e.op(W.i32_sub);
                    } else {
                        lo32(e, o.c);
                        if (inv) {
                            e.k32(-1);
                            e.op(W.i32_xor);
                        }
                        if (inc) {
                            e.k32(1);
                            e.op(W.i32_add);
                        }
                    }
                    e.op(W.i64_ext_u);
                } else {
                    if (inv and inc) {
                        e.k64(0);
                        cm.get(e, o.c);
                        e.op(W.i64_sub);
                    } else {
                        cm.get(e, o.c);
                        if (inv) not(e);
                        if (inc) {
                            e.k64(1);
                            e.op(W.i64_add);
                        }
                    }
                }
                return cm.set(e, o.a);
            }
            // CSET (`CSINC Rd, RZR, RZR, !cond`) and CINC (`CSINC Rd, Rn, Rn, !cond`):
            // emit direct compare/flag condition + extend without `select`!
            if (inc and !inv and o.b == o.c) {
                const inv_mask: u16 = ~mask;
                if (o.b == ops.zr) {
                    emitCselCond(e, at, inv_mask);
                    e.op(W.i64_ext_u);
                    return cm.set(e, o.a);
                }
                if (w) {
                    lo32(e, o.b);
                    emitCselCond(e, at, inv_mask);
                    e.op(W.i32_add);
                    e.op(W.i64_ext_u);
                } else {
                    cm.get(e, o.b);
                    emitCselCond(e, at, inv_mask);
                    e.op(W.i64_ext_u);
                    e.op(W.i64_add);
                }
                return cm.set(e, o.a);
            }
            // CSETM (`CSINV Rd, RZR, RZR, !cond`): `0 - cond(~mask)` (no select, no -1 constant!).
            if (inv and !inc and o.b == ops.zr and o.c == ops.zr) {
                const inv_mask: u16 = ~mask;
                if (w) {
                    e.k32(0);
                    emitCselCond(e, at, inv_mask);
                    e.op(W.i32_sub);
                    e.op(W.i64_ext_u);
                } else {
                    e.k64(0);
                    emitCselCond(e, at, inv_mask);
                    e.op(W.i64_ext_u);
                    e.op(W.i64_sub);
                }
                return cm.set(e, o.a);
            }
            // Native 32-bit `CSEL`/`CSINC`/`CSINV`/`CSNEG` W-mode!
            if (w) {
                const fv32: u32 = @truncate((if (inv) ones else @as(u64, 0)) +% @intFromBool(inc));
                if (o.c == ops.zr) {
                    if (o.b == ops.zr and fv32 == 0) {
                        e.k64(0);
                        return cm.set(e, o.a);
                    }
                    lo32(e, o.b);
                    e.k32(@bitCast(fv32));
                } else {
                    lo32(e, o.b);
                    if (inv and inc) {
                        e.k32(0);
                        lo32(e, o.c);
                        e.op(W.i32_sub);
                    } else {
                        lo32(e, o.c);
                        if (inv) {
                            e.k32(-1);
                            e.op(W.i32_xor);
                        }
                        if (inc) {
                            e.k32(1);
                            e.op(W.i32_add);
                        }
                    }
                }
                emitCselCond(e, at, mask);
                e.op(W.select);
                e.op(W.i64_ext_u);
                return cm.set(e, o.a);
            }
            if (o.c == ops.zr) {
                const fv: u64 = (if (inv) ones else @as(u64, 0)) +% @intFromBool(inc);
                if (o.b == ops.zr and fv == 0) {
                    e.k64(0);
                    return cm.set(e, o.a);
                }
                cm.get(e, o.b);
                e.k64(fv);
                emitCselCond(e, at, mask);
                e.op(W.select);
                return cm.set(e, o.a);
            }
            cm.get(e, o.b);
            if (inv and inc) {
                // CSNEG: (~c) + 1 == 0 - c (saves 2 Wasm ops!)
                e.k64(0);
                cm.get(e, o.c);
                e.op(W.i64_sub);
            } else {
                cm.get(e, o.c);
                if (inv) not(e);
                if (inc) {
                    e.k64(1);
                    e.op(W.i64_add);
                }
            }
            emitCselCond(e, at, mask);
            e.op(W.select);
            cm.set(e, o.a);
        },
        .ccmp => {
            // if cond: flags of (b << d) - ((c + imm5) << d) (or +), else the
            // default; imm: 0..15 mask, 16..19 default, 20 SUB, 24..28 imm5
            if (isDead(e, at) or isFuseCmpCsel(e, at)) return;
            const cw: u6 = @intCast(o.d);
            const sub = o.imm & (1 << 20) != 0;
            const imm5 = (o.imm >> 24) & 31;
            const def: u4 = @intCast((o.imm >> 16) & 15);
            // The condition first: it reads the state this op replaces.
            cond(e, @truncate(o.imm));
            e.op(W.i64_ext_u);
            e.set(l_fc);
            cm.get(e, o.b);
            shl(e, cw);
            if (o.c == ops.zr) return addsFlags(e, at, sub, imm5 << cw, cw, ops.zr, true, def);
            cm.get(e, o.c);
            if (imm5 != 0) {
                e.k64(imm5);
                e.op(W.i64_add);
            }
            shl(e, cw);
            addsFlags(e, at, sub, null, cw, ops.zr, true, def);
        },
        .adc => adc(e, o, at),
        else => unreachable,
    }
}

/// Push carry-in `C` (`!invert`) or borrow-in `1 - C` (`invert`) as an i64 in {0, 1}.
fn pushCarryIn64(e: *Emit, invert: bool) void {
    const x = &e.x.alu;
    if (!x.ccmp) {
        if (x.kind == .carry) {
            e.get(l_fc);
            if (invert) {
                e.k64(1);
                e.op(W.i64_xor);
            }
            return;
        }
        if (x.kind == .exact) {
            if (invert) {
                // bin = ((l_nzcv & (1 << 29)) == 0) ? 1 : 0 (5 ops)
                e.get(cm.l_nzcv);
                e.k64(1 << 29);
                e.op(W.i64_and);
                e.op(W.i64_eqz);
                e.op(W.i64_ext_u);
            } else {
                // cin = (l_nzcv >> 29) & 1 (5 ops; compiles to ubfx x, x, #29, #1)
                e.get(cm.l_nzcv);
                e.k64(29);
                e.op(W.i64_shr_u);
                e.k64(1);
                e.op(W.i64_and);
            }
            return;
        }
    }
    cond(e, cond_masks[if (invert) 3 else 2]);
    e.op(W.i64_ext_u);
}

/// Push zero-extended low 32 bits of `slot` as an i64 (`0` for XZR).
fn pushU32(e: *Emit, slot: u8) void {
    if (slot == ops.zr) return e.k64(0);
    cm.get(e, slot);
    e.op(W.i32_wrap);
    e.op(W.i64_ext_u);
}

/// Push zero-extended bitwise NOT of low 32 bits of `slot` as an i64 (`0xffffffff` for XZR).
fn pushNotU32(e: *Emit, slot: u8) void {
    if (slot == ops.zr) return e.k64(0xffff_ffff);
    cm.get(e, slot);
    e.op(W.i32_wrap);
    e.k32(-1);
    e.op(W.i32_xor);
    e.op(W.i64_ext_u);
}

/// OR the signed overflow bit `V << 28` (i32) onto the top of the stack for
/// 64-bit `ADC(S)` / `SBC(S)` with original source slots `rb`, `rc` and
/// result in `t_r`. Uses the bitwise identity `(a ^ r) & ((~b) ^ r) == (a ^ b) & (a ^ r)`
/// for subtraction so `~b` is never needed.
fn emitAdcOverflow64(e: *Emit, sub: bool, rb: u8, rc: u8, t_r: u32) void {
    if (sub) {
        if (rb == rc) return; // a - a - bin in {0, -1} never overflows
        if (rb == ops.zr) {
            cm.get(e, rc);
        } else if (rc == ops.zr) {
            cm.get(e, rb);
        } else {
            cm.get(e, rb);
            cm.get(e, rc);
            e.op(W.i64_xor);
        }
        if (rb == ops.zr) {
            e.get(t_r);
        } else {
            cm.get(e, rb);
            e.get(t_r);
            e.op(W.i64_xor);
        }
        e.op(W.i64_and);
    } else {
        if (rb == ops.zr and rc == ops.zr) return; // 0 + 0 + cin in {0, 1} never overflows
        if (rb == rc) {
            cm.get(e, rb);
            e.get(t_r);
            e.op(W.i64_xor);
        } else {
            if (rb == ops.zr) {
                e.get(t_r);
            } else {
                cm.get(e, rb);
                e.get(t_r);
                e.op(W.i64_xor);
            }
            if (rc == ops.zr) {
                e.get(t_r);
            } else {
                cm.get(e, rc);
                e.get(t_r);
                e.op(W.i64_xor);
            }
            e.op(W.i64_and);
        }
    }
    e.k64(0);
    e.op(W.i64_lt_s);
    e.k32(28);
    e.op(W.i32_shl);
    e.op(W.i32_or);
}

/// OR the signed overflow bit `V << 28` (i32) onto the top of the stack for
/// 32-bit `ADC(S) W` / `SBC(S) W` with original source slots `rb`, `rc` and
/// `sum64` in `t_r`.
fn emitAdcOverflow32(e: *Emit, sub: bool, rb: u8, rc: u8, t_r: u32) void {
    if (sub) {
        if (rb == rc) return;
        if (rb == ops.zr) {
            cm.get(e, rc);
            e.op(W.i32_wrap);
        } else if (rc == ops.zr) {
            cm.get(e, rb);
            e.op(W.i32_wrap);
        } else {
            cm.get(e, rb);
            e.op(W.i32_wrap);
            cm.get(e, rc);
            e.op(W.i32_wrap);
            e.op(W.i32_xor);
        }
        if (rb == ops.zr) {
            e.get(t_r);
            e.op(W.i32_wrap);
        } else {
            cm.get(e, rb);
            e.op(W.i32_wrap);
            e.get(t_r);
            e.op(W.i32_wrap);
            e.op(W.i32_xor);
        }
        e.op(W.i32_and);
    } else {
        if (rb == ops.zr and rc == ops.zr) return;
        if (rb == rc) {
            cm.get(e, rb);
            e.op(W.i32_wrap);
            e.get(t_r);
            e.op(W.i32_wrap);
            e.op(W.i32_xor);
        } else {
            if (rb == ops.zr) {
                e.get(t_r);
                e.op(W.i32_wrap);
            } else {
                cm.get(e, rb);
                e.op(W.i32_wrap);
                e.get(t_r);
                e.op(W.i32_wrap);
                e.op(W.i32_xor);
            }
            if (rc == ops.zr) {
                e.get(t_r);
                e.op(W.i32_wrap);
            } else {
                cm.get(e, rc);
                e.op(W.i32_wrap);
                e.get(t_r);
                e.op(W.i32_wrap);
                e.op(W.i32_xor);
            }
            e.op(W.i32_and);
        }
    }
    e.k32(0);
    e.op(i32_lt_s);
    e.k32(28);
    e.op(W.i32_shl);
    e.op(W.i32_or);
}

/// ADC, ADCS, SBC, SBCS: b + (c ^ -sub) + C; g: bit 0 SUB, bit 1 set
/// flags, bit 2 write a, bit 3 W.
///
/// With `e.wide_mul` (WebAssembly `wide-arithmetic`: `i64.add128` 0xfc 0x13
/// and `i64.sub128` 0xfc 0x14), 64-bit ADCS/SBCS compute `(result, cout)`
/// natively with zero unsigned compares — and when `isCarryOnly(e, at)` holds
/// (interior ops of multi-precision bignum add/sub chains), N/Z/V packing is
/// omitted completely (16 Wasm ops, 0 scratch locals).
/// 32-bit ADCS W / SBCS W compute the exact 33-bit unsigned sum in i64 so
/// bit 32 is the exact carry out without any unsigned compares.
fn adc(e: *Emit, o: Op, at: At) void {
    const g = o.g;
    const sub = g & 1 != 0;
    const w = g & 8 != 0;
    const flags = g & 2 != 0 and !isDead(e, at);
    const write = g & 4 != 0;
    if (!flags and !write) return;

    // Non-flag-setting ADC/SBC (or dead-flag ADCS/SBCS): zero scratch locals.
    if (!flags) {
        if (sub) {
            // a + ~b + C == a - b - (1 - C)
            cm.get(e, o.b);
            if (o.c != ops.zr) {
                cm.get(e, o.c);
                e.op(W.i64_sub);
            }
            pushCarryIn64(e, true);
            e.op(W.i64_sub);
        } else if (o.b == ops.zr and o.c == ops.zr) {
            pushCarryIn64(e, false);
            cm.set(e, o.a);
            return;
        } else {
            if (o.b == ops.zr) {
                cm.get(e, o.c);
            } else if (o.c == ops.zr) {
                cm.get(e, o.b);
            } else {
                cm.get(e, o.b);
                cm.get(e, o.c);
                e.op(W.i64_add);
            }
            pushCarryIn64(e, false);
            e.op(W.i64_add);
        }
        low32(e, w);
        cm.set(e, o.a);
        return;
    }

    const carry_only = isCarryOnly(e, at);

    // 32-bit ADCS W / SBCS W: exact 33-bit unsigned sum in i64 (bit 32 = C).
    if (w) {
        const t_r = cm.l_t;
        if (!sub and o.b == ops.zr and o.c == ops.zr) {
            pushCarryIn64(e, false);
        } else if (!sub and o.b == ops.zr) {
            pushU32(e, o.c);
            pushCarryIn64(e, false);
            e.op(W.i64_add);
        } else if (!sub and o.c == ops.zr) {
            pushU32(e, o.b);
            pushCarryIn64(e, false);
            e.op(W.i64_add);
        } else {
            pushU32(e, o.b);
            if (sub) pushNotU32(e, o.c) else pushU32(e, o.c);
            e.op(W.i64_add);
            pushCarryIn64(e, false);
            e.op(W.i64_add);
        }
        if (carry_only) {
            if (write) e.tee(t_r);
            e.k64(32);
            e.op(W.i64_shr_u);
            e.set(l_fc);
            produced(e, at, .carry, null, false, 0);
            if (write) {
                e.get(t_r);
                low32(e, true);
                cm.set(e, o.a);
            }
            return;
        }
        e.tee(t_r);
        // N (bit 31): r32 & 0x8000_0000
        e.op(W.i32_wrap);
        e.k32(@bitCast(@as(u32, 0x8000_0000)));
        e.op(W.i32_and);
        // Z (bit 30)
        e.get(t_r);
        e.op(W.i32_wrap);
        e.op(W.i32_eqz);
        e.k32(30);
        e.op(W.i32_shl);
        e.op(W.i32_or);
        // C (bit 29) = (sum64 >> 32) << 29
        e.get(t_r);
        e.k64(32);
        e.op(W.i64_shr_u);
        e.op(W.i32_wrap);
        e.k32(29);
        e.op(W.i32_shl);
        e.op(W.i32_or);
        // V (bit 28)
        emitAdcOverflow32(e, sub, o.b, o.c, t_r);
        e.op(W.i64_ext_u);
        e.set(cm.l_nzcv);
        produced(e, at, .exact, null, false, 0);
        if (write) {
            e.get(t_r);
            low32(e, true);
            cm.set(e, o.a);
        }
        return;
    }

    // 64-bit ADCS Rd, Rn, Rn (doubling + carry in: a + a + cin = (a << 1) | cin,
    // cout = a >>u 63). Completely breaks the serial carry dependency chain across
    // multi-limb bignum left-shift loops (works both with and without wide_mul!).
    if (!sub and o.b == o.c and o.b != ops.zr) {
        if (carry_only) {
            if (write and o.a == o.b) {
                cm.get(e, o.b);
                e.tee(cm.l_t);
                e.k64(1);
                e.op(W.i64_shl);
                pushCarryIn64(e, false);
                e.op(W.i64_or);
                cm.set(e, o.a);
                e.get(cm.l_t);
            } else {
                if (write) {
                    cm.get(e, o.b);
                    e.k64(1);
                    e.op(W.i64_shl);
                    pushCarryIn64(e, false);
                    e.op(W.i64_or);
                    cm.set(e, o.a);
                }
                cm.get(e, o.b);
            }
            e.k64(63);
            e.op(W.i64_shr_u);
            e.set(l_fc);
            produced(e, at, .carry, null, false, 0);
            return;
        }
        const t_r = cm.l_t;
        cm.get(e, o.b);
        e.k64(1);
        e.op(W.i64_shl);
        pushCarryIn64(e, false);
        e.op(W.i64_or);
        e.tee(t_r);
        // N (bit 31)
        e.k64(0);
        e.op(W.i64_lt_s);
        e.k32(31);
        e.op(W.i32_shl);
        // Z (bit 30)
        e.get(t_r);
        e.op(W.i64_eqz);
        e.k32(30);
        e.op(W.i32_shl);
        e.op(W.i32_or);
        // C (bit 29) = (a >>u 63) << 29
        cm.get(e, o.b);
        e.k64(63);
        e.op(W.i64_shr_u);
        e.op(W.i32_wrap);
        e.k32(29);
        e.op(W.i32_shl);
        e.op(W.i32_or);
        // V (bit 28) = ((a ^ r) <s 0) << 28
        emitAdcOverflow64(e, false, o.b, o.c, t_r);
        e.op(W.i64_ext_u);
        e.set(cm.l_nzcv);
        produced(e, at, .exact, null, false, 0);
        if (write) {
            e.get(t_r);
            cm.set(e, o.a);
        }
        return;
    }

    // 64-bit ADCS / SBCS with native Wasm wide-arithmetic (i64.add128 / i64.sub128).
    if (e.wide_mul) {
        if (!sub) {
            if (o.b == ops.zr and o.c == ops.zr) {
                // 0 + 0 + cin -> r = cin, cout = 0
                pushCarryIn64(e, false);
                e.k64(0);
            } else if (o.c == ops.zr) {
                cm.get(e, o.b);
                e.k64(0);
                pushCarryIn64(e, false);
                e.k64(0);
                emitAdd128(e);
            } else if (o.b == ops.zr) {
                cm.get(e, o.c);
                e.k64(0);
                pushCarryIn64(e, false);
                e.k64(0);
                emitAdd128(e);
            } else {
                cm.get(e, o.b);
                e.k64(0);
                cm.get(e, o.c);
                e.k64(0);
                emitAdd128(e);
                pushCarryIn64(e, false);
                e.k64(0);
                emitAdd128(e);
            }
        } else {
            // 2^64 + a - b - (1 - C) in [0, 2^65 - 1]:
            // low half = exact 64-bit difference, high half = exact AArch64 C in {0, 1}.
            if (o.c == ops.zr) {
                cm.get(e, o.b);
                e.k64(1);
                pushCarryIn64(e, true);
                e.k64(0);
                emitSub128(e);
            } else {
                cm.get(e, o.b);
                e.k64(1);
                cm.get(e, o.c);
                e.k64(0);
                emitSub128(e);
                pushCarryIn64(e, true);
                e.k64(0);
                emitSub128(e);
            }
        }
        // Stack: [r: i64, cout: i64 (0 or 1)]
        if (carry_only) {
            e.set(l_fc);
            if (write) cm.set(e, o.a) else e.op(W.drop);
            produced(e, at, .carry, null, false, 0);
            return;
        }
        const t_c = cm.l_t;
        const t_r = cm.l_t + 1;
        e.set(t_c);
        e.tee(t_r);
        // N (bit 31)
        e.k64(0);
        e.op(W.i64_lt_s);
        e.k32(31);
        e.op(W.i32_shl);
        // Z (bit 30)
        e.get(t_r);
        e.op(W.i64_eqz);
        e.k32(30);
        e.op(W.i32_shl);
        e.op(W.i32_or);
        // C (bit 29) = cout << 29
        e.get(t_c);
        e.op(W.i32_wrap);
        e.k32(29);
        e.op(W.i32_shl);
        e.op(W.i32_or);
        // V (bit 28)
        emitAdcOverflow64(e, sub, o.b, o.c, t_r);
        e.op(W.i64_ext_u);
        e.set(cm.l_nzcv);
        produced(e, at, .exact, null, false, 0);
        if (write) {
            e.get(t_r);
            cm.set(e, o.a);
        }
        return;
    }

    // 64-bit ADCS / SBCS fallback without wide-arithmetic.
    const t_cin = cm.l_t;
    const t_a = cm.l_t + 1;
    const t_s = cm.l_t + 2;
    const t_r = cm.l_t + 3;
    pushCarryIn64(e, false);
    e.set(t_cin);
    cm.get(e, o.b);
    e.tee(t_a);
    cm.get(e, o.c);
    if (sub) not(e);
    e.op(W.i64_add);
    e.tee(t_s);
    e.get(t_cin);
    e.op(W.i64_add);
    e.set(t_r);
    if (carry_only) {
        e.get(t_s);
        e.get(t_a);
        e.op(W.i64_lt_u);
        e.get(t_r);
        e.get(t_s);
        e.op(W.i64_lt_u);
        e.op(W.i32_or);
        e.op(W.i64_ext_u);
        e.set(l_fc);
        produced(e, at, .carry, null, false, 0);
        if (write) {
            e.get(t_r);
            cm.set(e, o.a);
        }
        return;
    }
    // Pack N, Z, C, V in native i32 with a single trailing i64.extend_i32_u.
    // N (bit 31)
    e.get(t_r);
    e.k64(0);
    e.op(W.i64_lt_s);
    e.k32(31);
    e.op(W.i32_shl);
    // Z (bit 30)
    e.get(t_r);
    e.op(W.i64_eqz);
    e.k32(30);
    e.op(W.i32_shl);
    e.op(W.i32_or);
    // C (bit 29) = (s < a) | (r < s)
    e.get(t_s);
    e.get(t_a);
    e.op(W.i64_lt_u);
    e.get(t_r);
    e.get(t_s);
    e.op(W.i64_lt_u);
    e.op(W.i32_or);
    e.k32(29);
    e.op(W.i32_shl);
    e.op(W.i32_or);
    // V (bit 28)
    emitAdcOverflow64(e, sub, o.b, o.c, t_r);
    e.op(W.i64_ext_u);
    e.set(cm.l_nzcv);
    produced(e, at, .exact, null, false, 0);
    if (write) {
        e.get(t_r);
        cm.set(e, o.a);
    }
}

// ---- `.rodata` compile-time constant folding --------------------------------------
//
// Tracks compile-time constant GPR values (`ADRP`, `ADR`, `MOVZ/MOVN/MOVK`,
// `ADD #imm`, `MOV`, and previously-folded `.rodata` loads!) within a member
// compiled under `e.ro_sealed` (`CAP_RO_ZERO_SMC`):
//  - Any scalar integer load (`ldr8_i`, `ldr16_i`, `ldr32_i`, `ldr64_i`,
//    including `LDR literal` where `b == XZR`) or scalar/vector FP/SIMD load
//    (`ldr_v` S/D, `ldr_q_i`) reading from a provably immutable RO page
//    (`pte_v|pte_r|pte_u|pte_a`, `pte_w == 0`, `!physEverWritable(host_page)`)
//    folds straight into `i64.const` / `f32.const` / `f64.const` / `v128.const`
//    (0 `memory 1` load, 0 `hw_perm` check!).
//  - If the target physical page is one of this module's OWN RO-sealed code
//    pages (`same_page`), ZERO runtime guard is needed: existing
//    `CAP_RO_ZERO_SMC` `upgradeRoToSmcRange` / `upgradeRoToSmcPfn` / `flushAll`
//    hooks already evict this module on any `mprotect`/`munmap`/alias write.
//  - If the target page is a separate RO page (e.g. ELF `.rodata`, `r--`), a
//    compact once-per-page member-entry guard (hoisted into `loopPreheader` on
//    self-loops!) checks `tlb_r[dtlbIdx(vpn)] == {vpn, expected_add}` (1
//    `v128.load` with SIMD) AND `phys_ever_writable[pfn] == 0` (1 `i32.load8_u`)
//    and hands back op 0 on any `mprotect(RW|PROT_NONE)` / `munmap` / remap /
//    dual-alias write — 100% RO-page SMC-exact without modifying `kwemu.zig`.

const ro_pte_v: u64 = 1 << 0;
const ro_pte_r: u64 = 1 << 1;
const ro_pte_w: u64 = 1 << 2;
const ro_pte_x: u64 = 1 << 3;
const ro_pte_u: u64 = 1 << 4;
const ro_pte_a: u64 = 1 << 6;
const ro_ppn_mask: u64 = (1 << 44) - 1;

const CpuPriv = @FieldType(kwemu.Cpu, "priv");
const phys_ew_off: u64 = if (jc.enabled) jc.priv_off + @offsetOf(CpuPriv, "phys_ever_writable") else 0;

pub const RoGuard = struct {
    vpn: u64 = 0,
    expected_add: u64 = 0,
    dtlb_idx: u16 = 0,
    pfn_byte: u32 = 0,
    pfn_bit: u3 = 0,
};

pub const RoIFold = struct {
    k: u8 = 0,
    dst: u8 = 0,
    val: u64 = 0,
};

pub const RoVKind = enum(u8) { s32, d64, q128 };

pub const RoVFold = struct {
    k: u8 = 0,
    kind: RoVKind = .d64,
    lo: u64 = 0,
    hi: u64 = 0,
};

pub const RoPlan = struct {
    n_guards: u8 = 0,
    n_ifolds: u8 = 0,
    n_vfolds: u8 = 0,
    guards_emitted: bool = false,
    ifold_mask: u64 = 0,
    vfold_mask: u64 = 0,
    guards: [4]RoGuard = undefined,
    ifolds: [8]RoIFold = undefined,
    vfolds: [8]RoVFold = undefined,

    pub fn initInPlace(self: *RoPlan) void {
        self.n_guards = 0;
        self.n_ifolds = 0;
        self.n_vfolds = 0;
        self.guards_emitted = false;
        self.ifold_mask = 0;
        self.vfold_mask = 0;
    }
};

/// Pure read-only page-table walk: returns `host_page` iff `va` maps to a
/// user-readable, accessed, non-writable page whose physical frame has never
/// had a writable mapping (`phys_ever_writable == 0`). Zero side effects.
fn probeImmutableRoPage(cpu: *const kwemu.Cpu, va: u64) ?u64 {
    if (!jc.enabled) return null;
    if (va >> 48 != 0) return null;
    var table = cpu.pgd;
    var level: u6 = 3;
    const pte: u64 = while (true) : (level -= 1) {
        const idx = (va >> (12 + 9 * level)) & 511;
        const entry = kwemu.Cpu.hostRead(u64, cpu.phys_base +% table +% idx * 8);
        if (entry & ro_pte_v == 0) return null;
        if (entry & (ro_pte_r | ro_pte_w | ro_pte_x) != 0) {
            if (level != 0) return null;
            break entry;
        }
        if (level == 0) return null;
        table = ((entry >> 10) & ro_ppn_mask) << 12;
    };
    const need = ro_pte_v | ro_pte_u | ro_pte_r | ro_pte_a;
    if (pte & need != need) return null;
    if (pte & ro_pte_w != 0) return null;
    const host_page = cpu.phys_base +% (((pte >> 10) & ro_ppn_mask) << 12);
    const pfn = host_page >> 12;
    const max_pages: u64 = @as(u64, cpu.priv.phys_ever_writable.len) * 64;
    if (pfn >= max_pages) return null;
    if ((cpu.priv.phys_ever_writable[@intCast(pfn >> 6)] & (@as(u64, 1) << @intCast(pfn & 63))) != 0) return null;
    return host_page;
}

fn isModuleSealedPage(e: *const Emit, b: *const kwemu.Block, vpn: u64, host_page: u64) bool {
    if ((b.pc >> 12) == vpn and (b.host & ~@as(u64, 4095)) == host_page) return true;
    if (e.rg) |rg| {
        for (0..rg.n) |m| {
            const mb = rg.block(m);
            if ((mb.pc >> 12) == vpn and (mb.host & ~@as(u64, 4095)) == host_page) return true;
        }
    }
    return false;
}

fn evalIntLoad(o: Op, host_addr: u64) u64 {
    const raw: u64 = switch (o.h) {
        .ldr8_i => kwemu.Cpu.hostRead(u8, host_addr),
        .ldr16_i => kwemu.Cpu.hostRead(u16, host_addr),
        .ldr32_i => kwemu.Cpu.hostRead(u32, host_addr),
        .ldr64_i => kwemu.Cpu.hostRead(u64, host_addr),
        else => unreachable,
    };
    var v: u64 = raw;
    if (o.d != 0) {
        const sh: u6 = @intCast(o.d);
        v = @bitCast(@as(i64, @bitCast(v << sh)) >> sh);
    }
    if (o.g != 0) {
        v &= ones >> @intCast(o.g * 32);
    }
    return v;
}

/// Analyze `member_ops` of RO-sealed block `b` for foldable immutable `.rodata`
/// loads (`ADRP + [ADD] + LDR` and `LDR literal` for integer, scalar FP, and Q).
pub fn planRoFolds(e: *Emit, b: *const kwemu.Block, member_ops: []const Op, out: *RoPlan) void {
    out.* = .{};
    if (!jc.enabled or !e.ro_sealed or member_ops.len == 0 or member_ops.len > 64) return;
    const cpu = e.cpu();

    const Cand = struct {
        k: u8,
        is_vec: bool,
        dst: u8,
        vkind: RoVKind,
        lo: u64,
        hi: u64,
        same_page: bool,
        vpn: u64,
        expected_add: u64,
        dtlb_idx: u16,
        pfn_byte: u32,
        pfn_bit: u3,
    };
    var cands: [16]Cand = undefined;
    var n_cands: usize = 0;

    var cval: [32]u64 = undefined;
    var cknown: u32 = 0;
    var pc = b.pc;
    var diam_end: usize = 0;

    for (member_ops, 0..) |o, k| {
        defer pc = ops.nextPc(o, pc);
        if (k < diam_end) continue;
        if (lower.matchDiamond(member_ops, k, pc)) |d| {
            cknown &= ~d.mod_mask;
            diam_end = d.join_k;
            continue;
        }
        const fam = jit.family(o.h);
        if (fam == .branch) {
            if (o.h == .bl_f) cknown &= ~(@as(u32, 1) << 30);
            continue;
        }
        if (fam == .none) {
            if (jit.mem.isGenericCall(e, o)) {
                cknown = 0;
            } else {
                cknown &= ~jit.usage(o).write;
            }
            continue;
        }
        switch (o.h) {
            .nop => {},
            .movi => if (o.a < 32) {
                cval[o.a] = o.imm;
                cknown |= @as(u32, 1) << @intCast(o.a);
            },
            .movk => if (o.a < 32) {
                const bit = @as(u32, 1) << @intCast(o.a);
                if (cknown & bit != 0) {
                    const piece = (@as(u64, o.e) | (@as(u64, o.f) << 8)) << @intCast(o.d);
                    cval[o.a] = (cval[o.a] & o.imm) | piece;
                }
            },
            .mov => if (o.a < 32) {
                const dbit = @as(u32, 1) << @intCast(o.a);
                if (o.b == ops.zr) {
                    cval[o.a] = 0;
                    cknown |= dbit;
                } else if (o.b < 32 and (cknown & (@as(u32, 1) << @intCast(o.b))) != 0) {
                    cval[o.a] = cval[o.b] & o.imm;
                    cknown |= dbit;
                } else {
                    cknown &= ~dbit;
                }
            },
            .add_i => if (o.a < 32) {
                const dbit = @as(u32, 1) << @intCast(o.a);
                if (o.b == ops.zr) {
                    cval[o.a] = o.imm & (ones >> @intCast(o.d));
                    cknown |= dbit;
                } else if (o.b < 32 and (cknown & (@as(u32, 1) << @intCast(o.b))) != 0) {
                    cval[o.a] = (cval[o.b] +% o.imm) & (ones >> @intCast(o.d));
                    cknown |= dbit;
                } else {
                    cknown &= ~dbit;
                }
            },
            .logic_i => if (o.a < 32) {
                const dbit = @as(u32, 1) << @intCast(o.a);
                if (o.b < 32 and (cknown & (@as(u32, 1) << @intCast(o.b))) != 0) {
                    const bv = cval[o.b];
                    const r: u64 = switch (o.e & 3) {
                        1 => bv & o.imm,
                        2 => bv ^ o.imm,
                        3 => bv | o.imm,
                        else => 0,
                    };
                    cval[o.a] = r & (ones >> @intCast(o.d));
                    cknown |= dbit;
                } else {
                    cknown &= ~dbit;
                }
            },
            .ldr8_i, .ldr16_i, .ldr32_i, .ldr64_i, .ldr_v, .ldr_q_i => {
                const is_vec = o.h == .ldr_v or o.h == .ldr_q_i;
                const ok_form = !is_vec or o.h == .ldr_q_i or (o.h == .ldr_v and o.e == 0 and (o.d == 2 or o.d == 3));
                var folded_ok = false;
                if (ok_form and n_cands < cands.len) blk_fold: {
                    const va: u64 = if (o.b == ops.zr)
                        o.imm
                    else if (o.b < 32 and (cknown & (@as(u32, 1) << @intCast(o.b))) != 0)
                        cval[o.b] +% o.imm
                    else
                        break :blk_fold;
                    const bytes: u64 = switch (o.h) {
                        .ldr8_i => 1,
                        .ldr16_i => 2,
                        .ldr32_i => 4,
                        .ldr64_i => 8,
                        .ldr_v => @as(u64, 1) << @intCast(o.d),
                        .ldr_q_i => 16,
                        else => unreachable,
                    };
                    if ((va & 4095) + bytes > 4096) break :blk_fold; // never straddle page
                    const host_page = probeImmutableRoPage(cpu, va) orelse break :blk_fold;
                    const vpn = va >> 12;
                    const same_page = isModuleSealedPage(e, b, vpn, host_page);
                    const d: u16 = @intCast(kwemu.dtlbIdx(vpn));
                    const expected_add = host_page -% (vpn << 12);
                    if (!same_page) {
                        if (e.relocatable) break :blk_fold;
                        if (cpu.priv.tlb_r[d].tag != vpn or cpu.priv.tlb_r[d].add != expected_add) break :blk_fold;
                    }
                    const host_addr = host_page +% (va & 4095);
                    const pfn = host_page >> 12;
                    if (!is_vec) {
                        const val = evalIntLoad(o, host_addr);
                        cands[n_cands] = .{
                            .k = @intCast(k),
                            .is_vec = false,
                            .dst = o.a,
                            .vkind = .d64,
                            .lo = val,
                            .hi = 0,
                            .same_page = same_page,
                            .vpn = vpn,
                            .expected_add = expected_add,
                            .dtlb_idx = d,
                            .pfn_byte = @intCast(pfn >> 3),
                            .pfn_bit = @intCast(pfn & 7),
                        };
                        n_cands += 1;
                        if (o.a < 32) {
                            cval[o.a] = val;
                            cknown |= @as(u32, 1) << @intCast(o.a);
                        }
                        folded_ok = true;
                    } else {
                        const vkind: RoVKind = if (o.h == .ldr_q_i) .q128 else if (o.d == 3) .d64 else .s32;
                        const lo: u64 = switch (vkind) {
                            .s32 => kwemu.Cpu.hostRead(u32, host_addr),
                            .d64, .q128 => kwemu.Cpu.hostRead(u64, host_addr),
                        };
                        const hi: u64 = if (vkind == .q128) kwemu.Cpu.hostRead(u64, host_addr +% 8) else 0;
                        cands[n_cands] = .{
                            .k = @intCast(k),
                            .is_vec = true,
                            .dst = o.a,
                            .vkind = vkind,
                            .lo = lo,
                            .hi = hi,
                            .same_page = same_page,
                            .vpn = vpn,
                            .expected_add = expected_add,
                            .dtlb_idx = d,
                            .pfn_byte = @intCast(pfn >> 3),
                            .pfn_bit = @intCast(pfn & 7),
                        };
                        n_cands += 1;
                        folded_ok = true;
                    }
                }
                if (!folded_ok and !is_vec) {
                    cknown &= ~jit.usage(o).write;
                }
            },
            else => {
                cknown &= ~jit.usage(o).write;
            },
        }
    }

    if (n_cands == 0) return;

    // Commit profitable candidates (same_page always; cross-page when self-loop,
    // !hw_mmu, SIMD, or >= 2 loads share one page guard, up to 4 guarded pages).
    const is_loop = member_ops.len > 0 and jit.branch.selfLoop(member_ops[member_ops.len - 1], b);
    for (cands[0..n_cands]) |cand| {
        if (!cand.same_page) {
            // Cross-page `.rodata` guards bake absolute VA (`vpn`), host PA (`expected_add`),
            // and host PFN (`pfn_byte`); skip under `pic_pc` (`cap_relocatable`) so generated
            // Wasm stays 100% PIE/ASLR-invariant while preserving same-page literal folding.
            if (e.pic_pc) continue;
            var pg_cnt: usize = 0;
            for (cands[0..n_cands]) |oc| {
                if (!oc.same_page and oc.vpn == cand.vpn) pg_cnt += 1;
            }
            const profitable = is_loop or !e.hw_mmu or pg_cnt >= 2 or e.simd;
            if (!profitable) continue;

            // Ensure this page has a guard slot.
            var found_g = false;
            for (out.guards[0..out.n_guards]) |g| {
                if (g.vpn == cand.vpn) {
                    found_g = true;
                    break;
                }
            }
            if (!found_g) {
                if (out.n_guards >= out.guards.len) continue;
                out.guards[out.n_guards] = .{
                    .vpn = cand.vpn,
                    .expected_add = cand.expected_add,
                    .dtlb_idx = cand.dtlb_idx,
                    .pfn_byte = cand.pfn_byte,
                    .pfn_bit = cand.pfn_bit,
                };
                out.n_guards += 1;
            }
        }
        if (!cand.is_vec) {
            if (out.n_ifolds >= out.ifolds.len) continue;
            out.ifolds[out.n_ifolds] = .{ .k = cand.k, .dst = cand.dst, .val = cand.lo };
            out.n_ifolds += 1;
            out.ifold_mask |= @as(u64, 1) << @intCast(cand.k);
        } else {
            if (out.n_vfolds >= out.vfolds.len) continue;
            out.vfolds[out.n_vfolds] = .{ .k = cand.k, .kind = cand.vkind, .lo = cand.lo, .hi = cand.hi };
            out.n_vfolds += 1;
            out.vfold_mask |= @as(u64, 1) << @intCast(cand.k);
        }
    }
    // Prune any guards whose loads didn't fit in ifolds/vfolds.
    if (out.ifold_mask == 0 and out.vfold_mask == 0) out.n_guards = 0;
}

/// Apply folded integer loads (replacing `ldr*_i` with `movi` or `nop`) and
/// optionally folded vector loads (replacing `ldr_v`/`ldr_q_i` with `nop` for
/// `mem.beginMember` / `scanMemberDemand`) into `dst[0..src_ops.len]`.
pub fn applyRoFolds(plan: *const RoPlan, src_ops: []const Op, dst: *[64]Op, hide_vec: bool) []const Op {
    if (plan.ifold_mask == 0 and (!hide_vec or plan.vfold_mask == 0)) return src_ops;
    const n = src_ops.len;
    @memcpy(dst[0..n], src_ops);
    for (plan.ifolds[0..plan.n_ifolds]) |f| {
        dst[f.k] = if (f.dst == ops.zr) .{ .h = .nop } else .{ .h = .movi, .a = f.dst, .imm = f.val };
    }
    if (hide_vec) {
        for (plan.vfolds[0..plan.n_vfolds]) |f| {
            dst[f.k] = .{ .h = .nop };
        }
    }
    return dst[0..n];
}

fn emitV128Const(e: *Emit, lo: u64, hi: u64) void {
    e.vop(cm.S.v128_const);
    for (0..8) |i| e.op(@truncate(lo >> @intCast(8 * i)));
    for (0..8) |i| e.op(@truncate(hi >> @intCast(8 * i)));
}

/// Emit once-per-page `.rodata` immutability guards at member entry (or hoisted
/// into `loopPreheader` on self-loops), handing back op 0 on any page mutation.
pub fn emitRoGuards(e: *Emit, b: *const kwemu.Block) void {
    const plan = &e.x.ro;
    if (plan.guards_emitted) return;
    plan.guards_emitted = true;
    if (builtin.is_test) {
        ro_folded_int += plan.n_ifolds;
        ro_folded_vec += plan.n_vfolds;
    }
    if (plan.n_guards == 0) return;
    for (plan.guards[0..plan.n_guards]) |g| {
        if (e.simd) {
            // 1 v128.load checks both `tlb_r[d].tag == vpn` and `tlb_r[d].add == expected_add`!
            e.ptrCpu();
            e.vop(cm.S.v128_load);
            e.uleb(3);
            e.uleb(jc.tlb_r_off + @as(u64, g.dtlb_idx) * 16);
            emitV128Const(e, g.vpn, g.expected_add);
            e.vop(cm.S.i64x2_ne);
            e.vop(cm.S.v128_any_true);
        } else {
            e.ptrCpu();
            e.mem(W.i64_load, 3, jc.tlb_r_off + @as(u64, g.dtlb_idx) * 16);
            e.k64(g.vpn);
            e.op(W.i64_ne);
            e.ptrCpu();
            e.mem(W.i64_load, 3, jc.tlb_r_off + @as(u64, g.dtlb_idx) * 16 + 8);
            e.k64(g.expected_add);
            e.op(W.i64_ne);
            e.op(W.i32_or);
        }
        // Check `phys_ever_writable` byte bit == 0 (catches mprotect RW->write->R & dual aliases!)
        e.ptrCpu();
        e.mem(W.i32_load8_u, 0, phys_ew_off + g.pfn_byte);
        e.k32(@as(i32, 1) << g.pfn_bit);
        e.op(W.i32_and);
        e.op(W.i32_or);
        e.hintUnlikely();
        e.open(W.@"if", W.void_t);
        e.handBack(0, b.pc);
        e.close();
    }
}

/// Emit a folded scalar FP (`LDR S`/`LDR D`) or AdvSIMD (`LDR Q`) `.rodata`
/// constant straight into its destination V local (0 `memory 1` load, 0 `hw_perm`!).
pub fn emitRoVFold(e: *Emit, o: Op, k: usize) bool {
    if (k >= 64 or (e.x.ro.vfold_mask & (@as(u64, 1) << @intCast(k))) == 0) return false;
    const plan = &e.x.ro;
    for (plan.vfolds[0..plan.n_vfolds]) |f| {
        if (f.k != k) continue;
        const vn: u8 = (o.a - ops.v0_slot) >> 1;
        switch (f.kind) {
            .s32 => {
                if (cm.isSOnly(e, vn)) {
                    e.op(0x43); // f32.const
                    const bits: u32 = @truncate(f.lo);
                    for (0..4) |i| e.op(@truncate(bits >> @intCast(8 * i)));
                    e.set(cm.vloc(vn));
                } else if (e.simd) {
                    emitV128Const(e, f.lo & 0xffff_ffff, 0);
                    cm.setV(e, vn);
                } else {
                    e.k64(f.lo & 0xffff_ffff);
                    e.set(cm.local(o.a));
                    e.k64(0);
                    e.set(cm.local(o.a + 1));
                }
            },
            .d64 => {
                if (cm.isDOnly(e, vn)) {
                    e.kf(@bitCast(f.lo));
                    e.set(cm.vloc(vn));
                } else if (e.simd) {
                    emitV128Const(e, f.lo, 0);
                    cm.setV(e, vn);
                } else {
                    e.k64(f.lo);
                    e.set(cm.local(o.a));
                    e.k64(0);
                    e.set(cm.local(o.a + 1));
                }
            },
            .q128 => {
                if (e.simd) {
                    emitV128Const(e, f.lo, f.hi);
                    cm.setV(e, vn);
                } else {
                    e.k64(f.lo);
                    e.set(cm.local(o.a));
                    e.k64(f.hi);
                    e.set(cm.local(o.a + 1));
                }
            },
        }
        return true;
    }
    return false;
}

// ---- tests (kindtest.zig) -----------------------------------------------------------

const kt = @import("kindtest.zig");

/// A source register or XZR / SP (31).
fn src(r: std.Random) u32 {
    return kt.anyReg(r);
}
/// A destination, or 31 (XZR: CMP, CMN, TST) now and then.
fn dstz(r: std.Random) u32 {
    return if (r.uintLessThan(u32, 3) == 0) 31 else kt.dst(r);
}
/// A 12-bit immediate, small half of the time (equal operands).
fn imm12(r: std.Random) u32 {
    return if (r.boolean()) r.uintLessThan(u32, 4) else r.uintLessThan(u32, 4096);
}
/// A shift amount for sf (bit 31): 0 half of the time.
fn amount(r: std.Random, sf: u32) u32 {
    return if (r.boolean()) 0 else r.uintLessThan(u32, if (sf != 0) 64 else 32);
}

/// One word making xm a relative of xn: its low half, xn with one bit or the
/// whole high half flipped, xn + 1, xn - 1, a copy.
pub fn relate(r: std.Random, n: u32, m: u32) u32 {
    return switch (r.uintLessThan(u32, 7)) {
        0 => 0x2a00_03e0 | (n << 16) | m, // mov wm, wn
        1 => 0xd241_0000 | (n << 5) | m, // eor xm, xn, #1 << 63
        2 => 0xd260_0000 | (n << 5) | m, // eor xm, xn, #1 << 32
        3 => 0xd260_7c00 | (n << 5) | m, // eor xm, xn, #0xffffffff00000000
        4 => 0x9100_0400 | (n << 5) | m, // add xm, xn, #1
        5 => 0xd100_0400 | (n << 5) | m, // sub xm, xn, #1
        else => 0xaa00_03e0 | (n << 16) | m, // mov xm, xn
    };
}

/// A word maker given its two source registers.
pub const Word = fn (std.Random, u32, u32) u32;

/// Words from f, a third of them after `relate` made the second source a
/// relative of the first (edge operands: equal low halves, ...).
pub fn Rel(comptime f: Word) kt.Gen {
    return struct {
        fn g(r: std.Random, out: []u32, pc: u64) usize {
            _ = pc;
            if (r.uintLessThan(u32, 3) != 0) {
                out[0] = f(r, src(r), src(r));
                return 1;
            }
            const n = kt.dst(r);
            const m = kt.dst(r);
            out[0] = relate(r, n, m);
            out[1] = if (r.boolean()) f(r, n, m) else f(r, m, n);
            return 2;
        }
    }.g;
}

/// Words from f half of the time, else from the flag soup (producers,
/// consumers, hand-backs, side exits).
fn Mix(comptime f: Word) kt.Gen {
    return struct {
        fn g(r: std.Random, out: []u32, pc: u64) usize {
            if (r.boolean()) return Rel(f)(r, out, pc);
            return soup(r, out, pc);
        }
    }.g;
}

fn wMovk(r: std.Random, n: u32, m: u32) u32 {
    _ = .{ n, m };
    const sf = kt.sf(r);
    return 0x7280_0000 | sf | (r.uintLessThan(u32, if (sf != 0) 4 else 2) << 21) | (r.int(u16) << 5) | kt.dst(r);
}
fn wMov(r: std.Random, n: u32, m: u32) u32 {
    return switch (r.uintLessThan(u32, 4)) {
        0 => 0x2a00_03e0 | kt.sf(r) | (m << 16) | kt.dst(r), // mov (register)
        1 => 0xd53b_d040 | kt.dst(r), // mrs tpidr_el0
        2 => 0xd51b_d040 | n, // msr tpidr_el0
        else => blk: { // extr #0
            const sf = kt.sf(r);
            break :blk 0x1380_0000 | sf | (sf >> 9) | (m << 16) | (n << 5) | kt.dst(r);
        },
    };
}
fn wAddI(r: std.Random, n: u32, m: u32) u32 { // ADD/SUB (immediate), SP forms
    _ = m;
    return 0x1100_0000 | kt.sf(r) | (r.uintLessThan(u32, 2) << 30) | (r.uintLessThan(u32, 2) << 22) | (imm12(r) << 10) | (n << 5) | kt.dst(r);
}
fn wAddsI(r: std.Random, n: u32, m: u32) u32 { // ADDS/SUBS/CMP/CMN (immediate)
    _ = m;
    return 0x3100_0000 | kt.sf(r) | (r.uintLessThan(u32, 2) << 30) | (r.uintLessThan(u32, 2) << 22) | (imm12(r) << 10) | (n << 5) | dstz(r);
}
fn wLogicI(r: std.Random, n: u32, m: u32) u32 { // AND/ORR/EOR (immediate); some reserved
    _ = m;
    const sf = kt.sf(r);
    return 0x1200_0000 | sf | (r.uintLessThan(u32, 3) << 29) | (if (sf != 0) r.uintLessThan(u32, 2) << 22 else 0) | (r.uintLessThan(u32, 64) << 16) | (r.uintLessThan(u32, 64) << 10) | (n << 5) | kt.dst(r);
}
fn wAndsI(r: std.Random, n: u32, m: u32) u32 { // ANDS/TST (immediate)
    _ = m;
    const sf = kt.sf(r);
    return 0x7200_0000 | sf | (if (sf != 0) r.uintLessThan(u32, 2) << 22 else 0) | (r.uintLessThan(u32, 64) << 16) | (r.uintLessThan(u32, 64) << 10) | (n << 5) | dstz(r);
}
/// ADD/SUB (shifted register), `s` = with flags; amount 0 (add_rr) half of
/// the time.
fn shifted(r: std.Random, n: u32, m: u32, s: u32) u32 {
    const sf = kt.sf(r);
    return 0x0b00_0000 | sf | (r.uintLessThan(u32, 2) << 30) | (s << 29) | (r.uintLessThan(u32, 3) << 22) | (m << 16) | (amount(r, sf) << 10) | (n << 5) | (if (s != 0) dstz(r) else kt.dst(r));
}
/// ADD/SUB (extended register), every option and shift 0..4.
fn extended(r: std.Random, n: u32, m: u32, s: u32) u32 {
    return 0x0b20_0000 | kt.sf(r) | (r.uintLessThan(u32, 2) << 30) | (s << 29) | (m << 16) | (r.uintLessThan(u32, 8) << 13) | (r.uintLessThan(u32, 5) << 10) | (n << 5) | (if (s != 0) dstz(r) else kt.dst(r));
}
fn wAddSubR(r: std.Random, n: u32, m: u32) u32 {
    return if (r.boolean()) shifted(r, n, m, 0) else extended(r, n, m, 0);
}
fn wAddSubsR(r: std.Random, n: u32, m: u32) u32 {
    return if (r.boolean()) shifted(r, n, m, 1) else extended(r, n, m, 1);
}
fn wAddRR(r: std.Random, n: u32, m: u32) u32 {
    return shifted(r, n, m, 0) & ~@as(u32, 0xfc00 | (3 << 22)); // LSL #0
}
fn wAddsRR(r: std.Random, n: u32, m: u32) u32 {
    return shifted(r, n, m, 1) & ~@as(u32, 0xfc00 | (3 << 22));
}
/// Logical (shifted register): opc (3 = ANDS), shift type, N.
fn logical(r: std.Random, n: u32, m: u32, opc: u32, typ: u32) u32 {
    const sf = kt.sf(r);
    const amt = if (typ == 3) 1 + r.uintLessThan(u32, if (sf != 0) 63 else 31) else amount(r, sf);
    return 0x0a00_0000 | sf | (opc << 29) | (typ << 22) | (r.uintLessThan(u32, 2) << 21) | (m << 16) | (amt << 10) | (n << 5) | (if (opc == 3) dstz(r) else kt.dst(r));
}
fn wLogicR(r: std.Random, n: u32, m: u32) u32 {
    return logical(r, n, m, r.uintLessThan(u32, 3), r.uintLessThan(u32, 3));
}
fn wLogicRor(r: std.Random, n: u32, m: u32) u32 {
    return logical(r, n, m, r.uintLessThan(u32, 3), 3);
}
fn wAndsR(r: std.Random, n: u32, m: u32) u32 {
    return logical(r, n, m, 3, r.uintLessThan(u32, 3));
}
fn wCsel(r: std.Random, n: u32, m: u32) u32 { // CSEL, CSINC, CSINV, CSNEG (CSET, CINC, CNEG, ...)
    return 0x1a80_0000 | kt.sf(r) | (r.uintLessThan(u32, 2) << 30) | (m << 16) | (r.uintLessThan(u32, 16) << 12) | (r.uintLessThan(u32, 2) << 10) | (n << 5) | kt.dst(r);
}
fn wCcmp(r: std.Random, n: u32, m: u32) u32 { // CCMP/CCMN, register and immediate
    const imm = r.boolean();
    const f = if (imm) (if (r.boolean()) r.uintLessThan(u32, 4) else r.uintLessThan(u32, 32)) else m;
    return 0x3a40_0000 | kt.sf(r) | (r.uintLessThan(u32, 2) << 30) | (f << 16) | (r.uintLessThan(u32, 16) << 12) | (@as(u32, @intFromBool(imm)) << 11) | (n << 5) | r.uintLessThan(u32, 16);
}
fn wAdc(r: std.Random, n: u32, m: u32) u32 { // ADC, ADCS, SBC, SBCS
    const s = r.uintLessThan(u32, 2);
    return 0x1a00_0000 | kt.sf(r) | (r.uintLessThan(u32, 2) << 30) | (s << 29) | (m << 16) | (n << 5) | (if (s != 0) dstz(r) else kt.dst(r));
}

/// Flag producers, consumers and what lies between them: hand-backs (MRS and
/// MSR NZCV, an FP op), side exits (B.cond), a fault (a load from x23's
/// unmapped page, rarely: it ends the program).
pub fn soup(r: std.Random, out: []u32, pc: u64) usize {
    _ = pc;
    const n = src(r);
    const m = src(r);
    out[0] = switch (r.uintLessThan(u32, 40)) {
        0...3 => wAddsI(r, n, m),
        4...6 => wAddSubsR(r, n, m),
        7...8 => wAddsRR(r, n, m),
        9...10 => wAndsI(r, n, m),
        11...12 => wAndsR(r, n, m),
        13...17 => wCcmp(r, n, m),
        18...23 => wCsel(r, n, m),
        24...26 => wAdc(r, n, m),
        27...29 => wAddI(r, n, m),
        30 => 0xd53b_4200 | kt.dst(r), // mrs xd, nzcv
        31 => 0xd51b_4200 | n, // msr nzcv, xn
        32 => 0x1e60_2800 | (r.uintLessThan(u32, 32) << 16) | (r.uintLessThan(u32, 32) << 5) | r.uintLessThan(u32, 32), // fadd d
        33...35 => 0x5400_0000 | ((1 + r.uintLessThan(u32, 3)) << 5) | r.uintLessThan(u32, 16), // b.cond a few words on
        36 => if (r.uintLessThan(u32, 8) == 0) 0xf940_0000 | (23 << 5) | kt.dst(r) else wLogicR(r, n, m), // ldr xd, [x23]: faults
        else => wLogicR(r, n, m),
    };
    return 1;
}

test "a64 jit alu: nop" {
    try kt.kind(.nop, kt.one(kt.nop), .{});
}
test "a64 jit alu: movi" {
    try kt.kind(.movi, kt.one(kt.movi), .{});
}
test "a64 jit alu: movk" {
    try kt.kind(.movk, Rel(wMovk), .{});
}
test "a64 jit alu: mov (register, TPIDR_EL0, EXTR #0)" {
    try kt.kind(.mov, Rel(wMov), .{});
}
test "a64 jit alu: add_i" {
    try kt.kind(.add_i, Rel(wAddI), .{});
}
test "a64 jit alu: adds_i" {
    try kt.kind(.adds_i, Mix(wAddsI), .{});
}
test "a64 jit alu: logic_i" {
    try kt.kind(.logic_i, Rel(wLogicI), .{});
}
test "a64 jit alu: ands_i" {
    try kt.kind(.ands_i, Mix(wAndsI), .{});
}
test "a64 jit alu: addsub_r" {
    try kt.kind(.addsub_r, Rel(wAddSubR), .{});
}
test "a64 jit alu: add_rr" {
    try kt.kind(.add_rr, Rel(wAddRR), .{});
}
test "a64 jit alu: addsubs_r" {
    try kt.kind(.addsubs_r, Mix(wAddSubsR), .{});
}
test "a64 jit alu: adds_rr" {
    try kt.kind(.adds_rr, Mix(wAddsRR), .{});
}
test "a64 jit alu: logic_r" {
    try kt.kind(.logic_r, Rel(wLogicR), .{});
}
test "a64 jit alu: logic_ror" {
    try kt.kind(.logic_ror, Rel(wLogicRor), .{});
}
test "a64 jit alu: ands_r" {
    try kt.kind(.ands_r, Mix(wAndsR), .{});
}
test "a64 jit alu: csel" {
    try kt.kind(.csel, Mix(wCsel), .{});
}
test "a64 jit alu: ccmp" {
    try kt.kind(.ccmp, Mix(wCcmp), .{});
}
test "a64 jit alu: adc" {
    try kt.kind(.adc, Mix(wAdc), .{});
}

// ---- lazy flags ---------------------------------------------------------------------

/// A flag producer of any kind.
fn producer(r: std.Random, n: u32, m: u32) u32 {
    return switch (r.uintLessThan(u32, 6)) {
        0 => wAddsI(r, n, m),
        1 => wAddSubsR(r, n, m),
        2 => wAddsRR(r, n, m),
        3 => wAndsI(r, n, m),
        4 => wAndsR(r, n, m),
        else => wCcmp(r, n, m),
    };
}
/// A flag consumer that writes a register.
fn consumer(r: std.Random, n: u32, m: u32) u32 {
    return if (r.uintLessThan(u32, 4) == 0) wAdc(r, n, m) else wCsel(r, n, m);
}
/// An op that neither reads nor writes flags.
fn other(r: std.Random, n: u32, m: u32) u32 {
    return switch (r.uintLessThan(u32, 4)) {
        0 => wAddI(r, n, m),
        1 => wLogicR(r, n, m),
        2 => 0xd340_0000 | (r.uintLessThan(u32, 64) << 16) | (r.uintLessThan(u32, 64) << 10) | (n << 5) | kt.dst(r), // ubfm x
        else => wAddSubR(r, n, m),
    };
}

/// Producer, then `mid`, then a consumer (and its flags at the end).
fn Between(comptime mid: fn (std.Random, []u32) usize) kt.Gen {
    return struct {
        fn g(r: std.Random, out: []u32, pc: u64) usize {
            _ = pc;
            out[0] = producer(r, src(r), src(r));
            const k = 1 + mid(r, out[1..]);
            out[k] = consumer(r, src(r), src(r));
            return k + 1;
        }
    }.g;
}

test "a64 jit alu: flags consumed after an intervening op, or overwritten unread" {
    try kt.kind(.adds_i, Between(struct {
        fn f(r: std.Random, out: []u32) usize {
            out[0] = if (r.boolean()) other(r, src(r), src(r)) else producer(r, src(r), src(r));
            return 1;
        }
    }.f), .{ .rounds = 400 });
}
test "a64 jit alu: flags live across a hand-back (MRS/MSR NZCV, FP)" {
    try kt.kind(.ccmp, Between(struct {
        fn f(r: std.Random, out: []u32) usize {
            out[0] = switch (r.uintLessThan(u32, 3)) {
                0 => 0xd53b_4200 | kt.dst(r), // mrs xd, nzcv
                1 => 0xd51b_4200 | src(r), // msr nzcv, xn
                else => 0x1e60_2800 | (r.uintLessThan(u32, 32) << 16) | (r.uintLessThan(u32, 32) << 5) | r.uintLessThan(u32, 32), // fadd d
            };
            return 1;
        }
    }.f), .{});
}
test "a64 jit alu: flags live across an exit (B to the next page) and a side exit" {
    try kt.kind(.adds_rr, Between(struct {
        fn f(r: std.Random, out: []u32) usize {
            out[0] = if (r.boolean())
                0x1400_0000 | (1024 + r.uintLessThan(u32, 512)) // b into the SVC page
            else
                0x5400_0000 | ((1 + r.uintLessThan(u32, 3)) << 5) | r.uintLessThan(u32, 16); // b.cond
            return 1;
        }
    }.f), .{});
}
test "a64 jit alu: a fault between producer and consumer" {
    try kt.kind(.ands_r, Between(struct {
        fn f(r: std.Random, out: []u32) usize {
            out[0] = 0xf940_0000 | (r.uintLessThan(u32, 8) << 10) | (23 << 5) | kt.dst(r); // ldr xd, [x23, #8k]
            return 1;
        }
    }.f), .{ .words = 4 });
}

/// At the program's start a self-loop (`b` back to it: runs until the
/// budget ends; or `b.cond`, which may end): producer first (no flags
/// live at its start) or a consumer first (flags live at the back edge).
fn selfLoop(r: std.Random, out: []u32, pc: u64) usize {
    if (pc != kt.code_va) return soup(r, out, pc);
    var i: usize = 0;
    if (r.boolean()) {
        out[i] = consumer(r, src(r), src(r));
        i += 1;
    }
    out[i] = if (r.boolean()) 0xf100_0400 | (kt.dst(r) * 0x21) else producer(r, src(r), src(r)); // subs xk, xk, #1
    i += 1;
    for (0..r.uintLessThan(usize, 3)) |_| {
        out[i] = if (r.boolean()) consumer(r, src(r), src(r)) else other(r, src(r), src(r));
        i += 1;
    }
    const back: u32 = @truncate(-%@as(u64, i));
    out[i] = if (r.uintLessThan(u32, 3) == 0)
        0x5400_0000 | ((back & 0x7ffff) << 5) | r.uintLessThan(u32, 14) // b.cond back
    else
        0x1400_0000 | (back & 0x3ff_ffff); // b back
    return i + 1;
}

test "a64 jit alu: flags in a self-loop" {
    try kt.kind(.adds_i, selfLoop, .{ .rounds = 300, .words = 12, .budget = 1000 });
    try kt.kind(.adds_i, selfLoop, .{ .rounds = 100, .words = 12, .budget = 54_321, .seed = 2 });
}

fn cmnTstCselPair(r: std.Random, out: []u32, pc: u64) usize {
    _ = pc;
    const sf = kt.sf(r);
    const n = src(r);
    const m = src(r);
    const d = kt.dst(r);
    // Producer: CMN/ADDS #imm (including #0, #1, #4095, #1<<12), CMP/SUBS #imm, or TST/ANDS #imm.
    out[0] = switch (r.uintLessThan(u32, 4)) {
        0 => 0x3100_0000 | sf | (r.uintLessThan(u32, 2) << 22) | (imm12(r) << 10) | (n << 5) | 31, // CMN #imm
        1 => 0x3100_0000 | sf | (r.uintLessThan(u32, 2) << 22) | (imm12(r) << 10) | (n << 5) | d, // ADDS #imm
        2 => wAndsI(r, n, m), // TST/ANDS #imm
        else => wAddsI(r, n, m), // CMP/SUBS/ADDS #imm
    };
    // Consumer: CSET, CSETM, CINC, CSNEG, CSEL, CSINC, CSINV across all 16 conds (incl. RZR & equal arms).
    const cc = r.uintLessThan(u32, 16);
    const c_sf = kt.sf(r);
    out[1] = switch (r.uintLessThan(u32, 6)) {
        0 => 0x1a9f_07e0 | c_sf | (cc << 12) | kt.dst(r), // CSET (CSINC d, zr, zr, cc)
        1 => 0x5a9f_03e0 | c_sf | (cc << 12) | kt.dst(r), // CSETM (CSINV d, zr, zr, cc)
        2 => 0x1a80_0400 | c_sf | (n << 16) | (cc << 12) | (n << 5) | kt.dst(r), // CINC (CSINC d, n, n, cc)
        3 => 0x5a80_0400 | c_sf | (m << 16) | (cc << 12) | (n << 5) | kt.dst(r), // CSNEG
        4 => 0x1a80_0000 | c_sf | (n << 16) | (cc << 12) | (n << 5) | kt.dst(r), // CSEL identical arms
        else => wCsel(r, n, m),
    };
    return 2;
}

test "a64 jit alu: v9 fused CMN/TST/CMP + CSET/CSETM/CINC/CSNEG/CSEL parity" {
    try kt.kind(.csel, cmnTstCselPair, .{ .rounds = 500, .words = 12 });
}

fn hasWideOp(bytes: []const u8, op: u8) bool {
    var i: usize = 0;
    while (i + 1 < bytes.len) : (i += 1) {
        if (bytes[i] == 0xfc and bytes[i + 1] == op) return true;
    }
    return false;
}

test "a64 jit alu: emit wide add128/sub128 for ADCS/SBCS and carry-only chains" {
    if (!jc.enabled) return error.SkipZigTest;
    const t = std.testing;
    const mach = @import("../machine.zig");
    var m = try mach.Machine.init(t.allocator);
    defer m.deinit();
    const buf = &m.cpu.priv.jit.buf;
    const block = std.mem.zeroes(kwemu.Block);

    // 1. 64-bit ADCS / SBCS full NZCV: emits 0xfc 0x13 / 0xfc 0x14 iff wide_mul is true.
    const adcs_x: Op = .{ .h = .adc, .a = 2, .b = 0, .c = 1, .g = 6 }; // ADCS X2, X0, X1
    const sbcs_x: Op = .{ .h = .adc, .a = 2, .b = 0, .c = 1, .g = 7 }; // SBCS X2, X0, X1
    for ([_]Op{ adcs_x, sbcs_x }, [_]u8{ i64_add128, i64_sub128 }) |op_v, wide_opc| {
        var ew: Emit = .{ .buf = buf, .mem32 = false, .wide_mul = true };
        jit.emitOp(&ew, op_v, 0, 0, &block, false);
        const w_bytes = ew.pos;
        try t.expect(hasWideOp(buf[0..w_bytes], wide_opc));

        var ef: Emit = .{ .buf = buf, .mem32 = false, .wide_mul = false };
        jit.emitOp(&ef, op_v, 0, 0, &block, false);
        try t.expect(!hasWideOp(buf[0..ef.pos], i64_add128));
        try t.expect(!hasWideOp(buf[0..ef.pos], i64_sub128));
        try t.expect(w_bytes < ef.pos);
    }

    // 2. Carry-only 64-bit ADCS / SBCS: emits compact 2x wide ops + l_nzcv = cout<<29 (zero N/Z/V!).
    const carry_chain_add = [_]Op{
        .{ .h = .adds_rr, .a = 2, .b = 0, .c = 1, .g = 2 }, // k=0: ADDS X2, X0, X1 (carry_only)
        .{ .h = .adc, .a = 3, .b = 4, .c = 5, .g = 6 }, // k=1: ADCS X3, X4, X5 (carry_only)
        .{ .h = .adc, .a = 6, .b = 7, .c = 8, .g = 6 }, // k=2: ADCS X6, X7, X8 (last -> full NZCV)
    };
    {
        var e: Emit = .{ .buf = buf, .mem32 = false, .wide_mul = true };
        beginMember(&e, &carry_chain_add);
        try t.expect((e.x.alu.carry_only & 0b011) == 0b011);
        try t.expect((e.x.alu.carry_only & 0b100) == 0);
        // k=0: ADDS carry_only -> single i64.add128 -> Kind.carry in l_fc!
        jit.emitOp(&e, carry_chain_add[0], 0, 0, &block, false);
        try t.expectEqual(Kind.carry, e.x.alu.kind);
        try t.expect(hasWideOp(buf[0..e.pos], i64_add128));
        const p1 = e.pos;
        // k=1: ADCS carry_only -> consumes l_fc directly into 2x i64.add128 and keeps Kind.carry!
        jit.emitOp(&e, carry_chain_add[1], 1, 4, &block, false);
        try t.expectEqual(Kind.carry, e.x.alu.kind);
        try t.expect(hasWideOp(buf[p1..e.pos], i64_add128));
        try t.expect(e.pos - p1 <= 22); // ultra-compact carry-only ADCS (no <<29 or l_nzcv!)
        // k=2: final ADCS -> full NZCV via i64.add128 consuming l_fc directly!
        const p2 = e.pos;
        jit.emitOp(&e, carry_chain_add[2], 2, 8, &block, false);
        try t.expect(hasWideOp(buf[p2..e.pos], i64_add128));
    }

    // 3. Carry-only 64-bit SUBS + SBCS + SBCS chain: emits 0xfc 0x14 (i64.sub128).
    const carry_chain_sub = [_]Op{
        .{ .h = .adds_rr, .a = 2, .b = 0, .c = 1, .g = 3 }, // k=0: SUBS X2, X0, X1 (carry_only)
        .{ .h = .adc, .a = 3, .b = 4, .c = 5, .g = 7 }, // k=1: SBCS X3, X4, X5 (carry_only)
        .{ .h = .adc, .a = 6, .b = 7, .c = 8, .g = 7 }, // k=2: SBCS X6, X7, X8 (last -> full NZCV)
    };
    {
        var e: Emit = .{ .buf = buf, .mem32 = false, .wide_mul = true };
        beginMember(&e, &carry_chain_sub);
        try t.expect((e.x.alu.carry_only & 0b011) == 0b011);
        try t.expect((e.x.alu.carry_only & 0b100) == 0);
        jit.emitOp(&e, carry_chain_sub[0], 0, 0, &block, false);
        try t.expectEqual(Kind.carry, e.x.alu.kind);
        try t.expect(hasWideOp(buf[0..e.pos], i64_sub128));
        const p1 = e.pos;
        jit.emitOp(&e, carry_chain_sub[1], 1, 4, &block, false);
        try t.expectEqual(Kind.carry, e.x.alu.kind);
        try t.expect(hasWideOp(buf[p1..e.pos], i64_sub128));
        try t.expect(e.pos - p1 <= 26);
    }

    // 4. Direct CMP/TST + CSEL/CSETM fusion (32-bit W & shifted-register): 0 lazy locals written!
    {
        const seq = [_]Op{
            // k=0: CMP W0, W1, LSL #2 (addsubs_r: SUB, no write, W)
            .{ .h = .addsubs_r, .a = 31, .b = 0, .c = 1, .d = 2, .e = 0, .g = 1 | 8, .imm = ones },
            // k=1: CSEL W2, W3, W4, LT (cond 11)
            .{ .h = .csel, .a = 2, .b = 3, .c = 4, .imm = @as(u64, cond_masks[11]) | (1 << 18) },
            // k=2: TST X5, #0xff
            .{ .h = .ands_i, .a = 31, .b = 5, .d = 0, .f = 0, .imm = 0xff },
            // k=3: CSETM X6, NE (CSINV X6, XZR, XZR, EQ)
            .{ .h = .csel, .a = 6, .b = ops.zr, .c = ops.zr, .imm = @as(u64, cond_masks[0]) | (1 << 17) },
            // k=4: SUBS X7, X7, #1 (kills flags after k=3!)
            .{ .h = .adds_i, .a = 7, .b = 7, .d = 0, .e = 1, .f = 1, .imm = ~@as(u64, 1) },
        };
        var e: Emit = .{ .buf = buf, .mem32 = false };
        e.x.member = &seq;
        beginMember(&e, &seq);
        try t.expect((e.x.alu.fuse_cmp_csel & 0b00101) == 0b00101);
        jit.emitOp(&e, seq[0], 0, 0, &block, false);
        try t.expectEqual(@as(usize, 0), e.pos); // CMP emitted 0 bytes!
        jit.emitOp(&e, seq[1], 1, 4, &block, false);
        const p1 = e.pos;
        try t.expect(std.mem.indexOf(u8, buf[0..p1], &.{i32_lt_s}) != null);
        try t.expect(std.mem.indexOf(u8, buf[0..p1], &.{ W.local_set, @intCast(l_fa) }) == null);
        jit.emitOp(&e, seq[2], 2, 8, &block, false);
        try t.expectEqual(p1, e.pos); // TST emitted 0 bytes!
        jit.emitOp(&e, seq[3], 3, 12, &block, false);
        try t.expect(std.mem.indexOf(u8, buf[p1..e.pos], &.{W.select}) == null); // CSETM uses 0 - cond!
        try t.expect(std.mem.indexOf(u8, buf[p1..e.pos], &.{ W.local_set, @intCast(l_fr) }) == null);
    }
}

test "a64 jit alu: exhaustive ADC/ADCS/SBC/SBCS and 256-bit carry-chain parity (wide_mul on and off)" {
    const t = std.testing;
    const mach = @import("../machine.zig");
    var m_jit = try mach.Machine.init(t.allocator);
    defer m_jit.deinit();
    var m_ref = try mach.Machine.init(t.allocator);
    defer m_ref.deinit();

    const edges = [_]u64{
        0,
        1,
        2,
        0x7fff_ffff,
        0x8000_0000,
        0xffff_ffff,
        0x1_0000_0000,
        0x7fff_ffff_ffff_ffff,
        0x8000_0000_0000_0000,
        std.math.maxInt(u64),
    };

    // Program 1: single-op 64-bit & 32-bit ADC/ADCS/SBC/SBCS variants (including aliases and XZR).
    // Program 2: 256-bit ADDS + 3x ADCS + ADC carry chain + 256-bit SUBS + 3x SBCS + CSET lo borrow chain.
    const progs = [_][]const u32{
        // ADCS x2, x0, x1
        &.{ 0xba01_0002, mach.svc0 },
        // SBCS x2, x0, x1
        &.{ 0xfa01_0002, mach.svc0 },
        // ADCS x0, x0, x1 (Rd == Rn)
        &.{ 0xba01_0000, mach.svc0 },
        // SBCS x1, x0, x1 (Rd == Rm)
        &.{ 0xfa01_0001, mach.svc0 },
        // ADCS x2, x0, x0 (Rn == Rm)
        &.{ 0xba00_0002, mach.svc0 },
        // SBCS x2, x0, x0 (Rn == Rm)
        &.{ 0xfa00_0002, mach.svc0 },
        // ADCS x2, x0, xzr & SBCS x2, x0, xzr & ADCS x2, xzr, x1 & SBCS x2, xzr, x1
        &.{ 0xba1f_0002, mach.svc0 },
        &.{ 0xfa1f_0002, mach.svc0 },
        &.{ 0xba01_03e2, mach.svc0 },
        &.{ 0xfa01_03e2, mach.svc0 },
        // ADCS x2, xzr, xzr & SBCS x2, xzr, xzr & ADCS xzr, x0, x1 & SBCS xzr, x0, x1
        &.{ 0xba1f_03e2, mach.svc0 },
        &.{ 0xfa1f_03e2, mach.svc0 },
        &.{ 0xba01_001f, mach.svc0 },
        &.{ 0xfa01_001f, mach.svc0 },
        // 32-bit ADCS w2, w0, w1 & SBCS w2, w0, w1 & ADCS w2, w0, w0 & SBCS w2, w0, w0
        &.{ 0x3a01_0002, mach.svc0 },
        &.{ 0x7a01_0002, mach.svc0 },
        &.{ 0x3a00_0002, mach.svc0 },
        &.{ 0x7a00_0002, mach.svc0 },
        // 32-bit ADCS/SBCS with WZR
        &.{ 0x3a1f_0002, mach.svc0 },
        &.{ 0x7a1f_0002, mach.svc0 },
        &.{ 0x3a01_03e2, mach.svc0 },
        &.{ 0x7a01_03e2, mach.svc0 },
        // 256-bit ADDS + 3x ADCS + ADC carry chain (exercises carry_only on interior ADCS!)
        &.{
            0xab04_0008, // adds x8, x0, x4
            0xba05_0029, // adcs x9, x1, x5
            0xba06_004a, // adcs x10, x2, x6
            0xba07_006b, // adcs x11, x3, x7
            0x9a1f_03ec, // adc  x12, xzr, xzr
            mach.svc0,
        },
        // 256-bit SUBS + 3x SBCS + CSET lo borrow chain (exercises carry_only on interior SBCS!)
        &.{
            0xeb04_0008, // subs x8, x0, x4
            0xfa05_0029, // sbcs x9, x1, x5
            0xfa06_004a, // sbcs x10, x2, x6
            0xfa07_006b, // sbcs x11, x3, x7
            0x9a9f_27ec, // cset x12, lo (CC)
            mach.svc0,
        },
        // Mixed ADCS -> SBCS -> ADCS W -> SBCS W chain testing all 4 flags at end
        &.{
            0xba01_0008, // adcs x8, x0, x1
            0xfa02_0109, // sbcs x9, x8, x2
            0x3a03_012a, // adcs w10, w9, w3
            0x7a04_014b, // sbcs w11, w10, w4
            mach.svc0,
        },
    };

    const host_caps = if (jc.enabled) m_jit.cpu.priv.jit.caps else 0;
    const modes: []const bool = if (jc.enabled and host_caps & jc.cap_wide_mul != 0) &.{ true, false } else &.{false};

    for (modes) |wide| {
        if (jc.enabled) m_jit.cpu.priv.jit.caps = if (wide) host_caps else host_caps & ~jc.cap_wide_mul;
        var saw_add128 = false;
        var saw_sub128 = false;

        for (progs, 0..) |prog, pi| {
            m_jit.cpu.resetCache();
            m_ref.cpu.resetCache();
            m_jit.code(kt.code_va, prog);
            m_ref.code(kt.code_va, prog);
            if (jc.enabled) m_jit.cpu.priv.jit.max_bytes = 0;

            const is_chain = pi >= 22;
            const step: usize = if (is_chain) 2 else 1;
            var ai: usize = 0;
            while (ai < edges.len) : (ai += step) {
                var bi: usize = 0;
                while (bi < edges.len) : (bi += step) {
                    // Test both C=0 and C=1 with varied N, Z, V bits in input NZCV.
                    for ([_]u32{ 0x0000_0000, 0x2000_0000, 0xd000_0000, 0xf000_0000 }) |nzcv_in| {
                        var regs: @import("../common.zig").Regs = .{};
                        regs.pc = kt.code_va;
                        regs.nzcv = nzcv_in;
                        regs.x[0] = edges[ai];
                        regs.x[1] = edges[bi];
                        regs.x[2] = edges[(ai + 3) % edges.len];
                        regs.x[3] = edges[(bi + 5) % edges.len];
                        regs.x[4] = edges[(ai + bi) % edges.len];
                        regs.x[5] = edges[(ai * 3 + 1) % edges.len];
                        regs.x[6] = edges[(bi * 3 + 2) % edges.len];
                        regs.x[7] = edges[(ai + bi + 7) % edges.len];
                        m_jit.regs = regs;
                        m_ref.regs = regs;
                        m_jit.cpu.icount = 0;
                        m_ref.cpu.icount = 0;
                        const ej = m_jit.run(100);
                        const er = m_ref.runRef(100);
                        try t.expectEqual(er, ej);
                        try t.expectEqual(m_ref.cpu.icount, m_jit.cpu.icount);
                        try t.expectEqual(m_ref.regs.nzcv, m_jit.regs.nzcv);
                        for (0..16) |r| try t.expectEqual(m_ref.regs.x[r], m_jit.regs.x[r]);
                    }
                }
            }
            if (jc.enabled and m_jit.cpu.priv.jit.max_bytes > 0) {
                const wasm = m_jit.cpu.priv.jit.buf[0..m_jit.cpu.priv.jit.max_bytes];
                if (hasWideOp(wasm, i64_add128)) saw_add128 = true;
                if (hasWideOp(wasm, i64_sub128)) saw_sub128 = true;
            }
        }
        if (jc.enabled) {
            try t.expectEqual(wide, saw_add128);
            try t.expectEqual(wide, saw_sub128);
        }
    }
}

fn carryChainGen(r: std.Random, out: []u32, pc: u64) usize {
    _ = pc;
    const sf = kt.sf(r);
    const sub: u32 = r.uintLessThan(u32, 2);
    const len = 2 + r.uintLessThan(usize, 5); // 2..6 limb chain
    var i: usize = 0;
    // Head: ADDS or SUBS (reg or imm)
    out[i] = 0x2b00_0000 | sf | (sub << 30) | (src(r) << 16) | (src(r) << 5) | dstz(r);
    i += 1;
    // Middle limbs: ADCS / SBCS (mostly same direction, occasionally mixed)
    for (1..len) |_| {
        const s_bit: u32 = if (r.uintLessThan(u32, 5) == 0) sub ^ 1 else sub;
        const w_sf: u32 = if (r.uintLessThan(u32, 5) == 0) sf ^ (1 << 31) else sf;
        out[i] = 0x3a00_0000 | w_sf | (s_bit << 30) | (src(r) << 16) | (src(r) << 5) | dstz(r);
        i += 1;
    }
    // Tail consumer: ADC/SBC, CSET CS/CC, MRS NZCV, or B.cond
    out[i] = switch (r.uintLessThan(u32, 4)) {
        0 => 0x1a00_0000 | sf | (sub << 30) | (src(r) << 16) | (src(r) << 5) | kt.dst(r), // ADC/SBC
        1 => 0x1a9f_07e0 | sf | ((2 + r.uintLessThan(u32, 2)) << 12) | kt.dst(r), // CSET CS/CC
        2 => 0xd53b_4200 | kt.dst(r), // MRS Xd, NZCV
        else => 0x5400_0040 | r.uintLessThan(u32, 16), // B.cond +8
    };
    return i + 1;
}

test "a64 jit alu: carry-chain fuzz (ADDS/ADCS/SUBS/SBCS/CSET/B.cond)" {
    try kt.kind(.adc, carryChainGen, .{ .rounds = 300, .words = 20 });
}

test "a64 jit alu: MOVZ+MOVK, ADRP+ADD, CMP #0 + CSEL MI/PL direct fusion" {
    const mach = @import("../machine.zig");
    const t = std.testing;
    const svc0 = mach.svc0;
    const words = [_]u32{
        // MOVZ + MOVK + MOVK + MOVK into x0
        0xd28a_bc00, // movz x0, #0x55e0
        0xf2a1_2340, // movk x0, #0x091a, lsl #16
        0xf2c9_8760, // movk x0, #0x4c3b, lsl #32
        0xf2ef_edc0, // movk x0, #0x7f6e, lsl #48
        // ADRP + ADD into x1
        0x9000_0021, // adrp x1, +0x1000
        0x9105_4021, // add  x1, x1, #0x150
        // CMP x2, #0; CSEL x3, x0, x1, MI
        0xf100_005f, // cmp  x2, #0
        0x9a81_4003, // csel x3, x0, x1, mi
        // CMP w2, #0; CSEL w4, w0, w1, PL
        0x7100_005f, // cmp  w2, #0
        0x1a81_5004, // csel w4, w0, w1, pl
        svc0,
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
        const pa = m.frame();
        @memcpy(m.bytes(pa)[0 .. words.len * 4], std.mem.sliceAsBytes(&words));
        m.map(0x10000, pa, 2 | 8); // R | X
    }
    const vals = [_]u64{ 0, 1, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff, 0x7fff_ffff_ffff_ffff, 0x8000_0000_0000_0000, 0xffff_ffff_ffff_ffff };
    for (vals) |v| {
        var r = std.mem.zeroes(mach.Regs);
        r.pc = 0x10000;
        r.x[2] = v;
        m_jit.regs = r;
        m_ref.regs = r;
        try t.expectEqual(m_ref.runRef(100), m_jit.run(100));
        for (0..6) |i| try t.expectEqual(m_ref.regs.x[i], m_jit.regs.x[i]);
        try t.expectEqual(m_ref.regs.nzcv, m_jit.regs.nzcv);
    }
}

test "a64 jit alu: rodata constant folding & mprotect/RW invalidation safety" {
    if (!jc.enabled) return error.SkipZigTest;
    const mach = @import("../machine.zig");
    const t = std.testing;
    const svc0 = mach.svc0;
    const pte_r: u64 = 1 << 1;
    const pte_w: u64 = 1 << 2;
    const pte_x: u64 = 1 << 3;
    const ppn_mask: u64 = (1 << 44) - 1;

    const m = try t.allocator.create(mach.Machine);
    defer t.allocator.destroy(m);
    m.* = try mach.Machine.init(t.allocator);
    defer m.deinit();
    jc.applyCaps(m.cpu, m.cpu.priv.jit.caps | jc.cap_ro_zero_smc);

    // Code page @ 0x10000 (R|X, RO-sealed), separate .rodata page @ 0x12000 (R only!).
    const code_va: u64 = 0x10000;
    const ro_va: u64 = 0x12000;
    const code_pa = m.frame();
    const ro_pa = m.frame();
    const prog = [_]u32{
        // ADRP x8, 0x12000 (+2 pages from 0x10000: immlo=2, immhi=0)
        0xd000_0008, // adrp x8, 0x12000
        0x9100_4108, // add  x8, x8, #0x10
        0xf940_0100, // ldr  x0, [x8]           ; 0x12010
        0xb940_0901, // ldr  w1, [x8, #8]       ; 0x12018
        0xfd40_0900, // ldr  d0, [x8, #0x10]    ; 0x12020
        0x3dc0_0d01, // ldr  q1, [x8, #0x30]    ; 0x12040
        // Also test same-page literal load from 0x10040 (offset +0x28 from 0x10018 = +10 words)
        0x5800_0142, // ldr  x2, 0x10040
        svc0,
    };
    @memcpy(m.bytes(code_pa)[0 .. prog.len * 4], std.mem.sliceAsBytes(&prog));
    std.mem.writeInt(u64, m.bytes(code_pa)[0x40..0x48], 0xfeed_face_cafe_babe, .little);
    std.mem.writeInt(u64, m.bytes(ro_pa)[0x10..0x18], 0x1122_3344_5566_7788, .little);
    std.mem.writeInt(u32, m.bytes(ro_pa)[0x18..0x1c], 0xaabb_ccdd, .little);
    std.mem.writeInt(u64, m.bytes(ro_pa)[0x20..0x28], 0x4009_21fb_5444_2d18, .little); // pi
    std.mem.writeInt(u64, m.bytes(ro_pa)[0x40..0x48], 0x0102_0304_0506_0708, .little);
    std.mem.writeInt(u64, m.bytes(ro_pa)[0x48..0x50], 0x090a_0b0c_0d0e_0f10, .little);
    m.map(code_va, code_pa, pte_r | pte_x);
    m.map(ro_va, ro_pa, pte_r);

    // Warm tlb_r for ro_va (as interpreter warmup does before JIT compilation).
    _ = try m.cpu.load(u64, ro_va + 0x10);

    const before_i = ro_folded_int;
    const before_v = ro_folded_vec;
    m.regs = std.mem.zeroes(mach.Regs);
    m.regs.pc = code_va;
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(10_000));
    try t.expectEqual(@as(u64, 0x1122_3344_5566_7788), m.regs.x[0]);
    try t.expectEqual(@as(u64, 0xaabb_ccdd), m.regs.x[1]);
    try t.expectEqual(@as(u64, 0xfeed_face_cafe_babe), m.regs.x[2]);
    try t.expectEqual(@as(u64, 0x4009_21fb_5444_2d18), @as(u64, @truncate(m.regs.v[0])));
    try t.expectEqual(@as(u64, 0), @as(u64, @truncate(m.regs.v[0] >> 64)));
    try t.expectEqual(@as(u64, 0x0102_0304_0506_0708), @as(u64, @truncate(m.regs.v[1])));
    try t.expectEqual(@as(u64, 0x090a_0b0c_0d0e_0f10), @as(u64, @truncate(m.regs.v[1] >> 64)));
    try t.expect(ro_folded_int > before_i);
    try t.expect(ro_folded_vec > before_v);

    // Now simulate `mprotect(ro_va, 4096, PROT_READ|PROT_WRITE)` + `flushRange` + guest write
    // + `mprotect(ro_va, 4096, PROT_READ)` + `flushRange` (the hardest R -> RW -> write -> R cycle!).
    const ro_pte_ptr: *u64 = @ptrFromInt(m.cpu.phys_base +% blk_p: {
        var tb = m.root;
        var lv: u6 = 3;
        while (lv > 0) : (lv -= 1) {
            const ent = kwemu.Cpu.hostRead(u64, m.cpu.phys_base +% tb +% ((ro_va >> (12 + 9 * lv)) & 511) * 8);
            tb = ((ent >> 10) & ppn_mask) << 12;
        }
        break :blk_p tb +% ((ro_va >> 12) & 511) * 8;
    });
    ro_pte_ptr.* |= pte_w;
    m.cpu.flushRange(ro_va, ro_va + 4096);
    try m.cpu.store(u64, ro_va + 0x10, 0xdead_beef_1234_5678);
    try m.cpu.store(u32, ro_va + 0x18, 0x5566_7788);
    // Downgrade back to RO! Guard MUST STILL catch it via `phys_ever_writable`!
    ro_pte_ptr.* &= ~pte_w;
    m.cpu.flushRange(ro_va, ro_va + 4096);
    _ = try m.cpu.load(u64, ro_va + 0x10);

    m.regs = std.mem.zeroes(mach.Regs);
    m.regs.pc = code_va;
    try t.expectEqual(@as(u32, mach.EV_SYSCALL), m.run(10_000));
    try t.expectEqual(@as(u64, 0xdead_beef_1234_5678), m.regs.x[0]);
    try t.expectEqual(@as(u64, 0x5566_7788), m.regs.x[1]);
    try t.expectEqual(@as(u64, 0xfeed_face_cafe_babe), m.regs.x[2]);
}

test "a64 jit alu: multi-step CMP + CCMP* + B.cond / CSEL randomized differential fuzz (10,000+ cases)" {
    const t = std.testing;
    const mach = @import("../machine.zig");
    const svc0 = mach.svc0;
    const code_va: u64 = 0x10000;

    var ms: [2]mach.Machine = .{ try mach.Machine.init(t.allocator), try mach.Machine.init(t.allocator) };
    defer for (&ms) |*m| m.deinit();

    var prng = std.Random.DefaultPrng.init(0xCC39_2026_0200);
    const r = prng.random();

    const edges = [_]u64{
        0,
        1,
        2,
        3,
        7,
        31,
        0x7fff_ffff,
        0x8000_0000,
        0xffff_fffe,
        0xffff_ffff,
        0x0000_0001_0000_0000,
        0x7fff_ffff_ffff_ffff,
        0x8000_0000_0000_0000,
        0xffff_ffff_ffff_fffe,
        0xffff_ffff_ffff_ffff,
    };

    // 400 randomized 2-, 3-, and 4-step chains * 32 randomized/boundary input
    // vectors each = 12,800 differential JIT-vs-interpreter evaluations!
    // Covers ALL 16 condition codes, ALL 16 nzcv_imm defaults (0..15),
    // 32-bit (W) and 64-bit (X), CCMP/CCMN (reg & imm), dead-flags CSEL
    // (overwritten by trailing CMP) and live-flags B.cond (checking final NZCV!).
    const n_progs: usize = 400;
    const n_inputs: usize = 32;
    for (0..n_progs) |pi| {
        var prog: [16]u32 = undefined;
        var len: usize = 0;

        // Head compare: CMP/CMN (imm or reg) or TST (imm), W or X
        const sf0: u32 = @as(u32, r.uintLessThan(u32, 2)) << 31;
        const rn0: u32 = r.uintLessThan(u32, 4);
        const rm0: u32 = r.uintLessThan(u32, 4);
        switch (r.uintLessThan(u32, 4)) {
            0 => prog[len] = sf0 | 0x7100_001f | (r.uintLessThan(u32, 32) << 10) | (rn0 << 5), // cmp Rn, #imm
            1 => prog[len] = sf0 | 0x3100_001f | (r.uintLessThan(u32, 32) << 10) | (rn0 << 5), // cmn Rn, #imm
            2 => prog[len] = sf0 | 0x6b00_001f | (rm0 << 16) | (rn0 << 5), // cmp Rn, Rm
            else => prog[len] = sf0 | 0x6a00_001f | (rm0 << 16) | (rn0 << 5), // tst Rn, Rm
        }
        len += 1;

        // 1 to 3 consecutive CCMP / CCMN instructions (reg or imm5, W or X, any cond 0..15, any nzcv 0..15)
        const n_ccmp: usize = 1 + (pi % 3);
        for (0..n_ccmp) |_| {
            const sf: u32 = @as(u32, r.uintLessThan(u32, 2)) << 31;
            const op_sub: u32 = @as(u32, r.uintLessThan(u32, 2)) << 30; // 1=CCMP, 0=CCMN
            const is_imm: u32 = @as(u32, r.uintLessThan(u32, 2)) << 11;
            const rn: u32 = r.uintLessThan(u32, 4);
            const rm_or_imm5: u32 = if (is_imm != 0) r.uintLessThan(u32, 32) else r.uintLessThan(u32, 4);
            const cnd: u32 = r.uintLessThan(u32, 16);
            const nzcv_imm: u32 = r.uintLessThan(u32, 16);
            prog[len] = sf | op_sub | 0x3a40_0000 | (rm_or_imm5 << 16) | (cnd << 12) | is_imm | (rn << 5) | nzcv_imm;
            len += 1;
        }

        const final_cnd: u32 = r.uintLessThan(u32, 16);
        const mode = pi % 3;
        if (mode == 0) {
            // Dead-flags CSEL/CSET followed by flag overwrite (`cmp x0, x1`) + svc:
            // triggers full dead-flags chain folding in both `opt.zig` and `alu.zig`!
            const sf_c: u32 = @as(u32, r.uintLessThan(u32, 2)) << 31;
            const inc_bit: u32 = @as(u32, r.uintLessThan(u32, 2)) << 10;
            const inv_bit: u32 = @as(u32, r.uintLessThan(u32, 2)) << 30;
            prog[len] = sf_c | inv_bit | 0x1a80_0000 | (5 << 16) | (final_cnd << 12) | inc_bit | (4 << 5) | 6;
            len += 1;
            prog[len] = 0xeb01_001f; // cmp x0, x1 (kills CCMP flags!)
            len += 1;
            prog[len] = svc0;
            len += 1;
        } else if (mode == 1) {
            // Live-flags CSEL followed directly by svc (must preserve exact architectural NZCV!).
            prog[len] = 0x9a85_0086 | (final_cnd << 12); // csel x6, x4, x5, final_cnd
            len += 1;
            prog[len] = svc0;
            len += 1;
        } else {
            // Live-flags B.cond over `movz x6, #1` + svc (tests both branch decision AND exact NZCV at exit!).
            prog[len] = 0x5400_0040 | final_cnd; // b.cond +8 (skip movz)
            len += 1;
            prog[len] = 0xd280_0026; // movz x6, #1
            len += 1;
            prog[len] = svc0;
            len += 1;
        }

        for (&ms) |*m| m.code(code_va, prog[0..len]);

        for (0..n_inputs) |ii| {
            var regs = std.mem.zeroes(mach.Regs);
            regs.pc = code_va;
            for (0..4) |reg_i| {
                regs.x[reg_i] = if (ii < 16 or r.uintLessThan(u32, 3) != 0)
                    edges[r.uintLessThan(usize, edges.len)]
                else
                    r.int(u64);
            }
            regs.x[4] = 0x1111_2222_3333_4444;
            regs.x[5] = 0xaaaa_bbbb_cccc_dddd;
            regs.x[6] = 0;
            regs.nzcv = (@as(u32, r.uintLessThan(u32, 16))) << 28;
            ms[0].regs = regs;
            ms[1].regs = regs;
            try t.expectEqual(@as(u32, mach.EV_SYSCALL), ms[0].run(100));
            try t.expectEqual(@as(u32, mach.EV_SYSCALL), ms[1].runRef(100));
            try t.expectEqual(ms[1].regs.x[6], ms[0].regs.x[6]);
            try t.expectEqual(ms[1].regs.nzcv, ms[0].regs.nzcv);
            try t.expectEqual(ms[1].regs.pc, ms[0].regs.pc);
        }
    }
}
