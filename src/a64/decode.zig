// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//! A64 top-level decode: routes a raw instruction to the group file that
//! owns it, following the Arm ARM's main encoding table (op0 = inst<28:25>)
//! and, for loads/stores and "Data Processing -- Scalar Floating-Point and
//! Advanced SIMD", its second-level tables down to the file boundaries.
//! Each group file exposes one `exec(s, inst) Error!Exit` that decodes the
//! rest and raises ILLEGAL (common.ill) for anything it does not implement.
//! This file is complete: adding instructions never needs a change here.

const c = @import("common.zig");
const dp_imm = @import("dp_imm.zig");
const branch = @import("branch.zig");
const ldst = @import("ldst.zig");
const simd_ldst = @import("simd_ldst.zig");
const dp_reg = @import("dp_reg.zig");
const fp = @import("fp.zig");
const simd_move = @import("simd_move.zig");
const simd_arith = @import("simd_arith.zig");
const crypto = @import("crypto.zig");

/// The file an encoding belongs to. `unallocated`: reserved, SME, SVE and
/// unallocated top-level space (always ILLEGAL here).
pub const Group = enum(u8) {
    unallocated = 0,
    dp_imm = 1,
    branch = 2,
    ldst = 3,
    simd_ldst = 4,
    dp_reg = 5,
    fp = 6,
    simd_move = 7,
    simd_arith = 8,
    crypto = 9,
};

const tag_simd_vec: u8 = 10;
const tag_simd_vec_crypto: u8 = 11;
const tag_simd_scalar: u8 = 12;
const tag_simd_scalar_crypto: u8 = 13;

/// 128-byte top-7 (`inst >> 25`) dispatch table resolving 122/128 encodings
/// (all non-AdvSIMD groups, all scalar FP, and top=12 crypto) in one byte load.
const top7_table: [128]u8 = blk: {
    var t: [128]u8 = undefined;
    for (0..128) |idx| {
        const op0 = idx & 0xf;
        const top = idx >> 3;
        t[idx] = switch (op0) {
            0b0000, 0b0001, 0b0010, 0b0011 => @intFromEnum(Group.unallocated),
            0b1000, 0b1001 => @intFromEnum(Group.dp_imm),
            0b1010, 0b1011 => @intFromEnum(Group.branch),
            0b0100, 0b0110, 0b1100, 0b1110 => if (idx & 0x5f == 0x06) @intFromEnum(Group.simd_ldst) else @intFromEnum(Group.ldst),
            0b0101, 0b1101 => @intFromEnum(Group.dp_reg),
            0b0111, 0b1111 => if (top & 0b0101 == 0b0001)
                @intFromEnum(Group.fp)
            else if (top == 0b1100)
                @intFromEnum(Group.crypto)
            else if (top & 0b1000 != 0)
                @intFromEnum(Group.unallocated)
            else if (top == 0b0101)
                tag_simd_scalar_crypto
            else if (top & 1 != 0)
                tag_simd_scalar
            else if (top == 0b0100)
                tag_simd_vec_crypto
            else
                tag_simd_vec,
            else => unreachable,
        };
    }
    break :blk t;
};

pub fn route(inst: u32) Group {
    const tag = top7_table[inst >> 25];
    if (tag < 10) return @enumFromInt(tag);
    return switch (tag) {
        tag_simd_vec => routeSimdVec(inst),
        tag_simd_vec_crypto => routeSimdVecCrypto(inst),
        tag_simd_scalar => if (inst & 0xdfe0_8400 == 0x5e00_0400) .simd_move else .simd_arith,
        tag_simd_scalar_crypto => routeSimdScalarCrypto(inst),
        else => unreachable,
    };
}

fn routeSimdVecCrypto(inst: u32) Group {
    // Fast path for the two hottest vector classes (disjoint from AES).
    if (inst & 0x9f20_0400 == 0x0e20_0400) {
        return if (inst & 0x0000_f800 == 0x0000_1800) .simd_move else .simd_arith;
    }
    if (inst & 0x9f20_8400 == 0x0e00_8400) return .simd_arith;
    if (inst & 0xff3e_0c00 == 0x4e28_0800) return .crypto; // AES
    return routeSimdVecSlow(inst);
}

fn routeSimdVec(inst: u32) Group {
    if (inst & 0x9f20_0400 == 0x0e20_0400) {
        return if (inst & 0x0000_f800 == 0x0000_1800) .simd_move else .simd_arith;
    }
    if (inst & 0x9f20_8400 == 0x0e00_8400) return .simd_arith;
    return routeSimdVecSlow(inst);
}

inline fn routeSimdVecSlow(inst: u32) Group {
    if (inst & 0x9fe0_8400 == 0x0e00_0400) return .simd_move; // copy: DUP, INS, UMOV, SMOV
    if (inst & 0xbf20_8c00 == 0x0e00_0000) return .simd_move; // table lookup: TBL, TBX
    if (inst & 0xbf20_8c00 == 0x0e00_0800) return .simd_move; // permute: UZP, TRN, ZIP
    if (inst & 0xbf20_8400 == 0x2e00_0000) return .simd_move; // extract: EXT
    if (inst & 0x9ff8_0400 == 0x0f00_0400) return .simd_move; // modified immediate: MOVI, MVNI, ORR, BIC, FMOV
    return .simd_arith;
}

fn routeSimdScalarCrypto(inst: u32) Group {
    if (inst & 0xff20_8c00 == 0x5e00_0000) return .crypto; // three-register SHA
    if (inst & 0xff3e_0c00 == 0x5e28_0800) return .crypto; // two-register SHA
    if (inst & 0xdfe0_8400 == 0x5e00_0400) return .simd_move; // scalar copy: DUP element
    return .simd_arith;
}

fn execUnallocated(s: c.St, inst: u32) c.Error!c.Exit {
    return c.ill(s, inst);
}

const GroupExec = *const fn (c.St, u32) c.Error!c.Exit;

const exec_table: [@typeInfo(Group).@"enum".fields.len]GroupExec = blk: {
    var t: [@typeInfo(Group).@"enum".fields.len]GroupExec = undefined;
    t[@intFromEnum(Group.unallocated)] = &execUnallocated;
    t[@intFromEnum(Group.dp_imm)] = &dp_imm.exec;
    t[@intFromEnum(Group.branch)] = &branch.exec;
    t[@intFromEnum(Group.ldst)] = &ldst.exec;
    t[@intFromEnum(Group.simd_ldst)] = &simd_ldst.exec;
    t[@intFromEnum(Group.dp_reg)] = &dp_reg.exec;
    t[@intFromEnum(Group.fp)] = &fp.exec;
    t[@intFromEnum(Group.simd_move)] = &simd_move.exec;
    t[@intFromEnum(Group.simd_arith)] = &simd_arith.exec;
    t[@intFromEnum(Group.crypto)] = &crypto.exec;
    break :blk t;
};

/// Execute one fetched instruction at s.r.pc.
pub fn exec(s: c.St, inst: u32) c.Error!c.Exit {
    const e = try exec_table[@intFromEnum(route(inst))](s, inst);
    if (e == .next) s.r.pc +%= 4;
    return e;
}

/// Fetch and execute one instruction (pc must be 4-byte aligned).
pub fn step(s: c.St) c.Error!c.Exit {
    return exec(s, try s.m.fetch(s.r.pc));
}
