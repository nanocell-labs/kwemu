// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 nanocell-labs
//! Zero-allocation binary serializer for `ir.IrBuf` (`KWIR` v1).
//! See `docs/ir-wire-v1.md` for the frozen wire contract.

const std = @import("std");
const ir_mod = @import("ir.zig");

pub const magic: u32 = 0x5249574B; // "KWIR" LE
pub const version: u16 = 1;
pub const version_v2: u16 = 2;
pub const header_size: usize = 40;
pub const v2_header_size: usize = 32;
pub const v2_member_size: usize = 32;
pub const v2_max_members: usize = 32;
pub const v2_max_total_inst: usize = 4096;
pub const inst_size: usize = 12;

pub const flag_self_loop: u16 = 1 << 0;
pub const flag_has_mem: u16 = 1 << 1;
pub const flag_hw_mmu: u16 = 1 << 2;
pub const flag_no_budget: u16 = 1 << 3;
pub const flag_partial_handback: u16 = 1 << 4;
pub const flag_ro_sealed: u16 = 1 << 5;
pub const flag_up: u16 = 1 << 6;
pub const flag_mem32: u16 = 1 << 7;
pub const flag_fp_exact: u16 = 1 << 8;
pub const flag_pic_pc: u16 = 1 << 9;
/// Runtime (`tier.zig`) guarantees `left >= 128` on JIT entry (`!no_budget`, `!eager`),
/// allowing `kwemu-clif` to coalesce acyclic forward `cur_jl` budget checks onto
/// loop back-edges / check-points while preserving bit-exact `icount` and `CODE_DONE_STOP`.
pub const flag_coalesce_fwd_budget: u16 = 1 << 10;
/// `kwemu.zig` enforces exact OS page protections on `memory 1` (`cap_hw_mmu_guard_page`),
/// allowing `kwemu-clif` to omit per-access `hw_perm` / `LoopPage` software checks and
/// recover `PROT_NONE`/`PROT_READ` hardware faults via the `SIGBUS`/`SIGSEGV` trap table.
pub const flag_hw_mmu_guard_page: u16 = 1 << 11;

/// Returns true iff `op` is a scalar or vector FP arithmetic/conversion/compare
/// op that requires ARMv8 bit-exact FPCR/FPSR guards when emitted with
/// `fl.side_fx` (`!e.fast_fp`).
pub inline fn isExactFpOp(op: ir_mod.Op) bool {
    return switch (op) {
        .fadd, .fsub, .fmul, .fdiv, .fsqrt, .fma, .fcvt, .fcvt_from_int, .fcvt_to_int, .flags_fcmp,
        .vfp_bin, .vfp_fma, .vfp_un => true,
        else => false,
    };
}

pub const Meta = struct {
    flags: u16 = 0,
    n_insn: u16 = 0,
    end_pc_offset: u16 = 0,
    start_pc_offset: u16 = 0,
    handback_op: u16 = 0,
    hw_perm_off: u32 = 0,
    pc_base: u64 = 0,
    read_mask: u32 = 0,
    write_mask: u32 = 0,
};

pub const RegionMeta = struct {
    flags: u16 = 0,
    n_members: u16 = 0,
    hw_perm_off: u32 = 0,
    pc_base: u64 = 0,
    cur_entry_off: u32 = 0,
    cur_off: u32 = 0,
};

pub const MemberMeta = struct {
    flags: u16 = 0,
    n_insn: u16 = 0,
    end_pc_offset: u16 = 0,
    handback_op: u16 = 0,
    expected_op: u32 = 0,
    start_pc: u64 = 0,
    block_off: u32 = 0,
};

pub const EncodedMember = struct {
    written: usize,
    n_inst: u16,
    n_imm: u16,
    has_mem: bool,
    has_fp_exact: bool,
};

pub const EncodeError = error{
    Overflow,
    BufferTooSmall,
    UnsupportedOp,
};

/// Upper-bound byte length required to encode `buf` (before dead/nop compaction).
pub inline fn maxEncodedLen(buf: *const ir_mod.IrBuf) usize {
    return header_size + @as(usize, buf.n_imm) * 8 + @as(usize, buf.len) * inst_size;
}

/// Exact byte length required to encode `buf` after stripping dead/nop instructions.
pub fn encodedLen(buf: *const ir_mod.IrBuf) usize {
    var live_count: usize = 0;
    for (buf.insts[0..buf.len]) |inst| {
        if (inst.fl.dead or inst.op == .nop) continue;
        live_count += 1;
    }
    return header_size + @as(usize, buf.n_imm) * 8 + live_count * inst_size;
}

/// Encode a single optimized `IrBuf` member into `out`, compacting out dead/nop
/// instructions and remapping all surviving SSA `Val` operands in strict SSA order.
/// Returns the number of bytes written. Fails with `error.UnsupportedOp` if
/// the member contains a `legacy_op` barrier (caller falls back to Wasm).
pub fn encode(buf: *const ir_mod.IrBuf, meta: Meta, out: []u8) EncodeError!usize {
    if (buf.overflow) return error.Overflow;
    if (buf.len > ir_mod.max_inst or buf.n_imm > ir_mod.max_imm) return error.Overflow;

    // Pass 1: reject legacy_op (and hw_mmu memory ops without hw_perm_off)
    // and build dense SSA remap table stripping dead/nop instructions.
    // When `flag_hw_mmu` is 0, memory/atomic ops use Software D-TLB mode.
    var flags = meta.flags;
    const allow_mem = (flags & flag_hw_mmu) == 0 or meta.hw_perm_off != 0;
    var remap: [ir_mod.max_inst]u16 = undefined;
    var live_count: u16 = 0;
    for (buf.insts[0..buf.len], 0..) |inst, i| {
        if (inst.fl.dead or inst.op == .nop) continue;
        if (inst.op == .legacy_op) return error.UnsupportedOp;
        if (inst.op == .mem_load or inst.op == .mem_store or
            inst.op == .mem_load_v or inst.op == .mem_store_v or
            inst.op == .atomic_load or inst.op == .atomic_store or
            inst.op == .atomic_rmw or inst.op == .atomic_cas)
        {
            if (!allow_mem) return error.UnsupportedOp;
            flags |= flag_has_mem;
        }
        if (isExactFpOp(inst.op) and inst.fl.side_fx) {
            flags |= flag_fp_exact;
        }
        remap[i] = live_count;
        live_count += 1;
    }

    const total = header_size + @as(usize, buf.n_imm) * 8 + @as(usize, live_count) * inst_size;
    if (out.len < total) return error.BufferTooSmall;

    // Header (40 bytes, little-endian).
    writeU32(out[0..4], magic);
    writeU16(out[4..6], version);
    writeU16(out[6..8], flags);
    writeU16(out[8..10], live_count);
    writeU16(out[10..12], buf.n_imm);
    writeU16(out[12..14], meta.n_insn);
    writeU16(out[14..16], meta.end_pc_offset);
    writeU64(out[16..24], meta.pc_base);
    writeU16(out[24..26], meta.start_pc_offset);
    writeU16(out[26..28], meta.handback_op);
    writeU32(out[28..32], meta.hw_perm_off);
    writeU32(out[32..36], meta.read_mask);
    writeU32(out[36..40], meta.write_mask);

    var off: usize = header_size;

    // Immediate pool (`n_imm * 8` bytes).
    for (buf.imm64[0..buf.n_imm]) |imm| {
        writeU64(out[off .. off + 8], imm);
        off += 8;
    }

    // Pass 2: compacted instruction stream (`live_count * 12` bytes) with remapped SSA operands.
    for (buf.insts[0..buf.len]) |inst| {
        if (inst.fl.dead or inst.op == .nop) continue;
        const a: u16 = if (ir_mod.IrBuf.hasA(inst.op) and inst.a != ir_mod.no_val) remap[inst.a] else inst.a;
        const b: u16 = if (ir_mod.IrBuf.hasB(inst.op) and inst.b != ir_mod.no_val) remap[inst.b] else inst.b;
        const c: u16 = if (ir_mod.IrBuf.hasC(inst.op) and inst.c != ir_mod.no_val) remap[inst.c] else inst.c;
        out[off + 0] = @intFromEnum(inst.op);
        out[off + 1] = @intFromEnum(inst.ty);
        out[off + 2] = @bitCast(inst.fl);
        out[off + 3] = inst.aux;
        writeU16(out[off + 4 .. off + 6], a);
        writeU16(out[off + 6 .. off + 8], b);
        writeU16(out[off + 8 .. off + 10], c);
        writeU16(out[off + 10 .. off + 12], inst.aux16);
        off += inst_size;
    }

    std.debug.assert(off == total);
    return off;
}

/// Compact-encode one member's `(imm64[], insts[])` payload for `KWIR` v2.
pub fn encodeMemberPayload(buf: *const ir_mod.IrBuf, allow_mem: bool, out: []u8) EncodeError!EncodedMember {
    if (buf.overflow) return error.Overflow;
    if (buf.len > ir_mod.max_inst or buf.n_imm > ir_mod.max_imm) return error.Overflow;

    var has_mem = false;
    var has_fp_exact = false;
    var remap: [ir_mod.max_inst]u16 = undefined;
    var live_count: u16 = 0;
    for (buf.insts[0..buf.len], 0..) |inst, i| {
        if (inst.fl.dead or inst.op == .nop) continue;
        if (inst.op == .legacy_op) return error.UnsupportedOp;
        if (inst.op == .mem_load or inst.op == .mem_store or
            inst.op == .mem_load_v or inst.op == .mem_store_v or
            inst.op == .atomic_load or inst.op == .atomic_store or
            inst.op == .atomic_rmw or inst.op == .atomic_cas)
        {
            if (!allow_mem) return error.UnsupportedOp;
            has_mem = true;
        }
        if (isExactFpOp(inst.op) and inst.fl.side_fx) {
            has_fp_exact = true;
        }
        remap[i] = live_count;
        live_count += 1;
    }

    const total = @as(usize, buf.n_imm) * 8 + @as(usize, live_count) * inst_size;
    if (out.len < total) return error.BufferTooSmall;

    var off: usize = 0;
    for (buf.imm64[0..buf.n_imm]) |imm| {
        writeU64(out[off .. off + 8], imm);
        off += 8;
    }
    for (buf.insts[0..buf.len]) |inst| {
        if (inst.fl.dead or inst.op == .nop) continue;
        const a: u16 = if (ir_mod.IrBuf.hasA(inst.op) and inst.a != ir_mod.no_val) remap[inst.a] else inst.a;
        const b: u16 = if (ir_mod.IrBuf.hasB(inst.op) and inst.b != ir_mod.no_val) remap[inst.b] else inst.b;
        const c: u16 = if (ir_mod.IrBuf.hasC(inst.op) and inst.c != ir_mod.no_val) remap[inst.c] else inst.c;
        out[off + 0] = @intFromEnum(inst.op);
        out[off + 1] = @intFromEnum(inst.ty);
        out[off + 2] = @bitCast(inst.fl);
        out[off + 3] = inst.aux;
        writeU16(out[off + 4 .. off + 6], a);
        writeU16(out[off + 6 .. off + 8], b);
        writeU16(out[off + 8 .. off + 10], c);
        writeU16(out[off + 10 .. off + 12], inst.aux16);
        off += inst_size;
    }
    std.debug.assert(off == total);
    return .{
        .written = total,
        .n_inst = live_count,
        .n_imm = buf.n_imm,
        .has_mem = has_mem,
        .has_fp_exact = has_fp_exact,
    };
}

/// Write the 32-byte `KWIR` v2 region header at `out[0..32]`.
pub fn writeRegionHeader(meta: RegionMeta, out: []u8) void {
    std.debug.assert(out.len >= v2_header_size);
    writeU32(out[0..4], magic);
    writeU16(out[4..6], version_v2);
    writeU16(out[6..8], meta.flags);
    writeU16(out[8..10], meta.n_members);
    writeU16(out[10..12], 0); // reserved
    writeU32(out[12..16], meta.hw_perm_off);
    writeU64(out[16..24], meta.pc_base);
    writeU32(out[24..28], meta.cur_entry_off);
    writeU32(out[28..32], meta.cur_off);
}

/// Write the 32-byte `KWIR` v2 `MemberDesc` for member `idx` at `out[32 + idx * 32 ..]`.
pub fn writeMemberDesc(idx: usize, meta: MemberMeta, n_inst: u16, n_imm: u16, stream_off: u32, out: []u8) void {
    const base = v2_header_size + idx * v2_member_size;
    std.debug.assert(out.len >= base + v2_member_size);
    writeU16(out[base + 0 .. base + 2], meta.flags);
    writeU16(out[base + 2 .. base + 4], n_inst);
    writeU16(out[base + 4 .. base + 6], n_imm);
    writeU16(out[base + 6 .. base + 8], meta.n_insn);
    writeU16(out[base + 8 .. base + 10], meta.end_pc_offset);
    writeU16(out[base + 10 .. base + 12], meta.handback_op);
    writeU32(out[base + 12 .. base + 16], meta.expected_op);
    writeU64(out[base + 16 .. base + 24], meta.start_pc);
    writeU32(out[base + 24 .. base + 28], meta.block_off);
    writeU32(out[base + 28 .. base + 32], stream_off);
}

/// Returns true iff `buf` holds a `KWIR` v2 region header matching `n_members`.
pub fn isV2Region(buf: []const u8, n_members: usize) bool {
    if (n_members == 0 or n_members > v2_max_members) return false;
    if (buf.len < v2_header_size + n_members * v2_member_size) return false;
    return std.mem.readInt(u32, buf[0..4], .little) == magic and
        std.mem.readInt(u16, buf[4..6], .little) == version_v2 and
        std.mem.readInt(u16, buf[8..10], .little) == n_members;
}

/// Patch `MemberDesc[idx].expected_op` in an encoded `KWIR` v2 buffer after
/// `cpu.tenure()` assigns final tenured `Block.op` indices.
pub fn patchMemberExpectedOp(buf: []u8, idx: usize, expected_op: u32) void {
    const off = v2_header_size + idx * v2_member_size + 12;
    std.debug.assert(buf.len >= off + 4);
    writeU32(buf[off .. off + 4], expected_op);
}

inline fn writeU16(dst: []u8, v: u16) void {
    std.mem.writeInt(u16, dst[0..2], v, .little);
}

inline fn writeU32(dst: []u8, v: u32) void {
    std.mem.writeInt(u32, dst[0..4], v, .little);
}

inline fn writeU64(dst: []u8, v: u64) void {
    std.mem.writeInt(u64, dst[0..8], v, .little);
}

test "ir_wire encodes pure ALU + flags + branch member" {
    var buf: ir_mod.IrBuf = .{};
    buf.reset();
    const x0 = buf.getX(0);
    const k1 = buf.k64(1);
    const sum = buf.bin(.add64, .i64, x0, k1);
    _ = buf.setX(0, sum);
    const fl = buf.bin(.flags_sub, .flags, sum, buf.k64(10));
    const cond = buf.append(.{ .op = .test_cond, .ty = .i32, .a = fl, .aux16 = 0x0002 });
    const tgt = buf.addImm(0x4000_1000);
    _ = buf.append(.{ .op = .term_cond, .ty = .void, .fl = .{ .side_fx = true }, .a = cond, .aux = 4, .aux16 = tgt });

    var out: [512]u8 = undefined;
    const n = try encode(&buf, .{ .n_insn = 5, .end_pc_offset = 0x100, .pc_base = 0x4000_0000, .read_mask = 1, .write_mask = 1 }, &out);
    try std.testing.expectEqual(header_size + 3 * 8 + 8 * 12, n);
    try std.testing.expectEqual(magic, std.mem.readInt(u32, out[0..4], .little));
    try std.testing.expectEqual(version, std.mem.readInt(u16, out[4..6], .little));
    try std.testing.expectEqual(@as(u16, 8), std.mem.readInt(u16, out[8..10], .little));
    try std.testing.expectEqual(@as(u16, 3), std.mem.readInt(u16, out[10..12], .little));
    try std.testing.expectEqual(@as(u16, 0x100), std.mem.readInt(u16, out[14..16], .little));
}

test "ir_wire rejects legacy_op cleanly" {
    var buf: ir_mod.IrBuf = .{};
    buf.reset();
    _ = buf.append(.{ .op = .legacy_op, .ty = .void, .fl = .{ .side_fx = true }, .aux = 0 });
    var out: [128]u8 = undefined;
    try std.testing.expectError(error.UnsupportedOp, encode(&buf, .{}, &out));
}

test "ir_wire compacts dead and nop instructions and remaps SSA operands" {
    var buf: ir_mod.IrBuf = .{};
    buf.reset();

    // 0: nop (stripped)
    _ = buf.append(.{ .op = .nop, .ty = .void });
    // 1 -> 0: get_x(0)
    const x0 = buf.getX(0);
    // 2: dead get_x(1) (stripped)
    const dead_x1 = buf.getX(1);
    buf.insts[dead_x1].fl.dead = true;
    // 3 -> 1: k32(0x1234_5678) - immediate payload in a/b must NOT be remapped
    const kc32 = buf.k32(0x1234_5678);
    // 4: dead add64 (stripped)
    const dead_add = buf.bin(.add64, .i64, x0, dead_x1);
    buf.insts[dead_add].fl.dead = true;
    // 5 -> 2: k64(42)
    const k42 = buf.k64(42);
    // 6 -> 3: add64(x0 [->0], k42 [->2])
    const sum = buf.bin(.add64, .i64, x0, k42);
    // 7: nop (stripped)
    _ = buf.append(.{ .op = .nop, .ty = .void });
    // 8 -> 4: sel64(sum [->3], k42 [->2], kc32 [->1]) - tests a, b, and c remapping
    const chosen = buf.tri(.sel64, .i64, sum, k42, kc32);
    // 9 -> 5: set_x(0, chosen [->4])
    _ = buf.setX(0, chosen);

    try std.testing.expectEqual(@as(u16, 10), buf.len);
    try std.testing.expectEqual(header_size + 1 * 8 + 6 * inst_size, encodedLen(&buf));

    var out: [512]u8 = undefined;
    const n = try encode(&buf, .{ .n_insn = 3, .pc_base = 0x1000 }, &out);
    try std.testing.expectEqual(header_size + 1 * 8 + 6 * inst_size, n);
    try std.testing.expectEqual(@as(u16, 6), std.mem.readInt(u16, out[8..10], .little));
    try std.testing.expectEqual(@as(u16, 1), std.mem.readInt(u16, out[10..12], .little));

    const inst_base = header_size + 1 * 8;
    const readInst = struct {
        fn at(bytes: []const u8, idx: usize) struct { op: ir_mod.Op, a: u16, b: u16, c: u16 } {
            const p = bytes[idx * inst_size ..][0..inst_size];
            return .{
                .op = @enumFromInt(p[0]),
                .a = std.mem.readInt(u16, p[4..6], .little),
                .b = std.mem.readInt(u16, p[6..8], .little),
                .c = std.mem.readInt(u16, p[8..10], .little),
            };
        }
    }.at;

    const inst0 = readInst(out[inst_base..], 0);
    const inst1 = readInst(out[inst_base..], 1);
    const inst2 = readInst(out[inst_base..], 2);
    const inst3 = readInst(out[inst_base..], 3);
    const inst4 = readInst(out[inst_base..], 4);
    const inst5 = readInst(out[inst_base..], 5);

    try std.testing.expectEqual(ir_mod.Op.get_x, inst0.op);
    try std.testing.expectEqual(ir_mod.Op.k32, inst1.op);
    try std.testing.expectEqual(@as(u16, 0x5678), inst1.a);
    try std.testing.expectEqual(@as(u16, 0x1234), inst1.b);
    try std.testing.expectEqual(ir_mod.Op.k64, inst2.op);

    try std.testing.expectEqual(ir_mod.Op.add64, inst3.op);
    try std.testing.expectEqual(@as(u16, 0), inst3.a);
    try std.testing.expectEqual(@as(u16, 2), inst3.b);
    try std.testing.expect(inst3.a < 3 and inst3.b < 3);

    try std.testing.expectEqual(ir_mod.Op.sel64, inst4.op);
    try std.testing.expectEqual(@as(u16, 3), inst4.a);
    try std.testing.expectEqual(@as(u16, 2), inst4.b);
    try std.testing.expectEqual(@as(u16, 1), inst4.c);
    try std.testing.expect(inst4.a < 4 and inst4.b < 4 and inst4.c < 4);

    try std.testing.expectEqual(ir_mod.Op.set_x, inst5.op);
    try std.testing.expectEqual(@as(u16, 4), inst5.a);
    try std.testing.expectEqual(ir_mod.no_val, inst5.b);
    try std.testing.expectEqual(ir_mod.no_val, inst5.c);
}

test "ir_wire v2 encodes 2-member region header, descriptors, and contiguous streams" {
    var b0: ir_mod.IrBuf = .{};
    b0.reset();
    const x0 = b0.getX(0);
    const k1 = b0.k64(1);
    const s0 = b0.bin(.add64, .i64, x0, k1);
    _ = b0.setX(0, s0);

    var b1: ir_mod.IrBuf = .{};
    b1.reset();
    const x1 = b1.getX(0);
    const k2 = b1.k64(2);
    const s1 = b1.bin(.add64, .i64, x1, k2);
    _ = b1.setX(0, s1);

    var out: [512]u8 = undefined;
    var cur: usize = v2_header_size + 2 * v2_member_size;
    const p0 = try encodeMemberPayload(&b0, false, out[cur..]);
    writeMemberDesc(0, .{ .n_insn = 2, .end_pc_offset = 8, .start_pc = 0x4000_0000, .block_off = 64 }, p0.n_inst, p0.n_imm, @intCast(cur), &out);
    cur += p0.written;
    const p1 = try encodeMemberPayload(&b1, false, out[cur..]);
    writeMemberDesc(1, .{ .n_insn = 2, .end_pc_offset = 8, .start_pc = 0x4000_0008, .block_off = 128 }, p1.n_inst, p1.n_imm, @intCast(cur), &out);
    cur += p1.written;
    writeRegionHeader(.{
        .flags = flag_ro_sealed,
        .n_members = 2,
        .hw_perm_off = 128,
        .pc_base = 0x4000_0000,
        .cur_entry_off = 256,
        .cur_off = 264,
    }, &out);

    try std.testing.expectEqual(magic, std.mem.readInt(u32, out[0..4], .little));
    try std.testing.expectEqual(version_v2, std.mem.readInt(u16, out[4..6], .little));
    try std.testing.expectEqual(flag_ro_sealed, std.mem.readInt(u16, out[6..8], .little));
    try std.testing.expectEqual(@as(u16, 2), std.mem.readInt(u16, out[8..10], .little));
    try std.testing.expectEqual(@as(u32, v2_header_size + 2 * v2_member_size), std.mem.readInt(u32, out[32 + 28 .. 32 + 32], .little));
    try std.testing.expectEqual(@as(u32, @intCast(v2_header_size + 2 * v2_member_size + p0.written)), std.mem.readInt(u32, out[64 + 28 .. 64 + 32], .little));
}

test "ir_wire v2 non-ro_sealed region leaves flag_ro_sealed clear and patches expected_op" {
    var b0: ir_mod.IrBuf = .{};
    b0.reset();
    _ = b0.setX(0, b0.bin(.add64, .i64, b0.getX(0), b0.k64(1)));

    var b1: ir_mod.IrBuf = .{};
    b1.reset();
    _ = b1.setX(1, b1.bin(.add64, .i64, b1.getX(1), b1.k64(2)));

    var out: [512]u8 = undefined;
    var cur: usize = v2_header_size + 2 * v2_member_size;
    const p0 = try encodeMemberPayload(&b0, false, out[cur..]);
    writeMemberDesc(0, .{ .n_insn = 2, .end_pc_offset = 8, .expected_op = 11, .start_pc = 0x5000_0000, .block_off = 48 }, p0.n_inst, p0.n_imm, @intCast(cur), &out);
    cur += p0.written;
    const p1 = try encodeMemberPayload(&b1, false, out[cur..]);
    writeMemberDesc(1, .{ .n_insn = 2, .end_pc_offset = 8, .expected_op = 22, .start_pc = 0x5000_0008, .block_off = 96 }, p1.n_inst, p1.n_imm, @intCast(cur), &out);
    cur += p1.written;
    writeRegionHeader(.{
        .flags = flag_up | flag_mem32,
        .n_members = 2,
        .hw_perm_off = 128,
        .pc_base = 0x5000_0000,
        .cur_entry_off = 256,
        .cur_off = 264,
    }, &out);

    try std.testing.expect(isV2Region(out[0..cur], 2));
    try std.testing.expect(!isV2Region(out[0..cur], 1));
    try std.testing.expect((std.mem.readInt(u16, out[6..8], .little) & flag_ro_sealed) == 0);
    try std.testing.expectEqual(@as(u32, 11), std.mem.readInt(u32, out[32 + 12 .. 32 + 16], .little));
    try std.testing.expectEqual(@as(u32, 22), std.mem.readInt(u32, out[64 + 12 .. 64 + 16], .little));

    // Simulate post-tenure patching in `jitcore.install()`.
    patchMemberExpectedOp(out[0..cur], 0, 0x0004_0001);
    patchMemberExpectedOp(out[0..cur], 1, 0x0004_0009);
    try std.testing.expectEqual(@as(u32, 0x0004_0001), std.mem.readInt(u32, out[32 + 12 .. 32 + 16], .little));
    try std.testing.expectEqual(@as(u32, 0x0004_0009), std.mem.readInt(u32, out[64 + 12 .. 64 + 16], .little));
    // Neighboring fields (`handback_op` at +10, `start_pc` at +16) must stay intact.
    try std.testing.expectEqual(@as(u16, 0), std.mem.readInt(u16, out[32 + 10 .. 32 + 12], .little));
    try std.testing.expectEqual(@as(u64, 0x5000_0000), std.mem.readInt(u64, out[32 + 16 .. 32 + 24], .little));
    try std.testing.expectEqual(@as(u64, 0x5000_0008), std.mem.readInt(u64, out[64 + 16 .. 64 + 24], .little));
}

test "ir_wire sets flag_fp_exact for exact-checked FP ops in v1 and v2" {
    var buf: ir_mod.IrBuf = .{};
    buf.reset();
    const d0 = buf.append(.{ .op = .get_f64, .ty = .f64, .aux = 0 });
    const d1 = buf.append(.{ .op = .get_f64, .ty = .f64, .aux = 1 });
    const sum = buf.append(.{
        .op = .fadd,
        .ty = .f64,
        .fl = .{ .side_fx = true },
        .a = d0,
        .b = d1,
        .aux16 = 3,
    });
    _ = buf.append(.{ .op = .set_f64, .ty = .void, .fl = .{ .side_fx = true }, .aux = 0, .a = sum });
    const fl = buf.append(.{
        .op = .flags_fcmp,
        .ty = .flags,
        .fl = .{ .side_fx = true, .signed = true, .sub = false },
        .aux = 1,
        .a = sum,
        .b = d1,
        .aux16 = 4,
    });
    _ = buf.setNzcv(buf.un(.pack_nzcv, .i64, fl));

    var out: [512]u8 = undefined;
    const n = try encode(&buf, .{ .n_insn = 5, .pc_base = 0x4000_0000 }, &out);
    try std.testing.expect(n > header_size);
    const hdr_flags = std.mem.readInt(u16, out[6..8], .little);
    try std.testing.expect((hdr_flags & flag_fp_exact) != 0);

    var out2: [512]u8 = undefined;
    const em = try encodeMemberPayload(&buf, false, &out2);
    try std.testing.expect(em.has_fp_exact);
    try std.testing.expect(!em.has_mem);

    // Fast-FP ops (`fl.side_fx == false`) must NOT set `flag_fp_exact`.
    var fast_buf: ir_mod.IrBuf = .{};
    fast_buf.reset();
    const f0 = fast_buf.append(.{ .op = .get_f64, .ty = .f64, .aux = 0 });
    const f1 = fast_buf.append(.{ .op = .get_f64, .ty = .f64, .aux = 1 });
    const fsum = fast_buf.append(.{ .op = .fadd, .ty = .f64, .a = f0, .b = f1, .aux16 = 0 });
    _ = fast_buf.append(.{ .op = .set_f64, .ty = .void, .fl = .{ .side_fx = true }, .aux = 0, .a = fsum });
    _ = try encode(&fast_buf, .{ .n_insn = 1, .pc_base = 0x4000_0000 }, &out);
    try std.testing.expect((std.mem.readInt(u16, out[6..8], .little) & flag_fp_exact) == 0);
}

test "ir_wire encodes Wave 2B AdvSIMD ops, addImmPair, operand remapping, and exact vector FP" {
    var buf: ir_mod.IrBuf = .{};
    buf.reset();

    // Dead nop to force operand remapping.
    _ = buf.append(.{ .op = .nop, .ty = .void });
    const v0 = buf.append(.{ .op = .get_v, .ty = .v128, .aux = 0 }); // -> 0
    const v1 = buf.append(.{ .op = .get_v, .ty = .v128, .aux = 1 }); // -> 1
    const v2 = buf.append(.{ .op = .get_v, .ty = .v128, .aux = 2 }); // -> 2
    const pair_idx = buf.addImmPair(0x0706_0504_0302_0100, 0x1716_1514_1312_1110);
    // Dedup consecutive pair.
    try std.testing.expectEqual(pair_idx, buf.addImmPair(0x0706_0504_0302_0100, 0x1716_1514_1312_1110));
    const shuf = buf.append(.{ .op = .vshuffle, .ty = .v128, .a = v0, .b = v1, .aux16 = pair_idx }); // -> 3
    const dot = buf.append(.{ .op = .vdot, .ty = .v128, .aux = 0, .a = v2, .b = shuf, .c = v1 }); // -> 4
    const acr = buf.append(.{ .op = .vacross, .ty = .v128, .aux = 0 | (4 << 2), .a = dot }); // -> 5
    const qop = buf.append(.{ .op = .vq_bin, .ty = .v128, .fl = .{ .side_fx = true }, .aux = 1 | (7 << 2), .a = v0, .b = v1, .c = v2 }); // -> 6
    const fma = buf.append(.{ .op = .vfp_fma, .ty = .v128, .fl = .{ .side_fx = true }, .aux = 0, .a = v0, .b = v1, .c = acr, .aux16 = 7 }); // -> 7
    _ = buf.append(.{ .op = .set_v, .ty = .void, .fl = .{ .side_fx = true }, .aux = 0, .a = fma }); // -> 8
    _ = buf.append(.{ .op = .set_v, .ty = .void, .fl = .{ .side_fx = true }, .aux = 1, .a = qop }); // -> 9

    var out: [512]u8 = undefined;
    const n = try encode(&buf, .{ .n_insn = 5, .pc_base = 0x4000_0000 }, &out);
    try std.testing.expectEqual(header_size + 2 * 8 + 10 * inst_size, n);
    try std.testing.expect((std.mem.readInt(u16, out[6..8], .little) & flag_fp_exact) != 0);
    // Verify remapped `vdot` operands (a=2, b=3, c=1) at compacted index 4.
    const inst_base = header_size + 2 * 8;
    const p4 = out[inst_base + 4 * inst_size ..][0..inst_size];
    try std.testing.expectEqual(@intFromEnum(ir_mod.Op.vdot), p4[0]);
    try std.testing.expectEqual(@as(u16, 2), std.mem.readInt(u16, p4[4..6], .little));
    try std.testing.expectEqual(@as(u16, 3), std.mem.readInt(u16, p4[6..8], .little));
    try std.testing.expectEqual(@as(u16, 1), std.mem.readInt(u16, p4[8..10], .little));
}

test "ir_wire encodes vsha256 (opcode 122) for 2-op and 3-op forms with SSA remapping" {
    try std.testing.expectEqual(@as(u8, 122), @intFromEnum(ir_mod.Op.vsha256));

    var buf: ir_mod.IrBuf = .{};
    buf.reset();

    // Dead nop shifts SSA indices so remapping of a/b/c (and preservation of no_val) is exercised.
    _ = buf.append(.{ .op = .nop, .ty = .void });
    const v0 = buf.append(.{ .op = .get_v, .ty = .v128, .aux = 0 }); // -> 0
    const v1 = buf.append(.{ .op = .get_v, .ty = .v128, .aux = 1 }); // -> 1
    const v2 = buf.append(.{ .op = .get_v, .ty = .v128, .aux = 2 }); // -> 2
    const h = buf.append(.{ .op = .vsha256, .ty = .v128, .aux = 0, .a = v0, .b = v1, .c = v2 }); // -> 3 (SHA256H)
    const h2 = buf.append(.{ .op = .vsha256, .ty = .v128, .aux = 1, .a = h, .b = v1, .c = v2 }); // -> 4 (SHA256H2)
    const su0 = buf.append(.{ .op = .vsha256, .ty = .v128, .aux = 2, .a = h2, .b = v1, .c = ir_mod.no_val }); // -> 5 (SHA256SU0)
    const su1 = buf.append(.{ .op = .vsha256, .ty = .v128, .aux = 3, .a = su0, .b = v1, .c = v2 }); // -> 6 (SHA256SU1)
    _ = buf.append(.{ .op = .set_v, .ty = .void, .fl = .{ .side_fx = true }, .aux = 0, .a = su1 }); // -> 7

    var out: [512]u8 = undefined;
    const n = try encode(&buf, .{ .n_insn = 4, .pc_base = 0x4000_0000 }, &out);
    try std.testing.expectEqual(header_size + 8 * inst_size, n);
    try std.testing.expectEqual(@as(u16, 0), std.mem.readInt(u16, out[6..8], .little)); // pure, no mem, no exact FP

    const p3 = out[header_size + 3 * inst_size ..][0..inst_size];
    try std.testing.expectEqual(@as(u8, 122), p3[0]);
    try std.testing.expectEqual(@intFromEnum(ir_mod.Ty.v128), p3[1]);
    try std.testing.expectEqual(@as(u8, 0), p3[2]); // pure (side_fx == false)
    try std.testing.expectEqual(@as(u8, 0), p3[3]); // SHA256H
    try std.testing.expectEqual(@as(u16, 0), std.mem.readInt(u16, p3[4..6], .little));
    try std.testing.expectEqual(@as(u16, 1), std.mem.readInt(u16, p3[6..8], .little));
    try std.testing.expectEqual(@as(u16, 2), std.mem.readInt(u16, p3[8..10], .little));

    const p5 = out[header_size + 5 * inst_size ..][0..inst_size];
    try std.testing.expectEqual(@as(u8, 122), p5[0]);
    try std.testing.expectEqual(@as(u8, 2), p5[3]); // SHA256SU0
    try std.testing.expectEqual(@as(u16, 4), std.mem.readInt(u16, p5[4..6], .little));
    try std.testing.expectEqual(@as(u16, 1), std.mem.readInt(u16, p5[6..8], .little));
    try std.testing.expectEqual(ir_mod.no_val, std.mem.readInt(u16, p5[8..10], .little));

    const p6 = out[header_size + 6 * inst_size ..][0..inst_size];
    try std.testing.expectEqual(@as(u8, 122), p6[0]);
    try std.testing.expectEqual(@as(u8, 3), p6[3]); // SHA256SU1
    try std.testing.expectEqual(@as(u16, 5), std.mem.readInt(u16, p6[4..6], .little));
    try std.testing.expectEqual(@as(u16, 1), std.mem.readInt(u16, p6[6..8], .little));
    try std.testing.expectEqual(@as(u16, 2), std.mem.readInt(u16, p6[8..10], .little));
}
