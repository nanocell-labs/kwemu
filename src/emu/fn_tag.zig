// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//! Function-level provenance tagging (`"kwemu.fn"` Wasm custom section),
//! zero-allocation O(1) online function tracker (`FnTracker`), and tiered
//! function-size budget controller (`FnBudget`).
//!
//! Freestanding `wasm64`/`wasm32` compatible (zero heap allocation, zero
//! external imports beyond `std`). Designed to live inside `struct kw_cpu`
//! (`@sizeOf(FnTracker) <= 32 KiB`, no increase to `KW_CPU_SIZE == 9 MiB`) and
//! plug into `src/emu/jitcore.zig` right after `e.roSection()` without
//! shifting code-section offsets or invalidating `metadata.code.branch_hint`.
//!
//! Wire format (`"kwemu.fn"` v1, little-endian, 100% compatible with
//! `nanocell-os/src/wasm_os/super_jit.rs`):
//!   Wasm custom section framing:
//!     0x00                          (custom section id)
//!     uleb128(1 + 8 + payload_len)  (section content byte length)
//!     0x08                          (name length = 8)
//!     "kwemu.fn"                    (8 ASCII bytes)
//!     <payload>                     (32 + 8 * (n_members + n_internal_exits) bytes)
//!
//!   Payload layout (little-endian):
//!     [0..4]    magic: [4]u8 = "KWFN"
//!     [4]       version: u8 = 1
//!     [5]       flags: u8
//!                 bit 0 (0x01): flag_complete_fn
//!                 bit 1 (0x02): flag_fragment
//!                 bit 2 (0x04): flag_cold_outline
//!                 bit 3 (0x08): flag_ro_sealed
//!                 bits 4..7:    reserved (0 in v1)
//!     [6..8]    reserved: u16 = 0
//!     [8..16]   fn_entry_pc: u64
//!     [16..24]  entry_pc: u64
//!     [24..28]  insn_count: u32
//!     [28..30]  n_members: u16
//!     [30..32]  n_internal_exits: u16
//!     [32 .. 32 + 8*n_members]                      member_pcs: [n_members]u64
//!     [32 + 8*n_members .. 32 + 8*(n_m + n_exits)]  internal_exit_pcs: [n_internal_exits]u64

const std = @import("std");
const builtin = @import("builtin");

/// Wasm custom section name carrying function/fragment provenance.
pub const section_name: []const u8 = "kwemu.fn";
/// Payload magic bytes (`"KWFN"`).
pub const magic: [4]u8 = "KWFN".*;
/// Wire format version 1.
pub const format_version: u8 = 1;
/// Fixed payload header size in bytes (before `member_pcs` and `internal_exit_pcs`).
pub const header_size: usize = 32;

/// Flag bits in `FnMeta.flags`.
pub const flag_complete_fn: u8 = 1 << 0;
pub const flag_fragment: u8 = 1 << 1;
pub const flag_cold_outline: u8 = 1 << 2;
pub const flag_ro_sealed: u8 = 1 << 3;
pub const flag_known_mask: u8 = flag_complete_fn | flag_fragment | flag_cold_outline | flag_ro_sealed;

/// Fixed inline bounds for zero-allocation `FnMeta` encoding/decoding.
/// Covers `jitcore.max_members` (up to 32) and `SuperMergeBudget::max_fragments_per_fn` (32) with 2x headroom.
pub const max_meta_members: usize = 64;
pub const max_meta_internal_exits: usize = 64;

pub const EncodeError = error{
    BufferTooSmall,
    TooManyMembers,
    TooManyExits,
    UnsupportedVersion,
};

pub const DecodeError = error{
    Truncated,
    TrailingBytes,
    InvalidSectionId,
    InvalidUleb,
    WrongSectionName,
    BadMagic,
    UnsupportedVersion,
    TooManyMembers,
    TooManyExits,
    InvalidWasmHeader,
};

/// Decoded / ready-to-encode `"kwemu.fn"` custom section metadata.
/// Bounded, zero-allocation value type safe on stack or inside `struct kw_cpu`.
pub const FnMeta = struct {
    version: u8 = format_version,
    flags: u8 = 0,
    reserved: u16 = 0,
    fn_entry_pc: u64 = 0,
    entry_pc: u64 = 0,
    insn_count: u32 = 0,
    n_members: u16 = 0,
    n_internal_exits: u16 = 0,
    member_pcs: [max_meta_members]u64 = @splat(0),
    internal_exit_pcs: [max_meta_internal_exits]u64 = @splat(0),

    pub fn init(
        fn_entry_pc: u64,
        entry_pc: u64,
        insn_count: u32,
        flags: u8,
        member_slice: []const u64,
        exit_slice: []const u64,
    ) EncodeError!FnMeta {
        if (member_slice.len > max_meta_members) return error.TooManyMembers;
        if (exit_slice.len > max_meta_internal_exits) return error.TooManyExits;
        var m: FnMeta = .{
            .version = format_version,
            .flags = flags,
            .reserved = 0,
            .fn_entry_pc = fn_entry_pc,
            .entry_pc = entry_pc,
            .insn_count = insn_count,
            .n_members = @intCast(member_slice.len),
            .n_internal_exits = @intCast(exit_slice.len),
        };
        @memcpy(m.member_pcs[0..member_slice.len], member_slice);
        @memcpy(m.internal_exit_pcs[0..exit_slice.len], exit_slice);
        return m;
    }

    pub fn members(self: *const FnMeta) []const u64 {
        return self.member_pcs[0..self.n_members];
    }

    pub fn internalExits(self: *const FnMeta) []const u64 {
        return self.internal_exit_pcs[0..self.n_internal_exits];
    }

    pub fn isCompleteFn(self: *const FnMeta) bool {
        return (self.flags & flag_complete_fn) != 0;
    }

    pub fn isFragment(self: *const FnMeta) bool {
        return (self.flags & flag_fragment) != 0;
    }

    pub fn isColdOutline(self: *const FnMeta) bool {
        return (self.flags & flag_cold_outline) != 0;
    }

    pub fn isRoSealed(self: *const FnMeta) bool {
        return (self.flags & flag_ro_sealed) != 0;
    }

    /// Exact byte length of the `"kwemu.fn"` payload (`32 + 8 * (n_members + n_internal_exits)`).
    pub fn payloadLen(self: *const FnMeta) usize {
        return header_size + 8 * (@as(usize, self.n_members) + @as(usize, self.n_internal_exits));
    }

    /// Byte length of the Wasm custom section body (`uleb(name.len) + name + payload`).
    pub fn sectionContentLen(self: *const FnMeta) usize {
        return ulebLen(section_name.len) + section_name.len + self.payloadLen();
    }

    /// Total byte length of the complete Wasm custom section (`0x00 + uleb(content_len) + content`).
    pub fn encodedLen(self: *const FnMeta) usize {
        const content_len = self.sectionContentLen();
        return 1 + ulebLen(content_len) + content_len;
    }

    pub fn eql(a: *const FnMeta, b: *const FnMeta) bool {
        return a.version == b.version and
            a.flags == b.flags and
            a.reserved == b.reserved and
            a.fn_entry_pc == b.fn_entry_pc and
            a.entry_pc == b.entry_pc and
            a.insn_count == b.insn_count and
            a.n_members == b.n_members and
            a.n_internal_exits == b.n_internal_exits and
            std.mem.eql(u64, a.members(), b.members()) and
            std.mem.eql(u64, a.internalExits(), b.internalExits());
    }
};

/// Returns the byte length of `v` encoded as unsigned LEB128.
pub inline fn ulebLen(v0: usize) usize {
    var v = v0;
    var n: usize = 1;
    while (v >= 0x80) : (n += 1) v >>= 7;
    return n;
}

fn writeUleb(out: []u8, v0: usize) EncodeError!usize {
    var v = v0;
    var i: usize = 0;
    while (true) {
        if (i >= out.len) return error.BufferTooSmall;
        var byte: u8 = @intCast(v & 0x7f);
        v >>= 7;
        if (v != 0) byte |= 0x80;
        out[i] = byte;
        i += 1;
        if (v == 0) return i;
    }
}

const UlebRead = struct {
    value: u32,
    bytes: usize,
};

fn readUleb32(in: []const u8) DecodeError!UlebRead {
    var result: u32 = 0;
    var shift: u6 = 0;
    var i: usize = 0;
    while (i < 5) : (i += 1) {
        if (i >= in.len) return error.Truncated;
        const b = in[i];
        const low: u32 = b & 0x7f;
        if (shift == 28 and (low >> 4) != 0) return error.InvalidUleb;
        result |= low << @intCast(shift);
        if ((b & 0x80) == 0) return .{ .value = result, .bytes = i + 1 };
        shift += 7;
    }
    return error.InvalidUleb;
}

/// Encode ONLY the `"kwemu.fn"` payload (`"KWFN"` header + PC arrays) into `out_buf`.
/// Returns the number of bytes written (`32 + 8 * (n_members + n_internal_exits)`).
pub fn encodeFnPayload(out_buf: []u8, meta: FnMeta) EncodeError!usize {
    if (meta.version != format_version) return error.UnsupportedVersion;
    if (meta.n_members > max_meta_members) return error.TooManyMembers;
    if (meta.n_internal_exits > max_meta_internal_exits) return error.TooManyExits;

    const total = meta.payloadLen();
    if (out_buf.len < total) return error.BufferTooSmall;

    @memcpy(out_buf[0..4], &magic);
    out_buf[4] = format_version;
    out_buf[5] = meta.flags;
    std.mem.writeInt(u16, out_buf[6..8], 0, .little);
    std.mem.writeInt(u64, out_buf[8..16], meta.fn_entry_pc, .little);
    std.mem.writeInt(u64, out_buf[16..24], meta.entry_pc, .little);
    std.mem.writeInt(u32, out_buf[24..28], meta.insn_count, .little);
    std.mem.writeInt(u16, out_buf[28..30], meta.n_members, .little);
    std.mem.writeInt(u16, out_buf[30..32], meta.n_internal_exits, .little);

    var off: usize = header_size;
    for (meta.members()) |pc| {
        std.mem.writeInt(u64, out_buf[off..][0..8], pc, .little);
        off += 8;
    }
    for (meta.internalExits()) |pc| {
        std.mem.writeInt(u64, out_buf[off..][0..8], pc, .little);
        off += 8;
    }
    std.debug.assert(off == total);
    return total;
}

/// Decode a raw `"kwemu.fn"` payload (without Wasm custom-section framing).
pub fn decodeFnPayload(payload: []const u8) DecodeError!FnMeta {
    if (payload.len < header_size) return error.Truncated;
    if (!std.mem.eql(u8, payload[0..4], &magic)) return error.BadMagic;
    const ver = payload[4];
    if (ver != format_version) return error.UnsupportedVersion;

    const flags = payload[5];
    const reserved = std.mem.readInt(u16, payload[6..8], .little);
    const fn_entry_pc = std.mem.readInt(u64, payload[8..16], .little);
    const entry_pc = std.mem.readInt(u64, payload[16..24], .little);
    const insn_count = std.mem.readInt(u32, payload[24..28], .little);
    const n_members = std.mem.readInt(u16, payload[28..30], .little);
    const n_internal_exits = std.mem.readInt(u16, payload[30..32], .little);

    if (n_members > max_meta_members) return error.TooManyMembers;
    if (n_internal_exits > max_meta_internal_exits) return error.TooManyExits;

    const expected = header_size + 8 * (@as(usize, n_members) + @as(usize, n_internal_exits));
    if (payload.len < expected) return error.Truncated;
    if (payload.len > expected) return error.TrailingBytes;

    var meta: FnMeta = .{
        .version = ver,
        .flags = flags,
        .reserved = reserved,
        .fn_entry_pc = fn_entry_pc,
        .entry_pc = entry_pc,
        .insn_count = insn_count,
        .n_members = n_members,
        .n_internal_exits = n_internal_exits,
    };

    var off: usize = header_size;
    for (0..n_members) |i| {
        meta.member_pcs[i] = std.mem.readInt(u64, payload[off..][0..8], .little);
        off += 8;
    }
    for (0..n_internal_exits) |i| {
        meta.internal_exit_pcs[i] = std.mem.readInt(u64, payload[off..][0..8], .little);
        off += 8;
    }
    return meta;
}

/// Emit a complete Wasm Custom Section:
///   `0x00 <uleb128(1 + 8 + payload_len)> 0x08 "kwemu.fn" <payload>`
/// into `out_buf` and return the exact number of bytes written.
pub fn encodeFnSection(out_buf: []u8, meta: FnMeta) EncodeError!usize {
    if (meta.version != format_version) return error.UnsupportedVersion;
    if (meta.n_members > max_meta_members) return error.TooManyMembers;
    if (meta.n_internal_exits > max_meta_internal_exits) return error.TooManyExits;

    const content_len = meta.sectionContentLen();
    const total = 1 + ulebLen(content_len) + content_len;
    if (out_buf.len < total) return error.BufferTooSmall;

    var pos: usize = 0;
    out_buf[pos] = 0x00; // Wasm Custom Section ID
    pos += 1;
    pos += try writeUleb(out_buf[pos..], content_len);
    pos += try writeUleb(out_buf[pos..], section_name.len);
    @memcpy(out_buf[pos..][0..section_name.len], section_name);
    pos += section_name.len;
    pos += try encodeFnPayload(out_buf[pos..], meta);
    std.debug.assert(pos == total);
    return pos;
}

/// Decode a complete Wasm Custom Section produced by `encodeFnSection`.
pub fn decodeFnSection(sec_bytes: []const u8) DecodeError!FnMeta {
    if (sec_bytes.len == 0) return error.Truncated;
    if (sec_bytes[0] != 0x00) return error.InvalidSectionId;

    var pos: usize = 1;
    const sec_size = try readUleb32(sec_bytes[pos..]);
    pos += sec_size.bytes;

    const end = pos + @as(usize, sec_size.value);
    if (sec_bytes.len < end) return error.Truncated;
    if (sec_bytes.len > end) return error.TrailingBytes;

    const name_len = try readUleb32(sec_bytes[pos..end]);
    pos += name_len.bytes;
    const name_end = pos + @as(usize, name_len.value);
    if (name_end > end) return error.Truncated;
    if (!std.mem.eql(u8, sec_bytes[pos..name_end], section_name)) return error.WrongSectionName;
    pos = name_end;

    return decodeFnPayload(sec_bytes[pos..end]);
}

/// Walk a complete Wasm binary module (`\0asm\x01\0\0\0` + sections) and decode
/// the `"kwemu.fn"` custom section if present. Returns `null` for legacy modules
/// that do not carry a `"kwemu.fn"` custom section.
pub fn extractFnSectionFromModule(wasm_bytes: []const u8) DecodeError!?FnMeta {
    if (wasm_bytes.len < 8) return error.InvalidWasmHeader;
    if (!std.mem.eql(u8, wasm_bytes[0..8], "\x00asm\x01\x00\x00\x00")) {
        return error.InvalidWasmHeader;
    }

    var pos: usize = 8;
    while (pos < wasm_bytes.len) {
        const sec_start = pos;
        const sec_id = wasm_bytes[pos];
        pos += 1;
        const sec_size = try readUleb32(wasm_bytes[pos..]);
        pos += sec_size.bytes;
        const sec_end = pos + @as(usize, sec_size.value);
        if (sec_end > wasm_bytes.len) return error.Truncated;

        if (sec_id == 0x00) {
            const name_len = try readUleb32(wasm_bytes[pos..sec_end]);
            const name_start = pos + name_len.bytes;
            const name_end = name_start + @as(usize, name_len.value);
            if (name_end > sec_end) return error.Truncated;
            if (std.mem.eql(u8, wasm_bytes[name_start..name_end], section_name)) {
                return try decodeFnSection(wasm_bytes[sec_start..sec_end]);
            }
        }
        pos = sec_end;
    }
    return null;
}

// -----------------------------------------------------------------------------
// Zero-Allocation O(1) Online Function Tracker (`FnTracker`)
// -----------------------------------------------------------------------------

/// Static function address range `[start_pc, end_pc)` sourced from ELF
/// `.eh_frame` FDEs or `.symtab`/`.dynsym`.
pub const FnRange = struct {
    start_pc: u64 = 0,
    end_pc: u64 = 0,

    pub inline fn contains(self: FnRange, pc: u64) bool {
        return pc >= self.start_pc and pc < self.end_pc;
    }
};

/// Dynamic `block_pc -> fn_entry_pc` entry in the 4-way set-associative cache.
pub const BlockAssoc = struct {
    block_pc: u64 = 0,
    fn_entry_pc: u64 = 0,
};

/// Classification of a control-flow edge leaving a compiled region member.
pub const EdgeKind = enum(u8) {
    /// Direct/conditional branch or fallthrough (`B`, `B.cond`, `CBZ`/`CBNZ`,
    /// `TBZ`/`TBNZ`, or resolved `BR` jump-table arm).
    branch,
    /// Direct or resolved function call (`BL`, `BLR`). Target is a callee,
    /// not an intra-function exit.
    call,
    /// Function return (`RET`). Never an intra-function exit.
    ret,
    /// Explicit tail call (`B callee`). Never an intra-function exit.
    tail_call,
    /// Continuation address (`pc + 4`) after `BL`/`BLR`. Intra-function.
    call_return,
    /// Indirect branch (`BR xN`). When `target_pc == 0` (unresolved target),
    /// forces `RegionClass.fragment` because closure cannot be proved.
    indirect_branch,
    /// System call (`SVC`) or trap.
    syscall,
};

/// Outgoing control-flow edge descriptor for `FnTracker.classifyRegion`.
pub const ExitEdge = struct {
    target_pc: u64,
    kind: EdgeKind = .branch,
};

/// Result of classifying a compiled region relative to its owning function.
pub const RegionClass = enum(u8) {
    /// Region contains `fn_entry_pc` and has zero intra-function exits outside
    /// its `member_pcs` (all non-`BL`/non-`RET`/non-tail exits stay inside).
    complete_fn,
    /// Region is a partial fragment of `fn_entry_pc` (either missing the entry
    /// or has intra-function exits outside `member_pcs`).
    fragment,

    pub inline fn toFlag(self: RegionClass) u8 {
        return switch (self) {
            .complete_fn => flag_complete_fn,
            .fragment => flag_fragment,
        };
    }
};

/// Detailed region classification output including deduplicated `internal_exit_pcs`.
pub const RegionClassification = struct {
    class: RegionClass,
    n_internal_exits: u16 = 0,
    has_unresolved_indirect: bool = false,
    overflow_exits: bool = false,
    internal_exit_pcs: [max_meta_internal_exits]u64 = @splat(0),

    pub fn internalExits(self: *const RegionClassification) []const u64 {
        return self.internal_exit_pcs[0..self.n_internal_exits];
    }

    pub fn toFnMeta(
        self: *const RegionClassification,
        fn_entry_pc: u64,
        entry_pc: u64,
        insn_count: u32,
        member_pcs: []const u64,
        extra_flags: u8,
    ) EncodeError!FnMeta {
        const cleaned_extra = extra_flags & ~(flag_complete_fn | flag_fragment);
        const flags = cleaned_extra | self.class.toFlag();
        return FnMeta.init(
            fn_entry_pc,
            entry_pc,
            insn_count,
            flags,
            member_pcs,
            self.internalExits(),
        );
    }
};

/// Fixed-size, zero-allocation O(1) online function tracker (`<= 32 KiB`).
///
/// Tracks:
///   1. Known `BL` call targets (`call_targets`: 256 sets x 4 ways = 1,024 PCs, O(1))
///   2. Dynamic block-to-function associations (`block_map`: 256 sets x 4 ways = 1,024 entries, O(1))
///   3. Optional static ELF `.eh_frame`/`.symtab` `[start_pc, end_pc)` ranges
///      (`ranges`: 384 sorted non-overlapping ranges, O(1) min/max reject + <= 9-step binary search)
pub const FnTracker = struct {
    pub const call_sets: usize = 256;
    pub const call_ways: usize = 4;
    pub const call_cap: usize = call_sets * call_ways;

    pub const block_sets: usize = 256;
    pub const block_ways: usize = 4;
    pub const block_cap: usize = block_sets * block_ways;

    pub const range_cap: usize = 384;

    pub const Stats = struct {
        call_targets_noted: u32 = 0,
        ranges_registered: u32 = 0,
        blocks_associated: u32 = 0,
        propagated_edges: u32 = 0,
        classified_complete: u32 = 0,
        classified_fragment: u32 = 0,
        call_evictions: u32 = 0,
        block_evictions: u32 = 0,
    };

    call_targets: [call_sets][call_ways]u64 = @splat(@splat(0)),
    block_map: [block_sets][block_ways]BlockAssoc = @splat(@splat(.{})),
    ranges: [range_cap]FnRange = @splat(.{}),
    call_victim: [call_sets]u8 = @splat(0),
    block_victim: [block_sets]u8 = @splat(0),
    min_range_start: u64 = std.math.maxInt(u64),
    max_range_end: u64 = 0,
    n_ranges: u16 = 0,
    stats: Stats = .{},

    pub fn init() FnTracker {
        return .{};
    }

    /// Reset all dynamic and static tracking state (e.g. on `execve` / full cache flush).
    pub fn reset(self: *FnTracker) void {
        self.* = .{};
    }

    /// Reset only dynamic `BL` and block associations while preserving static `.eh_frame` ranges.
    pub fn resetDynamic(self: *FnTracker) void {
        self.call_targets = @splat(@splat(0));
        self.block_map = @splat(@splat(.{}));
        self.call_victim = @splat(0);
        self.block_victim = @splat(0);
        self.stats.call_targets_noted = 0;
        self.stats.blocks_associated = 0;
        self.stats.propagated_edges = 0;
        self.stats.call_evictions = 0;
        self.stats.block_evictions = 0;
    }

    inline fn hashPc(pc: u64) u64 {
        // Drop constant low 2 bits of 4-byte aligned AArch64 PCs and mix.
        var x = pc >> 2;
        x ^= x >> 30;
        x *%= 0xbf58476d1ce4e5b9;
        x ^= x >> 27;
        x *%= 0x94d049bb133111eb;
        x ^= x >> 31;
        return x;
    }

    /// Record a direct/resolved `BL` call target, marking `target_pc` as a known function entry.
    pub fn noteCallTarget(self: *FnTracker, target_pc: u64) void {
        if (target_pc == 0) return;

        const set: usize = @intCast(hashPc(target_pc) & (call_sets - 1));
        const ways = &self.call_targets[set];

        // Hit check + first empty slot check in a single 4-way scan.
        var empty_way: ?usize = null;
        for (ways, 0..) |entry, w| {
            if (entry == target_pc) {
                self.forceAssociateSelf(target_pc);
                return;
            }
            if (entry == 0 and empty_way == null) empty_way = w;
        }

        if (empty_way) |w| {
            ways[w] = target_pc;
        } else {
            const v: usize = self.call_victim[set] & (call_ways - 1);
            ways[v] = target_pc;
            self.call_victim[set] = @intCast((v + 1) & (call_ways - 1));
            self.stats.call_evictions +%= 1;
        }
        self.stats.call_targets_noted +%= 1;
        self.forceAssociateSelf(target_pc);
    }

    /// True if `pc` was explicitly observed as a `BL` call target.
    pub fn isCallTarget(self: *const FnTracker, pc: u64) bool {
        if (pc == 0) return false;
        const set: usize = @intCast(hashPc(pc) & (call_sets - 1));
        for (self.call_targets[set]) |entry| {
            if (entry == pc) return true;
        }
        return false;
    }

    /// True if `pc` is a known function entry (either via `noteCallTarget` or as the
    /// exact `start_pc` of a registered `.eh_frame`/`.symtab` range).
    pub fn isKnownFnEntry(self: *const FnTracker, pc: u64) bool {
        if (pc == 0) return false;
        if (self.isCallTarget(pc)) return true;
        if (self.lookupFnRange(pc)) |r| return r.start_pc == pc;
        return false;
    }

    /// Register a static ELF `.eh_frame` or `.symtab` function range `[start_pc, end_pc)`.
    /// Maintains sorted non-overlapping order for O(log N) lookup. Returns `false` if
    /// invalid, overlapping a different range, or capacity (`range_cap = 384`) is full.
    pub fn registerFnRange(self: *FnTracker, start_pc: u64, end_pc: u64) bool {
        if (start_pc == 0 or end_pc <= start_pc) return false;

        const n: usize = self.n_ranges;
        // Binary search for insertion position `lo` (first range with `start_pc >= arg`).
        var lo: usize = 0;
        var hi: usize = n;
        while (lo < hi) {
            const mid = lo + ((hi - lo) >> 1);
            if (self.ranges[mid].start_pc < start_pc) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }

        // Exact duplicate start_pc: extend end_pc if it does not collide with successor.
        if (lo < n and self.ranges[lo].start_pc == start_pc) {
            if (lo + 1 < n and end_pc > self.ranges[lo + 1].start_pc) return false;
            if (end_pc > self.ranges[lo].end_pc) {
                self.ranges[lo].end_pc = end_pc;
                if (end_pc > self.max_range_end) self.max_range_end = end_pc;
            }
            return true;
        }

        // Reject overlaps with predecessor or successor to preserve binary-search invariant.
        if (lo > 0 and self.ranges[lo - 1].end_pc > start_pc) return false;
        if (lo < n and end_pc > self.ranges[lo].start_pc) return false;
        if (n >= range_cap) return false;

        if (lo < n) {
            std.mem.copyBackwards(FnRange, self.ranges[lo + 1 .. n + 1], self.ranges[lo..n]);
        }
        self.ranges[lo] = .{ .start_pc = start_pc, .end_pc = end_pc };
        self.n_ranges += 1;
        if (start_pc < self.min_range_start) self.min_range_start = start_pc;
        if (end_pc > self.max_range_end) self.max_range_end = end_pc;
        self.stats.ranges_registered +%= 1;
        return true;
    }

    /// Look up the static `.eh_frame`/`.symtab` range containing `pc`, if any.
    pub fn lookupFnRange(self: *const FnTracker, pc: u64) ?FnRange {
        const n: usize = self.n_ranges;
        if (n == 0 or pc < self.min_range_start or pc >= self.max_range_end) return null;

        // Upper bound: first index with `ranges[idx].start_pc > pc`.
        var lo: usize = 0;
        var hi: usize = n;
        while (lo < hi) {
            const mid = lo + ((hi - lo) >> 1);
            if (self.ranges[mid].start_pc <= pc) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (lo == 0) return null;
        const cand = self.ranges[lo - 1];
        return if (cand.contains(pc)) cand else null;
    }

    /// Resolve the owning function entry PC for `pc` in O(1) bounded time:
    ///   1. Exact static `.eh_frame` / `.symtab` range (`r.start_pc`)
    ///   2. Known `BL` call target (`pc` itself)
    ///   3. Dynamic `block_map` association (`entry.fn_entry_pc`)
    ///   4. Fallback (`pc`)
    pub fn resolveFnEntry(self: *const FnTracker, pc: u64) u64 {
        if (pc == 0) return 0;
        if (self.lookupFnRange(pc)) |r| return r.start_pc;
        if (self.isCallTarget(pc)) return pc;

        const set: usize = @intCast(hashPc(pc) & (block_sets - 1));
        for (self.block_map[set]) |entry| {
            if (entry.block_pc == pc) return entry.fn_entry_pc;
        }
        return pc;
    }

    /// Associate `block_pc` with owning function `fn_entry_pc`.
    /// Guards against overwriting a known function entry (`BL` target or static
    /// range entry) or contradicting a static `.eh_frame` range.
    pub fn associateBlock(self: *FnTracker, block_pc: u64, fn_entry_pc: u64) void {
        if (block_pc == 0 or fn_entry_pc == 0) return;

        // Static `.eh_frame` range is authoritative.
        if (self.lookupFnRange(block_pc)) |r| {
            if (r.start_pc != fn_entry_pc) return;
        }
        // Never re-parent a known function entry to a different function (protects tail calls).
        if (block_pc != fn_entry_pc and self.isKnownFnEntry(block_pc)) return;

        self.putBlockAssoc(block_pc, fn_entry_pc);
    }

    fn forceAssociateSelf(self: *FnTracker, entry_pc: u64) void {
        // If `entry_pc` was previously associated with a caller before `BL` was observed,
        // re-root it to itself now that we know it is a function entry.
        const set: usize = @intCast(hashPc(entry_pc) & (block_sets - 1));
        for (&self.block_map[set]) |*entry| {
            if (entry.block_pc == entry_pc) {
                entry.fn_entry_pc = entry_pc;
                return;
            }
        }
    }

    fn putBlockAssoc(self: *FnTracker, block_pc: u64, fn_entry_pc: u64) void {
        const set: usize = @intCast(hashPc(block_pc) & (block_sets - 1));
        const ways = &self.block_map[set];

        var empty_way: ?usize = null;
        for (ways, 0..) |*entry, w| {
            if (entry.block_pc == block_pc) {
                entry.fn_entry_pc = fn_entry_pc;
                return;
            }
            if (entry.block_pc == 0 and empty_way == null) empty_way = w;
        }

        if (empty_way) |w| {
            ways[w] = .{ .block_pc = block_pc, .fn_entry_pc = fn_entry_pc };
        } else {
            const v: usize = self.block_victim[set] & (block_ways - 1);
            ways[v] = .{ .block_pc = block_pc, .fn_entry_pc = fn_entry_pc };
            self.block_victim[set] = @intCast((v + 1) & (block_ways - 1));
            self.stats.block_evictions +%= 1;
        }
        self.stats.blocks_associated +%= 1;
    }

    /// Propagate function ownership across a control-flow edge `(from_pc -> to_pc)`:
    /// - `.call`: marks `to_pc` as a known function entry (`noteCallTarget`).
    /// - `.branch`, `.call_return`, or resolved `.indirect_branch`: propagates
    ///   `resolveFnEntry(from_pc)` to `to_pc` unless `to_pc` is a known callee
    ///   or lies outside `from_fn`'s static `.eh_frame` range (tail call).
    pub fn propagateEdge(self: *FnTracker, from_pc: u64, to_pc: u64, kind: EdgeKind) void {
        if (to_pc == 0) return;
        switch (kind) {
            .call => self.noteCallTarget(to_pc),
            .ret, .tail_call, .syscall => {},
            .branch, .call_return, .indirect_branch => {
                if (from_pc == 0) return;
                const from_fn = self.resolveFnEntry(from_pc);
                if (self.isTailCallTarget(from_fn, to_pc)) return;
                self.associateBlock(to_pc, from_fn);
                self.stats.propagated_edges +%= 1;
            },
        }
    }

    fn isTailCallTarget(self: *const FnTracker, from_fn: u64, target_pc: u64) bool {
        if (target_pc == from_fn) return false;
        if (self.isKnownFnEntry(target_pc)) return true;
        if (self.lookupFnRange(from_fn)) |r| {
            if (!r.contains(target_pc)) return true;
        }
        if (self.lookupFnRange(target_pc)) |tr| {
            if (tr.start_pc != from_fn) return true;
        }
        return false;
    }

    /// Classify a compiled region as `complete_fn` vs `fragment`, populating
    /// deduplicated `internal_exit_pcs` for downstream `super_jit.rs` / `super_aot.rs`
    /// fragment-to-function reassembly.
    pub fn classifyRegion(
        self: *const FnTracker,
        fn_entry_pc: u64,
        member_pcs: []const u64,
        exit_edges: []const ExitEdge,
    ) RegionClassification {
        var out: RegionClassification = .{ .class = .complete_fn };

        // A region cannot be a complete function if empty or missing its function entry block.
        var has_fn_entry = false;
        for (member_pcs) |mpc| {
            if (mpc == fn_entry_pc and fn_entry_pc != 0) {
                has_fn_entry = true;
                break;
            }
        }
        if (member_pcs.len == 0 or !has_fn_entry) {
            out.class = .fragment;
        }

        for (exit_edges) |edge| {
            switch (edge.kind) {
                .call, .ret, .tail_call, .syscall => continue,
                .indirect_branch => {
                    if (edge.target_pc == 0) {
                        out.has_unresolved_indirect = true;
                        out.class = .fragment;
                        continue;
                    }
                },
                .branch, .call_return => {
                    if (edge.target_pc == 0) continue;
                },
            }

            const target = edge.target_pc;
            // Internal to the compiled region -> already merged here.
            if (sliceContainsU64(member_pcs, target)) continue;
            // Leaves to a different function (tail call) -> not an intra-function exit.
            if (self.isTailCallTarget(fn_entry_pc, target)) continue;

            // Intra-function exit outside `member_pcs` -> region is a fragment.
            out.class = .fragment;
            if (!sliceContainsU64(out.internal_exit_pcs[0..out.n_internal_exits], target)) {
                if (out.n_internal_exits < max_meta_internal_exits) {
                    out.internal_exit_pcs[out.n_internal_exits] = target;
                    out.n_internal_exits += 1;
                } else {
                    out.overflow_exits = true;
                }
            }
        }

        return out;
    }

    /// One-shot convenience hook for `jitcore.zig`:
    /// resolves `fn_entry_pc`, propagates intra-function associations to member blocks
    /// and exit targets, classifies `COMPLETE_FN` vs `FRAGMENT`, updates telemetry,
    /// and builds the ready-to-encode `FnMeta`.
    pub fn classifyAndTrackRegion(
        self: *FnTracker,
        entry_pc: u64,
        insn_count: u32,
        member_pcs: []const u64,
        exit_edges: []const ExitEdge,
        extra_flags: u8,
    ) EncodeError!FnMeta {
        const fn_entry_pc = self.resolveFnEntry(entry_pc);

        // Associate all member blocks in this region with `fn_entry_pc`.
        for (member_pcs) |mpc| {
            if (mpc != fn_entry_pc) self.associateBlock(mpc, fn_entry_pc);
        }

        // Propagate edges so future blocks reached from this region inherit `fn_entry_pc`
        // and `BL` targets become known function entries immediately.
        for (exit_edges) |edge| {
            self.propagateEdge(entry_pc, edge.target_pc, edge.kind);
        }

        const cls = self.classifyRegion(fn_entry_pc, member_pcs, exit_edges);
        switch (cls.class) {
            .complete_fn => self.stats.classified_complete +%= 1,
            .fragment => self.stats.classified_fragment +%= 1,
        }
        return cls.toFnMeta(fn_entry_pc, entry_pc, insn_count, member_pcs, extra_flags);
    }
};

inline fn sliceContainsU64(haystack: []const u64, needle: u64) bool {
    for (haystack) |v| {
        if (v == needle) return true;
    }
    return false;
}

// -----------------------------------------------------------------------------
// Tiered Function-Size Budget Controller (`FnBudget`)
// -----------------------------------------------------------------------------

/// Explicit tiered compilation & function-coalescing size budgets.
/// Prevents Cranelift `regalloc2` memory spikes on 256/512 MiB containers and
/// avoids multi-GiB inlining blowups on giant dispatch functions (`sqlite3VdbeExec`,
/// `JS_CallInternal`).
pub const FnBudget = struct {
    /// Tier-0 single-pass Winch fast-path budget (instant startup, low compile cost).
    pub const Tier0Winch = struct {
        pub const max_blocks: u32 = 16;
        pub const max_wasm_bytes: u32 = 12 * 1024;
    };

    /// Tier-1 online Cranelift / `super_jit.rs` function-reassembly budget.
    pub const Tier1OnlineCranelift = struct {
        pub const max_insns: u32 = 1000;
        pub const max_wasm_bytes: u32 = 48 * 1024;
        pub const max_fragments_per_fn: u32 = 32;
    };

    /// Offline whole-ELF AOT budget (`kwemu-aot` / `super_aot.rs`).
    pub const OfflineElfAot = struct {
        pub const max_insns: u32 = 4000;
        pub const max_wasm_bytes: u32 = 128 * 1024;
    };

    /// Cross-function callee inlining budget (pure leaf / tiny helpers only).
    pub const InlineCallee = struct {
        pub const max_insns: u32 = 40;
    };

    pub const Tier = enum(u8) {
        Tier0Winch,
        Tier1OnlineCranelift,
        OfflineElfAot,
        InlineCallee,
    };

    pub const Action = enum(u8) {
        /// Within budget: compile/merge as one unified Wasm function (or inline callee).
        AllowWholeFn,
        /// Over budget: keep hot core within budget and outline cold blocks into
        /// helper functions (`flag_cold_outline`) linked by direct `return_call`.
        HotCoreColdOutline,
        /// Exceeds Tier-0 Winch limit: emit compact fragment and defer full merge to Tier-1.
        KeepFragment,
        /// Exceeds callee inlining limit: keep out-of-line call.
        RejectInline,
    };

    /// Classify `(insns, wasm_bytes)` against a compilation tier's budget.
    pub fn classifyBudget(tier: Tier, insns: u32, wasm_bytes: u32) Action {
        return switch (tier) {
            .Tier0Winch => if (wasm_bytes <= Tier0Winch.max_wasm_bytes)
                .AllowWholeFn
            else
                .KeepFragment,
            .Tier1OnlineCranelift => if (insns <= Tier1OnlineCranelift.max_insns and
                wasm_bytes <= Tier1OnlineCranelift.max_wasm_bytes)
                .AllowWholeFn
            else
                .HotCoreColdOutline,
            .OfflineElfAot => if (insns <= OfflineElfAot.max_insns and
                wasm_bytes <= OfflineElfAot.max_wasm_bytes)
                .AllowWholeFn
            else
                .HotCoreColdOutline,
            .InlineCallee => if (insns <= InlineCallee.max_insns)
                .AllowWholeFn
            else
                .RejectInline,
        };
    }

    /// Block-aware budget check (enforces `Tier0Winch.max_blocks == 16` as well as
    /// `wasm_bytes` and `insns`).
    pub fn classifyBudgetWithBlocks(tier: Tier, blocks: u32, insns: u32, wasm_bytes: u32) Action {
        if (tier == .Tier0Winch and blocks > Tier0Winch.max_blocks) {
            return .KeepFragment;
        }
        return FnBudget.classifyBudget(tier, insns, wasm_bytes);
    }

    /// Returns `true` iff a callee may be inlined (pure leaf/small helper `<= 40` insns).
    pub fn shouldInlineCallee(insns: u32, is_pure_leaf: bool) bool {
        return is_pure_leaf and FnBudget.classifyBudget(.InlineCallee, insns, 0) == .AllowWholeFn;
    }

    /// Compute recommended `"kwemu.fn"` flags combining region class, budget action, and RO-sealed state.
    pub fn recommendedFlags(
        tier: Tier,
        insns: u32,
        wasm_bytes: u32,
        class: RegionClass,
        ro_sealed: bool,
    ) u8 {
        var flags: u8 = class.toFlag();
        if (ro_sealed) flags |= flag_ro_sealed;
        if (FnBudget.classifyBudget(tier, insns, wasm_bytes) == .HotCoreColdOutline) {
            flags |= flag_cold_outline;
        }
        return flags;
    }
};

pub const BudgetTier = FnBudget.Tier;
pub const BudgetAction = FnBudget.Action;
pub const classifyBudget = FnBudget.classifyBudget;

comptime {
    // Hard footprint guarantee: FnTracker must fit cleanly within 32 KiB so it
    // slots into `struct kw_cpu` without increasing `KW_CPU_SIZE == 9 MiB`.
    std.debug.assert(@sizeOf(FnTracker) <= 32 * 1024);
    std.debug.assert(section_name.len == 8);
    std.debug.assert(header_size == 32);
    std.debug.assert(std.math.isPowerOfTwo(FnTracker.call_sets));
    std.debug.assert(std.math.isPowerOfTwo(FnTracker.call_ways));
    std.debug.assert(std.math.isPowerOfTwo(FnTracker.block_sets));
    std.debug.assert(std.math.isPowerOfTwo(FnTracker.block_ways));
}

// =============================================================================
// Unit & Integration Tests
// =============================================================================

test "FnTracker footprint is strictly <= 32 KiB" {
    const size = @sizeOf(FnTracker);
    try std.testing.expectEqual(@as(usize, 31_288), size);
    try std.testing.expect(size <= 32 * 1024);
    try std.testing.expectEqual(@as(usize, 1056), @sizeOf(FnMeta));
}

test "FnTracker .eh_frame boundary detects tail calls without prior BL" {
    var tr = FnTracker.init();
    try std.testing.expect(tr.registerFnRange(0x70_1000, 0x70_1080));
    try std.testing.expect(tr.registerFnRange(0x70_2000, 0x70_2040));

    // Branch to 0x70_2000 (outside [0x70_1000, 0x70_1080)) is a tail call, NOT an internal exit.
    const members = [_]u64{ 0x70_1000, 0x70_1040 };
    const exits = [_]ExitEdge{
        .{ .target_pc = 0x70_2000, .kind = .branch },
    };
    const cls = tr.classifyRegion(0x70_1000, &members, &exits);
    try std.testing.expectEqual(RegionClass.complete_fn, cls.class);
    try std.testing.expectEqual(@as(u16, 0), cls.n_internal_exits);

    // Branch to 0x70_1060 (inside [0x70_1000, 0x70_1080), outside members) IS an internal exit.
    const exits_frag = [_]ExitEdge{
        .{ .target_pc = 0x70_1060, .kind = .branch },
    };
    const cls_frag = tr.classifyRegion(0x70_1000, &members, &exits_frag);
    try std.testing.expectEqual(RegionClass.fragment, cls_frag.class);
    try std.testing.expectEqualSlices(u64, &.{0x70_1060}, cls_frag.internalExits());

    // Full reset clears static ranges too.
    tr.reset();
    try std.testing.expectEqual(@as(u16, 0), tr.n_ranges);
    try std.testing.expectEqual(@as(?FnRange, null), tr.lookupFnRange(0x70_1010));
}

test "FnTracker classifyRegion handles > max_meta_internal_exits without overflow" {
    var tr = FnTracker.init();
    tr.noteCallTarget(0x80_0000);
    var exits: [max_meta_internal_exits + 4]ExitEdge = undefined;
    for (&exits, 0..) |*e, i| {
        e.* = .{ .target_pc = 0x80_0100 + @as(u64, i) * 4, .kind = .branch };
    }
    const cls = tr.classifyRegion(0x80_0000, &.{0x80_0000}, &exits);
    try std.testing.expectEqual(RegionClass.fragment, cls.class);
    try std.testing.expectEqual(@as(u16, max_meta_internal_exits), cls.n_internal_exits);
    try std.testing.expect(cls.overflow_exits);
}

test "kwemu.fn wire format exact byte layout and roundtrip" {
    const members = [_]u64{ 0x0000_0000_0040_1000, 0x0000_0000_0040_1024, 0x0000_0000_0040_1058 };
    const exits = [_]u64{ 0x0000_0000_0040_1100, 0x0000_0000_0040_1180 };
    const meta = try FnMeta.init(
        0x0000_0000_0040_1000,
        0x0000_0000_0040_1024,
        142,
        flag_fragment | flag_ro_sealed,
        &members,
        &exits,
    );

    // Payload = 32 + 8 * (3 + 2) = 72 bytes.
    // Section content = 1 + 8 + 72 = 81 bytes (< 128 -> 1-byte uleb).
    // Full section = 1 + 1 + 81 = 83 bytes.
    try std.testing.expectEqual(@as(usize, 72), meta.payloadLen());
    try std.testing.expectEqual(@as(usize, 81), meta.sectionContentLen());
    try std.testing.expectEqual(@as(usize, 83), meta.encodedLen());

    var buf: [256]u8 = undefined;
    const written = try encodeFnSection(&buf, meta);
    try std.testing.expectEqual(@as(usize, 83), written);

    // Verify exact header bytes on wire.
    try std.testing.expectEqual(@as(u8, 0x00), buf[0]); // Custom section ID
    try std.testing.expectEqual(@as(u8, 81), buf[1]); // ULEB128 section size
    try std.testing.expectEqual(@as(u8, 8), buf[2]); // Name len
    try std.testing.expectEqualStrings("kwemu.fn", buf[3..11]);

    // Verify exact 32-byte payload header starting at offset 11.
    const p = buf[11..written];
    try std.testing.expectEqualStrings("KWFN", p[0..4]);
    try std.testing.expectEqual(@as(u8, 1), p[4]);
    try std.testing.expectEqual(@as(u8, flag_fragment | flag_ro_sealed), p[5]);
    try std.testing.expectEqual(@as(u16, 0), std.mem.readInt(u16, p[6..8], .little));
    try std.testing.expectEqual(@as(u64, 0x40_1000), std.mem.readInt(u64, p[8..16], .little));
    try std.testing.expectEqual(@as(u64, 0x40_1024), std.mem.readInt(u64, p[16..24], .little));
    try std.testing.expectEqual(@as(u32, 142), std.mem.readInt(u32, p[24..28], .little));
    try std.testing.expectEqual(@as(u16, 3), std.mem.readInt(u16, p[28..30], .little));
    try std.testing.expectEqual(@as(u16, 2), std.mem.readInt(u16, p[30..32], .little));
    try std.testing.expectEqual(@as(u64, 0x40_1000), std.mem.readInt(u64, p[32..40], .little));
    try std.testing.expectEqual(@as(u64, 0x40_1024), std.mem.readInt(u64, p[40..48], .little));
    try std.testing.expectEqual(@as(u64, 0x40_1058), std.mem.readInt(u64, p[48..56], .little));
    try std.testing.expectEqual(@as(u64, 0x40_1100), std.mem.readInt(u64, p[56..64], .little));
    try std.testing.expectEqual(@as(u64, 0x40_1180), std.mem.readInt(u64, p[64..72], .little));

    // Roundtrip decode.
    const decoded = try decodeFnSection(buf[0..written]);
    try std.testing.expect(meta.eql(&decoded));
    try std.testing.expect(decoded.isFragment());
    try std.testing.expect(decoded.isRoSealed());
    try std.testing.expect(!decoded.isCompleteFn());
    try std.testing.expect(!decoded.isColdOutline());
}

test "kwemu.fn multi-byte ULEB128 section size roundtrip (> 127 bytes)" {
    // 16 members + 8 exits -> payload = 32 + 192 = 224 bytes, content = 233 bytes (2-byte ULEB).
    var members: [16]u64 = undefined;
    for (&members, 0..) |*m, i| m.* = 0x5555_0000_1000 + i * 0x20;
    var exits: [8]u64 = undefined;
    for (&exits, 0..) |*e, i| e.* = 0x5555_0000_2000 + i * 0x10;

    const meta = try FnMeta.init(
        0x5555_0000_1000,
        0x5555_0000_1000,
        950,
        flag_fragment | flag_cold_outline,
        &members,
        &exits,
    );
    try std.testing.expectEqual(@as(usize, 224), meta.payloadLen());
    try std.testing.expectEqual(@as(usize, 233), meta.sectionContentLen());
    try std.testing.expectEqual(@as(usize, 236), meta.encodedLen()); // 1 + 2 + 233

    var buf: [512]u8 = undefined;
    const n = try encodeFnSection(&buf, meta);
    try std.testing.expectEqual(@as(usize, 236), n);
    // 233 = 0xE9 = (0x69 | 0x80), 0x01
    try std.testing.expectEqual(@as(u8, 0xe9), buf[1]);
    try std.testing.expectEqual(@as(u8, 0x01), buf[2]);

    const decoded = try decodeFnSection(buf[0..n]);
    try std.testing.expect(meta.eql(&decoded));
}

test "kwemu.fn decode error validation" {
    const meta = try FnMeta.init(0x1000, 0x1000, 10, flag_complete_fn, &.{0x1000}, &.{});
    var buf: [128]u8 = undefined;
    const n = try encodeFnSection(&buf, meta);

    // Buffer too small on encode.
    try std.testing.expectError(error.BufferTooSmall, encodeFnSection(buf[0 .. n - 1], meta));

    // Truncated section.
    try std.testing.expectError(error.Truncated, decodeFnSection(buf[0 .. n - 1]));

    // Trailing bytes.
    buf[n] = 0xff;
    try std.testing.expectError(error.TrailingBytes, decodeFnSection(buf[0 .. n + 1]));

    // Wrong section ID.
    var bad = buf;
    bad[0] = 0x01;
    try std.testing.expectError(error.InvalidSectionId, decodeFnSection(bad[0..n]));

    // Wrong custom section name.
    bad = buf;
    bad[10] = 'x';
    try std.testing.expectError(error.WrongSectionName, decodeFnSection(bad[0..n]));

    // Bad magic.
    bad = buf;
    bad[11] = 'X';
    try std.testing.expectError(error.BadMagic, decodeFnSection(bad[0..n]));

    // Unsupported version.
    bad = buf;
    bad[15] = 2;
    try std.testing.expectError(error.UnsupportedVersion, decodeFnSection(bad[0..n]));
}

test "real minimal Wasm module with kwemu.fn passes wasm-tools validate and extract" {
    // Minimal valid Wasm module matching kwemu's JIT signature:
    //   (module
    //     (type (func (param i64 i64 i64 i64) (result i64)))
    //     (func (export "f") (type 0) (i64.const 64))
    //   )
    const base_wasm = [_]u8{
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // \0asm v1
        // Type section (id=1): 1 func type (i64, i64, i64, i64) -> (i64)
        0x01, 0x09, 0x01, 0x60, 0x04, 0x7e, 0x7e, 0x7e, 0x7e, 0x01, 0x7e,
        // Function section (id=3): 1 func of type 0
        0x03, 0x02, 0x01, 0x00,
        // Export section (id=7): export "f" -> func 0
        0x07, 0x05, 0x01, 0x01, 'f', 0x00, 0x00,
        // Code section (id=10): 1 body: 0 locals, i64.const 64, end
        0x0a, 0x06, 0x01, 0x04, 0x00, 0x42, 0x40, 0x0b,
        // Optional existing "kwemu.ro" custom section (must be skipped cleanly)
        0x00, 0x0a, 0x08, 'k', 'w', 'e', 'm', 'u', '.', 'r', 'o', 0x01,
    };

    const meta = try FnMeta.init(
        0x40_2000,
        0x40_2000,
        24,
        flag_complete_fn | flag_ro_sealed,
        &.{ 0x40_2000, 0x40_2018 },
        &.{},
    );

    var module_buf: [256]u8 = undefined;
    @memcpy(module_buf[0..base_wasm.len], &base_wasm);
    const sec_len = try encodeFnSection(module_buf[base_wasm.len..], meta);
    const full_wasm = module_buf[0 .. base_wasm.len + sec_len];

    // Confirm legacy module (without kwemu.fn) extracts null.
    try std.testing.expectEqual(@as(?FnMeta, null), try extractFnSectionFromModule(&base_wasm));

    // Confirm module with kwemu.fn extracts exact FnMeta after skipping kwemu.ro.
    const extracted = (try extractFnSectionFromModule(full_wasm)) orelse return error.MissingFnSection;
    try std.testing.expect(meta.eql(&extracted));

    // Validate the real Wasm module with `wasm-tools validate` on host OSes.
    if (builtin.os.tag != .freestanding) {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();

        try tmp.dir.writeFile(std.testing.io, .{
            .sub_path = "kwemu_fn_test.wasm",
            .data = full_wasm,
        });

        var path_buf: [256]u8 = undefined;
        const rel_path = try std.fmt.bufPrint(
            &path_buf,
            ".zig-cache/tmp/{s}/kwemu_fn_test.wasm",
            .{tmp.sub_path},
        );

        const candidates = [_][]const u8{
            "/Users/bigorangeqwq/.cargo/bin/wasm-tools",
            "wasm-tools",
        };
        var validated = false;
        for (candidates) |bin| {
            const res = std.process.run(std.testing.allocator, std.testing.io, .{
                .argv = &.{ bin, "validate", rel_path },
            }) catch continue;
            defer std.testing.allocator.free(res.stdout);
            defer std.testing.allocator.free(res.stderr);
            try std.testing.expectEqual(std.process.Child.Term{ .exited = 0 }, res.term);
            validated = true;
            break;
        }
        try std.testing.expect(validated);
    }
}

test "FnTracker BL call targets, .eh_frame ranges, and transitive branch inheritance" {
    var tr = FnTracker.init();

    // 1. Unknown block falls back to its own PC.
    try std.testing.expectEqual(@as(u64, 0x40_1000), tr.resolveFnEntry(0x40_1000));

    // 2. Register static `.eh_frame` ranges out of order to verify sorted insertion.
    try std.testing.expect(tr.registerFnRange(0x40_5000, 0x40_5200));
    try std.testing.expect(tr.registerFnRange(0x40_1000, 0x40_1400));
    try std.testing.expect(tr.registerFnRange(0x40_3000, 0x40_3100));
    // Overlapping range rejected cleanly.
    try std.testing.expect(!tr.registerFnRange(0x40_1200, 0x40_1500));
    try std.testing.expectEqual(@as(u16, 3), tr.n_ranges);

    // Exact ownership resolution anywhere inside `[start, end)`.
    try std.testing.expectEqual(@as(u64, 0x40_1000), tr.resolveFnEntry(0x40_1000));
    try std.testing.expectEqual(@as(u64, 0x40_1000), tr.resolveFnEntry(0x40_13fc));
    try std.testing.expectEqual(@as(u64, 0x40_1400), tr.resolveFnEntry(0x40_1400)); // exclusive end
    try std.testing.expectEqual(@as(u64, 0x40_5000), tr.resolveFnEntry(0x40_5180));
    try std.testing.expect(tr.isKnownFnEntry(0x40_3000));
    try std.testing.expect(!tr.isKnownFnEntry(0x40_3004));

    // 3. Dynamic BL call target + multi-hop intra-function inheritance (no .eh_frame range).
    const fn_a: u64 = 0x50_0000;
    const blk_b: u64 = 0x50_0040;
    const blk_c: u64 = 0x50_0090;
    const fn_callee: u64 = 0x50_2000;

    tr.noteCallTarget(fn_a);
    tr.noteCallTarget(fn_callee);
    try std.testing.expect(tr.isCallTarget(fn_a));
    try std.testing.expect(tr.isKnownFnEntry(fn_callee));

    // Block A jumps via B.cond / CBZ to B -> B inherits fn_a.
    tr.propagateEdge(fn_a, blk_b, .branch);
    try std.testing.expectEqual(fn_a, tr.resolveFnEntry(blk_b));

    // Block B jumps via BR jump-table arm to C -> C transitively inherits fn_a.
    tr.propagateEdge(blk_b, blk_c, .indirect_branch);
    try std.testing.expectEqual(fn_a, tr.resolveFnEntry(blk_c));

    // Tail call from C to `fn_callee` MUST NOT re-parent `fn_callee` to `fn_a`!
    tr.propagateEdge(blk_c, fn_callee, .branch);
    try std.testing.expectEqual(fn_callee, tr.resolveFnEntry(fn_callee));

    // Direct `associateBlock` also protects known function entries & static ranges.
    tr.associateBlock(fn_callee, fn_a);
    try std.testing.expectEqual(fn_callee, tr.resolveFnEntry(fn_callee));
    tr.associateBlock(0x40_3010, fn_a);
    try std.testing.expectEqual(@as(u64, 0x40_3000), tr.resolveFnEntry(0x40_3010));
}

test "FnTracker classifyRegion distinguishes COMPLETE_FN vs FRAGMENT and tail calls" {
    var tr = FnTracker.init();

    const fn_main: u64 = 0x60_1000;
    const blk_loop: u64 = 0x60_1020;
    const blk_cold: u64 = 0x60_1080;
    const fn_helper: u64 = 0x60_2000;
    const fn_tail: u64 = 0x60_3000;

    tr.noteCallTarget(fn_main);
    tr.noteCallTarget(fn_helper);
    tr.noteCallTarget(fn_tail);

    // Case 1: Complete function — contains entry + all non-BL/non-RET/non-tail exits stay inside.
    {
        const members = [_]u64{ fn_main, blk_loop };
        const exits = [_]ExitEdge{
            .{ .target_pc = blk_loop, .kind = .branch }, // internal
            .{ .target_pc = fn_helper, .kind = .call }, // BL call
            .{ .target_pc = fn_tail, .kind = .branch }, // tail call to known fn_tail
            .{ .target_pc = 0, .kind = .ret }, // RET
        };
        const cls = tr.classifyRegion(fn_main, &members, &exits);
        try std.testing.expectEqual(RegionClass.complete_fn, cls.class);
        try std.testing.expectEqual(@as(u16, 0), cls.n_internal_exits);
    }

    // Case 2: Fragment — has intra-function exit (`blk_cold`) outside `member_pcs` (deduplicated).
    {
        const members = [_]u64{ fn_main, blk_loop };
        const exits = [_]ExitEdge{
            .{ .target_pc = blk_cold, .kind = .branch },
            .{ .target_pc = blk_cold, .kind = .call_return }, // duplicate -> deduplicated
            .{ .target_pc = fn_helper, .kind = .call },
        };
        const meta = try tr.classifyAndTrackRegion(fn_main, 88, &members, &exits, flag_ro_sealed);
        try std.testing.expect(meta.isFragment());
        try std.testing.expect(meta.isRoSealed());
        try std.testing.expectEqual(fn_main, meta.fn_entry_pc);
        try std.testing.expectEqual(fn_main, meta.entry_pc);
        try std.testing.expectEqual(@as(u32, 88), meta.insn_count);
        try std.testing.expectEqualSlices(u64, &.{blk_cold}, meta.internalExits());

        // `classifyAndTrackRegion` automatically propagated `fn_main` to `blk_cold`!
        try std.testing.expectEqual(fn_main, tr.resolveFnEntry(blk_cold));
    }

    // Case 3: Cold tail fragment (`entry_pc != fn_entry_pc`) ending in RET is still a FRAGMENT!
    {
        const members = [_]u64{blk_cold};
        const exits = [_]ExitEdge{
            .{ .target_pc = 0, .kind = .ret },
        };
        const meta = try tr.classifyAndTrackRegion(blk_cold, 12, &members, &exits, 0);
        try std.testing.expect(meta.isFragment());
        try std.testing.expectEqual(fn_main, meta.fn_entry_pc);
        try std.testing.expectEqual(blk_cold, meta.entry_pc);
        try std.testing.expectEqual(@as(u16, 0), meta.n_internal_exits);
    }

    // Case 4: Unresolved indirect `BR xN` forces FRAGMENT even with no named external target.
    {
        const members = [_]u64{fn_main};
        const exits = [_]ExitEdge{
            .{ .target_pc = 0, .kind = .indirect_branch },
        };
        const cls = tr.classifyRegion(fn_main, &members, &exits);
        try std.testing.expectEqual(RegionClass.fragment, cls.class);
        try std.testing.expect(cls.has_unresolved_indirect);
    }
}

test "FnTracker bounded set-associative eviction never panics or grows" {
    var tr = FnTracker.init();
    // Insert 4x capacity of call targets and block associations.
    for (0..4096) |i| {
        const fn_pc: u64 = 0x1000_0000 + @as(u64, i) * 0x40;
        tr.noteCallTarget(fn_pc);
        tr.associateBlock(fn_pc + 0x10, fn_pc);
    }
    try std.testing.expect(tr.stats.call_evictions > 0);
    try std.testing.expect(tr.stats.block_evictions > 0);
    // Most recent entry is always resident.
    const last_fn: u64 = 0x1000_0000 + 4095 * 0x40;
    try std.testing.expect(tr.isCallTarget(last_fn));
    try std.testing.expectEqual(last_fn, tr.resolveFnEntry(last_fn + 0x10));

    // resetDynamic preserves static ranges while clearing dynamic tables.
    try std.testing.expect(tr.registerFnRange(0x2000_0000, 0x2000_0100));
    tr.resetDynamic();
    try std.testing.expect(!tr.isCallTarget(last_fn));
    try std.testing.expectEqual(@as(u64, 0x2000_0000), tr.resolveFnEntry(0x2000_0040));
}

test "FnBudget tiered thresholds and actions" {
    // Tier0Winch: max_blocks = 16, max_wasm_bytes = 12 KiB
    try std.testing.expectEqual(@as(u32, 16), FnBudget.Tier0Winch.max_blocks);
    try std.testing.expectEqual(@as(u32, 12 * 1024), FnBudget.Tier0Winch.max_wasm_bytes);
    try std.testing.expectEqual(BudgetAction.AllowWholeFn, classifyBudget(.Tier0Winch, 100, 12 * 1024));
    try std.testing.expectEqual(BudgetAction.KeepFragment, classifyBudget(.Tier0Winch, 100, 12 * 1024 + 1));
    try std.testing.expectEqual(BudgetAction.AllowWholeFn, FnBudget.classifyBudgetWithBlocks(.Tier0Winch, 16, 100, 8 * 1024));
    try std.testing.expectEqual(BudgetAction.KeepFragment, FnBudget.classifyBudgetWithBlocks(.Tier0Winch, 17, 100, 8 * 1024));

    // Tier1OnlineCranelift: max_insns = 1000, max_wasm_bytes = 48 KiB
    try std.testing.expectEqual(@as(u32, 1000), FnBudget.Tier1OnlineCranelift.max_insns);
    try std.testing.expectEqual(@as(u32, 48 * 1024), FnBudget.Tier1OnlineCranelift.max_wasm_bytes);
    try std.testing.expectEqual(BudgetAction.AllowWholeFn, classifyBudget(.Tier1OnlineCranelift, 1000, 48 * 1024));
    try std.testing.expectEqual(BudgetAction.HotCoreColdOutline, classifyBudget(.Tier1OnlineCranelift, 1001, 40 * 1024));
    try std.testing.expectEqual(BudgetAction.HotCoreColdOutline, classifyBudget(.Tier1OnlineCranelift, 500, 48 * 1024 + 1));

    // OfflineElfAot: max_insns = 4000, max_wasm_bytes = 128 KiB
    try std.testing.expectEqual(@as(u32, 4000), FnBudget.OfflineElfAot.max_insns);
    try std.testing.expectEqual(@as(u32, 128 * 1024), FnBudget.OfflineElfAot.max_wasm_bytes);
    try std.testing.expectEqual(BudgetAction.AllowWholeFn, classifyBudget(.OfflineElfAot, 4000, 128 * 1024));
    try std.testing.expectEqual(BudgetAction.HotCoreColdOutline, classifyBudget(.OfflineElfAot, 4001, 64 * 1024));
    try std.testing.expectEqual(BudgetAction.HotCoreColdOutline, classifyBudget(.OfflineElfAot, 2000, 128 * 1024 + 1));

    // InlineCallee: max_insns = 40 (pure leaf/small helpers only)
    try std.testing.expectEqual(@as(u32, 40), FnBudget.InlineCallee.max_insns);
    try std.testing.expectEqual(BudgetAction.AllowWholeFn, classifyBudget(.InlineCallee, 40, 0));
    try std.testing.expectEqual(BudgetAction.RejectInline, classifyBudget(.InlineCallee, 41, 0));
    try std.testing.expect(FnBudget.shouldInlineCallee(40, true));
    try std.testing.expect(!FnBudget.shouldInlineCallee(40, false));
    try std.testing.expect(!FnBudget.shouldInlineCallee(41, true));

    // Recommended flags wire hot-cold outline bit cleanly.
    const flags = FnBudget.recommendedFlags(.Tier1OnlineCranelift, 1500, 50 * 1024, .fragment, true);
    try std.testing.expectEqual(flag_fragment | flag_cold_outline | flag_ro_sealed, flags);
}
