// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 nanocell-labs
//! Zero-allocation LEB128 / SLEB128 / ULEB128 encoders for Wasm bytecode.

const std = @import("std");

/// Encode an unsigned 32-bit integer as ULEB128 into `out`; returns bytes written.
pub inline fn writeUleb32(out: []u8, value: u32) usize {
    var v = value;
    var i: usize = 0;
    while (true) {
        const b: u8 = @truncate(v & 0x7f);
        v >>= 7;
        out[i] = if (v != 0) b | 0x80 else b;
        i += 1;
        if (v == 0) return i;
    }
}

/// Encode a signed 64-bit integer as SLEB128 into `out`; returns bytes written.
pub inline fn writeSleb64(out: []u8, value: i64) usize {
    var v = value;
    var i: usize = 0;
    while (true) {
        const b: u8 = @truncate(@as(u64, @bitCast(v)) & 0x7f);
        v >>= 7;
        const done = (v == 0 and (b & 0x40) == 0) or (v == -1 and (b & 0x40) != 0);
        out[i] = if (done) b else b | 0x80;
        i += 1;
        if (done) return i;
    }
}

/// Patch a fixed 5-byte padded SLEB128 signed 32-bit immediate in place.
pub inline fn patchSleb32(buf: []u8, at: usize, value: i32) void {
    var v: i64 = value;
    for (0..4) |k| {
        buf[at + k] = @as(u8, @truncate(@as(u64, @bitCast(v)) & 0x7f)) | 0x80;
        v >>= 7;
    }
    buf[at + 4] = @truncate(@as(u64, @bitCast(v)) & 0x7f);
}

test "leb128 roundtrip" {
    var buf: [16]u8 = undefined;
    try std.testing.expectEqual(@as(usize, 1), writeUleb32(&buf, 0));
    try std.testing.expectEqual(@as(u8, 0), buf[0]);
    try std.testing.expectEqual(@as(usize, 2), writeUleb32(&buf, 128));
    try std.testing.expectEqualSlices(u8, &.{ 0x80, 0x01 }, buf[0..2]);

    try std.testing.expectEqual(@as(usize, 1), writeSleb64(&buf, -1));
    try std.testing.expectEqual(@as(u8, 0x7f), buf[0]);

    patchSleb32(&buf, 0, -42);
    try std.testing.expectEqual(@as(u8, 0x7f), buf[4]);
}
