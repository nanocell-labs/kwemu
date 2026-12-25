// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
//! Zig 0.16 guest: std.AutoHashMap, std.mem.sort, @Vector(16, u8) & @Vector(4, f32) SIMD, formatting.

const std = @import("std");

fn splitmix64(state: *u64) u64 {
    state.* +%= 0x9e3779b97f4a7c15;
    var z = state.*;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

fn fnvU64(h: u64, v: u64) u64 {
    return (h ^ v) *% 0x100000001b3;
}

fn simdByteMix(buf: []u8, key_byte: u8) u64 {
    const V16 = @Vector(16, u8);
    const kv: V16 = @splat(key_byte);
    const mult: V16 = @splat(3);
    var acc: V16 = @splat(0);
    var i: usize = 0;
    while (i + 16 <= buf.len) : (i += 16) {
        var v: V16 = buf[i..][0..16].*;
        v = (v ^ kv) *% mult +% @as(V16, @splat(@truncate(i)));
        buf[i..][0..16].* = v;
        acc ^= v;
    }
    var sum: u64 = 0;
    inline for (0..16) |lane| {
        sum = fnvU64(sum, acc[lane]);
    }
    return sum;
}

fn simdFloatDot(a: []const f32, b: []const f32) f32 {
    const V4 = @Vector(4, f32);
    var acc: V4 = @splat(0.0);
    var i: usize = 0;
    while (i + 4 <= a.len) : (i += 4) {
        const va: V4 = a[i..][0..4].*;
        const vb: V4 = b[i..][0..4].*;
        acc = @mulAdd(V4, va, vb, acc);
    }
    return @reduce(.Add, acc);
}

pub fn main(init: std.process.Init) !u8 {
    const io = init.io;
    const gpa = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var scale: usize = 1;
    if (args.len >= 2) {
        const v = std.fmt.parseInt(usize, args[1], 10) catch 1;
        scale = @min(@max(v, 1), 1000);
    }

    var rng: u64 = 0x5a5a5a5a12345678;
    var h: u64 = 0xcbf29ce484222325;

    const bytes = try gpa.alloc(u8, 8192);
    defer gpa.free(bytes);
    const fa = try gpa.alloc(f32, 2048);
    defer gpa.free(fa);
    const fb = try gpa.alloc(f32, 2048);
    defer gpa.free(fb);
    const arr = try gpa.alloc(u64, 2048);
    defer gpa.free(arr);

    for (0..bytes.len) |i| bytes[i] = @truncate(splitmix64(&rng));
    for (0..fa.len) |i| {
        fa[i] = @as(f32, @floatFromInt(splitmix64(&rng) & 0xFFF)) / 2048.0 - 1.0;
        fb[i] = @as(f32, @floatFromInt(splitmix64(&rng) & 0xFFF)) / 2048.0 - 1.0;
    }

    var map = std.AutoHashMap(u64, u64).init(gpa);
    defer map.deinit();

    var fmt_buf: [256]u8 = undefined;

    for (0..4 * scale) |r| {
        map.clearRetainingCapacity();

        // @Vector(16, u8) SIMD byte transform
        const bh = simdByteMix(bytes, @truncate(r *% 37 +% 11));
        h = fnvU64(h, bh);

        // @Vector(4, f32) SIMD FMA dot product vs scalar check
        const dot_v = simdFloatDot(fa, fb);
        if (r == 0) {
            var dot_s: f32 = 0.0;
            for (0..fa.len) |i| dot_s += fa[i] * fb[i];
            if (@abs(dot_v - dot_s) > 1e-2) return 1;
        }
        const dot_q: i64 = @intFromFloat(@round(@as(f64, dot_v) * 1000.0));
        h = fnvU64(h, @bitCast(dot_q));
        fa[r % fa.len] += 0.01;

        // std.AutoHashMap churn + std.mem.sort
        for (0..arr.len) |i| {
            const k = splitmix64(&rng) & 0x7FF;
            const v = splitmix64(&rng);
            arr[i] = k;
            const gop = try map.getOrPut(k);
            if (gop.found_existing) gop.value_ptr.* +%= v else gop.value_ptr.* = v;
        }
        std.mem.sort(u64, arr, {}, std.sort.asc(u64));
        for (1..arr.len) |i| {
            if (arr[i - 1] > arr[i]) return 2;
        }
        // Order-independent / sorted lookup fold
        var prev: u64 = std.math.maxInt(u64);
        for (arr) |k| {
            if (k == prev) continue;
            prev = k;
            const val = map.get(k) orelse return 3;
            h = fnvU64(h, k ^ val);
        }

        // Formatting exercise
        const line = try std.fmt.bufPrint(&fmt_buf, "r={d}:cnt={d}:h={x}", .{ r, map.count(), h });
        for (line) |ch| h = fnvU64(h, ch);
    }

    var out_buf: [128]u8 = undefined;
    const msg = try std.fmt.bufPrint(&out_buf, "OK zig_std_vec {x:0>16}\n", .{h});
    try std.Io.File.stdout().writeStreamingAll(io, msg);
    return 0;
}
