// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//! Ultra-light runtime branch-edge profiler for profile-guided trace region
//! formation, hot-cold splitting, and dynamic Wasm 3.0 branch hints.
//!
//! Populated strictly during cold block-tier warmup (`opexec.zig`, zero runtime
//! cost once compiled and compiled out on non-JIT / native builds). Each entry
//! stores saturating `[taken: u8, not_taken: u8]` counts (2048 entries × 2 B =
//! 4 KiB inside `jc.State`, zero dynamic allocation, zero global mutable state).
//! When either counter reaches 255 while the other is nonzero, both shift right
//! by 1 (`(t >> 1, nt >> 1)`), preserving exact `< 2%` / `>= 5%` / `85%` ratios
//! across arbitrarily long warmup windows without 4-bit truncation artifacts.

const std = @import("std");

/// Fixed table size (power of two): 2048 entries × 2 bytes = 4 KiB.
pub const table_size: usize = 2048;

pub const Entry = extern struct {
    taken: u8 = 0,
    not_taken: u8 = 0,
};

pub const Table = [table_size]Entry;

/// Minimum total samples (`taken + not_taken`) before profile decisions apply.
pub const min_samples: u32 = 8;

/// Minimum `edgeScore` for a profiled hot edge (`>= 5%` with `>= 8` samples).
pub const hot_score: u8 = 13;

/// Dynamic Wasm 3.0 `metadata.code.branch_hint` recommendation for an `if`.
pub const Hint = enum(u8) {
    none,
    unlikely, // 0x00
    likely, // 0x01
};

/// Decoded taken / not-taken counts (`0..255` each).
pub const Counts = struct {
    taken: u32,
    not_taken: u32,

    pub inline fn total(self: Counts) u32 {
        return self.taken + self.not_taken;
    }
};

/// Direct-mapped table index from a 4-byte-aligned branch PC (`pc >> 2`, folded
/// with `pc >> 13` to avoid 8 KiB page-offset aliasing across functions).
pub inline fn index(pc: u64) usize {
    return @intCast(((pc >> 2) ^ (pc >> 13)) & (table_size - 1));
}

/// Canonical profile key shared between `opexec.zig` (recording) and
/// `jitcore.zig` (region formation & branch hinting):
/// - Conditional terminators (`bcond`/`cbz`/`tbz`): exact branch PC (`end_pc - 4`).
/// - Side exits (`bcond_x`/`cbz_x`/`tbz_x` at op `k`): `blk_pc + 4 * k`.
pub inline fn branchKey(blk_pc: u64, end_pc: u64, k: usize, is_term: bool) u64 {
    return if (is_term) end_pc -% 4 else blk_pc +% (@as(u64, k) << 2);
}

/// Zero the profiler table using volatile stores (no `memset` import in freestanding wasm).
pub fn clearVolatile(tbl: *Table) void {
    const p: [*]volatile u16 = @ptrCast(@alignCast(tbl));
    for (0..table_size) |i| p[i] = 0;
}

/// Record one dynamic branch outcome during cold block-tier warmup.
/// Steady-state strongly biased entries (`(255, 0)` / `(0, 255)`) skip the store.
pub inline fn record(tbl: *Table, pc: u64, taken: bool) void {
    const p = &tbl[index(pc)];
    if (taken) {
        const t = p.taken;
        if (t < 255) {
            p.taken = t + 1;
        } else {
            const nt = p.not_taken;
            if (nt != 0) {
                p.taken = 128;
                p.not_taken = nt >> 1;
            }
        }
    } else {
        const nt = p.not_taken;
        if (nt < 255) {
            p.not_taken = nt + 1;
        } else {
            const t = p.taken;
            if (t != 0) {
                p.taken = t >> 1;
                p.not_taken = 128;
            }
        }
    }
}

/// Read the current saturating counts for `pc`.
pub inline fn read(tbl: *const Table, pc: u64) Counts {
    const e = tbl[index(pc)];
    return .{
        .taken = e.taken,
        .not_taken = e.not_taken,
    };
}

/// Priority score (`0..255`) for expanding a conditional branch's `want_taken`
/// (true = taken target, false = fall-through target) edge into a region:
/// - `0`: strongly cold (`< 2%` probability with `>= 8` samples) -> EXCLUDE!
/// - `1`: insufficient samples (`< 8`) -> expand in Pass 2 (preserves eager tests).
/// - `2`: lukewarm (`2% <= p < 5%` with `>= 8` samples) -> expand in Pass 2.
/// - `13..255`: hot (`>= 5%` with `>= 8` samples) -> expand FIRST in priority order.
pub inline fn edgeScore(tbl: *const Table, pc: u64, want_taken: bool) u8 {
    const c = read(tbl, pc);
    const tot = c.total();
    if (tot < min_samples) return 1;
    const cnt = if (want_taken) c.taken else c.not_taken;
    if (cnt * 50 < tot) return 0; // < 2% with >= 8 samples: strongly cold -> exclude
    if (cnt * 20 < tot) return 2; // 2%..5%: lukewarm -> secondary pass
    const scaled: u32 = (cnt * 255) / tot;
    return @intCast(@max(@as(u32, hot_score), @min(@as(u32, 255), scaled)));
}

/// Dynamic Wasm 3.0 branch hint for an `if` whose body runs on `taken`
/// (`invert == false`) or on `not_taken` (`invert == true`):
/// - `>= 85%` entered with `>= 8` samples -> `.likely` (`0x01`)
/// - `<= 15%` entered with `>= 8` samples -> `.unlikely` (`0x00`)
/// - otherwise or `< 8` samples -> `.none`
pub inline fn branchHint(tbl: *const Table, pc: u64, invert: bool) Hint {
    const c = read(tbl, pc);
    const tot = c.total();
    if (tot < min_samples) return .none;
    const body_cnt = if (invert) c.not_taken else c.taken;
    if (body_cnt * 20 >= tot * 17) return .likely;
    if (body_cnt * 20 <= tot * 3) return .unlikely;
    return .none;
}

test "trace_prof: saturation, ratio decay, exact 2%/5%/85% thresholds, and branch hints" {
    const t = std.testing;
    var tbl: Table = @splat(.{});

    // 1. Insufficient samples (< 8): score = 1 (unprofiled), hint = .none
    const pc_unprof: u64 = 0x10000;
    for (0..7) |_| record(&tbl, pc_unprof, true);
    try t.expectEqual(@as(u8, 1), edgeScore(&tbl, pc_unprof, true));
    try t.expectEqual(@as(u8, 1), edgeScore(&tbl, pc_unprof, false));
    try t.expectEqual(Hint.none, branchHint(&tbl, pc_unprof, false));

    // 2. Strongly taken (100% taken, 300 samples): taken hot (255), fall-through excluded (0), hint likely
    const pc_taken: u64 = 0x10004;
    for (0..300) |_| record(&tbl, pc_taken, true);
    try t.expectEqual(@as(u8, 255), edgeScore(&tbl, pc_taken, true));
    try t.expectEqual(@as(u8, 0), edgeScore(&tbl, pc_taken, false));
    try t.expectEqual(Hint.likely, branchHint(&tbl, pc_taken, false));
    try t.expectEqual(Hint.unlikely, branchHint(&tbl, pc_taken, true));

    // 3. Strongly cold error branch (1% taken over 400 samples): taken excluded (0), fall-through hot, hint unlikely
    const pc_cold: u64 = 0x10008;
    for (0..400) |i| record(&tbl, pc_cold, (i % 100) == 50);
    try t.expectEqual(@as(u8, 0), edgeScore(&tbl, pc_cold, true));
    try t.expect(edgeScore(&tbl, pc_cold, false) >= hot_score);
    try t.expectEqual(Hint.unlikely, branchHint(&tbl, pc_cold, false));
    try t.expectEqual(Hint.likely, branchHint(&tbl, pc_cold, true));

    // 4. 10% taken / 90% not-taken over 1000 samples: BOTH edges stay hot (never falsely excluded!)
    const pc_ten: u64 = 0x1000c;
    for (0..1000) |i| record(&tbl, pc_ten, (i % 10) == 0);
    try t.expect(edgeScore(&tbl, pc_ten, true) >= hot_score);
    try t.expect(edgeScore(&tbl, pc_ten, false) >= 200);
    try t.expectEqual(Hint.unlikely, branchHint(&tbl, pc_ten, false));
    try t.expectEqual(Hint.likely, branchHint(&tbl, pc_ten, true));

    // 5. 3% lukewarm branch over 400 samples: score == 2 (neither excluded nor hot)
    const pc_luke: u64 = 0x10010;
    for (0..400) |i| record(&tbl, pc_luke, (i % 33) == 0);
    try t.expectEqual(@as(u8, 2), edgeScore(&tbl, pc_luke, true));

    // 6. Balanced 50/50 branch over 600 samples: both edges hot, hint .none
    const pc_even: u64 = 0x10014;
    for (0..600) |i| record(&tbl, pc_even, (i & 1) == 0);
    try t.expect(edgeScore(&tbl, pc_even, true) >= hot_score);
    try t.expect(edgeScore(&tbl, pc_even, false) >= hot_score);
    try t.expectEqual(Hint.none, branchHint(&tbl, pc_even, false));
    try t.expectEqual(Hint.none, branchHint(&tbl, pc_even, true));

    // 7. 8 KiB aliasing avoidance via pc >> 13 folding
    try t.expect(index(0x400000) != index(0x402000));

    // 8. Volatile clear zeroes entire table
    clearVolatile(&tbl);
    for (tbl) |e| {
        try t.expectEqual(@as(u8, 0), e.taken);
        try t.expectEqual(@as(u8, 0), e.not_taken);
    }
}
