// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//! Standalone Pure-Zig `kwemu-aot` ELF64 AArch64 Analyzer CLI & Integration Tests.
//!
//! Usage:
//!   zig run src/aot_cli.zig -- [--json] [--top N] <elf-path> [<elf-path> ...]
//!   zig run -O ReleaseFast src/aot_cli.zig -- <elf-path>
//!
//! Prints Build-ID, `is_pie`, discovered functions (symtab/dynsym vs .eh_frame
//! vs plt/entry/bl_scan), total insns/BBs/edges, recovered AArch64 `BR` jump
//! tables, tiered whole-function size budget histogram (`<= 40` inlineable
//! pure leaves, `<= 1000` Tier-1 whole-fn, `<= 4000` AOT whole-fn, `> 4000`
//! hot-cold split candidates), and pure-Zig discovery wall time in ms.

const std = @import("std");
const fd = @import("a64/fn_discover.zig");
const Allocator = std.mem.Allocator;

pub const ReportTiming = struct {
    parse_ns: u64,
    cfg_ns: u64,

    pub fn parseMs(self: ReportTiming) f64 {
        return @as(f64, @floatFromInt(self.parse_ns)) / 1_000_000.0;
    }

    pub fn cfgMs(self: ReportTiming) f64 {
        return @as(f64, @floatFromInt(self.cfg_ns)) / 1_000_000.0;
    }

    pub fn totalMs(self: ReportTiming) f64 {
        return @as(f64, @floatFromInt(self.parse_ns + self.cfg_ns)) / 1_000_000.0;
    }
};

fn nowNs(io: std.Io) u64 {
    return @intCast(@max(0, std.Io.Clock.awake.now(io).toNanoseconds()));
}

fn writeJsonEscaped(allocator: Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(allocator, '"');
    for (s) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            else => {
                if (ch < 0x20) {
                    try out.print(allocator, "\\u{x:0>4}", .{ch});
                } else {
                    try out.append(allocator, ch);
                }
            },
        }
    }
    try out.append(allocator, '"');
}

pub fn formatJsonReport(
    allocator: Allocator,
    out: *std.ArrayList(u8),
    path: []const u8,
    elf: *const fd.ElfImage,
    analysis: *const fd.ElfAnalysis,
    timing: ReportTiming,
) !void {
    var bid_buf: [128]u8 = undefined;
    const bid_hex = elf.build_id.formatHex(&bid_buf);
    const s = analysis.stats;
    const c = elf.counts;

    try out.appendSlice(allocator, "{\n  \"path\": ");
    try writeJsonEscaped(allocator, out, path);
    try out.print(allocator,
        \\,
        \\  "elf_type": "{s}",
        \\  "is_pie": {},
        \\  "load_vaddr": {d},
        \\  "entry_vaddr": {d},
        \\  "build_id": "{s}",
        \\  "build_id_source": "{s}",
        \\  "discovery": {{
        \\    "total": {d},
        \\    "symtab": {d},
        \\    "dynsym": {d},
        \\    "eh_frame": {d},
        \\    "eh_frame_fdes": {d},
        \\    "plt": {d},
        \\    "entry": {d},
        \\    "bl_scan": {d}
        \\  }},
        \\  "cfg": {{
        \\    "functions_analyzed": {d},
        \\    "total_insns": {d},
        \\    "total_bbs": {d},
        \\    "total_edges": {d},
        \\    "direct_calls": {d},
        \\    "resolved_direct_calls": {d},
        \\    "indirect_calls": {d},
        \\    "ret_count": {d},
        \\    "tail_calls": {d},
        \\    "svc_count": {d}
        \\  }},
    , .{
        elf.elfTypeName(),
        elf.is_pie,
        elf.load_vaddr,
        elf.entry_vaddr,
        bid_hex,
        elf.build_id.source.label(),
        c.total(),
        c.symtab,
        c.dynsym,
        c.eh_frame,
        c.fde_total,
        c.plt,
        c.entry,
        c.bl_scan,
        s.functions_analyzed,
        s.total_insns,
        s.total_bbs,
        s.total_edges,
        s.direct_calls,
        s.resolved_direct_calls,
        s.indirect_calls,
        s.ret_count,
        s.tail_calls,
        s.svc_count,
    });
    try out.print(allocator,
        \\
        \\  "jump_tables": {{
        \\    "br_total": {d},
        \\    "br_recovered": {d},
        \\    "br_unresolved": {d},
        \\    "offset_tables": {d},
        \\    "ptr_tables": {d},
        \\    "fns_with_jump_tables": {d},
        \\    "total_cases": {d},
        \\    "unique_targets": {d}
        \\  }},
        \\  "tiers": {{
        \\    "inlineable_leaves_le_40": {d},
        \\    "tier1_whole_fn_le_1000": {d},
        \\    "aot_whole_fn_1001_4000": {d},
        \\    "hot_cold_split_gt_4000": {d}
        \\  }},
        \\  "timing_ms": {{
        \\    "parse": {d:.3},
        \\    "cfg": {d:.3},
        \\    "total": {d:.3}
        \\  }},
        \\  "giant_functions": [
    , .{
        s.br_total,
        s.br_recovered,
        s.br_unresolved,
        s.jt_offset_tables,
        s.jt_ptr_tables,
        s.fns_with_jump_tables,
        s.jt_total_cases,
        s.jt_unique_targets,
        s.inlineable_leaves,
        s.tier1_whole_fn,
        s.aot_whole_fn,
        s.hot_cold_split,
        timing.parseMs(),
        timing.cfgMs(),
        timing.totalMs(),
    });

    var first_giant = true;
    for (analysis.cfgs) |cfg| {
        if (cfg.tier != .hot_cold_split) continue;
        if (!first_giant) try out.append(allocator, ',');
        first_giant = false;
        var name_buf: [64]u8 = undefined;
        try out.appendSlice(allocator, "\n    { \"name\": ");
        try writeJsonEscaped(allocator, out, cfg.displayName(&name_buf));
        try out.print(
            allocator,
            ", \"addr\": \"0x{x}\", \"insns\": {d}, \"bbs\": {d}, \"jump_tables\": {d}, \"jt_cases\": {d} }}",
            .{ cfg.addr, cfg.insn_count, cfg.bb_count, cfg.jump_tables.len, cfg.jt_total_cases },
        );
    }
    if (!first_giant) try out.appendSlice(allocator, "\n  ");
    try out.appendSlice(allocator, "]\n}\n");
}

pub fn formatTextReport(
    allocator: Allocator,
    out: *std.ArrayList(u8),
    path: []const u8,
    elf: *const fd.ElfImage,
    analysis: *const fd.ElfAnalysis,
    timing: ReportTiming,
    top_n: usize,
) !void {
    var bid_buf: [128]u8 = undefined;
    const bid_hex = elf.build_id.formatHex(&bid_buf);
    const s = analysis.stats;
    const c = elf.counts;

    const bl_pct: f64 = if (s.direct_calls > 0)
        100.0 * @as(f64, @floatFromInt(s.resolved_direct_calls)) / @as(f64, @floatFromInt(s.direct_calls))
    else
        100.0;

    try out.print(allocator,
        \\=== kwemu-aot: {s} ===
        \\  ELF Type       : {s} (is_pie={})  load_vaddr=0x{x}  entry=0x{x}
        \\  Build-ID       : {s} ({s})
        \\  Discovery      : {d} functions (symtab={d}, dynsym={d}, eh_frame={d} [fdes={d}], plt={d}, entry={d}, bl_scan={d})
        \\  CFG Totals     : {d} insns, {d} BBs, {d} edges | BL={d}/{d} ({d:.1}%)  BLR={d}  RET={d}  tail-B={d}  SVC={d}
        \\
    , .{
        path,
        elf.elfTypeName(),
        elf.is_pie,
        elf.load_vaddr,
        elf.entry_vaddr,
        bid_hex,
        elf.build_id.source.label(),
        c.total(),
        c.symtab,
        c.dynsym,
        c.eh_frame,
        c.fde_total,
        c.plt,
        c.entry,
        c.bl_scan,
        s.total_insns,
        s.total_bbs,
        s.total_edges,
        s.resolved_direct_calls,
        s.direct_calls,
        bl_pct,
        s.indirect_calls,
        s.ret_count,
        s.tail_calls,
        s.svc_count,
    });
    try out.print(allocator,
        \\  BR Jump Tables : {d} recovered / {d} total BR (offset={d}, ptr={d}) across {d} fns -> {d} cases ({d} unique targets)
        \\  Tiered Budget  : <=40 inlineable leaves: {d} | <=1000 Tier-1: {d} | 1001..4000 AOT: {d} | >4000 Hot-Cold Split: {d}
        \\  Wall Time      : {d:.3} ms total (elf_discover={d:.3} ms, cfg+jt={d:.3} ms)
        \\
    , .{
        s.br_recovered,
        s.br_total,
        s.jt_offset_tables,
        s.jt_ptr_tables,
        s.fns_with_jump_tables,
        s.jt_total_cases,
        s.jt_unique_targets,
        s.inlineable_leaves,
        s.tier1_whole_fn,
        s.aot_whole_fn,
        s.hot_cold_split,
        timing.totalMs(),
        timing.parseMs(),
        timing.cfgMs(),
    });

    // Show giant (> 4000 insns) functions
    if (s.hot_cold_split > 0) {
        var giants: std.ArrayList(usize) = .empty;
        defer giants.deinit(allocator);
        for (analysis.cfgs, 0..) |cfg, idx| {
            if (cfg.tier == .hot_cold_split) try giants.append(allocator, idx);
        }
        std.mem.sort(usize, giants.items, analysis.cfgs, struct {
            fn gt(cfgs: []const fd.FunctionCfg, a: usize, b: usize) bool {
                return cfgs[a].insn_count > cfgs[b].insn_count;
            }
        }.gt);
        try out.appendSlice(allocator, "  Giant Functions (>4000 insns, Hot-Core + Cold-Outline split candidates):\n");
        for (giants.items) |idx| {
            const cfg = analysis.cfgs[idx];
            var nbuf: [64]u8 = undefined;
            try out.print(
                allocator,
                "    0x{x:<10} {s:<24} {d:>6} insns  {d:>5} BBs  JT={d} ({d} cases, {d} unique)\n",
                .{ cfg.addr, cfg.displayName(&nbuf), cfg.insn_count, cfg.bb_count, cfg.jump_tables.len, cfg.jt_total_cases, cfg.jt_unique_targets },
            );
        }
    }

    // Show top functions with recovered BR jump tables
    if (s.fns_with_jump_tables > 0 and top_n > 0) {
        var jt_fns: std.ArrayList(usize) = .empty;
        defer jt_fns.deinit(allocator);
        for (analysis.cfgs, 0..) |cfg, idx| {
            if (cfg.jump_tables.len > 0) try jt_fns.append(allocator, idx);
        }
        std.mem.sort(usize, jt_fns.items, analysis.cfgs, struct {
            fn gt(cfgs: []const fd.FunctionCfg, a: usize, b: usize) bool {
                if (cfgs[a].jt_total_cases != cfgs[b].jt_total_cases) {
                    return cfgs[a].jt_total_cases > cfgs[b].jt_total_cases;
                }
                return cfgs[a].insn_count > cfgs[b].insn_count;
            }
        }.gt);
        const show = @min(top_n, jt_fns.items.len);
        try out.print(allocator, "  Top {d} Jump-Table Functions:\n", .{show});
        for (jt_fns.items[0..show]) |idx| {
            const cfg = analysis.cfgs[idx];
            var nbuf: [64]u8 = undefined;
            const first_jt = cfg.jump_tables[0];
            try out.print(
                allocator,
                "    0x{x:<10} {s:<24} {d:>6} insns  tables={d}  cases={d} ({d} unique)  [kind={s}, enc={s}, sh={d}]\n",
                .{
                    cfg.addr,
                    cfg.displayName(&nbuf),
                    cfg.insn_count,
                    cfg.jump_tables.len,
                    cfg.jt_total_cases,
                    cfg.jt_unique_targets,
                    @tagName(first_jt.kind),
                    @tagName(first_jt.encoding),
                    first_jt.scale_shift,
                },
            );
        }
    }
}

pub fn main(init: std.process.Init) !u8 {
    const io = init.io;
    const gpa = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var json_mode = false;
    var top_n: usize = 5;
    var paths: std.ArrayList([]const u8) = .empty;
    defer paths.deinit(gpa);

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--json")) {
            json_mode = true;
        } else if (std.mem.eql(u8, arg, "--top") and i + 1 < args.len) {
            i += 1;
            top_n = std.fmt.parseInt(usize, args[i], 10) catch 5;
        } else if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            try std.Io.File.stdout().writeStreamingAll(
                io,
                "usage: aot_cli [--json] [--top N] <elf-path> [<elf-path> ...]\n",
            );
            return 0;
        } else {
            try paths.append(gpa, arg);
        }
    }

    if (paths.items.len == 0) {
        std.Io.File.stderr().writeStreamingAll(
            io,
            "usage: aot_cli [--json] [--top N] <elf-path> [<elf-path> ...]\n",
        ) catch {};
        return 2;
    }

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);

    if (json_mode and paths.items.len > 1) {
        try out.appendSlice(gpa, "[\n");
    }

    for (paths.items, 0..) |path, p_idx| {
        const file_bytes = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(256 << 20)) catch |err| {
            var ebuf: [256]u8 = undefined;
            const msg = std.fmt.bufPrint(&ebuf, "error reading '{s}': {}\n", .{ path, err }) catch "read error\n";
            std.Io.File.stderr().writeStreamingAll(io, msg) catch {};
            return 1;
        };
        defer gpa.free(file_bytes);

        const t0 = nowNs(io);
        var elf = fd.ElfImage.parse(gpa, file_bytes) catch |err| {
            var ebuf: [256]u8 = undefined;
            const msg = std.fmt.bufPrint(&ebuf, "error parsing ELF '{s}': {}\n", .{ path, err }) catch "parse error\n";
            std.Io.File.stderr().writeStreamingAll(io, msg) catch {};
            return 1;
        };
        defer elf.deinit();
        const t1 = nowNs(io);

        var analysis = try fd.analyzeElf(gpa, &elf);
        defer analysis.deinit();
        const t2 = nowNs(io);

        const timing = ReportTiming{
            .parse_ns = t1 -| t0,
            .cfg_ns = t2 -| t1,
        };

        if (json_mode) {
            if (paths.items.len > 1 and p_idx > 0) try out.appendSlice(gpa, ",\n");
            try formatJsonReport(gpa, &out, path, &elf, &analysis, timing);
        } else {
            if (p_idx > 0) try out.append(gpa, '\n');
            try formatTextReport(gpa, &out, path, &elf, &analysis, timing, top_n);
        }
    }

    if (json_mode and paths.items.len > 1) {
        try out.appendSlice(gpa, "]\n");
    }

    try std.Io.File.stdout().writeStreamingAll(io, out.items);
    return 0;
}

// ============================================================================
// Integration Tests
// ============================================================================

test "aot_cli JSON & text formatting end-to-end" {
    // Minimal synthetic ELF64 AArch64 PIE binary (2 functions: _start + pure leaf)
    var buf = [_]u8{0} ** 0x1000;
    const text_off: usize = 0x200;
    const text_va: u64 = 0x1000;
    // 0x1000: bl +8 (0x1008); ret
    // 0x1008: add x0, x0, #7; ret
    const insns = [_]u32{ 0x9400_0002, 0xd65f_03c0, 0x9100_1c00, 0xd65f_03c0 };
    for (insns, 0..) |w, idx| {
        std.mem.writeInt(u32, buf[text_off + idx * 4 ..][0..4], w, .little);
    }

    std.mem.writeInt(u32, buf[0..4], fd.ELF_MAGIC, .little);
    buf[4] = 2;
    buf[5] = 1;
    std.mem.writeInt(u16, buf[16..18], fd.ET_DYN, .little);
    std.mem.writeInt(u16, buf[18..20], fd.EM_AARCH64, .little);
    std.mem.writeInt(u64, buf[24..32], text_va, .little);
    std.mem.writeInt(u64, buf[32..40], 64, .little);
    std.mem.writeInt(u16, buf[54..56], 56, .little);
    std.mem.writeInt(u16, buf[56..58], 1, .little);

    // PT_LOAD (PF_R | PF_X)
    std.mem.writeInt(u32, buf[64..68], fd.PT_LOAD, .little);
    std.mem.writeInt(u32, buf[68..72], fd.PF_R | fd.PF_X, .little);
    std.mem.writeInt(u64, buf[72..80], text_off, .little);
    std.mem.writeInt(u64, buf[80..88], text_va, .little);
    std.mem.writeInt(u64, buf[96..104], 16, .little);
    std.mem.writeInt(u64, buf[104..112], 16, .little);
    std.mem.writeInt(u64, buf[112..120], 0x1000, .little);

    var elf = try fd.ElfImage.parse(std.testing.allocator, &buf);
    defer elf.deinit();

    var analysis = try fd.analyzeElf(std.testing.allocator, &elf);
    defer analysis.deinit();

    const timing = ReportTiming{ .parse_ns = 120_000, .cfg_ns = 80_000 };

    var json_out: std.ArrayList(u8) = .empty;
    defer json_out.deinit(std.testing.allocator);
    try formatJsonReport(std.testing.allocator, &json_out, "synthetic.elf", &elf, &analysis, timing);
    try std.testing.expect(std.mem.indexOf(u8, json_out.items, "\"is_pie\": true") != null);
    try std.testing.expect(std.mem.indexOf(u8, json_out.items, "\"inlineable_leaves_le_40\": 1") != null);

    var text_out: std.ArrayList(u8) = .empty;
    defer text_out.deinit(std.testing.allocator);
    try formatTextReport(std.testing.allocator, &text_out, "synthetic.elf", &elf, &analysis, timing, 5);
    try std.testing.expect(std.mem.indexOf(u8, text_out.items, "ET_DYN (is_pie=true)") != null);
    try std.testing.expect(std.mem.indexOf(u8, text_out.items, "2 functions") != null);
}
