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
const emit = @import("a64/aot_emit.zig");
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

fn parseUintAuto(tok: []const u8) ?u64 {
    const s = std.mem.trim(u8, tok, " \t\r\n\"',:{}[]");
    if (s.len == 0) return null;
    if (s.len > 2 and s[0] == '0' and (s[1] == 'x' or s[1] == 'X')) {
        return std.fmt.parseInt(u64, s[2..], 16) catch null;
    }
    return std.fmt.parseInt(u64, s, 10) catch null;
}

/// Parse a PGO PC-count profile from either plain text (`0xPC count` / `0xPC:count` lines)
/// or JSON (`{"0xPC": count, ...}` or `[{"pc": ..., "count": ...}]`).
pub fn parseProfileCounts(allocator: Allocator, text: []const u8) !std.AutoHashMapUnmanaged(u64, u64) {
    var map: std.AutoHashMapUnmanaged(u64, u64) = .empty;
    errdefer map.deinit(allocator);

    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    if (trimmed.len == 0) return map;

    if (trimmed[0] == '{' or trimmed[0] == '[') {
        // Lightweight zero-dependency JSON scanner for `"0x...": N` or `"pc": ..., "count": ...`
        var pending_pc: ?u64 = null;
        var pos: usize = 0;
        while (pos < trimmed.len) {
            if (trimmed[pos] == '"') {
                const start = pos + 1;
                pos += 1;
                while (pos < trimmed.len and trimmed[pos] != '"') : (pos += 1) {}
                const key = trimmed[start..@min(pos, trimmed.len)];
                if (pos < trimmed.len) pos += 1;
                while (pos < trimmed.len and (trimmed[pos] == ' ' or trimmed[pos] == '\t' or trimmed[pos] == '\r' or trimmed[pos] == '\n')) : (pos += 1) {}
                if (pos < trimmed.len and trimmed[pos] == ':') {
                    pos += 1;
                    while (pos < trimmed.len and (trimmed[pos] == ' ' or trimmed[pos] == '\t' or trimmed[pos] == '\r' or trimmed[pos] == '\n')) : (pos += 1) {}
                    const vstart = pos;
                    while (pos < trimmed.len and trimmed[pos] != ',' and trimmed[pos] != '}' and trimmed[pos] != ']' and trimmed[pos] != '\n') : (pos += 1) {}
                    const val_tok = trimmed[vstart..pos];
                    if (std.mem.eql(u8, key, "pc") or std.mem.eql(u8, key, "va") or std.mem.eql(u8, key, "addr")) {
                        pending_pc = parseUintAuto(val_tok);
                    } else if (std.mem.eql(u8, key, "count") or std.mem.eql(u8, key, "hits") or std.mem.eql(u8, key, "samples")) {
                        if (pending_pc) |pc| {
                            if (parseUintAuto(val_tok)) |cnt| {
                                const gop = try map.getOrPut(allocator, pc);
                                if (gop.found_existing) gop.value_ptr.* +|= cnt else gop.value_ptr.* = cnt;
                            }
                            pending_pc = null;
                        }
                    } else if (parseUintAuto(key)) |pc| {
                        if (parseUintAuto(val_tok)) |cnt| {
                            const gop = try map.getOrPut(allocator, pc);
                            if (gop.found_existing) gop.value_ptr.* +|= cnt else gop.value_ptr.* = cnt;
                        }
                    }
                }
            } else {
                pos += 1;
            }
        }
        return map;
    }

    var lines = std.mem.splitScalar(u8, trimmed, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        var toks = std.mem.tokenizeAny(u8, line, " \t,:=");
        const t1 = toks.next() orelse continue;
        const t2 = toks.next() orelse continue;
        const pc = parseUintAuto(t1) orelse continue;
        const cnt = parseUintAuto(t2) orelse continue;
        const gop = try map.getOrPut(allocator, pc);
        if (gop.found_existing) gop.value_ptr.* +|= cnt else gop.value_ptr.* = cnt;
    }
    return map;
}

fn runEmitSubcommand(io: std.Io, gpa: Allocator, args: []const []const u8) !u8 {
    var input_path: ?[]const u8 = null;
    var out_wasm_path: ?[]const u8 = null;
    var out_manifest_path: ?[]const u8 = null;
    var profile_path: ?[]const u8 = null;
    var hot_only = false;
    var hot_pct: u32 = 10;
    var show_stats = false;
    var json_mode = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if ((std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--out")) and i + 1 < args.len) {
            i += 1;
            out_wasm_path = args[i];
        } else if (std.mem.eql(u8, arg, "--manifest") and i + 1 < args.len) {
            i += 1;
            out_manifest_path = args[i];
        } else if (std.mem.eql(u8, arg, "--profile") and i + 1 < args.len) {
            i += 1;
            profile_path = args[i];
        } else if (std.mem.eql(u8, arg, "--hot-only")) {
            hot_only = true;
        } else if (std.mem.eql(u8, arg, "--hot-pct") and i + 1 < args.len) {
            i += 1;
            hot_pct = std.fmt.parseInt(u32, args[i], 10) catch 10;
        } else if (std.mem.eql(u8, arg, "--stats")) {
            show_stats = true;
        } else if (std.mem.eql(u8, arg, "--json")) {
            json_mode = true;
        } else if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            try std.Io.File.stdout().writeStreamingAll(
                io,
                "usage: kwemu-aot emit <input.elf> -o <out.wasm> [--manifest <out.manifest.json>] [--profile <pc_counts.txt|json>] [--hot-only] [--hot-pct N] [--stats] [--json]\n",
            );
            return 0;
        } else if (input_path == null) {
            input_path = arg;
        }
    }

    const elf_path = input_path orelse {
        std.Io.File.stderr().writeStreamingAll(
            io,
            "usage: kwemu-aot emit <input.elf> -o <out.wasm> [--manifest <out.manifest.json>] [--stats] [--json]\n",
        ) catch {};
        return 2;
    };
    const wasm_path = out_wasm_path orelse {
        std.Io.File.stderr().writeStreamingAll(io, "error: missing required -o <out.wasm>\n") catch {};
        return 2;
    };

    const file_bytes = std.Io.Dir.cwd().readFileAlloc(io, elf_path, gpa, .limited(256 << 20)) catch |err| {
        var ebuf: [256]u8 = undefined;
        const msg = std.fmt.bufPrint(&ebuf, "error reading '{s}': {}\n", .{ elf_path, err }) catch "read error\n";
        std.Io.File.stderr().writeStreamingAll(io, msg) catch {};
        return 1;
    };
    defer gpa.free(file_bytes);

    const t0 = nowNs(io);
    var elf = fd.ElfImage.parse(gpa, file_bytes) catch |err| {
        var ebuf: [256]u8 = undefined;
        const msg = std.fmt.bufPrint(&ebuf, "error parsing ELF '{s}': {}\n", .{ elf_path, err }) catch "parse error\n";
        std.Io.File.stderr().writeStreamingAll(io, msg) catch {};
        return 1;
    };
    defer elf.deinit();
    const t1 = nowNs(io);

    var analysis = try fd.analyzeElf(gpa, &elf);
    defer analysis.deinit();
    const t2 = nowNs(io);

    var profile_map: std.AutoHashMapUnmanaged(u64, u64) = .empty;
    defer profile_map.deinit(gpa);
    if (profile_path) |pp| {
        const pbytes = std.Io.Dir.cwd().readFileAlloc(io, pp, gpa, .limited(64 << 20)) catch |err| {
            var ebuf: [256]u8 = undefined;
            const msg = std.fmt.bufPrint(&ebuf, "error reading profile '{s}': {}\n", .{ pp, err }) catch "profile read error\n";
            std.Io.File.stderr().writeStreamingAll(io, msg) catch {};
            return 1;
        };
        defer gpa.free(pbytes);
        profile_map = try parseProfileCounts(gpa, pbytes);
    }

    const base_name = std.fs.path.basename(elf_path);
    var res = try emit.emitElfToWasmWithOpts(gpa, io, &elf, &analysis, base_name, .{
        .hot_only = hot_only,
        .hot_budget_pct = hot_pct,
        .profile_counts = if (profile_path != null) &profile_map else null,
    });
    defer res.deinit();
    const t3 = nowNs(io);

    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = wasm_path, .data = res.wasm_bytes });
    if (out_manifest_path) |mp| {
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = mp, .data = res.manifest_json });
    }
    const t4 = nowNs(io);

    const parse_ms = @as(f64, @floatFromInt(t1 -| t0)) / 1_000_000.0;
    const cfg_ms = @as(f64, @floatFromInt(t2 -| t1)) / 1_000_000.0;
    const dec_ms = @as(f64, @floatFromInt(res.stats.decode_analyze_ns)) / 1_000_000.0;
    const emit_ms = @as(f64, @floatFromInt(res.stats.emit_ns)) / 1_000_000.0;
    const compile_total_ms = @as(f64, @floatFromInt(t3 -| t0)) / 1_000_000.0;
    const write_ms = @as(f64, @floatFromInt(t4 -| t3)) / 1_000_000.0;

    if (show_stats or json_mode) {
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(gpa);
        const s = res.stats;
        const lifted_pct: f64 = if (s.total_functions > 0)
            100.0 * @as(f64, @floatFromInt(s.lifted_functions)) / @as(f64, @floatFromInt(s.total_functions))
        else
            100.0;
        if (json_mode) {
            try out.print(gpa,
                \\{{"elf":"{s}","wasm":"{s}","lifted":{d},"total":{d},"lifted_pct":{d:.2},"pure_native":{d},"short_leaves":{d},"sroa_fns":{d},"sroa_field_sensitive":{d},"sroa_slots":{d},"elided_cs":{d},"dead_sp":{d},"ro_folds":{d},"simd_intrinsics":{d},"simd_loops":{d},"outlined_cold_helpers":{d},"outlined_cold_sites":{d},"br_tables":{d},"jt_helpers":{d},"addr_taken":{d},"native_calls":{d},"fallback_insns":{d},"total_insns":{d},"wasm_bytes":{d},"parse_ms":{d:.3},"cfg_ms":{d:.3},"decode_analyze_ms":{d:.3},"emit_ms":{d:.3},"total_ms":{d:.3},"write_ms":{d:.3}}}
                \\
            , .{
                base_name,
                wasm_path,
                s.lifted_functions,
                s.total_functions,
                lifted_pct,
                s.pure_native_functions,
                s.short_leaf_functions,
                s.sroa_functions,
                s.sroa_field_sensitive_fns,
                s.sroa_slots,
                s.elided_callee_saves,
                s.dead_sp_functions,
                s.ro_const_folds,
                s.simd_intrinsics,
                s.simd_loops,
                s.outlined_cold_helpers,
                s.outlined_cold_sites,
                s.br_table_count,
                s.br_table_helpers,
                s.addr_taken_functions,
                s.native_calls,
                s.fallback_insns,
                s.total_insns,
                s.wasm_bytes,
                parse_ms,
                cfg_ms,
                dec_ms,
                emit_ms,
                compile_total_ms,
                write_ms,
            });
        } else {
            try out.print(gpa,
                \\=== kwemu-aot emit: {s} -> {s} ===
                \\  Lifted         : {d}/{d} ({d:.1}%) | pure-native={d} | short-leaf(<=32)={d}
                \\  Optimizations  : SROA={d} fns ({d} field-sensitive, {d} slots, {d} cs elided, {d} dead-sp) | rodata-folds={d}
                \\  SIMD & Outline : simd_intrinsics={d} | simd_loops={d} | cold_helpers={d} ({d} outlined sites)
                \\  Control Flow   : br_tables={d} ({d} dedup helpers) | addr_taken={d} | native_calls={d} | fallback_insns={d}/{d}
                \\  Output         : {d} bytes ({d:.1} KiB)
                \\  Wall Time      : {d:.3} ms total (parse={d:.3} ms, cfg={d:.3} ms, decode+analyze={d:.3} ms, wasm_emit={d:.3} ms, write={d:.3} ms)
                \\
            , .{
                base_name,
                wasm_path,
                s.lifted_functions,
                s.total_functions,
                lifted_pct,
                s.pure_native_functions,
                s.short_leaf_functions,
                s.sroa_functions,
                s.sroa_field_sensitive_fns,
                s.sroa_slots,
                s.elided_callee_saves,
                s.dead_sp_functions,
                s.ro_const_folds,
                s.simd_intrinsics,
                s.simd_loops,
                s.outlined_cold_helpers,
                s.outlined_cold_sites,
                s.br_table_count,
                s.br_table_helpers,
                s.addr_taken_functions,
                s.native_calls,
                s.fallback_insns,
                s.total_insns,
                s.wasm_bytes,
                @as(f64, @floatFromInt(s.wasm_bytes)) / 1024.0,
                compile_total_ms,
                parse_ms,
                cfg_ms,
                dec_ms,
                emit_ms,
                write_ms,
            });
        }
        try std.Io.File.stdout().writeStreamingAll(io, out.items);
    }
    return 0;
}

pub fn main(init: std.process.Init) !u8 {
    const io = init.io;
    const gpa = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    if (args.len >= 2 and std.mem.eql(u8, args[1], "emit")) {
        return runEmitSubcommand(io, gpa, args[2..]);
    }

    var json_mode = false;
    var top_n: usize = 5;
    var paths: std.ArrayList([]const u8) = .empty;
    defer paths.deinit(gpa);

    var i: usize = 1;
    if (args.len >= 2 and (std.mem.eql(u8, args[1], "discover") or std.mem.eql(u8, args[1], "manifest"))) {
        if (std.mem.eql(u8, args[1], "manifest")) json_mode = true;
        i = 2;
    }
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
                "usage:\n  kwemu-aot [discover|manifest] [--json] [--top N] <elf-path> [<elf-path> ...]\n  kwemu-aot emit <input.elf> -o <out.wasm> [--manifest <out.manifest.json>] [--stats] [--json]\n",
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

test "parseProfileCounts handles text and JSON profile formats" {
    var m1 = try parseProfileCounts(std.testing.allocator, "# comment\n0x101283c 5000\n0x1012d54:12000\n");
    defer m1.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(u64, 5000), m1.get(0x101283c).?);
    try std.testing.expectEqual(@as(u64, 12000), m1.get(0x1012d54).?);

    var m2 = try parseProfileCounts(std.testing.allocator, "{\"0x101283c\": 99, \"0x1013a20\": 42}");
    defer m2.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(u64, 99), m2.get(0x101283c).?);
    try std.testing.expectEqual(@as(u64, 42), m2.get(0x1013a20).?);

    var m3 = try parseProfileCounts(std.testing.allocator, "[{\"pc\":\"0x1000\",\"count\":77}]");
    defer m3.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(u64, 77), m3.get(0x1000).?);
}
