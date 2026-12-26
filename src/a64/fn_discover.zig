// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//! Pure-Zig Unified `kwemu-aot` Frontend:
//! - ELF64 AArch64 parser supporting both `ET_EXEC` and PIE/`ET_DYN`
//!   (`e_type == 2 || 3`, `e_machine == 183`), `PT_LOAD` / `PT_NOTE` segments,
//!   optional section headers, `.symtab`/`.dynsym` (`STT_FUNC`), full DWARF
//!   `.eh_frame` CIE/FDE parsing (for stripped binaries), `.plt`/`.plt.got`
//!   stubs, `e_entry` + `BL`/tail-`B` target discovery, and `.note.gnu.build-id`
//!   extraction with deterministic SHA-256 fallback over sorted executable
//!   `PT_LOAD` (`PF_X`) segments.
//! - Whole-function AArch64 CFG reconstruction (both from `[start_pc, end_pc)`
//!   and via BFS from a `BL` entry PC), branch decoding (`B`, `BL`, `B.cond`,
//!   `CBZ`/`CBNZ`, `TBZ`/`TBNZ`, `RET`, `BR`, `BLR`, `SVC`, `BRK`), and
//!   clang/zig cc/gcc AArch64 `BR` jump-table recovery (`ADRP+ADD`/`ADR` +
//!   `LDR{B,H,W,SB,SH,SW}` + optional `LSL`/extend + `ADD` + `BR`, prologue-
//!   hoisted table bases such as `sqlite3VdbeExec`, and computed-goto 64-bit
//!   pointer tables such as QuickJS `JS_CallInternal`).
//! - Tiered AOT size classification (`<= 1000` Tier-1 whole-fn, `<= 4000`
//!   offline AOT whole-fn, `> 4000` hot-core + cold-outline split candidate)
//!   and pure-leaf inlineable callee detection (`<= 40` insns).

const std = @import("std");
const Allocator = std.mem.Allocator;

// ---- ELF64 / AArch64 Constants ----

pub const ELF_MAGIC: u32 = 0x464c_457f;
pub const EM_AARCH64: u16 = 183;
pub const ET_EXEC: u16 = 2;
pub const ET_DYN: u16 = 3;

pub const PT_LOAD: u32 = 1;
pub const PT_NOTE: u32 = 4;

pub const PF_X: u32 = 1;
pub const PF_W: u32 = 2;
pub const PF_R: u32 = 4;

pub const SHT_SYMTAB: u32 = 2;
pub const SHT_RELA: u32 = 4;
pub const SHT_NOTE: u32 = 7;
pub const SHT_DYNSYM: u32 = 11;

pub const STT_FUNC: u8 = 2;
pub const NT_GNU_BUILD_ID: u32 = 3;

// ---- DWARF Exception Header Encodings (LSB) ----

const DW_EH_PE_FORMAT_MASK: u8 = 0x0f;
const DW_EH_PE_APP_MASK: u8 = 0x70;
const DW_EH_PE_OMIT: u8 = 0xff;
const DW_EH_PE_ABSPTR: u8 = 0x00;
const DW_EH_PE_ULEB128: u8 = 0x01;
const DW_EH_PE_UDATA2: u8 = 0x02;
const DW_EH_PE_UDATA4: u8 = 0x03;
const DW_EH_PE_UDATA8: u8 = 0x04;
const DW_EH_PE_SLEB128: u8 = 0x09;
const DW_EH_PE_SDATA2: u8 = 0x0a;
const DW_EH_PE_SDATA4: u8 = 0x0b;
const DW_EH_PE_SDATA8: u8 = 0x0c;
const DW_EH_PE_PCREL: u8 = 0x10;
const DW_EH_PE_TEXTREL: u8 = 0x20;
const DW_EH_PE_DATAREL: u8 = 0x30;
const DW_EH_PE_INDIRECT: u8 = 0x80;

// ---- Tiered Whole-Function AOT Size Budgets ----

pub const INLINE_LEAF_MAX_INSNS: u32 = 40;
pub const TIER1_WHOLE_FN_MAX_INSNS: u32 = 1000;
pub const AOT_WHOLE_FN_MAX_INSNS: u32 = 4000;

pub const SizeTier = enum {
    /// <= 1000 insns: Tier-1 Whole-Fn
    tier1_whole_fn,
    /// 1001..4000 insns: Offline Whole-Fn
    aot_whole_fn,
    /// > 4000 insns: Hot-Core + Cold-Outline split candidate
    hot_cold_split,

    pub fn classify(insn_count: u32) SizeTier {
        if (insn_count <= TIER1_WHOLE_FN_MAX_INSNS) return .tier1_whole_fn;
        if (insn_count <= AOT_WHOLE_FN_MAX_INSNS) return .aot_whole_fn;
        return .hot_cold_split;
    }
};

// ---- Errors ----

pub const ParseError = error{
    InvalidElfMagic,
    UnsupportedElfClassOrEndian,
    UnsupportedMachine,
    UnsupportedElfType,
    CorruptProgramHeaders,
    NoExecutableSegments,
    OutOfMemory,
};

// ---- ELF Data Structures ----

pub const Segment = struct {
    flags: u32,
    offset: u64,
    vaddr: u64,
    filesz: u64,
    memsz: u64,
    align_val: u64,
};

pub const Section = struct {
    name: []const u8,
    sh_type: u32,
    flags: u64,
    addr: u64,
    offset: u64,
    size: u64,
    link: u32,
    info: u32,
    entsize: u64,
};

pub const BuildIdSource = enum {
    gnu_build_id,
    pt_load_exec_sha256,

    pub fn label(self: BuildIdSource) []const u8 {
        return switch (self) {
            .gnu_build_id => "gnu_build_id",
            .pt_load_exec_sha256 => "pt_load_exec_sha256",
        };
    }
};

pub const BuildId = struct {
    bytes: [64]u8 = [_]u8{0} ** 64,
    len: u8 = 0,
    source: BuildIdSource = .pt_load_exec_sha256,

    pub fn raw(self: *const BuildId) []const u8 {
        return self.bytes[0..self.len];
    }

    pub fn formatHex(self: *const BuildId, out: *[128]u8) []const u8 {
        const hex_chars = "0123456789abcdef";
        const n: usize = self.len;
        for (self.bytes[0..n], 0..) |b, i| {
            out[i * 2] = hex_chars[b >> 4];
            out[i * 2 + 1] = hex_chars[b & 0x0f];
        }
        return out[0 .. n * 2];
    }
};

pub const FuncSource = enum {
    symtab,
    dynsym,
    eh_frame,
    plt,
    entry,
    bl_scan,
};

pub const FuncSymbol = struct {
    addr: u64,
    size: u64,
    /// Borrowed slice into ELF `.strtab`/`.dynstr` (or static `"_start"`), empty if stripped.
    name: []const u8,
    source: FuncSource,
    is_plt: bool = false,

    pub fn displayName(self: *const FuncSymbol, buf: *[64]u8) []const u8 {
        if (self.name.len > 0) return self.name;
        const prefix: []const u8 = switch (self.source) {
            .plt => "plt_",
            .entry => "_start",
            .bl_scan => "leaf_",
            else => "sub_",
        };
        if (self.source == .entry) return "_start";
        return std.fmt.bufPrint(buf, "{s}{x}", .{ prefix, self.addr }) catch "sub_?";
    }
};

pub const DiscoveryCounts = struct {
    symtab: u32 = 0,
    dynsym: u32 = 0,
    eh_frame: u32 = 0,
    plt: u32 = 0,
    entry: u32 = 0,
    bl_scan: u32 = 0,
    fde_total: u32 = 0,

    pub fn total(self: DiscoveryCounts) u32 {
        return self.symtab + self.dynsym + self.eh_frame + self.plt + self.entry + self.bl_scan;
    }
};

pub const ElfImage = struct {
    allocator: Allocator,
    bytes: []const u8,
    e_type: u16,
    is_pie: bool,
    load_vaddr: u64,
    entry_vaddr: u64,
    build_id: BuildId,
    segments: []Segment,
    note_segments: []Segment,
    sections: []Section,
    text_sec_idx: ?usize,
    rodata_sec_idx: ?usize,
    eh_frame_sec_idx: ?usize,
    plt_sec_idx: ?usize,
    has_symtab: bool,
    has_dynsym: bool,
    counts: DiscoveryCounts,
    /// Sorted strictly ascending by `addr`.
    functions: []FuncSymbol,
    /// Closed-world sorted ascending list of address-taken function VAs (for compact BLR tables).
    address_taken: []u64,

    pub fn deinit(self: *ElfImage) void {
        self.allocator.free(self.segments);
        self.allocator.free(self.note_segments);
        self.allocator.free(self.sections);
        self.allocator.free(self.functions);
        self.allocator.free(self.address_taken);
    }

    pub fn isAddressTaken(self: *const ElfImage, addr: u64) bool {
        var lo: usize = 0;
        var hi: usize = self.address_taken.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const v = self.address_taken[mid];
            if (addr < v) {
                hi = mid;
            } else if (addr > v) {
                lo = mid + 1;
            } else {
                return true;
            }
        }
        return false;
    }

    pub fn isStrictRoData(self: *const ElfImage, va: u64, len: usize) bool {
        if (self.is_pie or len == 0) return false;
        const end = std.math.add(u64, va, len) catch return false;
        var in_ro = false;
        for (self.segments) |seg| {
            if (seg.memsz == 0) continue;
            const seg_end = seg.vaddr +| seg.memsz;
            if ((seg.flags & PF_W) != 0) {
                if (va < seg_end and seg.vaddr < end) return false;
            } else if ((seg.flags & PF_R) != 0 and va >= seg.vaddr and seg.filesz > 0) {
                const rel = va - seg.vaddr;
                if (rel <= seg.filesz and len <= seg.filesz - rel) {
                    in_ro = true;
                }
            }
        }
        return in_ro;
    }

    pub fn elfTypeName(self: *const ElfImage) []const u8 {
        return if (self.is_pie) "ET_DYN" else "ET_EXEC";
    }

    pub fn readVA(self: *const ElfImage, va: u64, len: usize) ?[]const u8 {
        if (len == 0) return self.bytes[0..0];
        for (self.segments) |seg| {
            if (va >= seg.vaddr and seg.filesz > 0) {
                const rel = va - seg.vaddr;
                if (rel <= seg.filesz and len <= seg.filesz - rel) {
                    const off = std.math.add(u64, seg.offset, rel) catch continue;
                    if (off <= self.bytes.len and len <= self.bytes.len - @as(usize, @intCast(off))) {
                        const s: usize = @intCast(off);
                        return self.bytes[s .. s + len];
                    }
                }
            }
        }
        return null;
    }

    pub fn readU8(self: *const ElfImage, va: u64) ?u8 {
        const s = self.readVA(va, 1) orelse return null;
        return s[0];
    }

    pub fn readI8(self: *const ElfImage, va: u64) ?i8 {
        const s = self.readVA(va, 1) orelse return null;
        return @bitCast(s[0]);
    }

    pub fn readU16(self: *const ElfImage, va: u64) ?u16 {
        const s = self.readVA(va, 2) orelse return null;
        return std.mem.readInt(u16, s[0..2], .little);
    }

    pub fn readI16(self: *const ElfImage, va: u64) ?i16 {
        const s = self.readVA(va, 2) orelse return null;
        return std.mem.readInt(i16, s[0..2], .little);
    }

    pub fn readU32(self: *const ElfImage, va: u64) ?u32 {
        const s = self.readVA(va, 4) orelse return null;
        return std.mem.readInt(u32, s[0..4], .little);
    }

    pub fn readI32(self: *const ElfImage, va: u64) ?i32 {
        const s = self.readVA(va, 4) orelse return null;
        return std.mem.readInt(i32, s[0..4], .little);
    }

    pub fn readU64(self: *const ElfImage, va: u64) ?u64 {
        const s = self.readVA(va, 8) orelse return null;
        return std.mem.readInt(u64, s[0..8], .little);
    }

    pub fn isReadOnlyText(self: *const ElfImage, va: u64) bool {
        for (self.segments) |seg| {
            if (va >= seg.vaddr and va - seg.vaddr < seg.memsz) {
                return (seg.flags & PF_X) != 0 and (seg.flags & PF_W) == 0;
            }
        }
        return false;
    }

    pub fn isReadOnlyData(self: *const ElfImage, va: u64) bool {
        for (self.segments) |seg| {
            if (va >= seg.vaddr and va - seg.vaddr < seg.filesz) {
                return (seg.flags & PF_R) != 0 and (seg.flags & PF_W) == 0;
            }
        }
        return false;
    }

    pub fn isExecVA(self: *const ElfImage, va: u64) bool {
        for (self.segments) |seg| {
            if (va >= seg.vaddr and va - seg.vaddr < seg.filesz) {
                return (seg.flags & PF_X) != 0;
            }
        }
        return false;
    }

    pub fn findFuncByAddr(self: *const ElfImage, addr: u64) ?usize {
        var lo: usize = 0;
        var hi: usize = self.functions.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const fa = self.functions[mid].addr;
            if (addr < fa) {
                hi = mid;
            } else if (addr > fa) {
                lo = mid + 1;
            } else {
                return mid;
            }
        }
        return null;
    }

    pub fn findOwnerFunc(self: *const ElfImage, pc: u64) ?usize {
        var lo: usize = 0;
        var hi: usize = self.functions.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const fn_sym = self.functions[mid];
            if (pc < fn_sym.addr) {
                hi = mid;
            } else if (pc >= fn_sym.addr +% fn_sym.size) {
                lo = mid + 1;
            } else {
                return mid;
            }
        }
        return null;
    }

    /// Parse an ELF64 AArch64 binary (`ET_EXEC` or PIE/`ET_DYN`) from memory.
    /// `bytes` must remain alive for the lifetime of the returned `ElfImage`.
    pub fn parse(allocator: Allocator, bytes: []const u8) ParseError!ElfImage {
        if (bytes.len < 64 or readLeU32(bytes, 0) != ELF_MAGIC) {
            return error.InvalidElfMagic;
        }
        if (bytes[4] != 2 or bytes[5] != 1) {
            return error.UnsupportedElfClassOrEndian;
        }
        const e_type = readLeU16(bytes, 16);
        const e_machine = readLeU16(bytes, 18);
        if (e_machine != EM_AARCH64) {
            return error.UnsupportedMachine;
        }
        if (e_type != ET_EXEC and e_type != ET_DYN) {
            return error.UnsupportedElfType;
        }

        const is_pie = e_type == ET_DYN;
        const entry_vaddr = readLeU64(bytes, 24);
        const phoff = readLeU64(bytes, 32);
        const shoff = readLeU64(bytes, 40);
        const phentsize = readLeU16(bytes, 54);
        const phnum = readLeU16(bytes, 56);
        const shentsize = readLeU16(bytes, 58);
        const shnum = readLeU16(bytes, 60);
        const shstrndx = readLeU16(bytes, 62);

        if (phnum > 0) {
            if (phentsize < 56) return error.CorruptProgramHeaders;
            const ph_total = std.math.mul(u64, phnum, phentsize) catch return error.CorruptProgramHeaders;
            const ph_end = std.math.add(u64, phoff, ph_total) catch return error.CorruptProgramHeaders;
            if (ph_end > bytes.len) return error.CorruptProgramHeaders;
        }

        var segments_list: std.ArrayList(Segment) = .empty;
        errdefer segments_list.deinit(allocator);
        var notes_list: std.ArrayList(Segment) = .empty;
        errdefer notes_list.deinit(allocator);

        var load_vaddr: u64 = std.math.maxInt(u64);
        for (0..phnum) |i| {
            const o: usize = @intCast(phoff + i * phentsize);
            const p_type = readLeU32(bytes, o);
            const seg = Segment{
                .flags = readLeU32(bytes, o + 4),
                .offset = readLeU64(bytes, o + 8),
                .vaddr = readLeU64(bytes, o + 16),
                .filesz = readLeU64(bytes, o + 32),
                .memsz = readLeU64(bytes, o + 40),
                .align_val = readLeU64(bytes, o + 48),
            };
            if (p_type == PT_LOAD) {
                if (seg.vaddr < load_vaddr) load_vaddr = seg.vaddr;
                try segments_list.append(allocator, seg);
            } else if (p_type == PT_NOTE) {
                try notes_list.append(allocator, seg);
            }
        }
        if (segments_list.items.len == 0) load_vaddr = 0;

        // Parse optional section headers (shnum == 0 allowed for stripped/packed ELFs)
        var sections_list: std.ArrayList(Section) = .empty;
        errdefer sections_list.deinit(allocator);

        if (shoff > 0 and shnum > 0 and shentsize >= 64) {
            const sh_total = std.math.mul(u64, shnum, shentsize) catch 0;
            const sh_end = std.math.add(u64, shoff, sh_total) catch std.math.maxInt(u64);
            if (sh_end <= bytes.len) {
                try sections_list.ensureTotalCapacity(allocator, shnum);
                // First pass: capture raw section fields and locate shstrtab
                var shstr_off: ?u64 = null;
                var shstr_size: u64 = 0;
                if (shstrndx < shnum) {
                    const so: usize = @intCast(shoff + @as(u64, shstrndx) * shentsize);
                    shstr_off = readLeU64(bytes, so + 24);
                    shstr_size = readLeU64(bytes, so + 32);
                }
                for (0..shnum) |i| {
                    const o: usize = @intCast(shoff + i * shentsize);
                    const name_off = readLeU32(bytes, o);
                    var name: []const u8 = "";
                    if (shstr_off) |sso| {
                        const abs = std.math.add(u64, sso, name_off) catch bytes.len;
                        if (name_off < shstr_size and abs < bytes.len) {
                            name = readCString(bytes, @intCast(abs));
                        }
                    }
                    sections_list.appendAssumeCapacity(.{
                        .name = name,
                        .sh_type = readLeU32(bytes, o + 4),
                        .flags = readLeU64(bytes, o + 8),
                        .addr = readLeU64(bytes, o + 16),
                        .offset = readLeU64(bytes, o + 24),
                        .size = readLeU64(bytes, o + 32),
                        .link = readLeU32(bytes, o + 40),
                        .info = readLeU32(bytes, o + 44),
                        .entsize = readLeU64(bytes, o + 56),
                    });
                }
            }
        }

        var text_sec_idx: ?usize = null;
        var rodata_sec_idx: ?usize = null;
        var eh_frame_sec_idx: ?usize = null;
        var plt_sec_idx: ?usize = null;
        var plt_got_sec_idx: ?usize = null;
        var rela_plt_sec_idx: ?usize = null;
        var has_symtab = false;
        var has_dynsym = false;

        for (sections_list.items, 0..) |sec, idx| {
            if (std.mem.eql(u8, sec.name, ".text")) text_sec_idx = idx;
            if (std.mem.eql(u8, sec.name, ".rodata")) rodata_sec_idx = idx;
            if (std.mem.eql(u8, sec.name, ".eh_frame")) eh_frame_sec_idx = idx;
            if (std.mem.eql(u8, sec.name, ".plt")) plt_sec_idx = idx;
            if (std.mem.eql(u8, sec.name, ".plt.got")) plt_got_sec_idx = idx;
            if (std.mem.eql(u8, sec.name, ".rela.plt")) rela_plt_sec_idx = idx;
            if (sec.sh_type == SHT_SYMTAB) has_symtab = true;
            if (sec.sh_type == SHT_DYNSYM) has_dynsym = true;
        }

        // Extract Build-ID (.note.gnu.build-id or sorted PF_X PT_LOAD SHA-256 fallback)
        const build_id = try extractBuildId(allocator, bytes, segments_list.items, notes_list.items, sections_list.items);

        // Layered function discovery
        var func_map: std.AutoHashMapUnmanaged(u64, FuncSymbol) = .empty;
        defer func_map.deinit(allocator);
        var sym_names: std.AutoHashMapUnmanaged(u64, []const u8) = .empty;
        defer sym_names.deinit(allocator);

        // Pass 1: .symtab and .dynsym (STT_FUNC)
        for (sections_list.items) |sec| {
            if (sec.sh_type != SHT_SYMTAB and sec.sh_type != SHT_DYNSYM) continue;
            if (sec.entsize < 24 or sec.link >= sections_list.items.len) continue;
            const str_sec = sections_list.items[sec.link];
            const src: FuncSource = if (sec.sh_type == SHT_SYMTAB) .symtab else .dynsym;
            const count = sec.size / sec.entsize;
            for (0..@as(usize, @intCast(count))) |i| {
                const o_u64 = sec.offset + @as(u64, i) * sec.entsize;
                if (o_u64 + 24 > bytes.len) break;
                const o: usize = @intCast(o_u64);
                const st_name = readLeU32(bytes, o);
                const st_info = bytes[o + 4];
                const st_type = st_info & 0x0f;
                const st_value = readLeU64(bytes, o + 8);
                const st_size = readLeU64(bytes, o + 16);
                if (st_type != STT_FUNC or st_value == 0) continue;

                var name: []const u8 = "";
                const name_abs = std.math.add(u64, str_sec.offset, st_name) catch bytes.len;
                if (name_abs < bytes.len) {
                    name = readCString(bytes, @intCast(name_abs));
                }
                if (name.len > 0) {
                    const gop = try sym_names.getOrPut(allocator, st_value);
                    if (!gop.found_existing or std.mem.startsWith(u8, gop.value_ptr.*, "__")) {
                        gop.value_ptr.* = name;
                    }
                }
                if (st_size >= 4) {
                    const gop = try func_map.getOrPut(allocator, st_value);
                    if (!gop.found_existing) {
                        gop.value_ptr.* = .{
                            .addr = st_value,
                            .size = st_size,
                            .name = name,
                            .source = src,
                        };
                    } else {
                        const prev = gop.value_ptr.*;
                        const prefer_new =
                            (prev.source == .dynsym and src == .symtab) or
                            (std.mem.startsWith(u8, prev.name, "__") and !std.mem.startsWith(u8, name, "__") and name.len > 0) or
                            (std.mem.indexOfScalar(u8, prev.name, '.') != null and std.mem.indexOfScalar(u8, name, '.') == null and name.len > 0);
                        if (prefer_new) {
                            gop.value_ptr.* = .{
                                .addr = st_value,
                                .size = st_size,
                                .name = if (name.len > 0) name else prev.name,
                                .source = src,
                            };
                        }
                    }
                }
            }
        }

        // Pass 2: .eh_frame DWARF CIE/FDE parsing (exact [pc_begin, pc_end) even on stripped binaries!)
        var fde_total: u32 = 0;
        if (eh_frame_sec_idx) |eh_idx| {
            const eh_sec = sections_list.items[eh_idx];
            const text_base: u64 = if (text_sec_idx) |ti| sections_list.items[ti].addr else load_vaddr;
            var fdes: std.ArrayList(FdeRange) = .empty;
            defer fdes.deinit(allocator);
            try parseEhFrame(allocator, bytes, eh_sec, text_base, &fdes);
            fde_total = @intCast(fdes.items.len);
            for (fdes.items) |fde| {
                const gop = try func_map.getOrPut(allocator, fde.addr);
                if (!gop.found_existing) {
                    gop.value_ptr.* = .{
                        .addr = fde.addr,
                        .size = fde.size,
                        .name = sym_names.get(fde.addr) orelse "",
                        .source = .eh_frame,
                    };
                }
            }
        }

        // Pass 3: .plt / .plt.got stubs (for dynamically linked PIE / shared libs)
        if (plt_sec_idx) |pi| {
            const plt_sec = sections_list.items[pi];
            // Resolve optional .rela.plt symbol names
            var rela_names: std.ArrayList([]const u8) = .empty;
            defer rela_names.deinit(allocator);
            if (rela_plt_sec_idx) |ri| {
                const rela_sec = sections_list.items[ri];
                if (rela_sec.sh_type == SHT_RELA and rela_sec.entsize >= 24) {
                    // Find dynsym
                    for (sections_list.items) |ds| {
                        if (ds.sh_type != SHT_DYNSYM or ds.entsize < 24 or ds.link >= sections_list.items.len) continue;
                        const dstr = sections_list.items[ds.link];
                        const rcount: usize = @intCast(rela_sec.size / rela_sec.entsize);
                        for (0..rcount) |r_i| {
                            const ro: usize = @intCast(rela_sec.offset + @as(u64, r_i) * rela_sec.entsize);
                            if (ro + 24 > bytes.len) break;
                            const r_info = readLeU64(bytes, ro + 8);
                            const sym_idx = r_info >> 32;
                            const so = ds.offset + sym_idx * ds.entsize;
                            var sname: []const u8 = "";
                            if (so + 24 <= bytes.len) {
                                const st_name = readLeU32(bytes, @intCast(so));
                                const abs = std.math.add(u64, dstr.offset, st_name) catch bytes.len;
                                if (abs < bytes.len) sname = readCString(bytes, @intCast(abs));
                            }
                            try rela_names.append(allocator, sname);
                        }
                        break;
                    }
                }
            }
            // Standard AArch64 .plt: 32-byte PLT0 header + N * 16-byte stubs
            if (plt_sec.size >= 48) {
                var off: u64 = 32;
                var stub_idx: usize = 0;
                while (off + 16 <= plt_sec.size) : ({
                    off += 16;
                    stub_idx += 1;
                }) {
                    const addr = plt_sec.addr + off;
                    const gop = try func_map.getOrPut(allocator, addr);
                    if (!gop.found_existing) {
                        gop.value_ptr.* = .{
                            .addr = addr,
                            .size = 16,
                            .name = if (stub_idx < rela_names.items.len) rela_names.items[stub_idx] else "",
                            .source = .plt,
                            .is_plt = true,
                        };
                    }
                }
            }
        }
        if (plt_got_sec_idx) |pgi| {
            const pg_sec = sections_list.items[pgi];
            var off: u64 = 0;
            while (off + 16 <= pg_sec.size) : (off += 16) {
                const addr = pg_sec.addr + off;
                const gop = try func_map.getOrPut(allocator, addr);
                if (!gop.found_existing) {
                    gop.value_ptr.* = .{
                        .addr = addr,
                        .size = 16,
                        .name = "",
                        .source = .plt,
                        .is_plt = true,
                    };
                }
            }
        }

        // Pass 4: Scan executable regions for e_entry (_start), direct BL targets, and
        // cross-function tail-B targets not already covered by symtab/dynsym/.eh_frame/.plt.
        const ExecRegion = struct { addr: u64, offset: u64, size: u64 };
        var exec_regions: std.ArrayList(ExecRegion) = .empty;
        defer exec_regions.deinit(allocator);

        if (text_sec_idx) |ti| {
            const ts = sections_list.items[ti];
            if (ts.size >= 4 and ts.offset + ts.size <= bytes.len) {
                try exec_regions.append(allocator, .{ .addr = ts.addr, .offset = ts.offset, .size = ts.size });
            }
        }
        if (exec_regions.items.len == 0) {
            for (segments_list.items) |seg| {
                if ((seg.flags & PF_X) != 0 and seg.filesz >= 4 and seg.offset + seg.filesz <= bytes.len) {
                    try exec_regions.append(allocator, .{ .addr = seg.vaddr, .offset = seg.offset, .size = seg.filesz });
                }
            }
        }

        // Snapshot sorted known functions for O(log F) owner queries
        var known_sorted: std.ArrayList(FuncSymbol) = .empty;
        defer known_sorted.deinit(allocator);
        try known_sorted.ensureTotalCapacity(allocator, func_map.count());
        {
            var it = func_map.valueIterator();
            while (it.next()) |v| known_sorted.appendAssumeCapacity(v.*);
        }
        std.mem.sort(FuncSymbol, known_sorted.items, {}, funcSymbolLessThan);

        var extra_targets: std.AutoHashMapUnmanaged(u64, void) = .empty;
        defer extra_targets.deinit(allocator);
        var all_starts: std.ArrayList(u64) = .empty;
        defer all_starts.deinit(allocator);
        var extra_sorted: std.ArrayList(u64) = .empty;
        defer extra_sorted.deinit(allocator);

        for (exec_regions.items) |reg| {
            extra_targets.clearRetainingCapacity();
            const text_start = reg.addr;
            const text_end = reg.addr + reg.size;

            const entry_in_region = entry_vaddr >= text_start and entry_vaddr < text_end and (entry_vaddr & 3) == 0;
            if (entry_in_region and !func_map.contains(entry_vaddr)) {
                try extra_targets.put(allocator, entry_vaddr, {});
            }

            const reg_slice = bytes[@intCast(reg.offset) .. @intCast(reg.offset + reg.size)];
            var off: usize = 0;
            while (off + 4 <= reg_slice.len) : (off += 4) {
                const word = std.mem.readInt(u32, reg_slice[off..][0..4], .little);
                const top6 = word >> 26;
                if (top6 == 0b100101) {
                    // BL imm26
                    const pc = text_start + off;
                    const target = pc +% sext26Scaled(word);
                    if (target >= text_start and target < text_end and !func_map.contains(target)) {
                        try extra_targets.put(allocator, target, {});
                    }
                } else if (top6 == 0b000101) {
                    // B imm26: cross-function tail call or jump out of _start prologue
                    const pc = text_start + off;
                    const target = pc +% sext26Scaled(word);
                    if (target >= text_start and target < text_end and !func_map.contains(target)) {
                        const owner = findOwnerInSorted(known_sorted.items, pc);
                        const is_cross_tail = if (owner) |own|
                            (target < own.addr or target >= own.addr +% own.size)
                        else
                            (entry_in_region and pc >= entry_vaddr and pc < entry_vaddr + 64 and target > pc);
                        if (is_cross_tail and findOwnerInSorted(known_sorted.items, target) == null) {
                            try extra_targets.put(allocator, target, {});
                        }
                    }
                }
            }

            // Scan non-exec PT_LOAD segments for 8-byte function pointers landing in uncovered .text gaps
            for (segments_list.items) |seg| {
                if ((seg.flags & PF_X) != 0 or seg.filesz < 8) continue;
                const end_u64 = std.math.add(u64, seg.offset, seg.filesz) catch continue;
                if (end_u64 > bytes.len) continue;
                const seg_slice = bytes[@intCast(seg.offset) .. @intCast(end_u64)];
                var soff: usize = 0;
                while (soff + 8 <= seg_slice.len) : (soff += 8) {
                    const ptr = std.mem.readInt(u64, seg_slice[soff..][0..8], .little);
                    if (ptr >= text_start and ptr < text_end and (ptr & 3) == 0 and !func_map.contains(ptr) and findOwnerInSorted(known_sorted.items, ptr) == null) {
                        if (ptr == text_start or isTerminatorWord(std.mem.readInt(u32, reg_slice[@intCast(ptr - text_start - 4)..][0..4], .little))) {
                            try extra_targets.put(allocator, ptr, {});
                        }
                    }
                }
            }

            if (extra_targets.count() > 0) {
                all_starts.clearRetainingCapacity();
                extra_sorted.clearRetainingCapacity();

                var kit = func_map.keyIterator();
                while (kit.next()) |kp| {
                    if (kp.* >= text_start and kp.* <= text_end) {
                        try all_starts.append(allocator, kp.*);
                    }
                }
                var eit = extra_targets.keyIterator();
                while (eit.next()) |ep| {
                    try all_starts.append(allocator, ep.*);
                    try extra_sorted.append(allocator, ep.*);
                }
                try all_starts.append(allocator, text_end);
                std.mem.sort(u64, all_starts.items, {}, std.sort.asc(u64));
                std.mem.sort(u64, extra_sorted.items, {}, std.sort.asc(u64));

                for (extra_sorted.items) |target| {
                    if (findOwnerInSorted(known_sorted.items, target) != null) continue;
                    // Binary search for `target` in `all_starts` to get next boundary
                    const next_boundary = nextBoundaryAfter(all_starts.items, target) orelse text_end;
                    if (next_boundary <= target) continue;
                    const sz = next_boundary - target;
                    if (sz >= 4 and sz <= 65536) {
                        const is_entry = target == entry_vaddr;
                        const gop = try func_map.getOrPut(allocator, target);
                        if (!gop.found_existing) {
                            gop.value_ptr.* = .{
                                .addr = target,
                                .size = sz,
                                .name = sym_names.get(target) orelse (if (is_entry) "_start" else ""),
                                .source = if (is_entry) .entry else .bl_scan,
                            };
                        }
                    }
                }
            }
        }

        // Build final sorted function list (filtering to readable code ranges)
        var final_funcs: std.ArrayList(FuncSymbol) = .empty;
        errdefer final_funcs.deinit(allocator);
        try final_funcs.ensureTotalCapacity(allocator, func_map.count());

        const tmp_img = ElfImage{
            .allocator = allocator,
            .bytes = bytes,
            .e_type = e_type,
            .is_pie = is_pie,
            .load_vaddr = load_vaddr,
            .entry_vaddr = entry_vaddr,
            .build_id = build_id,
            .segments = segments_list.items,
            .note_segments = notes_list.items,
            .sections = sections_list.items,
            .text_sec_idx = text_sec_idx,
            .rodata_sec_idx = rodata_sec_idx,
            .eh_frame_sec_idx = eh_frame_sec_idx,
            .plt_sec_idx = plt_sec_idx,
            .has_symtab = has_symtab,
            .has_dynsym = has_dynsym,
            .counts = .{},
            .functions = &.{},
            .address_taken = &.{},
        };

        var counts = DiscoveryCounts{ .fde_total = fde_total };
        var fit = func_map.valueIterator();
        while (fit.next()) |fn_ptr| {
            const f = fn_ptr.*;
            if (f.size < 4 or (f.addr & 3) != 0) continue;
            if (tmp_img.readVA(f.addr, @intCast(f.size)) == null) continue;
            final_funcs.appendAssumeCapacity(f);
            switch (f.source) {
                .symtab => counts.symtab += 1,
                .dynsym => counts.dynsym += 1,
                .eh_frame => counts.eh_frame += 1,
                .plt => counts.plt += 1,
                .entry => counts.entry += 1,
                .bl_scan => counts.bl_scan += 1,
            }
        }
        std.mem.sort(FuncSymbol, final_funcs.items, {}, funcSymbolLessThan);

        // Pass 5: Closed-world static scan for address-taken functions (for compact BLR table 0)
        var addr_taken_map: std.AutoHashMapUnmanaged(u64, void) = .empty;
        defer addr_taken_map.deinit(allocator);
        if (findFuncInSorted(final_funcs.items, entry_vaddr)) {
            try addr_taken_map.put(allocator, entry_vaddr, {});
        }
        // (a) .rela.dyn / .rela.plt R_AARCH64_RELATIVE (1027) addends
        for (sections_list.items) |sec| {
            if (sec.sh_type != SHT_RELA or sec.entsize < 24 or sec.size == 0) continue;
            const rcount: usize = @intCast(sec.size / sec.entsize);
            for (0..rcount) |ri| {
                const ro_u64 = sec.offset + @as(u64, ri) * sec.entsize;
                if (ro_u64 + 24 > bytes.len) break;
                const ro: usize = @intCast(ro_u64);
                const r_type = readLeU64(bytes, ro + 8) & 0xffff_ffff;
                if (r_type == 1027) {
                    const addend = readLeU64(bytes, ro + 16);
                    if (findFuncInSorted(final_funcs.items, addend)) {
                        try addr_taken_map.put(allocator, addend, {});
                    }
                }
            }
        }
        // (b) Non-exec PT_LOAD segments (vtables, function pointer tables, .init_array, .got, .rodata, .data)
        for (segments_list.items) |seg| {
            if ((seg.flags & PF_X) != 0 or seg.filesz < 8) continue;
            const end_u64 = std.math.add(u64, seg.offset, seg.filesz) catch continue;
            if (end_u64 > bytes.len) continue;
            const seg_slice = bytes[@intCast(seg.offset) .. @intCast(end_u64)];
            var soff: usize = 0;
            while (soff + 8 <= seg_slice.len) : (soff += 8) {
                const val = std.mem.readInt(u64, seg_slice[soff..][0..8], .little);
                if (findFuncInSorted(final_funcs.items, val)) {
                    try addr_taken_map.put(allocator, val, {});
                }
            }
        }
        // (c) Exec regions: ADR, ADRP+ADD, and 64-bit LDR literal pool references
        for (exec_regions.items) |reg| {
            const reg_slice = bytes[@intCast(reg.offset) .. @intCast(reg.offset + reg.size)];
            var page_valid = [_]bool{false} ** 31;
            var page_val = [_]u64{0} ** 31;
            var roff: usize = 0;
            while (roff + 4 <= reg_slice.len) : (roff += 4) {
                const w = std.mem.readInt(u32, reg_slice[roff..][0..4], .little);
                const pc = reg.addr + roff;
                if (decodeAdr(w, pc)) |a| {
                    if (findFuncInSorted(final_funcs.items, a.addr)) {
                        try addr_taken_map.put(allocator, a.addr, {});
                    }
                    if (a.rd < 31) page_valid[a.rd] = false;
                } else if (decodeAdrp(w, pc)) |a| {
                    if (findFuncInSorted(final_funcs.items, a.page)) {
                        try addr_taken_map.put(allocator, a.page, {});
                    }
                    if (a.rd < 31) {
                        page_valid[a.rd] = true;
                        page_val[a.rd] = a.page;
                    }
                } else if (decodeAddImm64(w)) |a| {
                    if (a.rn < 31 and page_valid[a.rn]) {
                        const va = page_val[a.rn] +% a.imm;
                        if (findFuncInSorted(final_funcs.items, va)) {
                            try addr_taken_map.put(allocator, va, {});
                        }
                    }
                    if (a.rd < 31) page_valid[a.rd] = false;
                } else if ((w >> 24) == 0x58) {
                    const lit_va = pc +% sext19Scaled(w);
                    if (tmp_img.readU64(lit_va)) |val| {
                        if (findFuncInSorted(final_funcs.items, val)) {
                            try addr_taken_map.put(allocator, val, {});
                        }
                    }
                    const rd: u5 = @intCast(w & 31);
                    if (rd < 31) page_valid[rd] = false;
                } else {
                    const top6 = w >> 26;
                    if (top6 == 0b000101 or top6 == 0b100101 or (w & 0xfc00_0000) == 0xd400_0000 or (w & 0xfe00_0000) == 0xd600_0000) {
                        @memset(&page_valid, false);
                    } else {
                        const rd: u5 = @intCast(w & 31);
                        if (rd < 31 and insnWritesGpr(w, rd)) page_valid[rd] = false;
                    }
                }
            }
        }
        var addr_taken_list: std.ArrayList(u64) = .empty;
        errdefer addr_taken_list.deinit(allocator);
        try addr_taken_list.ensureTotalCapacity(allocator, addr_taken_map.count());
        {
            var ait = addr_taken_map.keyIterator();
            while (ait.next()) |kp| addr_taken_list.appendAssumeCapacity(kp.*);
        }
        std.mem.sort(u64, addr_taken_list.items, {}, std.sort.asc(u64));

        return ElfImage{
            .allocator = allocator,
            .bytes = bytes,
            .e_type = e_type,
            .is_pie = is_pie,
            .load_vaddr = load_vaddr,
            .entry_vaddr = entry_vaddr,
            .build_id = build_id,
            .segments = try segments_list.toOwnedSlice(allocator),
            .note_segments = try notes_list.toOwnedSlice(allocator),
            .sections = try sections_list.toOwnedSlice(allocator),
            .text_sec_idx = text_sec_idx,
            .rodata_sec_idx = rodata_sec_idx,
            .eh_frame_sec_idx = eh_frame_sec_idx,
            .plt_sec_idx = plt_sec_idx,
            .has_symtab = has_symtab,
            .has_dynsym = has_dynsym,
            .counts = counts,
            .functions = try final_funcs.toOwnedSlice(allocator),
            .address_taken = try addr_taken_list.toOwnedSlice(allocator),
        };
    }
};

// ---- Build-ID Extraction (.note.gnu.build-id + PF_X PT_LOAD SHA-256 Fallback) ----

fn tryParseGnuBuildIdNotes(bytes: []const u8, start: usize, end: usize, align_val: usize) ?BuildId {
    var pos = start;
    while (pos + 12 <= end) {
        const namesz: usize = readLeU32(bytes, pos);
        const descsz: usize = readLeU32(bytes, pos + 4);
        const note_type = readLeU32(bytes, pos + 8);
        if (namesz > 1024 or descsz > 1024) return null;
        const name_off = pos + 12;
        const name_aligned = alignUp(namesz, align_val);
        const desc_off = name_off + name_aligned;
        const desc_aligned = alignUp(descsz, align_val);
        const next_pos = desc_off + desc_aligned;
        if (name_off + namesz > end or desc_off + descsz > end or next_pos > end) return null;

        if (note_type == NT_GNU_BUILD_ID and namesz >= 3 and descsz > 0 and descsz <= 64) {
            var name_end = name_off + namesz;
            while (name_end > name_off and bytes[name_end - 1] == 0) name_end -= 1;
            if (std.mem.eql(u8, bytes[name_off..name_end], "GNU")) {
                var bid = BuildId{
                    .len = @intCast(descsz),
                    .source = .gnu_build_id,
                };
                @memcpy(bid.bytes[0..descsz], bytes[desc_off .. desc_off + descsz]);
                return bid;
            }
        }
        if (next_pos <= pos) return null;
        pos = next_pos;
    }
    return null;
}

fn extractBuildId(
    allocator: Allocator,
    bytes: []const u8,
    segments: []const Segment,
    note_segments: []const Segment,
    sections: []const Section,
) ParseError!BuildId {
    // 1. Check PT_NOTE segments
    for (note_segments) |seg| {
        if (seg.filesz < 12) continue;
        const end_u64 = std.math.add(u64, seg.offset, seg.filesz) catch continue;
        if (end_u64 > bytes.len) continue;
        const s: usize = @intCast(seg.offset);
        const e: usize = @intCast(end_u64);
        if (tryParseGnuBuildIdNotes(bytes, s, e, 4)) |bid| return bid;
        if (seg.align_val == 8) {
            if (tryParseGnuBuildIdNotes(bytes, s, e, 8)) |bid| return bid;
        }
    }

    // 2. Check SHT_NOTE / .note.gnu.build-id sections
    for (sections) |sec| {
        if (sec.sh_type != SHT_NOTE and !std.mem.eql(u8, sec.name, ".note.gnu.build-id")) continue;
        if (sec.size < 12) continue;
        const end_u64 = std.math.add(u64, sec.offset, sec.size) catch continue;
        if (end_u64 > bytes.len) continue;
        const s: usize = @intCast(sec.offset);
        const e: usize = @intCast(end_u64);
        if (tryParseGnuBuildIdNotes(bytes, s, e, 4)) |bid| return bid;
        if (tryParseGnuBuildIdNotes(bytes, s, e, 8)) |bid| return bid;
    }

    // 3. Deterministic SHA-256 fallback over sorted executable PT_LOAD (PF_X) segments
    // Byte-for-byte identical to `elf.mjs` and `nanocell-os/src/wasm_os/aot_pack.rs`.
    var exec_loads: std.ArrayList(Segment) = .empty;
    defer exec_loads.deinit(allocator);
    for (segments) |seg| {
        if ((seg.flags & PF_X) == 0 or seg.filesz == 0) continue;
        const end_u64 = std.math.add(u64, seg.offset, seg.filesz) catch continue;
        if (end_u64 > bytes.len) continue;
        try exec_loads.append(allocator, seg);
    }
    if (exec_loads.items.len == 0) return error.NoExecutableSegments;

    std.mem.sort(Segment, exec_loads.items, {}, struct {
        fn lt(_: void, a: Segment, b: Segment) bool {
            if (a.vaddr != b.vaddr) return a.vaddr < b.vaddr;
            return a.offset < b.offset;
        }
    }.lt);

    var sha = std.crypto.hash.sha2.Sha256.init(.{});
    var hdr: [20]u8 = undefined;
    for (exec_loads.items) |seg| {
        std.mem.writeInt(u64, hdr[0..8], seg.vaddr, .little);
        std.mem.writeInt(u64, hdr[8..16], seg.filesz, .little);
        std.mem.writeInt(u32, hdr[16..20], seg.flags, .little);
        sha.update(&hdr);
        const s: usize = @intCast(seg.offset);
        const e: usize = @intCast(seg.offset + seg.filesz);
        sha.update(bytes[s..e]);
    }
    const digest = sha.finalResult();
    var bid = BuildId{
        .len = 32,
        .source = .pt_load_exec_sha256,
    };
    @memcpy(bid.bytes[0..32], &digest);
    return bid;
}

// ---- DWARF .eh_frame CIE/FDE Parser ----

const FdeRange = struct {
    addr: u64,
    size: u64,
};

const CieInfo = struct {
    fde_enc: u8,
    lsda_enc: u8,
    has_aug_len: bool,
};

const EncodedPtrResult = struct {
    val: u64,
    pos: usize,
};

fn readUleb128(bytes: []const u8, start: usize, end: usize) struct { val: u64, pos: usize } {
    var result: u64 = 0;
    var shift: u6 = 0;
    var pos = start;
    while (pos < end) {
        const b = bytes[pos];
        pos += 1;
        if (shift < 64) {
            result |= @as(u64, b & 0x7f) << shift;
        }
        if ((b & 0x80) == 0) break;
        if (shift < 57) shift += 7 else shift = 63;
    }
    return .{ .val = result, .pos = pos };
}

fn readSleb128(bytes: []const u8, start: usize, end: usize) struct { val: i64, pos: usize } {
    var result: u64 = 0;
    var shift: u7 = 0;
    var pos = start;
    var last_b: u8 = 0;
    while (pos < end) {
        last_b = bytes[pos];
        pos += 1;
        if (shift < 64) {
            result |= @as(u64, last_b & 0x7f) << @as(u6, @intCast(shift));
        }
        shift += 7;
        if ((last_b & 0x80) == 0) break;
    }
    if (shift < 64 and (last_b & 0x40) != 0) {
        result |= (~@as(u64, 0)) << @as(u6, @intCast(shift));
    }
    return .{ .val = @bitCast(result), .pos = pos };
}

fn readEncodedPtr(
    bytes: []const u8,
    start: usize,
    end: usize,
    enc: u8,
    pc_addr: u64,
    data_rel_base: u64,
    text_rel_base: u64,
) ?EncodedPtrResult {
    if (enc == DW_EH_PE_OMIT) return .{ .val = 0, .pos = start };
    const fmt = enc & DW_EH_PE_FORMAT_MASK;
    const app = enc & DW_EH_PE_APP_MASK;
    var pos = start;
    var raw_u64: u64 = 0;

    switch (fmt) {
        DW_EH_PE_ABSPTR, DW_EH_PE_UDATA8 => {
            if (pos + 8 > end) return null;
            raw_u64 = readLeU64(bytes, pos);
            pos += 8;
        },
        DW_EH_PE_SDATA8 => {
            if (pos + 8 > end) return null;
            raw_u64 = @bitCast(std.mem.readInt(i64, bytes[pos..][0..8], .little));
            pos += 8;
        },
        DW_EH_PE_UDATA4 => {
            if (pos + 4 > end) return null;
            raw_u64 = readLeU32(bytes, pos);
            pos += 4;
        },
        DW_EH_PE_SDATA4 => {
            if (pos + 4 > end) return null;
            const s: i64 = std.mem.readInt(i32, bytes[pos..][0..4], .little);
            raw_u64 = @bitCast(s);
            pos += 4;
        },
        DW_EH_PE_UDATA2 => {
            if (pos + 2 > end) return null;
            raw_u64 = readLeU16(bytes, pos);
            pos += 2;
        },
        DW_EH_PE_SDATA2 => {
            if (pos + 2 > end) return null;
            const s: i64 = std.mem.readInt(i16, bytes[pos..][0..2], .little);
            raw_u64 = @bitCast(s);
            pos += 2;
        },
        DW_EH_PE_ULEB128 => {
            const r = readUleb128(bytes, pos, end);
            raw_u64 = r.val;
            pos = r.pos;
        },
        DW_EH_PE_SLEB128 => {
            const r = readSleb128(bytes, pos, end);
            raw_u64 = @bitCast(r.val);
            pos = r.pos;
        },
        else => return null,
    }

    const val = switch (app) {
        DW_EH_PE_PCREL => pc_addr +% raw_u64,
        DW_EH_PE_DATAREL => data_rel_base +% raw_u64,
        DW_EH_PE_TEXTREL => text_rel_base +% raw_u64,
        else => raw_u64,
    };
    return .{ .val = val, .pos = pos };
}

fn parseEhFrame(
    allocator: Allocator,
    bytes: []const u8,
    sec: Section,
    text_rel_base: u64,
    out: *std.ArrayList(FdeRange),
) Allocator.Error!void {
    if (sec.size == 0) return;
    const end_u64 = std.math.add(u64, sec.offset, sec.size) catch return;
    if (end_u64 > bytes.len) return;

    const base_off: usize = @intCast(sec.offset);
    const end_off: usize = @intCast(end_u64);
    const base_va = sec.addr;

    var cies: std.AutoHashMapUnmanaged(usize, CieInfo) = .empty;
    defer cies.deinit(allocator);

    var pos = base_off;
    while (pos + 4 <= end_off) {
        const rec_start = pos;
        var length: u64 = readLeU32(bytes, pos);
        pos += 4;
        if (length == 0) break;
        if (length == 0xffff_ffff) {
            if (pos + 8 > end_off) break;
            length = readLeU64(bytes, pos);
            pos += 8;
        }
        if (length > end_off - pos) break;
        const rec_end: usize = pos + @as(usize, @intCast(length));
        if (pos + 4 > rec_end) break;

        const cie_id_off = pos;
        const cie_id = readLeU32(bytes, pos);
        pos += 4;

        if (cie_id == 0) {
            // CIE record
            if (pos >= rec_end) {
                pos = rec_end;
                continue;
            }
            const version = bytes[pos];
            pos += 1;
            const aug_str = readCStringBounded(bytes, pos, rec_end);
            pos += aug_str.len + 1;
            if (pos > rec_end) {
                pos = rec_end;
                continue;
            }
            if (version >= 4) {
                if (pos + 2 > rec_end) {
                    pos = rec_end;
                    continue;
                }
                pos += 2; // address_size, segment_size
            }
            pos = readUleb128(bytes, pos, rec_end).pos; // code_alignment_factor
            pos = readSleb128(bytes, pos, rec_end).pos; // data_alignment_factor
            if (version == 1) {
                if (pos < rec_end) pos += 1;
            } else {
                pos = readUleb128(bytes, pos, rec_end).pos;
            }

            var fde_enc: u8 = DW_EH_PE_ABSPTR;
            var lsda_enc: u8 = DW_EH_PE_OMIT;
            var has_aug_len = false;
            if (aug_str.len > 0 and aug_str[0] == 'z') {
                has_aug_len = true;
                const aug_len_r = readUleb128(bytes, pos, rec_end);
                pos = aug_len_r.pos;
                const aug_end = @min(rec_end, pos +| @as(usize, @intCast(@min(aug_len_r.val, rec_end))));
                for (aug_str[1..]) |ch| {
                    if (pos >= aug_end) break;
                    switch (ch) {
                        'R' => {
                            fde_enc = bytes[pos];
                            pos += 1;
                        },
                        'L' => {
                            lsda_enc = bytes[pos];
                            pos += 1;
                        },
                        'P' => {
                            const p_enc = bytes[pos];
                            pos += 1;
                            const pc_here = base_va + @as(u64, pos - base_off);
                            const pr = readEncodedPtr(bytes, pos, aug_end, p_enc & ~DW_EH_PE_INDIRECT, pc_here, base_va, text_rel_base) orelse break;
                            pos = pr.pos;
                        },
                        'S', 'B', 'G' => {},
                        else => break,
                    }
                }
            }
            try cies.put(allocator, rec_start, .{
                .fde_enc = fde_enc,
                .lsda_enc = lsda_enc,
                .has_aug_len = has_aug_len,
            });
        } else {
            // FDE record: cie_pointer is backward offset from cie_id_off
            if (cie_id <= cie_id_off) {
                const cie_off = cie_id_off - cie_id;
                if (cies.get(cie_off)) |cie| {
                    const enc = cie.fde_enc & ~DW_EH_PE_INDIRECT;
                    const pc_here = base_va + @as(u64, pos - base_off);
                    if (readEncodedPtr(bytes, pos, rec_end, enc, pc_here, base_va, text_rel_base)) |start_r| {
                        pos = start_r.pos;
                        // Range uses format bits only (never PCREL)
                        const range_enc = enc & DW_EH_PE_FORMAT_MASK;
                        if (readEncodedPtr(bytes, pos, rec_end, range_enc, 0, 0, 0)) |range_r| {
                            if (start_r.val != 0 and range_r.val >= 4) {
                                try out.append(allocator, .{
                                    .addr = start_r.val,
                                    .size = range_r.val,
                                });
                            }
                        }
                    }
                }
            }
        }
        pos = rec_end;
    }
}

// ---- AArch64 Branch & Control-Flow Decoder ----

pub const FlowKind = enum {
    normal,
    b,
    bl,
    b_cond,
    cbz,
    cbnz,
    tbz,
    tbnz,
    ret,
    br,
    blr,
    svc,
    brk,
};

pub const DecodedFlow = struct {
    kind: FlowKind,
    target: u64 = 0,
    reg: u5 = 0,
    cond: u4 = 0,
    imm16: u16 = 0,
};

/// Decode AArch64 control-flow instructions (`B`, `BL`, `B.cond`, `CBZ`/`CBNZ`,
/// `TBZ`/`TBNZ`, `RET`, `BR`, `BLR`, `SVC`, `BRK`).
pub fn decodeFlow(word: u32, pc: u64) DecodedFlow {
    // Unconditional branch (immediate): B / BL
    if ((word & 0x7c00_0000) == 0x1400_0000) {
        const target = pc +% sext26Scaled(word);
        return .{
            .kind = if ((word >> 31) != 0) .bl else .b,
            .target = target,
        };
    }
    // Compare and branch: CBZ / CBNZ
    if ((word & 0x7e00_0000) == 0x3400_0000) {
        const target = pc +% sext19Scaled(word);
        return .{
            .kind = if (((word >> 24) & 1) != 0) .cbnz else .cbz,
            .target = target,
            .reg = @intCast(word & 31),
        };
    }
    // Test bit and branch: TBZ / TBNZ
    if ((word & 0x7e00_0000) == 0x3600_0000) {
        const target = pc +% sext14Scaled(word);
        return .{
            .kind = if (((word >> 24) & 1) != 0) .tbnz else .tbz,
            .target = target,
            .reg = @intCast(word & 31),
        };
    }
    // Conditional branch: B.cond (bit 24 = 0, bit 4 = 0)
    if ((word & 0xff00_0010) == 0x5400_0000) {
        const target = pc +% sext19Scaled(word);
        return .{
            .kind = .b_cond,
            .target = target,
            .cond = @intCast(word & 0x0f),
        };
    }
    // Unconditional branch (register): BR / BLR / RET
    if ((word & 0xfe1f_fc1f) == 0xd61f_0000) {
        const opc = (word >> 21) & 0x0f;
        const rn: u5 = @intCast((word >> 5) & 31);
        return switch (opc) {
            0 => .{ .kind = .br, .reg = rn },
            1 => .{ .kind = .blr, .reg = rn },
            2 => .{ .kind = .ret, .reg = rn },
            else => .{ .kind = .normal },
        };
    }
    // Exception generation: SVC / BRK
    if ((word & 0xffe0_001f) == 0xd400_0001) {
        return .{ .kind = .svc, .imm16 = @intCast((word >> 5) & 0xffff) };
    }
    if ((word & 0xffe0_001f) == 0xd420_0000) {
        return .{ .kind = .brk, .imm16 = @intCast((word >> 5) & 0xffff) };
    }
    return .{ .kind = .normal };
}

// ---- AArch64 `BR` Jump-Table Recovery ----

pub const JumpTableKind = enum {
    /// Clang / Zig CC / GCC relative offset table (`ADRP+ADD`/`ADR` + `LDR{B,H,W,SB,SH,SW}` + `ADD` + `BR`)
    offset_table,
    /// Computed-goto / direct-threaded 64-bit pointer table (`ADRP+ADD`/`ADR` + `LDR X` + `BR`)
    ptr_table,
};

pub const EntryEncoding = enum {
    u8,
    i8,
    u16,
    i16,
    u32,
    i32,
    u64_ptr,

    pub fn byteSize(self: EntryEncoding) u64 {
        return switch (self) {
            .u8, .i8 => 1,
            .u16, .i16 => 2,
            .u32, .i32 => 4,
            .u64_ptr => 8,
        };
    }
};

pub const JumpTable = struct {
    br_pc: u64,
    ldr_pc: u64 = 0,
    table_va: u64,
    jump_base: u64,
    kind: JumpTableKind,
    encoding: EntryEncoding,
    scale_shift: u3,
    index_reg: u5,
    base_reg: u5,
    target_reg: u5,
    num_cases: u32,
    unique_targets: u32,
    default_pc: ?u64,
    /// Exact target PC for each switch case `0 .. num_cases - 1`.
    targets: []u64,
};

const ConstAddrDef = struct {
    insn_idx: u32,
    reg: u5,
    addr: u64,
};

const LdrRegInfo = struct {
    rt: u5,
    rn: u5,
    rm: u5,
    encoding: EntryEncoding,
    scaled: bool,
};

const AddRegInfo = struct {
    rd: u5,
    rn: u5,
    rm: u5,
    shift: u3,
    is_extended: bool,
    ext_opt: u3,
};

fn decodeAdr(word: u32, pc: u64) ?struct { rd: u5, addr: u64 } {
    if ((word & 0x9f00_0000) != 0x1000_0000) return null;
    const immlo: u32 = (word >> 29) & 3;
    const immhi: u32 = (word >> 5) & 0x7ffff;
    const imm21 = sext21((immhi << 2) | immlo);
    return .{
        .rd = @intCast(word & 31),
        .addr = pc +% imm21,
    };
}

fn decodeAdrp(word: u32, pc: u64) ?struct { rd: u5, page: u64 } {
    if ((word & 0x9f00_0000) != 0x9000_0000) return null;
    const immlo: u32 = (word >> 29) & 3;
    const immhi: u32 = (word >> 5) & 0x7ffff;
    const imm21 = sext21((immhi << 2) | immlo);
    return .{
        .rd = @intCast(word & 31),
        .page = (pc & ~@as(u64, 0xfff)) +% (imm21 << 12),
    };
}

fn decodeAddImm64(word: u32) ?struct { rd: u5, rn: u5, imm: u64 } {
    if ((word & 0xff80_0000) != 0x9100_0000) return null;
    const sh = (word >> 22) & 1;
    const imm12: u64 = (word >> 10) & 0xfff;
    return .{
        .rd = @intCast(word & 31),
        .rn = @intCast((word >> 5) & 31),
        .imm = if (sh != 0) imm12 << 12 else imm12,
    };
}

fn decodeMovReg(word: u32) ?struct { rd: u5, rm: u5 } {
    // ORR Xd, XZR, Xm (64-bit) or ORR Wd, WZR, Wm (32-bit)
    if ((word & 0x7fe0_ffe0) == 0x2a00_03e0) {
        return .{ .rd = @intCast(word & 31), .rm = @intCast((word >> 16) & 31) };
    }
    // ADD Xd, Xn, #0
    if ((word & 0xffc0_03e0) == 0x9100_0000 and ((word >> 10) & 0xfff) == 0) {
        const rd: u5 = @intCast(word & 31);
        const rn: u5 = @intCast((word >> 5) & 31);
        if (rd != 31 and rn != 31) return .{ .rd = rd, .rm = rn };
    }
    return null;
}

fn decodeAddReg64(word: u32) ?AddRegInfo {
    // ADD (shifted register) 64-bit: 1 0 0 01011 shift(2) 0 Rm(5) imm6(6) Rn(5) Rd(5)
    if ((word & 0xff20_0000) == 0x8b00_0000) {
        const sh_type = (word >> 22) & 3;
        const imm6 = (word >> 10) & 63;
        if (sh_type != 0 or imm6 > 4) return null; // only LSL #0..4
        return .{
            .rd = @intCast(word & 31),
            .rn = @intCast((word >> 5) & 31),
            .rm = @intCast((word >> 16) & 31),
            .shift = @intCast(imm6),
            .is_extended = false,
            .ext_opt = 0,
        };
    }
    // ADD (extended register) 64-bit: 1 0 0 01011 00 1 Rm(5) opt(3) imm3(3) Rn(5) Rd(5)
    if ((word & 0xffe0_0000) == 0x8b20_0000) {
        const imm3 = (word >> 10) & 7;
        if (imm3 > 4) return null;
        return .{
            .rd = @intCast(word & 31),
            .rn = @intCast((word >> 5) & 31),
            .rm = @intCast((word >> 16) & 31),
            .shift = @intCast(imm3),
            .is_extended = true,
            .ext_opt = @intCast((word >> 13) & 7),
        };
    }
    return null;
}

fn decodeLdrRegOffset(word: u32) ?LdrRegInfo {
    // size(31:30) 111 0(26) 00 opc(23:22) 1 Rm(20:16) opt(15:13) S(12) 10 Rn(9:5) Rt(4:0)
    if ((word & 0x3f20_0c00) != 0x3820_0800) return null;
    const size = (word >> 30) & 3;
    const opc = (word >> 22) & 3;
    const enc: EntryEncoding = switch (size) {
        0 => switch (opc) {
            1 => .u8,
            2, 3 => .i8,
            else => return null,
        },
        1 => switch (opc) {
            1 => .u16,
            2, 3 => .i16,
            else => return null,
        },
        2 => switch (opc) {
            1 => .u32,
            2 => .i32,
            else => return null,
        },
        3 => switch (opc) {
            1 => .u64_ptr,
            else => return null,
        },
        else => unreachable,
    };
    return .{
        .rt = @intCast(word & 31),
        .rn = @intCast((word >> 5) & 31),
        .rm = @intCast((word >> 16) & 31),
        .encoding = enc,
        .scaled = ((word >> 12) & 1) != 0,
    };
}

/// Also decode `LDR* Rt, [Rn, #0]` (unsigned imm 0) when preceded by `ADD Rn, xTable, xIdx, lsl #s`.
fn decodeLdrZeroOff(word: u32) ?struct { rt: u5, rn: u5, encoding: EntryEncoding } {
    // size(31:30) 111 0 01 opc(23:22) imm12(21:10)=0 Rn(9:5) Rt(4:0)
    if ((word & 0x3f3f_fc00) != 0x3900_0000) return null;
    const size = (word >> 30) & 3;
    const opc = (word >> 22) & 3;
    const enc: EntryEncoding = switch (size) {
        0 => switch (opc) {
            1 => .u8,
            2, 3 => .i8,
            else => return null,
        },
        1 => switch (opc) {
            1 => .u16,
            2, 3 => .i16,
            else => return null,
        },
        2 => switch (opc) {
            1 => .u32,
            2 => .i32,
            else => return null,
        },
        3 => switch (opc) {
            1 => .u64_ptr,
            else => return null,
        },
        else => unreachable,
    };
    return .{
        .rt = @intCast(word & 31),
        .rn = @intCast((word >> 5) & 31),
        .encoding = enc,
    };
}

/// Decode `LSL Xd, Xn, #shift` (UBFM) or `SBFIZ`/`SXTW` (SBFM) between LDR and ADD.
fn decodeShiftOrExtend(word: u32) ?struct { rd: u5, rn: u5, shift: u3, signed: bool } {
    // UBFM 64-bit: 1101001101 immr(6) imms(6) Rn Rd
    if ((word & 0xffc0_0000) == 0xd340_0000) {
        const immr = (word >> 16) & 63;
        const imms = (word >> 10) & 63;
        if (imms + 1 == immr and immr >= 60) {
            return .{
                .rd = @intCast(word & 31),
                .rn = @intCast((word >> 5) & 31),
                .shift = @intCast(64 - immr),
                .signed = false,
            };
        }
        // UXTW / UXTH / UXTB (immr == 0)
        if (immr == 0 and (imms == 7 or imms == 15 or imms == 31)) {
            return .{
                .rd = @intCast(word & 31),
                .rn = @intCast((word >> 5) & 31),
                .shift = 0,
                .signed = false,
            };
        }
    }
    // SBFM 64-bit: 1001001101 immr(6) imms(6) Rn Rd
    if ((word & 0xffc0_0000) == 0x9340_0000) {
        const immr = (word >> 16) & 63;
        const imms = (word >> 10) & 63;
        if (immr == 0 and (imms == 7 or imms == 15 or imms == 31)) {
            return .{
                .rd = @intCast(word & 31),
                .rn = @intCast((word >> 5) & 31),
                .shift = 0,
                .signed = true,
            };
        }
        if (immr >= 60 and imms < immr) {
            return .{
                .rd = @intCast(word & 31),
                .rn = @intCast((word >> 5) & 31),
                .shift = @intCast(64 - immr),
                .signed = true,
            };
        }
    }
    return null;
}

/// Decode `CMP Wn/Xn, #imm12[, lsl #12]` (`SUBS WZR/XZR, Rn, #imm`).
fn decodeCmpImm(word: u32) ?struct { rn: u5, imm: u32 } {
    if ((word & 0x7f80_001f) != 0x7100_001f) return null;
    const sh = (word >> 22) & 1;
    const imm12: u32 = (word >> 10) & 0xfff;
    return .{
        .rn = @intCast((word >> 5) & 31),
        .imm = if (sh != 0) imm12 << 12 else imm12,
    };
}

/// Decode `CMP Wn/Xn, Wm/Xm` (`SUBS WZR/XZR, Rn, Rm`).
fn decodeCmpReg(word: u32) ?struct { rn: u5, rm: u5 } {
    if ((word & 0x7fe0_fc1f) != 0x6b00_001f) return null;
    return .{
        .rn = @intCast((word >> 5) & 31),
        .rm = @intCast((word >> 16) & 31),
    };
}

/// Decode `MOVZ Wd/Xd, #imm16` (hw == 0).
fn decodeMovzSmall(word: u32) ?struct { rd: u5, imm: u32 } {
    if ((word & 0x7fe0_0000) != 0x5280_0000) return null;
    return .{
        .rd = @intCast(word & 31),
        .imm = (word >> 5) & 0xffff,
    };
}

/// Decode `LDRB Wt, [...]` (unsigned offset, post-index, pre-index, or reg offset)
/// to recognize naturally byte-bounded (`0..255`) opcode dispatch indices.
fn isLdrbWritingReg(word: u32, reg: u5) bool {
    if ((word & 31) != reg) return false;
    // LDRB unsigned imm: 0011 1001 01 ...
    if ((word & 0xffc0_0000) == 0x3940_0000) return true;
    // LDRB pre/post/unscaled: 0011 1000 01 0 ...
    if ((word & 0xffe0_0000) == 0x3840_0000) return true;
    // LDRB register: 0011 1000 01 1 ... 10 ...
    if ((word & 0xffe0_0c00) == 0x3860_0800) return true;
    return false;
}

/// Decode `AND Wd/Xd, Wn/Xn, #imm` when the bitmask is a contiguous low-bit mask `(1<<k)-1`.
fn decodeAndLowMask(word: u32, reg: u5) ?u32 {
    // AND (immediate): sf 00 100100 N immr(6) imms(6) Rn Rd
    if ((word & 0x7f80_0000) != 0x1200_0000) return null;
    if ((word & 31) != reg) return null;
    const immr = (word >> 16) & 63;
    const imms = (word >> 10) & 63;
    if (immr == 0 and imms < 10) {
        // Mask has (imms + 1) contiguous 1-bits starting at bit 0!
        return (@as(u32, 1) << @intCast(imms + 1)) - 1;
    }
    return null;
}

/// Does an AArch64 instruction write general-purpose register `reg` (0..30)?
/// Conservative check used only to stop backward def searches cleanly.
fn insnWritesGpr(word: u32, reg: u5) bool {
    if (reg == 31) return false;
    const op0 = (word >> 25) & 0x0f;
    return switch (op0) {
        0b1000, 0b1001 => blk: {
            // Data processing immediate: rd = bits[4:0] (except CMP/CMN/TST where rd==31)
            break :blk (word & 31) == reg;
        },
        0b0101, 0b1101 => blk: {
            // Data processing register: rd = bits[4:0]
            break :blk (word & 31) == reg;
        },
        0b0100, 0b0110, 0b1100, 0b1110 => blk: {
            // Loads/stores: ignore stores; loads write rt = bits[4:0] (and rt2 for LDP)
            const is_vec = ((word >> 26) & 1) != 0;
            if (is_vec) break :blk false;
            // LDP: bits[29:27]=101, bit[22]=1
            if ((word & 0x3a40_0000) == 0x2840_0000) {
                const rt: u5 = @intCast(word & 31);
                const rt2: u5 = @intCast((word >> 10) & 31);
                break :blk rt == reg or rt2 == reg;
            }
            // Single load: opc != 0 (bits 23:22)
            if ((word & 0x3b00_0000) == 0x3800_0000 or (word & 0x3b00_0000) == 0x3900_0000) {
                const opc = (word >> 22) & 3;
                if (opc != 0) break :blk (word & 31) == reg;
            }
            // LDR literal: 0x18000000 / 0x58000000 / 0x98000000
            if ((word & 0x3b00_0000) == 0x1800_0000) {
                break :blk (word & 31) == reg;
            }
            break :blk false;
        },
        else => false,
    };
}

/// Precompute all `ADR` and `ADRP`(+`ADD`) constant-address definitions in a function
/// that has at least one `BR`. Runs in O(N) once per such function so prologue-hoisted
/// jump-table bases (like `x19` in `sqlite3VdbeExec` and `x22` in `JS_CallInternal`)
/// resolve in O(1) even when a function has hundreds of `BR` sites!
fn collectConstAddrDefs(
    allocator: Allocator,
    elf: *const ElfImage,
    words: []const u32,
    fn_start: u64,
    out: *std.ArrayList(ConstAddrDef),
) Allocator.Error!void {
    out.clearRetainingCapacity();
    var page_valid = [_]bool{false} ** 31;
    var page_val = [_]u64{0} ** 31;
    var addr_valid = [_]bool{false} ** 31;
    var addr_val = [_]u64{0} ** 31;

    for (words, 0..) |w, idx| {
        const pc = fn_start + @as(u64, idx) * 4;
        if (decodeAdrp(w, pc)) |a| {
            if (a.rd < 31) {
                page_valid[a.rd] = true;
                page_val[a.rd] = a.page;
                addr_valid[a.rd] = true;
                addr_val[a.rd] = a.page;
                if (elf.isReadOnlyData(a.page) or elf.isReadOnlyText(a.page)) {
                    try out.append(allocator, .{ .insn_idx = @intCast(idx), .reg = a.rd, .addr = a.page });
                }
            }
            continue;
        }
        if (decodeAdr(w, pc)) |a| {
            if (a.rd < 31) {
                page_valid[a.rd] = false;
                addr_valid[a.rd] = true;
                addr_val[a.rd] = a.addr;
                if (elf.isReadOnlyData(a.addr) or elf.isReadOnlyText(a.addr)) {
                    try out.append(allocator, .{ .insn_idx = @intCast(idx), .reg = a.rd, .addr = a.addr });
                }
            }
            continue;
        }
        if (decodeAddImm64(w)) |a| {
            if (a.rd < 31 and a.rn < 31 and (page_valid[a.rn] or addr_valid[a.rn])) {
                const base = if (page_valid[a.rn]) page_val[a.rn] else addr_val[a.rn];
                const full = base +% a.imm;
                page_valid[a.rd] = false;
                addr_valid[a.rd] = true;
                addr_val[a.rd] = full;
                if (elf.isReadOnlyData(full) or elf.isReadOnlyText(full)) {
                    try out.append(allocator, .{ .insn_idx = @intCast(idx), .reg = a.rd, .addr = full });
                }
                continue;
            }
        }
        if (decodeMovReg(w)) |m| {
            if (m.rd < 31 and m.rm < 31 and addr_valid[m.rm]) {
                page_valid[m.rd] = page_valid[m.rm];
                page_val[m.rd] = page_val[m.rm];
                addr_valid[m.rd] = true;
                addr_val[m.rd] = addr_val[m.rm];
                if (elf.isReadOnlyData(addr_val[m.rd]) or elf.isReadOnlyText(addr_val[m.rd])) {
                    try out.append(allocator, .{ .insn_idx = @intCast(idx), .reg = m.rd, .addr = addr_val[m.rd] });
                }
                continue;
            }
        }
        // Invalidate destination GPR if overwritten by another instruction
        const rd: u5 = @intCast(w & 31);
        if (rd < 31 and insnWritesGpr(w, rd)) {
            page_valid[rd] = false;
            addr_valid[rd] = false;
        }
    }
}

/// Resolve a constant address (table base or jump base) loaded into `reg` at or before `use_idx`.
fn resolveConstAddr(
    words: []const u32,
    fn_start: u64,
    use_idx: usize,
    reg: u5,
    const_defs: []const ConstAddrDef,
    allow_hoisted: bool,
) ?u64 {
    if (reg >= 31) return null;
    // 1. Local backward search up to 32 instructions before `use_idx`
    var cur_reg = reg;
    var add_off: u64 = 0;
    const min_idx: usize = if (use_idx > 32) use_idx - 32 else 0;
    var k: usize = use_idx;
    while (k > min_idx) {
        k -= 1;
        const w = words[k];
        const pc = fn_start + @as(u64, k) * 4;
        // Stop local trace on hard barriers like RET/BR
        const f = decodeFlow(w, pc);
        if (f.kind == .ret or f.kind == .br) break;

        if (decodeAdr(w, pc)) |a| {
            if (a.rd == cur_reg) return a.addr +% add_off;
        }
        if (decodeAdrp(w, pc)) |a| {
            if (a.rd == cur_reg) return a.page +% add_off;
        }
        if (decodeAddImm64(w)) |a| {
            if (a.rd == cur_reg and a.rn < 31) {
                add_off +%= a.imm;
                cur_reg = a.rn;
                continue;
            }
        }
        if (decodeMovReg(w)) |m| {
            if (m.rd == cur_reg and m.rm < 31) {
                cur_reg = m.rm;
                continue;
            }
        }
        if (insnWritesGpr(w, cur_reg)) break;
    }

    if (!allow_hoisted) return null;

    // 2. Function-level hoisted definition (prologue / loop preheader) closest before `use_idx`
    var best_before: ?u64 = null;
    for (const_defs) |def| {
        if (def.reg == cur_reg and def.insn_idx < use_idx) {
            best_before = def.addr +% add_off;
        }
    }
    if (best_before) |va| return va;

    // 3. Fallback: any definition in the function (in case entry block is laid out after loop)
    for (const_defs) |def| {
        if (def.reg == cur_reg) return def.addr +% add_off;
    }
    return null;
}

const BoundInfo = struct {
    exact_count: ?u32 = null,
    max_probe: u32 = 512,
    default_pc: ?u64 = null,
};

fn findSwitchBound(words: []const u32, fn_start: u64, ldr_idx: usize, idx_reg: u5) BoundInfo {
    var info = BoundInfo{};
    var cur_idx = idx_reg;
    const min_idx: usize = if (ldr_idx > 48) ldr_idx - 48 else 0;

    var k: usize = ldr_idx;
    while (k > min_idx) {
        k -= 1;
        const w = words[k];
        const pc = fn_start + @as(u64, k) * 4;

        // Track simple aliases/extensions of index register
        if (decodeMovReg(w)) |m| {
            if (m.rd == cur_idx and m.rm < 31) {
                cur_idx = m.rm;
                continue;
            }
        }
        if (decodeShiftOrExtend(w)) |se| {
            if (se.rd == cur_idx and se.shift == 0 and se.rn < 31) {
                cur_idx = se.rn;
                continue;
            }
        }

        // Check `AND wIdx, wSrc, #low_mask` (e.g. 16-entry nibble switch)
        if (decodeAndLowMask(w, cur_idx)) |mask| {
            if (info.exact_count == null and mask >= 1 and mask <= 1023) {
                info.exact_count = mask + 1;
                return info;
            }
        }

        // Check `LDRB wIdx, [...]` (byte-bounded 0..255 opcode dispatch)
        if (isLdrbWritingReg(w, cur_idx)) {
            info.max_probe = 256;
        }

        // Look for `CMP cur_idx, #imm` followed by `B.cond` within 1..4 insns
        if (decodeCmpImm(w)) |cmp| {
            if (cmp.rn == cur_idx and cmp.imm <= 4095) {
                const max_b = @min(ldr_idx, k + 5);
                var b_i = k + 1;
                while (b_i < max_b) : (b_i += 1) {
                    const bf = decodeFlow(words[b_i], fn_start + @as(u64, b_i) * 4);
                    if (bf.kind != .b_cond) continue;
                    // HI (8): unsigned > -> cases 0..imm (imm+1)
                    // HS (2): unsigned >= -> cases 0..imm-1 (imm)
                    // GT (12): signed > -> cases 0..imm (imm+1)
                    // GE (10): signed >= -> cases 0..imm-1 (imm)
                    switch (bf.cond) {
                        8, 12 => {
                            info.exact_count = cmp.imm + 1;
                            info.default_pc = bf.target;
                            return info;
                        },
                        2, 10 => {
                            info.exact_count = cmp.imm;
                            info.default_pc = bf.target;
                            return info;
                        },
                        9, 13 => { // LS / LE jumping to table BB
                            if (bf.target > pc and bf.target <= fn_start + @as(u64, ldr_idx) * 4) {
                                info.exact_count = cmp.imm + 1;
                                return info;
                            }
                        },
                        3, 11 => { // LO / LT jumping to table BB
                            if (bf.target > pc and bf.target <= fn_start + @as(u64, ldr_idx) * 4) {
                                info.exact_count = cmp.imm;
                                return info;
                            }
                        },
                        else => {},
                    }
                }
            }
        }

        // Also handle `CMP cur_idx, wBound` where `wBound` was loaded by `MOVZ wBound, #imm`
        if (decodeCmpReg(w)) |cmp| {
            if (cmp.rn == cur_idx) {
                var bound_imm: ?u32 = null;
                const m_min = if (k > 8) k - 8 else 0;
                var m_i = k;
                while (m_i > m_min) {
                    m_i -= 1;
                    if (decodeMovzSmall(words[m_i])) |mz| {
                        if (mz.rd == cmp.rm and mz.imm <= 4095) {
                            bound_imm = mz.imm;
                            break;
                        }
                    }
                }
                if (bound_imm) |bval| {
                    const max_b = @min(ldr_idx, k + 5);
                    var b_i = k + 1;
                    while (b_i < max_b) : (b_i += 1) {
                        const bf = decodeFlow(words[b_i], fn_start + @as(u64, b_i) * 4);
                        if (bf.kind != .b_cond) continue;
                        switch (bf.cond) {
                            8, 12 => {
                                info.exact_count = bval + 1;
                                info.default_pc = bf.target;
                                return info;
                            },
                            2, 10 => {
                                info.exact_count = bval;
                                info.default_pc = bf.target;
                                return info;
                            },
                            else => {},
                        }
                    }
                }
            }
        }
    }
    return info;
}

fn readJumpTableTarget(
    elf: *const ElfImage,
    kind: JumpTableKind,
    encoding: EntryEncoding,
    table_va: u64,
    jump_base: u64,
    scale_shift: u3,
    force_signed_ext: bool,
    idx: u32,
) ?u64 {
    const elem_va = table_va +% @as(u64, idx) * encoding.byteSize();
    if (kind == .ptr_table) {
        return elf.readU64(elem_va);
    }
    const off_i64: i64 = switch (encoding) {
        .u8 => blk: {
            const v = elf.readU8(elem_va) orelse return null;
            break :blk if (force_signed_ext) @as(i64, @as(i8, @bitCast(v))) else @as(i64, v);
        },
        .i8 => @as(i64, elf.readI8(elem_va) orelse return null),
        .u16 => blk: {
            const v = elf.readU16(elem_va) orelse return null;
            break :blk if (force_signed_ext) @as(i64, @as(i16, @bitCast(v))) else @as(i64, v);
        },
        .i16 => @as(i64, elf.readI16(elem_va) orelse return null),
        .u32 => blk: {
            const v = elf.readU32(elem_va) orelse return null;
            break :blk if (force_signed_ext) @as(i64, @as(i32, @bitCast(v))) else @as(i64, v);
        },
        .i32 => @as(i64, elf.readI32(elem_va) orelse return null),
        .u64_ptr => return null,
    };
    const scaled: u64 = @as(u64, @bitCast(off_i64)) << scale_shift;
    return jump_base +% scaled;
}

fn recoverJumpTableAtBr(
    allocator: Allocator,
    elf: *const ElfImage,
    words: []const u32,
    fn_start: u64,
    fn_end: u64,
    br_idx: usize,
    target_reg: u5,
    const_defs: []const ConstAddrDef,
    seen_insn_gen: []u32,
    gen_counter: *u32,
) Allocator.Error!?JumpTable {
    const br_pc = fn_start + @as(u64, br_idx) * 4;
    if (target_reg >= 31) return null;

    // Search backwards up to 16 instructions for the producer of `target_reg`
    const min_def = if (br_idx > 16) br_idx - 16 else 0;
    var def_idx: ?usize = null;
    var k = br_idx;
    while (k > min_def) {
        k -= 1;
        const w = words[k];
        const f = decodeFlow(w, fn_start + @as(u64, k) * 4);
        if (f.kind == .ret or f.kind == .br or f.kind == .b or f.kind == .b_cond or f.kind == .cbz or f.kind == .cbnz or f.kind == .tbz or f.kind == .tbnz) break;
        if (insnWritesGpr(w, target_reg)) {
            def_idx = k;
            break;
        }
    }
    const di = def_idx orelse return null;
    const def_word = words[di];

    var kind: JumpTableKind = .offset_table;
    var encoding: EntryEncoding = .u8;
    var scale_shift: u3 = 0;
    var force_signed = false;
    var table_base_reg: u5 = 0;
    var idx_reg: u5 = 0;
    var ldr_idx: usize = di;
    var jump_base: u64 = 0;

    if (decodeAddReg64(def_word)) |add_info| {
        // ---- Pattern A: Offset Jump Table (`ADD xTarget, xJumpBase, xOff[, lsl #scale]`) ----
        kind = .offset_table;
        scale_shift = add_info.shift;
        if (add_info.is_extended and (add_info.ext_opt == 4 or add_info.ext_opt == 5 or add_info.ext_opt == 6)) {
            force_signed = true;
        }

        // Try (base=rn, off=rm) first; if shift==0 and !is_extended, also allow swapped (base=rm, off=rn)
        const CandidatePair = struct { base_r: u5, off_r: u5 };
        var pairs: [2]CandidatePair = undefined;
        var num_pairs: usize = 1;
        pairs[0] = .{ .base_r = add_info.rn, .off_r = add_info.rm };
        if (add_info.shift == 0 and !add_info.is_extended and add_info.rn != add_info.rm) {
            pairs[1] = .{ .base_r = add_info.rm, .off_r = add_info.rn };
            num_pairs = 2;
        }

        var matched = false;
        for (pairs[0..num_pairs]) |pair| {
            const jb = resolveConstAddr(words, fn_start, di, pair.base_r, const_defs, true) orelse continue;
            // Jump base should be in executable code near/inside the function
            if (!elf.isExecVA(jb)) continue;

            // Trace `pair.off_r` backwards up to 20 instructions to find `LDR{B,H,W,SB,SH,SW}`
            var cur_off_reg = pair.off_r;
            var extra_shift: u3 = scale_shift;
            var extra_signed = force_signed;
            const min_ldr = if (di > 20) di - 20 else 0;
            var j = di;
            while (j > min_ldr) {
                j -= 1;
                const w = words[j];
                const f = decodeFlow(w, fn_start + @as(u64, j) * 4);
                if (f.kind == .ret or f.kind == .br or f.kind == .b) break;

                if (decodeLdrRegOffset(w)) |ldr| {
                    if (ldr.rt == cur_off_reg and ldr.encoding != .u64_ptr) {
                        encoding = ldr.encoding;
                        table_base_reg = ldr.rn;
                        idx_reg = ldr.rm;
                        ldr_idx = j;
                        scale_shift = extra_shift;
                        force_signed = extra_signed;
                        jump_base = jb;
                        matched = true;
                        break;
                    }
                }
                if (decodeLdrZeroOff(w)) |ldr0| {
                    if (ldr0.rt == cur_off_reg and ldr0.encoding != .u64_ptr) {
                        // Look for `ADD ldr0.rn, xTable, xIdx, lsl #s` right before
                        const min_a = if (j > 8) j - 8 else 0;
                        var a_i = j;
                        while (a_i > min_a) {
                            a_i -= 1;
                            if (decodeAddReg64(words[a_i])) |addr_add| {
                                if (addr_add.rd == ldr0.rn) {
                                    encoding = ldr0.encoding;
                                    table_base_reg = addr_add.rn;
                                    idx_reg = addr_add.rm;
                                    ldr_idx = a_i;
                                    scale_shift = extra_shift;
                                    force_signed = extra_signed;
                                    jump_base = jb;
                                    matched = true;
                                    break;
                                }
                            }
                        }
                        if (matched) break;
                    }
                }
                if (decodeShiftOrExtend(w)) |se| {
                    if (se.rd == cur_off_reg and se.rn < 31) {
                        if (@as(u4, extra_shift) + se.shift <= 4) {
                            extra_shift += se.shift;
                        }
                        if (se.signed) extra_signed = true;
                        cur_off_reg = se.rn;
                        continue;
                    }
                }
                if (decodeMovReg(w)) |m| {
                    if (m.rd == cur_off_reg and m.rm < 31) {
                        cur_off_reg = m.rm;
                        continue;
                    }
                }
                if (insnWritesGpr(w, cur_off_reg)) break;
            }
            if (matched) break;
        }
        if (!matched) return null;
    } else if (decodeLdrRegOffset(def_word)) |ldr| {
        // ---- Pattern B: Direct-Threaded 64-bit Pointer Table (`LDR xTarget, [xTable, xIdx, lsl #3]`) ----
        if (ldr.encoding != .u64_ptr or !ldr.scaled) return null;
        kind = .ptr_table;
        encoding = .u64_ptr;
        table_base_reg = ldr.rn;
        idx_reg = ldr.rm;
        ldr_idx = di;
        jump_base = 0;
    } else {
        return null;
    }

    // Resolve `table_va` (either locally or hoisted into prologue / loop preheader)
    const table_va = resolveConstAddr(words, fn_start, ldr_idx, table_base_reg, const_defs, true) orelse return null;
    if (!elf.isReadOnlyData(table_va) and !elf.isReadOnlyText(table_va)) return null;

    // Determine case count via bounds check (`CMP` + `B.HI`/`B.HS`), `AND` mask, `LDRB`, or safe scan
    const bound = findSwitchBound(words, fn_start, ldr_idx, idx_reg);

    var targets: std.ArrayList(u64) = .empty;
    errdefer targets.deinit(allocator);

    if (bound.exact_count) |n_raw| {
        if (n_raw < 2 or n_raw > 4096) return null;
        try targets.ensureTotalCapacity(allocator, n_raw);
        for (0..n_raw) |ci| {
            const t = readJumpTableTarget(elf, kind, encoding, table_va, jump_base, scale_shift, force_signed, @intCast(ci)) orelse return null;
            if (t < fn_start or t >= fn_end or (t & 3) != 0) return null;
            targets.appendAssumeCapacity(t);
        }
    } else {
        // Probe contiguous valid in-function entries up to `bound.max_probe`
        var ci: u32 = 0;
        while (ci < bound.max_probe) : (ci += 1) {
            const t = readJumpTableTarget(elf, kind, encoding, table_va, jump_base, scale_shift, force_signed, ci) orelse break;
            if (t < fn_start or t >= fn_end or (t & 3) != 0) break;
            try targets.append(allocator, t);
        }
        if (targets.items.len < 2) return null;
    }

    // Count unique target PCs in O(num_cases) with zero allocations via generation counter
    gen_counter.* +%= 1;
    if (gen_counter.* == 0) {
        @memset(seen_insn_gen, 0);
        gen_counter.* = 1;
    }
    const g = gen_counter.*;
    var uniq_count: u32 = 0;
    for (targets.items) |t| {
        const tidx: usize = @intCast((t - fn_start) >> 2);
        if (seen_insn_gen[tidx] != g) {
            seen_insn_gen[tidx] = g;
            uniq_count += 1;
        }
    }

    return JumpTable{
        .br_pc = br_pc,
        .ldr_pc = fn_start + @as(u64, ldr_idx) * 4,
        .table_va = table_va,
        .jump_base = jump_base,
        .kind = kind,
        .encoding = encoding,
        .scale_shift = scale_shift,
        .index_reg = idx_reg,
        .base_reg = table_base_reg,
        .target_reg = target_reg,
        .num_cases = @intCast(targets.items.len),
        .unique_targets = uniq_count,
        .default_pc = bound.default_pc,
        .targets = try targets.toOwnedSlice(allocator),
    };
}

// ---- Whole-Function CFG Reconstruction & Classification ----

pub const BasicBlock = struct {
    id: u32,
    start_pc: u64,
    end_pc: u64,
    insn_count: u32,
    term_kind: FlowKind,
    succ_start: u32,
    succ_len: u32,
};

pub const FunctionCfg = struct {
    allocator: Allocator,
    addr: u64,
    size: u64,
    name: []const u8,
    source: FuncSource,
    is_plt: bool,
    insn_count: u32,
    bb_count: u32,
    edge_count: u32,
    blocks: []BasicBlock,
    /// Flat CSR destination BB-id array indexed by `bb.succ_start .. bb.succ_start + bb.succ_len`.
    edges: []u32,
    jump_tables: []JumpTable,
    tier: SizeTier,
    is_inlineable_leaf: bool,

    direct_calls: u32 = 0,
    resolved_direct_calls: u32 = 0,
    indirect_calls: u32 = 0,
    ret_count: u32 = 0,
    tail_calls: u32 = 0,
    br_count: u32 = 0,
    recovered_br_count: u32 = 0,
    unresolved_br_count: u32 = 0,
    svc_count: u32 = 0,
    brk_count: u32 = 0,
    jt_total_cases: u32 = 0,
    jt_unique_targets: u32 = 0,

    pub fn deinit(self: *FunctionCfg) void {
        for (self.jump_tables) |jt| {
            self.allocator.free(jt.targets);
        }
        self.allocator.free(self.jump_tables);
        self.allocator.free(self.blocks);
        self.allocator.free(self.edges);
    }

    pub fn succsOf(self: *const FunctionCfg, bb_id: u32) []const u32 {
        const bb = self.blocks[bb_id];
        return self.edges[bb.succ_start .. bb.succ_start + bb.succ_len];
    }

    pub fn displayName(self: *const FunctionCfg, buf: *[64]u8) []const u8 {
        const sym = FuncSymbol{
            .addr = self.addr,
            .size = self.size,
            .name = self.name,
            .source = self.source,
            .is_plt = self.is_plt,
        };
        return sym.displayName(buf);
    }
};

/// Reusable scratch buffers for zero-thrash batch CFG analysis across an entire ELF.
pub const CfgScratch = struct {
    words: std.ArrayList(u32) = .empty,
    flows: std.ArrayList(DecodedFlow) = .empty,
    is_leader: std.ArrayList(u8) = .empty,
    pc_to_bb: std.ArrayList(u32) = .empty,
    const_defs: std.ArrayList(ConstAddrDef) = .empty,
    jt_by_br_idx: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    seen_insn_gen: std.ArrayList(u32) = .empty,
    seen_bb_gen: std.ArrayList(u32) = .empty,
    gen_counter: u32 = 0,

    pub fn deinit(self: *CfgScratch, allocator: Allocator) void {
        self.words.deinit(allocator);
        self.flows.deinit(allocator);
        self.is_leader.deinit(allocator);
        self.pc_to_bb.deinit(allocator);
        self.const_defs.deinit(allocator);
        self.jt_by_br_idx.deinit(allocator);
        self.seen_insn_gen.deinit(allocator);
        self.seen_bb_gen.deinit(allocator);
    }
};

/// Reconstruct the complete CFG and recover all `BR` jump tables for one function `[fn_sym.addr, fn_sym.addr + fn_sym.size)`.
pub fn analyzeFunction(
    allocator: Allocator,
    elf: *const ElfImage,
    fn_sym: FuncSymbol,
) Allocator.Error!?FunctionCfg {
    var scratch = CfgScratch{};
    defer scratch.deinit(allocator);
    return analyzeFunctionWithScratch(allocator, elf, fn_sym, &scratch);
}

pub fn analyzeFunctionWithScratch(
    allocator: Allocator,
    elf: *const ElfImage,
    fn_sym: FuncSymbol,
    scratch: *CfgScratch,
) Allocator.Error!?FunctionCfg {
    if (fn_sym.size < 4) return null;
    const code = elf.readVA(fn_sym.addr, @intCast(fn_sym.size)) orelse return null;
    const n_insns: usize = code.len / 4;
    if (n_insns == 0) return null;

    const fn_start = fn_sym.addr;
    const fn_end = fn_start + @as(u64, n_insns) * 4;

    scratch.words.clearRetainingCapacity();
    scratch.flows.clearRetainingCapacity();
    scratch.is_leader.clearRetainingCapacity();
    scratch.pc_to_bb.clearRetainingCapacity();
    scratch.jt_by_br_idx.clearRetainingCapacity();

    try scratch.words.ensureTotalCapacity(allocator, n_insns);
    try scratch.flows.ensureTotalCapacity(allocator, n_insns);
    try scratch.is_leader.resize(allocator, n_insns);
    @memset(scratch.is_leader.items, 0);
    scratch.is_leader.items[0] = 1;

    var has_br = false;
    var br_count: u32 = 0;
    var direct_calls: u32 = 0;
    var resolved_direct_calls: u32 = 0;
    var indirect_calls: u32 = 0;
    var ret_count: u32 = 0;
    var svc_count: u32 = 0;
    var brk_count: u32 = 0;

    // Pass 1: Decode all words & mark direct-branch basic-block leaders in O(N)
    for (0..n_insns) |i| {
        const w = std.mem.readInt(u32, code[i * 4 ..][0..4], .little);
        const pc = fn_start + @as(u64, i) * 4;
        const f = decodeFlow(w, pc);
        scratch.words.appendAssumeCapacity(w);
        scratch.flows.appendAssumeCapacity(f);

        switch (f.kind) {
            .b, .b_cond, .cbz, .cbnz, .tbz, .tbnz => {
                if (f.target >= fn_start and f.target < fn_end and ((f.target - fn_start) & 3) == 0) {
                    const tidx: usize = @intCast((f.target - fn_start) >> 2);
                    scratch.is_leader.items[tidx] = 1;
                }
                if (i + 1 < n_insns) scratch.is_leader.items[i + 1] = 1;
            },
            .ret => {
                ret_count += 1;
                if (i + 1 < n_insns) scratch.is_leader.items[i + 1] = 1;
            },
            .br => {
                has_br = true;
                br_count += 1;
                if (i + 1 < n_insns) scratch.is_leader.items[i + 1] = 1;
            },
            .brk => {
                brk_count += 1;
                if (i + 1 < n_insns) scratch.is_leader.items[i + 1] = 1;
            },
            .bl => {
                direct_calls += 1;
                if (elf.findFuncByAddr(f.target) != null) resolved_direct_calls += 1;
            },
            .blr => indirect_calls += 1,
            .svc => svc_count += 1,
            .normal => {},
        }
    }

    // Pass 2: Recover BR jump tables (only for functions containing at least one BR!)
    var jump_tables: std.ArrayList(JumpTable) = .empty;
    errdefer {
        for (jump_tables.items) |jt| allocator.free(jt.targets);
        jump_tables.deinit(allocator);
    }

    var recovered_br_count: u32 = 0;
    var jt_total_cases: u32 = 0;
    var jt_unique_targets: u32 = 0;

    if (has_br) {
        if (scratch.seen_insn_gen.items.len < n_insns) {
            const old_len = scratch.seen_insn_gen.items.len;
            try scratch.seen_insn_gen.resize(allocator, n_insns);
            @memset(scratch.seen_insn_gen.items[old_len..], 0);
        }
        try collectConstAddrDefs(allocator, elf, scratch.words.items, fn_start, &scratch.const_defs);
        for (scratch.flows.items, 0..) |f, i| {
            if (f.kind != .br) continue;
            if (try recoverJumpTableAtBr(
                allocator,
                elf,
                scratch.words.items,
                fn_start,
                fn_end,
                i,
                f.reg,
                scratch.const_defs.items,
                scratch.seen_insn_gen.items[0..n_insns],
                &scratch.gen_counter,
            )) |jt| {
                const jt_idx: u32 = @intCast(jump_tables.items.len);
                // Mark every jump-table target PC as a basic block leader!
                for (jt.targets) |tpc| {
                    const tidx: usize = @intCast((tpc - fn_start) >> 2);
                    scratch.is_leader.items[tidx] = 1;
                }
                recovered_br_count += 1;
                jt_total_cases += jt.num_cases;
                jt_unique_targets += jt.unique_targets;
                try scratch.jt_by_br_idx.put(allocator, @intCast(i), jt_idx);
                try jump_tables.append(allocator, jt);
            }
        }
    }

    // Pass 3: Materialize basic blocks & O(1) `pc_to_bb` table
    var n_leaders: usize = 0;
    for (scratch.is_leader.items) |b| n_leaders += b;

    try scratch.pc_to_bb.resize(allocator, n_insns);
    var blocks: std.ArrayList(BasicBlock) = .empty;
    errdefer blocks.deinit(allocator);
    try blocks.ensureTotalCapacity(allocator, n_leaders);

    var cur_bb: u32 = 0;
    var i: usize = 0;
    while (i < n_insns) {
        const start_i = i;
        scratch.pc_to_bb.items[i] = cur_bb;
        i += 1;
        while (i < n_insns and scratch.is_leader.items[i] == 0) : (i += 1) {
            scratch.pc_to_bb.items[i] = cur_bb;
        }
        const count: u32 = @intCast(i - start_i);
        blocks.appendAssumeCapacity(.{
            .id = cur_bb,
            .start_pc = fn_start + @as(u64, start_i) * 4,
            .end_pc = fn_start + @as(u64, i) * 4,
            .insn_count = count,
            .term_kind = scratch.flows.items[i - 1].kind,
            .succ_start = 0,
            .succ_len = 0,
        });
        cur_bb += 1;
    }

    // Pass 4: Wire CFG edges (including recovered jump-table case edges)
    var edges: std.ArrayList(u32) = .empty;
    errdefer edges.deinit(allocator);
    try edges.ensureTotalCapacity(allocator, blocks.items.len * 2 + jt_unique_targets);

    const n_bbs = blocks.items.len;
    if (recovered_br_count > 0 and scratch.seen_bb_gen.items.len < n_bbs) {
        const old_len = scratch.seen_bb_gen.items.len;
        try scratch.seen_bb_gen.resize(allocator, n_bbs);
        @memset(scratch.seen_bb_gen.items[old_len..], 0);
    }

    var tail_calls: u32 = 0;
    for (blocks.items, 0..) |*bb, b_idx| {
        const last_insn_idx: usize = @intCast(((bb.end_pc - 4) - fn_start) >> 2);
        const last = scratch.flows.items[last_insn_idx];
        const next_bb: ?u32 = if (b_idx + 1 < n_bbs) @intCast(b_idx + 1) else null;

        bb.succ_start = @intCast(edges.items.len);
        switch (last.kind) {
            .b => {
                if (last.target >= fn_start and last.target < fn_end and ((last.target - fn_start) & 3) == 0) {
                    const tidx: usize = @intCast((last.target - fn_start) >> 2);
                    try edges.append(allocator, scratch.pc_to_bb.items[tidx]);
                } else {
                    tail_calls += 1;
                }
            },
            .b_cond, .cbz, .cbnz, .tbz, .tbnz => {
                if (next_bb) |nb| try edges.append(allocator, nb);
                if (last.target >= fn_start and last.target < fn_end and ((last.target - fn_start) & 3) == 0) {
                    const tidx: usize = @intCast((last.target - fn_start) >> 2);
                    const tbb = scratch.pc_to_bb.items[tidx];
                    if (next_bb == null or tbb != next_bb.?) {
                        try edges.append(allocator, tbb);
                    }
                } else {
                    tail_calls += 1;
                }
            },
            .br => {
                if (scratch.jt_by_br_idx.get(@intCast(last_insn_idx))) |jt_idx| {
                    const jt = jump_tables.items[jt_idx];
                    // Add unique target BBs in O(num_cases) via generation counter
                    scratch.gen_counter +%= 1;
                    if (scratch.gen_counter == 0) {
                        @memset(scratch.seen_bb_gen.items[0..n_bbs], 0);
                        scratch.gen_counter = 1;
                    }
                    const g = scratch.gen_counter;
                    for (jt.targets) |tpc| {
                        const tidx: usize = @intCast((tpc - fn_start) >> 2);
                        const tbb = scratch.pc_to_bb.items[tidx];
                        if (scratch.seen_bb_gen.items[tbb] != g) {
                            scratch.seen_bb_gen.items[tbb] = g;
                            try edges.append(allocator, tbb);
                        }
                    }
                }
            },
            .ret, .brk => {},
            .normal, .bl, .blr, .svc => {
                if (next_bb) |nb| try edges.append(allocator, nb);
            },
        }
        bb.succ_len = @intCast(edges.items.len - bb.succ_start);
    }

    const insn_count_u32: u32 = @intCast(n_insns);
    const unresolved_br = br_count - recovered_br_count;
    const is_inlineable_leaf =
        !fn_sym.is_plt and
        insn_count_u32 > 0 and
        insn_count_u32 <= INLINE_LEAF_MAX_INSNS and
        direct_calls == 0 and
        indirect_calls == 0 and
        tail_calls == 0 and
        svc_count == 0 and
        unresolved_br == 0 and
        ret_count > 0;

    return FunctionCfg{
        .allocator = allocator,
        .addr = fn_start,
        .size = fn_end - fn_start,
        .name = fn_sym.name,
        .source = fn_sym.source,
        .is_plt = fn_sym.is_plt,
        .insn_count = insn_count_u32,
        .bb_count = @intCast(blocks.items.len),
        .edge_count = @intCast(edges.items.len),
        .blocks = try blocks.toOwnedSlice(allocator),
        .edges = try edges.toOwnedSlice(allocator),
        .jump_tables = try jump_tables.toOwnedSlice(allocator),
        .tier = SizeTier.classify(insn_count_u32),
        .is_inlineable_leaf = is_inlineable_leaf,
        .direct_calls = direct_calls,
        .resolved_direct_calls = resolved_direct_calls,
        .indirect_calls = indirect_calls,
        .ret_count = ret_count,
        .tail_calls = tail_calls,
        .br_count = br_count,
        .recovered_br_count = recovered_br_count,
        .unresolved_br_count = unresolved_br,
        .svc_count = svc_count,
        .brk_count = brk_count,
        .jt_total_cases = jt_total_cases,
        .jt_unique_targets = jt_unique_targets,
    };
}

/// BFS whole-function discovery starting from a single `entry_pc` (e.g., a `BL` target
/// when `.eh_frame` and `.symtab` are absent). Discovers the reachable instruction extent
/// `[entry_pc, max_pc]` bounded by `max_bytes`, then runs full CFG + `BR` jump-table analysis.
pub fn discoverFunctionBfs(
    allocator: Allocator,
    elf: *const ElfImage,
    entry_pc: u64,
    max_bytes: u64,
) Allocator.Error!?FunctionCfg {
    if ((entry_pc & 3) != 0 or max_bytes < 4 or !elf.isExecVA(entry_pc)) return null;

    // Determine hard upper bound within the executable segment containing `entry_pc`
    var seg_end: u64 = entry_pc;
    for (elf.segments) |seg| {
        if ((seg.flags & PF_X) != 0 and entry_pc >= seg.vaddr and entry_pc - seg.vaddr < seg.filesz) {
            seg_end = seg.vaddr + seg.filesz;
            break;
        }
    }
    if (seg_end <= entry_pc) return null;
    const limit_end = @min(seg_end, entry_pc +| max_bytes);

    var visited: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer visited.deinit(allocator);
    var queue: std.ArrayList(u64) = .empty;
    defer queue.deinit(allocator);

    try queue.append(allocator, entry_pc);
    var max_pc: u64 = entry_pc + 4;
    var q_head: usize = 0;

    while (q_head < queue.items.len) : (q_head += 1) {
        var pc = queue.items[q_head];
        while (pc >= entry_pc and pc < limit_end) {
            if ((try visited.getOrPut(allocator, pc)).found_existing) break;
            const w = elf.readU32(pc) orelse break;
            if (pc + 4 > max_pc) max_pc = pc + 4;

            const f = decodeFlow(w, pc);
            switch (f.kind) {
                .b => {
                    // Follow forward/backward internal branches within our window;
                    // do not chase cross-function tail calls into other known functions.
                    const other_fn = f.target != entry_pc and elf.findFuncByAddr(f.target) != null;
                    if (!other_fn and f.target >= entry_pc and f.target < limit_end) {
                        try queue.append(allocator, f.target);
                    }
                    break;
                },
                .b_cond, .cbz, .cbnz, .tbz, .tbnz => {
                    const other_fn = f.target != entry_pc and elf.findFuncByAddr(f.target) != null;
                    if (!other_fn and f.target >= entry_pc and f.target < limit_end) {
                        try queue.append(allocator, f.target);
                    }
                    pc += 4;
                },
                .ret, .br, .brk => break,
                .normal, .bl, .blr, .svc => pc += 4,
            }
        }
    }

    if (max_pc <= entry_pc) return null;
    return analyzeFunction(allocator, elf, .{
        .addr = entry_pc,
        .size = max_pc - entry_pc,
        .name = "",
        .source = .bl_scan,
    });
}

// ---- Whole-ELF Aggregate Analysis ----

pub const AggregateStats = struct {
    functions_analyzed: u32 = 0,
    total_insns: u64 = 0,
    total_bbs: u64 = 0,
    total_edges: u64 = 0,

    // Tiered size budget histogram
    inlineable_leaves: u32 = 0,
    tier1_whole_fn: u32 = 0,
    aot_whole_fn: u32 = 0,
    hot_cold_split: u32 = 0,

    // Control-flow & jump-table totals
    direct_calls: u64 = 0,
    resolved_direct_calls: u64 = 0,
    indirect_calls: u64 = 0,
    ret_count: u64 = 0,
    tail_calls: u64 = 0,
    svc_count: u64 = 0,
    br_total: u64 = 0,
    br_recovered: u64 = 0,
    br_unresolved: u64 = 0,
    jt_offset_tables: u32 = 0,
    jt_ptr_tables: u32 = 0,
    jt_total_cases: u64 = 0,
    jt_unique_targets: u64 = 0,
    fns_with_jump_tables: u32 = 0,
};

pub const ElfAnalysis = struct {
    allocator: Allocator,
    cfgs: []FunctionCfg,
    stats: AggregateStats,

    pub fn deinit(self: *ElfAnalysis) void {
        for (self.cfgs) |*cfg| cfg.deinit();
        self.allocator.free(self.cfgs);
    }
};

/// Analyze every discovered function in `elf` and compute full CFG, jump-table, and tiered stats.
pub fn analyzeElf(allocator: Allocator, elf: *const ElfImage) Allocator.Error!ElfAnalysis {
    var cfgs: std.ArrayList(FunctionCfg) = .empty;
    errdefer {
        for (cfgs.items) |*c| c.deinit();
        cfgs.deinit(allocator);
    }
    try cfgs.ensureTotalCapacity(allocator, elf.functions.len);

    var scratch = CfgScratch{};
    defer scratch.deinit(allocator);

    var stats = AggregateStats{};

    for (elf.functions) |fn_sym| {
        const cfg = (try analyzeFunctionWithScratch(allocator, elf, fn_sym, &scratch)) orelse continue;
        stats.functions_analyzed += 1;
        stats.total_insns += cfg.insn_count;
        stats.total_bbs += cfg.bb_count;
        stats.total_edges += cfg.edge_count;

        if (cfg.is_inlineable_leaf) stats.inlineable_leaves += 1;
        switch (cfg.tier) {
            .tier1_whole_fn => stats.tier1_whole_fn += 1,
            .aot_whole_fn => stats.aot_whole_fn += 1,
            .hot_cold_split => stats.hot_cold_split += 1,
        }

        stats.direct_calls += cfg.direct_calls;
        stats.resolved_direct_calls += cfg.resolved_direct_calls;
        stats.indirect_calls += cfg.indirect_calls;
        stats.ret_count += cfg.ret_count;
        stats.tail_calls += cfg.tail_calls;
        stats.svc_count += cfg.svc_count;
        stats.br_total += cfg.br_count;
        stats.br_recovered += cfg.recovered_br_count;
        stats.br_unresolved += cfg.unresolved_br_count;
        stats.jt_total_cases += cfg.jt_total_cases;
        stats.jt_unique_targets += cfg.jt_unique_targets;

        if (cfg.jump_tables.len > 0) {
            stats.fns_with_jump_tables += 1;
            for (cfg.jump_tables) |jt| {
                switch (jt.kind) {
                    .offset_table => stats.jt_offset_tables += 1,
                    .ptr_table => stats.jt_ptr_tables += 1,
                }
            }
        }

        cfgs.appendAssumeCapacity(cfg);
    }

    return ElfAnalysis{
        .allocator = allocator,
        .cfgs = try cfgs.toOwnedSlice(allocator),
        .stats = stats,
    };
}

// ---- Low-Level Helpers ----

fn readLeU16(bytes: []const u8, off: usize) u16 {
    return std.mem.readInt(u16, bytes[off..][0..2], .little);
}

fn readLeU32(bytes: []const u8, off: usize) u32 {
    return std.mem.readInt(u32, bytes[off..][0..4], .little);
}

fn readLeU64(bytes: []const u8, off: usize) u64 {
    return std.mem.readInt(u64, bytes[off..][0..8], .little);
}

fn alignUp(val: usize, alignment: usize) usize {
    return (val + (alignment - 1)) & ~(alignment - 1);
}

fn readCString(bytes: []const u8, off: usize) []const u8 {
    return readCStringBounded(bytes, off, bytes.len);
}

fn readCStringBounded(bytes: []const u8, off: usize, end: usize) []const u8 {
    var i = off;
    while (i < end and bytes[i] != 0) : (i += 1) {}
    return bytes[off..i];
}

fn sext26Scaled(word: u32) u64 {
    const imm: i32 = @as(i32, @bitCast(word << 6)) >> 6;
    const off: i64 = @as(i64, imm) * 4;
    return @bitCast(off);
}

fn sext19Scaled(word: u32) u64 {
    const imm19: i32 = @as(i32, @bitCast((word >> 5) << 13)) >> 13;
    const off: i64 = @as(i64, imm19) * 4;
    return @bitCast(off);
}

fn sext14Scaled(word: u32) u64 {
    const imm14: i32 = @as(i32, @bitCast((word >> 5) << 18)) >> 18;
    const off: i64 = @as(i64, imm14) * 4;
    return @bitCast(off);
}

fn sext21(val21: u32) u64 {
    const s: i32 = @as(i32, @bitCast(val21 << 11)) >> 11;
    return @bitCast(@as(i64, s));
}

fn funcSymbolLessThan(_: void, a: FuncSymbol, b: FuncSymbol) bool {
    return a.addr < b.addr;
}

fn findFuncInSorted(sorted: []const FuncSymbol, addr: u64) bool {
    var lo: usize = 0;
    var hi: usize = sorted.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const fa = sorted[mid].addr;
        if (addr < fa) {
            hi = mid;
        } else if (addr > fa) {
            lo = mid + 1;
        } else {
            return true;
        }
    }
    return false;
}

fn isTerminatorWord(word: u32) bool {
    // RET, BR, B, BRK, or NOP padding after terminator
    if (word == 0xd65f_03c0 or word == 0xd503_201f) return true;
    if ((word >> 26) == 0b000101) return true; // B
    if ((word & 0xfe1f_fc1f) == 0xd61f_0000) return true; // BR/RET
    if ((word & 0xffe0_001f) == 0xd420_0000) return true; // BRK
    return false;
}

fn findOwnerInSorted(sorted: []const FuncSymbol, pc: u64) ?FuncSymbol {
    var lo: usize = 0;
    var hi: usize = sorted.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const f = sorted[mid];
        if (pc < f.addr) {
            hi = mid;
        } else if (pc >= f.addr +% f.size) {
            lo = mid + 1;
        } else {
            return f;
        }
    }
    return null;
}

fn nextBoundaryAfter(sorted: []const u64, target: u64) ?u64 {
    var lo: usize = 0;
    var hi: usize = sorted.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (sorted[mid] <= target) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return if (lo < sorted.len) sorted[lo] else null;
}

// ============================================================================
// Unit Tests
// ============================================================================

const testing = std.testing;

/// Build a synthetic minimal AArch64 ELF64 binary in memory for deterministic unit testing.
fn buildSyntheticElf(
    allocator: Allocator,
    e_type: u16,
    text_va: u64,
    text_insns: []const u32,
    rodata_va: u64,
    rodata_bytes: []const u8,
    build_id_bytes: ?[]const u8,
    eh_frame_entries: []const struct { addr: u64, size: u32 },
) ![]u8 {
    // Layout:
    //   0x0000: ELF64 header (64B)
    //   0x0040: Program headers (3 * 56B = 168B): PT_LOAD(RX text), PT_LOAD(R rodata), optional PT_NOTE
    //   0x0200: .note.gnu.build-id (if present)
    //   0x0400: .text
    //   0x1000: .rodata
    //   0x2000: .eh_frame
    //   0x2800: .shstrtab
    //   0x2900: Section headers (5 * 64B)
    const total_len: usize = 0x3000;
    const buf = try allocator.alloc(u8, total_len);
    @memset(buf, 0);

    const text_off: usize = 0x0400;
    const rodata_off: usize = 0x1000;
    const eh_off: usize = 0x2000;
    const shstr_off: usize = 0x2800;
    const sh_off: usize = 0x2900;
    const note_off: usize = 0x0200;

    // Write .text
    const text_size = text_insns.len * 4;
    for (text_insns, 0..) |w, i| {
        std.mem.writeInt(u32, buf[text_off + i * 4 ..][0..4], w, .little);
    }

    // Write .rodata
    @memcpy(buf[rodata_off .. rodata_off + rodata_bytes.len], rodata_bytes);

    // Write PT_NOTE (.note.gnu.build-id) if requested
    var note_size: usize = 0;
    if (build_id_bytes) |bid| {
        std.mem.writeInt(u32, buf[note_off..][0..4], 4, .little); // namesz ("GNU\0")
        std.mem.writeInt(u32, buf[note_off + 4 ..][0..4], @intCast(bid.len), .little);
        std.mem.writeInt(u32, buf[note_off + 8 ..][0..4], NT_GNU_BUILD_ID, .little);
        @memcpy(buf[note_off + 12 .. note_off + 16], "GNU\x00");
        @memcpy(buf[note_off + 16 .. note_off + 16 + bid.len], bid);
        note_size = 16 + alignUp(bid.len, 4);
    }

    // Write .eh_frame (1 CIE with zR + sdata4|pcrel, followed by FDEs)
    const eh_va: u64 = rodata_va + 0x1000;
    var eh_pos = eh_off;
    if (eh_frame_entries.len > 0) {
        // CIE body: cie_id(4)=0, ver(1)=1, aug("zR\0", 3), code_align(1)=4, data_align(1)=0x78(-8), ra_reg(1)=30, aug_len(1)=1, fde_enc(1)=0x1b (sdata4|pcrel) -> 13 bytes, pad to 16
        std.mem.writeInt(u32, buf[eh_pos..][0..4], 16, .little);
        eh_pos += 4;
        std.mem.writeInt(u32, buf[eh_pos..][0..4], 0, .little); // cie_id = 0
        buf[eh_pos + 4] = 1; // version
        buf[eh_pos + 5] = 'z';
        buf[eh_pos + 6] = 'R';
        buf[eh_pos + 7] = 0;
        buf[eh_pos + 8] = 4; // code_align
        buf[eh_pos + 9] = 0x78; // data_align (-8)
        buf[eh_pos + 10] = 30; // ra_reg
        buf[eh_pos + 11] = 1; // aug_len
        buf[eh_pos + 12] = DW_EH_PE_PCREL | DW_EH_PE_SDATA4; // 0x1b
        eh_pos += 16;

        for (eh_frame_entries) |e| {
            // FDE body: cie_ptr(4) + pc_begin_rel(4) + pc_range(4) = 12 bytes
            std.mem.writeInt(u32, buf[eh_pos..][0..4], 12, .little);
            eh_pos += 4;
            const cie_id_off = eh_pos;
            std.mem.writeInt(u32, buf[eh_pos..][0..4], @intCast(cie_id_off - eh_off), .little);
            eh_pos += 4;
            const pc_here = eh_va + @as(u64, eh_pos - eh_off);
            const rel: i32 = @intCast(@as(i64, @bitCast(e.addr -% pc_here)));
            std.mem.writeInt(i32, buf[eh_pos..][0..4], rel, .little);
            eh_pos += 4;
            std.mem.writeInt(u32, buf[eh_pos..][0..4], e.size, .little);
            eh_pos += 4;
        }
        // Terminator
        std.mem.writeInt(u32, buf[eh_pos..][0..4], 0, .little);
        eh_pos += 4;
    }
    const eh_size = eh_pos - eh_off;

    // Write .shstrtab
    const shstr_data = "\x00.text\x00.rodata\x00.eh_frame\x00.shstrtab\x00";
    @memcpy(buf[shstr_off .. shstr_off + shstr_data.len], shstr_data);

    // ELF64 Header
    std.mem.writeInt(u32, buf[0..4], ELF_MAGIC, .little);
    buf[4] = 2; // ELFCLASS64
    buf[5] = 1; // ELFDATA2LSB
    buf[6] = 1; // EV_CURRENT
    std.mem.writeInt(u16, buf[16..18], e_type, .little);
    std.mem.writeInt(u16, buf[18..20], EM_AARCH64, .little);
    std.mem.writeInt(u32, buf[20..24], 1, .little);
    std.mem.writeInt(u64, buf[24..32], text_va, .little); // e_entry
    std.mem.writeInt(u64, buf[32..40], 64, .little); // e_phoff
    std.mem.writeInt(u64, buf[40..48], sh_off, .little); // e_shoff
    std.mem.writeInt(u16, buf[52..54], 64, .little); // e_ehsize
    std.mem.writeInt(u16, buf[54..56], 56, .little); // e_phentsize
    const phnum: u16 = if (build_id_bytes != null) 3 else 2;
    std.mem.writeInt(u16, buf[56..58], phnum, .little);
    std.mem.writeInt(u16, buf[58..60], 64, .little); // e_shentsize
    std.mem.writeInt(u16, buf[60..62], 5, .little); // e_shnum
    std.mem.writeInt(u16, buf[62..64], 4, .little); // e_shstrndx

    // Program header 0: PT_LOAD (PF_R | PF_X) for .text
    const ph0: usize = 64;
    std.mem.writeInt(u32, buf[ph0..][0..4], PT_LOAD, .little);
    std.mem.writeInt(u32, buf[ph0 + 4 ..][0..4], PF_R | PF_X, .little);
    std.mem.writeInt(u64, buf[ph0 + 8 ..][0..8], text_off, .little);
    std.mem.writeInt(u64, buf[ph0 + 16 ..][0..8], text_va, .little);
    std.mem.writeInt(u64, buf[ph0 + 32 ..][0..8], text_size, .little);
    std.mem.writeInt(u64, buf[ph0 + 40 ..][0..8], text_size, .little);
    std.mem.writeInt(u64, buf[ph0 + 48 ..][0..8], 0x1000, .little);

    // Program header 1: PT_LOAD (PF_R) for .rodata + .eh_frame
    const ph1: usize = 64 + 56;
    std.mem.writeInt(u32, buf[ph1..][0..4], PT_LOAD, .little);
    std.mem.writeInt(u32, buf[ph1 + 4 ..][0..4], PF_R, .little);
    std.mem.writeInt(u64, buf[ph1 + 8 ..][0..8], rodata_off, .little);
    std.mem.writeInt(u64, buf[ph1 + 16 ..][0..8], rodata_va, .little);
    std.mem.writeInt(u64, buf[ph1 + 32 ..][0..8], 0x1800, .little);
    std.mem.writeInt(u64, buf[ph1 + 40 ..][0..8], 0x1800, .little);
    std.mem.writeInt(u64, buf[ph1 + 48 ..][0..8], 0x1000, .little);

    // Program header 2: PT_NOTE (optional)
    if (build_id_bytes != null) {
        const ph2: usize = 64 + 112;
        std.mem.writeInt(u32, buf[ph2..][0..4], PT_NOTE, .little);
        std.mem.writeInt(u32, buf[ph2 + 4 ..][0..4], PF_R, .little);
        std.mem.writeInt(u64, buf[ph2 + 8 ..][0..8], note_off, .little);
        std.mem.writeInt(u64, buf[ph2 + 16 ..][0..8], 0, .little);
        std.mem.writeInt(u64, buf[ph2 + 32 ..][0..8], note_size, .little);
        std.mem.writeInt(u64, buf[ph2 + 40 ..][0..8], note_size, .little);
        std.mem.writeInt(u64, buf[ph2 + 48 ..][0..8], 4, .little);
    }

    // Section headers: 0=NULL, 1=.text, 2=.rodata, 3=.eh_frame, 4=.shstrtab
    const writeSec = struct {
        fn w(b: []u8, idx: usize, name_off: u32, sh_type: u32, flags: u64, addr: u64, off: u64, sz: u64) void {
            const o = 0x2900 + idx * 64;
            std.mem.writeInt(u32, b[o..][0..4], name_off, .little);
            std.mem.writeInt(u32, b[o + 4 ..][0..4], sh_type, .little);
            std.mem.writeInt(u64, b[o + 8 ..][0..8], flags, .little);
            std.mem.writeInt(u64, b[o + 16 ..][0..8], addr, .little);
            std.mem.writeInt(u64, b[o + 24 ..][0..8], off, .little);
            std.mem.writeInt(u64, b[o + 32 ..][0..8], sz, .little);
        }
    }.w;
    writeSec(buf, 1, 1, 1, 6, text_va, text_off, text_size); // .text
    writeSec(buf, 2, 7, 1, 2, rodata_va, rodata_off, rodata_bytes.len); // .rodata
    writeSec(buf, 3, 15, 1, 2, eh_va, eh_off, eh_size); // .eh_frame
    writeSec(buf, 4, 25, 3, 0, 0, shstr_off, shstr_data.len); // .shstrtab

    return buf;
}

test "decodeFlow covers all AArch64 branches and exceptions" {
    const pc: u64 = 0x400100;
    // B +16
    const b_f = decodeFlow(0x1400_0004, pc);
    try testing.expectEqual(FlowKind.b, b_f.kind);
    try testing.expectEqual(@as(u64, 0x400110), b_f.target);

    // BL -8
    const bl_f = decodeFlow(0x97ff_fffe, pc);
    try testing.expectEqual(FlowKind.bl, bl_f.kind);
    try testing.expectEqual(@as(u64, 0x4000f8), bl_f.target);

    // B.HI +32 (cond = 8)
    const bc_f = decodeFlow(0x5400_0108, pc);
    try testing.expectEqual(FlowKind.b_cond, bc_f.kind);
    try testing.expectEqual(@as(u4, 8), bc_f.cond);
    try testing.expectEqual(@as(u64, 0x400120), bc_f.target);

    // CBZ x3, +12
    const cbz_f = decodeFlow(0xb400_0063, pc);
    try testing.expectEqual(FlowKind.cbz, cbz_f.kind);
    try testing.expectEqual(@as(u5, 3), cbz_f.reg);
    try testing.expectEqual(@as(u64, 0x40010c), cbz_f.target);

    // CBNZ w7, -4
    const cbnz_f = decodeFlow(0x35ff_ffe7, pc);
    try testing.expectEqual(FlowKind.cbnz, cbnz_f.kind);
    try testing.expectEqual(@as(u5, 7), cbnz_f.reg);
    try testing.expectEqual(@as(u64, 0x4000fc), cbnz_f.target);

    // TBZ x2, #0, +8
    const tbz_f = decodeFlow(0x3600_0042, pc);
    try testing.expectEqual(FlowKind.tbz, tbz_f.kind);
    try testing.expectEqual(@as(u5, 2), tbz_f.reg);
    try testing.expectEqual(@as(u64, 0x400108), tbz_f.target);

    // TBNZ x5, #1, +4
    const tbnz_f = decodeFlow(0x3708_0025, pc);
    try testing.expectEqual(FlowKind.tbnz, tbnz_f.kind);
    try testing.expectEqual(@as(u5, 5), tbnz_f.reg);
    try testing.expectEqual(@as(u64, 0x400104), tbnz_f.target);

    // RET (x30)
    const ret_f = decodeFlow(0xd65f_03c0, pc);
    try testing.expectEqual(FlowKind.ret, ret_f.kind);
    try testing.expectEqual(@as(u5, 30), ret_f.reg);

    // BR x8
    const br_f = decodeFlow(0xd61f_0100, pc);
    try testing.expectEqual(FlowKind.br, br_f.kind);
    try testing.expectEqual(@as(u5, 8), br_f.reg);

    // BLR x12
    const blr_f = decodeFlow(0xd63f_0180, pc);
    try testing.expectEqual(FlowKind.blr, blr_f.kind);
    try testing.expectEqual(@as(u5, 12), blr_f.reg);

    // SVC #0
    const svc_f = decodeFlow(0xd400_0001, pc);
    try testing.expectEqual(FlowKind.svc, svc_f.kind);
    try testing.expectEqual(@as(u16, 0), svc_f.imm16);
}

test "ELF64 PIE + GNU Build-ID + .eh_frame + ADRP/LDRH/ADD/BR jump-table recovery" {
    // Build a PIE (ET_DYN) ELF with:
    //   - .note.gnu.build-id = deadbeef01020304
    //   - Function 0 @ 0x1000 (13 insns): switch with 4-entry u16 offset table in .rodata @ 0x2000
    //   - Function 1 @ 0x1034 (2 insns): pure leaf callee (add x0, x0, #1; ret) discovered via BL!
    const text_va: u64 = 0x1000;
    const rodata_va: u64 = 0x2000;

    // Function 0 @ 0x1000:
    //   0x1000: cmp w0, #3           -> 0x7100_0c1f  (4 cases: 0..3)
    //   0x1004: b.hi +0x28 (0x102c)  -> 0x5400_0148  (default @ 0x102c)
    //   0x1008: adrp x9, #0x1000     -> page = 0x2000 (immlo=1, immhi=0 -> 0xb000_0009)
    //   0x100c: add x9, x9, #0       -> 0x9100_0129  (table_va = 0x2000)
    //   0x1010: adr x8, #0x10        -> jump_base = 0x1020 (imm21=16: immlo=0, immhi=4 -> 0x1000_0088)
    //   0x1014: ldrh w10, [x9, x0, lsl #1] -> 0x7860_792a
    //   0x1018: add x8, x8, x10, lsl #2    -> 0x8b0a_0908
    //   0x101c: br x8                -> 0xd61f_0100
    //   0x1020: movz w0, #10; ret    -> case 0 (off=0 words from 0x1020)
    //   0x1024: ret                  -> 0xd65f_03c0
    //   0x1028: bl 0x1034            -> case 1 (off=2 words): 0x9400_0003
    //   0x102c: movz w0, #99         -> default / case 2 (off=3 words): 0x5280_0c60
    //   0x1030: ret                  -> case 3 (off=4 words): 0xd65f_03c0
    // Function 1 @ 0x1034 (NOT in .eh_frame — discovered via BL scan!):
    //   0x1034: add x0, x0, #1       -> 0x9100_0400
    //   0x1038: ret                  -> 0xd65f_03c0
    const insns = [_]u32{
        0x7100_0c1f, // 0x1000: cmp w0, #3
        0x5400_0148, // 0x1004: b.hi 0x102c
        0xb000_0009, // 0x1008: adrp x9, 0x2000
        0x9100_0129, // 0x100c: add x9, x9, #0
        0x1000_0088, // 0x1010: adr x8, 0x1020
        0x7860_792a, // 0x1014: ldrh w10, [x9, x0, lsl #1]
        0x8b0a_0908, // 0x1018: add x8, x8, x10, lsl #2
        0xd61f_0100, // 0x101c: br x8
        0x5280_0140, // 0x1020: movz w0, #10
        0xd65f_03c0, // 0x1024: ret
        0x9400_0003, // 0x1028: bl 0x1034
        0x5280_0c60, // 0x102c: movz w0, #99
        0xd65f_03c0, // 0x1030: ret
        // Function 1 @ 0x1034 (leaf)
        0x9100_0400, // 0x1034: add x0, x0, #1
        0xd65f_03c0, // 0x1038: ret
    };

    // .rodata u16 table: word offsets [0, 2, 3, 4] -> targets [0x1020, 0x1028, 0x102c, 0x1030]
    var rodata: [8]u8 = undefined;
    std.mem.writeInt(u16, rodata[0..2], 0, .little);
    std.mem.writeInt(u16, rodata[2..4], 2, .little);
    std.mem.writeInt(u16, rodata[4..6], 3, .little);
    std.mem.writeInt(u16, rodata[6..8], 4, .little);

    const bid = [_]u8{ 0xde, 0xad, 0xbe, 0xef, 0x01, 0x02, 0x03, 0x04 };
    const elf_bytes = try buildSyntheticElf(
        testing.allocator,
        ET_DYN,
        text_va,
        &insns,
        rodata_va,
        &rodata,
        &bid,
        &.{.{ .addr = 0x1000, .size = 13 * 4 }},
    );
    defer testing.allocator.free(elf_bytes);

    var elf = try ElfImage.parse(testing.allocator, elf_bytes);
    defer elf.deinit();

    try testing.expect(elf.is_pie);
    try testing.expectEqual(BuildIdSource.gnu_build_id, elf.build_id.source);
    var hex_buf: [128]u8 = undefined;
    try testing.expectEqualStrings("deadbeef01020304", elf.build_id.formatHex(&hex_buf));
    try testing.expectEqual(@as(usize, 2), elf.functions.len);
    try testing.expectEqual(@as(u32, 1), elf.counts.eh_frame);
    try testing.expectEqual(@as(u32, 1), elf.counts.bl_scan);

    var analysis = try analyzeElf(testing.allocator, &elf);
    defer analysis.deinit();

    try testing.expectEqual(@as(u32, 2), analysis.stats.functions_analyzed);
    try testing.expectEqual(@as(u64, 1), analysis.stats.br_recovered);
    try testing.expectEqual(@as(u64, 0), analysis.stats.br_unresolved);
    try testing.expectEqual(@as(u32, 1), analysis.stats.jt_offset_tables);
    try testing.expectEqual(@as(u64, 4), analysis.stats.jt_total_cases);
    try testing.expectEqual(@as(u32, 1), analysis.stats.inlineable_leaves);
    try testing.expectEqual(@as(u32, 2), analysis.stats.tier1_whole_fn);

    const switch_fn = &analysis.cfgs[0];
    try testing.expectEqual(@as(usize, 1), switch_fn.jump_tables.len);
    const jt = switch_fn.jump_tables[0];
    try testing.expectEqual(@as(u64, 0x101c), jt.br_pc);
    try testing.expectEqual(@as(u64, 0x2000), jt.table_va);
    try testing.expectEqual(@as(u64, 0x1020), jt.jump_base);
    try testing.expectEqual(EntryEncoding.u16, jt.encoding);
    try testing.expectEqual(@as(u3, 2), jt.scale_shift);
    try testing.expectEqual(@as(?u64, 0x102c), jt.default_pc);
    try testing.expectEqualSlices(u64, &.{ 0x1020, 0x1028, 0x102c, 0x1030 }, jt.targets);

    const leaf_fn = &analysis.cfgs[1];
    try testing.expect(leaf_fn.is_inlineable_leaf);
    try testing.expectEqual(@as(u32, 2), leaf_fn.insn_count);
}

test "SHA-256 fallback Build-ID + pointer-table BR + BFS discovery" {
    // Build an ET_EXEC binary WITHOUT PT_NOTE (exercises SHA-256 fallback)
    // and with a 3-entry 64-bit pointer table (`LDR x8, [x9, x0, lsl #3]; BR x8`)
    const text_va: u64 = 0x400000;
    const rodata_va: u64 = 0x401000;

    // 0x400000: cmp w0, #2         -> 0x7100_081f (3 cases)
    // 0x400004: b.hi 0x400024      -> 0x5400_0108
    // 0x400008: adrp x9, 0x401000  -> 0xb000_0009
    // 0x40000c: ldr x8, [x9, x0, lsl #3] -> 0xf860_7928
    // 0x400010: br x8              -> 0xd61f_0100
    // 0x400014: movz w0, #1        -> 0x5280_0020
    // 0x400018: ret                -> 0xd65f_03c0
    // 0x40001c: movz w0, #2        -> 0x5280_0040
    // 0x400020: ret                -> 0xd65f_03c0
    // 0x400024: movz w0, #3        -> 0x5280_0060
    // 0x400028: ret                -> 0xd65f_03c0
    const insns = [_]u32{
        0x7100_081f,
        0x5400_0108,
        0xb000_0009,
        0xf860_7928,
        0xd61f_0100,
        0x5280_0020,
        0xd65f_03c0,
        0x5280_0040,
        0xd65f_03c0,
        0x5280_0060,
        0xd65f_03c0,
    };

    var rodata: [24]u8 = undefined;
    std.mem.writeInt(u64, rodata[0..8], 0x400014, .little);
    std.mem.writeInt(u64, rodata[8..16], 0x40001c, .little);
    std.mem.writeInt(u64, rodata[16..24], 0x400024, .little);

    const elf_bytes = try buildSyntheticElf(
        testing.allocator,
        ET_EXEC,
        text_va,
        &insns,
        rodata_va,
        &rodata,
        null, // no PT_NOTE -> SHA-256 fallback!
        &.{.{ .addr = 0x400000, .size = 11 * 4 }},
    );
    defer testing.allocator.free(elf_bytes);

    var elf = try ElfImage.parse(testing.allocator, elf_bytes);
    defer elf.deinit();

    try testing.expect(!elf.is_pie);
    try testing.expectEqual(BuildIdSource.pt_load_exec_sha256, elf.build_id.source);
    try testing.expectEqual(@as(u8, 32), elf.build_id.len);

    var cfg = (try analyzeFunction(testing.allocator, &elf, elf.functions[0])).?;
    defer cfg.deinit();

    try testing.expectEqual(@as(usize, 1), cfg.jump_tables.len);
    const jt = cfg.jump_tables[0];
    try testing.expectEqual(JumpTableKind.ptr_table, jt.kind);
    try testing.expectEqual(EntryEncoding.u64_ptr, jt.encoding);
    try testing.expectEqualSlices(u64, &.{ 0x400014, 0x40001c, 0x400024 }, jt.targets);

    // Also test BFS discovery directly from entry_pc!
    var bfs_cfg = (try discoverFunctionBfs(testing.allocator, &elf, text_va, 256)).?;
    defer bfs_cfg.deinit();
    try testing.expectEqual(@as(u64, text_va), bfs_cfg.addr);
    try testing.expect(bfs_cfg.insn_count >= 11);
}

test "prologue-hoisted ADRP+ADD jump table (sqlite3VdbeExec idiom) and signed LDRSW" {
    const text_va: u64 = 0x10000;
    const rodata_va: u64 = 0x11000;

    // Function 0 @ 0x10000: prologue sets x19 = 0x11000, branch skips into loop body,
    // loop body uses x19 (far from prologue) with LDRSW signed byte offsets + ADD (sh=0) + BR.
    //   0x10000: adrp x19, 0x11000  -> 0xb000_0013
    //   0x10004: add x19, x19, #0   -> 0x9100_0273
    //   0x10008: b 0x10010          -> 0x1400_0002
    //   0x1000c: ret                -> 0xd65f_03c0  (case 0: negative offset -16 from jump_base 0x1001c!)
    //   0x10010: cmp w0, #2         -> 0x7100_081f  (3 cases)
    //   0x10014: b.hi 0x1000c       -> 0x54ff_ffc8
    //   0x10018: adr x8, #4         -> jump_base = 0x1001c (immlo=0, immhi=1 -> 0x1000_0028)
    //   0x1001c: ldrsw x9, [x19, x0, lsl #2] -> 0xb8a0_7a69
    //   0x10020: add x8, x8, x9     -> 0x8b09_0108 (sh=0!)
    //   0x10024: br x8              -> 0xd61f_0100
    //   0x10028: movz w0, #1        -> case 1 (+12 from 0x1001c)
    //   0x1002c: ret                -> 0xd65f_03c0
    //   0x10030: movz w0, #2        -> case 2 (+20 from 0x1001c)
    //   0x10034: ret                -> 0xd65f_03c0
    const insns = [_]u32{
        0xb000_0013, // 0x10000
        0x9100_0273, // 0x10004
        0x1400_0002, // 0x10008
        0xd65f_03c0, // 0x1000c
        0x7100_081f, // 0x10010
        0x54ff_ffc8, // 0x10014
        0x1000_0028, // 0x10018
        0xb8a0_7a69, // 0x1001c
        0x8b09_0108, // 0x10020
        0xd61f_0100, // 0x10024
        0x5280_0020, // 0x10028
        0xd65f_03c0, // 0x1002c
        0x5280_0040, // 0x10030
        0xd65f_03c0, // 0x10034
    };

    var rodata: [12]u8 = undefined;
    std.mem.writeInt(i32, rodata[0..4], -16, .little); // 0x1001c - 16 = 0x1000c
    std.mem.writeInt(i32, rodata[4..8], 12, .little); //  0x1001c + 12 = 0x10028
    std.mem.writeInt(i32, rodata[8..12], 20, .little); // 0x1001c + 20 = 0x10030

    const elf_bytes = try buildSyntheticElf(
        testing.allocator,
        ET_EXEC,
        text_va,
        &insns,
        rodata_va,
        &rodata,
        null,
        &.{.{ .addr = text_va, .size = 14 * 4 }},
    );
    defer testing.allocator.free(elf_bytes);

    var elf = try ElfImage.parse(testing.allocator, elf_bytes);
    defer elf.deinit();

    var cfg = (try analyzeFunction(testing.allocator, &elf, elf.functions[0])).?;
    defer cfg.deinit();

    try testing.expectEqual(@as(usize, 1), cfg.jump_tables.len);
    const jt = cfg.jump_tables[0];
    try testing.expectEqual(JumpTableKind.offset_table, jt.kind);
    try testing.expectEqual(EntryEncoding.i32, jt.encoding);
    try testing.expectEqual(@as(u3, 0), jt.scale_shift);
    try testing.expectEqual(@as(u64, rodata_va), jt.table_va);
    try testing.expectEqualSlices(u64, &.{ 0x1000c, 0x10028, 0x10030 }, jt.targets);
}
