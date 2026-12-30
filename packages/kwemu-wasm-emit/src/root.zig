// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 nanocell-labs
//! Standalone Zig package for kwemu's WebAssembly bytecode emission primitives
//! (opcodes, LEB128/SLEB128/ULEB128 encoders, and section patching).
//!
//! Decoupled from `kwemu`'s A64 decoder and Flat SSA IR (`KWIR` v1) so
//! IR-only / Cranelift-native builds (`-Dkwemu-jit-ir-only=true`) can omit
//! Wasm bytecode emission cleanly.

pub const opcodes = @import("opcodes.zig");
pub const leb = @import("leb.zig");
pub const W = opcodes.W;

test {
    _ = opcodes;
    _ = leb;
}
