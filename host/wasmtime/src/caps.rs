// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! Capability bit definitions and live dynamic Wasm feature probes.
//!
//! Every probe actually compiles (via `Module::new`) and executes a tiny Wasm
//! module on the configured `Engine` so that `kw_host_jit_caps()` reflects
//! exactly what the selected compiler backend (`winch` or `cranelift`) can
//! compile and execute on this host CPU.

use crate::engine::atomic_write;
use serde::{Deserialize, Serialize};
use wasmtime::{Engine, Extern, Instance, Memory, MemoryType, Module, Store};

// Shared capability bitmask contract with `src/emu/jitcore.zig` (KW_ABI_VERSION 9).
pub const CAP_AVAILABLE: u32 = 1 << 0; // 1
pub const CAP_MEM32: u32 = 1 << 1; // 2
pub const CAP_EAGER: u32 = 1 << 2; // 4
#[allow(dead_code)]
pub const CAP_SHARED: u32 = 1 << 3; // 8
pub const CAP_TABLE: u32 = 1 << 4; // 16
pub const CAP_SIMD: u32 = 1 << 5; // 32
pub const CAP_FMA: u32 = 1 << 6; // 64
pub const CAP_TAIL: u32 = 1 << 7; // 128
pub const CAP_V2: u32 = 1 << 8; // 256
pub const CAP_CHAIN: u32 = 1 << 9; // 512
pub const CAP_WIDE_MUL: u32 = 1 << 10; // 1024
pub const CAP_RELOCATABLE: u32 = 1 << 11; // 2048
pub const CAP_FAST_JIT: u32 = 1 << 12; // 4096
pub const CAP_NO_BRANCH_HINT: u32 = 1 << 13; // 8192
pub const CAP_SDOT: u32 = 1 << 14; // 16384
pub const CAP_HW_MMU: u32 = 1 << 15; // 32768
pub const CAP_NO_BUDGET: u32 = 1 << 16; // 65536
pub const CAP_FAST_FP: u32 = 1 << 17; // 131072
pub const CAP_RO_ZERO_SMC: u32 = 1 << 18; // 262144
pub const CAP_HW_MMU_EXACT: u32 = 1 << 19; // 524288
pub const CAP_IR_WIRE: u32 = 1 << 23; // 8388608

/// Parse an optional boolean environment override (`"0"|"false"|"off"|"no"` -> false,
/// `"1"|"true"|"on"|"yes"` -> true, unset/empty -> `default`).
fn parse_env_bool(val: Option<&str>, default: bool) -> bool {
    let Some(raw) = val else {
        return default;
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "" => default,
        "0" | "false" | "off" | "no" => false,
        "1" | "true" | "on" | "yes" => true,
        _ => default,
    }
}

/// Whether `CAP_HW_MMU_EXACT` (`1 << 19`) is enabled for `memory 1` hardware-MMU
/// execution. Controlled by `KWEMU_HW_MMU_EXACT` (`0`/`1`; default ON when `hw_mmu`
/// is active).
pub fn hw_mmu_exact_enabled() -> bool {
    let val = std::env::var("KWEMU_HW_MMU_EXACT").ok();
    parse_env_bool(val.as_deref(), true)
}

/// Bump whenever `ProbedCaps` fields or probe semantics change so stale cached
/// probe files under temp dir automatically re-probe.
const CAPS_CACHE_VERSION: u32 = 4;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureProbe {
    pub supported: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl FeatureProbe {
    fn ok() -> Self {
        Self {
            supported: true,
            error: None,
        }
    }
    fn fail(err: impl std::fmt::Display) -> Self {
        Self {
            supported: false,
            error: Some(err.to_string()),
        }
    }
    fn fail_err(err: &wasmtime::Error) -> Self {
        Self {
            supported: false,
            error: Some(format!("{err:#}")),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbedCaps {
    pub memory64: FeatureProbe,
    pub table64: FeatureProbe,
    pub multi_memory: FeatureProbe,
    pub simd: FeatureProbe,
    pub fma: FeatureProbe,
    pub sdot: FeatureProbe,
    pub tail: FeatureProbe,
    pub wide_mul: FeatureProbe,
    pub branch_hint_accepted: FeatureProbe,
    pub branch_hint_used: bool,
}

impl ProbedCaps {
    /// Load cached `ProbedCaps` for this exact `(engine_fingerprint, is_winch)`
    /// or run the live probes once and cache atomically under temp dir.
    /// Avoids recompiling probe Wasm modules on every warm CLI invocation.
    pub fn probe_cached(engine: &Engine, fp: &str, is_winch: bool) -> Self {
        let dir = std::env::temp_dir().join("kwemu-wasmtime-probe");
        let path = dir.join(format!(
            "v{}-{}-{}-{}.json",
            CAPS_CACHE_VERSION,
            env!("KWEMU_WASMTIME_DEP_VERSION"),
            fp,
            if is_winch { "w" } else { "c" }
        ));
        if let Ok(text) = std::fs::read_to_string(&path) {
            if let Ok(cached) = serde_json::from_str::<ProbedCaps>(&text) {
                return cached;
            }
        }
        let probed = Self::probe(engine, is_winch);
        if let Ok(json) = serde_json::to_vec(&probed) {
            let _ = atomic_write(&path, &json);
        }
        probed
    }

    pub fn probe(engine: &Engine, is_winch: bool) -> Self {
        let memory64 = probe_memory64(engine);
        let table64 = probe_table64(engine);
        let multi_memory = probe_multi_memory(engine);
        let simd = probe_simd(engine);
        let fma = if simd.supported {
            probe_fma(engine)
        } else {
            FeatureProbe::fail("requires fixed-width SIMD")
        };
        let sdot = if simd.supported && !is_winch {
            probe_sdot(engine)
        } else {
            FeatureProbe::fail("requires Cranelift relaxed-SIMD")
        };
        let tail = probe_tail(engine);
        let wide_mul = probe_wide_mul(engine);
        let branch_hint_accepted = probe_branch_hint(engine);
        // Winch parses/skips custom sections without consuming branch hints;
        // Cranelift consumes them when `wasm_branch_hinting(true)` is enabled.
        let branch_hint_used = branch_hint_accepted.supported && !is_winch;

        Self {
            memory64,
            table64,
            multi_memory,
            simd,
            fma,
            sdot,
            tail,
            wide_mul,
            branch_hint_accepted,
            branch_hint_used,
        }
    }

    /// Compute the base capability bitmask from probed capabilities alone
    /// (before applying CLI overrides like `--eager`, `--v2`, `--no-simd`, etc.).
    pub fn base_caps(
        &self,
        mem32: bool,
        is_winch: bool,
        relocatable: bool,
        hw_mmu: bool,
    ) -> u32 {
        let mut caps = CAP_AVAILABLE | CAP_TABLE;
        if mem32 {
            caps |= CAP_MEM32 | CAP_RO_ZERO_SMC;
        }
        if mem32 && hw_mmu && self.multi_memory.supported {
            caps |= CAP_HW_MMU;
            if hw_mmu_exact_enabled() {
                caps |= CAP_HW_MMU_EXACT;
            }
        }
        if self.simd.supported {
            caps |= CAP_SIMD;
        }
        if self.simd.supported && self.fma.supported {
            caps |= CAP_FMA;
        }
        if !is_winch && self.simd.supported && self.sdot.supported {
            caps |= CAP_SDOT;
        }
        if self.tail.supported {
            caps |= CAP_TAIL;
        }
        if self.wide_mul.supported {
            caps |= CAP_WIDE_MUL;
        }
        if relocatable {
            caps |= CAP_RELOCATABLE;
        }
        if is_winch {
            caps |= CAP_FAST_JIT;
        }
        if !self.branch_hint_used {
            caps |= CAP_NO_BRANCH_HINT;
        }
        caps
    }
}

/// Format a human-readable list of active capability flag names.
pub fn cap_names(caps: u32) -> Vec<&'static str> {
    let table = [
        (CAP_AVAILABLE, "available"),
        (CAP_MEM32, "mem32"),
        (CAP_EAGER, "eager"),
        (CAP_SHARED, "shared"),
        (CAP_TABLE, "table"),
        (CAP_SIMD, "simd"),
        (CAP_FMA, "fma"),
        (CAP_TAIL, "tail"),
        (CAP_V2, "v2"),
        (CAP_CHAIN, "chain"),
        (CAP_WIDE_MUL, "wide_mul"),
        (CAP_RELOCATABLE, "relocatable"),
        (CAP_FAST_JIT, "fast_jit"),
        (CAP_NO_BRANCH_HINT, "no_branch_hint"),
        (CAP_SDOT, "sdot"),
        (CAP_HW_MMU, "hw_mmu"),
        (CAP_NO_BUDGET, "no_budget"),
        (CAP_FAST_FP, "fast_fp"),
        (CAP_RO_ZERO_SMC, "ro_zero_smc"),
        (CAP_HW_MMU_EXACT, "hw_mmu_exact"),
        (CAP_IR_WIRE, "ir_wire"),
    ];
    table
        .iter()
        .filter_map(|(bit, name)| if caps & bit != 0 { Some(*name) } else { None })
        .collect()
}

// ---------------------------------------------------------------------------
// Minimal Wasm binary probe modules
// ---------------------------------------------------------------------------

/// Memory64 probe: `(memory i64 1)`, store & load an i64 at address 0.
const MEMORY64_PROBE: &[u8] = &[
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    // type 0: () -> i64
    0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7e,
    // func 0: type 0
    0x03, 0x02, 0x01, 0x00,
    // memory 0: memory64 (flags=0x04), min=1
    0x05, 0x03, 0x01, 0x04, 0x01,
    // export "f" func 0
    0x07, 0x05, 0x01, 0x01, b'f', 0x00, 0x00,
    // code: i64.const 0; i64.const 42; i64.store align=3 offset=0; i64.const 0; i64.load align=3 offset=0; end
    0x0a, 0x10, 0x01, 0x0e, 0x00,
    0x42, 0x00, 0x42, 0x2a, 0x37, 0x03, 0x00,
    0x42, 0x00, 0x29, 0x03, 0x00, 0x0b,
];

fn probe_memory64(engine: &Engine) -> FeatureProbe {
    let module = match Module::new(engine, MEMORY64_PROBE) {
        Ok(m) => m,
        Err(e) => return FeatureProbe::fail_err(&e),
    };
    let mut store = Store::new(engine, ());
    let inst = match Instance::new(&mut store, &module, &[]) {
        Ok(i) => i,
        Err(e) => return FeatureProbe::fail_err(&e),
    };
    let f = match inst.get_typed_func::<(), i64>(&mut store, "f") {
        Ok(f) => f,
        Err(e) => return FeatureProbe::fail_err(&e),
    };
    match f.call(&mut store, ()) {
        Ok(42) => FeatureProbe::ok(),
        Ok(other) => FeatureProbe::fail(format!("unexpected result {other}, expected 42")),
        Err(e) => FeatureProbe::fail_err(&e),
    }
}

/// Table64 probe: `(table i64 2 2 funcref)`, elem func 0 at slot 1, call_indirect with i64 index 1.
const TABLE64_PROBE: &[u8] = &[
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    // type 0: () -> i32
    0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f,
    // func 0 (callee), func 1 (caller)
    0x03, 0x03, 0x02, 0x00, 0x00,
    // table 0: funcref, flags=0x05 (table64 + max), min=2, max=2
    0x04, 0x05, 0x01, 0x70, 0x05, 0x02, 0x02,
    // export "f" func 1
    0x07, 0x05, 0x01, 0x01, b'f', 0x00, 0x01,
    // elem: active table 0 (flags=0x02, table 0, offset i64.const 1, elemkind 0x00, 1 func: 0)
    0x09, 0x09, 0x01, 0x02, 0x00, 0x42, 0x01, 0x0b, 0x00, 0x01, 0x00,
    // code: 1 + (1+4) + (1+7) = 14 (0x0e) bytes
    0x0a, 0x0e, 0x02,
    0x04, 0x00, 0x41, 0x07, 0x0b,
    0x07, 0x00, 0x42, 0x01, 0x11, 0x00, 0x00, 0x0b,
];

fn probe_table64(engine: &Engine) -> FeatureProbe {
    let module = match Module::new(engine, TABLE64_PROBE) {
        Ok(m) => m,
        Err(e) => return FeatureProbe::fail_err(&e),
    };
    let mut store = Store::new(engine, ());
    let inst = match Instance::new(&mut store, &module, &[]) {
        Ok(i) => i,
        Err(e) => return FeatureProbe::fail_err(&e),
    };
    let f = match inst.get_typed_func::<(), i32>(&mut store, "f") {
        Ok(f) => f,
        Err(e) => return FeatureProbe::fail_err(&e),
    };
    match f.call(&mut store, ()) {
        Ok(7) => FeatureProbe::ok(),
        Ok(other) => FeatureProbe::fail(format!("unexpected result {other}, expected 7")),
        Err(e) => FeatureProbe::fail_err(&e),
    }
}

/// Fixed-width SIMD128 probe exercising representative v128 ops kwemu emits:
/// v128.load, v128.store, i64x2.splat, i64x2.add, i64x2.shl, i8x16.swizzle,
/// i8x16.shuffle, v128.bitselect, f32x4.add, f64x2.mul, i8x16.popcnt,
/// i32x4.extmul_low_i16x8_s, i64x2.extract_lane.
fn build_simd_probe() -> Vec<u8> {
    let mut body: Vec<u8> = Vec::new();
    // 1 local of type v128 (0x7b)
    body.extend_from_slice(&[0x01, 0x01, 0x7b]);
    // local.0 = i64x2.add(i64x2.splat(3), i64x2.splat(4)) -> (7, 7)
    body.extend_from_slice(&[0x42, 0x03, 0xfd, 0x12]); // i64x2.splat(3)
    body.extend_from_slice(&[0x42, 0x04, 0xfd, 0x12]); // i64x2.splat(4)
    body.extend_from_slice(&[0xfd, 0xce, 0x01]); // i64x2.add (0xce)
    body.extend_from_slice(&[0x41, 0x01, 0xfd, 0xcb, 0x01]); // i64x2.shl by 1 -> (14, 14)
    body.extend_from_slice(&[0x21, 0x00]); // local.set 0
    // v128.store at addr 0
    body.extend_from_slice(&[0x41, 0x00, 0x20, 0x00, 0xfd, 0x0b, 0x04, 0x00]);
    // v128.load at addr 0
    body.extend_from_slice(&[0x41, 0x00, 0xfd, 0x00, 0x04, 0x00]);
    // exercise swizzle, shuffle, bitselect, popcnt, extmul, f32x4.add, f64x2.mul and drop
    body.extend_from_slice(&[0x20, 0x00, 0x20, 0x00, 0xfd, 0x0e, 0x1a]); // i8x16.swizzle; drop
    body.extend_from_slice(&[0x20, 0x00, 0x20, 0x00, 0xfd, 0x0d]);
    body.extend_from_slice(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
    body.push(0x1a); // drop
    body.extend_from_slice(&[0x20, 0x00, 0x20, 0x00, 0x20, 0x00, 0xfd, 0x52, 0x1a]); // v128.bitselect; drop
    body.extend_from_slice(&[0x20, 0x00, 0xfd, 0x62, 0x1a]); // i8x16.popcnt; drop
    body.extend_from_slice(&[0x20, 0x00, 0x20, 0x00, 0xfd, 0xbc, 0x01, 0x1a]); // i32x4.extmul_low_i16x8_s; drop
    body.extend_from_slice(&[0x20, 0x00, 0x20, 0x00, 0xfd, 0xe4, 0x01, 0x1a]); // f32x4.add; drop
    body.extend_from_slice(&[0x20, 0x00, 0x20, 0x00, 0xfd, 0xf2, 0x01, 0x1a]); // f64x2.mul; drop
    // extract lane 0 from the loaded v128 on stack -> 14
    body.extend_from_slice(&[0xfd, 0x1d, 0x00, 0x0b]); // i64x2.extract_lane 0; end

    let mut wasm = vec![
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
        // type 0: () -> i64
        0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7e,
        // func 0: type 0
        0x03, 0x02, 0x01, 0x00,
        // memory 0: min=1
        0x05, 0x03, 0x01, 0x00, 0x01,
        // export "f" func 0
        0x07, 0x05, 0x01, 0x01, b'f', 0x00, 0x00,
    ];
    let mut code = Vec::new();
    code.push(0x01); // 1 function
    push_uleb(&mut code, body.len() as u32);
    code.extend_from_slice(&body);
    wasm.push(0x0a);
    push_uleb(&mut wasm, code.len() as u32);
    wasm.extend_from_slice(&code);
    wasm
}

fn probe_simd(engine: &Engine) -> FeatureProbe {
    let bytes = build_simd_probe();
    let module = match Module::new(engine, &bytes) {
        Ok(m) => m,
        Err(e) => return FeatureProbe::fail_err(&e),
    };
    let mut store = Store::new(engine, ());
    let inst = match Instance::new(&mut store, &module, &[]) {
        Ok(i) => i,
        Err(e) => return FeatureProbe::fail_err(&e),
    };
    let f = match inst.get_typed_func::<(), i64>(&mut store, "f") {
        Ok(f) => f,
        Err(e) => return FeatureProbe::fail_err(&e),
    };
    match f.call(&mut store, ()) {
        Ok(14) => FeatureProbe::ok(),
        Ok(other) => FeatureProbe::fail(format!("unexpected result {other}, expected 14")),
        Err(e) => FeatureProbe::fail_err(&e),
    }
}

/// Exact same relaxed-SIMD fused FMA probe as `test/kwemu-jit-host.mjs`:
/// exports `a` (f64x2.relaxed_madd), `b` (f64x2.relaxed_nmadd),
/// `c` (f32x4.relaxed_madd), `d` (f32x4.relaxed_nmadd).
fn build_fma_probe() -> Vec<u8> {
    fn fma_body(valtype: u8, op: u8) -> Vec<u8> {
        let (splat, lane) = if valtype == 0x7c {
            (0x14u8, 0x21u8)
        } else {
            (0x13u8, 0x1fu8)
        };
        let b = [
            0x00, 0x20, 0x00, 0xfd, splat, 0x20, 0x01, 0xfd, splat, 0x20, 0x02, 0xfd, splat, 0xfd,
            op, 0x02, 0xfd, lane, 0x00, 0x0b,
        ];
        let mut out = Vec::with_capacity(1 + b.len());
        out.push(b.len() as u8);
        out.extend_from_slice(&b);
        out
    }

    let mut wasm = vec![
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
        // types: (f64, f64, f64) -> f64, (f32, f32, f32) -> f32
        0x01, 0x0f, 0x02, 0x60, 0x03, 0x7c, 0x7c, 0x7c, 0x01, 0x7c, 0x60, 0x03, 0x7d, 0x7d, 0x7d,
        0x01, 0x7d,
        // 4 functions: types 0, 0, 1, 1
        0x03, 0x05, 0x04, 0x00, 0x00, 0x01, 0x01,
        // exports: a, b, c, d
        0x07, 0x11, 0x04, 0x01, b'a', 0x00, 0x00, 0x01, b'b', 0x00, 0x01, 0x01, b'c', 0x00, 0x02,
        0x01, b'd', 0x00, 0x03,
        // code section
        0x0a, 0x55, 0x04,
    ];
    wasm.extend_from_slice(&fma_body(0x7c, 0x87));
    wasm.extend_from_slice(&fma_body(0x7c, 0x88));
    wasm.extend_from_slice(&fma_body(0x7d, 0x85));
    wasm.extend_from_slice(&fma_body(0x7d, 0x86));
    wasm
}

fn probe_fma(engine: &Engine) -> FeatureProbe {
    let bytes = build_fma_probe();
    let module = match Module::new(engine, &bytes) {
        Ok(m) => m,
        Err(e) => return FeatureProbe::fail_err(&e),
    };
    let mut store = Store::new(engine, ());
    let inst = match Instance::new(&mut store, &module, &[]) {
        Ok(i) => i,
        Err(e) => return FeatureProbe::fail_err(&e),
    };
    let a = match inst.get_typed_func::<(f64, f64, f64), f64>(&mut store, "a") {
        Ok(f) => f,
        Err(e) => return FeatureProbe::fail_err(&e),
    };
    let b = match inst.get_typed_func::<(f64, f64, f64), f64>(&mut store, "b") {
        Ok(f) => f,
        Err(e) => return FeatureProbe::fail_err(&e),
    };
    let c = match inst.get_typed_func::<(f32, f32, f32), f32>(&mut store, "c") {
        Ok(f) => f,
        Err(e) => return FeatureProbe::fail_err(&e),
    };
    let d = match inst.get_typed_func::<(f32, f32, f32), f32>(&mut store, "d") {
        Ok(f) => f,
        Err(e) => return FeatureProbe::fail_err(&e),
    };

    let x: f64 = 1.0 + 2.0_f64.powi(-27);
    let y: f64 = 1.0 + 2.0_f64.powi(-26);
    let fx: f32 = 1.0 + 2.0_f32.powi(-12);
    let fy: f32 = 1.0 + 2.0_f32.powi(-11);
    let want_f64 = 2.0_f64.powi(-54);
    let want_f32 = 2.0_f32.powi(-24);

    let ok = a.call(&mut store, (x, x, -y)).ok() == Some(want_f64)
        && b.call(&mut store, (x, x, y)).ok() == Some(-want_f64)
        && c.call(&mut store, (fx, fx, -fy)).ok() == Some(want_f32)
        && d.call(&mut store, (fx, fx, fy)).ok() == Some(-want_f32);
    if ok {
        FeatureProbe::ok()
    } else {
        FeatureProbe::fail("relaxed_madd/nmadd is not fused on this host")
    }
}

/// Strict runtime value probe for `i32x4.relaxed_dot_i8x16_i7x16_add_s` (`0xfd 0x113`).
/// Verifies that the host lowers it to exact full signed `i8 * i8` dot-product
/// accumulation (aarch64 `sdot`, NOT x86 unsigned-by-signed `pmaddubsw` or i16-saturating):
/// - lane 0: `(-128)*(-128)*4 + 1 == 65537` (catches unsigned-`a`/`b` AND i16 saturation)
/// - lane 1: `(-1)*(-2) + 127*(-3) + (-128)*5 + 3*(-7) + 100 == -940` (mixed signs)
/// - lane 2: `(-128)*127*4 + 0 == -65024` (negative `a`, positive `b`)
/// - lane 3: `127*(-128)*4 + (-500) == -65524` (positive `a`, negative `b`)
fn build_sdot_probe() -> Vec<u8> {
    let a_bytes: [u8; 16] = [
        (-128i8) as u8, (-128i8) as u8, (-128i8) as u8, (-128i8) as u8,
        (-1i8) as u8, 127u8, (-128i8) as u8, 3u8,
        (-128i8) as u8, (-128i8) as u8, (-128i8) as u8, (-128i8) as u8,
        127u8, 127u8, 127u8, 127u8,
    ];
    let b_bytes: [u8; 16] = [
        (-128i8) as u8, (-128i8) as u8, (-128i8) as u8, (-128i8) as u8,
        (-2i8) as u8, (-3i8) as u8, 5u8, (-7i8) as u8,
        127u8, 127u8, 127u8, 127u8,
        (-128i8) as u8, (-128i8) as u8, (-128i8) as u8, (-128i8) as u8,
    ];
    let mut c_bytes = [0u8; 16];
    c_bytes[0..4].copy_from_slice(&1i32.to_le_bytes());
    c_bytes[4..8].copy_from_slice(&100i32.to_le_bytes());
    c_bytes[8..12].copy_from_slice(&0i32.to_le_bytes());
    c_bytes[12..16].copy_from_slice(&(-500i32).to_le_bytes());

    let mut body: Vec<u8> = Vec::new();
    // 1 local of type v128 (0x7b) to hold the result vector.
    body.extend_from_slice(&[0x01, 0x01, 0x7b]);
    // v128.const a; v128.const b; v128.const c
    body.extend_from_slice(&[0xfd, 0x0c]);
    body.extend_from_slice(&a_bytes);
    body.extend_from_slice(&[0xfd, 0x0c]);
    body.extend_from_slice(&b_bytes);
    body.extend_from_slice(&[0xfd, 0x0c]);
    body.extend_from_slice(&c_bytes);
    // i32x4.relaxed_dot_i8x16_i7x16_add_s = 0xfd 0x113 (ULEB128: 0x93, 0x02)
    body.extend_from_slice(&[0xfd, 0x93, 0x02]);
    body.extend_from_slice(&[0x21, 0x00]); // local.set 0
    // Check all 4 lanes via `i32x4.extract_lane` (0xfd 0x1b <lane>)
    let expected: [i32; 4] = [65537, -940, -65024, -65524];
    for (lane, &want) in expected.iter().enumerate() {
        body.extend_from_slice(&[0x20, 0x00, 0xfd, 0x1b, lane as u8]);
        body.push(0x41); // i32.const
        push_sleb_i32(&mut body, want);
        body.push(0x46); // i32.eq
        if lane > 0 {
            body.push(0x71); // i32.and
        }
    }
    body.push(0x0b); // end

    let mut wasm = vec![
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
        // type 0: () -> i32
        0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f,
        // func 0: type 0
        0x03, 0x02, 0x01, 0x00,
        // export "f" func 0
        0x07, 0x05, 0x01, 0x01, b'f', 0x00, 0x00,
    ];
    let mut code = Vec::new();
    code.push(0x01); // 1 function
    push_uleb(&mut code, body.len() as u32);
    code.extend_from_slice(&body);
    wasm.push(0x0a);
    push_uleb(&mut wasm, code.len() as u32);
    wasm.extend_from_slice(&code);
    wasm
}

fn probe_sdot(engine: &Engine) -> FeatureProbe {
    let bytes = build_sdot_probe();
    let module = match Module::new(engine, &bytes) {
        Ok(m) => m,
        Err(e) => return FeatureProbe::fail_err(&e),
    };
    let mut store = Store::new(engine, ());
    let inst = match Instance::new(&mut store, &module, &[]) {
        Ok(i) => i,
        Err(e) => return FeatureProbe::fail_err(&e),
    };
    let f = match inst.get_typed_func::<(), i32>(&mut store, "f") {
        Ok(f) => f,
        Err(e) => return FeatureProbe::fail_err(&e),
    };
    match f.call(&mut store, ()) {
        Ok(1) => FeatureProbe::ok(),
        Ok(other) => FeatureProbe::fail(format!(
            "relaxed_dot_i8x16_i7x16_add_s is not exact signed i8*i8 on this host (returned {other})"
        )),
        Err(e) => FeatureProbe::fail_err(&e),
    }
}

fn push_sleb_i32(out: &mut Vec<u8>, mut v: i32) {
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        let done = (v == 0 && (byte & 0x40) == 0) || (v == -1 && (byte & 0x40) != 0);
        if done {
            out.push(byte);
            break;
        } else {
            out.push(byte | 0x80);
        }
    }
}

/// Tail-call probe: `return_call` (0x12) and `return_call_indirect` (0x13).
const TAIL_PROBE: &[u8] = &[
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    // type 0: (i32) -> i32
    0x01, 0x06, 0x01, 0x60, 0x01, 0x7f, 0x01, 0x7f,
    // func 0 (leaf), func 1 (return_call 0), func 2 (return_call_indirect table 0 slot 0)
    0x03, 0x04, 0x03, 0x00, 0x00, 0x00,
    // table 0: funcref min=1 max=1
    0x04, 0x05, 0x01, 0x70, 0x01, 0x01, 0x01,
    // export "f" func 2
    0x07, 0x05, 0x01, 0x01, b'f', 0x00, 0x02,
    // elem: active table 0 offset 0 -> func 1
    0x09, 0x07, 0x01, 0x00, 0x41, 0x00, 0x0b, 0x01, 0x01,
    // code: 1 + (1+7) + (1+6) + (1+9) = 26 (0x1a) bytes
    0x0a, 0x1a, 0x03,
    0x07, 0x00, 0x20, 0x00, 0x41, 0x01, 0x6a, 0x0b,
    0x06, 0x00, 0x20, 0x00, 0x12, 0x00, 0x0b,
    0x09, 0x00, 0x20, 0x00, 0x41, 0x00, 0x13, 0x00, 0x00, 0x0b,
];

fn probe_tail(engine: &Engine) -> FeatureProbe {
    let module = match Module::new(engine, TAIL_PROBE) {
        Ok(m) => m,
        Err(e) => return FeatureProbe::fail_err(&e),
    };
    let mut store = Store::new(engine, ());
    let inst = match Instance::new(&mut store, &module, &[]) {
        Ok(i) => i,
        Err(e) => return FeatureProbe::fail_err(&e),
    };
    let f = match inst.get_typed_func::<i32, i32>(&mut store, "f") {
        Ok(f) => f,
        Err(e) => return FeatureProbe::fail_err(&e),
    };
    match f.call(&mut store, 41) {
        Ok(42) => FeatureProbe::ok(),
        Ok(other) => FeatureProbe::fail(format!("unexpected result {other}, expected 42")),
        Err(e) => FeatureProbe::fail_err(&e),
    }
}

/// Wide multiply probe (`i64.mul_wide_s` 0xfc 0x15, `i64.mul_wide_u` 0xfc 0x16),
/// matching `WIDE_MUL_PROBE` in `test/kwemu-jit-host.mjs` plus export `"f"`.
const WIDE_MUL_PROBE: &[u8] = &[
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    // type 0: () -> ()
    0x01, 0x04, 0x01, 0x60, 0x00, 0x00,
    // func 0: type 0
    0x03, 0x02, 0x01, 0x00,
    // export "f" func 0
    0x07, 0x05, 0x01, 0x01, b'f', 0x00, 0x00,
    // code: i64.mul_wide_s + i64.mul_wide_u
    0x0a, 0x14, 0x01, 0x12, 0x00,
    0x42, 0x00, 0x42, 0x00, 0xfc, 0x15, 0x1a, 0x1a,
    0x42, 0x00, 0x42, 0x00, 0xfc, 0x16, 0x1a, 0x1a, 0x0b,
];

fn probe_wide_mul(engine: &Engine) -> FeatureProbe {
    let module = match Module::new(engine, WIDE_MUL_PROBE) {
        Ok(m) => m,
        Err(e) => return FeatureProbe::fail_err(&e),
    };
    let mut store = Store::new(engine, ());
    let inst = match Instance::new(&mut store, &module, &[]) {
        Ok(i) => i,
        Err(e) => return FeatureProbe::fail_err(&e),
    };
    let f = match inst.get_typed_func::<(), ()>(&mut store, "f") {
        Ok(f) => f,
        Err(e) => return FeatureProbe::fail_err(&e),
    };
    match f.call(&mut store, ()) {
        Ok(()) => FeatureProbe::ok(),
        Err(e) => FeatureProbe::fail_err(&e),
    }
}

/// Branch-hint probe: valid `metadata.code.branch_hint` custom section before
/// the code section hinting an `if` in func 0 as unlikely (0).
fn build_branch_hint_probe() -> Vec<u8> {
    // func 0 body: 0 locals, local.get 0 (offset 1..2), if (offset 3), end (offset 5), end (offset 6)
    let body: [u8; 7] = [0x00, 0x20, 0x00, 0x04, 0x40, 0x0b, 0x0b];
    let name = b"metadata.code.branch_hint";
    let mut custom = Vec::new();
    push_uleb(&mut custom, name.len() as u32);
    custom.extend_from_slice(name);
    // 1 function entry: func_idx=0, 1 hint: byte_offset=3, len=1, value=0 (unlikely)
    custom.extend_from_slice(&[0x01, 0x00, 0x01, 0x03, 0x01, 0x00]);

    let mut wasm = vec![
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
        // type 0: (i32) -> ()
        0x01, 0x05, 0x01, 0x60, 0x01, 0x7f, 0x00,
        // func 0: type 0
        0x03, 0x02, 0x01, 0x00,
        // export "f" func 0
        0x07, 0x05, 0x01, 0x01, b'f', 0x00, 0x00,
    ];
    wasm.push(0x00); // custom section
    push_uleb(&mut wasm, custom.len() as u32);
    wasm.extend_from_slice(&custom);
    wasm.push(0x0a); // code section
    wasm.push((2 + body.len()) as u8);
    wasm.push(0x01); // 1 func
    wasm.push(body.len() as u8);
    wasm.extend_from_slice(&body);
    wasm
}

fn probe_branch_hint(engine: &Engine) -> FeatureProbe {
    let bytes = build_branch_hint_probe();
    match Module::new(engine, &bytes) {
        Ok(_) => FeatureProbe::ok(),
        Err(e) => FeatureProbe::fail_err(&e),
    }
}

/// Multi-memory probe: imports `("env", "m0")` (mem 0) and `("env", "m1")` (mem 1),
/// stores `0x10` into mem 0, loads `i64` from mem 1 (`align=3|0x40, memidx=1`),
/// adds `i64.load` from mem 0, and returns the sum.
fn build_multi_memory_probe() -> Vec<u8> {
    let mut imp = vec![0x02];
    for name in [b"m0", b"m1"] {
        imp.push(3);
        imp.extend_from_slice(b"env");
        imp.push(2);
        imp.extend_from_slice(name);
        imp.extend_from_slice(&[0x02, 0x00, 0x01]); // memory min=1
    }
    // body:
    //   i32.const 0; i64.const 16; i64.store align=3 offset=0 (mem 0)
    //   i32.const 0; i64.load align=3|0x40 memidx=1 offset=0  (mem 1)
    //   i32.const 0; i64.load align=3 offset=0                (mem 0)
    //   i64.add; end
    let body: [u8; 20] = [
        0x00, // 0 locals
        0x41, 0x00, 0x42, 0x10, 0x37, 0x03, 0x00,
        0x41, 0x00, 0x29, 0x43, 0x01, 0x00,
        0x41, 0x00, 0x29, 0x03, 0x00,
        0x7c, // i64.add
    ];
    let mut full_body = body.to_vec();
    full_body.push(0x0b); // end

    let mut wasm = vec![
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
        // type 0: () -> i64
        0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7e,
    ];
    wasm.push(0x02); // import section
    push_uleb(&mut wasm, imp.len() as u32);
    wasm.extend_from_slice(&imp);
    // func 0: type 0
    wasm.extend_from_slice(&[0x03, 0x02, 0x01, 0x00]);
    // export "f" func 0
    wasm.extend_from_slice(&[0x07, 0x05, 0x01, 0x01, b'f', 0x00, 0x00]);
    // code section
    let mut code = vec![0x01];
    push_uleb(&mut code, full_body.len() as u32);
    code.extend_from_slice(&full_body);
    wasm.push(0x0a);
    push_uleb(&mut wasm, code.len() as u32);
    wasm.extend_from_slice(&code);
    wasm
}

fn probe_multi_memory(engine: &Engine) -> FeatureProbe {
    let bytes = build_multi_memory_probe();
    let module = match Module::new(engine, &bytes) {
        Ok(m) => m,
        Err(e) => return FeatureProbe::fail_err(&e),
    };
    let mut store = Store::new(engine, ());
    let mem_ty = match MemoryType::new(1, None) {
        Ok(t) => t,
        Err(e) => return FeatureProbe::fail_err(&e),
    };
    let m0 = match Memory::new(&mut store, mem_ty.clone()) {
        Ok(m) => m,
        Err(e) => return FeatureProbe::fail_err(&e),
    };
    let m1 = match Memory::new(&mut store, mem_ty) {
        Ok(m) => m,
        Err(e) => return FeatureProbe::fail_err(&e),
    };
    let sentinel: i64 = 0x1122_3344_5566_7700;
    m1.data_mut(&mut store)[0..8].copy_from_slice(&sentinel.to_le_bytes());

    let inst = match Instance::new(&mut store, &module, &[Extern::Memory(m0), Extern::Memory(m1)]) {
        Ok(i) => i,
        Err(e) => return FeatureProbe::fail_err(&e),
    };
    let f = match inst.get_typed_func::<(), i64>(&mut store, "f") {
        Ok(f) => f,
        Err(e) => return FeatureProbe::fail_err(&e),
    };
    let want = sentinel + 16;
    match f.call(&mut store, ()) {
        Ok(v) if v == want => FeatureProbe::ok(),
        Ok(other) => FeatureProbe::fail(format!("unexpected result {other:#x}, expected {want:#x}")),
        Err(e) => FeatureProbe::fail_err(&e),
    }
}

fn push_uleb(out: &mut Vec<u8>, mut v: u32) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave9_cap_bits_and_defaults() {
        assert_eq!(CAPS_CACHE_VERSION, 4);
        assert_eq!(CAP_NO_BUDGET, 65536);
        assert_eq!(CAP_FAST_FP, 131072);
        assert_eq!(CAP_RO_ZERO_SMC, 262144);

        let probed = ProbedCaps {
            memory64: FeatureProbe::ok(),
            table64: FeatureProbe::ok(),
            multi_memory: FeatureProbe::ok(),
            simd: FeatureProbe::ok(),
            fma: FeatureProbe::ok(),
            sdot: FeatureProbe::ok(),
            tail: FeatureProbe::ok(),
            wide_mul: FeatureProbe::ok(),
            branch_hint_accepted: FeatureProbe::ok(),
            branch_hint_used: true,
        };
        // CAP_RO_ZERO_SMC is default ON whenever mem32 is active (independent of hw_mmu).
        let with_hw = probed.base_caps(true, false, false, true);
        assert_ne!(with_hw & CAP_HW_MMU, 0);
        assert_ne!(with_hw & CAP_RO_ZERO_SMC, 0);
        assert_eq!(with_hw & CAP_NO_BUDGET, 0);
        assert_eq!(with_hw & CAP_FAST_FP, 0);

        // Without hw_mmu, CAP_RO_ZERO_SMC is still enabled under mem32 while CAP_HW_MMU is off.
        let without_hw = probed.base_caps(true, false, false, false);
        assert_eq!(without_hw & CAP_HW_MMU, 0);
        assert_ne!(without_hw & CAP_RO_ZERO_SMC, 0);

        // Without mem32, CAP_RO_ZERO_SMC is not enabled by default.
        let without_mem32 = probed.base_caps(false, false, false, false);
        assert_eq!(without_mem32 & CAP_RO_ZERO_SMC, 0);

        let names = cap_names(CAP_NO_BUDGET | CAP_FAST_FP | CAP_RO_ZERO_SMC);
        assert_eq!(names, vec!["no_budget", "fast_fp", "ro_zero_smc"]);
    }

    #[test]
    fn wave16_cap_hw_mmu_exact_bit_and_env_parser() {
        assert_eq!(CAP_HW_MMU_EXACT, 1 << 19);
        assert_eq!(CAP_HW_MMU_EXACT, 524288);
        assert_eq!(cap_names(CAP_HW_MMU_EXACT), vec!["hw_mmu_exact"]);

        assert!(parse_env_bool(None, true));
        assert!(!parse_env_bool(None, false));
        assert!(parse_env_bool(Some(""), true));
        assert!(parse_env_bool(Some("1"), false));
        assert!(parse_env_bool(Some("true"), false));
        assert!(parse_env_bool(Some("ON"), false));
        assert!(parse_env_bool(Some("yes"), false));
        assert!(!parse_env_bool(Some("0"), true));
        assert!(!parse_env_bool(Some("false"), true));
        assert!(!parse_env_bool(Some("OFF"), true));
        assert!(!parse_env_bool(Some("no"), true));

        let probed = ProbedCaps {
            memory64: FeatureProbe::ok(),
            table64: FeatureProbe::ok(),
            multi_memory: FeatureProbe::ok(),
            simd: FeatureProbe::ok(),
            fma: FeatureProbe::ok(),
            sdot: FeatureProbe::ok(),
            tail: FeatureProbe::ok(),
            wide_mul: FeatureProbe::ok(),
            branch_hint_accepted: FeatureProbe::ok(),
            branch_hint_used: true,
        };
        let without_hw = probed.base_caps(true, false, false, false);
        assert_eq!(without_hw & CAP_HW_MMU_EXACT, 0);
        let with_hw = probed.base_caps(true, false, false, true);
        assert_eq!(
            (with_hw & CAP_HW_MMU_EXACT) != 0,
            hw_mmu_exact_enabled()
        );
    }
}
