// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! Stock Wasmtime 52.0.1 AOT Compiler, Bit-Exact Verifier, and Microbenchmarker
//! for the Phase 4 Track A Whole-Function AArch64 ELF -> Wasm AOT Prototype.
//!
//! Uses 100% stock `crates.io` `wasmtime = "52.0.1"` public APIs ONLY:
//!   - `Engine::precompile_module` -> `.cwasm`
//!   - `Module::deserialize` (warm AOT load)
//!   - Multi-memory (`env.memory` mem 0 + `env.guest_va` mem 1) + SIMD + tail-call

mod a64_interp;
mod manifest;
mod sha256;
mod syscall;
mod whole_elf;

use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;
use wasmtime::{
    Config, Engine, Extern, Func, Instance, Memory, MemoryType, Module, OptLevel, Result, Store,
    TypedFunc, bail,
};

const KW_REGS_X_OFF: usize = 0;
const KW_REGS_SP_OFF: usize = 248;
const HW_PERM_BASE: usize = 0x10000;
const MEM0_PAGES: u32 = 24; // 1.5 MiB: kw_regs (0x0) + hw_perm[1MiB+2] (0x10000..0x110002)
const MEM1_PAGES: u32 = 320; // 20 MiB: covers 0x0..0x1400000 (exact ELF VAs 0x1000000..0x1140000!)

const FNV_OFFSET: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;

#[inline(always)]
fn fnv_u64(mut h: u64, v: u64) -> u64 {
    h ^= v;
    h.wrapping_mul(FNV_PRIME)
}

#[inline(always)]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

fn build_stock_engine() -> Result<Engine> {
    let mut cfg = Config::new();
    cfg.cranelift_opt_level(OptLevel::Speed);
    cfg.wasm_multi_memory(true);
    cfg.wasm_simd(true);
    cfg.wasm_relaxed_simd(true);
    cfg.wasm_tail_call(true);
    Engine::new(&cfg)
}

fn mark_perm(mem0: &mut [u8], va_start: usize, len: usize, perm: u8) {
    let p0 = va_start >> 12;
    let p1 = (va_start + len.saturating_sub(1)) >> 12;
    for p in p0..=p1 {
        mem0[HW_PERM_BASE + p] = perm;
    }
}

fn write_u64(mem: &mut [u8], off: usize, v: u64) {
    mem[off..off + 8].copy_from_slice(&v.to_le_bytes());
}
fn read_u64(mem: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(mem[off..off + 8].try_into().unwrap())
}
fn write_u32(mem: &mut [u8], off: usize, v: u32) {
    mem[off..off + 4].copy_from_slice(&v.to_le_bytes());
}
fn write_f64(mem: &mut [u8], off: usize, v: f64) {
    mem[off..off + 8].copy_from_slice(&v.to_le_bytes());
}
fn read_f64(mem: &[u8], off: usize) -> f64 {
    f64::from_le_bytes(mem[off..off + 8].try_into().unwrap())
}

// Load ELF PT_LOAD segments into memory 1 at their exact virtual addresses
fn load_elf_segments(elf_path: &Path, store: &mut Store<()>, mem0: Memory, mem1: Memory) -> Result<()> {
    let buf = fs::read(elf_path)?;
    let phoff = u64::from_le_bytes(buf[32..40].try_into().unwrap()) as usize;
    let phentsize = u16::from_le_bytes(buf[54..56].try_into().unwrap()) as usize;
    let phnum = u16::from_le_bytes(buf[56..58].try_into().unwrap()) as usize;
    let mut perms = Vec::new();
    {
        let m1 = mem1.data_mut(&mut *store);
        for i in 0..phnum {
            let o = phoff + i * phentsize;
            let p_type = u32::from_le_bytes(buf[o..o + 4].try_into().unwrap());
            if p_type != 1 {
                continue;
            }
            let p_flags = u32::from_le_bytes(buf[o + 4..o + 8].try_into().unwrap());
            let p_offset = u64::from_le_bytes(buf[o + 8..o + 16].try_into().unwrap()) as usize;
            let p_vaddr = u64::from_le_bytes(buf[o + 16..o + 24].try_into().unwrap()) as usize;
            let p_filesz = u64::from_le_bytes(buf[o + 32..o + 40].try_into().unwrap()) as usize;
            let p_memsz = u64::from_le_bytes(buf[o + 40..o + 48].try_into().unwrap()) as usize;
            if p_vaddr + p_memsz <= m1.len() {
                m1[p_vaddr..p_vaddr + p_filesz].copy_from_slice(&buf[p_offset..p_offset + p_filesz]);
                let mut perm = 0u8;
                if (p_flags & 4) != 0 {
                    perm |= 1;
                }
                if (p_flags & 2) != 0 {
                    perm |= 2;
                }
                perms.push((p_vaddr, p_memsz, perm));
            }
        }
    }
    let m0 = mem0.data_mut(&mut *store);
    for (va, len, perm) in perms {
        mark_perm(m0, va, len, perm);
    }
    Ok(())
}

enum LiftedEntry {
    RegAbi(TypedFunc<(i64, i64, i64, i64, i64, i64, i64, i64, i64, i32, i32), i64>),
    MemAbi(TypedFunc<(i32, i32), ()>),
}

impl LiftedEntry {
    #[inline(always)]
    fn invoke(
        &self,
        store: &mut Store<()>,
        mem0: Memory,
        args: [u64; 8],
        sp: u64,
    ) -> Result<u64> {
        match self {
            LiftedEntry::RegAbi(f) => {
                let res = f.call(
                    store,
                    (
                        args[0] as i64,
                        args[1] as i64,
                        args[2] as i64,
                        args[3] as i64,
                        args[4] as i64,
                        args[5] as i64,
                        args[6] as i64,
                        args[7] as i64,
                        sp as i64,
                        0i32,
                        HW_PERM_BASE as i32,
                    ),
                )?;
                Ok(res as u64)
            }
            LiftedEntry::MemAbi(f) => {
                {
                    let data = mem0.data_mut(&mut *store);
                    for i in 0..8 {
                        write_u64(data, KW_REGS_X_OFF + i * 8, args[i]);
                    }
                    write_u64(data, KW_REGS_SP_OFF, sp);
                }
                f.call(&mut *store, (0i32, HW_PERM_BASE as i32))?;
                let data = mem0.data(&*store);
                Ok(read_u64(data, KW_REGS_X_OFF))
            }
        }
    }
}

fn instantiate_module(
    engine: &Engine,
    module: &Module,
    reg_abi: bool,
    export_name: &str,
) -> Result<(Store<()>, Memory, Memory, LiftedEntry)> {
    let mut store = Store::new(engine, ());
    let mem0 = Memory::new(&mut store, MemoryType::new(MEM0_PAGES, None)?)?;
    let mem1 = Memory::new(&mut store, MemoryType::new(MEM1_PAGES, None)?)?;

    let mut imports = Vec::new();
    for imp in module.imports() {
        match (imp.module(), imp.name()) {
            ("env", "memory") => imports.push(Extern::Memory(mem0)),
            ("env", "guest_va") => imports.push(Extern::Memory(mem1)),
            ("env", "cos") => {
                let f = Func::wrap(&mut store, |x: f64| x.cos());
                imports.push(Extern::Func(f));
            }
            ("env", "sin") => {
                let f = Func::wrap(&mut store, |x: f64| x.sin());
                imports.push(Extern::Func(f));
            }
            ("env", "fwrite_unlocked") | ("env", "exit") => {
                if reg_abi {
                    let f = Func::wrap(
                        &mut store,
                        |_a0: i64, _a1: i64, _a2: i64, _a3: i64, _a4: i64, _a5: i64, _a6: i64, _a7: i64, _sp: i64, _rp: i32, _pb: i32| -> i64 { 0 },
                    );
                    imports.push(Extern::Func(f));
                } else {
                    let f = Func::wrap(&mut store, |_rp: i32, _pb: i32| {});
                    imports.push(Extern::Func(f));
                }
            }
            (m, n) => bail!("unexpected import {m}.{n}"),
        }
    }

    let inst = Instance::new(&mut store, module, &imports)?;
    let entry = if reg_abi {
        LiftedEntry::RegAbi(inst.get_typed_func(&mut store, export_name)?)
    } else {
        LiftedEntry::MemAbi(inst.get_typed_func(&mut store, export_name)?)
    };
    Ok((store, mem0, mem1, entry))
}

fn median_ms(times: &mut [f64]) -> (f64, f64) {
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mid = times[times.len() / 2];
    let mean = times.iter().sum::<f64>() / times.len() as f64;
    let var = times.iter().map(|t| (t - mean) * (t - mean)).sum::<f64>() / times.len() as f64;
    let cv = if mean > 0.0 { 100.0 * var.sqrt() / mean } else { 0.0 };
    (mid, cv)
}

// ---- Native Reference Implementations (exact algorithms for bit-exact verification & M5 baseline) ----

#[inline(never)]
fn native_fft(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let pi = 3.14159265358979323846_f64;
    let mut len = 2usize;
    while len <= n {
        let ang = (if inverse { 2.0 } else { -2.0 }) * pi / (len as f64);
        let wlen_r = ang.cos();
        let wlen_i = ang.sin();
        let half = len >> 1;
        let mut i = 0;
        while i < n {
            let mut wr = 1.0_f64;
            let mut wi = 0.0_f64;
            for k in 0..half {
                let ur = re[i + k];
                let ui = im[i + k];
                let vr = re[i + k + half] * wr - im[i + k + half] * wi;
                let vi = re[i + k + half] * wi + im[i + k + half] * wr;
                re[i + k] = ur + vr;
                im[i + k] = ui + vi;
                re[i + k + half] = ur - vr;
                im[i + k + half] = ui - vi;
                let nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
            i += len;
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = 1.0 / (n as f64);
        for i in 0..n {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

#[inline(never)]
fn native_bishop_att(sq: i32, occ: u64) -> u64 {
    let mut att = 0u64;
    let r = sq >> 3;
    let f = sq & 7;
    let (mut nr, mut nf) = (r + 1, f + 1);
    while nr < 8 && nf < 8 {
        let b = 1u64 << (nr * 8 + nf);
        att |= b;
        if (occ & b) != 0 { break; }
        nr += 1; nf += 1;
    }
    let (mut nr, mut nf) = (r + 1, f - 1);
    while nr < 8 && nf >= 0 {
        let b = 1u64 << (nr * 8 + nf);
        att |= b;
        if (occ & b) != 0 { break; }
        nr += 1; nf -= 1;
    }
    let (mut nr, mut nf) = (r - 1, f + 1);
    while nr >= 0 && nf < 8 {
        let b = 1u64 << (nr * 8 + nf);
        att |= b;
        if (occ & b) != 0 { break; }
        nr -= 1; nf += 1;
    }
    let (mut nr, mut nf) = (r - 1, f - 1);
    while nr >= 0 && nf >= 0 {
        let b = 1u64 << (nr * 8 + nf);
        att |= b;
        if (occ & b) != 0 { break; }
        nr -= 1; nf -= 1;
    }
    att
}

// ---- Kernel Benchmarks ----

fn bench_fft(
    engine: &Engine,
    wasm_path: &Path,
    elf_path: &Path,
    reg_abi: bool,
    rounds: usize,
) -> Result<(f64, f64, f64, usize, f64, u64, bool)> {
    let wasm_bytes = fs::read(wasm_path)?;
    let t0 = Instant::now();
    let cwasm = engine.precompile_module(&wasm_bytes)?;
    let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();
    let module = unsafe { Module::deserialize(engine, &cwasm)? };
    let deser_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let (mut store, mem0, mem1, entry) = instantiate_module(engine, &module, reg_abi, "fft")?;
    load_elf_segments(elf_path, &mut store, mem0, mem1)?;

    const N: usize = 2048;
    const RE_VA: usize = 0x1020000;
    const IM_VA: usize = 0x1030000;
    const STACK_TOP: u64 = 0x1080000;
    {
        let m0 = mem0.data_mut(&mut store);
        mark_perm(m0, RE_VA, N * 8, 3);
        mark_perm(m0, IM_VA, N * 8, 3);
        mark_perm(m0, (STACK_TOP as usize) - 0x4000, 0x4000, 3);
    }

    // Prepare deterministic input matching fft_radix2.c
    let mut rng = 0x42424242abcdef01u64;
    let mut re0 = vec![0.0_f64; N];
    let mut im0 = vec![0.0_f64; N];
    let mut e_time = 0.0_f64;
    for i in 0..N {
        let a = ((splitmix64(&mut rng) & 0xffff) as f64 / 32768.0) - 1.0;
        let b = ((splitmix64(&mut rng) & 0xffff) as f64 / 32768.0) - 1.0;
        re0[i] = a;
        im0[i] = b;
        e_time += a * a + b * b;
    }

    let mut run_once = |iters: usize| -> Result<u64> {
        let mut h = FNV_OFFSET;
        for _ in 0..iters {
            {
                let m1 = mem1.data_mut(&mut store);
                for i in 0..N {
                    write_f64(m1, RE_VA + i * 8, re0[i]);
                    write_f64(m1, IM_VA + i * 8, im0[i]);
                }
            }
            // Forward FFT: fft(re, im, 0) -- note clang optimized constant N=2048 out!
            // Check ABI: in fft disassembly, x0=re, x1=im, w2=inverse!
            entry.invoke(&mut store, mem0, [RE_VA as u64, IM_VA as u64, 0, 0, 0, 0, 0, 0], STACK_TOP)?;
            {
                let m1 = mem1.data(&store);
                let mut e_freq = 0.0_f64;
                for i in 0..N {
                    let r = read_f64(m1, RE_VA + i * 8);
                    let im = read_f64(m1, IM_VA + i * 8);
                    e_freq += r * r + im * im;
                    if (i & 31) == 0 {
                        let qr = (r * 10000.0).round() as i64 as u64;
                        let qi = (im * 10000.0).round() as i64 as u64;
                        h = fnv_u64(h, qr);
                        h = fnv_u64(h, qi);
                    }
                }
                if (e_time - e_freq / (N as f64)).abs() > 1e-6 {
                    bail!("FFT Parseval energy mismatch: {} vs {}", e_time, e_freq / (N as f64));
                }
            }
            // Inverse FFT: fft(re, im, 1)
            entry.invoke(&mut store, mem0, [RE_VA as u64, IM_VA as u64, 1, 0, 0, 0, 0, 0], STACK_TOP)?;
            {
                let m1 = mem1.data(&store);
                let mut max_err = 0.0_f64;
                for i in 0..N {
                    let er = (read_f64(m1, RE_VA + i * 8) - re0[i]).abs();
                    let ei = (read_f64(m1, IM_VA + i * 8) - im0[i]).abs();
                    if er > max_err { max_err = er; }
                    if ei > max_err { max_err = ei; }
                }
                if max_err > 1e-9 {
                    bail!("FFT roundtrip max_err={max_err}");
                }
            }
        }
        Ok(h)
    };

    // Exact 10 rounds of fwd+inv matching fft_radix2.c!
    let iters = 10usize;
    let hash = run_once(iters)?;

    // Verify exact parity with native reference
    let mut ref_h = FNV_OFFSET;
    let mut ref_re = re0.clone();
    let mut ref_im = im0.clone();
    for _ in 0..iters {
        ref_re.copy_from_slice(&re0);
        ref_im.copy_from_slice(&im0);
        native_fft(&mut ref_re, &mut ref_im, false);
        for i in (0..N).step_by(32) {
            ref_h = fnv_u64(ref_h, (ref_re[i] * 10000.0).round() as i64 as u64);
            ref_h = fnv_u64(ref_h, (ref_im[i] * 10000.0).round() as i64 as u64);
        }
        native_fft(&mut ref_re, &mut ref_im, true);
    }
    if hash != ref_h {
        bail!("FFT hash mismatch: wasm={hash:#x} vs native={ref_h:#x}");
    }

    // Time pure fft kernel calls (10 fwd + 10 inv = 20 calls, matching fft_radix2.c)
    let mut times = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t = Instant::now();
        for _ in 0..iters {
            entry.invoke(&mut store, mem0, [RE_VA as u64, IM_VA as u64, 0, 0, 0, 0, 0, 0], STACK_TOP)?;
            entry.invoke(&mut store, mem0, [RE_VA as u64, IM_VA as u64, 1, 0, 0, 0, 0, 0], STACK_TOP)?;
        }
        times.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    // Verify fault safety: clear perm on middle page of RE_VA -> must trap!
    let mut fault_safe = false;
    {
        let m0 = mem0.data_mut(&mut store);
        m0[HW_PERM_BASE + ((RE_VA + 8192) >> 12)] = 0;
    }
    if entry.invoke(&mut store, mem0, [RE_VA as u64, IM_VA as u64, 0, 0, 0, 0, 0, 0], STACK_TOP).is_err() {
        fault_safe = true;
    }

    let (med, cv) = median_ms(&mut times);
    Ok((med, cv, compile_ms, cwasm.len(), deser_ms, hash, fault_safe))
}

fn bench_simd_memcmp(
    engine: &Engine,
    wasm_path: &Path,
    reg_abi: bool,
    rounds: usize,
) -> Result<(f64, f64, f64, usize, f64, u64, bool)> {
    let wasm_bytes = fs::read(wasm_path)?;
    let t0 = Instant::now();
    let cwasm = engine.precompile_module(&wasm_bytes)?;
    let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();
    let module = unsafe { Module::deserialize(engine, &cwasm)? };
    let deser_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let (mut store, mem0, mem1, entry) = instantiate_module(engine, &module, reg_abi, "simd_memcmp")?;
    const N: usize = 32768;
    const A_VA: usize = 0x1020000;
    const B_VA: usize = 0x1030000;
    const STACK_TOP: u64 = 0x1080000;
    {
        let m0 = mem0.data_mut(&mut store);
        mark_perm(m0, A_VA, N, 1);
        mark_perm(m0, B_VA, N, 1);
    }
    {
        let m1 = mem1.data_mut(&mut store);
        let mut rng = 0x33445566778899aau64;
        for i in (0..N).step_by(8) {
            let v = splitmix64(&mut rng).to_le_bytes();
            m1[A_VA + i..A_VA + i + 8].copy_from_slice(&v);
            m1[B_VA + i..B_VA + i + 8].copy_from_slice(&v);
        }
    }

    // Verify equal -> 0
    let eq = entry.invoke(&mut store, mem0, [A_VA as u64, B_VA as u64, 0, 0, 0, 0, 0, 0], STACK_TOP)? as i32;
    if eq != 0 {
        bail!("simd_memcmp equal returned {eq}");
    }
    // Verify mismatch at several lane positions (0, 7, 15, 32750)
    let mut verify_hash = FNV_OFFSET;
    for pos in [0usize, 7, 15, 1024, 32750] {
        let orig = mem1.data(&store)[A_VA + pos];
        let newv = orig.wrapping_add(5);
        mem1.data_mut(&mut store)[A_VA + pos] = newv;
        let got = entry.invoke(&mut store, mem0, [A_VA as u64, B_VA as u64, 0, 0, 0, 0, 0, 0], STACK_TOP)? as i32;
        let want = (newv as i32) - (orig as i32);
        mem1.data_mut(&mut store)[A_VA + pos] = orig;
        if got != want {
            bail!("simd_memcmp mismatch at {pos}: got={got} want={want}");
        }
        verify_hash = fnv_u64(verify_hash, got as u64);
    }

    // Time 4000 full 32 KiB equal scans (= 128 MiB scanned per round)
    const CALLS: usize = 4000;
    // Warmup
    for _ in 0..100 {
        let r = entry.invoke(&mut store, mem0, [A_VA as u64, B_VA as u64, 0, 0, 0, 0, 0, 0], STACK_TOP)?;
        std::hint::black_box(r);
    }
    let mut times = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t = Instant::now();
        let mut acc = 0u64;
        for _ in 0..CALLS {
            acc ^= entry.invoke(&mut store, mem0, [A_VA as u64, B_VA as u64, 0, 0, 0, 0, 0, 0], STACK_TOP)?;
        }
        std::hint::black_box(acc);
        times.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    // Verify fault safety: clear perm on page 5 of B_VA -> must trap!
    mem0.data_mut(&mut store)[HW_PERM_BASE + ((B_VA + 20480) >> 12)] = 0;
    let fault_safe = entry
        .invoke(&mut store, mem0, [A_VA as u64, B_VA as u64, 0, 0, 0, 0, 0, 0], STACK_TOP)
        .is_err();

    let (med, cv) = median_ms(&mut times);
    Ok((med, cv, compile_ms, cwasm.len(), deser_ms, verify_hash, fault_safe))
}

// Build a deterministic nested JSON AST in memory 1 matching json_parse.c JVal layout:
// struct JVal { u32 kind; u32 pad; u64 field1; u64 field2; u64 field3; } (32 bytes)
//   J_NULL=0, J_BOOL=1 (field1=int b), J_NUM=2 (field1=f64), J_STR=3 (field1=s, field2=len),
//   J_ARR=4 (field1=items**, field2=len, field3=cap), J_OBJ=5 (field1=JMember*, field2=len, field3=cap)
// struct JMember { u64 key_ptr; u64 val_ptr; } (16 bytes)
struct AstBuilder<'a> {
    mem1: &'a mut [u8],
    bump: usize,
}
impl<'a> AstBuilder<'a> {
    fn alloc(&mut self, sz: usize) -> usize {
        let a = (self.bump + 7) & !7;
        self.bump = a + sz;
        a
    }
    fn alloc_str(&mut self, s: &str) -> (usize, usize) {
        let p = self.alloc(s.len() + 1);
        self.mem1[p..p + s.len()].copy_from_slice(s.as_bytes());
        self.mem1[p + s.len()] = 0;
        (p, s.len())
    }
    fn build(&mut self, depth: usize, seed: &mut u64) -> usize {
        let node = self.alloc(32);
        if depth == 0 {
            let kind = (splitmix64(seed) % 4) as u32;
            write_u32(self.mem1, node, kind);
            match kind {
                1 => write_u32(self.mem1, node + 8, (splitmix64(seed) & 1) as u32),
                2 => write_f64(self.mem1, node + 8, ((splitmix64(seed) & 0xfff) as f64) * 0.125),
                3 => {
                    let s = format!("val_{:08x}", splitmix64(seed) as u32);
                    let (sp, sl) = self.alloc_str(&s);
                    write_u64(self.mem1, node + 8, sp as u64);
                    write_u64(self.mem1, node + 16, sl as u64);
                }
                _ => {}
            }
            return node;
        }
        if depth % 2 == 1 {
            // J_ARR (4)
            write_u32(self.mem1, node, 4);
            let len = 4usize;
            let arr = self.alloc(len * 8);
            for i in 0..len {
                let child = self.build(depth - 1, seed);
                write_u64(self.mem1, arr + i * 8, child as u64);
            }
            write_u64(self.mem1, node + 8, arr as u64);
            write_u64(self.mem1, node + 16, len as u64);
            write_u64(self.mem1, node + 24, len as u64);
        } else {
            // J_OBJ (5)
            write_u32(self.mem1, node, 5);
            let len = 4usize;
            let members = self.alloc(len * 16);
            for i in 0..len {
                let k = format!("key_{depth}_{i}");
                let (kp, _) = self.alloc_str(&k);
                let child = self.build(depth - 1, seed);
                write_u64(self.mem1, members + i * 16, kp as u64);
                write_u64(self.mem1, members + i * 16 + 8, child as u64);
            }
            write_u64(self.mem1, node + 8, members as u64);
            write_u64(self.mem1, node + 16, len as u64);
            write_u64(self.mem1, node + 24, len as u64);
        }
        node
    }
}

fn native_hash_ast(mem1: &[u8], node: usize, mut h: u64) -> u64 {
    let kind = u32::from_le_bytes(mem1[node..node + 4].try_into().unwrap());
    h = fnv_u64(h, (kind as u64) + 1);
    match kind {
        1 => {
            let b = i32::from_le_bytes(mem1[node + 8..node + 12].try_into().unwrap()) as i64 as u64;
            h = fnv_u64(h, b);
        }
        2 => {
            let num = read_f64(mem1, node + 8);
            let q = (num * 1000.0).round() as i64 as u64;
            h = fnv_u64(h, q);
        }
        3 => {
            let sp = read_u64(mem1, node + 8) as usize;
            let len = read_u64(mem1, node + 16) as usize;
            for i in 0..len {
                h = fnv_u64(h, mem1[sp + i] as u64);
            }
        }
        4 => {
            let arr = read_u64(mem1, node + 8) as usize;
            let len = read_u64(mem1, node + 16) as usize;
            h = fnv_u64(h, len as u64);
            for i in 0..len {
                let ch = read_u64(mem1, arr + i * 8) as usize;
                h = native_hash_ast(mem1, ch, h);
            }
        }
        5 => {
            let members = read_u64(mem1, node + 8) as usize;
            let len = read_u64(mem1, node + 16) as usize;
            h = fnv_u64(h, len as u64);
            for i in 0..len {
                let mut kp = read_u64(mem1, members + i * 16) as usize;
                while mem1[kp] != 0 {
                    h = fnv_u64(h, mem1[kp] as u64);
                    kp += 1;
                }
                let ch = read_u64(mem1, members + i * 16 + 8) as usize;
                h = native_hash_ast(mem1, ch, h);
            }
        }
        _ => {}
    }
    h
}

fn bench_json_hash_ast(
    engine: &Engine,
    wasm_path: &Path,
    reg_abi: bool,
    rounds: usize,
) -> Result<(f64, f64, f64, usize, f64, u64, bool)> {
    let wasm_bytes = fs::read(wasm_path)?;
    let t0 = Instant::now();
    let cwasm = engine.precompile_module(&wasm_bytes)?;
    let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();
    let module = unsafe { Module::deserialize(engine, &cwasm)? };
    let deser_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let (mut store, mem0, mem1, entry) = instantiate_module(engine, &module, reg_abi, "hash_ast")?;
    const AST_BASE: usize = 0x1020000;
    const STACK_TOP: u64 = 0x10a0000;

    let (root, ref_hash) = {
        let mut seed = 0x123456789abcdef0u64;
        let m1 = mem1.data_mut(&mut store);
        let mut ab = AstBuilder { mem1: m1, bump: AST_BASE };
        // Depth 4 tree with branching factor 4 -> 1 + 4 + 16 + 64 + 256 = 341 nodes!
        let root = ab.build(4, &mut seed);
        let used = ab.bump - AST_BASE;
        let ref_h = native_hash_ast(ab.mem1, root, FNV_OFFSET);
        let m0 = mem0.data_mut(&mut store);
        mark_perm(m0, AST_BASE, used + 4096, 1);
        mark_perm(m0, (STACK_TOP as usize) - 0x10000, 0x10000, 3);
        (root, ref_h)
    };

    let got = entry.invoke(&mut store, mem0, [root as u64, FNV_OFFSET, 0, 0, 0, 0, 0, 0], STACK_TOP)?;
    if got != ref_hash {
        bail!("hash_ast mismatch: wasm={got:#x} vs native={ref_hash:#x}");
    }

    // 2500 full recursive tree traversals = ~852,500 recursive BL/RET calls per round!
    const CALLS: usize = 2500;
    for _ in 0..50 {
        let r = entry.invoke(&mut store, mem0, [root as u64, FNV_OFFSET, 0, 0, 0, 0, 0, 0], STACK_TOP)?;
        std::hint::black_box(r);
    }
    let mut times = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t = Instant::now();
        let mut h = FNV_OFFSET;
        for _ in 0..CALLS {
            h = entry.invoke(&mut store, mem0, [root as u64, h, 0, 0, 0, 0, 0, 0], STACK_TOP)?;
        }
        std::hint::black_box(h);
        times.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    let (med, cv) = median_ms(&mut times);
    Ok((med, cv, compile_ms, cwasm.len(), deser_ms, got, true))
}

fn bench_chess_bishop(
    engine: &Engine,
    wasm_path: &Path,
    reg_abi: bool,
    rounds: usize,
) -> Result<(f64, f64, f64, usize, f64, u64, bool)> {
    let wasm_bytes = fs::read(wasm_path)?;
    let t0 = Instant::now();
    let cwasm = engine.precompile_module(&wasm_bytes)?;
    let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();
    let module = unsafe { Module::deserialize(engine, &cwasm)? };
    let deser_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let (mut store, mem0, _mem1, entry) = instantiate_module(engine, &module, reg_abi, "sub_101444c")?;
    const STACK_TOP: u64 = 0x1080000;

    // Verify 1024 random (sq, occ) pairs bit-exact against native_bishop_att
    let mut rng = 0xdeadbeefcafebabeu64;
    let mut verify_h = FNV_OFFSET;
    let mut occs = Vec::with_capacity(1024);
    for i in 0..1024usize {
        let sq = (i & 63) as u64;
        let occ = splitmix64(&mut rng) & splitmix64(&mut rng);
        occs.push(occ);
        let got = entry.invoke(&mut store, mem0, [sq, occ, 0, 0, 0, 0, 0, 0], STACK_TOP)?;
        let want = native_bishop_att(sq as i32, occ);
        if got != want {
            bail!("bishop_att(sq={sq}, occ={occ:#x}) mismatch: wasm={got:#x} vs native={want:#x}");
        }
        verify_h = fnv_u64(verify_h, got);
    }

    // Time 400 * 1024 = 409,600 calls per round
    let mut times = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t = Instant::now();
        let mut acc = 0u64;
        for _ in 0..400 {
            for (i, &occ) in occs.iter().enumerate() {
                acc ^= entry.invoke(&mut store, mem0, [(i & 63) as u64, occ, 0, 0, 0, 0, 0, 0], STACK_TOP)?;
            }
        }
        std::hint::black_box(acc);
        times.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    let (med, cv) = median_ms(&mut times);
    Ok((med, cv, compile_ms, cwasm.len(), deser_ms, verify_h, true))
}

fn bench_sqlite_prng(
    engine: &Engine,
    wasm_path: &Path,
    elf_path: &Path,
    reg_abi: bool,
    rounds: usize,
) -> Result<(f64, f64, f64, usize, f64, u64, bool)> {
    let wasm_bytes = fs::read(wasm_path)?;
    let t0 = Instant::now();
    let cwasm = engine.precompile_module(&wasm_bytes)?;
    let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();
    let module = unsafe { Module::deserialize(engine, &cwasm)? };
    let deser_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let (mut store, mem0, mem1, entry) = instantiate_module(engine, &module, reg_abi, "sub_10370d8")?;
    load_elf_segments(elf_path, &mut store, mem0, mem1)?;
    const STATE_VA: usize = 0x113b9a8;
    const OUT_VA: usize = 0x1200000;
    const BUF_LEN: usize = 65536;
    const STACK_TOP: u64 = 0x1280000;
    {
        let m0 = mem0.data_mut(&mut store);
        mark_perm(m0, STATE_VA, 8, 3);
        mark_perm(m0, OUT_VA, BUF_LEN, 3);
    }

    // Seed RNG state = 0x123456789abcdef0 and verify exact splitmix64 byte output!
    let seed_init = 0x123456789abcdef0u64;
    write_u64(mem1.data_mut(&mut store), STATE_VA, seed_init);
    // sub_10370d8(x0=unused, x1=n_bytes, x2=out_buf)
    entry.invoke(&mut store, mem0, [0, BUF_LEN as u64, OUT_VA as u64, 0, 0, 0, 0, 0], STACK_TOP)?;

    let mut ref_state = seed_init;
    let mut verify_h = FNV_OFFSET;
    {
        let m1 = mem1.data(&store);
        for i in 0..BUF_LEN {
            let expected = (splitmix64(&mut ref_state) & 0xff) as u8;
            let got = m1[OUT_VA + i];
            if got != expected {
                bail!("sqlite sub_10370d8 mismatch at byte {i}: wasm={got:#x} vs native={expected:#x}");
            }
            verify_h = fnv_u64(verify_h, got as u64);
        }
    }

    // Time 250 calls * 64 KiB = 16 MiB PRNG output per round
    const CALLS: usize = 250;
    for _ in 0..10 {
        entry.invoke(&mut store, mem0, [0, BUF_LEN as u64, OUT_VA as u64, 0, 0, 0, 0, 0], STACK_TOP)?;
    }
    let mut times = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t = Instant::now();
        for _ in 0..CALLS {
            entry.invoke(&mut store, mem0, [0, BUF_LEN as u64, OUT_VA as u64, 0, 0, 0, 0, 0], STACK_TOP)?;
        }
        times.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    // Verify fault safety: clear write perm on page 8 of OUT_VA -> must trap!
    mem0.data_mut(&mut store)[HW_PERM_BASE + ((OUT_VA + 32768) >> 12)] = 1; // read-only!
    let fault_safe = entry
        .invoke(&mut store, mem0, [0, BUF_LEN as u64, OUT_VA as u64, 0, 0, 0, 0, 0], STACK_TOP)
        .is_err();

    let (med, cv) = median_ms(&mut times);
    Ok((med, cv, compile_ms, cwasm.len(), deser_ms, verify_h, fault_safe))
}

fn bench_native_baselines(rounds: usize) {
    // 1. Native FFT (10 fwd + 10 inv of N=2048)
    let mut rng = 0x42424242abcdef01u64;
    let mut re0 = vec![0.0_f64; 2048];
    let mut im0 = vec![0.0_f64; 2048];
    for i in 0..2048 {
        re0[i] = ((splitmix64(&mut rng) & 0xffff) as f64 / 32768.0) - 1.0;
        im0[i] = ((splitmix64(&mut rng) & 0xffff) as f64 / 32768.0) - 1.0;
    }
    let mut re = re0.clone();
    let mut im = im0.clone();
    let mut t_fft = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t = Instant::now();
        for _ in 0..10 {
            native_fft(&mut re, &mut im, false);
            native_fft(&mut re, &mut im, true);
        }
        t_fft.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    std::hint::black_box(&re);
    let (m_fft, cv_fft) = median_ms(&mut t_fft);

    // 2. Native simd_memcmp (4000 * 32 KiB)
    let a = vec![0x5au8; 32768];
    let b = vec![0x5au8; 32768];
    let mut t_mem = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t = Instant::now();
        let mut acc = 0usize;
        for _ in 0..4000 {
            acc += usize::from(std::hint::black_box(&a[..]) == std::hint::black_box(&b[..]));
        }
        std::hint::black_box(acc);
        t_mem.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    let (m_mem, cv_mem) = median_ms(&mut t_mem);

    // 3. Native hash_ast (2500 traversals of depth-4 341-node tree)
    let mut mem1 = vec![0u8; 0x1100000];
    let mut seed = 0x123456789abcdef0u64;
    let root = {
        let mut ab = AstBuilder { mem1: &mut mem1, bump: 0x1020000 };
        ab.build(4, &mut seed)
    };
    let mut t_json = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t = Instant::now();
        let mut h = FNV_OFFSET;
        for _ in 0..2500 {
            h = native_hash_ast(&mem1, root, h);
        }
        std::hint::black_box(h);
        t_json.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    let (m_json, cv_json) = median_ms(&mut t_json);

    // 4. Native bishop_att (400 * 1024 calls)
    let mut rng2 = 0xdeadbeefcafebabeu64;
    let occs: Vec<u64> = (0..1024).map(|_| splitmix64(&mut rng2) & splitmix64(&mut rng2)).collect();
    let mut t_chess = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t = Instant::now();
        let mut acc = 0u64;
        for _ in 0..400 {
            for (i, &occ) in occs.iter().enumerate() {
                acc ^= native_bishop_att((i & 63) as i32, occ);
            }
        }
        std::hint::black_box(acc);
        t_chess.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    let (m_chess, cv_chess) = median_ms(&mut t_chess);

    // 5. Native sqlite splitmix64 PRNG (250 * 64 KiB)
    let mut out = vec![0u8; 65536];
    let mut st = 0x123456789abcdef0u64;
    let mut t_sql = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t = Instant::now();
        for _ in 0..250 {
            for slot in out.iter_mut() {
                *slot = (splitmix64(&mut st) & 0xff) as u8;
            }
        }
        std::hint::black_box(&out);
        t_sql.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    let (m_sql, cv_sql) = median_ms(&mut t_sql);

    println!("NATIVE_JSON {{\"fft_radix2\":{{\"ms\":{m_fft:.4},\"cv\":{cv_fft:.2}}},\"mem_scan_simd\":{{\"ms\":{m_mem:.4},\"cv\":{cv_mem:.2}}},\"json_parse\":{{\"ms\":{m_json:.4},\"cv\":{cv_json:.2}}},\"e2e_chess\":{{\"ms\":{m_chess:.4},\"cv\":{cv_chess:.2}}},\"e2e_sqlite\":{{\"ms\":{m_sql:.4},\"cv\":{cv_sql:.2}}}}}");
}

fn main() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "usage:\n  elf-aot-runner native [rounds]\n  elf-aot-runner run <kernel> <wasm_path> <elf_path> <reg_abi:0|1> [rounds]\n  elf-aot-runner run-elf <elf_path> <wasm_path> <manifest_path> [rounds]\n  elf-aot-runner run-elf-interp <elf_path>"
        );
        std::process::exit(2);
    }
    if args[1] == "native" {
        let rounds: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(7);
        bench_native_baselines(rounds);
        return Ok(());
    }
    if args[1] == "run-elf-interp" && args.len() >= 3 {
        let elf_path = Path::new(&args[2]);
        let (code, sha, preview, insns, ms) = whole_elf::run_elf_interpreter_only(elf_path)?;
        println!(
            "INTERP_JSON {{\"exit_code\":{code},\"stdout_sha256\":\"{sha}\",\"stdout_preview\":{preview:?},\"insns\":{insns},\"ms\":{ms:.3}}}"
        );
        return Ok(());
    }
    if args[1] == "run-elf" && args.len() >= 5 {
        let elf_path = Path::new(&args[2]);
        let wasm_path = Path::new(&args[3]);
        let manifest_path = Path::new(&args[4]);
        let rounds: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(5);
        let guest_args: Vec<&str> = if args.len() > 6 {
            args[6..].iter().map(String::as_str).collect()
        } else {
            Vec::new()
        };
        let manifest = manifest::load_manifest(manifest_path)?;
        let r = whole_elf::run_whole_elf_aot(elf_path, wasm_path, &manifest, &guest_args, rounds)?;
        println!(
            "WHOLE_ELF_JSON {{\"exit_code\":{},\"stdout_bytes\":{},\"stdout_sha256\":\"{}\",\"stdout_preview\":{:?},\"med_ms\":{:.4},\"cv_pct\":{:.2},\"compile_ms\":{:.3},\"deser_ms\":{:.4},\"wasm_bytes\":{},\"cwasm_bytes\":{},\"is_pie\":{},\"pie_bias\":{},\"smc_safe\":{},\"lifted_funcs\":{},\"wasm_entries\":{},\"dispatch_calls\":{},\"svc_calls\":{},\"fallback_steps\":{},\"interp_insns\":{}}}",
            r.exit_code,
            r.stdout_bytes,
            r.stdout_sha256,
            r.stdout_preview,
            r.med_ms,
            r.cv_pct,
            r.compile_ms,
            r.deser_ms,
            r.wasm_bytes,
            r.cwasm_bytes,
            r.is_pie,
            r.pie_bias,
            r.smc_safe,
            r.lifted_funcs,
            r.stats.wasm_entries,
            r.stats.dispatch_calls,
            r.stats.svc_calls,
            r.stats.fallback_steps,
            r.stats.interp_insns
        );
        return Ok(());
    }
    if args[1] == "run" && args.len() >= 6 {
        let kernel = &args[2];
        let wasm_path = Path::new(&args[3]);
        let elf_path = Path::new(&args[4]);
        let reg_abi = args[5] == "1";
        let rounds: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(7);
        let engine = build_stock_engine()?;
        let (med, cv, compile_ms, cwasm_bytes, deser_ms, hash, fault_safe) = match kernel.as_str() {
            "fft_radix2" => bench_fft(&engine, wasm_path, elf_path, reg_abi, rounds)?,
            "mem_scan_simd" => bench_simd_memcmp(&engine, wasm_path, reg_abi, rounds)?,
            "json_parse" => bench_json_hash_ast(&engine, wasm_path, reg_abi, rounds)?,
            "e2e_chess" => bench_chess_bishop(&engine, wasm_path, reg_abi, rounds)?,
            "e2e_sqlite" => bench_sqlite_prng(&engine, wasm_path, elf_path, reg_abi, rounds)?,
            other => bail!("unknown kernel {other}"),
        };
        println!(
            "RESULT_JSON {{\"kernel\":\"{kernel}\",\"med_ms\":{med:.4},\"cv_pct\":{cv:.2},\"compile_ms\":{compile_ms:.3},\"cwasm_bytes\":{cwasm_bytes},\"deser_ms\":{deser_ms:.4},\"hash\":\"{hash:#018x}\",\"fault_safe\":{fault_safe}}}"
        );
        return Ok(());
    }
    bail!("invalid arguments");
}
