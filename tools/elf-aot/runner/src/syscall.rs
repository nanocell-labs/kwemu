// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! Linux AArch64 user-mode syscall shim + guest address-space manager
//! (mirrors `kwemu/src/emu/harness.zig` for 100% bit-exact guest parity).

use std::time::{SystemTime, UNIX_EPOCH};

pub const PAGE_SIZE: u64 = 4096;
pub const HW_PERM_BASE: usize = 0x10000;

// kw_regs layout (matching include/kw_emu.h ABI 9 and wasm_emit.mjs)
pub const KW_REGS_X_OFF: usize = 0; // 31 * 8 = 248 bytes
pub const KW_REGS_SP_OFF: usize = 248;
pub const KW_REGS_PC_OFF: usize = 256;
pub const KW_REGS_NZCV_OFF: usize = 264; // u32 (bits 31..28 = N,Z,C,V)
pub const KW_REGS_FPCR_OFF: usize = 268; // u32
pub const KW_REGS_FPSR_OFF: usize = 272; // u32
pub const KW_REGS_TPIDR_OFF: usize = 280; // u64
pub const KW_REGS_V_OFF: usize = 288; // 32 * 16 = 512 bytes

// Linux errno constants
const ENOENT: u64 = 2;
const EBADF: u64 = 9;
const ENOMEM: u64 = 12;
const EFAULT: u64 = 14;
const EINVAL: u64 = 22;
const ENOTTY: u64 = 25;
const ESPIPE: u64 = 29;
const ENOSYS: u64 = 38;

#[inline]
fn neg_err(e: u64) -> u64 {
    0u64.wrapping_sub(e)
}

#[inline]
pub fn page_up(v: u64) -> u64 {
    (v + PAGE_SIZE - 1) & !(PAGE_SIZE - 1)
}

#[inline]
pub fn prot_to_hw_perm(prot: u64) -> u8 {
    let mut p = 0u8;
    if (prot & 1) != 0 {
        p |= 1; // R
    }
    if (prot & 2) != 0 {
        p |= 3; // W implies R
    }
    if (prot & 4) != 0 {
        p |= 1; // X implies readable in guest_va
    }
    p
}

pub fn mark_perm(mem0: &mut [u8], va_start: u64, len: u64, perm: u8) {
    if len == 0 {
        return;
    }
    let p0 = (va_start >> 12) as usize;
    let p1 = ((va_start.saturating_add(len - 1)) >> 12) as usize;
    let max_pages = (mem0.len().saturating_sub(HW_PERM_BASE)).min((1 << 20) + 2);
    for p in p0..=p1 {
        if p < max_pages {
            mem0[HW_PERM_BASE + p] = perm;
        }
    }
}

pub fn merge_perm(mem0: &mut [u8], va_start: u64, len: u64, perm: u8) {
    if len == 0 {
        return;
    }
    let p0 = (va_start >> 12) as usize;
    let p1 = ((va_start.saturating_add(len - 1)) >> 12) as usize;
    let max_pages = (mem0.len().saturating_sub(HW_PERM_BASE)).min((1 << 20) + 2);
    for p in p0..=p1 {
        if p < max_pages {
            mem0[HW_PERM_BASE + p] |= perm;
        }
    }
}

#[inline]
pub fn reg_get_x(mem0: &[u8], regs_ptr: usize, idx: usize) -> u64 {
    if idx == 31 {
        return 0;
    }
    let o = regs_ptr + KW_REGS_X_OFF + idx * 8;
    u64::from_le_bytes(mem0[o..o + 8].try_into().unwrap())
}

#[inline]
pub fn reg_set_x(mem0: &mut [u8], regs_ptr: usize, idx: usize, val: u64) {
    if idx == 31 {
        return;
    }
    let o = regs_ptr + KW_REGS_X_OFF + idx * 8;
    mem0[o..o + 8].copy_from_slice(&val.to_le_bytes());
}

#[inline]
pub fn reg_get_sp(mem0: &[u8], regs_ptr: usize) -> u64 {
    let o = regs_ptr + KW_REGS_SP_OFF;
    u64::from_le_bytes(mem0[o..o + 8].try_into().unwrap())
}

#[inline]
pub fn reg_set_sp(mem0: &mut [u8], regs_ptr: usize, val: u64) {
    let o = regs_ptr + KW_REGS_SP_OFF;
    mem0[o..o + 8].copy_from_slice(&val.to_le_bytes());
}

#[inline]
pub fn reg_get_pc(mem0: &[u8], regs_ptr: usize) -> u64 {
    let o = regs_ptr + KW_REGS_PC_OFF;
    u64::from_le_bytes(mem0[o..o + 8].try_into().unwrap())
}

#[inline]
pub fn reg_set_pc(mem0: &mut [u8], regs_ptr: usize, val: u64) {
    let o = regs_ptr + KW_REGS_PC_OFF;
    mem0[o..o + 8].copy_from_slice(&val.to_le_bytes());
}

#[inline]
pub fn reg_get_nzcv(mem0: &[u8], regs_ptr: usize) -> u32 {
    let o = regs_ptr + KW_REGS_NZCV_OFF;
    u32::from_le_bytes(mem0[o..o + 4].try_into().unwrap())
}

#[inline]
pub fn reg_set_nzcv(mem0: &mut [u8], regs_ptr: usize, val: u32) {
    let o = regs_ptr + KW_REGS_NZCV_OFF;
    mem0[o..o + 4].copy_from_slice(&(val & 0xf000_0000).to_le_bytes());
}

#[inline]
pub fn reg_get_fpcr(mem0: &[u8], regs_ptr: usize) -> u32 {
    let o = regs_ptr + KW_REGS_FPCR_OFF;
    u32::from_le_bytes(mem0[o..o + 4].try_into().unwrap())
}

#[inline]
pub fn reg_set_fpcr(mem0: &mut [u8], regs_ptr: usize, val: u32) {
    let o = regs_ptr + KW_REGS_FPCR_OFF;
    mem0[o..o + 4].copy_from_slice(&val.to_le_bytes());
}

#[inline]
pub fn reg_get_fpsr(mem0: &[u8], regs_ptr: usize) -> u32 {
    let o = regs_ptr + KW_REGS_FPSR_OFF;
    u32::from_le_bytes(mem0[o..o + 4].try_into().unwrap())
}

#[inline]
pub fn reg_set_fpsr(mem0: &mut [u8], regs_ptr: usize, val: u32) {
    let o = regs_ptr + KW_REGS_FPSR_OFF;
    mem0[o..o + 4].copy_from_slice(&val.to_le_bytes());
}

#[inline]
pub fn reg_get_tpidr(mem0: &[u8], regs_ptr: usize) -> u64 {
    let o = regs_ptr + KW_REGS_TPIDR_OFF;
    u64::from_le_bytes(mem0[o..o + 8].try_into().unwrap())
}

#[inline]
pub fn reg_set_tpidr(mem0: &mut [u8], regs_ptr: usize, val: u64) {
    let o = regs_ptr + KW_REGS_TPIDR_OFF;
    mem0[o..o + 8].copy_from_slice(&val.to_le_bytes());
}

#[inline]
pub fn reg_get_v(mem0: &[u8], regs_ptr: usize, idx: usize) -> u128 {
    let o = regs_ptr + KW_REGS_V_OFF + idx * 16;
    u128::from_le_bytes(mem0[o..o + 16].try_into().unwrap())
}

#[inline]
pub fn reg_set_v(mem0: &mut [u8], regs_ptr: usize, idx: usize, val: u128) {
    let o = regs_ptr + KW_REGS_V_OFF + idx * 16;
    mem0[o..o + 16].copy_from_slice(&val.to_le_bytes());
}

pub struct SyscallState {
    pub brk_start: u64,
    pub brk: u64,
    pub mmap_top: u64,
    pub exit_code: Option<i32>,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub rng: u64,
    pub syscall_count: u64,
    pub fake_clock_ns: u64,
    pub ro_text_ranges: Vec<(u64, u64)>,
    pub smc_invalidated: bool,
    pub perm_updates: Vec<(u64, u64, u8)>,
}

impl SyscallState {
    pub fn new(brk_start: u64, mmap_top: u64) -> Self {
        Self {
            brk_start,
            brk: brk_start,
            mmap_top,
            exit_code: None,
            stdout: Vec::new(),
            stderr: Vec::new(),
            rng: 0x9e37_79b9_7f4a_7c15,
            syscall_count: 0,
            fake_clock_ns: 1_000_000_000,
            ro_text_ranges: Vec::new(),
            smc_invalidated: false,
            perm_updates: Vec::new(),
        }
    }

    pub fn flush_perm_updates(&mut self, mem0: &mut [u8]) {
        for (va, len, perm) in self.perm_updates.drain(..) {
            mark_perm(mem0, va, len, perm);
        }
    }

    pub fn next_random(&mut self) -> u64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        self.rng
    }

    /// Handle a Linux AArch64 `SVC #0` syscall using `kw_regs` in `mem0` and guest memory `mem1`.
    /// Returns `true` if the guest process exited (via `exit`/`exit_group`/fatal signal).
    pub fn handle_syscall(&mut self, mem0: &mut [u8], mem1: &mut [u8], regs_ptr: usize) -> bool {
        self.syscall_count += 1;
        let nr = reg_get_x(mem0, regs_ptr, 8);
        let a = [
            reg_get_x(mem0, regs_ptr, 0),
            reg_get_x(mem0, regs_ptr, 1),
            reg_get_x(mem0, regs_ptr, 2),
            reg_get_x(mem0, regs_ptr, 3),
            reg_get_x(mem0, regs_ptr, 4),
            reg_get_x(mem0, regs_ptr, 5),
        ];

        let ret: u64 = match nr {
            17 => {
                // getcwd
                let buf = a[0] as usize;
                let sz = a[1] as usize;
                if sz >= 2 && buf + 2 <= mem1.len() {
                    mem1[buf] = b'/';
                    mem1[buf + 1] = 0;
                    2
                } else {
                    neg_err(EINVAL)
                }
            }
            23 | 24 => neg_err(ENOSYS), // dup, dup3
            25 => 0,                    // fcntl
            29 => neg_err(ENOTTY),      // ioctl
            48 | 56 | 78 => neg_err(ENOENT), // faccessat, openat, readlinkat
            57 => 0,                    // close
            62 => neg_err(ESPIPE),      // lseek
            63 => 0,                    // read -> EOF
            64 => self.sys_write(mem1, a[0], a[1], a[2]),
            66 => {
                // writev
                let mut total = 0u64;
                let mut err = None;
                for i in 0..a[2] {
                    let iov = a[1].wrapping_add(i * 16) as usize;
                    if iov + 16 > mem1.len() {
                        err = Some(neg_err(EFAULT));
                        break;
                    }
                    let base = u64::from_le_bytes(mem1[iov..iov + 8].try_into().unwrap());
                    let len = u64::from_le_bytes(mem1[iov + 8..iov + 16].try_into().unwrap());
                    let r = self.sys_write(mem1, a[0], base, len);
                    if (r as i64) < 0 {
                        err = Some(r);
                        break;
                    }
                    total = total.wrapping_add(r);
                }
                err.unwrap_or(total)
            }
            79 | 80 | 291 => neg_err(ENOSYS), // newfstatat, fstat, statx
            93 | 94 => {
                // exit, exit_group
                self.exit_code = Some((a[0] & 0xff) as i32);
                return true;
            }
            96 => 1,        // set_tid_address
            98 => 0,        // futex
            99 => 0,        // set_robust_list
            101 | 124 => 0, // nanosleep, sched_yield
            113 => {
                // clock_gettime
                let tp = a[1] as usize;
                let ns = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or_else(|_| {
                        self.fake_clock_ns += 1000;
                        self.fake_clock_ns
                    });
                if tp + 16 <= mem1.len() {
                    mem1[tp..tp + 8].copy_from_slice(&(ns / 1_000_000_000).to_le_bytes());
                    mem1[tp + 8..tp + 16].copy_from_slice(&(ns % 1_000_000_000).to_le_bytes());
                    0
                } else {
                    neg_err(EFAULT)
                }
            }
            129..=131 => {
                // kill, tkill, tgkill
                let sig = if nr == 131 { a[2] } else { a[1] };
                self.exit_code = Some(128 + ((sig & 0x7f) as i32));
                return true;
            }
            132 | 134 | 135 => 0, // sigaltstack, rt_sigaction, rt_sigprocmask
            160 => {
                // uname
                let dst = a[0] as usize;
                if dst + 6 * 65 <= mem1.len() {
                    mem1[dst..dst + 6 * 65].fill(0);
                    let fields = ["Linux", "kwemu-aot", "7.4.0", "#1", "aarch64", ""];
                    for (i, s) in fields.iter().enumerate() {
                        mem1[dst + i * 65..dst + i * 65 + s.len()].copy_from_slice(s.as_bytes());
                    }
                    0
                } else {
                    neg_err(EFAULT)
                }
            }
            172 | 178 => 1,        // getpid, gettid
            173..=177 => 0,        // getppid, get[e]uid, get[e]gid
            214 => self.sys_brk(mem1, a[0]),
            215 => {
                // munmap
                if (a[0] & (PAGE_SIZE - 1)) != 0 {
                    neg_err(EINVAL)
                } else {
                    let len = page_up(a[1]);
                    self.check_smc_overlap(a[0], len);
                    self.perm_updates.push((a[0], len, 0));
                    0
                }
            }
            216 => neg_err(ENOMEM), // mremap
            222 => self.sys_mmap(mem1, a[0], a[1], a[2], a[3], a[4]),
            226 => {
                // mprotect
                let len = page_up(a[1]);
                if (a[2] & 2) != 0 {
                    self.check_smc_overlap(a[0], len);
                }
                self.perm_updates.push((a[0], len, prot_to_hw_perm(a[2])));
                0
            }
            233 => 0,               // madvise
            163 | 261 | 293 => neg_err(ENOSYS), // getrlimit, prlimit64, rseq
            278 => {
                // getrandom
                let dst = a[0] as usize;
                let len = a[1] as usize;
                if dst + len <= mem1.len() {
                    for i in 0..len {
                        mem1[dst + i] = self.next_random() as u8;
                    }
                    a[1]
                } else {
                    neg_err(EFAULT)
                }
            }
            _ => neg_err(ENOSYS),
        };

        reg_set_x(mem0, regs_ptr, 0, ret);
        false
    }

    fn check_smc_overlap(&mut self, start: u64, len: u64) {
        let end = start.saturating_add(len);
        for &(r_start, r_end) in &self.ro_text_ranges {
            if start < r_end && end > r_start {
                self.smc_invalidated = true;
                break;
            }
        }
    }

    fn sys_write(&mut self, mem1: &[u8], fd: u64, buf: u64, len: u64) -> u64 {
        if fd != 1 && fd != 2 {
            return neg_err(EBADF);
        }
        let b = buf as usize;
        let l = len as usize;
        if b.checked_add(l).is_none_or(|e| e > mem1.len()) {
            return neg_err(EFAULT);
        }
        if fd == 1 {
            self.stdout.extend_from_slice(&mem1[b..b + l]);
        } else {
            self.stderr.extend_from_slice(&mem1[b..b + l]);
        }
        len
    }

    fn sys_brk(&mut self, mem1: &mut [u8], want: u64) -> u64 {
        if want < self.brk_start {
            return self.brk;
        }
        let old_end = page_up(self.brk);
        let new_end = page_up(want);
        if new_end as usize > mem1.len() || new_end >= self.mmap_top {
            return self.brk;
        }
        if new_end > old_end {
            mem1[old_end as usize..new_end as usize].fill(0);
            self.perm_updates.push((old_end, new_end - old_end, 3));
        } else if new_end < old_end {
            self.perm_updates.push((new_end, old_end - new_end, 0));
        }
        self.brk = want;
        self.brk
    }

    fn sys_mmap(
        &mut self,
        mem1: &mut [u8],
        addr: u64,
        len0: u64,
        prot: u64,
        flags: u64,
        fd: u64,
    ) -> u64 {
        const MAP_FIXED: u64 = 0x10;
        const MAP_ANONYMOUS: u64 = 0x20;
        if (flags & MAP_ANONYMOUS) == 0 || (fd as i64) != -1 {
            return neg_err(ENOSYS);
        }
        if len0 == 0 {
            return neg_err(EINVAL);
        }
        let len = page_up(len0);
        let va = if (flags & MAP_FIXED) != 0 {
            if (addr & (PAGE_SIZE - 1)) != 0 {
                return neg_err(EINVAL);
            }
            self.check_smc_overlap(addr, len);
            addr
        } else {
            if self.mmap_top < len || self.mmap_top - len <= page_up(self.brk) {
                return neg_err(ENOMEM);
            }
            self.mmap_top -= len;
            self.mmap_top
        };
        let end = (va as usize).saturating_add(len as usize);
        if end > mem1.len() {
            return neg_err(ENOMEM);
        }
        mem1[va as usize..end].fill(0);
        self.perm_updates.push((va, len, prot_to_hw_perm(prot)));
        va
    }
}
