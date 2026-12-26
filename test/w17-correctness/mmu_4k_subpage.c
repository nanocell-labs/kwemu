// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 nanocell-labs
//
// Wave 17 Correctness Guest 1: 4 KiB Mixed-Superpage & Guard-Page Precision.
// Exercises alternating 4 KiB sub-pages (RW | RO | PROT_NONE | RW) inside a
// single 16 KiB Apple Silicon / 64 KiB Windows host page, boundary-straddling
// unaligned 8B/16B loads/stores (LDR/STR/LDP/STP/LDR q/STR q), hot-loop
// mprotect transitions, SA_SIGINFO si_addr + architectural register checks
// (x19..x28, sp, nzcv), and valid sibling sub-page reads/writes.

#define _GNU_SOURCE
#include <errno.h>
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>

#define PAGE 4096UL
#define REGION_PAGES 16UL
#define REGION_BYTES (REGION_PAGES * PAGE)

static sigjmp_buf g_jmp;
static volatile int g_caught_sig = 0;
static volatile uintptr_t g_caught_addr = 0;
static volatile uint64_t g_caught_regs[10];
static volatile uint64_t g_caught_sp = 0;
static volatile uint64_t g_caught_nzcv = 0;

static void write_str(const char *s) {
    size_t n = strlen(s);
    while (n > 0) {
        ssize_t r = write(1, s, n);
        if (r <= 0) break;
        s += (size_t)r;
        n -= (size_t)r;
    }
}

static void segv_handler(int sig, siginfo_t *si, void *uctx) {
    ucontext_t *uc = (ucontext_t *)uctx;
    g_caught_sig = sig;
    g_caught_addr = (uintptr_t)si->si_addr;
    for (int i = 0; i < 10; i++) {
        g_caught_regs[i] = (uint64_t)uc->uc_mcontext.regs[19 + i];
    }
    g_caught_sp = (uint64_t)uc->uc_mcontext.sp;
    g_caught_nzcv = (uint64_t)uc->uc_mcontext.pstate & 0xf0000000ULL;
    siglongjmp(g_jmp, 1);
}

static void install_sigsegv(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = segv_handler;
    sa.sa_flags = SA_SIGINFO;
    sigemptyset(&sa.sa_mask);
    (void)sigaction(SIGSEGV, &sa, NULL);
}

static uint64_t fnv64(uint64_t h, uint64_t v) {
    h ^= v;
    return h * 0x100000001b3ULL;
}

// Sentinel values loaded into x19..x28 before triggering an intentional fault
// (and checked in both SA_SIGINFO handler and valid-access wrapper).
static const uint64_t SENTINEL[10] = {
    0x19190001deadbeefULL, 0x20200002cafebabeULL,
    0x2121000301234567ULL, 0x2222000489abcdefULL,
    0x23230005fedcba98ULL, 0x2424000676543210ULL,
    0x25250007a5a55a5aULL, 0x262600083c3cc3c3ULL,
    0x272700090f0ff0f0ULL, 0x2828000a55aa00ffULL,
};

// Trigger a specific memory operation while x19..x28 hold SENTINEL[0..9]
// and NZCV = 0xA0000000 (N=1, Z=0, C=1, V=0).
__attribute__((noinline))
static uint64_t trigger_fault_op(void *addr, int op, const uint64_t *sent, uint64_t *out_sp) {
    uint64_t res = 0;
    uint64_t sp_before = 0;
    __asm__ volatile(
        "stp x19, x20, [sp, #-96]!\n\t"
        "stp x21, x22, [sp, #16]\n\t"
        "stp x23, x24, [sp, #32]\n\t"
        "stp x25, x26, [sp, #48]\n\t"
        "stp x27, x28, [sp, #64]\n\t"
        "ldp x19, x20, [%[sent], #0]\n\t"
        "ldp x21, x22, [%[sent], #16]\n\t"
        "ldp x23, x24, [%[sent], #32]\n\t"
        "ldp x25, x26, [%[sent], #48]\n\t"
        "ldp x27, x28, [%[sent], #64]\n\t"
        "mov x9, sp\n\t"
        "str x9, [%[out_sp]]\n\t"
        "mov x10, #0xa0000000\n\t"
        "msr nzcv, x10\n\t"
        "cmp %w[op], #0\n\t"
        "b.ne 1f\n\t"
        "msr nzcv, x10\n\t"
        "ldr %[res], [%[addr]]\n\t"          // op 0: 8B load (read_none / straddle_none_u64)
        "b 9f\n\t"
        "1: cmp %w[op], #1\n\t"
        "b.ne 2f\n\t"
        "msr nzcv, x10\n\t"
        "str x19, [%[addr]]\n\t"             // op 1: 8B store (write_ro / write_none / straddle_ro_u64)
        "b 9f\n\t"
        "2: cmp %w[op], #2\n\t"
        "b.ne 3f\n\t"
        "msr nzcv, x10\n\t"
        "ldp x11, x12, [%[addr]]\n\t"        // op 2: 16B LDP straddle
        "eor %[res], x11, x12\n\t"
        "b 9f\n\t"
        "3: cmp %w[op], #3\n\t"
        "b.ne 4f\n\t"
        "msr nzcv, x10\n\t"
        "ldr q0, [%[addr]]\n\t"              // op 3: 16B LDR q straddle
        "umov %[res], v0.d[0]\n\t"
        "b 9f\n\t"
        "4: cmp %w[op], #4\n\t"
        "b.ne 5f\n\t"
        "msr nzcv, x10\n\t"
        "stp x19, x20, [%[addr]]\n\t"        // op 4: 16B STP straddle
        "b 9f\n\t"
        "5:\n\t"
        "fmov d0, x19\n\t"
        "ins v0.d[1], x20\n\t"
        "msr nzcv, x10\n\t"
        "str q0, [%[addr]]\n\t"              // op 5: 16B STR q straddle
        "9:\n\t"
        "ldp x27, x28, [sp, #64]\n\t"
        "ldp x25, x26, [sp, #48]\n\t"
        "ldp x23, x24, [sp, #32]\n\t"
        "ldp x21, x22, [sp, #16]\n\t"
        "ldp x19, x20, [sp], #96\n\t"
        : [res] "=&r"(res)
        : [addr] "r"(addr), [op] "r"(op), [sent] "r"(sent), [out_sp] "r"(&sp_before)
        : "x9", "x10", "x11", "x12", "v0", "cc", "memory");
    if (out_sp) *out_sp = sp_before;
    return res;
}

__attribute__((noinline))
static uint64_t hot_store_loop(volatile uint64_t *p, int n, uint64_t seed) {
    uint64_t acc = seed;
    for (int i = 0; i < n; i++) {
        acc = acc * 6364136223846793005ULL + 1442695040888963407ULL;
        p[i & 63] = acc;
    }
    return acc;
}

__attribute__((noinline))
static uint64_t hot_load_loop(const volatile uint64_t *p, int n) {
    uint64_t acc = 0xcbf29ce484222325ULL;
    for (int i = 0; i < n; i++) {
        acc = fnv64(acc, p[i & 63]);
    }
    return acc;
}

// Setup 64 KiB region with alternating 4 KiB sub-pages inside 16 KiB / 64 KiB host pages:
//   Superpage 0 (0..16 KiB):  [0]=RW, [1]=RO, [2]=PROT_NONE, [3]=RW
//   Superpage 1 (16..32 KiB): [4]=RO, [5]=RW, [6]=PROT_NONE, [7]=RW
//   Superpage 2 (32..48 KiB): [8]=RW, [9]=PROT_NONE, [10]=RO, [11]=RW
//   Superpage 3 (48..64 KiB): [12]=PROT_NONE, [13]=RW, [14]=RO, [15]=RW
static uint8_t *setup_mixed_region(void) {
    uint8_t *base = (uint8_t *)mmap(NULL, REGION_BYTES, PROT_READ | PROT_WRITE,
                                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (base == MAP_FAILED) {
        write_str("FAIL mmap\n");
        _exit(2);
    }
    // Populate every 4 KiB page while RW so pages are backed & contain unique tags.
    for (size_t p = 0; p < REGION_PAGES; p++) {
        uint64_t *words = (uint64_t *)(base + p * PAGE);
        for (size_t i = 0; i < PAGE / 8; i++) {
            words[i] = ((uint64_t)(p + 1) << 56) ^ ((uint64_t)i * 0x9e3779b97f4a7c15ULL) ^ 0x55aa1234ULL;
        }
    }
    static const int prots[REGION_PAGES] = {
        PROT_READ | PROT_WRITE, PROT_READ, PROT_NONE, PROT_READ | PROT_WRITE,
        PROT_READ, PROT_READ | PROT_WRITE, PROT_NONE, PROT_READ | PROT_WRITE,
        PROT_READ | PROT_WRITE, PROT_NONE, PROT_READ, PROT_READ | PROT_WRITE,
        PROT_NONE, PROT_READ | PROT_WRITE, PROT_READ, PROT_READ | PROT_WRITE,
    };
    for (size_t p = 0; p < REGION_PAGES; p++) {
        if (mprotect(base + p * PAGE, PAGE, prots[p]) != 0) {
            write_str("FAIL mprotect\n");
            _exit(3);
        }
    }
    return base;
}

static int run_valid_suite(uint8_t *base) {
    uint64_t h = 0xcbf29ce484222325ULL;
    // 1. Read & write valid RW sibling sub-pages + read RO sibling sub-pages
    //    inside the exact same 16 KiB / 64 KiB host pages as PROT_NONE!
    static const size_t rw_pages[] = {0, 3, 5, 7, 8, 11, 13, 15};
    static const size_t ro_pages[] = {1, 4, 10, 14};

    for (size_t i = 0; i < sizeof(ro_pages) / sizeof(ro_pages[0]); i++) {
        const volatile uint64_t *p = (const volatile uint64_t *)(base + ro_pages[i] * PAGE);
        h = fnv64(h, hot_load_loop(p, 512));
        // Boundary reads right at the start and last 8 bytes of the RO sub-page
        h = fnv64(h, p[0]);
        h = fnv64(h, p[(PAGE / 8) - 1]);
    }
    for (size_t i = 0; i < sizeof(rw_pages) / sizeof(rw_pages[0]); i++) {
        volatile uint64_t *p = (volatile uint64_t *)(base + rw_pages[i] * PAGE);
        h = fnv64(h, hot_store_loop(p, 512, 0x12345678ULL + i));
        h = fnv64(h, hot_load_loop(p, 512));
        // Unaligned 8B & 16B loads/stores completely inside valid RW page
        uint8_t *u = base + rw_pages[i] * PAGE + 4077;
        uint64_t v = 0xfeedface00000000ULL | i;
        memcpy(u, &v, 8);
        uint64_t r = 0;
        memcpy(&r, u, 8);
        h = fnv64(h, r);
    }

    // 2. Valid 4 KiB boundary straddle between two valid pages: page 0 (RW) -> page 1 (RO) READ!
    uint64_t sp_dummy = 0;
    h = fnv64(h, trigger_fault_op(base + PAGE - 4, 0, SENTINEL, &sp_dummy));  // LDR x across RW->RO
    h = fnv64(h, trigger_fault_op(base + PAGE - 8, 2, SENTINEL, &sp_dummy));  // LDP x,x across RW->RO
    h = fnv64(h, trigger_fault_op(base + PAGE - 8, 3, SENTINEL, &sp_dummy));  // LDR q across RW->RO

    // 3. Valid mprotect transitions: page 0 RW -> RO (read ok) -> RW (write ok),
    //    page 2 PROT_NONE -> RW (original data intact!) -> PROT_NONE.
    if (mprotect(base + 0 * PAGE, PAGE, PROT_READ) != 0) return 10;
    h = fnv64(h, hot_load_loop((const volatile uint64_t *)(base + 0 * PAGE), 512));
    if (mprotect(base + 0 * PAGE, PAGE, PROT_READ | PROT_WRITE) != 0) return 11;
    h = fnv64(h, hot_store_loop((volatile uint64_t *)(base + 0 * PAGE), 512, 0x99887766ULL));

    if (mprotect(base + 2 * PAGE, PAGE, PROT_READ | PROT_WRITE) != 0) return 12;
    h = fnv64(h, hot_load_loop((const volatile uint64_t *)(base + 2 * PAGE), 128));
    if (mprotect(base + 2 * PAGE, PAGE, PROT_NONE) != 0) return 13;

    // 4. Verify RO page 1 was untouched by all neighboring writes on page 0 & page 3.
    const uint64_t *p1 = (const uint64_t *)(base + 1 * PAGE);
    for (size_t i = 0; i < PAGE / 8; i++) {
        uint64_t want = ((uint64_t)2 << 56) ^ ((uint64_t)i * 0x9e3779b97f4a7c15ULL) ^ 0x55aa1234ULL;
        if (p1[i] != want) {
            printf("FAIL ro_corrupt idx=%zu got=%016llx want=%016llx\n",
                   i, (unsigned long long)p1[i], (unsigned long long)want);
            return 14;
        }
    }

    printf("PASS mmu_4k_subpage valid hash=%016llx\n", (unsigned long long)h);
    return 0;
}

static int run_one_fault(uint8_t *base, const char *mode) {
    void *addr = NULL;
    int op = 0;
    uintptr_t expect_page_lo = 0;
    uintptr_t expect_page_hi = 0;
    int expect_write = 0;

    if (strcmp(mode, "read_none") == 0) {
        addr = base + 2 * PAGE + 0x120;
        op = 0;
        expect_page_lo = (uintptr_t)addr;
        expect_page_hi = (uintptr_t)addr;
        expect_write = 0;
    } else if (strcmp(mode, "write_ro") == 0) {
        addr = base + 1 * PAGE + 0x80;
        op = 1;
        expect_page_lo = (uintptr_t)addr;
        expect_page_hi = (uintptr_t)addr;
        expect_write = 1;
    } else if (strcmp(mode, "straddle_none_u64") == 0) {
        // Starts at end of RW page 5, crosses into PROT_NONE page 6.
        addr = base + 6 * PAGE - 4;
        op = 0;
        expect_page_lo = (uintptr_t)addr;
        expect_page_hi = (uintptr_t)addr + 7;
        expect_write = 0;
    } else if (strcmp(mode, "straddle_none_ldp") == 0) {
        // 16B LDP straddling RW page 5 -> PROT_NONE page 6.
        addr = base + 6 * PAGE - 8;
        op = 2;
        expect_page_lo = (uintptr_t)addr;
        expect_page_hi = (uintptr_t)addr + 15;
        expect_write = 0;
    } else if (strcmp(mode, "straddle_none_ldrq") == 0) {
        // 16B LDR q straddling RW page 5 -> PROT_NONE page 6.
        addr = base + 6 * PAGE - 8;
        op = 3;
        expect_page_lo = (uintptr_t)addr;
        expect_page_hi = (uintptr_t)addr + 15;
        expect_write = 0;
    } else if (strcmp(mode, "straddle_ro_u64") == 0) {
        // 8B STR straddling RW page 0 -> RO page 1 (same 16 KiB host page!).
        addr = base + 1 * PAGE - 4;
        op = 1;
        expect_page_lo = (uintptr_t)addr;
        expect_page_hi = (uintptr_t)addr + 7;
        expect_write = 1;
    } else if (strcmp(mode, "straddle_ro_stp") == 0) {
        // 16B STP straddling RW page 0 -> RO page 1.
        addr = base + 1 * PAGE - 8;
        op = 4;
        expect_page_lo = (uintptr_t)addr;
        expect_page_hi = (uintptr_t)addr + 15;
        expect_write = 1;
    } else if (strcmp(mode, "straddle_ro_strq") == 0) {
        // 16B STR q straddling RW page 0 -> RO page 1.
        addr = base + 1 * PAGE - 8;
        op = 5;
        expect_page_lo = (uintptr_t)addr;
        expect_page_hi = (uintptr_t)addr + 15;
        expect_write = 1;
    } else if (strcmp(mode, "hot_ro") == 0) {
        // Warm up JIT store loop on RW page 0, then mprotect -> RO and re-enter!
        volatile uint64_t *p0 = (volatile uint64_t *)(base + 0 * PAGE);
        (void)hot_store_loop(p0, 5000, 0x1111ULL);
        if (mprotect(base + 0 * PAGE, PAGE, PROT_READ) != 0) _exit(4);
        char msg[160];
        snprintf(msg, sizeof(msg), "EXPECT_FAULT mode=%s lo=0x%llx hi=0x%llx write=1\n",
                 mode, (unsigned long long)(uintptr_t)p0, (unsigned long long)(uintptr_t)p0);
        write_str(msg);
        if (sigsetjmp(g_jmp, 1) == 0) {
            (void)hot_store_loop(p0, 64, 0x2222ULL);
            write_str("SILENT_SUCCESS_BUG\n");
            return 99;
        }
        printf("CAUGHT_SIGSEGV mode=%s sig=%d addr=0x%llx\n",
               mode, g_caught_sig, (unsigned long long)g_caught_addr);
        return (g_caught_addr == (uintptr_t)p0) ? 0 : 98;
    } else if (strcmp(mode, "hot_none") == 0) {
        // Warm up JIT load loop on RW page 0, then mprotect -> PROT_NONE and re-enter!
        volatile uint64_t *p0 = (volatile uint64_t *)(base + 0 * PAGE);
        (void)hot_load_loop(p0, 5000);
        if (mprotect(base + 0 * PAGE, PAGE, PROT_NONE) != 0) _exit(5);
        char msg[160];
        snprintf(msg, sizeof(msg), "EXPECT_FAULT mode=%s lo=0x%llx hi=0x%llx write=0\n",
                 mode, (unsigned long long)(uintptr_t)p0, (unsigned long long)(uintptr_t)p0);
        write_str(msg);
        if (sigsetjmp(g_jmp, 1) == 0) {
            (void)hot_load_loop(p0, 64);
            write_str("SILENT_SUCCESS_BUG\n");
            return 99;
        }
        printf("CAUGHT_SIGSEGV mode=%s sig=%d addr=0x%llx\n",
               mode, g_caught_sig, (unsigned long long)g_caught_addr);
        return (g_caught_addr == (uintptr_t)p0) ? 0 : 98;
    } else {
        write_str("UNKNOWN_MODE\n");
        return 6;
    }

    char msg[160];
    snprintf(msg, sizeof(msg), "EXPECT_FAULT mode=%s lo=0x%llx hi=0x%llx write=%d\n",
             mode, (unsigned long long)expect_page_lo, (unsigned long long)expect_page_hi, expect_write);
    write_str(msg);

    uint64_t sp_before = 0;
    if (sigsetjmp(g_jmp, 1) == 0) {
        volatile uint64_t sink = trigger_fault_op(addr, op, SENTINEL, &sp_before);
        (void)sink;
        write_str("SILENT_SUCCESS_BUG\n");
        return 99;
    }

    // Reached under real Linux kernel SIGSEGV delivery: verify si_addr & registers!
    if (g_caught_addr != expect_page_lo && g_caught_addr != expect_page_hi) {
        printf("FAIL_SI_ADDR mode=%s got=0x%llx want=0x%llx..0x%llx\n",
               mode, (unsigned long long)g_caught_addr,
               (unsigned long long)expect_page_lo, (unsigned long long)expect_page_hi);
        return 97;
    }
    for (int i = 0; i < 10; i++) {
        if (g_caught_regs[i] != SENTINEL[i]) {
            printf("FAIL_REG x%d got=0x%llx want=0x%llx\n",
                   19 + i, (unsigned long long)g_caught_regs[i], (unsigned long long)SENTINEL[i]);
            return 96;
        }
    }
    if (g_caught_sp != sp_before) {
        printf("FAIL_SP got=0x%llx want=0x%llx\n",
               (unsigned long long)g_caught_sp, (unsigned long long)sp_before);
        return 95;
    }
    if (g_caught_nzcv != 0xa0000000ULL) {
        printf("FAIL_NZCV got=0x%llx want=0xa0000000\n", (unsigned long long)g_caught_nzcv);
        return 94;
    }
    printf("CAUGHT_SIGSEGV mode=%s sig=%d addr=0x%llx regs=OK sp=OK nzcv=OK\n",
           mode, g_caught_sig, (unsigned long long)g_caught_addr);
    return 0;
}

int main(int argc, char **argv) {
    install_sigsegv();
    uint8_t *base = setup_mixed_region();

    if (argc < 2 || strcmp(argv[1], "valid") == 0) {
        int rc = run_valid_suite(base);
        (void)munmap(base, REGION_BYTES);
        return rc;
    }
    if (strcmp(argv[1], "all-sigsegv") == 0) {
        int rc = run_valid_suite(base);
        if (rc != 0) return rc;
        static const char *const faults[] = {
            "read_none", "write_ro",
            "straddle_none_u64", "straddle_none_ldp", "straddle_none_ldrq",
            "straddle_ro_u64", "straddle_ro_stp", "straddle_ro_strq",
            "hot_ro", "hot_none",
        };
        for (size_t i = 0; i < sizeof(faults) / sizeof(faults[0]); i++) {
            uint8_t *r = setup_mixed_region();
            rc = run_one_fault(r, faults[i]);
            (void)munmap(r, REGION_BYTES);
            if (rc != 0) return rc;
        }
        return 0;
    }
    return run_one_fault(base, argv[1]);
}
