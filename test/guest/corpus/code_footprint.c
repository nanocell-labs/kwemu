// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/* 72+ distinct 4 KiB pages of hot functions calling across page boundaries
 * (stresses exec-TLB, multi-page regions, transfer cache xfer & JIT cache). */
#include "corpus_common.h"

typedef uint64_t (*PageFn)(uint64_t x, uint64_t step);

/* Each function is placed on its own 4096-byte page! */
#define DEF_PAGE_FN(ID) \
    __attribute__((aligned(4096), noinline)) \
    static uint64_t page_fn_##ID(uint64_t x, uint64_t step) { \
        uint64_t a = x ^ (0x9e3779b97f4a7c15ULL * (uint64_t)(ID + 1)); \
        uint64_t b = step + (uint64_t)(ID * 131 + 7); \
        for (int i = 0; i < 6; i++) { \
            a = (a << ((ID + i) & 15)) | (a >> (64 - ((ID + i) & 15))); \
            a ^= b * 0xbf58476d1ce4e5b9ULL; \
            b = (b + a) ^ (a >> 29); \
            if ((a ^ b) & 1ULL) a += 0x100000001b3ULL * (uint64_t)(ID + 3); \
            else b ^= 0x94d049bb133111ebULL + (uint64_t)ID; \
        } \
        return a ^ (b >> 17); \
    }

#define DEF_8(BASE) \
    DEF_PAGE_FN(BASE##0) DEF_PAGE_FN(BASE##1) DEF_PAGE_FN(BASE##2) DEF_PAGE_FN(BASE##3) \
    DEF_PAGE_FN(BASE##4) DEF_PAGE_FN(BASE##5) DEF_PAGE_FN(BASE##6) DEF_PAGE_FN(BASE##7)

/* 72 functions = 72 distinct 4 KiB code pages = 288 KiB of executable code */
DEF_PAGE_FN(0)  DEF_PAGE_FN(1)  DEF_PAGE_FN(2)  DEF_PAGE_FN(3)
DEF_PAGE_FN(4)  DEF_PAGE_FN(5)  DEF_PAGE_FN(6)  DEF_PAGE_FN(7)
DEF_PAGE_FN(8)  DEF_PAGE_FN(9)  DEF_PAGE_FN(10) DEF_PAGE_FN(11)
DEF_PAGE_FN(12) DEF_PAGE_FN(13) DEF_PAGE_FN(14) DEF_PAGE_FN(15)
DEF_PAGE_FN(16) DEF_PAGE_FN(17) DEF_PAGE_FN(18) DEF_PAGE_FN(19)
DEF_PAGE_FN(20) DEF_PAGE_FN(21) DEF_PAGE_FN(22) DEF_PAGE_FN(23)
DEF_PAGE_FN(24) DEF_PAGE_FN(25) DEF_PAGE_FN(26) DEF_PAGE_FN(27)
DEF_PAGE_FN(28) DEF_PAGE_FN(29) DEF_PAGE_FN(30) DEF_PAGE_FN(31)
DEF_PAGE_FN(32) DEF_PAGE_FN(33) DEF_PAGE_FN(34) DEF_PAGE_FN(35)
DEF_PAGE_FN(36) DEF_PAGE_FN(37) DEF_PAGE_FN(38) DEF_PAGE_FN(39)
DEF_PAGE_FN(40) DEF_PAGE_FN(41) DEF_PAGE_FN(42) DEF_PAGE_FN(43)
DEF_PAGE_FN(44) DEF_PAGE_FN(45) DEF_PAGE_FN(46) DEF_PAGE_FN(47)
DEF_PAGE_FN(48) DEF_PAGE_FN(49) DEF_PAGE_FN(50) DEF_PAGE_FN(51)
DEF_PAGE_FN(52) DEF_PAGE_FN(53) DEF_PAGE_FN(54) DEF_PAGE_FN(55)
DEF_PAGE_FN(56) DEF_PAGE_FN(57) DEF_PAGE_FN(58) DEF_PAGE_FN(59)
DEF_PAGE_FN(60) DEF_PAGE_FN(61) DEF_PAGE_FN(62) DEF_PAGE_FN(63)
DEF_PAGE_FN(64) DEF_PAGE_FN(65) DEF_PAGE_FN(66) DEF_PAGE_FN(67)
DEF_PAGE_FN(68) DEF_PAGE_FN(69) DEF_PAGE_FN(70) DEF_PAGE_FN(71)

static const PageFn TABLE[72] = {
    page_fn_0,  page_fn_1,  page_fn_2,  page_fn_3,  page_fn_4,  page_fn_5,  page_fn_6,  page_fn_7,
    page_fn_8,  page_fn_9,  page_fn_10, page_fn_11, page_fn_12, page_fn_13, page_fn_14, page_fn_15,
    page_fn_16, page_fn_17, page_fn_18, page_fn_19, page_fn_20, page_fn_21, page_fn_22, page_fn_23,
    page_fn_24, page_fn_25, page_fn_26, page_fn_27, page_fn_28, page_fn_29, page_fn_30, page_fn_31,
    page_fn_32, page_fn_33, page_fn_34, page_fn_35, page_fn_36, page_fn_37, page_fn_38, page_fn_39,
    page_fn_40, page_fn_41, page_fn_42, page_fn_43, page_fn_44, page_fn_45, page_fn_46, page_fn_47,
    page_fn_48, page_fn_49, page_fn_50, page_fn_51, page_fn_52, page_fn_53, page_fn_54, page_fn_55,
    page_fn_56, page_fn_57, page_fn_58, page_fn_59, page_fn_60, page_fn_61, page_fn_62, page_fn_63,
    page_fn_64, page_fn_65, page_fn_66, page_fn_67, page_fn_68, page_fn_69, page_fn_70, page_fn_71,
};

/* Direct-call chain across pages */
__attribute__((aligned(4096), noinline))
static uint64_t direct_chain(uint64_t x, uint64_t step) {
    x = page_fn_0(x, step);
    x = page_fn_11(x, step + 1);
    x = page_fn_23(x, step + 2);
    x = page_fn_37(x, step + 3);
    x = page_fn_51(x, step + 4);
    x = page_fn_71(x, step + 5);
    return x;
}

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);
    /* Verify functions really sit on distinct 4 KiB pages */
    for (int i = 1; i < 72; i++) {
        uintptr_t p0 = (uintptr_t)TABLE[i - 1] >> 12;
        uintptr_t p1 = (uintptr_t)TABLE[i] >> 12;
        if (p0 == p1) {
            fprintf(stderr, "FAIL functions %d and %d share page\n", i - 1, i);
            return 1;
        }
    }

    uint64_t state = 0x123456789abcdef0ULL;
    uint64_t rng = 0xfedcba9876543210ULL;
    uint64_t h = fnv_init();
    int iters = 18000 * scale;

    for (int i = 0; i < iters; i++) {
        uint64_t idx = splitmix64(&rng) % 72;
        state = TABLE[idx](state, (uint64_t)i);
        if ((i & 15) == 0) state = direct_chain(state, (uint64_t)i);
        if ((i & 63) == 0) h = fnv_u64(h, state);
    }
    h = fnv_u64(h, state);

    print_ok("code_footprint", h);
    return 0;
}
