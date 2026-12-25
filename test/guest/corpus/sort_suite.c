// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/* Quicksort, Mergesort, Heapsort & Radix sort across adversarial input distributions. */
#include "corpus_common.h"
#include <string.h>

static void insertion_sort(uint32_t *a, size_t n) {
    for (size_t i = 1; i < n; i++) {
        uint32_t v = a[i];
        size_t j = i;
        while (j > 0 && a[j - 1] > v) { a[j] = a[j - 1]; j--; }
        a[j] = v;
    }
}

static void sift_down(uint32_t *a, size_t root, size_t end) {
    while (root * 2 + 1 < end) {
        size_t child = root * 2 + 1;
        if (child + 1 < end && a[child] < a[child + 1]) child++;
        if (a[root] < a[child]) {
            uint32_t t = a[root]; a[root] = a[child]; a[child] = t;
            root = child;
        } else break;
    }
}

static void heapsort_u32(uint32_t *a, size_t n) {
    if (n < 2) return;
    for (size_t i = n / 2; i > 0; i--) sift_down(a, i - 1, n);
    for (size_t end = n - 1; end > 0; end--) {
        uint32_t t = a[0]; a[0] = a[end]; a[end] = t;
        sift_down(a, 0, end);
    }
}

static void quicksort_impl(uint32_t *a, size_t n, int depth_limit) {
    while (n > 16) {
        if (depth_limit == 0) { heapsort_u32(a, n); return; }
        depth_limit--;
        /* Median-of-three pivot */
        size_t mid = n >> 1;
        if (a[mid] < a[0]) { uint32_t t = a[mid]; a[mid] = a[0]; a[0] = t; }
        if (a[n - 1] < a[0]) { uint32_t t = a[n - 1]; a[n - 1] = a[0]; a[0] = t; }
        if (a[n - 1] < a[mid]) { uint32_t t = a[n - 1]; a[n - 1] = a[mid]; a[mid] = t; }
        uint32_t pivot = a[mid];
        size_t i = 0, j = n - 1;
        for (;;) {
            while (a[i] < pivot) i++;
            while (a[j] > pivot) j--;
            if (i >= j) break;
            uint32_t t = a[i]; a[i] = a[j]; a[j] = t;
            i++; j--;
        }
        size_t left = j + 1;
        size_t right = n - left;
        if (left < right) {
            quicksort_impl(a, left, depth_limit);
            a += left; n = right;
        } else {
            quicksort_impl(a + left, right, depth_limit);
            n = left;
        }
    }
    insertion_sort(a, n);
}

static void quicksort_u32(uint32_t *a, size_t n) {
    quicksort_impl(a, n, 32);
}

static void mergesort_u32(uint32_t *a, uint32_t *tmp, size_t n) {
    uint32_t *src = a, *dst = tmp;
    for (size_t width = 1; width < n; width <<= 1) {
        for (size_t i = 0; i < n; i += 2 * width) {
            size_t mid = i + width; if (mid > n) mid = n;
            size_t end = i + 2 * width; if (end > n) end = n;
            size_t l = i, r = mid, o = i;
            while (l < mid && r < end) dst[o++] = (src[l] <= src[r]) ? src[l++] : src[r++];
            while (l < mid) dst[o++] = src[l++];
            while (r < end) dst[o++] = src[r++];
        }
        uint32_t *sw = src; src = dst; dst = sw;
    }
    if (src != a) memcpy(a, src, n * sizeof(uint32_t));
}

static void radixsort_u32(uint32_t *a, uint32_t *tmp, size_t n) {
    uint32_t *src = a, *dst = tmp;
    for (int shift = 0; shift < 32; shift += 8) {
        size_t cnt[256] = {0};
        for (size_t i = 0; i < n; i++) cnt[(src[i] >> shift) & 0xFF]++;
        size_t off = 0;
        for (int b = 0; b < 256; b++) { size_t c = cnt[b]; cnt[b] = off; off += c; }
        for (size_t i = 0; i < n; i++) dst[cnt[(src[i] >> shift) & 0xFF]++] = src[i];
        uint32_t *sw = src; src = dst; dst = sw;
    }
}

static void gen_pattern(uint32_t *a, size_t n, int pat, uint64_t *rng) {
    switch (pat) {
        case 0: /* uniform random */
            for (size_t i = 0; i < n; i++) a[i] = (uint32_t)splitmix64(rng);
            break;
        case 1: /* nearly sorted with 5% swaps */
            for (size_t i = 0; i < n; i++) a[i] = (uint32_t)(i * 3 + 7);
            for (size_t i = 0; i < n / 20; i++) {
                size_t x = (size_t)(splitmix64(rng) % n);
                size_t y = (size_t)(splitmix64(rng) % n);
                uint32_t t = a[x]; a[x] = a[y]; a[y] = t;
            }
            break;
        case 2: /* reversed */
            for (size_t i = 0; i < n; i++) a[i] = (uint32_t)(n - i);
            break;
        case 3: /* organ-pipe */
            for (size_t i = 0; i < n / 2; i++) a[i] = (uint32_t)i;
            for (size_t i = n / 2; i < n; i++) a[i] = (uint32_t)(n - i);
            break;
        default: /* heavy duplicates (16 distinct keys) */
            for (size_t i = 0; i < n; i++) a[i] = (uint32_t)(splitmix64(rng) & 15) * 10007U;
            break;
    }
}

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);
    const size_t N = 4096;
    uint32_t *orig = (uint32_t *)malloc(N * sizeof(uint32_t));
    uint32_t *a = (uint32_t *)malloc(N * sizeof(uint32_t));
    uint32_t *b = (uint32_t *)malloc(N * sizeof(uint32_t));
    uint32_t *c = (uint32_t *)malloc(N * sizeof(uint32_t));
    uint32_t *d = (uint32_t *)malloc(N * sizeof(uint32_t));
    uint32_t *tmp = (uint32_t *)malloc(N * sizeof(uint32_t));

    uint64_t rng = 0x9988776655443322ULL;
    uint64_t h = fnv_init();

    for (int r = 0; r < 2 * scale; r++) {
        for (int pat = 0; pat < 5; pat++) {
            gen_pattern(orig, N, pat, &rng);
            memcpy(a, orig, N * sizeof(uint32_t));
            memcpy(b, orig, N * sizeof(uint32_t));
            memcpy(c, orig, N * sizeof(uint32_t));
            memcpy(d, orig, N * sizeof(uint32_t));

            quicksort_u32(a, N);
            mergesort_u32(b, tmp, N);
            heapsort_u32(c, N);
            radixsort_u32(d, tmp, N);

            for (size_t i = 1; i < N; i++) {
                if (a[i - 1] > a[i]) { fprintf(stderr, "FAIL unsorted\n"); return 1; }
            }
            if (memcmp(a, b, N * sizeof(uint32_t)) != 0 ||
                memcmp(a, c, N * sizeof(uint32_t)) != 0 ||
                memcmp(a, d, N * sizeof(uint32_t)) != 0) {
                fprintf(stderr, "FAIL sort algorithm mismatch pat=%d\n", pat);
                return 1;
            }
            h = fnv_u64(h, a[0]);
            h = fnv_u64(h, a[N / 2]);
            h = fnv_u64(h, a[N - 1]);
            h = fnv_bytes(h, a, 256);
        }
    }

    free(orig); free(a); free(b); free(c); free(d); free(tmp);
    print_ok("sort_suite", h);
    return 0;
}
