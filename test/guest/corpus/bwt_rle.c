// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/* Burrows-Wheeler Transform + Move-To-Front + Run-Length Encoding round-trip. */
#include "corpus_common.h"
#include <string.h>

static const uint8_t *g_bwt_buf;
static size_t g_bwt_n;

/* O(N log^2 N) prefix-doubling suffix sort for circular rotations (deterministic & fast) */
static void bwt_forward(const uint8_t *in, size_t n, uint8_t *out, size_t *primary_idx,
                        int *sa, int *rk, int *tmp, int *cnt) {
    for (size_t i = 0; i < n; i++) {
        sa[i] = (int)i;
        rk[i] = in[i];
    }
    int m = 256;
    for (size_t k = 1; k < n; k <<= 1) {
        /* Sort by second key rk[(i+k)%n] using counting sort */
        memset(cnt, 0, (size_t)m * sizeof(int));
        for (size_t i = 0; i < n; i++) cnt[rk[(i + k) % n]]++;
        for (int i = 1; i < m; i++) cnt[i] += cnt[i - 1];
        for (int i = (int)n - 1; i >= 0; i--) {
            int key = rk[((size_t)i + k) % n];
            tmp[--cnt[key]] = i;
        }
        /* Stable counting sort by first key rk[i] */
        memset(cnt, 0, (size_t)m * sizeof(int));
        for (size_t i = 0; i < n; i++) cnt[rk[tmp[i]]]++;
        for (int i = 1; i < m; i++) cnt[i] += cnt[i - 1];
        for (int i = (int)n - 1; i >= 0; i--) {
            int idx = tmp[i];
            sa[--cnt[rk[idx]]] = idx;
        }
        /* Recompute ranks */
        tmp[sa[0]] = 0;
        int classes = 1;
        for (size_t i = 1; i < n; i++) {
            int a = sa[i - 1], b = sa[i];
            if (rk[a] != rk[b] || rk[((size_t)a + k) % n] != rk[((size_t)b + k) % n])
                classes++;
            tmp[b] = classes - 1;
        }
        memcpy(rk, tmp, n * sizeof(int));
        m = classes;
        if ((size_t)m == n) break;
    }

    *primary_idx = 0;
    for (size_t i = 0; i < n; i++) {
        if (sa[i] == 0) {
            *primary_idx = i;
            out[i] = in[n - 1];
        } else {
            out[i] = in[sa[i] - 1];
        }
    }
    (void)g_bwt_buf; (void)g_bwt_n;
}

static void bwt_inverse(const uint8_t *in, size_t n, size_t primary_idx, uint8_t *out, int *lf) {
    int count[256] = {0};
    for (size_t i = 0; i < n; i++) count[in[i]]++;
    int start[256];
    int sum = 0;
    for (int c = 0; c < 256; c++) { start[c] = sum; sum += count[c]; }
    int seen[256] = {0};
    for (size_t i = 0; i < n; i++) {
        uint8_t c = in[i];
        lf[i] = start[c] + seen[c]++;
    }
    size_t idx = primary_idx;
    for (int i = (int)n - 1; i >= 0; i--) {
        out[i] = in[idx];
        idx = (size_t)lf[idx];
    }
}

static void mtf_encode(const uint8_t *in, size_t n, uint8_t *out) {
    uint8_t tbl[256];
    for (int i = 0; i < 256; i++) tbl[i] = (uint8_t)i;
    for (size_t i = 0; i < n; i++) {
        uint8_t c = in[i];
        uint8_t pos = 0;
        while (tbl[pos] != c) pos++;
        out[i] = pos;
        if (pos > 0) {
            memmove(tbl + 1, tbl, pos);
            tbl[0] = c;
        }
    }
}

static void mtf_decode(const uint8_t *in, size_t n, uint8_t *out) {
    uint8_t tbl[256];
    for (int i = 0; i < 256; i++) tbl[i] = (uint8_t)i;
    for (size_t i = 0; i < n; i++) {
        uint8_t pos = in[i];
        uint8_t c = tbl[pos];
        out[i] = c;
        if (pos > 0) {
            memmove(tbl + 1, tbl, pos);
            tbl[0] = c;
        }
    }
}

/* PackBits-style RLE */
static size_t rle_encode(const uint8_t *in, size_t n, uint8_t *out) {
    size_t ip = 0, op = 0;
    while (ip < n) {
        size_t run = 1;
        while (ip + run < n && run < 128 && in[ip + run] == in[ip]) run++;
        if (run >= 3) {
            out[op++] = (uint8_t)(0x80 | (run - 1));
            out[op++] = in[ip];
            ip += run;
        } else {
            size_t lit_start = ip;
            size_t lit = 0;
            while (ip < n && lit < 128) {
                if (ip + 2 < n && in[ip] == in[ip + 1] && in[ip] == in[ip + 2]) break;
                ip++;
                lit++;
            }
            out[op++] = (uint8_t)(lit - 1);
            memcpy(out + op, in + lit_start, lit);
            op += lit;
        }
    }
    return op;
}

static size_t rle_decode(const uint8_t *in, size_t in_len, uint8_t *out, size_t max_out) {
    size_t ip = 0, op = 0;
    while (ip < in_len) {
        uint8_t h = in[ip++];
        if (h & 0x80) {
            size_t run = (size_t)(h & 0x7F) + 1;
            if (ip >= in_len || op + run > max_out) return 0;
            memset(out + op, in[ip++], run);
            op += run;
        } else {
            size_t lit = (size_t)h + 1;
            if (ip + lit > in_len || op + lit > max_out) return 0;
            memcpy(out + op, in + ip, lit);
            ip += lit;
            op += lit;
        }
    }
    return op;
}

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);
    const size_t N = 4096;
    uint8_t *src = (uint8_t *)malloc(N);
    uint8_t *bwt = (uint8_t *)malloc(N);
    uint8_t *mtf = (uint8_t *)malloc(N);
    uint8_t *rle = (uint8_t *)malloc(N * 2);
    uint8_t *tmp_b = (uint8_t *)malloc(N);
    uint8_t *dec = (uint8_t *)malloc(N);
    int *sa = (int *)malloc(N * sizeof(int));
    int *rk = (int *)malloc(N * sizeof(int));
    int *ti = (int *)malloc(N * sizeof(int));
    int *cnt = (int *)malloc((N > 256 ? N : 256) * sizeof(int));

    uint64_t rng = 0x3141592653589793ULL;
    uint64_t h = fnv_init();
    int rounds = 5 * scale;

    static const char *vocab[] = {
        "banana", "bandana", "mississippi", "abracadabra", "burrows", "wheeler", "transform", "entropy"
    };

    for (int r = 0; r < rounds; r++) {
        size_t pos = 0;
        while (pos < N) {
            uint64_t x = splitmix64(&rng);
            const char *w = vocab[x & 7];
            size_t wl = strlen(w);
            if (pos + wl + 1 > N) wl = N - pos;
            memcpy(src + pos, w, wl);
            pos += wl;
            if (pos < N) src[pos++] = (uint8_t)(' ' + ((x >> 4) & 3));
        }

        size_t pidx = 0;
        bwt_forward(src, N, bwt, &pidx, sa, rk, ti, cnt);
        mtf_encode(bwt, N, mtf);
        size_t rlen = rle_encode(mtf, N, rle);

        size_t dlen = rle_decode(rle, rlen, tmp_b, N);
        if (dlen != N) { fprintf(stderr, "FAIL rle decode\n"); return 1; }
        mtf_decode(tmp_b, N, mtf);
        bwt_inverse(mtf, N, pidx, dec, sa);
        if (memcmp(src, dec, N) != 0) {
            fprintf(stderr, "FAIL bwt roundtrip r=%d\n", r);
            return 1;
        }
        h = fnv_u64(h, pidx);
        h = fnv_u64(h, rlen);
        h = fnv_bytes(h, rle, rlen);
    }

    free(src); free(bwt); free(mtf); free(rle); free(tmp_b); free(dec);
    free(sa); free(rk); free(ti); free(cnt);
    print_ok("bwt_rle", h);
    return 0;
}
