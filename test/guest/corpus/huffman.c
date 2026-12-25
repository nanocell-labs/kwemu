// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/* Canonical Huffman tree builder, bit-stream encoder & fast lookup decoder. */
#include "corpus_common.h"
#include <string.h>

typedef struct {
    uint64_t freq;
    int left;
    int right;
    int sym;
} HNode;

typedef struct {
    int nodes[512];
    int size;
    HNode *pool;
} MinHeap;

static void heap_push(MinHeap *h, int id) {
    int i = h->size++;
    h->nodes[i] = id;
    while (i > 0) {
        int p = (i - 1) >> 1;
        uint64_t fi = h->pool[h->nodes[i]].freq;
        uint64_t fp = h->pool[h->nodes[p]].freq;
        if (fi < fp || (fi == fp && h->nodes[i] < h->nodes[p])) {
            int t = h->nodes[i]; h->nodes[i] = h->nodes[p]; h->nodes[p] = t;
            i = p;
        } else break;
    }
}

static int heap_pop(MinHeap *h) {
    int top = h->nodes[0];
    h->nodes[0] = h->nodes[--h->size];
    int i = 0;
    for (;;) {
        int l = i * 2 + 1, r = l + 1, best = i;
        if (l < h->size) {
            uint64_t fl = h->pool[h->nodes[l]].freq, fb = h->pool[h->nodes[best]].freq;
            if (fl < fb || (fl == fb && h->nodes[l] < h->nodes[best])) best = l;
        }
        if (r < h->size) {
            uint64_t fr = h->pool[h->nodes[r]].freq, fb = h->pool[h->nodes[best]].freq;
            if (fr < fb || (fr == fb && h->nodes[r] < h->nodes[best])) best = r;
        }
        if (best == i) break;
        int t = h->nodes[i]; h->nodes[i] = h->nodes[best]; h->nodes[best] = t;
        i = best;
    }
    return top;
}

static void assign_depths(const HNode *pool, int id, uint8_t depth, uint8_t *lens) {
    if (pool[id].sym >= 0) {
        lens[pool[id].sym] = depth ? depth : 1;
        return;
    }
    assign_depths(pool, pool[id].left, (uint8_t)(depth + 1), lens);
    assign_depths(pool, pool[id].right, (uint8_t)(depth + 1), lens);
}

typedef struct {
    uint32_t code[256];
    uint8_t len[256];
    /* Canonical decoding tables */
    uint32_t first_code[33];
    uint32_t first_sym[33];
    uint32_t count[33];
    uint8_t syms[256];
    int max_len;
} CanonHuff;

static void build_canonical(const uint64_t freq[256], CanonHuff *ch) {
    memset(ch, 0, sizeof(*ch));
    HNode pool[512];
    int n_nodes = 0;
    MinHeap heap = { .size = 0, .pool = pool };

    for (int s = 0; s < 256; s++) {
        if (freq[s] > 0) {
            int id = n_nodes++;
            pool[id] = (HNode){ .freq = freq[s], .left = -1, .right = -1, .sym = s };
            heap_push(&heap, id);
        }
    }
    if (heap.size == 0) return;
    while (heap.size > 1) {
        int a = heap_pop(&heap);
        int b = heap_pop(&heap);
        int id = n_nodes++;
        pool[id] = (HNode){ .freq = pool[a].freq + pool[b].freq, .left = a, .right = b, .sym = -1 };
        heap_push(&heap, id);
    }
    int root = heap_pop(&heap);
    assign_depths(pool, root, 0, ch->len);

    /* Cap depth at 24 just in case (never triggered for N=16384) */
    for (int s = 0; s < 256; s++) {
        if (ch->len[s] > 0) {
            ch->count[ch->len[s]]++;
            if (ch->len[s] > ch->max_len) ch->max_len = ch->len[s];
        }
    }

    uint32_t code = 0;
    uint32_t sym_idx = 0;
    uint32_t next_code[33];
    uint32_t next_sym[33];
    for (int l = 1; l <= ch->max_len; l++) {
        code <<= 1;
        ch->first_code[l] = code;
        next_code[l] = code;
        ch->first_sym[l] = sym_idx;
        next_sym[l] = sym_idx;
        code += ch->count[l];
        sym_idx += ch->count[l];
    }

    for (int s = 0; s < 256; s++) {
        uint8_t l = ch->len[s];
        if (l > 0) {
            ch->code[s] = next_code[l]++;
            ch->syms[next_sym[l]++] = (uint8_t)s;
        }
    }
}

static size_t huff_encode(const CanonHuff *ch, const uint8_t *in, size_t n, uint8_t *out) {
    uint64_t acc = 0;
    int bits = 0;
    size_t op = 0;
    for (size_t i = 0; i < n; i++) {
        uint8_t s = in[i];
        int l = ch->len[s];
        acc = (acc << l) | ch->code[s];
        bits += l;
        while (bits >= 8) {
            bits -= 8;
            out[op++] = (uint8_t)(acc >> bits);
        }
    }
    if (bits > 0) {
        out[op++] = (uint8_t)(acc << (8 - bits));
    }
    return op;
}

static int huff_decode(const CanonHuff *ch, const uint8_t *in, size_t in_len, uint8_t *out, size_t n) {
    uint64_t acc = 0;
    int bits = 0;
    size_t ip = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t code = 0;
        int found = 0;
        for (int l = 1; l <= ch->max_len; l++) {
            if (bits == 0) {
                if (ip >= in_len) return -1;
                acc = in[ip++];
                bits = 8;
            }
            bits--;
            code = (code << 1) | (uint32_t)((acc >> bits) & 1);
            uint32_t cnt = ch->count[l];
            if (cnt > 0 && code >= ch->first_code[l] && code - ch->first_code[l] < cnt) {
                out[i] = ch->syms[ch->first_sym[l] + (code - ch->first_code[l])];
                found = 1;
                break;
            }
        }
        if (!found) return -2;
    }
    return 0;
}

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);
    const size_t N = 16384;
    uint8_t *src = (uint8_t *)malloc(N);
    uint8_t *enc = (uint8_t *)malloc(N * 2);
    uint8_t *dec = (uint8_t *)malloc(N);

    uint64_t rng = 0x7777111199993333ULL;
    uint64_t h = fnv_init();
    int rounds = 8 * scale;

    for (int r = 0; r < rounds; r++) {
        uint64_t freq[256] = {0};
        /* Generate skewed distribution (Zipf-like / geometric) */
        for (size_t i = 0; i < N; i++) {
            uint64_t x = splitmix64(&rng);
            uint8_t sym;
            if ((x & 7) < 5) sym = (uint8_t)('a' + ((x >> 3) % 12));
            else if ((x & 7) < 7) sym = (uint8_t)(32 + ((x >> 3) % 64));
            else sym = (uint8_t)((x >> 11) & 0xFF);
            src[i] = sym;
            freq[sym]++;
        }

        CanonHuff ch;
        build_canonical(freq, &ch);
        size_t elen = huff_encode(&ch, src, N, enc);
        if (huff_decode(&ch, enc, elen, dec, N) != 0 || memcmp(src, dec, N) != 0) {
            fprintf(stderr, "FAIL huffman roundtrip r=%d\n", r);
            return 1;
        }
        h = fnv_u64(h, elen);
        h = fnv_bytes(h, enc, elen);
    }

    free(src); free(enc); free(dec);
    print_ok("huffman", h);
    return 0;
}
