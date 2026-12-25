// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/* Compiled with -Os: HTTP/1.1 header parser + binary TLV & LEB128 varint wire protocol FSM. */
#include "corpus_common.h"
#include <string.h>

static size_t encode_uleb128(uint64_t v, uint8_t *out) {
    size_t n = 0;
    do {
        uint8_t b = (uint8_t)(v & 0x7F);
        v >>= 7;
        if (v) b |= 0x80;
        out[n++] = b;
    } while (v);
    return n;
}

static size_t decode_uleb128(const uint8_t *in, size_t max_len, uint64_t *val) {
    uint64_t v = 0;
    int shift = 0;
    for (size_t i = 0; i < max_len && i < 10; i++) {
        uint8_t b = in[i];
        v |= (uint64_t)(b & 0x7F) << shift;
        if ((b & 0x80) == 0) { *val = v; return i + 1; }
        shift += 7;
    }
    return 0;
}

static inline uint64_t zigzag_enc(int64_t s) {
    return ((uint64_t)s << 1) ^ (uint64_t)(s >> 63);
}
static inline int64_t zigzag_dec(uint64_t u) {
    return (int64_t)((u >> 1) ^ (0ULL - (u & 1ULL)));
}

/* HTTP/1.1 request parser FSM */
enum HttpState {
    HS_METHOD, HS_URI, HS_VER, HS_HDR_KEY, HS_HDR_COLON, HS_HDR_VAL, HS_BODY, HS_DONE, HS_ERR
};

typedef struct {
    enum HttpState st;
    uint64_t hash;
    size_t headers;
    size_t content_len;
    size_t body_seen;
    char cur_key[32];
    size_t klen;
    char cur_val[64];
    size_t vlen;
} HttpFSM;

static void http_feed(HttpFSM *f, const char *data, size_t len) {
    for (size_t i = 0; i < len && f->st != HS_DONE && f->st != HS_ERR; i++) {
        char c = data[i];
        switch (f->st) {
            case HS_METHOD:
                if (c == ' ') f->st = HS_URI;
                else f->hash = fnv_u64(f->hash, (uint8_t)c);
                break;
            case HS_URI:
                if (c == ' ') f->st = HS_VER;
                else f->hash = fnv_u64(f->hash, (uint8_t)c);
                break;
            case HS_VER:
                if (c == '\n') { f->st = HS_HDR_KEY; f->klen = 0; }
                else if (c != '\r') f->hash = fnv_u64(f->hash, (uint8_t)c);
                break;
            case HS_HDR_KEY:
                if (c == '\r') break;
                if (c == '\n') {
                    if (f->klen == 0) f->st = f->content_len ? HS_BODY : HS_DONE;
                    else f->st = HS_ERR;
                } else if (c == ':') {
                    f->cur_key[f->klen] = '\0';
                    f->st = HS_HDR_COLON;
                    f->vlen = 0;
                } else if (f->klen + 1 < sizeof(f->cur_key)) {
                    f->cur_key[f->klen++] = c;
                }
                break;
            case HS_HDR_COLON:
                if (c == ' ' || c == '\t') break;
                f->st = HS_HDR_VAL;
                /* fallthrough */
            case HS_HDR_VAL:
                if (c == '\r') break;
                if (c == '\n') {
                    f->cur_val[f->vlen] = '\0';
                    f->headers++;
                    f->hash = fnv_bytes(f->hash, f->cur_key, f->klen);
                    f->hash = fnv_bytes(f->hash, f->cur_val, f->vlen);
                    if (strcmp(f->cur_key, "Content-Length") == 0) {
                        f->content_len = (size_t)strtoul(f->cur_val, NULL, 10);
                    }
                    f->klen = 0;
                    f->st = HS_HDR_KEY;
                } else if (f->vlen + 1 < sizeof(f->cur_val)) {
                    f->cur_val[f->vlen++] = c;
                }
                break;
            case HS_BODY:
                f->hash = fnv_u64(f->hash, (uint8_t)c);
                if (++f->body_seen >= f->content_len) f->st = HS_DONE;
                break;
            default: break;
        }
    }
}

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);
    uint64_t rng = 0x0f1e2d3c4b5a6978ULL;
    uint64_t h = fnv_init();

    uint8_t wire[8192];
    char req[512];
    int rounds = 600 * scale;

    for (int r = 0; r < rounds; r++) {
        /* 1) Binary TLV + ZigZag/ULEB128 wire frame encode + decode roundtrip */
        size_t wp = 0;
        int64_t vals[32];
        for (int i = 0; i < 32; i++) {
            int64_t sv = (int64_t)splitmix64(&rng) >> (int)(i % 48);
            vals[i] = sv;
            uint64_t tag = ((uint64_t)(i + 1) << 3) | 0ULL;
            wp += encode_uleb128(tag, wire + wp);
            wp += encode_uleb128(zigzag_enc(sv), wire + wp);
        }
        size_t rp = 0;
        for (int i = 0; i < 32; i++) {
            uint64_t tag = 0, raw = 0;
            size_t n1 = decode_uleb128(wire + rp, wp - rp, &tag);
            if (!n1 || (tag >> 3) != (uint64_t)(i + 1)) { fprintf(stderr, "FAIL tlv tag\n"); return 1; }
            rp += n1;
            size_t n2 = decode_uleb128(wire + rp, wp - rp, &raw);
            if (!n2 || zigzag_dec(raw) != vals[i]) { fprintf(stderr, "FAIL tlv val\n"); return 1; }
            rp += n2;
            h = fnv_u64(h, raw);
        }
        if (rp != wp) { fprintf(stderr, "FAIL tlv len\n"); return 1; }

        /* 2) HTTP/1.1 FSM parse in chunked slices */
        uint64_t x = splitmix64(&rng);
        char body[48];
        int blen = snprintf(body, sizeof(body), "payload_%08x_%d", (unsigned)x, r);
        int rlen = snprintf(req, sizeof(req),
            "POST /v1/items/%u HTTP/1.1\r\n"
            "Host: bench.local\r\n"
            "X-Req-Id: %016llx\r\n"
            "Content-Length: %d\r\n"
            "\r\n%s",
            (unsigned)(x & 1023), (unsigned long long)x, blen, body);

        HttpFSM fsm;
        memset(&fsm, 0, sizeof(fsm));
        fsm.st = HS_METHOD;
        fsm.hash = fnv_init();
        /* Feed in small odd chunks to stress FSM transitions */
        size_t off = 0;
        while (off < (size_t)rlen) {
            size_t chunk = 1 + ((off + (size_t)r) % 7);
            if (off + chunk > (size_t)rlen) chunk = (size_t)rlen - off;
            http_feed(&fsm, req + off, chunk);
            off += chunk;
        }
        if (fsm.st != HS_DONE || fsm.headers != 3 || fsm.body_seen != (size_t)blen) {
            fprintf(stderr, "FAIL http fsm st=%d hdrs=%zu body=%zu/%d\n",
                    fsm.st, fsm.headers, fsm.body_seen, blen);
            return 1;
        }
        h = fnv_u64(h, fsm.hash);
    }

    print_ok("protocol_fsm", h);
    return 0;
}
