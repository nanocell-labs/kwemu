// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/* Recursive-descent JSON parser, validator, canonical pretty-printer & AST query. */
#include "corpus_common.h"
#include <ctype.h>
#include <math.h>
#include <string.h>

typedef enum {
    J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ
} JKind;

typedef struct JVal JVal;

typedef struct {
    char *key;
    JVal *val;
} JMember;

struct JVal {
    JKind kind;
    union {
        int b;
        double num;
        struct { char *s; size_t len; } str;
        struct { JVal **items; size_t len, cap; } arr;
        struct { JMember *items; size_t len, cap; } obj;
    } u;
};

/* Bump arena for fast deterministic AST allocation */
typedef struct {
    uint8_t *buf;
    size_t cap;
    size_t off;
} Arena;

static void *arena_alloc(Arena *a, size_t n) {
    size_t aligned = (n + 7) & ~(size_t)7;
    if (a->off + aligned > a->cap) {
        fprintf(stderr, "json_parse: arena OOM\n");
        exit(2);
    }
    void *p = a->buf + a->off;
    a->off += aligned;
    return p;
}

static char *arena_strdup(Arena *a, const char *s, size_t len) {
    char *d = (char *)arena_alloc(a, len + 1);
    memcpy(d, s, len);
    d[len] = '\0';
    return d;
}

typedef struct {
    const char *src;
    size_t len;
    size_t pos;
    Arena *arena;
    int depth;
    int err;
} Parser;

static void skip_ws(Parser *p) {
    while (p->pos < p->len) {
        char c = p->src[p->pos];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') p->pos++;
        else break;
    }
}

static JVal *parse_value(Parser *p);

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static char *parse_string_raw(Parser *p, size_t *out_len) {
    if (p->pos >= p->len || p->src[p->pos] != '"') { p->err = 1; return NULL; }
    p->pos++;
    char tmp[512];
    size_t n = 0;
    while (p->pos < p->len) {
        char c = p->src[p->pos++];
        if (c == '"') {
            *out_len = n;
            return arena_strdup(p->arena, tmp, n);
        }
        if ((unsigned char)c < 0x20) { p->err = 2; return NULL; }
        if (c == '\\') {
            if (p->pos >= p->len) { p->err = 3; return NULL; }
            char e = p->src[p->pos++];
            switch (e) {
                case '"': case '\\': case '/': c = e; break;
                case 'b': c = '\b'; break;
                case 'f': c = '\f'; break;
                case 'n': c = '\n'; break;
                case 'r': c = '\r'; break;
                case 't': c = '\t'; break;
                case 'u': {
                    if (p->pos + 4 > p->len) { p->err = 4; return NULL; }
                    unsigned cp = 0;
                    for (int k = 0; k < 4; k++) {
                        int hv = hex_val(p->src[p->pos++]);
                        if (hv < 0) { p->err = 5; return NULL; }
                        cp = (cp << 4) | (unsigned)hv;
                    }
                    if (cp < 0x80) {
                        if (n + 1 < sizeof(tmp)) tmp[n++] = (char)cp;
                    } else if (cp < 0x800) {
                        if (n + 2 < sizeof(tmp)) {
                            tmp[n++] = (char)(0xC0 | (cp >> 6));
                            tmp[n++] = (char)(0x80 | (cp & 0x3F));
                        }
                    } else {
                        if (n + 3 < sizeof(tmp)) {
                            tmp[n++] = (char)(0xE0 | (cp >> 12));
                            tmp[n++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                            tmp[n++] = (char)(0x80 | (cp & 0x3F));
                        }
                    }
                    continue;
                }
                default: p->err = 6; return NULL;
            }
        }
        if (n + 1 < sizeof(tmp)) tmp[n++] = c;
    }
    p->err = 7;
    return NULL;
}

static JVal *parse_number(Parser *p) {
    size_t start = p->pos;
    if (p->pos < p->len && p->src[p->pos] == '-') p->pos++;
    if (p->pos >= p->len || !isdigit((unsigned char)p->src[p->pos])) { p->err = 8; return NULL; }
    if (p->src[p->pos] == '0') {
        p->pos++;
    } else {
        while (p->pos < p->len && isdigit((unsigned char)p->src[p->pos])) p->pos++;
    }
    if (p->pos < p->len && p->src[p->pos] == '.') {
        p->pos++;
        if (p->pos >= p->len || !isdigit((unsigned char)p->src[p->pos])) { p->err = 9; return NULL; }
        while (p->pos < p->len && isdigit((unsigned char)p->src[p->pos])) p->pos++;
    }
    if (p->pos < p->len && (p->src[p->pos] == 'e' || p->src[p->pos] == 'E')) {
        p->pos++;
        if (p->pos < p->len && (p->src[p->pos] == '+' || p->src[p->pos] == '-')) p->pos++;
        if (p->pos >= p->len || !isdigit((unsigned char)p->src[p->pos])) { p->err = 10; return NULL; }
        while (p->pos < p->len && isdigit((unsigned char)p->src[p->pos])) p->pos++;
    }
    char numbuf[64];
    size_t nlen = p->pos - start;
    if (nlen >= sizeof(numbuf)) nlen = sizeof(numbuf) - 1;
    memcpy(numbuf, p->src + start, nlen);
    numbuf[nlen] = '\0';
    JVal *v = (JVal *)arena_alloc(p->arena, sizeof(JVal));
    v->kind = J_NUM;
    v->u.num = strtod(numbuf, NULL);
    return v;
}

static JVal *parse_array(Parser *p) {
    p->pos++; /* '[' */
    JVal *v = (JVal *)arena_alloc(p->arena, sizeof(JVal));
    v->kind = J_ARR;
    v->u.arr.len = 0;
    v->u.arr.cap = 8;
    v->u.arr.items = (JVal **)arena_alloc(p->arena, v->u.arr.cap * sizeof(JVal *));
    skip_ws(p);
    if (p->pos < p->len && p->src[p->pos] == ']') { p->pos++; return v; }
    for (;;) {
        skip_ws(p);
        JVal *elem = parse_value(p);
        if (p->err) return NULL;
        if (v->u.arr.len == v->u.arr.cap) {
            size_t ncap = v->u.arr.cap * 2;
            JVal **ni = (JVal **)arena_alloc(p->arena, ncap * sizeof(JVal *));
            memcpy(ni, v->u.arr.items, v->u.arr.len * sizeof(JVal *));
            v->u.arr.items = ni;
            v->u.arr.cap = ncap;
        }
        v->u.arr.items[v->u.arr.len++] = elem;
        skip_ws(p);
        if (p->pos < p->len && p->src[p->pos] == ',') { p->pos++; continue; }
        if (p->pos < p->len && p->src[p->pos] == ']') { p->pos++; return v; }
        p->err = 11;
        return NULL;
    }
}

static JVal *parse_object(Parser *p) {
    p->pos++; /* '{' */
    JVal *v = (JVal *)arena_alloc(p->arena, sizeof(JVal));
    v->kind = J_OBJ;
    v->u.obj.len = 0;
    v->u.obj.cap = 8;
    v->u.obj.items = (JMember *)arena_alloc(p->arena, v->u.obj.cap * sizeof(JMember));
    skip_ws(p);
    if (p->pos < p->len && p->src[p->pos] == '}') { p->pos++; return v; }
    for (;;) {
        skip_ws(p);
        size_t klen = 0;
        char *key = parse_string_raw(p, &klen);
        if (p->err) return NULL;
        skip_ws(p);
        if (p->pos >= p->len || p->src[p->pos] != ':') { p->err = 12; return NULL; }
        p->pos++;
        skip_ws(p);
        JVal *val = parse_value(p);
        if (p->err) return NULL;
        if (v->u.obj.len == v->u.obj.cap) {
            size_t ncap = v->u.obj.cap * 2;
            JMember *ni = (JMember *)arena_alloc(p->arena, ncap * sizeof(JMember));
            memcpy(ni, v->u.obj.items, v->u.obj.len * sizeof(JMember));
            v->u.obj.items = ni;
            v->u.obj.cap = ncap;
        }
        v->u.obj.items[v->u.obj.len].key = key;
        v->u.obj.items[v->u.obj.len].val = val;
        v->u.obj.len++;
        skip_ws(p);
        if (p->pos < p->len && p->src[p->pos] == ',') { p->pos++; continue; }
        if (p->pos < p->len && p->src[p->pos] == '}') { p->pos++; return v; }
        p->err = 13;
        return NULL;
    }
}

static JVal *parse_value(Parser *p) {
    if (++p->depth > 64) { p->err = 14; return NULL; }
    skip_ws(p);
    if (p->pos >= p->len) { p->err = 15; return NULL; }
    char c = p->src[p->pos];
    JVal *res = NULL;
    if (c == '{') res = parse_object(p);
    else if (c == '[') res = parse_array(p);
    else if (c == '"') {
        size_t slen = 0;
        char *s = parse_string_raw(p, &slen);
        if (!p->err) {
            res = (JVal *)arena_alloc(p->arena, sizeof(JVal));
            res->kind = J_STR;
            res->u.str.s = s;
            res->u.str.len = slen;
        }
    } else if (c == 't' && p->pos + 4 <= p->len && memcmp(p->src + p->pos, "true", 4) == 0) {
        p->pos += 4;
        res = (JVal *)arena_alloc(p->arena, sizeof(JVal));
        res->kind = J_BOOL;
        res->u.b = 1;
    } else if (c == 'f' && p->pos + 5 <= p->len && memcmp(p->src + p->pos, "false", 5) == 0) {
        p->pos += 5;
        res = (JVal *)arena_alloc(p->arena, sizeof(JVal));
        res->kind = J_BOOL;
        res->u.b = 0;
    } else if (c == 'n' && p->pos + 4 <= p->len && memcmp(p->src + p->pos, "null", 4) == 0) {
        p->pos += 4;
        res = (JVal *)arena_alloc(p->arena, sizeof(JVal));
        res->kind = J_NULL;
    } else if (c == '-' || isdigit((unsigned char)c)) {
        res = parse_number(p);
    } else {
        p->err = 16;
    }
    p->depth--;
    return res;
}

typedef struct {
    char *buf;
    size_t len;
    size_t cap;
} SBuf;

static void sb_append(SBuf *b, const char *s, size_t n) {
    if (b->len + n + 1 > b->cap) {
        size_t nc = b->cap * 2 + n + 64;
        b->buf = (char *)realloc(b->buf, nc);
        b->cap = nc;
    }
    memcpy(b->buf + b->len, s, n);
    b->len += n;
    b->buf[b->len] = '\0';
}

static void sb_char(SBuf *b, char c) { sb_append(b, &c, 1); }

static void emit_escaped(SBuf *b, const char *s, size_t n) {
    sb_char(b, '"');
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"': sb_append(b, "\\\"", 2); break;
            case '\\': sb_append(b, "\\\\", 2); break;
            case '\n': sb_append(b, "\\n", 2); break;
            case '\t': sb_append(b, "\\t", 2); break;
            case '\r': sb_append(b, "\\r", 2); break;
            default: sb_char(b, (char)c); break;
        }
    }
    sb_char(b, '"');
}

static void pretty_print(const JVal *v, SBuf *b, int indent) {
    char num[64];
    switch (v->kind) {
        case J_NULL: sb_append(b, "null", 4); break;
        case J_BOOL: sb_append(b, v->u.b ? "true" : "false", v->u.b ? 4 : 5); break;
        case J_NUM: {
            int n = snprintf(num, sizeof(num), "%.6g", v->u.num);
            sb_append(b, num, (size_t)n);
            break;
        }
        case J_STR: emit_escaped(b, v->u.str.s, v->u.str.len); break;
        case J_ARR:
            sb_char(b, '[');
            for (size_t i = 0; i < v->u.arr.len; i++) {
                if (i) sb_char(b, ',');
                pretty_print(v->u.arr.items[i], b, indent + 1);
            }
            sb_char(b, ']');
            break;
        case J_OBJ:
            sb_char(b, '{');
            for (size_t i = 0; i < v->u.obj.len; i++) {
                if (i) sb_char(b, ',');
                emit_escaped(b, v->u.obj.items[i].key, strlen(v->u.obj.items[i].key));
                sb_char(b, ':');
                pretty_print(v->u.obj.items[i].val, b, indent + 1);
            }
            sb_char(b, '}');
            break;
    }
}

static uint64_t hash_ast(const JVal *v, uint64_t h) {
    h = fnv_u64(h, (uint64_t)v->kind + 1);
    switch (v->kind) {
        case J_NULL: return h;
        case J_BOOL: return fnv_u64(h, (uint64_t)v->u.b);
        case J_NUM: {
            int64_t q = (int64_t)llround(v->u.num * 1000.0);
            return fnv_u64(h, (uint64_t)q);
        }
        case J_STR: return fnv_bytes(h, v->u.str.s, v->u.str.len);
        case J_ARR:
            h = fnv_u64(h, v->u.arr.len);
            for (size_t i = 0; i < v->u.arr.len; i++) h = hash_ast(v->u.arr.items[i], h);
            return h;
        case J_OBJ:
            h = fnv_u64(h, v->u.obj.len);
            for (size_t i = 0; i < v->u.obj.len; i++) {
                h = fnv_bytes(h, v->u.obj.items[i].key, strlen(v->u.obj.items[i].key));
                h = hash_ast(v->u.obj.items[i].val, h);
            }
            return h;
    }
    return h;
}

static void gen_doc(SBuf *b, uint64_t *rng, int records) {
    b->len = 0;
    const char *hdr = "{\"meta\":{\"ver\":2,\"ok\":true,\"note\":\"hello\\nworld\\t\\u0041\\u03B1\"},\"items\":[";
    sb_append(b, hdr, strlen(hdr));
    for (int i = 0; i < records; i++) {
        if (i) sb_char(b, ',');
        uint64_t r = splitmix64(rng);
        char tmp[256];
        int n = snprintf(tmp, sizeof(tmp),
            "{\"id\":%d,\"score\":%d.%03d,\"active\":%s,\"tag\":%s,\"vec\":[%d,%d,%d],\"sub\":{\"k\":\"v_%04x\\u0021\",\"n\":%lld}}",
            i, (int)(r % 1000) - 500, (int)((r >> 10) % 1000),
            (r & 1) ? "true" : "false",
            (r & 2) ? "null" : "\"alpha\\\"beta\"",
            (int)((r >> 16) & 255), (int)((r >> 24) & 255), (int)((r >> 32) & 255),
            (unsigned)((r >> 40) & 0xFFFF),
            (long long)((int64_t)(r >> 48) - 32768));
        sb_append(b, tmp, (size_t)n);
    }
    sb_append(b, "]}", 2);
}

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);
    Arena arena;
    arena.cap = 4 * 1024 * 1024;
    arena.buf = (uint8_t *)malloc(arena.cap);

    SBuf doc = { .buf = (char *)malloc(16384), .len = 0, .cap = 16384 };
    SBuf pretty = { .buf = (char *)malloc(16384), .len = 0, .cap = 16384 };

    uint64_t rng = 0x123456789abcdef0ULL;
    uint64_t h = fnv_init();
    int rounds = 4 * scale;

    /* Negative validation checks */
    static const char *bad_cases[] = {
        "{bad}", "[1,2,]", "\"unterminated", "{\"a\":}", "0123", "[true, fals]"
    };
    for (size_t i = 0; i < sizeof(bad_cases)/sizeof(bad_cases[0]); i++) {
        arena.off = 0;
        Parser p = { bad_cases[i], strlen(bad_cases[i]), 0, &arena, 0, 0 };
        JVal *v = parse_value(&p);
        skip_ws(&p);
        if (!p.err && p.pos == p.len && v != NULL) {
            fprintf(stderr, "FAIL bad json accepted: %s\n", bad_cases[i]);
            return 1;
        }
        h = fnv_u64(h, (uint64_t)(p.err ? p.err : 99));
    }

    for (int r = 0; r < rounds; r++) {
        gen_doc(&doc, &rng, 48);
        arena.off = 0;
        Parser p1 = { doc.buf, doc.len, 0, &arena, 0, 0 };
        JVal *v1 = parse_value(&p1);
        skip_ws(&p1);
        if (p1.err || p1.pos != p1.len || !v1) {
            fprintf(stderr, "FAIL parse1 err=%d pos=%zu/%zu\n", p1.err, p1.pos, p1.len);
            return 1;
        }
        uint64_t h1 = hash_ast(v1, fnv_init());

        pretty.len = 0;
        pretty_print(v1, &pretty, 0);

        arena.off = 0;
        Parser p2 = { pretty.buf, pretty.len, 0, &arena, 0, 0 };
        JVal *v2 = parse_value(&p2);
        skip_ws(&p2);
        if (p2.err || p2.pos != p2.len || !v2) {
            fprintf(stderr, "FAIL parse2 err=%d\n", p2.err);
            return 1;
        }
        uint64_t h2 = hash_ast(v2, fnv_init());
        if (h1 != h2) {
            fprintf(stderr, "FAIL roundtrip AST mismatch\n");
            return 1;
        }
        h = fnv_u64(h, h1);
        h = fnv_bytes(h, pretty.buf, pretty.len);
    }

    free(doc.buf);
    free(pretty.buf);
    free(arena.buf);
    print_ok("json_parse", h);
    return 0;
}
