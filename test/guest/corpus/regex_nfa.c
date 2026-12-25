// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/* Thompson NFA regex compiler/simulator + recursive backtracker cross-check. */
#include "corpus_common.h"
#include <string.h>

enum {
    OP_LIT = 1, OP_ANY, OP_CLASS, OP_SPLIT, OP_JMP, OP_MATCH
};

typedef struct {
    uint8_t op;
    uint8_t ch;
    uint8_t neg;
    uint8_t cls[16]; /* 128-bit ASCII bitmap */
    int out1;
    int out2;
} Inst;

typedef struct {
    Inst code[256];
    int len;
} Prog;

typedef struct {
    const char *pat;
    size_t pos;
    Prog *prog;
    int err;
} Compiler;

static int emit(Compiler *c, Inst ins) {
    if (c->prog->len >= 256) { c->err = 1; return 0; }
    int idx = c->prog->len++;
    c->prog->code[idx] = ins;
    return idx;
}

static void parse_alt(Compiler *c, int *start_out, int *end_out);

static void parse_atom(Compiler *c, int *s_out, int *e_out) {
    char ch = c->pat[c->pos];
    if (ch == '(') {
        c->pos++;
        parse_alt(c, s_out, e_out);
        if (c->pat[c->pos] == ')') c->pos++;
        else c->err = 2;
        return;
    }
    if (ch == '[') {
        c->pos++;
        Inst ins;
        memset(&ins, 0, sizeof(ins));
        ins.op = OP_CLASS;
        if (c->pat[c->pos] == '^') { ins.neg = 1; c->pos++; }
        while (c->pat[c->pos] && c->pat[c->pos] != ']') {
            unsigned char a = (unsigned char)c->pat[c->pos++];
            if (c->pat[c->pos] == '-' && c->pat[c->pos + 1] && c->pat[c->pos + 1] != ']') {
                c->pos++;
                unsigned char b = (unsigned char)c->pat[c->pos++];
                for (unsigned x = a; x <= b && x < 128; x++) ins.cls[x >> 3] |= (uint8_t)(1u << (x & 7));
            } else if (a < 128) {
                ins.cls[a >> 3] |= (uint8_t)(1u << (a & 7));
            }
        }
        if (c->pat[c->pos] == ']') c->pos++;
        else c->err = 3;
        int id = emit(c, ins);
        *s_out = id;
        *e_out = id;
        return;
    }
    Inst ins;
    memset(&ins, 0, sizeof(ins));
    if (ch == '.') {
        ins.op = OP_ANY;
        c->pos++;
    } else {
        if (ch == '\\' && c->pat[c->pos + 1]) { c->pos++; ch = c->pat[c->pos]; }
        ins.op = OP_LIT;
        ins.ch = (uint8_t)ch;
        c->pos++;
    }
    int id = emit(c, ins);
    *s_out = id;
    *e_out = id;
}

static void parse_quant(Compiler *c, int *s_out, int *e_out) {
    int s, e;
    parse_atom(c, &s, &e);
    if (c->err) return;
    char q = c->pat[c->pos];
    if (q == '*' || q == '+' || q == '?') {
        c->pos++;
        int end_nop = emit(c, (Inst){ .op = OP_JMP, .out1 = -1 });
        if (q == '*') {
            int sp = emit(c, (Inst){ .op = OP_SPLIT, .out1 = s, .out2 = end_nop });
            c->prog->code[e].out1 = sp;
            *s_out = sp;
            *e_out = end_nop;
        } else if (q == '+') {
            int sp = emit(c, (Inst){ .op = OP_SPLIT, .out1 = s, .out2 = end_nop });
            c->prog->code[e].out1 = sp;
            *s_out = s;
            *e_out = end_nop;
        } else {
            int sp = emit(c, (Inst){ .op = OP_SPLIT, .out1 = s, .out2 = end_nop });
            c->prog->code[e].out1 = end_nop;
            *s_out = sp;
            *e_out = end_nop;
        }
    } else {
        *s_out = s;
        *e_out = e;
    }
}

static void parse_concat(Compiler *c, int *s_out, int *e_out) {
    int first = 1, hs = -1, he = -1;
    while (c->pat[c->pos] && c->pat[c->pos] != '|' && c->pat[c->pos] != ')') {
        int s, e;
        parse_quant(c, &s, &e);
        if (c->err) return;
        if (first) { hs = s; he = e; first = 0; }
        else { c->prog->code[he].out1 = s; he = e; }
    }
    if (first) {
        int id = emit(c, (Inst){ .op = OP_JMP, .out1 = -1 });
        hs = he = id;
    }
    *s_out = hs;
    *e_out = he;
}

static void parse_alt(Compiler *c, int *s_out, int *e_out) {
    int ls, le;
    parse_concat(c, &ls, &le);
    while (!c->err && c->pat[c->pos] == '|') {
        c->pos++;
        int rs, re;
        parse_concat(c, &rs, &re);
        int join = emit(c, (Inst){ .op = OP_JMP, .out1 = -1 });
        int sp = emit(c, (Inst){ .op = OP_SPLIT, .out1 = ls, .out2 = rs });
        c->prog->code[le].out1 = join;
        c->prog->code[re].out1 = join;
        ls = sp;
        le = join;
    }
    *s_out = ls;
    *e_out = le;
}

static int compile_regex(const char *pat, Prog *prog) {
    prog->len = 0;
    Compiler c = { pat, 0, prog, 0 };
    int s, e;
    parse_alt(&c, &s, &e);
    if (c.err) return -1;
    int m = emit(&c, (Inst){ .op = OP_MATCH });
    prog->code[e].out1 = m;
    return s;
}

static inline int match_char(const Inst *ins, uint8_t ch) {
    if (ins->op == OP_LIT) return ch == ins->ch;
    if (ins->op == OP_ANY) return ch != '\n';
    if (ins->op == OP_CLASS) {
        int in = (ch < 128) && ((ins->cls[ch >> 3] >> (ch & 7)) & 1);
        return ins->neg ? !in : in;
    }
    return 0;
}

/* Thompson NFA simulation */
typedef struct {
    int states[256];
    int count;
    uint32_t gen[256];
    uint32_t cur_gen;
} StateSet;

static void add_state(const Prog *p, StateSet *set, int pc) {
    if (pc < 0 || set->gen[pc] == set->cur_gen) return;
    set->gen[pc] = set->cur_gen;
    const Inst *ins = &p->code[pc];
    if (ins->op == OP_JMP) {
        add_state(p, set, ins->out1);
    } else if (ins->op == OP_SPLIT) {
        add_state(p, set, ins->out1);
        add_state(p, set, ins->out2);
    } else {
        set->states[set->count++] = pc;
    }
}

static int nfa_match_at(const Prog *p, int start, const char *s, size_t len) {
    StateSet cur = { .count = 0, .cur_gen = 1 };
    StateSet nxt = { .count = 0, .cur_gen = 1 };
    memset(cur.gen, 0, sizeof(cur.gen));
    memset(nxt.gen, 0, sizeof(nxt.gen));
    add_state(p, &cur, start);
    int matched = 0;
    for (size_t i = 0; i <= len; i++) {
        for (int k = 0; k < cur.count; k++) {
            if (p->code[cur.states[k]].op == OP_MATCH) matched = 1;
        }
        if (i == len || cur.count == 0) break;
        nxt.count = 0;
        nxt.cur_gen++;
        uint8_t ch = (uint8_t)s[i];
        for (int k = 0; k < cur.count; k++) {
            const Inst *ins = &p->code[cur.states[k]];
            if (match_char(ins, ch)) add_state(p, &nxt, ins->out1);
        }
        StateSet tmp = cur; cur = nxt; nxt = tmp;
    }
    return matched;
}

static int nfa_search(const Prog *p, int start, const char *s, size_t len) {
    for (size_t i = 0; i <= len; i++) {
        if (nfa_match_at(p, start, s + i, len - i)) return (int)i;
    }
    return -1;
}

/* Backtracking matcher (on bounded-step texts to cross-check NFA) */
static int bt_rec(const Prog *p, int pc, const char *s, size_t pos, size_t len, int *budget) {
    if (--(*budget) <= 0) return -1;
    const Inst *ins = &p->code[pc];
    switch (ins->op) {
        case OP_MATCH: return 1;
        case OP_JMP: return bt_rec(p, ins->out1, s, pos, len, budget);
        case OP_SPLIT: {
            int r = bt_rec(p, ins->out1, s, pos, len, budget);
            if (r != 0) return r;
            return bt_rec(p, ins->out2, s, pos, len, budget);
        }
        case OP_LIT: case OP_ANY: case OP_CLASS:
            if (pos < len && match_char(ins, (uint8_t)s[pos]))
                return bt_rec(p, ins->out1, s, pos + 1, len, budget);
            return 0;
    }
    return 0;
}

static int bt_search(const Prog *p, int start, const char *s, size_t len) {
    for (size_t i = 0; i <= len; i++) {
        int budget = 20000;
        int r = bt_rec(p, start, s, i, len, &budget);
        if (r == 1) return (int)i;
        if (r < 0) return -2;
    }
    return -1;
}

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);
    static const char *patterns[] = {
        "unused",
        "[a-z]+[0-9]+_[A-Z]+",
        "(err|warn|info): [a-z_]+=[0-9]+(\\.[0-9]+)?",
        "([ACGT][ACGT])+TAA(G|A)*",
        "a*b+c?(d|e)+f*",
        "https?://[a-z0-9\\.-]+/[a-zA-Z0-9_/]+",
        "[^0-9]+0x[0-9a-f]+",
        "((ab|cd)+e|fg)+h?",
        "a?a?a?a?a?a?a?a?aaaaaaaa"
    };
    const int npats = (int)(sizeof(patterns)/sizeof(patterns[0])) - 1;
    Prog progs[8];
    int starts[8];
    for (int i = 0; i < npats; i++) {
        starts[i] = compile_regex(patterns[i + 1], &progs[i]);
        if (starts[i] < 0) {
            fprintf(stderr, "FAIL compile pattern %d\n", i);
            return 1;
        }
    }

    uint64_t rng = 0x517cc1b727220a95ULL;
    uint64_t h = fnv_init();
    char text[128];
    int iters = 4 * scale;

    for (int it = 0; it < iters; it++) {
        uint64_t r = splitmix64(&rng);
        int kind = (int)(r % 6);
        int len = 0;
        switch (kind) {
            case 0:
                len = snprintf(text, sizeof(text), "log: %s: key_%u=%u.%u end",
                    (r & 8) ? "warn" : ((r & 16) ? "err" : "info"),
                    (unsigned)((r >> 8) & 31), (unsigned)((r >> 16) & 999), (unsigned)((r >> 28) & 99));
                break;
            case 1: {
                static const char dna[] = "ACGT";
                len = 48;
                for (int i = 0; i < len; i++) text[i] = dna[(splitmix64(&rng) >> 3) & 3];
                if (r & 1) { memcpy(text + 16, "TAA", 3); }
                text[len] = '\0';
                break;
            }
            case 2:
                len = snprintf(text, sizeof(text), "url https://node%u.test.org/api/v%u/item_%x",
                    (unsigned)((r >> 4) & 63), (unsigned)((r >> 12) & 9), (unsigned)((r >> 20) & 0xffff));
                break;
            case 3:
                len = snprintf(text, sizeof(text), "foo%u_BAR addr 0x%06x baz",
                    (unsigned)((r >> 6) & 127), (unsigned)((r >> 18) & 0xffffff));
                break;
            case 4:
                len = snprintf(text, sizeof(text), "xxaabbbcddeff abcdabefgh");
                break;
            default:
                len = snprintf(text, sizeof(text), "zz%saaaaaaaaa", (r & 1) ? "aa" : "");
                break;
        }
        for (int p = 0; p < npats; p++) {
            int r_nfa = nfa_search(&progs[p], starts[p], text, (size_t)len);
            if (p < 7 && (it & 3) == 0) {
                int r_bt = bt_search(&progs[p], starts[p], text, (size_t)len);
                if (r_bt != -2 && r_bt != r_nfa) {
                    fprintf(stderr, "FAIL mismatch pat=%d nfa=%d bt=%d text=%s\n", p, r_nfa, r_bt, text);
                    return 1;
                }
            }
            h = fnv_u64(h, (uint64_t)(r_nfa + 2) * (uint64_t)(p + 1));
        }
    }

    print_ok("regex_nfa", h);
    return 0;
}
