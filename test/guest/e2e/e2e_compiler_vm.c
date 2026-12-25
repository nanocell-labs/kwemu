// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/*
 * Real-world E2E workload: Mini-C compiler & register bytecode VM.
 * Full pipeline: Lexer -> Recursive-descent Parser -> AST ->
 * Constant-folding & algebraic/peephole Optimizer -> Register Bytecode Emitter ->
 * Register VM executing compiled mini-C programs (prime sieve, quicksort,
 * integer matrix multiply, recursive Fibonacci/Ackermann, expression benchmark).
 */
#include "e2e_common.h"

/* ---------------- Lexer ---------------- */

typedef enum {
    TK_EOF = 0, TK_NUM, TK_IDENT,
    TK_FN, TK_LET, TK_IF, TK_ELSE, TK_WHILE, TK_RETURN,
    TK_LPAREN, TK_RPAREN, TK_LBRACE, TK_RBRACE, TK_LBRACK, TK_RBRACK,
    TK_COMMA, TK_SEMI,
    TK_PLUS, TK_MINUS, TK_STAR, TK_SLASH, TK_PERCENT,
    TK_AMP, TK_PIPE, TK_CARET, TK_SHL, TK_SHR,
    TK_EQ, TK_EQEQ, TK_NEQ, TK_LT, TK_LE, TK_GT, TK_GE,
    TK_ANDAND, TK_OROR, TK_BANG
} TokKind;

typedef struct {
    TokKind kind;
    int64_t num;
    const char *start;
    int len;
} Token;

typedef struct {
    const char *src;
    int pos;
    Token cur;
} Lexer;

static int is_alpha(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}
static int is_digit(char c) { return c >= '0' && c <= '9'; }
static int is_alnum(char c) { return is_alpha(c) || is_digit(c); }

static void lex_next(Lexer *l) {
    const char *s = l->src;
    while (1) {
        while (s[l->pos] == ' ' || s[l->pos] == '\t' || s[l->pos] == '\n' || s[l->pos] == '\r')
            l->pos++;
        if (s[l->pos] == '/' && s[l->pos + 1] == '/') {
            while (s[l->pos] && s[l->pos] != '\n') l->pos++;
            continue;
        }
        break;
    }
    int start = l->pos;
    char c = s[l->pos];
    if (!c) { l->cur = (Token){TK_EOF, 0, s + start, 0}; return; }
    if (is_digit(c)) {
        int64_t v = 0;
        while (is_digit(s[l->pos])) { v = v * 10 + (s[l->pos] - '0'); l->pos++; }
        l->cur = (Token){TK_NUM, v, s + start, l->pos - start};
        return;
    }
    if (is_alpha(c)) {
        while (is_alnum(s[l->pos])) l->pos++;
        int len = l->pos - start;
        TokKind k = TK_IDENT;
        if (len == 2 && memcmp(s + start, "fn", 2) == 0) k = TK_FN;
        else if (len == 3 && memcmp(s + start, "let", 3) == 0) k = TK_LET;
        else if (len == 2 && memcmp(s + start, "if", 2) == 0) k = TK_IF;
        else if (len == 4 && memcmp(s + start, "else", 4) == 0) k = TK_ELSE;
        else if (len == 5 && memcmp(s + start, "while", 5) == 0) k = TK_WHILE;
        else if (len == 6 && memcmp(s + start, "return", 6) == 0) k = TK_RETURN;
        l->cur = (Token){k, 0, s + start, len};
        return;
    }
    l->pos++;
    char n = s[l->pos];
    TokKind k = TK_EOF;
    switch (c) {
        case '(': k = TK_LPAREN; break;
        case ')': k = TK_RPAREN; break;
        case '{': k = TK_LBRACE; break;
        case '}': k = TK_RBRACE; break;
        case '[': k = TK_LBRACK; break;
        case ']': k = TK_RBRACK; break;
        case ',': k = TK_COMMA; break;
        case ';': k = TK_SEMI; break;
        case '+': k = TK_PLUS; break;
        case '-': k = TK_MINUS; break;
        case '*': k = TK_STAR; break;
        case '/': k = TK_SLASH; break;
        case '%': k = TK_PERCENT; break;
        case '^': k = TK_CARET; break;
        case '=': if (n == '=') { l->pos++; k = TK_EQEQ; } else k = TK_EQ; break;
        case '!': if (n == '=') { l->pos++; k = TK_NEQ; } else k = TK_BANG; break;
        case '<': if (n == '=') { l->pos++; k = TK_LE; } else if (n == '<') { l->pos++; k = TK_SHL; } else k = TK_LT; break;
        case '>': if (n == '=') { l->pos++; k = TK_GE; } else if (n == '>') { l->pos++; k = TK_SHR; } else k = TK_GT; break;
        case '&': if (n == '&') { l->pos++; k = TK_ANDAND; } else k = TK_AMP; break;
        case '|': if (n == '|') { l->pos++; k = TK_OROR; } else k = TK_PIPE; break;
        default: fprintf(stderr, "lex error char '%c'\n", c); exit(1);
    }
    l->cur = (Token){k, 0, s + start, l->pos - start};
}

/* ---------------- AST ---------------- */

typedef enum {
    ND_NUM, ND_VAR, ND_UNARY, ND_BIN, ND_CALL, ND_LOAD, ND_STORE,
    ND_LET, ND_ASSIGN, ND_IF, ND_WHILE, ND_RETURN, ND_BLOCK, ND_EXPR_STMT
} NodeKind;

typedef struct Node Node;
struct Node {
    NodeKind kind;
    TokKind op;
    int64_t num;
    char name[32];
    Node *a, *b, *c;
    Node *args[8];
    int nargs;
    Node *next;
};

typedef struct {
    char name[32];
    char params[8][32];
    int nparams;
    Node *body;
} FuncAst;

typedef struct {
    Node *pool;
    int used;
    int cap;
} Arena;

static Node *arena_alloc(Arena *ar, NodeKind k) {
    if (ar->used >= ar->cap) { fprintf(stderr, "AST OOM\n"); exit(2); }
    Node *n = &ar->pool[ar->used++];
    memset(n, 0, sizeof(*n));
    n->kind = k;
    return n;
}

typedef struct {
    Lexer lex;
    Arena *ar;
} Parser;

static void expect(Parser *p, TokKind k) {
    if (p->lex.cur.kind != k) {
        fprintf(stderr, "parse error: expected %d got %d at pos %d\n", k, p->lex.cur.kind, p->lex.pos);
        exit(3);
    }
    lex_next(&p->lex);
}

static void copy_ident(char dst[32], Token t) {
    int n = t.len < 31 ? t.len : 31;
    memcpy(dst, t.start, (size_t)n);
    dst[n] = '\0';
}

static Node *parse_expr(Parser *p);
static Node *parse_stmt(Parser *p);

static Node *parse_primary(Parser *p) {
    Token t = p->lex.cur;
    if (t.kind == TK_NUM) {
        lex_next(&p->lex);
        Node *n = arena_alloc(p->ar, ND_NUM);
        n->num = t.num;
        return n;
    }
    if (t.kind == TK_LPAREN) {
        lex_next(&p->lex);
        Node *n = parse_expr(p);
        expect(p, TK_RPAREN);
        return n;
    }
    if (t.kind == TK_IDENT) {
        lex_next(&p->lex);
        if (p->lex.cur.kind == TK_LPAREN) {
            lex_next(&p->lex);
            Node *n = arena_alloc(p->ar, ND_CALL);
            copy_ident(n->name, t);
            while (p->lex.cur.kind != TK_RPAREN) {
                n->args[n->nargs++] = parse_expr(p);
                if (p->lex.cur.kind == TK_COMMA) lex_next(&p->lex);
            }
            expect(p, TK_RPAREN);
            return n;
        }
        if (p->lex.cur.kind == TK_LBRACK) {
            /* Global memory array mem[idx] */
            lex_next(&p->lex);
            Node *idx = parse_expr(p);
            expect(p, TK_RBRACK);
            Node *n = arena_alloc(p->ar, ND_LOAD);
            copy_ident(n->name, t);
            n->a = idx;
            return n;
        }
        Node *n = arena_alloc(p->ar, ND_VAR);
        copy_ident(n->name, t);
        return n;
    }
    fprintf(stderr, "parse_primary unexpected %d\n", t.kind);
    exit(4);
}

static Node *parse_unary(Parser *p) {
    if (p->lex.cur.kind == TK_MINUS || p->lex.cur.kind == TK_BANG) {
        TokKind op = p->lex.cur.kind;
        lex_next(&p->lex);
        Node *n = arena_alloc(p->ar, ND_UNARY);
        n->op = op;
        n->a = parse_unary(p);
        return n;
    }
    return parse_primary(p);
}

static int prec(TokKind k) {
    switch (k) {
        case TK_OROR: return 1;
        case TK_ANDAND: return 2;
        case TK_PIPE: return 3;
        case TK_CARET: return 4;
        case TK_AMP: return 5;
        case TK_EQEQ: case TK_NEQ: return 6;
        case TK_LT: case TK_LE: case TK_GT: case TK_GE: return 7;
        case TK_SHL: case TK_SHR: return 8;
        case TK_PLUS: case TK_MINUS: return 9;
        case TK_STAR: case TK_SLASH: case TK_PERCENT: return 10;
        default: return 0;
    }
}

static Node *parse_bin(Parser *p, int min_p) {
    Node *lhs = parse_unary(p);
    while (1) {
        int pr = prec(p->lex.cur.kind);
        if (pr == 0 || pr < min_p) break;
        TokKind op = p->lex.cur.kind;
        lex_next(&p->lex);
        Node *rhs = parse_bin(p, pr + 1);
        Node *n = arena_alloc(p->ar, ND_BIN);
        n->op = op;
        n->a = lhs;
        n->b = rhs;
        lhs = n;
    }
    return lhs;
}

static Node *parse_expr(Parser *p) { return parse_bin(p, 1); }

static Node *parse_block(Parser *p) {
    expect(p, TK_LBRACE);
    Node *blk = arena_alloc(p->ar, ND_BLOCK);
    Node *tail = NULL;
    while (p->lex.cur.kind != TK_RBRACE && p->lex.cur.kind != TK_EOF) {
        Node *s = parse_stmt(p);
        if (!blk->a) blk->a = s;
        else tail->next = s;
        tail = s;
    }
    expect(p, TK_RBRACE);
    return blk;
}

static Node *parse_stmt(Parser *p) {
    TokKind k = p->lex.cur.kind;
    if (k == TK_LBRACE) return parse_block(p);
    if (k == TK_LET) {
        lex_next(&p->lex);
        Token id = p->lex.cur;
        expect(p, TK_IDENT);
        expect(p, TK_EQ);
        Node *n = arena_alloc(p->ar, ND_LET);
        copy_ident(n->name, id);
        n->a = parse_expr(p);
        expect(p, TK_SEMI);
        return n;
    }
    if (k == TK_IF) {
        lex_next(&p->lex);
        expect(p, TK_LPAREN);
        Node *n = arena_alloc(p->ar, ND_IF);
        n->a = parse_expr(p);
        expect(p, TK_RPAREN);
        n->b = parse_stmt(p);
        if (p->lex.cur.kind == TK_ELSE) {
            lex_next(&p->lex);
            n->c = parse_stmt(p);
        }
        return n;
    }
    if (k == TK_WHILE) {
        lex_next(&p->lex);
        expect(p, TK_LPAREN);
        Node *n = arena_alloc(p->ar, ND_WHILE);
        n->a = parse_expr(p);
        expect(p, TK_RPAREN);
        n->b = parse_stmt(p);
        return n;
    }
    if (k == TK_RETURN) {
        lex_next(&p->lex);
        Node *n = arena_alloc(p->ar, ND_RETURN);
        n->a = parse_expr(p);
        expect(p, TK_SEMI);
        return n;
    }
    if (k == TK_IDENT) {
        Token id = p->lex.cur;
        int save_pos = p->lex.pos;
        Token save_cur = p->lex.cur;
        lex_next(&p->lex);
        if (p->lex.cur.kind == TK_EQ) {
            lex_next(&p->lex);
            Node *n = arena_alloc(p->ar, ND_ASSIGN);
            copy_ident(n->name, id);
            n->a = parse_expr(p);
            expect(p, TK_SEMI);
            return n;
        }
        if (p->lex.cur.kind == TK_LBRACK) {
            lex_next(&p->lex);
            Node *idx = parse_expr(p);
            expect(p, TK_RBRACK);
            if (p->lex.cur.kind == TK_EQ) {
                lex_next(&p->lex);
                Node *val = parse_expr(p);
                expect(p, TK_SEMI);
                Node *n = arena_alloc(p->ar, ND_STORE);
                copy_ident(n->name, id);
                n->a = idx;
                n->b = val;
                return n;
            }
        }
        p->lex.pos = save_pos;
        p->lex.cur = save_cur;
    }
    Node *n = arena_alloc(p->ar, ND_EXPR_STMT);
    n->a = parse_expr(p);
    expect(p, TK_SEMI);
    return n;
}

static int parse_program(Parser *p, FuncAst *funcs, int max_funcs) {
    int nf = 0;
    while (p->lex.cur.kind != TK_EOF) {
        expect(p, TK_FN);
        Token id = p->lex.cur;
        expect(p, TK_IDENT);
        if (nf >= max_funcs) exit(5);
        FuncAst *f = &funcs[nf++];
        memset(f, 0, sizeof(*f));
        copy_ident(f->name, id);
        expect(p, TK_LPAREN);
        while (p->lex.cur.kind != TK_RPAREN) {
            Token pid = p->lex.cur;
            expect(p, TK_IDENT);
            copy_ident(f->params[f->nparams++], pid);
            if (p->lex.cur.kind == TK_COMMA) lex_next(&p->lex);
        }
        expect(p, TK_RPAREN);
        f->body = parse_block(p);
    }
    return nf;
}

/* ---------------- Constant Folding + Algebraic Optimizer ---------------- */

static Node *opt_node(Node *n, int *folds) {
    if (!n) return NULL;
    n->a = opt_node(n->a, folds);
    n->b = opt_node(n->b, folds);
    n->c = opt_node(n->c, folds);
    for (int i = 0; i < n->nargs; i++) n->args[i] = opt_node(n->args[i], folds);
    if (n->kind == ND_BLOCK) {
        for (Node *s = n->a; s; s = s->next) opt_node(s, folds);
        return n;
    }
    if (n->kind == ND_UNARY && n->a && n->a->kind == ND_NUM) {
        int64_t v = n->a->num;
        n->kind = ND_NUM;
        n->num = (n->op == TK_MINUS) ? -v : (v == 0 ? 1 : 0);
        (*folds)++;
        return n;
    }
    if (n->kind == ND_BIN && n->a && n->b) {
        if (n->a->kind == ND_NUM && n->b->kind == ND_NUM) {
            int64_t x = n->a->num, y = n->b->num, r = 0;
            int ok = 1;
            switch (n->op) {
                case TK_PLUS: r = x + y; break;
                case TK_MINUS: r = x - y; break;
                case TK_STAR: r = x * y; break;
                case TK_SLASH: if (y != 0) r = x / y; else ok = 0; break;
                case TK_PERCENT: if (y != 0) r = x % y; else ok = 0; break;
                case TK_AMP: r = x & y; break;
                case TK_PIPE: r = x | y; break;
                case TK_CARET: r = x ^ y; break;
                case TK_SHL: r = x << (y & 63); break;
                case TK_SHR: r = (int64_t)((uint64_t)x >> (y & 63)); break;
                case TK_EQEQ: r = x == y; break;
                case TK_NEQ: r = x != y; break;
                case TK_LT: r = x < y; break;
                case TK_LE: r = x <= y; break;
                case TK_GT: r = x > y; break;
                case TK_GE: r = x >= y; break;
                case TK_ANDAND: r = (x && y); break;
                case TK_OROR: r = (x || y); break;
                default: ok = 0; break;
            }
            if (ok) {
                n->kind = ND_NUM;
                n->num = r;
                (*folds)++;
                return n;
            }
        }
        /* Algebraic simplifications: x + 0, x * 1, x * 0 */
        if (n->op == TK_PLUS && n->b->kind == ND_NUM && n->b->num == 0) { (*folds)++; return n->a; }
        if (n->op == TK_STAR && n->b->kind == ND_NUM && n->b->num == 1) { (*folds)++; return n->a; }
        if (n->op == TK_STAR && n->b->kind == ND_NUM && n->b->num == 0) {
            n->kind = ND_NUM; n->num = 0; (*folds)++; return n;
        }
    }
    return n;
}

/* ---------------- Register Bytecode & Peephole Pass ---------------- */

typedef enum {
    OP_CONST, OP_MOV, OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_MOD,
    OP_AND, OP_OR, OP_XOR, OP_SHL, OP_SHR,
    OP_EQ, OP_NE, OP_LT, OP_LE, OP_GT, OP_GE,
    OP_NEG, OP_NOT, OP_LOAD, OP_STORE,
    OP_JMP, OP_JZ, OP_CALL, OP_RET, OP_NOP
} OpCode;

typedef struct {
    uint8_t op;
    uint8_t dst;
    uint8_t a;
    uint8_t b;
    int32_t imm;
} Insn;

typedef struct {
    Insn code[8192];
    int ncode;
    int func_pc[64];
    int func_nparams[64];
    char func_names[64][32];
    int nfuncs;
} Program;

typedef struct {
    Program *prog;
    char locals[64][32];
    int nlocals;
    int next_reg;
} Compiler;

static int emit(Compiler *c, uint8_t op, uint8_t dst, uint8_t a, uint8_t b, int32_t imm) {
    int idx = c->prog->ncode++;
    c->prog->code[idx] = (Insn){op, dst, a, b, imm};
    return idx;
}

static int find_local(Compiler *c, const char *name) {
    for (int i = 0; i < c->nlocals; i++)
        if (strcmp(c->locals[i], name) == 0) return i;
    fprintf(stderr, "unknown var '%s'\n", name);
    exit(6);
}

static int find_func(Program *p, const char *name) {
    for (int i = 0; i < p->nfuncs; i++)
        if (strcmp(p->func_names[i], name) == 0) return i;
    fprintf(stderr, "unknown func '%s'\n", name);
    exit(7);
}

static int compile_expr(Compiler *c, Node *n, int dst) {
    switch (n->kind) {
        case ND_NUM:
            emit(c, OP_CONST, (uint8_t)dst, 0, 0, (int32_t)n->num);
            return dst;
        case ND_VAR: {
            int r = find_local(c, n->name);
            if (r != dst) emit(c, OP_MOV, (uint8_t)dst, (uint8_t)r, 0, 0);
            return dst;
        }
        case ND_UNARY: {
            int t = compile_expr(c, n->a, dst);
            emit(c, n->op == TK_MINUS ? OP_NEG : OP_NOT, (uint8_t)dst, (uint8_t)t, 0, 0);
            return dst;
        }
        case ND_BIN: {
            if (n->op == TK_ANDAND || n->op == TK_OROR) {
                compile_expr(c, n->a, dst);
                int j = emit(c, OP_JZ, 0, (uint8_t)dst, 0, 0);
                if (n->op == TK_ANDAND) {
                    compile_expr(c, n->b, dst);
                    emit(c, OP_NOT, (uint8_t)dst, (uint8_t)dst, 0, 0);
                    emit(c, OP_NOT, (uint8_t)dst, (uint8_t)dst, 0, 0);
                    c->prog->code[j].imm = c->prog->ncode;
                } else {
                    emit(c, OP_CONST, (uint8_t)dst, 0, 0, 1);
                    int jend = emit(c, OP_JMP, 0, 0, 0, 0);
                    c->prog->code[j].imm = c->prog->ncode;
                    compile_expr(c, n->b, dst);
                    emit(c, OP_NOT, (uint8_t)dst, (uint8_t)dst, 0, 0);
                    emit(c, OP_NOT, (uint8_t)dst, (uint8_t)dst, 0, 0);
                    c->prog->code[jend].imm = c->prog->ncode;
                }
                return dst;
            }
            int ra = c->next_reg++;
            int rb = c->next_reg++;
            compile_expr(c, n->a, ra);
            compile_expr(c, n->b, rb);
            uint8_t op = OP_ADD;
            switch (n->op) {
                case TK_PLUS: op = OP_ADD; break;
                case TK_MINUS: op = OP_SUB; break;
                case TK_STAR: op = OP_MUL; break;
                case TK_SLASH: op = OP_DIV; break;
                case TK_PERCENT: op = OP_MOD; break;
                case TK_AMP: op = OP_AND; break;
                case TK_PIPE: op = OP_OR; break;
                case TK_CARET: op = OP_XOR; break;
                case TK_SHL: op = OP_SHL; break;
                case TK_SHR: op = OP_SHR; break;
                case TK_EQEQ: op = OP_EQ; break;
                case TK_NEQ: op = OP_NE; break;
                case TK_LT: op = OP_LT; break;
                case TK_LE: op = OP_LE; break;
                case TK_GT: op = OP_GT; break;
                case TK_GE: op = OP_GE; break;
                default: exit(8);
            }
            emit(c, op, (uint8_t)dst, (uint8_t)ra, (uint8_t)rb, 0);
            c->next_reg -= 2;
            return dst;
        }
        case ND_LOAD: {
            int ri = c->next_reg++;
            compile_expr(c, n->a, ri);
            emit(c, OP_LOAD, (uint8_t)dst, (uint8_t)ri, 0, 0);
            c->next_reg--;
            return dst;
        }
        case ND_CALL: {
            int fid = find_func(c->prog, n->name);
            int base = c->next_reg;
            c->next_reg += n->nargs;
            for (int i = 0; i < n->nargs; i++) {
                compile_expr(c, n->args[i], base + i);
            }
            emit(c, OP_CALL, (uint8_t)dst, (uint8_t)base, (uint8_t)n->nargs, fid);
            c->next_reg = base;
            return dst;
        }
        default: exit(9);
    }
}

static void compile_stmt(Compiler *c, Node *n) {
    switch (n->kind) {
        case ND_BLOCK:
            for (Node *s = n->a; s; s = s->next) compile_stmt(c, s);
            break;
        case ND_LET: {
            int r = c->nlocals++;
            strcpy(c->locals[r], n->name);
            if (c->next_reg <= r) c->next_reg = r + 1;
            compile_expr(c, n->a, r);
            break;
        }
        case ND_ASSIGN: {
            int r = find_local(c, n->name);
            compile_expr(c, n->a, r);
            break;
        }
        case ND_STORE: {
            int ri = c->next_reg++;
            int rv = c->next_reg++;
            compile_expr(c, n->a, ri);
            compile_expr(c, n->b, rv);
            emit(c, OP_STORE, 0, (uint8_t)ri, (uint8_t)rv, 0);
            c->next_reg -= 2;
            break;
        }
        case ND_IF: {
            int rc = c->next_reg++;
            compile_expr(c, n->a, rc);
            c->next_reg--;
            int jz = emit(c, OP_JZ, 0, (uint8_t)rc, 0, 0);
            compile_stmt(c, n->b);
            if (n->c) {
                int jend = emit(c, OP_JMP, 0, 0, 0, 0);
                c->prog->code[jz].imm = c->prog->ncode;
                compile_stmt(c, n->c);
                c->prog->code[jend].imm = c->prog->ncode;
            } else {
                c->prog->code[jz].imm = c->prog->ncode;
            }
            break;
        }
        case ND_WHILE: {
            int start = c->prog->ncode;
            int rc = c->next_reg++;
            compile_expr(c, n->a, rc);
            c->next_reg--;
            int jz = emit(c, OP_JZ, 0, (uint8_t)rc, 0, 0);
            compile_stmt(c, n->b);
            emit(c, OP_JMP, 0, 0, 0, start);
            c->prog->code[jz].imm = c->prog->ncode;
            break;
        }
        case ND_RETURN: {
            int rv = c->next_reg++;
            compile_expr(c, n->a, rv);
            emit(c, OP_RET, 0, (uint8_t)rv, 0, 0);
            c->next_reg--;
            break;
        }
        case ND_EXPR_STMT: {
            int rt = c->next_reg++;
            compile_expr(c, n->a, rt);
            c->next_reg--;
            break;
        }
        default: exit(10);
    }
}

static int peephole_pass(Program *p) {
    int opts = 0;
    for (int i = 0; i < p->ncode; i++) {
        Insn *in = &p->code[i];
        /* Eliminate self-MOV */
        if (in->op == OP_MOV && in->dst == in->a) {
            in->op = OP_NOP;
            opts++;
        }
        /* Thread JMP-to-JMP */
        if ((in->op == OP_JMP || in->op == OP_JZ) && in->imm >= 0 && in->imm < p->ncode) {
            if (p->code[in->imm].op == OP_JMP) {
                in->imm = p->code[in->imm].imm;
                opts++;
            }
        }
    }
    return opts;
}

/* ---------------- Register VM ---------------- */

typedef struct {
    int64_t mem[65536];
    int64_t regs[256 * 64];
    int ret_pc[256];
    uint8_t ret_dst[256];
    uint64_t steps;
} VM;

static int64_t vm_run(VM *vm, const Program *p, int entry_fid, int64_t arg0) {
    int fp = 0;
    int sp_frame = 0;
    int pc = p->func_pc[entry_fid];
    vm->regs[0] = arg0;
    const Insn *code = p->code;

    while (1) {
        const Insn ins = code[pc++];
        int64_t *r = &vm->regs[fp];
        vm->steps++;
        switch (ins.op) {
            case OP_NOP: break;
            case OP_CONST: r[ins.dst] = ins.imm; break;
            case OP_MOV: r[ins.dst] = r[ins.a]; break;
            case OP_ADD: r[ins.dst] = r[ins.a] + r[ins.b]; break;
            case OP_SUB: r[ins.dst] = r[ins.a] - r[ins.b]; break;
            case OP_MUL: r[ins.dst] = r[ins.a] * r[ins.b]; break;
            case OP_DIV: r[ins.dst] = r[ins.b] ? (r[ins.a] / r[ins.b]) : 0; break;
            case OP_MOD: r[ins.dst] = r[ins.b] ? (r[ins.a] % r[ins.b]) : 0; break;
            case OP_AND: r[ins.dst] = r[ins.a] & r[ins.b]; break;
            case OP_OR:  r[ins.dst] = r[ins.a] | r[ins.b]; break;
            case OP_XOR: r[ins.dst] = r[ins.a] ^ r[ins.b]; break;
            case OP_SHL: r[ins.dst] = r[ins.a] << (r[ins.b] & 63); break;
            case OP_SHR: r[ins.dst] = (int64_t)((uint64_t)r[ins.a] >> (r[ins.b] & 63)); break;
            case OP_EQ:  r[ins.dst] = (r[ins.a] == r[ins.b]); break;
            case OP_NE:  r[ins.dst] = (r[ins.a] != r[ins.b]); break;
            case OP_LT:  r[ins.dst] = (r[ins.a] < r[ins.b]); break;
            case OP_LE:  r[ins.dst] = (r[ins.a] <= r[ins.b]); break;
            case OP_GT:  r[ins.dst] = (r[ins.a] > r[ins.b]); break;
            case OP_GE:  r[ins.dst] = (r[ins.a] >= r[ins.b]); break;
            case OP_NEG: r[ins.dst] = -r[ins.a]; break;
            case OP_NOT: r[ins.dst] = (r[ins.a] == 0); break;
            case OP_LOAD: r[ins.dst] = vm->mem[r[ins.a] & 65535]; break;
            case OP_STORE: vm->mem[r[ins.a] & 65535] = r[ins.b]; break;
            case OP_JMP: pc = ins.imm; break;
            case OP_JZ: if (r[ins.a] == 0) pc = ins.imm; break;
            case OP_CALL: {
                int new_fp = fp + 64;
                vm->ret_pc[sp_frame] = pc;
                vm->ret_dst[sp_frame] = ins.dst;
                sp_frame++;
                for (int i = 0; i < ins.b; i++) vm->regs[new_fp + i] = r[ins.a + i];
                fp = new_fp;
                pc = p->func_pc[ins.imm];
                break;
            }
            case OP_RET: {
                int64_t v = r[ins.a];
                if (sp_frame == 0) return v;
                sp_frame--;
                fp -= 64;
                vm->regs[fp + vm->ret_dst[sp_frame]] = v;
                pc = vm->ret_pc[sp_frame];
                break;
            }
            default: exit(11);
        }
    }
}

/* Mini-C benchmark program compiled from source -> AST -> opt -> bytecode -> VM */
static const char *kMiniCSource =
"fn sieve(n) {\n"
"  let i = 0;\n"
"  while (i <= n) { m[i] = 1; i = i + 1; }\n"
"  m[0] = 0; m[1] = 0;\n"
"  let p = 2;\n"
"  while (p * p <= n) {\n"
"    if (m[p] != 0) {\n"
"      let k = p * p;\n"
"      while (k <= n) { m[k] = 0; k = k + p; }\n"
"    }\n"
"    p = p + 1;\n"
"  }\n"
"  let cnt = 0; let sum = 0; let j = 2;\n"
"  while (j <= n) {\n"
"    if (m[j] != 0) { cnt = cnt + 1; sum = sum + j; }\n"
"    j = j + 1;\n"
"  }\n"
"  return cnt * 1000003 + sum;\n"
"}\n"
"fn qsort(lo, hi) {\n"
"  if (lo >= hi) { return 0; }\n"
"  let piv = m[(lo + hi) / 2];\n"
"  let i = lo; let j = hi;\n"
"  while (i <= j) {\n"
"    while (m[i] < piv) { i = i + 1; }\n"
"    while (m[j] > piv) { j = j - 1; }\n"
"    if (i <= j) {\n"
"      let tmp = m[i]; m[i] = m[j]; m[j] = tmp;\n"
"      i = i + 1; j = j - 1;\n"
"    }\n"
"  }\n"
"  if (lo < j) { qsort(lo, j); }\n"
"  if (i < hi) { qsort(i, hi); }\n"
"  return 0;\n"
"}\n"
"fn sort_bench(base, n) {\n"
"  let s = 1234567; let i = 0;\n"
"  while (i < n) {\n"
"    s = (s * 1103515245 + 12345) & 2147483647;\n"
"    m[base + i] = s % 100000;\n"
"    i = i + 1;\n"
"  }\n"
"  qsort(base, base + n - 1);\n"
"  let h = 0; let k = 0;\n"
"  while (k < n) {\n"
"    if (k > 0 && m[base + k - 1] > m[base + k]) { return -1; }\n"
"    h = ((h * 131) ^ m[base + k]) & 2147483647;\n"
"    k = k + 1;\n"
"  }\n"
"  return h;\n"
"}\n"
"fn matmul(n) {\n"
"  let a0 = 8192; let b0 = 16384; let c0 = 24576;\n"
"  let i = 0;\n"
"  while (i < n) {\n"
"    let j = 0;\n"
"    while (j < n) {\n"
"      m[a0 + i * n + j] = ((i * 7 + j * 13 + 3) % 29) - 14;\n"
"      m[b0 + i * n + j] = ((i * 11 + j * 5 + 1) % 31) - 15;\n"
"      j = j + 1;\n"
"    }\n"
"    i = i + 1;\n"
"  }\n"
"  let acc = 0; let r = 0;\n"
"  while (r < n) {\n"
"    let c = 0;\n"
"    while (c < n) {\n"
"      let sum = 0; let k = 0;\n"
"      while (k < n) {\n"
"        sum = sum + m[a0 + r * n + k] * m[b0 + k * n + c];\n"
"        k = k + 1;\n"
"      }\n"
"      m[c0 + r * n + c] = sum;\n"
"      acc = (acc * 33 + sum) & 2147483647;\n"
"      c = c + 1;\n"
"    }\n"
"    r = r + 1;\n"
"  }\n"
"  return acc;\n"
"}\n"
"fn fib(n) {\n"
"  if (n < 2) { return n; }\n"
"  return fib(n - 1) + fib(n - 2);\n"
"}\n"
"fn expr_eval(iters) {\n"
"  let x = (10 + 20 * 3) - (100 / 5) + 0;\n"
"  let acc = 0; let i = 0;\n"
"  while (i < iters) {\n"
"    let y = (x * 1 + i) ^ ((i << 2) + (i >> 1));\n"
"    acc = (acc + (y % 997) + (y & 255)) & 2147483647;\n"
"    x = (x + 7 + 0) & 65535;\n"
"    i = i + 1;\n"
"  }\n"
"  return acc;\n"
"}\n"
"fn main(scale) {\n"
"  let r1 = sieve(1800);\n"
"  let r2 = sort_bench(4096, 600);\n"
"  let r3 = matmul(24);\n"
"  let r4 = fib(18);\n"
"  let r5 = expr_eval(2500);\n"
"  let h = (r1 ^ (r2 * 3) ^ (r3 * 5) ^ (r4 * 7) ^ (r5 * 11)) & 2147483647;\n"
"  let k = 1;\n"
"  while (k < scale) {\n"
"    let s1 = sieve(1800);\n"
"    let s2 = sort_bench(4096, 600);\n"
"    let s3 = matmul(24);\n"
"    let s4 = fib(18);\n"
"    let s5 = expr_eval(2500);\n"
"    h = ((h * 131) ^ s1 ^ s2 ^ s3 ^ s4 ^ s5) & 2147483647;\n"
"    k = k + 1;\n"
"  }\n"
"  return h;\n"
"}\n";

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);

    Arena arena;
    arena.cap = 4096;
    arena.used = 0;
    arena.pool = (Node *)malloc(sizeof(Node) * (size_t)arena.cap);
    Program *prog = (Program *)calloc(1, sizeof(Program));
    VM *vm = (VM *)calloc(1, sizeof(VM));
    if (!arena.pool || !prog || !vm) return 1;

    uint64_t h = fnv_init();
    int folds = 0, peep = 0;

    /* Recompile + optimize multiple times to exercise compiler frontend & optimizer too */
    int compile_reps = 4 * scale;
    for (int rep = 0; rep < compile_reps; rep++) {
        arena.used = 0;
        memset(prog, 0, sizeof(*prog));
        Parser parser = { { kMiniCSource, 0, {0} }, &arena };
        lex_next(&parser.lex);

        FuncAst funcs[32];
        int nf = parse_program(&parser, funcs, 32);
        int rep_folds = 0;
        for (int i = 0; i < nf; i++) opt_node(funcs[i].body, &rep_folds);

        prog->nfuncs = nf;
        for (int i = 0; i < nf; i++) {
            strcpy(prog->func_names[i], funcs[i].name);
            prog->func_nparams[i] = funcs[i].nparams;
        }
        for (int i = 0; i < nf; i++) {
            Compiler comp;
            memset(&comp, 0, sizeof(comp));
            comp.prog = prog;
            prog->func_pc[i] = prog->ncode;
            for (int p = 0; p < funcs[i].nparams; p++) {
                strcpy(comp.locals[comp.nlocals++], funcs[i].params[p]);
            }
            comp.next_reg = comp.nlocals;
            compile_stmt(&comp, funcs[i].body);
            emit(&comp, OP_CONST, 0, 0, 0, 0);
            emit(&comp, OP_RET, 0, 0, 0, 0);
        }
        int rep_peep = peephole_pass(prog);
        if (rep == 0) { folds = rep_folds; peep = rep_peep; }
    }

    int entry = find_func(prog, "main");
    int64_t vm_res = vm_run(vm, prog, entry, scale);
    if (vm_res < 0) return 20;

    /* Sanity check fib(18) == 2584 */
    int64_t f18 = vm_run(vm, prog, find_func(prog, "fib"), 18);
    if (f18 != 2584) {
        fprintf(stderr, "e2e_compiler_vm: fib(18) mismatch: %lld\n", (long long)f18);
        return 21;
    }

    h = fnv_i64(h, vm_res);
    h = fnv_u64(h, vm->steps);
    h = fnv_u64(h, (uint64_t)prog->ncode);
    h = fnv_u64(h, (uint64_t)folds);
    h = fnv_u64(h, (uint64_t)peep);

    free(vm);
    free(prog);
    free(arena.pool);

    print_ok("e2e_compiler_vm", h);
    return 0;
}
