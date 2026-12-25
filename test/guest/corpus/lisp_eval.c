// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/* Mini S-expression Lisp interpreter with lexical closures, recursion & mark-sweep GC. */
#include "corpus_common.h"
#include <ctype.h>
#include <string.h>

typedef enum { T_FREE = 0, T_NIL, T_INT, T_SYM, T_CONS, T_PRIM, T_CLOS } Tag;

typedef struct Obj Obj;
typedef Obj *(*PrimFn)(Obj *args);

struct Obj {
    uint8_t tag;
    uint8_t mark;
    union {
        int64_t num;
        int sym_id;
        struct { Obj *car, *cdr; } pair;
        struct { Obj *params, *body, *env; } clos;
        PrimFn prim;
    } u;
    Obj *next_free;
};

#define HEAP_CAP 32768
static Obj heap[HEAP_CAP];
static Obj *free_list = NULL;
static Obj NIL_OBJ = { .tag = T_NIL, .mark = 1 };
static Obj *NIL = &NIL_OBJ;

/* Symbol intern table */
static char syms[256][32];
static int n_syms = 0;

static int intern(const char *s) {
    for (int i = 0; i < n_syms; i++) if (strcmp(syms[i], s) == 0) return i;
    int id = n_syms++;
    strncpy(syms[id], s, 31);
    syms[id][31] = '\0';
    return id;
}

/* Explicit GC root stack */
static Obj *roots[4096];
static int root_top = 0;
static Obj *g_env = NULL;
static uint64_t gc_runs = 0;

#define PUSH_ROOT(x) (roots[root_top++] = (x))
#define POP_ROOTS(n) (root_top -= (n))

static void gc_mark(Obj *o) {
    if (!o || o == NIL || o->mark) return;
    o->mark = 1;
    if (o->tag == T_CONS) {
        gc_mark(o->u.pair.car);
        gc_mark(o->u.pair.cdr);
    } else if (o->tag == T_CLOS) {
        gc_mark(o->u.clos.params);
        gc_mark(o->u.clos.body);
        gc_mark(o->u.clos.env);
    }
}

static void gc_collect(void) {
    gc_runs++;
    gc_mark(g_env);
    for (int i = 0; i < root_top; i++) gc_mark(roots[i]);
    free_list = NULL;
    for (int i = 0; i < HEAP_CAP; i++) {
        if (heap[i].mark) {
            heap[i].mark = 0;
        } else {
            heap[i].tag = T_FREE;
            heap[i].next_free = free_list;
            free_list = &heap[i];
        }
    }
}

static Obj *alloc_obj(Tag tag) {
    if (!free_list) {
        gc_collect();
        if (!free_list) { fprintf(stderr, "FAIL lisp OOM\n"); exit(2); }
    }
    Obj *o = free_list;
    free_list = o->next_free;
    memset(o, 0, sizeof(*o));
    o->tag = (uint8_t)tag;
    return o;
}

static Obj *mk_int(int64_t v) { Obj *o = alloc_obj(T_INT); o->u.num = v; return o; }
static Obj *mk_sym(int id) { Obj *o = alloc_obj(T_SYM); o->u.sym_id = id; return o; }
static Obj *mk_cons(Obj *a, Obj *d) {
    PUSH_ROOT(a); PUSH_ROOT(d);
    Obj *o = alloc_obj(T_CONS);
    o->u.pair.car = a; o->u.pair.cdr = d;
    POP_ROOTS(2);
    return o;
}
static Obj *mk_clos(Obj *p, Obj *b, Obj *e) {
    PUSH_ROOT(p); PUSH_ROOT(b); PUSH_ROOT(e);
    Obj *o = alloc_obj(T_CLOS);
    o->u.clos.params = p; o->u.clos.body = b; o->u.clos.env = e;
    POP_ROOTS(3);
    return o;
}

/* Parser */
typedef struct { const char *s; size_t pos; } Reader;
static void skip_ws(Reader *r) {
    while (r->s[r->pos]) {
        char c = r->s[r->pos];
        if (c == ';') { while (r->s[r->pos] && r->s[r->pos] != '\n') r->pos++; }
        else if (isspace((unsigned char)c)) r->pos++;
        else break;
    }
}
static Obj *read_expr(Reader *r);
static Obj *read_list(Reader *r) {
    skip_ws(r);
    if (r->s[r->pos] == ')') { r->pos++; return NIL; }
    Obj *head = read_expr(r);
    PUSH_ROOT(head);
    Obj *tail = read_list(r);
    POP_ROOTS(1);
    return mk_cons(head, tail);
}
static Obj *read_expr(Reader *r) {
    skip_ws(r);
    char c = r->s[r->pos];
    if (!c) return NIL;
    if (c == '(') { r->pos++; return read_list(r); }
    char tok[32]; int n = 0;
    while (r->s[r->pos] && !isspace((unsigned char)r->s[r->pos]) && r->s[r->pos] != '(' && r->s[r->pos] != ')') {
        if (n < 31) tok[n++] = r->s[r->pos];
        r->pos++;
    }
    tok[n] = '\0';
    if (strcmp(tok, "nil") == 0) return NIL;
    if (isdigit((unsigned char)tok[0]) || (tok[0] == '-' && isdigit((unsigned char)tok[1]))) {
        return mk_int(strtoll(tok, NULL, 10));
    }
    return mk_sym(intern(tok));
}

/* Pre-interned special forms */
static int S_QUOTE, S_IF, S_DEF, S_LAMBDA, S_BEGIN, S_LET;

static Obj *env_lookup(Obj *env, int sym) {
    for (Obj *e = env; e != NIL; e = e->u.pair.cdr) {
        Obj *b = e->u.pair.car;
        if (b->u.pair.car->u.sym_id == sym) return b->u.pair.cdr;
    }
    if (env != g_env) {
        for (Obj *e = g_env; e != NIL; e = e->u.pair.cdr) {
            Obj *b = e->u.pair.car;
            if (b->u.pair.car->u.sym_id == sym) return b->u.pair.cdr;
        }
    }
    return NIL;
}

static Obj *env_bind(Obj *env, int sym, Obj *val) {
    PUSH_ROOT(env); PUSH_ROOT(val);
    Obj *s = mk_sym(sym);
    Obj *b = mk_cons(s, val);
    Obj *ne = mk_cons(b, env);
    POP_ROOTS(2);
    return ne;
}

static Obj *eval(Obj *expr, Obj *env);

static Obj *eval_list(Obj *list, Obj *env) {
    if (list == NIL) return NIL;
    PUSH_ROOT(list); PUSH_ROOT(env);
    Obj *a = eval(list->u.pair.car, env);
    PUSH_ROOT(a);
    Obj *d = eval_list(list->u.pair.cdr, env);
    POP_ROOTS(3);
    return mk_cons(a, d);
}

static Obj *eval(Obj *expr, Obj *env) {
tail:
    if (expr == NIL || expr->tag == T_INT || expr->tag == T_PRIM || expr->tag == T_CLOS) return expr;
    if (expr->tag == T_SYM) return env_lookup(env, expr->u.sym_id);
    if (expr->tag != T_CONS) return NIL;

    Obj *op = expr->u.pair.car;
    Obj *args = expr->u.pair.cdr;
    if (op->tag == T_SYM) {
        int id = op->u.sym_id;
        if (id == S_QUOTE) return args->u.pair.car;
        if (id == S_IF) {
            PUSH_ROOT(args); PUSH_ROOT(env);
            Obj *cond = eval(args->u.pair.car, env);
            POP_ROOTS(2);
            Obj *tbr = args->u.pair.cdr->u.pair.car;
            Obj *fbr = args->u.pair.cdr->u.pair.cdr->u.pair.car;
            expr = (cond != NIL && !(cond->tag == T_INT && cond->u.num == 0)) ? tbr : fbr;
            goto tail;
        }
        if (id == S_DEF) {
            int s = args->u.pair.car->u.sym_id;
            PUSH_ROOT(env);
            Obj *v = eval(args->u.pair.cdr->u.pair.car, env);
            POP_ROOTS(1);
            g_env = env_bind(g_env, s, v);
            return v;
        }
        if (id == S_LAMBDA) {
            return mk_clos(args->u.pair.car, args->u.pair.cdr->u.pair.car, env);
        }
        if (id == S_BEGIN) {
            Obj *cur = args;
            while (cur->u.pair.cdr != NIL) {
                PUSH_ROOT(cur); PUSH_ROOT(env);
                (void)eval(cur->u.pair.car, env);
                POP_ROOTS(2);
                cur = cur->u.pair.cdr;
            }
            expr = cur->u.pair.car;
            goto tail;
        }
        if (id == S_LET) {
            Obj *binds = args->u.pair.car;
            Obj *body = args->u.pair.cdr->u.pair.car;
            Obj *nenv = env;
            PUSH_ROOT(binds); PUSH_ROOT(body); PUSH_ROOT(env);
            for (Obj *b = binds; b != NIL; b = b->u.pair.cdr) {
                PUSH_ROOT(nenv);
                Obj *val = eval(b->u.pair.car->u.pair.cdr->u.pair.car, env);
                nenv = env_bind(nenv, b->u.pair.car->u.pair.car->u.sym_id, val);
                POP_ROOTS(1);
            }
            POP_ROOTS(3);
            expr = body; env = nenv;
            goto tail;
        }
    }

    PUSH_ROOT(args); PUSH_ROOT(env);
    Obj *fn = eval(op, env);
    PUSH_ROOT(fn);
    Obj *ev_args = eval_list(args, env);
    POP_ROOTS(3);

    if (fn->tag == T_PRIM) return fn->u.prim(ev_args);
    if (fn->tag == T_CLOS) {
        Obj *nenv = fn->u.clos.env;
        Obj *p = fn->u.clos.params;
        Obj *a = ev_args;
        PUSH_ROOT(fn); PUSH_ROOT(a);
        while (p != NIL && a != NIL) {
            PUSH_ROOT(nenv); PUSH_ROOT(p);
            nenv = env_bind(nenv, p->u.pair.car->u.sym_id, a->u.pair.car);
            POP_ROOTS(2);
            p = p->u.pair.cdr;
            a = a->u.pair.cdr;
        }
        POP_ROOTS(2);
        expr = fn->u.clos.body;
        env = nenv;
        goto tail;
    }
    return NIL;
}

/* Primitives */
static Obj *p_add(Obj *a) { return mk_int(a->u.pair.car->u.num + a->u.pair.cdr->u.pair.car->u.num); }
static Obj *p_sub(Obj *a) { return mk_int(a->u.pair.car->u.num - a->u.pair.cdr->u.pair.car->u.num); }
static Obj *p_mul(Obj *a) { return mk_int(a->u.pair.car->u.num * a->u.pair.cdr->u.pair.car->u.num); }
static Obj *p_mod(Obj *a) { int64_t d = a->u.pair.cdr->u.pair.car->u.num; return mk_int(d ? a->u.pair.car->u.num % d : 0); }
static Obj *p_lt(Obj *a)  { return mk_int(a->u.pair.car->u.num < a->u.pair.cdr->u.pair.car->u.num ? 1 : 0); }
static Obj *p_eq(Obj *a)  { return mk_int(a->u.pair.car->u.num == a->u.pair.cdr->u.pair.car->u.num ? 1 : 0); }
static Obj *p_cons(Obj *a){ return mk_cons(a->u.pair.car, a->u.pair.cdr->u.pair.car); }
static Obj *p_car(Obj *a) { return a->u.pair.car->u.pair.car; }
static Obj *p_cdr(Obj *a) { return a->u.pair.car->u.pair.cdr; }
static Obj *p_null(Obj *a){ return mk_int(a->u.pair.car == NIL ? 1 : 0); }

static void reg_prim(const char *name, PrimFn fn) {
    Obj *p = alloc_obj(T_PRIM);
    p->u.prim = fn;
    g_env = env_bind(g_env, intern(name), p);
}

static const char *LISP_PROGRAM =
    "(begin"
    "  (def tak (lambda (x y z)"
    "    (if (< y x)"
    "      (tak (tak (- x 1) y z) (tak (- y 1) z x) (tak (- z 1) x y))"
    "      z)))"
    "  (def range (lambda (n acc)"
    "    (if (== n 0) acc (range (- n 1) (cons n acc)))))"
    "  (def map (lambda (f xs)"
    "    (if (null? xs) nil (cons (f (car xs)) (map f (cdr xs))))))"
    "  (def filter (lambda (p xs)"
    "    (if (null? xs) nil"
    "      (if (p (car xs)) (cons (car xs) (filter p (cdr xs))) (filter p (cdr xs))))))"
    "  (def foldl (lambda (f acc xs)"
    "    (if (null? xs) acc (foldl f (f acc (car xs)) (cdr xs)))))"
    "  (def append (lambda (a b)"
    "    (if (null? a) b (cons (car a) (append (cdr a) b)))))"
    "  (def qsort (lambda (xs)"
    "    (if (null? xs) nil"
    "      (let ((piv (car xs)) (rest (cdr xs)))"
    "        (append (qsort (filter (lambda (x) (< x piv)) rest))"
    "                (cons piv (qsort (filter (lambda (x) (if (< x piv) 0 1)) rest))))))))"
    "  (def mk-adder (lambda (k) (lambda (x) (+ x k))))"
    "  (def work (lambda (seed)"
    "    (let ((xs (map (lambda (i) (% (+ (* i 37) seed) 97)) (range 40 nil)))"
    "          (add5 (mk-adder 5)))"
    "      (+ (tak 10 5 2)"
    "         (foldl (lambda (acc v) (+ (* acc 3) (add5 v))) 0 (qsort xs))))))"
    "  0)";

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);
    for (int i = 0; i < HEAP_CAP; i++) {
        heap[i].tag = T_FREE;
        heap[i].next_free = free_list;
        free_list = &heap[i];
    }
    S_QUOTE = intern("quote");
    S_IF = intern("if");
    S_DEF = intern("def");
    S_LAMBDA = intern("lambda");
    S_BEGIN = intern("begin");
    S_LET = intern("let");

    g_env = NIL;
    reg_prim("+", p_add); reg_prim("-", p_sub); reg_prim("*", p_mul); reg_prim("%", p_mod);
    reg_prim("<", p_lt);  reg_prim("==", p_eq);
    reg_prim("cons", p_cons); reg_prim("car", p_car); reg_prim("cdr", p_cdr); reg_prim("null?", p_null);

    Reader rd = { LISP_PROGRAM, 0 };
    Obj *prog = read_expr(&rd);
    PUSH_ROOT(prog);
    (void)eval(prog, g_env);
    POP_ROOTS(1);

    /* Verify tak(10,5,2) == 5 */
    Reader rt = { "(tak 10 5 2)", 0 };
    Obj *te = read_expr(&rt);
    Obj *tr = eval(te, g_env);
    if (tr->tag != T_INT || tr->u.num != 5) {
        fprintf(stderr, "FAIL tak=%lld\n", (long long)tr->u.num);
        return 1;
    }

    uint64_t h = fnv_init();
    for (int i = 0; i < 4 * scale; i++) {
        char expr[64];
        snprintf(expr, sizeof(expr), "(work %d)", i * 17 + 3);
        Reader r2 = { expr, 0 };
        Obj *e = read_expr(&r2);
        PUSH_ROOT(e);
        Obj *res = eval(e, g_env);
        POP_ROOTS(1);
        if (res->tag != T_INT) { fprintf(stderr, "FAIL eval tag\n"); return 1; }
        h = fnv_u64(h, (uint64_t)res->u.num);
    }
    h = fnv_u64(h, gc_runs > 0 ? 1 : 0);

    print_ok("lisp_eval", h);
    return 0;
}
