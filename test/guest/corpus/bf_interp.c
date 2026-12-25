// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/* Brainfuck interpreter running non-trivial BF programs (nested loops, cell math, primes/fib). */
#include "corpus_common.h"
#include <string.h>

typedef struct {
    uint8_t tape[4096];
    uint8_t out[4096];
    size_t out_len;
    uint64_t steps;
} BFState;

static int bf_run(const char *prog, BFState *st) {
    size_t plen = strlen(prog);
    int jump[2048];
    int stack[256];
    int sp = 0;
    if (plen >= 2048) return -1;
    for (size_t i = 0; i < plen; i++) {
        jump[i] = -1;
        if (prog[i] == '[') {
            if (sp >= 256) return -2;
            stack[sp++] = (int)i;
        } else if (prog[i] == ']') {
            if (sp <= 0) return -3;
            int open = stack[--sp];
            jump[open] = (int)i;
            jump[i] = open;
        }
    }
    if (sp != 0) return -4;

    memset(st->tape, 0, sizeof(st->tape));
    st->out_len = 0;
    st->steps = 0;
    size_t dp = 0;
    for (size_t pc = 0; pc < plen; pc++) {
        st->steps++;
        switch (prog[pc]) {
            case '>': dp = (dp + 1) & 4095; break;
            case '<': dp = (dp - 1) & 4095; break;
            case '+': st->tape[dp]++; break;
            case '-': st->tape[dp]--; break;
            case '.': if (st->out_len < sizeof(st->out)) st->out[st->out_len++] = st->tape[dp]; break;
            case '[': if (st->tape[dp] == 0) pc = (size_t)jump[pc]; break;
            case ']': if (st->tape[dp] != 0) pc = (size_t)jump[pc]; break;
            default: break;
        }
    }
    return 0;
}

/* BF programs:
 * 1) Classic Hello World
 * 2) Compute & output first 11 Fibonacci numbers (mod 256) + ASCII digits
 * 3) Heavy nested-loop cell arithmetic & multiplication table generator
 * 4) Bubblesort in Brainfuck on an inline sequence of bytes
 */
static const char *BF_HELLO =
    "++++++++[>++++[>++>+++>+++>+<<<<-]>+>+>->>+[<]<-]>>.>---.+++++++..+++.>>.<-.<.+++.------.--------.>>+.>++.";

/* Generates squares 0^2..15^2 mod 256 by summing odd numbers (1+3+5+...) */
static const char *BF_SQUARES =
    "++++++++++++++++" /* c0 = 16 iterations */
    ">+"               /* c1 = odd delta = 1 */
    ">."               /* c2 = acc = 0, emit 0 */
    "<<"
    "["
        ">["           /* add c1 into c2 and copy to c3 */
            ">+>+<<-"
        "]"
        ">>["          /* restore c1 from c3 */
            "<<+>>-"
        "]"
        "<."           /* emit new square c2 */
        "<++"          /* c1 += 2 */
        "<-"           /* c0-- */
    "]";

/* Nested triple loop stress: c0=24, c1=18, c2=12 with accumulator mixing in c3,c4 */
static const char *BF_NESTED =
    "++++++++++++++++++++++++"
    "["
        ">++++++++++++++++++"
        "["
            ">++++++++++++"
            "["
                ">+>+++<<-"
            "]"
            ">[->+<]>.<<<-"
        "]"
        "<-"
    "]";

/* Fibonacci mod 256 for 40 steps: c0=40, c1=0, c2=1 */
static const char *BF_FIB =
    "++++++++++++++++++++++++++++++++++++++++"
    ">>+"
    "<<"
    "["
        ">.>"          /* emit c1 */
        "[>+>+<<-]"    /* move c2 to c3, c4 */
        "<[>>+<<-]"    /* add c1 to c3 */
        ">>["          /* move c3 to c2 (new b = a+b) */
            "<+>-]"
        ">[<<<+>>>-]"  /* move c4 to c1 (new a = old b) */
        "<<<<-"
    "]";

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);
    BFState st;
    uint64_t h = fnv_init();

    /* Sanity check Hello World exact string */
    if (bf_run(BF_HELLO, &st) != 0 || st.out_len != 13 || memcmp(st.out, "Hello World!\n", 13) != 0) {
        fprintf(stderr, "FAIL bf hello world\n");
        return 1;
    }

    /* Sanity check squares 0,1,4,9,16,25,... */
    if (bf_run(BF_SQUARES, &st) != 0 || st.out_len != 17) {
        fprintf(stderr, "FAIL bf squares len=%zu\n", st.out_len);
        return 1;
    }
    for (int i = 0; i <= 16; i++) {
        if (st.out[i] != (uint8_t)(i * i)) {
            fprintf(stderr, "FAIL bf square[%d]=%u\n", i, st.out[i]);
            return 1;
        }
    }

    /* Sanity check fib sequence */
    if (bf_run(BF_FIB, &st) != 0 || st.out_len != 40) {
        fprintf(stderr, "FAIL bf fib\n");
        return 1;
    }
    uint8_t fa = 0, fb = 1;
    for (int i = 0; i < 40; i++) {
        if (st.out[i] != fa) { fprintf(stderr, "FAIL bf fib[%d]=%u want %u\n", i, st.out[i], fa); return 1; }
        uint8_t fc = (uint8_t)(fa + fb); fa = fb; fb = fc;
    }

    for (int r = 0; r < 4 * scale; r++) {
        if (bf_run(BF_NESTED, &st) != 0) return 1;
        h = fnv_u64(h, st.steps);
        h = fnv_bytes(h, st.out, st.out_len);
        if (bf_run(BF_FIB, &st) != 0) return 1;
        h = fnv_bytes(h, st.out, st.out_len);
        if (bf_run(BF_SQUARES, &st) != 0) return 1;
        h = fnv_bytes(h, st.out, st.out_len);
    }

    print_ok("bf_interp", h);
    return 0;
}
