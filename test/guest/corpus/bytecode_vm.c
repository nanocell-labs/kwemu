// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/* Bytecode VM with BOTH computed-goto threaded dispatch and large switch dispatch. */
#include "corpus_common.h"
#include <string.h>

enum Op {
    OP_HALT = 0, OP_NOP, OP_LDI, OP_MOV, OP_ADD, OP_SUB, OP_MUL, OP_DIV,
    OP_MOD, OP_AND, OP_OR, OP_XOR, OP_SHL, OP_SHR, OP_SAR, OP_NEG,
    OP_NOT, OP_ADDI, OP_SUBI, OP_MULI, OP_XORI, OP_INC, OP_DEC, OP_SWAP,
    OP_LOAD, OP_STORE, OP_PUSH, OP_POP, OP_JMP, OP_JZ, OP_JNZ, OP_JLT,
    OP_JGE, OP_JEQ, OP_JNE, OP_CALL, OP_RET, OP_ROL, OP_ROR, OP_CLZ,
    OP_POPC, OP_MIN, OP_MAX, OP_MULHI, OP_MIX, OP_CMOV, OP_LOADB, OP_STOREB,
    OP_COUNT
};

typedef struct {
    uint8_t op;
    uint8_t a;
    uint8_t b;
    uint8_t c;
    int32_t imm;
} Insn;

typedef struct {
    uint64_t r[16];
    uint64_t mem[256];
    uint64_t stk[256];
    int32_t csp[128];
    int sp;
    int cp;
    uint64_t steps;
} VM;

static inline uint64_t vm_rol(uint64_t x, uint64_t n) { n &= 63; return n ? ((x << n) | (x >> (64 - n))) : x; }
static inline uint64_t vm_ror(uint64_t x, uint64_t n) { n &= 63; return n ? ((x >> n) | (x << (64 - n))) : x; }

/* Dispatcher 1: Large switch statement (stresses jump tables / br_table) */
static uint64_t run_switch(const Insn *code, VM *vm) {
    int pc = 0;
    uint64_t steps = 0;
    for (;;) {
        const Insn *in = &code[pc++];
        steps++;
        switch (in->op) {
            case OP_HALT: vm->steps = steps; return vm->r[0];
            case OP_NOP: break;
            case OP_LDI: vm->r[in->a] = (uint64_t)(int64_t)in->imm; break;
            case OP_MOV: vm->r[in->a] = vm->r[in->b]; break;
            case OP_ADD: vm->r[in->a] = vm->r[in->b] + vm->r[in->c]; break;
            case OP_SUB: vm->r[in->a] = vm->r[in->b] - vm->r[in->c]; break;
            case OP_MUL: vm->r[in->a] = vm->r[in->b] * vm->r[in->c]; break;
            case OP_DIV: vm->r[in->a] = vm->r[in->c] ? (vm->r[in->b] / vm->r[in->c]) : 0; break;
            case OP_MOD: vm->r[in->a] = vm->r[in->c] ? (vm->r[in->b] % vm->r[in->c]) : 0; break;
            case OP_AND: vm->r[in->a] = vm->r[in->b] & vm->r[in->c]; break;
            case OP_OR:  vm->r[in->a] = vm->r[in->b] | vm->r[in->c]; break;
            case OP_XOR: vm->r[in->a] = vm->r[in->b] ^ vm->r[in->c]; break;
            case OP_SHL: vm->r[in->a] = vm->r[in->b] << (vm->r[in->c] & 63); break;
            case OP_SHR: vm->r[in->a] = vm->r[in->b] >> (vm->r[in->c] & 63); break;
            case OP_SAR: vm->r[in->a] = (uint64_t)((int64_t)vm->r[in->b] >> (vm->r[in->c] & 63)); break;
            case OP_NEG: vm->r[in->a] = 0ULL - vm->r[in->b]; break;
            case OP_NOT: vm->r[in->a] = ~vm->r[in->b]; break;
            case OP_ADDI: vm->r[in->a] = vm->r[in->b] + (uint64_t)(int64_t)in->imm; break;
            case OP_SUBI: vm->r[in->a] = vm->r[in->b] - (uint64_t)(int64_t)in->imm; break;
            case OP_MULI: vm->r[in->a] = vm->r[in->b] * (uint64_t)(int64_t)in->imm; break;
            case OP_XORI: vm->r[in->a] = vm->r[in->b] ^ (uint64_t)(int64_t)in->imm; break;
            case OP_INC: vm->r[in->a]++; break;
            case OP_DEC: vm->r[in->a]--; break;
            case OP_SWAP: { uint64_t t = vm->r[in->a]; vm->r[in->a] = vm->r[in->b]; vm->r[in->b] = t; break; }
            case OP_LOAD: vm->r[in->a] = vm->mem[(vm->r[in->b] + (uint64_t)in->imm) & 255]; break;
            case OP_STORE: vm->mem[(vm->r[in->b] + (uint64_t)in->imm) & 255] = vm->r[in->a]; break;
            case OP_PUSH: vm->stk[vm->sp++ & 255] = vm->r[in->a]; break;
            case OP_POP: vm->r[in->a] = vm->stk[--vm->sp & 255]; break;
            case OP_JMP: pc = in->imm; break;
            case OP_JZ: if (vm->r[in->a] == 0) pc = in->imm; break;
            case OP_JNZ: if (vm->r[in->a] != 0) pc = in->imm; break;
            case OP_JLT: if ((int64_t)vm->r[in->a] < (int64_t)vm->r[in->b]) pc = in->imm; break;
            case OP_JGE: if ((int64_t)vm->r[in->a] >= (int64_t)vm->r[in->b]) pc = in->imm; break;
            case OP_JEQ: if (vm->r[in->a] == vm->r[in->b]) pc = in->imm; break;
            case OP_JNE: if (vm->r[in->a] != vm->r[in->b]) pc = in->imm; break;
            case OP_CALL: vm->csp[vm->cp++ & 127] = pc; pc = in->imm; break;
            case OP_RET: pc = vm->csp[--vm->cp & 127]; break;
            case OP_ROL: vm->r[in->a] = vm_rol(vm->r[in->b], vm->r[in->c]); break;
            case OP_ROR: vm->r[in->a] = vm_ror(vm->r[in->b], vm->r[in->c]); break;
            case OP_CLZ: vm->r[in->a] = vm->r[in->b] ? (uint64_t)__builtin_clzll(vm->r[in->b]) : 64; break;
            case OP_POPC: vm->r[in->a] = (uint64_t)__builtin_popcountll(vm->r[in->b]); break;
            case OP_MIN: vm->r[in->a] = vm->r[in->b] < vm->r[in->c] ? vm->r[in->b] : vm->r[in->c]; break;
            case OP_MAX: vm->r[in->a] = vm->r[in->b] > vm->r[in->c] ? vm->r[in->b] : vm->r[in->c]; break;
            case OP_MULHI: vm->r[in->a] = (uint64_t)(((__uint128_t)vm->r[in->b] * vm->r[in->c]) >> 64); break;
            case OP_MIX: {
                uint64_t x = vm->r[in->b] ^ vm->r[in->c];
                x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL; x ^= x >> 27;
                vm->r[in->a] = x;
                break;
            }
            case OP_CMOV: if (vm->r[in->c]) vm->r[in->a] = vm->r[in->b]; break;
            case OP_LOADB: vm->r[in->a] = vm->mem[vm->r[in->b] & 255] & 0xFF; break;
            case OP_STOREB: vm->mem[vm->r[in->b] & 255] = (vm->mem[vm->r[in->b] & 255] & ~0xFFULL) | (vm->r[in->a] & 0xFF); break;
            default: return 0xBAD0ULL;
        }
    }
}

/* Dispatcher 2: Computed-goto threaded dispatch (stresses indirect BR!) */
static uint64_t run_threaded(const Insn *code, VM *vm) {
    static const void *const tbl[OP_COUNT] = {
        &&L_HALT, &&L_NOP, &&L_LDI, &&L_MOV, &&L_ADD, &&L_SUB, &&L_MUL, &&L_DIV,
        &&L_MOD, &&L_AND, &&L_OR, &&L_XOR, &&L_SHL, &&L_SHR, &&L_SAR, &&L_NEG,
        &&L_NOT, &&L_ADDI, &&L_SUBI, &&L_MULI, &&L_XORI, &&L_INC, &&L_DEC, &&L_SWAP,
        &&L_LOAD, &&L_STORE, &&L_PUSH, &&L_POP, &&L_JMP, &&L_JZ, &&L_JNZ, &&L_JLT,
        &&L_JGE, &&L_JEQ, &&L_JNE, &&L_CALL, &&L_RET, &&L_ROL, &&L_ROR, &&L_CLZ,
        &&L_POPC, &&L_MIN, &&L_MAX, &&L_MULHI, &&L_MIX, &&L_CMOV, &&L_LOADB, &&L_STOREB
    };
    int pc = 0;
    uint64_t steps = 0;
    const Insn *in;
#define DISPATCH() do { in = &code[pc++]; steps++; goto *tbl[in->op]; } while (0)
    DISPATCH();
L_HALT: vm->steps = steps; return vm->r[0];
L_NOP: DISPATCH();
L_LDI: vm->r[in->a] = (uint64_t)(int64_t)in->imm; DISPATCH();
L_MOV: vm->r[in->a] = vm->r[in->b]; DISPATCH();
L_ADD: vm->r[in->a] = vm->r[in->b] + vm->r[in->c]; DISPATCH();
L_SUB: vm->r[in->a] = vm->r[in->b] - vm->r[in->c]; DISPATCH();
L_MUL: vm->r[in->a] = vm->r[in->b] * vm->r[in->c]; DISPATCH();
L_DIV: vm->r[in->a] = vm->r[in->c] ? (vm->r[in->b] / vm->r[in->c]) : 0; DISPATCH();
L_MOD: vm->r[in->a] = vm->r[in->c] ? (vm->r[in->b] % vm->r[in->c]) : 0; DISPATCH();
L_AND: vm->r[in->a] = vm->r[in->b] & vm->r[in->c]; DISPATCH();
L_OR:  vm->r[in->a] = vm->r[in->b] | vm->r[in->c]; DISPATCH();
L_XOR: vm->r[in->a] = vm->r[in->b] ^ vm->r[in->c]; DISPATCH();
L_SHL: vm->r[in->a] = vm->r[in->b] << (vm->r[in->c] & 63); DISPATCH();
L_SHR: vm->r[in->a] = vm->r[in->b] >> (vm->r[in->c] & 63); DISPATCH();
L_SAR: vm->r[in->a] = (uint64_t)((int64_t)vm->r[in->b] >> (vm->r[in->c] & 63)); DISPATCH();
L_NEG: vm->r[in->a] = 0ULL - vm->r[in->b]; DISPATCH();
L_NOT: vm->r[in->a] = ~vm->r[in->b]; DISPATCH();
L_ADDI: vm->r[in->a] = vm->r[in->b] + (uint64_t)(int64_t)in->imm; DISPATCH();
L_SUBI: vm->r[in->a] = vm->r[in->b] - (uint64_t)(int64_t)in->imm; DISPATCH();
L_MULI: vm->r[in->a] = vm->r[in->b] * (uint64_t)(int64_t)in->imm; DISPATCH();
L_XORI: vm->r[in->a] = vm->r[in->b] ^ (uint64_t)(int64_t)in->imm; DISPATCH();
L_INC: vm->r[in->a]++; DISPATCH();
L_DEC: vm->r[in->a]--; DISPATCH();
L_SWAP: { uint64_t t = vm->r[in->a]; vm->r[in->a] = vm->r[in->b]; vm->r[in->b] = t; DISPATCH(); }
L_LOAD: vm->r[in->a] = vm->mem[(vm->r[in->b] + (uint64_t)in->imm) & 255]; DISPATCH();
L_STORE: vm->mem[(vm->r[in->b] + (uint64_t)in->imm) & 255] = vm->r[in->a]; DISPATCH();
L_PUSH: vm->stk[vm->sp++ & 255] = vm->r[in->a]; DISPATCH();
L_POP: vm->r[in->a] = vm->stk[--vm->sp & 255]; DISPATCH();
L_JMP: pc = in->imm; DISPATCH();
L_JZ: if (vm->r[in->a] == 0) pc = in->imm; DISPATCH();
L_JNZ: if (vm->r[in->a] != 0) pc = in->imm; DISPATCH();
L_JLT: if ((int64_t)vm->r[in->a] < (int64_t)vm->r[in->b]) pc = in->imm; DISPATCH();
L_JGE: if ((int64_t)vm->r[in->a] >= (int64_t)vm->r[in->b]) pc = in->imm; DISPATCH();
L_JEQ: if (vm->r[in->a] == vm->r[in->b]) pc = in->imm; DISPATCH();
L_JNE: if (vm->r[in->a] != vm->r[in->b]) pc = in->imm; DISPATCH();
L_CALL: vm->csp[vm->cp++ & 127] = pc; pc = in->imm; DISPATCH();
L_RET: pc = vm->csp[--vm->cp & 127]; DISPATCH();
L_ROL: vm->r[in->a] = vm_rol(vm->r[in->b], vm->r[in->c]); DISPATCH();
L_ROR: vm->r[in->a] = vm_ror(vm->r[in->b], vm->r[in->c]); DISPATCH();
L_CLZ: vm->r[in->a] = vm->r[in->b] ? (uint64_t)__builtin_clzll(vm->r[in->b]) : 64; DISPATCH();
L_POPC: vm->r[in->a] = (uint64_t)__builtin_popcountll(vm->r[in->b]); DISPATCH();
L_MIN: vm->r[in->a] = vm->r[in->b] < vm->r[in->c] ? vm->r[in->b] : vm->r[in->c]; DISPATCH();
L_MAX: vm->r[in->a] = vm->r[in->b] > vm->r[in->c] ? vm->r[in->b] : vm->r[in->c]; DISPATCH();
L_MULHI: vm->r[in->a] = (uint64_t)(((__uint128_t)vm->r[in->b] * vm->r[in->c]) >> 64); DISPATCH();
L_MIX: {
    uint64_t x = vm->r[in->b] ^ vm->r[in->c];
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL; x ^= x >> 27;
    vm->r[in->a] = x;
    DISPATCH();
}
L_CMOV: if (vm->r[in->c]) vm->r[in->a] = vm->r[in->b]; DISPATCH();
L_LOADB: vm->r[in->a] = vm->mem[vm->r[in->b] & 255] & 0xFF; DISPATCH();
L_STOREB: vm->mem[vm->r[in->b] & 255] = (vm->mem[vm->r[in->b] & 255] & ~0xFFULL) | (vm->r[in->a] & 0xFF); DISPATCH();
#undef DISPATCH
}

/* Program 1: iterative Collatz + mixing hash + memory table updates */
static void build_prog_mix(Insn *c, int iters) {
    int p = 0;
    c[p++] = (Insn){ OP_LDI, 0, 0, 0, 0x13572468 }; /* r0 = acc */
    c[p++] = (Insn){ OP_LDI, 1, 0, 0, iters };      /* r1 = outer counter */
    c[p++] = (Insn){ OP_LDI, 2, 0, 0, 1 };          /* r2 = 1 */
    c[p++] = (Insn){ OP_LDI, 3, 0, 0, 3 };          /* r3 = 3 */
    c[p++] = (Insn){ OP_LDI, 4, 0, 0, 7 };          /* r4 = rot amt */
    int loop = p;
    c[p++] = (Insn){ OP_JZ,  1, 0, 0, 0 };          /* placeholder exit */
    int jz_pos = p - 1;
    c[p++] = (Insn){ OP_CALL, 0, 0, 0, 0 };         /* placeholder sub */
    int call_pos = p - 1;
    c[p++] = (Insn){ OP_STORE, 0, 1, 0, 0 };
    c[p++] = (Insn){ OP_LOAD,  5, 1, 0, 13 };
    c[p++] = (Insn){ OP_XOR,   0, 0, 5, 0 };
    c[p++] = (Insn){ OP_DEC,   1, 0, 0, 0 };
    c[p++] = (Insn){ OP_JMP,   0, 0, 0, loop };
    c[jz_pos].imm = p;
    c[p++] = (Insn){ OP_HALT,  0, 0, 0, 0 };

    /* Subroutine: exercises diverse opcodes */
    c[call_pos].imm = p;
    c[p++] = (Insn){ OP_PUSH,  6, 0, 0, 0 };
    c[p++] = (Insn){ OP_MIX,   6, 0, 1, 0 };
    c[p++] = (Insn){ OP_ROL,   7, 6, 4, 0 };
    c[p++] = (Insn){ OP_ROR,   8, 0, 3, 0 };
    c[p++] = (Insn){ OP_MULHI, 9, 7, 8, 0 };
    c[p++] = (Insn){ OP_CLZ,  10, 9, 0, 0 };
    c[p++] = (Insn){ OP_POPC, 11, 7, 0, 0 };
    c[p++] = (Insn){ OP_ADD,  12, 10, 11, 0 };
    c[p++] = (Insn){ OP_MIN,  13, 7, 8, 0 };
    c[p++] = (Insn){ OP_MAX,  14, 7, 8, 0 };
    c[p++] = (Insn){ OP_SUB,  14, 14, 13, 0 };
    c[p++] = (Insn){ OP_AND,  15, 6, 2, 0 };
    c[p++] = (Insn){ OP_CMOV,  0, 14, 15, 0 };
    c[p++] = (Insn){ OP_ADDI,  0, 0, 0, 0x9e37 };
    c[p++] = (Insn){ OP_XOR,   0, 0, 12, 0 };
    c[p++] = (Insn){ OP_XOR,   0, 0, 9, 0 };
    c[p++] = (Insn){ OP_POP,   6, 0, 0, 0 };
    c[p++] = (Insn){ OP_RET,   0, 0, 0, 0 };
}

/* Program 2: Recursive Fibonacci in bytecode (heavy CALL/RET/PUSH/POP) */
static void build_prog_fib(Insn *c, int n) {
    int p = 0;
    c[p++] = (Insn){ OP_LDI,  0, 0, 0, n };
    c[p++] = (Insn){ OP_CALL, 0, 0, 0, 3 };
    c[p++] = (Insn){ OP_HALT, 0, 0, 0, 0 };
    /* fib(r0) -> r0 */
    int fib_entry = p;
    c[p++] = (Insn){ OP_LDI,  1, 0, 0, 2 };
    c[p++] = (Insn){ OP_JLT,  0, 1, 0, 0 }; /* base case */
    int base_j = p - 1;
    c[p++] = (Insn){ OP_PUSH, 0, 0, 0, 0 };
    c[p++] = (Insn){ OP_DEC,  0, 0, 0, 0 };
    c[p++] = (Insn){ OP_CALL, 0, 0, 0, fib_entry };
    c[p++] = (Insn){ OP_POP,  2, 0, 0, 0 };
    c[p++] = (Insn){ OP_PUSH, 0, 0, 0, 0 }; /* save fib(n-1) */
    c[p++] = (Insn){ OP_SUBI, 0, 2, 0, 2 };
    c[p++] = (Insn){ OP_CALL, 0, 0, 0, fib_entry };
    c[p++] = (Insn){ OP_POP,  3, 0, 0, 0 };
    c[p++] = (Insn){ OP_ADD,  0, 0, 3, 0 };
    c[p++] = (Insn){ OP_RET,  0, 0, 0, 0 };
    c[base_j].imm = p;
    c[p++] = (Insn){ OP_RET,  0, 0, 0, 0 };
}

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);
    Insn prog1[64], prog2[64];
    build_prog_mix(prog1, 6000 * scale);
    build_prog_fib(prog2, 18);

    VM v1, v2;
    memset(&v1, 0, sizeof(v1));
    memset(&v2, 0, sizeof(v2));
    uint64_t r1 = run_switch(prog1, &v1);
    uint64_t r2 = run_threaded(prog1, &v2);
    if (r1 != r2 || v1.steps != v2.steps || memcmp(v1.mem, v2.mem, sizeof(v1.mem)) != 0) {
        fprintf(stderr, "FAIL prog1 switch vs threaded mismatch\n");
        return 1;
    }

    uint64_t h = fnv_init();
    h = fnv_u64(h, r1);
    h = fnv_u64(h, v1.steps);
    h = fnv_bytes(h, v1.mem, sizeof(v1.mem));

    for (int i = 0; i < scale; i++) {
        memset(&v1, 0, sizeof(v1));
        memset(&v2, 0, sizeof(v2));
        uint64_t f1 = run_switch(prog2, &v1);
        uint64_t f2 = run_threaded(prog2, &v2);
        if (f1 != 2584 || f1 != f2) {
            fprintf(stderr, "FAIL fib mismatch %llu vs %llu\n", (unsigned long long)f1, (unsigned long long)f2);
            return 1;
        }
        h = fnv_u64(h, f1 + (uint64_t)i);
    }

    print_ok("bytecode_vm", h);
    return 0;
}
