// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/* Blocked DGEMM + SGEMM + LU decomposition with partial pivoting & linear solve verification. */
#include "corpus_common.h"
#include <math.h>
#include <string.h>

static void dgemm_blocked(int n, const double *A, const double *B, double *C) {
    const int BS = 16;
    memset(C, 0, (size_t)n * (size_t)n * sizeof(double));
    for (int ii = 0; ii < n; ii += BS) {
        for (int kk = 0; kk < n; kk += BS) {
            for (int jj = 0; jj < n; jj += BS) {
                int imax = (ii + BS < n) ? ii + BS : n;
                int kmax = (kk + BS < n) ? kk + BS : n;
                int jmax = (jj + BS < n) ? jj + BS : n;
                for (int i = ii; i < imax; i++) {
                    for (int k = kk; k < kmax; k++) {
                        double aik = A[i * n + k];
                        for (int j = jj; j < jmax; j++) {
                            C[i * n + j] += aik * B[k * n + j];
                        }
                    }
                }
            }
        }
    }
}

static void sgemm_blocked(int n, const float *A, const float *B, float *C) {
    const int BS = 16;
    memset(C, 0, (size_t)n * (size_t)n * sizeof(float));
    for (int ii = 0; ii < n; ii += BS) {
        for (int kk = 0; kk < n; kk += BS) {
            for (int jj = 0; jj < n; jj += BS) {
                int imax = (ii + BS < n) ? ii + BS : n;
                int kmax = (kk + BS < n) ? kk + BS : n;
                int jmax = (jj + BS < n) ? jj + BS : n;
                for (int i = ii; i < imax; i++) {
                    for (int k = kk; k < kmax; k++) {
                        float aik = A[i * n + k];
                        for (int j = jj; j < jmax; j++) {
                            C[i * n + j] += aik * B[k * n + j];
                        }
                    }
                }
            }
        }
    }
}

static int lu_factor_solve(int n, double *LU, int *piv, const double *b, double *x) {
    for (int i = 0; i < n; i++) piv[i] = i;
    for (int k = 0; k < n; k++) {
        int p = k;
        double maxv = fabs(LU[k * n + k]);
        for (int i = k + 1; i < n; i++) {
            double v = fabs(LU[i * n + k]);
            if (v > maxv) { maxv = v; p = i; }
        }
        if (maxv < 1e-12) return -1;
        if (p != k) {
            int tp = piv[k]; piv[k] = piv[p]; piv[p] = tp;
            for (int j = 0; j < n; j++) {
                double t = LU[k * n + j]; LU[k * n + j] = LU[p * n + j]; LU[p * n + j] = t;
            }
        }
        double diag = LU[k * n + k];
        for (int i = k + 1; i < n; i++) {
            double f = LU[i * n + k] / diag;
            LU[i * n + k] = f;
            for (int j = k + 1; j < n; j++) {
                LU[i * n + j] -= f * LU[k * n + j];
            }
        }
    }
    /* Forward substitution Ly = Pb */
    for (int i = 0; i < n; i++) {
        double s = b[piv[i]];
        for (int j = 0; j < i; j++) s -= LU[i * n + j] * x[j];
        x[i] = s;
    }
    /* Back substitution Ux = y */
    for (int i = n - 1; i >= 0; i--) {
        double s = x[i];
        for (int j = i + 1; j < n; j++) s -= LU[i * n + j] * x[j];
        x[i] = s / LU[i * n + i];
    }
    return 0;
}

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);
    const int N = 64;
    double *A = (double *)malloc((size_t)N * N * sizeof(double));
    double *B = (double *)malloc((size_t)N * N * sizeof(double));
    double *C = (double *)malloc((size_t)N * N * sizeof(double));
    double *LU = (double *)malloc((size_t)N * N * sizeof(double));
    float *sA = (float *)malloc((size_t)N * N * sizeof(float));
    float *sB = (float *)malloc((size_t)N * N * sizeof(float));
    float *sC = (float *)malloc((size_t)N * N * sizeof(float));
    double *rhs = (double *)malloc((size_t)N * sizeof(double));
    double *sol = (double *)malloc((size_t)N * sizeof(double));
    int *piv = (int *)malloc((size_t)N * sizeof(int));

    uint64_t rng = 0x1122334455667788ULL;
    uint64_t h = fnv_init();

    for (int r = 0; r < 2 * scale; r++) {
        for (int i = 0; i < N; i++) {
            rhs[i] = ((double)(splitmix64(&rng) & 0xFFF) / 2048.0) - 1.0;
            for (int j = 0; j < N; j++) {
                double a = ((double)(splitmix64(&rng) & 0xFFF) / 4096.0) - 0.5;
                double b = ((double)(splitmix64(&rng) & 0xFFF) / 4096.0) - 0.5;
                if (i == j) a += 8.0; /* diagonally dominant -> well-conditioned */
                A[i * N + j] = a;
                B[i * N + j] = b;
                sA[i * N + j] = (float)a;
                sB[i * N + j] = (float)b;
            }
        }

        dgemm_blocked(N, A, B, C);
        sgemm_blocked(N, sA, sB, sC);

        /* Verify SGEMM agrees with DGEMM within float tolerance */
        double max_diff = 0.0;
        for (int i = 0; i < N * N; i++) {
            double d = fabs(C[i] - (double)sC[i]);
            if (d > max_diff) max_diff = d;
        }
        if (max_diff > 1e-3) { fprintf(stderr, "FAIL dgemm vs sgemm diff=%g\n", max_diff); return 1; }

        /* LU solve Ax = rhs and check residual ||Ax - rhs||_inf */
        memcpy(LU, A, (size_t)N * N * sizeof(double));
        if (lu_factor_solve(N, LU, piv, rhs, sol) != 0) {
            fprintf(stderr, "FAIL LU singular\n");
            return 1;
        }
        double max_res = 0.0;
        for (int i = 0; i < N; i++) {
            double ax = 0.0;
            for (int j = 0; j < N; j++) ax += A[i * N + j] * sol[j];
            double err = fabs(ax - rhs[i]);
            if (err > max_res) max_res = err;
            h = fnv_u64(h, (uint64_t)llround(sol[i] * 100000.0));
        }
        if (max_res > 1e-9) { fprintf(stderr, "FAIL LU residual=%g\n", max_res); return 1; }
        for (int i = 0; i < N * N; i += 17) h = fnv_u64(h, (uint64_t)llround(C[i] * 10000.0));
    }

    free(A); free(B); free(C); free(LU);
    free(sA); free(sB); free(sC);
    free(rhs); free(sol); free(piv);
    print_ok("gemm_lu", h);
    return 0;
}
