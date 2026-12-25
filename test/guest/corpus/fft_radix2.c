// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/* Cooley-Tukey iterative radix-2 complex double FFT + inverse FFT + Parseval check. */
#include "corpus_common.h"
#include <math.h>
#include <string.h>

static void fft(double *re, double *im, size_t n, int inverse) {
    /* Bit-reversal permutation */
    for (size_t i = 1, j = 0; i < n; i++) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    const double pi = 3.14159265358979323846;
    for (size_t len = 2; len <= n; len <<= 1) {
        double ang = (inverse ? 2.0 : -2.0) * pi / (double)len;
        double wlen_r = cos(ang), wlen_i = sin(ang);
        size_t half = len >> 1;
        for (size_t i = 0; i < n; i += len) {
            double wr = 1.0, wi = 0.0;
            for (size_t j = 0; j < half; j++) {
                double ur = re[i + j], ui = im[i + j];
                double vr = re[i + j + half] * wr - im[i + j + half] * wi;
                double vi = re[i + j + half] * wi + im[i + j + half] * wr;
                re[i + j] = ur + vr;
                im[i + j] = ui + vi;
                re[i + j + half] = ur - vr;
                im[i + j + half] = ui - vi;
                double nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
    if (inverse) {
        double inv_n = 1.0 / (double)n;
        for (size_t i = 0; i < n; i++) { re[i] *= inv_n; im[i] *= inv_n; }
    }
}

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);
    const size_t N = 2048;
    double *re0 = (double *)malloc(N * sizeof(double));
    double *im0 = (double *)malloc(N * sizeof(double));
    double *re = (double *)malloc(N * sizeof(double));
    double *im = (double *)malloc(N * sizeof(double));

    uint64_t rng = 0x42424242abcdef01ULL;
    uint64_t h = fnv_init();
    int rounds = 10 * scale;

    for (int r = 0; r < rounds; r++) {
        double e_time = 0.0;
        for (size_t i = 0; i < N; i++) {
            double a = ((double)(splitmix64(&rng) & 0xFFFF) / 32768.0) - 1.0;
            double b = ((double)(splitmix64(&rng) & 0xFFFF) / 32768.0) - 1.0;
            re0[i] = a; im0[i] = b;
            re[i] = a;  im[i] = b;
            e_time += a * a + b * b;
        }
        fft(re, im, N, 0);
        double e_freq = 0.0;
        for (size_t i = 0; i < N; i++) {
            e_freq += re[i] * re[i] + im[i] * im[i];
            if ((i & 31) == 0) {
                int64_t qr = llround(re[i] * 10000.0);
                int64_t qi = llround(im[i] * 10000.0);
                h = fnv_u64(h, (uint64_t)qr);
                h = fnv_u64(h, (uint64_t)qi);
            }
        }
        if (fabs(e_time - e_freq / (double)N) > 1e-6) {
            fprintf(stderr, "FAIL Parseval energy mismatch\n");
            return 1;
        }
        fft(re, im, N, 1);
        double max_err = 0.0;
        for (size_t i = 0; i < N; i++) {
            double er = fabs(re[i] - re0[i]);
            double ei = fabs(im[i] - im0[i]);
            if (er > max_err) max_err = er;
            if (ei > max_err) max_err = ei;
        }
        if (max_err > 1e-9) {
            fprintf(stderr, "FAIL FFT roundtrip max_err=%g\n", max_err);
            return 1;
        }
    }

    free(re0); free(im0); free(re); free(im);
    print_ok("fft_radix2", h);
    return 0;
}
