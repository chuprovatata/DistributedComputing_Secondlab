#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#ifndef M_PI
#define M_PI (acos(-1.0))
#endif

double F_func(double x, double y) {
    return -2.0 * M_PI * M_PI * sin(M_PI * x) * sin(M_PI * y);
}

void Init_grid(double* u, double* f, int n, double c) {
    int stride = n + 2;
    double h = 1.0 / (n + 1);

    for (int i = 0; i < stride; ++i) {
        for (int j = 0; j < stride; ++j) {
            if (i == 0 || i == n + 1 || j == 0 || j == n + 1)
                u[i * stride + j] = c;
            else
                u[i * stride + j] = 0.0;
            f[i * stride + j] = F_func(i * h, j * h);
        }
    }
}

int Gauss_seidel_seq(double* u, const double* f, int n, double eps, int max_iter) {
    int stride = n + 2;
    double h = 1.0 / (n + 1);
    double h2 = h * h;
    double dmax;
    int iter = 0;

    do {
        dmax = 0.0;
        for (int i = 1; i <= n; ++i) {
            for (int j = 1; j <= n; ++j) {
                double temp = u[i * stride + j];
                u[i * stride + j] = 0.25 * (u[(i - 1) * stride + j] +
                                            u[(i + 1) * stride + j] +
                                            u[i * stride + (j - 1)] +
                                            u[i * stride + (j + 1)] -
                                            h2 * f[i * stride + j]);
                double dm = fabs(temp - u[i * stride + j]);
                if (dm > dmax)
                    dmax = dm;
            }
        }
        iter++;
    } while (dmax > eps && iter < max_iter);

    return iter;
}

int Gauss_seidel_par(double* u, const double* f, int n, int bs,
                     double eps, int max_iter, int thread_count) {
    int stride = n + 2;
    double h = 1.0 / (n + 1);
    double h2 = h * h;
    int nb = (n + bs - 1) / bs;
    double dmax = 0.0;
    int iter = 0;

    #pragma omp parallel num_threads(thread_count) default(none) \
        shared(u, f, n, bs, nb, stride, h2, eps, max_iter, dmax, iter)
    {
        while (1) {
            #pragma omp single
            {
                dmax = 0.0;
            }

            double local_dmax = 0.0;

            for (int wave = 0; wave < 2 * nb - 1; ++wave) {
                int bi_start = (wave < nb) ? 0 : wave - nb + 1;
                int bi_end   = (wave < nb) ? wave : nb - 1;

                #pragma omp for
                for (int bi = bi_start; bi <= bi_end; ++bi) {
                    int bj = wave - bi;
                    int i_start = bi * bs + 1;
                    int i_end   = (i_start + bs - 1 < n) ? (i_start + bs - 1) : n;
                    int j_start = bj * bs + 1;
                    int j_end   = (j_start + bs - 1 < n) ? (j_start + bs - 1) : n;

                    for (int i = i_start; i <= i_end; ++i) {
                        for (int j = j_start; j <= j_end; ++j) {
                            double temp = u[i * stride + j];
                            u[i * stride + j] = 0.25 * (u[(i - 1) * stride + j] +
                                                        u[(i + 1) * stride + j] +
                                                        u[i * stride + (j - 1)] +
                                                        u[i * stride + (j + 1)] -
                                                        h2 * f[i * stride + j]);
                            double dm = fabs(temp - u[i * stride + j]);
                            if (dm > local_dmax)
                                local_dmax = dm;
                        }
                    }
                }
            }

            #pragma omp critical
            {
                if (local_dmax > dmax)
                    dmax = local_dmax;
            }

            #pragma omp barrier

            #pragma omp single
            {
                iter++;
            }

            if (dmax <= eps || iter >= max_iter)
                break;

            #pragma omp barrier
        }
    }

    return iter;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <thread_count> <grid_size> <block_size>\n", argv[0]);
        return 1;
    }

    int thread_count = strtol(argv[1], NULL, 10);
    int n  = strtol(argv[2], NULL, 10);
    int bs = strtol(argv[3], NULL, 10);

    if (thread_count <= 0 || n <= 0 || bs <= 0) {
        fprintf(stderr, "Error: thread_count, grid_size, and block_size must be positive integers.\n");
        return 1;
    }

    double eps = 1e-4;
    int max_iter = 5000;
    double c = 100.0;

    size_t total = (size_t)(n + 2) * (n + 2);
    double* u_seq = malloc(total * sizeof(double));
    double* u_par = malloc(total * sizeof(double));
    double* f     = malloc(total * sizeof(double));

    if (u_seq == NULL || u_par == NULL || f == NULL) {
        fprintf(stderr, "Error: memory allocation failed.\n");
        free(u_seq);
        free(u_par);
        free(f);
        return 1;
    }

    Init_grid(u_seq, f, n, c);
    double start = omp_get_wtime();
    int iter_seq = Gauss_seidel_seq(u_seq, f, n, eps, max_iter);
    double end = omp_get_wtime();
    double time_seq = end - start;

    Init_grid(u_par, f, n, c);
    start = omp_get_wtime();
    int iter_par = Gauss_seidel_par(u_par, f, n, bs, eps, max_iter, thread_count);
    end = omp_get_wtime();
    double time_par = end - start;

    double max_diff = 0.0;
    for (size_t k = 0; k < total; ++k) {
        double diff = fabs(u_seq[k] - u_par[k]);
        if (diff > max_diff)
            max_diff = diff;
    }

    double speedup = time_seq / time_par;
    double efficiency = speedup / thread_count;

    printf("Threads: %d | Grid: %dx%d | Block: %dx%d\n", thread_count, n, n, bs, bs);
    printf("Seq: %lf s (%d iters)\n", time_seq, iter_seq);
    printf("Par: %lf s (%d iters)\n", time_par, iter_par);
    printf("Speedup: %lf | Efficiency: %lf\n", speedup, efficiency);
    printf("Max diff: %.12e\n", max_diff);

    free(u_seq);
    free(u_par);
    free(f);
    return 0;
}