#include <errno.h>
#include <limits.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PI 3.14159265358979323846

// Параметры рынка: S0 - цена акции, K - страйк (цена исполнения опциона), r - ставка,
// sigma - волатильность, T - срок в годах.
typedef struct
{
    double s0, k, r, sigma, t;
} Market;

// аналитическое решение (формула Блэка-Шоулса)

static double normal_cdf(double x)
{
    return 0.5 * erfc(-x / sqrt(2.0));
}

static double black_scholes(Market m)
{
    double discounted_k = m.k * exp(-m.r * m.t);
    double vol = m.sigma * sqrt(m.t);
    // При известной выплате формула с делением на vol неприменима.
    if (vol == 0.0)
        return fmax(m.s0 - discounted_k, 0.0);

    double d1 = (log(m.s0) - log(m.k) + m.r * m.t) / vol + vol / 2;
    double d2 = d1 - vol;
    return m.s0 * normal_cdf(d1) - discounted_k * normal_cdf(d2);
}

// генератор MCG59: x(i+1) = a * x(i) mod 2^59

#define MCG_A 302875106592253ULL    // 13^13
#define MCG_MASK ((1ULL << 59) - 1) // остаток от деления на 2^59

// Вычисляет x(steps) = a^steps mod 2^59 (x(0) = 1), чтобы поток мог
// начать с нужного места общей последовательности, а не с её начала.
static uint64_t mcg_jump(uint64_t steps)
{
    uint64_t result = 1;
    uint64_t a = MCG_A;
    while (steps > 0)
    {
        if (steps % 2 == 1)
            result = (result * a) & MCG_MASK;
        a = (a * a) & MCG_MASK;
        steps /= 2;
    }
    return result;
}

// Следующее число из (0, 1).
static double mcg_next(uint64_t *x)
{
    *x = (*x * MCG_A) & MCG_MASK;
    return (double)*x / (double)(1ULL << 59);
}

// генератор Соболя (два измерения (x, y))

static void sobol_init(uint32_t vx[32], uint32_t vy[32])
{
    vx[0] = vy[0] = 1u << 31;
    for (int k = 1; k < 32; ++k)
    {
        vx[k] = vx[k - 1] / 2;
        vy[k] = vy[k - 1] ^ (vy[k - 1] / 2);
    }
}

// Число с номером i: складываем (XOR) направляющие числа для единичных
// битов номера i. При рандомизации применяем цифровой сдвиг XOR.
static double sobol_point(uint32_t i, const uint32_t v[32], uint32_t shift, double midpoint)
{
    uint32_t x = shift;
    for (int k = 0; i > 0; ++k, i /= 2)
        x ^= v[k] & (0u - i % 2);         // добавляем v[k], только если бит равен 1
    return (x + midpoint) / 4294967296.0; // делим на 2^32
}

// метод Монте-Карло

static double monte_carlo(Market m, int n, int threads, int use_sobol, int randomized, uint64_t key, int *actual_threads)
{
    double discounted_k = m.k * exp(-m.r * m.t);
    double vol = m.sigma * sqrt(m.t);
    if (vol == 0.0)
    {
        // Выплата одинакова во всех испытаниях, поэтому достаточно одного расчёта.
        *actual_threads = 1;
        return fmax(m.s0 - discounted_k, 0.0);
    }

    uint32_t vx[32], vy[32];
    sobol_init(vx, vy);
    // В сдвинутой сетке используем середины ячеек, чтобы исключить log(0).
    double midpoint = randomized ? 0.5 : 0.0;
    double sum = 0.0;

#pragma omp parallel num_threads(threads) reduction(+ : sum)
    {
        int id = omp_get_thread_num();
        int team = omp_get_num_threads();

#pragma omp single nowait
        {
            *actual_threads = team;
        }

        // Поток берёт свой блок одной общей последовательности,
        // поэтому при любом числе потоков используются одни и те же числа.
        long long begin = (long long)n * id / team;
        long long end = (long long)n * (id + 1) / team;

        uint64_t state = 1;
        if (!use_sobol)
            state = mcg_jump(key + 2 * begin); // на каждую точку тратим 2 числа

        for (long long i = begin; i < end; ++i)
        {
            double u, v;
            if (use_sobol)
            {
                uint32_t index = randomized ? i : i + 1;
                u = sobol_point(index, vx, (uint32_t)key, midpoint);
                v = sobol_point(index, vy, (uint32_t)(key >> 32), midpoint);
            }
            else
            {
                u = mcg_next(&state);
                v = mcg_next(&state);
            }

            // Преобразование Бокса-Мюллера: два равномерных числа -> нормальное.
            double z = sqrt(-2.0 * log(u)) * cos(2.0 * PI * v);

            // Дисконтируем до вычитания страйка: множитель exp(r*T) сокращается.
            double discounted_stock = m.s0 * exp(vol * (z - 0.5 * vol));
            sum += fmax(discounted_stock - discounted_k, 0.0);
        }
    }

    // Средняя дисконтированная выплата (формула (11)).
    return sum / n;
}

// разбор аргументов

// Целое число > 0 или 0, если строка некорректна.
static int read_int(const char *text)
{
    char *end;
    errno = 0;
    long value = strtol(text, &end, 10);
    if (end == text || *end != '\0' || errno != 0 || value < 1 || value > INT_MAX)
        return 0;
    return (int)value;
}

// Вещественное число или NAN, если строка некорректна.
static double read_double(const char *text)
{
    char *end;
    errno = 0;
    double value = strtod(text, &end);
    if (end == text || *end != '\0' || errno != 0 || !isfinite(value))
        return NAN;
    return value;
}

int main(int argc, char **argv)
{
    uint64_t key = 0;
    int randomized = argc == 6 || argc == 11;
    if (randomized)
    {
        char *end;
        const char *value = argv[argc - 1];
        errno = 0;
        key = strtoull(value, &end, 10);
        if (strcmp(argv[argc - 2], "--key") != 0 || value[0] < '0' ||
            value[0] > '9' || *end != '\0' || errno != 0)
        {
            fprintf(stderr, "Ожидается --key и целое беззнаковое 64-битное число.\n");
            return 1;
        }
        argc -= 2;
    }
    if (argc != 4 && argc != 9)
    {
        fprintf(stderr, "Использование: %s mcg59|sobol N ПОТОКИ [S0 K r sigma T] [--key число]\n", argv[0]);
        return 1;
    }

    int use_sobol = strcmp(argv[1], "sobol") == 0;
    int use_mcg = strcmp(argv[1], "mcg59") == 0;
    int n = read_int(argv[2]);
    int threads = read_int(argv[3]);

    Market m = {100, 100, 0.05, 0.2, 1}; // параметры по умолчанию
    if (argc == 9)
    {
        m.s0 = read_double(argv[4]);
        m.k = read_double(argv[5]);
        m.r = read_double(argv[6]);
        m.sigma = read_double(argv[7]);
        m.t = read_double(argv[8]);
    }

    // Проверки записаны так, что NAN (ошибка разбора) тоже не проходит.
    if ((!use_sobol && !use_mcg) || n == 0 || threads == 0 ||
        !(m.s0 > 0 && m.k > 0 && m.r >= 0 && m.r <= 1 && m.sigma >= 0 && m.t >= 0))
    {
        fprintf(stderr, "Метод: mcg59 или sobol; N и потоки - целые > 0; "
                        "S0, K > 0; sigma, T >= 0; r от 0 до 1.\n");
        return 1;
    }

    double exact = black_scholes(m);

    int actual_threads = 0;
    double start = omp_get_wtime();
    double price = monte_carlo(m, n, threads, use_sobol, randomized, key, &actual_threads);
    double elapsed = omp_get_wtime() - start;

    if (!isfinite(exact) || !isfinite(price))
    {
        fprintf(stderr, "Параметры дают слишком большие числа.\n");
        return 1;
    }

    printf("method=%s n=%d threads=%d exact=%.12g price=%.12g error=%.12g time=%.9f\n",
           argv[1], n, actual_threads, exact, price, fabs(price - exact), elapsed);
    return 0;
}