import argparse
import csv
import math
import random
import statistics
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


SIZES = [2**10, 2**14, 2**18, 2**22]
THREADS = [1, 2, 4, 8, 12]
METHODS = ["mcg59", "sobol"]
REPEATS = 5
ACCURACY_SIZES = [2**k for k in range(10, 23)]
ACCURACY_REPEATS = 32


def run(method, n, threads, market=(), key=None):
    args = ["./option", method, str(n), str(threads), *map(str, market)]
    if key is not None:
        args.extend(["--key", str(key)])
    output = subprocess.check_output(args, text=True)
    result = dict(field.split("=") for field in output.split())
    if int(result["threads"]) != threads:
        raise RuntimeError(f"Запрошено {threads} потоков, получено {result['threads']}")
    return result


def save(filename, rows):
    with open(filename, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def measure():
    rows = []
    for method in METHODS:
        for n in SIZES:
            print(method, n, flush=True)
            for threads in THREADS:
                times = []
                for _ in range(REPEATS):
                    result = run(method, n, threads)
                    times.append(float(result["time"]))
                median = statistics.median(times)
                price = float(result["price"])
                if threads == 1:
                    baseline = median
                    reference_price = price
                # Порядок сложения в reduction может менять последние разряды.
                if not math.isclose(price, reference_price, rel_tol=1e-9, abs_tol=1e-10):
                    raise RuntimeError("Оценка изменилась при разбиении последовательности")
                speedup = baseline / median
                rows.append(dict(method=method, n=n, threads=threads, exact=result["exact"],
                                 price=price, error=float(result["error"]), time=median,
                                 speedup=speedup, efficiency=speedup / threads))
    return rows


def draw(rows):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    for axes_row, method in zip(axes, METHODS):
        for key, label, ax in zip(("time", "speedup", "efficiency"),
                                  ("Медианное время, с", "Ускорение", "Эффективность, доля"),
                                  axes_row):
            for n in SIZES:
                series = [r for r in rows if r["method"] == method and r["n"] == n]
                ax.plot(THREADS, [r[key] for r in series], "o-", label=f"N = {n:,}".replace(",", " "))
            ax.set(title=f"{method.upper()} · {label}", xlabel="Число потоков", xticks=THREADS)
            ax.grid(alpha=0.3)
        axes_row[0].set_yscale("log")
    axes[0, 0].legend(fontsize=8)
    fig.savefig("performance.png", dpi=150)
    plt.close(fig)



def measure_accuracy():
    rows = []
    rng = random.Random(2026)
    for method in METHODS:
        for series in range(ACCURACY_REPEATS):
            # Два числа MCG59 на испытание. Все N серии используют один префикс.
            key = (2 * max(ACCURACY_SIZES) * series if method == "mcg59"
                   else rng.getrandbits(64))
            for n in ACCURACY_SIZES:
                result = run(method, n, 1, key=key)
                rows.append(dict(method=method, series=series + 1, key=key, n=n,
                                 exact=result["exact"], price=result["price"],
                                 error=float(result["error"])))
    save("accuracy.csv", rows)
    fig, ax = plt.subplots(layout="constrained")
    for method in METHODS:
        medians, lower, upper = [], [], []
        for n in ACCURACY_SIZES:
            errors = [r["error"] for r in rows if r["method"] == method and r["n"] == n]
            q1, median, q3 = statistics.quantiles(errors, n=4, method="inclusive")
            medians.append(median)
            lower.append(q1)
            upper.append(q3)
        line, = ax.loglog(ACCURACY_SIZES, medians, "o-", label=method.upper())
        ax.fill_between(ACCURACY_SIZES, lower, upper, color=line.get_color(), alpha=0.18)
    ax.set(xlabel="Число испытаний N", ylabel="Абсолютная ошибка цены",
           title=f"Медиана и межквартильный интервал по {ACCURACY_REPEATS} сериям")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig("accuracy.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--accuracy-only", action="store_true", help="Только эксперимент с точностью")
    args = parser.parse_args()
    measure_accuracy()
    if args.accuracy_only:
        raise SystemExit(0)
    rows = measure()
    save("results.csv", rows)
    draw(rows)

    # Влияние цены исполнения при прочих равных условиях.
    strikes = []
    for k in (80, 100, 120):
        for method in METHODS:
            result = run(method, SIZES[-1], 1, (100, k, 0.05, 0.2, 1))
            strikes.append(dict(k=k, method=method, n=result["n"], exact=result["exact"],
                                price=result["price"], error=result["error"]))
    save("strikes.csv", strikes)
