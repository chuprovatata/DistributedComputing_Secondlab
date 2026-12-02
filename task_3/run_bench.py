import csv
import os
import re
import statistics
import subprocess
import sys

BIN = "./task_3"
REPEATS = 3

# Параметры экспериментов
SCALING_GRIDS = [250, 500, 1000]
SCALING_THREADS = [1, 2, 4, 8]
SCALING_BS = 32

BLOCK_GRID = 500
BLOCK_THREADS = 8
BLOCK_SIZES = [16, 32, 64, 128, 256]


def run_once(p, n, bs):
    res = subprocess.run(
        [BIN, str(p), str(n), str(bs)],
        capture_output=True,
        text=True,
        check=True,
    )
    out = res.stdout
    m_seq = re.search(r"Seq:\s+([0-9.]+)\s+s\s+\((\d+)\s+iters\)", out)
    m_par = re.search(r"Par:\s+([0-9.]+)\s+s\s+\((\d+)\s+iters\)", out)
    m_diff = re.search(r"Max diff:\s+([0-9eE.+-]+)", out)

    if not (m_seq and m_par and m_diff):
        raise RuntimeError(f"Не удалось разобрать вывод:\n{out}")

    return (
        float(m_seq.group(1)),
        float(m_par.group(1)),
        int(m_par.group(2)),
        float(m_diff.group(1)),
    )


def benchmark(p, n, bs):
    seq_times, par_times, diffs = [], [], []
    iters = 0
    for _ in range(REPEATS):
        t_seq, t_par, iters, diff = run_once(p, n, bs)
        seq_times.append(t_seq)
        par_times.append(t_par)
        diffs.append(diff)

    med_seq = statistics.median(seq_times)
    med_par = statistics.median(par_times)
    speedup = med_seq / med_par
    efficiency = speedup / p
    max_diff = max(diffs)

    return {
        "n": n,
        "bs": bs,
        "p": p,
        "iters": iters,
        "seq_s": round(med_seq, 6),
        "par_s": round(med_par, 6),
        "speedup": round(speedup, 4),
        "efficiency": round(efficiency, 4),
        "max_diff": f"{max_diff:.2e}",
    }


def save_csv(filename, rows):
    fieldnames = ["n", "bs", "p", "iters", "seq_s", "par_s", "speedup", "efficiency", "max_diff"]
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    if not os.path.isfile(BIN):
        print(f"Ошибка: файл {BIN} не найден. Сначала скомпилируй task_3.c", file=sys.stderr)
        sys.exit(1)

    print("Эксперимент 1: Масштабируемость (потоки x сетка)", flush=True)
    exp1_rows = []
    for n in SCALING_GRIDS:
        for p in SCALING_THREADS:
            print(f"Запуск: n={n}, p={p}, bs={SCALING_BS} ({REPEATS} повтора)...", end=" ", flush=True)
            row = benchmark(p, n, SCALING_BS)
            exp1_rows.append(row)
            print(
                f"Seq={row['seq_s']}s | Par={row['par_s']}s | "
                f"S={row['speedup']} | E={row['efficiency']} | diff={row['max_diff']}",
                flush=True,
            )
    save_csv("exp1_scaling.csv", exp1_rows)
    print("Сохранено в exp1_scaling.csv\n", flush=True)

    print("Эксперимент 2: Зависимость от размера блока", flush=True)
    exp2_rows = []
    for bs in BLOCK_SIZES:
        print(f"Запуск: n={BLOCK_GRID}, p={BLOCK_THREADS}, bs={bs} ({REPEATS} повтора)...", end=" ", flush=True)
        row = benchmark(BLOCK_THREADS, BLOCK_GRID, bs)
        exp2_rows.append(row)
        print(
            f"Seq={row['seq_s']}s | Par={row['par_s']}s | "
            f"S={row['speedup']} | E={row['efficiency']} | diff={row['max_diff']}",
            flush=True,
        )
    save_csv("exp2_blocks.csv", exp2_rows)
    print("Сохранено в exp2_blocks.csv", flush=True)


if __name__ == "__main__":
    main()