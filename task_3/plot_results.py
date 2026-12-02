import csv
from collections import defaultdict
import matplotlib.pyplot as plt


def read_csv(filename):
    with open(filename, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_scaling(rows):
    by_n = defaultdict(list)
    for r in rows:
        by_n[int(r["n"])].append({
            "p": int(r["p"]),
            "seq": float(r["seq_s"]),
            "par": float(r["par_s"]),
            "speedup": float(r["speedup"]),
            "eff": float(r["efficiency"]),
        })

    # Время выполнения
    plt.figure(figsize=(7, 4.5))
    for n, data in sorted(by_n.items()):
        data.sort(key=lambda x: x["p"])
        ps = [d["p"] for d in data]
        pars = [d["par"] for d in data]
        plt.plot(ps, pars, marker="o", label=f"n = {n}")
    plt.title("Время выполнения параллельной версии")
    plt.xlabel("Число потоков (p)")
    plt.ylabel("Время, с")
    plt.xticks(sorted({int(r["p"]) for r in rows}))
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig("plot1_time.png", dpi=300)
    plt.close()

    # Ускорение
    plt.figure(figsize=(7, 4.5))
    all_p = sorted({int(r["p"]) for r in rows})
    plt.plot(all_p, all_p, linestyle="--", color="gray", label="Идеальное (S = p)")
    for n, data in sorted(by_n.items()):
        data.sort(key=lambda x: x["p"])
        ps = [d["p"] for d in data]
        sp = [d["speedup"] for d in data]
        plt.plot(ps, sp, marker="o", label=f"n = {n}")
    plt.title("Ускорение (Speedup)")
    plt.xlabel("Число потоков (p)")
    plt.ylabel("Ускорение S(p)")
    plt.xticks(all_p)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig("plot2_speedup.png", dpi=300)
    plt.close()

    # Эффективность
    plt.figure(figsize=(7, 4.5))
    for n, data in sorted(by_n.items()):
        data.sort(key=lambda x: x["p"])
        ps = [d["p"] for d in data]
        eff = [d["eff"] for d in data]
        plt.plot(ps, eff, marker="o", label=f"n = {n}")
    plt.title("Эффективность распараллеливания")
    plt.xlabel("Число потоков (p)")
    plt.ylabel("Эффективность E(p) = S(p) / p")
    plt.xticks(all_p)
    plt.axhline(1.0, linestyle="--", color="gray", label="Идеальная (E = 1)")
    plt.ylim(bottom=0)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig("plot3_efficiency.png", dpi=300)
    plt.close()


def plot_blocks(rows):
    rows = sorted(rows, key=lambda r: int(r["bs"]))
    bs = [int(r["bs"]) for r in rows]
    par = [float(r["par_s"]) for r in rows]
    sp = [float(r["speedup"]) for r in rows]
    n = rows[0]["n"]
    p = rows[0]["p"]

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(bs, par, marker="o", color="tab:blue", label="Время (с)")
    ax1.set_xlabel("Размер блока (bs)")
    ax1.set_ylabel("Время выполнения, с", color="tab:blue")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(bs)
    ax1.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax1.grid(True, linestyle="--", alpha=0.6)

    ax2 = ax1.twinx()
    ax2.plot(bs, sp, marker="s", linestyle="--", color="tab:orange", label="Ускорение")
    ax2.set_ylabel("Ускорение S", color="tab:orange")

    plt.title(f"Зависимость от размера блока (n = {n}, p = {p})")
    fig.tight_layout()
    plt.savefig("plot4_blocks.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    plot_scaling(read_csv("exp1_scaling.csv"))
    plot_blocks(read_csv("exp2_blocks.csv"))
    print("Готово: plot1_time.png, plot2_speedup.png, plot3_efficiency.png, plot4_blocks.png")