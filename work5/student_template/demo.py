"""
Визуализация для отчёта. Создаёт в папке img/:
  contour.png      — линии уровня, популяция в моменты snapshots и траектория лучшего решения
  convergence.png  — сходимость (lg ошибки от числа вычислений) с моментами переключения методов
  boxplot.png      — гибрид против отдельных компонентов (серия запусков)
  boxplot_<nfe/10>.png — то же при бюджете в 10 раз меньше
  surface.png      — 3D-поверхность функции

    python demo.py --func rastrigin --runs 30
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import optimizer as OPT
from functions import get_function
from run import run_once

os.makedirs("img", exist_ok=True)


def grid(tf, n=300):
    x1 = np.linspace(*tf.bounds[0], n)
    x2 = np.linspace(*tf.bounds[1], n)
    X1, X2 = np.meshgrid(x1, x2)
    Z = np.apply_along_axis(tf, 0, np.stack([X1, X2]))
    return X1, X2, Z


def _draw_panel(ax, tf, res, X1, X2, Z, box=None):
    zl = Z - Z.min() + 1e-9
    cs = ax.contourf(X1, X2, np.log10(zl), levels=40, cmap="viridis", alpha=0.85)
    snaps = res.get("snapshots", [])
    palette = ["tab:red", "tab:orange", "tab:purple", "gold", "tab:cyan", "tab:pink"]
    colors = [palette[i % len(palette)] for i in range(len(snaps))]
    for (nfe, name, pts), c in zip(snaps, colors):
        ax.scatter(pts[:, 0], pts[:, 1], s=12, color=c, edgecolor="k", lw=0.3, label=f"{name} (NFE={nfe})")
    path = res.get("path", [])
    if path:
        P = np.array([p for _, p in path])
        ax.plot(P[:, 0], P[:, 1], "-o", color="white", ms=3, lw=1.2, mec="k", mew=0.4,
                label="траектория лучшего решения")
    for p in tf.x_star:
        ax.plot(*p, "w*", ms=14, mec="k")
    ax.plot(*res["x"], "rx", ms=12, mew=2.5, label="найденное решение")
    if box is not None:
        ax.set_xlim(box[0]); ax.set_ylim(box[1])
    ax.set_xlabel("x1"); ax.set_ylabel("x2")
    return cs


def plot_contour(tf, res, X1, X2, Z):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 6))
    cs = _draw_panel(a1, tf, res, X1, X2, Z)
    a1.set_title(f"{tf.title}: вся область (★ — x*)")
    lo, hi = np.array(tf.lower, float), np.array(tf.upper, float)
    r = (hi - lo) * 0.05
    c = np.asarray(res["x"], float)
    box = [(max(lo[k], c[k] - r[k]), min(hi[k], c[k] + r[k])) for k in (0, 1)]
    Xz1, Xz2 = np.meshgrid(np.linspace(*box[0], 300), np.linspace(*box[1], 300))
    Zz = np.apply_along_axis(tf, 0, np.stack([Xz1, Xz2]))
    _draw_panel(a2, tf, res, Xz1, Xz2, Zz, box)
    a2.set_title("увеличено вокруг найденного решения")
    fig.subplots_adjust(left=0.06, bottom=0.2, right=0.9, wspace=0.2)
    cax = fig.add_axes([0.92, 0.25, 0.012, 0.6])
    fig.colorbar(cs, cax=cax, label="lg(f − min f + 1e−9)")
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.savefig("img/contour.png", dpi=140); plt.close(fig)


def plot_convergence(tf, res):
    h = np.array(res["history"], dtype=float)
    e = np.maximum((h - tf.f_star) / max(1, abs(tf.f_star)), 1e-12)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(np.arange(1, len(e) + 1), e, lw=1.6)
    for nfe, name in res.get("switches", []):
        ax.axvline(nfe, color="gray", ls="--", lw=1)
        ax.text(nfe, 0.96, f"{name} ", rotation=90, va="top", ha="right", fontsize=8,
                transform=ax.get_xaxis_transform(),
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
    ax.axhline(tf.eps, color="tab:red", ls=":", label="порог успеха ε")
    ax.set_xlabel("число вычислений f"); ax.set_ylabel("нормированная ошибка лучшего решения")
    ax.set_title("Сходимость"); ax.legend(); ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig("img/convergence.png", dpi=140); plt.close(fig)


def plot_box(tf, runs, nfe, variants, fname="img/boxplot.png"):
    data, labels = [], []
    for label, params in variants:
        errs = []
        for s in range(1, runs + 1):
            old = dict(OPT.DEFAULTS); OPT.DEFAULTS.update(params)
            try:
                out, _ = run_once(tf, s, nfe)
            finally:
                OPT.DEFAULTS.clear(); OPT.DEFAULTS.update(old)
            errs.append(np.log10(max(out["e"], 1e-12)))
        data.append(errs); labels.append(label)
        print(f"{label:<28} доля успехов = {np.mean(np.array(errs) <= np.log10(tf.eps)):.2f}")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot(data)
    ax.set_xticks(range(1, len(labels) + 1), labels)
    ax.axhline(np.log10(tf.eps), color="tab:red", ls=":", label="порог успеха ε")
    ax.set_ylabel("lg нормированной ошибки"); ax.set_title(f"Гибрид и компоненты, {runs} запусков, бюджет {nfe}")
    ax.legend(); fig.tight_layout(); fig.savefig(fname, dpi=140); plt.close(fig)


def plot_surface(X1, X2, Z, tf):
    fig = plt.figure(figsize=(6.5, 5))
    ax = fig.add_subplot(projection="3d")
    s = slice(None, None, 3)
    ax.plot_surface(X1[s, s], X2[s, s], Z[s, s], cmap="viridis", lw=0, antialiased=True)
    ax.set_title(tf.title); ax.set_xlabel("x1"); ax.set_ylabel("x2")
    fig.tight_layout(); fig.savefig("img/surface.png", dpi=140); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--func", default="rastrigin")
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--nfe", type=int, default=10_000)
    a = ap.parse_args()
    tf = get_function(a.func)
    out, res = run_once(tf, 1, a.nfe)
    print(f"x* = ({out['x1']:.6f}, {out['x2']:.6f})  f = {out['f']:.10g}  время = {out['time_s']:.4f} с")
    X1, X2, Z = grid(tf)
    plot_contour(tf, res, X1, X2, Z)
    plot_convergence(tf, res)
    plot_surface(X1, X2, Z, tf)
    variants = [
        ("гибрид ГА + ломаные", {}),
        ("только ГА", {"local_share": 0.0}),
        ("только ломаные", {"local_share": 1.0}),
    ]
    plot_box(tf, a.runs, a.nfe, variants)
    plot_box(tf, a.runs, a.nfe // 10, variants, f"img/boxplot_{a.nfe // 10}.png")
    print("Рисунки сохранены в img/")
