# -*- coding: utf-8 -*-
"""The data figures of the paper, drawn from the files in results/.

python plot_figures.py [folder of the results] [folder for the figures] [dpi]
fig2 gain by distance and by frequency of the goal, fig3 five recommenders without and with a goal, fig4 differences between lists, fig5 steps on one list only, and arrivals and hits by the weight of the goal, figS1 price of the skills (Online Resource 1)
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "figures"
DPI = int(sys.argv[3]) if len(sys.argv) > 3 else 600
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Inter", "Arial", "DejaVu Sans"]})

SRC, NAME = ("jobhop", "karrierewege"), {"jobhop": "JobHop v2", "karrierewege": "Karrierewege"}
COL, MARK = {"jobhop": "#1F5F8B", "karrierewege": "#C77C11"}, {"jobhop": "o", "karrierewege": "s"}
W, Z, INK, GRID, FRAME, GREEN = 119 / 25.4, 8, "#1F2933", "#DDE3E7", "#4F6B7A", "#17705D"
SAY = dict(fontsize=Z, color=INK)
load = lambda name: json.loads((RES / name).read_text(encoding="utf-8"))
T, C, Y = load("tables.json")["sources"], load("choose.json"), load("additions/panel_look.json")


def clean(ax):
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    for k in ("left", "bottom"):
        ax.spines[k].set(color=FRAME, linewidth=0.7)
    ax.tick_params(length=2.5, width=0.6, color=FRAME, labelsize=Z, labelcolor=INK)
    ax.set_axisbelow(True)


def below(ax, label, letter):
    """Axis label with the letter of the panel under it."""
    ax.set_xlabel(f"{label}\n{letter}", labelpad=2, linespacing=1.35, **SAY)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=DPI)
    plt.close(fig)


def gain_by_part():
    fig, axs = plt.subplots(2, 2, figsize=(W, 4.7), sharey="row", gridspec_kw={"width_ratios": [5, 4.6]})
    fig.subplots_adjust(left=0.125, right=0.995, top=0.985, bottom=0.137, wspace=0.2, hspace=0.41)
    cut = [("distance", ["1", "2", "3", "4", "5+"], "Records from the step to the goal"), ("usual", ["seldom", "sometimes", "usually"], "Goal after the occupation held")]
    for r, (k, label) in enumerate((("H1 method minus CF", "Model minus CF branch"), ("H2 method minus the same with one move", "Model minus lookahead"))):
        for c, (part, ticks, xlabel) in enumerate(cut):
            ax = axs[r, c]
            for j, s in enumerate(SRC):
                d = T[s]["tests"][k][part]
                x = [i + (j - 0.5) * 0.16 for i in range(len(d))]
                for a, t in zip(x, d):
                    ax.plot([a, a], [t["low"], t["high"]], color=COL[s], lw=1.1)
                ax.plot(x, [t["est"] for t in d], marker=MARK[s], color=COL[s], ms=3.6, lw=0.8, label=NAME[s])
            ax.axhline(0, color=INK, lw=0.7)
            ax.set_xticks(range(len(ticks)), ticks)
            ax.set_xlim(-0.35, len(ticks) - 0.65)
            below(ax, xlabel, "(" + "abcd"[2 * r + c] + ")")
            if c == 0:
                ax.set_ylabel(label, labelpad=2, **SAY)
            ax.grid(axis="y", color=GRID, lw=0.5)
            clean(ax)
    axs[0, 0].legend(frameon=False, fontsize=Z, loc="upper right", handletextpad=0.4, borderaxespad=0.1, labelspacing=0.25)
    fig.align_ylabels(axs[:, 0])
    save(fig, "fig2_gain_by_distance_and_frequency")


def five_recommenders():
    rows = (("CF branch without history", "RULE"), ("CF branch", "COUNT"), ("STEP", "STEP"), ("SASRec", "SASREC"), ("Recurrent network", "GRU"))
    fig, axs = plt.subplots(2, 1, figsize=(W, 3.95))
    fig.subplots_adjust(left=0.305, right=0.985, top=0.945, bottom=0.158, hspace=0.76)
    for ax, s, letter in zip(axs, SRC, ("(a)", "(b)")):
        q, t, ends = C["sources"][s], T[s], []
        for i, (label, b) in enumerate(rows):
            y = len(rows) - 1 - i
            goal = q["product"] if b == "COUNT" else [n for n in q["other_branches"] if n.split(":")[1] == b][0]
            g = t["estimates"]["product minus CF"] if b == "COUNT" else t["tests"][f"S9b z on {b} minus {b}"]
            x0, x1 = t["lists"][f"p:{b}"]["HR@5"]["est"], t["lists"][goal]["HR@5"]["est"]
            ax.plot([x0, x1], [y, y], color=COL[s], lw=1.3, solid_capstyle="butt", zorder=2)
            ax.plot(x0, y, MARK[s], mfc="white", mec=COL[s], ms=4.6, mew=1.0, zorder=3, label="Without a goal" if i == 0 else None)
            ax.plot(x1, y, MARK[s], color=COL[s], ms=4.6, zorder=3, label="With the arrival value" if i == 0 else None)
            ends.append((x0, x1, y, f"+{g['est']:.2f} [{g['low']:.2f}, {g['high']:.2f}]"))
        lo, hi = min(e[0] for e in ends), max(e[1] for e in ends)
        ax.set_xlim(lo - 0.05 * (hi - lo), hi + 0.52 * (hi - lo))
        for _, x1, y, text in ends:
            ax.text(x1 + 0.035 * (hi - lo), y, text, va="center", ha="left", **SAY)
        ax.set_ylim(-0.55, len(rows) - 0.45)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
        ax.xaxis.set_major_locator(plt.MultipleLocator(1))
        below(ax, f"HR@5 on {NAME[s]}, percent", letter)
        ax.grid(axis="x", color=GRID, lw=0.5)
        clean(ax)
        ax.tick_params(axis="y", length=0)
        ax.legend(frameon=False, fontsize=Z, loc="lower center", bbox_to_anchor=(0.5, 0.96), ncol=2, columnspacing=1.2, handletextpad=0.3)
    save(fig, "fig3_five_recommenders")


def differences():
    rows = [("tests", "H1 method minus CF", "Model minus CF branch (H1)"), ("tests", "H2 method minus the same with one move", "Model minus lookahead (H2)"), ("tests", "H2 beside it, products", "Product minus lookahead"), ("tests", "S3 z minus best counted path", "Product minus best path (G2)"),
            ("tests", "S2 z minus counting without a process", "Product minus frequency (G9)"), ("tests", "S4 method minus product", "Model minus product"), ("tests", "S5b hits, TOPSIS minus weighted sum", "Model minus weighted sum"),
            ("tests", "S7 network form minus network look one move ahead", "Network form minus lookahead"), ("tests", "S8a network form minus best of G5 and G6", "Network form minus best of G5, G6"), ("tests", "S8b network form minus best path of the network", "Network form minus G3"),
            ("estimates", "price, product minus best list with a network", "Product minus best network list"), ("estimates", "price, method minus best list with a network", "Model minus best network list")]
    fig, ax = plt.subplots(figsize=(W, 3.35))
    fig.subplots_adjust(left=0.425, right=0.985, top=0.93, bottom=0.115)
    for i, (part, k, _) in enumerate(rows):
        for j, s in enumerate(SRC):
            t, y = T[s][part][k], len(rows) - 1 - i + (0.17 if j == 0 else -0.17)
            ax.plot([t["low"], t["high"]], [y, y], color=COL[s], lw=1.2, solid_capstyle="butt")
            ax.plot(t["est"], y, MARK[s], color=COL[s], ms=3.8, label=NAME[s] if i == 0 else None)
    ax.axvline(0, color=INK, lw=0.7)
    ax.set_yticks(range(len(rows)), [r[2] for r in rows][::-1])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xticks([-1, 0, 1, 2])
    ax.set_xlabel("Difference of HR@5 in points", labelpad=2, **SAY)
    ax.grid(axis="x", color=GRID, lw=0.5)
    clean(ax)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, fontsize=Z, loc="lower right", bbox_to_anchor=(1.0, 0.98), ncol=2, columnspacing=1.4, handletextpad=0.4)
    save(fig, "fig4_differences")


def hits_against_arrivals():
    """(a) Steps that only one of two lists held, how often the goal was reached after them. (b) Arrivals and hits against the list without a goal by the weight of the goal."""
    stated = load("stated_goals/result.json")["1979"]["only on one list"]
    powers = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(W, 2.65), gridspec_kw={"width_ratios": [1.06, 1]})
    fig.subplots_adjust(left=0.182, right=0.985, top=0.862, bottom=0.236, wspace=0.66)
    rows = []
    for s in SRC:
        o = Y[s]["balance"]["only on one list"]
        o = o[next(k for k in o if k.startswith("t:cs:") and k.endswith("| p"))]
        rows.append((NAME[s], COL[s], MARK[s], o["second"], o["first"], o["first minus second"]))
    rows.append(("Stated goals", GREEN, "^", stated["CF"], stated["PAPER"], stated["difference"]))
    box = dict(fc="white", ec="none", pad=0.6)
    for y, (name, c, m, a, b, d) in enumerate(reversed(rows)):
        ax.plot([a, b], [y, y], color=c, lw=1.3, zorder=2)
        ax.plot(a, y, m, mfc="white", mec=c, ms=5.2, mew=1.1, zorder=3)
        ax.plot(b, y, m, color=c, ms=5.2, zorder=3)
        ax.annotate(f"+{d['est']:.2f} [{d['low']:.2f}, {d['high']:.2f}]", ((a + b) / 2 if y == 0 else b, y), xytext=(0, 6) if y == 0 else (7, 0), textcoords="offset points",
                    ha="center" if y == 0 else "left", va="bottom" if y == 0 else "center", zorder=1.5, bbox=box, **SAY)
    ax.set_yticks(range(3))
    ax.set_yticklabels([r[0] for r in reversed(rows)])
    ax.set_ylim(-0.55, 2.5)
    ax.set_xlim(0, 10.6)
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    below(ax, "Goal reached later, percent", "(a)")
    for s in SRC:
        L = Y[s]["balance"]["all goals"]["lists"]
        for key, ls in (("reached", "-"), ("listed", (0, (3, 1.6)))):
            bx.plot([0, *powers], [1] + [L[f"x:cs:{p}"][key] / L["p"][key] for p in powers], color=COL[s], ls=ls, marker=MARK[s], ms=3.2, lw=1.1, zorder=3)
    bx.axhline(1, color=INK, lw=0.6, zorder=1)
    bx.axvline(0.75, color="#8A9AA5", lw=0.8, ls=(0, (1, 1.5)), zorder=1)
    bx.annotate("chosen", (0.75, 2.93), xytext=(3, 0), textcoords="offset points", va="top", **SAY)
    bx.annotate("goal\nreached", (0.86, 2.2), ha="left", va="center", linespacing=1.05, zorder=1.5, bbox=box, **SAY)
    bx.annotate("steps\nlisted", (0.86, 0.3), ha="left", va="center", linespacing=1.05, zorder=1.5, bbox=box, **SAY)
    bx.set_xlim(-0.08, 3.12)
    bx.set_ylim(0, 3)
    bx.set_xticks([0, 1, 2, 3])
    bx.set_yticks([0, 1, 2, 3])
    bx.set_ylabel("Times the list without a goal", labelpad=3, **SAY)
    below(bx, "Power \u03b3 of the value", "(b)")
    for q in (ax, bx):
        q.grid(color=GRID, lw=0.5)
        clean(q)
    ax.grid(axis="y", visible=False)
    k = [Line2D([], [], color=INK, marker="o", ls="", mfc="white", mew=1.1, ms=5.2), Line2D([], [], color=INK, marker="o", ls="", ms=5.2)]
    ax.legend(k, ["Only on the list without a goal", "Only on the list with the goal"], frameon=False, fontsize=Z, loc="lower left", bbox_to_anchor=(-0.04, 0.985), labelspacing=0.2, handletextpad=0.2, borderaxespad=0.1)
    k = [Line2D([], [], color=COL[s], marker=MARK[s], ls="-", lw=1.1, ms=3.6) for s in SRC]
    bx.legend(k, [NAME[s] for s in SRC], frameon=False, fontsize=Z, loc="lower left", bbox_to_anchor=(0.0, 0.985), labelspacing=0.2, handletextpad=0.5, borderaxespad=0.1)
    save(fig, "fig5_hits_against_arrivals")


def price_of_skills():
    fig, axs = plt.subplots(1, 2, figsize=(170 / 25.4, 2.75))
    fig.subplots_adjust(left=0.076, right=0.994, top=0.985, bottom=0.215, wspace=0.42)
    for ax, s, letter in zip(axs, SRC, ("(a)", "(b)")):
        q = C["sources"][s]
        v, k = q["validation"], q["validation_skills"]
        for order, label, c, m in ((2, "TOPSIS", GREEN, "o"), (1, "Weighted sum", "#8A5A9E", "^")):
            share = q["method" if order == 2 else "sum"].split(":")[3]
            names = sorted((n for n in v if n.startswith(f"t:COUNT:cs:{share}:") and n.endswith(f":{order}")), key=lambda n: float(n.split(":")[4]))
            p = [(float(n.split(":")[4]), 100 * k[n], v[n] - v[q["product"]]) for n in names]
            ax.plot([x[1] for x in p], [x[2] for x in p], marker=m, color=c, ms=3.6, lw=1.0, label=label)
            chosen = [x for x in p if abs(x[0] - C["skill_weight"]["topsis" if order == 2 else "sum"]) < 1e-9][0]
            ax.plot(chosen[1], chosen[2], m, mfc="none", mec=c, ms=8.5, mew=1.1)
        ax.plot(100 * k[q["product"]], 0, "D", color=INK, ms=4, label="Plain product")
        ax.axhline(-0.3, color=FRAME, lw=0.8, ls=(0, (4, 3)))
        ax.set_ylim(-0.95, 0.1)
        ax.set_yticks([0, -0.3, -0.6, -0.9])
        ax.xaxis.set_major_locator(plt.MultipleLocator(5 if s == SRC[0] else 2))
        below(ax, "Skills of the goal covered, percent", letter)
        ax.set_ylabel("HR@5 minus product, points", labelpad=2, **SAY)
        ax.grid(color=GRID, lw=0.5)
        clean(ax)
    axs[0].legend(frameon=False, fontsize=Z, loc="lower left", handletextpad=0.4)
    save(fig, "figS1_price_of_skills")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (gain_by_part, five_recommenders, differences, hits_against_arrivals, price_of_skills):
        f()
    print("five figures in", OUT)
