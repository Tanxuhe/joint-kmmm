"""Recreate the paper figures and tables from the archived numeric summaries."""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import statistics
import struct
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OPT = {"OPTIMAL_TOL", "OPTIMAL_EXACT"}
TEXTWIDTH_IN = 6.27  # A4 (8.27 in) minus 2 x 1 in margins

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "STIXGeneral"],
        "font.size": 8.2,
        "axes.titlesize": 8.6,
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.4,
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#555555",
        "axes.linewidth": 0.75,
    }
)

C_JOINT = "#004488"  # Deep sea blue (solid, filled circle)
C_CG21 = "#DD6B20"  # Warm burnt orange (dashed, filled square)
C_BB = "#009988"  # Teal green (dash-dot, up-triangle)
C_DO = "#BB5566"  # Muted crimson (dotted, diamond)
C_GRAY = "#7F8C8D"


def _t(r: dict) -> float:
    v = r.get("wall_seconds")
    return float(v) if v is not None else float(r.get("runner_wall_seconds") or 300.0)


def _alg(r: dict) -> str:
    m = r.get("method")
    if m == "joint_par":
        if r.get("task_kind") == "curve":
            return "JOINT-C"
        return "JOINT-none" if r.get("pruning") == "none" else "JOINT"
    if m == "cg21":
        return "CG21-C" if r.get("task_kind") == "curve" else "CG21"
    if m == "cg21_screen":
        return "CG21-C" if r.get("task_kind") == "curve" else "CG21+screen"
    return {
        "hkw_mip": "HKW15",
        "cgkp19_bb": "CGKP19-BB",
        "cgkp19_ea": "CGKP19-EA",
        "do23": "GSGD23",
    }.get(
        m,
        "APS22-H"
        if (r.get("requested_mode") or r.get("execution_mode")) == "heuristic"
        else "APS22-Ex",
    )


def load_json(p: Path) -> list[dict]:
    return _restore_numbers(json.loads(p.read_text(encoding="utf-8")))


def _restore_numbers(value):
    if isinstance(value, dict):
        return {key: _restore_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_restore_numbers(item) for item in value]
    if isinstance(value, str) and value.startswith("~f64:"):
        token = value[5:].upper()
        token += "=" * (-len(token) % 8)
        return struct.unpack(">d", base64.b32decode(token))[0]
    return value


def save_fig(fig: plt.Figure, stem: str, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(
        output_dir / f"{stem}.png", dpi=260, bbox_inches="tight", pad_inches=0.04
    )
    plt.close(fig)


def build_fig03(large_q: list[dict], counted_candidates: int, output_dir: Path) -> None:
    qs = [50, 100, 200, 300, 500]
    by_cell = defaultdict(lambda: defaultdict(list))
    for r in large_q:
        cell = r["instance_id"].rsplit("_seed", 1)[0]
        by_cell[(r["problem_type"], cell)][_alg(r)].append(r)

    sel_jt, sel_jw, sp_jt, sp_jw = [], [], [], []
    sel_cg_t, sel_cg_w, sp_cg_t, sp_cg_w = [], [], [], []
    for q in qs:
        c_sel = f"selection_iid_n1000_dmax1000_q{q}"
        c_sp = f"sp_iid_random_sp_m1000_dmax1000_q{q}"
        sel_jt.append(
            statistics.mean(_t(r) for r in by_cell[("selection", c_sel)]["JOINT"])
        )
        sel_jw.append(
            statistics.mean(
                r["candidate_count"] for r in by_cell[("selection", c_sel)]["JOINT"]
            )
        )
        sp_jt.append(
            statistics.mean(
                _t(r) for r in by_cell[("series_parallel_path", c_sp)]["JOINT"]
            )
        )
        sp_jw.append(
            statistics.mean(
                r["candidate_count"]
                for r in by_cell[("series_parallel_path", c_sp)]["JOINT"]
            )
        )
        if q <= 100:
            sel_cg_t.append(
                statistics.mean(_t(r) for r in by_cell[("selection", c_sel)]["CG21"])
            )
            sel_cg_w.append(
                statistics.mean(
                    r["candidate_count"] for r in by_cell[("selection", c_sel)]["CG21"]
                )
            )
            sp_cg_t.append(
                statistics.mean(
                    _t(r) for r in by_cell[("series_parallel_path", c_sp)]["CG21"]
                )
            )
            sp_cg_w.append(
                statistics.mean(
                    r["candidate_count"]
                    for r in by_cell[("series_parallel_path", c_sp)]["CG21"]
                )
            )

    qs_cg_run = [50, 100]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN, 2.85))

    ax1.loglog(
        qs,
        sel_jw,
        "-o",
        color=C_JOINT,
        lw=1.65,
        ms=4.4,
        label=r"JOINT $|\widehat{W}_2|$",
    )
    ax1.loglog(
        qs_cg_run,
        sel_cg_w,
        "--s",
        color=C_CG21,
        lw=1.55,
        ms=4.4,
        label=r"CG21 $|C_{\mathrm{seq}}|$",
    )
    ax1.loglog(
        [100, 500],
        [sel_cg_w[1], counted_candidates],
        ":",
        color=C_CG21,
        lw=1.25,
        alpha=0.85,
    )
    ax1.scatter(
        [500],
        [counted_candidates],
        marker="s",
        s=28,
        facecolors="white",
        edgecolors=C_CG21,
        lw=1.3,
        zorder=5,
        label=r"CG21 ($q=500$, counted)",
    )

    q_ref2 = np.array([65.0, 420.0])
    ax1.loglog(q_ref2, 0.42 * q_ref2**2, ":", color="#888888", lw=0.95)
    ax1.text(285, 0.42 * 285**2 * 0.28, r"$\propto q^2$", color="#444444", fontsize=7.4)

    q_ref3 = np.array([155.0, 410.0])
    ax1.loglog(q_ref3, 4.8 * q_ref3**3, ":", color="#888888", lw=0.95)
    ax1.text(260, 4.8 * 260**3 * 2.4, r"$\propto q^3$", color="#444444", fontsize=7.4)

    ax1.annotate(
        r"$264\times$",
        xy=(100, sel_cg_w[1]),
        xytext=(52, 8.2e6),
        fontsize=7.1,
        color=C_CG21,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_CG21, lw=0.82),
    )
    ax1.annotate(
        r"$812\times$ ($2.03\times 10^8$)",
        xy=(482, 1.72e8),
        xytext=(155, 2.2e6),
        fontsize=7.0,
        color=C_CG21,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_CG21, lw=0.82),
    )

    ax1.set_xticks(qs)
    ax1.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax1.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax1.set_xlim(42, 620)
    ax1.set_ylim(1.0e3, 3.0e9)
    ax1.set_xlabel(r"Distinct deviations $q$")
    ax1.set_ylabel(r"Candidate count $|W|$")
    ax1.set_title(r"(a) Candidate compression (Selection; SP $\pm 0.02\%$)", pad=6)
    ax1.grid(True, which="major", ls=":", alpha=0.45, color="#BDBDBD")
    ax1.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="#DDDDDD",
        fontsize=5.9,
        handlelength=1.45,
        borderpad=0.25,
        labelspacing=0.25,
    )

    ax2.loglog(
        qs, sel_jt, "-o", color=C_JOINT, lw=1.65, ms=4.4, label="JOINT — Selection"
    )
    ax2.loglog(
        qs,
        sp_jt,
        "-^",
        color=C_JOINT,
        lw=1.45,
        ms=4.7,
        mfc="white",
        mew=1.2,
        label="JOINT — SP",
    )

    ax2.loglog(qs_cg_run, sel_cg_t, "--", color=C_CG21, lw=1.5)
    ax2.loglog([50], [sel_cg_t[0]], "s", color=C_CG21, ms=4.5, label="CG21 — Selection")
    ax2.loglog(
        [97.5],
        [sel_cg_t[1]],
        "s",
        color=C_CG21,
        mfc="white",
        mew=1.25,
        ms=4.9,
        zorder=6,
    )

    ax2.loglog(qs_cg_run, sp_cg_t, ":", color=C_CG21, lw=1.5)
    ax2.loglog(
        [50],
        [sp_cg_t[0]],
        "D",
        color=C_CG21,
        mfc="white",
        mew=1.2,
        ms=4.3,
        label="CG21 — SP",
    )
    ax2.loglog(
        [103.0],
        [sp_cg_t[1]],
        "D",
        color=C_CG21,
        mfc="white",
        mew=1.25,
        ms=4.7,
        zorder=6,
    )

    ax2.axhline(300.0, color="#777777", ls="-.", lw=0.9, alpha=0.85)
    ax2.text(255, 365.0, "300 s time limit", fontsize=6.9, color="#555555")

    ax2.annotate(
        "CG21 (Sel. & SP):\nboth 0/10 TL",
        xy=(101, 282),
        xytext=(108, 72),
        fontsize=6.5,
        color=C_CG21,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_CG21, lw=0.82),
    )
    ax2.annotate(
        "10/10 (44.1 s)",
        xy=(492, sel_jt[-1]),
        xytext=(265, 6.2),
        fontsize=6.7,
        color=C_JOINT,
        arrowprops=dict(arrowstyle="->", color=C_JOINT, lw=0.82),
    )
    ax2.annotate(
        "10/10 (91.6 s)",
        xy=(492, sp_jt[-1]),
        xytext=(255, 185),
        fontsize=6.7,
        color=C_JOINT,
        arrowprops=dict(arrowstyle="->", color=C_JOINT, lw=0.82),
    )

    ax2.set_xticks(qs)
    ax2.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax2.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax2.set_xlim(42, 620)
    ax2.set_ylim(0.50, 700)
    ax2.set_xlabel(r"Distinct deviations $q$")
    ax2.set_ylabel("Mean wall time (s)")
    ax2.set_title(r"(b) Runtime scaling ($n=m=1000$, 4 cores)", pad=6)
    ax2.grid(True, which="major", ls=":", alpha=0.45, color="#BDBDBD")
    ax2.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="#DDDDDD",
        fontsize=5.9,
        handlelength=1.45,
        borderpad=0.25,
        labelspacing=0.24,
    )

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "fig03_large_q_scaling", output_dir)


def build_fig04(budget_sensitivity: list[dict], output_dir: Path) -> None:
    cells = defaultdict(lambda: defaultdict(list))
    for row in budget_sensitivity:
        cells[(row["problem_type"], float(row["budget_axis"]))][_alg(row)].append(row)

    specs = [
        (
            "selection",
            [0.1, 0.25, 0.5, 0.75, 1.0],
            r"Budget ratio $\Gamma / p$",
            "(a) Selection ($n=80$)",
        ),
        (
            "series_parallel_path",
            [0.1, 0.25, 0.5, 0.75, 1.0],
            r"Budget ratio $\Gamma / \ell_{\mathrm{nom}}$",
            "(b) Series-Parallel SP ($m=80$)",
        ),
        (
            "min_knapsack",
            [1.0, 3.0, 6.0, 10.0, 15.0],
            r"Uncertainty budget $\Gamma$",
            "(c) Min-Knapsack ($n=50$)",
        ),
    ]
    styles = {
        "JOINT": ("-", "o", C_JOINT, 1.75),
        "CG21": ("--", "s", C_CG21, 1.55),
        "CGKP19-BB": ("-.", "^", C_BB, 1.55),
        "GSGD23": (":", "D", C_DO, 1.65),
    }

    fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH_IN, 2.75), sharey=True)
    for ax, (pt, xs, xlabel, title) in zip(axes, specs):
        ax.axhline(300.0, color="#888888", ls="--", lw=0.85, alpha=0.8, zorder=1)
        for alg, (ls, mk, col, lw) in styles.items():
            ys = [statistics.mean(_t(r) for r in cells[(pt, x)][alg]) for x in xs]
            oks = [
                sum(1 for r in cells[(pt, x)][alg] if r.get("status") in OPT)
                for x in xs
            ]
            ax.semilogy(xs, ys, linestyle=ls, color=col, lw=lw, zorder=3)

            for x, y, ok in zip(xs, ys, oks):
                mfc = col if ok == 10 else "white"
                ax.semilogy(
                    [x],
                    [y],
                    marker=mk,
                    color=col,
                    mfc=mfc,
                    mec=col,
                    mew=1.2,
                    ms=4.5,
                    linestyle="None",
                    zorder=5 if ok < 10 else 4,
                )

        ax.set_xticks(xs)
        if pt != "min_knapsack":
            ax.set_xticklabels(["0.1", "0.25", "0.5", "0.75", "1"])
            ax.set_xlim(0.03, 1.07)
        else:
            ax.set_xticklabels(["1", "3", "6", "10", "15"])
            ax.set_xlim(0.2, 15.9)
        ax.set_xlabel(xlabel)
        ax.set_title(title, pad=6)
        ax.grid(True, which="major", ls=":", alpha=0.45, color="#BDBDBD")
        ax.set_ylim(0.04, 620)

    axes[0].set_ylabel("Mean wall time (s, log scale)")
    axes[0].text(
        0.55,
        375,
        "GSGD23: all 300 s TL (0/50)",
        ha="center",
        va="bottom",
        fontsize=6.6,
        color=C_DO,
        fontweight="bold",
    )
    axes[1].text(
        0.98, 360, "300 s TL", ha="right", va="bottom", fontsize=6.6, color="#666666"
    )

    handles = [
        Line2D(
            [0], [0], color=C_JOINT, ls="-", marker="o", ms=4.5, lw=1.7, label="JOINT"
        ),
        Line2D(
            [0], [0], color=C_CG21, ls="--", marker="s", ms=4.5, lw=1.5, label="CG21"
        ),
        Line2D(
            [0], [0], color=C_BB, ls="-.", marker="^", ms=4.6, lw=1.5, label="CGKP19-BB"
        ),
        Line2D(
            [0], [0], color=C_DO, ls=":", marker="D", ms=4.3, lw=1.6, label="GSGD23"
        ),
        Line2D(
            [0],
            [0],
            color="#444444",
            ls="None",
            marker="o",
            mfc="#444444",
            ms=4.2,
            label="Filled: 10/10 solved",
        ),
        Line2D(
            [0],
            [0],
            color="#444444",
            ls="None",
            marker="o",
            mfc="white",
            mew=1.2,
            ms=4.2,
            label="Hollow: <10/10 (TL)",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.52, -0.02),
        columnspacing=1.2,
        handlelength=2.0,
        fontsize=7.1,
    )
    fig.tight_layout(rect=[0, 0.13, 1, 1], w_pad=0.9)
    save_fig(fig, "fig04_budget_sensitivity", output_dir)


def build_fig05(
    main_comparison: list[dict],
    correlation: list[dict],
    topology: list[dict],
    output_dir: Path,
) -> None:
    algs = ["JOINT", "CG21", "CGKP19-BB", "GSGD23", "HKW15", "CGKP19-EA", "APS22-Ex"]
    correlation_keys = {r["instance_key"] for r in correlation}

    b_map = defaultdict(lambda: defaultdict(list))
    for r in correlation:
        cell = r["instance_id"].rsplit("_seed", 1)[0]
        b_map[cell][_alg(r)].append(r)
    for r in main_comparison:
        a = _alg(r)
        if a in ("CGKP19-EA", "APS22-Ex") and r["instance_key"] in correlation_keys:
            cell = r["instance_id"].rsplit("_seed", 1)[0]
            b_map[cell][a].append(r)

    c_map = defaultdict(lambda: defaultdict(list))
    for r in topology:
        cell = r["instance_id"].rsplit("_seed", 1)[0]
        c_map[cell][_alg(r)].append(r)

    panels = [
        (
            "(a) Selection correlation ($n=80$)",
            b_map,
            [
                ("selection_iid_n80", "IID"),
                ("selection_common_upper_n80", "Common Up."),
                ("selection_anticorrelated_n80", "Anticorr."),
            ],
        ),
        (
            "(b) Min-Knapsack correlation ($n=50,\\ \\Gamma=6$)",
            b_map,
            [
                ("knapsack_iid_n50", "IID"),
                ("knapsack_correlated_n50", "Correlated"),
                ("knapsack_anticorrelated_n50", "Anticorr."),
            ],
        ),
        (
            "(c) SP edge-cost correlation ($m=80$)",
            b_map,
            [
                ("sp_proportional_random_sp_m80", "Proportional"),
                ("sp_iid_random_sp_m80", "IID"),
                ("sp_anticorrelated_random_sp_m80", "Anticorr."),
            ],
        ),
        (
            "(d) SP graph topology ($m=80$, prop.)",
            c_map,
            [
                ("sp_proportional_wide_m80", "Wide\n($\\leq 12$ paths)"),
                ("sp_proportional_random_sp_m80", "Random SP\n(balanced)"),
                ("sp_proportional_nested_m80", "Nested\n($2^{40}$ paths)"),
            ],
        ),
    ]

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "ijoc_heat_mono",
        ["#EDF5FA", "#B8D9EA", "#E9CA82", "#D97F3A", "#A62626"],
    )
    vmin, vmax = math.log10(0.06), math.log10(300.0)
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    def _fmt_s(x: float) -> str:
        if x < 10.0:
            return f"{x:.2f}"
        if x < 100.0:
            return f"{x:.1f}"
        return f"{x:.0f}"

    fig, axes = plt.subplots(2, 2, figsize=(TEXTWIDTH_IN, 4.95))
    for idx, (ax, (title, mp, specs)) in enumerate(zip(axes.flat, panels)):
        nrows, ncols = len(algs), len(specs)
        ax.set_xlim(0, ncols)
        ax.set_ylim(0, nrows)
        ax.invert_yaxis()

        for i, alg in enumerate(algs):
            for j, (cname, _) in enumerate(specs):
                lst = mp[cname][alg]
                assert len(lst) == 10, (
                    f"Expected 10 runs for {cname}/{alg}, got {len(lst)}"
                )
                ok = sum(1 for r in lst if r.get("status") in OPT)
                rl = sum(1 for r in lst if r.get("status") == "RESOURCE_LIMIT")
                mean_all = statistics.mean(_t(r) for r in lst)
                solved_ts = [_t(r) for r in lst if r.get("status") in OPT]
                solved_mean = statistics.mean(solved_ts) if solved_ts else None

                if ok == 0 and rl == 10:
                    rect = mpatches.Rectangle(
                        (j, i),
                        1,
                        1,
                        facecolor="#ECEFF1",
                        edgecolor="#CFD8DC",
                        linewidth=0.7,
                        hatch="///",
                    )
                    ax.add_patch(rect)
                    ax.add_patch(
                        mpatches.Rectangle(
                            (j, i), 1, 1, fill=False, edgecolor="white", lw=1.3
                        )
                    )
                    ax.text(
                        j + 0.5,
                        i + 0.5,
                        "RL (0/10)",
                        ha="center",
                        va="center",
                        fontsize=6.9,
                        color="#37474F",
                        fontweight="bold",
                        bbox=dict(
                            boxstyle="round,pad=0.10",
                            facecolor="#ECEFF1",
                            edgecolor="none",
                            alpha=0.9,
                        ),
                    )
                elif ok == 0:
                    ax.add_patch(
                        mpatches.Rectangle(
                            (j, i), 1, 1, facecolor="#E2E5E9", edgecolor="white", lw=1.3
                        )
                    )
                    ax.text(
                        j + 0.5,
                        i + 0.5,
                        "TL (0/10)",
                        ha="center",
                        va="center",
                        fontsize=6.9,
                        color="#4A4F55",
                        fontweight="bold",
                    )
                else:
                    eff_t = (
                        mean_all
                        if rl == 0
                        else (
                            sum(_t(r) if r.get("status") in OPT else 300.0 for r in lst)
                            / 10.0
                        )
                    )
                    val = max(vmin, min(vmax, math.log10(max(0.05, eff_t))))
                    bg = cmap(norm(val))
                    ax.add_patch(
                        mpatches.Rectangle(
                            (j, i), 1, 1, facecolor=bg, edgecolor="white", lw=1.3
                        )
                    )

                    lum = 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]
                    txt_col = "#FFFFFF" if lum < 0.62 else "#1A1F24"
                    fw = "bold" if (alg == "JOINT" or lum < 0.62) else "normal"
                    if ok == 10:
                        txt = f"{_fmt_s(mean_all)} s"
                    elif rl > 0:
                        txt = f"{_fmt_s(solved_mean)} s*\n({ok}/10)"
                    else:
                        txt = f"{_fmt_s(mean_all)} s\n({ok}/10)"
                    ax.text(
                        j + 0.5,
                        i + 0.5,
                        txt,
                        ha="center",
                        va="center",
                        fontsize=7.2 if ok == 10 else 6.7,
                        color=txt_col,
                        fontweight=fw,
                        linespacing=1.05,
                    )

        ax.add_patch(
            mpatches.Rectangle(
                (0.02, 0.02),
                ncols - 0.04,
                0.96,
                fill=False,
                edgecolor=C_JOINT,
                lw=1.35,
                zorder=5,
            )
        )
        ax.axhline(1.0, color=C_JOINT, lw=1.0, zorder=6)

        ax.set_xticks(np.arange(ncols) + 0.5)
        ax.set_xticklabels([lbl for _, lbl in specs], fontsize=7.2)
        ax.set_yticks(np.arange(nrows) + 0.5)
        if idx % 2 == 0:
            ax.set_yticklabels(algs, fontsize=7.4)
            ax.get_yticklabels()[0].set_fontweight("bold")
            ax.get_yticklabels()[0].set_color(C_JOINT)
        else:
            ax.set_yticklabels([])
        ax.tick_params(length=0, pad=4)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title, pad=6, fontsize=8.3)

    fig.subplots_adjust(
        left=0.14, right=0.985, top=0.935, bottom=0.145, wspace=0.07, hspace=0.36
    )
    cax = fig.add_axes([0.14, 0.062, 0.45, 0.020])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    ticks = [0.1, 0.5, 2, 10, 50, 300]
    cb.set_ticks([math.log10(t) for t in ticks])
    cb.set_ticklabels([f"{t:g} s" for t in ticks])
    cb.ax.tick_params(labelsize=6.9)
    cb.set_label(
        "Mean wall time (log scale; * = mean over solved seeds, rest hit 50k RL)",
        fontsize=6.8,
        labelpad=3,
    )

    leg_ax = fig.add_axes([0.62, 0.036, 0.36, 0.060])
    leg_ax.axis("off")
    p_tl = mpatches.Patch(
        facecolor="#E2E5E9", edgecolor="#999999", lw=0.6, label="TL: 0/10 (300 s)"
    )
    p_rl = mpatches.Patch(
        facecolor="#ECEFF1",
        edgecolor="#90A4AE",
        lw=0.6,
        hatch="///",
        label="RL: 0/10 (50k cap)",
    )
    leg_ax.legend(
        handles=[p_tl, p_rl],
        loc="center left",
        ncol=2,
        frameon=False,
        fontsize=6.8,
        columnspacing=0.8,
        handlelength=1.4,
    )
    save_fig(fig, "fig05_correlation_topology", output_dir)


def build_fig06(parallel_scaling: list[dict], output_dir: Path) -> dict:
    by_cell = defaultdict(lambda: defaultdict(list))
    for r in parallel_scaling:
        cell = r["instance_id"].rsplit("_seed", 1)[0]
        by_cell[cell][int(r["workers"])].append(_t(r))

    ws = [1, 2, 4, 8]

    s_lo = ("--o", "#7AA6CE")  # Smallest scale
    s_mid = ("-.s", "#3672A8")  # Middle scale
    s_hi = ("-^", "#004488")  # Largest scale

    panels = [
        (
            "(a) Selection (IID)",
            [
                ("selection_iid_n400", "$n=400$", *s_lo),
                ("selection_iid_n800", "$n=800$", *s_mid),
                ("selection_iid_n1600", "$n=1600$", *s_hi),
            ],
        ),
        (
            "(b) Min-Knapsack (IID)",
            [
                ("knapsack_iid_n400", "$n=400$", *s_lo),
                ("knapsack_iid_n600", "$n=600$", *s_mid),
                ("knapsack_iid_n800", "$n=800$", *s_hi),
            ],
        ),
        (
            "(c) Series-Parallel SP (Prop.)",
            [
                ("sp_proportional_random_sp_m400", "$m=400$", *s_lo),
                ("sp_proportional_random_sp_m800", "$m=800$", *s_mid),
                ("sp_proportional_random_sp_m1600", "$m=1600$", *s_hi),
            ],
        ),
    ]

    speedup_summary = {}
    max_sp = 4.5
    for _, series in panels:
        for cname, _, _, _ in series:
            for w in ws:
                assert len(by_cell[cname][w]) == 10, (
                    f"Expected 10 P-core runs for {cname} w={w}"
                )
            t1 = statistics.median(by_cell[cname][1])
            sps = {w: round(t1 / statistics.median(by_cell[cname][w]), 3) for w in ws}
            meds = {w: round(statistics.median(by_cell[cname][w]), 3) for w in ws}
            speedup_summary[cname] = {"median_s": meds, "speedup": sps}
            max_sp = max(max_sp, max(sps.values()))
    for cname in (
        "knapsack_correlated_n400",
        "knapsack_correlated_n600",
        "knapsack_correlated_n800",
    ):
        t1 = statistics.median(by_cell[cname][1])
        speedup_summary[cname] = {
            "median_s": {w: round(statistics.median(by_cell[cname][w]), 3) for w in ws},
            "speedup": {
                w: round(t1 / statistics.median(by_cell[cname][w]), 3) for w in ws
            },
        }

    y_top = 6.0
    fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH_IN, 2.75), sharey=True)
    for idx, (ax, (title, series)) in enumerate(zip(axes, panels)):
        ax.plot(ws, ws, ":", color="#999999", lw=1.0)
        ax.axhline(1.0, color="#CCCCCC", lw=0.75, ls="-")
        for cname, lbl, fmt, col in series:
            t1 = statistics.median(by_cell[cname][1])
            sp = [t1 / statistics.median(by_cell[cname][w]) for w in ws]
            ax.plot(ws, sp, fmt, color=col, lw=1.65, ms=4.5, label=lbl)
        ax.axvline(4, color="#A6A6A6", ls="--", lw=0.85, zorder=0)
        ax.set_xticks(ws)
        ax.set_xticklabels(["1", "2", "4", "8"])
        ax.set_xlabel(r"Worker processes $w$")
        ax.set_title(title, pad=6)
        ax.set_ylim(0.45, y_top)
        ax.grid(True, which="major", ls=":", alpha=0.45, color="#BDBDBD")
        ax.legend(
            loc="upper left",
            frameon=True,
            facecolor="white",
            framealpha=0.94,
            edgecolor="#DDDDDD",
            fontsize=6.4,
            borderpad=0.28,
            handlelength=1.55,
            labelspacing=0.25,
        )
    axes[0].set_ylabel("Median speedup vs. 1-core")
    shared_refs = [
        Line2D([0], [0], color="#999999", ls=":", lw=1.1, label="Ideal linear speedup"),
        Line2D(
            [0],
            [0],
            color="#A6A6A6",
            ls="--",
            lw=0.95,
            label=r"Default setting ($w=4$)",
        ),
    ]
    fig.legend(
        handles=shared_refs,
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.53, -0.01),
        columnspacing=1.6,
        handlelength=2.0,
        fontsize=7.0,
    )
    fig.tight_layout(rect=[0, 0.09, 1, 1], w_pad=0.9)
    save_fig(fig, "fig06_parallel_speedup", output_dir)
    return speedup_summary


def build_fig07(curves: dict, curve_breakeven: list[dict], output_dir: Path) -> dict:
    targets = [
        ("selection_iid_n160_seed1", "(a) Selection ($n=160$, seed 1)"),
        ("sp_proportional_random_sp_m160_seed1", "(b) SP ($m=160$, seed 1)"),
        ("knapsack_iid_n100_seed1", "(c) Min-KP ($n=100$, seed 1)"),
    ]
    check_points = defaultdict(list)
    for r in curve_breakeven:
        check_points[r["instance_id"]].append(r)

    fig = plt.figure(figsize=(TEXTWIDTH_IN, 3.30))
    outer = fig.add_gridspec(1, 3, wspace=0.28)
    showcase_meta = {}

    for idx, (iid, title) in enumerate(targets):
        inner = outer[idx].subgridspec(2, 1, height_ratios=[3.6, 0.72], hspace=0.26)
        ax = fig.add_subplot(inner[0])
        ax_reg = fig.add_subplot(inner[1], sharex=ax)

        rec = curves[iid]
        segs = rec["segments"]
        intervals = rec["policy_intervals"]

        sat_g = float(Fraction(segs[-1]["gamma_start"]))
        x_max = min(float(Fraction(rec["gamma_max"])), max(sat_g * 1.18, sat_g + 2.0))

        xs_v2, ys_v2 = [], []
        for seg in segs:
            g0 = float(Fraction(seg["gamma_start"]))
            g1 = min(x_max, float(Fraction(seg["gamma_end"])))
            if g0 > x_max:
                break
            ic = float(Fraction(seg["intercept"]))
            sl = float(Fraction(seg["slope"]))
            xs_v2.extend([g0, g1])
            ys_v2.extend([ic + sl * g0, ic + sl * g1])
        grid = np.linspace(0.0, x_max, 400)
        v1_vals = np.asarray(rec["static_values"], dtype=float)
        v2_grid = np.interp(grid, xs_v2, ys_v2)

        ax.plot(
            grid, v1_vals, "--", color=C_CG21, lw=1.35, label=r"Static $V_1(\Gamma)$"
        )
        ax.plot(
            xs_v2,
            ys_v2,
            "-",
            color=C_JOINT,
            lw=1.8,
            label=r"2-MMM $V_2(\Gamma)$",
            zorder=4,
        )
        ax.fill_between(
            grid,
            v2_grid,
            v1_vals,
            color=C_JOINT,
            alpha=0.12,
            label=r"Saving $V_1 - V_2$",
        )

        pts = [
            (float(p["gamma"]), float(p["upper_bound"]))
            for p in check_points[iid]
            if float(p["gamma"]) <= x_max
        ]
        if pts:
            ax.scatter(
                [p[0] for p in pts],
                [p[1] for p in pts],
                s=16,
                color="#FFFFFF",
                edgecolors=C_JOINT,
                lw=1.0,
                zorder=5,
                label="P-core check pts",
            )

        ax.axvline(sat_g, color="#777777", ls=":", lw=0.9)
        max_sav_idx = int(np.argmax(v1_vals - v2_grid))
        max_sav = float(v1_vals[max_sav_idx] - v2_grid[max_sav_idx])
        max_sav_pct = 100.0 * max_sav / max(1e-9, float(v1_vals[max_sav_idx]))
        max_sav_g = float(grid[max_sav_idx])
        showcase_meta[iid] = {
            "segs": len(segs),
            "intervals": len(intervals),
            "switches": rec["switch_count"],
            "sat_gamma": round(sat_g, 2),
            "v2_0": round(ys_v2[0], 2),
            "v2_sat": round(ys_v2[-1], 2),
            "max_saving": round(max_sav, 2),
            "max_saving_pct": round(max_sav_pct, 2),
            "max_saving_gamma": round(max_sav_g, 2),
        }

        ax.set_title(title, pad=5, fontsize=8.1)
        if idx == 0:
            ax.set_ylabel("Worst-case cost")
        ax.grid(True, ls=":", alpha=0.4, color="#BDBDBD")
        ax.tick_params(labelbottom=False)
        ax.text(
            0.97,
            0.07,
            f"Max saving: {max_sav_pct:.1f}%\n($\\Gamma_{{\\mathrm{{sat}}}}={sat_g:.1f}$)",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=6.5,
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor="white",
                edgecolor="#DDDDDD",
                alpha=0.92,
            ),
        )

        palette = ["#004488", "#2B6DA8", "#6EA0C9", "#B3CFE5"]
        for k_i, iv in enumerate(intervals):
            g0 = float(Fraction(iv["gamma_start"]))
            g1 = min(x_max, float(Fraction(iv["gamma_end"])))
            if g0 >= x_max:
                break
            col = "#DCDFE3" if iv["single_solution"] else palette[k_i % len(palette)]
            ax_reg.axvspan(
                g0,
                g1,
                ymin=0.08,
                ymax=0.92,
                facecolor=col,
                alpha=0.92,
                edgecolor="white",
                lw=0.4,
            )
        ax_reg.axvline(sat_g, color="#777777", ls=":", lw=0.9)
        ax_reg.set_xlim(0, x_max)
        ax_reg.set_ylim(0, 1)
        ax_reg.set_yticks([])
        ax_reg.set_xlabel(r"Uncertainty budget $\Gamma$")
        if idx == 0:
            ax_reg.set_ylabel(
                "Regimes", rotation=0, labelpad=20, va="center", fontsize=7.2
            )

        ax_reg.set_title(
            f"{len(intervals)} merged regimes",
            loc="right",
            fontsize=6.7,
            pad=2.0,
            color="#333333",
        )

    legend_handles = [
        Line2D([0], [0], color=C_CG21, ls="--", lw=1.4, label=r"Static $V_1(\Gamma)$"),
        Line2D([0], [0], color=C_JOINT, ls="-", lw=1.8, label=r"2-MMM $V_2(\Gamma)$"),
        mpatches.Patch(
            facecolor=C_JOINT, alpha=0.14, edgecolor="none", label=r"Saving $V_1 - V_2$"
        ),
        Line2D(
            [0],
            [0],
            color=C_JOINT,
            ls="None",
            marker="o",
            mfc="white",
            mew=1.0,
            ms=4.2,
            label="Independent checks",
        ),
        mpatches.Patch(
            facecolor="#DCDFE3",
            edgecolor="#999999",
            lw=0.5,
            label="Single-policy regime",
        ),
        mpatches.Patch(
            facecolor="#2B6DA8", edgecolor="white", lw=0.5, label="2-policy regimes"
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.53, -0.02),
        columnspacing=1.2,
        handlelength=1.8,
        fontsize=6.9,
    )
    fig.subplots_adjust(left=0.105, right=0.985, top=0.92, bottom=0.22)
    save_fig(fig, "fig07_budget_curves_showcase", output_dir)
    return showcase_meta


def write_tables(
    main_comparison,
    large_scale,
    large_q,
    budget_sensitivity,
    correlation,
    topology,
    ablation,
    parallel_scaling,
    complete_curves,
    curve_breakeven,
    table_dir,
) -> None:
    """Aggregate published runs into the six computational tables."""
    table_dir.mkdir(parents=True, exist_ok=True)

    optimal_by_instance = {
        r["instance_key"]: float(r["upper_bound"])
        for r in main_comparison
        if _alg(r) == "JOINT" and r.get("status") in OPT
    }
    main_comparison_cells = defaultdict(lambda: defaultdict(list))
    for r in main_comparison:
        cell = r["instance_id"].rsplit("_seed", 1)[0]
        main_comparison_cells[(r["problem_type"], cell)][_alg(r)].append(r)

    order_main_comparison = [
        ("selection", "selection_iid_n40", "Selection", "40"),
        ("selection", "selection_iid_n80", "Selection", "80"),
        ("selection", "selection_iid_n160", "Selection", "160"),
        ("selection", "selection_iid_n320", "Selection", "320"),
        ("series_parallel_path", "sp_proportional_random_sp_m40", "SP", "40"),
        ("series_parallel_path", "sp_proportional_random_sp_m80", "SP", "80"),
        ("series_parallel_path", "sp_proportional_random_sp_m160", "SP", "160"),
        ("series_parallel_path", "sp_proportional_random_sp_m320", "SP", "320"),
        ("min_knapsack", "knapsack_iid_n50", "Min-KP", "50"),
        ("min_knapsack", "knapsack_iid_n100", "Min-KP", "100"),
        ("min_knapsack", "knapsack_iid_n150", "Min-KP", "150"),
        ("min_knapsack", "knapsack_iid_n200", "Min-KP", "200"),
    ]
    exact_algs = [
        "JOINT",
        "CG21",
        "CGKP19-BB",
        "GSGD23",
        "CGKP19-EA",
        "APS22-Ex",
        "HKW15",
    ]

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\begin{threeparttable}",
        "\\caption{Benchmark comparison (ten seeds per group, four cores or four threads, 300\\,s time limit per instance).}",
        r"\label{tab:e1_main}",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\scriptsize",
        r"\begin{tabular}{@{}lrccccccc c@{}}",
        r"\toprule",
        " & & \\multicolumn{7}{c}{Exact methods, number solved (mean runtime in s)} & Heuristic \\\\",
        r"\cmidrule(lr){3-9}\cmidrule(l){10-10}",
        "Problem & $n/m$ & \\texttt{JOINT} & \\texttt{CG21} & \\shortstack{\\texttt{CGKP19-}\\\\\\texttt{BB}} & \\texttt{GSGD23} & \\shortstack{\\texttt{CGKP19-}\\\\\\texttt{EA}} & \\shortstack{\\texttt{APS22-}\\\\\\texttt{Ex}} & \\texttt{HKW15} & \\shortstack{\\texttt{APS22-H}\\\\(s / Gap)} \\\\",
        r"\midrule",
    ]
    totals = Counter()
    prev_dom = None
    for pt, cname, dlabel, sz in order_main_comparison:
        if prev_dom is not None and dlabel != prev_dom:
            lines.append(r"\midrule")
        prev_dom = dlabel
        amap = main_comparison_cells[(pt, cname)]
        best_t = min(
            (
                statistics.mean(_t(r) for r in amap[a])
                for a in exact_algs
                if sum(1 for r in amap[a] if r.get("status") in OPT) == 10
            ),
            default=None,
        )
        row_cells = [dlabel, sz]
        for a in exact_algs:
            lst = amap[a]
            ok = sum(1 for r in lst if r.get("status") in OPT)
            rl = sum(1 for r in lst if r.get("status") == "RESOURCE_LIMIT")
            totals[a] += ok
            if ok == 0 and rl == 10:
                s = r"0 (\texttt{RL})"
            elif ok == 0:
                s = r"0 (\texttt{TL})"
            elif rl > 0:
                smt = statistics.mean(_t(r) for r in lst if r.get("status") in OPT)
                ts = f"{smt:.2f}" if smt < 10 else f"{smt:.1f}"
                s = f"{ok} ({ts}$^\\ast$)"
            else:
                mt = statistics.mean(_t(r) for r in lst)
                ts = f"{mt:.2f}" if mt < 10 else f"{mt:.1f}"
                s = f"{ok} ({ts})"
                if ok == 10 and best_t is not None and abs(mt - best_t) < 1e-9:
                    s = r"\textbf{" + s + "}"
            row_cells.append(s)
        hlst = amap["APS22-H"]
        ht = statistics.mean(_t(r) for r in hlst)
        gaps = [
            100.0
            * (float(r["upper_bound"]) - optimal_by_instance[r["instance_key"]])
            / max(1e-9, abs(optimal_by_instance[r["instance_key"]]))
            for r in hlst
        ]
        row_cells.append(f"{ht:.2f} / {statistics.mean(gaps):.2f}\\%")
        lines.append(" & ".join(row_cells) + r" \\")
    lines.append(r"\midrule")
    tot_row = [r"\textbf{Total}", "120"]
    for a in exact_algs:
        pct = 100.0 * totals[a] / 120.0
        s = f"{totals[a]} ({pct:.1f}\\%)"
        tot_row.append(r"\textbf{" + s + "}" if a == "JOINT" else s)
    tot_row.append("120 (heuristic)")
    lines.append(" & ".join(tot_row) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\begin{tablenotes}[flushleft]\scriptsize",
            "\\item Each group contains ten instances. Bold indicates the fastest exact method among those solving all ten. \\texttt{TL} indicates that all runs timed out. Timed-out runs are included in means at 300\\,s. \\texttt{RL} indicates that all runs reached the $50{,}000$-candidate enumeration limit. In cells marked $\\ast$, the mean includes only successful runs, and the other runs stopped upon reaching the resource limit. The last column reports the mean runtime and the mean relative optimality gap of \\texttt{APS22-H}.",
            r"\end{tablenotes}",
            r"\end{threeparttable}",
            r"\end{table}",
        ]
    )
    (table_dir / "table_02_main_comparison.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    unscreened_large_scale = [row for row in large_scale if _alg(row) != "CG21+screen"]
    cg21_scr = [row for row in large_scale if _alg(row) == "CG21+screen"]
    large_scale_cells = defaultdict(lambda: defaultdict(list))
    for row in large_scale:
        cell = row["instance_id"].rsplit("_seed", 1)[0]
        large_scale_cells[(row["problem_type"], cell)][_alg(row)].append(row)

    order_large_scale = [
        ("selection", "selection_iid_n400", "Selection (IID)", "400"),
        ("selection", "selection_iid_n800", "Selection (IID)", "800"),
        ("selection", "selection_iid_n1600", "Selection (IID)", "1600"),
        ("selection", "selection_common_upper_n400", "Selection (CU)", "400"),
        ("selection", "selection_common_upper_n800", "Selection (CU)", "800"),
        ("selection", "selection_common_upper_n1600", "Selection (CU)", "1600"),
        ("series_parallel_path", "sp_proportional_random_sp_m400", "SP (Prop.)", "400"),
        ("series_parallel_path", "sp_proportional_random_sp_m800", "SP (Prop.)", "800"),
        (
            "series_parallel_path",
            "sp_proportional_random_sp_m1600",
            "SP (Prop.)",
            "1600",
        ),
        (
            "series_parallel_path",
            "sp_anticorrelated_random_sp_m400",
            "SP (Anti.)",
            "400",
        ),
        (
            "series_parallel_path",
            "sp_anticorrelated_random_sp_m800",
            "SP (Anti.)",
            "800",
        ),
        (
            "series_parallel_path",
            "sp_anticorrelated_random_sp_m1600",
            "SP (Anti.)",
            "1600",
        ),
        ("min_knapsack", "knapsack_iid_n400", "Min-KP (IID)", "400"),
        ("min_knapsack", "knapsack_iid_n600", "Min-KP (IID)", "600"),
        ("min_knapsack", "knapsack_iid_n800", "Min-KP (IID)", "800"),
        ("min_knapsack", "knapsack_correlated_n400", "Min-KP (Corr.)", "400"),
        ("min_knapsack", "knapsack_correlated_n600", "Min-KP (Corr.)", "600"),
        ("min_knapsack", "knapsack_correlated_n800", "Min-KP (Corr.)", "800"),
    ]

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\begin{threeparttable}",
        "\\caption{Large-scale comparison. For each of three feasible sets, we use two families and three sizes, with ten seeds per group, four cores, and a 300\\,s time limit. \\texttt{JOINT} solves all ten instances in each group, for a total of 180.}",
        r"\label{tab:e2a_scale}",
        r"\setlength{\tabcolsep}{2.7pt}",
        r"\scriptsize",
        r"\begin{tabular}{@{}lr rrr r cr cr rr@{}}",
        r"\toprule",
        " & & \\multicolumn{3}{c}{Mean candidate counts} & \\texttt{JOINT} & \\multicolumn{2}{c}{\\texttt{CG21}} & \\multicolumn{2}{c}{\\texttt{CG21+screen}} & \\multicolumn{2}{c}{Mean speedup} \\\\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){7-8}\cmidrule(lr){9-10}\cmidrule(l){11-12}",
        "Problem and family & $n/m$ & $|\\widehat{W}_2|$ & $|C_{\\mathrm{seq}}|$ & Ratio & Mean (s) & Solved & Mean (s) & Solved & Mean (s) & vs.\\ \\texttt{CG21} & vs.\\ \\texttt{CG21+scr} \\\\",
        r"\midrule",
    ]
    prev = None
    tot_j = tot_c = tot_cs = 0
    for pt, cname, lbl, sz in order_large_scale:
        if prev is not None and lbl != prev:
            lines.append(r"\midrule")
        prev = lbl
        jl = large_scale_cells[(pt, cname)]["JOINT"]
        cl = large_scale_cells[(pt, cname)]["CG21"]
        csl = large_scale_cells[(pt, cname)]["CG21+screen"]
        assert len(jl) == 10 and len(cl) == 10 and len(csl) == 10
        jw = int(
            round(
                statistics.mean(
                    r["candidate_count"] for r in jl if r.get("candidate_count")
                )
            )
        )
        cw = int(
            round(
                statistics.mean(
                    r["candidate_count"] for r in cl if r.get("candidate_count")
                )
            )
        )
        comp = cw / jw
        jo = sum(1 for r in jl if r.get("status") in OPT)
        co = sum(1 for r in cl if r.get("status") in OPT)
        cso = sum(1 for r in csl if r.get("status") in OPT)
        tot_j += jo
        tot_c += co
        tot_cs += cso
        jm = statistics.mean(_t(r) for r in jl)
        cm = statistics.mean(_t(r) for r in cl)
        csm = statistics.mean(_t(r) for r in csl)
        c_str = r"\texttt{TL}" if co == 0 else f"{cm:.1f}"
        cs_str = r"\texttt{TL}" if cso == 0 else f"{csm:.1f}"
        sp_c = (300.0 if co == 0 else cm) / jm
        sp_cs = (300.0 if cso == 0 else csm) / jm
        sp_c_s = f"$>{sp_c:.1f}\\times$" if co == 0 else f"${sp_c:.1f}\\times$"
        sp_cs_s = f"$>{sp_cs:.1f}\\times$" if cso == 0 else f"${sp_cs:.1f}\\times$"
        lines.append(
            f"{lbl} & {sz} & {jw:,} & {cw:,} & ${comp:.0f}\\times$ & "
            f"\\textbf{{{jm:.2f}}} & {co}/10 & {c_str} & {cso}/10 & {cs_str} & {sp_c_s} & {sp_cs_s} \\\\"
        )
    lines.append(r"\midrule")
    lines.append(
        rf"\textbf{{Total}} & 180 & --- & --- & --- & \textbf{{{tot_j}/180}} & {tot_c}/180 & --- & {tot_cs}/180 & --- & --- & --- \\"
    )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\begin{tablenotes}[flushleft]\scriptsize",
            "\\item The candidate reduction ratio is $|C_{\\mathrm{seq}}|/|\\widehat{W}_2|$. \\texttt{CG21+screen}, abbreviated as \\texttt{CG21+scr} in the speedup column, uses the same two-stage screening, traversal order, and minimum knapsack matrix reuse and objective cutoff as \\texttt{JOINT}. \\texttt{TL} indicates 0/10 solved within the 300\\,s time limit. Timed-out runs are included at 300\\,s in the means and speedup lower bounds.",
            r"\end{tablenotes}",
            r"\end{threeparttable}",
            r"\end{table}",
        ]
    )
    (table_dir / "table_03_large_scale.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    sym_jnone = ablation
    ablation_cells = defaultdict(lambda: defaultdict(list))
    for r in sym_jnone:
        cell = r["instance_id"].rsplit("_seed", 1)[0]
        ablation_cells[(r["problem_type"], cell)]["JOINT-none"].append(r)
    for r in unscreened_large_scale:
        if _alg(r) == "JOINT":
            cell = r["instance_id"].rsplit("_seed", 1)[0]
            ablation_cells[(r["problem_type"], cell)]["JOINT"].append(r)

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\begin{threeparttable}",
        "\\caption{Ablation of candidate screening and the objective cutoff (\\texttt{JOINT-none} vs.\\ \\texttt{JOINT}). The comparison uses the same 180 instances in 18 groups as Table~\\ref{tab:e2a_scale}, four cores, and a 300\\,s time limit.}",
        r"\label{tab:e4a_pruning}",
        r"\setlength{\tabcolsep}{4.6pt}",
        r"\footnotesize",
        r"\begin{tabular}{@{}lr rrr rrr r r@{}}",
        r"\toprule",
        " & & \\multicolumn{3}{c}{\\texttt{JOINT-none}} & \\multicolumn{3}{c}{\\texttt{JOINT}} & Outer & Median \\\\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
        "Problem and family & $n/m$ & Solved & Mean (s) & Median (s) & Solved & Mean (s) & Median (s) & pruning & speedup \\\\",
        r"\midrule",
    ]
    prev = None
    tot0 = totp = 0
    for pt, cname, lbl, sz in order_large_scale:
        if prev is not None and lbl != prev:
            lines.append(r"\midrule")
        prev = lbl
        j0 = ablation_cells[(pt, cname)]["JOINT-none"]
        jp = ablation_cells[(pt, cname)]["JOINT"]
        assert len(j0) == 10 and len(jp) == 10
        o0 = sum(1 for r in j0 if r.get("status") in OPT)
        op = sum(1 for r in jp if r.get("status") in OPT)
        tot0 += o0
        totp += op
        m0, med0 = (
            statistics.mean(_t(r) for r in j0),
            statistics.median(_t(r) for r in j0),
        )
        mp, medp = (
            statistics.mean(_t(r) for r in jp),
            statistics.median(_t(r) for r in jp),
        )
        pr = statistics.mean(
            100.0 * r["candidate_pruned"] / r["candidate_count"] for r in jp
        )
        eff_med0 = 300.0 if o0 == 0 else med0
        sp = eff_med0 / medp
        sp_s = (
            f"$>{sp:.1f}\\times$"
            if o0 == 0
            else (f"$>{sp:.1f}\\times$" if o0 <= 5 else f"${sp:.2f}\\times$")
        )
        if o0 == 0:
            m0_s, med0_s = r"\texttt{TL}", r"\texttt{TL}"
            mp_s, medp_s = rf"\textbf{{{mp:.2f}}}", rf"\textbf{{{medp:.2f}}}"
        else:
            if mp < m0:
                m0_s, mp_s = f"{m0:.2f}", rf"\textbf{{{mp:.2f}}}"
            else:
                m0_s, mp_s = rf"\textbf{{{m0:.2f}}}", f"{mp:.2f}"
            if medp < med0:
                med0_s, medp_s = f"{med0:.2f}", rf"\textbf{{{medp:.2f}}}"
            else:
                med0_s, medp_s = rf"\textbf{{{med0:.2f}}}", f"{medp:.2f}"
        lines.append(
            f"{lbl} & {sz} & {o0}/10 & {m0_s} & {med0_s} & {op}/10 & {mp_s} & {medp_s} & {pr:.1f}\\% & {sp_s} \\\\"
        )
    lines.append(r"\midrule")
    lines.append(
        rf"\textbf{{Total}} & 180 & {tot0}/180 & --- & --- & \textbf{{{totp}/180}} & --- & --- & --- & --- \\"
    )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\begin{tablenotes}[flushleft]\scriptsize",
            "\\item The smaller mean and median runtimes in each row are bold. \\texttt{TL} indicates 0/10 solved within the 300\\,s time limit, and the corresponding speedup lower bounds use 300\\,s. The minimum knapsack rows show the combined speedup from two-stage screening and the CPLEX objective cutoff. The outer pruning rate counts only candidates eliminated by the two lower bounds before coordination.",
            r"\end{tablenotes}",
            r"\end{threeparttable}",
            r"\end{table}",
        ]
    )
    (table_dir / "table_04_ablation.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    curves_cells = defaultdict(lambda: defaultdict(list))
    for r in complete_curves:
        cell = r["instance_id"].rsplit("_seed", 1)[0]
        curves_cells[(r["problem_type"], cell)][_alg(r)].append(r)

    order_curves = [
        ("selection", "selection_iid_n80", "Selection", "80"),
        ("selection", "selection_iid_n160", "Selection", "160"),
        ("selection", "selection_iid_n400", "Selection", "400"),
        ("selection", "selection_iid_n800", "Selection", "800"),
        ("series_parallel_path", "sp_proportional_random_sp_m80", "SP", "80"),
        ("series_parallel_path", "sp_proportional_random_sp_m160", "SP", "160"),
        ("series_parallel_path", "sp_proportional_random_sp_m400", "SP", "400"),
        ("series_parallel_path", "sp_proportional_random_sp_m800", "SP", "800"),
        ("min_knapsack", "knapsack_iid_n50", "Min-KP", "50"),
        ("min_knapsack", "knapsack_iid_n100", "Min-KP", "100"),
        ("min_knapsack", "knapsack_iid_n200", "Min-KP", "200"),
    ]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\begin{threeparttable}",
        "\\caption{Runtime comparison for full budget-response curves on $[0,r]$ (ten seeds, four cores, 300\\,s time limit). \\texttt{JOINT-C} solves all ten instances in each group, for a total of 110.}",
        r"\label{tab:e5a_curve}",
        r"\setlength{\tabcolsep}{3.4pt}",
        r"\scriptsize",
        r"\begin{tabular}{@{}lr r rrr r cr r rr@{}}",
        r"\toprule",
        " & & Fixed budget & \\multicolumn{3}{c}{\\texttt{JOINT-C} (all 10/10)} & Curve / & \\multicolumn{2}{c}{\\texttt{CG21-C}} & Relative & Mean & Tuple \\\\",
        r"\cmidrule(lr){4-6}\cmidrule(lr){8-9}",
        "Problem & $n/m$ & Mean (s) & Mean (s) & Maint. (s) & Pruned & fixed & Solved & Mean (s) & speedup & segments & switches \\\\",
        r"\midrule",
    ]
    prev = None
    for pt, cname, lbl, sz in order_curves:
        if prev is not None and lbl != prev:
            lines.append(r"\midrule")
        prev = lbl
        pl = curves_cells[(pt, cname)]["JOINT"]
        cl = curves_cells[(pt, cname)]["JOINT-C"]
        gl = curves_cells[(pt, cname)]["CG21-C"]
        assert len(pl) == 10 and len(cl) == 10 and len(gl) == 10
        pm = statistics.mean(_t(r) for r in pl)
        cm = statistics.mean(_t(r) for r in cl)
        gm = statistics.mean(_t(r) for r in gl)
        go = sum(1 for r in gl if r.get("status") in OPT)
        maint = statistics.mean(r["envelope_maintenance_seconds"] for r in cl)
        pr = statistics.mean(
            100.0 * r["candidate_pruned"] / r["candidate_count"] for r in cl
        )
        segs = statistics.mean(r["segment_count"] for r in cl)
        sw = statistics.mean(len(r["policy_switches"]) for r in cl)
        ratio = cm / pm
        eff_gm = 300.0 if go == 0 else gm
        sp = eff_gm / cm
        g_str = r"\texttt{TL}" if go == 0 else f"{gm:.1f}"
        sp_s = f"$>{sp:.1f}\\times$" if go == 0 else f"${sp:.1f}\\times$"
        lines.append(
            f"{lbl} & {sz} & {pm:.2f} & \\textbf{{{cm:.2f}}} & {maint:.3f} & {pr:.1f}\\% & "
            f"{ratio:.2f}$\\times$ & {go}/10 & {g_str} & {sp_s} & {segs:.1f} & {sw:.1f} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\begin{tablenotes}[flushleft]\scriptsize",
            "\\item The fixed-budget \\texttt{JOINT} runs use $\\Gamma_0=0.5p$ for Selection, $\\Gamma_0=0.5\\ell_{\\mathrm{nom}}$ for SP, and $\\Gamma_0=0.15n$ for Min-KP. \\texttt{CG21-C} uses the same $V_1(\\Gamma)$ warm start, single-point interval dominance test by binary search, incremental envelope maintenance from active lines, and minimum knapsack interval cutoff as \\texttt{JOINT-C}. \\texttt{TL} indicates 0/10 solved within the 300\\,s time limit, and the corresponding speedup lower bounds use 300\\,s.",
            r"\end{tablenotes}",
            r"\end{threeparttable}",
            r"\end{table}",
        ]
    )
    (table_dir / "table_05_complete_curves.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    large_q_cells = defaultdict(lambda: defaultdict(list))
    for r in large_q:
        cell = r["instance_id"].rsplit("_seed", 1)[0]
        large_q_cells[(r["problem_type"], cell)][_alg(r)].append(r)

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\begin{threeparttable}",
        "\\caption{Numerical results of the large-$q$ stress test ($n=m=1{,}000,\\ d_{\\max}=1{,}000$, ten seeds, four cores, 300\\,s time limit).}",
        r"\label{tab:e2b_large_q}",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\scriptsize",
        r"\begin{tabular}{@{}lr rrrr rrr r@{}}",
        r"\toprule",
        " & & \\multicolumn{4}{c}{\\texttt{JOINT}} & \\multicolumn{3}{c}{\\texttt{CG21}} & Reduction ratio \\\\",
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-9}",
        "Problem & $q$ & Solved & Mean $|\\widehat{W}_2|$ & Bound$^\\dagger$ & Mean / median (s) & Solved & Mean $|C_{\\mathrm{seq}}|$ & Mean (s) & $|C_{\\mathrm{seq}}|/|\\widehat{W}_2|$ \\\\",
        r"\midrule",
    ]
    for pt, dlabel, prefix in [
        ("selection", "Selection ($n=1000$)", "selection_iid_n1000_dmax1000_q"),
        ("series_parallel_path", "SP ($m=1000$)", "sp_iid_random_sp_m1000_dmax1000_q"),
    ]:
        if pt == "series_parallel_path":
            lines.append(r"\midrule")
        for q in (50, 100, 200, 300, 500):
            jl = large_q_cells[(pt, f"{prefix}{q}")]["JOINT"]
            cl = large_q_cells[(pt, f"{prefix}{q}")].get("CG21", [])
            jo = sum(1 for r in jl if r.get("status") in OPT)
            jw = int(round(statistics.mean(r["candidate_count"] for r in jl)))
            tb = q * q + 2 * q + 2
            jm, jmed = (
                statistics.mean(_t(r) for r in jl),
                statistics.median(_t(r) for r in jl),
            )
            if cl:
                co = sum(1 for r in cl if r.get("status") in OPT)
                cw = int(round(statistics.mean(r["candidate_count"] for r in cl)))
                cm = statistics.mean(_t(r) for r in cl)
                cm_s = r"\texttt{TL}" if co == 0 else f"{cm:.1f}"
                cg_cols = f"{co}/10 & {cw:,} & {cm_s}"
                comp_s = f"${cw / jw:.0f}\\times$"
            else:
                cg_cols = r"\multicolumn{3}{c}{Excluded by candidate and memory limits}"
                if q == 500 and pt == "selection":
                    comp_s = r"$812\times^\ast$"
                else:
                    comp_s = "---"
            lines.append(
                f"{dlabel} & {q} & {jo}/10 & {jw:,} & {tb:,} & {jm:.2f} / {jmed:.2f} & {cg_cols} & {comp_s} \\\\"
            )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\begin{tablenotes}[flushleft]\scriptsize",
            "\\item $\\dagger$ denotes the tight theoretical bound $q^2+2q+2$ from Proposition~\\ref{prop:k2_explicit}. \\texttt{TL} indicates 0/10 solved within 300\\,s. $\\ast$ denotes the reduction ratio obtained from the independent exact count $|C_{\\mathrm{seq}}|=203{,}400{,}316$ for $q=500$ (seed 1), so $203{,}400{,}316 / 250{,}457 \\approx 812\\times$.",
            r"\end{tablenotes}",
            r"\end{threeparttable}",
            r"\end{table}",
        ]
    )
    (table_dir / "table_07_large_q.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    active_suite: list[tuple[str, dict]] = []
    for g, ds in [
        ("Benchmark", main_comparison),
        ("Large-$q$ stress test", large_q),
        ("Budget sensitivity", budget_sensitivity),
        ("Correlation", correlation),
        ("Topology", topology),
    ]:
        for r in ds:
            active_suite.append((g, r))
    for r in unscreened_large_scale:
        active_suite.append(("Large-scale", r))
    for r in sym_jnone:
        active_suite.append(("Screening ablation", r))
    for r in parallel_scaling:
        active_suite.append(("Parallel scaling", r))
    for r in complete_curves:
        active_suite.append(("Full curve", r))
    for r in curve_breakeven:
        active_suite.append(("Curve checks", r))
    for r in cg21_scr:
        active_suite.append(("Large-scale", r))

    def _rss_mib(r: dict) -> float | None:
        value = r.get("peak_rss_mib")
        return float(value) if value is not None else None

    def _inst_short(r: dict) -> str:
        iid = r["instance_id"]
        rep = (
            ("knapsack_correlated_", "Min-KP Corr. "),
            ("knapsack_anticorrelated_", "Min-KP Anti. "),
            ("knapsack_iid_", "Min-KP IID "),
            ("selection_anticorrelated_", "Selection Anti. "),
            ("selection_common_upper_", "Selection CU "),
            ("selection_iid_", "Selection IID "),
            ("sp_proportional_random_sp_", "SP Prop. "),
        )
        out = iid
        for old, new in rep:
            if out.startswith(old):
                out = new + out[len(old) :]
                break
        out = re.sub(r"\b([nm])(\d+)_seed(\d+)\b", r"$\1=\2$, seed \3", out)
        return out

    def _status_short(st: str) -> str:
        return {
            "OPTIMAL_TOL": "OPT",
            "OPTIMAL_EXACT": "OPT",
            "TIME_LIMIT": "TL",
            "RESOURCE_LIMIT": "RL",
            "HEURISTIC": "Heur.",
        }.get(st, st)

    by_alg = defaultdict(list)
    for exp_lbl, r in active_suite:
        val = _rss_mib(r)
        if val is not None:
            by_alg[_alg(r)].append((val, exp_lbl, r))

    alg_order = [
        ("JOINT", r"\alg{JOINT}"),
        ("JOINT-C", r"\alg{JOINT-C}"),
        ("JOINT-none", r"\alg{JOINT-none}"),
        ("CG21", r"\alg{CG21}"),
        ("CG21+screen", r"\alg{CG21+screen}$^\ast$"),
        ("CG21-C", r"\alg{CG21-C}"),
        ("HKW15", r"\alg{HKW15}"),
        ("CGKP19-BB", r"\alg{CGKP19-BB}"),
        ("CGKP19-EA", r"\alg{CGKP19-EA}"),
        ("APS22-Ex", r"\alg{APS22-Ex}"),
        ("APS22-H", r"\alg{APS22-H}"),
        ("GSGD23", r"\alg{GSGD23}"),
    ]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\begin{threeparttable}",
        "\\caption{Median and maximum process-tree peak resident set size (RSS; MB) across the experiments, with the run that produced each maximum.}",
        r"\label{tab:memory}",
        r"\setlength{\tabcolsep}{4.8pt}",
        r"\footnotesize",
        r"\begin{tabular}{@{}l r r l@{}}",
        r"\toprule",
        "Method & Median (MB) & Maximum (MB) & Maximum run (experiment $\\cdot$ instance $\\cdot$ status) \\\\",
        r"\midrule",
    ]
    for key, disp in alg_order:
        items = by_alg[key]
        vals = [x[0] for x in items]
        mx_v, mx_exp, mx_r = max(items, key=lambda x: x[0])
        med_v = statistics.median(vals)
        extra = (
            " (8 workers)"
            if (mx_exp == "Parallel scaling" and mx_r.get("workers") == 8)
            else ""
        )
        trig = f"{mx_exp}{extra} $\\cdot$ {_inst_short(mx_r)} ({_status_short(mx_r['status'])})"
        med_s = f"{med_v:,.1f}".replace(",", "{,}")
        mx_s = f"{mx_v:,.1f}".replace(",", "{,}")
        lines.append(f"{disp} & {med_s} & {mx_s} & {trig} \\\\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\begin{tablenotes}[flushleft]\scriptsize",
            "\\item The statistic is the peak process-tree RSS for one task, computed as $\\max(\\text{peak\\_rss}, \\text{runner\\_peak\\_rss})/1024^2$. $\\ast$ indicates that \\alg{CG21+screen} was run only on the 18 groups of large-scale instances in Table~\\ref{tab:e2a_scale} ($n/m\\in[400,1600]$). Its overall median therefore exceeds that of unscreened \\alg{CG21}, whose runs include many small and medium-sized instances. On the same 180 large-scale instances, the median and maximum peaks are 363.6 and 8{,}264.8\\,MB for unscreened \\alg{CG21}, 378.4 and 694.5\\,MB for \\alg{CG21+screen} (an 11.9-fold reduction in the maximum), and 196.1 and 325.5\\,MB for \\alg{JOINT}.",
            r"\end{tablenotes}",
            r"\end{threeparttable}",
            r"\end{table}",
        ]
    )
    (table_dir / "table_08_peak_memory.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    """Render the published tables and figures without calling an optimizer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary-dir", type=Path, default=ROOT / "results" / "summary"
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "paper")
    args = parser.parse_args()
    figures = args.output_dir / "figures"
    tables = args.output_dir / "tables"
    data = {
        name: load_json(args.summary_dir / f"{name}.json")
        for name in (
            "main_comparison",
            "large_scale",
            "large_q",
            "budget_sensitivity",
            "correlation",
            "topology",
            "ablation",
            "parallel_scaling",
            "complete_curves",
            "curve_breakeven",
        )
    }
    reference = load_json(args.summary_dir / "large_q_reference.json")
    build_fig03(data["large_q"], reference["sequential_candidate_count"], figures)
    build_fig04(data["budget_sensitivity"], figures)
    build_fig05(data["main_comparison"], data["correlation"], data["topology"], figures)
    speedup = build_fig06(data["parallel_scaling"], figures)
    curve_inputs = load_json(args.summary_dir / "curve_showcase.json")
    metrics = build_fig07(curve_inputs, data["curve_breakeven"], figures)
    write_tables(**data, table_dir=tables)
    for source, filename in (
        ("coordination_complexity", "table_01_coordination_complexity"),
        ("circulation_bounds", "table_06_circulation_bounds"),
    ):
        lines = load_json(args.summary_dir / f"{source}.json")
        (tables / f"{filename}.tex").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
    for name, value in (
        ("curve_showcase_metrics", metrics),
        ("parallel_speedup", speedup),
    ):
        (tables / f"{name}.json").write_text(
            json.dumps(value, indent=2) + "\n", encoding="utf-8"
        )
    print(f"Recreated Figures 3-7 and Tables 1-8 under {args.output_dir}.")


if __name__ == "__main__":
    main()
