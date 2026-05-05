"""
Per-RQ small-multiples: 6 grid PNGs (one per RQ), each a 5x6 grid of 26 model panels.
Each panel shows the real metric for the RQ (not the normalized 0-100 strength used in
heatmaps). Green card background = criterion passed; red = criterion failed.

Per-RQ metrics:
  RQ1  rho%   (residual MA after attention off; threshold: rho > 0)
  RQ2  tau%   (retain after MLP off;             PASS if tau <= 10)
  RQ3  pi(F)  (function-token trigger;            PASS if pi >= 0.5)
  RQ4  eta = sigma1/sigma2 + R^2 (rank-1 fit;     PASS if R^2 >= 0.95)
  RQ5  deltaMA% single + macro V-ablation;         PASS if min(delta) <= -80
  RQ6  r* recovery%;                               PASS if r* >= 30 (CONC) or r* < 30 (FS/DISP)

Output: outputs/figures/<RQ_dir>/smallmult/26models.png  (one per RQ)
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from _style import apply, REG, P_BLUE, P_TEAL, P_CORAL, P_AMBER, P_PURPLE, P_RED
from _data import PER_MODEL, PASS_FN

apply()

# Resolve repo root (directory containing 'outputs/').
_here = os.path.abspath(__file__)
_root = _here
for _ in range(6):
    _root = os.path.dirname(_root)
    if os.path.isdir(os.path.join(_root, "outputs")):
        break

ROOT = os.path.join(_root, "outputs", "figures")


# ---------- Per-RQ panel renderers ----------

def panel_rq1(ax, d, color):
    """Horizontal bar: rho% (0..200). Threshold marker at 100 (identity line)."""
    rho = float(d["rq1_residual"])
    sign = d.get("rq1_sign", "Gen")
    bar_color = P_BLUE if sign == "Gen" else P_CORAL
    ax.barh([0], [100], color="#EAEAEA", edgecolor="none", height=0.55, zorder=1)
    ax.barh([0], [min(rho, 200)], color=bar_color, edgecolor="none", height=0.55, zorder=2)
    ax.axvline(100, color="#999", linewidth=0.6, linestyle=":", alpha=0.7, zorder=1)
    ax.text(min(rho, 200) - 3 if rho > 30 else min(rho, 200) + 3, 0,
            f"{rho:.1f}%",
            ha="right" if rho > 30 else "left", va="center",
            fontsize=7.0, fontweight="bold",
            color="white" if rho > 30 else "#222")
    ax.set_xlim(0, max(120, rho * 1.1))
    ax.set_ylim(-0.6, 0.6)
    ax.set_yticks([])
    return f"rho={rho:.1f}%  ({sign})"


def panel_rq2(ax, d, color):
    """Horizontal bar: tau% (0..100). Threshold at 10."""
    tau = float(d["rq2_tau"])
    bar = P_TEAL if tau <= 10 else P_CORAL
    ax.barh([0], [100], color="#EAEAEA", edgecolor="none", height=0.55, zorder=1)
    ax.barh([0], [tau], color=bar, edgecolor="none", height=0.55, zorder=2)
    ax.axvline(10, color=P_RED, linewidth=0.8, linestyle="--", alpha=0.8, zorder=3)
    ax.text(tau + 3 if tau < 80 else tau - 3, 0, f"{tau:.1f}%",
            ha="left" if tau < 80 else "right", va="center",
            fontsize=7.0, fontweight="bold",
            color="#222" if tau < 80 else "white")
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, 0.6)
    ax.set_yticks([])
    return f"tau={tau:.1f}%"


def panel_rq3(ax, d, color):
    """Horizontal bar: pi(F) (0..1). Threshold at 0.5."""
    pi = float(d["rq3_pi_F"])
    top1 = d.get("rq3_top1", "")
    bar = P_BLUE if pi >= 0.5 else P_CORAL
    ax.barh([0], [1.0], color="#EAEAEA", edgecolor="none", height=0.55, zorder=1)
    ax.barh([0], [pi], color=bar, edgecolor="none", height=0.55, zorder=2)
    ax.axvline(0.5, color=P_RED, linewidth=0.8, linestyle="--", alpha=0.8, zorder=3)
    ax.text(pi + 0.03 if pi < 0.8 else pi - 0.03, 0, f"{pi:.2f}",
            ha="left" if pi < 0.8 else "right", va="center",
            fontsize=7.0, fontweight="bold",
            color="#222" if pi < 0.8 else "white")
    # Display top-1 token label below the bar.
    show = (top1[:8] + "...") if len(top1) > 9 else top1
    ax.text(0.5, -0.55, f"top1: {show!r}", ha="center", va="top",
            fontsize=5.5, color="#666", family="monospace",
            transform=ax.transData)
    ax.set_xlim(0, 1.05)
    ax.set_ylim(-1.0, 0.6)
    ax.set_yticks([])
    return f"pi={pi:.2f}"


def panel_rq4(ax, d, color):
    """Two bars: eta (top) + R^2 (bottom). Threshold R^2 >= 0.95."""
    eta = float(d["rq4_eta"])
    R2 = float(d["rq4_R2"])
    # eta bar (scale 0..4).
    ax.barh([1], [4.0], color="#EAEAEA", edgecolor="none", height=0.4, zorder=1)
    ax.barh([1], [min(eta, 4.0)], color=P_PURPLE, edgecolor="none",
            height=0.4, zorder=2)
    ax.text(min(eta, 4.0) + 0.08 if eta < 3.0 else min(eta, 4.0) - 0.08, 1,
            f"eta={eta:.2f}",
            ha="left" if eta < 3.0 else "right", va="center",
            fontsize=6.5, fontweight="bold",
            color="#222" if eta < 3.0 else "white")
    # R^2 bar (scale 0..1, mapped to 0..4 for shared axis).
    bar2 = P_TEAL if R2 >= 0.95 else (P_AMBER if R2 >= 0.6 else P_CORAL)
    ax.barh([0], [1.0 * 4], color="#EAEAEA", edgecolor="none", height=0.4, zorder=1)
    ax.barh([0], [R2 * 4], color=bar2, edgecolor="none", height=0.4, zorder=2)
    ax.axvline(0.95 * 4, color=P_RED, linewidth=0.8, linestyle="--",
               alpha=0.8, zorder=3)
    ax.text(R2 * 4 + 0.08 if R2 < 0.8 else R2 * 4 - 0.08, 0,
            f"R^2={R2:.2f}",
            ha="left" if R2 < 0.8 else "right", va="center",
            fontsize=6.5, fontweight="bold",
            color="#222" if R2 < 0.8 else "white")
    ax.set_xlim(0, 4.05)
    ax.set_ylim(-0.5, 1.5)
    ax.set_yticks([])
    return f"eta={eta:.1f} R^2={R2:.2f}"


def panel_rq5(ax, d, color):
    """Two vertical bars: single-layer (S) and macro-layer (M) deltaMA%.
    The tier-relevant bar is highlighted (CONC -> S, FS/DISP -> M); the other is faded.
    """
    s = d.get("rq5_single")
    m = d.get("rq5_macro")
    reg = d.get("regime", "CONC")
    primary_idx = 0 if reg == "CONC" else 1
    vals = [s, m]
    labels = ["S", "M"]
    show = [v if v is not None else 0 for v in vals]
    colors = []
    for i, v in enumerate(vals):
        is_primary = (i == primary_idx) or reg == "ANOM"
        if v is None:
            colors.append("#DDDDDD")
        elif v <= -80:
            colors.append(P_PURPLE if is_primary else "#D8CFE8")
        else:
            colors.append(P_AMBER if is_primary else "#EFE0C2")
    x = np.arange(2)
    ax.bar(x, show, color=colors, edgecolor="none", width=0.55, zorder=2)
    ax.axhline(-80, color=P_RED, linewidth=0.8, linestyle="--",
               alpha=0.8, zorder=3)
    ax.axhline(0, color="#999", linewidth=0.5, zorder=1)
    for i, v in enumerate(vals):
        is_primary = (i == primary_idx) or reg == "ANOM"
        weight = "bold" if is_primary else "normal"
        if v is None:
            ax.text(i, 5, "N/A", ha="center", va="bottom",
                    fontsize=6.0, color="#888", fontstyle="italic")
        else:
            ypos = v - 4 if v < -10 else v + 3
            ax.text(i, ypos, f"{v:+.0f}%", ha="center",
                    va="top" if v < -10 else "bottom",
                    fontsize=6.5, fontweight=weight,
                    color="#222" if is_primary else "#888")
    # Star marker on the tier-relevant bar.
    ax.text(primary_idx, 28, "*", ha="center", va="top",
            fontsize=9, color="#444")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(-110, 30)
    ax.tick_params(axis="x", length=0, pad=1)
    ax.tick_params(axis="y", length=0, labelsize=5.5, pad=1)
    primary_v = vals[primary_idx]
    return f"{labels[primary_idx]}={primary_v:+.0f}%" if primary_v is not None else "N/A"


def panel_rq6(ax, d, color):
    """Horizontal bar: r* recovery (0..100) with tier-aware direction.
    CONC: high r* is good (>= 30 passes).
    FS/DISP: low r* is good (< 30 passes -- single layer is insufficient, as expected).
    """
    r = d.get("rq6_recovery")
    reg = d.get("regime", "CONC")
    expect_high = (reg == "CONC")
    ax.barh([0], [100], color="#EAEAEA", edgecolor="none", height=0.55, zorder=1)
    ax.axvline(30, color=P_RED, linewidth=0.8, linestyle="--",
               alpha=0.8, zorder=3)
    if r is None:
        msg = "r*=N/A (PASS: low expected)" if not expect_high else "r*=N/A (missing)"
        ax.text(50, 0, msg, ha="center", va="center",
                fontsize=6.5, color="#666", fontstyle="italic")
        ax.set_xlim(0, 100)
        ax.set_ylim(-0.6, 0.6)
        ax.set_yticks([])
        return "r*=N/A"
    if expect_high:
        bar = P_TEAL if r >= 30 else P_CORAL
    else:
        bar = P_TEAL if r < 30 else P_CORAL
    ax.barh([0], [r], color=bar, edgecolor="none", height=0.55, zorder=2)
    ax.text(r + 3 if r < 80 else r - 3, 0, f"{r:.1f}%",
            ha="left" if r < 80 else "right", va="center",
            fontsize=7.0, fontweight="bold",
            color="#222" if r < 80 else "white")
    arrow = "up" if expect_high else "down"
    ax.text(96, -0.45, f"expect {arrow} ({reg})", ha="right", va="top",
            fontsize=5.5, color="#666", style="italic")
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.85, 0.6)
    ax.set_yticks([])
    return f"r*={r:.1f}% ({arrow})"


PANEL = {
    "RQ1": panel_rq1, "RQ2": panel_rq2, "RQ3": panel_rq3,
    "RQ4": panel_rq4, "RQ5": panel_rq5, "RQ6": panel_rq6,
}


def _sort_key_factory(rq):
    """Build a sort key for a given RQ: PASS models first, then best metric first."""
    def metric(d):
        if rq == "RQ1": return float(d["rq1_residual"])
        if rq == "RQ2": return -float(d["rq2_tau"])
        if rq == "RQ3": return float(d["rq3_pi_F"])
        if rq == "RQ4": return float(d["rq4_R2"])
        if rq == "RQ5":
            vals = [v for v in (d.get("rq5_single"), d.get("rq5_macro")) if v is not None]
            return -min(vals) if vals else -1e9
        if rq == "RQ6":
            r = d.get("rq6_recovery")
            return r if r is not None else -1e9
        return 0

    def key(model):
        d = PER_MODEL[model]
        passed = bool(PASS_FN[rq](d))
        return (-int(passed), -metric(d))

    return key


RQ_X_DESC = {
    "RQ1": "residual MA rho (% of baseline; threshold: rho > 0)",
    "RQ2": "retain tau (% of baseline; threshold: tau <= 10)",
    "RQ3": "function-token trigger pi(F) (threshold: pi >= 0.5)",
    "RQ4": "eta = sigma1/sigma2 (top) and R^2 (bottom; threshold: R^2 >= 0.95)",
    "RQ5": "single-V (S) and macro-V (M) deltaMA %   "
           "(* = tier-relevant: CONC->S, FS/DISP->M; threshold: <= -80%)",
    "RQ6": "recovery r* %   (CONC expects >= 30, FS/DISP expects < 30 "
           "-- RQ5/RQ6 are complementary)",
}


def make_grid(rq):
    """Render a 5x6 small-multiples grid for the given RQ and save to disk."""
    models = sorted(PER_MODEL.keys(), key=_sort_key_factory(rq))
    n_rows, n_cols = 5, 6
    fig = plt.figure(figsize=(11.0, 8.4), facecolor="white")
    gs = GridSpec(n_rows, n_cols, figure=fig,
                  left=0.04, right=0.985, top=0.94, bottom=0.06,
                  wspace=0.35, hspace=0.85)

    for idx, m in enumerate(models):
        if idx >= n_rows * n_cols - 1:   # leave last cell for legend
            break
        r, c = divmod(idx, n_cols)
        ax = fig.add_subplot(gs[r, c])
        d = PER_MODEL[m]
        reg = d["regime"]
        color = REG[reg]
        passed = bool(PASS_FN[rq](d))

        bg = "#F2F9F2" if passed else "#FCEFEC"
        ax.set_facecolor(bg)

        badge = PANEL[rq](ax, d, color)

        # Style spines.
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#BBBBBB")
            ax.spines[s].set_linewidth(0.5)
        ax.tick_params(axis="x", labelsize=5.5, length=0, pad=1)

        # Title: regime color swatch + model display name + metric badge.
        bbox = ax.get_position()
        sw_x = bbox.x0
        title_y = bbox.y1 + 0.012
        fig.add_artist(plt.Rectangle((sw_x, title_y), 0.012, 0.012,
                                     transform=fig.transFigure,
                                     color=color, ec="none", zorder=10))
        fig.text(sw_x + 0.016, title_y + 0.006, m,
                 fontsize=7.5, fontweight="bold", color="#222",
                 ha="left", va="center", transform=fig.transFigure)
        fig.text(bbox.x1, title_y + 0.006, badge,
                 ha="right", va="center", fontsize=6.5, fontweight="bold",
                 color="#222",
                 bbox=dict(boxstyle="round,pad=0.18",
                           fc="#F5F5F5", ec="#CCC", linewidth=0.4),
                 transform=fig.transFigure)

    # Legend cell (bottom-right slot).
    ax_leg = fig.add_subplot(gs[n_rows - 1, n_cols - 1])
    ax_leg.axis("off")
    reg_handles = [mpatches.Patch(color=REG[r],
                                  label={"CONC": "Concentrated",
                                         "FS": "Few-Source",
                                         "DISP": "Dispersed",
                                         "ANOM": "Anomaly"}[r])
                   for r in ["CONC", "FS", "DISP", "ANOM"]]
    bg_handles = [
        mpatches.Patch(facecolor="#F2F9F2", edgecolor="#BBB", label="criterion pass"),
        mpatches.Patch(facecolor="#FCEFEC", edgecolor="#BBB", label="criterion fail"),
    ]
    leg1 = ax_leg.legend(handles=reg_handles, loc="upper left",
                         bbox_to_anchor=(0, 1.0), fontsize=6.5,
                         ncol=1, frameon=False,
                         title="Regime", title_fontsize=7.0,
                         handletextpad=0.4)
    ax_leg.add_artist(leg1)
    ax_leg.legend(handles=bg_handles, loc="upper left",
                  bbox_to_anchor=(0, 0.20), fontsize=6.5,
                  ncol=1, frameon=False,
                  title="Card", title_fontsize=7.0, handletextpad=0.4)

    fig.text(0.5, 0.03,
             RQ_X_DESC[rq] + "   (sorted by PASS then metric)",
             ha="center", fontsize=8, color="#444")

    rq_dir = {
        "RQ1": "RQ1_attention", "RQ2": "RQ2_mlp_source",
        "RQ3": "RQ3_function_words", "RQ4": "RQ4_svd_alignment",
        "RQ5": "RQ5_v_ablation", "RQ6": "RQ6_topk_scan",
    }[rq]
    out_dir = os.path.join(ROOT, rq_dir, "smallmult")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "26models.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


if __name__ == "__main__":
    for rq in ["RQ1", "RQ2", "RQ3", "RQ4", "RQ5", "RQ6"]:
        path = make_grid(rq)
        print(f"Saved: {path}")
