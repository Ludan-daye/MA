"""
Per-RQ 26-model heatmap generator. Produces one PNG per RQ.

Each heatmap: 26 rows (models, sorted by primary RQ metric) x N columns
(sub-metrics specific to that RQ). Cell text = raw metric value; cell color =
normalized strength (0..100). No figure title (per paper spec).

Output:  outputs/figures/<RQ_dir>/heatmap/26models.png
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from _style import apply, REG
from _data import PER_MODEL

apply()

# Resolve repo root: go up from this file until we find 'outputs/'.
_here = os.path.abspath(__file__)
_root = _here
for _ in range(6):
    _root = os.path.dirname(_root)
    if os.path.isdir(os.path.join(_root, "outputs")):
        break

ROOT = os.path.join(_root, "outputs", "figures")

RQ_DIRS = {
    "RQ1": "RQ1_attention",
    "RQ2": "RQ2_mlp_source",
    "RQ3": "RQ3_function_words",
    "RQ4": "RQ4_svd_alignment",
    "RQ5": "RQ5_v_ablation",
    "RQ6": "RQ6_topk_scan",
}

CMAP = LinearSegmentedColormap.from_list(
    "PassStrength",
    ["#E58E73", "#F4D86F", "#A8D9A0", "#5FAE73"], N=256)


def draw_heatmap(rows, col_labels, raw_text, strength,
                 sort_key, save_path, fig_h=8.6,
                 pass_col_idx=None, pass_threshold_label=None):
    """
    Render a single heatmap and save to disk.

    Args:
        rows:                 list of (model_name, dict) already sorted
        col_labels:           list of column header LaTeX strings
        raw_text:             2-D list[n_rows][n_cols] of cell strings (None -> blank)
        strength:             2-D ndarray[n_rows, n_cols] in [0, 100]; NaN -> no-data grey
        sort_key:             unused (rows already sorted by caller)
        save_path:            output PNG path
        fig_h:                ignored (height computed from row count)
        pass_col_idx:         optional column index to annotate with a pass threshold line
        pass_threshold_label: label string for the pass threshold marker
    """
    n_rows, n_cols = strength.shape
    fig_h_use = max(2.0, 0.30 * n_rows + 0.6)
    fig, ax = plt.subplots(figsize=(0.95 + 1.05 * n_cols, fig_h_use),
                           facecolor="white")
    masked = np.ma.masked_invalid(strength)
    cmap = CMAP.copy() if hasattr(CMAP, "copy") else CMAP
    cmap.set_bad("#E0E0E0")
    im = ax.imshow(masked, cmap=cmap, vmin=0, vmax=100,
                   aspect="auto", interpolation="nearest")

    # Cell annotations (skip None cells).
    for i in range(n_rows):
        for j in range(n_cols):
            txt = raw_text[i][j]
            if txt is None:
                continue
            v = strength[i, j]
            if np.isnan(v):
                txt_color = "#666"
            else:
                txt_color = "white" if (v < 28 or v > 78) else "#222"
            ax.text(j, i, txt, ha="center", va="center",
                    fontsize=8, color=txt_color, fontweight="bold")

    # Column headers (top).
    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(col_labels, fontsize=9)
    ax.tick_params(axis="x", length=0, pad=4)
    ax.xaxis.tick_top()

    # Row labels (model display names).
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    ax.tick_params(axis="y", length=0)

    # Regime color swatch on left margin.
    for i, (m, d) in enumerate(rows):
        ax.add_patch(plt.Rectangle((-0.62, i - 0.40), 0.18, 0.80,
                                   color=REG[d["regime"]], ec="none",
                                   clip_on=False))
    handles = [mpatches.Patch(color=REG[r], label=r)
               for r in ["CONC", "FS", "DISP", "ANOM"]]
    ax.legend(handles=handles, loc="upper center",
              bbox_to_anchor=(0.5, -0.015), ncol=4,
              frameon=False, fontsize=8.5,
              handletextpad=0.4, columnspacing=1.4)

    # White grid separators.
    for x in np.arange(n_cols + 1) - 0.5:
        ax.axvline(x, color="white", linewidth=1.4)
    for y in np.arange(n_rows + 1) - 0.5:
        ax.axhline(y, color="white", linewidth=1.0)

    # Colorbar.
    cbar = plt.colorbar(im, ax=ax, fraction=0.025, pad=0.045, shrink=0.55)
    cbar.set_label("Strength (0-100)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    ax.set_xlim(-0.7, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)
    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def clamp(v, lo=0, hi=100):
    """Clamp v into [lo, hi]."""
    return float(np.clip(v, lo, hi))


# ============= RQ1: Attention ablation =============
def make_rq1():
    """Heatmap: residual MA% and sign after full attention ablation (26 models)."""
    cols_label = [r"$\rho$ (residual%)",
                  r"$|\Delta\mathrm{MA}|$ (%)",
                  r"sign"]
    rows = sorted(PER_MODEL.items(), key=lambda kv: kv[1]["rq1_residual"])
    n = len(rows)
    strength = np.zeros((n, 3))
    raw = []
    for i, (m, d) in enumerate(rows):
        rho = d["rq1_residual"]
        abs_delta = abs(rho - 100)
        sign = d["rq1_sign"]
        # Smaller residual -> stronger H0 falsification for generative models.
        strength[i, 0] = clamp(100 - min(rho, 100), 0, 100) if rho <= 100 else 0
        if rho > 100:
            # Suppressive: residual > 100 means MA is amplified; encode amplitude.
            strength[i, 0] = clamp(50 + (rho - 100) / 20, 0, 100)
        strength[i, 1] = clamp(abs_delta, 0, 100)
        strength[i, 2] = 80 if sign == "Gen" else 60
        raw.append([f"{rho:.1f}%", f"{abs_delta:.1f}%", sign])
    save = os.path.join(ROOT, RQ_DIRS["RQ1"], "heatmap", "26models.png")
    os.makedirs(os.path.dirname(save), exist_ok=True)
    draw_heatmap(rows, cols_label, raw, strength, None, save)
    print(f"Saved: {save}")


# ============= RQ2: MLP retain =============
def make_rq2():
    """Heatmap: MLP retain% after full MLP ablation (26 models)."""
    cols_label = [r"$\tau$ retain (%)",
                  r"effect 100$-\tau$ (%)",
                  r"PASS gap (10$-\tau$)"]
    rows = sorted(PER_MODEL.items(), key=lambda kv: kv[1]["rq2_tau"])
    n = len(rows)
    strength = np.zeros((n, 3))
    raw = []
    for i, (m, d) in enumerate(rows):
        tau = d["rq2_tau"]
        eff = 100 - tau
        gap = 10 - tau
        strength[i, 0] = clamp(100 - tau, 0, 100)
        strength[i, 1] = clamp(eff, 0, 100)
        strength[i, 2] = clamp(50 + gap * 5, 0, 100)
        raw.append([f"{tau:.1f}%", f"{eff:.1f}%", f"{gap:+.1f}%"])
    save = os.path.join(ROOT, RQ_DIRS["RQ2"], "heatmap", "26models.png")
    os.makedirs(os.path.dirname(save), exist_ok=True)
    draw_heatmap(rows, cols_label, raw, strength, None, save)
    print(f"Saved: {save}")


# ============= RQ3: Function-token trigger =============
def make_rq3():
    """Heatmap: function-token trigger probability pi(F) (26 models)."""
    cols_label = [r"$\pi(F)$",
                  r"$1-\pi(F)$",
                  r"$u_{1}$ Top-1"]
    rows = sorted(PER_MODEL.items(), key=lambda kv: -kv[1]["rq3_pi_F"])
    n = len(rows)
    strength = np.zeros((n, 3))
    raw = []
    # Known function token strings (structure/punctuation/whitespace tokens).
    FT_TOKENS = {
        "'\\n\\n'", "' @'", "''", "' '", "' .'",
        "'ed'", "'ky'", "' the'", "'in'", "'_'",
        "'\\n\\n\\n'", "'The'",
    }
    for i, (m, d) in enumerate(rows):
        pi = d["rq3_pi_F"]
        strength[i, 0] = pi * 100
        strength[i, 1] = (1 - pi) * 100
        tok = d["rq3_top1"]
        is_ft = tok in FT_TOKENS
        strength[i, 2] = 90 if is_ft else 30
        raw.append([f"{pi:.2f}", f"{1 - pi:.2f}", tok])
    save = os.path.join(ROOT, RQ_DIRS["RQ3"], "heatmap", "26models.png")
    os.makedirs(os.path.dirname(save), exist_ok=True)
    draw_heatmap(rows, cols_label, raw, strength, None, save)
    print(f"Saved: {save}")


# ============= RQ4: SVD alignment =============
def make_rq4():
    """Heatmap: spectral ratio eta and rank-1 fit R^2 (26 models)."""
    cols_label = [r"$\eta=\sigma_{1}/\sigma_{2}$",
                  r"$R^{2}$ rank-1",
                  r"PASS gap"]
    rows = sorted(PER_MODEL.items(), key=lambda kv: -kv[1]["rq4_R2"])
    n = len(rows)
    strength = np.zeros((n, 3))
    raw = []
    for i, (m, d) in enumerate(rows):
        eta = d["rq4_eta"]
        R2 = d["rq4_R2"]
        gap = R2 - 0.95
        strength[i, 0] = clamp((eta - 1) / 2.5 * 100, 0, 100)
        strength[i, 1] = R2 * 100
        strength[i, 2] = clamp(50 + gap * 200, 0, 100)
        raw.append([f"{eta:.2f}", f"{R2:.2f}", f"{gap:+.2f}"])
    save = os.path.join(ROOT, RQ_DIRS["RQ4"], "heatmap", "26models.png")
    os.makedirs(os.path.dirname(save), exist_ok=True)
    draw_heatmap(rows, cols_label, raw, strength, None, save)
    print(f"Saved: {save}")


# ============= RQ5: V-matrix ablation causality =============
def make_rq5():
    """Heatmap: single-layer and macro-layer V-ablation deltaMA% (26 models)."""
    cols_label = [r"$|\Delta_{V}^{\rm sgl}|$ (%)",
                  r"$|\Delta_{V}^{\rm mac}|$ (%)",
                  r"best (%)"]

    def best(d):
        s, m = d["rq5_single"], d["rq5_macro"]
        vals = [abs(v) for v in (s, m) if v is not None]
        return max(vals) if vals else None

    # Drop rows where neither single nor macro measurement exists.
    pool = [(m, d) for m, d in PER_MODEL.items() if best(d) is not None]
    rows = sorted(pool, key=lambda kv: -best(kv[1]))
    n = len(rows)
    strength = np.full((n, 3), np.nan)
    raw = []
    for i, (m, d) in enumerate(rows):
        s = d["rq5_single"]
        mac = d["rq5_macro"]
        s_abs = abs(s) if s is not None else None
        m_abs = abs(mac) if mac is not None else None
        b = best(d)
        if s_abs is not None:
            strength[i, 0] = clamp(s_abs, 0, 100)
        if m_abs is not None:
            strength[i, 1] = clamp(m_abs, 0, 100)
        strength[i, 2] = clamp(b, 0, 100)
        raw.append([
            None if s_abs is None else f"{s_abs:.0f}%",
            None if m_abs is None else f"{m_abs:.0f}%",
            f"{b:.0f}%",
        ])
    save = os.path.join(ROOT, RQ_DIRS["RQ5"], "heatmap", "26models.png")
    os.makedirs(os.path.dirname(save), exist_ok=True)
    draw_heatmap(rows, cols_label, raw, strength, None, save)
    print(f"Saved: {save}")


# ============= RQ6: Single-layer recovery =============
def make_rq6():
    """Heatmap: single-layer recovery rate r* with tier-aware PASS criterion (26 models)."""
    cols_label = [r"$r^{*}$ (%)",
                  r"tier PASS gap"]
    pool = [(m, d) for m, d in PER_MODEL.items() if d["rq6_recovery"] is not None]
    rows = sorted(pool, key=lambda kv: -kv[1]["rq6_recovery"])
    n = len(rows)
    strength = np.zeros((n, 2))
    raw = []
    for i, (m, d) in enumerate(rows):
        r = d["rq6_recovery"]
        if d["regime"] == "CONC":
            gap = r - 30
            strength[i, 0] = clamp(r, 0, 100)
            strength[i, 1] = clamp(50 + gap * 1.5, 0, 100)
        elif d["regime"] in ("FS", "DISP"):
            gap = 30 - r
            strength[i, 0] = clamp(100 - r, 0, 100)
            strength[i, 1] = clamp(50 + gap * 1.5, 0, 100)
        else:
            gap = -abs(r)
            strength[i, 0] = 0
            strength[i, 1] = 0
        raw.append([f"{r:.0f}%", f"{gap:+.0f}%"])
    save = os.path.join(ROOT, RQ_DIRS["RQ6"], "heatmap", "26models.png")
    os.makedirs(os.path.dirname(save), exist_ok=True)
    draw_heatmap(rows, cols_label, raw, strength, None, save)
    print(f"Saved: {save}")


def write_missing_data_md():
    """Write a Markdown report listing which models lack data for each RQ."""
    lines = ["# Heatmap missing-data report", "",
             "For each RQ, models that lack data are dropped from the heatmap.",
             "Within RQ5 a sub-metric column may be blank even when the row is shown.",
             ""]

    for rq, key, label in [
        ("RQ1", "rq1_residual", "attention residual rho"),
        ("RQ2", "rq2_tau",      "MLP retain tau"),
        ("RQ3", "rq3_pi_F",     "function-token trigger pi(F)"),
        ("RQ4", "rq4_R2",       "rank-1 fit R^2"),
    ]:
        miss = [m for m, d in PER_MODEL.items() if d[key] is None]
        lines.append(f"## {rq} -- {label}")
        lines.append(f"Rows shown: **{len(PER_MODEL) - len(miss)}/26**.")
        lines.append("Missing: " + ("none" if not miss else ", ".join(miss)))
        lines.append("")

    # RQ5: row dropped only if both single AND macro are None.
    miss_row5, miss_sgl, miss_mac = [], [], []
    for m, d in PER_MODEL.items():
        s, mac = d["rq5_single"], d["rq5_macro"]
        if s is None and mac is None:
            miss_row5.append(m)
        if s is None:
            miss_sgl.append(m)
        if mac is None:
            miss_mac.append(m)
    lines.append("## RQ5 -- V-ablation (single + macro)")
    lines.append(f"Rows shown: **{len(PER_MODEL) - len(miss_row5)}/26**.")
    lines.append("Missing entire row (no single & no macro): " +
                 ("none" if not miss_row5 else ", ".join(miss_row5)))
    lines.append(f"Single-V N/A ({len(miss_sgl)} models): " + ", ".join(miss_sgl))
    lines.append(f"Macro-V N/A ({len(miss_mac)} models): " + ", ".join(miss_mac))
    lines.append("")

    miss6 = [m for m, d in PER_MODEL.items() if d["rq6_recovery"] is None]
    lines.append("## RQ6 -- single-layer recovery r*")
    lines.append(f"Rows shown: **{len(PER_MODEL) - len(miss6)}/26**.")
    lines.append(f"Missing ({len(miss6)} models): " + ", ".join(miss6))
    lines.append("")

    out = os.path.join(ROOT, "MISSING_DATA.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        f.write("\n".join(lines))
    print(f"Saved: {out}")


def main():
    make_rq1()
    make_rq2()
    make_rq3()
    make_rq4()
    make_rq5()
    make_rq6()
    write_missing_data_md()


if __name__ == "__main__":
    main()
