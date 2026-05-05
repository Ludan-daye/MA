"""
Shared matplotlib style for all figure scripts.

Uses SciencePlots (garrettj403/SciencePlots) for NeurIPS-compatible typography:
serif fonts, thin lines, light grid. Install via: pip install SciencePlots
"""
import matplotlib.pyplot as plt
import matplotlib as mpl
import scienceplots  # noqa: F401  (registers 'science', 'nature', 'ieee', etc.)


def apply(extra=None):
    """Apply the base SciencePlots style.

    Args:
        extra: optional list of additional SciencePlots style names to layer
               (e.g. ['nature'], ['ieee'], ['notebook']). Default: base only.
    """
    styles = ["science", "no-latex"]
    if extra:
        styles += list(extra)
    plt.style.use(styles)

    mpl.rcParams.update({
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


# Regime color palette (CONC/FS/DISP/ANOM generation regime coding).
C_CONC = "#5A8FBE"
C_FS   = "#E58E73"
C_DISP = "#7BB07B"
C_ANOM = "#9E9E9E"
REG  = {"CONC": C_CONC, "FS": C_FS, "DISP": C_DISP, "ANOM": C_ANOM}
MARK = {"CONC": "o",    "FS": "s",  "DISP": "^",    "ANOM": "X"}
LBL  = {
    "CONC": "Concentrated (n=9)",
    "FS":   "Few-Source (n=7)",
    "DISP": "Dispersed (n=8)",
    "ANOM": "Anomaly (n=2)",
}

# Panel-internal accent colors.
P_BLUE   = "#A4C8E1"
P_TEAL   = "#88C7BC"
P_CORAL  = "#F4B7B7"
P_AMBER  = "#E8C9A4"
P_PURPLE = "#C9B7E8"
P_DARK   = "#5A7A9C"
P_RED    = "#D4756B"
