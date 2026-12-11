"""
Thesis figure style - from the template  thesis_rules/L03_Mastervorlage - Studentische Arbeiten.dotx

Rules taken from the template:
  * font in figures: Myriad Pro, 11 pt  (all text: axis labels, ticks, legends, colour bars)
  * figures carry NO title - the caption "Abbildung X.Y: ..." is written in Word below the figure
    ("Beschriftung Abbildung"); figures are centred, "Mit Text in Zeile"
  * page: A4, margins left 22.2 mm / right 51.1 mm  ->  text width 136.7 mm = maximum figure width
  * colours of the template's example figure: blue #00529C, orange #FF9900, light blue #B2CBE1

Myriad Pro is not shipped with macOS / Windows. If it is installed (system or user font folder)
it is used automatically; otherwise a similar sans-serif is used and the app says so.
Output: PNG (600 dpi, for Word) + PDF (vector, fonts embedded) + SVG.
"""
from pathlib import Path
import contextlib
import numpy as np
import matplotlib
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import ScalarFormatter

TEXT_WIDTH_MM = 136.7
FONT_PT = 11
BLUE, ORANGE, LIGHT_BLUE, GREY = "#00529C", "#FF9900", "#B2CBE1", "#6E6E6E"
DARK_BLUE = "#002B52"
FALLBACK = ["Myriad Pro", "Myriad", "Source Sans 3", "Source Sans Pro", "Segoe UI", "Arial",
            "Helvetica", "DejaVu Sans"]
# depth below the baseline: white (0) -> light blue -> template blue -> dark blue (deep)
DEPTH_CMAP = LinearSegmentedColormap.from_list("thesis_depth", ["#FFFFFF", LIGHT_BLUE, BLUE, DARK_BLUE])
# signed height z relative to the baseline (use with TwoSlopeNorm, centre 0): dark blue (deep) -> white (0)
# -> orange (material above the baseline); same colours as the 3D surface plots
HEIGHT_CMAP = LinearSegmentedColormap.from_list(
    "thesis_height", [(0.0, DARK_BLUE), (0.22, BLUE), (0.42, LIGHT_BLUE), (0.5, "#F4F4F4"), (1.0, ORANGE)])

_font = None


def _find_myriad():
    """Register Myriad Pro font files found in the usual font folders (cache may predate install)."""
    dirs = [Path.home() / "Library/Fonts", Path("/Library/Fonts"), Path("/System/Library/Fonts"),
            Path("C:/Windows/Fonts"), Path.home() / "AppData/Local/Microsoft/Windows/Fonts",
            Path.home() / ".fonts", Path.home() / ".local/share/fonts",
            # Adobe Acrobat ships Myriad Pro (Windows / macOS)
            Path("C:/Program Files/Adobe/Acrobat DC/Resource/Font"),
            Path("C:/Program Files (x86)/Adobe/Acrobat Reader DC/Resource/Font"),
            Path("C:/Program Files/Adobe/Acrobat Reader DC/Resource/Font"),
            Path("/Applications/Adobe Acrobat DC/Adobe Acrobat.app/Contents/Resources/Resource/Font"),
            Path("/Applications/Adobe Acrobat Reader.app/Contents/Resources/Resource/Font")]
    for d in dirs:
        try:
            for f in d.glob("*"):
                if "myriad" in f.name.lower() and f.suffix.lower() in (".otf", ".ttf"):
                    try:
                        font_manager.fontManager.addfont(str(f))
                    except Exception:
                        pass
        except OSError:
            pass


def font_name():
    """Font used for thesis figures (Myriad Pro if available)."""
    global _font
    if _font is None:
        names = {f.name for f in font_manager.fontManager.ttflist}
        if not any("Myriad" in n for n in names):
            _find_myriad(); names = {f.name for f in font_manager.fontManager.ttflist}
        _font = next((n for n in FALLBACK if n in names), "DejaVu Sans")
    return _font


def font_ok():
    return font_name().startswith("Myriad")


@contextlib.contextmanager
def style():
    """matplotlib settings for thesis figures."""
    rc = {
        "font.family": "sans-serif", "font.sans-serif": [font_name()] + FALLBACK,
        "font.size": FONT_PT, "axes.labelsize": FONT_PT, "axes.titlesize": FONT_PT,
        "xtick.labelsize": FONT_PT, "ytick.labelsize": FONT_PT, "legend.fontsize": FONT_PT,
        "legend.title_fontsize": FONT_PT, "figure.titlesize": FONT_PT,
        "mathtext.fontset": "custom", "mathtext.rm": font_name(), "mathtext.it": f"{font_name()}:italic",
        "axes.linewidth": 0.8, "lines.linewidth": 1.4, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "axes.edgecolor": "black", "axes.labelcolor": "black", "text.color": "black",
        "legend.frameon": False, "axes.unicode_minus": True,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "axes.prop_cycle": matplotlib.cycler(color=[BLUE, ORANGE, GREY, LIGHT_BLUE]),
    }
    with matplotlib.rc_context(rc):
        yield


def figsize(width_frac=1.0, height_mm=70.0):
    """Figure size in inches: width = fraction of the text width (136.7 mm)."""
    return (TEXT_WIDTH_MM * width_frac / 25.4, height_mm / 25.4)


# ---------------------------------------------------------------- language + decimal separator
LABELS = {
    "en": dict(x="x (mm)", y="y (mm)", across="Distance from track centre (mm)", height="Height (µm)",
               depth="Depth below baseline (µm)", along="Position along the track (mm)", A="A (mm²)",
               baseline="Baseline", fitted="Fitted reference", wear="Worn area", unworn="Unworn reference",
               worn_track="Wear track", used="Slices", cut="Slices at image border",
               mean="Mean", image="Image", k="k (mm³/(N·m))", z="z (µm)", profile="Profile",
               surface="Surface line"),
    "de": dict(x="x (mm)", y="y (mm)", across="Abstand zur Spurmitte (mm)", height="Höhe (µm)",
               depth="Tiefe unter Bezugsebene (µm)", along="Position entlang der Spur (mm)", A="A (mm²)",
               baseline="Bezugslinie", fitted="Angepasste Referenz", wear="Verschleißfläche",
               unworn="Unverschlissene Referenz", worn_track="Verschleißspur", used="Schnitte",
               cut="Schnitte am Bildrand", mean="Mittelwert", image="Bild",
               k="k (mm³/(N·m))", z="z (µm)", profile="Profil", surface="Oberflächenlinie"),
}


def labels(lang):
    return LABELS.get(lang, LABELS["en"])


class CommaFormatter(ScalarFormatter):
    """Normal matplotlib tick labels, with a decimal comma."""
    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")


def decimal_comma(fig, lang):
    """German: decimal comma on all axes with plain number ticks (incl. colour bars, 3D)."""
    if lang != "de":
        return
    for ax in fig.axes:
        axes = [ax.xaxis, ax.yaxis] + ([ax.zaxis] if hasattr(ax, "zaxis") else [])
        for axis in axes:
            if type(axis.get_major_formatter()) is ScalarFormatter:
                axis.set_major_formatter(CommaFormatter())


def num(v, fmt, lang):
    s = format(v, fmt)
    return s.replace(".", ",") if lang == "de" else s


LEGENDS = False   # no legends in thesis figures: the caption explains colours and line styles
CB_TEXT = False   # colour bars without numbers and label (explained in the caption)


def bare_colorbar(cb):
    """Remove tick numbers, ticks and label from a colour bar unless CB_TEXT is True."""
    if not CB_TEXT:
        cb.set_ticks([]); cb.set_label(""); cb.ax.minorticks_off()
    return cb


def save(fig, stem, lang="en", formats=("png", "pdf", "svg")):
    """Save a thesis figure as <stem>.png/.pdf/.svg; returns the paths."""
    decimal_comma(fig, lang)
    if not LEGENDS:
        for ax in fig.axes:
            if ax.get_legend() is not None:
                ax.get_legend().remove()
        for lg in list(fig.legends):
            lg.remove()
    stem = Path(stem); stem.parent.mkdir(parents=True, exist_ok=True); out = []
    for ext in formats:
        p = stem.parent / f"{stem.name}.{ext}"            # (not with_suffix: "1.3_1" has a dot)
        fig.savefig(p, dpi=600 if ext == "png" else None)
        out.append(p)
    return out


def scale_bar(ax, length_mm, text, color="white"):
    """Scale bar at the lower right (axes in mm, y downwards)."""
    x0, x1 = sorted(ax.get_xlim()); y0, y1 = ax.get_ylim()
    H = abs(y1 - y0); W = x1 - x0; yb = max(y0, y1) - 0.07 * H
    xb = x1 - 0.05 * W - length_mm
    # drawn on top of overlays (scan lines etc.); the label gets a dark backing so it stays readable
    ax.plot([xb, xb + length_mm], [yb, yb], color=color, lw=3, solid_capstyle="butt", zorder=10)
    ax.text(xb + length_mm / 2, yb - 0.03 * H, text, color=color, ha="center", va="bottom", zorder=11,
            bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.55))


def nice_bar(W_mm):
    for v in (5, 2, 1, 0.5, 0.2, 0.1, 0.05):
        if v <= 0.3 * W_mm:
            return v
    return 0.05
