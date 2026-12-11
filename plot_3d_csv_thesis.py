"""
3D thesis figure of a wear track from a "<sample>_<image>_3d.csv" export (CLSM Wear Analyzer).

Thesis rules (thesis_style.py): Myriad Pro 11 pt (fallback sans-serif), no title (caption in Word),
width = text width 136.7 mm, template colours, PNG 600 dpi + PDF + SVG.

usage:  python plot_3d_csv_thesis.py <file_3d.csv> [--lang en|de] [--elev 35] [--azim -60] [--n 340]
output: <wear_analysis>/thesis_figs/<stem>.png/.pdf/.svg
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, Normalize, LightSource
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import thesis_style as ts

# below baseline: dark blue -> blue -> light blue -> white (= unworn surface) -> orange (material above)
HEIGHT_CMAP = LinearSegmentedColormap.from_list(
    "thesis_height", [(0.0, ts.DARK_BLUE), (0.22, ts.BLUE), (0.42, ts.LIGHT_BLUE), (0.5, "#F4F4F4"),
                      (1.0, ts.ORANGE)])                      # white = 0 (TwoSlopeNorm centre)


def block_mean(Z, n):
    H, W = Z.shape; s = max(1, int(np.ceil(max(H, W) / n)))
    Hc, Wc = H // s * s, W // s * s
    return np.nanmean(Z[:Hc, :Wc].reshape(Hc // s, s, Wc // s, s), axis=(1, 3)), s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv"); ap.add_argument("--lang", default="en")
    ap.add_argument("--elev", type=float, default=40); ap.add_argument("--azim", type=float, default=-65)
    ap.add_argument("--n", type=int, default=340); ap.add_argument("--zbox", type=float, default=0.22)
    ap.add_argument("--smooth", type=float, default=1.5)
    ap.add_argument("--scale", type=float, default=1.0, help="figure size factor (fonts stay 11 pt)")
    ap.add_argument("--no-cbar", action="store_true", help="no colour bar (one shared bar on the slide)")
    ap.add_argument("--clim", nargs=2, type=float, metavar=("LO", "HI"),
                    help="common colour range (um) for all samples; the z axis keeps the sample's own range")
    ap.add_argument("--cmap", default="thesis", help="thesis (blue/white/orange, centre 0) or a matplotlib name, e.g. jet (linear)")
    ap.add_argument("--zaxis-clim", action="store_true", help="z axis = --clim range too: baseline at the same height in every plot")
    ap.add_argument("--rot90", action="store_true", help="turn the image 90 deg clockwise first (x' = H - y, y' = x)")
    ap.add_argument("--turn", default="auto", choices=("auto", "yes", "no"),
                    help="cross-section along y -> put y on the horizontal axis (auto: portrait images)")
    ap.add_argument("--views", default="oblique,front", help="oblique and/or front (along the track, baseline shown)")
    a = ap.parse_args()
    f = Path(a.csv)
    df = pd.read_csv(f)
    col = "height_rel_baseline_um" if "height_rel_baseline_um" in df else "height_um"
    Z = df.pivot(index="y_mm", columns="x_mm", values=col)
    xs, ys = Z.columns.to_numpy(float), Z.index.to_numpy(float); Z = Z.to_numpy(float)
    if a.rot90:                                        # same orientation as the other samples (landscape)
        Z = np.rot90(Z, -1); xs, ys = ys, xs
    # the plots expect the cross-section along the horizontal axis; a portrait image (track running
    # left-right) is turned so that y (cross-section) is horizontal and x runs along the track
    turned = len(ys) > len(xs) if a.turn == "auto" else a.turn == "yes"
    if turned:
        Z = Z.T; xs, ys = ys, xs
    step = xs[1] - xs[0]
    Zs, s = block_mean(Z, a.n)
    if a.smooth > 0:                                   # light gaussian noise filter (NaN aware)
        from scipy import ndimage as nd
        v = np.isfinite(Zs); num = nd.gaussian_filter(np.where(v, Zs, 0.0), a.smooth)
        den = nd.gaussian_filter(v.astype(float), a.smooth); Zs = np.where(v, num / np.maximum(den, 1e-9), np.nan)
    X, Y = np.meshgrid((np.arange(Zs.shape[1]) + 0.5) * s * step, (np.arange(Zs.shape[0]) + 0.5) * s * step)
    lo, hi = float(np.nanmin(Zs)), float(np.nanmax(Zs))        # colour bar: min / 0 / max of the plotted map
    Zc = np.nan_to_num(Zs, nan=0.0)
    clo, chi = (a.clim if a.clim else (lo, hi))                # colour range (common for all samples with --clim)
    zlo, zhi = (clo, chi) if a.zaxis_clim else (lo, hi)       # z axis range of the 3D box
    if a.cmap == "thesis":
        CMAP = HEIGHT_CMAP; norm = TwoSlopeNorm(vmin=clo, vcenter=0.0, vmax=chi)
    else:                                                       # e.g. jet: linear, same colour = same z on every sample with --clim
        import matplotlib
        CMAP = matplotlib.colormaps[a.cmap]; norm = Normalize(vmin=clo, vmax=chi)
    ls = LightSource(azdeg=315, altdeg=45)
    fc = ls.shade_rgb(CMAP(norm(Zc))[..., :3], Zc, vert_exag=0.15, dx=s * step * 1e3, dy=s * step * 1e3,
                      blend_mode="soft", fraction=0.6)
    L = ts.labels(a.lang)
    cb_lab = ""                                                 # no colour bar label: same quantity as the z axis
    base_lab = L["baseline"]
    Wx, Hy = X.max(), Y.max()
    out = []
    for view in [v.strip() for v in a.views.split(",") if v.strip()]:
        front = view == "front"
        with ts.style():
            fig = Figure(figsize=ts.figsize(a.scale, (80 if not front else 60) * a.scale))
            ax = fig.add_axes([-0.10, -0.20, 1.02, 1.42] if front else [0.0, 0.0, 0.86, 1.0], projection="3d", computed_zorder=False)
            ax.plot_surface(X, Y, Zc, facecolors=fc, rstride=1, cstride=1, linewidth=0, antialiased=False,
                            shade=False, zorder=1)
            ax.set_xlim(0, Wx); ax.set_ylim(Hy, 0) if not turned else ax.set_ylim(0, Hy); ax.set_zlim(zlo, zhi)
            ax.set_xlabel(L["y"] if turned else L["x"]); ax.set_zlabel(L["z"])
            if front:
                # looking along the track (y) into the pit; baseline = grey sheet at z = 0 + dashed edge line
                ln, = ax.plot([0, Wx], [0, 0], [0, 0], color="black", lw=1.2, ls=(0, (5, 3)), zorder=6)
                pass                                                # no legend: the caption explains the dashed baseline
                ax.set_box_aspect((1.0, 0.5, 0.42), zoom=1.0)     # fixed: same size for every sample
                ax.set_proj_type("ortho"); ax.view_init(0, -90)
                ax.set_yticks([]); ax.set_ylabel("")
                ax.set_zticks([])                                   # z values: read from the colour bar
                ax.set_zlabel(""); fig.text(0.045, 0.52, L["z"], rotation=90, ha="right", va="center")  # z label hidden at azim -90
            else:
                ax.set_box_aspect((1.0, 0.5, a.zbox), zoom=0.9)    # fixed: same size for every sample
                ax.set_ylabel(L["x"] if turned else L["y"]); ax.view_init(a.elev, a.azim)
                ax.yaxis.set_major_locator(MaxNLocator(3))
                ax.set_zticks([])                                   # z values: read from the colour bar
            ax.xaxis.set_major_locator(MaxNLocator(6))
            ax.xaxis.labelpad = 22 if not front else 14; ax.yaxis.labelpad = 14; ax.zaxis.labelpad = -10   # titles clear of the tick numbers; z title next to its axis
            for p in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
                p.set_facecolor("white"); p.set_edgecolor("#B0B0B0")
            ax.grid(False)
            import matplotlib.cm as cm
            m = cm.ScalarMappable(norm=norm, cmap=CMAP); m.set_array(Zc)
            ax.patch.set_alpha(0)
            # colour bar exactly as tall as the drawn 3D box (projected corners)
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from mpl_toolkits.mplot3d import proj3d
            FigureCanvasAgg(fig); fig.canvas.draw(); M = ax.get_proj(); inv = fig.transFigure.inverted()
            ylim3 = ax.get_ylim(); fy = []
            for cx in (0, Wx):
                for cy in ylim3:
                    for cz in (zlo, zhi):
                        px_, py_, _ = proj3d.proj_transform(cx, cy, cz, M)
                        fy.append(inv.transform(ax.transData.transform((px_, py_)))[1])
            y0, y1 = min(fy), max(fy)
            if not front:
                y0, y1 = max(y0, 0.40 / fig.get_size_inches()[1] + 0.02), min(y1, 2.66 / fig.get_size_inches()[1] - 0.02)
            if True:                                # --no-cbar: bar drawn invisible (keeps the crop), one shared bar on the slide
                cax = fig.add_axes([0.80 if front else (0.85 if a.scale == 1.0 else 0.93), y0, 0.022 / a.scale ** 0.5, y1 - y0]); cax.set_zorder(10)
                cb = fig.colorbar(m, cax=cax); cb.set_label(cb_lab)
                cb.set_ticks([lo, 0.0, hi])
                cb.set_ticklabels([ts.num(lo, ".1f", a.lang).replace("-", "\u2212"), "0", ts.num(hi, ".1f", a.lang)])
                cb.ax.tick_params(direction="out", right=True, left=False)
                cb.outline.set_linewidth(0.6); ts.bare_colorbar(cb)
                if a.no_cbar:
                    cb.solids.set_alpha(0.0); cb.outline.set_visible(False)
            stem = f.parent.parent / "thesis_figs" / (f.stem + ("_front" if front else ""))
            from matplotlib.transforms import Bbox                    # same fixed crop for every sample
            W_in, H_in = fig.get_size_inches()
            k = a.scale; box = Bbox([[0.0, 0.17], [W_in, H_in]]) if front else Bbox([[0.62, 0.40], [W_in, 2.66]])
            if k != 1.0:
                box = "tight"                                  # smaller figure: crop to the content (trimmed below)
            ts.decimal_comma(fig, a.lang); stem.parent.mkdir(parents=True, exist_ok=True)
            for ext in ("png", "pdf", "svg"):
                pth = stem.parent / f"{stem.name}.{ext}"
                fig.savefig(pth, dpi=600 if ext == "png" else None, bbox_inches=box); out.append(pth)
                if ext == "png" and k != 1.0:           # trim the empty 3D-axes margin (size stays 600 dpi)
                    from PIL import Image, ImageChops
                    im = Image.open(pth).convert("RGB"); bg = Image.new("RGB", im.size, (255, 255, 255))
                    x0, y0_, x1, y1_ = ImageChops.difference(im, bg).getbbox(); pad = 24
                    im.crop((max(0, x0 - pad), max(0, y0_ - pad), min(im.width, x1 + pad), min(im.height, y1_ + pad))).save(pth, dpi=(600, 600))
    import json                                               # the depth map (panel a) uses the same colour range
    (f.parent.parent / "thesis_figs" / (f.stem + "_zrange.json")).write_text(json.dumps(dict(lo=clo, hi=chi, z_lo=lo, z_hi=hi, cmap=a.cmap)))
    print("font:", ts.font_name(), "| min", round(lo, 2), "max", round(hi, 2), "| block", s)
    print("\n".join(map(str, out)))


if __name__ == "__main__":
    main()
