"""
Ball wear scar in 3D - "real ball" view (thesis style).

The ball is drawn as the ideal sphere (radius R = D/2, apex at the scar centre) minus the measured
wear depth below the fitted original ball surface, so the worn cap shows up as the flattened top of
the dome.  Round window of +-HALF_MM around the scar centre, the same for every ball.
Colours: jet, 0 µm (unworn, dark red) to vmax (deep, dark blue) - give the same vmax to all balls
for one common scale.  Grey = not measured (outside the CLSM image / no signal).
Height is stretched (fixed box) so the cap is visible; the stretch factor is returned for the caption.

draw(ax, img, r, ...)         -> onto an existing 3D axis (app panel / window)
thesis_figure(key, img, r, stem, ...) -> PNG 600 dpi + PDF + SVG, same crop for every ball
"""
import numpy as np
from scipy import ndimage as nd
from matplotlib import colormaps
from matplotlib.colors import Normalize, LightSource

HALF_MM = 1.3            # window radius around the scar centre (mm)
N_GRID = 130             # surface grid points per side (thesis figure)
BOX_Z = 0.38             # height of the 3D box relative to its width (fixed -> same look for all balls)
VIEW = (30, -60)         # elevation, azimuth
GREY = (0.86, 0.86, 0.86)


def grid(img, r, half=HALF_MM, n=N_GRID):
    """Regular grid around the scar centre.
    Returns X, Y (mm, scar centre = 0), D (depth below the original ball, µm; NaN = not measured),
    Z (measured ball surface, µm, 0 = apex of the ideal ball; NaN outside the round window), zmin."""
    g = r["shape"]; d = r["depth"]; px, py = img["px"], img["py"]; H, W = d.shape
    Rb = float(r["R_ball_mm"])
    gx = np.linspace(-half, half, n); X, Y = np.meshgrid(gx, gx)
    step = 2 * half / (n - 1)
    k = max(1, int(round(step / px)))                          # block size = grid step (noise filter)
    # only the window around the scar is filtered (fast); pixel centre (i + 0.5) * px as in the maps
    c0 = max(0, int((g["cx"] - half) / px) - k); c1 = min(W, int((g["cx"] + half) / px) + k + 2)
    r0 = max(0, int((g["cy"] - half) / py) - k); r1 = min(H, int((g["cy"] + half) / py) + k + 2)
    D = np.full(X.shape, np.nan)
    if c1 > c0 and r1 > r0:
        sub = d[r0:r1, c0:c1]; v = np.isfinite(sub)
        num = nd.uniform_filter(np.where(v, np.clip(sub, 0, None), 0.0), k)
        den = nd.uniform_filter(v.astype(float), k)
        with np.errstate(invalid="ignore", divide="ignore"):
            dm = np.where(den > 0.3, num / den, np.nan)
        ix = np.round((X + g["cx"]) / px).astype(int) - c0           # pixel i at x = i * px (ball_scar)
        iy = np.round((Y + g["cy"]) / py).astype(int) - r0
        ok = (ix >= 0) & (ix < dm.shape[1]) & (iy >= 0) & (iy < dm.shape[0])
        ok &= ((X + g["cx"]) >= 0) & ((X + g["cx"]) <= W * px) & ((Y + g["cy"]) >= 0) & ((Y + g["cy"]) <= H * py)
        D[ok] = dm[iy[ok], ix[ok]]
    rr2 = X ** 2 + Y ** 2
    with np.errstate(invalid="ignore"):
        Zs = (np.sqrt(np.clip(Rb ** 2 - rr2, 0, None)) - Rb) * 1e3     # ideal ball (µm), 0 at the apex
    inside = rr2 <= half ** 2
    Z = np.where(inside, Zs - np.nan_to_num(D, nan=0.0), np.nan)        # measured ball = sphere - wear
    zmin = float(np.nanmin(np.where(inside, Zs, np.nan)))
    return X, Y, D, Z, zmin


def draw(ax, img, r, vmax=None, half=HALF_MM, n=N_GRID, ticks=True, labels=("x (mm)", "y (mm)"),
         view=VIEW, box_z=BOX_Z):
    """Draw the ball on a 3D axis. vmax = top of the colour scale (µm, None = deepest point of this ball).
    Returns dict(vmax, max_depth_um, stretch, norm, cmap) - stretch = height exaggeration of the box."""
    X, Y, D, Z, zmin = grid(img, r, half, n)
    dmax = float(np.nanmax(D)) if np.isfinite(D).any() else 0.0
    vmax = float(vmax) if vmax else max(dmax, 1.0)
    cmap = colormaps["jet"]; norm = Normalize(-vmax, 0.0)              # -depth: deep = blue, unworn = red
    col = cmap(norm(-np.nan_to_num(D, nan=0.0)))[..., :3]
    col[~np.isfinite(D)] = GREY
    fc = LightSource(315, 45).shade_rgb(col, np.nan_to_num(Z, nan=zmin), vert_exag=0.01, blend_mode="soft",
                                        fraction=0.6)
    fc = np.concatenate([fc, np.ones(Z.shape)[..., None]], axis=-1)
    ax.plot_surface(X, Y, Z, facecolors=fc, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
    ax.set_xlim(-half, half); ax.set_ylim(half, -half); ax.set_zlim(zmin, 0)
    ax.set_box_aspect((1, 1, box_z), zoom=0.85); ax.view_init(*view)
    ax.set_zticks([])                                                   # z: read from the colours
    if ticks:
        tk = [v for v in (-1, 0, 1) if abs(v) < half] if half > 1 else [-half / 2, 0, half / 2]
        ax.set_xticks(tk); ax.set_yticks(tk)
        ax.set_xlabel(labels[0], labelpad=-1); ax.set_ylabel(labels[1], labelpad=-1)
        ax.tick_params(axis="x", pad=-2); ax.tick_params(axis="y", pad=-2)
    else:
        ax.set_xticks([]); ax.set_yticks([])
    for p in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        p.set_facecolor("white"); p.set_edgecolor("#B0B0B0")
    ax.grid(False)
    stretch = box_z / ((-zmin / 1e3) / (2 * half)) if zmin < 0 else 1.0
    return dict(vmax=vmax, max_depth_um=dmax, stretch=stretch, norm=norm, cmap=cmap)


def thesis_figure(key, img, r, stem, vmax=None, half=HALF_MM, size_mm=(56, 46), lang="en"):
    """PNG (600 dpi) + PDF + SVG. The crop is the box with its axis labels (not the surface), so every
    ball gets exactly the same size. Returns (paths, info) - info as from draw()."""
    from pathlib import Path
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.transforms import Bbox
    import thesis_style as ts
    stem = Path(stem); stem.parent.mkdir(parents=True, exist_ok=True)
    L = ts.labels(lang)
    with ts.style():
        fig = Figure(figsize=(size_mm[0] / 25.4, size_mm[1] / 25.4)); FigureCanvasAgg(fig)
        ax = fig.add_axes([-0.06, -0.06, 1.12, 1.12], projection="3d", computed_zorder=False)
        info = draw(ax, img, r, vmax=vmax, half=half, labels=(L["x"], L["y"]))
        ts.decimal_comma(fig, lang)
        surf = ax.collections[0]; surf.set_visible(False)                # crop = frame + labels only
        fig.canvas.draw(); a = np.asarray(fig.canvas.buffer_rgba())[..., :3].min(axis=2)
        surf.set_visible(True)
        rows, cols = np.flatnonzero((a < 250).any(axis=1)), np.flatnonzero((a < 250).any(axis=0))
        Hp = a.shape[0]; pad = 0.03 * fig.dpi
        box = Bbox.from_extents(cols[0] - pad, Hp - rows[-1] - pad, cols[-1] + pad, Hp - rows[0] + pad
                                ).transformed(fig.dpi_scale_trans.inverted())
        paths = []
        for ext in ("png", "pdf", "svg"):
            f = stem.parent / f"{stem.name}.{ext}"          # (not with_suffix: "1.1_ball" has a dot)
            fig.savefig(f, dpi=600 if ext == "png" else None, bbox_inches=box); paths.append(f)
    return paths, info


def caption(key, info, D_mm, lang="en"):
    if lang == "de":
        return (f"Verschleißkalotte der Kugel {key} (Ø {D_mm:g} mm) in 3D: ideale Kugel minus gemessene "
                f"Verschleißtiefe, ±{HALF_MM:g} mm um die Kalottenmitte, Höhe {info['stretch']:.1f}-fach überhöht. "
                f"Farbe = Tiefe unter der ursprünglichen Kugeloberfläche, jet von 0 µm (dunkelrot) bis "
                f"{info['vmax']:.0f} µm (dunkelblau); grau: nicht gemessen.")
    return (f"Wear scar of ball {key} (Ø {D_mm:g} mm) in 3D: ideal ball minus the measured wear depth, "
            f"±{HALF_MM:g} mm around the scar centre, height stretched ×{info['stretch']:.1f}. Colour = depth below "
            f"the original ball surface, jet from 0 µm (dark red) to {info['vmax']:.0f} µm (dark blue); "
            "grey: not measured.")


# ---------------------------------------------------------------- app
def colorbar(fig, ax, info, label="depth below original ball (µm)", **kw):
    """Depth colour bar (0 at the top = unworn red, vmax at the bottom = deep blue)."""
    from matplotlib import cm
    m = cm.ScalarMappable(norm=Normalize(0, info["vmax"]), cmap=colormaps["jet_r"]); m.set_array([])
    cb = fig.colorbar(m, ax=ax, label=label, **kw); cb.ax.invert_yaxis()
    return cb


def panel(fig, key, img, r, vmax=None, n=90):
    """App result panel of the ball method: 3D ball (drag = rotate) on top, profiles below."""
    import ball_scar as bs
    fig.clear()
    gs = fig.add_gridspec(3, 1, height_ratios=[2.1, 1, 1])
    ax3 = fig.add_subplot(gs[0], projection="3d", computed_zorder=False)
    info = draw(ax3, img, r, vmax=vmax, n=n)
    ax3.set_box_aspect((1, 1, BOX_Z), zoom=1.25)                    # panel: fill the space
    colorbar(fig, ax3, info, shrink=0.8, pad=0.0)
    ax3.set_title(f"{key}: ball in 3D (drag = rotate)\nheight ×{info['stretch']:.1f}   deepest point "
                  f"{info['max_depth_um']:.0f} µm   colours 0 – {info['vmax']:.0f} µm", fontsize=9)
    ax1 = fig.add_subplot(gs[1]); ax2 = fig.add_subplot(gs[2], sharex=ax1)
    bs.plot_profiles(ax1, ax2, key, r)
    return info


def open_window(master, key, img, r, vmax=None, lang="en", save_dir=None):
    """Own window: large rotatable ball + 'Save thesis figure…'."""
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    w = tk.Toplevel(master); w.title(f"Ball 3D - {key}"); w.geometry("1000x820")
    bar = ttk.Frame(w, padding=4); bar.pack(side="top", fill="x")
    vv = tk.StringVar(value=f"{vmax:g}" if vmax else "")
    ttk.Label(bar, text="colours 0 to").pack(side="left")
    e = ttk.Entry(bar, textvariable=vv, width=6); e.pack(side="left", padx=2)
    ttk.Label(bar, text="µm  (empty = deepest point; same value for all balls = one scale)",
              foreground="gray").pack(side="left")
    fig = Figure(figsize=(9, 7), dpi=100); cv = FigureCanvasTkAgg(fig, master=w)
    tb = NavigationToolbar2Tk(cv, w, pack_toolbar=False); tb.update(); tb.pack(side="bottom", fill="x")
    cv.get_tk_widget().pack(fill="both", expand=True)
    state = {}

    def _v():
        try:
            return float(vv.get().replace(",", ".")) or None
        except ValueError:
            return None

    def redraw(_=None):
        fig.clear(); ax = fig.add_subplot(projection="3d", computed_zorder=False)
        state["info"] = info = draw(ax, img, r, vmax=_v(), n=N_GRID)
        colorbar(fig, ax, info, shrink=0.6, pad=0.05)
        ax.set_title(f"{key}   height ×{info['stretch']:.1f}   deepest {info['max_depth_um']:.0f} µm   (drag = rotate)",
                     fontsize=10)
        cv.draw_idle()

    def save():
        f = filedialog.asksaveasfilename(parent=w, title="Save thesis figure (PNG + PDF + SVG)",
                                         initialdir=str(save_dir) if save_dir else None,
                                         initialfile=f"{key.replace('/', '_')}_3d", defaultextension=".png",
                                         filetypes=[("PNG + PDF + SVG", "*.png")])
        if not f:
            return
        w.config(cursor="watch"); w.update_idletasks()
        try:
            from pathlib import Path
            st = Path(f); st = st.parent / (st.name[:-4] if st.name.lower().endswith(".png") else st.name)
            paths, info = thesis_figure(key, img, r, st, vmax=_v(), lang=lang)
        except Exception as ex:
            messagebox.showerror("Thesis figure", str(ex), parent=w); return
        finally:
            w.config(cursor="")
        messagebox.showinfo("Thesis figure", "Saved:\n" + "\n".join(map(str, paths))
                            + f"\n\nCaption:\n{caption(key, info, 2 * r['R_ball_mm'], lang)}", parent=w)

    ttk.Button(bar, text="Save thesis figure…", command=save).pack(side="right")
    ttk.Button(bar, text="Apply", command=redraw).pack(side="right", padx=4)
    e.bind("<Return>", redraw)
    redraw()
    return w
