"""
Rotatable 3D surface view of one CLSM image ("surface oblique display").

Height is shown RELATIVE TO THE BASELINE, so the unworn surface lies at 0 and the track dips below:
  - area method with a result: baseline = fitted to the unworn areas + your manual shift - exactly
    the one used for A / V / k; grey sheet = baseline, white line = worn area (between the arcs).
  - otherwise (line method / nothing calculated yet): plane fitted to the whole image (view only);
    the scan lines are drawn on the surface.

Rendering: colour map x light/shadow shading (LightSource), optional noise smoothing.
Mouse: left drag = rotate (a fast coarse preview is shown while dragging), right drag = zoom.
"Drag baseline" (area method): the view turns to look ALONG the track, side-on (elev 0, no perspective),
so the baseline is a straight line; left drag up/down moves it (rotation is off in this mode).
Sliders: elevation, azimuth, height exaggeration.  "↻ Update" = take the current result / baseline
from the main window.  Toolbar: save as PNG.

View3DFrame = the viewer as a panel (embedded on the right of the main window for the area method:
mouse wheel over it = move the baseline, see on_scroll).  View3D = the same in its own window.
In the area method the surface is drawn relative to the FITTED baseline and the grey baseline sheet
sits at the manual shift, so moving the baseline only moves the sheet (fast) - same A as the result.
"""
import warnings
import numpy as np
import tkinter as tk
from tkinter import ttk
from scipy import ndimage as nd
from matplotlib.figure import Figure
from matplotlib.colors import LightSource
from matplotlib import colormaps, cm
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3d projection)

CMAPS = ("jet", "turbo", "viridis", "terrain", "copper", "gray")
DETAIL = {"normal": 220, "fine": 340, "coarse": 140}
PREVIEW_N = 70                                       # grid size while dragging
SMOOTH = {"light": 1.0, "none": 0.0, "strong": 2.5}  # gaussian sigma in (downsampled) pixels


def _plane_level(z, px, py):
    """Whole-image plane fit (3-sigma clipped) -> height above that plane (µm)."""
    H, W = z.shape; s = max(1, int(np.sqrt(H * W / 200_000)))
    zz = z[::s, ::s]; rr, cc = np.nonzero(np.isfinite(zz))
    x, y, v = cc * s * px, rr * s * py, zz[rr, cc]; keep = np.ones(len(v), bool)
    for _ in range(4):
        A = np.column_stack([np.ones(keep.sum()), x[keep], y[keep]])
        c, *_ = np.linalg.lstsq(A, v[keep], rcond=None)
        r = v - (c[0] + c[1] * x + c[2] * y); new = np.abs(r) < 3 * r[keep].std()
        if np.array_equal(new, keep) or new.sum() < 20:
            break
        keep = new
    X, Y = np.arange(W)[None, :] * px, np.arange(H)[:, None] * py
    return z - (c[0] + c[1] * X + c[2] * Y)


def _downsample(h, n):
    """Block-mean to about n points along the longer side (NaN aware)."""
    H, W = h.shape; s = max(1, int(np.ceil(max(H, W) / n)))
    Hc, Wc = H // s * s, W // s * s
    blk = h[:Hc, :Wc].reshape(Hc // s, s, Wc // s, s)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN blocks
        return np.nanmean(blk, axis=(1, 3)), s


def _smooth(h, sig):
    if sig <= 0:
        return h
    v = np.isfinite(h)
    num = nd.gaussian_filter(np.where(v, h, 0.0), sig); den = nd.gaussian_filter(v.astype(float), sig)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(v, num / den, np.nan)


class View3D(tk.Toplevel):
    """3D view in its own window."""
    def __init__(self, master, key, img, res=None, lines=None, source=None):
        super().__init__(master)
        self.title(f"3D view - {key}"); self.geometry("1150x800")
        self.panel = View3DFrame(self, master, key, img, res=res, lines=lines, source=source,
                                 on_title=lambda k: self.title(f"3D view - {k}"))
        self.panel.pack(fill="both", expand=True)


class View3DFrame(ttk.Frame):
    def __init__(self, master, app, key, img, res=None, lines=None, source=None, on_title=None,
                 compact=False, on_scroll=None, extra="", on_base_drag=None, on_base_ok=None):
        super().__init__(master)
        self.app, self.on_title, self.compact = app, on_title, compact
        self.key, self.img = key, img
        self.source = source                       # callable -> (key, img, res, lines) for "↻ Update"
        self.cmap = tk.StringVar(value="jet"); self.detail = tk.StringVar(value="normal")
        self.smooth = tk.StringVar(value="light"); self.shade = tk.BooleanVar(value=True)
        self.exag = tk.DoubleVar(value=1.0); self.elev = tk.DoubleVar(value=35); self.azim = tk.DoubleVar(value=-60)
        self.show_base = tk.BooleanVar(value=True); self.show_track = tk.BooleanVar(value=True)
        self.show_ball = tk.BooleanVar(value=True)
        self.on_base_drag = on_base_drag                 # callback(off_um, final) while dragging the baseline
        self.base_mode = tk.BooleanVar(value=False); self._bdrag = None; self._view_before = None
        self._set_data(res, lines)

        self.extra = extra                             # extra title line (e.g. A with the current baseline)
        bar = ttk.Frame(self, padding=4); bar.pack(side="top", fill="x")
        for lab, var, vals, w in (("colours", self.cmap, CMAPS, 8), ("detail", self.detail, list(DETAIL), 7),
                                  ("smoothing", self.smooth, list(SMOOTH), 7)):
            ttk.Label(bar, text=lab).pack(side="left")
            cb = ttk.Combobox(bar, textvariable=var, values=vals, width=w, state="readonly")
            cb.pack(side="left", padx=(2, 8)); cb.bind("<<ComboboxSelected>>", lambda e: self.redraw())
        bar2 = ttk.Frame(self, padding=(4, 0)) if compact else bar
        if compact:
            bar2.pack(side="top", fill="x")
        ttk.Checkbutton(bar2, text="shading", variable=self.shade, command=self.redraw).pack(side="left")
        ttk.Checkbutton(bar2, text="baseline", variable=self.show_base, command=self.redraw).pack(side="left", padx=4)
        self.cb_track = ttk.Checkbutton(bar2, text="worn outline", variable=self.show_track, command=self.redraw)
        self.cb_track.pack(side="left")
        self.cb_ball = ttk.Checkbutton(bar2, text="full ball", variable=self.show_ball, command=self.redraw)
        if not compact:
            self.cb_ball.pack(side="left", padx=4)
        if source is not None:
            ttk.Button(bar2, text="↻ Update", command=self.update_from_source).pack(side="right", padx=(6, 0))
        ttk.Button(bar2, text="Thesis figure…" if compact else "Save thesis figure…",
                   command=self.save_thesis).pack(side="right", padx=(6, 0))
        ttk.Button(bar2, text="Save CSV", command=self.save_csv).pack(side="right", padx=(6, 0))
        self.btn_ok = None
        if on_base_drag is not None:                      # baseline row: drag mode + confirm
            br = ttk.Frame(self, padding=(4, 2)); br.pack(side="top", fill="x")
            ttk.Checkbutton(br, text="Drag baseline (side view, drag up/down)", variable=self.base_mode,
                            command=self._base_mode_changed).pack(side="left")
            if on_base_ok is not None:
                self.btn_ok = ttk.Button(br, text="✓ Baseline OK → Calculate A, V, k", command=on_base_ok)
                self.btn_ok.pack(side="right")
        sl = ttk.Frame(self, padding=(4, 0)); sl.pack(side="top", fill="x")
        pre = ttk.Frame(self, padding=(4, 0)) if compact else sl
        if compact:
            pre.pack(side="top", fill="x")
        for t, (e, a) in (("Along track", (0, None)), ("Across track", (0, "x")), ("Top", (90, -90)),
                          ("Oblique", (35, -60))):
            ttk.Button(pre, text=t, command=lambda e=e, a=a: self.set_view(e, self._azim_for(a))).pack(side="right", padx=1)
        for lab, var, a, b in (("elev °", self.elev, -10, 90), ("azim °", self.azim, -180, 180),
                               ("height ×", self.exag, 0.2, 20)):
            ttk.Label(sl, text=lab).pack(side="left")
            ttk.Scale(sl, variable=var, from_=a, to=b, length=110 if compact else 200,
                      command=lambda v, lab=lab: self._slider(lab)).pack(side="left", padx=(2, 8))
        self.info = tk.StringVar(); ttk.Label(pre, textvariable=self.info, foreground="gray").pack(side="left")

        self.fig = Figure(figsize=(7 if compact else 10, 6 if compact else 7), dpi=100)
        self.cv = FigureCanvasTkAgg(self.fig, master=self)
        tb = NavigationToolbar2Tk(self.cv, self, pack_toolbar=False); tb.update(); tb.pack(side="bottom", fill="x")
        self.cv.get_tk_widget().pack(side="top", fill="both", expand=True)
        self.cv.mpl_connect("button_press_event", self._press)
        self.cv.mpl_connect("button_release_event", self._release)
        self.cv.mpl_connect("motion_notify_event", self._motion)
        if on_scroll is not None:
            self.cv.mpl_connect("scroll_event", lambda ev: on_scroll(ev) if ev.inaxes is self.ax else None)
        self.redraw()

    # ------------------------------------------------------------------ data
    def _set_data(self, res, lines):
        img = self.img; self.lines = lines or []; self.zfac = 50.0; self.base_z = 0.0
        self.h_fit = None; self.ref0 = 0.0     # area: heights rel. to the fitted plane; colours/z = 0 at ref0
        self.sphere = res.get("sphere") if res is not None else None
        if res is not None and "h3d" in res:                 # ball: heights relative to the flat wear scar
            self.h = res["h3d"]; self.track = res["track"]
            self.base_txt = "z = 0: flat wear scar (plane fit) - ball surface around it - true scale at ×1"
            self.zfac = 1.0                                   # a ball is not shallow: true shape
        elif res is not None and "depth" in res:
            off = float(res.get("base_off_um") or 0.0)
            self.h_fit = -res["depth"] + off; self.track = res["track"]  # relative to the FITTED plane
            self.base_z = self.ref0 = off                               # z = 0 / colours: baseline used for A
            self.h = self.h_fit - off
            self._set_base_txt()
        else:
            self.h = _plane_level(img["z"], img["px"], img["py"]); self.track = None
            self.base_txt = "baseline = plane fitted to the whole image (view only)"
        self._set_clim()

    def _set_clim(self):
        q = self.h[np.isfinite(self.h)]
        lo, hi = np.percentile(q, [0.5, 99.5]) if q.size else (-1, 1)
        self.clim = (float(min(lo, -0.5)), float(max(hi, 0.5)))

    def rebase(self):
        """Area method: put z = 0 and the colour scale at the current baseline (base_z) - full redraw."""
        if self.h_fit is None or abs(self.base_z - self.ref0) < 1e-9:
            return
        self.ref0 = self.base_z; self.h = self.h_fit - self.ref0
        self._set_clim(); self.redraw()

    def _set_base_txt(self):
        off = self.base_z
        if self.compact:
            self.base_txt = "baseline: fitted (auto)" if abs(off) < 1e-9 else f"baseline: fitted {off:+.2f} µm (by hand)"
            return
        self.base_txt = ("z = 0: baseline fitted to the unworn areas" if abs(off) < 1e-9 else
                         f"baseline (grey) set by hand: fitted {off:+.2f} µm") + " - used for A, V, k"

    def update_from_source(self):
        key, img, res, lines = self.source()
        if img is None:
            return
        self.show(key, img, res, lines)

    def show(self, key, img, res=None, lines=None, extra=None):
        """New data. Same image + same surface (only the baseline moved) -> just move the sheet."""
        if extra is not None:
            self.extra = extra
        same = (key == self.key and img is self.img and res is not None and "depth" in res
                and self.track is not None and self.track.shape == res["track"].shape
                and self.h_fit is not None and np.array_equal(self.track, res["track"])
                and self.h_fit.shape == res["depth"].shape
                and np.allclose(-res["depth"] + float(res.get("base_off_um") or 0.0), self.h_fit, equal_nan=True))
        if same:
            self.set_base(float(res.get("base_off_um") or 0.0)); self.rebase(); return
        self.key, self.img = key, img
        if self.on_title:
            self.on_title(key)
        self._set_data(res, lines)
        self.redraw()

    def set_base(self, off, extra=None):
        """Move the grey baseline sheet to the manual shift off (µm) - no full redraw."""
        if extra is not None:
            self.extra = extra
        self.base_z = float(off); self._set_base_txt()
        for a in getattr(self, "_base_art", []):
            try:
                a.remove()
            except Exception:
                pass
        self._base_art = self._draw_base(self.ax) if self.show_base.get() and self.sphere is None else []
        self._set_title(); self.cv.draw_idle()

    def _set_title(self):
        self.ax.set_title(f"{self.key}\n{self.base_txt}" + (f"\n{self.extra}" if self.extra else ""), fontsize=9)

    def _draw_base(self, ax):
        ext = self.img["extent"]; z = self.base_z - self.ref0     # display heights are relative to ref0
        lo, hi = self.clim; z = min(max(z, lo), hi)             # keep the sheet inside the box
        return [ax.plot_surface(np.array([[0, ext[1]], [0, ext[1]]]), np.array([[0, 0], [ext[2], ext[2]]]),
                                np.full((2, 2), z), color=(0.55, 0.55, 0.55, 0.28), linewidth=0, shade=False,
                                zorder=5),
                *ax.plot([0, ext[1], ext[1], 0, 0], [0, 0, ext[2], ext[2], 0], [z] * 5,
                         color="red" if abs(self.base_z - self.ref0) > 1e-9 else "0.25", lw=1.2, ls="--", zorder=6)]

    # ------------------------------------------------------------------ view
    def _slider(self, lab):
        if lab == "height ×":
            self._set_aspect()
        else:
            self.ax.view_init(self.elev.get(), self.azim.get())
        self.cv.draw_idle(); self._info()

    # ------------------------------------------------------------------ baseline drag mode
    def _track_dir(self):
        """Unit direction (dx, dy) in mm along the worn track, or None.
        From the EDGES of the worn area (structure tensor of the mask): the edges run along the track,
        even when the image is shorter along the track than the track is wide."""
        if self.track is None or not self.track.any() or self.track.all():
            return None
        t = self.track; st = max(1, max(t.shape) // 400)
        m = nd.gaussian_filter(t[::st, ::st].astype(float), 2.0)
        gy, gx = np.gradient(m, self.img["py"] * st, self.img["px"] * st)
        J = np.array([[np.sum(gx * gx), np.sum(gx * gy)], [np.sum(gx * gy), np.sum(gy * gy)]])
        if not np.isfinite(J).all() or J.trace() <= 0:
            return None
        w, v = np.linalg.eigh(J)
        nrm = v[:, np.argmax(w)]                          # normal of the edges = across the track
        return np.array([-nrm[1], nrm[0]])

    def _azim_for(self, which):
        """None = azimuth looking along the track, "x" = across it; numbers pass through."""
        if which is not None and which != "x":
            return which
        d = self._track_dir()
        if d is None:
            return 0 if which is None else -90
        if which == "x":
            d = np.array([-d[1], d[0]])
        from mpl_toolkits.mplot3d import proj3d
        cx, cy = self.img["extent"][1] / 2, self.img["extent"][2] / 2
        best = None                                       # (y axis is inverted -> test both signs)
        for az in (np.degrees(np.arctan2(d[1], d[0])), np.degrees(np.arctan2(-d[1], d[0]))):
            self.ax.view_init(0, az); M = self.ax.get_proj()
            p0 = proj3d.proj_transform(cx, cy, 0, M); p1 = proj3d.proj_transform(cx + d[0], cy + d[1], 0, M)
            spread = abs(p1[0] - p0[0])                   # 0 = the direction points into the screen
            if best is None or spread < best[0]:
                best = (spread, az)
        az = best[1]
        a = np.array([d[1], -d[0]])                       # across the track
        u = np.array([1.0, 0.0]) if abs(a[0]) >= abs(a[1]) else np.array([0.0, 1.0])
        self.ax.view_init(0, az); M = self.ax.get_proj()
        p0 = proj3d.proj_transform(cx, cy, 0, M); p1 = proj3d.proj_transform(cx + u[0], cy + u[1], 0, M)
        if p1[0] < p0[0]:
            az += 180                                     # image x / y increases to the right
        az = (az + 180) % 360 - 180
        self.ax.view_init(self.elev.get(), self.azim.get())
        return round(float(az), 1)

    def _base_mode_changed(self):
        if self.base_mode.get():
            self._view_before = (self.elev.get(), self.azim.get())
            self.elev.set(0); self.azim.set(self._azim_for(None))
        elif self._view_before:
            self.elev.set(self._view_before[0]); self.azim.set(self._view_before[1])
        self.redraw()                                     # (applies the mode, aspect and view)

    def _apply_base_mode(self):
        """Drag mode: no mouse rotation, no perspective (straight baseline). Called after every redraw."""
        if self.base_mode.get() and self.on_base_drag is not None:
            self.ax.disable_mouse_rotation(); self.ax.set_proj_type("ortho")
            self.cv.get_tk_widget().configure(cursor="sb_v_double_arrow")
            d = self._track_dir()                          # hide the axis that is seen edge-on
            if d is not None:
                (self.ax.yaxis if abs(d[1]) >= abs(d[0]) else self.ax.xaxis).set_ticklabels([])
                self.ax.set_ylabel("") if abs(d[1]) >= abs(d[0]) else self.ax.set_xlabel("")
        else:
            self.ax.mouse_init(); self.ax.set_proj_type("ortho" if self._ball_on() else "persp")
            self.cv.get_tk_widget().configure(cursor="")

    def _px_per_um(self):
        """Screen pixels per µm of height in the current view (vertical), None if the view is top-down."""
        from mpl_toolkits.mplot3d import proj3d
        lo, hi = self.clim; M = self.ax.get_proj()
        cx, cy = self.img["extent"][1] / 2, self.img["extent"][2] / 2
        a = proj3d.proj_transform(cx, cy, lo, M); b = proj3d.proj_transform(cx, cy, hi, M)
        ya, yb = self.ax.transData.transform([(a[0], a[1]), (b[0], b[1])])[:, 1]
        return (yb - ya) / (hi - lo) if abs(yb - ya) > 5 else None

    def _press(self, ev):
        if self.base_mode.get() and self.on_base_drag is not None:
            if ev.inaxes is self.ax and ev.button == 1:
                k = self._px_per_um()
                if k:
                    self._bdrag = (ev.y, self.base_z, k)
            return
        if ev.inaxes is self.ax and ev.button in (1, 3) and self._prev is not None:
            self._full.set_visible(False); self._prev.set_visible(True)

    def _motion(self, ev):
        if self._bdrag is None or ev.y is None:
            return
        y0, b0, k = self._bdrag; lo, hi = self.clim
        off = round(min(max(b0 + (ev.y - y0) / k, lo + self.ref0), hi + self.ref0), 2)
        if abs(off - self.base_z) >= 0.005:
            self.set_base(off); self.on_base_drag(off, False)

    def _release(self, ev):
        if self._bdrag is not None:
            self._bdrag = None; self.on_base_drag(self.base_z, True); self.rebase(); return
        if self.base_mode.get() and self.on_base_drag is not None:
            return
        if self._prev is not None and self._prev.get_visible():
            self._prev.set_visible(False); self._full.set_visible(True)
        self.elev.set(round(float(self.ax.elev), 1)); self.azim.set(round(float(self.ax.azim), 1)); self._info()
        self.cv.draw_idle()

    def _info(self):
        self.info.set(f"elev {self.elev.get():.0f}°  azim {self.azim.get():.0f}°  height ×{self.exag.get():.1f}")

    def set_view(self, e, a):
        self.elev.set(e); self.azim.set(a); self.ax.view_init(e, a); self.cv.draw_idle(); self._info()

    def _ball_on(self):
        return self.sphere is not None and self.show_ball.get()

    def _limits(self):
        """Axis ranges x0, x1, y0, y1 (mm), z0, z1 (µm): image - or the complete ball."""
        ext = self.img["extent"]; lo, hi = self.clim
        x0, x1, y0, y1, z0, z1 = 0.0, ext[1], 0.0, ext[2], lo, hi
        if self._ball_on():
            X, Y, Z, _ = self.sphere
            x0, x1 = min(x0, X.min()), max(x1, X.max()); y0, y1 = min(y0, Y.min()), max(y1, Y.max())
            z0, z1 = min(z0, np.nanmin(Z)), max(z1, np.nanmax(Z))
        return x0, x1, y0, y1, z0, z1

    def _box(self):
        x0, x1, y0, y1, z0, z1 = self._limits(); W, H = x1 - x0, y1 - y0
        zr = (z1 - z0) * 1e-3                                       # µm -> mm
        return W, H, max(zr * self.exag.get() * self.zfac, (0.05 if self.zfac > 1 else 0.2) * max(W, H))

    def _set_aspect(self):
        W, H, Z = self._box()                                     # track: heights ×50, ball: true scale
        if self.base_mode.get() and self.on_base_drag is not None:
            self.ax.set_box_aspect((W, H, max(Z, 0.45 * max(W, H))))   # side view: taller
        else:
            self.ax.set_box_aspect((W, H, Z))

    def _surface(self, ax, n, sig_scale=1.0):
        """Shaded surface on an ~n-point grid; returns the Poly3DCollection."""
        h, s = _downsample(self.h, n)
        h = _smooth(h, SMOOTH[self.smooth.get()] * sig_scale)
        if sig_scale == 1.0:
            self._hs, self._hs_s = h, s                          # smoothed grid (outline / lines follow it)
        lo, hi = self.clim; hc = np.clip(np.nan_to_num(h, nan=lo), lo, hi)
        hz = np.where(np.isfinite(h), hc, np.nan) if self.sphere is not None else hc   # ball: no floor at NaN
        X, Y = np.meshgrid((np.arange(h.shape[1]) + 0.5) * s * self.img["px"],
                           (np.arange(h.shape[0]) + 0.5) * s * self.img["py"])
        cmap = colormaps[self.cmap.get()]
        if self.shade.get():
            ls = LightSource(azdeg=315, altdeg=40)
            dx = s * self.img["px"] * 1e3                         # µm per grid step
            fc = ls.shade(hc, cmap=cmap, vert_exag=max(0.5, 3.0 * self.exag.get()), dx=dx, dy=dx,
                          blend_mode="soft", vmin=lo, vmax=hi)
        else:
            fc = cmap((hc - lo) / max(hi - lo, 1e-9))
        return ax.plot_surface(X, Y, hz, facecolors=fc, rstride=1, cstride=1, linewidth=0,
                               antialiased=False, shade=False, zorder=1), s

    def redraw(self):
        self.fig.clear()
        ax = self.ax = self.fig.add_subplot(projection="3d", computed_zorder=False)  # draw order = zorder
        self._full, s = self._surface(ax, DETAIL[self.detail.get()])
        self._prev, _ = self._surface(ax, PREVIEW_N, sig_scale=PREVIEW_N / DETAIL[self.detail.get()])
        self._prev.set_visible(False)
        self._decorate(self.fig, ax, s)
        self._set_title()
        ax.set_proj_type("ortho" if self._ball_on() else "persp")   # ball: no perspective distortion
        self._set_aspect(); ax.view_init(self.elev.get(), self.azim.get()); self._info()
        self._apply_base_mode()
        self.cv.draw_idle()

    def _decorate(self, fig, ax, s, labels=None, colorbar=True):
        L = labels or {"cb": "height rel. to baseline (µm)" if self.track is not None and self.sphere is None else "height relative to baseline (µm)", "x": "x (mm)", "y": "y (mm)", "z": "z (µm)"}
        ext = self.img["extent"]; lo, hi = self.clim; H, W = self.h.shape
        self._base_art = self._draw_base(ax) if self.show_base.get() and self.sphere is None else []
        self.cb_track.state(["!disabled"] if self.track is not None else ["disabled"])
        self.cb_ball.state(["!disabled"] if self.sphere is not None else ["disabled"])
        if self._ball_on():                                     # complete ball, transparent
            X, Y, Z, (Xc, Yc, Zc) = self.sphere
            ax.plot_surface(X, Y, Z, color=(0.6, 0.6, 0.65, 0.10), linewidth=0, shade=False, zorder=7)
            ax.plot_wireframe(X, Y, Z, rstride=6, cstride=4, color=(0.3, 0.3, 0.35, 0.25), lw=0.5, zorder=8)
            ax.plot_surface(Xc, Yc, Zc, color=(1.0, 0.6, 0.0, 0.35), linewidth=0, shade=False, zorder=9)
        if self.track is not None and self.show_track.get():
            self._outline(ax, self.track, max(1, s), "white")
        hs, ss = self._hs, self._hs_s
        for ln in self.lines:                                   # line method: scan lines on the surface
            (x0, y0), (x1, y1) = ln[:2], ln[2:4]
            t = np.linspace(0, 1, 200); xs, ys = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            r = np.clip((ys / (ss * self.img["py"])).astype(int), 0, hs.shape[0] - 1)
            c = np.clip((xs / (ss * self.img["px"])).astype(int), 0, hs.shape[1] - 1)
            ax.plot(xs, ys, np.clip(np.nan_to_num(hs[r, c], nan=lo), lo, hi) + 0.02 * (hi - lo),
                    color="white", lw=1.5, zorder=10)
        m = cm.ScalarMappable(cmap=colormaps[self.cmap.get()]); m.set_clim(lo, hi)
        if colorbar:
            fig.colorbar(m, ax=ax, shrink=0.6, pad=0.1, label=L["cb"])
        ax.set_xlabel(L["x"]); ax.set_ylabel(L["y"]); ax.set_zlabel(L["z"])
        x0, x1, y0, y1, z0, z1 = self._limits()
        ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.set_zlim(z0, z1)
        if self.compact and colorbar:                           # small panel: fewer tick labels
            from matplotlib.ticker import MaxNLocator
            for a in (ax.xaxis, ax.yaxis, ax.zaxis):
                a.set_major_locator(MaxNLocator(4))

    MAX_CSV = 2_000_000                                     # points; larger maps are block-averaged

    def csv_path(self):
        """<sample>/wear_analysis/3d_csv/<sample>_<image>_3d.csv"""
        import clsm_core
        return clsm_core.analysis_dir(self.key.split("/")[0]) / "3d_csv" / f"{self.key.replace('/', '_')}_3d.csv"

    def save_csv(self, quiet=False):
        """Height map shown in 3D as a CSV (one row per pixel) for plotting elsewhere.
        Saved automatically (no dialog) under wear_analysis/3d_csv/ - overwrites the previous one."""
        from tkinter import messagebox
        from pathlib import Path
        f = self.csv_path(); f.parent.mkdir(parents=True, exist_ok=True)
        import pandas as pd
        H, W = self.h.shape
        s = max(1, int(np.ceil(np.sqrt(H * W / self.MAX_CSV))))     # block size (1 = full resolution)
        h, s = _downsample(self.h, int(np.ceil(max(H, W) / s))) if s > 1 else (self.h, 1)
        hh, ww = h.shape; c0 = 0.5 * (s - 1)                          # block centre (pixels)
        px, py = self.img["px"], self.img["py"]
        X, Y = np.meshgrid((np.arange(ww) * s + c0) * px, (np.arange(hh) * s + c0) * py)
        cols = {"x_mm": X, "y_mm": Y}
        area = self.track is not None and self.sphere is None
        if area:                                            # area method: fitted + baseline used for A
            cols["height_rel_fitted_um"] = h + self.ref0
            cols["height_rel_baseline_um"] = h + self.ref0 - self.base_z
        else:
            cols["height_um"] = h
        if self.track is not None:
            tr = self.track[:hh * s, :ww * s].reshape(hh, s, ww, s).mean(axis=(1, 3)) >= 0.5
            cols["worn"] = tr.astype(np.uint8)
        df = pd.DataFrame({k: np.ravel(v) for k, v in cols.items()})
        df["x_mm"] = df["x_mm"].round(5); df["y_mm"] = df["y_mm"].round(5)
        self.winfo_toplevel().config(cursor="watch"); self.update_idletasks()
        try:
            df.to_csv(f, index=False, float_format="%.4f", na_rep="")
            info = Path(f).with_name(Path(f).stem + "_info.txt")
            info.write_text(
                f"image: {self.key}\n{self.base_txt}\ngrid: {ww} x {hh} points, step {px*s*1e3:.3f} x {py*s*1e3:.3f} µm"
                + (f" (block mean of {s}x{s} pixels)" if s > 1 else " (full resolution)") + "\n"
                "columns:\n  x_mm, y_mm: position in the image (y down, as in the image)\n"
                + ("  height_rel_fitted_um: height above the plane fitted to the unworn areas\n"
                   f"  height_rel_baseline_um: height above the baseline used for A (fitted {self.base_z:+.2f} µm)\n"
                   if area else "  height_um: height relative to the reference shown in the 3D view\n")
                + ("  worn: 1 = inside the worn area\n" if "worn" in cols else "")
                + "  empty = missing pixel (no CLSM signal)\n"
                "python: df = pandas.read_csv(file); Z = df.pivot(index='y_mm', columns='x_mm', values=...)\n")
        finally:
            self.winfo_toplevel().config(cursor="")
        msg = f"3D CSV saved ({len(df):,} points): {f}"
        if hasattr(self.app, "set_status"):
            self.app.set_status(msg)
        if not quiet:
            messagebox.showinfo("Save CSV", f"Saved {len(df):,} points:\n{f}\n\n(column description: {info.name})",
                                parent=self.winfo_toplevel())
        return f

    def save_thesis(self):
        """Current view as thesis figure: text width, Myriad Pro 11 pt, no title (caption in Word)."""
        from tkinter import filedialog, messagebox
        import thesis_style as ts
        cfg_lang = "de" if str(getattr(self.app, "fig_lang", tk.StringVar(value="")).get()).startswith("Deutsch") else "en"
        f = filedialog.asksaveasfilename(parent=self.winfo_toplevel(), title="Save thesis figure (PNG + PDF + SVG)",
                                         initialfile=f"{self.key.replace('/', '_')}_3d", defaultextension=".png",
                                         filetypes=[("PNG + PDF + SVG", "*.png")])
        if not f:
            return
        Lg = ts.labels(cfg_lang)
        L = {"cb": "Height relative to baseline (µm)" if cfg_lang == "en" else "Höhe relativ zur Bezugsebene (µm)",
             "x": Lg["x"], "y": Lg["y"], "z": Lg["z"]}
        with ts.style():
            fig = Figure(figsize=ts.figsize(1.08, 100))    # cropped to ~ text width by the tight bbox
            ax = fig.add_subplot(projection="3d", computed_zorder=False)
            _, s = self._surface(ax, DETAIL["fine"])
            self._decorate(fig, ax, s, L, colorbar=False)     # z axis = height (colours repeat it)
            W, H, _ = self._box()
            ax.set_box_aspect(self._box(), zoom=0.8); ax.set_proj_type("ortho" if self._ball_on() else "persp")
            from matplotlib.ticker import MaxNLocator
            for a, n in ((ax.xaxis, 6), (ax.yaxis, 3 if H < 0.6 * W else 5), (ax.zaxis, 5 if self.zfac > 1 else 3)):
                a.set_major_locator(MaxNLocator(n))
            ax.view_init(self.elev.get(), self.azim.get())
            for a in (ax.xaxis, ax.yaxis, ax.zaxis):
                a.labelpad = 8
            fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
            paths = ts.save(fig, str(__import__("pathlib").Path(f).with_suffix("")), cfg_lang)
        self.redraw()                                          # (the thesis render replaced the smoothed grid)
        messagebox.showinfo("Thesis figure", "Saved:\n" + "\n".join(map(str, paths))
                            + ("" if ts.font_ok() else f"\n\n! Myriad Pro not installed - {ts.font_name()} used."),
                            parent=self.winfo_toplevel())

    def _outline(self, ax, mask, s, col):
        """Worn-area contour drawn on top of the surface."""
        m = mask[::s, ::s].astype(float)
        X, Y = np.meshgrid(np.arange(m.shape[1]) * s * self.img["px"], np.arange(m.shape[0]) * s * self.img["py"])
        segs = Figure().add_subplot().contour(X, Y, m, levels=[0.5]).allsegs[0]   # off-screen 2D contour
        lo, hi = self.clim; hs, ss = self._hs, self._hs_s
        for P in segs:
            if len(P) < 2:
                continue
            r = np.clip((P[:, 1] / (ss * self.img["py"])).astype(int), 0, hs.shape[0] - 1)
            c = np.clip((P[:, 0] / (ss * self.img["px"])).astype(int), 0, hs.shape[1] - 1)
            zc = np.clip(np.nan_to_num(hs[r, c], nan=lo), lo, hi) + 0.02 * (hi - lo)
            ax.plot(P[:, 0], P[:, 1], zc, color=col, lw=1.6, zorder=10)
