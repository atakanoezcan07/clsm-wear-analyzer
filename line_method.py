"""
Line method (2D profiles) for the CLSM wear app -- mixin used by CLSM_Wear_Analyzer.App.

Image panel:   click start + end = new scan line across the track, drag an end = move it,
               click a line = select it, right click / Esc = cancel, Delete = delete selected line.
Profile panel (2D graph, like CLSM_manual_wear.ipynb): click 2 points on the unworn surface, one left
               and one right of the track -> the surface line is the straight line through them
               (position and height).  Start: automatic line (levelled outer 15 %, on top).
               Mouse wheel = shift the line up/down (Shift fine, Ctrl coarse), Shift+click = jump to
               that height, right click = cancel the 1st point / reset to automatic.
Every part of the profile below the surface line, between the 2 points, counts as wear -> area A.
A of the image = mean over its complete lines; V = A·2πR, k = V / (F·s).

Selections:  <sample>/wear_analysis/selections.json
"""
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

import clsm_core as wta
from clsm_core import extract_profile, analyse, valid_surface, LINE_COL, SEL_COL, SUBSTRATE, WEAR, PROF_SPAN_UM


def line_entry(sample, key):
    e = wta.load_sel(sample).get(key, {}) if wta.folder(sample).exists() else {}
    lines = [list(map(float, l)) for l in e.get("lines", [])]
    surf = [sp if isinstance(sp, list) and all(isinstance(p, list) for p in sp) else []
            for sp in e.get("surface", [None] * len(lines))]
    surf += [[] for _ in range(len(lines) - len(surf))]
    return lines, surf[:len(lines)]


def lines_summary(img, lines, surf, band):
    """Per-line results + image mean. None if no line is complete."""
    per = []
    for i, (ln, sp) in enumerate(zip(lines, surf)):
        if not valid_surface(sp):
            continue
        pr = extract_profile(img, ln, band)
        r = analyse(*pr, sp) if pr else None
        if r:
            per.append(dict(line=i + 1, **{k: r[k] for k in ("A_mm2", "pileup_mm2", "width_mm", "max_depth_um")}))
    if not per:
        return None
    A = np.array([p["A_mm2"] for p in per])
    return dict(per_line=per, n_lines=len(per), A_mean_mm2=float(A.mean()),
                A_sd_mm2=float(A.std(ddof=1)) if len(A) > 1 else 0.0,
                width_mm=float(np.mean([p["width_mm"] for p in per])),
                max_depth_um=float(np.mean([p["max_depth_um"] for p in per])))


class LineMethod:
    # ---------------- state + widgets
    def init_line(self):
        self.lines, self.surf = [], []
        self.sel_idx = None; self.pending = None; self.ldrag = None
        self._prof_cache = {}; self.line_res = None
        self.spick = []          # 1st clicked surface point (raw s, z) while picking on the profile
        self.band = tk.IntVar(value=5)

    def build_line_controls(self, parent):
        f = ttk.LabelFrame(parent, text="Line method (2D profiles)", padding=4)
        r = ttk.Frame(f); r.pack(fill="x")
        ttk.Label(r, text="profile band width (px)").pack(side="left")
        sp = ttk.Spinbox(r, from_=1, to=51, increment=2, textvariable=self.band, width=5, command=self.on_band)
        sp.pack(side="left", padx=4); sp.bind("<Return>", lambda e: self.on_band())
        ttk.Label(f, justify="left", foreground="gray", wraplength=330, text=(
            "Image: click start + end = new line across the track. Drag an end = move, "
            "click a line = select, Esc = cancel, Del = delete.\n"
            "Profile (surface line): click 2 points on the unworn surface, left and right of the track. "
            "Wheel = shift up/down (Shift fine, Ctrl coarse), Shift+click = jump to height, "
            "right click = cancel point / reset.")).pack(anchor="w", pady=(4, 2))
        r = ttk.Frame(f); r.pack(fill="x", pady=(2, 0))
        ttk.Button(r, text="Delete line", command=self.delete_line).pack(side="left")
        ttk.Button(r, text="Reset surface", command=self.reset_surface).pack(side="left", padx=2)
        ttk.Button(r, text="Clear all lines", command=self.clear_lines).pack(side="left")
        return f

    def build_line_panel(self, parent):
        pw = ttk.PanedWindow(parent, orient="vertical")
        pf = ttk.Frame(pw); pw.add(pf, weight=3)
        self.fig_prof = Figure(figsize=(8, 4), layout="constrained"); self.ax_prof = self.fig_prof.add_subplot()
        self.cv_prof = FigureCanvasTkAgg(self.fig_prof, master=pf)
        self.tb_prof = NavigationToolbar2Tk(self.cv_prof, pf, pack_toolbar=False); self.tb_prof.update()
        self.tb_prof.pack(side="top", fill="x"); self.cv_prof.get_tk_widget().pack(fill="both", expand=True)
        self.cv_prof.mpl_connect("button_press_event", self.on_prof_press)
        self.cv_prof.mpl_connect("scroll_event", self.on_prof_scroll)
        tb = ttk.Frame(pw, padding=4); pw.add(tb, weight=1)
        cols = ("line", "A", "w", "d", "state")
        self.ltable = ttk.Treeview(tb, columns=cols, show="headings", height=6, selectmode="browse")
        for c, txt, wdt in zip(cols, ("line", "A (mm²)", "width (mm)", "d max (µm)", "surface"), (50, 110, 100, 100, 90)):
            self.ltable.heading(c, text=txt); self.ltable.column(c, width=wdt, anchor="center")
        self.ltable.pack(fill="both", expand=True)
        self.ltable.bind("<<TreeviewSelect>>", self.on_ltable_select)
        self.lsummary = ttk.Label(tb, text="", font=("Segoe UI", 10, "bold")); self.lsummary.pack(anchor="w", pady=4)
        return pw

    # ---------------- load / save
    def load_lines(self, key):
        self.lines, self.surf = line_entry(key.split("/")[0], key)
        self._prof_cache = {}; self.pending = None; self.ldrag = None; self.spick = []
        self.sel_idx = 0 if self.lines else None
        if any([self._auto_surface(i) for i in range(len(self.lines))]):
            self.save_lines()

    def save_lines(self):
        if self.key:
            wta.save_entry(self.key, self.lines, self.surf)

    def after_line_change(self, save=True):
        if save:
            self.save_lines(); self._fill_images()
        self.update_ltable(); self.update_results()

    # ---------------- image panel
    def draw_line_overlay(self, ax):
        for i, (x0, y0, x1, y1) in enumerate(self.lines):
            c = SEL_COL if i == self.sel_idx else LINE_COL
            lw = 2.2 if i == self.sel_idx else 1.4
            self._art += ax.plot([x0, x1], [y0, y1], "-", color=c, lw=lw)
            self._art += ax.plot([x0, x1], [y0, y1], "o", color=c, ms=5, mfc="white")
            self._art.append(ax.text(x0, y0, f" {i+1}", color=c, weight="bold", fontsize=11, ha="right", va="bottom"))
        if self.pending:
            self._art += ax.plot(*self.pending, "+", color="yellow", ms=14, mew=2)

    def _hit_endpoint(self, ev):
        for i, (x0, y0, x1, y1) in enumerate(self.lines):
            for j, (x, y) in enumerate(((x0, y0), (x1, y1))):
                dx, dy = self.ax_img.transData.transform((x, y)) - (ev.x, ev.y)
                if np.hypot(dx, dy) < 9:
                    return i, j
        return None

    def _hit_line(self, ev):
        p = np.array([ev.x, ev.y])
        for i, (x0, y0, x1, y1) in enumerate(self.lines):
            a, b = self.ax_img.transData.transform((x0, y0)), self.ax_img.transData.transform((x1, y1))
            ab = b - a; t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
            if np.hypot(*(a + t * ab - p)) < 6:
                return i
        return None

    def line_press(self, ev):
        if ev.button == 3:
            self.cancel_pending(); return
        if ev.button != 1:
            return
        hit = self._hit_endpoint(ev)
        if hit and self.pending is None:
            self.ldrag = hit; self.select_line(hit[0]); return
        hl = self._hit_line(ev)
        if hl is not None and self.pending is None:
            self.select_line(hl); return
        if self.pending is None:
            self.pending = (float(ev.xdata), float(ev.ydata)); self.draw_overlay()
            self.set_status("Click the END point of the line (right click / Esc = cancel).")
        else:
            self.lines.append([self.pending[0], self.pending[1], float(ev.xdata), float(ev.ydata)])
            self.surf.append([]); self.pending = None; self.spick = []
            self.sel_idx = len(self.lines) - 1
            self._auto_surface(self.sel_idx)
            self.draw_overlay(); self.update_profile(); self.after_line_change()
            self.set_status(f"Line {self.sel_idx+1}: click 2 points on the unworn surface in the profile "
                            "(left and right of the track).")

    def line_motion(self, ev):
        if self.ldrag is None:
            return False
        i, j = self.ldrag; ext = self.img["extent"]
        x = float(np.clip(ev.xdata, 0, ext[1])); y = float(np.clip(ev.ydata, 0, ext[2]))
        self.lines[i][2 * j:2 * j + 2] = [x, y]
        self.draw_overlay(); self.update_profile(keep_view=True)
        return True

    def line_release(self, ev):
        if self.ldrag is None:
            return False
        self._auto_surface(self.ldrag[0], force=True)     # profile changed -> new tilt, line back on top
        self.ldrag = None; self.spick = []
        self.update_profile(); self.after_line_change()
        return True

    def cancel_pending(self):
        if self.pending:
            self.pending = None; self.draw_overlay(); self.set_status("Line cancelled.")

    def select_line(self, i):
        if i == self.sel_idx:
            return
        self.sel_idx = i; self.spick = []; self.draw_overlay(); self.update_profile()
        if self.ltable.exists(str(i)) and self.ltable.selection() != (str(i),):
            self.ltable.selection_set(str(i))

    # ---------------- profile panel
    def profile(self, i):
        k = (tuple(self.lines[i]), int(self.band.get()))
        if k not in self._prof_cache:
            if len(self._prof_cache) > 50:
                self._prof_cache.clear()
            self._prof_cache[k] = extract_profile(self.img, self.lines[i], int(self.band.get()))
        return self._prof_cache[k]

    @staticmethod
    def _edge_trend(s, prof, frac=0.15):
        ok = np.isfinite(prof); sv, zv = s[ok], prof[ok]
        n = max(3, int(frac * len(sv)))
        if len(sv) < 2 * n:
            return float(sv[0]), float(np.median(zv)), 0.0
        sl, zl = np.median(sv[:n]), np.median(zv[:n])
        sr, zr = np.median(sv[-n:]), np.median(zv[-n:])
        return float(sl), float(zl), float((zr - zl) / (sr - sl)) if sr > sl else 0.0

    @staticmethod
    def _slope(pts):
        (s1, z1), (s2, z2) = sorted(pts)
        return (z2 - z1) / (s2 - s1) if s2 != s1 else 0.0

    def _auto_surface(self, i, force=False):
        if valid_surface(self.surf[i]) and not force:
            return False
        res = self.profile(i)
        if res is None:
            return False
        s, prof = res; ok = np.isfinite(prof)
        if ok.sum() < 2:
            return False
        sref, zref, k = self._edge_trend(s, prof)
        top = float(np.nanmax(prof - k * (s - sref)))
        sa, sb = float(s[ok].min()), float(s[ok].max())
        self.surf[i] = [[sa, top + k * (sa - sref)], [sb, top + k * (sb - sref)]]
        return True

    def update_profile(self, keep_view=False):
        ax = self.ax_prof
        lims = (ax.get_xlim(), ax.get_ylim()) if keep_view else None
        ax.clear()
        i = self.sel_idx
        if self.img is None or i is None or i >= len(self.lines):
            ax.text(0.5, 0.5, "Draw a line across the track on the image\n(2 clicks: start, end)",
                    ha="center", va="center", transform=ax.transAxes, color="0.5")
            ax.set_xticks([]); ax.set_yticks([]); self.cv_prof.draw_idle(); return
        res = self.profile(i)
        if res is None:
            self.cv_prof.draw_idle(); return
        self._auto_surface(i)
        pts = self.surf[i]; s, prof = res; ok = np.isfinite(prof)
        have = valid_surface(pts)
        s1, z1 = sorted(pts)[0] if have else (s[0], np.nan)
        k = self._slope(pts) if have else 0.0
        lev = prof - k * (s - s1)
        lo, hi = np.nanmin(lev), np.nanmax(lev)
        top = (max(hi, z1) if have else hi) + 1.0
        bottom = top - max(PROF_SPAN_UM, top - lo + 2.0)
        ax.fill_between(s, bottom, np.where(ok, lev, bottom), color=SUBSTRATE, lw=0)
        title = f"line {i+1}"
        if have:
            r = analyse(s, prof, pts)
            if r is not None:
                ax.fill_between(s, lev, z1, where=r["inside"] & (r["dz"] < 0), color=WEAR, lw=0, interpolate=True)
                ax.axhline(z1, color="red", lw=1.2)
                (sa, _), (sb, _) = sorted(pts)
                for sx in (sa, sb):
                    ax.axvline(sx, color="red", lw=0.8, ls=":")
                ax.plot([sa, sb], [z1, z1], "o", color="red", ms=7, mfc="white", mew=1.5)
                title = (f"line {i+1}:  A = {r['A_mm2']:.4f} mm²   w = {r['width_mm']:.3f} mm   "
                         f"d$_{{max}}$ = {r['max_depth_um']:.2f} µm")
        if self.spick:
            sp, zp = self.spick[0]
            ax.plot([sp], [zp - k * (sp - s1)], "+", color="#0070FF", ms=16, mew=2.5)
            ax.axvline(sp, color="#0070FF", lw=0.8, ls=":")
            title = f"line {i+1}:  click the 2nd point on the unworn surface (right click = cancel)"
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("distance along line (mm)"); ax.set_ylabel("height, levelled (µm)")
        if lims:
            ax.set_xlim(lims[0]); ax.set_ylim(lims[1])
        else:
            ax.set_xlim(s[ok].min(), s[ok].max()); ax.set_ylim(bottom, top)
        self.cv_prof.draw_idle()

    def _set_height(self, i, z):
        pts = sorted(self.surf[i]); s1 = pts[0][0]; k = self._slope(pts)
        self.surf[i] = [[p[0], z + k * (p[0] - s1)] for p in pts]

    def _raw_z(self, i, s, y):
        # displayed profile is levelled with the current surface slope -> back to raw height
        pts = self.surf[i]
        if not valid_surface(pts):
            return y
        s1 = sorted(pts)[0][0]
        return y + self._slope(pts) * (s - s1)

    def on_prof_press(self, ev):
        if self.sel_idx is None or ev.inaxes is not self.ax_prof or self.tb_prof.mode or ev.xdata is None:
            return
        i = self.sel_idx
        if ev.button == 3:
            if self.spick:
                self.spick = []; self.update_profile(keep_view=True)
                self.set_status("Surface point cancelled.")
            else:
                self.reset_surface()
            return
        if ev.button != 1:
            return
        if "shift" in (ev.key or "") and valid_surface(self.surf[i]):      # jump height, keep tilt
            self._set_height(i, float(ev.ydata))
            self.update_profile(keep_view=True); self.after_line_change(); return
        p = [float(ev.xdata), float(self._raw_z(i, ev.xdata, ev.ydata))]
        if not self.spick:
            self.spick = [p]; self.update_profile(keep_view=True)
            self.set_status(f"Line {i+1}: click the 2nd point on the unworn surface (other side of the track).")
            return
        res = self.profile(i)
        if res is not None and abs(p[0] - self.spick[0][0]) < 0.01 * (np.nanmax(res[0]) - np.nanmin(res[0])):
            self.set_status("2nd point too close to the 1st one - click on the other side of the track.")
            return
        self.surf[i] = sorted([self.spick[0], p]); self.spick = []
        self.update_profile(keep_view=True); self.after_line_change()
        self.set_status(f"Line {i+1}: surface line set. Click 2 new points to redo, wheel = fine shift.")

    def on_prof_scroll(self, ev):
        if self.sel_idx is None or ev.inaxes is not self.ax_prof:
            return
        pts = self.surf[self.sel_idx]
        res = self.profile(self.sel_idx)
        if not valid_surface(pts) or res is None:
            return
        s, prof = res; p0 = sorted(pts)[0]
        lev = prof - self._slope(pts) * (s - p0[0])
        rng = float(np.nanmax(lev) - np.nanmin(lev)) or 1.0
        key = ev.key or ""
        step = rng * (0.002 if "shift" in key else 0.05 if "control" in key or "ctrl" in key else 0.01)
        self._set_height(self.sel_idx, p0[1] + (step if ev.button == "up" else -step))
        self.update_profile(keep_view=True); self.after_line_change(save=False)
        if getattr(self, "_save_job", None):
            self.after_cancel(self._save_job)
        self._save_job = self.after(300, self.save_lines)

    # ---------------- table / result
    def update_ltable(self):
        self.ltable.delete(*self.ltable.get_children())
        self.line_res = lines_summary(self.img, self.lines, self.surf, int(self.band.get())) if self.img is not None else None
        done = {p["line"]: p for p in (self.line_res or {}).get("per_line", [])}
        for i in range(len(self.lines)):
            r = done.get(i + 1)
            row = ((i + 1, f"{r['A_mm2']:.5f}", f"{r['width_mm']:.3f}", f"{r['max_depth_um']:.2f}", "✓") if r
                   else (i + 1, "", "", "", "—"))
            self.ltable.insert("", "end", iid=str(i), values=row)
        if self.sel_idx is not None and self.ltable.exists(str(self.sel_idx)):
            self.ltable.selection_set(str(self.sel_idx))
        lr = self.line_res
        self.lsummary.config(text=(f"n = {lr['n_lines']} lines    A = {lr['A_mean_mm2']:.5f} ± {lr['A_sd_mm2']:.5f} mm²    "
                                   f"w = {lr['width_mm']:.3f} mm    d max = {lr['max_depth_um']:.2f} µm") if lr
                             else ("" if not self.lines else "no complete line yet"))

    def on_ltable_select(self, _=None):
        s = self.ltable.selection()
        if s:
            self.select_line(int(s[0]))

    def delete_line(self):
        if self.sel_idx is None or not self.lines:
            return
        self.lines.pop(self.sel_idx); self.surf.pop(self.sel_idx); self.spick = []
        self.sel_idx = min(self.sel_idx, len(self.lines) - 1) if self.lines else None
        self.draw_overlay(); self.update_profile(); self.after_line_change()

    def reset_surface(self):
        if self.sel_idx is not None:
            self.spick = []
            self._auto_surface(self.sel_idx, force=True)
            self.update_profile(keep_view=True); self.after_line_change()

    def clear_lines(self):
        if self.lines and messagebox.askyesno("Clear", f"Delete all {len(self.lines)} lines of {self.key}?"):
            self.lines, self.surf, self.sel_idx = [], [], None; self.spick = []
            self.draw_overlay(); self.update_profile(); self.after_line_change()

    def on_band(self):
        try:
            int(self.band.get())
        except (tk.TclError, ValueError):
            return
        self._prof_cache = {}
        self.update_profile(); self.after_line_change(save=False)
