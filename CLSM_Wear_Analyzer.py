"""
CLSM Wear Analyzer  -  wear track analysis of Keyence .vk4 CLSM images (MFT5000 rotating ball-on-disk)

Start:  python CLSM_Wear_Analyzer.py      (packaged: "CLSM Wear Analyzer.app" / ".exe", see build_mac.sh,
                                          build_windows.bat)
Left panel, step by step:
  1 Image            "Open files…" = select your .vk4 file(s) yourself, from any folder, several
                     at once (the list is remembered; "Remove image" / "Clear list" never delete
                     files).  Files of one folder form one "sample" (test parameters + mean);
                     results are saved next to the files in <folder>/wear_analysis/ - or in a
                     folder you choose (Settings / export → Save folder): <folder>/<sample>/wear_analysis/
                     method per image:  Line (2D profiles)  or  Area (3D volume)
  2 Test parameters  load F, track radius R, sliding velocity v, duration t - each with a unit
                     (or the sliding distance s directly).  s = v·t,  rpm: v = 2πR·n/60
  3 Measure
       Line:  image: click start + end = line across the track (drag end = move, Del = delete)
              profile: mouse wheel moves the surface line onto the unworn surface
              (Shift fine, Ctrl coarse), click = jump, right click = reset.  A = mean of the lines.
       Area:  draw the two track edges as arcs - Edge 1 first, then the app switches to Edge 2.
              Arc = 3 clicks: start, a point ON the edge, end (ends near the border snap onto it).
              The arcs split the image into 3 areas:  unworn 1 | worn track | unworn 2.
              The two unworn areas (minus a gap next to the arcs, Settings) are the reference
              surface; the worn area is measured.  Concentric arcs = common disk centre, fixed R
              per arc possible.  Method details: wear_volume_3d.py, track_edges.py
  4 Specific wear rate   V = A·2πR,  k = V / (F·s)   for the image, and "Sample mean" over all
                     measured images of the sample (line and area images together)
"Settings / export": reference surface, thresholds, export figures + CSV to <sample>/wear_analysis/volume_3d/

Saved per sample in <sample>/wear_analysis/:  selections.json (lines), volume_3d_selections.json
(area), methods.json, test_params.json.   Errors of the packaged app: ~/CLSM_Wear_Analyzer.log
"""
import os
import sys
from pathlib import Path

LOG = Path.home() / "CLSM_Wear_Analyzer.log"
if getattr(sys, "frozen", False):
    # packaged app: no console -> log to a file
    sys.stdout = sys.stderr = open(LOG, "a", buffering=1, encoding="utf-8")
    # PyInstaller points matplotlib at a new temp folder on every start -> the font cache would be
    # rebuilt each time (slow, and its timer thread can crash Tk). Use a permanent folder.
    _mpl = Path.home() / ".clsm_wear_analyzer_mpl"; _mpl.mkdir(exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(_mpl)
import matplotlib.font_manager  # noqa: F401,E402  build/load the font cache BEFORE any Tk window exists

import json
import traceback

import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from tkinter import filedialog

import clsm_core as wta
from clsm_core import load_image, out_dir, save_profile_fig, save_track_image, extract_profile, analyse
from line_method import LineMethod, line_entry, lines_summary
import wear_volume_3d as v3
import track_edges as te_
import thesis_style as ts
import thesis_figs as tf
import ball_scar as bs
import ball_3d as b3

EDGE_COL = {"e1": "orange", "e2": "magenta"}

DEFAULT_R_TRACK_MM = 3.0


APP_NAME = "CLSM Wear Analyzer"
CONFIG = Path.home() / ".clsm_wear_analyzer.json"
METHOD_TXT = {"line": "Line (2D)", "area": "Area (3D)", "ball": "Ball scar"}


def load_config():
    try:
        return json.loads(CONFIG.read_text())
    except Exception:
        return {}


def save_config(**kw):
    c = load_config(); c.update(kw)
    try:
        wta.write_json(CONFIG, c, backup=False)
    except OSError:
        pass


def opened_files():
    """The .vk4 files the user opened (remembered between launches; missing files are dropped)."""
    return [f for f in load_config().get("files", []) if Path(f).is_file()]


def group_files(files):
    """Group the files by their folder -> ({group name: folder}, {group name: [keys]}).
    Group name = folder name ("1.3"); two different folders with the same name get " (2)", ...
    key = "<group>/<file name without .vk4>" - the same keys as before, so old results still load."""
    folders, groups, by_dir = {}, {}, {}
    for f in sorted(map(Path, files), key=lambda p: (p.parent.name, str(p.parent), p.name)):
        d = f.parent
        if d not in by_dir:
            name, i = d.name or str(d), 2
            while name in folders:
                name = f"{d.name} ({i})"; i += 1
            by_dir[d] = name; folders[name] = d; groups[name] = []
        groups[by_dir[d]].append(f"{by_dir[d]}/{f.stem}")
    return folders, groups


def methods_file(sample):
    return wta.analysis_dir(sample) / "methods.json"


def load_methods(sample):
    return _read(methods_file(sample))


def save_method(key, m):
    sample = key.split("/")[0]; d = load_methods(sample); d[key] = m
    wta.write_json(methods_file(sample), d)


def image_method(key, chosen, area_sel, line_sel):
    """Method of an image: the one chosen for it, else the one that has data (area first)."""
    if key in chosen:
        return chosen[key]
    if ball_done(area_sel.get(key)):
        return "ball"
    if area_done(area_sel.get(key)):
        return "area"
    return "line" if line_sel.get(key, {}).get("lines") else None


def area_done(entry):
    """Area method usable: both track edges (arcs) drawn - or old reference rectangles."""
    entry = entry or {}
    return te_.complete(entry.get("track_edges")) or bool(entry.get("ref_areas"))


def ball_done(entry):
    """Ball method usable: enough points on the scar edge for the circle / ellipse."""
    b = (entry or {}).get("ball") or {}
    return len(b.get("pts") or []) >= bs.NEED.get(b.get("tool", "circle"), 3)


def sel3_file(sample):
    return wta.analysis_dir(sample) / "volume_3d_selections.json"


def params_file(sample):
    return wta.analysis_dir(sample) / "test_params.json"


def _read(f):
    """JSON file -> dict; a damaged file is restored from its .bak (see clsm_core.read_json)."""
    return wta.read_json(f)


def load_sel3(sample):
    return _read(sel3_file(sample))


def save_sel3(key, entry):
    sample = key.split("/")[0]
    sel = load_sel3(sample)
    if (entry.get("ref_areas") or entry.get("track_poly") or te_.has_any(entry.get("track_edges"))
            or (entry.get("ball") or {}).get("pts")):
        sel[key] = entry
    else:
        sel.pop(key, None)
    wta.write_json(sel3_file(sample), sel)


# unit -> factor to the base unit (F: N, R: mm, v: m/s, t: s, s: m)
UNITS = {
    "F": {"N": 1.0, "mN": 1e-3, "kN": 1e3, "kgf": 9.80665, "gf": 9.80665e-3, "lbf": 4.448222},
    "R": {"mm": 1.0, "µm": 1e-3, "cm": 10.0, "m": 1e3},
    "v": {"m/s": 1.0, "mm/s": 1e-3, "cm/s": 1e-2, "m/min": 1 / 60, "rpm": None},   # rpm: v = 2πR·n/60
    "t": {"s": 1.0, "min": 60.0, "h": 3600.0},
    "s": {"m": 1.0, "mm": 1e-3, "km": 1e3},
}
UNITS["D"] = dict(UNITS["R"])                   # ball diameter (ball method)
PARAM_ROWS = [("F", "Normal load  F"), ("R", "Track radius  R"), ("v", "Sliding velocity  v"),
              ("t", "Test duration  t"), ("s", "or: sliding distance  s"), ("D", "Ball diameter  D")]
K_UNITS = {"mm³/(N·m)": 1.0, "m³/(N·m)": 1e-9}


def load_params(sample):
    """Raw field values + units of the sample: {name: [value_text, unit]}."""
    d = _read(params_file(sample))
    f = {"F": ["", "N"], "R": [f"{DEFAULT_R_TRACK_MM:g}", "mm"], "v": ["", "m/s"], "t": ["", "s"], "s": ["", "m"],
         "D": ["3", "mm"]}
    if isinstance(d.get("fields"), dict):
        for k, v in d["fields"].items():
            if k in f and isinstance(v, (list, tuple)) and len(v) == 2 and v[1] in UNITS[k]:
                f[k] = [str(v[0]), v[1]]
        return f
    # old format (F_N / R_track_mm / s_m / laps)
    if d.get("F_N"):
        f["F"] = [f"{d['F_N']:g}", "N"]
    if d.get("R_track_mm"):
        f["R"] = [f"{d['R_track_mm']:g}", "mm"]
    s = d.get("s_m") or (2 * np.pi * d["R_track_mm"] * 1e-3 * d["laps"] if d.get("laps") and d.get("R_track_mm") else None)
    if s:
        f["s"] = [f"{s:g}", "m"]
    return f


def convert_params(fields):
    """Field texts + units -> SI values used by the analysis (R in mm)."""
    def num(k):
        try:
            return float(fields[k][0].replace(",", "."))
        except (ValueError, AttributeError):
            return None
    fac = lambda k: UNITS[k][fields[k][1]]
    F, R, v, t, s = (num(k) for k in ("F", "R", "v", "t", "s"))
    D = num("D") if "D" in fields else None
    out = {"F_N": F * fac("F") if F else None, "R_track_mm": R * fac("R") if R else None,
           "D_ball_mm": D * fac("D") if D else None,
           "v_ms": None, "t_s": t * fac("t") if t else None, "s_m": None, "s_src": None}
    if v:
        if fields["v"][1] == "rpm":
            out["v_ms"] = 2 * np.pi * out["R_track_mm"] * 1e-3 * v / 60 if out["R_track_mm"] else None
        else:
            out["v_ms"] = v * fac("v")
    if s:
        out["s_m"], out["s_src"] = s * fac("s"), "entered"
    elif out["v_ms"] and out["t_s"]:
        out["s_m"], out["s_src"] = out["v_ms"] * out["t_s"], "v·t"
    return out


def sliding_distance(p):
    return p.get("s_m")


class App(LineMethod, tk.Tk):
    def __init__(self):
        super().__init__()
        sr = load_config().get("save_root")
        wta.SAVE_ROOT = Path(sr) if sr else None            # chosen save folder (Settings), None = next to images
        # Garbage collection only from the Tk event loop: an automatic GC run in the middle of a
        # matplotlib/Tk redraw can delete Tk images at a bad moment and crash Python (GIL error)
        import gc
        gc.disable()
        def _gc():
            gc.collect(); self.after(2000, _gc)
        self.after(2000, _gc)
        self.title(APP_NAME)
        self.geometry("1600x950")
        try:
            self.state("zoomed")
        except tk.TclError:
            pass
        self.key = None; self.img = None; self.rects = []; self.poly = []; self.res = None
        self.edges = te_.empty_edges(); self.edrag = None; self.sel_seg = None
        self.active_edge = tk.StringVar(value="e1")
        self.concentric = tk.BooleanVar(value=True); self.r_fix = tk.StringVar()
        self.edge_info = tk.StringVar(); self.edge_step = tk.StringVar(); self.gap = tk.StringVar(value="0.05")
        self.ref_band = tk.StringVar(value="0.3")              # reference band: gap .. band mm from each edge
        self.base_off = tk.StringVar(value="0.00"); self._base_job = None
        self.base_ok = False; self._base_sig = None     # A, V, k only after "Baseline OK" (area method)
        self.base_zoom = tk.BooleanVar(value=True)
        self.fig_lang = tk.StringVar(value=load_config().get("fig_lang", "English"))
        self._caps = []
        self.ball_tool = tk.StringVar(value="circle"); self.ball_pts = []; self.ball_drag = None
        self._art = []; self._rubber = None
        self.ball_res = None; self.k_from = tk.StringVar(value="d"); self.ball_info = tk.StringVar()
        self.ball_vmax = tk.StringVar(value=str(load_config().get("ball_vmax", "")))   # 3D colour scale top (µm)
        self._cjob = None                                  # delayed recalculation (ball clicks)
        self._bg = None; self._bg_again = False            # ball calculation running in the background
        self.init_line(); self.method = tk.StringVar(value="area"); self.data_txt = tk.StringVar()
        self.drag0 = None; self._rubber = None
        self._img_cache = {}; self.img_map = {}; self.samples = {}
        self.order = tk.StringVar(value="plane")
        self.thr_hi = tk.StringVar(value="auto"); self.thr_lo = tk.StringVar(value="auto")
        self.pv = {k: (tk.StringVar(), tk.StringVar(value=next(iter(UNITS[k])))) for k in UNITS}
        self.sample_var = tk.StringVar(); self.image_var = tk.StringVar()
        self.s_info = tk.StringVar(); self.k_var = tk.StringVar(value="–"); self.k_unit = tk.StringVar(value="mm³/(N·m)")
        self.res_info = tk.StringVar(); self.samp_info = tk.StringVar(); self.samp_res = None
        self.status = tk.StringVar(); self.dirty = False; self.save_txt = tk.StringVar()
        self.files = opened_files()
        self._build()
        self.on_method(save=False); self.refresh_list()
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        if self.files:
            last = load_config().get("last_key")
            keys = [k for ks in self.samples.values() for k in ks]
            self.after(200, lambda: self.load_key(last if last in keys else keys[0]))   # show an image at once
        else:
            self.set_status("Step 1: click 'Open files…' and select your .vk4 file(s) (several at once is fine).")

    # ---------------- layout
    def _build(self):
        ttk.Label(self, textvariable=self.status, relief="sunken", anchor="w", padding=3).pack(fill="x", side="bottom")
        # left control column: fixed natural width, scrollable (scrollbar or mouse wheel over it)
        lw = ttk.Frame(self); lw.pack(side="left", fill="y")
        bg = ttk.Style().lookup("TFrame", "background") or None
        cv = self._lcv = tk.Canvas(lw, highlightthickness=0, borderwidth=0, **({"background": bg} if bg else {}))
        lsb = ttk.Scrollbar(lw, orient="vertical", command=cv.yview); cv.configure(yscrollcommand=lsb.set)
        lsb.pack(side="right", fill="y"); cv.pack(side="left", fill="y")
        left = ttk.Frame(cv, padding=6); cv.create_window((0, 0), window=left, anchor="nw")
        left.bind("<Configure>", lambda e: cv.configure(scrollregion=cv.bbox("all"), width=left.winfo_reqwidth()))

        def _wheel(e):
            w = self.winfo_containing(e.x_root, e.y_root)       # only when the pointer is over the left panel
            if w is None or not str(w).startswith(str(lw)) or cv.yview() == (0.0, 1.0):
                return
            cv.yview_scroll(-int(e.delta / 120) if abs(e.delta) >= 120 else -int(e.delta), "units")
            return "break"
        self.bind_all("<MouseWheel>", _wheel, add="+")
        ttk.Separator(self, orient="vertical").pack(side="left", fill="y")
        pw = ttk.PanedWindow(self, orient="horizontal"); pw.pack(side="left", fill="both", expand=True)
        B = ("Segoe UI", 10, "bold")
        # step 1: image
        g = ttk.LabelFrame(left, text="1  Image", padding=4); g.pack(fill="x")
        r = ttk.Frame(g); r.grid(row=5, column=0, columnspan=3, sticky="ew", pady=(3, 0))
        ttk.Button(r, text="Open files…", command=self.open_files).pack(side="left")
        ttk.Button(r, text="Remove image", command=self.remove_image).pack(side="left", padx=2)
        ttk.Button(r, text="Clear list", command=self.clear_files).pack(side="left")
        ttk.Label(r, textvariable=self.data_txt, foreground="gray").pack(side="left", padx=6)
        r = ttk.Frame(g); r.grid(row=6, column=0, columnspan=3, sticky="ew", pady=(4, 0))
        ttk.Button(r, text="💾 Save measurement", command=self.save_now).pack(side="left")
        self.lbl_save = ttk.Label(r, textvariable=self.save_txt, foreground="gray"); self.lbl_save.pack(side="left", padx=6)
        ttk.Button(r, text="3D view (rotate) …", command=self.open_3d).pack(side="right")
        ttk.Label(g, text="sample").grid(row=0, column=0, sticky="w")   # = folder of the opened files
        self.cb_sample = ttk.Combobox(g, textvariable=self.sample_var, state="readonly", width=22)
        self.cb_sample.grid(row=0, column=1, sticky="ew", padx=2, pady=1)
        self.cb_sample.bind("<<ComboboxSelected>>", self.on_sample)
        ttk.Button(g, text="↻", width=3, command=self.refresh_list).grid(row=0, column=2)
        ttk.Label(g, text="image").grid(row=1, column=0, sticky="w")
        self.cb_image = ttk.Combobox(g, textvariable=self.image_var, state="readonly", width=22)
        self.cb_image.grid(row=1, column=1, columnspan=2, sticky="ew", padx=2, pady=1)
        self.cb_image.bind("<<ComboboxSelected>>", self.on_image)
        ttk.Label(g, text="method").grid(row=3, column=0, sticky="w")
        r = ttk.Frame(g); r.grid(row=3, column=1, columnspan=2, sticky="w")
        for m in ("line", "area", "ball"):
            ttk.Radiobutton(r, text=METHOD_TXT[m], value=m, variable=self.method,
                            command=self.on_method).pack(side="left", padx=(2, 6))
        g.columnconfigure(1, weight=1)

        rs = ttk.LabelFrame(left, text="4  Specific wear rate  k = V / (F·s)", padding=4)
        rs.pack(side="bottom", fill="x", pady=(8, 0))
        nb = ttk.Notebook(left); nb.pack(fill="both", expand=True, pady=(8, 0)); self.nb = nb
        tab_test = ttk.Frame(nb, padding=4); nb.add(tab_test, text="2  Test parameters")
        tab_meas = ttk.Frame(nb, padding=4); nb.add(tab_meas, text="3  Measure")
        self.line_ctrl = self.build_line_controls(tab_meas)
        tab_draw = self.area_ctrl = ttk.Frame(tab_meas)
        self.ball_ctrl = self.build_ball_controls(tab_meas)
        tab_samp = ttk.Frame(nb, padding=4); nb.add(tab_samp, text="Settings / export")

        # step 2: test parameters with units
        tp = ttk.LabelFrame(tab_test, text="Test parameters (this sample)", padding=4); tp.pack(fill="x")
        for i, (k, txt) in enumerate(PARAM_ROWS):
            ttk.Label(tp, text=txt).grid(row=i, column=0, sticky="w", pady=2)
            e = ttk.Entry(tp, textvariable=self.pv[k][0], width=9); e.grid(row=i, column=1, padx=3)
            e.bind("<Return>", self.on_params); e.bind("<FocusOut>", self.on_params)
            cb = ttk.Combobox(tp, textvariable=self.pv[k][1], values=list(UNITS[k]), state="readonly", width=7)
            cb.grid(row=i, column=2); cb.bind("<<ComboboxSelected>>", self.on_params)
        ttk.Label(tp, text="s = v·t if s is empty   (rpm: v = 2πR·n/60)", foreground="gray").grid(
            row=len(PARAM_ROWS), column=0, columnspan=3, sticky="w", pady=(4, 0))
        ttk.Label(tp, textvariable=self.s_info, font=("Consolas", 9), justify="left").grid(
            row=len(PARAM_ROWS) + 1, column=0, columnspan=3, sticky="w")

        # step 3: track = 2 arcs -> 3 areas (unworn 1 | worn | unworn 2)
        eg = ttk.LabelFrame(tab_draw, text="Area method: draw the 2 track edges (arcs)", padding=4)
        eg.pack(fill="x")
        ttk.Label(eg, textvariable=self.edge_step, foreground="#1f7ae0", wraplength=330, justify="left",
                  font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 4))
        ttk.Label(eg, justify="left", foreground="gray", wraplength=330, text=(
            "Arc = 3 clicks: start, a point ON the edge, end (start/end near the image border snap onto "
            "it). Edge 1 first - then the app switches to Edge 2 by itself.\n"
            "The arcs split the image into 3 areas:  unworn 1 | worn track | unworn 2.  The two unworn "
            "areas are the reference surface.  Drag a point = move it, right click = remove last point."
        )).pack(anchor="w")
        r = ttk.Frame(eg); r.pack(fill="x", pady=(4, 0))
        ttk.Label(r, text="drawing").pack(side="left")
        for v, t in (("e1", "Edge 1"), ("e2", "Edge 2")):
            ttk.Radiobutton(r, text=t, value=v, variable=self.active_edge,
                            command=self.on_edge_switch).pack(side="left", padx=2)
        ttk.Checkbutton(eg, text="Concentric arcs (one common centre)", variable=self.concentric,
                        command=self.on_concentric).pack(anchor="w")
        r = ttk.Frame(eg); r.pack(fill="x", pady=(2, 0))
        ttk.Label(r, text="fixed R of selected arc (mm, empty = fit)").pack(side="left")
        e = ttk.Entry(r, textvariable=self.r_fix, width=8); e.pack(side="left", padx=2)
        e.bind("<Return>", self.on_r_fix)
        r = ttk.Frame(eg); r.pack(fill="x", pady=(2, 0))
        ttk.Button(r, text="Clear active edge", command=lambda: self.clear_edges(False)).pack(side="left")
        ttk.Button(r, text="Clear both", command=lambda: self.clear_edges(True)).pack(side="left", padx=4)
        ttk.Label(eg, textvariable=self.edge_info, font=("Consolas", 9), justify="left",
                  wraplength=280).pack(anchor="w", pady=(2, 0))

        bl = ttk.LabelFrame(tab_draw, text="Baseline (automatic)", padding=4)
        bl.pack(fill="x", pady=(6, 0))
        ttk.Label(bl, justify="left", foreground="gray", wraplength=330, text=(
            "Plane (order 1) fitted to the unworn band gap … band mm from each track edge "
            "(Settings, default 0.05 … 0.3 mm). No manual shift. A = signed depth summed inside "
            "the track (between the arcs).")).pack(anchor="w")
        self.base_state = tk.StringVar()

        # settings / export
        st = ttk.LabelFrame(tab_samp, text="Settings", padding=4); st.pack(fill="x")
        ttk.Label(st, text="reference surface").grid(row=0, column=0, sticky="w")
        ttk.Label(st, text="plane (order 1)").grid(row=0, column=1, sticky="w")
        for i, (var, txt) in enumerate(((self.thr_hi, "track threshold high (µm)"), (self.thr_lo, "track threshold low (µm)")), 1):
            ttk.Label(st, text=txt).grid(row=i, column=0, sticky="w")
            e = ttk.Entry(st, textvariable=var, width=10); e.grid(row=i, column=1, pady=1)
            e.bind("<Return>", lambda ev: self.on_settings())
        ttk.Label(st, text='"auto" = from reference roughness (only for old images without arcs)',
                  foreground="gray", wraplength=300).grid(row=3, column=0, columnspan=2, sticky="w")
        ttk.Label(st, text="gap unworn area ↔ arc / scar (mm)").grid(row=4, column=0, sticky="w", pady=(4, 0))
        e = ttk.Entry(st, textvariable=self.gap, width=10); e.grid(row=4, column=1, pady=(4, 0))
        e.bind("<Return>", lambda ev: self.on_settings()); e.bind("<FocusOut>", lambda ev: self.on_settings())
        ttk.Label(st, text="leaves out the raised rim right next to the track", foreground="gray").grid(
            row=5, column=0, columnspan=2, sticky="w")
        ttk.Label(st, text="reference band outer limit (mm)").grid(row=6, column=0, sticky="w", pady=(4, 0))
        e = ttk.Entry(st, textvariable=self.ref_band, width=10); e.grid(row=6, column=1, pady=(4, 0))
        e.bind("<Return>", lambda ev: self.on_settings()); e.bind("<FocusOut>", lambda ev: self.on_settings())
        ttk.Label(st, text="plane fitted only to gap … band mm from each edge", foreground="gray").grid(
            row=7, column=0, columnspan=2, sticky="w")
        sv = ttk.LabelFrame(tab_samp, text="Save folder (measurements, test parameters, k, exports)", padding=4)
        sv.pack(fill="x", pady=(6, 0))
        self.save_root_txt = tk.StringVar()
        ttk.Label(sv, textvariable=self.save_root_txt, foreground="gray", wraplength=320,
                  justify="left").pack(anchor="w")
        r = ttk.Frame(sv); r.pack(fill="x", pady=(4, 0))
        ttk.Button(r, text="Choose folder…", command=self.choose_save_root).pack(side="left")
        ttk.Button(r, text="Next to the images", command=lambda: self.set_save_root(None)).pack(side="left", padx=4)
        self._show_save_root()
        ex = ttk.LabelFrame(tab_samp, text="Export", padding=4); ex.pack(fill="x", pady=(6, 0))
        r = ttk.Frame(ex); r.pack(fill="x", pady=(0, 4))
        ttk.Label(r, text="thesis figure labels").pack(side="left")
        cb = ttk.Combobox(r, textvariable=self.fig_lang, values=("English", "Deutsch (decimal comma)"),
                          state="readonly", width=22); cb.pack(side="left", padx=4)
        cb.bind("<<ComboboxSelected>>", lambda e: save_config(fig_lang=self.fig_lang.get()))
        ttk.Label(ex, foreground="gray", justify="left", wraplength=320, text=(
            f"Thesis template: figures {ts.TEXT_WIDTH_MM:g} mm wide (text width), Myriad Pro {ts.FONT_PT} pt, "
            "no title (caption in Word below the figure), template colours. "
            + ("Font: Myriad Pro ✓" if ts.font_ok() else
               f"Myriad Pro not installed → {ts.font_name()} is used."))).pack(anchor="w", pady=(0, 4))
        ttk.Button(ex, text="Export sample (figures + CSV)", command=self.export_sample).pack(fill="x")
        ttk.Button(ex, text="Open output folder", command=self.open_out).pack(fill="x", pady=(4, 0))
        ttk.Button(ex, text="Compare samples: k bar chart (± sd)…", command=self.open_compare).pack(fill="x", pady=(4, 0))

        # step 4: result
        r = ttk.Frame(rs); r.pack(fill="x")
        ttk.Label(r, text="this image:").pack(side="left")
        ttk.Label(r, textvariable=self.k_var, font=("Segoe UI", 14, "bold")).pack(side="left", padx=4)
        cb = ttk.Combobox(r, textvariable=self.k_unit, values=list(K_UNITS), state="readonly", width=10)
        cb.pack(side="right"); cb.bind("<<ComboboxSelected>>", lambda e: self.update_results())
        ttk.Label(rs, textvariable=self.res_info, font=("Consolas", 9), justify="left").pack(anchor="w", pady=(2, 0))
        ttk.Button(rs, text="Sample mean (all measured images)",
                   command=self.sample_mean).pack(fill="x", pady=(4, 0))
        ttk.Label(rs, textvariable=self.samp_info, font=("Consolas", 9), justify="left").pack(anchor="w")

        mid = ttk.Frame(pw); pw.add(mid, weight=1)
        self.fig_img = Figure(figsize=(7, 7), layout="constrained"); self.ax_img = self.fig_img.add_subplot()
        self.cv_img = FigureCanvasTkAgg(self.fig_img, master=mid)
        self.tb_img = NavigationToolbar2Tk(self.cv_img, mid, pack_toolbar=False); self.tb_img.update()
        self.tb_img.pack(side="top", fill="x"); self.cv_img.get_tk_widget().pack(fill="both", expand=True)
        self.cv_img.mpl_connect("button_press_event", self.on_press)
        self.cv_img.mpl_connect("motion_notify_event", self.on_motion)
        self.cv_img.mpl_connect("button_release_event", self.on_release)

        right = ttk.Frame(pw); pw.add(right, weight=1)
        self.area_panel = area = ttk.Frame(right)
        self.line_panel = self.build_line_panel(right)
        self.txt = ttk.Label(area, text="", font=("Consolas", 10), justify="left", padding=6)
        self.txt.pack(side="bottom", fill="x")
        # 2D result figure (ball method, messages) - or the embedded 3D view (area method with a result)
        self.res2d = ttk.Frame(area); self.res2d.pack(side="top", fill="both", expand=True)
        self.area3d = ttk.Frame(area); self.v3p = None
        self.fig_res = Figure(figsize=(8, 7), layout="constrained")
        self.cv_res = FigureCanvasTkAgg(self.fig_res, master=self.res2d)
        tb = self.tb_res = NavigationToolbar2Tk(self.cv_res, self.res2d, pack_toolbar=False); tb.update(); tb.pack(side="top", fill="x")
        self.cv_res.get_tk_widget().pack(fill="both", expand=True)
        self.cv_res.mpl_connect("scroll_event", self.on_res_scroll)
        self.cv_res.mpl_connect("button_press_event", self.on_res_press)
        typing = lambda e: isinstance(e.widget, (ttk.Entry, tk.Entry, ttk.Spinbox))
        self.bind("<Return>", lambda e: None if typing(e) or self.method.get() != "area" else self.finish_poly())
        self.bind("<Delete>", lambda e: None if typing(e) or self.method.get() != "line" else self.delete_line())
        self.bind("<BackSpace>", lambda e: None if typing(e) or self.method.get() != "line" else self.delete_line())
        self.bind("<Escape>", lambda e: self.cancel_pending())
        for k in ("<Command-s>", "<Control-s>"):
            self.bind(k, lambda e: self.save_now())

    def set_status(self, t):
        self.status.set(t)

    # ---------------- data folder / method
    def open_files(self):
        """Select one or several .vk4 files (from any folders) and add them to the list."""
        last = load_config().get("last_dir")
        fs = filedialog.askopenfilenames(title="Select CLSM image(s)  (.vk4 - several at once is fine)",
                                         filetypes=[("Keyence CLSM", "*.vk4"), ("All files", "*.*")],
                                         initialdir=last if last and Path(last).is_dir() else None)
        fs = [str(Path(f).resolve()) for f in fs if str(f).lower().endswith(".vk4")]
        if not fs:
            return
        new = [f for f in fs if f not in self.files]
        self.files += new
        save_config(files=self.files, last_dir=str(Path(fs[0]).parent))
        self.refresh_list()
        key = self.key_of(fs[0])
        if key:
            self.load_key(key)
        self.set_status(f"Added {len(new)} file(s) ({len(fs) - len(new)} already open). "
                        f"{len(self.files)} open - pick another one with 'image'.")

    def key_of(self, path):
        """Key of an opened file path (None if not open)."""
        p = Path(path).resolve()
        return next((k for keys in self.samples.values() for k in keys if wta.vk4_path(k).resolve() == p), None)

    def _forget(self, keep):
        if not self.confirm_leave():
            return False
        self.files = keep; save_config(files=self.files)
        self.key = None; self.img = None; self.res = None; self.samp_res = None; self._mark_dirty(False)
        self.image_var.set(""); self.refresh_list()
        if self.sample_var.get() not in self.samples:
            self.sample_var.set(next(iter(self.samples), ""))
        self._fill_images()
        self.ax_img.clear(); self.cv_img.draw_idle(); self.fig_res.clear(); self.cv_res.draw_idle(); self._show_res("2d")
        self.txt.config(text=""); self.update_results()
        nxt = next((k for ks in self.samples.values() for k in ks), None)
        if nxt:
            self.load_key(nxt)
        return True

    def remove_image(self):
        """Take the current image off the list (its files and results are NOT deleted)."""
        if not self.key:
            return
        p = str(wta.vk4_path(self.key).resolve()); name = self.key
        if not self._forget([f for f in self.files if f != p]):
            return
        self.set_status(f"{name} removed from the list (file and results kept on disk).")

    def clear_files(self):
        if self.files and messagebox.askyesno("Clear list", "Remove all images from the list?\n"
                                              "(Files and results stay on disk.)"):
            self._forget([]) and self.set_status("List cleared. 'Open files…' to select images.")

    def on_method(self, save=True):
        m = self.method.get()
        for f in (self.area_ctrl, self.line_ctrl, self.ball_ctrl, self.area_panel, self.line_panel):
            f.pack_forget()
        {"line": self.line_ctrl, "area": self.area_ctrl, "ball": self.ball_ctrl}[m].pack(fill="x")
        (self.line_panel if m == "line" else self.area_panel).pack(fill="both", expand=True)
        if save and self.key:
            self._mark_dirty()
            if self.img is not None and m != "line":
                self.compute()                      # area and ball share the result panel
        if self.img is not None:
            self.draw_overlay()
            self.set_status({"line": "Line method: click start + end of a line across the track.",
                             "area": "Area method: " + self.edge_step.get(),
                             "ball": "Ball method: click points on the edge of the wear scar "
                                     "(circle ≥ 3, ellipse ≥ 5)."}[m])
        self.update_results()

    # ---------------- image selection
    def refresh_list(self):
        self.files = [f for f in self.files if Path(f).is_file()]
        folders, self.samples = group_files(self.files)
        wta.FOLDERS.clear(); wta.FOLDERS.update(folders)
        n = len(self.files)
        self.data_txt.set(f"{n} file{'s' if n != 1 else ''} open" if n else "no files open")
        self.cb_sample.config(values=list(self.samples))
        if not self.sample_var.get() and len(self.samples) == 1:
            self.sample_var.set(next(iter(self.samples)))
        if self.sample_var.get() in self.samples:
            self._fill_images()

    def _fill_images(self):
        sample = self.sample_var.get(); sel = load_sel3(sample); self.img_map = {}
        lsel = wta.load_sel(sample) if sample in wta.FOLDERS else {}; chosen = load_methods(sample)
        cur = None
        for key in self.samples.get(sample, []):
            name = "/".join(key.split("/")[1:]) + ".vk4"
            if "/" in name:
                name = name.replace("/", "  ›  ", 1).replace(".vk4", " (tile)")
            tags = []
            if ball_done(sel.get(key)):
                tags.append("ball ✓")
            if area_done(sel.get(key)):
                tags.append("area ✓")
            nl = len(lsel.get(key, {}).get("lines", []))
            if nl:
                tags.append(f"{nl} line{'s' if nl > 1 else ''}")
            m = image_method(key, chosen, sel, lsel)
            label = name + (f"   [{', '.join(tags)}]" if tags else "") + ("  ← " + m if m and len(tags) > 1 else "")
            self.img_map[label] = key
            if key == self.key:
                cur = label
        self.cb_image.config(values=list(self.img_map))
        self.image_var.set(cur or "")

    def on_sample(self, _=None):
        sample = self.sample_var.get()
        if self.key and self.key.split("/")[0] == sample:
            self._fill_images(); return
        keys = self.samples.get(sample, [])
        if keys and not self.load_key(keys[0]):          # cancelled -> back to the current sample
            self.sample_var.set(self.key.split("/")[0] if self.key else ""); self._fill_images()

    def on_image(self, _=None):
        key = self.img_map.get(self.image_var.get())
        if key and key != self.key and not self.load_key(key):
            self._fill_images()                          # cancelled -> show the current image again

    # ---------------- loading / saving
    def load_key(self, key):
        """Show an image. Returns False if cancelled (unsaved changes) or not loadable."""
        if key != self.key and not self.confirm_leave():
            return False
        if self._cjob:
            self.after_cancel(self._cjob); self._cjob = None
        self.set_status(f"Loading {key} …"); self.config(cursor="watch"); self.update_idletasks()
        try:
            if key not in self._img_cache:
                if len(self._img_cache) >= 2:
                    self._img_cache.pop(next(iter(self._img_cache)))
                self._img_cache[key] = load_image(key)
            self.img = self._img_cache[key]
        except Exception as e:
            self.config(cursor=""); messagebox.showerror("Load error", f"{key}\n{e}"); return False
        self.config(cursor="")
        new_sample = self.key is None or key.split("/")[0] != self.key.split("/")[0]
        self.key = key; save_config(last_key=key)
        self.sample_var.set(key.split("/")[0])
        if new_sample:
            self.set_params(load_params(key.split("/")[0])); self.samp_info.set(""); self.samp_res = None
        self._fill_images()
        e = load_sel3(key.split("/")[0]).get(key, {})
        self.rects = [list(map(float, r)) for r in e.get("ref_areas", [])]
        self.poly = [list(map(float, q)) for q in e.get("track_poly", [])]
        self.edges = te_.normalise(e.get("track_edges")); self.concentric.set(self.edges["concentric"])
        self.sel_seg = None; self.r_fix.set(""); self.update_edge_info()
        b = e.get("ball") or {}; self.ball_drag = None
        self.ball_tool.set(b.get("tool", "circle")); self.k_from.set(b.get("k_from", "d"))
        self.ball_pts = [list(map(float, q)) for q in b.get("pts", [])]
        self.order.set("plane")
        self.thr_hi.set(e.get("thr_hi", "auto") if e.get("thr_hi") is not None else "auto")
        self.thr_lo.set(e.get("thr_lo", "auto") if e.get("thr_lo") is not None else "auto")
        self.gap.set(f"{e['gap_mm']:g}" if isinstance(e.get("gap_mm"), (int, float)) else "0.05")
        self.ref_band.set(f"{e['band_mm']:g}" if isinstance(e.get("band_mm"), (int, float)) else f"{v3.BAND_MM:g}")
        self.base_off.set("0.00")                         # automatic baseline only (old manual shifts ignored)
        self.base_ok = True; self._base_sig = self._geom_sig()
        self.active_edge.set("e2" if self.edges["e1"]["segs"] and not self.edges["e2"]["segs"] else "e1")
        self._update_step()
        self.load_lines(key)
        m = (image_method(key, load_methods(key.split("/")[0]), {key: e}, {key: {"lines": self.lines}})
             or ("ball" if "ball" in key.split("/")[-1].lower()               # new ball image -> ball method
                 else "area" if self.method.get() == "ball" else None))          # new disk image -> not ball
        if m and m != self.method.get():
            self.method.set(m); self.on_method(save=False)
        self.draw_image(); self.compute(); self.update_profile(); self.update_ltable(); self.update_results()
        if self.method.get() == "line":
            self.set_status(f"{key}: Line method – click start + end of a line across the track." if not self.lines
                            else f"{key}: {len(self.lines)} line(s) loaded.")
        elif self.method.get() == "ball":
            if not self.ball_res:
                self.set_status(f"{key}: Ball method – click points on the edge of the wear scar "
                                f"({self.ball_tool.get()}).")
        elif not te_.complete(self.edges):
            self.set_status(f"{key}: {self.edge_step.get()}")
        self._mark_dirty(False)
        self._warn_problems()
        return True

    def _thr(self, var):
        t = var.get().strip().lower()
        try:
            return None if t in ("", "auto") else float(t)
        except ValueError:
            return None

    def _gap(self):
        try:
            return max(0.0, float(self.gap.get().replace(",", ".")))
        except ValueError:
            return 0.05

    def _band(self):
        try:
            return max(0.0, float(str(self.ref_band.get()).replace(",", ".")))
        except ValueError:
            return v3.BAND_MM

    def _off(self):
        return 0.0                                        # automatic baseline: no manual shift

    def set_base_off(self, v, delay=0):
        """Manual baseline shift - disabled (automatic baseline only)."""
        return
        v = round(self._off() if v is None else float(v), 3)
        self.base_off.set(f"{v:.2f}")
        if self.key:
            self._mark_dirty()
        if self.res is None:
            self.save(); return
        ax = next((a for a in self.fig_res.axes if a.get_gid() == "baseline_profile"), None)
        if ax is not None:
            v3.plot_baseline_profile(ax, self.res, off=v, zoom=self.base_zoom.get()); self.cv_res.draw_idle()
        if self.v3p is not None and self.area3d.winfo_ismapped():
            self.v3p.set_base(v, extra="A = calculating …" if self.base_ok else self._area_extra(self.res))
        if self._base_job:
            self.after_cancel(self._base_job)
        self._base_job = self.after(delay, self._base_apply)

    def _show_res(self, kind):
        """Right panel: '3d' = embedded 3D view (area result), '2d' = result figure / message."""
        show, hide = (self.area3d, self.res2d) if kind == "3d" else (self.res2d, self.area3d)
        hide.pack_forget()
        if not show.winfo_ismapped():
            show.pack(side="top", fill="both", expand=True)

    def _area_extra(self, r):
        return f"A = {r['A_mean_mm2']:.5f} ± {r['A_sd_mm2']:.5f} mm²   ·   baseline: auto (plane, band)"

    def show_area_3d(self):
        import view_3d
        if self.v3p is None:
            self.v3p = view_3d.View3DFrame(self.area3d, self, self.key, self.img, res=self.res, compact=True,
                                           extra=self._area_extra(self.res))
            self.v3p.pack(fill="both", expand=True)
        else:
            self.v3p.show(self.key, self.img, self.res, extra=self._area_extra(self.res))
        self._show_res("3d")

    def on_3d_scroll(self, ev):
        if self.res is None or self.method.get() != "area":
            return
        lo, hi = self.v3p.clim if self.v3p is not None else (-10.0, 10.0)
        key = ev.key or ""
        st = max(0.01, round((hi - lo) / 200, 2)) * (0.2 if "shift" in key else 5.0 if "control" in key or "ctrl" in key else 1.0)
        self.set_base_off(self._off() + (st if ev.button == "up" else -st), delay=400)

    def _base_apply(self):
        self._base_job = None; self.save()
        if self.base_ok:
            self.compute()
        else:
            self._pending_text()

    def _geom_sig(self):
        """What the baseline was confirmed for: arcs, gap, reference order (a change -> confirm again)."""
        return json.dumps([self.edges, self.rects, self._gap(), self._band()], sort_keys=True, default=str)

    def confirm_base(self):
        """'Baseline OK' -> now calculate A, V, k with the baseline as set."""
        if self.method.get() != "area" or self.img is None:
            return
        self.base_ok = True; self._base_sig = self._geom_sig(); self.save(); self.compute()

    def _pending_text(self):
        t = (f"Baseline not confirmed yet (shift {self._off():+.2f} µm from the fitted plane).\n"
             "Tick 'Drag baseline' above the 3D view and drag the line onto the unworn surface,\n"
             "then press 'Baseline OK → Calculate A, V, k'.")
        self.txt.config(text=t); self.base_state.set("baseline not confirmed - A, V, k not calculated yet")
        self.set_status(f"{self.key}: set the baseline, then 'Baseline OK → Calculate'.")

    def on_3d_base_drag(self, off, final):
        self.set_base_off(off, delay=0 if final else 600)

    def on_res_scroll(self, ev):
        ax = ev.inaxes
        if ax is not None and ax.get_gid() == "ball_profile" and ev.xdata is not None and ev.ydata is not None:
            # ball profiles: zoom around the mouse (shift = height only, ctrl = distance only)
            f = 1 / 1.25 if ev.button == "up" else 1.25; k = ev.key or ""
            if "control" not in k:
                y0, y1 = ax.get_ylim(); ax.set_ylim(ev.ydata + (y0 - ev.ydata) * f, ev.ydata + (y1 - ev.ydata) * f)
            if "shift" not in k:
                x0, x1 = ax.get_xlim(); ax.set_xlim(ev.xdata + (x0 - ev.xdata) * f, ev.xdata + (x1 - ev.xdata) * f)
            self.cv_res.draw_idle(); return
        if self.res is None or ev.inaxes is None or ev.inaxes.get_gid() != "baseline_profile":
            return
        h = self.res.get("prof_h"); span = float(np.ptp(h)) if h is not None and h.size else 10.0
        st = max(0.01, round(span / 200, 2)) * (0.2 if "shift" in (ev.key or "") else 1.0)
        self.set_base_off(self._off() + (st if ev.button == "up" else -st), delay=350)

    def on_res_press(self, ev):
        if ev.inaxes is not None and ev.inaxes.get_gid() == "ball_profile" and ev.button == 3 and not self.tb_res.mode:
            for a in self.fig_res.axes:                     # right-click: whole profiles again
                a.relim(); a.autoscale()
            self.cv_res.draw_idle(); return
        if self.res is None or ev.inaxes is None or ev.inaxes.get_gid() != "baseline_profile" or self.tb_res.mode:
            return
        if ev.button == 3:
            self.set_base_off(0.0)
        elif ev.button == 1 and ev.ydata is not None:
            self.set_base_off(ev.ydata)

    def save(self):
        """Something changed - NOT written to disk; only 'Save measurement' writes."""
        if self.key:
            self._mark_dirty()

    def save_lines(self):                                 # (overrides LineMethod: no auto-save)
        if self.key:
            self._mark_dirty()

    def _mark_dirty(self, on=True):
        self.dirty = bool(on and self.key)
        self.save_txt.set("● not saved" if self.dirty else ("saved" if self.key and self._has_saved() else ""))
        self.lbl_save.configure(foreground="#e0442c" if self.dirty else "gray")
        self.title(APP_NAME + (f" - {self.key}" if self.key else "") + ("  •" if self.dirty else ""))

    def _has_saved(self):
        smp = self.key.split("/")[0]
        return self.key in load_sel3(smp) or self.key in wta.load_sel(smp)

    def save_now(self):
        """Write the measurement of the current image (+ method + test parameters of its sample)."""
        if not self.key:
            return False
        ok = False
        try:
            self._save_now(); ok = True
        except PermissionError as e:
            traceback.print_exc()
            messagebox.showwarning("Save", f"Could not write\n{e.filename}\n\nIt is probably open in another "
                                   "program (Excel?). Close it and press 'Save measurement' again.")
            self.set_status(f"NOT completely saved: {e.filename} is locked (open in Excel?)")
        except Exception as e:
            traceback.print_exc(); messagebox.showerror("Save", f"Saving failed:\n{e}")
            self.set_status(f"Saving failed: {e}")
        self._warn_problems()
        return ok

    def _warn_problems(self):
        """Show damaged / restored result files found while reading (once)."""
        if wta.PROBLEMS:
            t = "\n\n".join(f"{f}\n  {m}" for f, m in wta.PROBLEMS); wta.PROBLEMS.clear()
            messagebox.showwarning("Result files", t)

    def _save_now(self):
        if self.method.get() == "ball" and (self._cjob or self._bg is not None):
            self._flush_ball()
        smp = self.key.split("/")[0]
        save_sel3(self.key, {"ref_areas": self.rects, "track_poly": self.poly,
                             "track_edges": self.edges if te_.has_any(self.edges) else None,
                             "order": 1,
                             "thr_hi": self._thr(self.thr_hi), "thr_lo": self._thr(self.thr_lo),
                             "gap_mm": self._gap(), "band_mm": self._band(), "base_off_um": 0.0,
                             "base_ok": True,
                             "ball": ({"tool": self.ball_tool.get(), "pts": self.ball_pts,
                                       "k_from": self.k_from.get()} if self.ball_pts else None)})
        wta.save_entry(self.key, self.lines, self.surf)
        save_method(self.key, self.method.get())
        self._write_params(smp); k = self._save_result(smp)
        csv = ""
        if self.method.get() == "area" and self.res is not None and self.v3p is not None and self.v3p.key == self.key:
            try:                                            # 3D surface as CSV, next to the other results
                self.config(cursor="watch"); self.update_idletasks()
                self.v3p.save_csv(quiet=True); self.save_track_png(); csv = " + 3d_csv/"
            except Exception:
                traceback.print_exc()
            finally:
                self.config(cursor="")
        self._mark_dirty(False); self._fill_images()
        self.set_status(f"Saved {self.key}" + (f"  (k = {k:.3e} mm³/(N·m))" if k else "  (no k yet: enter F and s)")
                        + f"  →  {wta.analysis_dir(smp)}  (test_params.json + wear_rates.csv{csv})")

    def confirm_leave(self):
        """Unsaved changes -> ask. True = go on, False = cancel."""
        if not self.dirty:
            return True
        a = messagebox.askyesnocancel("Save measurement?", f"{self.key} has unsaved changes.\n\n"
                                      "Yes = save   No = discard   Cancel = stay")
        if a is None:
            return False
        if a and not self.save_now():
            return False                                  # saving failed -> stay, nothing is lost
        self._mark_dirty(False)
        return True

    def on_close(self):
        if self.confirm_leave():
            self.destroy()

    def _write_params(self, sample):
        p = self.params(); out_dir(sample)
        old = _read(params_file(sample)).get("results", {})          # keep the saved wear rates
        wta.write_json(params_file(sample),
                       {"fields": self.fields(), **{k: p[k] for k in ("F_N", "R_track_mm", "s_m", "v_ms", "t_s", "D_ball_mm")},
                        "results": old})

    def _save_result(self, sample):
        """Wear rate of the current image -> test_params.json ("results") + wear_rates.csv (same folder)."""
        import csv
        from datetime import datetime
        d = _read(params_file(sample)); res = d.get("results", {})
        r = self.current_result(); p = self.params(); m = self.method.get()
        f = lambda v, n=6: None if v is None else float(f"{float(v):.{n}g}")  # noqa: E731
        if not r:
            res.pop(self.key, None)
        else:
            e = {"method": m, "saved": datetime.now().isoformat(timespec="seconds"),
                 "F_N": f(p["F_N"]), "s_m": f(sliding_distance(p)), "s_from": p["s_src"]}
            if m == "ball":
                e.update(d_um=f(r["d_mm"] * 1e3), D_ball_mm=f(2 * r["R_ball_mm"]),
                         h_um=f(r["h_mm"] * 1e3 if r.get("h_mm") is not None else None),
                         V_mm3=f(r["V_mm3"]), V_from=r["V_from"])
            else:
                e.update(A_mm2=f(r["A_mean_mm2"]), A_sd_mm2=f(r.get("A_sd_mm2")), R_track_mm=f(p["R_track_mm"]),
                         V_mm3=f(r.get("V_ring_mm3")))
            e.update(k_mm3_Nm=f(r.get("k_mm3_Nm"), 4), k_sd_mm3_Nm=f(r.get("k_sd_mm3_Nm"), 3))
            res[self.key] = e
        d["results"] = dict(sorted(res.items()))
        wta.write_json(params_file(sample), d)
        cols = ["image", "method", "k_mm3_Nm", "k_sd_mm3_Nm", "V_mm3", "A_mm2", "A_sd_mm2", "R_track_mm",
                "d_um", "h_um", "D_ball_mm", "V_from", "F_N", "s_m", "s_from", "saved"]
        with open(params_file(sample).parent / "wear_rates.csv", "w", newline="", encoding="utf-8-sig") as fh:
            wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore"); wr.writeheader()
            for k, e in d["results"].items():
                wr.writerow({"image": "/".join(k.split("/")[1:]), **e})
        return r.get("k_mm3_Nm") if r else None

    def fields(self):
        return {k: [v.get().strip(), u.get()] for k, (v, u) in self.pv.items()}

    def set_params(self, f):
        for k, (v, u) in self.pv.items():
            v.set(f[k][0]); u.set(f[k][1])
        self.update_s_info()

    def params(self):
        return convert_params(self.fields())

    def update_s_info(self):
        p = self.params(); t = []
        if p["F_N"]:
            t.append(f"F = {p['F_N']:.4g} N")
        if p["v_ms"]:
            t.append(f"v = {p['v_ms']:.4g} m/s")
        elif self.pv["v"][1].get() == "rpm" and self.pv["v"][0].get():
            t.append("v: rpm needs the track radius R")
        t.append(f"s = {p['s_m']:.5g} m  ({p['s_src']})" if p["s_m"] else "s: enter v and t, or s")
        self.s_info.set("→ " + "\n→ ".join(t))

    def on_params(self, _=None):
        self.update_s_info()
        sample = self.sample_var.get() or (self.key.split("/")[0] if self.key else None)
        if not sample:
            return
        p = self.params()
        if self.key and {k: list(v) for k, v in load_params(sample).items()} != self.fields():
            self._mark_dirty()                             # test parameters changed -> unsaved
        if self.res:
            for k in ("V_ring_mm3", "V_ring_sd_mm3", "k_mm3_Nm", "k_sd_mm3_Nm"):
                self.res.pop(k, None)
            self.res.update(v3.wear_rate(self.res["A_mean_mm2"], self.res["A_sd_mm2"],
                                         p["R_track_mm"], p["F_N"], sliding_distance(p)))
            self.txt.config(text=self.result_text(self.res))
        if self.method.get() == "ball" and self.ball_res is not None:
            r = self.ball_res; D = p["D_ball_mm"]
            if bool(D) != r["R_fixed"] or (D and abs(D / 2 - r["R_ball_mm"]) > 1e-9):
                self.compute_ball()                        # ball diameter changed -> everything new
            else:
                r.pop("k_mm3_Nm", None); s_ = sliding_distance(p)
                if r["V_mm3"] is not None and p["F_N"] and s_:
                    r["k_mm3_Nm"] = r["V_mm3"] / (p["F_N"] * s_)
                self.txt.config(text=bs.result_text(r))
        if self.samp_res and self.samp_res.get("A_mean_mm2") is not None:
            self.samp_res.update(v3.wear_rate(self.samp_res["A_mean_mm2"], self.samp_res["A_sd_mm2"],
                                              p["R_track_mm"], p["F_N"], p["s_m"]))
        self.update_results()

    def _fmt_k(self, k, sd=None):
        f = K_UNITS[self.k_unit.get()]
        t = f"{k * f:.3e}"
        return t + (f" ± {sd * f:.1e}" if sd is not None else "")

    def current_result(self):
        """Result of the current image with the active method (A in mm² + wear rate)."""
        p = self.params()
        if self.method.get() == "ball":
            return self.ball_res
        if self.method.get() == "line":
            lr = getattr(self, "line_res", None)
            if not lr:
                return None
            r = dict(lr); r.update(v3.wear_rate(r["A_mean_mm2"], r["A_sd_mm2"], p["R_track_mm"], p["F_N"], p["s_m"]))
            return r
        return self.res if self.base_ok else None

    def update_results(self):
        if not hasattr(self, "k_var") or not hasattr(self, "ltable"):
            return
        r, p = self.current_result(), self.params()
        if self.method.get() == "ball":
            self._ball_results(r, p)
        elif not r:
            self.k_var.set("–")
            self.res_info.set("draw lines across the track" if self.method.get() == "line"
                              else "set the baseline, then 'Baseline OK \u2192 Calculate'"
                              if self.res is not None and not self.base_ok else "set reference areas + track")
        else:
            src = f"{r['n_lines']} lines" if "n_lines" in r else "3D area"
            lines = [f"A = {r['A_mean_mm2']:.5f} mm² ({src})   " + (f"V = A·2πR = {r['V_ring_mm3']:.4f} mm³"
                                                                if "V_ring_mm3" in r else "V: enter R")]
            if "k_mm3_Nm" in r:
                self.k_var.set(self._fmt_k(r["k_mm3_Nm"], r["k_sd_mm3_Nm"]))
                lines.append(f"F = {p['F_N']:.4g} N    s = {p['s_m']:.5g} m  ({p['s_src']})")
            else:
                self.k_var.set("–")
                miss = [n for n, ok in (("load F", p["F_N"]), ("sliding distance (v·t or s)", p["s_m"])) if not ok]
                lines.append("missing: " + ", ".join(miss) if miss else "")
            self.res_info.set("\n".join(l for l in lines if l))
        sr = self.samp_res
        if sr:
            t = f"sample {sr['sample']}"
            if sr.get("A_mean_mm2") is not None:
                t += (f" mean of {sr['n_images']} images ({sr['methods']}):\n"
                      f"A = {sr['A_mean_mm2']:.5f} ± {sr['A_sd_mm2']:.5f} mm²")
                if "k_mm3_Nm" in sr:
                    t += f"\nk = {self._fmt_k(sr['k_mm3_Nm'], sr['k_sd_mm3_Nm'])} {self.k_unit.get()}"
            if sr.get("ball_n"):
                t += f"\nball ({sr['ball_n']} image{'s' if sr['ball_n'] > 1 else ''}): V = {sr['ball_V_mm3']:.5f} mm³"
                if sr.get("ball_k_mm3_Nm"):
                    t += f"\nk ball = {self._fmt_k(sr['ball_k_mm3_Nm'])} {self.k_unit.get()}"
            self.samp_info.set(t)

    def on_settings(self):
        self.save(); self.compute()

    # ---------------- image panel
    def draw_image(self):
        ax = self.ax_img; ax.clear(); im = self.img
        ax.imshow(im["disp"], extent=im["extent"], cmap="gray", vmin=im["vmin"], vmax=im["vmax"])
        ax.set_title(self.key); ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)")
        self._art = []; self._rubber = None
        self.draw_overlay()

    def draw_overlay(self):
        for a in self._art:
            a.remove()
        self._art = []
        ax = self.ax_img; xl, yl = ax.get_xlim(), ax.get_ylim()
        if self.method.get() == "line":
            self.draw_line_overlay(ax); ax.set_xlim(xl); ax.set_ylim(yl); self.cv_img.draw_idle(); return
        if self.method.get() == "ball":
            self.draw_ball_overlay(ax); ax.set_xlim(xl); ax.set_ylim(yl); self.cv_img.draw_idle(); return
        if self.res is not None and self.res.get("track_src") == "edges":
            self._draw_areas(ax)
        self._draw_edges(ax)
        if not te_.complete(self.edges):           # old images: hand-drawn reference rectangles
            for i, (x0, y0, x1, y1) in enumerate(self.rects):
                r = Rectangle((min(x0, x1), min(y0, y1)), abs(x1 - x0), abs(y1 - y0), fc=(0, 1, 1, 0.18), ec="cyan", lw=1.5)
                ax.add_patch(r); self._art.append(r)
                self._art.append(ax.text(min(x0, x1), min(y0, y1), f" ref {i+1}", color="cyan", va="top", fontsize=9))
            if self.res is not None:
                t = self.res["track"]; step = max(1, max(t.shape) // 1500); t = t[::step, ::step]
                ext = self.img["extent"]
                self._art.append(ax.contour(np.linspace(ext[0], ext[1], t.shape[1]),
                                            np.linspace(ext[3], ext[2], t.shape[0]),
                                            t.astype(float), levels=[0.5], colors="lime", linewidths=1.2))
        ax.set_xlim(xl); ax.set_ylim(yl)
        self.cv_img.draw_idle()

    def save_track_png(self, key=None, img=None, res=None):
        """Plain laser photo of the wear track (full resolution, no colouring / axes) with a scale bar
        -> <analysis_dir>/3d_csv/<sample>_<image>_track.png (next to the 3D CSV)."""
        key = key or self.key; img = img or self.img
        if img is None:
            return None
        f = wta.analysis_dir(key.split("/")[0]) / "3d_csv" / f"{key.replace('/', '_')}_track.png"
        f.parent.mkdir(parents=True, exist_ok=True)
        L = img["light"]; H, W = L.shape; ext = img["extent"]
        vmin, vmax = np.percentile(L[::4, ::4], [0.5, 99.5])
        fig = Figure(figsize=(W / 100, H / 100), dpi=100)            # 1 image pixel = 1 PNG pixel
        ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
        ax.imshow(L, extent=ext, cmap="gray", vmin=vmin, vmax=vmax, interpolation="none")
        ax.set_xlim(0, ext[1]); ax.set_ylim(ext[2], 0)
        smm = min(ext[1], ext[2])                                      # sized by the SHORT side
        bar = max(b for b in (0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0) if b <= max(0.05, smm / 3))
        fs = max(10, np.sqrt(W * H) / 65)                              # font size in points (dpi 100)
        x1, y = ext[1] - smm * 0.05, ext[2] - smm * 0.05
        ax.plot([x1 - bar, x1], [y, y], color="white", lw=fs * 0.45, solid_capstyle="butt")
        ax.text(x1 - bar / 2, y - smm * 0.025, f"{bar * 1000:g} µm" if bar < 1 else f"{bar:g} mm",
                color="white", ha="center", va="bottom", fontsize=fs, fontweight="bold")
        fig.savefig(f, dpi=100)
        return f

    def _draw_areas(self, ax):
        """Tint the 3 areas: unworn 1 | worn | unworn 2 (cyan = reference used for the fit, yellow = worn)."""
        r = self.res; ext = self.img["extent"]
        step = max(1, max(r["track"].shape) // 800)
        t = r["track"][::step, ::step]; rm = r["refm"][::step, ::step]
        rgba = np.zeros(t.shape + (4,), np.float32)
        rgba[rm] = (0.0, 0.85, 1.0, 0.25); rgba[t] = (1.0, 0.85, 0.0, 0.25)
        self._art.append(ax.imshow(rgba, extent=ext, interpolation="nearest", zorder=2))

    def _draw_edges(self, ax):
        if not te_.has_any(self.edges):
            return
        geo = te_.fit_edges(self.edges)
        poly = te_.track_polygon(self.edges, self.img["extent"])
        if poly is not None and self.res is None:     # (with a result the 3 areas are tinted instead)
            P = np.array(poly)
            self._art += ax.fill(P[:, 0], P[:, 1], fc=(1, 1, 0, 0.10), ec="none")
        for e in te_.EDGES:
            ed = self.edges[e]
            if not ed["pts"]:
                continue
            col = EDGE_COL[e]; act = e == self.active_edge.get()
            if geo[e]:
                S = te_.sample(geo[e])
                self._art += ax.plot(S[:, 0], S[:, 1], "-", color=col, lw=2.2 if act else 1.4)
            if self.sel_seg and self.sel_seg[0] == e and self.sel_seg[1] < len(geo[e]):
                S = te_.sample([geo[e][self.sel_seg[1]]])
                self._art += ax.plot(S[:, 0], S[:, 1], ":", color="white", lw=0.8)
            P = np.array(ed["pts"]); ce = te_.chain_end(ed)
            self._art += ax.plot(P[:ce + 1, 0], P[:ce + 1, 1], "o", color=col, ms=5 if act else 4, mfc="black")
            if len(P) > ce + 1 or not ed["segs"]:
                pend = P[ce:] if ed["segs"] else P
                self._art += ax.plot(pend[:, 0], pend[:, 1], "x", color=col, ms=8, mew=2)
            self._art.append(ax.text(P[0, 0], P[0, 1], f" E{e[1]}", color=col, fontsize=9, fontweight="bold",
                                     clip_on=True))

    def _rect_at(self, x, y):
        for i, (x0, y0, x1, y1) in enumerate(self.rects):
            if min(x0, x1) <= x <= max(x0, x1) and min(y0, y1) <= y <= max(y0, y1):
                return i
        return None

    def _clip(self, x, y):
        ext = self.img["extent"]
        return float(np.clip(x, 0, ext[1])), float(np.clip(y, 0, ext[2]))

    def _snap(self, x, y):
        """Outline points close to the image border are put exactly on it (the track leaves the image there)."""
        x, y = self._clip(x, y); ext = self.img["extent"]; tol = 0.03 * max(ext[1], ext[2])
        x = 0.0 if x < tol else ext[1] if x > ext[1] - tol else x
        y = 0.0 if y < tol else ext[2] if y > ext[2] - tol else y
        return [float(x), float(y)]

    def _hit_vertex(self, ev):
        for i, (x, y) in enumerate(self.poly):
            dx, dy = self.ax_img.transData.transform((x, y)) - (ev.x, ev.y)
            if np.hypot(dx, dy) < 8:
                return i
        return None

    def _hit_edge_vertex(self, ev):
        order = [self.active_edge.get()] + [e for e in te_.EDGES if e != self.active_edge.get()]
        for e in order:
            for i, (x, y) in enumerate(self.edges[e]["pts"]):
                dx, dy = self.ax_img.transData.transform((x, y)) - (ev.x, ev.y)
                if np.hypot(dx, dy) < 8:
                    return e, i
        return None

    # ---------------- track edges (mode 3)
    def _select_seg(self, e, k):
        self.sel_seg = (e, k) if k is not None else None
        seg = self.edges[e]["segs"][k] if k is not None else None
        self.r_fix.set(f"{seg['R']:g}" if seg and seg.get("R") else "")
        self.update_edge_info()

    def _update_step(self):
        """Guide text: which edge to draw next and how many clicks are left."""
        e = self.active_edge.get(); ed = self.edges[e]
        pend = len(ed["pts"]) - 1 - te_.chain_end(ed) if ed["pts"] else -1
        if te_.complete(self.edges) and pend <= 0:
            t = "✓ Both edges drawn → 3 areas: unworn 1 | worn | unworn 2"
        else:
            if pend < 0:
                what = "click the START of the arc (1/3)"
            elif pend == 0 and not ed["segs"]:
                what = "click a point ON the edge (2/3)"
            elif pend == 0:
                what = "done - 2 more clicks would add another arc to this edge"
            else:
                what = "click the END of the arc (3/3)"
            t = f"Edge {e[1]}: {what}" + ("   (then Edge 2)" if e == "e1" and not self.edges["e2"]["segs"] else "")
        self.edge_step.set(t)

    def update_edge_info(self):
        self._update_step()
        if not te_.has_any(self.edges):
            self.edge_info.set("no edges drawn"); return
        geo = te_.fit_edges(self.edges); lines = []
        for e in te_.EDGES:
            ed = self.edges[e]
            parts = [f"arc R={g['r']:.4f}{'*' if g['fixed'] else ''}" if g["t"] == "arc" else "line" for g in geo[e]]
            pend = len(ed["pts"]) - 1 - te_.chain_end(ed) if ed["pts"] else 0
            lines.append(f"E{e[1]}: " + (" + ".join(parts) or "-") + (f"  (+{pend} pt pending)" if pend > 0 else ""))
        if self.sel_seg:
            e, k = self.sel_seg
            if k < len(geo[e]):
                lines.append(f"selected: E{e[1]} segment {k + 1} ({geo[e][k]['t']})")
        t = te_.summary_text(self.edges, self.params().get("R_track_mm"))
        if t:
            lines.append(t.replace("   ", "\n"))
        if geo["centre"] is not None:
            lines.append(f"centre = ({geo['centre'][0]:.3f}, {geo['centre'][1]:.3f}) mm")
        lines.append("* = fixed radius")
        self.edge_info.set("\n".join(lines))

    def edge_add(self, p):
        """Arc tool only: start, a point on the edge, end. Edge 1 finished -> switch to Edge 2."""
        e = self.active_edge.get(); ed = self.edges[e]
        ed["pts"].append(p); committed = False
        while len(ed["pts"]) >= 2 and len(ed["pts"]) - 1 - te_.chain_end(ed) >= te_.SEG_NEW["arc"]:
            ed["segs"].append({"t": "arc", "R": None}); committed = True
            self.sel_seg = (e, len(ed["segs"]) - 1); self.r_fix.set("")
        other = "e2" if e == "e1" else "e1"
        if committed and not self.edges[other]["segs"]:
            self.active_edge.set(other)                       # guided order: Edge 1, then Edge 2
        self.save(); self.update_edge_info()
        if committed and te_.complete(self.edges):
            self.compute()                                  # status = result (A, 3 areas)
        else:
            self.draw_overlay(); self.set_status(self.edge_step.get())

    def edge_undo(self):
        e = self.active_edge.get(); ed = self.edges[e]
        if not ed["pts"]:
            other = "e2" if e == "e1" else "e1"
            if not self.edges[other]["pts"]:
                return
            self.active_edge.set(other); e = other; ed = self.edges[e]   # go back to the other edge
        ed["pts"].pop()
        while ed["segs"] and te_.seg_nodes(ed)[-1][1] > len(ed["pts"]) - 1:
            ed["segs"].pop()
        if self.sel_seg and self.sel_seg[0] == e and self.sel_seg[1] >= len(ed["segs"]):
            self.sel_seg = None; self.r_fix.set("")
        self.save(); self.update_edge_info(); self.compute()

    def on_edge_switch(self):
        self._update_step(); self.set_status(self.edge_step.get())
        if self.img is not None:
            self.draw_overlay()

    def on_concentric(self):
        self.edges["concentric"] = bool(self.concentric.get())
        self.save(); self.update_edge_info()
        if te_.complete(self.edges):
            self.compute()
        elif self.img is not None:
            self.draw_overlay()

    def on_r_fix(self, _=None):
        if not self.sel_seg:
            self.set_status("Select an arc first (click one of its points)."); return
        e, k = self.sel_seg; seg = self.edges[e]["segs"][k]
        if seg["t"] != "arc":
            self.set_status("The selected segment is a line."); return
        t = self.r_fix.get().strip()
        try:
            seg["R"] = float(t) if t else None
        except ValueError:
            self.set_status(f"Not a number: {t}"); return
        if seg["R"] is not None and seg["R"] <= 0:
            seg["R"] = None
        self.save(); self.update_edge_info()
        if te_.complete(self.edges):
            self.compute()
        else:
            self.draw_overlay()

    def clear_edges(self, both):
        names = te_.EDGES if both else (self.active_edge.get(),)
        if not any(self.edges[e]["pts"] for e in names):
            return
        for e in names:
            self.edges[e] = {"pts": [], "segs": []}
        self.sel_seg = None; self.r_fix.set("")
        self.save(); self.update_edge_info()
        if self.img is not None:
            self.compute()

    def on_press(self, ev):
        if self.img is None or ev.inaxes is not self.ax_img or self.tb_img.mode:
            return
        if self.method.get() == "line":
            self.line_press(ev); return
        if self.method.get() == "ball":
            self.ball_press(ev); return
        # area method: only the two track edges (arcs)
        if ev.button == 3:
            self.edge_undo(); self.set_status(self.edge_step.get()); return
        if ev.button == 1:
            hit = self._hit_edge_vertex(ev)
            if hit is not None:
                e, i = hit; self.edrag = hit
                if e != self.active_edge.get():
                    self.active_edge.set(e)
                self._select_seg(e, te_.seg_of_node(self.edges[e], i)); self.draw_overlay()
                return
            self.edge_add(self._snap(ev.xdata, ev.ydata))

    def on_motion(self, ev):
        if ev.inaxes is not self.ax_img or ev.xdata is None:
            return
        if self.line_motion(ev):
            return
        if self.ball_drag is not None:
            self.ball_pts[self.ball_drag] = [float(ev.xdata), float(ev.ydata)]; self.draw_overlay(); return
        if self.edrag is not None:
            e, i = self.edrag
            self.edges[e]["pts"][i] = self._snap(ev.xdata, ev.ydata)
            self.update_edge_info(); self.draw_overlay()

    def on_release(self, ev):
        if self.line_release(ev):
            return
        if self.ball_drag is not None:
            self.ball_drag = None; self.save(); self._compute_later(); return
        if self.edrag is not None:
            self.edrag = None; self.save()
            if te_.complete(self.edges):
                self.compute()

    def finish_poly(self):
        """Enter = recalculate."""
        if self.img is not None:
            self.save(); self.compute()

    # ---------------- analysis
    def _run(self, img, rects, entry=None):
        p = self.params()
        order = 1                                         # plane: can't bulge under the track
        if entry is None:
            hi, lo = self._thr(self.thr_hi), self._thr(self.thr_lo)
        else:
            hi, lo = entry.get("thr_hi"), entry.get("thr_lo")
        off = 0.0                                         # automatic baseline, no manual shift
        edges = self.edges if entry is None else te_.normalise(entry.get("track_edges"))
        gap = self._gap() if entry is None else float(entry.get("gap_mm", 0.05) or 0.0)
        band = self._band() if entry is None else float(entry.get("band_mm", v3.BAND_MM) or 0.0)
        poly = te_.track_polygon(edges, img["extent"])
        ref_mask = None; n_unworn = None
        if poly is not None:
            # 2 arcs -> 3 areas: worn = between the arcs, reference = both unworn areas outside
            src = "edges"
            _, ref_mask, n_unworn = v3.arc_regions(img["z"].shape, poly, img["px"], img["py"], gap, band)
        else:                                   # old images: reference rectangles (+ outline / auto track)
            if not rects:
                raise ValueError("Draw the two track edges (arcs): Edge 1, then Edge 2.")
            poly = (self.poly if entry is None else entry.get("track_poly", [])) or []
            src = "outline" if len(poly) >= 3 else "auto"
        r = v3.analyse_3d(img, rects, order=order, thr_hi=hi, thr_lo=lo,
                          R_track_mm=p["R_track_mm"], F_N=p["F_N"], s_m=sliding_distance(p),
                          track_poly=poly if len(poly) >= 3 else None, ref_mask=ref_mask,
                          base_off_um=off)
        r["track_src"] = src; r["n_unworn"] = n_unworn; r["gap_mm"] = gap if src == "edges" else None
        r["band_mm"] = band if src == "edges" else None
        if src == "edges":
            r.update(te_.summary(edges))
            r["edges_text"] = te_.summary_text(edges, p["R_track_mm"])
        return r

    def result_text(self, r):
        t = v3.result_text(r)
        return t + (f"\n{r['edges_text']}" if r.get("edges_text") else "")

    def compute(self):
        if self.method.get() == "ball":
            return self.compute_ball()
        self.res = None; self.fig_res.clear(); self.txt.config(text="")
        if self.img is None or not (te_.complete(self.edges) or self.rects):
            self._show_res("2d")
            if self.img is not None:
                ax = self.fig_res.add_subplot(); ax.axis("off")
                ax.text(0.5, 0.5, "Draw the two track edges on the image (arcs):\nEdge 1, then Edge 2\n\n"
                        "→ 3 areas:  unworn 1 | worn | unworn 2", ha="center", va="center", color="0.4",
                        fontsize=12, transform=ax.transAxes)
            self.update_results(); self.cv_res.draw_idle(); self.draw_overlay(); return
        self.base_ok = True; self._base_sig = self._geom_sig()   # automatic baseline: nothing to confirm
        self.config(cursor="watch"); self.set_status("Calculating …"); self.update_idletasks()
        try:
            self.res = self._run(self.img, self.rects)
            self.show_area_3d()
            self.base_state.set("")
            self.txt.config(text=self.result_text(self.res))
            src = {"edges": "3 areas from the 2 arcs", "outline": "old reference rectangles + outline",
                   "auto": "old reference rectangles, track detected automatically - draw the 2 arcs"}[
                self.res["track_src"]]
            warn = ""
            if self.res.get("n_unworn") is not None and self.res["n_unworn"] != 2:
                warn = (f"   ! {self.res['n_unworn']} unworn area(s) found instead of 2 - "
                        "check that the arcs run from image border to image border")
            self.set_status(f"{self.key}: A = {self.res['A_mean_mm2']:.5f} mm²  ({src}).{warn}")
        except Exception as e:
            self.res = None
            traceback.print_exc(); self._show_res("2d")
            self.txt.config(text=f"! {e}")
            self.set_status(str(e))
        finally:
            self.config(cursor="")
        if self.res is not None and not self.base_ok:
            self._pending_text()                          # A is calculated but not shown / not saved yet
        self.update_results()
        self.cv_res.draw_idle(); self.draw_overlay()

    # ---------------- export
    def export_sample(self):
        sample = self.sample_var.get() or (self.key.split("/")[0] if self.key else None)
        if not sample:
            return
        if self.dirty and messagebox.askyesno("Export", f"Save the measurement of {self.key} first?\n"
                                              "(Export uses the saved measurements.)"):
            self.save_now()
        try:
            self._export(sample)
        except Exception as e:
            traceback.print_exc(); messagebox.showerror("Export error", str(e))
        finally:
            self.config(cursor="")

    def _sample_rows(self, sample, out=None):
        """Analyse every image of the sample that has reference areas (figures saved if out is given)."""
        sel = load_sel3(sample); lsel = wta.load_sel(sample); chosen = load_methods(sample)
        keys = sorted(set(sel) | set(lsel))
        keys = [k for k in keys if image_method(k, chosen, sel, lsel)]
        rows = []; self.config(cursor="watch"); band = int(self.band.get())
        for n, key in enumerate(keys, 1):
            self.set_status(f"{sample}: {key} ({n}/{len(keys)}) …"); self.update_idletasks()
            img = self._img_cache.get(key) or load_image(key)
            area_name = "/".join(key.split("/")[1:])
            m_ = image_method(key, chosen, sel, lsel)
            if m_ == "ball":
                try:
                    r = self._run_ball(img, sel.get(key, {}).get("ball") or {})
                except Exception as e:
                    rows.append(dict(sample=sample, area=area_name, method="ball", error=str(e))); continue
                if out is not None:
                    fig = bs.plot_ball(Figure(figsize=(8, 7), layout="constrained"), key, img, r)
                    fig.text(0.01, 0.0, bs.result_text(r), fontsize=6, family="monospace", va="bottom")
                    fig.savefig(out / f"ball_{key.replace('/', '_')}.png", dpi=250)
                    th = out / "thesis_figures"; lg = self._lang(); nm = tf._name(key)
                    tf.ball_map(key, img, r, th / f"{nm}_depth_map", lg)
                    tf.ball_profile(key, r, th / f"{nm}_profiles", lg)
                    try:
                        _, inf3 = b3.thesis_figure(key, img, r, th / f"{nm}_3d", vmax=self._bvmax(), lang=lg)
                        self._caps.append((f"{nm}_3d", b3.caption(key, inf3, 2 * r["R_ball_mm"], lg)))
                    except Exception:
                        traceback.print_exc()
                    self._caps += [(f"{nm}_depth_map", tf.caption("ball_map", key, lg, D=2 * r["R_ball_mm"])),
                                   (f"{nm}_profiles", tf.caption("ball_profile", key, lg, d=r["d_mm"] * 1e3,
                                                                 V=r["V_mm3"] or 0.0))]
                rows.append(dict(sample=sample, area=area_name, method="ball", **bs.row(r)))
                continue
            if m_ == "line":
                lines, surf = line_entry(sample, key)
                lr = lines_summary(img, lines, surf, band)
                if lr is None:
                    rows.append(dict(sample=sample, area=area_name, method="line", error="no complete line")); continue
                if out is not None:
                    name = key.replace("/", "_"); (out / "profiles").mkdir(exist_ok=True)
                    w, h = img["extent"][1], img["extent"][2]
                    save_track_image(key, img, lines, (w, h), out / f"lines_{name}.png")
                    th = out / "thesis_figures"; lg = self._lang()
                    tf.line_track(key, img, lines, th / f"{tf._name(key)}_lines", lg)
                    self._caps.append((f"{tf._name(key)}_lines", tf.caption("lines", key, lg)))
                    for pl in lr["per_line"]:
                        i = pl["line"] - 1; s_, prof = extract_profile(img, lines[i], band)
                        ar = analyse(s_, prof, surf[i])
                        save_profile_fig(key, i, s_, prof, ar, out / "profiles" / f"profile_{name}_line{i+1}.png")
                        st = f"{tf._name(key)}_profile{i+1}"
                        tf.line_profile(dict(ar, s=s_), th / st, lg)
                        self._caps.append((st, tf.caption("line_profile", key, lg, i=i + 1, A=ar["A_mm2"])))
                p = self.params()
                rows.append(dict(sample=sample, area=area_name, method="line", n_lines=lr["n_lines"],
                                 A_mean_mm2=lr["A_mean_mm2"], A_sd_mm2=lr["A_sd_mm2"], width_mm=lr["width_mm"],
                                 max_depth_um=lr["max_depth_um"],
                                 **{k: v for k, v in v3.wear_rate(lr["A_mean_mm2"], lr["A_sd_mm2"], p["R_track_mm"],
                                                                  p["F_N"], p["s_m"]).items()
                                    if k in ("V_ring_mm3", "k_mm3_Nm")}))
                continue
            try:
                r = self._run(img, sel.get(key, {}).get("ref_areas", []), sel.get(key, {}))
            except Exception as e:
                rows.append(dict(sample=sample, area=area_name, method="area", error=str(e))); continue
            if out is not None:
                fig = v3.plot_result(Figure(figsize=(8, 7), layout="constrained"), key, img, r)
                fig.text(0.01, 0.0, self.result_text(r), fontsize=6, family="monospace", va="bottom")
                fig.savefig(out / f"volume3d_{key.replace('/', '_')}.png", dpi=250)   # overview / check
                th = out / "thesis_figures"; lg = self._lang(); nm = tf._name(key)
                tf.area_map(key, img, r, th / f"{nm}_depth_map", lg)
                tf.area_profile(key, r, th / f"{nm}_profile", lg)
                tf.area_along(key, r, th / f"{nm}_A_along_track", lg)
                self._caps += [(f"{nm}_depth_map", tf.caption("map", key, lg)),
                               (f"{nm}_profile", tf.caption("profile", key, lg, A=r["A_mean_mm2"])),
                               (f"{nm}_A_along_track", tf.caption("along", key, lg))]
            rows.append(dict(sample=sample, area=area_name, method="area",
                             **{k: r[k] for k in ("A_mean_mm2", "A_sd_mm2", "width_mm", "max_depth_um",
                                                  "mean_depth_um", "V_image_mm3", "L_used_mm", "n_slices",
                                                  "ref_rms_um", "thr_hi_um", "thr_lo_um", "missing_pct",
                                                  "R_curv_est_mm")},
                             **{k: r.get(k) for k in ("V_ring_mm3", "k_mm3_Nm", "track_src", "R_e1_mm", "R_e2_mm",
                                                      "R_centre_mm", "width_R_mm", "base_off_um",
                                                      "base_up_pct", "base_dn_pct")}))
        return rows

    def _sample_summary(self, sample, rows):
        """Sample result: disk = mean over the track images; ball = mean over the ball images."""
        ok = [r for r in rows if "A_mean_mm2" in r]
        balls = [r for r in rows if r.get("method") == "ball" and r.get("V_mm3") is not None]
        if not ok and not balls:
            return None
        p = self.params(); out = dict(sample=sample, n_images=0, methods="")
        if ok:
            A = np.array([r["A_mean_mm2"] for r in ok])
            A_sd = A.std(ddof=1) if len(A) > 1 else float(ok[0]["A_sd_mm2"])
            from collections import Counter
            meth = ", ".join(f"{n} {m}" for m, n in Counter(r["method"] for r in ok).items())
            out = dict(sample=sample, n_images=len(A), methods=meth, A_mean_mm2=A.mean(), A_sd_mm2=A_sd,
                       width_mean_mm=np.mean([r["width_mm"] for r in ok]),
                       max_depth_mean_um=np.mean([r["max_depth_um"] for r in ok]),
                       R_track_mm=p["R_track_mm"], F_N=p["F_N"], v_ms=p["v_ms"], t_s=p["t_s"], s_m=p["s_m"],
                       **v3.wear_rate(A.mean(), A_sd, p["R_track_mm"], p["F_N"], p["s_m"]))
        if balls:
            V = np.array([r["V_mm3"] for r in balls])
            out.update(ball_n=len(V), ball_V_mm3=float(V.mean()),
                       ball_V_sd_mm3=float(V.std(ddof=1)) if len(V) > 1 else 0.0,
                       ball_V_from=balls[0]["V_from"], D_ball_mm=p["D_ball_mm"], F_N=p["F_N"], s_m=p["s_m"])
            k = [r["k_mm3_Nm"] for r in balls if r.get("k_mm3_Nm")]
            if k:
                out.update(ball_k_mm3_Nm=float(np.mean(k)),
                           ball_k_sd_mm3_Nm=float(np.std(k, ddof=1)) if len(k) > 1 else 0.0)
        return out

    def sample_mean(self):
        sample = self.sample_var.get()
        if not sample:
            return
        if self.dirty and messagebox.askyesno("Sample mean", f"Save the measurement of {self.key} first?\n"
                                              "(The mean uses the saved measurements.)"):
            self.save_now()
        try:
            rows = self._sample_rows(sample)
        except Exception as e:
            traceback.print_exc(); messagebox.showerror("Sample mean", str(e)); return
        finally:
            self.config(cursor="")
        self.samp_res = self._sample_summary(sample, rows)
        if not self.samp_res:
            self.samp_info.set(f"{sample}: no measured image yet"); return
        bad = [r["area"] for r in rows if "error" in r]
        self.update_results()
        self.set_status(f"{sample}: sample mean over {self.samp_res['n_images'] + self.samp_res.get('ball_n', 0)} image(s)"
                        + (f"   (failed: {', '.join(bad)})" if bad else ""))

    def _export(self, sample):
        import pandas as pd
        sel, lsel, chosen = load_sel3(sample), wta.load_sel(sample), load_methods(sample)
        if not any(image_method(k, chosen, sel, lsel) for k in set(sel) | set(lsel)):
            messagebox.showinfo("Export", f"No image of {sample} has been measured yet."); return
        out = out_dir(sample) / "volume_3d"; out.mkdir(exist_ok=True)
        self._caps = []
        rows = self._sample_rows(sample, out)
        df = pd.DataFrame(rows); df.to_csv(out / "volume_3d_images.csv", index=False, encoding="utf-8-sig")
        summ = self._sample_summary(sample, rows)
        msg = f"{len([r for r in rows if 'error' not in r])} image(s) exported to\n{out}"
        if summ:
            self.samp_res = summ; self.update_results()
            pd.DataFrame([summ]).to_csv(out / "volume_3d_sample.csv", index=False, encoding="utf-8-sig")
            if summ.get("ball_n"):
                msg += f"\n\nBall: V = {summ['ball_V_mm3']:.5f} mm³  ({summ['ball_V_from']})"
                if summ.get("ball_k_mm3_Nm"):
                    msg += f"\nk ball = {summ['ball_k_mm3_Nm']:.3e} mm³/(N·m)"
        if summ and summ.get("A_mean_mm2") is not None:
            if tf.sample_k([r for r in rows if r.get("method") != "ball"], summ, out / "thesis_figures" / f"{tf._name(sample)}_k", self._lang()):
                self._caps.append((f"{tf._name(sample)}_k", tf.caption("k", sample, self._lang())))
            msg += f"\n\nA = {summ['A_mean_mm2']:.5f} ± {summ['A_sd_mm2']:.5f} mm²  (n = {summ['n_images']} images)"
            if "k_mm3_Nm" in summ:
                msg += (f"\nV = {summ['V_ring_mm3']:.4f} mm³\n"
                        f"k = {summ['k_mm3_Nm']:.3e} ± {summ['k_sd_mm3_Nm']:.1e} mm³/(N·m)")
            else:
                msg += "\n\n(enter load and sliding distance for the wear rate)"
        if self._caps:
            th = out / "thesis_figures"; th.mkdir(exist_ok=True)
            (th / "captions.txt").write_text(
                ("Bildunterschriften (in Word mit 'Beschriftung Abbildung' einfügen, unter der Abbildung):\n\n"
                 if self._lang() == "de" else
                 "Captions (insert in Word with style 'Beschriftung Abbildung', below the figure):\n\n")
                + "\n".join(f"{f}:\n    {c}\n" for f, c in self._caps), encoding="utf-8")
            msg += (f"\n\nThesis figures ({ts.TEXT_WIDTH_MM:g} mm wide, {ts.font_name()} {ts.FONT_PT} pt, "
                    f"PNG 600 dpi + PDF + SVG) + captions.txt in\n{th}")
            if not ts.font_ok():
                msg += ("\n\n! Myriad Pro (template font) is not installed - used "
                        f"{ts.font_name()} instead. Install Myriad Pro and export again.")
        bad = [r["area"] for r in rows if "error" in r]
        if bad:
            msg += "\n\nFailed: " + ", ".join(bad)
        self.set_status(f"Exported {sample} to {out}")
        messagebox.showinfo("Export", msg)

    # ---------------- ball method (wear scar = circle / ellipse, spherical cap)
    def build_ball_controls(self, parent):
        f = ttk.Frame(parent)
        g = ttk.LabelFrame(f, text="Ball method: outline the wear scar", padding=4); g.pack(fill="x")
        r = ttk.Frame(g); r.pack(fill="x")
        ttk.Label(r, text="shape").pack(side="left")
        for t, txt in (("circle", "Circle (≥ 3 points)"), ("ellipse", "Ellipse (≥ 5 points)")):
            ttk.Radiobutton(r, text=txt, value=t, variable=self.ball_tool,
                            command=self.on_ball_change).pack(side="left", padx=4)
        ttk.Label(g, foreground="gray", wraplength=330, justify="left", text=(
            "Click points on the edge of the scar, spread all around it. Drag a point to move it, "
            "right click = remove the last point.")).pack(anchor="w", pady=(4, 2))
        r = ttk.Frame(g); r.pack(fill="x")
        ttk.Button(r, text="Undo point", command=self.ball_undo).pack(side="left")
        ttk.Button(r, text="Clear outline", command=self.ball_clear).pack(side="left", padx=4)
        ttk.Label(g, textvariable=self.ball_info, font=("Consolas", 9), justify="left").pack(anchor="w", pady=(4, 0))
        v = ttk.LabelFrame(f, text="3D ball (right panel)", padding=4); v.pack(fill="x", pady=(6, 0))
        r = ttk.Frame(v); r.pack(fill="x")
        ttk.Label(r, text="colours 0 to").pack(side="left")
        e = ttk.Entry(r, textvariable=self.ball_vmax, width=6); e.pack(side="left", padx=2)
        ttk.Label(r, text="µm").pack(side="left")
        ttk.Button(r, text="3D window / thesis figure…", command=self.open_3d).pack(side="right")
        e.bind("<Return>", lambda ev: self._ball_vmax_changed()); e.bind("<FocusOut>", lambda ev: self._ball_vmax_changed())
        ttk.Label(v, foreground="gray", wraplength=330, justify="left", text=(
            "jet: 0 µm = unworn (dark red) … deep (dark blue). Empty = deepest point of this ball. "
            "Enter the same value for all balls (e.g. 140) to compare them on one scale.")).pack(anchor="w", pady=(2, 0))
        k = ttk.LabelFrame(f, text="Wear volume V for k = V / (F·s)", padding=4); k.pack(fill="x", pady=(6, 0))
        for v, txt in (("d", "from scar diameter d (formula)"), ("3d", "from 3D data (sphere ↔ scar plane)")):
            ttk.Radiobutton(k, text=txt, value=v, variable=self.k_from, command=self.on_ball_change).pack(anchor="w")
        ttk.Label(k, foreground="gray", wraplength=330, justify="left", text=(
            "d = (d1 + d2)/2,  h = R − √(R² − (d/2)²),  V = πh²(3R − h)/3,  R = D/2\n"
            "Ball diameter D: tab 2 (test parameters). Gap scar ↔ unworn ring: Settings.")).pack(anchor="w", pady=(2, 0))
        return f

    def on_ball_change(self):
        self.save(); self.compute()

    def ball_undo(self):
        if self.ball_pts:
            self.ball_pts.pop(); self.save(); self.draw_overlay(); self._compute_later()

    def _compute_later(self, ms=120):
        """Ball clicks: calculate in the background (a large image takes ~1 s) - clicking goes on."""
        if self._cjob:
            self.after_cancel(self._cjob)
        self._cjob = self.after(ms, self._compute_now)

    def _compute_now(self):
        self._cjob = None
        if self.img is not None and self.method.get() == "ball":
            self.compute_ball(background=True)

    def _bvmax(self):
        try:
            v = float(self.ball_vmax.get().replace(",", "."))
            return v if v > 0 else None
        except ValueError:
            return None

    def _ball_vmax_changed(self):
        save_config(ball_vmax=self.ball_vmax.get().strip())
        if self.method.get() == "ball" and self.ball_res is not None:
            self._ball_panel()

    def _ball_panel(self):
        try:
            b3.panel(self.fig_res, self.key, self.img, self.ball_res, vmax=self._bvmax())
        except Exception:
            traceback.print_exc()
            bs.plot_ball(self.fig_res, self.key, self.img, self.ball_res, show_map=False)
        self.cv_res.draw_idle()

    def ball_clear(self):
        if self.ball_pts:
            self.ball_pts = []; self.save(); self.compute()

    def ball_press(self, ev):
        if ev.button == 3:
            self.ball_undo(); return
        if ev.button != 1:
            return
        for i, (x, y) in enumerate(self.ball_pts):           # grab an existing point
            X, Y = self.ax_img.transData.transform((x, y))
            if (X - ev.x) ** 2 + (Y - ev.y) ** 2 < 81:
                self.ball_drag = i; return
        self.ball_pts.append([float(ev.xdata), float(ev.ydata)]); self.save(); self.draw_overlay(); self._compute_later()

    def draw_ball_overlay(self, ax):
        for x, y in self.ball_pts:
            self._art += ax.plot(x, y, "o", ms=6, mfc="none", mec="yellow", mew=1.5)
        g = bs.fit_shape(self.ball_tool.get(), self.ball_pts)
        if g is None:
            return
        o = bs.outline(g); self._art += ax.plot(o[:, 0], o[:, 1], color="lime", lw=1.3)
        for grow in (self._gap(), self._gap() + bs.RING_MM):
            o = bs.outline(g, grow=grow); self._art += ax.plot(o[:, 0], o[:, 1], color="cyan", lw=0.9, ls="--")
        self._art += ax.plot(g["cx"], g["cy"], "+", color="lime", ms=10)

    def _run_ball(self, img, b):
        p = self.params(); D = p["D_ball_mm"]
        return bs.analyse_ball(img, b.get("tool", "circle"), b.get("pts", []), R_ball_mm=D / 2 if D else None,
                               F_N=p["F_N"], s_m=sliding_distance(p), gap=self._gap(), k_from=b.get("k_from", "d"))

    def _ball_args(self):
        p = self.params(); D = p["D_ball_mm"]
        return dict(tool=self.ball_tool.get(), pts=[list(q) for q in self.ball_pts], R_ball_mm=D / 2 if D else None,
                    F_N=p["F_N"], s_m=sliding_distance(p), gap=self._gap(), k_from=self.k_from.get())

    def _ball_bg(self):
        """Calculate in a background thread - the window stays responsive, clicking can go on.
        Points changed meanwhile -> calculate again with the newest points; the newest result is shown."""
        if self._bg is not None:
            self._bg_again = True; return
        import threading
        a = self._ball_args(); key, img = self.key, self.img; box = {}

        def work():
            try:
                box["r"] = bs.analyse_ball(img, a["tool"], a["pts"], R_ball_mm=a["R_ball_mm"], F_N=a["F_N"],
                                           s_m=a["s_m"], gap=a["gap"], k_from=a["k_from"])
            except Exception as e:                       # shown below (main thread)
                box["e"] = e
        th = self._bg = threading.Thread(target=work, daemon=True); th.start()
        self.set_status("Calculating … (you can go on clicking)")

        def poll():
            if th.is_alive():
                self.after(40, poll); return
            self._bg = None
            if key != self.key or img is not self.img or self.method.get() != "ball":
                self._bg_again = False; return             # another image meanwhile: result not needed
            if self._bg_again or a != self._ball_args():
                self._bg_again = False; self._ball_bg(); return
            self.res = None; self.txt.config(text="")
            if "e" in box:
                self.ball_res = None; e = box["e"]
                self.fig_res.clear(); self.txt.config(text=f"! {e}"); self.set_status(str(e))
            else:
                self.ball_res = box["r"]; self._show_ball(box["r"])
            self.update_results(); self.cv_res.draw_idle(); self.draw_overlay()
        self.after(40, poll)

    def _flush_ball(self):
        """Before saving: finish a pending / running ball calculation (the result must match the points)."""
        if self._cjob:
            self.after_cancel(self._cjob); self._cjob = None
        if self._bg is not None:
            self._bg.join(); self._bg = None; self._bg_again = False
        if self.method.get() == "ball" and self.img is not None:
            self.compute_ball()

    def _show_ball(self, r):
        self._show_res("2d"); self._ball_panel()
        n = len(self.ball_pts)
        self.txt.config(text=bs.result_text(r))
        self.ball_info.set(f"{n} points   d1 = {r['d1_mm']*1e3:.1f} µm   d2 = {r['d2_mm']*1e3:.1f} µm")
        V = r["V_mm3"]
        self.set_status(f"{self.key}: d = {r['d_mm']*1e3:.1f} µm   "
                        + (f"V = {V:.5f} mm³" if V is not None else "V: -")
                        + ("" if r["R_fixed"] else "   ! enter the ball diameter D (tab 2)"))

    def compute_ball(self, background=False):
        if (background and self.img is not None
                and len(self.ball_pts) >= bs.NEED[self.ball_tool.get()]):
            return self._ball_bg()
        self.res = None; self.ball_res = None; self.fig_res.clear(); self.txt.config(text="")
        self._show_res("2d")
        if self.img is None:
            return
        tool = self.ball_tool.get(); n = len(self.ball_pts); need = bs.NEED[tool]
        self.ball_info.set(f"{n} point{'s' if n != 1 else ''}" + (f"  ({tool} needs ≥ {need})" if n < need else ""))
        if n < need:
            ax = self.fig_res.add_subplot(); ax.axis("off")
            ax.text(0.5, 0.5, "Outline the ball wear scar on the image:\nclick points on its edge\n\n"
                    "circle ≥ 3 points   ·   ellipse ≥ 5 points", ha="center", va="center", color="0.4",
                    fontsize=12, transform=ax.transAxes)
            self.update_results(); self.cv_res.draw_idle(); self.draw_overlay(); return
        self.config(cursor="watch"); self.set_status("Calculating …"); self.update_idletasks()
        try:
            r = self.ball_res = self._run_ball(self.img, {"tool": tool, "pts": self.ball_pts,
                                                          "k_from": self.k_from.get()})
            self._show_ball(r)
        except Exception as e:
            traceback.print_exc(); self.txt.config(text=f"! {e}"); self.set_status(str(e))
        finally:
            self.config(cursor="")
        self.update_results(); self.cv_res.draw_idle(); self.draw_overlay()

    def _ball_results(self, r, p):
        if not r:
            self.k_var.set("–"); self.res_info.set("outline the ball wear scar (circle / ellipse)"); return
        src = "from d" if r["k_from"] == "d" else "from 3D"
        lines = [(f"d = {r['d_mm']*1e3:.1f} µm   h = {r['h_mm']*1e3:.2f} µm   V = {r['V_mm3']:.5f} mm³ ({src})"
                  if r["V_mm3"] is not None else "V: not available (scar larger than the ball?)")]
        if "k_mm3_Nm" in r:
            self.k_var.set(self._fmt_k(r["k_mm3_Nm"]))
            lines.append(f"F = {p['F_N']:.4g} N    s = {p['s_m']:.5g} m  ({p['s_src']})    D = {2*r['R_ball_mm']:g} mm")
        else:
            self.k_var.set("–")
            miss = [n for n, ok in (("load F", p["F_N"]), ("sliding distance (v·t or s)", p["s_m"]),
                                    ("ball diameter D", p["D_ball_mm"])) if not ok]
            lines.append("missing: " + ", ".join(miss) if miss else "")
        self.res_info.set("\n".join(l for l in lines if l))

    # ---------------- save folder
    def _show_save_root(self):
        r = wta.SAVE_ROOT
        self.save_root_txt.set(f"{r}\n→ <folder>/<sample>/wear_analysis/" if r else
                               "next to the images:  <image folder>/wear_analysis/")

    def choose_save_root(self):
        d = filedialog.askdirectory(title="Folder for the measurements (one subfolder per sample)",
                                    initialdir=str(wta.SAVE_ROOT or load_config().get("last_dir") or Path.home()),
                                    mustexist=False)
        if d:
            pd_ = Path(d)
            # a SAMPLE folder chosen by mistake (contains wear_analysis or is named like an open sample)
            # would put every sample inside it ("results/1.1/1.2/...")
            if (pd_ / "wear_analysis").is_dir() or pd_.name in self.samples:
                a = messagebox.askyesnocancel(
                    "Save folder", f"'{pd_.name}' looks like the folder of ONE sample.\n"
                    "The save folder should be the folder that CONTAINS the sample folders.\n\n"
                    f"Yes = use the parent folder instead:\n{pd_.parent}\n"
                    f"No = use '{pd_.name}' anyway")
                if a is None:
                    return
                if a:
                    d = str(pd_.parent)
            self.set_save_root(d)

    def set_save_root(self, new):
        """Switch the save folder; offer to copy the measurements of the open samples."""
        import shutil
        new = Path(new) if new else None
        if (new and wta.SAVE_ROOT and Path(wta.SAVE_ROOT) == new) or (new is None and wta.SAVE_ROOT is None):
            return
        if not self.confirm_leave():                       # unsaved changes: saved to the OLD folder
            return
        old = {s: wta.analysis_dir(s) for s in self.samples}
        wta.SAVE_ROOT = new
        moves = [(old[s], wta.analysis_dir(s)) for s in self.samples
                 if old[s].is_dir() and any(old[s].iterdir()) and not wta.analysis_dir(s).exists()]
        if moves and messagebox.askyesno(
                "Save folder", f"Copy the existing measurements of {len(moves)} sample(s) to the new place?\n\n"
                "Yes = copy (the old files stay)\nNo = start empty there"):
            for a, b in moves:
                shutil.copytree(a, b)
        save_config(save_root=str(new) if new else None)
        self._show_save_root(); self._fill_images() if self.samples else None
        if self.key:                                       # reload the measurement from the new place
            k, self.key = self.key, None; self.load_key(k)
        self.set_status("Measurements are now saved " + (f"in {new}" if new else "next to the images") + ".")

    def open_compare(self):
        """Bar chart of k (mean ± sd) of several samples from their test_params.json files."""
        import compare_k
        cur = [str(params_file(sm)) for sm in self.samples if params_file(sm).exists()]
        try:
            compare_k.CompareWindow(self, lang=self._lang(), files=cur)   # the open samples are added already
        except Exception as e:
            traceback.print_exc(); messagebox.showerror("Compare samples", str(e))

    def _lang(self):
        return "de" if self.fig_lang.get().startswith("Deutsch") else "en"

    def open_3d(self):
        """Rotatable 3D surface of the current image, levelled to the baseline."""
        if self.img is None:
            self.set_status("Choose an image first."); return
        import view_3d

        if self.method.get() == "ball":
            if self.ball_res is None:
                self.set_status("Outline the wear scar first (circle ≥ 3 / ellipse ≥ 5 points)."); return
            try:
                b3.open_window(self, self.key, self.img, self.ball_res, vmax=self._bvmax(), lang=self._lang(),
                               save_dir=wta.analysis_dir(self.key.split("/")[0]))
            except Exception as e:
                traceback.print_exc(); messagebox.showerror("3D view", str(e))
            return

        def source():
            m = self.method.get(); res = None
            if m == "area" and self.res is not None:
                res = self.res
            elif m == "ball" and self.ball_res is not None:      # ball: heights relative to the flat scar
                res = {"h3d": bs.height_rel_plane(self.img, self.ball_res), "track": self.ball_res["track"]}
                res["sphere"] = bs.sphere_mesh(self.img, self.ball_res)     # complete ball (transparent)
            return (self.key, self.img, res, self.lines if m == "line" else None)
        try:
            k, img, res, lines = source()
            view_3d.View3D(self, k, img, res=res, lines=lines, source=source)
        except Exception as e:
            traceback.print_exc(); messagebox.showerror("3D view", str(e))

    def open_out(self):
        sample = self.sample_var.get() or (self.key.split("/")[0] if self.key else None)
        if sample:
            import os, subprocess, sys
            d = out_dir(sample) / "volume_3d"; d.mkdir(exist_ok=True)
            if sys.platform.startswith("win"):
                os.startfile(d)
            else:
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(d)])


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    try:
        app = App()
        def _cb_error(*e):
            traceback.print_exception(*e)
            try:
                app.config(cursor="")
                app.set_status(f"! Error: {e[1]}" + (f"   (details: {LOG})" if getattr(sys, "frozen", False) else ""))
            except Exception:
                pass
        app.report_callback_exception = _cb_error
        if os.environ.get("CLSM_AUTOLOAD"):          # test hook: CLSM_AUTOLOAD=<path to an opened .vk4>
            app.after(800, lambda: app.load_key(app.key_of(os.environ["CLSM_AUTOLOAD"])
                                                or os.environ["CLSM_AUTOLOAD"]))
        app.mainloop()
    except Exception:
        traceback.print_exc()
        raise
