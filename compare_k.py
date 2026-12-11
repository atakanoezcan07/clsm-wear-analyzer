"""
Compare samples: bar chart of the specific wear rate k (mean ± standard deviation) per sample.

Input: test_params.json files (one per sample, <sample>/wear_analysis/test_params.json), written by
"Save measurement". Each holds the k of every saved image ("results").
  k of a sample   = mean of its images (disk: area/line images, ball: ball images - kept apart)
  error bar       = standard deviation between the images (n >= 2)
                    n = 1: the spread within that one image (marked * - not a real repeatability)
"""
import json
import re
from pathlib import Path

import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import thesis_style as ts

KIND = {"disk": ("Disk", "Scheibe"), "ball": ("Ball", "Kugel")}
PREFS = Path.home() / ".clsm_wear_analyzer_compare.json"      # remembered figure edits

DEFAULT_OPT = dict(show_n=True, show_err=True, show_legend=True, hatch=True, xlabel="", ylabel="",
                   leg_disk="", leg_ball="", ymax="", labels={}, order=[], hidden=[])


def caption_default(lang):
    return ("Spezifische Verschleißrate k der Proben (Mittelwert ± Standardabweichung der Messpositionen)"
            if lang == "de" else
            "Specific wear rate k of the samples (mean ± standard deviation of the measured positions)")


def load_prefs():
    try:
        return {**DEFAULT_OPT, **json.loads(PREFS.read_text())}
    except Exception:
        return dict(DEFAULT_OPT)


def _natural(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def sample_name(path):
    p = Path(path)
    return p.parent.parent.name if p.parent.name == "wear_analysis" else p.parent.name


def load(path):
    """One test_params.json -> {"disk": [...], "ball": [...]} lists of image entries with k."""
    d = json.loads(Path(path).read_text())
    out = {"disk": [], "ball": []}
    for key, e in (d.get("results") or {}).items():
        if isinstance(e, dict) and e.get("k_mm3_Nm"):
            out["ball" if e.get("method") == "ball" else "disk"].append(dict(e, image=key))
    return out


def summary(name, entries):
    k = np.array([e["k_mm3_Nm"] for e in entries], float)
    if len(k) >= 2:
        sd, src = float(k.std(ddof=1)), "between images"
    else:
        sd = float(entries[0].get("k_sd_mm3_Nm") or 0.0)
        src = "within 1 image *" if sd > 0 else "no sd (1 image)"
    F = sorted({e.get("F_N") for e in entries if e.get("F_N") is not None})
    s = sorted({e.get("s_m") for e in entries if e.get("s_m") is not None})
    return dict(sample=name, n=len(k), k_mean=float(k.mean()), k_sd=sd, sd_from=src,
                F_N=", ".join(f"{v:g}" for v in F), s_m=", ".join(f"{v:g}" for v in s),
                images=", ".join("/".join(e["image"].split("/")[1:]) for e in entries))


def plot(fig, rows, lang="en", opt=None):
    """Grouped bars: samples on x, disk (blue) / ball (orange), error bar = ± sd.
    opt: what to show + own texts (see DEFAULT_OPT); opt["order"] = samples shown, in this order."""
    o = {**DEFAULT_OPT, **(opt or {})}
    fig.clear()
    ax = fig.add_subplot()
    avail = sorted({r["sample"] for r in rows}, key=_natural)
    names = [n for n in o["order"] if n in avail] if o["order"] else avail
    rows = [r for r in rows if r["sample"] in names]
    kinds = [k for k in ("disk", "ball") if any(r["kind"] == k for r in rows)]
    if not rows:
        ax.axis("off"); ax.text(0.5, 0.5, "Add test_params.json files" if not avail else "No sample selected",
                                ha="center", va="center", transform=ax.transAxes, color="0.4"); return
    top = max(r["k_mean"] + (r["k_sd"] if o["show_err"] else 0) for r in rows)
    try:
        ymax_user = float(str(o["ymax"]).replace(",", "."))
    except ValueError:
        ymax_user = None
    e = int(np.floor(np.log10(top))); f = 10.0 ** e
    w = 0.7 / len(kinds); de = lang == "de"; done = set()
    leg = {"disk": o["leg_disk"] or KIND["disk"][de], "ball": o["leg_ball"] or KIND["ball"][de]}
    for j, kd in enumerate(kinds):
        col = ts.BLUE if kd == "disk" else ts.ORANGE
        for i, nm in enumerate(names):
            r = next((r for r in rows if r["sample"] == nm and r["kind"] == kd), None)
            if r is None:
                continue
            x = i + (j - (len(kinds) - 1) / 2) * w
            lab = leg[kd] if kd not in done else None; done.add(kd)
            single = r["n"] == 1 and o["hatch"]
            ax.bar(x, r["k_mean"] / f, w * 0.92, color=col, zorder=2, hatch="//" if single else None,
                   edgecolor="white" if single else col, lw=0, label=lab)
            if o["show_err"] and r["k_sd"] > 0:
                ax.errorbar(x, r["k_mean"] / f, yerr=r["k_sd"] / f, fmt="none", ecolor="black",
                            elinewidth=1.0, capsize=4, capthick=1.0, zorder=3)
            if o["show_n"]:
                ax.text(x, (r["k_mean"] + (r["k_sd"] if o["show_err"] else 0)) / f + 0.02 * top / f,
                        f"n = {r['n']}", ha="center", va="bottom", fontsize=ts.FONT_PT - 2)
    ax.set_xticks(range(len(names)), [o["labels"].get(n) or n for n in names])
    ax.tick_params(axis="x", top=False, length=0)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylim(0, ymax_user if ymax_user else top / f * (1.2 if o["show_n"] else 1.1))
    ax.set_xlabel(o["xlabel"] if o["xlabel"] else ("Probe" if de else "Sample"))
    ax.set_ylabel(o["ylabel"] if o["ylabel"] else f"k (10$^{{{e}}}$ mm³/(N·m))")
    if len(kinds) > 1 and o["show_legend"]:                 # solid patches (not the hatch of a 1-image bar)
        from matplotlib.patches import Patch
        ax.legend([Patch(color=ts.BLUE if k == "disk" else ts.ORANGE) for k in kinds], [leg[k] for k in kinds],
                  loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)


class CompareWindow(tk.Toplevel):
    def __init__(self, master, lang="en", files=()):
        super().__init__(master)
        self.title("Compare samples - specific wear rate k"); self.geometry("1320x760")
        self.lang = lang; self.files = []; self._job = None
        p = load_prefs()
        self.v = {k: tk.BooleanVar(value=bool(p[k])) for k in ("show_n", "show_err", "show_legend", "hatch")}
        self.t = {k: tk.StringVar(value=str(p[k])) for k in ("xlabel", "ylabel", "leg_disk", "leg_ball", "ymax")}
        self._labels = dict(p.get("labels") or {}); self._order0 = list(p.get("order") or [])
        self._hidden = set(p.get("hidden") or [])

        bar = ttk.Frame(self, padding=4); bar.pack(side="top", fill="x")
        ttk.Button(bar, text="Add test_params.json…", command=self.add).pack(side="left")
        ttk.Button(bar, text="Remove last", command=self.remove_last).pack(side="left", padx=4)
        ttk.Button(bar, text="Clear", command=self.clear).pack(side="left")
        self.show = tk.StringVar(value="disk + ball")
        ttk.Label(bar, text="   show").pack(side="left")
        cb = ttk.Combobox(bar, textvariable=self.show, values=("disk + ball", "disk", "ball"), width=11,
                          state="readonly"); cb.pack(side="left", padx=4)
        cb.bind("<<ComboboxSelected>>", lambda e: self.redraw())
        ttk.Button(bar, text="Save CSV…", command=self.save_csv).pack(side="right")
        ttk.Button(bar, text="Save thesis figure…", command=self.save_fig).pack(side="right", padx=4)

        body = ttk.Frame(self); body.pack(side="top", fill="both", expand=True)
        ed = ttk.LabelFrame(body, text="Edit figure", padding=6); ed.pack(side="right", fill="y", padx=(0, 4))
        main = ttk.Frame(body); main.pack(side="left", fill="both", expand=True)
        for k, txt in (("show_n", "show  n = …  above the bars"), ("show_err", "error bars (± sd)"),
                       ("show_legend", "legend (disk / ball)"), ("hatch", "hatch bars with only 1 image")):
            ttk.Checkbutton(ed, text=txt, variable=self.v[k], command=self.changed).pack(anchor="w")
        g = ttk.Frame(ed); g.pack(fill="x", pady=(6, 0))
        for i, (k, txt) in enumerate((("xlabel", "x axis label"), ("ylabel", "y axis label"),
                                      ("leg_disk", "legend: disk"), ("leg_ball", "legend: ball"),
                                      ("ymax", "y max (axis units)"))):
            ttk.Label(g, text=txt).grid(row=i, column=0, sticky="w", pady=1)
            en = ttk.Entry(g, textvariable=self.t[k], width=26); en.grid(row=i, column=1, padx=4, pady=1)
            en.bind("<KeyRelease>", lambda e: self.changed())
        ttk.Label(ed, text="(empty = automatic)", foreground="gray").pack(anchor="w")
        ttk.Label(ed, text="Samples - one per line:  folder = label\n"
                  "order = line order;  delete a line = hide the sample", justify="left").pack(anchor="w", pady=(8, 0))
        self.samples_txt = tk.Text(ed, width=34, height=8, font=("Menlo", 11), undo=True)
        self.samples_txt.pack(fill="x"); self.samples_txt.bind("<KeyRelease>", lambda e: self.changed())
        ttk.Button(ed, text="Reset samples (all, default names)", command=self.reset_samples).pack(fill="x", pady=(2, 0))
        ttk.Label(ed, text="Caption (saved as .caption.txt - for Word,\n'Beschriftung Abbildung', below the figure)",
                  justify="left").pack(anchor="w", pady=(8, 0))
        self.cap_txt = tk.Text(ed, width=34, height=5, wrap="word", font=("Helvetica", 11), undo=True)
        self.cap_txt.pack(fill="x"); self.cap_txt.insert("1.0", p.get("caption_" + lang) or caption_default(lang))
        self.cap_txt.bind("<KeyRelease>", lambda e: self.changed(redraw=False))
        ttk.Button(ed, text="Reset caption", command=self.reset_caption).pack(fill="x", pady=(2, 0))
        ttk.Button(ed, text="Reset all edits", command=self.reset_all).pack(fill="x", pady=(10, 0))

        with ts.style():
            self.fig = Figure(figsize=ts.figsize(1.0, 75), layout="constrained")
        self.cv = FigureCanvasTkAgg(self.fig, master=main)
        self.cv.get_tk_widget().pack(side="top", fill="both", expand=True)
        self.tbl = ttk.Treeview(main, columns=("sample", "kind", "n", "k", "sd", "from", "F", "s", "images"),
                                show="headings", height=6)
        for c, t, w in (("sample", "sample", 80), ("kind", "", 45), ("n", "n", 35), ("k", "k mm³/(N·m)", 90),
                        ("sd", "± sd", 80), ("from", "sd from", 110), ("F", "F (N)", 55), ("s", "s (m)", 55),
                        ("images", "images", 250)):
            self.tbl.heading(c, text=t); self.tbl.column(c, width=w, anchor="w")
        self.tbl.pack(side="top", fill="x", padx=4)
        self.note = tk.StringVar()
        ttk.Label(main, textvariable=self.note, foreground="gray", padding=4, wraplength=860,
                  justify="left").pack(side="top", fill="x")
        self.rows = []
        self._add_paths(files)

    # ---------------- edits
    def opt(self):
        o = {k: v.get() for k, v in self.v.items()}; o.update({k: v.get().strip() for k, v in self.t.items()})
        order, labels = [], {}
        for line in self.samples_txt.get("1.0", "end").splitlines():
            if not line.strip():
                continue
            nm, _, lab = line.partition("=")
            nm = nm.strip(); order.append(nm)
            if lab.strip() and lab.strip() != nm:
                labels[nm] = lab.strip()
        o["order"], o["labels"] = order, labels
        return o

    def changed(self, redraw=True):
        if self._job:
            self.after_cancel(self._job)
        self._job = self.after(350, lambda: self._apply(redraw))

    def _apply(self, redraw):
        self._job = None
        o = self.opt()
        self._labels.update(o["labels"])
        self._hidden = (self._hidden - set(o["order"])) | (getattr(self, "_known", set()) - set(o["order"]))
        try:
            PREFS.write_text(json.dumps({**{k: o[k] for k in DEFAULT_OPT if k not in ("order", "hidden")},
                                         "labels": self._labels, "order": o["order"],
                                         "hidden": sorted(self._hidden),
                                         "caption_" + self.lang: self.cap_txt.get("1.0", "end").strip()},
                                        indent=2, ensure_ascii=False))
        except OSError:
            pass
        if redraw:
            self.redraw(sync=False)

    def _sync_samples(self):
        """Add new samples to the sample list (keeps the user's lines, order and labels)."""
        avail = sorted({r["sample"] for r in self._rows()}, key=_natural)
        have = [l.partition("=")[0].strip() for l in self.samples_txt.get("1.0", "end").splitlines() if l.strip()]
        if not have and self._order0:                         # first fill: last order used
            have = [n for n in self._order0 if n in avail]
            self.samples_txt.insert("1.0", "".join(f"{n} = {self._labels.get(n, n)}\n" for n in have))
        new = [n for n in avail if n not in have and n not in getattr(self, "_hidden", set())]
        if new:
            if self.samples_txt.get("end-2c", "end-1c") not in ("", "\n"):
                self.samples_txt.insert("end-1c", "\n")
            self.samples_txt.insert("end-1c", "".join(f"{n} = {self._labels.get(n, n)}\n" for n in new))
        self._known = set(avail)

    def reset_samples(self):
        self.samples_txt.delete("1.0", "end"); self._order0 = []; self._labels = {}; self._hidden = set()
        self._sync_samples(); self.changed()

    def reset_caption(self):
        self.cap_txt.delete("1.0", "end"); self.cap_txt.insert("1.0", caption_default(self.lang)); self.changed(False)

    def reset_all(self):
        for k, v in self.v.items():
            v.set(DEFAULT_OPT[k])
        for v in self.t.values():
            v.set("")
        self.reset_caption(); self.reset_samples()

    # ---------------- data
    def add(self):
        fs = filedialog.askopenfilenames(parent=self, title="Select test_params.json of the samples (several)",
                                         filetypes=[("test parameters + k", "test_params.json"), ("JSON", "*.json")])
        self._add_paths(fs)

    def _add_paths(self, fs):
        bad = []
        for f in fs:
            if f in self.files:
                continue
            try:
                d = load(f)
            except Exception:
                bad.append(Path(f).name); continue
            if not d["disk"] and not d["ball"]:
                bad.append(f"{sample_name(f)} ({Path(f).name}: no saved k)"); continue
            self.files.append(f)
        if bad:
            messagebox.showwarning("Compare samples", "Skipped (no wear-rate results - press 💾 Save "
                                   "measurement with F and s entered):\n" + "\n".join(bad), parent=self)
        self.redraw()

    def remove_last(self):
        if self.files:
            self.files.pop(); self.redraw()

    def clear(self):
        self.files = []; self.samples_txt.delete("1.0", "end"); self.redraw()

    def _rows(self):
        rows, seen = [], {}
        for f in self.files:
            nm = sample_name(f); seen[nm] = seen.get(nm, 0) + 1
            if seen[nm] > 1:
                nm = f"{nm} ({seen[nm]})"                  # same folder name twice
            d = load(f)
            for kd in ("disk", "ball"):
                if d[kd] and self.show.get() in ("disk + ball", kd):
                    rows.append(dict(summary(nm, d[kd]), kind=kd, file=f))
        return rows

    def redraw(self, sync=True):
        if sync:
            self._sync_samples()
        self.rows = self._rows(); o = self.opt()
        with ts.style():
            plot(self.fig, self.rows, self.lang, o)
            ts.decimal_comma(self.fig, self.lang)
        self.cv.draw_idle()
        self.tbl.delete(*self.tbl.get_children())
        shown = set(o["order"]) if o["order"] else None
        for r in sorted(self.rows, key=lambda r: (_natural(r["sample"]), r["kind"])):
            self.tbl.insert("", "end", values=(r["sample"] + ("" if shown is None or r["sample"] in shown
                                                              else "  (hidden)"), r["kind"], r["n"],
                                               f"{r['k_mean']:.3e}", f"{r['k_sd']:.2e}", r["sd_from"],
                                               r["F_N"], r["s_m"], r["images"]))
        loads = {r["F_N"] for r in self.rows}
        self.note.set("Bars = mean of the saved images of each sample, error bars = ± standard deviation between "
                      "the images.  Hatched bar: only 1 image - its error bar is the spread within that image, "
                      "not the repeatability.")
        if len(loads) > 1:
            self.note.set(self.note.get() + "  ! Different loads F: " + " / ".join(sorted(loads))
                          + " N - compare k at the same load.")

    # ---------------- output
    def save_fig(self):
        if not self.rows:
            return
        f = filedialog.asksaveasfilename(parent=self, title="Save thesis figure (PNG + PDF + SVG)",
                                         initialfile="k_comparison", defaultextension=".png",
                                         filetypes=[("PNG + PDF + SVG", "*.png")])
        if not f:
            return
        o = self.opt(); n = len(o["order"]) or len({r["sample"] for r in self.rows})
        with ts.style():
            fig = Figure(figsize=ts.figsize(min(1.0, 0.4 + 0.1 * n), 65), layout="constrained")
            plot(fig, self.rows, self.lang, o)
            paths = ts.save(fig, Path(f).with_suffix(""), self.lang)
        cap = self.cap_txt.get("1.0", "end").strip()
        Path(f).with_suffix(".caption.txt").write_text(cap + "\n", encoding="utf-8")
        messagebox.showinfo("Thesis figure", "Saved:\n" + "\n".join(map(str, paths))
                            + f"\n\nCaption (Word, 'Beschriftung Abbildung'):\n{cap}"
                            + ("" if ts.font_ok() else f"\n\n! Myriad Pro not installed - {ts.font_name()} used."),
                            parent=self)

    def save_csv(self):
        if not self.rows:
            return
        import csv
        f = filedialog.asksaveasfilename(parent=self, title="Save table", initialfile="k_comparison.csv",
                                         defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not f:
            return
        o = self.opt()
        cols = ["sample", "label", "kind", "n", "k_mean", "k_sd", "sd_from", "F_N", "s_m", "images", "file"]
        rows = [dict(r, label=o["labels"].get(r["sample"], r["sample"])) for r in self.rows
                if not o["order"] or r["sample"] in o["order"]]
        with open(f, "w", newline="", encoding="utf-8-sig") as fh:
            wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore"); wr.writeheader()
            wr.writerows(sorted(rows, key=lambda r: (o["order"].index(r["sample"]) if r["sample"] in o["order"]
                                                     else 999, r["kind"])))
        messagebox.showinfo("Saved", f, parent=self)
