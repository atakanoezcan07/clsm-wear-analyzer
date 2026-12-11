"""
Line method (5 profiles per image) vs. area method (3D, baseline set by hand) for one sample.

Uses the saved measurements of the CLSM Wear Analyzer (same functions as the app):
  line:  <save>/wear_analysis/selections.json  (lines + surface points), band from the app default (5 px)
  area:  <save>/wear_analysis/wear_rates.csv  (method = area)
k = A * 2*pi*R / (F * s)

usage:  python compare_line_area.py <save_root> <sample> <folder with the .vk4 files> [--R 3] [--F 30] [--s 540] [--lang en]
output: <save_root>/<sample>/wear_analysis/thesis_figs/  <sample>_lines_<img>.*,  <sample>_k_line_vs_area.*,
        <sample>_line_vs_area.csv
"""
import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
import clsm_core as wta
import thesis_style as ts
import thesis_figs as tf
import track_edges as te_
import wear_volume_3d as v3
from line_method import line_entry, lines_summary

ap = argparse.ArgumentParser()
ap.add_argument("save_root"); ap.add_argument("sample"); ap.add_argument("vk4_folder")
ap.add_argument("--R", type=float, default=3.0); ap.add_argument("--F", type=float, default=30.0)
ap.add_argument("--s", type=float, default=540.0); ap.add_argument("--band", type=int, default=5)
ap.add_argument("--lang", default="en")
a = ap.parse_args()
wta.SAVE_ROOT = Path(a.save_root); wta.FOLDERS[a.sample] = Path(a.vk4_folder)
smp = a.sample
adir = wta.analysis_dir(smp); out = adir / "thesis_figs"; out.mkdir(parents=True, exist_ok=True)
kf = 2 * math.pi * a.R / (a.F * a.s)

area = pd.read_csv(adir / "wear_rates.csv", encoding="utf-8-sig", dtype={"image": str})
area = area[area["method"] == "area"].set_index("image")
vsel_f = adir / "volume_3d_selections.json"
vsel = json.loads(vsel_f.read_text(encoding="utf-8")) if vsel_f.exists() else {}


def area_from_entry(key, img):
    """Area method from the saved arcs + baseline (same steps as the app's _run), if no saved row."""
    e = vsel.get(key)
    if not e:
        return None
    edges = te_.normalise(e.get("track_edges")); poly = te_.track_polygon(edges, img["extent"])
    if poly is None:
        return None
    _, ref_mask, _ = v3.arc_regions(img["z"].shape, poly, img["px"], img["py"], float(e.get("gap_mm", 0.05) or 0.0),
                                    float(e.get("band_mm", v3.BAND_MM) or 0.0))
    r = v3.analyse_3d(img, [], order=1, thr_hi=e.get("thr_hi"), thr_lo=e.get("thr_lo"),
                      R_track_mm=a.R, F_N=a.F, s_m=a.s, track_poly=poly, ref_mask=ref_mask,
                      base_off_um=0.0)
    w = v3.wear_rate(r["A_mean_mm2"], r["A_sd_mm2"], a.R, a.F, a.s)
    return dict(A_mm2=r["A_mean_mm2"], A_sd_mm2=r["A_sd_mm2"], k_mm3_Nm=w["k_mm3_Nm"], k_sd_mm3_Nm=w["k_sd_mm3_Nm"])


sel = wta.load_sel(smp)
rows = []
for key in sorted(k for k in sel if not k.endswith("ball")):
    img_name = key.split("/")[-1]
    img = wta.load_image(key)
    lines, surf = line_entry(smp, key)
    r = lines_summary(img, lines, surf, a.band)
    if r is None:
        continue
    row = dict(image=img_name, n_lines=r["n_lines"], A_line_mm2=r["A_mean_mm2"], A_line_sd_mm2=r["A_sd_mm2"],
               k_line=r["A_mean_mm2"] * kf, k_line_sd=r["A_sd_mm2"] * kf,
               **{f"A_line{p['line']}_mm2": p["A_mm2"] for p in r["per_line"]})
    ar = area.loc[img_name] if img_name in area.index else area_from_entry(key, img)
    if ar is not None:
        row["area_from"] = "wear_rates.csv" if img_name in area.index else "volume_3d_selections.json"
        row.update(A_area_mm2=ar["A_mm2"], A_area_sd_mm2=ar["A_sd_mm2"], k_area=ar["k_mm3_Nm"],
                   k_area_sd=ar["k_sd_mm3_Nm"])
        row["diff_pct"] = 100 * (row["k_line"] - row["k_area"]) / row["k_area"]
    rows.append(row)
    tf.line_track(key, img, lines, out / f"{smp}_lines_{img_name}", a.lang)
df = pd.DataFrame(rows)
df.to_csv(out / f"{smp}_line_vs_area.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 200)
print(df[["image", "n_lines", "A_line_mm2", "A_line_sd_mm2", "k_line", "A_area_mm2", "k_area", "diff_pct"]])
for m in ("line", "area"):
    v = df[f"k_{m}"].dropna()
    print(m, "mean k", v.mean(), "sd", v.std(ddof=1))

# k comparison: grouped bars per image + sample mean, error bars = SD
L = "en" == a.lang
with ts.style():
    fig = Figure(figsize=ts.figsize(1.0, 65), layout="constrained"); ax = fig.add_subplot()
    labels = [f"{'Image' if L else 'Bild'} {i}" for i in df["image"]] + [("Mean" if L else "Mittelwert")]
    x = np.arange(len(labels)); w = 0.36
    for j, (m, col, name) in enumerate((("line", ts.ORANGE, "Line method (5 profiles)" if L else "Linienmethode (5 Profile)"),
                                        ("area", ts.BLUE, "Area method (3D)" if L else "Flächenmethode (3D)"))):
        v = list(df[f"k_{m}"] * 1e6) + [df[f"k_{m}"].mean() * 1e6]
        e = list(df[f"k_{m}_sd"] * 1e6) + [df[f"k_{m}"].std(ddof=1) * 1e6]
        ax.bar(x + (j - 0.5) * w, v, w, color=col, label=name, yerr=e, capsize=3,
               error_kw=dict(lw=0.8, capthick=0.8))
    ax.set_xticks(x, labels); ax.tick_params(axis="x", direction="out", top=False)
    ax.set_ylabel("k (10$^{-6}$ mm³/(N·m))")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.05)
    for p in ts.save(fig, out / f"{smp}_k_line_vs_area", a.lang):
        print(p)
