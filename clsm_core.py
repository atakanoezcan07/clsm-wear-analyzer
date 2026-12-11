"""
Core functions of the CLSM Wear Analyzer (no GUI):
Keyence .vk4 reading, line profiles + cross-section area (Line method), storage of the line
selections (<sample>/wear_analysis/selections.json) and the export figures of the Line method.
"""
import json
import struct
import traceback
import warnings
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from scipy.ndimage import map_coordinates

_trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy >= 2 / < 2
DATA = None          # (old) one data folder with sample folders - only a fallback now
FOLDERS = {}         # group name -> folder of the .vk4 files the user opened (set by the app)
SAVE_ROOT = None     # None = save next to the images;  else <SAVE_ROOT>/<sample>/wear_analysis/


def folder(sample):
    """Folder of a group ("sample") - results are stored in <folder>/wear_analysis/."""
    if sample in FOLDERS:
        return FOLDERS[sample]
    return (DATA / sample) if DATA else Path(sample)


def vk4_path(key):
    """key = "<group>/<file name without .vk4>"."""
    sample, rest = key.split("/", 1)
    return folder(sample) / f"{rest}.vk4"
SUBSTRATE, WEAR = "black", "#FFD000"
LINE_COL, SEL_COL = "red", "#00BFFF"
PROF_SPAN_UM = 50.0      # height range shown in the live profile panel (µm)
TRACK_THRESH_UM = 1.0    # 3D volume: smoothed depth that marks the track (separates it from unworn roughness)


# ----------------------------------------------------------------------------- VK4 reading
def _u32(b, o):
    return struct.unpack_from("<I", b, o)[0]


def read_vk4(path, layer="height"):
    """Minimal Keyence VK4 reader (layout as in Gwyddion keyence.c)."""
    b = Path(path).read_bytes()
    if b[:4] != b"VK4_":
        raise ValueError(f"{path}: not a VK4 file")
    cond = struct.unpack_from("<45I", b, _u32(b, 12))
    meas = dict(x_pm=cond[42], y_pm=cond[43], z_pm=cond[44])
    o = _u32(b, 36) if layer == "height" else _u32(b, 24)
    w, h, bitdepth = struct.unpack_from("<3I", b, o)
    dt = {16: "<u2", 32: "<u4", 8: "u1"}[bitdepth]
    img = np.frombuffer(b, dt, w * h, o + 20 + 8 + 768).reshape(h, w).astype(np.float64)
    return img, meas


def vk4_size_mm(path):
    """Width and height (mm) of a VK4 image, reading only the header."""
    with open(path, "rb") as f:
        head = f.read(64)
        f.seek(_u32(head, 12)); cond = struct.unpack("<45I", f.read(180))
        f.seek(_u32(head, 36)); w, h = struct.unpack("<2I", f.read(8))
    return w * cond[42] * 1e-9, h * cond[43] * 1e-9


def load_image(key):
    raw, meas = read_vk4(vk4_path(key), "height")
    z = raw * meas["z_pm"] * 1e-6                 # µm
    z[raw == 0] = np.nan
    light, _ = read_vk4(vk4_path(key), "light")
    px, py = meas["x_pm"] * 1e-9, meas["y_pm"] * 1e-9   # mm / pixel
    step = max(1, max(light.shape) // 2000)
    disp = light[::step, ::step]
    vmin, vmax = np.percentile(disp, [0.5, 99.5])
    return dict(z=z, light=light, disp=disp, vmin=vmin, vmax=vmax, px=px, py=py,
                extent=(0, light.shape[1] * px, light.shape[0] * py, 0))


# ----------------------------------------------------------------------------- analysis
def extract_profile(img, line, band_px):
    px, py = img["px"], img["py"]
    x0, y0, x1, y1 = line
    c0, r0, c1, r1 = x0 / px, y0 / py, x1 / px, y1 / py
    L = np.hypot(c1 - c0, r1 - r0)
    if L < 2:
        return None
    t = np.linspace(0, 1, int(L) + 1)
    cc, rr = c0 + (c1 - c0) * t, r0 + (r1 - r0) * t
    nx, ny = -(r1 - r0) / L, (c1 - c0) / L
    offs = np.arange(band_px) - (band_px - 1) / 2
    stack = [map_coordinates(img["z"], [rr + o * ny, cc + o * nx], order=1, mode="constant", cval=np.nan)
             for o in offs]
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        prof = np.nanmean(stack, axis=0) if band_px > 1 else stack[0]
    return t * np.hypot(x1 - x0, y1 - y0), prof


def valid_surface(sp):
    return isinstance(sp, list) and len(sp) == 2 and all(isinstance(p, list) and len(p) == 2 for p in sp)


def analyse(s, prof, surf_pts):
    (s1, z1), (s2, z2) = sorted(surf_pts)
    if abs(s2 - s1) < 1e-9:
        return None
    dz = prof - (z1 + (z2 - z1) / (s2 - s1) * (s - s1))
    ok = np.isfinite(dz)
    between = (s >= s1) & (s <= s2) & ok
    below = between & (dz < 0)
    # every part of the profile below the surface line counts as wear (not only the
    # connected region around the deepest point)
    idx = np.flatnonzero(below)
    l, r = (int(idx[0]), int(idx[-1])) if idx.size else (0, 0)
    inside = below.copy()
    depth = np.where(below, -dz, 0.0)
    pile = np.where(between & ~inside & (dz > 0), dz, 0.0)
    return dict(dz=dz, inside=inside, edges=(s[l], s[r]), centre=(s[l] + s[r]) / 2,
                A_mm2=float(_trapz(depth, s) * 1e-3), pileup_mm2=float(_trapz(pile, s) * 1e-3),
                width_mm=float(s[r] - s[l]) if below.any() else 0.0, max_depth_um=float(depth.max()))


def volume_3d(img, lines, surf, band_px):
    """3D wear volume between the first and the last scan line of an image.

    Reference surface: the surface lines you set on every scan line (as 3D segments), joined by
    linear interpolation between neighbouring lines -> follows tilt and waviness of the sample.
    Region: the track band between the wear edges of the lines (works for straight and curved tracks).
    Every pixel of the height map inside the band that lies below the reference surface counts.
    Returns None if fewer than 2 lines have a surface."""
    from scipy.interpolate import griddata
    from matplotlib.path import Path as MPath
    px, py = img["px"], img["py"]
    rows = []
    for line, sp in zip(lines, surf):
        if not valid_surface(sp):
            continue
        res = extract_profile(img, line, band_px)
        if res is None:
            continue
        s, prof = res
        r = analyse(s, prof, sp)
        if r is None or r["width_mm"] <= 0:
            continue
        x0, y0, x1, y1 = line
        L = np.hypot(x1 - x0, y1 - y0); u = np.array([x1 - x0, y1 - y0]) / L
        (s1, z1), (s2, z2) = sorted(sp); k = (z2 - z1) / (s2 - s1)
        at = lambda q: np.array([x0, y0]) + q * u
        ss = np.linspace(max(0.0, s1), min(L, s2), 60)
        rows.append(dict(u=u, pe=(at(r["edges"][0]), at(r["edges"][1])), pc=at(r["centre"]),
                         ref=np.column_stack([x0 + ss * u[0], y0 + ss * u[1], z1 + k * (ss - s1)])))
    if len(rows) < 2:
        return None
    # make all lines point the same way and order them along the track
    u_ref = rows[0]["u"]
    for r in rows:
        if np.dot(r["u"], u_ref) < 0:
            r["pe"] = r["pe"][::-1]
    n_ref = np.array([-u_ref[1], u_ref[0]])
    rows.sort(key=lambda r: float(np.dot(r["pc"], n_ref)))
    poly = np.array([r["pe"][0] for r in rows] + [r["pe"][1] for r in rows[::-1]])
    centre = np.array([r["pc"] for r in rows])
    L_centre = float(np.sum(np.hypot(*np.diff(centre, axis=0).T)))
    ref_pts = np.vstack([r["ref"] for r in rows])
    # pixels inside the band (pixel (row, col) sits at x = col*px, y = row*py, as in extract_profile)
    H, W = img["z"].shape
    c0 = max(0, int(np.floor(poly[:, 0].min() / px))); c1 = min(W, int(np.ceil(poly[:, 0].max() / px)) + 1)
    r0 = max(0, int(np.floor(poly[:, 1].min() / py))); r1 = min(H, int(np.ceil(poly[:, 1].max() / py)) + 1)
    cc, rr = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1))
    X, Y = cc * px, rr * py
    inband = MPath(poly).contains_points(np.column_stack([X.ravel(), Y.ravel()])).reshape(X.shape)
    ref = np.full(X.shape, np.nan)
    ref[inband] = griddata(ref_pts[:, :2], ref_pts[:, 2], (X[inband], Y[inband]), method="linear")
    z = img["z"][r0:r1, c0:c1]
    depth = ref - z                                   # µm, > 0 = below the reference = worn
    valid = inband & np.isfinite(depth)
    worn = valid & (depth > 0)
    pix_area = px * py                                # mm²
    V = float(depth[worn].sum() * 1e-3 * pix_area)    # mm³
    pile = float(-depth[valid & (depth < 0)].sum() * 1e-3 * pix_area)
    n_band = int(inband.sum())
    # track only: smoothed depth > TRACK_THRESH_UM, largest connected region, holes filled
    # (leaves out roughness of the unworn surface that dips below the reference)
    from scipy import ndimage as nd
    ds = nd.gaussian_filter(np.where(valid, depth, 0.0), 8)
    m = ds > TRACK_THRESH_UM
    lab, n = nd.label(m)
    track = (nd.binary_fill_holes(lab == (np.argmax(nd.sum(m, lab, range(1, n + 1))) + 1)) & inband
             if n else np.zeros_like(m))
    V_tr = float(depth[track & worn].sum() * 1e-3 * pix_area)
    return dict(V_mm3=V, V_track_mm3=V_tr, pileup_mm3=pile, L_track_mm=L_centre,
                A_equiv_mm2=V / L_centre if L_centre > 0 else np.nan,
                A_track_equiv_mm2=V_tr / L_centre if L_centre > 0 else np.nan, track=track,
                band_area_mm2=n_band * pix_area,
                missing_pct=100.0 * (1 - valid.sum() / max(n_band, 1)),
                max_depth_um=float(np.nanmax(np.where(worn, depth, 0.0))),
                n_lines=len(rows), depth=np.where(inband, depth, np.nan),
                extent=(c0 * px, (c1 - 1) * px, (r1 - 1) * py, r0 * py), poly=poly, centre=centre)


def save_volume_fig(key, img, v, path=None, fig=None):
    """Depth map of the band (µm below the reference surface) on top of the laser image."""
    fig = fig or Figure(figsize=(8, 4.5), layout="constrained")
    fig.clear()
    ax = fig.add_subplot()
    ax.imshow(img["disp"], extent=img["extent"], cmap="gray", vmin=img["vmin"], vmax=img["vmax"])
    d = np.where(v["depth"] > 0, v["depth"], np.nan)
    m = ax.imshow(d, extent=v["extent"], cmap="inferno_r", vmin=0, vmax=np.nanpercentile(d, 99.5) if np.isfinite(d).any() else 1,
                  interpolation="nearest")
    ax.plot(*np.vstack([v["poly"], v["poly"][:1]]).T, "c-", lw=1)
    ax.plot(*v["centre"].T, "w--", lw=1)
    if v["track"].any():
        ex = v["extent"]; H, W = v["track"].shape
        ax.contour(np.linspace(ex[0], ex[1], W), np.linspace(ex[3], ex[2], H), v["track"].astype(float),
                   levels=[0.5], colors="lime", linewidths=1)
    fig.colorbar(m, ax=ax, label="depth below reference (µm)", shrink=0.85)
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)")
    ax.set_title(f"{key}:  L = {v['L_track_mm']:.3f} mm   V = {v['V_mm3']:.5f} mm³ (V/L = {v['A_equiv_mm2']:.5f} mm²)\n"
                 f"track only (green): V = {v['V_track_mm3']:.5f} mm³ (V/L = {v['A_track_equiv_mm2']:.5f} mm²)   "
                 f"missing {v['missing_pct']:.1f} %", fontsize=9)
    if path:
        fig.savefig(path, dpi=300)
    return fig


# ----------------------------------------------------------------------------- storage
def analysis_dir(sample):
    """Where the measurements of a sample are saved (not created)."""
    base = Path(SAVE_ROOT) / sample.replace("/", "_") if SAVE_ROOT else folder(sample)
    return base / "wear_analysis"


def out_dir(sample):
    d = analysis_dir(sample)
    d.mkdir(parents=True, exist_ok=True)
    return d


def sel_file(sample):
    return analysis_dir(sample) / "selections.json"


PROBLEMS = []        # (file, message) of damaged JSON files found while reading - the app shows them


def read_json(f):
    """Read a JSON file safely. Missing -> {}.  Damaged (e.g. cut off by a crash / sync conflict) -> the
    damaged file is kept as <name>.damaged-<time>.json, the last good copy (<name>.bak) is restored if there
    is one, and the problem is noted in PROBLEMS - it is never silently replaced by an empty file."""
    import time
    f = Path(f)
    if not f.exists():
        return {}
    try:
        d = json.loads(f.read_text(encoding="utf-8-sig"))
        return d if isinstance(d, dict) else {}
    except Exception as e:
        bad = f.with_name(f"{f.stem}.damaged-{time.strftime('%Y%m%d-%H%M%S')}{f.suffix}")
        try:
            f.replace(bad)
        except OSError:
            bad = f
        bak = f.with_name(f.name + ".bak")
        try:
            d = json.loads(bak.read_text(encoding="utf-8-sig"))
            write_json(f, d, backup=False)
            PROBLEMS.append((str(f), f"was damaged ({e}); restored from the backup {bak.name}. "
                                     f"Damaged copy: {bad.name}"))
            return d
        except Exception:
            PROBLEMS.append((str(f), f"is damaged ({e}) and there is no backup. Damaged copy kept as {bad.name}; "
                                     "its measurements are not loaded."))
            return {}


def write_json(f, obj, backup=True):
    """Write JSON atomically (temp file + rename: a crash never leaves half a file) and keep the
    previous version as <name>.bak."""
    import os
    import shutil
    f = Path(f); f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    if backup and f.exists():
        try:
            shutil.copy2(f, f.with_name(f.name + ".bak"))
        except OSError:
            pass
    os.replace(tmp, f)


def load_sel(sample):
    return read_json(sel_file(sample))


def save_entry(key, lines, surf):
    sample = key.split("/")[0]
    sel = load_sel(sample)
    if lines:
        sel[key] = {"lines": lines, "surface": surf}
    else:
        sel.pop(key, None)
    if sel or sel_file(sample).exists():
        write_json(sel_file(sample), sel)


# ----------------------------------------------------------------------------- export figures
def save_track_image(key, img, lines, canvas_mm, path):
    W, H = canvas_mm
    ext = img["extent"]
    cx, cy = ext[1] / 2, ext[2] / 2
    fig = Figure(figsize=(6.0, 6.0 * H / W))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img["light"], extent=ext, cmap="gray", vmin=img["vmin"], vmax=img["vmax"], interpolation="antialiased")
    ax.set_xlim(cx - W / 2, cx + W / 2); ax.set_ylim(cy + H / 2, cy - H / 2); ax.axis("off")
    for i, (x0, y0, x1, y1) in enumerate(lines):
        ax.plot([x0, x1], [y0, y1], "r-", lw=1.2)
        f = 0.06
        ax.text(x0 + f * (x1 - x0), y0 + f * (y1 - y0), str(i + 1), color="r", weight="bold", fontsize=10,
                ha="center", va="center", bbox=dict(boxstyle="circle,pad=0.2", fc="white", ec="r", lw=1))
    sb = 0.5
    xr, yb = min(ext[1], cx + W / 2), min(ext[2], cy + H / 2)
    xb, ybar = xr - 0.04 * W - sb, yb - 0.05 * H
    ax.plot([xb, xb + sb], [ybar, ybar], "w-", lw=4, solid_capstyle="butt")
    ax.text(xb + sb / 2, ybar - 0.015 * H, f"{sb:g} mm", color="w", ha="center", va="bottom")
    ax.text(max(0, cx - W / 2) + 0.03 * W, yb - 0.04 * H, key, color="k", ha="left", va="bottom", fontsize=12,
            weight="bold", bbox=dict(fc="white", ec="none", alpha=0.8, pad=2))
    fig.savefig(path, dpi=300)


def save_profile_fig(key, i, s, prof, r, path):
    x = s - r["centre"]; dz = r["dz"]; ok = np.isfinite(dz)
    fig = Figure(figsize=(8, 3), layout="constrained")
    ax = fig.add_subplot()
    bottom = np.nanmin(dz) - 0.15 * (np.nanmax(dz) - np.nanmin(dz))
    dzf = np.where(ok, dz, bottom)
    ax.fill_between(x, bottom, dzf, color=SUBSTRATE, lw=0)
    ax.fill_between(x, dzf, 0, where=r["inside"] & (dzf < 0), color=WEAR, lw=0, interpolate=True)
    ax.axhline(0, color="0.5", ls="--", lw=0.8)
    ax.set_xlim(x[ok].min(), x[ok].max())
    ax.set_ylim(bottom, max(np.nanmax(dz), 0) + 0.1 * (np.nanmax(dz) - bottom))
    ax.set_xlabel("position from track centre (mm)"); ax.set_ylabel("z (µm)")
    ax.set_title(f"{key}  line {i+1}:  A = {r['A_mm2']:.4f} mm²,  w = {r['width_mm']:.3f} mm,  "
                 f"d$_{{max}}$ = {r['max_depth_um']:.2f} µm", fontsize=10)
    fig.savefig(path, dpi=300)
