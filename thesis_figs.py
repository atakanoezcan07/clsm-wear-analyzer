"""
Thesis figures (style: thesis_style.py = rules of the thesis template).
No titles inside the figures - suggested captions are written to captions.txt instead.
"""
import numpy as np
import matplotlib.patches
from matplotlib.figure import Figure

import thesis_style as ts


def _name(key):
    return key.replace("/", "_").replace(" ", "")


# ---------------------------------------------------------------- area method
def area_map(key, img, r, stem, lang="en", zlim=None, width_mm=None, max_h_mm=128.0, cbar=True, cmap=None):
    """Height z relative to the baseline (negative = below, i.e. worn), worn track (solid black) and
    unworn reference (dashed). Colours as in the 3D plots: blue below 0, white at 0, orange above."""
    L = ts.labels(lang); ext = img["extent"]; W, H = ext[1], ext[2]
    d = r["depth"]; s = max(1, max(d.shape) // 1600)
    d = d[::s, ::s]; t = r["track"][::s, ::s]; rm = r["refm"][::s, ::s]
    z = -d                                                     # signed height: z = 0 is the baseline
    if zlim is not None:                                       # same colour range as the 3D plots of this image
        lo, hi = float(zlim[0]), float(zlim[1])
    else:
        lo = min(float(np.nanpercentile(z[t] if t.any() else z, 0.5)), -0.1)
        hi = max(float(np.nanpercentile(z, 99.8)), 0.1)
    from matplotlib.colors import TwoSlopeNorm
    Wf = width_mm or ts.TEXT_WIDTH_MM                          # figure width (<= text width), font stays 11 pt
    w_ax = 0.86 * Wf; h = min(max_h_mm, w_ax * H / W + 22)
    with ts.style():
        fig = Figure(figsize=(Wf / 25.4, h / 25.4)); ax = fig.add_subplot()
        from matplotlib.colors import Normalize                 # cmap e.g. "jet": linear scale lo..hi
        m = ax.imshow(np.clip(z, lo, hi), extent=ext, cmap=cmap or ts.HEIGHT_CMAP,
                      norm=Normalize(lo, hi) if cmap else TwoSlopeNorm(0.0, lo, hi),
                      interpolation="antialiased")
        xs = np.linspace(0, W, d.shape[1]); ys = np.linspace(0, H, d.shape[0])
        ax.contour(xs, ys, t.astype(float), levels=[0.5], colors="black", linewidths=1.4)   # orange = above 0
        ax.contour(xs, ys, rm.astype(float), levels=[0.5], colors="black", linewidths=0.8, linestyles="--")
        ax.set_xlabel(L["x"]); ax.set_ylabel(L["y"])
        from mpl_toolkits.axes_grid1 import make_axes_locatable     # colour bar exactly as tall as the map
        if cbar:
            cax = make_axes_locatable(ax).append_axes("right", size=0.12, pad=0.08)
            cb = fig.colorbar(m, cax=cax, label=L["z"])
            cb.set_ticks([lo, 0.0, hi])
            cb.set_ticklabels([ts.num(lo, ".1f", lang).replace("-", "−"), "0", ts.num(hi, ".1f", lang)])
            ts.bare_colorbar(cb)
        # no legend: the caption explains the lines (solid = wear track, dashed = unworn reference)
        return ts.save(fig, stem, lang)


def area_profile(key, r, stem, lang="en"):
    """Mean cross-section across the track relative to the baseline; orange = wear (= A)."""
    L = ts.labels(lang); b, hgt = r.get("prof_b"), r.get("prof_h")
    if b is None or not len(b):
        return []
    off = float(r.get("base_off_um") or 0.0); hb = hgt - off          # relative to the baseline used
    t0, t1 = r["prof_track"]; ins = (b >= t0) & (b <= t1)
    with ts.style():
        fig = Figure(figsize=ts.figsize(1.0, 62), layout="constrained"); ax = fig.add_subplot()
        lo = float(np.nanmin(hb)); lo -= 0.08 * (float(np.nanmax(hb)) - lo)
        ax.fill_between(b, lo, hb, color=ts.LIGHT_BLUE, lw=0)
        ax.fill_between(b, hb, 0, where=ins & (hb < 0), color=ts.ORANGE, lw=0, interpolate=True, label=L["wear"])
        ax.plot(b, hb, color=ts.BLUE, lw=1.2, label=L["profile"])
        ax.axhline(0, color="black", lw=1.0, ls="--", label=L["baseline"])
        ax.set_xlim(b.min(), b.max()); ax.set_ylim(lo, max(float(np.nanmax(hb)), 0) * 1.15 + 0.5)
        ax.set_xlabel(L["across"]); ax.set_ylabel(L["height"])
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
        return ts.save(fig, stem, lang)


def area_along(key, r, stem, lang="en"):
    """Cross-section area A of every slice along the track."""
    L = ts.labels(lang); g = r["good"]
    a = r["a_c"] - (r["a_c"][g].min() if g.any() else 0.0)
    with ts.style():
        fig = Figure(figsize=ts.figsize(1.0, 55), layout="constrained"); ax = fig.add_subplot()
        ax.plot(a[~g], r["A_b"][~g], "o", ms=2.5, color=ts.LIGHT_BLUE, label=L["cut"])
        ax.plot(a[g], r["A_b"][g], "o", ms=2.5, color=ts.BLUE, label=L["used"])
        ax.axhline(r["A_mean_mm2"], color=ts.ORANGE, lw=1.4,
                   label=f"{L['mean']} {ts.num(r['A_mean_mm2'], '.4f', lang)} mm²")
        if g.any():
            lo, hi = np.percentile(r["A_b"][g], [1, 99]); pad = 0.4 * (hi - lo) + 1e-6
            ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel(L["along"]); ax.set_ylabel(L["A"])
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.2, handletextpad=0.4)
        return ts.save(fig, stem, lang)


# ---------------------------------------------------------------- line method
def line_track(key, img, lines, stem, lang="en", width_mm=None):
    """Light image with the numbered scan lines and a scale bar (no title)."""
    ext = img["extent"]; W, H = ext[1], ext[2]
    with ts.style():
        Wf = width_mm or ts.TEXT_WIDTH_MM
        fig = Figure(figsize=(Wf / 25.4, Wf * H / W / 25.4))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(img["light"], extent=ext, cmap="gray", vmin=img["vmin"], vmax=img["vmax"], interpolation="antialiased")
        ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
        for i, (x0, y0, x1, y1) in enumerate(lines):
            ax.plot([x0, x1], [y0, y1], color=ts.ORANGE, lw=1.6)
            f = 0.06
            ax.text(x0 + f * (x1 - x0), y0 + f * (y1 - y0), str(i + 1), color=ts.BLUE, weight="bold",
                    ha="center", va="center", bbox=dict(boxstyle="circle,pad=0.2", fc="white", ec=ts.BLUE, lw=1))
        sb = ts.nice_bar(W)
        ts.scale_bar(ax, sb, f"{ts.num(sb, 'g', lang)} mm")
        return ts.save(fig, stem, lang)


def line_profile(r, stem, lang="en", size_mm=None):
    """One profile across the track: substrate light blue, wear orange, surface line dashed."""
    L = ts.labels(lang); x = r["s"] - r["centre"]; dz = r["dz"]; ok = np.isfinite(dz)
    with ts.style():
        w, h = size_mm or (ts.TEXT_WIDTH_MM, 55)
        fig = Figure(figsize=(w / 25.4, h / 25.4), layout="constrained"); ax = fig.add_subplot()
        bottom = np.nanmin(dz) - 0.12 * (np.nanmax(dz) - np.nanmin(dz))
        dzf = np.where(ok, dz, bottom)
        ax.fill_between(x, bottom, dzf, color=ts.LIGHT_BLUE, lw=0)
        ax.fill_between(x, dzf, 0, where=r["inside"] & (dzf < 0), color=ts.ORANGE, lw=0, interpolate=True,
                        label=L["wear"])
        ax.plot(x, np.where(ok, dz, np.nan), color=ts.BLUE, lw=1.0, label=L["profile"])
        ax.axhline(0, color="black", ls="--", lw=1.0, label=L["surface"])
        ax.set_xlim(x[ok].min(), x[ok].max())
        ax.set_ylim(bottom, max(np.nanmax(dz), 0) + 0.1 * (np.nanmax(dz) - bottom))
        ax.set_xlabel(L["across"]); ax.set_ylabel(L["z"])
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
        return ts.save(fig, stem, lang)


# ---------------------------------------------------------------- ball (pin) wear scar
def ball_map(key, img, r, stem, lang="en"):
    """Depth below the fitted ball sphere; scar outline orange, unworn reference ring dashed."""
    import ball_scar as bs
    L = ts.labels(lang); ext = img["extent"]; W, H = ext[1], ext[2]
    d = r["depth"]; s = max(1, max(d.shape) // 1600); d = d[::s, ::s]; t = r["track"][::s, ::s]
    vmax = float(np.nanpercentile(d[t], 99.5)) if t.any() else 5.0
    h = min(150.0, 0.8 * ts.TEXT_WIDTH_MM * H / W + 22)
    with ts.style():
        fig = Figure(figsize=ts.figsize(0.9 if H > W else 1.0, h), layout="constrained"); ax = fig.add_subplot()
        m = ax.imshow(np.clip(d, 0, None), extent=ext, cmap=ts.DEPTH_CMAP, vmin=0, vmax=vmax,
                      interpolation="antialiased")
        o = bs.outline(r["shape"]); ax.plot(o[:, 0], o[:, 1], color=ts.ORANGE, lw=1.4)
        for grow in (r["gap"], r["gap"] + r["ring"]):
            o = bs.outline(r["shape"], grow=grow); ax.plot(o[:, 0], o[:, 1], color="black", lw=0.8, ls="--")
        ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_xlabel(L["x"]); ax.set_ylabel(L["y"])
        ts.bare_colorbar(fig.colorbar(m, ax=ax, shrink=0.9, pad=0.02,
                     label="Tiefe unter Kugeloberfläche (µm)" if lang == "de" else "Depth below ball surface (µm)"))
        from matplotlib.lines import Line2D
        ax.legend([Line2D([], [], color=ts.ORANGE, lw=1.4), Line2D([], [], color="black", lw=0.8, ls="--")],
                  ["Verschleißkalotte" if lang == "de" else "Wear scar",
                   "Referenzring (Kugelfit)" if lang == "de" else "Reference ring (sphere fit)"],
                  loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
        return ts.save(fig, stem, lang)


def ball_profile(key, r, stem, lang="en"):
    """Height relative to the fitted ball sphere along both scar axes (d1, d2)."""
    de = lang == "de"
    with ts.style():
        fig = Figure(figsize=ts.figsize(1.0, 60), layout="constrained"); ax = fig.add_subplot()
        for p, col in zip(r["profiles"], (ts.BLUE, ts.ORANGE)):
            ok = np.isfinite(p["h"])
            ax.plot(p["t"][ok], p["h"][ok], color=col, lw=1.1, label=("entlang " if de else "along ") + p["axis"])
            for x in (-p["half"], p["half"]):
                ax.axvline(x, color=col, lw=0.8, ls=":")
        ax.axhline(0, color="black", lw=1.0, ls="--", label="Kugeloberfläche (Fit)" if de else "Ball surface (fit)")
        ax.set_xlabel("Abstand zur Kalottenmitte (mm)" if de else "Distance from scar centre (mm)")
        ax.set_ylabel("Höhe relativ zur Kugel (µm)" if de else "Height relative to ball (µm)")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
        return ts.save(fig, stem, lang)


def ball_map_centred(key, img, r, stem, lang="en", half=1.3, vmax=None, size_mm=None, cbar=True, cmap=None):
    """Ball depth map in a fixed window (±half mm around the scar centre) - the same size for every ball,
    so scars of different balls can be compared; grey = outside the measured image."""
    import ball_scar as bs
    ext = img["extent"]; g = r["shape"]; cx, cy = g["cx"], g["cy"]
    d = r["depth"]; s = max(1, max(d.shape) // 1600); d = d[::s, ::s]; t = r["track"][::s, ::s]
    if vmax is None:
        vmax = float(np.nanpercentile(d[t], 99.5)) if t.any() else 5.0
    e2 = [ext[0] - cx, ext[1] - cx, ext[2] - cy, ext[3] - cy]       # image in scar-centred coordinates
    de = lang == "de"
    with ts.style():
        w, h = size_mm or (ts.TEXT_WIDTH_MM * 0.62, ts.TEXT_WIDTH_MM * 0.55)
        fig = Figure(figsize=(w / 25.4, h / 25.4), layout="constrained")
        ax = fig.add_subplot(); ax.set_facecolor("#E6E6E6")
        # cmap "jet_r": 0 (unworn) dark red -> deepest dark blue, same look as the disc z maps
        m = ax.imshow(np.clip(d, 0, None), extent=e2, cmap=cmap or ts.DEPTH_CMAP, vmin=0, vmax=vmax, interpolation="antialiased")
        ax.add_patch(matplotlib.patches.Rectangle((e2[0], e2[3]), e2[1] - e2[0], e2[2] - e2[3], fill=False, lw=0.6,
                                                  ec=ts.GREY))
        o = bs.outline(g); ax.plot(o[:, 0] - cx, o[:, 1] - cy, color="black" if cmap else ts.ORANGE, lw=1.4)
        for grow in (r["gap"], r["gap"] + r["ring"]):
            o = bs.outline(g, grow=grow); ax.plot(o[:, 0] - cx, o[:, 1] - cy, color="black", lw=0.8, ls="--")
        ax.set_xlim(-half, half); ax.set_ylim(half, -half); ax.set_aspect("equal")
        steps = (-1.0, -0.5, 0.0, 0.5, 1.0) if w >= 70 else (-1.0, 0.0, 1.0)     # small figure: fewer ticks
        tk = [v for v in steps if abs(v) < half]; ax.set_xticks(tk); ax.set_yticks(tk)
        ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)")
        if cbar: ts.bare_colorbar(fig.colorbar(m, ax=ax, shrink=0.9, pad=0.02,
                     label=("Tiefe (µm)" if de else "Depth (µm)") if w < 70 else
                     ("Tiefe unter Kugeloberfläche (µm)" if de else "Depth below ball surface (µm)")))
        return ts.save(fig, stem, lang)


def ball_sphere_profile(key, r, stem, lang="en", axes=("d1", "d2"), size_mm=None):
    """Measured ball and fitted sphere (original ball) through the scar centre, levelled to the scar
    (z = 0: scar plane). Same colours as the disc line profile: ball light blue, worn cap orange,
    measured profile blue (d1) / grey (d2), original ball dashed."""
    de = lang == "de"
    P = {p["axis"]: p for p in r["profiles"] if "raw" in p}
    p1 = P["d1"]; t = p1["t"]; z1 = p1["raw"]; ok1 = np.isfinite(z1)
    lo = min(np.nanmin(p["raw"]) for p in P.values()); hi = float(np.nanmax(p1["sphere"]))
    bottom = max(lo, -2.2 * hi)
    with ts.style():
        w, h = size_mm or (ts.TEXT_WIDTH_MM, 60)
        fig = Figure(figsize=(w / 25.4, h / 25.4), layout="constrained"); ax = fig.add_subplot()
        # fill: small no-signal gaps bridged linearly (no white stripes), only within the measured range
        i0, i1 = np.flatnonzero(ok1)[[0, -1]]; rng = np.zeros_like(ok1); rng[i0:i1 + 1] = True
        zf = np.where(rng, np.interp(t, t[ok1], z1[ok1]), np.nan)
        ax.fill_between(t, bottom, zf, where=rng, color=ts.LIGHT_BLUE, lw=0)
        worn = rng & (np.abs(t) <= p1["half"] * 1.05) & (p1["sphere"] > zf)
        ax.fill_between(t, zf, p1["sphere"], where=worn, color=ts.ORANGE, lw=0, interpolate=True,
                        label="Verschleißkalotte" if de else "Worn cap")
        ax.plot(t[ok1], z1[ok1], color=ts.BLUE, lw=1.0, label=("Kugel gemessen, " if de else "Measured ball, ") + "d1")
        if "d2" in axes and "d2" in P:
            p2 = P["d2"]; ok2 = np.isfinite(p2["raw"])
            ax.plot(p2["t"][ok2], p2["raw"][ok2], color=ts.GREY, lw=0.8,
                    label=("Kugel gemessen, " if de else "Measured ball, ") + "d2")
        ax.plot(t, p1["sphere"], color="black", lw=1.0, ls="--",
                label="Ursprüngliche Kugel (Fit)" if de else "Original ball (fit)")
        ax.set_ylim(bottom, 1.25 * hi)
        tmax = max(np.nanmax(np.abs(p["t"][np.isfinite(p["raw"])])) for p in P.values())
        ax.set_xlim(-tmax, tmax)
        ax.set_xlabel("Abstand zur Kalottenmitte (mm)" if de else "Distance from scar centre (mm)")
        ax.set_ylabel("z (µm)")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
        return ts.save(fig, stem, lang)


# ---------------------------------------------------------------- sample
def sample_k(rows, summ, stem, lang="en"):
    """Specific wear rate of every image + sample mean ± standard deviation."""
    L = ts.labels(lang)
    ok = [r for r in rows if r.get("k_mm3_Nm")]
    if not ok or not summ or not summ.get("k_mm3_Nm"):
        return []
    names = [r["area"] for r in ok]; k = np.array([r["k_mm3_Nm"] for r in ok])
    e = int(np.floor(np.log10(np.nanmax(k)))); f = 10.0 ** e
    with ts.style():
        fig = Figure(figsize=ts.figsize(0.7, 60), layout="constrained"); ax = fig.add_subplot()
        m, sd = summ["k_mm3_Nm"] / f, (summ.get("k_sd_mm3_Nm") or 0) / f
        ax.bar(range(len(k)), k / f, color=ts.BLUE, width=0.6, zorder=2)
        ax.axhline(m, color=ts.ORANGE, lw=1.6, zorder=3, label=f"{L['mean']} ± s")
        for yy in (m - sd, m + sd):
            ax.axhline(yy, color=ts.ORANGE, lw=1.0, ls="--", zorder=3)
        ax.set_ylim(0, max(float(np.max(k / f)), m + sd) * 1.25)
        ax.set_xticks(range(len(k)), names)
        ax.set_xlabel(L["image"]); ax.set_ylabel(f"k (10$^{{{e}}}$ mm³/(N·m))")
        ax.legend(loc="upper right"); ax.tick_params(axis="x", top=False, length=0)
        return ts.save(fig, stem, lang)


# ---------------------------------------------------------------- captions
def caption(kind, key, lang, **v):
    """Suggested caption text (the number "Abbildung X.Y" is set by Word)."""
    n = lambda x, f: ts.num(x, f, lang)  # noqa: E731
    de = lang == "de"
    if kind == "map":
        return (f"Tiefenkarte der Verschleißspur {key} (CLSM) relativ zur Bezugsebene; orange: Verschleißspur, "
                f"gestrichelt: unverschlissene Referenzflächen" if de else
                f"Depth map of wear track {key} (CLSM) relative to the baseline; orange: wear track, "
                f"dashed: unworn reference areas")
    if kind == "profile":
        return (f"Mittleres Querschnittsprofil der Verschleißspur {key}; Verschleißfläche "
                f"A = {n(v['A'], '.4f')} mm²" if de else
                f"Mean cross-section profile of wear track {key}; worn area A = {n(v['A'], '.4f')} mm²")
    if kind == "along":
        return (f"Querschnittsfläche A entlang der Verschleißspur {key}" if de else
                f"Cross-section area A along wear track {key}")
    if kind == "lines":
        return (f"Lichtmikroskopische CLSM-Aufnahme der Verschleißspur {key} mit Profillinien" if de else
                f"CLSM light image of wear track {key} with the measured profile lines")
    if kind == "line_profile":
        return (f"Profil {v['i']} der Verschleißspur {key}; A = {n(v['A'], '.4f')} mm²" if de else
                f"Profile {v['i']} of wear track {key}; A = {n(v['A'], '.4f')} mm²")
    if kind == "ball_map":
        return (f"Tiefenkarte der Verschleißkalotte der Kugel {key} (CLSM) relativ zur angepassten Kugeloberfläche "
                f"(D = {n(v['D'], 'g')} mm); orange: Kalottenrand, gestrichelt: Referenzring" if de else
                f"Depth map of the wear scar on ball {key} (CLSM) relative to the fitted ball surface "
                f"(D = {n(v['D'], 'g')} mm); orange: scar edge, dashed: reference ring")
    if kind == "ball_profile":
        return (f"Profile durch die Verschleißkalotte der Kugel {key} entlang beider Achsen; "
                f"d = {n(v['d'], '.0f')} µm, V = {n(v['V'], '.4f')} mm³" if de else
                f"Profiles through the wear scar of ball {key} along both axes; "
                f"d = {n(v['d'], '.0f')} µm, V = {n(v['V'], '.4f')} mm³")
    if kind == "k":
        return (f"Spezifische Verschleißrate k der Bilder von Probe {key} mit Mittelwert und "
                f"Standardabweichung" if de else
                f"Specific wear rate k of the images of sample {key} with mean and standard deviation")
    return key
