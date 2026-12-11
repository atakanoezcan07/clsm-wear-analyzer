"""
3D wear volume of a disk wear track from a CLSM height map (Keyence .vk4).

Method
1. Reference surface (automatic baseline, no manual shift): a PLANE (order 1) fitted to the height
   pixels of a narrow unworn band on both sides of the track (iterative 3-sigma outlier rejection).
   With the two track edges (arcs) drawn, the image has 3 areas: unworn 1 | worn track | unworn 2;
   the reference is the band 0.05-0.3 mm (gap_mm..band_mm) from each track edge, not the whole
   unworn area: next to the track the surface is close to flat, so a plane is enough and it cannot
   bulge under the track. (Old images: hand-drawn reference rectangles.)
2. depth = reference - z   (µm, > 0 below the reference).
3. Track detection (automatic): the depth map is smoothed; the track is the largest connected
   region deeper than a high threshold, grown out to a low threshold (hysteresis), holes filled.
   Thresholds come from the roughness of the reference areas (default high = max(1 µm, 5 sigma),
   low = max(0.5 µm, 3 sigma)).
4. Volume: sum of the SIGNED depth of every pixel inside the track mask x pixel area
   (np.where(track, d, 0)); pile-up outside the track is already left out by the mask.
   Missing pixels inside the track are filled with the smoothed depth.
5. Cross-section along the track: the track is cut into slices of SLICE_MM perpendicular to its
   direction; the slice volume divided by the centre-line length in the slice gives the
   cross-section area A at that position (curvature corrected). Slices cut by the image border
   are left out. A_mean +- SD over the slices is the wear cross-section of this image.
6. Wear (rotating ball-on-disk):  V_ring = A_mean * 2 pi R_track,   k = V_ring / (F * s).
"""
import numpy as np
from scipy import ndimage as nd

SMOOTH_UM = 5.0          # smoothing (gaussian sigma) used only for track detection
SLICE_MM = 0.01          # slice thickness along the track


def _design(x, y, order):
    cols = [np.ones_like(x), x, y]
    if order >= 2:
        cols += [x * x, x * y, y * y]
    return np.column_stack(cols)


def _eval(coef, X, Y, order):
    z = coef[0] + coef[1] * X + coef[2] * Y
    if order >= 2:
        z = z + coef[3] * X * X + coef[4] * X * Y + coef[5] * Y * Y
    return z


def rect_mask(shape, rects, px, py):
    H, W = shape
    m = np.zeros(shape, bool)
    for x0, y0, x1, y1 in rects:
        c0, c1 = sorted((int(round(x0 / px)), int(round(x1 / px))))
        r0, r1 = sorted((int(round(y0 / py)), int(round(y1 / py))))
        m[max(0, r0):min(H, r1 + 1), max(0, c0):min(W, c1 + 1)] = True
    return m


def poly_mask(shape, poly, px, py):
    """Pixels inside a polygon given as [[x, y], ...] in mm."""
    H, W = shape
    P = np.asarray(poly, float)
    try:
        from PIL import Image, ImageDraw
        im = Image.new("L", (W, H), 0)
        ImageDraw.Draw(im).polygon([(x / px, y / py) for x, y in P], fill=1, outline=1)
        return np.asarray(im) > 0
    except ImportError:
        from matplotlib.path import Path as MPath
        rr_, cc_ = np.mgrid[0:H, 0:W]
        return MPath(P).contains_points(np.column_stack([(cc_ * px).ravel(), (rr_ * py).ravel()])).reshape(H, W)


BAND_MM = 0.3            # reference band: gap_mm .. BAND_MM from each track edge


def arc_regions(shape, track_poly, px, py, gap_mm=0.05, band_mm=BAND_MM):
    """The 3 areas defined by the two track edges (arcs):
    worn  = between the edges (track polygon);
    unworn reference = a band on both sides of the track, gap_mm < distance to the edge <= band_mm
    (the gap leaves out the pile-up / rounded rim right next to the track; the outer limit keeps
    the fit local, where the surface is close to flat). band_mm None / <= 0: whole unworn area.
    Returns (track, ref, n_unworn_parts)."""
    track = poly_mask(shape, track_poly, px, py)
    s = 4                                                      # distance on a 4x coarser grid (fast)
    dist = nd.distance_transform_edt(~track[::s, ::s]) * s * px
    band = dist > gap_mm
    if band_mm is not None and band_mm > gap_mm:
        band &= dist <= band_mm
    ref = np.repeat(np.repeat(band, s, 0), s, 1)[:shape[0], :shape[1]] & ~track
    n = nd.label(band)[1]
    return track, ref, n


_CACHE = []          # [(key, geometry)] of the last analysis: moving the baseline reuses the geometry


def _sort_small(k):
    """Stable sort order of small non-negative ints (radix sort for <= 16-bit values: same order, faster)."""
    if k.size and k.max() < 65536 and k.min() >= 0:
        return np.argsort(k.astype(np.uint16), kind="stable")
    return np.argsort(k, kind="stable")


def _json_key(v):
    import json
    return json.dumps(v, sort_keys=True, default=float)


def _geometry(img, refm, order, thr_hi, thr_lo, track_poly, off):
    """Everything that does NOT change when only the baseline shift changes (manual track):
    reference fit, smoothed depth, thresholds, track mask, direction, slices."""
    z = img["z"]; px, py = img["px"], img["py"]; H, W = z.shape
    # ---- 1. reference surface (subsample for speed, 3-sigma clipping)
    rr, cc = np.nonzero(refm)
    step = max(1, len(rr) // 300_000)
    rr, cc = rr[::step], cc[::step]
    x, y, zz = cc * px, rr * py, z[rr, cc]
    keep = np.ones(len(zz), bool)
    for _ in range(4):
        coef, *_ = np.linalg.lstsq(_design(x[keep], y[keep], order), zz[keep], rcond=None)
        res = zz - _eval(coef, x, y, order)
        sd = res[keep].std()
        new = np.abs(res) < 3 * sd
        if new.sum() < 20 or np.array_equal(new, keep):
            break
        keep = new
    ref_rms = float(res[keep].std())
    Xv, Yv = np.arange(W)[None, :] * px, np.arange(H)[:, None] * py
    ref = _eval(coef, Xv, Yv, order)
    # ---- 2./3. depth below the baseline, smoothed (normalised gaussian ignores missing pixels)
    depth = ref + off - z
    valid = np.isfinite(depth)
    sig = SMOOTH_UM * 1e-3 / px
    num = nd.gaussian_filter(np.where(valid, depth, 0.0), sig)
    den = nd.gaussian_filter(valid.astype(float), sig)
    with np.errstate(invalid="ignore", divide="ignore"):
        ds = np.where(den > 0.05, num / den, np.nan)
    del num, den, depth
    q = ds[refm]; q = q[np.isfinite(q)]
    sd_s = float(1.4826 * np.median(np.abs(q - np.median(q))))   # robust (MAD) roughness of the reference
    hi = thr_hi if thr_hi is not None else max(1.0, 5 * sd_s)
    lo = thr_lo if thr_lo is not None else max(0.5, 3 * sd_s)
    lo = min(lo, hi)
    manual = track_poly is not None and len(track_poly) >= 3
    if manual:
        track = poly_mask(z.shape, track_poly, px, py) & ~refm
    else:
        core = np.nan_to_num(ds, nan=0.0) > hi
        lab, n = nd.label(core)
        if n == 0:
            raise ValueError(f"No track found deeper than {hi:.2f} µm below the reference. "
                             "Draw the two track edges (arcs).")
        big = np.argmax(nd.sum(core, lab, range(1, n + 1))) + 1
        grow = np.nan_to_num(ds, nan=0.0) > lo
        lab2, _ = nd.label(grow)
        ids = np.unique(lab2[lab == big]); ids = ids[ids > 0]
        track = nd.binary_fill_holes(np.isin(lab2, ids)) & ~refm
    if track.sum() < 100:
        raise ValueError("No wear track found. Draw the two track edges (arcs): Edge 1, then Edge 2.")
    missing = float(100 * (track & ~valid).sum() / max(track.sum(), 1))
    # ---- 5. direction (structure tensor of the smoothed depth inside the track)
    if manual:          # direction from the outline: track mask edges dominate the gradients
        g = nd.gaussian_filter(track.astype(float), 20e-3 / px)
    else:
        g = nd.gaussian_filter(np.nan_to_num(ds, nan=0.0), 15e-3 / px)
    gy, gx = np.gradient(g, py, px)
    w_ = nd.binary_dilation(track, iterations=max(1, int(20e-3 / px)))
    J = np.array([[np.sum(gx[w_] ** 2), np.sum(gx[w_] * gy[w_])],
                  [np.sum(gx[w_] * gy[w_]), np.sum(gy[w_] ** 2)]])
    del g, gx, gy, w_
    evals, evecs = np.linalg.eigh(J)
    nvec = evecs[:, 1]                                          # across the track
    uvec = np.array([-nvec[1], nvec[0]])                        # along the track
    tr, tc = np.nonzero(track)
    X, Y = tc * px, tr * py
    a = X * uvec[0] + Y * uvec[1]; b = X * nvec[0] + Y * nvec[1]
    e_ = 3   # pixels: a slice touching the image border (or the outline end) is incomplete
    on_border = (tr < e_) | (tr >= H - e_) | (tc < e_) | (tc >= W - e_)
    a0 = a.min(); k = ((a - a0) / SLICE_MM).astype(int); nb = k.max() + 1
    cnt_b = np.bincount(k, minlength=nb)
    cut_b = np.bincount(k, weights=on_border.astype(float), minlength=nb) > 0
    # per-slice min / max via sorted reduceat (ufunc.at crashes in some frozen numpy builds)
    bmin = np.full(nb, np.inf); bmax = np.full(nb, -np.inf); o = st = ids = None
    if k.size:
        o = _sort_small(k); ks = k[o]
        st = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]]); ids = ks[st]
        bmin[ids] = np.minimum.reduceat(b[o], st); bmax[ids] = np.maximum.reduceat(b[o], st)
    ac = a0 + (np.arange(nb) + 0.5) * SLICE_MM
    good = (cnt_b > 0) & ~cut_b
    # cut away partially filled first / last slice
    if good.any():
        idx = np.flatnonzero(good)
        good[idx[0]] = good[idx[-1]] = False
    note = ""
    if good.sum() < 5:
        good = cnt_b > 0; note = "track touches the image border everywhere - all slices used"
    return dict(z=z, refm=refm, ref=ref, ref_rms=ref_rms, valid=valid, ds=ds, off=off, hi=hi, lo=lo,
                manual=manual, track=track, missing=missing, uvec=uvec, nvec=nvec, tr=tr, tc=tc, b=b, k=k,
                nb=nb, o=o, st=st, ids=ids, bmin=bmin, bmax=bmax, ac=ac, good=good, note=note)


def analyse_3d(img, rects, order=1, thr_hi=None, thr_lo=None, R_track_mm=None, F_N=None, s_m=None,
               track_poly=None, ref_mask=None, base_off_um=0.0):
    """track_poly: optional list of [x, y] (mm) outlining the track by hand; replaces the automatic detection.
    ref_mask: optional boolean mask of the unworn reference surface (replaces the rectangles).
    base_off_um: manual baseline shift (µm, + = baseline higher) added to the fitted reference surface.
    The geometry (reference fit, track, slices) is cached: moving only the baseline is fast."""
    z = img["z"]; px, py = img["px"], img["py"]
    refm = (ref_mask if ref_mask is not None else rect_mask(z.shape, rects, px, py)) & np.isfinite(z)
    if refm.sum() < 50:
        raise ValueError("Unworn reference areas are too small (or contain no valid height data).")
    base_off = float(base_off_um or 0.0)
    manual = track_poly is not None and len(track_poly) >= 3
    key = (id(z), z.shape, order, thr_hi, thr_lo, _json_key(track_poly) if manual else None,
           hash(np.packbits(refm).tobytes()), None if manual else base_off)
    G = next((g for k_, g in _CACHE if k_ == key and g["z"] is z), None)
    if G is None:
        G = _geometry(img, refm, order, thr_hi, thr_lo, track_poly, base_off)
        _CACHE[:] = [(key, G)]                       # current image only (memory: ~0.3 GB per entry)
    ref, valid, track, tr, tc, k, nb, o, st, ids = (G[n] for n in ("ref", "valid", "track", "tr", "tc", "k", "nb",
                                                                   "o", "st", "ids"))
    ref_rms, ac, good, b = G["ref_rms"], G["ac"], G["good"], G["b"]
    # ---- depth below the baseline = fitted reference + manual shift
    depth = ref + base_off - z
    ds = G["ds"] if base_off == G["off"] else G["ds"] + (base_off - G["off"])   # smoothing is linear
    # ---- 4. volume: SIGNED depth summed inside the track mask (missing pixels filled with the
    #         smoothed depth); pile-up outside the track is left out by the mask itself
    d = np.where(valid, depth, np.nan_to_num(ds, nan=0.0))
    dpos = np.where(track, d, 0.0)
    pix = px * py
    V_img = float(dpos.sum() * 1e-3 * pix)                       # mm³
    dt = dpos[tr, tc]
    vol_b = np.bincount(k, weights=dt * 1e-3 * pix, minlength=nb)
    bsum = np.bincount(k, weights=b * dt, minlength=nb)
    wsum = np.bincount(k, weights=dt, minlength=nb)
    dmax_b = np.zeros(nb)
    if o is not None:
        dmax_b[ids] = np.maximum(0.0, np.maximum.reduceat(dt[o], st))
    # centre line b(a): weighted centroid per slice, smoothed by a 2nd-order fit -> curvature correction
    with np.errstate(invalid="ignore", divide="ignore"):
        bc = bsum / wsum
    okc = good & np.isfinite(bc)
    p2 = np.polyfit(ac[okc], bc[okc], 2) if okc.sum() >= 5 else np.array([0.0, 0.0, 0.0])
    slope = 2 * p2[0] * ac + p2[1]
    ds_len = SLICE_MM * np.sqrt(1 + slope ** 2)                 # centre-line length per slice
    A_b = vol_b / ds_len                                       # mm²
    width_b = (G["bmax"] - G["bmin"]) / np.sqrt(1 + slope ** 2)  # perpendicular width
    curv = 2 * p2[0] / (1 + p2[1] ** 2) ** 1.5
    R_est = float(1 / abs(curv)) if abs(curv) > 1e-6 else np.inf
    A = A_b[good]
    # mean cross-section profile across the track (straightened along the centre line), height
    # relative to the FITTED reference (without the manual shift) -> for setting the baseline by hand
    prof_b, prof_h, tb0, tb1 = _cross_profile(z, ref, track, G["uvec"], G["nvec"], p2, ac, good, px, py)
    # baseline sensitivity: A if the reference surface were higher / lower by its own rms
    in_good = good[k]; dg = d[tr, tc][in_good]; V0 = float(dg.sum())
    sens = {s: (float((dg + s * ref_rms).sum()) / V0 - 1) * 100 if V0 > 0 else 0.0
            for s in (+1, -1)}
    out = dict(
        base_up_pct=sens[+1], base_dn_pct=sens[-1], base_off_um=base_off,
        prof_b=prof_b, prof_h=prof_h, prof_track=(tb0, tb1),
        A_mean_mm2=float(A.mean()), A_sd_mm2=float(A.std(ddof=1)) if len(A) > 1 else 0.0,
        width_mm=float(np.median(width_b[good])), max_depth_um=float(np.percentile(dmax_b[good], 99)),
        mean_depth_um=float(dpos[track].mean()),
        L_used_mm=float(ds_len[good].sum()), n_slices=int(good.sum()),
        V_image_mm3=V_img, missing_pct=G["missing"], ref_rms_um=ref_rms,
        thr_hi_um=float(G["hi"]), thr_lo_um=float(G["lo"]), R_curv_est_mm=R_est, note=G["note"], manual=G["manual"],
        # arrays for plotting
        depth=depth, track=track, refm=G["refm"], a_c=ac, A_b=A_b, good=good, uvec=G["uvec"], nvec=G["nvec"],
    )
    out.update(wear_rate(out["A_mean_mm2"], out["A_sd_mm2"], R_track_mm, F_N, s_m))
    return out


def _cross_profile(z, ref, track, uvec, nvec, p2, ac, good, px, py, bin_mm=0.005):
    """Median height (µm, relative to the fitted reference) vs. distance across the track (mm)."""
    H, W = z.shape; s = max(1, int(np.sqrt(H * W / 1_500_000)))
    rr, cc = np.mgrid[0:H:s, 0:W:s]
    X, Y = cc * px, rr * py
    a = X * uvec[0] + Y * uvec[1]; b = X * nvec[0] + Y * nvec[1]
    hrel = (z - ref)[rr, cc]
    g = np.flatnonzero(good) if good.any() else np.arange(len(ac))
    half = SLICE_MM / 2
    sel = (a >= ac[g[0]] - half) & (a <= ac[g[-1]] + half) & np.isfinite(hrel)
    bq = (b - np.polyval(p2, a))[sel]; hq = hrel[sel]; tq = track[rr, cc][sel]
    if bq.size < 10:
        return np.zeros(0), np.zeros(0), 0.0, 0.0
    k = np.floor((bq - bq.min()) / bin_mm).astype(int)
    o = _sort_small(k); ks = k[o]
    st = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    med = np.array([np.median(v) for v in np.split(hq[o], st[1:])])
    cnt = np.diff(np.r_[st, len(ks)])
    bc = bq.min() + (ks[st] + 0.5) * bin_mm
    ok = cnt >= max(3, int(0.2 * np.median(cnt)))
    tb = bq[tq]
    tb0, tb1 = (float(np.percentile(tb, 1)), float(np.percentile(tb, 99))) if tb.size else (0.0, 0.0)
    c0 = (tb0 + tb1) / 2                                   # centre of the track = 0
    return bc[ok] - c0, med[ok], tb0 - c0, tb1 - c0


def wear_rate(A, A_sd, R_track_mm, F_N, s_m):
    """V_ring = A * 2 pi R  (mm³),  k = V / (F s)  (mm³/(N·m))."""
    out = {}
    if R_track_mm:
        out["V_ring_mm3"] = A * 2 * np.pi * R_track_mm
        out["V_ring_sd_mm3"] = A_sd * 2 * np.pi * R_track_mm
        if F_N and s_m:
            out["k_mm3_Nm"] = out["V_ring_mm3"] / (F_N * s_m)
            out["k_sd_mm3_Nm"] = out["V_ring_sd_mm3"] / (F_N * s_m)
    return out


def result_text(r):
    t = (f"A = {r['A_mean_mm2']:.5f} ± {r['A_sd_mm2']:.5f} mm²   (n = {r['n_slices']} slices over {r['L_used_mm']:.3f} mm)\n"
         f"width = {r['width_mm']:.3f} mm    d max = {r['max_depth_um']:.1f} µm    "
         f"V in image = {r['V_image_mm3']:.5f} mm³\n"
         f"reference rms = {r['ref_rms_um']:.2f} µm    " +
         ("track: outlined by hand    " if r.get("manual") else
          f"track threshold {r['thr_hi_um']:.2f} / {r['thr_lo_um']:.2f} µm    ") +
         f"missing filled {r['missing_pct']:.1f} %    track curvature R ≈ {r['R_curv_est_mm']:.1f} mm")
    if "base_off_um" in r:
        t += ("\nbaseline: auto (plane fitted to the unworn band next to the track)" if abs(r["base_off_um"]) < 1e-9 else
              f"\nbaseline: SET BY HAND, fitted {r['base_off_um']:+.2f} µm")
    if "base_up_pct" in r:
        t += (f"    check: ±{r['ref_rms_um']:.2f} µm (its rms)  →  A "
              f"{r['base_up_pct']:+.1f} % / {r['base_dn_pct']:+.1f} %")
    if "V_ring_mm3" in r:
        t += f"\nV ring = {r['V_ring_mm3']:.4f} ± {r['V_ring_sd_mm3']:.4f} mm³"
        if "k_mm3_Nm" in r:
            t += f"    k = {r['k_mm3_Nm']:.3e} ± {r['k_sd_mm3_Nm']:.1e} mm³/(N·m)"
    if r.get("note"):
        t += f"\n! {r['note']}"
    return t


def plot_result(fig, key, img, r, step=None, zoom=False, show_map=True):
    """Depth map (top, only with show_map - export check figure), baseline profile, A along the track."""
    fig.clear()
    if not show_map:                                   # app panel: the left image already shows the areas
        gs = fig.add_gridspec(2, 1, height_ratios=[1.7, 1])
        ax3 = fig.add_subplot(gs[0]); ax2 = fig.add_subplot(gs[1])
        _plot_along(ax2, r); plot_baseline_profile(ax3, r, zoom=zoom)
        return fig
    gs = fig.add_gridspec(3, 1, height_ratios=[1.9, 1.25, 0.9])
    ax = fig.add_subplot(gs[0]); ax3 = fig.add_subplot(gs[1]); ax2 = fig.add_subplot(gs[2])
    z = r["depth"]; H, W = z.shape
    step = step or max(1, max(H, W) // 1500)
    d = z[::step, ::step]; t = r["track"][::step, ::step]; rm = r["refm"][::step, ::step]
    ext = img["extent"]
    lim = np.nanpercentile(d[t], 99.5) if t.any() else 5
    m = ax.imshow(d, extent=ext, cmap="inferno_r", vmin=-0.15 * lim, vmax=lim, interpolation="nearest")
    xs = np.linspace(ext[0], ext[1], d.shape[1]); ys = np.linspace(ext[3], ext[2], d.shape[0])
    ax.contour(xs, ys, t.astype(float), levels=[0.5], colors="lime", linewidths=1)
    ax.contour(xs, ys, rm.astype(float), levels=[0.5], colors="cyan", linewidths=1)
    fig.colorbar(m, ax=ax, label="depth below reference (µm)", shrink=0.9)
    ax.set_title(f"{key}   (cyan = unworn reference, green = worn track)", fontsize=9)
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)")
    _plot_along(ax2, r)
    plot_baseline_profile(ax3, r, zoom=zoom)
    return fig


def _plot_along(ax2, r):
    """Cross-section area A of every slice along the track."""
    g = r["good"]; a = r["a_c"] - r["a_c"][g].min() if g.any() else r["a_c"]
    ax2.plot(a, r["A_b"], ".", color="0.7", ms=3, label="slices cut by image border")
    ax2.plot(a[g], r["A_b"][g], ".", color="C0", ms=3, label="slices used")
    ax2.axhline(r["A_mean_mm2"], color="r", lw=1, label=f"mean {r['A_mean_mm2']:.5f} mm²")
    ax2.set_xlabel("position along track (mm)"); ax2.set_ylabel("A (mm²)")
    if g.any():
        lo, hi = np.percentile(r["A_b"][g], [1, 99]); pad = 0.3 * (hi - lo) + 1e-6
        ax2.set_ylim(lo - pad, hi + pad)
    ax2.legend(fontsize=7, loc="lower right")


def plot_baseline_profile(ax, r, off=None, zoom=False):
    """Mean cross-section with the baseline line; the area below the baseline inside the track = A."""
    ax.clear(); ax.set_gid("baseline_profile")
    b, h = r.get("prof_b", np.zeros(0)), r.get("prof_h", np.zeros(0))
    off = r.get("base_off_um", 0.0) if off is None else off
    if b.size:
        t0, t1 = r["prof_track"]; ins = (b >= t0) & (b <= t1)
        ax.plot(b, h, color="0.25", lw=1)
        ax.fill_between(b, h, off, where=ins & (h < off), color="#ffb000", alpha=0.45, lw=0, label="wear (below baseline)")
        ax.axvspan(t0, t1, color="yellow", alpha=0.07)
        ax.axhline(0, color="0.6", lw=0.8, ls=":", label="fitted (auto)")
        ax.axhline(off, color="red", lw=1.6, label=f"baseline  {off:+.2f} µm")
        if zoom:                                   # around the unworn level: what matters for the baseline
            q = h[~ins] if (~ins).any() else h
            sp = max(1.0, 4 * float(np.std(q - np.median(q))), 1.5 * abs(off))
            ax.set_ylim(min(0, off) - 2.0 * sp, max(0, off) + 1.2 * sp)
        else:
            lo, hi = np.percentile(h, [1, 99.5]); pad = 0.12 * (hi - lo)
            ax.set_ylim(min(lo, off) - pad, max(hi, off) + pad)
        ax.legend(fontsize=7, loc="lower right", ncol=3, framealpha=0.85)
    ax.set_xlabel("across the track (mm)", fontsize=8)
    ax.set_ylabel("height (µm)")
    ax.set_title("baseline:  wheel = move · click = set · right click = auto", fontsize=8)
