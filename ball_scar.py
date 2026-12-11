"""
Ball (pin) wear scar - spherical cap.

You outline the wear scar with a CIRCLE (3+ points on its edge) or an ELLIPSE (5+ points).
Ball radius R = D/2 (test parameter "Ball diameter D").

1. From the scar diameter (standard, e.g. ASTM G99):
       d = (d1 + d2) / 2           (d1, d2 = ellipse axes; circle: d1 = d2)
       h = R - sqrt(R² - (d/2)²)   (depth of the scar)
       V = π h² (3R - h) / 3       (volume of the worn spherical cap)
2. Check from the 3D height data:
   - sphere fitted to the UNWORN ball surface = a ring around the scar
     (from "gap" to "gap + ring width" outside the outline; 3-sigma outlier rejection;
     radius fixed to D/2, or fitted when D is not given)
   - plane fitted to the flat scar (inside the outline, 3-sigma)
   - distance sphere centre <-> scar plane = R - h  ->  h, d and V of the cap
     (works although the scar may be cut by the image border)
   - also: volume between sphere and measured surface for the VISIBLE scar pixels
k = V / (F · s).
"""
import numpy as np
from scipy import ndimage as nd
from scipy.optimize import least_squares

NEED = {"circle": 3, "ellipse": 5}
RING_MM = 0.25                                   # width of the unworn ring used for the sphere fit


# ---------------------------------------------------------------- outline
def fit_shape(tool, pts):
    """Circle (>=3 points) or ellipse (>=5 points) through the clicked edge points.
    Returns dict(cx, cy, a, b, theta) - a >= b semi-axes (mm), theta = angle of a (rad) - or None."""
    P = np.asarray(pts, float)
    if len(P) < NEED.get(tool, 3):
        return None
    x, y = P[:, 0], P[:, 1]
    if tool == "circle":
        A = np.column_stack([2 * x, 2 * y, np.ones_like(x)])
        (cx, cy, c), *_ = np.linalg.lstsq(A, x * x + y * y, rcond=None)
        r = float(np.sqrt(c + cx * cx + cy * cy))
        return dict(cx=float(cx), cy=float(cy), a=r, b=r, theta=0.0)
    # ellipse: least-squares conic  A x² + B xy + C y² + D x + E y = 1  (centred for conditioning)
    mx, my = x.mean(), y.mean(); u, v = x - mx, y - my
    M = np.column_stack([u * u, u * v, v * v, u, v])
    (A, B, C, D, E), *_ = np.linalg.lstsq(M, np.ones_like(u), rcond=None)
    den = B * B - 4 * A * C
    if den >= 0:                                     # not an ellipse (points nearly on a line/hyperbola)
        return None
    x0 = (2 * C * D - B * E) / den; y0 = (2 * A * E - B * D) / den
    F = 1 - (A * x0 * x0 + B * x0 * y0 + C * y0 * y0 + D * x0 + E * y0)     # value at the centre
    th = 0.5 * np.arctan2(B, A - C)
    c, s = np.cos(th), np.sin(th)
    Ap = A * c * c + B * c * s + C * s * s; Cp = A * s * s - B * c * s + C * c * c
    if F <= 0 or Ap <= 0 or Cp <= 0:
        return None
    a, b = np.sqrt(F / Ap), np.sqrt(F / Cp)
    if b > a:
        a, b, th = b, a, th + np.pi / 2
    return dict(cx=float(x0 + mx), cy=float(y0 + my), a=float(a), b=float(b), theta=float(th))


def outline(g, n=361, grow=0.0):
    t = np.linspace(0, 2 * np.pi, n)
    a, b = g["a"] + grow, g["b"] + grow
    c, s = np.cos(g["theta"]), np.sin(g["theta"])
    X, Y = a * np.cos(t), b * np.sin(t)
    return np.column_stack([g["cx"] + c * X - s * Y, g["cy"] + s * X + c * Y])


def _rho(g, X, Y, grow=0.0):
    """Normalised elliptic radius (1 = on the outline grown by 'grow' mm)."""
    c, s = np.cos(g["theta"]), np.sin(g["theta"])
    dx, dy = X - g["cx"], Y - g["cy"]
    u, v = c * dx + s * dy, -s * dx + c * dy
    return np.sqrt((u / (g["a"] + grow)) ** 2 + (v / (g["b"] + grow)) ** 2)


def regions(shape, g, px, py, gap=0.05, ring=RING_MM):
    """scar = inside the outline; ring = unworn reference from gap to gap+ring outside;
    core = scar shrunk by gap (for the scar-plane fit)."""
    H, W = shape
    scar = np.zeros(shape, bool); ring_m = np.zeros(shape, bool); core = np.zeros(shape, bool)
    # only the box around the outer ring can be inside any of the 3 regions (same result, much faster)
    Rb = max(g["a"], g["b"]) + max(gap + ring, gap, 0.0) + 2 * max(px, py)
    c0, c1 = max(0, int(np.floor((g["cx"] - Rb) / px))), min(W, int(np.ceil((g["cx"] + Rb) / px)) + 1)
    r0, r1 = max(0, int(np.floor((g["cy"] - Rb) / py))), min(H, int(np.ceil((g["cy"] + Rb) / py)) + 1)
    if c0 >= c1 or r0 >= r1:
        return scar, ring_m, core
    X, Y = np.arange(c0, c1)[None, :] * px, np.arange(r0, r1)[:, None] * py
    box = (slice(r0, r1), slice(c0, c1))
    c, s_ = np.cos(g["theta"]), np.sin(g["theta"])
    dx, dy = X - g["cx"], Y - g["cy"]
    u, v = c * dx + s_ * dy, -s_ * dx + c * dy                  # once for all 4 radii (= _rho)
    rho = lambda grow: np.sqrt((u / (g["a"] + grow)) ** 2 + (v / (g["b"] + grow)) ** 2)  # noqa: E731
    scar[box] = rho(0.0) <= 1
    ring_m[box] = (rho(gap) > 1) & (rho(gap + ring) <= 1)
    core[box] = rho(-min(gap, 0.5 * g["b"])) <= 1
    return scar, ring_m, core


# ---------------------------------------------------------------- formula
def cap(R, d=None, h=None):
    """Spherical cap: from d -> h, V;  from h -> d, V."""
    if h is None:
        if d is None or d / 2 > R:
            return None, None, None
        h = R - np.sqrt(R * R - (d / 2) ** 2)
    else:
        d = 2 * np.sqrt(max(0.0, 2 * R * h - h * h))
    V = np.pi * h * h * (3 * R - h) / 3
    return float(d), float(h), float(V)


# ---------------------------------------------------------------- fits
def _sub(mask, n=200_000):
    rr, cc = np.nonzero(mask); s = max(1, len(rr) // n)
    return rr[::s], cc[::s]


def fit_sphere(x, y, z, R_fixed=None, c_start=None):
    """Geometric sphere fit (x, y, z in mm), 3-sigma clipping. Returns (centre, R, rms_um, keep)."""
    keep = np.ones(len(x), bool)
    A = np.column_stack([2 * x, 2 * y, 2 * z, np.ones_like(x)])
    sol, *_ = np.linalg.lstsq(A, x * x + y * y + z * z, rcond=None)
    c0 = sol[:3]; R0 = float(np.sqrt(sol[3] + c0 @ c0))
    if R_fixed:                                      # start: centre moved along the fit to R_fixed
        c0 = c0 + (R_fixed - R0) * np.sign(np.median(z) - c0[2]) * np.array([0, 0, -1.0])
    p = np.r_[c0, R0]
    if c_start is not None:
        p = np.r_[np.asarray(c_start, float), R_fixed or R0]
    for _ in range(4):
        xk, yk, zk = x[keep], y[keep], z[keep]

        def dist(q):
            return np.sqrt((xk - q[0]) ** 2 + (yk - q[1]) ** 2 + (zk - q[2]) ** 2)

        def jac_c(q):                                # analytic derivative: far fewer evaluations
            dd = np.maximum(dist(q), 1e-12)
            return np.column_stack([-(xk - q[0]) / dd, -(yk - q[1]) / dd, -(zk - q[2]) / dd])
        if R_fixed:
            q = least_squares(lambda q: dist(q) - R_fixed, p[:3], jac=jac_c, method="lm").x; p = np.r_[q, R_fixed]
        else:
            p = least_squares(lambda q: dist(q) - q[3], p, method="lm",
                              jac=lambda q: np.column_stack([jac_c(q), -np.ones(len(xk))])).x
        res = np.sqrt((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) - p[3]
        sd = res[keep].std(); new = np.abs(res) < 3 * sd
        if new.sum() < 50 or np.array_equal(new, keep):
            break
        keep = new
    return p[:3], float(p[3]), float(res[keep].std() * 1e3), keep


def fit_plane(x, y, z):
    keep = np.ones(len(x), bool)
    for _ in range(4):
        A = np.column_stack([np.ones(keep.sum()), x[keep], y[keep]])
        c, *_ = np.linalg.lstsq(A, z[keep], rcond=None)
        res = z - (c[0] + c[1] * x + c[2] * y); sd = res[keep].std(); new = np.abs(res) < 3 * sd
        if new.sum() < 50 or np.array_equal(new, keep):
            break
        keep = new
    return c, float(res[keep].std() * 1e3)


# ---------------------------------------------------------------- analysis
def analyse_ball(img, tool, pts, R_ball_mm=None, F_N=None, s_m=None, gap=0.05, ring=RING_MM, k_from="d"):
    g = fit_shape(tool, pts)
    if g is None:
        raise ValueError(f"Outline the wear scar: {tool} needs at least {NEED[tool]} points on its edge.")
    z = img["z"]; px, py = img["px"], img["py"]; H, W = z.shape
    scar, ringm, core = regions(z.shape, g, px, py, gap, ring)
    valid = np.isfinite(z)
    li = img.get("light")
    if li is not None and li.shape == z.shape:        # no signal (dark) at the steep ball flank -> not used
        valid &= li > 0.08 * np.percentile(li, 99)
    refm = ringm & valid
    if refm.sum() < 200:
        raise ValueError("Too little unworn ball surface around the outline (inside the image). "
                         "Use a smaller gap or a wider ring (Settings).")
    # sphere = unworn ball surface
    rr, cc = _sub(refm)
    xs, ys, zs = cc * px, rr * py, z[rr, cc] * 1e-3
    C, R, rms_s, keep = fit_sphere(xs, ys, zs, R_ball_mm)
    # scar plane
    rr2, cc2 = _sub(core & valid)
    if len(rr2) < 50:
        raise ValueError("The scar outline contains no valid height data.")
    pc, rms_p = fit_plane(cc2 * px, rr2 * py, z[rr2, cc2] * 1e-3)
    nvec = np.array([-pc[1], -pc[2], 1.0]); nvec /= np.linalg.norm(nvec)
    if C[2] > pc[0] + pc[1] * C[0] + pc[2] * C[1]:
        # centre above the scar = mirror solution (fits the rim equally well). The ball bulges up to the
        # microscope -> centre must lie below the scar plane: mirror it and refit from there.
        Cm = C - 2 * float(nvec @ (C - np.array([0, 0, pc[0]]))) * nvec
        C2, R2, rms2, keep2 = fit_sphere(xs, ys, zs, R_ball_mm, c_start=Cm)
        C, R, rms_s, keep = (C2, R2, rms2, keep2) if C2[2] < pc[0] + pc[1] * C2[0] + pc[2] * C2[1] \
            else (Cm, R, rms_s, keep)
    dist = float(abs(nvec @ (C - np.array([0, 0, pc[0]]))))     # sphere centre <-> scar plane
    up = np.median(zs) > C[2]                                    # ball surface above its centre (seen from top)
    # height of the sphere above every pixel -> depth below the unworn ball surface (µm)
    X, Y = np.arange(W)[None, :] * px, np.arange(H)[:, None] * py
    q = R * R - (X - C[0]) ** 2 - (Y - C[1]) ** 2
    with np.errstate(invalid="ignore"):
        zsph = C[2] + (1 if up else -1) * np.sqrt(np.where(q >= 0, q, np.nan))
    depth = (zsph - z * 1e-3) * 1e3 if up else (z * 1e-3 - zsph) * 1e3
    depth[~valid] = np.nan                                       # no signal (dark flank)
    dpos = np.where(scar & np.isfinite(depth) & (depth > 0), depth, 0.0)
    V_pix = float(dpos.sum() * 1e-3 * px * py)
    # how much of the scar is inside the image
    Xf, Yf = np.meshgrid(np.linspace(g["cx"] - g["a"], g["cx"] + g["a"], 300),
                         np.linspace(g["cy"] - g["a"], g["cy"] + g["a"], 300))
    ins = _rho(g, Xf, Yf) <= 1
    vis = float(100 * (ins & (Xf >= 0) & (Xf <= W * px) & (Yf >= 0) & (Yf <= H * py)).sum() / max(ins.sum(), 1))
    d1, d2 = 2 * g["a"], 2 * g["b"]; d = (d1 + d2) / 2
    out = dict(tool=tool, shape=g, d1_mm=d1, d2_mm=d2, d_mm=d, R_ball_mm=R, R_fixed=bool(R_ball_mm),
               centre=C, up=bool(up), sphere_rms_um=rms_s, plane_rms_um=rms_p, ring_used_pct=float(100 * keep.mean()),
               V_pix_mm3=V_pix, visible_pct=vis, depth=depth, track=scar, refm=refm, base_off_um=0.0,
               gap=gap, ring=ring, plane_c=[float(v) for v in pc],
               max_depth_um=float(np.nanpercentile(depth[scar & valid], 99)) if (scar & valid).any() else 0.0)
    out["d_f_mm"], out["h_f_mm"], out["V_f_mm3"] = cap(R, d=d)
    if dist < R:
        out["d_m_mm"], out["h_m_mm"], out["V_m_mm3"] = cap(R, h=R - dist)
    else:
        out["d_m_mm"] = out["h_m_mm"] = out["V_m_mm3"] = None
    out["k_from"] = k_from
    if k_from == "3d" and out["V_m_mm3"] is None:
        k_from = "d"
    out["k_from"] = k_from
    V = out["V_f_mm3"] if k_from == "d" else out["V_m_mm3"]
    out["V_mm3"] = V; out["h_mm"] = out["h_f_mm"] if k_from == "d" else out["h_m_mm"]
    out["V_from"] = "scar diameter d" if k_from == "d" else "3D (sphere - scar plane)"
    if V is not None and F_N and s_m:
        out["k_mm3_Nm"] = V / (F_N * s_m)
    # profiles through the centre along both axes (height relative to the sphere, µm)
    out["profiles"] = []
    for ang, lab in ((g["theta"], "d1"), (g["theta"] + np.pi / 2, "d2")):
        L = 1.6 * g["a"]; t = np.linspace(-L, L, 800)
        xx, yy = g["cx"] + t * np.cos(ang), g["cy"] + t * np.sin(ang)
        okk = (xx >= 0) & (xx < W * px) & (yy >= 0) & (yy < H * py)
        prof = np.full(t.shape, np.nan); raw = np.full(t.shape, np.nan)
        if okk.any():
            prof[okk] = nd.map_coordinates(-depth, [yy[okk] / py, xx[okk] / px], order=1, cval=np.nan)
            zr = np.where(np.isfinite(depth), z, np.nan)                 # measured heights (no-signal pixels out)
            raw[okk] = nd.map_coordinates(zr, [yy[okk] / py, xx[okk] / px], order=1, cval=np.nan)
        # measured ball and fitted sphere, levelled to the scar: height above the fitted scar plane (µm),
        # ball bulging upwards -> the flat scar is the line 0; the sphere is drawn also outside the image
        sg = 1.0 if up else -1.0
        qq = R * R - (xx - C[0]) ** 2 - (yy - C[1]) ** 2
        with np.errstate(invalid="ignore"):
            sph = (C[2] + sg * np.sqrt(np.where(qq >= 0, qq, np.nan))) * 1e3
        pln = (pc[0] + pc[1] * xx + pc[2] * yy) * 1e3
        half = g["a"] if lab == "d1" else g["b"]
        out["profiles"].append(dict(axis=lab, t=t, h=prof, half=half, raw=sg * (raw - pln),
                                    sphere=sg * (sph - pln), plane=np.where(np.abs(t) <= half, 0.0, np.nan)))
    return out


def result_text(r):
    R = r["R_ball_mm"]
    t = (f"scar ({r['tool']}): d1 = {r['d1_mm']*1e3:.1f} µm   d2 = {r['d2_mm']*1e3:.1f} µm   "
         f"d = {r['d_mm']*1e3:.1f} µm      ball R = {R:.4f} mm " + ("(from D)" if r["R_fixed"] else "(FITTED - enter D)") + "\n")
    if r["V_f_mm3"] is not None:
        t += (f"from d:   h = R - √(R² - (d/2)²) = {r['h_f_mm']*1e3:.2f} µm   "
              f"V = πh²(3R - h)/3 = {r['V_f_mm3']:.5f} mm³\n")
    if r["V_m_mm3"] is not None:
        t += (f"3D check: h (sphere ↔ scar plane) = {r['h_m_mm']*1e3:.2f} µm   d = {r['d_m_mm']*1e3:.1f} µm   "
              f"V = {r['V_m_mm3']:.5f} mm³\n")
    t += (f"visible scar pixels: V = {r['V_pix_mm3']:.5f} mm³ ({r['visible_pct']:.0f} % of the scar in the image)   "
          f"sphere fit rms {r['sphere_rms_um']:.2f} µm   scar plane rms {r['plane_rms_um']:.2f} µm")
    if "k_mm3_Nm" in r:
        t += (f"\nk = V/(F·s) = {r['k_mm3_Nm']:.3e} mm³/(N·m)   (V {'from d' if r['k_from'] == 'd' else 'from 3D h'})")
    return t


def plot_profiles(ax1, ax2, key, r):
    """Ball + fitted sphere along d1 / d2 (ax1) and depth below the sphere (ax2) - app panel."""
    ax1.set_gid("ball_profile"); ax2.set_gid("ball_profile")
    for p, col, sc in zip(r["profiles"], ("0.15", "C0"), ("red", "#d62728")):
        if "raw" not in p:
            continue
        ok = np.isfinite(p["raw"])
        ax1.plot(p["t"][ok], p["raw"][ok], color=col, lw=1.0, label=f"measured ball, along {p['axis']}")
        ax1.plot(p["t"], p["sphere"], color="red", lw=1.3, ls="--" if p["axis"] == "d2" else "-",
                 label=f"fitted sphere D = {2 * r['R_ball_mm']:g} mm" if p["axis"] == "d1" else None)
        ax1.plot(p["t"], p["plane"], color="#ffb000", lw=2.0, label="flat scar (fitted plane)" if p["axis"] == "d1" else None)
        ax1.axvline(-p["half"], color=col, lw=0.6, ls=":"); ax1.axvline(p["half"], color=col, lw=0.6, ls=":")
    ax1.set_ylabel("height relative to scar plane (µm)"); ax1.legend(fontsize=7, loc="lower center")
    ax1.set_title(f"{key}   original ball (fitted sphere) and scar   ·   scroll = zoom, right-click = reset", fontsize=9)
    for p, col in zip(r["profiles"], ("0.15", "C0")):
        ok = np.isfinite(p["h"])
        ax2.plot(p["t"][ok], p["h"][ok], color=col, lw=1.1, label=f"along {p['axis']}")
        ax2.axvline(-p["half"], color=col, lw=0.6, ls=":"); ax2.axvline(p["half"], color=col, lw=0.6, ls=":")
    p = r["profiles"][0]; ins = (np.abs(p["t"]) <= p["half"]) & np.isfinite(p["h"])
    ax2.fill_between(p["t"], p["h"], 0, where=ins & (p["h"] < 0), color="#ffb000", alpha=0.45, lw=0,
                     label="worn (below ball sphere)")
    ax2.axhline(0, color="red", lw=1.4, label="ball sphere (fit)")
    ax2.set_title("depth below the fitted sphere", fontsize=9)
    ax2.set_xlabel("distance from scar centre (mm)"); ax2.set_ylabel("height rel. sphere (µm)")
    ax2.legend(fontsize=8, loc="lower right")


def plot_ball(fig, key, img, r, show_map=True):
    """Depth below the fitted ball sphere (only with show_map - export check figure) + profiles."""
    fig.clear()
    if not show_map:                                    # app panel: ball + sphere (top), depth (bottom)
        ax1, ax2 = fig.subplots(2, 1, sharex=True, height_ratios=[1, 1])
        plot_profiles(ax1, ax2, key, r)
        return fig
    gs = fig.add_gridspec(2, 1, height_ratios=[1.7, 1])
    ax = fig.add_subplot(gs[0]); ax2 = fig.add_subplot(gs[1])
    d = r["depth"]; s = max(1, max(d.shape) // 1500); ext = img["extent"]
    sc = r["track"] & np.isfinite(d)
    lim = float(np.nanpercentile(d[sc], 99.5)) if sc.any() else 5.0
    m = ax.imshow(d[::s, ::s], extent=ext, cmap="inferno_r", vmin=-0.15 * lim, vmax=lim, interpolation="nearest")
    o = outline(r["shape"]); ax.plot(o[:, 0], o[:, 1], color="lime", lw=1.2)
    for grow in (r["gap"], r["gap"] + r["ring"]):
        o = outline(r["shape"], grow=grow); ax.plot(o[:, 0], o[:, 1], color="cyan", lw=0.8, ls="--")
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    fig.colorbar(m, ax=ax, label="depth below ball sphere (µm)", shrink=0.9)
    ax.set_title(f"{key}   (green = scar outline, cyan = unworn ring for the sphere fit)", fontsize=9)
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)")
    for p, col in zip(r["profiles"], ("C0", "C1")):
        ax2.plot(p["t"], p["h"], color=col, lw=1, label=f"along {p['axis']}")
        ax2.axvline(-p["half"], color=col, lw=0.6, ls=":"); ax2.axvline(p["half"], color=col, lw=0.6, ls=":")
    ax2.axhline(0, color="0.4", lw=0.8, ls="--", label="ball sphere (fit)")
    ax2.set_xlabel("distance from scar centre (mm)"); ax2.set_ylabel("height rel. sphere (µm)")
    ax2.legend(fontsize=7, loc="lower right")
    return fig


def height_rel_plane(img, r):
    """Measured heights (µm) for the 3D view: 0 at the scar centre, NOT levelled (the ball stays round)."""
    c = r["plane_c"]; g = r["shape"]
    r["z0_um"] = z0 = (c[0] + c[1] * g["cx"] + c[2] * g["cy"]) * 1e3
    r["h3d_sign"] = sg = 1.0 if r.get("up", True) else -1.0         # ball bulges towards +z in the view
    h = img["z"] - z0
    h[~np.isfinite(r["depth"])] = np.nan                    # no-signal pixels (dark ball flank)
    return sg * h


BALL_PART = 0.25          # part of the ball surface drawn in the 3D view (0.25 = quarter, 1 = complete ball)


def sphere_mesh(img, r, n=90, part=BALL_PART):
    """Fitted ball in the frame of height_rel_plane (x, y in mm, z in µm): a cap centred on the scar
    covering 'part' of the sphere surface (quarter by default, half-angle 60°), so the scar stays visible.
    Returns (X, Y, Z, (Xc, Yc, Zc)): ball part + the worn-away cap above the (tilted) scar plane."""
    C, R, c, g = np.asarray(r["centre"], float), r["R_ball_mm"], r["plane_c"], r["shape"]
    sg = r.get("h3d_sign", 1.0); z0 = r.get("z0_um", 0.0)
    u = np.linspace(0, 2 * np.pi, n)
    P0 = np.array([g["cx"], g["cy"], c[0] + c[1] * g["cx"] + c[2] * g["cy"]])
    # scar-plane normal, pointing from the ball centre towards the scar
    nv = np.array([-c[1], -c[2], 1.0]); nv /= np.linalg.norm(nv)
    dist = float(nv @ (P0 - C))
    if dist < 0:
        nv, dist = -nv, -dist
    e1 = np.cross(nv, [1.0, 0, 0] if abs(nv[0]) < 0.9 else [0, 1.0, 0]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(nv, e1)

    def cap(a_max, m):
        a = np.linspace(0, a_max, m)
        P = (C[:, None, None] + R * (np.cos(a)[None, None, :] * nv[:, None, None]
             + np.sin(a)[None, None, :] * (np.cos(u)[None, :, None] * e1[:, None, None]
                                           + np.sin(u)[None, :, None] * e2[:, None, None])))
        return P[0], P[1], sg * (P[2] * 1e3 - z0)

    # cap area = part * 4πR²  ->  half-angle: 1 - cos(a) = 2 * part
    X, Y, Z = cap(float(np.arccos(np.clip(1 - 2 * part, -1, 1))), n // 2 + 1)
    if dist >= R:                                                   # plane misses the sphere: no cap
        return X, Y, Z, (X[:1, :1], Y[:1, :1], np.full((1, 1), np.nan))
    return X, Y, Z, cap(float(np.arccos(dist / R)), 30)


def row(r):
    """CSV row of a ball image."""
    u = lambda v: None if v is None else v * 1e3  # noqa: E731
    return dict(tool=r["tool"], d1_um=u(r["d1_mm"]), d2_um=u(r["d2_mm"]), d_um=u(r["d_mm"]),
                D_ball_mm=2 * r["R_ball_mm"], R_ball_fitted=not r["R_fixed"],
                h_from_d_um=u(r["h_f_mm"]), V_from_d_mm3=r["V_f_mm3"],
                h_3d_um=u(r["h_m_mm"]), d_3d_um=u(r["d_m_mm"]), V_3d_mm3=r["V_m_mm3"],
                V_visible_pixels_mm3=r["V_pix_mm3"], visible_pct=r["visible_pct"],
                V_mm3=r["V_mm3"], V_from=r["V_from"], k_mm3_Nm=r.get("k_mm3_Nm"),
                sphere_rms_um=r["sphere_rms_um"], plane_rms_um=r["plane_rms_um"], gap_mm=r["gap"],
                max_depth_um=r["max_depth_um"])
