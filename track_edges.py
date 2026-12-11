"""
Manual wear-track edges built from arcs and straight lines.

A track is described by its two side edges ("e1", "e2"). Each edge is a chain of segments:
    edge = {"pts": [[x, y], ...], "segs": [{"t": "arc", "R": None}, {"t": "line"}, ...]}
Consecutive segments share their end / start point:
    line -> 1 new point after the chain end   (start, end)
    arc  -> 2 new points after the chain end  (start, through, end)
An arc is the circle through its 3 points, or - with a fixed radius R - the circle of radius R
through start and end that bulges towards the middle point.
With "concentric" on, ALL arcs of both edges share one centre (least-squares fit over all their
points = the disk centre of a rotating ball-on-disk test); each arc keeps its own radius
(mean distance of its points, or the fixed R).

The track region is the polygon  edge 1 -> edge 2 (reversed). Edge ends snapped onto the image
border are extended beyond the image, so the track mask runs cleanly out of the image there
(slices cut by the border are then left out by the analysis, as before).
"""
import numpy as np

SEG_NEW = {"line": 1, "arc": 2}      # new points a segment needs after the chain end
EDGES = ("e1", "e2")
SAMPLE_MM = 0.004                     # arc sampling step


def empty_edges():
    return {"e1": {"pts": [], "segs": []}, "e2": {"pts": [], "segs": []}, "concentric": True}


def normalise(te):
    out = empty_edges()
    if te:
        for e in EDGES:
            if te.get(e):
                out[e] = {"pts": [list(map(float, p)) for p in te[e].get("pts", [])],
                          "segs": [dict(s) for s in te[e].get("segs", [])]}
        out["concentric"] = bool(te.get("concentric", True))
    return out


def has_any(te):
    return bool(te) and any(te.get(e, {}).get("pts") for e in EDGES)


def complete(te):
    return bool(te) and all(te.get(e, {}).get("segs") for e in EDGES)


def seg_nodes(edge):
    """(first, last) point index of every segment."""
    out, i = [], 0
    for s in edge["segs"]:
        j = i + SEG_NEW[s["t"]]
        out.append((i, j)); i = j
    return out


def chain_end(edge):
    return seg_nodes(edge)[-1][1] if edge["segs"] else 0


def seg_of_node(edge, i):
    """Index of the segment that owns point i (an end point shared by two segments -> the later one)."""
    hit = None
    for k, (a, b) in enumerate(seg_nodes(edge)):
        if a <= i <= b:
            hit = k
    return hit


# ----------------------------------------------------------------------------- circles
def _circ3(p0, p1, p2):
    (x1, y1), (x2, y2), (x3, y3) = p0, p1, p2
    d = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if abs(d) < 1e-12:
        return None
    s1, s2, s3 = x1 * x1 + y1 * y1, x2 * x2 + y2 * y2, x3 * x3 + y3 * y3
    c = np.array([(s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)) / d,
                  (s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)) / d])
    return c, float(np.hypot(*(np.asarray(p0) - c)))


def _circ_R(p0, p1, p2, R):
    """Circle of radius R through p0 and p2, on the side that puts p1 closest to the arc."""
    p0, p1, p2 = map(np.asarray, (p0, p1, p2))
    v = p2 - p0; L = float(np.hypot(*v))
    if L < 1e-9:
        return None
    R = max(float(R), L / 2 + 1e-9)
    h = np.sqrt(R * R - (L / 2) ** 2); n = np.array([-v[1], v[0]]) / L; m = (p0 + p2) / 2
    c = min((m + h * n, m - h * n), key=lambda c: abs(np.hypot(*(p1 - c)) - R))
    return c, R


def _common_centre(arcs):
    """Least-squares common centre of several arcs (algebraic: x²+y² = 2cx x + 2cy y + d_k)."""
    n = len(arcs); rows, rhs = [], []
    for k, P in enumerate(arcs):
        for x, y in P:
            e = np.zeros(n); e[k] = 1
            rows.append([2 * x, 2 * y, *e]); rhs.append(x * x + y * y)
    A = np.array(rows); sol, _, rank, _ = np.linalg.lstsq(A, np.array(rhs), rcond=None)
    if rank < A.shape[1]:
        return None
    return sol[:2]


def centre_fixed_R(te, R):
    """Disk centre (x, y in mm) for the volume per angle: the centre-line radius of the track is FIXED to the
    test radius R; only the centre position and the track width are fitted to the points of both edges.
    (A free circle fit is not usable: an edge of ~1.4 mm on R = 3 mm bulges by < 0.1 mm, so a few µm of click
    error move the free centre by millimetres.)  Returns (centre, width_mm, rms_mm) or None."""
    from scipy.optimize import least_squares
    if not complete(te) or not R:
        return None
    P1, P2 = (np.array(te[e]["pts"], float) for e in EDGES)
    m = np.vstack([P1, P2]).mean(0); d = P2.mean(0) - P1.mean(0); L = np.hypot(*d)
    if L <= 0:
        return None
    n = d / L
    best = None
    for sg in (1, -1):                                         # centre on either side of the track
        f = lambda q, sg=sg: np.r_[np.hypot(*(P1 - q[:2]).T) - (R - sg * q[2] / 2),
                                   np.hypot(*(P2 - q[:2]).T) - (R + sg * q[2] / 2)]
        r = least_squares(f, np.r_[m - sg * R * n, L])
        if best is None or r.cost < best.cost:
            best = r
    return best.x[:2], float(abs(best.x[2])), float(np.sqrt(2 * best.cost / (len(P1) + len(P2))))


def fit_edges(te):
    """Geometry of every committed segment: {"e1": [seg, ...], "e2": [...], "centre": c or None}."""
    te = te or {}
    arcs = [np.array(te[e]["pts"][a:b + 1]) for e in EDGES if te.get(e)
            for s, (a, b) in zip(te[e]["segs"], seg_nodes(te[e])) if s["t"] == "arc"]
    C = _common_centre(arcs) if te.get("concentric", True) and arcs else None
    geo = {"centre": C}
    for e in EDGES:
        lst = []
        edge = te.get(e) or {"pts": [], "segs": []}
        for s, (a, b) in zip(edge["segs"], seg_nodes(edge)):
            P = np.array(edge["pts"][a:b + 1], float)
            circ = None
            if s["t"] == "arc":
                if C is not None:
                    circ = (C, float(s["R"]) if s.get("R") else float(np.hypot(*(P - C).T).mean()))
                elif s.get("R"):
                    circ = _circ_R(P[0], P[1], P[2], s["R"])
                else:
                    circ = _circ3(P[0], P[1], P[2])
            if circ is None:
                lst.append(dict(t="line", P=P[[0, -1]]))
                continue
            c, r = circ
            a0, a2, am = (np.arctan2(*(p - c)[::-1]) for p in (P[0], P[2], P[1]))
            span = (a2 - a0) % (2 * np.pi)
            sweep = span if (am - a0) % (2 * np.pi) < span else span - 2 * np.pi
            lst.append(dict(t="arc", c=np.asarray(c, float), r=float(r), a0=float(a0), sweep=float(sweep),
                            fixed=bool(s.get("R")), P=P))
        geo[e] = lst
    return geo


def sample(segs, ext0=0.0, ext1=0.0):
    """Dense polyline of a chain of segments; ext0 / ext1 extend the start / end (mm)."""
    pieces = []
    for k, g in enumerate(segs):
        e0 = ext0 if k == 0 else 0.0; e1 = ext1 if k == len(segs) - 1 else 0.0
        if g["t"] == "line":
            P = g["P"].copy(); v = P[1] - P[0]; L = np.hypot(*v)
            if L > 0:
                P[0] -= v / L * e0; P[1] += v / L * e1
            pieces.append(P)
        else:
            sg = np.sign(g["sweep"]) or 1.0
            a0 = g["a0"] - sg * e0 / g["r"]; sw = g["sweep"] + sg * (e0 + e1) / g["r"]
            n = int(np.clip(abs(sw) * g["r"] / SAMPLE_MM, 8, 1500))
            a = a0 + sw * np.linspace(0, 1, n)
            pieces.append(g["c"] + g["r"] * np.column_stack([np.cos(a), np.sin(a)]))
    return np.vstack(pieces) if pieces else np.zeros((0, 2))


def _sides(p, W, H):
    tol = 1e-6 * max(W, H); s = set()
    if p[0] <= tol: s.add("L")
    if p[0] >= W - tol: s.add("R")
    if p[1] <= tol: s.add("T")
    if p[1] >= H - tol: s.add("B")
    return s


def _corner(s1, s2, W, H, m):
    """Outside corner between two different, adjacent image sides (None if not needed)."""
    if not s1 or not s2 or s1 & s2:
        return None
    u = s1 | s2
    if {"L", "R"} <= u or {"T", "B"} <= u:
        return None
    return [-m if "L" in u else W + m, -m if "T" in u else H + m]


def track_polygon(te, extent):
    """Closed polygon (list of [x, y] in mm) of the region between the two edges, or None."""
    if not complete(te):
        return None
    geo = fit_edges(te); W, H = extent[1], extent[2]; m = 0.05 * max(W, H)
    ends = {}
    for e in EDGES:
        ed = te[e]; s0 = _sides(ed["pts"][0], W, H); s1 = _sides(ed["pts"][chain_end(ed)], W, H)
        ends[e] = (sample(geo[e], m if s0 else 0.0, m if s1 else 0.0), s0, s1)
    A, a0, a1 = ends["e1"]; B, b0, b1 = ends["e2"]
    if np.hypot(*(A[-1] - B[-1])) < np.hypot(*(A[-1] - B[0])):      # edges drawn in the same direction
        B, b0, b1 = B[::-1], b1, b0
    parts = [A]
    c = _corner(a1, b0, W, H, m)
    if c is not None:
        parts.append(np.array([c]))
    parts.append(B)
    c = _corner(b1, a0, W, H, m)
    if c is not None:
        parts.append(np.array([c]))
    return np.vstack(parts).tolist()


def summary(te):
    """Mean arc radius of each edge, centre-line radius and radial width (mm)."""
    if not has_any(te):
        return {}
    geo = fit_edges(te); out = {}
    for e in EDGES:
        rs = [g["r"] for g in geo[e] if g["t"] == "arc"]
        if rs:
            out[f"R_{e}_mm"] = float(np.mean(rs))
    if "R_e1_mm" in out and "R_e2_mm" in out:
        out["R_centre_mm"] = (out["R_e1_mm"] + out["R_e2_mm"]) / 2
        if geo["centre"] is not None:
            out["width_R_mm"] = abs(out["R_e2_mm"] - out["R_e1_mm"])
    return out


def summary_text(te, R_track=None):
    s = summary(te)
    if not s:
        return ""
    t = "edges: " + "   ".join(f"R{e[1]} = {s[f'R_{e}_mm']:.4f} mm" for e in EDGES if f"R_{e}_mm" in s)
    if "R_centre_mm" in s:
        t += f"   centre line R = {s['R_centre_mm']:.4f} mm"
        if R_track:
            t += f" (test R = {R_track:g})"
    if "width_R_mm" in s:
        t += f"   width R2-R1 = {s['width_R_mm'] * 1e3:.1f} µm"
    return t
