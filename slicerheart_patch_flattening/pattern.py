"""Cut pattern of a baffle: everything that is drawn on the patch material in the OR.

A pattern carries:

- the outline, with a suture margin added outside it;
- guide curves, to orient the patch and to see uneven stretch or shear;
- typically three landmark points near structures that can be found in surgery;
- the major and minor diameter, as a size check;
- relief cuts at strongly curved places, sewn first (darts close a wedge, gussets add one).

`build_pattern` collects these from a flattened (and possibly cut) surface; the writers
put them on a page at 1:1 scale: SVG, DXF (laser cutter) and PDF (paper, print at 100 %).
The PDF writer has no dependencies, so it runs wherever the package is installed.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

from .geometric.darts import cut_mesh_along_path, recommend_darts
from .geometric.methods import flatten
from .mapping import map_points_to_pattern, map_polyline_to_pattern
from .mesh import TriMesh

# ---------------------------------------------------------------------------
# Relief cuts
# ---------------------------------------------------------------------------


def _edge_graph(mesh: TriMesh):
    e = mesh.edges()
    w = np.linalg.norm(mesh.V[e[:, 0]] - mesh.V[e[:, 1]], axis=1)
    n = mesh.n_vertices
    G = sp.coo_matrix((w, (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    return G + G.T


def relief_cut_from_points(mesh: TriMesh, rim_point: np.ndarray, tip_point: np.ndarray) -> dict:
    """A relief cut chosen by the user: from the rim vertex closest to `rim_point` to the
    interior vertex closest to `tip_point`, along the shortest edge path."""
    loop = mesh.boundary_loop()
    interior = np.flatnonzero(~mesh.is_boundary_vertex())
    entry = int(loop[np.argmin(np.linalg.norm(mesh.V[loop] - np.asarray(rim_point), axis=1))])
    apex = int(interior[np.argmin(np.linalg.norm(mesh.V[interior] - np.asarray(tip_point), axis=1))])
    dist, pred = dijkstra(_edge_graph(mesh), directed=False, indices=apex, return_predecessors=True)
    path = [entry]
    while path[-1] != apex:
        path.append(int(pred[path[-1]]))
    # Integrated curvature around the tip decides between dart and gusset
    from .geometric.darts import smoothed_curvature

    ang = float(np.rad2deg(smoothed_curvature(mesh)[apex]))
    return dict(
        apex=apex,
        entry=entry,
        path=np.array(path, dtype=np.int64),
        angle_deg=ang,
        kind="dart" if ang >= 0 else "gusset",
        length_mm=float(dist[entry]),
    )


def propose_relief_cuts(
    mesh: TriMesh,
    max_cuts: int = 2,
    min_angle_deg: float = 8.0,
    max_error_pct: float | None = 8.0,
    method: str = "arap",
) -> list[dict]:
    """Relief cuts at the places of concentrated curvature. The neighbourhood radius grows
    with the patch size (4 mm for an infant atrial baffle).

    No cut is proposed if the surface flattens well without one: when the 95th percentile
    of the edge length errors of the uncut pattern (`method`) is at most `max_error_pct`.
    None proposes cuts wherever the curvature is high enough."""
    if max_error_pct is not None and uncut_length_error_pct(mesh, method) <= max_error_pct:
        return []
    radius = float(np.clip(0.12 * np.sqrt(mesh.area()), 3.0, 8.0))
    return recommend_darts(mesh, max_darts=max_cuts, radius_mm=radius, min_angle_deg=min_angle_deg)


def uncut_length_error_pct(mesh: TriMesh, method: str = "arap") -> float:
    """95th percentile of the edge length errors (%) of the surface flattened without cuts."""
    from .metrics import distortion_metrics

    return float(distortion_metrics(mesh, flatten(mesh, method).uv)["edge_rel_err_p95_abs_pct"])


def flatten_with_relief_cuts(mesh: TriMesh, cuts: list[dict], method: str = "arap", **kw):
    """Slit the surface along the cuts and flatten it.

    Returns (cut_mesh, uv, original_vertex_ids, applied_cuts). Each applied cut gains
    'uv_sides' (the two 2D polylines of the slit, rim to tip), 'rim_opening_mm' (distance
    between the two copies of the rim vertex: the width of the wedge to remove for a dart)
    and 'opening_angle_deg' (angle of the wedge at the tip, measured on the template).
    """
    cut = mesh
    orig = np.arange(mesh.n_vertices)
    applied = []
    for c in cuts:
        try:
            cut, o = cut_mesh_along_path(cut, c["path"])
        except ValueError:
            continue
        orig = orig[o]
        applied.append(dict(c))
    res = flatten(cut, method, **kw)
    uv = res.uv
    for c in applied:
        copies = [np.flatnonzero(orig == v) for v in c["path"]]
        side_a = np.array([uv[ids[0]] for ids in copies])
        side_b = np.array([uv[ids[-1]] for ids in copies])
        c["uv_sides"] = (side_a, side_b)
        c["rim_opening_mm"] = float(np.linalg.norm(side_a[0] - side_b[0]))
        tip = side_a[-1]
        va, vb = side_a[0] - tip, side_b[0] - tip
        cosang = va @ vb / max(np.linalg.norm(va) * np.linalg.norm(vb), 1e-12)
        c["opening_angle_deg"] = float(np.rad2deg(np.arccos(np.clip(cosang, -1, 1))))
    return cut, uv, orig, applied


# ---------------------------------------------------------------------------
# Diameters
# ---------------------------------------------------------------------------


def pattern_diameters(outline: np.ndarray, samples: int = 200) -> dict:
    """Major diameter (longest chord of the outline) and minor diameter (longest chord
    perpendicular to it), as 2D end points and lengths in mm."""
    from shapely.geometry import LineString, Polygon

    O = np.asarray(outline, dtype=float)
    d = np.linalg.norm(O[:, None] - O[None], axis=2)
    i, j = np.unravel_index(d.argmax(), d.shape)
    a, b = O[i], O[j]
    axis = (b - a) / d[i, j]
    perp = np.array([-axis[1], axis[0]])
    poly = Polygon(O).buffer(0)
    reach = 2 * d[i, j]
    best = (0.0, a, a)
    for t in np.linspace(0, 1, samples)[1:-1]:
        c = a + t * (b - a)
        inter = poly.intersection(LineString([c - reach * perp, c + reach * perp]))
        for g in getattr(inter, "geoms", [inter]):
            if g.is_empty or g.geom_type != "LineString":
                continue
            P = np.asarray(g.coords)
            if g.length > best[0]:
                best = (g.length, P[0], P[-1])
    return {
        "major": (a, b, float(d[i, j])),
        "minor": (np.asarray(best[1]), np.asarray(best[2]), float(best[0])),
    }


# ---------------------------------------------------------------------------
# Pattern
# ---------------------------------------------------------------------------


@dataclass
class Pattern:
    """A cut pattern in template coordinates (mm, x right, y up, seen from the labelled side)."""

    outline: np.ndarray
    title: str = ""
    side_label: str = ""
    suture_margin_mm: float = 0.0
    landmarks: dict = field(default_factory=dict)  # name -> (2,)
    guide_curves: list = field(default_factory=list)  # (name, [(k,2) pieces])
    diameters: dict = field(default_factory=dict)  # name -> (p0, p1, length)
    cuts: list = field(default_factory=list)  # dicts with kind, uv_sides, angle, opening
    notes: list = field(default_factory=list)  # extra text lines

    def margin_outline(self) -> np.ndarray:
        if not self.suture_margin_mm:
            return self.outline
        from shapely.geometry import Polygon

        poly = Polygon(self.outline).buffer(0).buffer(self.suture_margin_mm, join_style=1)
        if poly.geom_type != "Polygon":
            poly = max(poly.geoms, key=lambda g: g.area)
        return np.asarray(poly.exterior.coords)[:-1]

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        P = [self.margin_outline(), self.outline]
        P += [np.atleast_2d(v) for v in self.landmarks.values()]
        A = np.vstack(P)
        return A.min(0), A.max(0)

    def gusset_pieces(self) -> list[np.ndarray]:
        """Wedge pieces to add for gussets (isosceles triangles, tip angle = missing angle)."""
        pieces = []
        for c in self.cuts:
            if c.get("kind") != "gusset":
                continue
            ang = np.deg2rad(abs(c.get("angle_deg", 0.0)))
            L = c.get("length_mm", 0.0)
            pieces.append(
                np.array(
                    [[0, 0], [L * np.cos(ang / 2), L * np.sin(ang / 2)], [L * np.cos(ang / 2), -L * np.sin(ang / 2)]]
                )
            )
        return pieces


def build_pattern(
    mesh: TriMesh,
    uv: np.ndarray,
    cuts: list[dict] | None = None,
    landmarks_world: dict | None = None,
    guide_curves_world: dict | None = None,
    suture_margin_mm: float = 0.0,
    title: str = "",
    side_label: str = "",
) -> Pattern:
    """Collect the pattern of a flattened surface. `mesh` is the (cut) 3D surface that `uv`
    flattens; landmarks and guide curves are given in the same 3D coordinates."""
    outline = uv[mesh.boundary_loop()]
    pat = Pattern(outline=outline, title=title, side_label=side_label, suture_margin_mm=suture_margin_mm)
    for name, p in (landmarks_world or {}).items():
        pat.landmarks[name] = map_points_to_pattern(mesh, uv, np.atleast_2d(p))[0]
    for name, curve in (guide_curves_world or {}).items():
        pat.guide_curves.append((name, map_polyline_to_pattern(mesh, uv, np.asarray(curve))))
    pat.diameters = pattern_diameters(outline)
    pat.cuts = list(cuts or [])
    return pat


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------

MM_TO_PT = 72.0 / 25.4
A4 = (210.0, 297.0)


def _page_layout(pat: Pattern, margin_mm: float = 15.0, header_mm: float = 28.0):
    """Page size (mm) and the offset that maps template coordinates to page coordinates."""
    lo, hi = pat.bounds()
    pieces = pat.gusset_pieces()
    extra_w = 0.0
    if pieces:
        extra_w = max(p[:, 0].max() for p in pieces) + 10.0
    w = hi[0] - lo[0] + extra_w + 2 * margin_mm
    h = hi[1] - lo[1] + 2 * margin_mm + header_mm
    page = (max(A4[0], w), max(A4[1], h))
    # center the pattern horizontally, below the header
    off = np.array([(page[0] - (hi[0] - lo[0] + extra_w)) / 2 - lo[0], page[1] - header_mm - margin_mm - hi[1]])
    return page, off, hi[0] + off[0] + 10.0


def _elements(pat: Pattern):
    """Drawing primitives in template coordinates: (kind, data, style)."""
    els = []
    els.append(("poly", pat.outline, dict(color=(0, 0, 0), width=0.35, closed=True, dash=None)))
    if pat.suture_margin_mm:
        els.append(("poly", pat.margin_outline(), dict(color=(0.8, 0, 0), width=0.3, closed=True, dash=(1.5, 1.0))))
    for name, (p0, p1, length) in pat.diameters.items():
        els.append(("poly", np.array([p0, p1]), dict(color=(0.3, 0.3, 0.3), width=0.2, closed=False, dash=(3, 1.5))))
        mid = (np.asarray(p0) + np.asarray(p1)) / 2
        els.append(
            (
                "text",
                (mid + np.array([0.8, 0.8]), f"{'D1' if name == 'major' else 'D2'} {length:.1f} mm"),
                dict(color=(0.3, 0.3, 0.3), size=2.6),
            )
        )
    for k, c in enumerate(pat.cuts, start=1):
        if "uv_sides" not in c:
            continue
        a, b = c["uv_sides"]
        style = dict(color=(0, 0.25, 0.8), width=0.3, closed=False, dash=None)
        els.append(("poly", np.asarray(a), style))
        els.append(("poly", np.asarray(b), style))
        tip = np.asarray(a)[-1]
        label = f"{'Dart' if c['kind'] == 'dart' else 'Gusset'} {k}: {abs(c.get('angle_deg', 0)):.0f} deg"
        if c["kind"] == "dart":
            label += f", {c.get('rim_opening_mm', 0):.1f} mm at rim"
        els.append(("text", (tip + np.array([0.8, -2.5]), label), dict(color=(0, 0.25, 0.8), size=2.6)))
    for name, pieces in pat.guide_curves:
        for piece in pieces:
            els.append(
                ("poly", np.asarray(piece), dict(color=(0, 0.55, 0.3), width=0.25, closed=False, dash=(1.0, 0.8)))
            )
        if pieces:
            p = np.asarray(pieces[0])[0]
            els.append(("text", (p + np.array([0.6, 0.6]), name), dict(color=(0, 0.55, 0.3), size=2.4)))
    for name, p in pat.landmarks.items():
        els.append(("circle", (np.asarray(p), 0.9), dict(color=(0.75, 0.3, 0), width=0.3)))
        els.append(("text", (np.asarray(p) + np.array([1.3, 1.0]), name), dict(color=(0.75, 0.3, 0), size=2.8)))
    return els


def _header_lines(pat: Pattern) -> list[str]:
    lines = [pat.title or "Baffle pattern"]
    if pat.side_label:
        lines.append(f"Printed side: {pat.side_label}")
    info = []
    if "major" in pat.diameters:
        info.append(f"D1 {pat.diameters['major'][2]:.1f} mm x D2 {pat.diameters['minor'][2]:.1f} mm")
    if pat.suture_margin_mm:
        info.append(f"suture margin {pat.suture_margin_mm:.1f} mm (dashed red)")
    if info:
        lines.append(", ".join(info))
    lines += pat.notes
    lines.append(
        f"Print at 100 % (no scaling). The square must measure 10 x 10 mm. Created {datetime.date.today().isoformat()}."
    )
    return lines


def write_pattern_svg(path: str, pat: Pattern):
    page, off, _ = _page_layout(pat)
    H = page[1]

    def tr(P):
        P = np.atleast_2d(np.asarray(P, dtype=float)) + off
        return np.c_[P[:, 0], H - P[:, 1]]

    def col(c):
        return "rgb({},{},{})".format(*[int(255 * x) for x in c])

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{page[0]:.2f}mm" height="{page[1]:.2f}mm" viewBox="0 0 {page[0]:.3f} {page[1]:.3f}">',
        f"<title>{_xml(pat.title)}</title>",
    ]
    for kind, data, st in _elements(pat):
        if kind == "poly":
            P = tr(data)
            d = "M " + " L ".join(f"{x:.3f},{y:.3f}" for x, y in P) + (" Z" if st["closed"] else "")
            dash = f' stroke-dasharray="{st["dash"][0]},{st["dash"][1]}"' if st.get("dash") else ""
            out.append(f'<path d="{d}" fill="none" stroke="{col(st["color"])}" stroke-width="{st["width"]}"{dash}/>')
        elif kind == "circle":
            (c, r) = data
            x, y = tr(c)[0]
            out.append(
                f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{r}" fill="none" stroke="{col(st["color"])}" stroke-width="{st["width"]}"/>'
            )
        elif kind == "text":
            p, text = data
            x, y = tr(p)[0]
            out.append(
                f'<text x="{x:.3f}" y="{y:.3f}" font-family="Helvetica, Arial, sans-serif" font-size="{st["size"]}" fill="{col(st["color"])}">{_xml(text)}</text>'
            )
    for k, piece in enumerate(pat.gusset_pieces(), start=1):
        P = tr(piece + np.array([_page_layout(pat)[2] - off[0], 0]))
        d = "M " + " L ".join(f"{x:.3f},{y:.3f}" for x, y in P) + " Z"
        out.append(f'<path d="{d}" fill="none" stroke="rgb(0,64,204)" stroke-width="0.3"/>')
    y = 12.0
    for i, line in enumerate(_header_lines(pat)):
        out.append(
            f'<text x="15" y="{y:.1f}" font-family="Helvetica, Arial, sans-serif" font-size="{4.2 if i == 0 else 3.2}">{_xml(line)}</text>'
        )
        y += 5.5 if i == 0 else 4.4
    out.append(
        f'<rect x="{page[0] - 25:.2f}" y="8" width="10" height="10" fill="none" stroke="black" stroke-width="0.3"/>'
    )
    out.append(
        f'<text x="{page[0] - 25:.2f}" y="22" font-family="Helvetica, Arial, sans-serif" font-size="2.6">10 mm</text>'
    )
    out.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))


def _xml(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def _pdf_text(s: str) -> str:
    s = str(s).encode("latin-1", "replace").decode("latin-1")
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def write_pattern_pdf(path: str, pat: Pattern):
    """Single-page PDF at exact physical size (A4 or larger if the pattern does not fit)."""
    page, off, gusset_x = _page_layout(pat)
    k = MM_TO_PT
    ops = ["1 J 1 j"]

    def pt(p):
        q = np.asarray(p, dtype=float) + off
        return q[0] * k, q[1] * k

    for kind, data, st in _elements(pat):
        r, g, b = st["color"]
        if kind == "poly":
            P = np.atleast_2d(data)
            ops.append(f"{r:.3f} {g:.3f} {b:.3f} RG {st['width'] * k:.3f} w")
            ops.append(f"[{st['dash'][0] * k:.2f} {st['dash'][1] * k:.2f}] 0 d" if st.get("dash") else "[] 0 d")
            x, y = pt(P[0])
            seg = [f"{x:.3f} {y:.3f} m"] + ["{:.3f} {:.3f} l".format(*pt(p)) for p in P[1:]]
            ops.append(" ".join(seg) + (" h S" if st["closed"] else " S"))
        elif kind == "circle":
            (c, rad) = data
            x, y = pt(c)
            rr = rad * k
            m = 0.5523 * rr
            ops.append(f"{r:.3f} {g:.3f} {b:.3f} RG {st['width'] * k:.3f} w [] 0 d")
            ops.append(
                f"{x + rr:.3f} {y:.3f} m {x + rr:.3f} {y + m:.3f} {x + m:.3f} {y + rr:.3f} {x:.3f} {y + rr:.3f} c "
                f"{x - m:.3f} {y + rr:.3f} {x - rr:.3f} {y + m:.3f} {x - rr:.3f} {y:.3f} c "
                f"{x - rr:.3f} {y - m:.3f} {x - m:.3f} {y - rr:.3f} {x:.3f} {y - rr:.3f} c "
                f"{x + m:.3f} {y - rr:.3f} {x + rr:.3f} {y - m:.3f} {x + rr:.3f} {y:.3f} c h S"
            )
        elif kind == "text":
            p, text = data
            x, y = pt(p)
            ops.append(
                f"BT {r:.3f} {g:.3f} {b:.3f} rg /F1 {st['size'] * k:.2f} Tf {x:.3f} {y:.3f} Td ({_pdf_text(text)}) Tj ET"
            )
    for piece in pat.gusset_pieces():
        P = piece + np.array([gusset_x - off[0], 0])
        ops.append(f"0 0.25 0.8 RG {0.3 * k:.3f} w [] 0 d")
        x, y = pt(P[0])
        ops.append(f"{x:.3f} {y:.3f} m " + " ".join("{:.3f} {:.3f} l".format(*pt(p)) for p in P[1:]) + " h S")
    W, H = page[0] * k, page[1] * k
    y = H - 12 * k
    for i, line in enumerate(_header_lines(pat)):
        size = (4.2 if i == 0 else 3.2) * k
        ops.append(f"BT 0 0 0 rg /F1 {size:.2f} Tf {15 * k:.3f} {y:.3f} Td ({_pdf_text(line)}) Tj ET")
        y -= (5.5 if i == 0 else 4.4) * k
    sx, sy = W - 25 * k, H - 18 * k
    ops.append(f"0 0 0 RG {0.3 * k:.3f} w [] 0 d {sx:.3f} {sy:.3f} {10 * k:.3f} {10 * k:.3f} re S")
    ops.append(f"BT 0 0 0 rg /F1 {2.6 * k:.2f} Tf {sx:.3f} {sy - 4 * k:.3f} Td (10 mm) Tj ET")
    content = "\n".join(ops).encode("latin-1")
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {W:.3f} {H:.3f}] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>".encode(),
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        f"<< /Title ({_pdf_text(pat.title)}) /Producer (slicerheart_patch_flattening) >>".encode("latin-1"),
    ]
    data = b"%PDF-1.4\n"
    offsets = []
    for i, o in enumerate(objs, start=1):
        offsets.append(len(data))
        data += f"{i} 0 obj\n".encode() + o + b"\nendobj\n"
    xref = len(data)
    data += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    data += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    data += (
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R /Info {len(objs)} 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    with open(path, "wb") as f:
        f.write(data)


def write_pattern_dxf(path: str, pat: Pattern):
    """DXF (mm) with one layer per element: CUT, SUTURE_MARGIN, RELIEF_CUT, GUIDE, DIAMETER, LANDMARK."""

    def lwpoly(P, layer, closed):
        s = ["0", "LWPOLYLINE", "8", layer, "90", str(len(P)), "70", "1" if closed else "0"]
        for x, y in P:
            s += ["10", f"{x:.4f}", "20", f"{y:.4f}"]
        return s

    body = ["0", "SECTION", "2", "HEADER", "9", "$INSUNITS", "70", "4", "0", "ENDSEC", "0", "SECTION", "2", "ENTITIES"]
    body += lwpoly(pat.outline, "CUT", True)
    if pat.suture_margin_mm:
        body += lwpoly(pat.margin_outline(), "SUTURE_MARGIN", True)
    for c in pat.cuts:
        for side in c.get("uv_sides", ()):
            body += lwpoly(np.asarray(side), "RELIEF_CUT", False)
    for _, pieces in pat.guide_curves:
        for piece in pieces:
            body += lwpoly(np.asarray(piece), "GUIDE", False)
    for p0, p1, _ in pat.diameters.values():
        body += lwpoly(np.array([p0, p1]), "DIAMETER", False)
    for name, p in pat.landmarks.items():
        body += ["0", "CIRCLE", "8", "LANDMARK", "10", f"{p[0]:.4f}", "20", f"{p[1]:.4f}", "40", "0.9"]
        body += [
            "0",
            "TEXT",
            "8",
            "LANDMARK",
            "10",
            f"{p[0] + 1.3:.4f}",
            "20",
            f"{p[1] + 1.0:.4f}",
            "40",
            "2.5",
            "1",
            str(name),
        ]
    body += ["0", "ENDSEC", "0", "EOF"]
    with open(path, "w") as f:
        f.write("\n".join(body) + "\n")
