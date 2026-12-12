"""Carry points and curves between a 3D patch and its flattened template.

Landmark points and guide curves are placed on the 3D baffle and must be drawn on the
cut pattern at the matching places; the pattern's diameters go the other way, from the
template back onto the 3D surface for display. Both directions use the shared
triangulation: the closest triangle and its barycentric coordinates in one domain give
the position in the other.
"""

from __future__ import annotations

import numpy as np
import vtk
from vtk.util import numpy_support as vnp

from .mesh import TriMesh


def _barycentric(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
    d20, d21 = v2 @ v0, v2 @ v1
    den = d00 * d11 - d01 * d01
    if abs(den) < 1e-30:
        return np.array([1.0, 0.0, 0.0])
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    bc = np.clip(np.array([1 - v - w, v, w]), 0.0, 1.0)
    return bc / bc.sum()


def _locator(V: np.ndarray, F: np.ndarray) -> vtk.vtkCellLocator:
    pd = TriMesh(V if V.shape[1] == 3 else np.c_[V, np.zeros(len(V))], F).to_vtk()
    loc = vtk.vtkCellLocator()
    loc.SetDataSet(pd)
    loc.BuildLocator()
    loc._pd = pd  # keep the data set alive
    return loc


def _map(V_from: np.ndarray, V_to: np.ndarray, F: np.ndarray, points: np.ndarray) -> np.ndarray:
    P = np.atleast_2d(np.asarray(points, dtype=float))
    Vf = V_from if V_from.shape[1] == 3 else np.c_[V_from, np.zeros(len(V_from))]
    if P.shape[1] == 2:
        P = np.c_[P, np.zeros(len(P))]
    loc = _locator(Vf, F)
    out = np.empty((len(P), V_to.shape[1]))
    closest = [0.0, 0.0, 0.0]
    cell = vtk.reference(0)
    sub = vtk.reference(0)
    d2 = vtk.reference(0.0)
    for i, p in enumerate(P):
        loc.FindClosestPoint(p, closest, cell, sub, d2)
        f = F[int(cell)]
        bc = _barycentric(np.asarray(closest), Vf[f[0]], Vf[f[1]], Vf[f[2]])
        out[i] = bc @ V_to[f]
    return out


def map_points_to_pattern(mesh: TriMesh, uv: np.ndarray, points_world: np.ndarray) -> np.ndarray:
    """2D template positions of 3D points (projected onto the closest point of the surface)."""
    return _map(mesh.V, uv, mesh.F, points_world)


def map_points_to_surface(mesh: TriMesh, uv: np.ndarray, points_2d: np.ndarray) -> np.ndarray:
    """3D surface positions of 2D template points."""
    return _map(uv, mesh.V, mesh.F, points_2d)


def resample_polyline(points: np.ndarray, spacing: float) -> np.ndarray:
    P = np.asarray(points, dtype=float)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    if s[-1] <= 0:
        return P[:1]
    n = max(2, int(np.ceil(s[-1] / spacing)) + 1)
    t = np.linspace(0, s[-1], n)
    return np.column_stack([np.interp(t, s, P[:, k]) for k in range(P.shape[1])])


def map_polyline_to_pattern(
    mesh: TriMesh, uv: np.ndarray, polyline_world: np.ndarray, spacing_mm: float = 0.5
) -> list[np.ndarray]:
    """2D pieces of a 3D curve drawn on the surface. The curve is split where it crosses a
    relief cut (the two sides of a cut are apart on the template)."""
    P = resample_polyline(polyline_world, spacing_mm)
    Q = map_points_to_pattern(mesh, uv, P)
    if len(Q) < 2:
        return [Q]
    jump = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    breaks = np.flatnonzero(jump > max(2.0, 5 * spacing_mm)) + 1
    return [piece for piece in np.split(Q, breaks) if len(piece) >= 2]


def map_polyline_to_surface(
    mesh: TriMesh, uv: np.ndarray, polyline_2d: np.ndarray, spacing_mm: float = 0.5
) -> np.ndarray:
    """3D curve on the surface for a 2D template polyline."""
    return map_points_to_surface(mesh, uv, resample_polyline(polyline_2d, spacing_mm))


def numpy_to_vtk_points(P: np.ndarray) -> vtk.vtkPoints:
    pts = vtk.vtkPoints()
    pts.SetData(vnp.numpy_to_vtk(np.ascontiguousarray(P, dtype=float), deep=True))
    return pts
