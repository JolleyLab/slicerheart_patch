"""Baffle surface generation from a closed suture line and optional interior points.

This is the surface model of the SlicerHeart Baffle Planner (Vigil et al. 2021), moved
here so that baffles can be generated without Slicer (batch processing, regression tests):
a triangulated unit disk is warped by a thin-plate spline that maps the disk rim onto the
suture line and the closest disk points onto the interior "surface points" that give the
baffle its bulge.

The output has a single boundary loop that follows the suture line, which is what the
flattening methods need.
"""

from __future__ import annotations

import numpy as np
import vtk
from vtk.util import numpy_support as vnp

DEFAULT_BOUNDARY_POINTS = 80
DEFAULT_RADIAL_RESOLUTION = 60
# vtkDelaunay2D merge tolerance (fraction of the disk's bounding box diagonal). The Baffle Planner used 0.01,
# which merges about half of the rim points with the next ring; 0.002 keeps every rim point and still
# removes the tiny triangles near the disk center.
DEFAULT_MERGE_TOLERANCE = 0.002


def resample_closed_curve(points: np.ndarray, n: int) -> np.ndarray:
    """`n` points equally spaced along the closed polyline `points` (first point kept)."""
    P = np.asarray(points, dtype=float)
    if len(P) < 3:
        raise ValueError("a closed curve needs at least 3 points")
    if np.linalg.norm(P[0] - P[-1]) < 1e-9:
        P = P[:-1]
    Q = np.vstack([P, P[:1]])
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    length = s[-1]
    if length <= 0:
        raise ValueError("curve has zero length")
    t = np.arange(n) * length / n
    out = np.empty((n, 3))
    for k in range(3):
        out[:, k] = np.interp(t, s, Q[:, k])
    return out


def _unit_disk(radius: float, boundary_points: int, radial_resolution: int, tolerance: float) -> vtk.vtkPolyData:
    disk = vtk.vtkDiskSource()
    disk.SetOuterRadius(radius)
    disk.SetInnerRadius(0.0)
    disk.SetCircumferentialResolution(boundary_points)
    disk.SetRadialResolution(radial_resolution)
    tri = vtk.vtkDelaunay2D()
    tri.SetTolerance(tolerance)
    tri.SetInputConnection(disk.GetOutputPort())
    tri.Update()
    return tri.GetOutput()


def _warp(polydata: vtk.vtkPolyData, source: np.ndarray, target: np.ndarray) -> vtk.vtkPolyData:
    src = vtk.vtkPoints()
    src.SetData(vnp.numpy_to_vtk(np.ascontiguousarray(source, dtype=float), deep=True))
    tgt = vtk.vtkPoints()
    tgt.SetData(vnp.numpy_to_vtk(np.ascontiguousarray(target, dtype=float), deep=True))
    tps = vtk.vtkThinPlateSplineTransform()
    tps.SetSourceLandmarks(src)
    tps.SetTargetLandmarks(tgt)
    f = vtk.vtkTransformFilter()
    f.SetTransform(tps)
    f.SetInputData(polydata)
    f.Update()
    return f.GetOutput()


def tps_patch_surface(
    curve_points: np.ndarray,
    surface_points: np.ndarray | None = None,
    radius_scale: float = 1.0,
    boundary_points: int = DEFAULT_BOUNDARY_POINTS,
    radial_resolution: int = DEFAULT_RADIAL_RESOLUTION,
    merge_tolerance: float = DEFAULT_MERGE_TOLERANCE,
) -> vtk.vtkPolyData:
    """Thin baffle surface spanning a closed curve.

    Args:
        curve_points: (n, 3) points of the closed suture line, in order (a densely sampled curve).
        surface_points: (m, 3) optional points that the surface must pass through.
        radius_scale: 1.0 makes the surface edge fit the curve; larger values extend it beyond.
        boundary_points: number of curve samples used as spline landmarks (and rim vertices).
        radial_resolution: number of vertex rings of the disk.
        merge_tolerance: vtkDelaunay2D tolerance; 0.01 reproduces the Baffle Planner mesh exactly.

    Returns:
        vtkPolyData with triangles and point normals; one boundary loop.
    """
    target_rim = resample_closed_curve(curve_points, boundary_points)
    angles = 2 * np.pi * np.arange(boundary_points) / boundary_points
    source_rim = np.c_[np.cos(angles), np.sin(angles), np.zeros(boundary_points)]

    # Locate the surface points on the disk using the surface warped by the rim alone
    disk1 = _unit_disk(1.0, boundary_points, radial_resolution, merge_tolerance)
    source, target = source_rim, target_rim
    sp = np.zeros((0, 3)) if surface_points is None else np.atleast_2d(np.asarray(surface_points, dtype=float))
    if len(sp):
        rim_only = _warp(disk1, source_rim, target_rim)
        locator = vtk.vtkPointLocator()
        locator.SetDataSet(rim_only)
        locator.BuildLocator()
        disk_points = vnp.vtk_to_numpy(disk1.GetPoints().GetData())
        ids = [locator.FindClosestPoint(p) for p in sp]
        source = np.vstack([source_rim, disk_points[ids]])
        target = np.vstack([target_rim, sp])

    disk = (
        _unit_disk(radius_scale, boundary_points, radial_resolution, merge_tolerance) if radius_scale != 1.0 else disk1
    )
    warped = _warp(disk, source, target)
    clean = vtk.vtkCleanPolyData()
    clean.SetInputData(warped)
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputConnection(clean.GetOutputPort())
    normals.ConsistencyOn()
    normals.SplittingOff()
    normals.Update()
    out = vtk.vtkPolyData()
    out.DeepCopy(normals.GetOutput())
    return out


def thicken(polydata: vtk.vtkPolyData, positive_mm: float, negative_mm: float) -> vtk.vtkPolyData:
    """Closed shell from a thin surface: offset by `-negative_mm` along the normals, then
    extruded by `positive_mm + negative_mm` (same as the Baffle Planner thickness)."""
    if positive_mm <= 0 and negative_mm <= 0:
        out = vtk.vtkPolyData()
        out.DeepCopy(polydata)
        return out
    offset = vtk.vtkWarpVector()
    offset.SetInputData(polydata)
    offset.SetInputArrayToProcess(0, 0, 0, vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS, vtk.vtkDataSetAttributes.NORMALS)
    offset.SetScaleFactor(-negative_mm)
    offset.Update()
    shifted = offset.GetOutput()
    shifted.GetPointData().SetNormals(polydata.GetPointData().GetNormals())
    extrude = vtk.vtkLinearExtrusionFilter()
    extrude.SetInputData(shifted)
    extrude.SetExtrusionTypeToNormalExtrusion()
    extrude.SetScaleFactor(negative_mm + positive_mm)
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputConnection(extrude.GetOutputPort())
    normals.AutoOrientNormalsOn()
    normals.Update()
    out = vtk.vtkPolyData()
    out.DeepCopy(normals.GetOutput())
    return out
