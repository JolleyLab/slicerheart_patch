"""Baffle planning helpers: surface generation, template orientation, mapping, relief cuts and patterns."""

import numpy as np
import pytest

from slicerheart_patch_flattening import slicer_api
from slicerheart_patch_flattening.geometric.methods import flatten
from slicerheart_patch_flattening.mapping import (
    map_points_to_pattern,
    map_points_to_surface,
    map_polyline_to_pattern,
)
from slicerheart_patch_flattening.metrics import distortion_metrics
from slicerheart_patch_flattening.pattern import (
    build_pattern,
    flatten_with_relief_cuts,
    pattern_diameters,
    propose_relief_cuts,
    relief_cut_from_points,
    uncut_length_error_pct,
    write_pattern_dxf,
    write_pattern_pdf,
    write_pattern_svg,
)
from slicerheart_patch_flattening.surface import resample_closed_curve, thicken, tps_patch_surface

pytest.importorskip("shapely")


def circle(radius, n=48, z=0.0, squash=1.0):
    t = 2 * np.pi * np.arange(n) / n
    return np.c_[radius * np.cos(t), squash * radius * np.sin(t), np.full(n, z)]


def dome(radius=20.0, height=6.0):
    return tps_patch_surface(circle(radius), np.array([[0.0, 0.0, height]]))


def signed_areas(uv, F):
    a, b, c = uv[F[:, 0]], uv[F[:, 1]], uv[F[:, 2]]
    return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])


def test_resample_closed_curve_is_equally_spaced():
    P = resample_closed_curve(circle(10.0, n=7), 40)
    seg = np.linalg.norm(np.diff(np.vstack([P, P[:1]]), axis=0), axis=1)
    np.testing.assert_allclose(seg, seg.mean(), rtol=0.3)
    assert len(P) == 40


def test_tps_surface_spans_the_curve_and_passes_through_surface_points(metrics):
    pd = dome()
    mesh = slicer_api.surface_mesh(pd)
    loop = mesh.boundary_loop()
    assert len(loop) == 80
    legacy = slicer_api.surface_mesh(tps_patch_surface(circle(20.0), np.array([[0.0, 0.0, 6.0]]), merge_tolerance=0.01))
    assert len(legacy.boundary_loop()) < 80  # the Baffle Planner mesh merges rim points
    r = np.linalg.norm(mesh.V[loop][:, :2], axis=1)
    np.testing.assert_allclose(r, 20.0, atol=0.6)
    np.testing.assert_allclose(mesh.V[:, 2].max(), 6.0, atol=0.3)
    metrics.record("tps_dome_apex_height_mm", mesh.V[:, 2].max(), direction="record")


def test_thicken_offsets_both_sides():
    flat = tps_patch_surface(circle(10.0))
    shell = thicken(flat, 1.0, 0.5)
    b = shell.GetBounds()
    np.testing.assert_allclose(b[5] - b[4], 1.5, atol=1e-6)
    assert shell.GetNumberOfCells() > 2 * flat.GetNumberOfCells()


@pytest.mark.parametrize("method", ["arap", "lscm"])
def test_template_is_not_mirrored(method):
    """A planar, asymmetric patch seen from its normal side must flatten to itself up to a rotation."""
    outline = np.array([[0, 0, 0], [30, 0, 0], [30, 8, 0], [10, 8, 0], [10, 25, 0], [0, 25, 0]], float)
    dense = np.vstack([np.linspace(outline[i], outline[(i + 1) % 6], 12, endpoint=False) for i in range(6)])
    pd = tps_patch_surface(dense)
    mesh = slicer_api.surface_mesh(pd)
    for m in (mesh, type(mesh)(mesh.V, mesh.F[:, ::-1].copy())):
        uv = flatten(m, method).uv
        assert np.sum(signed_areas(uv, m.F)) > 0
        # linear map from the 3D plane (seen from the face normals) to the template
        n = m.face_normals().mean(0)
        xy = m.V[:, :2] if n[2] > 0 else np.c_[m.V[:, 0], -m.V[:, 1]]
        A, *_ = np.linalg.lstsq(np.c_[xy - xy.mean(0)], uv - uv.mean(0), rcond=None)
        assert np.linalg.det(A) > 0


def test_flatten_polydata_follows_input_normals():
    pd = dome()
    flat, _, _ = slicer_api.flatten_polydata(pd, with_metrics=False)
    mesh = slicer_api.surface_mesh(pd)
    from vtk.util.numpy_support import vtk_to_numpy

    uv = vtk_to_numpy(flat.GetPoints().GetData())[:, :2]
    normals = vtk_to_numpy(pd.GetPointData().GetNormals())
    assert np.dot(mesh.face_normals().mean(0), normals.mean(0)) > 0
    assert np.sum(signed_areas(uv, mesh.F)) > 0


def test_mapping_round_trip():
    pd = dome(height=4.0)
    mesh = slicer_api.surface_mesh(pd)
    uv = flatten(mesh, "arap").uv
    P = mesh.V[[5, 100, 400, 900]] * 0.999
    Q = map_points_to_surface(mesh, uv, map_points_to_pattern(mesh, uv, P))
    np.testing.assert_allclose(Q, mesh.V[[5, 100, 400, 900]], atol=0.2)
    pieces = map_polyline_to_pattern(mesh, uv, np.array([[-15, 0, 2.0], [15, 0, 2.0]]))
    assert len(pieces) == 1
    length2d = np.linalg.norm(np.diff(pieces[0], axis=0), axis=1).sum()
    assert 28 < length2d < 36


def test_pattern_diameters_of_ellipse():
    t = 2 * np.pi * np.arange(200) / 200
    d = pattern_diameters(np.c_[20 * np.cos(t), 8 * np.sin(t)])
    np.testing.assert_allclose(d["major"][2], 40.0, atol=0.1)
    np.testing.assert_allclose(d["minor"][2], 16.0, atol=0.2)


def test_relief_cuts_reduce_distortion_of_a_deep_dome(metrics):
    pd = dome(radius=15.0, height=10.0)
    mesh = slicer_api.surface_mesh(pd)
    base = distortion_metrics(mesh, flatten(mesh, "arap").uv)
    cuts = propose_relief_cuts(mesh, max_cuts=3)
    assert cuts and all(c["kind"] == "dart" for c in cuts)
    cut, uv, orig, applied = flatten_with_relief_cuts(mesh, cuts, "arap")
    assert len(applied) == len(cuts)
    assert cut.n_vertices > mesh.n_vertices
    assert all(c["rim_opening_mm"] > 0.5 for c in applied)
    after = distortion_metrics(cut, uv)
    metrics.record("dome_edge_err_p95_pct_no_cuts", base["edge_rel_err_p95_abs_pct"], direction="record")
    metrics.record("dome_edge_err_p95_pct_with_cuts", after["edge_rel_err_p95_abs_pct"])
    assert after["edge_rel_err_p95_abs_pct"] < base["edge_rel_err_p95_abs_pct"]


def test_no_relief_cuts_for_a_nearly_flat_patch():
    mesh = slicer_api.surface_mesh(dome(radius=20.0, height=3.0))
    assert uncut_length_error_pct(mesh) <= 8.0
    assert propose_relief_cuts(mesh) == []
    # Without the error limit the curvature alone decides
    assert propose_relief_cuts(mesh, max_error_pct=None, min_angle_deg=1.0)


def test_user_relief_cut():
    pd = dome(radius=15.0, height=8.0)
    mesh = slicer_api.surface_mesh(pd)
    c = relief_cut_from_points(mesh, [15.0, 0, 0], [0, 0, 8.0])
    assert c["path"][0] == c["entry"] and c["path"][-1] == c["apex"]
    assert c["kind"] == "dart"
    assert 12 < c["length_mm"] < 25


def test_pattern_files(tmp_path):
    pd = dome(radius=15.0, height=8.0)
    flat, cut, uv, applied, _ = slicer_api.flatten_polydata_with_cuts(
        pd, propose_relief_cuts(slicer_api.surface_mesh(pd), 2)
    )
    assert flat.GetPointData().GetArray("original_vertex_id") is not None
    pat = build_pattern(
        cut,
        uv,
        cuts=applied,
        landmarks_world={"L1": [15, 0, 0], "L2": [0, 15, 0], "L3": [-15, 0, 0]},
        guide_curves_world={"G1": np.array([[-14, 0, 3.0], [14, 0, 3.0]])},
        suture_margin_mm=2.0,
        title="Test baffle",
        side_label="pulmonary venous side",
    )
    assert pat.diameters["minor"][2] < pat.diameters["major"][2]
    for name, writer in (("p.pdf", write_pattern_pdf), ("p.svg", write_pattern_svg), ("p.dxf", write_pattern_dxf)):
        writer(str(tmp_path / name), pat)
    pdf = (tmp_path / "p.pdf").read_bytes()
    assert pdf.startswith(b"%PDF-1.4") and b"/MediaBox [0 0 595.276 841.890]" in pdf
    assert b"Printed side: pulmonary venous side" in pdf
    svg = (tmp_path / "p.svg").read_text()
    assert 'width="210.00mm"' in svg and "L2" in svg
    assert "LANDMARK" in (tmp_path / "p.dxf").read_text()
