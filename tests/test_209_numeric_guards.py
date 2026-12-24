"""2.0.9 PR 1 numeric guards.

* impeller_probe: find_frame no longer raises ZeroDivisionError ("Weights sum to zero, can't be
  normalized") when no axial back-face candidates exist at the rim (l_bracket), or when the weights are
  zero / near-zero / non-finite. probe() returns a clean non-impeller result.
* hub_revolve: profile points closer than OCC's confusion tolerance are merged before the B-spline is
  built, and a profile B-spline that still cannot be built is reported as BuilderFailed
  (stage impeller, builder hub_revolve) instead of an uncaught Standard_ConstructionError.
"""
import numpy as np
import pytest

from meshsolid import impeller as I
from meshsolid.errors import BuilderFailed


# ------------------------------------------------------------------ impeller_probe weight guard
def _l_bracket_mesh():
    import test_208_basic_parts_matrix as T
    from meshsolid.occ_util import shape_to_trimesh
    return shape_to_trimesh(T.l_bracket(), lin=0.02, ang=0.1)


def test_l_bracket_probe_returns_non_impeller_without_zero_division():
    nb, info = I.probe(_l_bracket_mesh())
    assert nb is None, info
    assert "ZeroDivisionError" not in info.get("reason", ""), info
    assert "insufficient data for impeller frame" in info.get("reason", ""), info


def test_l_bracket_find_frame_raises_value_error_not_zero_division():
    m2, _ = I._even_faces(_l_bracket_mesh())
    C = np.asarray(m2.triangles_center)
    N = np.asarray(m2.face_normals)
    A = np.asarray(m2.area_faces)
    with pytest.raises(ValueError, match="insufficient data for impeller frame"):
        I.find_frame(C, N, A)


@pytest.mark.parametrize("bad", ["zero", "near_zero", "nan", "inf", "empty"])
def test_probe_guards_unusable_total_weights(bad):
    import trimesh
    m = trimesh.creation.box(extents=(10.0, 10.0, 10.0))
    C = np.asarray(m.triangles_center)
    N = np.asarray(m.face_normals)
    A = np.asarray(m.area_faces, float)
    if bad == "zero":
        A = np.zeros_like(A)
    elif bad == "near_zero":
        A = np.full_like(A, 1e-18)
    elif bad == "nan":
        A = A.copy(); A[3] = np.nan
    elif bad == "inf":
        A = A.copy(); A[3] = np.inf
    elif bad == "empty":
        C, N, A = C[:0], N[:0], A[:0]
    with pytest.raises(ValueError, match="insufficient data for impeller frame"):
        I.find_frame(C, N, A)


@pytest.mark.parametrize("w,ok", [
    (np.array([1.0, 2.0]), True),
    (np.array([]), False),
    (np.array([0.0, 0.0]), False),
    (np.array([1e-13]), False),
    (np.array([np.nan, 1.0]), False),
    (np.array([np.inf]), False),
])
def test_weights_usable(w, ok):
    assert I._weights_usable(w) is ok


# ------------------------------------------------------------------ hub_revolve BSpline guard
def _line(n=40):
    t = np.linspace(0.0, 10.0, n)
    return np.c_[t, np.zeros_like(t), 0.5 * t]


def test_dedupe_removes_consecutive_duplicates_and_near_duplicates():
    P = _line()
    Q = np.insert(P, 10, np.repeat(P[9:10], 3, axis=0), axis=0)
    i = int(np.argmin(np.linalg.norm(Q - P[15], axis=1)))
    Q = np.insert(Q, i + 1, P[15:16] + 1e-9, axis=0)
    D = I._dedupe_profile_points(Q)
    assert len(D) == len(P)
    assert np.allclose(D, P)
    assert np.all(np.linalg.norm(np.diff(D, axis=0), axis=1) > I._BSPLINE_POINT_TOL)


def test_dedupe_drops_non_finite_points():
    P = _line()
    Q = np.r_[P[:5], [[np.nan, 0.0, 0.0]], P[5:]]
    D = I._dedupe_profile_points(Q)
    assert len(D) == len(P) and np.all(np.isfinite(D))


def test_bspline_curve_with_duplicate_points_builds():
    P = _line()
    Q = np.insert(P, 10, np.repeat(P[9:10], 4, axis=0), axis=0)
    c = I._bspline_curve(Q)
    assert c is not None
    e = I._edge_poly(Q)
    assert not e.IsNull()


def test_bspline_curve_all_coincident_points_raises_profile_error():
    Q = np.repeat(_line()[:1], 20, axis=0)
    with pytest.raises(I.BSplineProfileError, match="fewer than 2 distinct points"):
        I._bspline_curve(Q)


def _raise_knots_too_close(*a, **k):
    from OCP.Standard import Standard_ConstructionError
    raise Standard_ConstructionError("BSpline curve: Knots interval values too close")


def test_bspline_curve_occ_construction_error_becomes_profile_error(monkeypatch):
    from OCP.GeomAPI import GeomAPI_PointsToBSpline
    monkeypatch.setattr(GeomAPI_PointsToBSpline, "__init__", _raise_knots_too_close)
    with pytest.raises(I.BSplineProfileError, match="Knots interval values too close"):
        I._bspline_curve(_line())


def _synthetic_spec():
    from test_2072_blade_step_caps import _synthetic_spec as make
    return make()


def test_synthetic_impeller_still_builds_with_guard():
    shape, info = I.build(_synthetic_spec(), 0.0, log=lambda *a: None)
    assert shape is not None and not shape.IsNull()


def test_hub_revolve_bspline_failure_is_builder_failed(monkeypatch):
    from OCP.GeomAPI import GeomAPI_PointsToBSpline
    monkeypatch.setattr(GeomAPI_PointsToBSpline, "__init__", _raise_knots_too_close)
    with pytest.raises(BuilderFailed) as ei:
        I.build(_synthetic_spec(), 0.0, log=lambda *a: None)
    assert ei.value.stage == "impeller"
    assert ei.value.builder == "hub_revolve"
    assert "Knots interval values too close" in ei.value.reason


def test_hub_revolve_downstream_face_failure_is_builder_failed(monkeypatch):
    """_bspline_curve succeeds, then the profile face step raises Standard_ConstructionError: build()
    must report BuilderFailed(impeller, hub_revolve) with the step and profile size in the reason."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Standard import Standard_ConstructionError

    built = []
    real_curve = I._bspline_curve

    def spy_curve(P3, tol=1e-4):
        c = real_curve(P3, tol)
        built.append(c is not None)
        return c

    def boom(*a, **k):
        raise Standard_ConstructionError("profile face: simulated downstream OCC failure")

    monkeypatch.setattr(I, "_bspline_curve", spy_curve)
    monkeypatch.setattr(BRepBuilderAPI_MakeFace, "__init__", boom)
    with pytest.raises(BuilderFailed) as ei:
        I.build(_synthetic_spec(), 0.0, log=lambda *a: None)
    assert built and all(built), "expected _bspline_curve to succeed before the face step failed"
    assert ei.value.stage == "impeller"
    assert ei.value.builder == "hub_revolve"
    reason = ei.value.reason
    assert "hub_revolve profile construction failed" in reason, reason
    assert "curve points" in reason, reason
    assert "Standard_ConstructionError" in reason, reason
    assert "simulated downstream OCC failure" in reason, reason
