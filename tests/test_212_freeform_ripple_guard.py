"""Stage 1C: 1.02x area-slack ripple guard, direct B-spline fits of unassigned freeform components,
and the B-spline patch budget."""
import numpy as np
import trimesh

from meshsolid import freeform as FF
from meshsolid.pipeline import Params
from meshsolid.segment import MeshGraph, Region, region_points


def _grid_mesh(fn, n=60, xlim=(-20, 20), ylim=(-20, 20)):
    xs = np.linspace(xlim[0], xlim[1], n)
    ys = np.linspace(ylim[0], ylim[1], n)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    Z = fn(X, Y)
    V = np.c_[X.ravel(), Y.ravel(), np.asarray(Z).ravel()]
    F = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            b = (i + 1) * n + j
            c = i * n + j + 1
            d = (i + 1) * n + j + 1
            F.append([a, b, d])
            F.append([a, d, c])
    return trimesh.Trimesh(V, np.array(F), process=False)


def _saddle(X, Y):
    return 0.012 * (X ** 2 - Y ** 2)


def _dome(X, Y):
    return 5.0 * np.exp(-(X ** 2 + Y ** 2) / 180.0)


def test_clean_saddle_passes_area_slack_guard():
    m = _grid_mesh(_saddle, n=50)
    P, N = m.vertices, m.vertex_normals
    prim, info = FF.fit_freeform(P, N, 0.1, 2.0, kind="patch", mesh_area=float(m.area), area_slack_limit=1.02)
    assert prim is not None, info
    assert prim.kind == "bspline"
    assert info["rms_true"] <= 0.1
    assert info["area_ratio"] is not None and info["area_ratio"] <= 1.02
    assert info["ripple_guard_rejected"] is False
    assert info["lam_used"] > 0


def test_noisy_oscillatory_patch_is_stabilised_or_rejected():
    rng = np.random.default_rng(5)
    xs = np.linspace(-20, 20, 14)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    Z = rng.normal(0, 1.5, X.shape)
    P = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    N = np.tile([0.0, 0.0, 1.0], (len(P), 1))
    tri = __import__("scipy.spatial", fromlist=["Delaunay"]).Delaunay(P[:, :2])
    t = P[tri.simplices]
    mesh_area = float(0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum())
    base, base_info = FF.fit_freeform(P, N, 0.1, 1.0, kind="patch", max_ctrl=(24, 24))
    assert base is not None
    prim, info = FF.fit_freeform(P, N, 0.1, 1.0, kind="patch", max_ctrl=(24, 24),
                                 mesh_area=mesh_area, area_slack_limit=1.02)
    if prim is None:
        assert info["ripple_guard_rejected"] is True
        assert info["error"] == "ripple_guard_rejected"
    else:
        assert info["ripple_guard_rejected"] is False
        assert info["area_ratio"] <= 1.02
        assert info["lam_used"] > 0
        # the unguarded fit of this noisy patch ripples; the guard must raise lam above the base value
        base_lam = 1e-3 * len(P) / (info["nu"] * info["nv"])
        assert info["lam_used"] > base_lam * 1.5


def test_rippled_candidate_is_not_silently_accepted():
    """A smooth saddle whose reported mesh area is far below the surface area cannot satisfy 1.02x,
    even after lam escalation, so the candidate is rejected instead of returned."""
    m = _grid_mesh(_saddle, n=40)
    P, N = m.vertices, m.vertex_normals
    unguarded, _ = FF.fit_freeform(P, N, 0.1, 2.0, kind="patch")
    assert unguarded is not None
    prim, info = FF.fit_freeform(P, N, 0.1, 2.0, kind="patch", mesh_area=float(m.area) * 0.25,
                                 area_slack_limit=1.02)
    assert prim is None
    assert info["ripple_guard_rejected"] is True
    assert info["error"] == "ripple_guard_rejected"
    assert info["area_ratio"] > 1.02


def _unassigned_regions(mesh):
    labels = -np.ones(len(mesh.faces), int)
    return [], labels


def test_unassigned_smooth_component_gets_direct_bspline():
    m = _grid_mesh(_dome, n=48)
    g = MeshGraph(m)
    regions, labels = _unassigned_regions(m)
    out, lab, log = FF.apply_freeform(m, g, regions, labels, 0.1, region_points, fit_unassigned=True)
    accepted = [x for x in log if x.get("accepted")]
    assert accepted, log
    assert any(x.get("source") == "unassigned" for x in accepted)
    kinds = [r.primitive.kind for r in out if r.primitive is not None]
    assert "bspline" in kinds
    assert any("from_unassigned" in r.flags for r in out)
    assert any(x.get("bspline_patches", 0) >= 1 and x.get("total_control_poles", 0) > 0 for x in accepted)
    assert np.all(lab >= 0)


def test_max_bspline_patches_caps_unassigned_fits():
    a = _grid_mesh(_dome, n=36, xlim=(-20, -2), ylim=(-12, 12))
    b = _grid_mesh(_dome, n=36, xlim=(2, 20), ylim=(-12, 12))
    m = trimesh.util.concatenate([a, b])
    g = MeshGraph(m)
    labels = -np.ones(len(m.faces), int)
    out, lab, log = FF.apply_freeform(m, g, [], labels, 0.1, region_points,
                                      fit_unassigned=True, max_bspline_patches=1)
    n_bs = sum(1 for r in out if r.primitive is not None and r.primitive.kind == "bspline")
    assert n_bs <= 1, log
    assert any(x.get("stopped") == "max_bspline_patches reached" for x in log), log


def test_crease_denoise_stays_off():
    assert Params().crease_denoise == "off"
