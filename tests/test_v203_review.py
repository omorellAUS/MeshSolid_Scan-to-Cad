"""MeshSolid 2.0.3 review fixes. One case per component; this file starts with scan noise."""
import numpy as np
import pytest
import trimesh

from meshsolid.scan_noise import repeat_scan_report


def _noisy_copy(base, sigma, seed):
    normals = np.asarray(base.vertex_normals, float)
    mesh = base.copy()
    rng = np.random.default_rng(seed)
    mesh.vertices = np.asarray(base.vertices, float) + normals * rng.normal(0.0, sigma, (len(base.vertices), 1))
    return mesh


@pytest.mark.parametrize("sigma", (0.02, 0.05))
def test_two_noisy_spheres_recover_sigma_within_5_percent(sigma):
    base = trimesh.creation.icosphere(subdivisions=3, radius=25.0)
    a = _noisy_copy(base, sigma, 1)
    b = _noisy_copy(base, sigma, 2)
    report = repeat_scan_report(a, b, target_rms=0.03, samples=5000, seed=0)
    assert report["diff_method"] == "paired_vertex_normal"
    assert report["single_scan_sigma_mm"] == pytest.approx(sigma, rel=0.05)
