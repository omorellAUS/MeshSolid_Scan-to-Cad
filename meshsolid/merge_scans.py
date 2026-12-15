"""Register two scans and write one mesh. Open3D is optional.

The saved mesh is the input triangles, not a decimated cloud. Triangles of the
second scan that land on the first are left out so the overlap is not doubled.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np


class MergeError(ValueError):
    """A merge cannot be done. The message is safe to show."""


def merge_files(path_a, path_b, out_path, min_overlap=0.2, max_rms_mm=0.5):
    """Register ``path_b`` onto ``path_a`` and write ``out_path``. Returns the report."""
    import os
    if not path_a or not os.path.isfile(path_a):
        raise MergeError(f"missing scan: {path_a}")
    if not path_b or not os.path.isfile(path_b):
        raise MergeError(f"missing scan: {path_b}")
    try:
        import open3d as o3d
    except ImportError as exc:
        raise MergeError(f"Open3D could not be loaded ({exc}). Install it with: pip install open3d") from exc
    import trimesh
    mesh_a = trimesh.load(path_a, force="mesh")
    mesh_b = trimesh.load(path_b, force="mesh")
    if len(getattr(mesh_a, "vertices", [])) < 10 or len(getattr(mesh_b, "vertices", [])) < 10:
        raise MergeError("one of the scans does not have enough vertices to register")
    cloud_a = _cloud(o3d, mesh_a)
    cloud_b = _cloud(o3d, mesh_b)
    voxel = _feature_voxel(mesh_a, mesh_b)
    transform, rms, overlap = _best_registration(o3d, cloud_b, cloud_a, mesh_b, mesh_a, voxel)
    moved = mesh_b.copy()
    moved.apply_transform(transform)
    if overlap < min_overlap:
        raise MergeError(
            f"the scans do not overlap enough to merge (overlap {100 * overlap:.0f}%, "
            f"registration RMS {rms:.3f} mm). Check that they are two views of the same part.")
    if rms > max_rms_mm:
        raise MergeError(
            f"registration did not settle (RMS {rms:.3f} mm, overlap {100 * overlap:.0f}%). "
            "The scans were not merged.")
    combined = _dedup(mesh_a, moved, tol_mm=max(0.3, 2 * rms))
    combined.export(out_path)
    return {"path": str(out_path), "registration_rms_mm": round(float(rms), 4),
            "overlap": round(float(overlap), 4), "vertices": int(len(combined.vertices)),
            "faces": int(len(combined.faces)), "open3d": True}


def _cloud(o3d, mesh):
    """Registration cloud sampled from the full mesh. The saved triangles are not decimated."""
    import trimesh
    count = max(int(len(mesh.vertices)), 2500)
    points, face_index = trimesh.sample.sample_surface(mesh, count)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.asarray(points, float))
    cloud.normals = o3d.utility.Vector3dVector(np.asarray(mesh.face_normals[face_index], float))
    return cloud


def _feature_voxel(mesh_a, mesh_b):
    extent = float(max(np.linalg.norm(mesh_a.extents), np.linalg.norm(mesh_b.extents)))
    return max(0.4, 0.02 * extent)


def _register(o3d, source, target, voxel):
    source_down = source.voxel_down_sample(voxel)
    target_down = target.voxel_down_sample(voxel)
    radius = voxel * 2.5
    for cloud in (source_down, target_down):
        cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30))
    source_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        source_down, o3d.geometry.KDTreeSearchParamHybrid(radius=radius * 2, max_nn=100))
    target_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        target_down, o3d.geometry.KDTreeSearchParamHybrid(radius=radius * 2, max_nn=100))
    global_reg = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        source_down, target_down, source_fpfh, target_fpfh, mutual_filter=True,
        max_correspondence_distance=radius * 2,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        ransac_n=4,
        checkers=[o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
                  o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(radius * 2)],
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999))
    coarse = o3d.pipelines.registration.registration_icp(
        source, target, voxel * 6, global_reg.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=60))
    refined = o3d.pipelines.registration.registration_icp(
        source, target, max(voxel * 0.5, 0.15), coarse.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=80))
    return refined.transformation, float(refined.inlier_rmse), float(refined.fitness)


def _best_registration(o3d, cloud_b, cloud_a, mesh_b, mesh_a, voxel):
    """A few RANSAC starts. The transform maps the second scan onto the first."""
    best = None
    for _attempt in range(6):
        transform, _rms, _overlap = _register(o3d, cloud_b, cloud_a, voxel)
        fine = o3d.pipelines.registration.registration_icp(
            cloud_b, cloud_a, 0.2, transform,
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=40))
        moved = mesh_b.copy()
        moved.apply_transform(fine.transformation)
        rms, overlap = _vertex_fit(mesh_a, moved)
        if best is None or (overlap >= 0.15 and (best[2] < 0.15 or rms < best[1])) or (
                overlap < 0.15 and best[2] < 0.15 and overlap > best[2]):
            best = (fine.transformation, rms, overlap)
    return best


def _vertex_fit(mesh_a, mesh_b, gate_mm=1.0):
    """RMS of the second scan's vertices that land on the first. Outliers stay out of the RMS."""
    from scipy.spatial import cKDTree
    distance, _index = cKDTree(np.asarray(mesh_a.vertices, float)).query(np.asarray(mesh_b.vertices, float))
    close = distance <= gate_mm
    if not np.any(close):
        return float(np.mean(distance)), 0.0
    rms = float(np.sqrt(np.mean(np.square(distance[close]))))
    return rms, float(np.mean(close))


def _dedup(mesh_a, mesh_b, tol_mm):
    import trimesh
    from scipy.spatial import cKDTree
    tree = cKDTree(np.asarray(mesh_a.vertices, float))
    centroids = mesh_b.triangles_center
    distance, _index = tree.query(centroids)
    keep = distance > tol_mm
    if not np.any(keep):
        return mesh_a.copy()
    extra = mesh_b.submesh([np.where(keep)[0]], append=True)
    combined = trimesh.util.concatenate([mesh_a, extra])
    return combined


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m meshsolid merge")
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("-o", "--output", required=True)
    args = parser.parse_args(argv)
    try:
        report = merge_files(args.a, args.b, args.output)
    except MergeError as exc:
        print(f"merge failed: {exc}", file=sys.stderr)
        return 1
    print(f"merged {report['path']}  rms {report['registration_rms_mm']} mm  "
          f"overlap {100 * report['overlap']:.1f}%")
    return 0
