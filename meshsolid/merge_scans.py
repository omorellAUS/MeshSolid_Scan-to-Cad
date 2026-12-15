"""Merge two scans into one triangle mesh.

The engine flag is `--merge B` on `python -m meshsolid`. This module is the separate tool:

    python -m meshsolid.merge_scans A B -o out.stl
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

from .meshio import load_mesh, repair_mesh


def merge_arrays(va, fa, vb, fb):
    """Concatenate two triangle soups. The second face indices are shifted."""
    va = np.asarray(va, float)
    vb = np.asarray(vb, float)
    fa = np.asarray(fa, np.int64)
    fb = np.asarray(fb, np.int64) + len(va)
    return np.vstack([va, vb]), np.vstack([fa, fb])


def merge_paths(path_a, path_b):
    """Load, concatenate and repair. Returns (mesh, report)."""
    a, _ra = load_mesh(path_a)
    b, _rb = load_mesh(path_b)
    v, f = merge_arrays(a.vertices, a.faces, b.vertices, b.faces)
    mesh, rep = repair_mesh(v, f)
    return mesh, rep


def merge_to_temp(path_a, path_b):
    """Write a merged STL to a temporary file and return its path. The caller deletes it."""
    mesh, _rep = merge_paths(path_a, path_b)
    handle = tempfile.NamedTemporaryFile(prefix="meshsolid_merge_", suffix=".stl", delete=False)
    handle.close()
    mesh.export(handle.name)
    return handle.name


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m meshsolid.merge_scans",
                                 description="Merge two scans into one mesh")
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("-o", "--output", required=True)
    a = ap.parse_args(argv)
    mesh, rep = merge_paths(a.a, a.b)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    mesh.export(a.output)
    print(f"merged faces={len(mesh.faces)} non_manifold={rep.non_manifold_edges} -> {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
