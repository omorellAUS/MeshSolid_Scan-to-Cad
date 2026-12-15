"""2.0.7 item 0: post-build impeller steps are timed, and the fillet ladder records per-chain seconds."""
import numpy as np
import trimesh

from meshsolid import fillet_ladder as FL
from meshsolid.impeller_run import log_step


def _valley():
    """Two triangles meeting in a valley along X. Outward normals bend into the valley."""
    v = np.array([[0, 0, 0], [4, 0, 0], [2, 1.2, 0.4], [2, -1.2, 0.4]], float)
    # windings so both normals point up-and-out of the valley (away from each other)
    f = np.array([[0, 1, 2], [1, 0, 3]], int)
    m = trimesh.Trimesh(v, f, process=False)
    m.fix_normals()
    return m


def test_box_has_no_fillet_chains():
    box = trimesh.creation.box((10, 8, 6))
    found = FL.detect_fillet_chains(box)
    assert found["chains"] == []
    assert found["seconds"] >= 0


def test_valley_chain_is_timed():
    found = FL.detect_fillet_chains(_valley())
    assert found["concave_edges"] >= 1
    assert found["chains"]
    assert found["seconds"] >= 0
    chain = found["chains"][0]
    assert chain["midpoint_mm"] and chain["length_mm"] > 0


def test_unmatched_chain_records_per_chain_seconds():
    detected = FL.detect_fillet_chains(_valley())
    matched = FL.match_solid_edges(None, detected)
    attempted = FL.attempt_chains(None, matched)
    _shape, block = FL.combine(None, detected, matched, attempted)
    assert block["chains"] >= 1
    assert block["per_chain"]
    for row in block["per_chain"]:
        assert row["seconds"] >= 0
        assert row["reason"] == "no matching solid edge"
    assert block["detect_fillet_chains_s"] == detected["seconds"]
    assert "edge_matching_s" in block and "attempts_s" in block and "combine_s" in block


def test_fillets_off_skips_the_mesh_walk():
    box = trimesh.creation.box((10, 8, 6))
    _shape, block = FL.run_ladder(box, None, "off")
    assert block["skipped"] == "fillets off"
    assert block["chains"] == 0
    assert block["per_chain"] == []


def test_log_step_prints_impeller_line(capsys):
    imp = {}
    out = log_step(imp, "face_features", lambda: 7)
    err = capsys.readouterr().out
    assert out == 7
    assert err.startswith("[impeller] face_features (") and err.rstrip().endswith("s)")
    assert imp["post_build"]["face_features"]["seconds"] >= 0


def test_attempt_cap_is_twelve_seconds():
    assert FL.ATTEMPT_CAP_S == 12.0
    assert len(FL.SCALES) == 4
