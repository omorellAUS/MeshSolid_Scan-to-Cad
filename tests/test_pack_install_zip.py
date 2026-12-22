"""Packer for the versioned Windows install zip: required install files present, private meshes absent."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def man_version():
    return json.loads((ROOT / "fusion_addin/MeshSolid/MeshSolid.manifest").read_text())["version"]


def test_pack_install_zip_contains_addin_engine_and_excludes_private(tmp_path):
    from scripts.pack_install_zip import pack

    zpath = pack(ROOT, tmp_path)
    assert zpath.is_file() and zpath.suffix == ".zip"
    assert "MeshSolid-" in zpath.name and "windows" in zpath.name

    with zipfile.ZipFile(zpath) as z:
        names = set(z.namelist())
    # required
    assert any(n.endswith("fusion_addin/MeshSolid/MeshSolid.py") for n in names)
    assert any(n.endswith("fusion_addin/install_windows.ps1") for n in names)
    assert any(n.endswith("fusion_addin/README.md") for n in names)
    assert any(n.endswith("meshsolid/__init__.py") for n in names)
    assert any(n.endswith("requirements.txt") for n in names)
    assert any(n.endswith("requirements-gpu.txt") for n in names)
    assert any(n.endswith("INSTALL.txt") for n in names)
    assert any(n.endswith("CHANGELOG.md") for n in names)
    cl = zipfile.ZipFile(zpath).read(next(n for n in names if n.endswith("CHANGELOG.md"))).decode()
    assert "1.0.2" in cl and "What's new" in cl and "Known open issues" in cl
    assert any(n.endswith("scripts/bench_device.py") for n in names)
    bat = next(n for n in names if n.endswith("/INSTALL_MeshSolid.bat"))
    assert bat.count("/") == 1                                   # top of the versioned folder, next to INSTALL.txt
    btxt = zipfile.ZipFile(zpath).read(bat).decode()
    assert "\r\n" in btxt and f"MeshSolid-{man_version()}" in btxt and "0.1.1" not in btxt
    assert "-Gpu" in btxt and "winget install" in btxt and "--scope user" in btxt
    for icon in ("MeshSolid/32x32.png", "MeshSolid/16x16@2x.png", "MeshSolid/64x64.png",
                 "Metrology/32x32.png", "Metrology/16x16@2x.png", "Metrology/64x64.png"):
        assert any(n.endswith("fusion_addin/MeshSolid/resources/" + icon) for n in names), icon
    allowed = ("/resources/MeshSolid/", "/resources/Metrology/")
    assert not [n for n in names if "/resources/" in n and not any(a in n for a in allowed)]
    assert any(n.endswith("fusion_addin/MeshSolid/mslib/ui_options.py") for n in names)
    # version matches manifest
    man = json.loads((ROOT / "fusion_addin/MeshSolid/MeshSolid.manifest").read_text())
    assert man["version"] in zpath.name
    # private / junk absent
    joined = "\n".join(names)
    assert "user_scans" not in joined
    assert ".venv/" not in joined and not any("/.venv/" in n for n in names)
    assert "__pycache__" not in joined
    assert not any(n.endswith("settings.json") for n in names)
    # INSTALL must not claim parameters drive the B-rep, and must not claim live Fusion tested
    install = next(n for n in names if n.endswith("INSTALL.txt"))
    text = zipfile.ZipFile(zpath).read(install).decode()
    assert "do not drive" in text.lower() or "does not drive" in text.lower()
    assert "not yet verified" in text.lower() or "not run inside fusion" in text.lower()
    assert "cpu" in text.lower()


def _write_zip(path, members):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
    return path


def _changelog(body, version="2.0.7.2"):
    return f"# MeshSolid {version}\n\nNotes.\n\n### Shipped files\n\n{body}\n\n# MeshSolid 2.0.7.1\n\nOlder notes.\n"


def test_pack_includes_profile_x2b1941_207_bat(tmp_path):
    from scripts.pack_install_zip import pack

    zpath = pack(ROOT, tmp_path)
    with zipfile.ZipFile(zpath) as z:
        names = z.namelist()
    assert any(n.endswith("scripts/profile_x2b1941_207.bat") for n in names)


def test_shipped_files_backticked_paths_pass(tmp_path):
    from scripts.pack_install_zip import verify_install_zip

    zpath = _write_zip(tmp_path / "ok.zip", {
        "MeshSolid-2.0.7.2/requirements.txt": "fast-simplification==0.2.0\n",
        "MeshSolid-2.0.7.2/scripts/profile_x2b1941_207.bat": "@echo off\n",
        "MeshSolid-2.0.7.2/CHANGELOG.md": "notes\n",
    })
    digest = verify_install_zip(
        zpath,
        changelog_text=_changelog("- `requirements.txt`\n- `scripts/profile_x2b1941_207.bat`\n"),
        version="2.0.7.2",
    )
    assert isinstance(digest, str) and len(digest) == 64


def test_shipped_files_none_passes(tmp_path):
    from scripts.pack_install_zip import verify_install_zip

    zpath = _write_zip(tmp_path / "none.zip", {
        "MeshSolid-2.0.7.2/meshsolid/cli.py": "# cli\n",
        "MeshSolid-2.0.7.2/INSTALL.txt": "install\n",
    })
    digest = verify_install_zip(
        zpath,
        changelog_text=_changelog("Shipped files: none\n"),
        version="2.0.7.2",
    )
    assert isinstance(digest, str) and len(digest) == 64


def test_shipped_files_both_paths_and_none_fails(tmp_path):
    from scripts.pack_install_zip import verify_install_zip

    zpath = _write_zip(tmp_path / "both.zip", {
        "MeshSolid-2.0.7.2/requirements.txt": "x\n",
    })
    with pytest.raises(ValueError, match="Shipped files"):
        verify_install_zip(
            zpath,
            changelog_text=_changelog("Shipped files: none\n- `requirements.txt`\n"),
            version="2.0.7.2",
        )


def test_shipped_files_neither_paths_nor_none_fails(tmp_path):
    from scripts.pack_install_zip import verify_install_zip

    zpath = _write_zip(tmp_path / "neither.zip", {
        "MeshSolid-2.0.7.2/requirements.txt": "x\n",
    })
    with pytest.raises(ValueError, match="Shipped files"):
        verify_install_zip(
            zpath,
            changelog_text=_changelog("See the notes above.\n"),
            version="2.0.7.2",
        )


def test_shipped_files_missing_zip_path_fails(tmp_path):
    from scripts.pack_install_zip import verify_install_zip

    zpath = _write_zip(tmp_path / "missing.zip", {
        "MeshSolid-2.0.7.2/requirements.txt": "x\n",
    })
    with pytest.raises(ValueError, match="scripts/profile_x2b1941_207.bat"):
        verify_install_zip(
            zpath,
            changelog_text=_changelog("- `scripts/profile_x2b1941_207.bat`\n"),
            version="2.0.7.2",
        )


def test_shipped_files_none_rejects_new_path_outside_engine_trees(tmp_path):
    from scripts.pack_install_zip import verify_install_zip

    zpath = _write_zip(tmp_path / "newpath.zip", {
        "MeshSolid-2.0.7.2/meshsolid/cli.py": "# cli\n",
        "MeshSolid-2.0.7.2/scripts/extra.bat": "@echo off\n",
        "MeshSolid-2.0.7.2/INSTALL.txt": "install\n",
    })
    previous = [
        "MeshSolid-2.0.7.1/meshsolid/cli.py",
        "MeshSolid-2.0.7.1/INSTALL.txt",
    ]
    with pytest.raises(ValueError, match="scripts/extra.bat"):
        verify_install_zip(
            zpath,
            changelog_text=_changelog("Shipped files: none\n"),
            version="2.0.7.2",
            previous_manifest=previous,
        )


def test_shipped_files_none_allows_new_engine_tree_path(tmp_path):
    from scripts.pack_install_zip import verify_install_zip

    zpath = _write_zip(tmp_path / "engine.zip", {
        "MeshSolid-2.0.7.2/meshsolid/cli.py": "# cli\n",
        "MeshSolid-2.0.7.2/meshsolid/newmod.py": "# new\n",
        "MeshSolid-2.0.7.2/INSTALL.txt": "install\n",
    })
    previous = [
        "MeshSolid-2.0.7.1/meshsolid/cli.py",
        "MeshSolid-2.0.7.1/INSTALL.txt",
    ]
    digest = verify_install_zip(
        zpath,
        changelog_text=_changelog("SHIPPED FILES: NONE\n"),
        version="2.0.7.2",
        previous_manifest=previous,
    )
    assert isinstance(digest, str) and len(digest) == 64


@pytest.mark.parametrize("member", [
    "MeshSolid-2.0.7.2/part.stl",
    "MeshSolid-2.0.7.2/part.STEP",
    "MeshSolid-2.0.7.2/mesh.OBJ",
    "MeshSolid-2.0.7.2/job.report.json",
    "MeshSolid-2.0.7.2/settings.json",
    "MeshSolid-2.0.7.2/fusion_addin/Settings.JSON",
])
def test_deny_list_rejects_private_or_mesh_members(tmp_path, member):
    from scripts.pack_install_zip import verify_install_zip

    zpath = _write_zip(tmp_path / "deny.zip", {
        "MeshSolid-2.0.7.2/requirements.txt": "x\n",
        member: "nope",
    })
    with pytest.raises(ValueError, match="deny"):
        verify_install_zip(
            zpath,
            changelog_text=_changelog("- `requirements.txt`\n"),
            version="2.0.7.2",
        )


def test_sha256_returned_for_valid_built_zip(tmp_path):
    import hashlib
    from scripts.pack_install_zip import pack, verify_install_zip

    zpath = pack(ROOT, tmp_path)
    digest = verify_install_zip(zpath, changelog_path=ROOT / "CHANGELOG.md")
    expected = hashlib.sha256(zpath.read_bytes()).hexdigest()
    assert digest == expected
    assert digest == digest.lower() and len(digest) == 64


def test_current_changelog_packs_without_breaking(tmp_path):
    from scripts.pack_install_zip import pack, verify_install_zip

    zpath = pack(ROOT, tmp_path)
    digest = verify_install_zip(zpath, changelog_path=ROOT / "CHANGELOG.md")
    assert len(digest) == 64


def test_requirements_pins_fast_simplification():
    lines = [ln.strip() for ln in (ROOT / "requirements.txt").read_text().splitlines()]
    assert "fast-simplification==0.2.0" in lines
    assert "fast-simplification" not in lines


def _changelog_without_shipped(version):
    return f"# MeshSolid {version}\n\nNotes.\n\n# MeshSolid 2.0.7\n\nOlder notes.\n"


def test_legacy_2071_without_shipped_files_still_passes(tmp_path):
    from scripts.pack_install_zip import verify_install_zip

    zpath = _write_zip(tmp_path / "MeshSolid-2.0.7.1-windows.zip", {
        "MeshSolid-2.0.7.1/meshsolid/cli.py": "# cli\n",
    })
    digest = verify_install_zip(
        zpath,
        changelog_text=_changelog_without_shipped("2.0.7.1"),
        version="2.0.7.1",
    )
    assert isinstance(digest, str) and len(digest) == 64


def test_2072_without_shipped_files_fails(tmp_path):
    from scripts.pack_install_zip import verify_install_zip

    zpath = _write_zip(tmp_path / "MeshSolid-2.0.7.2-windows.zip", {
        "MeshSolid-2.0.7.2/meshsolid/cli.py": "# cli\n",
    })
    with pytest.raises(ValueError, match="missing '### Shipped files'"):
        verify_install_zip(
            zpath,
            changelog_text=_changelog_without_shipped("2.0.7.2"),
            version="2.0.7.2",
        )


def test_208_without_shipped_files_fails(tmp_path):
    from scripts.pack_install_zip import verify_install_zip

    zpath = _write_zip(tmp_path / "MeshSolid-2.0.8-windows.zip", {
        "MeshSolid-2.0.8/meshsolid/cli.py": "# cli\n",
    })
    with pytest.raises(ValueError, match="missing '### Shipped files'"):
        verify_install_zip(
            zpath,
            changelog_text=_changelog_without_shipped("2.0.8"),
            version="2.0.8",
        )
