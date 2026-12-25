"""Build a versioned lossless Windows install zip for MeshSolid (Fusion add-in + engine).

No private user meshes, no .venv, no settings.json. CPU is the default path; GPU extras
are optional via requirements-gpu.txt / install -Gpu.
"""
from __future__ import annotations

import hashlib
import json
import re
import zipfile
from datetime import date
from pathlib import Path

INCLUDE_FILES = [
    "INSTALL_MeshSolid.bat",
    "requirements.txt",
    "requirements-gpu.txt",
    "package.xml",
    "CHANGELOG.md",
    "LICENSE",
]
INCLUDE_TREES = [
    "fusion_addin",
    "freecad_addin",
    "meshsolid",
    "scripts/bench_device.py",
    "scripts/profile_x2b1941_207.bat",
]
ALLOWED_NEW_PREFIXES = ("meshsolid/", "fusion_addin/", "freecad_addin/")
METADATA_NAMES = {"install.txt", "sha256sums", "checksums.txt", "checksum.txt"}
EXCLUDE_DIR_NAMES = {"__pycache__", ".venv", ".git", ".pytest_cache"}
EXCLUDE_FILE_NAMES = {"settings.json"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo"}
EXCLUDE_NAME_SUBSTR = ("_1d96ac0", "_backup", ".orig")


def read_version(root: Path) -> str:
    man = json.loads((root / "fusion_addin" / "MeshSolid" / "MeshSolid.manifest").read_text())
    return str(man["version"])


def _skip(path: Path) -> bool:
    if path.name in EXCLUDE_FILE_NAMES or path.suffix in EXCLUDE_SUFFIXES:
        return True
    if any(s in path.name for s in EXCLUDE_NAME_SUBSTR):
        return True
    return any(p in EXCLUDE_DIR_NAMES for p in path.parts)


def _add_file(z: zipfile.ZipFile, root: Path, prefix: str, path: Path) -> None:
    if _skip(path.relative_to(root) if path.is_relative_to(root) else path):
        return
    if not path.is_file():
        return
    rel = path.relative_to(root).as_posix()
    z.write(path, f"{prefix}/{rel}")


def _add_tree(z: zipfile.ZipFile, root: Path, prefix: str, rel: str) -> None:
    src = root / rel
    if src.is_file():
        _add_file(z, root, prefix, src)
        return
    for p in src.rglob("*"):
        if p.is_dir():
            continue
        rp = p.relative_to(root)
        if _skip(rp):
            continue
        if "user_scans" in rp.parts:
            continue
        z.write(p, f"{prefix}/{rp.as_posix()}")


def install_txt(version: str) -> str:
    return f"""MeshSolid {version} — Windows install (Fusion add-in + engine)
Built: {date.today().isoformat()}

WHAT THIS IS
  Mesh body or STL/OBJ -> meshsolid engine (separate Python process) -> STEP imported
  as a plain B-rep body, with an optional review step and user parameters that RECORD
  recognised design values (gear, thread, impeller, snapped dims). Those parameters
  do NOT drive the imported B-rep geometry.

REQUIREMENTS
  - Windows 10/11, Autodesk Fusion
  - Python 3.12 or 3.13 from python.org (64-bit; the py launcher is enough)
  - Internet for the first pip install (~180 MB of wheels)
  - CPU is mandatory and always works. GPU (NVIDIA Warp) is optional.

INSTALL
  1. Unzip this archive to a stable folder, e.g. C:\\meshsolid\\MeshSolid-{version}
  2. PowerShell from that folder:
       powershell -ExecutionPolicy Bypass -File fusion_addin\\install_windows.ps1
     Options: -Python <python.exe>, -VenvDir, -AddinsDir, -CheckOnly, -QuickCheck,
     -NoAddinCopy, -FreeCAD, -NoFusion, -Gpu
     or simply double-click INSTALL_MeshSolid.bat (finds/installs Python 3.13, adds -Gpu).
  3. Fusion: Utilities > Add-Ins (Shift+S) > Add-Ins tab > MeshSolid > Run
     (optionally tick Run on Startup). A MESHSOLID {version} panel with a large
     "Mesh to Solid" button appears on the UTILITIES and MESH tabs (also still in the
     Utilities > ADD-INS dropdown).

CPU / GPU
  Default install is CPU-only. For optional GPU closest-point acceleration:
       powershell -ExecutionPolicy Bypass -File fusion_addin\\install_windows.ps1 -Gpu
  Engine --device auto uses CUDA when usable, otherwise CPU. report.json records
  the device under "device".

FAILURES
  Failures never import a STEP. The dialog names the case: engine not ready,
  cancelled, timed out (stage), crashed (stage + log tail), no report, solid
  outside deviation limits, or the engine failure text, plus the job folder under
  %LOCALAPPDATA%\\meshsolid\\jobs.

NOT YET VERIFIED ON A LIVE FUSION / WINDOWS SESSION FROM THIS PACKAGE BUILD
  This Linux packaging host did not run Fusion. On first Windows session, check:
  1. Add-in loads; MESHSOLID panel on UTILITIES and MESH tabs (else see
     %LOCALAPPDATA%\\meshsolid\\addin_ui.log).
  2. "engine not ready" if settings.json is wrong; clears when fixed.
  3. Mesh body export size in mm matches a known STL (job folder mesh_body.stl).
  4. Small prismatic STL: progress updates, cancel works, review dialog, Import -> 1 body.
  5. User parameters appear under Modify > Change Parameters with ms_ prefix
     (they record values; they do not drive the body).
  6. A long run keeps Fusion responsive enough through the progress loop.

See fusion_addin/README.md for full detail, and CHANGELOG.md for what is new in this
release and the known open issues. Private user scan meshes are not in this zip.
"""


def pack(root: Path, out_dir: Path) -> Path:
    root = root.resolve()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    version = read_version(root)
    prefix = f"MeshSolid-{version}"
    zpath = out_dir / f"MeshSolid-{version}-windows.zip"
    if zpath.exists():
        zpath.unlink()
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for rel in INCLUDE_FILES:
            _add_file(z, root, prefix, root / rel)
        for rel in INCLUDE_TREES:
            _add_tree(z, root, prefix, rel)
        z.writestr(f"{prefix}/INSTALL.txt", install_txt(version))
    verify_install_zip(zpath, changelog_path=root / "CHANGELOG.md", version=version)
    return zpath


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _zip_members(zpath: Path) -> list[str]:
    with zipfile.ZipFile(zpath) as z:
        return [name for name in z.namelist() if name and not name.endswith("/")]


def _strip_archive_prefix(name: str) -> str:
    rel = name.replace("\\", "/").lstrip("/")
    head, sep, tail = rel.partition("/")
    if sep and head.startswith("MeshSolid-"):
        return tail
    return rel


def _changelog_from_zip(zpath: Path) -> str | None:
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            if name.replace("\\", "/").endswith("CHANGELOG.md"):
                return z.read(name).decode("utf-8")
    return None


def _version_from_zip(zpath: Path) -> str | None:
    match = re.search(r"MeshSolid-([0-9][0-9A-Za-z._-]*)-windows\.zip$", Path(zpath).name)
    if match:
        return match.group(1)
    members = _zip_members(zpath)
    if members:
        head = members[0].replace("\\", "/").split("/", 1)[0]
        if head.startswith("MeshSolid-"):
            return head[len("MeshSolid-"):]
    return None


def current_version_section(changelog_text: str, version: str | None) -> str:
    lines = changelog_text.splitlines()
    start = None
    if version:
        header = f"# MeshSolid {version}"
        for i, line in enumerate(lines):
            stripped = line.strip()
            if stripped == header or stripped.startswith(header + " "):
                start = i
                break
    if start is None:
        for i, line in enumerate(lines):
            if line.startswith("# MeshSolid"):
                start = i
                break
    if start is None:
        return changelog_text
    end = len(lines)
    for j in range(start + 1, len(lines)):
        if lines[j].startswith("# "):
            end = j
            break
    return "\n".join(lines[start:end])


def shipped_files_block(section: str) -> str | None:
    lines = section.splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.strip().lower() == "### shipped files":
            start = i + 1
            break
    if start is None:
        return None
    end = len(lines)
    for j in range(start, len(lines)):
        if lines[j].startswith("#"):
            end = j
            break
    return "\n".join(lines[start:end])


def _member_matches_listed_path(members: list[str], listed: str) -> bool:
    want = listed.replace("\\", "/").lstrip("./")
    for name in members:
        rel = _strip_archive_prefix(name)
        if rel == want or name.replace("\\", "/") == want or rel.endswith("/" + want):
            return True
    return False


def _is_packaging_metadata(rel: str) -> bool:
    base = Path(rel).name.lower()
    if base in METADATA_NAMES or base.endswith(".sha256"):
        return True
    return False


def check_deny_list(members: list[str]) -> None:
    for name in members:
        rel = name.replace("\\", "/")
        base = Path(rel).name.lower()
        lower = rel.lower()
        denied = (
            base.endswith(".stl")
            or base.endswith(".step")
            or base.endswith(".obj")
            or lower.endswith(".report.json")
            or base == "settings.json"
        )
        if denied:
            raise ValueError(f"deny-list rejected zip member: {name}")


LEGACY_CHANGELOG_VERSION = (2, 0, 7, 1)


def _is_legacy_changelog_version(version: str | None) -> bool:
    """True only for a parseable version <= 2.0.7.1 (before ### Shipped files was required)."""
    if not version:
        return False
    match = re.match(r"\s*v?(\d+(?:\.\d+)*)", str(version))
    if not match:
        return False
    parts = tuple(int(x) for x in match.group(1).split("."))
    width = max(4, len(parts), len(LEGACY_CHANGELOG_VERSION))
    parts = parts + (0,) * (width - len(parts))
    legacy = LEGACY_CHANGELOG_VERSION + (0,) * (width - len(LEGACY_CHANGELOG_VERSION))
    return parts <= legacy


def check_shipped_files(
    changelog_text: str,
    members: list[str],
    version: str | None,
    previous_manifest: list[str] | None = None,
) -> None:
    section = current_version_section(changelog_text, version)
    block = shipped_files_block(section)
    if block is None:
        # Older CHANGELOG sections (including current 2.0.7.1) have no shipped-files heading.
        # From 2.0.7.2 on, a missing '### Shipped files' heading is an error, not a silent pass.
        if _is_legacy_changelog_version(version):
            return
        raise ValueError(
            f"CHANGELOG.md section for {version or 'current release'} is missing '### Shipped files'"
        )
    paths = [p.strip() for p in re.findall(r"`([^`]+)`", block) if p.strip()]
    none_line = any(line.strip().lower() == "shipped files: none" for line in block.splitlines())
    has_paths = bool(paths)
    if has_paths == none_line:
        raise ValueError(
            "Shipped files must list backticked paths XOR the exact line 'Shipped files: none'"
        )
    if has_paths:
        missing = [p for p in paths if not _member_matches_listed_path(members, p)]
        if missing:
            raise ValueError("Shipped files path missing from zip: " + ", ".join(missing))
        return
    if previous_manifest is None:
        return
    previous = {_strip_archive_prefix(n) for n in previous_manifest if n and not str(n).endswith("/")}
    current = {_strip_archive_prefix(n) for n in members}
    unexpected = []
    for rel in sorted(current - previous):
        if _is_packaging_metadata(rel):
            continue
        if rel.startswith(ALLOWED_NEW_PREFIXES):
            continue
        unexpected.append(rel)
    if unexpected:
        raise ValueError(
            "Shipped files: none but new path outside meshsolid/, fusion_addin/, "
            "freecad_addin/: " + ", ".join(unexpected)
        )


def verify_install_zip(
    zpath: Path,
    changelog_text: str | None = None,
    changelog_path: Path | None = None,
    version: str | None = None,
    previous_manifest: list[str] | None = None,
) -> str:
    """Reject a bad install zip, then return its SHA-256 hex digest."""
    zpath = Path(zpath)
    members = _zip_members(zpath)
    check_deny_list(members)
    if changelog_text is None and changelog_path is not None:
        changelog_text = Path(changelog_path).read_text(encoding="utf-8")
    if changelog_text is None:
        changelog_text = _changelog_from_zip(zpath)
    if version is None:
        version = _version_from_zip(zpath)
    if changelog_text:
        check_shipped_files(changelog_text, members, version, previous_manifest)
    return sha256_file(zpath)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out = pack(root, root / "dist")
    digest = verify_install_zip(out, changelog_path=root / "CHANGELOG.md")
    print(out)
    print(digest)


if __name__ == "__main__":
    main()
