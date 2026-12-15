"""CLI options used by ROADMAP.md and the run scripts must parse.

2.0.7 published a parser whose --accuracy choices were only machined and printed, so
`--accuracy organic` died before the engine started. This walks the real command lines.
"""
from __future__ import annotations

import re
import shlex
from pathlib import Path

import pytest

from meshsolid.cli import build_parser

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("machined", "printed", "organic", "rough_scan")


def _parser():
    return build_parser()


def test_accuracy_accepts_all_four_classes():
    parser = _parser()
    for cls in CLASSES:
        ns = parser.parse_args(["part.stl", "--accuracy", cls])
        assert ns.accuracy == cls
    with pytest.raises(SystemExit):
        parser.parse_args(["part.stl", "--accuracy", "nope"])


def test_restored_206_options_parse():
    parser = _parser()
    ns = parser.parse_args([
        "part.stl",
        "--mesh-source", "scan",
        "--parts", "parts.csv",
        "--balance-depth-cap", "5",
        "--balance-area-cap", "2500",
        "--backface-ring",
        "--backface-ring-mm", "30",
        "--fuse-fast",
        "--fuse-bench",
        "--builder", "turned",
        "--builder", "prismatic",
        "--builder", "split_and_keep",
    ])
    # last --builder wins
    assert ns.builder == "split_and_keep"
    assert ns.mesh_source == "scan"
    assert ns.fuse_fast and ns.fuse_bench
    assert ns.backface_ring and ns.backface_ring_mm == 30
    for name in ("auto", "extrude", "local", "revolve", "cell", "split_and_keep", "prismatic", "turned"):
        assert _parser().parse_args(["part.stl", "--builder", name]).builder == name


def _fence_commands(text: str):
    """python -m meshsolid lines in fences that are not introduced as proposed."""
    intro = ""
    fence_intro = ""
    in_fence = False
    out = []
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            if in_fence:
                fence_intro = intro
            continue
        if not in_fence:
            if line.strip():
                intro = line.strip().lower()
            continue
        if "proposed" in fence_intro:
            continue
        stripped = line.strip()
        if stripped.startswith("python -m meshsolid") or stripped.startswith("python3 -m meshsolid"):
            out.append(stripped)
    return out


def _script_commands(text: str):
    out = []
    for line in text.splitlines():
        stripped = line.strip()
        if "python -m meshsolid" in stripped or "python3 -m meshsolid" in stripped:
            out.append(stripped.split(">")[0].strip())
    return out


def _argv(command: str):
    command = command.replace("%SCAN%", "x2b1941.stl").replace("%OUT%", "results207")
    command = command.replace("%~1", "x2b1941.stl")
    command = re.sub(r"%[A-Za-z0-9_]+%", "x.stl", command)
    command = command.replace("<pinned>", "organic")
    parts = shlex.split(command, posix=True)
    idx = parts.index("meshsolid")
    return parts[idx + 1:]


def test_roadmap_and_script_commands_parse():
    commands = _fence_commands((ROOT / "ROADMAP.md").read_text())
    for name in ("scripts/profile_x2b1941_207.bat", "run_tests.bat", "run_tests.sh"):
        commands.extend(_script_commands((ROOT / name).read_text()))
    assert commands, "no meshsolid commands found"
    parser = _parser()
    parsed = 0
    for command in commands:
        if "<" in command:
            continue
        argv = _argv(command)
        parser.parse_args(argv)
        parsed += 1
    assert parsed >= 8
    joined = "\n".join(commands)
    for flag in ("--accuracy", "--fillets", "--impeller", "--fuse-fast", "--merge", "--builder", "--run-cap"):
        assert flag in joined
