"""Every current ROADMAP and script command must parse, and every 2.0.6 option must still exist."""
import re
import shlex
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

OPTIONS_206 = [
    "--merge", "-o", "--output", "--report", "--deviation-ply", "--preview", "--tol",
    "--accuracy", "--mesh-source", "--parts", "--balance-depth-cap", "--balance-area-cap",
    "--backface-ring", "--backface-ring-mm", "--fillets", "--fuse-fast", "--fuse-bench",
    "--sharp-deg", "--round-tol", "--no-split-bodies", "--builder", "--rim-slots",
    "--balance-cuts", "--gears", "--gear-build", "--device", "--bearing-build", "--screws",
    "--impeller", "--normalise", "--time-budget", "--note", "--max-tools", "--no-round",
    "--measure",
]


def _parser():
    from meshsolid.cli import build_parser
    return build_parser()


def test_every_2_0_6_option_still_exists():
    flags = set()
    for action in _parser()._actions:
        flags.update(action.option_strings)
    missing = [name for name in OPTIONS_206 if name not in flags]
    assert missing == []
    accuracy = next(a for a in _parser()._actions if "--accuracy" in a.option_strings)
    assert list(accuracy.choices) == ["machined", "printed", "organic", "rough_scan"]
    builder = next(a for a in _parser()._actions if "--builder" in a.option_strings)
    for name in ("auto", "extrude", "local", "revolve", "cell", "split_and_keep", "prismatic", "turned"):
        assert name in builder.choices
    fillets = next(a for a in _parser()._actions if "--fillets" in a.option_strings)
    assert "ladder" in fillets.choices and "off" in fillets.choices
    gears = next(a for a in _parser()._actions if "--gears" in a.option_strings)
    assert "auto" in gears.choices and "off" in gears.choices
    source = next(a for a in _parser()._actions if "--mesh-source" in a.option_strings)
    assert list(source.choices) == ["scan", "cad_export"]


def _fenced_commands(text):
    commands = []
    in_fence = False
    intro = ""
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence:
            if line.strip():
                intro = line
            continue
        if "proposed" in intro.lower():
            continue
        if "python -m meshsolid" in line:
            commands.append(line.strip())
    return commands


def _argv(line):
    line = re.sub(r"\s*>.*$", "", line)
    line = (line.replace("%SCAN%", "scan.stl").replace("%OUT%", "out")
            .replace("%~1", "scan.stl").replace("<pinned>", "scan.stl"))
    if "<" in line:
        return None
    parts = shlex.split(line, posix=True)
    if "meshsolid" not in parts:
        return None
    return parts[parts.index("meshsolid") + 1:]


def test_roadmap_and_script_commands_parse():
    lines = _fenced_commands((ROOT / "ROADMAP.md").read_text(encoding="utf-8"))
    for name in ("scripts/profile_x2b1941_207.bat", "run_tests.bat", "run_tests.sh"):
        path = ROOT / name
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if "python -m meshsolid" in line:
                lines.append(line)
    parsed = 0
    parser = _parser()
    for line in lines:
        argv = _argv(line)
        if argv is None:
            continue
        parser.parse_args(argv)
        parsed += 1
    assert parsed >= 8


def test_new_flags_parse():
    parser = _parser()
    args = parser.parse_args(["scan.stl", "--accuracy", "organic", "--run-cap", "90", "--allow-approx",
                              "--fuse-fast", "--builder", "turned", "--mesh-source", "scan"])
    assert args.accuracy == "organic" and args.run_cap == 90 and args.allow_approx and args.fuse_fast
    assert args.builder == "turned" and args.mesh_source == "scan"
    with pytest.raises(SystemExit) as caught:
        parser.parse_args(["scan.stl", "--accuracy", "nope"])
    assert caught.value.code == 2


# 2.0.7.1 option flags, used when tag 2.0.7.1 is not reachable (shallow checkout).
OPTIONS_2071 = [
    "--merge", "-o", "--output", "--report", "--deviation-ply", "--preview", "--tol",
    "--accuracy", "--mesh-source", "--parts", "--balance-depth-cap", "--balance-area-cap",
    "--backface-ring", "--backface-ring-mm", "--fillets", "--fuse-fast", "--fuse-bench",
    "--sharp-deg", "--round-tol", "--no-split-bodies", "--builder", "--rim-slots",
    "--balance-cuts", "--gears", "--gear-build", "--device", "--bearing-build", "--screws",
    "--impeller", "--normalise", "--time-budget", "--run-cap", "--allow-approx", "--note",
    "--max-tools", "--no-round", "--measure",
]


def parse_cli_option_flags(cli_src):
    flags = set()
    for match in re.finditer(
        r'add_argument\(\s*((?:["\'][^"\']+["\']\s*,\s*)*["\'][^"\']+["\'])',
        cli_src,
    ):
        for token in re.findall(r'["\']([^"\']+)["\']', match.group(1)):
            if token.startswith("-"):
                flags.add(token)
    return flags


def baseline_2071_flags():
    import subprocess
    try:
        src = subprocess.check_output(
            ["git", "show", "2.0.7.1:meshsolid/cli.py"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        flags = parse_cli_option_flags(src)
        if flags:
            return flags
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        pass
    return set(OPTIONS_2071)


def removed_2071_flags(current, baseline):
    return sorted(set(baseline) - set(current))


def test_current_cli_keeps_every_2_0_7_1_option():
    current = parse_cli_option_flags((ROOT / "meshsolid" / "cli.py").read_text(encoding="utf-8"))
    missing = removed_2071_flags(current, baseline_2071_flags())
    assert missing == []


def test_cli_option_diff_allows_additive_flags():
    current = parse_cli_option_flags((ROOT / "meshsolid" / "cli.py").read_text(encoding="utf-8"))
    current.add("--future-flag")
    missing = removed_2071_flags(current, baseline_2071_flags())
    assert missing == []


def test_cli_option_diff_fails_when_a_2_0_7_1_flag_is_removed():
    current = parse_cli_option_flags((ROOT / "meshsolid" / "cli.py").read_text(encoding="utf-8"))
    current.discard("--measure")
    missing = removed_2071_flags(current, baseline_2071_flags())
    assert "--measure" in missing


def test_cli_option_diff_falls_back_when_tag_is_unreachable(monkeypatch):
    import subprocess

    def boom(*_a, **_k):
        raise subprocess.CalledProcessError(128, ["git", "show"])

    monkeypatch.setattr(subprocess, "check_output", boom)
    flags = baseline_2071_flags()
    assert set(OPTIONS_2071) <= flags
    current = parse_cli_option_flags((ROOT / "meshsolid" / "cli.py").read_text(encoding="utf-8"))
    assert removed_2071_flags(current, flags) == []
