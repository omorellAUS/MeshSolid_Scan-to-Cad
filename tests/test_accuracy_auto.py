"""Unspecified accuracy picks the tightest class the measured gate meets."""
import pytest

from meshsolid.accuracy import (
    apply_auto_selection, normalize_accuracy, requested_auto, resolve_gates, select_gate,
)


@pytest.mark.parametrize("accuracy", [None, "", "auto", "AUTO"])
@pytest.mark.parametrize(
    "rms,p95,expect",
    [
        (0.010, 0.020, "machined"),
        (0.020, 0.040, "machined"),
        (0.040, 0.080, "printed"),
        (0.050, 0.100, "printed"),
        (0.0502, 0.1004, "organic"),
        (0.010, 0.1004, "organic"),
        (0.200, 0.400, "rough_scan"),
    ],
)
def test_auto_picks_tightest_class(accuracy, rms, p95, expect):
    gate = select_gate(accuracy, rms, p95, tol=0.01)
    assert gate["accepted"] is True
    assert gate["class"] == expect
    assert gate["auto"] is True
    assert gate["auto_selected_from"] == {"rms": rms, "p95": p95}
    assert requested_auto(accuracy) is True


def test_boundary_case_logs_organic():
    gate = select_gate(None, 0.0502, 0.1004, tol=0.01)
    assert gate["class"] == "organic"
    assert gate["log"] == (
        "[accuracy] auto: selected organic (rms 0.0502 <= 0.100, p95 0.1004 <= 0.200)")


def test_explicit_machined_still_rejects_boundary():
    gate = select_gate("machined", 0.0502, 0.1004, tol=0.01)
    assert gate["accepted"] is False
    assert gate["class"] == "machined"
    assert gate["auto"] is False
    assert gate["rms_limit"] == 0.020
    assert gate["p95_limit"] == 0.040
    assert gate["log"] is None


@pytest.mark.parametrize("name", ["default", "strict", "scan"])
def test_machined_aliases_stay_explicit(name):
    gate = select_gate(name, 0.0502, 0.1004, tol=0.01)
    assert gate["class"] == "machined"
    assert gate["accepted"] is False
    assert gate["auto"] is False
    assert normalize_accuracy(name) == "machined"


def test_auto_beyond_rough_scan_rejects():
    gate = select_gate("auto", 0.30, 0.60, tol=0.01)
    assert gate["accepted"] is False
    assert gate["auto"] is True
    assert gate["class"] == "rough_scan"
    assert gate["rms_limit"] == 0.250
    assert gate["p95_limit"] == 0.500
    assert gate["log"] == (
        "[accuracy] auto: no class fits (rms 0.3 > 0.250, p95 0.6 > 0.500)")
    assert "selected" not in gate["log"]


def test_explicit_override_skips_auto_selection():
    gate = select_gate(None, 0.0502, 0.1004, accept_rms=0.03, accept_p95=0.08, tol=0.02)
    plain = resolve_gates(None, 0.02, accept_rms=0.03, accept_p95=0.08)
    assert gate["class"] == plain["class"] == "machined"
    assert gate["rms_limit"] == plain["rms_limit"] == 0.03
    assert gate["p95_limit"] == plain["p95_limit"] == 0.08
    assert gate["gate_overridden"] is True
    assert gate["auto"] is False
    assert gate["accepted"] is False


def test_normalize_none_stays_machined_and_auto_is_not_a_class_name():
    assert normalize_accuracy(None) == "machined"
    assert normalize_accuracy("") == "machined"
    with pytest.raises(ValueError):
        normalize_accuracy("auto")


def test_resolve_gates_accepts_auto_token():
    pending = resolve_gates("auto", 0.01)
    assert pending["class"] == "machined"
    assert pending["rms_limit"] == 0.020
    assert pending["p95_limit"] == 0.040
    assert pending["auto"] is True
    assert pending["auto_pending"] is True
    overridden = resolve_gates("auto", 0.02, accept_rms=0.03)
    assert overridden["class"] == "machined"
    assert overridden["rms_limit"] == 0.03
    assert overridden["p95_limit"] == 0.040
    assert not overridden.get("auto")


def test_apply_stamps_report_and_logs(capsys):
    rep = {"accuracy": {"class": "machined", "rms_limit": 0.02, "p95_limit": 0.04}}
    rms, p95 = apply_auto_selection(
        rep, None, 0.0502, 0.1004, 0.02, 0.04,
        explicit_rms=None, explicit_p95=None, tol=0.01)
    assert (rms, p95) == (0.1, 0.2)
    assert rep["accuracy"]["class"] == "organic"
    assert rep["accuracy"]["auto"] is True
    assert rep["accuracy"]["auto_selected_from"] == {"rms": 0.0502, "p95": 0.1004}
    assert capsys.readouterr().out.strip() == (
        "[accuracy] auto: selected organic (rms 0.0502 <= 0.100, p95 0.1004 <= 0.200)")


def test_explicit_apply_does_not_rewrite_report():
    rep = {"accuracy": {"class": "machined", "rms_limit": 0.02}}
    rms, p95 = apply_auto_selection(
        rep, "machined", 0.0502, 0.1004, 0.02, 0.04, tol=0.01)
    assert (rms, p95) == (0.02, 0.04)
    assert rep["accuracy"] == {"class": "machined", "rms_limit": 0.02}


def test_auto_parses_on_the_cli():
    from meshsolid.cli import build_parser
    parser = build_parser()
    args = parser.parse_args(["scan.stl", "--accuracy", "auto"])
    assert args.accuracy == "auto"
    accuracy = next(a for a in parser._actions if "--accuracy" in a.option_strings)
    assert list(accuracy.choices) == ["machined", "printed", "organic", "rough_scan"]
    assert "auto" in accuracy.choices
    with pytest.raises(SystemExit) as caught:
        parser.parse_args(["scan.stl", "--accuracy", "nope"])
    assert caught.value.code == 2
