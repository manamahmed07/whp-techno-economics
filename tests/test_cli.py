"""Command-line interface and project-file loading."""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from whpecon import evaluate, format_summary, load_project_file
from whpecon.cli import main

REPO = Path(__file__).resolve().parents[1]
EXAMPLE = REPO / "examples" / "hypothetical_orc_project.json"


def test_example_file_loads_and_is_labelled_hypothetical():
    project = load_project_file(EXAMPLE)
    assert "HYPOTHETICAL" in project.description
    assert "illustrative" in project.inputs.name.lower()
    assert set(project.distributions) == {
        "capital_cost", "electricity_price_per_mwh", "capacity_factor",
        "fixed_om_per_kw_year", "electricity_price_escalation"}
    assert project.correlations == {
        ("electricity_price_per_mwh", "electricity_price_escalation"): -0.3}
    assert evaluate(project.inputs).npv_after_tax > 0


def test_cli_summary_and_monte_carlo(capsys):
    code = main([str(EXAMPLE), "--monte-carlo", "200", "--seed", "1"])
    out = capsys.readouterr().out
    assert code == 0
    res = evaluate(load_project_file(EXAMPLE).inputs)
    assert f"{res.npv_after_tax:,.0f}" in out
    assert f"{res.lcoe_real:,.2f} per MWh" in out
    assert "Monte Carlo: 200 samples, seed 1" in out
    assert "P(NPV after-tax > 0)" in out
    assert "LCOE_nominal" in out                     # formula is stated
    # identical seed, identical text
    main([str(EXAMPLE), "--monte-carlo", "200", "--seed", "1"])
    assert capsys.readouterr().out == out


def test_cli_optional_sections(capsys, tmp_path):
    csv_path = tmp_path / "cf.csv"
    code = main([str(EXAMPLE), "--tornado", "15", "--break-even", "electricity_price_per_mwh",
                 "--break-even", "capital_cost", "--cash-flow", "--csv", str(csv_path),
                 "--no-formula"])
    out = capsys.readouterr().out
    assert code == 0
    assert "each input -15% / +15%" in out
    assert "Break-even electricity_price_per_mwh" in out
    assert "Break-even capital_cost" in out
    assert "CF_aftertax" in out
    assert "LCOE_nominal =" not in out
    assert len(csv_path.read_text(encoding="utf-8").splitlines()) == 22


def test_cli_errors(capsys, tmp_path):
    assert main([str(tmp_path / "missing.json")]) == 2
    assert "cannot load" in capsys.readouterr().err
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"project": {"net_capacity_kw": 100.0}}), encoding="utf-8")
    assert main([str(bad)]) == 2
    capsys.readouterr()
    # Monte Carlo requested but the file has no uncertainty section
    flat = tmp_path / "flat.json"
    flat.write_text(json.dumps(load_project_file(EXAMPLE).inputs.to_dict()), encoding="utf-8")
    assert main([str(flat), "--monte-carlo", "10"]) == 2
    assert "uncertainty" in capsys.readouterr().err
    unknown = tmp_path / "unknown.json"
    unknown.write_text(json.dumps({"project": {}, "extra": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown top-level key"):
        load_project_file(unknown)


def test_module_entry_point_runs():
    proc = subprocess.run(
        [sys.executable, "-m", "whpecon", str(EXAMPLE), "--no-formula"],
        capture_output=True, text=True, cwd=REPO,
        env={**os.environ, "PYTHONPATH": str(REPO / "src")},
    )
    assert proc.returncode == 0, proc.stderr
    assert "NPV after-tax, project" in proc.stdout


def test_format_summary_reports_missing_values(annuity_project):
    text = format_summary(evaluate(dataclasses.replace(annuity_project,
                                                       electricity_price_per_mwh=10.0)))
    assert "n/a (no sign change" in text
    assert "not reached within the project life" in text
