import math

import pytest

from dynalearn.eval.metrics import compute_bwt_fwt


def test_compute_bwt_fwt_returns_expected_values():
    table = {
        "task_a": {"task_a": 10.0, "task_b": 20.0, "task_c": 30.0},
        "task_b": {"task_a": 12.0, "task_b": 11.0, "task_c": 25.0},
        "task_c": {"task_a": 15.0, "task_b": 13.0, "task_c": 12.0},
    }

    metrics = compute_bwt_fwt(table)
    per_stage = metrics["per_stage"]

    assert math.isnan(per_stage["task_a"]["bwt"])
    assert per_stage["task_b"]["bwt"] == pytest.approx(-2.0, abs=1e-5)
    assert per_stage["task_c"]["bwt"] == pytest.approx(-3.5, abs=1e-5)

    assert per_stage["task_a"]["fwt"] == pytest.approx(0.0, abs=1e-5)
    assert per_stage["task_b"]["fwt"] == pytest.approx(5.0, abs=1e-5)
    assert math.isnan(per_stage["task_c"]["fwt"])

    summary = metrics["summary"]
    assert summary["bwt"] == pytest.approx(-2.75, abs=1e-5)
    assert summary["fwt"] == pytest.approx(2.5, abs=1e-5)
