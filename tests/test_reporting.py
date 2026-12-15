"""Keep reruns away from the historical dataset and protect completed tables."""
import sys

import numpy as np
import pytest

import simulate
from filters.reporting import broadcast_rows, column_rows, write_csv


def test_rebuild_routes_and_isolated_output(tmp_path, monkeypatch):
    # Exercise the real CLI routing without repeating the full numerical sweeps.
    calls = []
    groups = {
        "references": [(simulate.lc, ""), (simulate.yan, ""), (simulate.xiao, "")],
        "tracking": [(simulate.tracking, "")],
        "idle": [(simulate.idle, "connected_system_audit")],
        "redesign": [(simulate.redesign, "redesign")],
        "final": [(simulate.final_study, "final")],
    }
    for studies in groups.values():
        for module, _ in studies:
            monkeypatch.setattr(module, "run", lambda out, m=module: calls.append((m, out)))
    for name in (None, *groups):
        calls.clear()
        args = ["simulate", "--out", str(tmp_path)]
        if name:
            args.append(name)
        monkeypatch.setattr(sys, "argv", args)
        simulate.main()
        expected = groups[name] if name else [item for group in groups.values() for item in group]
        assert calls == [(module, tmp_path / folder) for module, folder in expected]
        assert not (tmp_path / "connected_system").exists()


def test_column_rows_preserve_labels_and_reject_incomplete_sweeps():
    columns = {"flux": [0, .2], "f_hz": [5e9, 4.5e9]}
    rows = list(column_rows(columns, case="A"))
    assert list(rows[0]) == ["case", "flux", "f_hz"]
    assert rows[1] == {"case": "A", "flux": .2, "f_hz": 4.5e9}
    columns["flux"].append(.3)
    with pytest.raises(ValueError):
        list(column_rows(columns))

    grid = {"flux": np.array([[0.], [.2]]), "f_hz": [5e9, 4.5e9], "n": 10}
    assert broadcast_rows(grid, case="A") == [
        {"case": "A", "flux": u, "f_hz": f, "n": 10}
        for u in (0., .2) for f in (5e9, 4.5e9)
    ]


def test_table_replacement_preserves_previous_rows_on_failure(tmp_path):
    path = tmp_path / "study.csv"
    write_csv(path, ({"f_hz": f} for f in (5e9, 7e9)))
    original = path.read_bytes()

    def interrupted():
        yield {"f_hz": 6e9}
        raise RuntimeError("simulation interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        write_csv(path, interrupted())
    with pytest.raises(ValueError, match="No rows"):
        write_csv(path, [])
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]
    write_csv(path, [{"f_hz": 4.5e9}])
    assert path.read_text().splitlines() == ["f_hz", "4500000000.0"]
