"""Research tables must survive an invalid or interrupted rerun."""

import pytest

from filters.reporting import write_csv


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
