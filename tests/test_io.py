from __future__ import annotations

import csv
from pathlib import Path

from mlsys_opt.common.io import write_csv


def test_write_csv_unions_fieldnames(tmp_path: Path) -> None:
    path = tmp_path / 'out.csv'
    write_csv(path, [{'a': 1, 'b': 2}, {'a': 3, 'c': 4}])
    with path.open('r', newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    assert reader.fieldnames == ['a', 'b', 'c']
    assert rows[1]['c'] == '4'
