"""Minimal standalone reproducer for pyarrow.feather FutureWarning in PyArrow 24-25.

PyArrow 24.0.0 deprecated `pyarrow.feather.write_feather` and `read_table` with a
`FutureWarning` (apache/arrow#49590). Upstream later narrowed the deprecation back to
legacy Feather V1 only (apache/arrow#50685), removing warnings for Feather V2.
"""

from __future__ import annotations

import tempfile
import warnings

import pyarrow as pa
import pyarrow.feather as feather


def main() -> None:
    print(f"pyarrow={pa.__version__}")
    tbl = pa.table({"x": [1.0, 2.0, 3.0]})
    with tempfile.NamedTemporaryFile(suffix=".feather") as tmp:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            feather.write_feather(tbl, tmp.name)
            _ = feather.read_table(tmp.name)

    print(f"Total warnings captured: {len(caught)}")
    for w in caught:
        print(f"  {w.category.__name__}: {w.message}")


if __name__ == "__main__":
    main()
