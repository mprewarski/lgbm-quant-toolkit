"""Shared dataset loader: every tool reads datasets through read_table, so CSV and Parquet
files work the same way. The format follows the file extension:

    .parquet / .pq / .parq     -> pandas.read_parquet (needs pyarrow)
    anything else (.csv, .csv.gz, ...) -> pandas.read_csv

`columns` loads only those columns, in that order; a missing column raises ValueError for
both formats. Extra keyword arguments go to read_csv only (Parquet keeps
its own column types, so options like low_memory don't apply)."""
from __future__ import annotations

import os
from typing import Iterable, List, Optional

import pandas as pd

PARQUET_EXTS = (".parquet", ".pq", ".parq")


def is_parquet(path: str) -> bool:
    return str(path).lower().endswith(PARQUET_EXTS)


def table_columns(path: str) -> List[str]:
    """Column names without loading the data."""
    if is_parquet(path):
        import pyarrow.parquet as pq
        return list(pq.read_schema(path).names)
    return list(pd.read_csv(path, nrows=0).columns)


def read_table(path: str, columns: Optional[Iterable[str]] = None, **csv_kwargs) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    cols = list(columns) if columns is not None else None
    if is_parquet(path):
        if cols is not None:
            missing = [c for c in cols if c not in table_columns(path)]
            if missing:
                raise ValueError(f"Columns not in {path}: {missing}")
        df = pd.read_parquet(path, columns=cols)
        if cols is not None:
            df = df[cols]
        return df
    df = pd.read_csv(path, usecols=cols, **csv_kwargs)
    return df[cols] if cols is not None else df  # usecols ignores order
