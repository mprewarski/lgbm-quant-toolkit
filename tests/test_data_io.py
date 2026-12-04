import pandas as pd
import pytest

from data_io import is_parquet, read_table, table_columns


@pytest.fixture
def frame():
    return pd.DataFrame({"Date": ["2005-01-01", "2005-01-15"], "StockID": [1, 2],
                         "Target": [0.5, -1.0], "f1": [1.0, None]})


@pytest.mark.parametrize("name", ["d.csv", "d.parquet"])
def test_read_table_same_for_csv_and_parquet(tmp_path, frame, name):
    path = str(tmp_path / name)
    frame.to_parquet(path, index=False) if is_parquet(path) else frame.to_csv(path, index=False)
    df = read_table(path)
    assert list(df.columns) == list(frame.columns)
    assert df["Target"].tolist() == [0.5, -1.0]
    assert df["f1"].isna().sum() == 1
    sub = read_table(path, columns=["StockID", "Date"])
    assert list(sub.columns) == ["StockID", "Date"]
    assert table_columns(path) == list(frame.columns)
    with pytest.raises(ValueError):
        read_table(path, columns=["nope"])
