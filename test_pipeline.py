"""Small offline smoke test for helper functions; does not contact O*NET."""
from pathlib import Path
import sqlite3
import tempfile

import pandas as pd

from update_onet import normalize_columns, table_name_for, ensure_metadata_schema, load_csv_to_staging, validate_staging, swap_staging_into_production


def main():
    assert normalize_columns(["O*NET-SOC Code", "Element ID", "Data Value"]) == [
        "onet_soc_code", "element_id", "data_value"
    ]
    assert table_name_for(Path("occupation_data.csv")) == "onet_occupation_data"

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        db = td / "test.db"
        csv = td / "occupation_data.csv"
        pd.DataFrame({
            "O*NET-SOC Code": ["15-2051.00", "13-1111.00"],
            "Title": ["Data Scientists", "Management Analysts"],
            "Description": ["Example", "Example"],
        }).to_csv(csv, index=False)

        with sqlite3.connect(db) as conn:
            ensure_metadata_schema(conn)
            prod, rows = load_csv_to_staging(conn, csv)
            loaded = {prod: rows}
            validate_staging(conn, loaded)
            swap_staging_into_production(conn, loaded)
            count = conn.execute("SELECT COUNT(*) FROM onet_occupation_data").fetchone()[0]
            assert count == 2

    print("offline smoke test passed")


if __name__ == "__main__":
    main()
