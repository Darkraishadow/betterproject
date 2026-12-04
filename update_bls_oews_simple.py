import sqlite3
from pathlib import Path

import pandas as pd



DB_PATH = Path("data/workforce.db")
WORKBOOK_PATH = Path("data/downloads/oews/MSA_M2025_dl.xlsx")
KEEP = [
    "AREA",
    "AREA_TITLE",
    "AREA_TYPE",
    "PRIM_STATE",
    "OCC_CODE",
    "OCC_TITLE",
    "O_GROUP",
    "TOT_EMP",
    "EMP_PRSE",
    "JOBS_1000",
    "LOC_QUOTIENT",
    "PCT_TOTAL",
    "PCT_RPT",
    "H_MEAN",
    "A_MEAN",
    "MEAN_PRSE",
    "H_PCT10",
    "H_PCT25",
    "H_MEDIAN",
    "H_PCT75",
    "H_PCT90",
    "A_PCT10",
    "A_PCT25",
    "A_MEDIAN",
    "A_PCT75",
    "A_PCT90",
    "ANNUAL",
    "HOURLY",
]
NUMERIC = [
    "TOT_EMP",
    "EMP_PRSE",
    "JOBS_1000",
    "LOC_QUOTIENT",
    "PCT_TOTAL",
    "PCT_RPT",
    "H_MEAN",
    "A_MEAN",
    "MEAN_PRSE",
    "H_PCT10",
    "H_PCT25",
    "H_MEDIAN",
    "H_PCT75",
    "H_PCT90",
    "A_PCT10",
    "A_PCT25",
    "A_MEDIAN",
    "A_PCT75",
    "A_PCT90",
]

def clean(df):
    df = df[KEEP].copy()
    text_columns = [
        "AREA",
        "AREA_TYPE",
        "PRIM_STATE",
        "OCC_CODE",
        "OCC_TITLE",
        "O_GROUP",
        "ANNUAL",
        "HOURLY",
    ]

    for column in text_columns:
        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
        )
    for column in NUMERIC:
        df[column] = pd.to_numeric(
            df[column].replace({
                "*": None,
                "#": None,
                "**": None,
            }),
            errors="coerce",
        )
    df["year"] = 2025
    df["release"] = "May 2025"
    df["source"] = "BLS OEWS"

    return df

def create_indexes(conn):
    conn.executescript(
        """
        CREATE INDEX IF NOT EXISTS idx_oews_nat_soc
        ON bls_oews_national(OCC_CODE);

        CREATE INDEX IF NOT EXISTS idx_oews_state_soc
        ON bls_oews_state(OCC_CODE, PRIM_STATE);

        CREATE INDEX IF NOT EXISTS idx_oews_area_soc
        ON bls_oews_area(OCC_CODE, AREA);
        """
    )

def main():
    df = pd.read_excel(
        WORKBOOK_PATH,
        sheet_name="MSA_M2025_dl",
        dtype=str,
    )
    missing = set(KEEP) - set(df.columns)
    df = clean(df)
    df = df[
        df["O_GROUP"].isin(
            ["total", "major", "minor", "broad", "detailed"]
        )
    ].copy()
    national = df[df["AREA_TYPE"] == "1"].copy()
    state = df[df["AREA_TYPE"] == "2"].copy()
    area = df[df["AREA_TYPE"].isin(["4", "6"])].copy()

    DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

  
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "DROP TABLE IF EXISTS bls_oews_national"
        )
        conn.execute(
            "DROP TABLE IF EXISTS bls_oews_state"
        )
        conn.execute(
            "DROP TABLE IF EXISTS bls_oews_area"
        )
        national.to_sql(
            "bls_oews_national",
            conn,
            index=False,
        )
        state.to_sql(
            "bls_oews_state",
            conn,
            index=False,
        )
        area.to_sql(
            "bls_oews_area",
            conn,
            index=False,
        )
        create_indexes(conn)
        conn.commit()

if __name__ == "__main__":
    main()
