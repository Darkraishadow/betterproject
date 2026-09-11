#!/usr/bin/env python3

"""
Load BLS OEWS May 2025 data into SQLite.

Run:
    python update_bls_oews.py
"""

# ---------------------------------------------------------
# IMPORTS
# ---------------------------------------------------------

import sqlite3
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------
# FILE LOCATIONS
# ---------------------------------------------------------

# Main Better Decisions SQLite database
DB_PATH = Path("data/workforce.db")

# Local BLS OEWS workbook
WORKBOOK_PATH = Path("data/downloads/oews/all_data_M_2025.xlsx")


# ---------------------------------------------------------
# COLUMNS TO KEEP
# ---------------------------------------------------------

# Only keep the OEWS columns that are useful for the app.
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


# These columns should contain numbers.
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


# ---------------------------------------------------------
# CLEAN THE OEWS DATA
# ---------------------------------------------------------

def clean(df):
    """
    Keep useful columns and convert text/numeric fields
    into cleaner formats.
    """

    # Keep only the columns we need.
    df = df[KEEP].copy()

    # Clean text columns.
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

    # Convert numeric columns to numbers.
    #
    # BLS sometimes uses *, #, or ** instead of a number.
    # Those values become missing values.
    for column in NUMERIC:
        df[column] = pd.to_numeric(
            df[column].replace({
                "*": None,
                "#": None,
                "**": None,
            }),
            errors="coerce",
        )

    # Add a few simple source fields.
    df["year"] = 2025
    df["release"] = "May 2025"
    df["source"] = "BLS OEWS"

    return df


# ---------------------------------------------------------
# CREATE SQLITE INDEXES
# ---------------------------------------------------------

def create_indexes(conn):
    """
    Create indexes so occupation searches are faster.
    """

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


# ---------------------------------------------------------
# MAIN PROGRAM
# ---------------------------------------------------------

def main():
    """
    Read the OEWS workbook, clean the data,
    split it into national/state/area tables,
    and save everything to SQLite.
    """

    # Make sure the workbook exists.
    if not WORKBOOK_PATH.exists():
        raise SystemExit(
            f"Workbook not found: {WORKBOOK_PATH}"
        )

    print(f"Reading {WORKBOOK_PATH}")

    # Read the main OEWS worksheet.
    df = pd.read_excel(
        WORKBOOK_PATH,
        sheet_name="All May 2025 data",
        dtype=str,
    )

    print(f"Workbook rows: {len(df):,}")

    # Make sure all expected columns exist.
    missing = set(KEEP) - set(df.columns)

    if missing:
        raise RuntimeError(
            f"Missing OEWS columns: {sorted(missing)}"
        )

    # Clean the data.
    df = clean(df)

    # Keep cross-industry occupation rows only.
    #
    # This avoids loading duplicate occupation estimates
    # from industry-specific rows.
    df = df[
        df["O_GROUP"].isin(
            ["total", "major", "minor", "broad", "detailed"]
        )
    ].copy()

    # Split the data into three geographic levels.
    #
    # AREA_TYPE 1 = national
    # AREA_TYPE 2 = state
    # AREA_TYPE 4 or 6 = local/metro area
    national = df[df["AREA_TYPE"] == "1"].copy()
    state = df[df["AREA_TYPE"] == "2"].copy()
    area = df[df["AREA_TYPE"].isin(["4", "6"])].copy()

    # Create the data folder if it does not exist.
    DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Open the SQLite database.
    with sqlite3.connect(DB_PATH) as conn:

        # Remove the previous OEWS tables.
        conn.execute(
            "DROP TABLE IF EXISTS bls_oews_national"
        )
        conn.execute(
            "DROP TABLE IF EXISTS bls_oews_state"
        )
        conn.execute(
            "DROP TABLE IF EXISTS bls_oews_area"
        )

        # Load the new data into SQLite.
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

        # Create useful indexes.
        create_indexes(conn)

        # Save changes.
        conn.commit()

    print()
    print(
        "BLS OEWS loaded successfully"
    )
    print(
        f"National rows: {len(national):,}"
    )
    print(
        f"State rows: {len(state):,}"
    )
    print(
        f"Area rows: {len(area):,}"
    )
    print(
        f"Database: {DB_PATH}"
    )


# ---------------------------------------------------------
# START THE SCRIPT
# ---------------------------------------------------------

if __name__ == "__main__":
    main()
