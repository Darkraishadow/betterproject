#!/usr/bin/env python3

"""
Load the manually downloaded BLS Current Population Survey (CPS)
Table 11b workbook into the Better Decisions SQLite database.

Table 11b:
    Employed people by detailed occupation and age

Run:
    python update_bls_cps.py
"""

import sqlite3
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# File paths
# --------------------------------------------------

DB_PATH = Path("data/workforce.db")

WORKBOOK_PATH = Path(
    "data/downloads/bls_cps/cpsaat11b.xlsx"
)

TABLE_NAME = "bls_cps_11b_occupation_age"

DATA_YEAR = 2025


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def clean_text(value):
    """Convert an Excel cell to clean text."""

    if pd.isna(value):
        return ""

    return (
        str(value)
        .replace("\n", " ")
        .replace("\r", " ")
        .strip()
    )


def find_data_start(raw):
    """
    Find the first data row.

    The first actual row in BLS Table 11b is normally:
        Total employed
    """

    for row_number in range(len(raw)):
        first_value = clean_text(raw.iloc[row_number, 0]).lower()

        if first_value == "total employed":
            return row_number

    raise RuntimeError(
        'Could not find the "Total employed" row in the workbook.'
    )


def find_table_sheet():
    """
    Find the worksheet containing CPS Table 11b.
    """

    workbook = pd.ExcelFile(
        WORKBOOK_PATH,
        engine="openpyxl"
    )

    print("Workbook sheets:")
    for sheet in workbook.sheet_names:
        print(f"  - {sheet}")

    for sheet_name in workbook.sheet_names:

        raw = pd.read_excel(
            WORKBOOK_PATH,
            sheet_name=sheet_name,
            header=None,
            dtype=object,
            engine="openpyxl"
        )

        # Look for the first data row.
        try:
            find_data_start(raw)
            return sheet_name, raw
        except RuntimeError:
            continue

    raise RuntimeError(
        "Could not find BLS CPS Table 11b in the workbook."
    )


# --------------------------------------------------
# Read and clean Table 11b
# --------------------------------------------------

def read_cps_table():

    sheet_name, raw = find_table_sheet()

    print()
    print(f"Using sheet: {sheet_name}")

    data_start = find_data_start(raw)

    # Keep rows beginning with "Total employed" and below.
    df = raw.iloc[data_start:].copy()

    # Remove completely empty rows and columns.
    df = df.dropna(how="all")
    df = df.dropna(axis=1, how="all")

    # Table 11b should have 10 columns:
    # occupation + 8 employment/age columns + median age
    if df.shape[1] < 10:
        raise RuntimeError(
            f"Expected at least 10 columns in CPS Table 11b, "
            f"but found {df.shape[1]}."
        )

    # Keep only the 10 columns used by the published table.
    df = df.iloc[:, :10].copy()

    df.columns = [
        "occupation",
        "total_employed_thousands",
        "age_16_19_thousands",
        "age_20_24_thousands",
        "age_25_34_thousands",
        "age_35_44_thousands",
        "age_45_54_thousands",
        "age_55_64_thousands",
        "age_65_plus_thousands",
        "median_age",
    ]

    # Clean occupation names.
    df["occupation"] = (
        df["occupation"]
        .map(clean_text)
    )

    # Remove notes, sources, footnotes, and blank occupation rows.
    lower_occupation = df["occupation"].str.lower()

    df = df[
        (df["occupation"] != "")
        & ~lower_occupation.str.startswith(
            (
                "note:",
                "notes:",
                "source:",
                "footnote:",
            ),
            na=False,
        )
    ].copy()

    # Convert numeric fields.
    numeric_columns = [
        "total_employed_thousands",
        "age_16_19_thousands",
        "age_20_24_thousands",
        "age_25_34_thousands",
        "age_35_44_thousands",
        "age_45_54_thousands",
        "age_55_64_thousands",
        "age_65_plus_thousands",
        "median_age",
    ]

    for column in numeric_columns:

        values = (
            df[column]
            .astype("string")
            .str.replace(",", "", regex=False)
            .str.strip()
            .replace(
                {
                    "": pd.NA,
                    "-": pd.NA,
                    "—": pd.NA,
                    "–": pd.NA,
                }
            )
        )

        df[column] = pd.to_numeric(
            values,
            errors="coerce"
        )

    # Add metadata.
    df["year"] = DATA_YEAR
    df["table_number"] = "11b"
    df["source"] = "BLS Current Population Survey"

    df = df.reset_index(drop=True)

    if df.empty:
        raise RuntimeError(
            "CPS Table 11b contained no usable rows."
        )

    return df


# --------------------------------------------------
# Load into SQLite
# --------------------------------------------------

def load_database(df):

    DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with sqlite3.connect(DB_PATH) as conn:

        df.to_sql(
            TABLE_NAME,
            conn,
            if_exists="replace",
            index=False
        )

        # Occupation is the main search field for this table.
        conn.execute(
            f"""
            CREATE INDEX IF NOT EXISTS idx_bls_cps_11b_occupation
            ON {TABLE_NAME} (occupation)
            """
        )

        conn.commit()


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    # The workbook is downloaded manually.
    if not WORKBOOK_PATH.exists():

        print("BLS CPS Table 11b workbook not found.")
        print()
        print("Download the Table 11b XLSX file manually.")
        print()
        print("Rename/save it as:")
        print("  cpsaat11b.xlsx")
        print()
        print("Place it here:")
        print(f"  {WORKBOOK_PATH}")

        return

    print(f"Using workbook: {WORKBOOK_PATH}")

    df = read_cps_table()

    print()
    print(f"Rows found: {len(df):,}")
    print(f"Columns found: {len(df.columns):,}")

    print()
    print("Columns:")
    for column in df.columns:
        print(f"  - {column}")

    load_database(df)

    print()
    print("BLS CPS Table 11b loaded successfully")
    print(f"Table: {TABLE_NAME}")
    print(f"Year: {DATA_YEAR}")
    print(f"Database: {DB_PATH}")


if __name__ == "__main__":
    main()
