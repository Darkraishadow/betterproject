#!/usr/bin/env python3

"""
Download IPEDS Completions data and load it into SQLite.

Current source used:
    IPEDS Completions 2024-25
    File: C2025_A

This file contains awards/degrees conferred by:
    - institution (UNITID)
    - 6-digit CIP code
    - award level
    - race/ethnicity
    - gender

Run:
    python update_ipeds_completions.py
"""

# ---------------------------------------------------------
# IMPORTS
# ---------------------------------------------------------

import sqlite3
import zipfile
from pathlib import Path

import pandas as pd
import requests


# ---------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------

DB_PATH = Path("data/workforce.db")

DOWNLOAD_DIR = Path(
    "data/downloads/ipeds"
)

YEAR = 2025

# IPEDS file name for completions covering
# July 1, 2023 through June 30, 2024.
FILE_NAME = "C2025_A"

ZIP_PATH = DOWNLOAD_DIR / f"{FILE_NAME}.zip"

# NCES/IPEDS Complete Data Files use this download pattern.
DOWNLOAD_URL = (
    f"https://nces.ed.gov/ipeds/complete-data-files/{FILE_NAME}.zip"
)

TABLE_NAME = "ipeds_completions"


# ---------------------------------------------------------
# DOWNLOAD THE IPEDS ZIP FILE
# ---------------------------------------------------------

def download_file():
    """
    Download the IPEDS Completions ZIP file.

    If it already exists locally, reuse it.
    """

    DOWNLOAD_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if ZIP_PATH.exists() and ZIP_PATH.stat().st_size > 0:
        print(f"Using existing {ZIP_PATH}")
        return ZIP_PATH

    print(
        f"Downloading IPEDS Completions {YEAR}..."
    )

    response = requests.get(
        DOWNLOAD_URL,
        timeout=120,
    )

    response.raise_for_status()

    ZIP_PATH.write_bytes(
        response.content
    )

    # ZIP files normally begin with PK.
    if ZIP_PATH.read_bytes()[:2] != b"PK":
        raise RuntimeError(
            "The downloaded file does not appear "
            "to be a valid ZIP file."
        )

    print(f"Saved: {ZIP_PATH}")

    return ZIP_PATH


# ---------------------------------------------------------
# FIND THE CSV FILE INSIDE THE ZIP
# ---------------------------------------------------------

def find_csv(zip_path):
    """
    Find the main CSV file inside the IPEDS ZIP.
    """

    with zipfile.ZipFile(zip_path) as zip_file:

        csv_files = [
            name
            for name in zip_file.namelist()
            if name.lower().endswith(".csv")
        ]

        if not csv_files:
            raise RuntimeError(
                f"No CSV file found in {zip_path}"
            )

        # Prefer the file whose name matches C2025_A.
        for name in csv_files:
            if FILE_NAME.lower() in name.lower():
                return name

        # Otherwise use the largest CSV.
        return max(
            csv_files,
            key=lambda name: zip_file.getinfo(name).file_size,
        )


# ---------------------------------------------------------
# READ THE COMPLETIONS DATA
# ---------------------------------------------------------

def read_completions(zip_path):
    """
    Read the IPEDS Completions CSV directly from the ZIP.
    """

    csv_name = find_csv(
        zip_path
    )

    print(f"Reading: {csv_name}")

    with zipfile.ZipFile(zip_path) as zip_file:

        with zip_file.open(csv_name) as file:

            df = pd.read_csv(
                file,
                dtype=str,
                low_memory=False,
            )

    # Standardize column names.
    df.columns = [
        str(column).strip().upper()
        for column in df.columns
    ]

    print(
        f"Rows found: {len(df):,}"
    )

    print(
        f"Columns found: {len(df.columns):,}"
    )

    return df


# ---------------------------------------------------------
# CLEAN THE COMPLETIONS DATA
# ---------------------------------------------------------

def clean_completions(df):
    """
    Keep the main fields needed by Better Decisions.

    IPEDS C2025_A contains many race/ethnicity and
    gender-specific completion columns. For the first
    version of the app, we keep the core identifiers
    plus the overall total and common gender totals
    when they are available.
    """

    # These fields identify the institution,
    # academic program, and award level.
    required = [
        "UNITID",
        "CIPCODE",
        "MAJORNUM",
        "AWLEVEL",
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise RuntimeError(
            "Missing required IPEDS columns: "
            + ", ".join(missing)
        )

    # Start with the identifying columns.
    keep = [
        "UNITID",
        "CIPCODE",
        "MAJORNUM",
        "AWLEVEL",
    ]

    # Keep commonly useful completion totals
    # only when those columns exist in the file.
    optional = [
        "CTOTALT",
        "CTOTALM",
        "CTOTALW",
    ]

    for column in optional:
        if column in df.columns:
            keep.append(column)

    df = df[keep].copy()

    # Clean identifiers.
    df["UNITID"] = (
        df["UNITID"]
        .astype("string")
        .str.strip()
    )

    df["CIPCODE"] = (
        df["CIPCODE"]
        .astype("string")
        .str.strip()
    )

    df["MAJORNUM"] = (
        df["MAJORNUM"]
        .astype("string")
        .str.strip()
    )

    df["AWLEVEL"] = (
        df["AWLEVEL"]
        .astype("string")
        .str.strip()
    )

    # Convert completion counts to numbers.
    for column in [
        "CTOTALT",
        "CTOTALM",
        "CTOTALW",
    ]:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )

    # Rename columns to clearer database names.
    rename = {
        "UNITID": "unitid",
        "CIPCODE": "cip_code",
        "MAJORNUM": "major_number",
        "AWLEVEL": "award_level",
        "CTOTALT": "completions_total",
        "CTOTALM": "completions_men",
        "CTOTALW": "completions_women",
    }

    df = df.rename(
        columns=rename
    )

    # Add year/source fields.
    #
    # IPEDS C2025_A represents the 2024-25 completions collection.
    df["year"] = YEAR
    df["academic_period"] = "2024-25"
    df["source"] = "IPEDS Completions"

    return df


# ---------------------------------------------------------
# LOAD INTO SQLITE
# ---------------------------------------------------------

def load_database(df):
    """
    Replace the existing IPEDS Completions table.
    """

    DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with sqlite3.connect(DB_PATH) as conn:

        df.to_sql(
            TABLE_NAME,
            conn,
            if_exists="replace",
            index=False,
        )

        # Index the fields most useful for joins/searches.
        conn.executescript(
            """
            CREATE INDEX IF NOT EXISTS idx_ipeds_cip
            ON ipeds_completions(cip_code);

            CREATE INDEX IF NOT EXISTS idx_ipeds_unitid
            ON ipeds_completions(unitid);

            CREATE INDEX IF NOT EXISTS idx_ipeds_award
            ON ipeds_completions(award_level);

            CREATE INDEX IF NOT EXISTS idx_ipeds_major
            ON ipeds_completions(major_number);
            """
        )

        conn.commit()


# ---------------------------------------------------------
# MAIN PROGRAM
# ---------------------------------------------------------

def main():
    """
    Download, read, clean, and load IPEDS Completions.
    """

    zip_path = download_file()

    raw = read_completions(
        zip_path
    )

    df = clean_completions(
        raw
    )

    load_database(
        df
    )

    print()
    print(
        "IPEDS Completions loaded successfully"
    )

    print(
        f"Rows loaded: {len(df):,}"
    )

    print(
        f"Table: {TABLE_NAME}"
    )

    print(
        f"Database: {DB_PATH}"
    )

    print()
    print(
        "Important: IPEDS uses CIP codes, not SOC codes."
    )

    print(
        "A CIP-to-SOC crosswalk will be needed to connect "
        "programs to occupations."
    )


# ---------------------------------------------------------
# START THE SCRIPT
# ---------------------------------------------------------

if __name__ == "__main__":
    main()
