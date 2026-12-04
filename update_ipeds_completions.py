import sqlite3
import zipfile
from pathlib import Path
import pandas as pd
import requests

DB_PATH = Path("data/workforce.db")
DOWNLOAD_DIR = Path("data/downloads/ipeds")
YEAR = 2025
FILE_NAME = "C2025_A"
ZIP_PATH = DOWNLOAD_DIR / f"{FILE_NAME}.zip"
DOWNLOAD_URL = (f"https://nces.ed.gov/ipeds/complete-data-files/{FILE_NAME}.zip")
TABLE_NAME = "ipeds_completions"

def download_file():
    DOWNLOAD_DIR.mkdir(parents=True,exist_ok=True,)
    if ZIP_PATH.exists() and ZIP_PATH.stat().st_size > 0:
        print(f"Using existing {ZIP_PATH}")
        return ZIP_PATH

    response = requests.get(
        DOWNLOAD_URL,
        timeout=120,
    )

    response.raise_for_status()

    ZIP_PATH.write_bytes(response.content)

    return ZIP_PATH

def find_csv(zip_path):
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

        for name in csv_files:
            if FILE_NAME.lower() in name.lower():
                return name

        return max(
            csv_files,
            key=lambda name: zip_file.getinfo(name).file_size,
        )

def read_completions(zip_path):
    csv_name = find_csv(zip_path)

    with zipfile.ZipFile(zip_path) as zip_file:
        with zip_file.open(csv_name) as file:
            df = pd.read_csv(
                file,
                dtype=str,
                low_memory=False,
            )

    df.columns = [
        str(column).strip().upper()
        for column in df.columns
    ]

    return df

def clean_completions(df):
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

    keep = [
        "UNITID",
        "CIPCODE",
        "MAJORNUM",
        "AWLEVEL",
    ]

    optional = [
        "CTOTALT",
        "CTOTALM",
        "CTOTALW",
    ]

    for column in optional:
        if column in df.columns:
            keep.append(column)

    df = df[keep].copy()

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


    df["year"] = YEAR
    df["academic_period"] = "2024-25"
    df["source"] = "IPEDS Completions"

    return df

def load_database(df):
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

def main():
    zip_path = download_file()
    raw = read_completions(zip_path)
    df = clean_completions(raw)
    load_database(df)

if __name__ == "__main__":
    main()
