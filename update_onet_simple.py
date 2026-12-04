#!/usr/bin/env python3
"""Download the current O*NET CSV database and load it into SQLite."""

import re
import shutil
import sqlite3
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup


DATABASE_PAGE = "https://www.onetcenter.org/database.html"
DB_PATH = Path("data/workforce.db")
DOWNLOAD_DIR = Path("data/downloads/onet")
CHUNK_SIZE = 50_000


def find_onet_download():
    """Find the current O*NET version and CSV ZIP URL."""
    response = requests.get(DATABASE_PAGE, timeout=60)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    page_text = soup.get_text(" ", strip=True)

    match = re.search(
        r"O\*NET(?:®)?\s+(\d+\.\d+)\s+Database",
        page_text,
        re.IGNORECASE,
    )

    if not match:
        raise RuntimeError("Could not determine the current O*NET version.")

    version = match.group(1)

    for link in soup.find_all("a", href=True):
        url = urljoin(DATABASE_PAGE, link["href"])
        lower_url = url.lower()

        if lower_url.endswith(".zip") and "db_" in lower_url and "csv" in lower_url:
            return version, url

    # Fallback to O*NET's normal CSV ZIP naming pattern
    version_token = version.replace(".", "_")
    url = f"https://www.onetcenter.org/dl_files/database/db_{version_token}_csv.zip"

    return version, url


def download_zip(version, url):
    """Download the O*NET CSV ZIP file."""
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

    zip_path = DOWNLOAD_DIR / f"onet_{version}_csv.zip"

    print(f"Downloading O*NET {version}...")

    with requests.get(url, stream=True, timeout=180) as response:
        response.raise_for_status()

        with zip_path.open("wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)

    if not zipfile.is_zipfile(zip_path):
        zip_path.unlink(missing_ok=True)
        raise RuntimeError("Downloaded file is not a valid ZIP file.")

    return zip_path


def extract_csvs(zip_path, extract_dir):
    """Extract CSV files from the downloaded ZIP."""
    csv_files = []

    with zipfile.ZipFile(zip_path) as zip_file:
        for item in zip_file.infolist():
            name = Path(item.filename)

            if item.is_dir():
                continue

            if ".." in name.parts or name.is_absolute():
                continue

            if name.suffix.lower() != ".csv":
                continue

            target = extract_dir / name.name

            with zip_file.open(item) as source, target.open("wb") as destination:
                shutil.copyfileobj(source, destination)

            csv_files.append(target)

    if not csv_files:
        raise RuntimeError("No CSV files were found in the O*NET ZIP.")

    return sorted(csv_files)


def snake_case(text):
    """Convert O*NET file and column names into SQLite-friendly names."""
    text = str(text).strip().replace("*", "")
    text = re.sub(r"[^0-9A-Za-z]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_").lower()

    if text and text[0].isdigit():
        text = "col_" + text

    return text or "column"


def clean_columns(columns):
    """Normalize column names and handle duplicates."""
    cleaned = []
    counts = {}

    for column in columns:
        name = snake_case(column)
        counts[name] = counts.get(name, 0) + 1

        if counts[name] > 1:
            name = f"{name}_{counts[name]}"

        cleaned.append(name)

    return cleaned


def load_csv(conn, csv_path):
    """Load one CSV into a staging SQLite table."""
    table_name = "onet_" + snake_case(csv_path.stem)
    staging_table = "stg_" + table_name

    conn.execute(f'DROP TABLE IF EXISTS "{staging_table}"')

    total_rows = 0
    first_chunk = True

    for chunk in pd.read_csv(csv_path, chunksize=CHUNK_SIZE, low_memory=False):
        chunk.columns = clean_columns(chunk.columns)

        chunk.to_sql(
            staging_table,
            conn,
            if_exists="replace" if first_chunk else "append",
            index=False,
        )

        total_rows += len(chunk)
        first_chunk = False

    if total_rows == 0:
        raise RuntimeError(f"{csv_path.name} contained no rows.")

    return table_name, total_rows


def validate_tables(conn, loaded_tables):
    """Make sure the important O*NET occupation table was loaded."""
    if "onet_occupation_data" not in loaded_tables:
        raise RuntimeError("occupation_data.csv was not found or loaded.")

    for table_name, expected_rows in loaded_tables.items():
        staging_table = "stg_" + table_name

        actual_rows = conn.execute(
            f'SELECT COUNT(*) FROM "{staging_table}"'
        ).fetchone()[0]

        if actual_rows != expected_rows:
            raise RuntimeError(f"Validation failed for {table_name}.")


def replace_tables(conn, loaded_tables):
    """Replace old O*NET tables with the newly loaded tables."""
    conn.execute("BEGIN IMMEDIATE")

    try:
        for table_name in loaded_tables:
            staging_table = "stg_" + table_name

            conn.execute(f'DROP TABLE IF EXISTS "{table_name}"')
            conn.execute(
                f'ALTER TABLE "{staging_table}" RENAME TO "{table_name}"'
            )

        conn.commit()

    except Exception:
        conn.rollback()
        raise


def main():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    version, zip_url = find_onet_download()
    zip_path = download_zip(version, zip_url)

    loaded_tables = {}

    with tempfile.TemporaryDirectory(prefix="onet_") as temp_folder:
        csv_files = extract_csvs(zip_path, Path(temp_folder))

        print(f"Found {len(csv_files)} CSV files.")

        with sqlite3.connect(DB_PATH) as conn:
            for number, csv_file in enumerate(csv_files, start=1):
                table_name, rows = load_csv(conn, csv_file)
                loaded_tables[table_name] = rows

                print(
                    f"[{number}/{len(csv_files)}] "
                    f"{table_name}: {rows:,} rows"
                )

            validate_tables(conn, loaded_tables)
            replace_tables(conn, loaded_tables)

    total_rows = sum(loaded_tables.values())

    print()
    print(f"O*NET {version} loaded successfully.")
    print(f"Tables loaded: {len(loaded_tables)}")
    print(f"Rows loaded: {total_rows:,}")
    print(f"Database: {DB_PATH}")


if __name__ == "__main__":
    main()
