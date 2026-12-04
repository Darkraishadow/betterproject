"""Load California EDD occupational projections into workforce.db.

Install dependencies: pip install pandas openpyxl
Run from your project folder: python update_california_projections.py
Optional: python update_california_projections.py --workbook PATH --db PATH

Replaces only california_employment_projections. Does not load the DW.
Percent change is stored in percentage points (for example, 7.99 = 7.99%).
Exits, transfers, and total job openings cover the entire projection period.
All SOC levels are retained; filter soc_level = 4 for detailed occupations.
"""
import argparse
import re
import sqlite3
from pathlib import Path

import pandas as pd

DB_PATH = Path("data/workforce.db")
WORKBOOK_PATH = Path("data/downloads/california/cal$OccProj2024-2034.xlsx")
TABLE_NAME = "california_employment_projections"


def clean_column_name(value):
    value = re.sub(r"\[\d+\]", "", str(value))
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def read_california_projections(workbook_path=WORKBOOK_PATH):
    workbook_path = Path(workbook_path)
    if not workbook_path.is_file():
        raise FileNotFoundError(f"Workbook not found: {workbook_path}")
    with pd.ExcelFile(workbook_path, engine="openpyxl") as excel:
        release_year = None
        for sheet in excel.sheet_names:
            preview = pd.read_excel(excel, sheet_name=sheet, header=None, nrows=30)
            for value in preview.to_numpy().ravel():
                match = re.search(r"Published:\s*.*?\b(20\d{2})\b", str(value), re.I)
                if match:
                    release_year = int(match.group(1))
        for sheet in excel.sheet_names:
            raw = pd.read_excel(excel, sheet_name=sheet, header=None)
            header_row = next((i for i in range(min(30, len(raw)))
                               if {"soc_code", "occupational_title"}.issubset(
                                   {clean_column_name(v) for v in raw.iloc[i]})), None)
            if header_row is None:
                continue
            headers = [clean_column_name(v) for v in raw.iloc[header_row]]
            base_header = next((h for h in headers if h.startswith("base_year_employment_estimate_")), "")
            target_header = next((h for h in headers if h.startswith("projected_year_employment_estimate_")), "")
            base = re.search(r"\b(20\d{2})\b", base_header.replace("_", " "))
            target = re.search(r"\b(20\d{2})\b", target_header.replace("_", " "))
            if not base or not target:
                raise ValueError("Cannot determine projection years from employment headers.")
            base_year, target_year = int(base.group(1)), int(target.group(1))
            if target_year <= base_year:
                raise ValueError("Target year must be after base year.")
            rename = {
                "soc_level": "soc_level", "soc_code": "soc_code",
                "occupational_title": "occupation_title",
                base_header: "employment_base_year", target_header: "employment_target_year",
                f"numeric_change_{base_year}_{target_year}": "employment_numeric_change",
                f"percent_age_change_{base_year}_{target_year}": "employment_percent_change",
                "exits": "exits", "transfers": "transfers",
                "total_job_openings": "total_job_openings",
                "median_hourly_wages": "median_hourly_wage",
                "median_annual_wages": "median_annual_wage",
                "entry_level_education": "typical_education_needed_for_entry",
                "work_experience": "work_experience",
                "on_the_job_training": "on_the_job_training",
            }
            missing = set(rename) - set(headers)
            if missing:
                raise ValueError(f"Missing expected columns in {sheet}: {sorted(missing)}")
            df = raw.iloc[header_row + 1:].copy()
            df.columns = headers
            df = df[list(rename)].rename(columns=rename)
            # Keep only actual occupation records, excluding blank rows/footers.
            df["soc_code"] = df["soc_code"].astype("string").str.strip()
            df = df[df["soc_code"].str.fullmatch(r"\d{2}-\d{4}", na=False)].copy()
            if df.empty:
                raise ValueError("No occupation records found.")
            text_columns = ["soc_code", "occupation_title", "typical_education_needed_for_entry",
                            "work_experience", "on_the_job_training"]
            for column in text_columns:
                df[column] = df[column].astype("string").str.strip().replace({"N/A": pd.NA, "": pd.NA})
            for column in set(df.columns) - set(text_columns):
                df[column] = pd.to_numeric(df[column], errors="raise")
            df["soc_level"] = df["soc_level"].astype("Int64")
            df["employment_percent_change"] *= 100
            for column in ["median_hourly_wage", "median_annual_wage"]:
                df[column] = df[column].mask(df[column] == 0)
            if df["soc_code"].duplicated().any():
                raise ValueError("Duplicate SOC codes found; refusing to replace the table.")
            df["projection_base_year"] = base_year
            df["projection_target_year"] = target_year
            df["release_year"] = release_year
            df["state"] = "California"
            df["geography"] = "Statewide"
            df["source"] = "California EDD Occupational Employment Projections"
            df["source_file"] = workbook_path.name
            return df
    raise ValueError("No sheet with SOC Code and Occupational Title headers found.")


def load_database(df, db_path=DB_PATH):
    db_path = Path(db_path)
    # Avoid accidentally creating an empty database when run from the wrong folder.
    if not db_path.is_file():
        raise FileNotFoundError(f"Existing database not found: {db_path}")
    # Stage first, then atomically replace the destination and its index.
    staging = f"{TABLE_NAME}_staging"
    with sqlite3.connect(db_path) as conn:
        df.to_sql(staging, conn, if_exists="replace", index=False,
                  dtype={"release_year": "INTEGER"})
        with conn:
            conn.execute(f'DROP TABLE IF EXISTS "{TABLE_NAME}"')
            conn.execute(f'ALTER TABLE "{staging}" RENAME TO "{TABLE_NAME}"')
            conn.execute(f'CREATE UNIQUE INDEX idx_california_projections_soc ON "{TABLE_NAME}" (soc_code)')
    print(f"Loaded {len(df):,} rows into {db_path}: {TABLE_NAME}")
    print(f"Projection period: {df.projection_base_year.iloc[0]}–{df.projection_target_year.iloc[0]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workbook", type=Path, default=WORKBOOK_PATH)
    parser.add_argument("--db", type=Path, default=DB_PATH)
    args = parser.parse_args()
    try:
        load_database(read_california_projections(args.workbook), args.db)
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
