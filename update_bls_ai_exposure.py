import re
import sqlite3
from pathlib import Path
import pandas as pd

DB_PATH = Path("data/workforce.db")
WORKBOOK_PATH = Path("data/downloads/bls_ai_exposure/ai-exposure-categories.xlsx")
TABLE_NAME = "bls_ai_exposure"

# Clean column names
def clean_column_name(value):
    value = str(value).strip().lower()
    value = value.replace("%", "pct")
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_")

def find_header_row(raw):
    for row_number in range(min(30, len(raw))):
        row_text = " ".join(
            str(value).lower()
            for value in raw.iloc[row_number]
            if pd.notna(value)
        )
        if ("occupation" in row_text and "ai" in row_text and "exposure" in row_text):
            return row_number

def read_ai_exposure():
    excel = pd.ExcelFile(WORKBOOK_PATH,engine="openpyxl")

    for sheet_name in excel.sheet_names:
        raw = pd.read_excel(
            WORKBOOK_PATH,
            sheet_name=sheet_name,
            header=None,
            engine="openpyxl"
        )
        try:
            header_row = find_header_row(raw)
        except RuntimeError:
            continue

        df = pd.read_excel(
            WORKBOOK_PATH,
            sheet_name=sheet_name,
            header=header_row,
            engine="openpyxl"
        )

        # Remove completely empty rows and columns
        df = df.dropna(how="all")
        df = df.dropna(axis=1, how="all")

        # Clean column names
        df.columns = [
            clean_column_name(column)
            for column in df.columns
        ]

        # Remove notes and footers
        first_column = df.columns[0]

        first_column_text = (
            df[first_column]
            .astype("string")
            .str.strip()
            .str.lower()
        )

        df = df[
            ~first_column_text.str.startswith(
                ("note", "source", "footnote"),
                na=False
            )
        ].copy()

        # Remove extra spaces from text values
        for column in df.columns:
            if (
                pd.api.types.is_object_dtype(df[column])
                or pd.api.types.is_string_dtype(df[column])
            ):
                df[column] = (
                    df[column]
                    .astype("string")
                    .str.strip()
                )

        # Add metadata
        df["projection_base_year"] = 2025
        df["projection_target_year"] = 2035
        df["release_year"] = 2026
        df["source"] = "BLS AI Exposure Categories"

        return df

def find_soc_column(df):
    possible_columns = [
        "occupation_code",
        "soc_code",
        "2024_national_employment_matrix_code",
        "national_employment_matrix_code",
    ]

    for column in possible_columns:
        if column in df.columns:
            return column

    return None

def load_database(df):
    with sqlite3.connect(DB_PATH) as conn:
        df.to_sql(
            TABLE_NAME,
            conn,
            if_exists="replace",
            index=False
        )

        soc_column = find_soc_column(df)

        if soc_column:
            conn.execute(
                f"""
                CREATE INDEX IF NOT EXISTS idx_bls_ai_exposure_soc
                ON {TABLE_NAME} ("{soc_column}")
                """
            )

            print(f"SOC index created on: {soc_column}")

        conn.commit()

def main():
    df = read_ai_exposure()
    load_database(df)

if __name__ == "__main__":
    main()
