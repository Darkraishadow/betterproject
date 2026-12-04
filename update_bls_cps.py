import sqlite3
from pathlib import Path
import pandas as pd


DB_PATH = Path("data/workforce.db")
WORKBOOK_PATH = Path("data/downloads/bls_cps/cpsaat11b.xlsx")
TABLE_NAME = "bls_cps_11b_occupation_age"

def clean_text(value):
    if pd.isna(value):
        return ""
    return (
        str(value)
        .replace("\n", " ")
        .replace("\r", " ")
        .strip()
    )


def find_data_start(raw):
    for row_number in range(len(raw)):
        first_value = clean_text(raw.iloc[row_number, 0]).lower()

        if first_value == "total employed":
            return row_number

def find_table_sheet():
    workbook = pd.ExcelFile(WORKBOOK_PATH,engine="openpyxl")

    for sheet_name in workbook.sheet_names:
        raw = pd.read_excel(
            WORKBOOK_PATH,
            sheet_name=sheet_name,
            header=None,
            dtype=object,
            engine="openpyxl"
        )
        try:
            find_data_start(raw)
            return sheet_name, raw
        except RuntimeError:
            continue

def read_cps_table():
    sheet_name, raw = find_table_sheet()
    data_start = find_data_start(raw)

    df = raw.iloc[data_start:].copy()
    df = df.dropna(how="all")
    df = df.dropna(axis=1, how="all")
    if df.shape[1] < 10:
        raise RuntimeError(
            f"Expected at least 10 columns in CPS Table 11b, "
            f"but found {df.shape[1]}."
        )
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
    df["occupation"] = (df["occupation"].map(clean_text))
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

    df["year"] = "2025"
    df["table_number"] = "11b"
    df["source"] = "BLS Current Population Survey"

    df = df.reset_index(drop=True)

    if df.empty:
        raise RuntimeError(
            "CPS Table 11b contained no usable rows."
        )

    return df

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

def main():
    df = read_cps_table()
    load_database(df)

if __name__ == "__main__":
    main()
