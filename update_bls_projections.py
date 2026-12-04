
import re
import sqlite3
from pathlib import Path
import pandas as pd

DB_PATH = Path("data/workforce.db")
WORKBOOK_PATH = Path("data/downloads/bls_ep/occupation.xlsx")

TABLE_NAMES = {
    "1.1": "bls_ep_1_1_major_occupational_groups",
    "1.2": "bls_ep_1_2_occupational_projections",
    "1.3": "bls_ep_1_3_fastest_growing",
    "1.4": "bls_ep_1_4_most_job_growth",
    "1.5": "bls_ep_1_5_fastest_declining",
    "1.6": "bls_ep_1_6_largest_job_declines",
    "1.8": "bls_ep_1_8_matrix_by_occupation",
    "1.9": "bls_ep_1_9_matrix_by_industry",
    "1.10": "bls_ep_1_10_separations_openings",
    "1.11": "bls_ep_1_11_stem",
    "1.12": "bls_ep_1_12_utilization_factors",
}

def q(name):
    return '"' + name.replace('"', '""') + '"'


def cellstr(value):
    if pd.isna(value):
        return ""

    # Convert the value to text and remove line breaks / extra spaces.
    return str(value).replace("\n", " ").replace("\r", " ").strip()


def table_number_from_sheet(sheet):
    sheet = sheet.strip()

    if sheet.lower() == "index":
        return None

    if sheet.lower().startswith("table "):
        number = sheet[6:].strip()
        if number in TABLE_NAMES:
            return number

    return None

SOC_RE = re.compile(r"^\d{2}-\d{4}$")
MATRIX_RE = re.compile(r"^(?:TE)?\d{4,8}$", re.I)
NAICS_RE = re.compile(r"^\d{2,6}$")

def looks_like_code(value):
    value = value.strip()

    return bool( SOC_RE.match(value) or MATRIX_RE.match(value) or NAICS_RE.match(value))


def looks_numeric(value):
    value = (
        value.strip()
        .replace(",", "")
        .replace("%", "")
        .replace("$", "")
    )

    if value in {"", "-", "—", "–", "*"}:
        return False

    try:
        float(value)
        return True

    except ValueError:
        return False

def find_data_start(raw):
    for i in range(len(raw)):
        values = [cellstr(v) for v in raw.iloc[i].tolist()]
        nonempty = [v for v in values if v]
        
        if len(nonempty) < 2:
            continue
        
        has_code = any(looks_like_code(v) for v in nonempty)
        has_number = any(looks_numeric(v) for v in nonempty)

        if has_code and has_number:
            return i

        if has_code and len(nonempty) >= 3:
            return i

    raise RuntimeError("Could not detect the first BLS data row.")

def normalize_name(value, position):

    value = value.lower().strip()
    value = (
        value.replace("%", " percent ")
        .replace("$", " dollars ")
        .replace("&", " and ")
    )

    value = re.sub(r"[–—−-]+", "_", value)
    value = re.sub(r"[^a-z0-9]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")

    if not value:
        value = f"column_{position + 1}"

    if value[0].isdigit():
        value = "c_" + value

    return value


def unique_names(names):
    seen = {}
    result = []

    for name in names:
        seen[name] = seen.get(name, 0) + 1

        if seen[name] == 1:
            result.append(name)
        else:
            result.append(f"{name}_{seen[name]}")

    return result

def build_headers(raw, data_start):
    start = max(0, data_start - 4)
    header_rows = raw.iloc[start:data_start].copy()
    keep = []

    for index in header_rows.index:
        values = [
            cellstr(v)
            for v in header_rows.loc[index].tolist()
        ]

        if sum(bool(v) for v in values) >= 2:
            keep.append(index)

    if keep:
        header_rows = header_rows.loc[keep]

    if header_rows.empty:
        return [
            f"column_{i + 1}"
            for i in range(raw.shape[1])
        ]

    header_rows = header_rows.map(
        lambda x: cellstr(x) if cellstr(x) else pd.NA
    ).ffill(axis=1)

    headers = []

    for column in range(raw.shape[1]):
        parts = []
        for row in range(len(header_rows)):
            value = cellstr(
                header_rows.iloc[row, column]
            )

            if not value:
                continue
            low = value.lower()
            if low.startswith("table 1.") or low == "employment projections":
                continue

            if value not in parts:
                parts.append(value)

        headers.append(" ".join(parts))

    names = [
        normalize_name(name, i)
        for i, name in enumerate(headers)
    ]
    return unique_names(names)

def clean_sheet(raw, number):
    raw = raw.dropna(axis=1, how="all")
    data_start = find_data_start(raw)
    columns = build_headers(raw, data_start)
    df = raw.iloc[data_start:].copy()
    df.columns = columns[:df.shape[1]]

    df = (
        df.dropna(axis=0, how="all")
        .dropna(axis=1, how="all")
    )
    for column in df.columns:

        if df[column].dtype == "object":

            df[column] = df[column].map(
                lambda x: x.strip()
                if isinstance(x, str)
                else x
            )

    first_column = (
        df.iloc[:, 0]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )


    footer = first_column.str.match(
        r"^(note:|notes:|source:|footnote:)",
        na=False,
    )

    df = df.loc[~footer]
    df = (
        df.replace(r"^\s*$", pd.NA, regex=True)
        .dropna(how="all")
        .reset_index(drop=True)
    )

    if df.empty:
        raise RuntimeError(
            f"BLS Table {number} contained no data."
        )

    return df

def read_tables():
    workbook = pd.ExcelFile(
        WORKBOOK_PATH,
        engine="openpyxl",
    )
    tables = {}

    for sheet in workbook.sheet_names:
        number = table_number_from_sheet(sheet)

        if not number:
            continue

        raw = pd.read_excel(
            WORKBOOK_PATH,
            sheet_name=sheet,
            header=None,
            dtype=object,
            engine="openpyxl",
        )
        df = clean_sheet(raw, number)
        tables[number] = df

    return tables

def create_indexes(conn, table):
    columns = [
        row[1]
        for row in conn.execute(
            f"PRAGMA table_info({q(table)})"
        )
    ]

    for column in columns:
        low = column.lower()
        if (
            "matrix_code" in low
            or "soc_code" in low
            or "occupation_code" in low
        ):
            index_name = re.sub(
                r"[^A-Za-z0-9_]+",
                "_",
                f"idx_{table}_{column}",
            )
            conn.execute(
                f"CREATE INDEX IF NOT EXISTS "
                f"{q(index_name)} "
                f"ON {q(table)} ({q(column)})"
            )


def load_tables(tables):
    DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    with sqlite3.connect(DB_PATH) as conn:
        staged = []
        try:
            for number, df in tables.items():
                final_table = TABLE_NAMES[number]
                staging_table = "stg_" + final_table

                conn.execute(
                    f"DROP TABLE IF EXISTS "
                    f"{q(staging_table)}"
                )

                df.to_sql(
                    staging_table,
                    conn,
                    if_exists="replace",
                    index=False,
                    chunksize=5000,
                )

                actual_rows = conn.execute(
                    f"SELECT COUNT(*) "
                    f"FROM {q(staging_table)}"
                ).fetchone()[0]

                if actual_rows != len(df):

                    raise RuntimeError(
                        f"Row validation failed "
                        f"for Table {number}."
                    )

                staged.append(
                    (staging_table, final_table)
                )

            conn.execute("BEGIN")

            for staging_table, final_table in staged:
                conn.execute(
                    f"DROP TABLE IF EXISTS "
                    f"{q(final_table)}"
                )
                conn.execute(
                    f"ALTER TABLE "
                    f"{q(staging_table)} "
                    f"RENAME TO {q(final_table)}"
                )
                create_indexes(
                    conn,
                    final_table,
                )
            conn.commit()

        except Exception:
            conn.rollback()
            for staging_table, _ in staged:
                conn.execute(
                    f"DROP TABLE IF EXISTS "
                    f"{q(staging_table)}"
                )
            conn.commit()
            raise

def main():
    tables = read_tables()
    load_tables(tables)
    total_rows = sum(
        len(df)
        for df in tables.values()
    )

if __name__ == "__main__":
    main()
