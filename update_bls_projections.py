#!/usr/bin/env python3

"""
Load the manually downloaded BLS Employment Projections workbook
and load the Table 1.x worksheets into SQLite.

Run this file from your project folder with:

    python update_bls_projections.py
"""

# ---------------------------------------------------------
# IMPORTS
# ---------------------------------------------------------

# re is used for cleaning text and recognizing codes
import re

# sqlite3 lets Python connect to the SQLite database
import sqlite3

# Path makes file paths easier to work with
from pathlib import Path

# pandas is used for reading and cleaning Excel data
import pandas as pd


# ---------------------------------------------------------
# FILE LOCATIONS
# ---------------------------------------------------------

# Main SQLite database used by the Better Decisions project
DB_PATH = Path("data/workforce.db")

# Location of the manually downloaded BLS workbook
WORKBOOK_PATH = Path("data/downloads/bls_ep/occupation.xlsx")


# ---------------------------------------------------------
# SQLITE TABLE NAMES
# ---------------------------------------------------------

# Each BLS worksheet will be loaded into its own SQLite table.
# Example:
#   "Table 1.2" in Excel
# becomes
#   "bls_ep_1_2_occupational_projections" in SQLite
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



# ---------------------------------------------------------
# SQL HELPER
# ---------------------------------------------------------

def q(name):
    """
    Safely wrap SQLite table and column names in double quotes.

    Example:
        q("my_table")

    returns:
        "my_table"
    """

    return '"' + name.replace('"', '""') + '"'



# ---------------------------------------------------------
# CLEAN EXCEL CELL VALUES
# ---------------------------------------------------------

def cellstr(value):
    """
    Convert an Excel cell into clean text.

    Examples:
        NaN          -> ""
        " Data "     -> "Data"
        "Line\nTwo"  -> "Line Two"
    """

    # Missing pandas values become an empty string.
    if pd.isna(value):
        return ""

    # Convert the value to text and remove line breaks / extra spaces.
    return str(value).replace("\n", " ").replace("\r", " ").strip()


# ---------------------------------------------------------
# IDENTIFY BLS TABLE SHEETS
# ---------------------------------------------------------

def table_number_from_sheet(sheet):
    """
    Determine whether a worksheet is one of the BLS Table 1.x sheets.

    Example:
        "Table 1.2" -> "1.2"

    The Index sheet is ignored.
    """

    sheet = sheet.strip()

    # Skip the workbook's Index sheet.
    if sheet.lower() == "index":
        return None

    # BLS worksheets are normally named "Table 1.1", "Table 1.2", etc.
    if sheet.lower().startswith("table "):

        # Remove the word "Table".
        number = sheet[6:].strip()

        # Only keep table numbers we know how to load.
        if number in TABLE_NAMES:
            return number

    # Returning None tells the script to ignore this worksheet.
    return None


# ---------------------------------------------------------
# PATTERNS USED TO FIND DATA ROWS
# ---------------------------------------------------------

# Example SOC occupation code:
# 15-2051
SOC_RE = re.compile(r"^\d{2}-\d{4}$")

# Some BLS tables use matrix codes such as TE123456.
MATRIX_RE = re.compile(r"^(?:TE)?\d{4,8}$", re.I)

# NAICS industry codes contain between 2 and 6 digits.
NAICS_RE = re.compile(r"^\d{2,6}$")


def looks_like_code(value):
    """
    Check whether a cell looks like a BLS code.

    It can recognize:
      - SOC codes
      - matrix codes
      - NAICS codes
    """

    value = value.strip()

    return bool(
        SOC_RE.match(value)
        or MATRIX_RE.match(value)
        or NAICS_RE.match(value)
    )


def looks_numeric(value):
    """
    Check whether a cell looks like a number.

    It first removes common formatting such as:
        commas
        %
        $
    """

    value = (
        value.strip()
        .replace(",", "")
        .replace("%", "")
        .replace("$", "")
    )

    # These values are not treated as numbers.
    if value in {"", "-", "—", "–", "*"}:
        return False

    try:
        # If Python can convert it to float, it is numeric.
        float(value)
        return True

    except ValueError:
        return False


# ---------------------------------------------------------
# FIND WHERE THE REAL DATA STARTS
# ---------------------------------------------------------

def find_data_start(raw):
    """
    Find the first actual data row in a BLS worksheet.

    BLS worksheets have titles and multi-row headers before the data.

    We look for a row that contains:
      - a recognizable code
      - and a numeric value
    """

    # Check every row in the worksheet.
    for i in range(len(raw)):

        # Convert each cell in the row to clean text.
        values = [cellstr(v) for v in raw.iloc[i].tolist()]

        # Ignore empty cells.
        nonempty = [v for v in values if v]

        # A row with fewer than two values is unlikely to be data.
        if len(nonempty) < 2:
            continue

        # Check whether the row contains a code.
        has_code = any(looks_like_code(v) for v in nonempty)

        # Check whether the row contains a number.
        has_number = any(looks_numeric(v) for v in nonempty)

        # Most real BLS data rows have both.
        if has_code and has_number:
            return i

        # Some tables have more text, so we allow this fallback.
        if has_code and len(nonempty) >= 3:
            return i

    # If no data row was found, something in the workbook changed.
    raise RuntimeError("Could not detect the first BLS data row.")


# ---------------------------------------------------------
# CLEAN COLUMN NAMES
# ---------------------------------------------------------

def normalize_name(value, position):
    """
    Turn an Excel column heading into a SQLite-friendly column name.

    Example:

        "Employment, 2024"

    becomes something like:

        employment_2024
    """

    # Convert to lowercase and remove outside spaces.
    value = value.lower().strip()

    # Replace some symbols with readable words.
    value = (
        value.replace("%", " percent ")
        .replace("$", " dollars ")
        .replace("&", " and ")
    )

    # Replace dash characters with underscores.
    value = re.sub(r"[–—−-]+", "_", value)

    # Replace anything else that is not a letter or number.
    value = re.sub(r"[^a-z0-9]+", "_", value)

    # Remove repeated underscores.
    value = re.sub(r"_+", "_", value).strip("_")

    # If a column has no useful name, create one.
    if not value:
        value = f"column_{position + 1}"

    # SQLite column names should not start with a number.
    if value[0].isdigit():
        value = "c_" + value

    return value


def unique_names(names):
    """
    Make sure column names are unique.

    Example:

        employment
        employment

    becomes:

        employment
        employment_2
    """

    seen = {}
    result = []

    for name in names:

        # Count how many times this name has appeared.
        seen[name] = seen.get(name, 0) + 1

        if seen[name] == 1:
            result.append(name)
        else:
            result.append(f"{name}_{seen[name]}")

    return result


# ---------------------------------------------------------
# BUILD COLUMN HEADERS
# ---------------------------------------------------------

def build_headers(raw, data_start):
    """
    Build useful column names from the rows above the data.

    BLS Excel sheets often use several rows for column headings.

    This function combines those rows into one clean column name.
    """

    # Look at up to four rows immediately above the first data row.
    start = max(0, data_start - 4)

    header_rows = raw.iloc[start:data_start].copy()

    # Keep only rows that contain at least two values.
    # This removes title rows such as "Table 1.2".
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

    # If no useful header rows exist, create generic column names.
    if header_rows.empty:
        return [
            f"column_{i + 1}"
            for i in range(raw.shape[1])
        ]

    # BLS uses merged cells in Excel.
    #
    # Forward filling copies the heading across the merged columns.
    header_rows = header_rows.map(
        lambda x: cellstr(x) if cellstr(x) else pd.NA
    ).ffill(axis=1)

    headers = []

    # Build one name for each column.
    for column in range(raw.shape[1]):

        parts = []

        # Look through each header row.
        for row in range(len(header_rows)):

            value = cellstr(
                header_rows.iloc[row, column]
            )

            if not value:
                continue

            low = value.lower()

            # Ignore general workbook titles.
            if low.startswith("table 1.") or low == "employment projections":
                continue

            # Avoid adding the same heading twice.
            if value not in parts:
                parts.append(value)

        # Combine the different header levels.
        headers.append(" ".join(parts))

    # Clean the column names.
    names = [
        normalize_name(name, i)
        for i, name in enumerate(headers)
    ]

    # Make sure there are no duplicate names.
    return unique_names(names)


# ---------------------------------------------------------
# CLEAN ONE BLS WORKSHEET
# ---------------------------------------------------------

def clean_sheet(raw, number):
    """
    Convert one raw BLS worksheet into a clean pandas DataFrame.
    """

    # Remove completely empty columns.
    raw = raw.dropna(axis=1, how="all")

    # Find the first real data row.
    data_start = find_data_start(raw)

    # Build clean column names.
    columns = build_headers(raw, data_start)

    # Keep only the rows from the first data row downward.
    df = raw.iloc[data_start:].copy()

    # Apply our cleaned column names.
    df.columns = columns[:df.shape[1]]

    # Remove completely empty rows and columns.
    df = (
        df.dropna(axis=0, how="all")
        .dropna(axis=1, how="all")
    )

    # Remove extra spaces from text cells.
    for column in df.columns:

        if df[column].dtype == "object":

            df[column] = df[column].map(
                lambda x: x.strip()
                if isinstance(x, str)
                else x
            )

    # BLS worksheets sometimes contain notes and sources
    # at the bottom of the sheet.
    first_column = (
        df.iloc[:, 0]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # Detect rows beginning with Note, Source, Footnote, etc.
    footer = first_column.str.match(
        r"^(note:|notes:|source:|footnote:)",
        na=False,
    )

    # Remove those footer rows.
    df = df.loc[~footer]

    # Replace empty text with pandas NA and remove empty rows.
    df = (
        df.replace(r"^\s*$", pd.NA, regex=True)
        .dropna(how="all")
        .reset_index(drop=True)
    )

    # Stop if cleaning removed everything.
    if df.empty:
        raise RuntimeError(
            f"BLS Table {number} contained no data."
        )

    return df


# ---------------------------------------------------------
# READ ALL BLS TABLES
# ---------------------------------------------------------

def read_tables():
    """
    Open the workbook and read all expected Table 1.x worksheets.
    """

    # Open the Excel workbook.
    workbook = pd.ExcelFile(
        WORKBOOK_PATH,
        engine="openpyxl",
    )

    # Dictionary that will hold each cleaned DataFrame.
    tables = {}

    print("Reading workbook sheets...")

    # Go through every worksheet in the Excel file.
    for sheet in workbook.sheet_names:

        # Determine whether this is a Table 1.x worksheet.
        number = table_number_from_sheet(sheet)

        # Skip sheets like Index.
        if not number:
            continue

        # Read the worksheet without assuming where the header is.
        #
        # header=None is important because we build the headers ourselves.
        raw = pd.read_excel(
            WORKBOOK_PATH,
            sheet_name=sheet,
            header=None,
            dtype=object,
            engine="openpyxl",
        )

        # Clean the worksheet.
        df = clean_sheet(raw, number)

        # Save it in the dictionary.
        tables[number] = df

        print(
            f"Table {number}: {len(df):,} rows"
        )

    # Check that every table we expect was found.
    missing = [
        number
        for number in TABLE_NAMES
        if number not in tables
    ]

    if missing:
        raise RuntimeError(
            "Missing BLS tables: "
            + ", ".join(missing)
        )

    return tables


# ---------------------------------------------------------
# CREATE SQLITE INDEXES
# ---------------------------------------------------------

def create_indexes(conn, table):
    """
    Create indexes for important occupation or industry code columns.

    Indexes make searches faster later in the Streamlit app.
    """

    # Get all column names from the SQLite table.
    columns = [
        row[1]
        for row in conn.execute(
            f"PRAGMA table_info({q(table)})"
        )
    ]

    # Check each column.
    for column in columns:

        low = column.lower()

        # Index columns that appear to contain important codes.
        if (
            "matrix_code" in low
            or "soc_code" in low
            or "occupation_code" in low
        ):

            # Build a safe index name.
            index_name = re.sub(
                r"[^A-Za-z0-9_]+",
                "_",
                f"idx_{table}_{column}",
            )

            # Create the SQLite index.
            conn.execute(
                f"CREATE INDEX IF NOT EXISTS "
                f"{q(index_name)} "
                f"ON {q(table)} ({q(column)})"
            )


# ---------------------------------------------------------
# LOAD THE DATA INTO SQLITE
# ---------------------------------------------------------

def load_tables(tables):
    """
    Load all cleaned BLS tables into data/workforce.db.

    The data is first loaded into staging tables.

    The old production tables are replaced only after every
    new staging table loads successfully.
    """

    # Create the data folder if needed.
    DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Open the SQLite database.
    with sqlite3.connect(DB_PATH) as conn:

        # Keep track of the staging and final table names.
        staged = []

        try:

            # ---------------------------------------------
            # STEP 1: LOAD STAGING TABLES
            # ---------------------------------------------

            for number, df in tables.items():

                # Final SQLite table name.
                final_table = TABLE_NAMES[number]

                # Temporary table used during loading.
                staging_table = "stg_" + final_table

                # Remove an old staging table if one exists.
                conn.execute(
                    f"DROP TABLE IF EXISTS "
                    f"{q(staging_table)}"
                )

                print(
                    f"Loading Table {number} "
                    f"-> {final_table}"
                )

                # Load pandas DataFrame into SQLite.
                #
                # chunksize=5000 writes 5,000 rows at a time.
                df.to_sql(
                    staging_table,
                    conn,
                    if_exists="replace",
                    index=False,
                    chunksize=5000,
                )

                # Count the number of rows SQLite received.
                actual_rows = conn.execute(
                    f"SELECT COUNT(*) "
                    f"FROM {q(staging_table)}"
                ).fetchone()[0]

                # Make sure the SQLite row count matches pandas.
                if actual_rows != len(df):

                    raise RuntimeError(
                        f"Row validation failed "
                        f"for Table {number}."
                    )

                # Remember the staging table.
                staged.append(
                    (staging_table, final_table)
                )

            # ---------------------------------------------
            # STEP 2: REPLACE OLD TABLES
            # ---------------------------------------------

            # Begin one SQLite transaction.
            conn.execute("BEGIN")

            for staging_table, final_table in staged:

                # Delete the old production table.
                conn.execute(
                    f"DROP TABLE IF EXISTS "
                    f"{q(final_table)}"
                )

                # Rename the new staging table.
                conn.execute(
                    f"ALTER TABLE "
                    f"{q(staging_table)} "
                    f"RENAME TO {q(final_table)}"
                )

                # Create useful indexes.
                create_indexes(
                    conn,
                    final_table,
                )

            # Save all changes.
            conn.commit()

        except Exception:

            # If anything fails, undo the transaction.
            conn.rollback()

            # Remove temporary staging tables.
            for staging_table, _ in staged:

                conn.execute(
                    f"DROP TABLE IF EXISTS "
                    f"{q(staging_table)}"
                )

            conn.commit()

            # Re-raise the error so Python shows what failed.
            raise


# ---------------------------------------------------------
# MAIN PROGRAM
# ---------------------------------------------------------

def main():
    """
    Run the full BLS update process.
    """

    # Step 1:
    # Make sure the manually downloaded workbook exists.
    if not WORKBOOK_PATH.exists():
        print("BLS Employment Projections workbook not found.")
        print()
        print("Download:")
        print("  occupation.xlsx")
        print()
        print("Place it here:")
        print(f"  {WORKBOOK_PATH}")
        return

    print(f"Using workbook: {WORKBOOK_PATH}")

    # Step 2:
    # Read and clean every Table 1.x worksheet.
    tables = read_tables()

    # Step 3:
    # Load all tables into SQLite.
    load_tables(tables)

    # Count how many total rows were loaded.
    total_rows = sum(
        len(df)
        for df in tables.values()
    )

    print()

    print(
        f"BLS Employment Projections "
        f"loaded successfully: "
        f"{len(tables)} tables, "
        f"{total_rows:,} rows "
        f"-> {DB_PATH}"
    )


# ---------------------------------------------------------
# START THE SCRIPT
# ---------------------------------------------------------

# This means main() runs only when you execute:
#
#     python update_bls_projections.py
#
# It will not automatically run if another Python file imports it.
if __name__ == "__main__":
    main()
