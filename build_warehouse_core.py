#!/usr/bin/env python3
"""
Build a simple Better Decisions data warehouse.

This first version focuses on the core capstone requirements:
1. Occupations
2. Geography
3. BLS OEWS
4. BLS Employment Projections
5. CPS Workforce Aging
6. CIP-to-SOC mappings
7. IPEDS bachelor's completions and institutions

It DOES NOT delete or modify the raw/source tables.

Run:
    python build_warehouse_simple.py
"""

import sqlite3
from pathlib import Path
import pandas as pd


# ---------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------

DB_PATH = Path("data/workforce.db")

# The four occupations used by the first warehouse version.
TARGETS = {
    "15-1252": {
        "title": "Software Developers",
        "onet": "15-1252.00",
        "cps_title": "Software developers",
    },
    "29-1141": {
        "title": "Registered Nurses",
        "onet": "29-1141.00",
        "cps_title": "Registered nurses",
    },
    "13-2011": {
        "title": "Accountants and Auditors",
        "onet": "13-2011.00",
        "cps_title": "Accountants and auditors",
    },
    "17-2051": {
        "title": "Civil Engineers",
        "onet": "17-2051.00",
        "cps_title": "Civil engineers",
    },
}


# ---------------------------------------------------------
# SMALL HELPERS
# ---------------------------------------------------------

def to_number(value):
    """Convert a value to a number; invalid values become NULL."""
    return pd.to_numeric(value, errors="coerce")


def score_category(score):
    """Convert a 0-100 aging score into the required category."""
    if pd.isna(score):
        return None
    if score < 25:
        return "Low"
    if score < 50:
        return "Moderate"
    if score < 75:
        return "High"
    return "Very High"


# ---------------------------------------------------------
# CREATE WAREHOUSE TABLES
# ---------------------------------------------------------

def create_tables(conn):
    """
    Rebuild ONLY the warehouse tables.
    Raw tables such as bls_oews_area and ipeds_completions stay untouched.
    """

    warehouse_tables = [
        "fact_ipeds_completions",
        "bridge_cip_soc",
        "fact_aging_exposure",
        "fact_employment_projections",
        "fact_oews",
        "dim_institution",
        "dim_cip_program",
        "dim_geography",
        "dim_occupation",
    ]

    for table in warehouse_tables:
        conn.execute(f"DROP TABLE IF EXISTS {table}")

    conn.executescript("""
        CREATE TABLE dim_occupation (
            occupation_key INTEGER PRIMARY KEY,
            soc_code TEXT UNIQUE,
            onet_soc_code TEXT,
            occupation_title TEXT
        );

        CREATE TABLE dim_geography (
            geography_key INTEGER PRIMARY KEY,
            area_code TEXT UNIQUE,
            area_title TEXT,
            area_type TEXT,
            prim_state TEXT
        );

        CREATE TABLE fact_oews (
            occupation_key INTEGER,
            geography_key INTEGER,
            total_employment REAL,
            jobs_per_1000 REAL,
            location_quotient REAL,
            annual_mean REAL,
            annual_median REAL,
            annual_pct25 REAL,
            annual_pct75 REAL,
            annual_pct90 REAL,
            year INTEGER
        );

        CREATE TABLE fact_employment_projections (
            occupation_key INTEGER,
            employment_2025 REAL,
            employment_2035 REAL,
            employment_change_percent REAL,
            annual_openings REAL,
            median_annual_wage REAL,
            typical_education TEXT
        );

        CREATE TABLE fact_aging_exposure (
            occupation_key INTEGER,
            total_employed_thousands REAL,
            pct_55_plus REAL,
            pct_65_plus REAL,
            median_age REAL,
            aging_score REAL,
            aging_category TEXT,
            year INTEGER
        );

        CREATE TABLE dim_cip_program (
            cip_key INTEGER PRIMARY KEY,
            cip_code TEXT UNIQUE,
            cip_title TEXT
        );

        CREATE TABLE dim_institution (
            institution_key INTEGER PRIMARY KEY,
            unitid TEXT UNIQUE,
            institution_name TEXT,
            city TEXT,
            state_abbr TEXT,
            cbsa_code TEXT
        );

        CREATE TABLE bridge_cip_soc (
            occupation_key INTEGER,
            cip_key INTEGER,
            PRIMARY KEY (occupation_key, cip_key)
        );

        CREATE TABLE fact_ipeds_completions (
            institution_key INTEGER,
            cip_key INTEGER,
            completions_total REAL,
            year INTEGER,
            academic_period TEXT
        );
    """)


# ---------------------------------------------------------
# DIMENSION: OCCUPATION
# ---------------------------------------------------------

def load_occupations(conn):
    """Load the four target occupations."""

    rows = []

    for soc, info in TARGETS.items():
        rows.append(
            (
                soc,
                info["onet"],
                info["title"],
            )
        )

    conn.executemany("""
        INSERT INTO dim_occupation
            (soc_code, onet_soc_code, occupation_title)
        VALUES (?, ?, ?)
    """, rows)


# ---------------------------------------------------------
# DIMENSION: GEOGRAPHY
# ---------------------------------------------------------

def load_geography(conn):
    """Load the metro/local areas available in BLS OEWS."""

    conn.execute("""
        INSERT INTO dim_geography
            (area_code, area_title, area_type, prim_state)

        SELECT DISTINCT
            AREA,
            AREA_TITLE,
            AREA_TYPE,
            PRIM_STATE

        FROM bls_oews_area

        WHERE AREA IS NOT NULL
    """)


# ---------------------------------------------------------
# FACT: OEWS
# ---------------------------------------------------------

def load_oews(conn):
    """
    Load local OEWS employment and compensation
    for the four target occupations.
    """

    conn.execute("""
        INSERT INTO fact_oews (
            occupation_key,
            geography_key,
            total_employment,
            jobs_per_1000,
            location_quotient,
            annual_mean,
            annual_median,
            annual_pct25,
            annual_pct75,
            annual_pct90,
            year
        )

        SELECT
            o.occupation_key,
            g.geography_key,
            CAST(s.TOT_EMP AS REAL),
            CAST(s.JOBS_1000 AS REAL),
            CAST(s.LOC_QUOTIENT AS REAL),
            CAST(s.A_MEAN AS REAL),
            CAST(s.A_MEDIAN AS REAL),
            CAST(s.A_PCT25 AS REAL),
            CAST(s.A_PCT75 AS REAL),
            CAST(s.A_PCT90 AS REAL),
            CAST(s.year AS INTEGER)

        FROM bls_oews_area s

        JOIN dim_occupation o
            ON s.OCC_CODE = o.soc_code

        JOIN dim_geography g
            ON s.AREA = g.area_code
    """)


# ---------------------------------------------------------
# FACT: EMPLOYMENT PROJECTIONS
# ---------------------------------------------------------

def load_projections(conn):
    """Load BLS 2025-2035 projections for the four occupations."""

    conn.execute("""
        INSERT INTO fact_employment_projections (
            occupation_key,
            employment_2025,
            employment_2035,
            employment_change_percent,
            annual_openings,
            median_annual_wage,
            typical_education
        )

        SELECT
            o.occupation_key,
            CAST(p.employment_2025 AS REAL),
            CAST(p.employment_2035 AS REAL),
            CAST(p.employment_change_percent_2025_35 AS REAL),
            CAST(p.occupational_openings_2025_35_annual_average AS REAL),
            CAST(p.median_annual_wage_dollars_2025 AS REAL),
            p.typical_education_needed_for_entry

        FROM bls_ep_1_2_occupational_projections p

        JOIN dim_occupation o
            ON p.c_2025_national_employment_matrix_code = o.soc_code
    """)


# ---------------------------------------------------------
# FACT: WORKFORCE AGING
# ---------------------------------------------------------

def load_aging(conn):
    """
    Calculate aging percentiles using ALL CPS occupations,
    then store only the four target occupations.
    """

    cps = pd.read_sql_query(
        "SELECT * FROM bls_cps_11b_occupation_age",
        conn,
    )

    numeric_columns = [
        "total_employed_thousands",
        "age_55_64_thousands",
        "age_65_plus_thousands",
        "median_age",
    ]

    for column in numeric_columns:
        cps[column] = pd.to_numeric(
            cps[column],
            errors="coerce",
        )

    cps["pct_55_plus"] = (
        (
            cps["age_55_64_thousands"]
            + cps["age_65_plus_thousands"]
        )
        / cps["total_employed_thousands"]
        * 100
    )

    cps["pct_65_plus"] = (
        cps["age_65_plus_thousands"]
        / cps["total_employed_thousands"]
        * 100
    )

    # Rank against the full CPS occupation universe.
    cps["age55_rank"] = (
        cps["pct_55_plus"].rank(pct=True) * 100
    )

    cps["age65_rank"] = (
        cps["pct_65_plus"].rank(pct=True) * 100
    )

    cps["median_age_rank"] = (
        cps["median_age"].rank(pct=True) * 100
    )

    cps["aging_score"] = (
        0.60 * cps["age55_rank"]
        + 0.25 * cps["age65_rank"]
        + 0.15 * cps["median_age_rank"]
    )

    cps["aging_category"] = cps[
        "aging_score"
    ].apply(score_category)

    occupation_keys = dict(
        conn.execute("""
            SELECT soc_code, occupation_key
            FROM dim_occupation
        """).fetchall()
    )

    rows = []

    for soc, info in TARGETS.items():

        match = cps[
            cps["occupation"]
            .astype(str)
            .str.strip()
            .str.casefold()
            == info["cps_title"].casefold()
        ]

        if match.empty:
            print(
                f"WARNING: CPS match not found for {soc} "
                f"{info['title']}"
            )
            continue

        row = match.iloc[0]

        rows.append(
            (
                occupation_keys[soc],
                row["total_employed_thousands"],
                row["pct_55_plus"],
                row["pct_65_plus"],
                row["median_age"],
                row["aging_score"],
                row["aging_category"],
                row["year"],
            )
        )

    conn.executemany("""
        INSERT INTO fact_aging_exposure (
            occupation_key,
            total_employed_thousands,
            pct_55_plus,
            pct_65_plus,
            median_age,
            aging_score,
            aging_category,
            year
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, rows)


# ---------------------------------------------------------
# CIP / SOC CROSSWALK
# ---------------------------------------------------------

def load_cip_programs(conn):
    """Load CIP programs mapped to the four target SOC codes."""

    conn.execute("""
        INSERT OR IGNORE INTO dim_cip_program (
            cip_code,
            cip_title
        )

        SELECT DISTINCT
            c.cip_code,
            c.cip_title

        FROM cip_soc_crosswalk c

        JOIN dim_occupation o
            ON c.soc_code = o.soc_code
    """)

    conn.execute("""
        INSERT OR IGNORE INTO bridge_cip_soc (
            occupation_key,
            cip_key
        )

        SELECT
            o.occupation_key,
            c.cip_key

        FROM cip_soc_crosswalk x

        JOIN dim_occupation o
            ON x.soc_code = o.soc_code

        JOIN dim_cip_program c
            ON x.cip_code = c.cip_code
    """)


# ---------------------------------------------------------
# IPEDS INSTITUTIONS + COMPLETIONS
# ---------------------------------------------------------

def load_ipeds(conn):
    """
    Load institutions and bachelor's, first-major completions
    for CIP programs connected to the four target occupations.
    """

    conn.execute("""
        INSERT OR IGNORE INTO dim_institution (
            unitid,
            institution_name,
            city,
            state_abbr,
            cbsa_code
        )

        SELECT DISTINCT
            i.unitid,
            i.institution_name,
            i.city,
            i.state_abbr,
            i.cbsa_code

        FROM ipeds_institutions i

        JOIN ipeds_completions c
            ON i.unitid = c.unitid

        JOIN dim_cip_program p
            ON c.cip_code = p.cip_code

        WHERE c.award_level = '5'
          AND c.major_number = '1'
    """)

    conn.execute("""
        INSERT INTO fact_ipeds_completions (
            institution_key,
            cip_key,
            completions_total,
            year,
            academic_period
        )

        SELECT
            i.institution_key,
            p.cip_key,
            SUM(CAST(c.completions_total AS REAL)),
            CAST(c.year AS INTEGER),
            c.academic_period

        FROM ipeds_completions c

        JOIN dim_institution i
            ON c.unitid = i.unitid

        JOIN dim_cip_program p
            ON c.cip_code = p.cip_code

        WHERE c.award_level = '5'
          AND c.major_number = '1'

        GROUP BY
            i.institution_key,
            p.cip_key,
            c.year,
            c.academic_period
    """)


# ---------------------------------------------------------
# SHOW RESULTS
# ---------------------------------------------------------

def print_counts(conn):

    tables = [
        "dim_occupation",
        "dim_geography",
        "fact_oews",
        "fact_employment_projections",
        "fact_aging_exposure",
        "dim_cip_program",
        "bridge_cip_soc",
        "dim_institution",
        "fact_ipeds_completions",
    ]

    print()
    print("=" * 55)
    print("WAREHOUSE COUNTS")
    print("=" * 55)

    for table in tables:
        count = conn.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()[0]

        print(f"{table:35} {count:,}")


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    if not DB_PATH.exists():
        raise SystemExit(
            f"Database not found: {DB_PATH}"
        )

    print(
        f"Building Better Decisions warehouse in {DB_PATH}"
    )

    with sqlite3.connect(DB_PATH) as conn:

        print("1. Creating warehouse tables...")
        create_tables(conn)

        print("2. Loading occupations...")
        load_occupations(conn)

        print("3. Loading geography...")
        load_geography(conn)

        print("4. Loading OEWS...")
        load_oews(conn)

        print("5. Loading employment projections...")
        load_projections(conn)

        print("6. Calculating workforce aging...")
        load_aging(conn)

        print("7. Loading CIP-SOC mappings...")
        load_cip_programs(conn)

        print("8. Loading IPEDS institutions/completions...")
        load_ipeds(conn)

        conn.commit()

        print_counts(conn)

    print()
    print("Warehouse build complete.")
    print("Raw/source tables were not changed.")


if __name__ == "__main__":
    main()
