#!/usr/bin/env python3
import argparse
import logging
import sqlite3
from pathlib import Path

import pandas as pd

LOG = logging.getLogger("bls_oews")

KEEP = [
    "AREA","AREA_TITLE","AREA_TYPE","PRIM_STATE","OCC_CODE","OCC_TITLE","O_GROUP",
    "TOT_EMP","EMP_PRSE","JOBS_1000","LOC_QUOTIENT","PCT_TOTAL","PCT_RPT",
    "H_MEAN","A_MEAN","MEAN_PRSE","H_PCT10","H_PCT25","H_MEDIAN","H_PCT75","H_PCT90",
    "A_PCT10","A_PCT25","A_MEDIAN","A_PCT75","A_PCT90","ANNUAL","HOURLY"
]
NUMERIC = [
    "TOT_EMP","EMP_PRSE","JOBS_1000","LOC_QUOTIENT","PCT_TOTAL","PCT_RPT",
    "H_MEAN","A_MEAN","MEAN_PRSE","H_PCT10","H_PCT25","H_MEDIAN","H_PCT75","H_PCT90",
    "A_PCT10","A_PCT25","A_MEDIAN","A_PCT75","A_PCT90"
]

def clean(df):
    df = df[KEEP].copy()
    for c in ["AREA","AREA_TYPE","PRIM_STATE","OCC_CODE","OCC_TITLE","O_GROUP","ANNUAL","HOURLY"]:
        df[c] = df[c].astype("string").str.strip()
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c].replace({"*": None, "#": None, "**": None}), errors="coerce")
    df["year"] = 2025
    df["release"] = "May 2025"
    df["source"] = "BLS OEWS"
    return df

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--db", default="data/workforce.db")
    ap.add_argument("--workbook", default="data/downloads/oews/all_data_M_2025.xlsx")
    a=ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    wb=Path(a.workbook)
    if not wb.exists():
        raise SystemExit(f"Workbook not found: {wb}")

    LOG.info("Reading %s", wb)
    df=pd.read_excel(wb, sheet_name="All May 2025 data", dtype=str)
    LOG.info("Workbook rows: %s", f"{len(df):,}")

    missing=set(KEEP)-set(df.columns)
    if missing:
        raise RuntimeError(f"Missing OEWS columns: {sorted(missing)}")
    df=clean(df)

    # Cross-industry only. This avoids duplicating occupation estimates by industry.
    df=df[df["O_GROUP"].isin(["total","major","minor","broad","detailed"])].copy()

    national=df[df["AREA_TYPE"]=="1"].copy()
    state=df[df["AREA_TYPE"]=="2"].copy()
    area=df[df["AREA_TYPE"].isin(["4","6"])].copy()

    conn=sqlite3.connect(a.db)
    try:
        conn.execute("DROP TABLE IF EXISTS bls_oews_national")
        conn.execute("DROP TABLE IF EXISTS bls_oews_state")
        conn.execute("DROP TABLE IF EXISTS bls_oews_area")
        national.to_sql("bls_oews_national",conn,index=False)
        state.to_sql("bls_oews_state",conn,index=False)
        area.to_sql("bls_oews_area",conn,index=False)

        conn.executescript("""
        CREATE INDEX IF NOT EXISTS idx_oews_nat_soc ON bls_oews_national(OCC_CODE);
        CREATE INDEX IF NOT EXISTS idx_oews_state_soc ON bls_oews_state(OCC_CODE, PRIM_STATE);
        CREATE INDEX IF NOT EXISTS idx_oews_area_soc ON bls_oews_area(OCC_CODE, AREA);
        CREATE TABLE IF NOT EXISTS bls_oews_etl_releases(
          release TEXT, source_file TEXT, national_rows INTEGER,
          state_rows INTEGER, area_rows INTEGER, status TEXT,
          loaded_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        """)
        conn.execute("""INSERT INTO bls_oews_etl_releases
          (release,source_file,national_rows,state_rows,area_rows,status)
          VALUES (?,?,?,?,?,?)""",
          ("May 2025",wb.name,len(national),len(state),len(area),"success"))
        conn.commit()
    finally:
        conn.close()

    LOG.info("SUCCESS | national=%s | state=%s | area=%s",
             f"{len(national):,}",f"{len(state):,}",f"{len(area):,}")

if __name__=="__main__":
    main()
