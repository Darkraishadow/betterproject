#!/usr/bin/env python3
"""
ACS 2024 1-Year PUMS -> compact SQLite occupation aggregates.

Examples:
  python update_acs_pums_fixed.py --db data/workforce.db --year 2024 --states FL --force
  python update_acs_pums_fixed.py --db data/workforce.db --year 2024 --states ALL --force
"""

import argparse
import logging
import re
import sqlite3
import zipfile
from pathlib import Path

import pandas as pd
import requests

LOG = logging.getLogger("acs_pums")

STATE_ABBR_TO_FIPS = {
    "AL":"01","AK":"02","AZ":"04","AR":"05","CA":"06","CO":"08","CT":"09","DE":"10",
    "DC":"11","FL":"12","GA":"13","HI":"15","ID":"16","IL":"17","IN":"18","IA":"19",
    "KS":"20","KY":"21","LA":"22","ME":"23","MD":"24","MA":"25","MI":"26","MN":"27",
    "MS":"28","MO":"29","MT":"30","NE":"31","NV":"32","NH":"33","NJ":"34","NM":"35",
    "NY":"36","NC":"37","ND":"38","OH":"39","OK":"40","OR":"41","PA":"42","RI":"44",
    "SC":"45","SD":"46","TN":"47","TX":"48","UT":"49","VT":"50","VA":"51","WA":"53",
    "WV":"54","WI":"55","WY":"56",
}

STATE_NAMES = {
    "AL":"Alabama","AK":"Alaska","AZ":"Arizona","AR":"Arkansas","CA":"California",
    "CO":"Colorado","CT":"Connecticut","DE":"Delaware","DC":"District of Columbia",
    "FL":"Florida","GA":"Georgia","HI":"Hawaii","ID":"Idaho","IL":"Illinois",
    "IN":"Indiana","IA":"Iowa","KS":"Kansas","KY":"Kentucky","LA":"Louisiana",
    "ME":"Maine","MD":"Maryland","MA":"Massachusetts","MI":"Michigan","MN":"Minnesota",
    "MS":"Mississippi","MO":"Missouri","MT":"Montana","NE":"Nebraska","NV":"Nevada",
    "NH":"New Hampshire","NJ":"New Jersey","NM":"New Mexico","NY":"New York",
    "NC":"North Carolina","ND":"North Dakota","OH":"Ohio","OK":"Oklahoma","OR":"Oregon",
    "PA":"Pennsylvania","RI":"Rhode Island","SC":"South Carolina","SD":"South Dakota",
    "TN":"Tennessee","TX":"Texas","UT":"Utah","VT":"Vermont","VA":"Virginia",
    "WA":"Washington","WV":"West Virginia","WI":"Wisconsin","WY":"Wyoming",
}

USECOLS = ["ST","OCCP","SOCP","AGEP","SEX","SCHL","ESR","WKHP","WAGP","ADJINC","PWGTP"]
REQUIRED = {"OCCP","SOCP","AGEP","SEX","SCHL","ESR","WKHP","WAGP","ADJINC","PWGTP"}

def args():
    p=argparse.ArgumentParser()
    p.add_argument("--db", default="data/workforce.db")
    p.add_argument("--year", type=int, default=2024)
    p.add_argument("--states", default="FL")
    p.add_argument("--download-dir", default="data/downloads/acs_pums")
    p.add_argument("--chunk-size", type=int, default=100000)
    p.add_argument("--force-download", action="store_true")
    p.add_argument("--force", action="store_true")
    return p.parse_args()

def parse_states(v):
    if v.upper()=="ALL":
        return list(STATE_ABBR_TO_FIPS)
    x=[s.strip().upper() for s in v.split(",") if s.strip()]
    bad=[s for s in x if s not in STATE_ABBR_TO_FIPS]
    if bad: raise ValueError("Unknown state(s): "+",".join(bad))
    return x

def url_for(year, abbr):
    return f"https://www2.census.gov/programs-surveys/acs/data/pums/{year}/1-Year/csv_p{abbr.lower()}.zip"

def get_zip(year, abbr, root, force=False):
    root.mkdir(parents=True, exist_ok=True)
    dst=root/f"csv_p{abbr.lower()}.zip"
    if dst.exists() and dst.stat().st_size and not force:
        LOG.info("Using existing %s", dst)
        return dst
    tmp=dst.with_suffix(".zip.part")
    with requests.get(url_for(year,abbr), stream=True, timeout=(30,300)) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for b in r.iter_content(1024*1024):
                if b: f.write(b)
    tmp.replace(dst)
    LOG.info("Saved %s (%.1f MB)", dst, dst.stat().st_size/1024/1024)
    return dst

def norm_soc(v):
    if pd.isna(v): return None
    s=re.sub(r"[^0-9XY]","",str(v).upper())
    return f"{s[:2]}-{s[2:]}" if len(s)==6 else None

def exact_soc(v):
    if pd.isna(v): return 0
    return int(bool(re.fullmatch(r"\d{6}",str(v).strip())))

def schema(c):
    c.executescript("""
    CREATE TABLE IF NOT EXISTS acs_pums_occupation_state(
      year INTEGER NOT NULL, state_fips TEXT NOT NULL, state_abbr TEXT NOT NULL,
      state_name TEXT NOT NULL, occp TEXT NOT NULL, socp_raw TEXT NOT NULL,
      soc_code TEXT, soc_is_exact INTEGER NOT NULL,
      weighted_workers REAL, sample_records INTEGER, avg_age REAL,
      female_pct REAL, bachelors_or_higher_pct REAL, under_35_pct REAL,
      age_55_plus_pct REAL, full_time_pct REAL, wage_salary_workers REAL,
      avg_wage_salary REAL, source TEXT DEFAULT 'ACS 1-year PUMS',
      PRIMARY KEY(year,state_fips,occp,socp_raw)
    );
    CREATE TABLE IF NOT EXISTS acs_pums_etl_releases(
      year INTEGER, states TEXT, status TEXT, rows_scanned INTEGER,
      groups_loaded INTEGER, loaded_at TEXT DEFAULT CURRENT_TIMESTAMP
    );
    CREATE INDEX IF NOT EXISTS idx_acs_pums_soc
      ON acs_pums_occupation_state(year,soc_code,state_fips);
    """)
    c.commit()

def process(zpath, year, abbr, chunk_size):
    pieces=[]; scanned=0
    with zipfile.ZipFile(zpath) as z:
        csvs=[n for n in z.namelist() if n.lower().endswith(".csv")]
        if not csvs: raise RuntimeError(f"No CSV found in {zpath}")
        member=max(csvs,key=lambda n:z.getinfo(n).file_size)
        with z.open(member) as f:
            reader=pd.read_csv(
                f,
                usecols=lambda c: c in USECOLS,
                dtype={"ST":"string","OCCP":"string","SOCP":"string"},
                chunksize=chunk_size, low_memory=False
            )
            for chunk in reader:
                scanned += len(chunk)
                missing=REQUIRED-set(chunk.columns)
                if missing:
                    raise RuntimeError(f"Missing ACS columns: {sorted(missing)}")

                # FIX: state-specific person files can omit ST.
                if "ST" not in chunk.columns:
                    chunk["ST"]=STATE_ABBR_TO_FIPS[abbr]

                for col in ["AGEP","SEX","SCHL","ESR","WKHP","WAGP","ADJINC","PWGTP"]:
                    chunk[col]=pd.to_numeric(chunk[col],errors="coerce")
                for col in ["OCCP","SOCP","ST"]:
                    chunk[col]=chunk[col].astype("string").str.strip()

                # Civilian employed, at work or with a job but not at work.
                d=chunk[chunk["ESR"].isin([1,2]) & chunk["SOCP"].notna() &
                        chunk["OCCP"].notna() & (chunk["PWGTP"]>0)].copy()
                if d.empty: continue

                w=d["PWGTP"].astype(float)
                adj=d["ADJINC"].fillna(1000000).astype(float)/1000000
                wage=d["WAGP"].fillna(0).astype(float)*adj
                wage_worker=(wage>0).astype(float)

                d["_w"]=w
                d["_sample"]=1
                d["_age"]=d["AGEP"].fillna(0)*w
                d["_female"]=(d["SEX"]==2)*w
                d["_ba"]=(d["SCHL"]>=21)*w
                d["_u35"]=(d["AGEP"]<35)*w
                d["_55"]=(d["AGEP"]>=55)*w
                d["_ft"]=(d["WKHP"]>=35)*w
                d["_ww"]=wage_worker*w
                d["_wage"]=wage*wage_worker*w
                cols=["_w","_sample","_age","_female","_ba","_u35","_55","_ft","_ww","_wage"]
                pieces.append(d.groupby(["OCCP","SOCP"],dropna=False)[cols].sum().reset_index())
                LOG.info("%s: scanned %s rows",abbr,f"{scanned:,}")

    if not pieces: return pd.DataFrame(), scanned
    a=pd.concat(pieces).groupby(["OCCP","SOCP"],dropna=False).sum().reset_index()
    w=a["_w"].replace(0,pd.NA); ww=a["_ww"].replace(0,pd.NA)
    out=pd.DataFrame({
      "year":year, "state_fips":STATE_ABBR_TO_FIPS[abbr],
      "state_abbr":abbr, "state_name":STATE_NAMES[abbr],
      "occp":a["OCCP"], "socp_raw":a["SOCP"],
      "soc_code":a["SOCP"].map(norm_soc), "soc_is_exact":a["SOCP"].map(exact_soc),
      "weighted_workers":a["_w"], "sample_records":a["_sample"].astype(int),
      "avg_age":a["_age"]/w, "female_pct":100*a["_female"]/w,
      "bachelors_or_higher_pct":100*a["_ba"]/w,
      "under_35_pct":100*a["_u35"]/w, "age_55_plus_pct":100*a["_55"]/w,
      "full_time_pct":100*a["_ft"]/w, "wage_salary_workers":a["_ww"],
      "avg_wage_salary":a["_wage"]/ww, "source":"ACS 1-year PUMS"
    })
    return out, scanned

def write_state(c,df,year,abbr):
    c.execute("DELETE FROM acs_pums_occupation_state WHERE year=? AND state_fips=?",
              (year,STATE_ABBR_TO_FIPS[abbr]))
    if not df.empty:
        df.to_sql("acs_pums_occupation_state",c,if_exists="append",index=False)
    c.commit()

def main():
    a=args()
    logging.basicConfig(level=logging.INFO,format="%(asctime)s | %(levelname)s | %(message)s")
    states=parse_states(a.states)
    root=Path(a.download_dir)/str(a.year)
    c=sqlite3.connect(a.db)
    schema(c)
    try:
        for s in states:
            z=get_zip(a.year,s,root,a.force_download)
            df,n=process(z,a.year,s,a.chunk_size)
            write_state(c,df,a.year,s)
            c.execute("""INSERT INTO acs_pums_etl_releases
                         (year,states,status,rows_scanned,groups_loaded)
                         VALUES (?,?,?,?,?)""",(a.year,s,"success",n,len(df)))
            c.commit()
            LOG.info("SUCCESS %s: %s rows scanned -> %s occupation groups",
                     s,f"{n:,}",f"{len(df):,}")
    except Exception:
        LOG.exception("ACS load failed")
        raise
    finally:
        c.close()

if __name__=="__main__":
    main()
