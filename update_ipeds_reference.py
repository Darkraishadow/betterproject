import sqlite3
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "data" / "workforce.db"
DOWNLOADS = BASE_DIR / "data" / "downloads"
CROSSWALK_PATH = DOWNLOADS / "CIP2020_SOC2018_Crosswalk.xlsx"
HD_PATH = DOWNLOADS / "hd2025.csv"

def find_col(df, names):
    lookup = {str(c).strip().lower(): c for c in df.columns}
    for name in names:
        if name.lower() in lookup:
            return lookup[name.lower()]
    return None

if not DB_PATH.exists():
    raise FileNotFoundError(f"Database not found: {DB_PATH}")
if not CROSSWALK_PATH.exists():
    raise FileNotFoundError(f"Crosswalk not found: {CROSSWALK_PATH}")
if not HD_PATH.exists():
    raise FileNotFoundError(f"HD2025 not found: {HD_PATH}")

conn = sqlite3.connect(DB_PATH)

# ---------------- CIP-SOC crosswalk ----------------
print("Loading CIP-SOC crosswalk...")
cw = pd.read_excel(
    CROSSWALK_PATH,
    sheet_name="CIP-SOC",
    dtype=str
)
cw.columns = [str(c).strip() for c in cw.columns]

soc = find_col(cw, ["SOC2018Code", "SOC2018 Code", "SOC Code"])
soc_title = find_col(cw, ["SOC2018Title", "SOC2018 Title", "SOC Title"])
cip = find_col(cw, ["CIP2020Code", "CIP2020 Code", "CIP Code"])
cip_title = find_col(cw, ["CIP2020Title", "CIP2020 Title", "CIP Title"])

if soc is None or cip is None:
    raise RuntimeError(f"Could not identify SOC/CIP columns. Found: {list(cw.columns)}")

out_cw = pd.DataFrame({
    "soc_code": cw[soc].str.strip(),
    "soc_title": cw[soc_title].str.strip() if soc_title else None,
    "cip_code": cw[cip].str.strip(),
    "cip_title": cw[cip_title].str.strip() if cip_title else None,
}).dropna(subset=["soc_code", "cip_code"]).drop_duplicates()

out_cw.to_sql("cip_soc_crosswalk", conn, if_exists="replace", index=False)
print(f"cip_soc_crosswalk: {len(out_cw):,} rows")

# ---------------- HD2025 ----------------
print("Loading HD2025...")
hd = pd.read_csv(
    HD_PATH,
    dtype=str,
    low_memory=False,
    encoding="utf-8-sig"
)

hd.columns = [str(c).strip() for c in hd.columns]
unitid = find_col(hd, ["UNITID"])
instnm = find_col(hd, ["INSTNM"])
city = find_col(hd, ["CITY"])
state = find_col(hd, ["STABBR"])
cbsa = find_col(hd, ["CBSA"])

missing = [n for n,c in {"UNITID":unitid,"INSTNM":instnm,"CITY":city,"STABBR":state}.items() if c is None]
if missing:
    raise RuntimeError(f"Missing HD2025 columns: {missing}. Found: {list(hd.columns)}")

institutions = pd.DataFrame({
    "unitid": hd[unitid].str.strip(),
    "institution_name": hd[instnm].str.strip(),
    "city": hd[city].str.strip(),
    "state_abbr": hd[state].str.strip(),
    "cbsa_code": hd[cbsa].str.strip() if cbsa else None,
}).dropna(subset=["unitid"]).drop_duplicates(subset=["unitid"])

institutions.to_sql("ipeds_institutions", conn, if_exists="replace", index=False)
print(f"ipeds_institutions: {len(institutions):,} rows")

conn.execute("CREATE INDEX IF NOT EXISTS idx_cw_soc ON cip_soc_crosswalk(soc_code)")
conn.execute("CREATE INDEX IF NOT EXISTS idx_cw_cip ON cip_soc_crosswalk(cip_code)")
conn.execute("CREATE INDEX IF NOT EXISTS idx_inst_unitid ON ipeds_institutions(unitid)")
conn.execute("CREATE INDEX IF NOT EXISTS idx_inst_cbsa ON ipeds_institutions(cbsa_code)")
conn.commit()

print("\nCIP coverage for your four target occupations:")
for soc_code in ["15-1252","29-1141","13-2011","17-2051"]:
    n = conn.execute(
        "SELECT COUNT(DISTINCT cip_code) FROM cip_soc_crosswalk WHERE soc_code=?",
        (soc_code,)
    ).fetchone()[0]
    print(f"  {soc_code}: {n} CIP program(s)")

print("\nDone.")
print("Created source tables: cip_soc_crosswalk, ipeds_institutions")
print("Existing ipeds_completions was not changed.")
conn.close()
