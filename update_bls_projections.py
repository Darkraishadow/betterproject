#!/usr/bin/env python3
"""
BLS Employment Projections Tables 1.x -> SQLite (v3)

No BLS API and no scraping of BLS HTML pages.

Downloads the official BLS "All occupational tables" XLSX workbook:
    https://www.bls.gov/emp/ind-occ-matrix/occupation.xlsx

Then discovers each Table 1.x worksheet/table and loads it into an individual
SQLite table in the existing data/workforce.db database.

This version avoids the 403 errors produced by automated requests to BLS HTML
pages and uses a more tolerant Excel-header parser than v1.

Usage:
    python update_bls_projections.py --force
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests


WORKBOOK_URL = "https://www.bls.gov/emp/ind-occ-matrix/occupation.xlsx"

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

EXPECTED = list(TABLE_NAMES)

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/152 Safari/537.36"
)

logger = logging.getLogger("bls_ep")


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def setup_logging(verbose=False):
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def ensure_control_table(conn: sqlite3.Connection):
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS bls_ep_etl_releases (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source TEXT NOT NULL DEFAULT 'BLS Employment Projections',
            projection_period TEXT,
            source_url TEXT NOT NULL,
            workbook_sha256 TEXT,
            loaded_at_utc TEXT NOT NULL,
            table_count INTEGER NOT NULL DEFAULT 0,
            total_rows_loaded INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL,
            notes TEXT
        )
        """
    )
    conn.commit()


def latest_success(conn: sqlite3.Connection):
    conn.row_factory = sqlite3.Row
    return conn.execute(
        """
        SELECT * FROM bls_ep_etl_releases
        WHERE status='success'
        ORDER BY id DESC LIMIT 1
        """
    ).fetchone()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_workbook(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet,*/*;q=0.8",
        "Referer": "https://www.bls.gov/emp/tables.htm",
    }

    logger.info("Downloading official BLS occupational workbook...")
    with requests.get(
        WORKBOOK_URL,
        headers=headers,
        stream=True,
        timeout=120,
        allow_redirects=True,
    ) as r:
        r.raise_for_status()
        with path.open("wb") as f:
            for chunk in r.iter_content(1024 * 1024):
                if chunk:
                    f.write(chunk)

    with path.open("rb") as f:
        sig = f.read(2)
    if sig != b"PK":
        raise RuntimeError(
            "The downloaded BLS file is not an XLSX workbook. "
            "BLS may have returned an error page."
        )

    digest = sha256_file(path)
    logger.info("Workbook downloaded: %s (SHA256 %s...)", path, digest[:12])
    return digest


def cellstr(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).replace("\n", " ").replace("\r", " ").strip()


def table_number_from_sheet(sheet: str, raw: pd.DataFrame) -> Optional[str]:
    """
    Map the current BLS workbook worksheet names directly.

    Current workbook sheets are named exactly like:
      Table 1.1, Table 1.2, ..., Table 1.12

    The Index sheet is explicitly skipped.
    """
    s = sheet.strip()

    if s.lower() == "index":
        return None

    if s.lower().startswith("table "):
        number = s[6:].strip()
        if number in TABLE_NAMES:
            return number

    # Conservative fallback for future BLS naming changes.
    match = re.search(r"1\.(?:10|11|12|[1-9])", s)
    if match and match.group(0) in TABLE_NAMES:
        return match.group(0)

    return None


SOC_RE = re.compile(r"^\d{2}-\d{4}$")
MATRIX_RE = re.compile(r"^(?:TE)?\d{4,8}$", re.I)
NAICS_RE = re.compile(r"^\d{2,6}$")


def looks_like_code(s: str) -> bool:
    s = s.strip()
    return bool(SOC_RE.match(s) or MATRIX_RE.match(s) or NAICS_RE.match(s))


def looks_numeric(s: str) -> bool:
    s = s.strip().replace(",", "").replace("%", "").replace("$", "")
    if s in {"", "-", "—", "–", "*"}:
        return False
    try:
        float(s)
        return True
    except ValueError:
        return False


def find_data_start(raw: pd.DataFrame) -> int:
    """
    Find the first actual data row. BLS rows usually contain a SOC/matrix code
    plus numeric values. This is more reliable than assuming one specific
    header layout.
    """
    for i in range(len(raw)):
        vals = [cellstr(v) for v in raw.iloc[i].tolist()]
        nonempty = [v for v in vals if v]
        if len(nonempty) < 2:
            continue

        code_hits = sum(looks_like_code(v) for v in nonempty)
        numeric_hits = sum(looks_numeric(v) for v in nonempty)

        # Common occupational rows: title + code + several measures.
        if code_hits >= 1 and numeric_hits >= 1:
            return i

        # Table 1.12 can contain more text-heavy utilization rows.
        if code_hits >= 1 and len(nonempty) >= 3:
            return i

    # Generic fallback: choose the first sufficiently populated row after titles.
    for i in range(min(30, len(raw))):
        nonempty = [cellstr(v) for v in raw.iloc[i].tolist() if cellstr(v)]
        if len(nonempty) >= 4:
            # Require a following populated row too.
            if i + 1 < len(raw):
                nxt = [cellstr(v) for v in raw.iloc[i + 1].tolist() if cellstr(v)]
                if len(nxt) >= 3:
                    return i + 1

    raise RuntimeError("Could not detect the first BLS data row.")


def normalize_name(s: str, pos: int) -> str:
    s = s.lower().strip()
    s = s.replace("%", " percent ").replace("$", " dollars ").replace("&", " and ")
    s = re.sub(r"[–—−-]+", "_", s)
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    if not s:
        s = f"column_{pos+1}"
    if s[0].isdigit():
        s = "c_" + s
    return s


def unique_names(names: List[str]) -> List[str]:
    seen = {}
    out = []
    for n in names:
        seen[n] = seen.get(n, 0) + 1
        out.append(n if seen[n] == 1 else f"{n}_{seen[n]}")
    return out


def build_headers(raw: pd.DataFrame, data_start: int) -> List[str]:
    """
    Build headers from up to four rows immediately above the first data row.
    Forward-fill merged/group headers horizontally, then combine header levels.
    """
    start = max(0, data_start - 4)
    hdr = raw.iloc[start:data_start].copy()

    # Ignore nearly empty title rows.
    keep = []
    for idx in hdr.index:
        vals = [cellstr(v) for v in hdr.loc[idx].tolist()]
        if sum(bool(v) for v in vals) >= 2:
            keep.append(idx)
    hdr = hdr.loc[keep] if keep else hdr

    if hdr.empty:
        return [f"column_{i+1}" for i in range(raw.shape[1])]

    # Convert empty to NA and forward-fill across each row to resolve merged groups.
    hdr = hdr.map(lambda x: cellstr(x) if cellstr(x) else pd.NA)
    hdr = hdr.ffill(axis=1)

    headers = []
    for j in range(raw.shape[1]):
        parts = []
        for i in range(len(hdr)):
            v = cellstr(hdr.iloc[i, j])
            if not v:
                continue
            # Remove generic title-like lines from each column header.
            low = v.lower()
            if low.startswith("table 1.") or "employment projections" == low:
                continue
            if v not in parts:
                parts.append(v)
        headers.append(" ".join(parts))

    names = [normalize_name(h, i) for i, h in enumerate(headers)]
    return unique_names(names)


def clean_sheet(raw: pd.DataFrame, number: str, sheet: str) -> pd.DataFrame:
    raw = raw.dropna(axis=1, how="all")
    data_start = find_data_start(raw)
    columns = build_headers(raw, data_start)

    df = raw.iloc[data_start:].copy()
    df.columns = columns[: df.shape[1]]
    df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")

    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].map(lambda x: x.strip() if isinstance(x, str) else x)

    # Remove obvious note/source/footer rows.
    first = df.iloc[:, 0].fillna("").astype(str).str.strip().str.lower()
    footer = first.str.match(r"^(note:|notes:|source:|footnote:)", na=False)
    df = df.loc[~footer]
    df = df.replace(r"^\s*$", pd.NA, regex=True).dropna(how="all").reset_index(drop=True)

    if df.empty:
        raise RuntimeError(f"BLS Table {number} parsed to zero rows from sheet {sheet!r}.")

    df["bls_table_number"] = number
    df["bls_sheet_name"] = sheet
    df["bls_source_url"] = WORKBOOK_URL
    df["loaded_at_utc"] = utc_now()
    return df


def discover_tables(workbook: Path) -> Dict[str, pd.DataFrame]:
    xls = pd.ExcelFile(workbook, engine="openpyxl")
    logger.info("Workbook worksheets: %s", ", ".join(xls.sheet_names))

    found: Dict[str, pd.DataFrame] = {}
    diagnostics = []

    for sheet in xls.sheet_names:
        raw = pd.read_excel(
            workbook,
            sheet_name=sheet,
            header=None,
            dtype=object,
            engine="openpyxl",
        )
        number = table_number_from_sheet(sheet, raw)
        if not number:
            logger.debug("Skipping non-data worksheet: %r", sheet)
            diagnostics.append(f"{sheet}: no single Table 1.x number detected")
            continue
        if number in found:
            diagnostics.append(f"{sheet}: duplicate Table {number}, skipped")
            continue

        try:
            df = clean_sheet(raw, number, sheet)
        except Exception as e:
            # Save useful context and fail with the exact table/sheet.
            preview = []
            for i in range(min(12, len(raw))):
                vals = [cellstr(v) for v in raw.iloc[i].tolist()]
                preview.append(f"row {i}: {vals[:8]}")
            raise RuntimeError(
                f"Could not parse BLS Table {number} from worksheet {sheet!r}. "
                f"Original error: {e}\n"
                + "\n".join(preview)
            ) from e

        found[number] = df
        logger.info(
            "Detected Table %s from %r: %s rows x %s columns",
            number, sheet, f"{len(df):,}", len(df.columns)
        )

    missing = [n for n in EXPECTED if n not in found]
    if missing:
        raise RuntimeError(
            "Missing expected BLS tables: "
            + ", ".join(missing)
            + ". Worksheets were: "
            + ", ".join(xls.sheet_names)
            + (". Diagnostics: " + " | ".join(diagnostics) if diagnostics else "")
        )

    return found


def create_indexes(conn: sqlite3.Connection, table: str):
    cols = [r[1] for r in conn.execute(f"PRAGMA table_info({q(table)})")]
    for c in cols:
        low = c.lower()
        if "matrix_code" in low or "soc_code" in low or "occupation_code" in low:
            idx = re.sub(r"[^A-Za-z0-9_]+", "_", f"idx_{table}_{c}")
            conn.execute(
                f"CREATE INDEX IF NOT EXISTS {q(idx)} ON {q(table)} ({q(c)})"
            )


def load_tables(db: Path, tables: Dict[str, pd.DataFrame]) -> Tuple[int, int]:
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db)
    ensure_control_table(conn)
    staged = []

    try:
        for number, df in tables.items():
            final = TABLE_NAMES[number]
            stg = "stg_" + final
            conn.execute(f"DROP TABLE IF EXISTS {q(stg)}")
            conn.commit()

            logger.info("Loading Table %s -> %s (%s rows)", number, stg, f"{len(df):,}")
            df.to_sql(stg, conn, if_exists="replace", index=False, chunksize=5000)

            actual = conn.execute(f"SELECT COUNT(*) FROM {q(stg)}").fetchone()[0]
            if actual != len(df):
                raise RuntimeError(
                    f"Row validation failed for Table {number}: {actual} != {len(df)}"
                )
            staged.append((stg, final))

        conn.execute("BEGIN")
        for stg, final in staged:
            conn.execute(f"DROP TABLE IF EXISTS {q(final)}")
            conn.execute(f"ALTER TABLE {q(stg)} RENAME TO {q(final)}")
            create_indexes(conn, final)
        conn.commit()

        return len(tables), sum(len(x) for x in tables.values())
    except Exception:
        conn.rollback()
        for stg, _ in staged:
            try:
                conn.execute(f"DROP TABLE IF EXISTS {q(stg)}")
            except Exception:
                pass
        conn.commit()
        raise
    finally:
        conn.close()


def infer_period(tables: Dict[str, pd.DataFrame]) -> str:
    years = set()
    for df in tables.values():
        for c in df.columns:
            years.update(re.findall(r"\b20\d{2}\b", c))
    years = sorted(years)
    if len(years) >= 2:
        return f"{years[0]}-{years[-1]}"
    return "2025-2035"


def record(
    db: Path,
    period: str,
    digest: str,
    count: int,
    rows: int,
    status: str,
    notes: str,
):
    conn = sqlite3.connect(db)
    ensure_control_table(conn)
    conn.execute(
        """
        INSERT INTO bls_ep_etl_releases
        (projection_period, source_url, workbook_sha256, loaded_at_utc,
         table_count, total_rows_loaded, status, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (period, WORKBOOK_URL, digest, utc_now(), count, rows, status, notes),
    )
    conn.commit()
    conn.close()


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--db", type=Path, default=Path("data/workforce.db"))
    p.add_argument(
        "--workbook",
        type=Path,
        default=Path("data/downloads/bls_ep/occupation.xlsx"),
    )
    p.add_argument("--force", action="store_true")
    p.add_argument("--verbose", action="store_true")
    p.add_argument(
        "--use-existing-workbook",
        action="store_true",
        help="Do not download; parse the workbook already at --workbook",
    )
    return p.parse_args()


def run() -> int:
    a = args()
    setup_logging(a.verbose)

    try:
        a.db.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(a.db)
        ensure_control_table(conn)
        prev = latest_success(conn)
        conn.close()

        if a.use_existing_workbook:
            if not a.workbook.exists():
                raise RuntimeError(f"Workbook not found: {a.workbook}")
            digest = sha256_file(a.workbook)
            logger.info("Using existing workbook: %s", a.workbook)
        else:
            digest = download_workbook(a.workbook)

        if not a.force and prev and prev["workbook_sha256"] == digest:
            logger.info("BLS workbook unchanged. Nothing to update. Use --force to reload.")
            return 0

        tables = discover_tables(a.workbook)
        period = infer_period(tables)
        count, rows = load_tables(a.db, tables)

        record(
            a.db, period, digest, count, rows, "success",
            "Loaded all published BLS occupational Table 1.x worksheets from official XLSX."
        )

        logger.info(
            "BLS Employment Projections %s loaded successfully: %d tables, %s rows -> %s",
            period, count, f"{rows:,}", a.db
        )

        print("\nLoaded BLS tables:")
        for n in EXPECTED:
            print(f"  {n:>4} -> {TABLE_NAMES[n]} ({len(tables[n]):,} rows)")
        return 0

    except Exception as e:
        logger.exception("BLS Employment Projections update failed")
        try:
            record(a.db, "unknown", "", 0, 0, "failed", str(e)[:4000])
        except Exception:
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(run())
