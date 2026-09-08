#!/usr/bin/env python3
"""Download the current O*NET CSV database and load it into SQLite.

No O*NET API is used. The script:
1. Scrapes the official O*NET database page for the current release/version.
2. Finds the official CSV ZIP download link.
3. Uses release + HTTP metadata to detect whether the source changed.
4. Downloads and SHA-256 hashes the ZIP only when a change is detected.
5. Extracts all CSV files.
6. Loads them to staging tables in SQLite.
7. Atomically swaps staging tables into production only after validation succeeds.
8. Records ETL history in onet_etl_releases.

Designed so it can later coexist with BLS/Census tables in the same SQLite DB:
only tables prefixed with `onet_` are managed by this script.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import re
import shutil
import sqlite3
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup

DATABASE_PAGE = "https://www.onetcenter.org/database.html"
DEFAULT_DB = Path("data/workforce.db")
DEFAULT_DOWNLOAD_DIR = Path("data/downloads/onet")
USER_AGENT = "BetterRoleDecisions-Capstone/1.0 (O*NET CSV updater)"
CHUNK_SIZE = 50_000


@dataclass(frozen=True)
class RemoteRelease:
    version: str
    zip_url: str
    etag: str | None = None
    last_modified: str | None = None
    content_length: str | None = None

    @property
    def fingerprint(self) -> str:
        """Cheap remote-change fingerprint; avoids downloading the ZIP every run."""
        raw = "|".join(
            [
                self.version,
                self.zip_url,
                self.etag or "",
                self.last_modified or "",
                self.content_length or "",
            ]
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def http_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    return session


def discover_remote_release(session: requests.Session) -> RemoteRelease:
    """Find the current O*NET release and its all-files CSV ZIP without using the API.

    O*NET's database page contains links for Excel, CSV, and JSON at the same time.
    The visible "Download ZIP" control can point at Excel in the raw HTML, so we must
    identify the CSV archive by its filename rather than by link text alone.
    """
    response = session.get(DATABASE_PAGE, timeout=60)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    page_text = soup.get_text(" ", strip=True)

    # Current page heading is typically: "O*NET® 31.0 Database"
    match = re.search(r"O\*NET(?:®)?\s+(\d+\.\d+)\s+Database", page_text, re.IGNORECASE)
    if not match:
        raise RuntimeError("Could not determine the current O*NET database version.")
    version = match.group(1)

    # First choice: an explicit CSV ZIP link from the page.
    csv_candidates: list[str] = []
    for link in soup.find_all("a", href=True):
        href = link["href"]
        candidate = urljoin(DATABASE_PAGE, href)
        low = candidate.lower()
        if low.endswith(".zip") and "db_" in low and "csv" in low:
            csv_candidates.append(candidate)

    # Stable O*NET naming convention, used as a fallback if the page markup changes.
    version_token = version.replace(".", "_")
    expected_csv_url = (
        f"https://www.onetcenter.org/dl_files/database/db_{version_token}_csv.zip"
    )
    if expected_csv_url not in csv_candidates:
        csv_candidates.append(expected_csv_url)

    zip_url = None
    for candidate in csv_candidates:
        try:
            head = session.head(candidate, allow_redirects=True, timeout=30)
            if head.ok:
                zip_url = candidate
                break
        except requests.RequestException:
            pass

    # Some servers/CDNs do not support HEAD reliably. Keep the expected URL and let
    # the normal GET in download_zip produce a useful HTTP error if necessary.
    if zip_url is None and csv_candidates:
        zip_url = csv_candidates[0]

    if not zip_url:
        raise RuntimeError("Could not find the O*NET CSV ZIP download link.")

    etag = last_modified = content_length = None
    try:
        head = session.head(zip_url, allow_redirects=True, timeout=30)
        if head.ok:
            etag = head.headers.get("ETag")
            last_modified = head.headers.get("Last-Modified")
            content_length = head.headers.get("Content-Length")
    except requests.RequestException:
        # Version detection still works if HEAD is blocked by the server/network.
        pass

    return RemoteRelease(
        version=version,
        zip_url=zip_url,
        etag=etag,
        last_modified=last_modified,
        content_length=content_length,
    )


def ensure_metadata_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS onet_etl_releases (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            source              TEXT NOT NULL DEFAULT 'O*NET',
            version             TEXT NOT NULL,
            source_url          TEXT NOT NULL,
            remote_fingerprint  TEXT,
            zip_sha256          TEXT,
            etag                TEXT,
            last_modified       TEXT,
            content_length      TEXT,
            downloaded_at_utc   TEXT,
            loaded_at_utc       TEXT NOT NULL,
            csv_file_count      INTEGER NOT NULL,
            total_rows_loaded   INTEGER NOT NULL,
            status              TEXT NOT NULL CHECK(status IN ('success','failed')),
            notes               TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_onet_etl_version
            ON onet_etl_releases(version);

        CREATE INDEX IF NOT EXISTS idx_onet_etl_loaded_at
            ON onet_etl_releases(loaded_at_utc);
        """
    )
    conn.commit()


def latest_success(conn: sqlite3.Connection) -> sqlite3.Row | None:
    conn.row_factory = sqlite3.Row
    return conn.execute(
        """
        SELECT *
        FROM onet_etl_releases
        WHERE status = 'success'
        ORDER BY id DESC
        LIMIT 1
        """
    ).fetchone()


def source_changed(previous: sqlite3.Row | None, remote: RemoteRelease, force: bool) -> bool:
    if force or previous is None:
        return True
    if previous["version"] != remote.version:
        return True
    if previous["source_url"] != remote.zip_url:
        return True

    # If the server provides any HTTP metadata, compare the combined fingerprint.
    if any([remote.etag, remote.last_modified, remote.content_length]):
        return previous["remote_fingerprint"] != remote.fingerprint

    # If HTTP metadata is unavailable, the published version is the change detector.
    return False


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_zip(session: requests.Session, remote: RemoteRelease, download_dir: Path) -> Path:
    download_dir.mkdir(parents=True, exist_ok=True)
    final_path = download_dir / f"onet_{remote.version}_csv.zip"
    partial_path = final_path.with_suffix(".zip.part")

    logging.info("Downloading %s", remote.zip_url)
    with session.get(remote.zip_url, stream=True, timeout=180) as response:
        response.raise_for_status()
        with partial_path.open("wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

    if not zipfile.is_zipfile(partial_path):
        partial_path.unlink(missing_ok=True)
        raise RuntimeError("Downloaded file is not a valid ZIP archive.")

    partial_path.replace(final_path)
    return final_path


def extract_csvs(zip_path: Path, extract_dir: Path) -> list[Path]:
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        safe_members = []
        for member in zf.infolist():
            name = Path(member.filename)
            # Protect against zip-slip paths.
            if member.is_dir() or ".." in name.parts or name.is_absolute():
                continue
            if name.suffix.lower() == ".csv":
                safe_members.append(member)

        if not safe_members:
            sample_names = ", ".join(i.filename for i in zf.infolist()[:8])
            raise RuntimeError(
                "O*NET ZIP did not contain any CSV files. "
                f"Archive: {zip_path}. First entries: {sample_names}. "
                "This usually means the Excel ZIP was downloaded instead of the CSV ZIP."
            )

        for member in safe_members:
            target = extract_dir / Path(member.filename).name
            with zf.open(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)

    return sorted(extract_dir.glob("*.csv"))


def snake_case(value: str) -> str:
    value = value.strip().replace("*", "")
    value = re.sub(r"[^0-9A-Za-z]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_").lower()
    if not value:
        value = "column"
    if value[0].isdigit():
        value = f"col_{value}"
    return value


def table_name_for(csv_path: Path) -> str:
    return "onet_" + snake_case(csv_path.stem)


def normalize_columns(columns: Iterable[str]) -> list[str]:
    normalized: list[str] = []
    counts: dict[str, int] = {}
    for col in columns:
        base = snake_case(str(col))
        counts[base] = counts.get(base, 0) + 1
        normalized.append(base if counts[base] == 1 else f"{base}_{counts[base]}")
    return normalized


def load_csv_to_staging(conn: sqlite3.Connection, csv_path: Path) -> tuple[str, int]:
    production = table_name_for(csv_path)
    staging = f"stg_{production}"
    conn.execute(f'DROP TABLE IF EXISTS "{staging}"')

    rows = 0
    first = True
    try:
        chunks = pd.read_csv(
            csv_path,
            chunksize=CHUNK_SIZE,
            low_memory=False,
            keep_default_na=True,
        )
        for chunk in chunks:
            chunk.columns = normalize_columns(chunk.columns)
            # Preserve O*NET-SOC codes and IDs as text when pandas inferred mixed/object.
            chunk.to_sql(
                staging,
                conn,
                if_exists="replace" if first else "append",
                index=False,
                method=None,
            )
            rows += len(chunk)
            first = False
    except pd.errors.EmptyDataError as exc:
        raise RuntimeError(f"CSV has no header/data: {csv_path.name}") from exc

    if first:
        raise RuntimeError(f"CSV contained no rows: {csv_path.name}")

    return production, rows


def validate_staging(conn: sqlite3.Connection, loaded: dict[str, int]) -> None:
    if not loaded:
        raise RuntimeError("No O*NET tables were loaded.")

    # Occupation Data is the anchor table for O*NET-SOC occupations.
    occupation_candidates = [
        name for name in loaded
        if name in {"onet_occupation_data", "onet_occupation"}
    ]
    if not occupation_candidates:
        raise RuntimeError("Validation failed: occupation_data.csv was not found/loaded.")

    for production, expected_rows in loaded.items():
        staging = f"stg_{production}"
        actual = conn.execute(f'SELECT COUNT(*) FROM "{staging}"').fetchone()[0]
        if actual != expected_rows or actual <= 0:
            raise RuntimeError(
                f"Validation failed for {production}: expected {expected_rows}, found {actual}."
            )


def create_common_indexes(conn: sqlite3.Connection, table_names: Iterable[str]) -> None:
    """Add practical indexes wherever common O*NET columns exist."""
    for table in table_names:
        cols = {
            row[1]
            for row in conn.execute(f'PRAGMA table_info("{table}")').fetchall()
        }
        for col in ("onet_soc_code", "element_id", "scale_id"):
            if col in cols:
                idx = snake_case(f"idx_{table}_{col}")
                conn.execute(
                    f'CREATE INDEX IF NOT EXISTS "{idx}" ON "{table}"("{col}")'
                )


def swap_staging_into_production(
    conn: sqlite3.Connection,
    production_tables: Iterable[str],
) -> None:
    """Replace only O*NET production tables, preserving unrelated BLS/Census tables."""
    production_tables = list(production_tables)

    conn.execute("BEGIN IMMEDIATE")
    try:
        for production in production_tables:
            staging = f"stg_{production}"
            conn.execute(f'DROP TABLE IF EXISTS "{production}"')
            conn.execute(f'ALTER TABLE "{staging}" RENAME TO "{production}"')
        create_common_indexes(conn, production_tables)
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def record_run(
    conn: sqlite3.Connection,
    remote: RemoteRelease,
    zip_hash: str | None,
    downloaded_at: str | None,
    csv_file_count: int,
    total_rows: int,
    status: str,
    notes: str | None = None,
) -> None:
    conn.execute(
        """
        INSERT INTO onet_etl_releases (
            source, version, source_url, remote_fingerprint, zip_sha256,
            etag, last_modified, content_length,
            downloaded_at_utc, loaded_at_utc,
            csv_file_count, total_rows_loaded, status, notes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "O*NET",
            remote.version,
            remote.zip_url,
            remote.fingerprint,
            zip_hash,
            remote.etag,
            remote.last_modified,
            remote.content_length,
            downloaded_at,
            utc_now(),
            csv_file_count,
            total_rows,
            status,
            notes,
        ),
    )
    conn.commit()


def cleanup_staging(conn: sqlite3.Connection) -> None:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'stg_onet_%'"
    ).fetchall()
    for (name,) in rows:
        conn.execute(f'DROP TABLE IF EXISTS "{name}"')
    conn.commit()


def run(db_path: Path, download_dir: Path, force: bool = False, keep_zip: bool = True) -> int:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    session = http_session()

    with sqlite3.connect(db_path) as conn:
        ensure_metadata_schema(conn)
        cleanup_staging(conn)
        previous = latest_success(conn)

        remote = discover_remote_release(session)
        logging.info("Published O*NET version: %s", remote.version)

        if not source_changed(previous, remote, force):
            logging.info("No O*NET change detected. Database is current.")
            return 0

        downloaded_at = None
        zip_hash = None
        loaded: dict[str, int] = {}

        try:
            zip_path = download_zip(session, remote, download_dir)
            downloaded_at = utc_now()
            zip_hash = sha256_file(zip_path)

            # If the HTTP fingerprint changed but the actual archive bytes are identical,
            # skip a needless reload.
            if (
                not force
                and previous is not None
                and previous["zip_sha256"]
                and previous["zip_sha256"] == zip_hash
            ):
                logging.info("Remote metadata changed, but ZIP contents are identical; no reload needed.")
                record_run(
                    conn, remote, zip_hash, downloaded_at, 0, 0, "success",
                    notes="Remote metadata changed; archive SHA-256 unchanged. Reload skipped.",
                )
                return 0

            with tempfile.TemporaryDirectory(prefix="onet_extract_") as tmp:
                csv_files = extract_csvs(zip_path, Path(tmp))
                logging.info("Found %d CSV files", len(csv_files))

                for index, csv_file in enumerate(csv_files, start=1):
                    production, rows = load_csv_to_staging(conn, csv_file)
                    loaded[production] = rows
                    logging.info("[%d/%d] %-45s %,d rows", index, len(csv_files), production, rows)

                validate_staging(conn, loaded)
                swap_staging_into_production(conn, loaded.keys())

            total_rows = sum(loaded.values())
            record_run(
                conn,
                remote,
                zip_hash,
                downloaded_at,
                len(loaded),
                total_rows,
                "success",
                notes="All CSV files loaded and validated.",
            )
            logging.info(
                "O*NET %s loaded successfully: %d tables, %,d rows -> %s",
                remote.version,
                len(loaded),
                total_rows,
                db_path,
            )

            if not keep_zip:
                zip_path.unlink(missing_ok=True)

            return 0

        except Exception as exc:
            logging.exception("O*NET update failed")
            cleanup_staging(conn)
            try:
                record_run(
                    conn,
                    remote,
                    zip_hash,
                    downloaded_at,
                    len(loaded),
                    sum(loaded.values()),
                    "failed",
                    notes=str(exc)[:2000],
                )
            except Exception:
                logging.exception("Could not record failed ETL run")
            return 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Update O*NET CSV data in SQLite.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="SQLite database path")
    parser.add_argument(
        "--download-dir",
        type=Path,
        default=DEFAULT_DOWNLOAD_DIR,
        help="Where O*NET ZIP releases are stored",
    )
    parser.add_argument("--force", action="store_true", help="Reload even if no change is detected")
    parser.add_argument(
        "--delete-zip",
        action="store_true",
        help="Delete downloaded ZIP after a successful load",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    return run(args.db, args.download_dir, force=args.force, keep_zip=not args.delete_zip)


if __name__ == "__main__":
    sys.exit(main())
