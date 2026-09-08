-- Metadata/control table used by update_onet.py.
-- O*NET data tables are created dynamically from the official CSV headers so
-- the loader can tolerate new/changed CSV files in future releases.

PRAGMA foreign_keys = ON;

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
