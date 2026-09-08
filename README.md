# O*NET CSV → SQLite updater

This pipeline uses the **official downloadable O*NET CSV database**, not the O*NET API.

## What it does

1. Checks `https://www.onetcenter.org/database.html` for the current O*NET database release.
2. Discovers the current CSV ZIP link from that page instead of hard-coding a release URL.
3. Compares the release/version and available HTTP metadata with the latest successful ETL run.
4. Downloads only when a change is detected (or when `--force` is used).
5. Computes SHA-256 of the downloaded ZIP.
6. Extracts every CSV file.
7. Loads every CSV to a `stg_onet_*` staging table.
8. Validates the load, then replaces only the corresponding `onet_*` production tables.
9. Adds indexes to common O*NET keys (`onet_soc_code`, `element_id`, `scale_id`) when present.
10. Records each run in `onet_etl_releases`.

This design leaves unrelated tables alone, so later you can put BLS OEWS, BLS Employment Projections, and Census tables in the same `workforce.db` file.

## Folder layout

```text
project/
├─ update_onet.py
├─ schema.sql
├─ requirements.txt
└─ data/
   ├─ workforce.db                 # created automatically
   └─ downloads/
      └─ onet/
         └─ onet_<version>_csv.zip
```

## Install

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## First run

```bash
python update_onet.py
```

Custom database location:

```bash
python update_onet.py --db data/workforce.db
```

Force a reload for testing:

```bash
python update_onet.py --force
```

Delete the downloaded ZIP after a successful load:

```bash
python update_onet.py --delete-zip
```

## Check the SQLite database

Using Python:

```python
import sqlite3

conn = sqlite3.connect("data/workforce.db")

print(conn.execute("""
    SELECT version, loaded_at_utc, csv_file_count,
           total_rows_loaded, status
    FROM onet_etl_releases
    ORDER BY id DESC
    LIMIT 5
""").fetchall())

print(conn.execute("""
    SELECT name
    FROM sqlite_master
    WHERE type = 'table' AND name LIKE 'onet_%'
    ORDER BY name
""").fetchall())
```

Example occupation query after loading:

```sql
SELECT onet_soc_code, title
FROM onet_occupation_data
WHERE title LIKE '%Data%'
ORDER BY title;
```

## Schedule it

### Windows Task Scheduler

Create a daily task that runs:

```text
Program/script:
C:\path\to\project\.venv\Scripts\python.exe

Arguments:
C:\path\to\project\update_onet.py

Start in:
C:\path\to\project
```

Daily is fine: the script performs a lightweight change check and exits if the O*NET release has not changed.

### macOS/Linux cron

Example daily run at 3:00 AM:

```cron
0 3 * * * cd /path/to/project && /path/to/project/.venv/bin/python update_onet.py >> onet_update.log 2>&1
```

## Important behavior

The official O*NET CSV schema can evolve. For that reason, the data tables are generated dynamically from each CSV file rather than being frozen in `schema.sql`. CSV filenames become table names such as:

```text
occupation_data.csv -> onet_occupation_data
knowledge.csv       -> onet_knowledge
abilities.csv       -> onet_abilities
work_activities.csv -> onet_work_activities
software_skills.csv -> onet_software_skills
```

CSV headers are normalized to SQLite-friendly snake_case:

```text
O*NET-SOC Code -> onet_soc_code
Element ID      -> element_id
Data Value      -> data_value
```

The `onet_etl_releases` table is the permanent control/audit table and is explicitly defined in `schema.sql`.
