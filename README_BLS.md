# BLS Employment Projections pipeline v3

This version fixes the 403 issue from v2.

BLS blocks some automated requests to its HTML table pages. Instead, this
pipeline uses the official "All occupational tables" Excel workbook:

https://www.bls.gov/emp/ind-occ-matrix/occupation.xlsx

It does not use the BLS API.

## Install / replace

Put these files in:

```text
/Users/gustavogomez/Desktop/capstone
```

Activate the capstone environment:

```bash
cd /Users/gustavogomez/Desktop/capstone
source .venv/bin/activate
python -m pip install -r requirements_bls.txt
```

## Run

```bash
python update_bls_projections.py --force
```

If BLS ever blocks even the XLSX download, download `occupation.xlsx` in your
browser and save it to:

```text
data/downloads/bls_ep/occupation.xlsx
```

Then run:

```bash
python update_bls_projections.py --force --use-existing-workbook
```

That fallback still uses the official BLS downloadable file and does not use
the API.

## Verify

```bash
sqlite3 data/workforce.db
```

```sql
SELECT projection_period, table_count, total_rows_loaded, status
FROM bls_ep_etl_releases
ORDER BY id DESC
LIMIT 5;
```
