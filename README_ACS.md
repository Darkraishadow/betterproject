# ACS 1-Year PUMS → workforce.db

This adds a compact ACS workforce layer to the same SQLite database used by the O*NET and BLS pipelines.

## Why aggregate instead of storing raw PUMS?

The full 2024 U.S. person-file ZIP is about 575 MB. This pipeline downloads official state person ZIPs, streams them in chunks, and stores only weighted occupation aggregates. That keeps `workforce.db` much smaller and is a better fit for the Streamlit/AI app.

## Tables created

- `acs_pums_occupation_state`
- `acs_pums_occupation_national`
- `acs_pums_etl_releases`

Metrics include weighted workers, sample records, average age, female share, bachelor's-or-higher share, under-35 share, age-55+ share, full-time share, and adjusted average wage/salary income among workers with positive wage/salary income.

## Install

```bash
cd /Users/gustavogomez/Desktop/betterproject
source .venv/bin/activate   # if your venv is here
python -m pip install -r requirements_acs.txt
```

If your virtual environment is still in `/Users/gustavogomez/Desktop/capstone/.venv`, activate that one instead.

## Quick test — Florida only

```bash
python update_acs_pums.py \
  --db data/workforce.db \
  --year 2024 \
  --states FL
```

## Full U.S. load

```bash
python update_acs_pums.py \
  --db data/workforce.db \
  --year 2024 \
  --states ALL \
  --cleanup-zips
```

`--cleanup-zips` deletes each raw state ZIP after it is processed. Your `data/downloads/` directory should remain in `.gitignore`.

## Verify

```bash
sqlite3 data/workforce.db "
SELECT year, COUNT(*) FROM acs_pums_occupation_state GROUP BY year;
SELECT year, COUNT(*) FROM acs_pums_occupation_national GROUP BY year;
SELECT year, states, rows_scanned, groups_loaded, status
FROM acs_pums_etl_releases
ORDER BY started_at DESC LIMIT 5;
"
```

Example occupation:

```sql
SELECT year, soc_code, weighted_workers, avg_age,
       bachelors_or_higher_pct, full_time_pct, avg_wage_salary
FROM acs_pums_occupation_national
WHERE soc_code = '15-2051';
```

## SOC handling

PUMS includes `SOCP`. Exact values such as `152051` are normalized to `15-2051`. Some PUMS SOCP values contain `X` or `Y` because Census combines multiple SOC occupations; these are preserved and marked `soc_is_exact = 0` rather than being forced into a BLS/O*NET occupation.

## Workforce universe

The pipeline uses `ESR IN (1,2)`, representing civilian employed people who are at work or have a job but are not at work. Population estimates use `PWGTP`. Wage/salary income uses `WAGP` adjusted by `ADJINC`.
