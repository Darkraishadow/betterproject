#!/usr/bin/env python3
"""Download NCES 2020 CIP-SOC crosswalk and 2025 IPEDS directory into workforce.db.

Run: python update_ipeds_reference_web.py
     python update_ipeds_reference_web.py --offline  # use cached/local files
     python update_ipeds_reference_web.py --refresh  # re-download even with cache

Requires: pip install pandas openpyxl requests
Does not modify the data warehouse or ipeds_completions.
"""
import argparse
import io
import sqlite3
import zipfile
from pathlib import Path

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / 'data' / 'workforce.db'
DOWNLOADS = BASE_DIR / 'data' / 'downloads'
CROSSWALK_PATH = DOWNLOADS / 'CIP2020_SOC2018_Crosswalk.xlsx'
HD_PATH = DOWNLOADS / 'hd2025.csv'
HD_ZIP_PATH = DOWNLOADS / 'HD2025.zip'
CROSSWALK_URL = 'https://nces.ed.gov/ipeds/cipcode/Files/CIP2020_SOC2018_Crosswalk.xlsx'
HD_URL = 'https://nces.ed.gov/ipeds/complete-data-files/HD2025.zip'


def find_col(df, names):
    lookup = {str(c).strip().lower(): c for c in df.columns}
    return next((lookup[n.lower()] for n in names if n.lower() in lookup), None)


def is_excel(path):
    try:
        with zipfile.ZipFile(path) as z:
            return '[Content_Types].xml' in z.namelist() and any(x.startswith('xl/') for x in z.namelist())
    except (OSError, zipfile.BadZipFile):
        return False


def is_hd_csv(path):
    try:
        cols = {c.strip().upper() for c in pd.read_csv(path, nrows=0, encoding='utf-8-sig').columns}
        return {'UNITID', 'INSTNM', 'CITY', 'STABBR'}.issubset(cols)
    except Exception:
        return False


def download(session, url, target, validator):
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + '.part')
    try:
        with session.get(url, stream=True, timeout=(20, 180)) as resp:
            resp.raise_for_status()
            with temp.open('wb') as out:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        out.write(chunk)
        if not validator(temp):
            raise RuntimeError(f'Download from {url} was not a valid {target.suffix} file')
        temp.replace(target)
        print(f'Downloaded {target.name}')
    finally:
        temp.unlink(missing_ok=True)


def valid_hd_zip(path):
    try:
        with zipfile.ZipFile(path) as z:
            return any(Path(n).name.lower() == 'hd2025.csv' for n in z.namelist())
    except (OSError, zipfile.BadZipFile):
        return False


def extract_hd_csv(zip_path, target):
    with zipfile.ZipFile(zip_path) as z:
        matches = [n for n in z.namelist() if Path(n).name.lower() == 'hd2025.csv']
        if not matches:
            raise RuntimeError('HD2025.zip does not contain hd2025.csv')
        content = z.read(matches[0])
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix('.csv.part')
    try:
        temp.write_bytes(content)
        if not is_hd_csv(temp):
            raise RuntimeError('HD2025.csv is missing expected columns')
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


def ensure_sources(offline=False, refresh=False):
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    if offline:
        if not CROSSWALK_PATH.exists() or not is_excel(CROSSWALK_PATH):
            raise RuntimeError(f'Missing or invalid local crosswalk: {CROSSWALK_PATH}')
        if not is_hd_csv(HD_PATH):
            if valid_hd_zip(HD_ZIP_PATH):
                extract_hd_csv(HD_ZIP_PATH, HD_PATH)
            else:
                raise RuntimeError(f'Missing or invalid local directory: {HD_PATH}')
        print('Using local files (--offline)')
        return

    session = requests.Session()
    session.headers.update({'User-Agent': 'BetterDecisionsETL/1.0 (academic dataset download)',
                            'Accept': 'application/zip,application/vnd.openxmlformats-officedocument.spreadsheetml.sheet,*/*'})
    if refresh or not (CROSSWALK_PATH.exists() and is_excel(CROSSWALK_PATH)):
        try:
            download(session, CROSSWALK_URL, CROSSWALK_PATH, is_excel)
        except (requests.RequestException, OSError, RuntimeError) as exc:
            if is_excel(CROSSWALK_PATH):
                print(f'Crosswalk download failed ({exc}); using existing verified file')
            else:
                raise RuntimeError(f'Crosswalk download failed and no valid cache exists: {exc}') from exc
    else:
        print('Using cached CIP-SOC crosswalk (use --refresh to re-download)')

    if refresh or not is_hd_csv(HD_PATH):
        try:
            if refresh or not valid_hd_zip(HD_ZIP_PATH):
                download(session, HD_URL, HD_ZIP_PATH, valid_hd_zip)
            else:
                print('Using cached HD2025.zip')
            extract_hd_csv(HD_ZIP_PATH, HD_PATH)
            print('Prepared hd2025.csv')
        except (requests.RequestException, OSError, RuntimeError, zipfile.BadZipFile) as exc:
            if is_hd_csv(HD_PATH):
                print(f'HD2025 download failed ({exc}); using existing verified CSV')
            else:
                raise RuntimeError(f'HD2025 download failed and no valid cache exists: {exc}') from exc
    else:
        print('Using cached hd2025.csv (use --refresh to re-download)')


def prepare_crosswalk():
    cw = pd.read_excel(CROSSWALK_PATH, sheet_name='CIP-SOC', dtype=str)
    cw.columns = [str(c).strip() for c in cw.columns]
    soc = find_col(cw, ['SOC2018Code', 'SOC2018 Code', 'SOC Code'])
    soc_title = find_col(cw, ['SOC2018Title', 'SOC2018 Title', 'SOC Title'])
    cip = find_col(cw, ['CIP2020Code', 'CIP2020 Code', 'CIP Code'])
    cip_title = find_col(cw, ['CIP2020Title', 'CIP2020 Title', 'CIP Title'])
    if soc is None or cip is None:
        raise RuntimeError(f'Cannot identify SOC/CIP columns: {list(cw.columns)}')
    out = pd.DataFrame({'soc_code': cw[soc].str.strip(),
                        'soc_title': cw[soc_title].str.strip() if soc_title else None,
                        'cip_code': cw[cip].str.strip(),
                        'cip_title': cw[cip_title].str.strip() if cip_title else None})
    out = out.replace('', pd.NA).dropna(subset=['soc_code', 'cip_code']).drop_duplicates()
    if out.empty:
        raise RuntimeError('Crosswalk is empty; refusing to replace database')
    return out


def prepare_institutions():
    hd = pd.read_csv(HD_PATH, dtype=str, low_memory=False, encoding='utf-8-sig')
    hd.columns = [str(c).strip() for c in hd.columns]
    columns = {k: find_col(hd, [k]) for k in ['UNITID', 'INSTNM', 'CITY', 'STABBR', 'CBSA']}
    missing = [k for k in ['UNITID', 'INSTNM', 'CITY', 'STABBR'] if columns[k] is None]
    if missing:
        raise RuntimeError(f'HD2025 missing required columns: {missing}')
    out = pd.DataFrame({'unitid': hd[columns['UNITID']].str.strip(),
                        'institution_name': hd[columns['INSTNM']].str.strip(),
                        'city': hd[columns['CITY']].str.strip(),
                        'state_abbr': hd[columns['STABBR']].str.strip(),
                        'cbsa_code': hd[columns['CBSA']].str.strip() if columns['CBSA'] else None})
    out = out.replace('', pd.NA).dropna(subset=['unitid']).drop_duplicates(subset=['unitid'])
    if out.empty:
        raise RuntimeError('HD2025 institutions are empty; refusing to replace database')
    return out


def load_database(cw, institutions, db_path):
    if not db_path.is_file():
        raise FileNotFoundError(f'Existing database not found: {db_path}')
    with sqlite3.connect(db_path) as conn:
        # Build both replacement tables first; replace together, not one at a time.
        cw.to_sql('_stg_cip_soc_crosswalk', conn, if_exists='replace', index=False)
        institutions.to_sql('_stg_ipeds_institutions', conn, if_exists='replace', index=False)
        try:
            conn.execute('BEGIN IMMEDIATE')
            conn.execute('DROP TABLE IF EXISTS cip_soc_crosswalk')
            conn.execute('ALTER TABLE _stg_cip_soc_crosswalk RENAME TO cip_soc_crosswalk')
            conn.execute('DROP TABLE IF EXISTS ipeds_institutions')
            conn.execute('ALTER TABLE _stg_ipeds_institutions RENAME TO ipeds_institutions')
            conn.execute('CREATE INDEX IF NOT EXISTS idx_cw_soc ON cip_soc_crosswalk(soc_code)')
            conn.execute('CREATE INDEX IF NOT EXISTS idx_cw_cip ON cip_soc_crosswalk(cip_code)')
            conn.execute('CREATE INDEX IF NOT EXISTS idx_inst_unitid ON ipeds_institutions(unitid)')
            conn.execute('CREATE INDEX IF NOT EXISTS idx_inst_cbsa ON ipeds_institutions(cbsa_code)')
            conn.commit()
        except Exception:
            conn.rollback()
            raise
    print(f'cip_soc_crosswalk: {len(cw):,} rows')
    print(f'ipeds_institutions: {len(institutions):,} rows')
    print('Coverage for your four target SOC codes:')
    for soc in ['15-1252', '29-1141', '13-2011', '17-2051']:
        print(f'  {soc}: {cw.loc[cw.soc_code == soc, "cip_code"].nunique()} CIP programs')
    print('Done. ipeds_completions was not changed.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline', action='store_true', help='Only use downloaded local files')
    parser.add_argument('--refresh', action='store_true', help='Download fresh copies even if cached')
    parser.add_argument('--db', type=Path, default=DB_PATH)
    args = parser.parse_args()
    if args.offline and args.refresh:
        parser.error('--offline and --refresh cannot be combined')
    ensure_sources(offline=args.offline, refresh=args.refresh)
    load_database(prepare_crosswalk(), prepare_institutions(), args.db)


if __name__ == '__main__':
    main()
