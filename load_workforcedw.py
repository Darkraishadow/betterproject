"""Load an empty, SQL-created 11-table Better Decisions warehouse.

Create the warehouse with workforcedw_schema.sql first, then run:
    python load_workforcedw.py

Uses the latest available year independently for each source. National
projections retain the schema's 2025–2035 fields; California uses the latest
release available for its 2024–2034 period.

This loader does not create tables or views. It stages a copy of the empty
warehouse and replaces the destination only after loading and FK validation.
Four primary occupations are selectable. Source-linked related careers are
stored as supporting records. Full-source reference data is used temporarily to calculate aging,
demand, concentration and alternative talent-pool benchmark results;
only related supporting careers, rather than all reference careers, are stored. The source is read-only. pandas is required.
"""
import argparse
from contextlib import closing
import math
import os
import re
import sqlite3
import tempfile
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
TARGETS = {
    '15-1252': ('Software Developers', '15-1252.00', 'Software developers'),
    '29-1141': ('Registered Nurses', '29-1141.00', 'Registered nurses'),
    '13-2011': ('Accountants and Auditors', '13-2011.00', 'Accountants and auditors'),
    '17-2051': ('Civil Engineers', '17-2051.00', 'Civil engineers'),
}
TABLES = {
    'dim_occupation', 'dim_onet_occupation', 'dim_geography', 'dim_cip_program', 'dim_institution',
    'fact_occupation_outlook', 'fact_labor_market', 'fact_onet_requirements',
    'bridge_related_occupation', 'bridge_cip_soc', 'fact_ipeds_completions',
}
EP_TABLE = 'bls_ep_1_2_occupational_projections'
EP_CODE = 'c_2025_national_employment_matrix_code'
EP_TITLE = 'c_2025_national_employment_matrix_title'
EP_FIELDS = {
    'employment_2025': 'employment_2025',
    'employment_2035': 'employment_2035',
    'employment_change_percent': 'employment_change_percent_2025_35',
    'annual_openings': 'occupational_openings_2025_35_annual_average',
    'median_annual_wage': 'median_annual_wage_dollars_2025',
    'typical_education': 'typical_education_needed_for_entry',
}
AGES = ['age_16_19_thousands', 'age_20_24_thousands', 'age_25_34_thousands',
        'age_35_44_thousands', 'age_45_54_thousands', 'age_55_64_thousands',
        'age_65_plus_thousands']
OEWS_FIELDS = {
    'total_employment': 'TOT_EMP', 'jobs_per_1000': 'JOBS_1000',
    'location_quotient': 'LOC_QUOTIENT', 'annual_mean': 'A_MEAN',
    'annual_median': 'A_MEDIAN', 'annual_pct25': 'A_PCT25',
    'annual_pct75': 'A_PCT75', 'annual_pct90': 'A_PCT90',
}
CA_FIELDS = ['soc_level', 'employment_base_year', 'employment_target_year',
             'employment_numeric_change', 'employment_percent_change', 'exits',
             'transfers', 'total_job_openings', 'projection_base_year',
             'projection_target_year', 'release_year', 'source']


def text(value):
    if value is None or pd.isna(value):
        return None
    result = str(value).strip()
    return result or None


def code(value):
    value = text(value)
    if value and re.fullmatch(r'\d+\.0', value):
        value = value[:-2]
    return value


def number(value):
    value = text(value)
    if value is None or value.upper() in {'', '*', '**', '#', '(X)', 'N/A', 'NA',
                                          'NAN', 'NULL', 'NONE', '-', '—', '–'}:
        return None
    value = value.replace(',', '').replace('$', '').rstrip('%').strip()
    try:
        result = float(value)
    except ValueError as exc:
        raise ValueError(f'Unrecognized numeric source value: {value!r}') from exc
    return result if math.isfinite(result) else None


def integer(value):
    value = number(value)
    if value is None:
        return None
    if value != int(value):
        raise ValueError(f'Expected an integer, received {value}')
    return int(value)


def soc(value):
    value = text(value)
    if not value or not re.fullmatch(r'\d{2}-\d{4}', value):
        raise ValueError(f'Invalid SOC code: {value!r}')
    return value


def onet(value):
    value = text(value)
    if not value or not re.fullmatch(r'\d{2}-\d{4}\.\d{2}', value):
        raise ValueError(f'Invalid O*NET code: {value!r}')
    return value


def cip(value, *, strict=True):
    value = text(value)
    if not value:
        return None
    match = re.fullmatch(r'(\d{1,2})\.(\d{1,4})', value)
    if not match:
        if strict:
            raise ValueError(f'Invalid CIP code in the project crosswalk: {value!r}')
        return None
    return match[1].zfill(2) + '.' + match[2].ljust(4, '0')


def cbsa(value):
    value = code(value)
    # IPEDS negative codes mean that the institution has no applicable CBSA.
    if value is None or value in {'-1', '-2', '-3', '0', '00000'}:
        return None
    if not re.fullmatch(r'\d{1,5}', value):
        raise ValueError(f'Invalid institution CBSA code: {value!r}')
    return value.zfill(5)


def area(value, area_type=None):
    value = code(value)
    if value is None:
        raise ValueError('OEWS has a missing area code.')
    if code(area_type) == '1' and value.isdigit():
        return value.zfill(7)
    if code(area_type) == '2' and value.isdigit():
        return value.zfill(7)
    if code(area_type) == '4' and value.isdigit():
        return value.zfill(5)
    return value


def read_source(conn, name, required=(), year=None, optional=False):
    exists = conn.execute("SELECT 1 FROM source.sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()
    if not exists:
        if optional:
            print(f'NOTE: optional source {name} is absent.')
            return pd.DataFrame()
        raise RuntimeError(f'Missing source table: {name}')
    columns = {r[1] for r in conn.execute(f'PRAGMA source.table_info("{name}")')}
    missing = set(required) - columns
    if year is not None:
        missing |= {'year'} - columns
    if missing:
        raise RuntimeError(f'{name}: missing source columns {sorted(missing)}')
    query = f'SELECT * FROM source."{name}"'
    params = ()
    if year is not None:
        query += ' WHERE CAST(year AS INTEGER)=?'
        params = (year,)
    frame = pd.read_sql_query(query, conn, params=params)
    if frame.empty and not optional:
        raise RuntimeError(f'{name}: no rows' + (f' for year {year}' if year is not None else ''))
    return frame


def upsert(conn, table, keys, values):
    """Update only fields from this source; do not replace another source's row."""
    columns = list(values)
    quoted = ','.join(f'"{c}"' for c in columns)
    conflict = ','.join(f'"{k}"' for k in keys)
    changes = ','.join(f'"{c}"=excluded."{c}"' for c in columns if c not in keys)
    action = 'DO UPDATE SET ' + changes if changes else 'DO NOTHING'
    conn.execute(f'INSERT INTO "{table}" ({quoted}) VALUES ({",".join("?" for _ in columns)}) '
                 f'ON CONFLICT ({conflict}) {action}', [values[c] for c in columns])


def unique_records(records, key, label):
    """Accept exact duplicate source rows; reject conflicting values at one grain."""
    result = {}
    for row in records:
        k = tuple(row[c] for c in key)
        if k in result and result[k] != row:
            raise RuntimeError(f'{label}: conflicting rows for {k}')
        result[k] = row
    return list(result.values())


def latest_year(conn, table):
    exists = conn.execute("SELECT 1 FROM source.sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
    if not exists:
        raise RuntimeError(f'Missing source table: {table}')
    columns = {r[1] for r in conn.execute(f'PRAGMA source.table_info("{table}")')}
    if 'year' not in columns:
        raise RuntimeError(f'{table}: missing source column year')
    year = conn.execute(f'SELECT MAX(CAST(year AS INTEGER)) FROM source."{table}" WHERE CAST(year AS INTEGER)>0').fetchone()[0]
    if year is None:
        raise RuntimeError(f'{table}: no valid source years.')
    return int(year)


def latest_release(frame, name):
    years = pd.to_numeric(frame['release_year'], errors='coerce')
    year = years.max()
    if pd.isna(year) or year % 1 != 0:
        raise RuntimeError(f'{name}: no valid release year.')
    return frame[years.eq(year)].copy()


def prepare_sources(conn):
    data = {}
    data['oews_year'] = latest_year(conn, 'bls_oews_area')
    data['oews'] = read_source(conn, 'bls_oews_area',
        ['AREA', 'AREA_TITLE', 'AREA_TYPE', 'PRIM_STATE', 'OCC_CODE', 'OCC_TITLE', *OEWS_FIELDS.values()], data['oews_year'])
    data['ep'] = read_source(conn, EP_TABLE, [EP_CODE, EP_TITLE, *EP_FIELDS.values()])
    data['cps_year'] = latest_year(conn, 'bls_cps_11b_occupation_age')
    data['cps'] = read_source(conn, 'bls_cps_11b_occupation_age', ['occupation', 'total_employed_thousands', *AGES, 'median_age'], data['cps_year'])
    data['onet'] = read_source(conn, 'onet_occupation_data', ['onet_soc_code', 'description'])
    targets = tuple(v[1] for v in TARGETS.values())
    # Only the four displayed occupations need O*NET ratings and relation lists.
    for name, columns in {
        'onet_essential_skills': ['onet_soc_code', 'element_id', 'element_name', 'scale_id', 'data_value'],
        'onet_knowledge': ['onet_soc_code', 'element_id', 'element_name', 'scale_id', 'data_value'],
        'onet_software_skills': ['onet_soc_code', 'workplace_example', 'element_id', 'element_name', 'hot_technology', 'in_demand'],
        'onet_related_occupations': ['onet_soc_code', 'related_onet_soc_code', 'related_title', 'relatedness_tier', 'index'],
    }.items():
        exists = conn.execute("SELECT 1 FROM source.sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()
        if not exists:
            raise RuntimeError(f'Missing source table: {name}')
        available = {r[1] for r in conn.execute(f'PRAGMA source.table_info("{name}")')}
        if set(columns) - available:
            raise RuntimeError(f'{name}: missing columns {sorted(set(columns)-available)}')
        data[name] = pd.read_sql_query(f'SELECT * FROM source."{name}" WHERE onet_soc_code IN ({",".join("?" for _ in targets)})', conn, params=targets)
    data['crosswalk'] = read_source(conn, 'cip_soc_crosswalk', ['soc_code', 'cip_code', 'cip_title'])
    data['ipeds_year'] = latest_year(conn, 'ipeds_completions')
    data['completions'] = read_source(conn, 'ipeds_completions',
        ['unitid', 'cip_code', 'award_level', 'major_number', 'completions_total', 'academic_period'], data['ipeds_year'])
    data['institutions'] = read_source(conn, 'ipeds_institutions', ['unitid', 'institution_name', 'city', 'state_abbr', 'cbsa_code'])
    if 'year' in data['institutions'].columns:
        institution_year = latest_year(conn, 'ipeds_institutions')
        data['institutions'] = data['institutions'][pd.to_numeric(data['institutions']['year'], errors='coerce').eq(institution_year)]
        if data['institutions'].empty:
            raise RuntimeError('IPEDS institutions: no rows in the latest release.')
    ai = read_source(conn, 'bls_ai_exposure',
        ['2025_national_employment_matrix_code', '2025_national_employment_matrix_title', 'relative_ai_exposure',
         'projection_base_year', 'projection_target_year', 'release_year', 'source'], optional=True)
    if not ai.empty:
        ai = latest_release(ai, 'AI exposure')
    data['ai'] = ai
    ca = read_source(conn, 'california_employment_projections',
        ['soc_code', *CA_FIELDS])
    ca = ca[pd.to_numeric(ca['projection_base_year'], errors='coerce').eq(2024)
            & pd.to_numeric(ca['projection_target_year'], errors='coerce').eq(2034)]
    if ca.empty:
        raise RuntimeError('California projections: no rows for the app period 2024–2034.')
    data['ca'] = latest_release(ca, 'California projections')
    print(f"Source years: OEWS {data['oews_year']}, CPS {data['cps_year']}, IPEDS completions {data['ipeds_year']}.")
    # Save calculation references before restricting the records to be stored.
    data['reference_oews'] = data['oews'].copy()
    data['reference_ep'] = data['ep'].copy()
    data['reference_related'] = data['onet_related_occupations'].copy()
    restrict_scope(data)
    return data


def restrict_scope(data):
    """Four main jobs; related careers are permitted only as supporting data."""
    selected = {info[1] for info in TARGETS.values()}
    related = data['onet_related_occupations']
    data['onet_related_occupations'] = related[related['onet_soc_code'].astype('string').str.strip().isin(selected)].copy()
    required_codes = selected | {onet(c) for c in data['onet_related_occupations']['related_onet_soc_code']}
    support_soc = set(TARGETS) | {c[:7] for c in required_codes}
    for key,column,allowed in [('oews','OCC_CODE',support_soc),('ep',EP_CODE,support_soc),
                                ('ai','2025_national_employment_matrix_code',set(TARGETS)),
                                ('ca','soc_code',set(TARGETS))]:
        frame = data[key]
        if column in frame.columns:
            data[key] = frame[frame[column].astype('string').str.strip().isin(allowed)].copy()
    for key in ['oews','ep','ca']:
        if data[key].empty:
            raise RuntimeError(f'{key}: no source data for the project occupations.')
    catalog_codes = required_codes | {s+'.00' for s in support_soc}
    data['onet'] = data['onet'][data['onet']['onet_soc_code'].astype('string').str.strip().isin(catalog_codes)].copy()
    data['required_onet_codes'] = required_codes
    # Keep all CPS rows as the calculation reference; store aging profiles only for TARGETS.


def load_dimensions(conn, data):
    catalog = {onet(r['onet_soc_code']): r for r in data['onet'].to_dict('records')}
    titles = {s:t[0] for s,t in TARGETS.items()}
    for name,col,titlecol in [('ep',EP_CODE,EP_TITLE),('oews','OCC_CODE','OCC_TITLE')]:
        for row in data[name].to_dict('records'):
            if text(row[col]):
                titles.setdefault(soc(row[col]),text(row[titlecol]))
    for o in data['required_onet_codes']:
        titles.setdefault(o[:7],text(catalog.get(o[:7]+'.00',{}).get('title')) or o[:7])
    for s,title in titles.items():
        upsert(conn,'dim_occupation',['soc_code'],dict(soc_code=s,occupation_title=title,
            description=text(catalog.get(s+'.00',{}).get('description')),is_primary=int(s in TARGETS)))
    keys = dict(conn.execute('SELECT soc_code,occupation_key FROM dim_occupation'))
    for o in sorted(data['required_onet_codes'] | set(catalog)):
        if o[:7] not in keys:
            continue
        row = catalog.get(o,{})
        upsert(conn,'dim_onet_occupation',['onet_soc_code'],dict(occupation_key=keys[o[:7]],
            onet_soc_code=o,description=text(row.get('description'))))
    geographies = {}
    for row in data['oews'].to_dict('records'):
        a = area(row['AREA'], row['AREA_TYPE'])
        geographies.setdefault(a, dict(area_code=a, area_title=text(row['AREA_TITLE']),
                               area_type=code(row['AREA_TYPE']), prim_state=text(row['PRIM_STATE'])))
    geographies['0600000'] = dict(area_code='0600000', area_title='California', area_type='2', prim_state='CA')
    for value in geographies.values():
        upsert(conn, 'dim_geography', ['area_code'], value)


def load_labor_market(conn, data):
    year = data['oews_year']
    occ = dict(conn.execute('SELECT soc_code,occupation_key FROM dim_occupation'))
    geo = dict(conn.execute('SELECT area_code,geography_key FROM dim_geography'))
    records = []
    for row in data['oews'].to_dict('records'):
        if text(row['OCC_CODE']) is None:
            continue
        s = soc(row['OCC_CODE']); a = area(row['AREA'], row['AREA_TYPE'])
        values = {k: (number(row[v]) if s in TARGETS else reference_number(row[v])) for k,v in OEWS_FIELDS.items()}
        payload = dict(occupation_key=occ[s], geography_key=geo[a],
                       scoring_total_employment=values['total_employment'],
                       scoring_location_quotient=values['location_quotient'],
                       scoring_annual_median=values['annual_median'],
                       scoring_source_year=year, has_oews_scoring=1)
        if s in TARGETS:
            payload.update(values, source_year=year, has_oews_data=1)
        records.append(payload)
    for payload in unique_records(records, ['occupation_key', 'geography_key'], 'OEWS'):
        upsert(conn, 'fact_labor_market', ['occupation_key', 'geography_key'], payload)


def category(score):
    if pd.isna(score):
        return None
    return 'Low' if score < 25 else 'Moderate' if score < 50 else 'High' if score < 75 else 'Very High'


def calculate_cps_aging(frame):
    """Calculate against all CPS reference rows before selecting project jobs."""
    cps = frame.copy()
    for col in ['total_employed_thousands', *AGES, 'median_age']:
        cps[col] = cps[col].map(number).astype(float)
    denominator = cps['total_employed_thousands'].where(cps['total_employed_thousands'] > 0)
    cps['pct_55_plus'] = (cps['age_55_64_thousands']+cps['age_65_plus_thousands'])/denominator*100
    cps['pct_65_plus'] = cps['age_65_plus_thousands']/denominator*100
    cps['aging_score'] = (.60*cps['pct_55_plus'].rank(pct=True)+.25*cps['pct_65_plus'].rank(pct=True)
                          +.15*cps['median_age'].rank(pct=True))*100
    cps['aging_category'] = cps['aging_score'].map(category)
    return cps


def load_outlook(conn, data):
    keys = dict(conn.execute('SELECT soc_code,occupation_key FROM dim_occupation'))
    projections = {}
    for row in data['ep'].to_dict('records'):
        if text(row[EP_CODE]) is None:
            continue
        s = soc(row[EP_CODE])
        payload = dict(occupation_key=keys[s],
                       scoring_growth=number(row[EP_FIELDS['employment_change_percent']]),
                       has_projection_scoring=1)
        if s in projections and projections[s] != row:
            raise RuntimeError(f'Conflicting national projection rows for {s}')
        projections[s] = row
        upsert(conn, 'fact_occupation_outlook', ['occupation_key'], payload)
    cps = calculate_cps_aging(data['cps'])
    for s, (_, _, cps_title) in TARGETS.items():
        payload = {'occupation_key': keys[s]}
        p = projections.get(s)
        if p:
            for dest, source in EP_FIELDS.items():
                payload[dest] = text(p[source]) if dest == 'typical_education' else number(p[source])
        matched = cps[cps['occupation'].astype(str).str.strip().str.casefold().eq(cps_title.casefold())]
        if len(matched) > 1:
            raise RuntimeError(f'CPS has multiple title matches for {s}: {cps_title}')
        if not matched.empty:
            row = matched.iloc[0]
            for col in ['total_employed_thousands', *AGES, 'pct_55_plus', 'pct_65_plus', 'median_age', 'aging_score']:
                payload[col] = number(row[col])
            payload.update(aging_category=text(row['aging_category']), cps_year=data['cps_year'])
        else:
            print(f'NOTE: no CPS title match for {s}; national projections are still retained.')
        if p or not matched.empty:
            payload['has_outlook_data'] = 1
            upsert(conn, 'fact_occupation_outlook', ['occupation_key'], payload)
        else:
            print(f'NOTE: no national outlook source record for {s}.')
    rows = []
    for row in data['ai'].to_dict('records'):
        if text(row['2025_national_employment_matrix_code']) is None:
            continue
        s = soc(row['2025_national_employment_matrix_code'])
        rows.append(dict(occupation_key=keys[s], ai_occupation_title=text(row['2025_national_employment_matrix_title']),
                         relative_ai_exposure=text(row['relative_ai_exposure']),
                         ai_projection_base_year=integer(row['projection_base_year']),
                         ai_projection_target_year=integer(row['projection_target_year']),
                         ai_release_year=integer(row['release_year']), ai_source=text(row['source']), has_ai_exposure=1))
    for payload in unique_records(rows, ['occupation_key'], 'AI exposure'):
        upsert(conn, 'fact_occupation_outlook', ['occupation_key'], payload)


def load_onet(conn, data):
    for table, typ in [('onet_essential_skills', 'Skill'), ('onet_knowledge', 'Knowledge')]:
        rows = []
        for row in data[table].to_dict('records'):
            if any((text(row.get(flag)) or 'N').upper() == 'Y' for flag in ['not_relevant', 'recommend_suppress']):
                continue
            if not text(row['element_id']) or not text(row['scale_id']):
                raise RuntimeError(f'{table}: rating row has no element or scale.')
            rows.append(dict(onet_soc_code=onet(row['onet_soc_code']), requirement_type=typ,
                             element_id=text(row['element_id']), element_name=text(row['element_name']),
                             scale_id=text(row['scale_id']), data_value=number(row['data_value'])))
        for payload in unique_records(rows, ['onet_soc_code','requirement_type','element_id','scale_id'], table):
            upsert(conn, 'fact_onet_requirements', ['onet_soc_code','requirement_type','element_id','scale_id'], payload)
    # Software has no rating scale. Generated keys retain every source example.
    for row in data['onet_software_skills'].to_dict('records'):
        conn.execute('''INSERT INTO fact_onet_requirements
            (onet_soc_code,requirement_type,element_id,element_name,workplace_example,hot_technology,in_demand)
            VALUES (?,'Software',?,?,?,?,?)''',
            (onet(row['onet_soc_code']), text(row['element_id']), text(row['element_name']),
             text(row['workplace_example']), text(row['hot_technology']), text(row['in_demand'])))
    rows = [dict(onet_soc_code=onet(r['onet_soc_code']), related_onet_soc_code=onet(r['related_onet_soc_code']),
                 related_title=text(r['related_title']), relatedness_tier=text(r['relatedness_tier']),
                 related_index=integer(r['index'])) for r in data['onet_related_occupations'].to_dict('records')]
    for payload in unique_records(rows, ['onet_soc_code','related_onet_soc_code'], 'O*NET related occupations'):
        upsert(conn, 'bridge_related_occupation', ['onet_soc_code','related_onet_soc_code'], payload)


def load_education(conn, data):
    year = data['ipeds_year']
    keys = dict(conn.execute('SELECT soc_code,occupation_key FROM dim_occupation'))
    for row in data['crosswalk'].to_dict('records'):
        s = text(row['soc_code'])
        if s not in TARGETS:
            continue
        c = cip(row['cip_code'])
        if c is None:
            raise RuntimeError('CIP crosswalk contains a missing program code.')
        conn.execute('INSERT INTO dim_cip_program(cip_code,cip_title) VALUES (?,?) ON CONFLICT(cip_code) DO NOTHING', (c,text(row['cip_title'])))
        ck = conn.execute('SELECT cip_key FROM dim_cip_program WHERE cip_code=?', (c,)).fetchone()[0]
        upsert(conn, 'bridge_cip_soc', ['occupation_key','cip_key'], dict(occupation_key=keys[s],cip_key=ck))
    programs = dict(conn.execute('SELECT cip_code,cip_key FROM dim_cip_program'))
    eligible = []
    skipped_program_rows = 0
    for row in data['completions'].to_dict('records'):
        if code(row['award_level']) != '5' or code(row['major_number']) != '1':
            continue
        # The full IPEDS file also includes aggregate/non-program codes (e.g. 99).
        # Only normalized programs in the four-occupation crosswalk belong here.
        c = cip(row['cip_code'], strict=False)
        if c not in programs:
            skipped_program_rows += 1
            continue
        unit = code(row['unitid']); period = text(row['academic_period'])
        if not unit or not period:
            raise RuntimeError('IPEDS completions require UNITID and academic_period.')
        eligible.append((unit,c,period,number(row['completions_total'])))
    if skipped_program_rows:
        print(f'Skipped {skipped_program_rows:,} IPEDS completion rows outside the mapped project programs.')
    needed = {r[0] for r in eligible}
    institutions = []
    for row in data['institutions'].to_dict('records'):
        unit = code(row['unitid'])
        if unit in needed:
            institutions.append(dict(unitid=unit,institution_name=text(row['institution_name']),city=text(row['city']),
                                     state_abbr=text(row['state_abbr']),cbsa_code=cbsa(row['cbsa_code'])))
    institutions = unique_records(institutions, ['unitid'], 'IPEDS institutions')
    found = {r['unitid'] for r in institutions}
    if needed - found:
        raise RuntimeError(f'IPEDS institution records missing for UNITIDs: {sorted(needed-found)[:10]}')
    for payload in institutions:
        c = payload['cbsa_code']
        if c:
            conn.execute('''INSERT INTO dim_geography(area_code,area_title,area_type,prim_state)
                VALUES (?,?,'4',?) ON CONFLICT(area_code) DO NOTHING''', (c,'CBSA '+c,payload['state_abbr']))
        upsert(conn, 'dim_institution', ['unitid'], payload)
    inst = dict(conn.execute('SELECT unitid,institution_key FROM dim_institution'))
    grouped = {}
    for unit,c,period,value in eligible:
        k = (inst[unit],programs[c],period)
        grouped.setdefault(k,[]).append(value)
    for (ik,ck,period),values in grouped.items():
        valid = [v for v in values if v is not None]
        upsert(conn, 'fact_ipeds_completions', ['institution_key','cip_key','academic_period'],
               dict(institution_key=ik,cip_key=ck,academic_period=period,completions_total=sum(valid) if valid else None,source_year=year))


def load_california(conn, data):
    occ = dict(conn.execute('SELECT soc_code,occupation_key FROM dim_occupation'))
    geo = conn.execute("SELECT geography_key FROM dim_geography WHERE area_code='0600000'").fetchone()[0]
    rows = []
    strings = {'source'}
    for row in data['ca'].to_dict('records'):
        s = soc(row['soc_code']); base = integer(row['projection_base_year']); target = integer(row['projection_target_year'])
        level = integer(row['soc_level'])
        if (base,target) != (2024,2034) or level not in {1,2,3,4}:
            raise RuntimeError('California rows must use the app period 2024–2034 and SOC level 1–4.')
        payload = dict(occupation_key=occ[s],geography_key=geo,has_california_projections=1)
        for col in CA_FIELDS:
            if col in strings:
                payload[col] = text(row[col])
            elif col in {'soc_level','projection_base_year','projection_target_year','release_year'}:
                payload[col] = integer(row[col])
            else:
                payload[col] = number(row[col])
        rows.append(payload)
    for payload in unique_records(rows, ['occupation_key','geography_key'], 'California projections'):
        upsert(conn, 'fact_labor_market', ['occupation_key','geography_key'], payload)


def reference_number(value):
    # Suppressed or malformed reference values are missing comparison inputs.
    # Displayed project measures are still validated strictly by their loaders.
    try:
        return number(value)
    except ValueError:
        return None


def reference_percentile(values, value):
    series = pd.to_numeric(pd.Series(values), errors='coerce').dropna()
    if value is None or pd.isna(value) or series.empty:
        return None
    return float((series <= float(value)).mean()*100)


def reference_rank(series, higher=True):
    series = pd.to_numeric(series, errors='coerce')
    n = int(series.notna().sum())
    if n <= 1:
        return series.map(lambda x: 100.0 if pd.notna(x) else float('nan'))
    ranked = series.rank(pct=True,method='average')*100
    return ranked if higher else 100-ranked+100/n


def reference_talent_score(rel, metro, growth, target_wage):
    if rel.empty:
        return None,0
    rel = rel.copy()
    rel['soc_code'] = rel['related_onet_soc_code'].astype(str).str.split('.').str[0]
    rel['index'] = rel['index'].map(reference_number)
    rel = rel.merge(metro[['soc_code','TOT_EMP','LOC_QUOTIENT','A_MEDIAN']],on='soc_code',how='left')
    rel = rel.merge(growth,on='soc_code',how='left')
    rel['similarity'] = reference_rank(rel['index'],False)
    rel['employment'] = reference_rank(rel['TOT_EMP'])
    rel['concentration'] = reference_rank(rel['LOC_QUOTIENT'])
    rel['inverse_growth'] = reference_rank(rel['projected_growth'],False)
    def fit(wage):
        if target_wage is None or pd.isna(target_wage) or target_wage == 0 or pd.isna(wage):
            return float('nan')
        return min(100,max(0,100-abs(target_wage-wage)/target_wage*100))
    rel['fit'] = rel['A_MEDIAN'].map(fit)
    weights = {'similarity':.40,'employment':.25,'concentration':.15,'fit':.10,'inverse_growth':.10}
    scores = []
    for row in rel.to_dict('records'):
        available = [(row[c],w) for c,w in weights.items() if pd.notna(row[c])]
        if available:
            scores.append(sum(v*w for v,w in available)/sum(w for _,w in available))
    return (float(max(scores)),len(scores)) if scores else (None,0)


def load_indicator_benchmarks(conn, data):
    """Store full-reference indicator results for the four primary jobs."""
    ep = data['reference_ep'].copy()
    ep['soc_code'] = ep[EP_CODE].astype('string').str.strip()
    ep = ep[ep['soc_code'].notna()].copy()
    ep['growth'] = ep[EP_FIELDS['employment_change_percent']].map(reference_number)
    ep['openings'] = ep[EP_FIELDS['annual_openings']].map(reference_number)
    growth = ep[['soc_code','growth']].rename(columns={'growth':'projected_growth'})
    if growth['soc_code'].duplicated().any():
        raise RuntimeError('Projection reference has duplicate SOC rows; benchmark results would be ambiguous.')
    rows = conn.execute('''SELECT d.occupation_key,d.soc_code,f.employment_change_percent,f.annual_openings
        FROM dim_occupation d JOIN fact_occupation_outlook f USING (occupation_key)''').fetchall()
    for key,soc,growth_value,openings in rows:
        conn.execute('UPDATE fact_occupation_outlook SET growth_percentile=?,openings_percentile=? WHERE occupation_key=?',
            (reference_percentile(ep['growth'],growth_value),reference_percentile(ep['openings'],openings),key))
    reference = data['reference_oews'].copy()
    reference['soc_code'] = reference['OCC_CODE'].astype('string').str.strip()
    reference = reference[reference['soc_code'].notna()].copy()
    reference['area_code'] = [area(a,t) for a,t in zip(reference['AREA'],reference['AREA_TYPE'])]
    for col in ['TOT_EMP','LOC_QUOTIENT','A_MEDIAN']:
        reference[col] = reference[col].map(reference_number)
    if reference.duplicated(['area_code','soc_code']).any():
        raise RuntimeError('OEWS reference has duplicate area/SOC rows; benchmark results would be ambiguous.')
    groups = {a:frame for a,frame in reference.groupby('area_code')}
    national = reference[(reference['AREA_TYPE'].map(code)=='1')
                         | reference['AREA_TITLE'].fillna('').astype(str).str.lower().isin(['u.s.','united states','national'])]
    national_wages = dict(zip(national['soc_code'],national['A_MEDIAN']))
    relations = data['reference_related']
    targets = conn.execute('''SELECT f.occupation_key,f.geography_key,d.soc_code,n.onet_soc_code,
        g.area_code,f.location_quotient,f.annual_median,f.source_year
        FROM fact_labor_market f JOIN dim_occupation d USING (occupation_key)
        JOIN dim_geography g USING (geography_key)
        JOIN dim_onet_occupation n ON n.occupation_key=d.occupation_key AND n.onet_soc_code=d.soc_code || '.00'
        WHERE f.has_oews_data=1''').fetchall()
    for key,gkey,soc,oncode,acode,lq,wage,stored_year in targets:
        if stored_year != data['oews_year']:
            raise RuntimeError(f'OEWS benchmark year does not match stored year for {soc} in {acode}.')
        metro = groups.get(acode)
        if metro is None:
            raise RuntimeError(f'No OEWS source reference for stored area {acode}.')
        rel = relations[relations['onet_soc_code'].astype(str).str.strip().eq(oncode)].copy()
        target_wage = wage if wage is not None and pd.notna(wage) else national_wages.get(soc)
        best,count = reference_talent_score(rel,metro,growth,target_wage)
        conn.execute('''UPDATE fact_labor_market SET location_quotient_percentile=?,
            alternative_talent_pool_score=?,alternative_talent_pool_reference_count=?,indicator_reference_year=?
            WHERE occupation_key=? AND geography_key=?''',
            (reference_percentile(metro['LOC_QUOTIENT'],lq),best,count,data['oews_year'],key,gkey))


def validate_empty_schema(conn):
    actual = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
    if actual != TABLES or conn.execute("SELECT 1 FROM sqlite_master WHERE type='view'").fetchone():
        raise RuntimeError('Destination must use the current 11-table schema with no views. '
                           'Create a new empty workforcedw.db with workforcedw_schema.sql first.')
    if 'is_primary' not in {r[1] for r in conn.execute('PRAGMA table_info(dim_occupation)')}:
        raise RuntimeError('Destination needs the new primary/supporting occupation schema.')
    for table,required in {'fact_occupation_outlook': {'growth_percentile','openings_percentile'}, 'fact_labor_market': {'location_quotient_percentile','alternative_talent_pool_score','indicator_reference_year','has_california_projections','projection_base_year','projection_target_year','total_job_openings'}}.items():
        if not required <= {r[1] for r in conn.execute(f'PRAGMA table_info({table})')}:
            raise RuntimeError('Destination needs the updated indicator benchmark columns. Use the latest SQL schema.')
    columns = {r[1] for r in conn.execute('PRAGMA table_info(fact_onet_requirements)')}
    if not {'requirement_key','requirement_type','workplace_example','in_demand'} <= columns:
        raise RuntimeError('Destination has an older O*NET requirements schema.')
    populated = [t for t in sorted(TABLES) if conn.execute(f'SELECT 1 FROM "{t}" LIMIT 1').fetchone()]
    if populated:
        raise RuntimeError('Destination is not empty; existing data was left untouched. '
                           'Create a separate empty warehouse using the SQL schema.')


def build_warehouse(source, destination):
    source = Path(source).resolve(); destination = Path(destination).resolve()
    if source == destination:
        raise RuntimeError('Source and destination must be different databases.')
    if not source.is_file():
        raise RuntimeError(f'Source database not found: {source}')
    if not destination.is_file():
        raise RuntimeError(f'Warehouse not found: {destination}. Run the SQL schema first.')
    with closing(sqlite3.connect(destination.as_uri()+'?mode=ro',uri=True)) as original:
        validate_empty_schema(original)
    fd,name = tempfile.mkstemp(prefix='workforcedw_',suffix='.db',dir=destination.parent)
    os.close(fd); staging = Path(name)
    try:
        # Copy schema only from the existing empty database; no Python DDL.
        with closing(sqlite3.connect(destination.as_uri()+'?mode=ro',uri=True)) as original:
            copy = sqlite3.connect(staging)
            try:
                original.backup(copy)
            finally:
                copy.close()
        conn = sqlite3.connect(staging,uri=True)
        try:
            conn.execute('PRAGMA foreign_keys = ON')
            conn.execute('ATTACH DATABASE ? AS source',(source.as_uri()+'?mode=ro',))
            with conn:
                print('Preparing latest available source data...')
                data = prepare_sources(conn)
                print('Loading occupation and geography dimensions...');load_dimensions(conn,data)
                print('Loading labor market and scoring measures...');load_labor_market(conn,data)
                print('Loading national projections, CPS and AI exposure...');load_outlook(conn,data)
                print('Loading O*NET skills, knowledge, software and related occupations...');load_onet(conn,data)
                print('Loading CIP programs, institutions and completions...');load_education(conn,data)
                print('Loading California projections...');load_california(conn,data)
                print('Calculating full-source indicator benchmarks...');load_indicator_benchmarks(conn,data)
                violations = conn.execute('PRAGMA foreign_key_check').fetchall()
                if violations:
                    raise RuntimeError(f'Foreign key validation failed: {violations[:10]}')
                counts = {t:conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] for t in sorted(TABLES)}
            conn.execute('DETACH DATABASE source')
        finally:
            conn.close()
        os.replace(staging,destination)
    finally:
        staging.unlink(missing_ok=True)
    for t,count in counts.items():
        print(f'{t:34} {count:,}')
    print(f'Warehouse loaded: {destination}\nSource unchanged: {source}')
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source',type=Path,default=BASE_DIR/'data'/'workforce.db')
    parser.add_argument('--dw',type=Path,default=BASE_DIR/'data'/'workforcedw.db')
    args = parser.parse_args()
    try:
        build_warehouse(args.source,args.dw)
    except (RuntimeError,ValueError,sqlite3.Error) as exc:
        raise SystemExit(f'Load failed: {exc}') from exc


if __name__ == '__main__':
    main()
