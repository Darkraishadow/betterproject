-- Better Decisions consolidated warehouse
-- 11 stored tables. No views. Use the updated betterproject.py app.
-- For a NEW database: sqlite3 data/workforcedw.db < workforcedw_schema_consolidated.sql
-- This creates structure only. It does NOT migrate or load an existing database.
-- Use an empty database; this script does not migrate an existing warehouse.
-- Load dimensions first and enable foreign_keys in EVERY loader connection.
-- Loaders must target the merged tables and set the source-presence flags.
-- Four primary occupations are selectable. Related careers are stored as supporting records.
-- Full-source references calculate aging, demand, concentration and talent-pool benchmarks.
-- Current record per entity: source/projection years are attributes, not snapshot keys.
-- dim_occupation stores one row per SOC; dim_onet_occupation stores full O*NET codes.
-- Multiple O*NET specializations can share one SOC parent. All relationships have explicit FKs.
-- Institution CBSA codes reference dim_geography.area_code; convert missing codes to NULL.
PRAGMA foreign_keys = ON;
BEGIN TRANSACTION;

CREATE TABLE dim_occupation (
    occupation_key INTEGER PRIMARY KEY AUTOINCREMENT,
    soc_code TEXT NOT NULL,
    occupation_title TEXT,
    description TEXT,
    is_primary INTEGER NOT NULL DEFAULT 0 CHECK (is_primary IN (0,1)),
    UNIQUE (soc_code)
);

CREATE TABLE dim_onet_occupation (
    onet_occupation_key INTEGER PRIMARY KEY AUTOINCREMENT,
    occupation_key INTEGER NOT NULL,
    onet_soc_code TEXT NOT NULL,
    occupation_title TEXT,
    description TEXT,
    UNIQUE (onet_soc_code),
    FOREIGN KEY (occupation_key) REFERENCES dim_occupation(occupation_key)
);

CREATE TABLE dim_geography (
    geography_key INTEGER PRIMARY KEY AUTOINCREMENT,
    area_code TEXT NOT NULL,
    area_title TEXT,
    area_type TEXT,
    prim_state TEXT,
    UNIQUE (area_code)
);

CREATE TABLE dim_cip_program (
    cip_key INTEGER PRIMARY KEY AUTOINCREMENT,
    cip_code TEXT NOT NULL,
    cip_title TEXT,
    UNIQUE (cip_code)
);

CREATE TABLE dim_institution (
    institution_key INTEGER PRIMARY KEY AUTOINCREMENT,
    unitid TEXT NOT NULL,
    institution_name TEXT,
    city TEXT,
    state_abbr TEXT,
    cbsa_code TEXT,
    UNIQUE (unitid),
    FOREIGN KEY (cbsa_code) REFERENCES dim_geography(area_code)
);

-- One current row per occupation. Preserve each source's values separately.
-- Set a presence flag to 1 when loading its corresponding source row, even if measures are NULL.
-- Outlook fields retain the national source units expected by the app (employment/openings in thousands).
CREATE TABLE fact_occupation_outlook (
 occupation_key INTEGER PRIMARY KEY,
 employment_2025 REAL,
 employment_2035 REAL,
 employment_change_percent REAL,
 annual_openings REAL,
 median_annual_wage REAL,
 typical_education TEXT,
 total_employed_thousands REAL,
 age_16_19_thousands REAL,
 age_20_24_thousands REAL,
 age_25_34_thousands REAL,
 age_35_44_thousands REAL,
 age_45_54_thousands REAL,
 age_55_64_thousands REAL,
 age_65_plus_thousands REAL,
 pct_55_plus REAL,
 pct_65_plus REAL,
 median_age REAL,
 aging_score REAL,
 aging_category TEXT,
 cps_year INTEGER,
 growth_percentile REAL,
 openings_percentile REAL,
 scoring_occupation_title TEXT,
 scoring_growth REAL,
 scoring_annual_openings REAL,
 ai_occupation_title TEXT,
 relative_ai_exposure TEXT,
 ai_projection_base_year INTEGER,
 ai_projection_target_year INTEGER,
 ai_release_year INTEGER,
 ai_source TEXT,
 has_outlook_data INTEGER NOT NULL DEFAULT 0 CHECK (has_outlook_data IN (0,1)),
 has_projection_scoring INTEGER NOT NULL DEFAULT 0 CHECK (has_projection_scoring IN (0,1)),
 has_ai_exposure INTEGER NOT NULL DEFAULT 0 CHECK (has_ai_exposure IN (0,1)),
    FOREIGN KEY (occupation_key) REFERENCES dim_occupation(occupation_key)
);

-- One current row per occupation and geography: OEWS display/scoring and California projections.
-- Projection measures are nullable outside California; has_california_projections marks availability.
-- Separate scoring fields retain original values and source years without overwriting display measures.
CREATE TABLE fact_labor_market (
 occupation_key INTEGER NOT NULL,
 geography_key INTEGER NOT NULL,
 total_employment REAL,
 jobs_per_1000 REAL,
 location_quotient REAL,
 annual_mean REAL,
 annual_median REAL,
 annual_pct25 REAL,
 annual_pct75 REAL,
 annual_pct90 REAL,
 source_year INTEGER,
 location_quotient_percentile REAL,
 alternative_talent_pool_score REAL,
 alternative_talent_pool_reference_count INTEGER,
 indicator_reference_year INTEGER,
 scoring_occupation_title TEXT,
 scoring_total_employment REAL,
 scoring_location_quotient REAL,
 scoring_annual_median REAL,
 scoring_source_year INTEGER,
 soc_level INTEGER CHECK (soc_level BETWEEN 1 AND 4),
 employment_base_year REAL, employment_target_year REAL,
 employment_numeric_change REAL, employment_percent_change REAL,
 exits REAL, transfers REAL, total_job_openings REAL,
 annual_average_openings REAL,
 median_hourly_wage REAL, median_annual_wage REAL,
 typical_education_needed_for_entry TEXT, work_experience TEXT,
 on_the_job_training TEXT,
 projection_base_year INTEGER,
 projection_target_year INTEGER,
 release_year INTEGER, source TEXT, source_file TEXT,
 has_california_projections INTEGER NOT NULL DEFAULT 0 CHECK (has_california_projections IN (0,1)),
 has_oews_data INTEGER NOT NULL DEFAULT 0 CHECK (has_oews_data IN (0,1)),
 has_oews_scoring INTEGER NOT NULL DEFAULT 0 CHECK (has_oews_scoring IN (0,1)),
 CHECK (has_california_projections = 0 OR (soc_level IS NOT NULL AND projection_base_year IS NOT NULL AND projection_target_year IS NOT NULL AND projection_target_year > projection_base_year)),
 PRIMARY KEY (occupation_key, geography_key),
    FOREIGN KEY (occupation_key) REFERENCES dim_occupation(occupation_key),
    FOREIGN KEY (geography_key) REFERENCES dim_geography(geography_key)
);

-- Skill and knowledge ratings are unique by occupation, type, element and scale.
-- Software examples share the table with requirement_type = Software and generated row keys.
-- Loaders omit requirement_key so SQLite generates it; software rating fields can be NULL.
CREATE TABLE fact_onet_requirements (
    requirement_key INTEGER PRIMARY KEY AUTOINCREMENT,
    onet_soc_code TEXT NOT NULL,
    requirement_type TEXT NOT NULL
        CHECK (requirement_type IN ('Skill', 'Knowledge', 'Software')),
    element_id TEXT,
    element_name TEXT,
    scale_id TEXT,
    scale_name TEXT,
    data_value REAL,
    workplace_example TEXT,
    hot_technology TEXT,
    in_demand TEXT,
    CHECK (
        requirement_type = 'Software'
        OR (element_id IS NOT NULL AND scale_id IS NOT NULL)
    ),
    UNIQUE (onet_soc_code, requirement_type, element_id, scale_id),
    FOREIGN KEY (onet_soc_code) REFERENCES dim_onet_occupation(onet_soc_code)
);

CREATE TABLE bridge_related_occupation (
    onet_soc_code TEXT NOT NULL,
    related_onet_soc_code TEXT NOT NULL,
    related_title TEXT,
    relatedness_tier TEXT,
    related_index INTEGER,
    PRIMARY KEY (onet_soc_code, related_onet_soc_code),
    FOREIGN KEY (onet_soc_code) REFERENCES dim_onet_occupation(onet_soc_code),
    FOREIGN KEY (related_onet_soc_code) REFERENCES dim_onet_occupation(onet_soc_code)
);

CREATE TABLE bridge_cip_soc (
    occupation_key INTEGER NOT NULL,
    cip_key INTEGER NOT NULL,
    PRIMARY KEY (occupation_key, cip_key),
    FOREIGN KEY (occupation_key) REFERENCES dim_occupation(occupation_key),
    FOREIGN KEY (cip_key) REFERENCES dim_cip_program(cip_key)
);

CREATE TABLE fact_ipeds_completions (
    institution_key INTEGER NOT NULL,
    cip_key INTEGER NOT NULL,
    completions_total REAL,
    source_year INTEGER,
    academic_period TEXT,
    PRIMARY KEY (institution_key, cip_key, academic_period),
    FOREIGN KEY (institution_key) REFERENCES dim_institution(institution_key),
    FOREIGN KEY (cip_key) REFERENCES dim_cip_program(cip_key)
);

CREATE INDEX idx_onet_parent ON dim_onet_occupation(occupation_key);
CREATE INDEX idx_labor_market_geography ON fact_labor_market(geography_key);
CREATE INDEX idx_ipeds_cip_inst ON fact_ipeds_completions(cip_key,institution_key);
CREATE INDEX idx_requirements_type_occ ON fact_onet_requirements(requirement_type,onet_soc_code);
COMMIT;
