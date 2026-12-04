"""Better Decisions: geography-based Streamlit integration.
Queries the consolidated warehouse tables directly; preserves the analytical pages and indicator formulas.
Run: python -m streamlit run betterproject.py
Database: data/workforcedw.db, adjacent workforcedw.db, or BETTER_DECISIONS_DB.
"""
import os
import re
import json
from html import escape
import sqlite3
import textwrap
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Better Decisions", layout="wide", initial_sidebar_state="expanded")
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.getenv("BETTER_DECISIONS_DB", str(BASE_DIR / "data" / "workforcedw.db"))).expanduser()
BETTY_MODEL = os.getenv("BETTY_MODEL", "gpt-5-mini")
LOGO_PATH = BASE_DIR / "assets" / "better_decisions_logo.png"


def ensure_database():
    if DB_PATH.is_file():
        return DB_PATH
    adjacent = BASE_DIR / "workforcedw.db"
    if adjacent.is_file():
        return adjacent
    st.error("Place the updated warehouse at data/workforcedw.db or set BETTER_DECISIONS_DB to its path.")
    st.stop()

DATABASE = ensure_database()


@st.cache_resource
def get_connection():
    connection = sqlite3.connect(DATABASE, check_same_thread=False)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection

conn = get_connection()

def safe_year(value, fallback="Latest"):
    """Convert SQLite/Pandas year values, including 8-byte integer blobs."""
    if value is None:
        return fallback
    try:
        if pd.isna(value):
            return fallback
    except (TypeError, ValueError):
        pass
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        if len(raw) in (1, 2, 4, 8):
            return int.from_bytes(raw, byteorder="little", signed=True)
        try:
            return int(raw.decode("utf-8").strip())
        except Exception:
            return fallback
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return fallback

def clean_soc(onet_soc_code):
    return str(onet_soc_code).split(".")[0]

def onet_soc_from_bls(soc_code):
    return f"{soc_code}.00"

def fmt_money(value):
    if value is None or pd.isna(value):
        return "N/A"
    return f"${value:,.0f}"

def fmt_int(value):
    if value is None or pd.isna(value):
        return "N/A"
    return f"{value:,.0f}"

def fmt_pct(value, digits=1):
    if value is None or pd.isna(value):
        return "N/A"
    return f"{value:.{digits}f}%"

def clamp(value, low=0, high=100):
    return max(low, min(high, float(value)))

def category_4(score):
    if score is None or pd.isna(score):
        return "N/A"
    if score < 25:
        return "Low"
    if score < 50:
        return "Moderate"
    if score < 75:
        return "High"
    return "Very High"

def talent_category(score):
    if score is None or pd.isna(score):
        return "N/A"
    if score >= 75:
        return "Strong"
    if score >= 60:
        return "Good"
    if score >= 45:
        return "Moderate"
    return "Limited"

def percentile_rank(series, value, ascending=True):
    """
    Return percentile rank on a 0-100 scale.
    ascending=True means larger values receive higher scores.
    """
    s = pd.to_numeric(pd.Series(series), errors="coerce").dropna()
    if len(s) == 0 or value is None or pd.isna(value):
        return np.nan
    return float(s.rank(pct=True, method="average")[s.index[-1]]) if False else float(
        (s <= float(value)).mean() * 100 if ascending else (s >= float(value)).mean() * 100
    )

def rank_series_0_100(series, higher_is_better=True):
    s = pd.to_numeric(series, errors="coerce")
    if s.notna().sum() <= 1:
        return pd.Series([100.0 if pd.notna(x) else np.nan for x in s], index=s.index)
    pct = s.rank(pct=True, method="average") * 100
    return pct if higher_is_better else 100 - pct + (100 / s.notna().sum())

def metric_card(label, value, subtitle="", tooltip=""):
    tip = f'title="{tooltip}"' if tooltip else ""
    html = (
        f'<div class="metric-card" {tip}>'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'<div class="metric-subtitle">{subtitle}</div>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)

def score_card(label, category, score_text, subtitle="", tooltip=""):
    tip = f'title="{tooltip}"' if tooltip else ""
    html = (
        f'<div class="score-card" {tip}>'
        f'<div class="metric-label">{label}</div>'
        f'<div class="score-line">{category} <span>· {score_text}</span></div>'
        f'<div class="metric-subtitle">{subtitle}</div>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)

def soft_info_banner(message):
    html = f'<div class="soft-info-banner">{message}</div>'
    st.markdown(html, unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def search_occupations(text):
    text = (text or "").strip()
    sql = """SELECT d.occupation_key,n.onet_soc_code,d.soc_code,d.occupation_title AS title,COALESCE(n.description,d.description,'') AS description FROM dim_occupation d JOIN dim_onet_occupation n ON n.occupation_key=d.occupation_key AND n.onet_soc_code=d.soc_code || '.00' WHERE d.is_primary=1"""
    if not text:
        return pd.read_sql_query(sql + " ORDER BY d.occupation_title", conn)
    return pd.read_sql_query(sql + " AND LOWER(d.occupation_title) LIKE LOWER(?) ORDER BY d.occupation_title", conn, params=(f"%{text}%",))

@st.cache_data(show_spinner=False)
def get_occupation(onet_soc):
    return pd.read_sql_query("""SELECT d.occupation_key,n.onet_soc_code,d.soc_code,d.occupation_title AS title,COALESCE(n.description,d.description,'') AS description FROM dim_onet_occupation n JOIN dim_occupation d ON d.occupation_key=n.occupation_key WHERE n.onet_soc_code=? AND d.is_primary=1 LIMIT 1""", conn, params=(onet_soc,))

@st.cache_data(show_spinner=False)
def metro_list():
    return pd.read_sql_query(
        """
        SELECT DISTINCT
            area_code AS AREA,
            area_title AS AREA_TITLE
        FROM dim_geography
        WHERE CAST(area_type AS TEXT) = '4'
        ORDER BY area_title
        """,
        conn,
    )

@st.cache_data(show_spinner=False)
def metro_row(area_code, soc_code):
    return pd.read_sql_query(
        """
        SELECT
            g.area_code AS AREA,
            g.area_title AS AREA_TITLE,
            g.area_type AS AREA_TYPE,
            d.soc_code AS OCC_CODE,
            d.occupation_title AS OCC_TITLE,
            f.total_employment AS TOT_EMP,
            f.jobs_per_1000 AS JOBS_1000,
            f.location_quotient AS LOC_QUOTIENT,
            f.annual_mean AS A_MEAN,
            f.annual_median AS A_MEDIAN,
            f.annual_pct25 AS A_PCT25,
            f.annual_pct75 AS A_PCT75,
            f.annual_pct90 AS A_PCT90,
            f.source_year AS year,
            f.location_quotient_percentile, f.alternative_talent_pool_score,
            f.alternative_talent_pool_reference_count, f.indicator_reference_year
        FROM fact_labor_market f
        JOIN dim_occupation d ON d.occupation_key = f.occupation_key
        JOIN dim_geography g ON g.geography_key = f.geography_key
        WHERE f.has_oews_data = 1
          AND g.area_code = ?
          AND d.soc_code = ?
        ORDER BY f.source_year DESC
        LIMIT 1
        """,
        conn,
        params=(str(area_code), soc_code),
    )

@st.cache_data(show_spinner=False)
def metro_all_occupations(area_code):
    return pd.read_sql_query(
        """
        SELECT d.soc_code AS OCC_CODE,
               f.scoring_occupation_title AS OCC_TITLE,
               f.scoring_total_employment AS TOT_EMP,
               f.scoring_location_quotient AS LOC_QUOTIENT,
               f.scoring_annual_median AS A_MEDIAN,
               f.scoring_source_year AS year
        FROM fact_labor_market f
        JOIN dim_occupation d ON d.occupation_key = f.occupation_key
        JOIN dim_geography g ON g.geography_key = f.geography_key
        WHERE g.area_code = ?
          AND f.has_oews_scoring = 1
          AND f.scoring_source_year = (
              SELECT MAX(f2.scoring_source_year)
              FROM fact_labor_market f2
              JOIN dim_geography g2 ON g2.geography_key = f2.geography_key
              WHERE g2.area_code = ? AND f2.has_oews_scoring = 1
          )
        """,
        conn,
        params=(str(area_code), str(area_code)),
    )

@st.cache_data(show_spinner=False)
def national_oews(soc_code):
    # Prefer a national geography if one exists in the warehouse.
    return pd.read_sql_query(
        """
        SELECT
            d.soc_code AS OCC_CODE,
            d.occupation_title AS OCC_TITLE,
            f.total_employment AS TOT_EMP,
            f.jobs_per_1000 AS JOBS_1000,
            f.location_quotient AS LOC_QUOTIENT,
            f.annual_mean AS A_MEAN,
            f.annual_median AS A_MEDIAN,
            f.annual_pct25 AS A_PCT25,
            f.annual_pct75 AS A_PCT75,
            f.annual_pct90 AS A_PCT90,
            f.source_year AS year
        FROM fact_labor_market f
        JOIN dim_occupation d ON d.occupation_key = f.occupation_key
        JOIN dim_geography g ON g.geography_key = f.geography_key
        WHERE f.has_oews_data = 1
          AND d.soc_code = ?
          AND (
                LOWER(COALESCE(g.area_title,'')) IN ('u.s.', 'united states', 'national')
                OR LOWER(COALESCE(g.area_type,'')) IN ('national', '1')
              )
        ORDER BY f.source_year DESC
        LIMIT 1
        """,
        conn,
        params=(soc_code,),
    )

@st.cache_data(show_spinner=False)
def projection(soc_code):
    return pd.read_sql_query("""
        SELECT d.soc_code, f.employment_2025, f.employment_2035,
               f.employment_change_percent AS employment_change_percent_2025_35,
               f.annual_openings AS occupational_openings_2025_35_annual_average,
               f.median_annual_wage, f.growth_percentile, f.openings_percentile,
               f.typical_education AS typical_education_needed_for_entry
        FROM fact_occupation_outlook f
        JOIN dim_occupation d ON d.occupation_key=f.occupation_key
        WHERE f.has_outlook_data = 1 AND d.soc_code=? LIMIT 1
    """, conn, params=(soc_code,))

@st.cache_data(show_spinner=False)
def all_projections():
    return pd.read_sql_query("""
        SELECT d.soc_code, f.scoring_growth AS growth,
               f.scoring_annual_openings AS openings
        FROM fact_occupation_outlook f
        JOIN dim_occupation d ON d.occupation_key = f.occupation_key
        WHERE f.has_projection_scoring = 1
    """, conn)

@st.cache_data(show_spinner=False)
def cps_aging_table():
    return pd.read_sql_query("""
        SELECT d.soc_code,n.onet_soc_code,d.occupation_title AS occupation,
               f.total_employed_thousands,f.age_16_19_thousands,f.age_20_24_thousands,
               f.age_25_34_thousands,f.age_35_44_thousands,f.age_45_54_thousands,
               f.age_55_64_thousands,f.age_65_plus_thousands,
               f.pct_55_plus AS age55_pct,f.pct_65_plus AS age65_pct,
               f.median_age,f.aging_score,f.aging_category,f.cps_year AS year
        FROM fact_occupation_outlook f JOIN dim_occupation d ON d.occupation_key=f.occupation_key
        LEFT JOIN dim_onet_occupation n ON n.occupation_key=d.occupation_key AND n.onet_soc_code=d.soc_code || '.00'
        WHERE f.has_outlook_data = 1 AND COALESCE(f.total_employed_thousands,0)>0
    """, conn)

def normalize_title(text):
    if text is None: return ""
    return str(text).lower().replace("&","and").replace(",","").replace("-"," ").replace("/"," ").strip()

def match_cps_aging(occupation_title):
    df=cps_aging_table().copy()
    target=normalize_title(occupation_title)
    df["norm"]=df["occupation"].map(normalize_title)
    exact=df[df["norm"]==target]
    if not exact.empty: return exact.iloc[0]
    candidates=df[df["norm"].apply(lambda x:(target in x or x in target) if x and target else False)]
    return candidates.iloc[0] if len(candidates)==1 else None

@st.cache_data(show_spinner=False)
def related_occupations(onet_soc):
    return pd.read_sql_query(
        """
        SELECT
            onet_soc_code,
            related_onet_soc_code,
            related_title,
            relatedness_tier,
            related_index AS "index"
        FROM bridge_related_occupation
        WHERE onet_soc_code = ?
        ORDER BY related_index
        """,
        conn,
        params=(onet_soc,),
    )

@st.cache_data(show_spinner=False)
def projection_growth_map():
    return pd.read_sql_query(
        """
        SELECT d.soc_code, f.scoring_growth AS projected_growth
        FROM fact_occupation_outlook f
        JOIN dim_occupation d ON d.occupation_key = f.occupation_key
        WHERE f.has_projection_scoring = 1
        """,
        conn,
    )

def build_alternative_talent_pool(onet_soc, target_soc, area_code, target_wage):
    rel = related_occupations(onet_soc).copy()
    if rel.empty:
        return rel
    metro = metro_all_occupations(area_code).copy()
    growth = projection_growth_map().copy()
    rel["soc_code"] = rel["related_onet_soc_code"].map(clean_soc)
    rel = rel.merge(
        metro[["OCC_CODE", "TOT_EMP", "LOC_QUOTIENT", "A_MEDIAN"]],
        left_on="soc_code",
        right_on="OCC_CODE",
        how="left",
    )
    rel = rel.merge(growth, on="soc_code", how="left")
    # Lower O*NET related-occupation index means a closer relationship.
    rel["occupational_similarity_score"] = rank_series_0_100(
        rel["index"], higher_is_better=False
    )
    rel["local_employment_score"] = rank_series_0_100(
        rel["TOT_EMP"], higher_is_better=True
    )
    rel["lq_score"] = rank_series_0_100(
        rel["LOC_QUOTIENT"], higher_is_better=True
    )
    rel["inverse_growth_score"] = rank_series_0_100(
        rel["projected_growth"], higher_is_better=False
    )
    def comp_fit(wage):
        if (
            target_wage is None
            or pd.isna(target_wage)
            or float(target_wage) == 0
            or wage is None
            or pd.isna(wage)
        ):
            return np.nan
        return clamp(
            100
            - abs(float(target_wage) - float(wage))
            / float(target_wage)
            * 100
        )
    rel["compensation_fit"] = rel["A_MEDIAN"].apply(comp_fit)
    component_weights = {
        "occupational_similarity_score": 0.40,
        "local_employment_score": 0.25,
        "lq_score": 0.15,
        "compensation_fit": 0.10,
        "inverse_growth_score": 0.10,
    }
    def weighted_score(row):
        available = [
            (row[col], weight)
            for col, weight in component_weights.items()
            if pd.notna(row[col])
        ]
        if not available:
            return np.nan
        numerator = sum(float(value) * weight for value, weight in available)
        denominator = sum(weight for _, weight in available)
        return numerator / denominator
    rel["talent_pool_score"] = rel.apply(weighted_score, axis=1)
    rel["talent_pool_category"] = rel["talent_pool_score"].apply(talent_category)
    rel["talent_pool_strength"] = rel["talent_pool_category"]
    return rel.sort_values(
        ["talent_pool_score", "index"],
        ascending=[False, True],
        na_position="last",
    ).reset_index(drop=True)

def workforce_pressure_score(
    proj_row,
    local_row,
    aging_score,
    strongest_talent_score,
):
    if proj_row is None or local_row is None:
        return np.nan, {}
    # Benchmarks are calculated from full source references by the loader.
    openings_score = proj_row.get('openings_percentile', np.nan)
    growth_score = proj_row.get('growth_percentile', np.nan)
    lq_rank = local_row.get('location_quotient_percentile', np.nan)
    inverse_lq = 100 - lq_rank if pd.notna(lq_rank) else np.nan
    inverse_talent = (
        100 - strongest_talent_score
        if strongest_talent_score is not None and pd.notna(strongest_talent_score)
        else np.nan
    )
    pieces = {
        "Annual openings": (openings_score, 0.30),
        "Projected growth": (growth_score, 0.25),
        "Inverse location quotient": (inverse_lq, 0.20),
        "Aging exposure": (aging_score, 0.15),
        "Inverse talent-pool strength": (inverse_talent, 0.10),
    }
    numerator = sum(v * w for v, w in pieces.values() if pd.notna(v))
    denominator = sum(w for v, w in pieces.values() if pd.notna(v))
    score = numerator / denominator if denominator else np.nan
    return score, pieces

@st.cache_data(show_spinner=False)
def top_skills(onet_soc):
    return pd.read_sql_query(
        """
        SELECT element_name, MAX(data_value) AS data_value
        FROM fact_onet_requirements
        WHERE onet_soc_code = ?
          AND requirement_type = 'Skill'
          AND UPPER(COALESCE(scale_id, '')) IN ('IM', 'IMPORTANCE')
        GROUP BY element_id, element_name
        ORDER BY data_value DESC
        LIMIT 10
        """,
        conn,
        params=(onet_soc,),
    )

@st.cache_data(show_spinner=False)
def top_knowledge(onet_soc):
    return pd.read_sql_query(
        """
        SELECT element_name, MAX(data_value) AS data_value
        FROM fact_onet_requirements
        WHERE onet_soc_code = ?
          AND requirement_type = 'Knowledge'
          AND UPPER(COALESCE(scale_id, '')) IN ('IM', 'IMPORTANCE')
        GROUP BY element_id, element_name
        ORDER BY data_value DESC
        LIMIT 10
        """,
        conn,
        params=(onet_soc,),
    )

@st.cache_data(show_spinner=False)
def software_skills(onet_soc):
    return pd.read_sql_query(
        """
        SELECT DISTINCT
            workplace_example,
            element_name,
            hot_technology,
            in_demand
        FROM fact_onet_requirements
        WHERE onet_soc_code = ?
          AND requirement_type = 'Software'
        ORDER BY
            CASE WHEN UPPER(COALESCE(in_demand,'')) = 'Y' THEN 0 ELSE 1 END,
            CASE WHEN UPPER(COALESCE(hot_technology,'')) = 'Y' THEN 0 ELSE 1 END,
            workplace_example
        """,
        conn,
        params=(onet_soc,),
    )

@st.cache_data(show_spinner=False)
def ai_exposure(soc_code):
    return pd.read_sql_query(
        """
        SELECT f.ai_occupation_title AS title, d.soc_code,
               f.relative_ai_exposure,
               f.ai_projection_base_year AS projection_base_year,
               f.ai_projection_target_year AS projection_target_year,
               f.ai_release_year AS release_year, f.ai_source AS source
        FROM fact_occupation_outlook f
        JOIN dim_occupation d ON d.occupation_key = f.occupation_key
        WHERE TRIM(d.soc_code) = TRIM(?) AND f.has_ai_exposure = 1
        LIMIT 1
        """,
        conn,
        params=(soc_code,),
    )

@st.cache_data(show_spinner=False)
def local_talent_pipeline(soc_code, area_code):
    """
    Return latest local IPEDS completions connected to the occupation
    through the dimensional CIP-to-SOC bridge.
    """
    return pd.read_sql_query(
        """
        SELECT
            o.soc_code,
            o.occupation_title AS soc_title,
            c.cip_code,
            c.cip_title,
            i.unitid,
            i.institution_name,
            i.city,
            i.state_abbr,
            i.cbsa_code,
            f.completions_total,
            f.source_year AS year,
            f.academic_period
        FROM bridge_cip_soc b
        JOIN dim_occupation o ON o.occupation_key = b.occupation_key
        JOIN dim_cip_program c ON c.cip_key = b.cip_key
        JOIN fact_ipeds_completions f ON f.cip_key = c.cip_key
        JOIN dim_institution i ON i.institution_key = f.institution_key
        WHERE TRIM(o.soc_code) = TRIM(?)
          AND TRIM(i.cbsa_code) = TRIM(?)
          AND f.source_year = (SELECT MAX(source_year) FROM fact_ipeds_completions)
        ORDER BY f.completions_total DESC
        """,
        conn,
        params=(str(soc_code), str(area_code)),
    )

@st.cache_data(show_spinner=False)
def cps_age_distribution(soc_code):
    """Use existing aging fact in the workforce warehouse."""
    df = cps_aging_table()
    matched = df[df["soc_code"].astype(str).str.strip() == str(soc_code).strip()]
    if matched.empty:
        return matched
    return matched.assign(_sort_year=matched["year"].map(lambda x: safe_year(x, 0))).sort_values("_sort_year", ascending=False).drop(columns="_sort_year").head(1).rename(
        columns={"age55_pct": "pct_55_plus", "age65_pct": "pct_65_plus"}
    )

@st.cache_data(show_spinner=False)
def california_projection(soc_code):
    """Return statewide detailed EDD projections using warehouse field names.

    EDD employment_percent_change is already expressed in percentage points;
    employment and openings are counts for the full projection period.
    """
    return pd.read_sql_query(
        """SELECT d.soc_code, d.occupation_title,
                  f.employment_base_year AS employment_2024,
                  f.employment_target_year AS employment_2034,
                  f.employment_numeric_change AS numeric_change,
                  f.employment_percent_change AS percent_change,
                  f.exits, f.transfers, f.total_job_openings,
                  f.projection_base_year, f.projection_target_year,
                  f.release_year, f.source
           FROM fact_california_projections f
           JOIN dim_occupation d ON d.occupation_key = f.occupation_key
           JOIN dim_geography g ON g.geography_key = f.geography_key
           WHERE TRIM(d.soc_code) = TRIM(?)
             AND f.soc_level = 4
             AND f.projection_base_year = 2024
             AND f.projection_target_year = 2034
             AND UPPER(TRIM(g.prim_state)) = 'CA'
             AND CAST(g.area_type AS TEXT) = '2'
           ORDER BY f.release_year DESC LIMIT 1""",
        conn, params=(str(soc_code),)
    )

def get_openai_key():
    """Load the OpenAI key from .streamlit/secrets.toml, or the environment."""
    try:
        key = st.secrets.get("OPENAI_API_KEY")
        if key and str(key).strip():
            return str(key).strip()
    except (FileNotFoundError, KeyError):
        # Streamlit secrets file may not exist in a local installation.
        pass
    return os.getenv("OPENAI_API_KEY", "").strip()

def ask_betty(question, context):
    key = get_openai_key()
    if not key:
        return (
            "Ask Betty is ready to receive context, but no OPENAI_API_KEY is configured. "
            "Add it to .streamlit/secrets.toml or your environment to enable GenAI."
        )
    try:
        from openai import OpenAI
    except ImportError:
        return "Install the OpenAI package first: pip install openai"
    client = OpenAI(api_key=key)
    instructions = """
You are Ask Betty, an analyst inside the Better Decisions workforce app. Provide a complete, self-contained analytical answer.
Do not end with follow-up questions, offers to continue,
or requests to paste data or switch pages.
Do not imply that you can open pages or navigate the app.
If required data is missing, briefly identify the limitation
and stop. Preserve each source's actual projection period.

DATA AND SCOPE
Use ONLY the app context supplied with the user's question.
The context may include the current view and supporting data
from other pages for the selected occupation and metro.
Use the current view as the default focus. When the user asks
for a comparison, use the relevant supporting data supplied.
Do not assume you can see other pages or remember previous answers.
If required comparison data is missing, identify what is missing.
Do not promise that switching pages will provide a comparison.
Do not invent statistics, causal explanations, or unavailable values.
Treat missing values as unavailable, not zero.

GEOGRAPHY AND TIME
Clearly distinguish national, California statewide, and metro data.
Preserve each dataset's actual reference year and projection period.
National projections cover 2025–2035. California EDD projections
cover 2024–2034. Do not relabel either period to make them match.
Explain that these provide separate perspectives with different
periods and methods; comparisons are contextual, not like-for-like.
Distinguish annual average openings from full-period total openings.
Do not directly compare those opening counts without a clearly
explained conversion.
Do not describe differences between sources as California's share
of national growth or openings.

INTERPRETATION
Use "jobs per 1,000 jobs," not "jobs per 1,000 workers."
Location quotient measures occupational concentration relative to
the national employment share. It does not, by itself, establish
recruiting difficulty, a labor shortage, or a need to recruit more.
Wage percentiles describe the wage distribution; they do not directly
identify experience levels or guarantee an appropriate starting salary.
IPEDS completions represent academic awards, not necessarily unique
people or workers available for hire.
Workforce Aging Exposure does not predict individual retirements.
BLS relative AI exposure is not a job-loss forecast.
Explain custom indicators using only the methodology supplied.
Do not invent thresholds or change formulas.

RESPONSE STYLE
Use simple, professional language suitable for employers.
For "Summarize this view," use three short bullets: the two most useful
findings and one data-supported workforce-planning consideration.
Include the occupation, geography, source, and reference period when
they help the user interpret the answer.
For other questions, answer directly using short paragraphs or bullets.
Aim for no more than 100 words unless more detail is requested.
Do not repeat every metric.
Present suggested actions as considerations, not the only correct action.
Do not use emojis, decorative headings, or unnecessary emphasis.
"""
    response = client.responses.create(
        model=BETTY_MODEL,
        instructions=instructions,
        input=f"APP CONTEXT:\n{context}\n\nUSER QUESTION:\n{question}",
    )
    return response.output_text

STATE_OUTLOOK_CSS = '\n<style>\n    .state-section {\n        background: #f4f9ff;\n        border: 1px solid #dbe8f5;\n        border-radius: 10px;\n        padding: 14px 16px;\n        margin-bottom: 12px;\n    }\n\n    .state-section-title {\n        color: #0d1b64;\n        font-size: 1.05rem;\n        font-weight: 800;\n        margin-bottom: 2px;\n    }\n\n    .state-section-subtitle {\n        color: #6f7d9d;\n        font-size: .78rem;\n        margin-bottom: 12px;\n    }\n\n    .state-source-grid {\n        display: grid;\n        grid-template-columns: repeat(5, 1fr);\n        border: 1px solid #dbe3ee;\n        border-radius: 6px;\n        overflow: hidden;\n        background: white;\n    }\n\n    .state-source-item {\n        text-align: center;\n        padding: 10px 8px;\n        border-right: 1px solid #e2e8f0;\n    }\n\n    .state-source-item:last-child {\n        border-right: none;\n    }\n\n    .state-source-label {\n        font-size: .70rem;\n        font-weight: 700;\n        color: #42516f;\n        min-height: 34px;\n    }\n\n    .state-source-value {\n        color: #0d1b64;\n        font-size: 1.10rem;\n        font-weight: 800;\n        margin-top: 6px;\n    }\n\n    .insight-row {\n        background: white;\n        border: 1px solid #e0e8f2;\n        border-radius: 6px;\n        padding: 9px 12px;\n        margin-bottom: 6px;\n    }\n\n    .insight-title {\n        color: #172033;\n        font-weight: 800;\n        font-size: .88rem;\n    }\n\n    .insight-text {\n        color: #53608c;\n        font-size: .80rem;\n        margin-top: 2px;\n    }\n\n    .focus-list {\n        margin-top: 6px;\n        margin-bottom: 0;\n    }\n\n    .focus-list li {\n        margin-bottom: 7px;\n        color: #33415c;\n        font-size: .84rem;\n    }\n</style>\n'

def render_overview():
    st.subheader("Employment Projections")
    st.caption("National outlook, key insights, and what it means for your workforce.")

    st.markdown("### About This Occupation")
    st.markdown(f'<div class="panel">{description}</div>', unsafe_allow_html=True)
    st.write("")

    st.markdown("### National Employment Outlook — U.S.")

    if proj is None:
        st.info("No BLS Employment Projections record is available for this occupation.")
    else:
        employment_2025 = float(proj["employment_2025"]) * 1000 if pd.notna(proj["employment_2025"]) else np.nan
        employment_2035 = float(proj["employment_2035"]) * 1000 if pd.notna(proj["employment_2035"]) else np.nan
        growth_pct = float(proj["employment_change_percent_2025_35"]) if pd.notna(proj["employment_change_percent_2025_35"]) else np.nan
        annual_openings = float(proj["occupational_openings_2025_35_annual_average"]) * 1000 if pd.notna(proj["occupational_openings_2025_35_annual_average"]) else np.nan
        employment_change = employment_2035 - employment_2025 if pd.notna(employment_2025) and pd.notna(employment_2035) else np.nan

        chart_col, metric_col = st.columns([1.55, 1], gap="large")

        with chart_col:
            national_chart = pd.DataFrame({
                "Year": ["2025 Employment", "2035 Projected"],
                "Employment": [employment_2025, employment_2035],
            }).dropna()

            if not national_chart.empty:
                fig = px.bar(national_chart, x="Year", y="Employment", text="Employment")
                fig.update_traces(
                    texttemplate="%{text:,.0f}",
                    textposition="outside",
                    marker_color=["#65b6f4", "#076df2"],
                )
                fig.update_layout(
                    height=360,
                    showlegend=False,
                    yaxis_title="Employment",
                    xaxis_title=None,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    margin=dict(t=30, l=10, r=10, b=10),
                )
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

        with metric_col:
            st.metric("Projected Growth (2025–2035)", f"{growth_pct:.1f}%" if pd.notna(growth_pct) else "N/A")
            st.metric("Annual Openings (2025–2035)", f"{annual_openings:,.0f}" if pd.notna(annual_openings) else "N/A")
            st.markdown("### Calculated Measures")
            if pd.notna(employment_change):
                sign = "+" if employment_change > 0 else ""
                st.metric("Projected Employment Change (2025–2035)", f"{sign}{employment_change:,.0f}")
            else:
                st.metric("Projected Employment Change (2025–2035)", "N/A")
            st.caption("Source: BLS Employment Projections")

        # Rule-based interpretations
        insights = []

        if pd.notna(growth_pct):
            if growth_pct > 0:
                insights.append((
                    "Employment is projected to grow nationally.",
                    f"From 2025 to 2035, employment for {title} is projected to increase by {growth_pct:.1f}%.",
                ))
            elif growth_pct < 0:
                insights.append((
                    "Employment is projected to decline nationally.",
                    f"From 2025 to 2035, employment for {title} is projected to decrease by {abs(growth_pct):.1f}%.",
                ))
            else:
                insights.append((
                    "National employment is projected to remain flat.",
                    f"From 2025 to 2035, projected employment for {title} shows no net percentage change.",
                ))

        if pd.notna(employment_change):
            if employment_change > 0:
                insights.append((
                    "The occupation is expected to add jobs over the projection period.",
                    f"This represents an increase of approximately {employment_change:,.0f} jobs from 2025 to 2035.",
                ))
            elif employment_change < 0:
                insights.append((
                    "The occupation is expected to lose jobs over the projection period.",
                    f"This represents a decrease of approximately {abs(employment_change):,.0f} jobs from 2025 to 2035.",
                ))

        if pd.notna(annual_openings):
            insights.append((
                "Annual hiring demand remains substantial.",
                f"BLS projects an average of {annual_openings:,.0f} openings per year from 2025 to 2035.",
            ))

        st.write("")
        st.markdown("### What the Data Shows")

        for insight_title, insight_text in insights:
            st.markdown(
                f"""
                <div class="insight-row">
                    <div class="insight-title">{insight_title}</div>
                    <div class="insight-text">{insight_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Suggested Focus
        suggestions = []

        if pd.notna(growth_pct):
            if growth_pct > 0:
                suggestions.append("Maintain recruiting capacity for continued occupational demand.")
                suggestions.append("Include long-term talent-pipeline planning in workforce plans.")
            elif growth_pct < 0:
                suggestions.append(
                    "Focus more on replacement hiring and critical-role coverage than workforce expansion."
                )

        suggestions.append(
            "Use the national outlook as context when evaluating local recruiting conditions."
        )

        suggestions = list(dict.fromkeys(suggestions))
        suggestion_html = "".join(f"<li>{suggestion}</li>" for suggestion in suggestions)

        st.markdown(
            f"""
            <div class="state-section">
                <div class="state-section-title">Suggested Focus</div>
                <div class="state-section-subtitle">
                    Workforce planning considerations based on the national outlook for {title}.
                </div>
                <ul class="focus-list">{suggestion_html}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption(
            "Source: U.S. Bureau of Labor Statistics Employment Projections, 2025–2035. "
            "Annual openings represent the projected annual average."
        )
    return locals()


def render_state_outlook():
    st.subheader("California Employment Projections")
    st.caption(
        "Employment projections and job openings in California, 2024–2034"
    )

    if ca is None:
        st.info(
            "California EDD projection data is not currently available "
            "for this occupation."
        )

    else:

        # -------------------------------------------------
        # SOURCE VALUES
        # -------------------------------------------------

        employment_2024 = float(ca["employment_2024"])
        employment_2034 = float(ca["employment_2034"])
        numeric_change = float(ca["numeric_change"])
        percent_change = float(ca["percent_change"])

        # Warehouse percentages already use percent units (0.8 means 0.8%).

        exits = float(ca["exits"])
        transfers = float(ca["transfers"])
        total_openings = float(ca["total_job_openings"])

        # -------------------------------------------------
        # CALCULATED MEASURES
        # -------------------------------------------------

        if total_openings > 0:
            growth_share = numeric_change / total_openings * 100
            exit_share = exits / total_openings * 100
            transfer_share = transfers / total_openings * 100
            replacement_share = (
                (exits + transfers) / total_openings * 100
            )
        else:
            growth_share = np.nan
            exit_share = np.nan
            transfer_share = np.nan
            replacement_share = np.nan

        # -------------------------------------------------
        # CALIFORNIA EMPLOYMENT OUTLOOK
        # -------------------------------------------------

        st.markdown(
            f"""
            <div class="state-section">
                <div class="state-section-title">
                    California Employment Outlook — 2024–2034
                </div>

                <div class="state-section-subtitle">
                    Statewide employment projections for {title}
                    in California, from the Employment Development
                    Department (EDD).
                </div>

                <div class="state-source-grid">

                    <div class="state-source-item">
                        <div class="state-source-label">
                            2024 Employment
                        </div>
                        <div class="state-source-value">
                            {employment_2024:,.0f}
                        </div>
                    </div>

                    <div class="state-source-item">
                        <div class="state-source-label">
                            2034 Projected Employment
                        </div>
                        <div class="state-source-value">
                            {employment_2034:,.0f}
                        </div>
                    </div>

                    <div class="state-source-item">
                        <div class="state-source-label">
                            Numeric Change
                        </div>
                        <div class="state-source-value">
                            {numeric_change:+,.0f}
                        </div>
                    </div>

                    <div class="state-source-item">
                        <div class="state-source-label">
                            Percentage Change
                        </div>
                        <div class="state-source-value">
                            {percent_change:.1f}%
                        </div>
                    </div>

                    <div class="state-source-item">
                        <div class="state-source-label">
                            Total Job Openings
                        </div>
                        <div class="state-source-value">
                            {total_openings:,.0f}
                        </div>
                    </div>

                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # -------------------------------------------------
        # CALCULATED MEASURES + PIE CHART
        # -------------------------------------------------

        calc_col, chart_col = st.columns([1.05, 1], gap="small")

        with calc_col:

            st.markdown(
                """
                <div class="state-section-title">
                    Calculated Measures
                </div>
                <div class="state-section-subtitle">
                    Key measures calculated from EDD data to
                    provide additional insight.
                </div>
                """,
                unsafe_allow_html=True,
            )

            calculated_df = pd.DataFrame(
                {
                    "Measure": [
                        "Growth share of openings",
                        "Exit share of openings",
                        "Transfer share of openings",
                        "Exits + transfers share of openings",
                    ],
                    "Value": [
                        f"{growth_share:.1f}%",
                        f"{exit_share:.1f}%",
                        f"{transfer_share:.1f}%",
                        f"{replacement_share:.1f}%",
                    ],
                }
            )

            st.dataframe(
                calculated_df,
                hide_index=True,
                width="stretch",
            )

        with chart_col:

            st.markdown(
                """
                <div class="state-section-title">
                    Composition of Projected Job Openings
                </div>
                <div class="state-section-subtitle">
                    Share of total job openings, 2024–2034
                </div>
                """,
                unsafe_allow_html=True,
            )

            opening_composition = pd.DataFrame(
                {
                    "Source": [
                        "Net Employment Growth",
                        "Exits",
                        "Transfers",
                    ],
                    "Share": [
                        growth_share,
                        exit_share,
                        transfer_share,
                    ],
                }
            )

            fig = px.pie(
                opening_composition,
                names="Source",
                values="Share",
            )

            fig.update_traces(
                textposition="inside",
                textinfo="percent",
                hovertemplate=(
                    "<b>%{label}</b><br>"
                    "%{value:.1f}% of projected openings"
                    "<extra></extra>"
                ),
            )

            fig.update_layout(
                height=280,
                margin=dict(t=5, b=5, l=5, r=5),
                legend_title_text="",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )

            st.plotly_chart(
                fig,
                width="stretch",
                config={"displayModeBar": False},
            )

        # -------------------------------------------------
        # RULE-BASED INTERPRETATIONS
        # -------------------------------------------------

        insights = []

        # Employment direction
        if numeric_change > 0:
            insights.append(
                (
                    "Employment is projected to grow.",
                    f"From 2024 to 2034, employment for {title} "
                    f"in California is projected to increase by "
                    f"{numeric_change:,.0f} jobs, a growth rate of "
                    f"{percent_change:.1f}%."
                )
            )

        elif numeric_change < 0:
            insights.append(
                (
                    "Employment is projected to decline.",
                    f"From 2024 to 2034, employment for {title} "
                    f"in California is projected to decrease by "
                    f"{abs(numeric_change):,.0f} jobs, a change of "
                    f"{percent_change:.1f}%."
                )
            )

        else:
            insights.append(
                (
                    "Employment is projected to remain relatively flat.",
                    f"From 2024 to 2034, projected employment for "
                    f"{title} in California shows no net change."
                )
            )

        # Replacement vs growth
        if replacement_share > 50:
            insights.append(
                (
                    "Most projected openings come from exits and transfers.",
                    f"From 2024 to 2034, {replacement_share:.1f}% "
                    f"of projected job openings are expected to come "
                    f"from exits and occupational transfers, while "
                    f"{growth_share:.1f}% are associated with net "
                    f"employment growth."
                )
            )

        elif growth_share > 50:
            insights.append(
                (
                    "Most projected openings come from employment growth.",
                    f"From 2024 to 2034, {growth_share:.1f}% "
                    f"of projected openings are associated with net "
                    f"employment growth."
                )
            )

        # Largest source of openings
        source_shares = {
            "Net employment growth": growth_share,
            "Exits": exit_share,
            "Transfers": transfer_share,
        }

        largest_source = max(
            source_shares,
            key=source_shares.get
        )

        if largest_source == "Transfers":
            comparison_text = (
                f"Transfers represent {transfer_share:.1f}% of "
                f"projected openings, compared with "
                f"{exit_share:.1f}% from exits and "
                f"{growth_share:.1f}% from employment growth."
            )

        elif largest_source == "Exits":
            comparison_text = (
                f"Exits represent {exit_share:.1f}% of "
                f"projected openings, compared with "
                f"{transfer_share:.1f}% from transfers and "
                f"{growth_share:.1f}% from employment growth."
            )

        else:
            comparison_text = (
                f"Net employment growth represents "
                f"{growth_share:.1f}% of projected openings, "
                f"compared with {exit_share:.1f}% from exits "
                f"and {transfer_share:.1f}% from transfers."
            )

        insights.append(
            (
                f"{largest_source} account for the largest share.",
                comparison_text,
            )
        )

        # -------------------------------------------------
        # WHAT THE DATA SHOWS
        # -------------------------------------------------

        st.markdown(
            """
            <div class="state-section-title">
                What the Data Shows
            </div>
            <div class="state-section-subtitle">
                Key takeaways based on the EDD data and
                calculated measures.
            </div>
            """,
            unsafe_allow_html=True,
        )

        for insight_title, insight_text in insights:

            st.markdown(
                f"""
                <div class="insight-row">
                    <div class="insight-title">
                        {insight_title}
                    </div>
                    <div class="insight-text">
                        {insight_text}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # -------------------------------------------------
        # SUGGESTED FOCUS
        # -------------------------------------------------

        suggestions = []

        if replacement_share > 50:
            suggestions.append(
                "Strengthen retention and talent-pipeline planning."
            )

        if (
            transfer_share > exit_share
            and transfer_share > growth_share
        ):
            suggestions.append(
                "Review internal mobility and career-development "
                "opportunities."
            )

        if (
            exit_share > transfer_share
            and exit_share > growth_share
        ):
            suggestions.append(
                "Strengthen workforce continuity and succession planning."
            )

        if numeric_change > 0:
            suggestions.append(
                "Maintain recruiting capacity for continued statewide growth."
            )

        if replacement_share > 50 and numeric_change > 0:
            suggestions.append(
                "Plan for replacement hiring in addition to expansion hiring."
            )

        if numeric_change < 0:
            suggestions.append(
                "Prioritize replacement needs and critical-role coverage "
                "rather than expansion hiring."
            )

        # Remove duplicates while preserving order
        suggestions = list(dict.fromkeys(suggestions))

        suggestion_html = "".join(
            f"<li>{suggestion}</li>"
            for suggestion in suggestions
        )

        st.markdown(
            f"""
            <div class="state-section">
                <div class="state-section-title">
                    Suggested Focus
                </div>

                <div class="state-section-subtitle">
                    Workforce planning considerations based on the
                    state outlook for {title} in California.
                </div>

                <ul class="focus-list">
                    {suggestion_html}
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption(
            "Source: California Employment Development Department "
            "(EDD), Occupational Employment Projections, 2024–2034. "
            "Total Job Openings represents the full 10-year projection "
            "period."
        )
    return locals()


def render_labor_market():
    st.subheader("Labor Market")
    st.caption(
        "Local workforce availability, compensation, and what it means "
        "for your hiring strategy."
    )

    if local is None:

        st.warning(
            "BLS OEWS does not have a detailed local record for this "
            "occupation in the selected metro."
        )

    else:

        # -------------------------------------------------
        # SOURCE VALUES
        # -------------------------------------------------

        local_employment = pd.to_numeric(
            local["TOT_EMP"], errors="coerce"
        )

        jobs_per_1000 = pd.to_numeric(
            local["JOBS_1000"], errors="coerce"
        )

        location_quotient = pd.to_numeric(
            local["LOC_QUOTIENT"], errors="coerce"
        )

        median_wage = pd.to_numeric(
            local["A_MEDIAN"], errors="coerce"
        )

        mean_wage = pd.to_numeric(
            local["A_MEAN"], errors="coerce"
        )

        pct25_wage = pd.to_numeric(
            local["A_PCT25"], errors="coerce"
        )

        pct75_wage = pd.to_numeric(
            local["A_PCT75"], errors="coerce"
        )

        pct90_wage = pd.to_numeric(
            local["A_PCT90"], errors="coerce"
        )

        # -------------------------------------------------
        # LOCAL WORKFORCE AVAILABILITY
        # -------------------------------------------------

        st.markdown(
            f"### Local Workforce Availability — {metro_name}"
        )

        a, b, c = st.columns(3)

        a.metric(
            "Local Employment",
            fmt_int(local_employment),
        )

        b.metric(
            "Jobs per 1,000",
            (
                f"{jobs_per_1000:.2f}"
                if pd.notna(jobs_per_1000)
                else "N/A"
            ),
        )

        c.metric(
            "Location Quotient",
            (
                f"{location_quotient:.2f}"
                if pd.notna(location_quotient)
                else "N/A"
            ),
        )

        st.write("")

        # -------------------------------------------------
        # LOCAL COMPENSATION
        # -------------------------------------------------

        st.markdown("### Local Compensation")

        m1, m2 = st.columns(2)

        m1.metric(
            "Median Annual Wage",
            fmt_money(median_wage),
        )

        m2.metric(
            "Mean Annual Wage",
            fmt_money(mean_wage),
        )

        wage_values = pd.DataFrame(
            {
                "Wage Point": [
                    "25th percentile",
                    "Median",
                    "75th percentile",
                    "90th percentile",
                ],
                "Annual Wage": [
                    pct25_wage,
                    median_wage,
                    pct75_wage,
                    pct90_wage,
                ],
            }
        ).dropna()

        if not wage_values.empty:

            fig = px.bar(
                wage_values,
                x="Annual Wage",
                y="Wage Point",
                orientation="h",
                text="Annual Wage",
            )

            fig.update_traces(
                texttemplate="$%{text:,.0f}",
                textposition="outside",
                marker_color="#316ff6",
            )

            fig.update_layout(
                height=330,
                xaxis_title="Annual wage",
                yaxis_title=None,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(
                    t=15,
                    l=10,
                    r=60,
                    b=10,
                ),
            )

            st.plotly_chart(
                fig,
                width="stretch",
                config={"displayModeBar": False},
            )

        # -------------------------------------------------
        # CALCULATED MEASURES
        # -------------------------------------------------

        mean_median_diff_pct = (
            (mean_wage - median_wage) / median_wage * 100
            if (
                pd.notna(mean_wage)
                and pd.notna(median_wage)
                and median_wage != 0
            )
            else np.nan
        )

        wage_spread_25_90 = (
            pct90_wage - pct25_wage
            if (
                pd.notna(pct90_wage)
                and pd.notna(pct25_wage)
            )
            else np.nan
        )

        median_to_90_pct = (
            (pct90_wage - median_wage) / median_wage * 100
            if (
                pd.notna(pct90_wage)
                and pd.notna(median_wage)
                and median_wage != 0
            )
            else np.nan
        )

        st.markdown("### Calculated Measures")

        cm1, cm2, cm3 = st.columns(3)

        with cm1:
            st.metric(
                "Mean vs. Median Wage Difference",
                (
                    f"{mean_median_diff_pct:+.1f}%"
                    if pd.notna(mean_median_diff_pct)
                    else "N/A"
                ),
            )

        with cm2:
            st.metric(
                "25th–90th Percentile Wage Spread",
                (
                    fmt_money(wage_spread_25_90)
                    if pd.notna(wage_spread_25_90)
                    else "N/A"
                ),
            )

        with cm3:
            st.metric(
                "Median to 90th Percentile Increase",
                (
                    f"{median_to_90_pct:+.1f}%"
                    if pd.notna(median_to_90_pct)
                    else "N/A"
                ),
            )

        # -------------------------------------------------
        # RULE-BASED INTERPRETATIONS
        # -------------------------------------------------

        insights = []

        # Location quotient interpretation
        if pd.notna(location_quotient):

            if location_quotient > 1:
                insights.append(
                    (
                        "The occupation is more concentrated in the selected metro.",
                        (
                            f"The location quotient is "
                            f"{location_quotient:.2f}, meaning {title} "
                            f"make up a larger share of employment in "
                            f"{metro_name} than they do nationally."
                        ),
                    )
                )

            elif location_quotient < 1:
                insights.append(
                    (
                        "The occupation is less concentrated in the selected metro.",
                        (
                            f"The location quotient is "
                            f"{location_quotient:.2f}, meaning {title} "
                            f"make up a smaller share of employment in "
                            f"{metro_name} than they do nationally."
                        ),
                    )
                )

            else:
                insights.append(
                    (
                        "Local occupational concentration is close to the national average.",
                        (
                            "The location quotient is approximately 1.00, "
                            "indicating that the occupation's share of local "
                            "employment is similar to its national share."
                        ),
                    )
                )

        # Mean vs median interpretation
        if pd.notna(mean_median_diff_pct):

            if mean_median_diff_pct > 0:
                insights.append(
                    (
                        "Mean pay is above median pay.",
                        (
                            f"Mean annual pay is "
                            f"{fmt_money(mean_wage)} compared with a "
                            f"median of {fmt_money(median_wage)}, "
                            f"a difference of about "
                            f"{mean_median_diff_pct:.1f}%."
                        ),
                    )
                )

            elif mean_median_diff_pct < 0:
                insights.append(
                    (
                        "Mean pay is below median pay.",
                        (
                            f"Mean annual pay is "
                            f"{fmt_money(mean_wage)} compared with a "
                            f"median of {fmt_money(median_wage)}, "
                            f"a difference of about "
                            f"{abs(mean_median_diff_pct):.1f}%."
                        ),
                    )
                )

            else:
                insights.append(
                    (
                        "Mean and median pay are nearly identical.",
                        (
                            f"Both measures are approximately "
                            f"{fmt_money(median_wage)}."
                        ),
                    )
                )

        # Wage-range interpretation
        if pd.notna(wage_spread_25_90):

            insights.append(
                (
                    "The local wage distribution spans a wide range.",
                    (
                        f"The 25th percentile wage is "
                        f"{fmt_money(pct25_wage)}, while the "
                        f"90th percentile wage is "
                        f"{fmt_money(pct90_wage)}, a spread of "
                        f"{fmt_money(wage_spread_25_90)}."
                    ),
                )
            )

        # -------------------------------------------------
        # WHAT THE DATA SHOWS
        # -------------------------------------------------

        st.write("")
        st.markdown("### What the Data Shows")

        for insight_title, insight_text in insights:

            st.markdown(
                f"""
                <div class="insight-row">
                    <div class="insight-title">
                        {insight_title}
                    </div>
                    <div class="insight-text">
                        {insight_text}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # -------------------------------------------------
        # SUGGESTED FOCUS
        # -------------------------------------------------

        suggestions = []

        if (
            pd.notna(pct25_wage)
            and pd.notna(median_wage)
            and pd.notna(pct90_wage)
        ):
            suggestions.append(
                "Use the local wage distribution when setting "
                "compensation ranges."
            )

        if pd.notna(location_quotient):

            if location_quotient > 1:
                suggestions.append(
                    "Account for the occupation's higher local "
                    "concentration when planning recruiting."
                )

            elif location_quotient < 1:
                suggestions.append(
                    "Broaden sourcing strategies when local "
                    "occupational concentration is relatively low."
                )

        if (
            pd.notna(median_to_90_pct)
            and median_to_90_pct > 0
        ):
            suggestions.append(
                "Monitor upper-market compensation when recruiting "
                "experienced talent."
            )

        suggestions = list(dict.fromkeys(suggestions))

        suggestion_html = "".join(
            f"<li>{suggestion}</li>"
            for suggestion in suggestions
        )

        st.markdown(
            f"""
            <div class="state-section">
                <div class="state-section-title">
                    Suggested Focus
                </div>

                <div class="state-section-subtitle">
                    Workforce planning considerations based on the
                    local labor market for {title} in {metro_name}.
                </div>

                <ul class="focus-list">
                    {suggestion_html}
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption(
            "Source: U.S. Bureau of Labor Statistics "
            "Occupational Employment and Wage Statistics (OEWS)."
        )
    return locals()


def render_talent_pipeline():
    st.subheader("Talent Pipeline")
    st.caption(
        "Local graduate supply from related academic programs and institutions."
    )

    pipeline_df = local_talent_pipeline(
        selected_soc,
        area_code,
    )

    if pipeline_df.empty:

        st.info(
            f"No bachelor's-degree IPEDS completions linked to "
            f"{title} were found in {metro_name} for the latest "
            f"IPEDS year."
        )

    else:

        # -------------------------------------------------
        # SOURCE DATA PREPARATION
        # -------------------------------------------------

        pipeline_df = pipeline_df.copy()

        pipeline_df["completions_total"] = pd.to_numeric(
            pipeline_df["completions_total"],
            errors="coerce",
        ).fillna(0)

        latest_year = int(
            pd.to_numeric(
                pipeline_df["year"],
                errors="coerce",
            ).max()
        )

        total_graduates = pipeline_df[
            "completions_total"
        ].sum()

        # Program totals
        programs = (
            pipeline_df
            .groupby(
                ["cip_code", "cip_title"],
                as_index=False,
            )["completions_total"]
            .sum()
            .sort_values(
                "completions_total",
                ascending=False,
            )
        )

        # Institution totals
        institutions = (
            pipeline_df
            .groupby(
                [
                    "unitid",
                    "institution_name",
                    "city",
                    "state_abbr",
                ],
                as_index=False,
                dropna=False,
            )["completions_total"]
            .sum()
            .sort_values(
                "completions_total",
                ascending=False,
            )
        )

        # -------------------------------------------------
        # CALCULATED MEASURES
        # -------------------------------------------------

        if total_graduates > 0:

            largest_program_share = (
                programs.iloc[0]["completions_total"]
                / total_graduates
                * 100
                if not programs.empty
                else np.nan
            )

            top2_program_share = (
                programs.head(2)["completions_total"].sum()
                / total_graduates
                * 100
                if not programs.empty
                else np.nan
            )

            largest_institution_share = (
                institutions.iloc[0]["completions_total"]
                / total_graduates
                * 100
                if not institutions.empty
                else np.nan
            )

            top3_institution_share = (
                institutions.head(3)["completions_total"].sum()
                / total_graduates
                * 100
                if not institutions.empty
                else np.nan
            )

        else:

            largest_program_share = np.nan
            top2_program_share = np.nan
            largest_institution_share = np.nan
            top3_institution_share = np.nan

        top_program_name = (
            programs.iloc[0]["cip_title"]
            if not programs.empty
            else "N/A"
        )

        top_institution_name = (
            institutions.iloc[0]["institution_name"]
            if not institutions.empty
            else "N/A"
        )

        program_count = (
            int(programs["cip_code"].nunique())
            if not programs.empty
            else 0
        )

        institution_count = (
            int(institutions["unitid"].nunique())
            if not institutions.empty
            else 0
        )

        # -------------------------------------------------
        # MAIN CONTENT:
        # PROGRAM CHART + CALCULATED MEASURES
        # -------------------------------------------------

        left_col, calc_col = st.columns(
            [1.55, 0.85],
            gap="large",
        )

        with left_col:

            st.markdown(
                "### Local Graduates from Related Academic Programs"
            )

            st.caption(
                f"Number of bachelor's degree graduates in related "
                f"programs, {latest_year}. Source: IPEDS "
                f"(selected metro area)."
            )

            display_programs = (
                programs
                .head(6)
                .copy()
            )

            if not display_programs.empty:

                # If there are more than 6 programs, combine the remainder
                # into "Other Related Programs" so the chart stays readable.
                if len(programs) > 6:

                    top5 = programs.head(5).copy()

                    other_total = (
                        programs.iloc[5:][
                            "completions_total"
                        ].sum()
                    )

                    other_row = pd.DataFrame(
                        {
                            "cip_code": ["Other"],
                            "cip_title": [
                                "Other Related Programs"
                            ],
                            "completions_total": [
                                other_total
                            ],
                        }
                    )

                    display_programs = pd.concat(
                        [top5, other_row],
                        ignore_index=True,
                    )

                fig = px.bar(
                    display_programs.sort_values(
                        "completions_total"
                    ),
                    x="completions_total",
                    y="cip_title",
                    orientation="h",
                    text="completions_total",
                )

                fig.update_traces(
                    marker_color="#316ff6",
                    texttemplate="%{text:,.0f}",
                    textposition="outside",
                )

                fig.update_layout(
                    height=360,
                    xaxis_title="Number of Graduates",
                    yaxis_title=None,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    margin=dict(
                        t=20,
                        l=10,
                        r=50,
                        b=10,
                    ),
                )

                st.plotly_chart(
                    fig,
                    width="stretch",
                    config={
                        "displayModeBar": False
                    },
                )

        with calc_col:

            st.markdown("### Calculated Measures")

            st.caption(
                "Key measures used to understand pipeline concentration."
            )

            st.metric(
                "Largest Program Share",
                (
                    f"{largest_program_share:.1f}%"
                    if pd.notna(
                        largest_program_share
                    )
                    else "N/A"
                ),
            )

            st.metric(
                "Top 2 Program Share",
                (
                    f"{top2_program_share:.1f}%"
                    if pd.notna(
                        top2_program_share
                    )
                    else "N/A"
                ),
            )

            st.metric(
                "Largest Institution Share",
                (
                    f"{largest_institution_share:.1f}%"
                    if pd.notna(
                        largest_institution_share
                    )
                    else "N/A"
                ),
            )

            st.metric(
                "Top 3 Institution Share",
                (
                    f"{top3_institution_share:.1f}%"
                    if pd.notna(
                        top3_institution_share
                    )
                    else "N/A"
                ),
            )

        # -------------------------------------------------
        # INSTITUTION TABLE
        # -------------------------------------------------

        st.markdown(
            "### Local Institutions Producing the Most Related Graduates"
        )

        st.caption(
            f"Top institutions by number of related bachelor's "
            f"degree graduates, {latest_year}. Source: IPEDS "
            f"(selected metro area)."
        )

        institutions_display = (
            institutions
            .head(8)
            .copy()
        )

        if not institutions_display.empty:

            institutions_display["Location"] = (
                institutions_display[
                    "city"
                ].fillna("")
                + ", "
                + institutions_display[
                    "state_abbr"
                ].fillna("")
            )

            institutions_display[
                "Bachelor's Graduates"
            ] = institutions_display[
                "completions_total"
            ]

            institutions_display[
                "Share of Total"
            ] = (
                institutions_display[
                    "completions_total"
                ]
                / total_graduates
                * 100
            ).map(
                lambda x: (
                    f"{x:.1f}%"
                    if pd.notna(x)
                    else "N/A"
                )
            )

            institutions_display.insert(
                0,
                "#",
                range(
                    1,
                    len(
                        institutions_display
                    ) + 1,
                ),
            )

            st.dataframe(
                institutions_display[
                    [
                        "#",
                        "institution_name",
                        "Location",
                        "Bachelor's Graduates",
                        "Share of Total",
                    ]
                ].rename(
                    columns={
                        "institution_name": "Institution",
                    }
                ),
                hide_index=True,
                width="stretch",
            )

        # -------------------------------------------------
        # RULE-BASED INTERPRETATIONS
        # -------------------------------------------------

        insights = []

        if pd.notna(
            largest_program_share
        ):

            if largest_program_share > 50:

                insights.append(
                    (
                        "The graduate pipeline is concentrated "
                        "in one academic program.",
                        (
                            f"{top_program_name} accounts for "
                            f"about "
                            f"{largest_program_share:.1f}% of "
                            f"related bachelor's graduates in "
                            f"the selected metro."
                        ),
                    )
                )

            else:

                insights.append(
                    (
                        "The graduate pipeline is distributed "
                        "across multiple academic programs.",
                        (
                            f"The largest related academic "
                            f"program accounts for "
                            f"{largest_program_share:.1f}% of "
                            f"related bachelor's graduates in "
                            f"the selected metro."
                        ),
                    )
                )

        if pd.notna(
            top3_institution_share
        ):

            if top3_institution_share > 50:

                insights.append(
                    (
                        "A small number of institutions produce "
                        "most related graduates.",
                        (
                            f"The top three institutions account "
                            f"for "
                            f"{top3_institution_share:.1f}% of "
                            f"related bachelor's graduates."
                        ),
                    )
                )

            else:

                insights.append(
                    (
                        "Graduate production is distributed across "
                        "multiple institutions.",
                        (
                            f"The top three institutions account "
                            f"for "
                            f"{top3_institution_share:.1f}% of "
                            f"related bachelor's graduates."
                        ),
                    )
                )

        if (
            pd.notna(
                largest_program_share
            )
            and institution_count > 1
        ):

            if largest_program_share > 50:

                insights.append(
                    (
                        "The local pipeline includes multiple "
                        "institutions but limited program diversity.",
                        (
                            f"While {institution_count} institutions "
                            f"produce related graduates, the "
                            f"majority come from a single academic "
                            f"program."
                        ),
                    )
                )

            else:

                insights.append(
                    (
                        "The local pipeline shows both program and "
                        "institution diversity.",
                        (
                            f"Related graduates are produced across "
                            f"{program_count} academic programs and "
                            f"{institution_count} institutions."
                        ),
                    )
                )

        # -------------------------------------------------
        # WHAT THE DATA SHOWS
        # -------------------------------------------------

        st.write("")
        st.markdown(
            "### What the Data Shows"
        )

        for (
            insight_title,
            insight_text,
        ) in insights:

            st.markdown(
                f"""
                <div class="insight-row">
                    <div class="insight-title">
                        {insight_title}
                    </div>

                    <div class="insight-text">
                        {insight_text}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # -------------------------------------------------
        # SUGGESTED FOCUS
        # -------------------------------------------------

        suggestions = []

        if not institutions.empty:

            suggestions.append(
                "Build recruiting relationships with institutions "
                "producing the largest graduate pools."
            )

        if (
            pd.notna(
                largest_program_share
            )
            and largest_program_share > 50
        ):

            suggestions.append(
                "Consider outreach beyond the dominant academic "
                "program when seeking alternative educational "
                "backgrounds."
            )

            suggestions.append(
                "Use smaller related programs as supplemental "
                "sourcing channels rather than primary pipelines."
            )

        if (
            pd.notna(
                top3_institution_share
            )
            and top3_institution_share > 50
        ):

            suggestions.append(
                "Diversify campus recruiting when graduate "
                "production is concentrated among only a few "
                "institutions."
            )

        elif (
            pd.notna(
                top3_institution_share
            )
            and top3_institution_share <= 50
        ):

            suggestions.append(
                "Maintain recruiting outreach across multiple "
                "institutions when the graduate pipeline is "
                "broadly distributed."
            )

        suggestions = list(
            dict.fromkeys(
                suggestions
            )
        )

        suggestion_html = "".join(
            f"<li>{suggestion}</li>"
            for suggestion in suggestions
        )

        st.markdown(
            f"""
            <div class="state-section">

                <div class="state-section-title">
                    Suggested Focus
                </div>

                <div class="state-section-subtitle">
                    Recruiting and talent-pipeline considerations
                    based on related bachelor's graduates in
                    {metro_name}.
                </div>

                <ul class="focus-list">
                    {suggestion_html}
                </ul>

            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption(
            "Source: IPEDS Completions and institution data, "
            "connected to the selected occupation through the "
            "CIP-SOC crosswalk. Graduate counts represent related "
            "academic programs and do not assume that all graduates "
            "enter the selected occupation."
        )
    return locals()


def render_skills_requirements():
    st.subheader("Skills & Requirements")
    st.caption(
        "Key skills, knowledge areas, education requirements, "
        "and in-demand software for this occupation."
    )

    # -------------------------------------------------
    # TYPICAL EDUCATION NEEDED FOR ENTRY
    # -------------------------------------------------

    typical_education = (
        proj["typical_education_needed_for_entry"]
        if proj is not None
        else None
    )

    st.markdown("### Typical Education Needed for Entry")

    metric_card(
        " ",
        typical_education or "N/A",
        "Source: BLS Employment Projections",
    )

    # -------------------------------------------------
    # ESSENTIAL SKILLS
    # -------------------------------------------------

    st.markdown("### Essential Skills")

    skills_df = top_skills(selected_onet)

    if skills_df.empty:

        st.info(
            "No essential-skill data is currently available "
            "for this occupation."
        )

    else:

        skills_display = (
            skills_df
            .copy()
            .sort_values("data_value")
        )

        fig = px.bar(
            skills_display,
            x="data_value",
            y="element_name",
            orientation="h",
            text="data_value",
        )

        fig.update_traces(
            marker_color="#6b57ed",
            texttemplate="%{text:.2f}",
            textposition="outside",
        )

        fig.update_layout(
            height=330,
            xaxis_title="Importance",
            yaxis_title=None,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(
                l=0,
                r=40,
                t=5,
                b=25,
            ),
        )

        st.plotly_chart(
            fig,
            width="stretch",
            config={"displayModeBar": False},
        )

        st.caption("Source: O*NET")

    # -------------------------------------------------
    # KNOWLEDGE
    # -------------------------------------------------

    st.markdown("### Knowledge")

    knowledge_df = top_knowledge(selected_onet)

    if knowledge_df.empty:

        st.info(
            "No O*NET knowledge data is currently available "
            "for this occupation."
        )

    else:

        knowledge_display = (
            knowledge_df
            .copy()
            .sort_values("data_value")
        )

        fig = px.bar(
            knowledge_display,
            x="data_value",
            y="element_name",
            orientation="h",
            text="data_value",
        )

        fig.update_traces(
            marker_color="#2374f0",
            texttemplate="%{text:.2f}",
            textposition="outside",
        )

        fig.update_layout(
            height=330,
            xaxis_title="Importance",
            yaxis_title=None,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(
                l=0,
                r=40,
                t=5,
                b=25,
            ),
        )

        st.plotly_chart(
            fig,
            width="stretch",
            config={"displayModeBar": False},
        )

        st.caption("Source: O*NET")

    # -------------------------------------------------
    # IN-DEMAND SOFTWARE
    # -------------------------------------------------

    st.markdown("### In-Demand Software")

    software_df = software_skills(selected_onet)

    if software_df.empty:

        st.info(
            "No in-demand software data is currently available "
            "for this occupation."
        )

    else:

        software_list = (
            software_df["workplace_example"]
            .dropna()
            .astype(str)
            .drop_duplicates()
            .tolist()
        )

        chips = "".join(
            f'<span class="chip">{software}</span>'
            for software in software_list
        )

        st.markdown(
            chips,
            unsafe_allow_html=True,
        )

        st.caption("Source: O*NET")

    # -------------------------------------------------
    # HIRING & DEVELOPMENT FOCUS
    # -------------------------------------------------

    focus_items = []

    # Highest-ranked essential skills
    if not skills_df.empty:

        top_skill_names = (
            skills_df
            .sort_values(
                "data_value",
                ascending=False,
            )
            .head(3)["element_name"]
            .dropna()
            .astype(str)
            .tolist()
        )

        if top_skill_names:

            skill_text = ", ".join(
                top_skill_names
            )

            focus_items.append(
                "Emphasize the highest-ranked essential skills "
                f"({skill_text}) in job requirements and "
                "interview criteria."
            )

    # Leading knowledge areas
    if not knowledge_df.empty:

        top_knowledge_names = (
            knowledge_df
            .sort_values(
                "data_value",
                ascending=False,
            )
            .head(2)["element_name"]
            .dropna()
            .astype(str)
            .tolist()
        )

        if top_knowledge_names:

            knowledge_text = ", ".join(
                top_knowledge_names
            )

            focus_items.append(
                "Use the leading knowledge areas "
                f"({knowledge_text}) to guide training "
                "and development priorities."
            )

    # In-demand software
    if not software_df.empty:

        focus_items.append(
            "Use the in-demand software list to inform "
            "technical screening and upskilling priorities."
        )

    # Education requirement
    if (
        typical_education is not None
        and str(typical_education).strip()
        and str(typical_education).strip().upper() != "N/A"
    ):

        focus_items.append(
            "Use the typical entry-education requirement as "
            "one hiring reference point alongside the occupation's "
            "actual skill, knowledge, and technology requirements."
        )

    focus_items = list(
        dict.fromkeys(
            focus_items
        )
    )

    focus_html = "".join(
        f"<li>{item}</li>"
        for item in focus_items
    )

    st.markdown(
        f"""
        <div class="state-section">

            <div class="state-section-title">
                Hiring & Development Focus
            </div>

            <div class="state-section-subtitle">
                Practical hiring and development considerations based
                on the displayed requirements for {title}.
            </div>

            <ul class="focus-list">
                {focus_html}
            </ul>

        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(
        "Sources: O*NET occupational skills, knowledge, and software "
        "data; BLS Employment Projections for typical education "
        "needed for entry."
    )
    return locals()


def render_related_occupations():
    st.subheader("Related Occupations")
    st.caption(
        f"Explore occupations with similar skills and work activities "
        f"that may be potential recruiting sources for {title}."
    )

    st.caption(
        "Related occupations are sourced from O*NET and ranked using "
        "Better Decisions labor-market criteria."
    )

    if talent_df.empty:

        st.info(
            "No related-occupation source data is currently available "
            "for this occupation."
        )

    else:

        td = talent_df.copy()

        # -------------------------------------------------
        # PREPARE RANKING
        # -------------------------------------------------

        td = td[
            td["talent_pool_score"].notna()
        ].copy()

        td = td.sort_values(
            "talent_pool_score",
            ascending=False,
        ).reset_index(drop=True)

        if td.empty:

            st.info(
                "No alternative talent-pool scores are currently available "
                "for this occupation."
            )

        else:

            td["Rank"] = td.index + 1

            top = td.iloc[0]

            top_name = str(
                top["related_title"]
            )

            top_score = float(
                top["talent_pool_score"]
            )

            top_strength = (
                str(top["talent_pool_strength"])
                if pd.notna(
                    top["talent_pool_strength"]
                )
                else talent_category(
                    top_score
                )
            )

            # -------------------------------------------------
            # TOP ALTERNATIVE TALENT POOL
            # -------------------------------------------------

            st.markdown("### Top Alternative Talent Pool")

            top_col1, top_col2, top_col3 = st.columns(
                [2.2, 0.7, 0.9]
            )

            with top_col1:
                st.markdown(
                    f"#### {top_name}"
                )

            with top_col2:
                st.metric(
                    "Score",
                    f"{top_score:.1f}",
                )

            with top_col3:
                st.metric(
                    "Strength",
                    top_strength,
                )

            st.caption(
                "Highest Better Decisions Alternative Talent Pool score "
                "among the related occupations evaluated."
            )

            # -------------------------------------------------
            # ALTERNATIVE TALENT POOL RANKING
            # -------------------------------------------------

            st.markdown(
                "### Alternative Talent Pool Ranking"
            )

            ranking_display = td[
                [
                    "Rank",
                    "related_title",
                    "talent_pool_score",
                    "talent_pool_strength",
                ]
            ].copy()

            ranking_display[
                "Score"
            ] = ranking_display[
                "talent_pool_score"
            ].map(
                lambda x: (
                    f"{x:.1f}"
                    if pd.notna(x)
                    else "N/A"
                )
            )

            ranking_display = ranking_display.rename(
                columns={
                    "related_title": "Related Occupation",
                    "talent_pool_strength": "Strength",
                }
            )

            st.dataframe(
                ranking_display[
                    [
                        "Rank",
                        "Related Occupation",
                        "Score",
                        "Strength",
                    ]
                ],
                hide_index=True,
                width="stretch",
            )

            # -------------------------------------------------
            # RULE-BASED INTERPRETATIONS
            # -------------------------------------------------

            insights = []

            # 1) Strongest overall candidate
            insights.append(
                (
                    f"{top_name} is the strongest alternative talent pool.",
                    (
                        f"It has the highest Better Decisions talent-pool "
                        f"score ({top_score:.1f}) among the related "
                        f"occupations evaluated."
                    ),
                )
            )

            # 2) Strongest component for top occupation
            component_map = {
                "Occupational similarity": (
                    top.get(
                        "occupational_similarity_score",
                        np.nan,
                    )
                ),
                "Local employment": (
                    top.get(
                        "local_employment_score",
                        np.nan,
                    )
                ),
                "Location quotient": (
                    top.get(
                        "lq_score",
                        np.nan,
                    )
                ),
                "Compensation fit": (
                    top.get(
                        "compensation_fit",
                        np.nan,
                    )
                ),
                "Inverse projected growth": (
                    top.get(
                        "inverse_growth_score",
                        np.nan,
                    )
                ),
            }

            available_components = {
                name: float(value)
                for name, value in component_map.items()
                if value is not None
                and pd.notna(value)
            }

            sorted_components = sorted(
                available_components.items(),
                key=lambda item: item[1],
                reverse=True,
            )

            if sorted_components:

                strongest_component_name = (
                    sorted_components[0][0]
                )

                strongest_component_value = (
                    sorted_components[0][1]
                )

                component_explanations = {
                    "Occupational similarity": (
                        "Occupational similarity is the strongest "
                        "component for this occupation."
                    ),
                    "Local employment": (
                        "Local employment is the strongest "
                        "component for this occupation."
                    ),
                    "Location quotient": (
                        "Local concentration is the strongest "
                        "component for this occupation."
                    ),
                    "Compensation fit": (
                        "Compensation alignment is the strongest "
                        "component for this occupation."
                    ),
                    "Inverse projected growth": (
                        "Lower competing projected demand is the strongest "
                        "component for this occupation."
                    ),
                }

                insights.append(
                    (
                        component_explanations[
                            strongest_component_name
                        ],
                        (
                            f"{strongest_component_name} has the highest "
                            f"component score ({strongest_component_value:.1f}) "
                            f"among the factors used in the ranking."
                        ),
                    )
                )

            # 3) Count of Strong / Good alternatives
            strong_count = int(
                (
                    td[
                        "talent_pool_strength"
                    ]
                    == "Strong"
                ).sum()
            )

            good_count = int(
                (
                    td[
                        "talent_pool_strength"
                    ]
                    == "Good"
                ).sum()
            )

            if strong_count > 1:

                insights.append(
                    (
                        "Multiple Strong alternative talent pools are available.",
                        (
                            f"{strong_count} related occupations are rated "
                            f"Strong under the Better Decisions ranking."
                        ),
                    )
                )

            elif strong_count == 1 and good_count > 0:

                insights.append(
                    (
                        "The strongest option is supported by additional Good alternatives.",
                        (
                            f"The ranking contains 1 Strong occupation and "
                            f"{good_count} Good alternative"
                            f"{'s' if good_count != 1 else ''}."
                        ),
                    )
                )

            elif strong_count == 0 and good_count > 0:

                insights.append(
                    (
                        "The ranking includes Good alternative talent pools.",
                        (
                            f"{good_count} related occupation"
                            f"{'s are' if good_count != 1 else ' is'} "
                            f"rated Good."
                        ),
                    )
                )

            # -------------------------------------------------
            # WHAT THE DATA SHOWS
            # -------------------------------------------------

            st.write("")
            st.markdown(
                "### What the Data Shows"
            )

            for (
                insight_title,
                insight_text,
            ) in insights:

                st.markdown(
                    f"""
                    <div class="insight-row">

                        <div class="insight-title">
                            {insight_title}
                        </div>

                        <div class="insight-text">
                            {insight_text}
                        </div>

                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # -------------------------------------------------
            # SUGGESTED FOCUS
            # -------------------------------------------------

            suggestions = []

            # Uses established Better Decisions categories:
            # Strong = 75–100
            # Good = 60–74
            # Moderate = 45–59
            # Limited = below 45

            if top_strength == "Strong":

                suggestions.append(
                    f"Expand sourcing to {top_name} and other Strong "
                    f"alternative talent pools when exact-title candidates "
                    f"are limited."
                )

            elif top_strength == "Good":

                suggestions.append(
                    f"Consider {top_name} as an additional sourcing pool, "
                    f"while reviewing transferable requirements before "
                    f"treating it as a direct substitute."
                )

            elif top_strength in [
                "Moderate",
                "Limited",
            ]:

                suggestions.append(
                    "Use related occupations as supplemental sourcing options "
                    "rather than primary alternatives when stronger matches "
                    "are not available."
                )

            if good_count > 0:

                good_names = (
                    td[
                        td[
                            "talent_pool_strength"
                        ]
                        == "Good"
                    ]["related_title"]
                    .dropna()
                    .astype(str)
                    .head(3)
                    .tolist()
                )

                if good_names:

                    suggestions.append(
                        "Also consider Good alternatives such as "
                        + ", ".join(
                            good_names
                        )
                        + " for broader recruiting exploration."
                    )

            # Transferability reminder applies when any
            # Strong or Good alternative exists.
            if (
                strong_count > 0
                or good_count > 0
            ):

                suggestions.append(
                    "Review transferable skills and training needs before "
                    "treating related occupations as direct substitutes."
                )

            # Data-triggered suggestions based on the top candidate's
            # strongest component scores. No new arbitrary thresholds are used;
            # the logic looks at relative component ranking.

            top_two_components = [
                name
                for name, _ in
                sorted_components[:2]
            ]

            if (
                "Local employment"
                in top_two_components
                or "Location quotient"
                in top_two_components
            ):

                suggestions.append(
                    "Give additional recruiting attention to related "
                    "occupations that combine strong occupational fit "
                    "with favorable local availability."
                )

            if (
                "Compensation fit"
                in top_two_components
            ):

                suggestions.append(
                    "Consider compensation alignment when evaluating "
                    "how realistic a transition may be."
                )

            if (
                "Occupational similarity"
                in top_two_components
            ):

                suggestions.append(
                    "Prioritize closely related occupations when expanding "
                    "sourcing beyond exact-title candidates."
                )

            suggestions = list(
                dict.fromkeys(
                    suggestions
                )
            )

            suggestion_html = "".join(
                f"<li>{suggestion}</li>"
                for suggestion in suggestions
            )

            st.markdown(
                f"""
                <div class="state-section">

                    <div class="state-section-title">
                        Suggested Focus
                    </div>

                    <div class="state-section-subtitle">
                        Recruiting considerations based on the
                        Alternative Talent Pool Ranking for {title}.
                    </div>

                    <ul class="focus-list">
                        {suggestion_html}
                    </ul>

                </div>
                """,
                unsafe_allow_html=True,
            )

            st.caption(
                "Sources: O*NET Related Occupations, BLS OEWS, "
                "and BLS Employment Projections. Alternative Talent "
                "Pool Ranking is a Better Decisions custom indicator."
            )
    return locals()


def render_ai_future_outlook():
    st.subheader("Aging & AI Exposure")
    st.caption(
        f"Explore workforce age trends and AI exposure for {title}, "
        "and what these trends may mean for future workforce planning."
    )

    # -------------------------------------------------
    # SOURCE / DERIVED VALUES
    # -------------------------------------------------

    ai_category = (
        str(ai["relative_ai_exposure"]).strip()
        if ai is not None
        and pd.notna(ai["relative_ai_exposure"])
        else None
    )

    age55_pct = (
        pd.to_numeric(
            age_dist["pct_55_plus"],
            errors="coerce",
        )
        if age_dist is not None
        else (
            pd.to_numeric(
                aging["age55_pct"],
                errors="coerce",
            )
            if aging is not None
            else np.nan
        )
    )

    age65_pct = (
        pd.to_numeric(
            age_dist["pct_65_plus"],
            errors="coerce",
        )
        if age_dist is not None
        else (
            pd.to_numeric(
                aging["age65_pct"],
                errors="coerce",
            )
            if aging is not None
            else np.nan
        )
    )

    median_age = (
        pd.to_numeric(
            age_dist["median_age"],
            errors="coerce",
        )
        if age_dist is not None
        else (
            pd.to_numeric(
                aging["median_age"],
                errors="coerce",
            )
            if aging is not None
            else np.nan
        )
    )

    current_aging_score = (
        pd.to_numeric(
            age_dist["aging_score"],
            errors="coerce",
        )
        if age_dist is not None
        else aging_score
    )

    aging_category = (
        str(age_dist["aging_category"]).strip()
        if age_dist is not None
        and pd.notna(age_dist["aging_category"])
        else (
            category_4(current_aging_score)
            if pd.notna(current_aging_score)
            else None
        )
    )

    cps_year = (
        safe_year(age_dist["year"], None)
        if age_dist is not None
        and pd.notna(age_dist["year"])
        else None
    )

    # -------------------------------------------------
    # TOP SECTION: AGE DISTRIBUTION + AI EXPOSURE
    # -------------------------------------------------

    age_col, ai_col = st.columns(
        [1.35, 0.9],
        gap="large",
    )

    # -------------------------------------------------
    # WORKFORCE AGE DISTRIBUTION
    # -------------------------------------------------

    with age_col:

        st.markdown("### Workforce Age Distribution")

        if cps_year is not None:
            st.caption(
                f"Share of employed workers by age group ({cps_year})"
            )
        else:
            st.caption(
                "Share of employed workers by age group"
            )

        if age_dist is None:

            st.info(
                "The individual CPS age-group fields are not yet "
                "available in the database for this occupation."
            )

        else:

            total_employed = pd.to_numeric(
                age_dist[
                    "total_employed_thousands"
                ],
                errors="coerce",
            )

            age_groups = {
                "16–19": pd.to_numeric(
                    age_dist[
                        "age_16_19_thousands"
                    ],
                    errors="coerce",
                ),
                "20–24": pd.to_numeric(
                    age_dist[
                        "age_20_24_thousands"
                    ],
                    errors="coerce",
                ),
                "25–34": pd.to_numeric(
                    age_dist[
                        "age_25_34_thousands"
                    ],
                    errors="coerce",
                ),
                "35–44": pd.to_numeric(
                    age_dist[
                        "age_35_44_thousands"
                    ],
                    errors="coerce",
                ),
                "45–54": pd.to_numeric(
                    age_dist[
                        "age_45_54_thousands"
                    ],
                    errors="coerce",
                ),
                "55–64": pd.to_numeric(
                    age_dist[
                        "age_55_64_thousands"
                    ],
                    errors="coerce",
                ),
                "65+": pd.to_numeric(
                    age_dist[
                        "age_65_plus_thousands"
                    ],
                    errors="coerce",
                ),
            }

            age_chart = pd.DataFrame(
                {
                    "Age Group": list(
                        age_groups.keys()
                    ),
                    "Employment": list(
                        age_groups.values()
                    ),
                }
            )

            if (
                pd.notna(total_employed)
                and total_employed > 0
            ):

                age_chart["Share"] = (
                    age_chart["Employment"]
                    / total_employed
                    * 100
                )

                fig = px.bar(
                    age_chart,
                    x="Age Group",
                    y="Share",
                    text="Share",
                )

                fig.update_traces(
                    marker_color="#3f8cf5",
                    texttemplate="%{text:.1f}%",
                    textposition="outside",
                )

                fig.update_layout(
                    height=330,
                    showlegend=False,
                    yaxis_title="Share of Workers (%)",
                    xaxis_title=None,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    margin=dict(
                        t=20,
                        l=10,
                        r=10,
                        b=10,
                    ),
                )

                st.plotly_chart(
                    fig,
                    width="stretch",
                    config={
                        "displayModeBar": False
                    },
                )

            else:

                st.info(
                    "The CPS total-employment value is not available "
                    "for this occupation."
                )

        age_metric_1, age_metric_2, age_metric_3 = st.columns(
            3
        )

        with age_metric_1:
            st.metric(
                "Median Age",
                (
                    f"{median_age:.1f} years"
                    if pd.notna(median_age)
                    else "N/A"
                ),
            )

        with age_metric_2:
            st.metric(
                "Share Age 55+",
                (
                    f"{age55_pct:.1f}%"
                    if pd.notna(age55_pct)
                    else "N/A"
                ),
            )

        with age_metric_3:
            st.metric(
                "Share Age 65+",
                (
                    f"{age65_pct:.1f}%"
                    if pd.notna(age65_pct)
                    else "N/A"
                ),
            )

    # -------------------------------------------------
    # RELATIVE AI EXPOSURE
    # -------------------------------------------------

    with ai_col:

        st.markdown("### Relative AI Exposure")

        if ai_category is None:

            st.info(
                "No BLS AI exposure record is available "
                "for this occupation."
            )

        else:

            st.markdown(
                f"""
                <div class="state-section">
                    <div class="state-section-title">
                        {ai_category}
                    </div>
                    <div class="state-section-subtitle">
                        BLS relative AI exposure category
                    </div>
                    <div style="
                        color:#53608c;
                        font-size:.84rem;
                        line-height:1.45;
                    ">
                        The BLS Relative AI Exposure category
                        describes exposure to current AI capabilities.
                        It is not a forecast of job loss, employment
                        decline, AI adoption, wages, or productivity.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("### Workforce Aging Exposure")

        if pd.notna(current_aging_score):

            st.metric(
                "Aging Exposure",
                (
                    f"{aging_category} · "
                    f"{current_aging_score:.0f}/100"
                ),
            )

        else:

            st.metric(
                "Aging Exposure",
                "N/A",
            )

        st.caption(
            "Source: BLS CPS Table 11b and BLS AI Exposure Categories"
        )

    # -------------------------------------------------
    # WHAT THE DATA SHOWS
    # Rule-based, using the documented aging categories
    # and direct BLS AI category.
    # -------------------------------------------------

    insights = []

    # Aging interpretation
    if (
        aging_category is not None
        and pd.notna(age55_pct)
    ):

        aging_category_lower = (
            aging_category.lower()
        )

        insights.append(
            (
                f"Workforce aging exposure is "
                f"{aging_category_lower}.",
                (
                    f"{age55_pct:.1f}% of workers are age 55 "
                    f"or older, and the Better Decisions "
                    f"Workforce Aging Exposure category is "
                    f"{aging_category}."
                ),
            )
        )

    # AI interpretation
    if ai_category is not None:

        insights.append(
            (
                f"Relative AI exposure is {ai_category}.",
                (
                    f"BLS classifies {title} as having "
                    f"{ai_category} relative exposure to current "
                    f"AI capabilities. This does not indicate "
                    f"expected job loss."
                ),
            )
        )

    # Combined interpretation:
    # Uses only existing documented aging categories
    # and BLS AI categories. No new score is created.
    high_aging = (
        aging_category in [
            "High",
            "Very High",
        ]
    )

    moderate_aging = (
        aging_category == "Moderate"
    )

    low_aging = (
        aging_category == "Low"
    )

    high_ai = (
        ai_category in [
            "High",
            "Very High",
        ]
    )

    moderate_ai = (
        ai_category == "Moderate"
    )

    low_ai = (
        ai_category == "Low"
    )

    if high_aging and high_ai:

        insights.append(
            (
                "Both workforce continuity and technology change "
                "are prominent considerations.",
                (
                    "The occupation combines elevated workforce "
                    "aging exposure with elevated relative AI "
                    "exposure, so both replacement needs and "
                    "changes in how work may be performed are "
                    "relevant to longer-term planning."
                ),
            )
        )

    elif (
        moderate_aging
        and high_ai
    ):

        insights.append(
            (
                "Technology change is elevated while workforce "
                "aging remains a meaningful consideration.",
                (
                    "The occupation has Moderate workforce aging "
                    "exposure and elevated relative AI exposure. "
                    "Both workforce continuity and technology-related "
                    "skill needs may matter, with AI exposure being "
                    "the higher category."
                ),
            )
        )

    elif (
        low_aging
        and high_ai
    ):

        insights.append(
            (
                "Technology exposure is more prominent than "
                "workforce aging.",
                (
                    "The occupation has Low workforce aging exposure "
                    "but elevated relative AI exposure, making "
                    "technology-related skill and work-process changes "
                    "a more prominent signal in this outlook."
                ),
            )
        )

    elif (
        high_aging
        and low_ai
    ):

        insights.append(
            (
                "Workforce aging is more prominent than AI exposure.",
                (
                    "The occupation has elevated workforce aging "
                    "exposure but Low relative AI exposure, making "
                    "workforce continuity and replacement planning "
                    "the more prominent signal in this outlook."
                ),
            )
        )

    elif (
        high_aging
        and moderate_ai
    ):

        insights.append(
            (
                "Workforce aging is the stronger of the two outlook "
                "signals.",
                (
                    "The occupation has elevated workforce aging "
                    "exposure and Moderate relative AI exposure, "
                    "so continuity and replacement planning are "
                    "more prominent while technology readiness "
                    "remains relevant."
                ),
            )
        )

    elif (
        moderate_aging
        and moderate_ai
    ):

        insights.append(
            (
                "Both outlook signals are moderate.",
                (
                    "Neither workforce aging nor relative AI exposure "
                    "dominates the outlook. Both should remain part "
                    "of longer-term workforce planning."
                ),
            )
        )

    elif (
        moderate_aging
        and low_ai
    ):

        insights.append(
            (
                "Workforce aging is more prominent than AI exposure.",
                (
                    "The occupation has Moderate workforce aging "
                    "exposure and Low relative AI exposure, making "
                    "workforce continuity the more prominent signal "
                    "in this outlook."
                ),
            )
        )

    elif (
        low_aging
        and moderate_ai
    ):

        insights.append(
            (
                "Technology readiness is the more prominent signal.",
                (
                    "The occupation has Low workforce aging exposure "
                    "and Moderate relative AI exposure, making "
                    "technology-related skill development more "
                    "prominent than replacement planning."
                ),
            )
        )

    elif (
        low_aging
        and low_ai
    ):

        insights.append(
            (
                "Neither workforce aging nor AI exposure is elevated.",
                (
                    "Both measures fall in the Low category, so "
                    "neither represents a prominent signal in the "
                    "current future-outlook measures."
                ),
            )
        )

    # -------------------------------------------------
    # DISPLAY: WHAT THE DATA SHOWS
    # -------------------------------------------------

    st.write("")
    st.markdown("### What the Data Shows")

    for (
        insight_title,
        insight_text,
    ) in insights:

        st.markdown(
            f"""
            <div class="insight-row">

                <div class="insight-title">
                    {insight_title}
                </div>

                <div class="insight-text">
                    {insight_text}
                </div>

            </div>
            """,
            unsafe_allow_html=True,
        )

    # -------------------------------------------------
    # SUGGESTED FOCUS
    # Triggered only by the actual aging + AI categories.
    # -------------------------------------------------

    suggestions = []

    # Aging-focused suggestions
    if high_aging:

        suggestions.append(
            "Strengthen workforce continuity, knowledge-transfer, "
            "and talent-pipeline planning."
        )

    elif moderate_aging:

        suggestions.append(
            "Include workforce continuity and future replacement "
            "needs in longer-term workforce planning."
        )

    # AI-focused suggestions
    if high_ai:

        suggestions.append(
            "Prepare employees for changes in how AI-enabled tools "
            "may affect occupational tasks and work processes."
        )

        suggestions.append(
            "Prioritize technology-related skill development where "
            "AI exposure is elevated."
        )

    elif moderate_ai:

        suggestions.append(
            "Monitor technology-related skill needs as AI-enabled "
            "tools continue to affect occupational tasks."
        )

    # Combined focus where both are meaningful
    if (
        aging_category in [
            "Moderate",
            "High",
            "Very High",
        ]
        and ai_category in [
            "Moderate",
            "High",
            "Very High",
        ]
    ):

        suggestions.append(
            "Address both talent-replacement needs and technology "
            "readiness in longer-term workforce planning."
        )

    suggestions = list(
        dict.fromkeys(
            suggestions
        )
    )

    # If both signals are Low, avoid forcing advice that the data
    # does not support.
    if not suggestions:

        suggestions.append(
            "Continue monitoring workforce aging and AI exposure "
            "as future data releases become available."
        )

    suggestion_html = "".join(
        f"<li>{suggestion}</li>"
        for suggestion in suggestions
    )

    st.markdown(
        f"""
        <div class="state-section">

            <div class="state-section-title">
                Suggested Focus
            </div>

            <div class="state-section-subtitle">
                Workforce planning considerations based on the
                aging and AI outlook for {title}.
            </div>

            <ul class="focus-list">
                {suggestion_html}
            </ul>

        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(
        "Sources: BLS Current Population Survey Table 11b "
        "and BLS Relative AI Exposure Categories. "
        "AI exposure is not a forecast of job loss."
    )
    return locals()


TAB_RENDERERS = {'Overview': render_overview, 'State Outlook': render_state_outlook, 'Labor Market': render_labor_market, 'Talent Pipeline': render_talent_pipeline, 'Skills & Requirements': render_skills_requirements, 'Related Occupations': render_related_occupations, 'AI & Future Outlook': render_ai_future_outlook}

METHODOLOGY_HTML = '<section class="bd-methodology"><h2>Custom Indicator Methodology</h2><p>These Better Decisions indicators summarize public workforce data on a 0–100 scale. The weights and categories below are project design choices, rather than official government classifications.</p>\n<article id="bd-method-aging"><h3>Workforce Aging Exposure</h3><p>Shows how the occupation’s national workforce age profile compares with occupations in the full CPS source reference data. A higher score indicates greater aging exposure; it does not predict when individual workers will retire.</p><p><strong>Formula:</strong> 0.60 × age 55+ share percentile + 0.25 × age 65+ share percentile + 0.15 × median age percentile.</p><p>Each percentile uses the average rank for tied values, divided by the number of nonmissing CPS reference values, multiplied by 100. The age 65+ group is included within age 55+ and receives an additional weight in this indicator. The application reads the precomputed aging score from the warehouse; the calculation notebook defines this formula.</p><p><strong>Scope:</strong> National CPS age data for the matched occupation. It does not change with the selected metro.</p><p><strong>Categories:</strong> Low: below 25; Moderate: 25 to below 50; High: 50 to below 75; Very High: 75–100.</p></article>\n<article id="bd-method-pressure"><h3>Workforce Pressure</h3><p>Combines projected demand, local occupational concentration, workforce aging, and alternative talent availability. A higher score suggests greater workforce-planning pressure; it is not a direct measurement of vacancies or a confirmed labor shortage.</p><table><thead><tr><th>Component</th><th>Weight</th><th>Calculation</th></tr></thead><tbody><tr><td>Annual openings</td><td>30%</td><td>National annual openings percentile</td></tr><tr><td>Projected growth</td><td>25%</td><td>National growth-rate percentile</td></tr><tr><td>Inverse location quotient</td><td>20%</td><td>100 − local location-quotient percentile</td></tr><tr><td>Aging exposure</td><td>15%</td><td>Workforce Aging Exposure score</td></tr><tr><td>Inverse talent-pool strength</td><td>10%</td><td>100 − highest Alternative Talent Pool score</td></tr></tbody></table><p><strong>Formula:</strong> Sum of available component scores × their weights, divided by the sum of available weights. Missing components are excluded and the remaining weights are rescaled.</p><p>Demand percentiles use the full national projections reference during loading; only derived results for the four project occupations are stored. Location quotient is ranked against the full OEWS reference in the selected metro during loading. Percentiles equal the percentage of nonmissing reference values at or below the selected value.</p><p><strong>Scope:</strong> Selected metro concentration and talent-pool inputs, combined with national demand and aging measures. EDD statewide projections are not an input.</p><p><strong>Categories:</strong> Low: below 25; Moderate: 25 to below 50; High: 50 to below 75; Very High: 75–100.</p></article>\n<article id="bd-method-talent"><h3>Alternative Talent Pool Ranking</h3><p>The main indicator uses the strongest match across the source O*NET relationships and full OEWS and projection references. The loader stores the resulting score and count for each primary occupation and area, alongside the supporting related-career records. The related-occupation table lists source-linked supporting careers for the selected primary occupation. Supporting careers are not added to the four main career choices. A higher score indicates a stronger potential talent-pool match under this model; it does not establish that workers are available, interested, or qualified to change occupations.</p><table><thead><tr><th>Component</th><th>Weight</th><th>Higher score means</th></tr></thead><tbody><tr><td>Occupational similarity</td><td>40%</td><td>Closer O*NET relationship (lower relationship index)</td></tr><tr><td>Local employment</td><td>25%</td><td>Larger local employment base</td></tr><tr><td>Location quotient</td><td>15%</td><td>Greater local occupational concentration</td></tr><tr><td>Compensation fit</td><td>10%</td><td>Closer median annual wage to the target occupation</td></tr><tr><td>Inverse projected growth</td><td>10%</td><td>Lower national projected growth among evaluated related occupations</td></tr></tbody></table><p><strong>Formula:</strong> Sum of available component scores × their weights, divided by the sum of available weights. Missing components are excluded and the remaining weights are rescaled.</p><p>Similarity, employment, location quotient, and growth use relative ranks among the evaluated related occupations. Higher-is-better scores use average percentile ranks × 100. Lower-is-better scores use 100 − percentile rank score + 100 ÷ number of nonmissing values. A single nonmissing value receives 100.</p><p><strong>Compensation fit:</strong> 100 − (absolute difference between target and related occupation median wages ÷ target median wage × 100), limited to 0–100. Missing wages or a zero target wage produce an unavailable component.</p><p><strong>Scope:</strong> National O*NET relationships and BLS projected growth, with employment, concentration, and wages from the selected metro. The top card displays the highest-scoring related occupation.</p><p><strong>Categories:</strong> Strong: 75–100; Good: 60 to below 75; Moderate: 45 to below 60; Limited: below 45.</p></article></section>'

SOURCE_HTML = '<div class="bd-source-table"><table><thead><tr><th>Source</th><th>Coverage / period</th><th>Publication / release / update</th></tr></thead><tbody><tr><td><a href="https://www.onetcenter.org/db_releases.html" target="_blank" rel="noopener noreferrer">O*NET</a></td><td>National occupational requirements and relationships</td><td>Version 31.0 · Released August 2026</td></tr><tr><td><a href="https://www.bls.gov/news.release/ecopro.htm" target="_blank" rel="noopener noreferrer">BLS Employment Projections</a></td><td>United States · 2025–2035</td><td>Released August 27, 2026</td></tr><tr><td><a href="https://labormarketinfo.edd.ca.gov/data/employment-projections.html" target="_blank" rel="noopener noreferrer">Employment Development Department (EDD)</a></td><td>California statewide · 2024–2034</td><td>Published July 2026</td></tr><tr><td><a href="https://www.bls.gov/news.release/ocwage.nr0.htm" target="_blank" rel="noopener noreferrer">BLS OEWS</a></td><td>Metropolitan employment and wages · May 2025</td><td>Released May 15, 2026</td></tr><tr><td><a href="https://www.bls.gov/cps/cpsaat11b.htm" target="_blank" rel="noopener noreferrer">BLS CPS Table 11b</a></td><td>National workforce age distribution · 2025 annual estimates</td><td>Table last updated February 20, 2026</td></tr><tr><td><a href="https://www.bls.gov/emp/publications/ai-exposure-categories.htm" target="_blank" rel="noopener noreferrer">BLS AI Exposure</a></td><td>National relative AI exposure categories · 2025–2035 projections release</td><td>Released August 27, 2026</td></tr><tr><td><a href="https://nces.ed.gov/ipeds/survey-components/data-release-schedule" target="_blank" rel="noopener noreferrer">IPEDS Completions / Directory</a></td><td>C2025_A: July 1, 2024–June 30, 2025 completions · HD2025: institution directory</td><td>Provisional Fall 2025 release: July 28, 2026</td></tr><tr><td><a href="https://nces.ed.gov/ipeds/this-week-in-ipeds/view-list/2020" target="_blank" rel="noopener noreferrer">CIP–SOC Crosswalk</a></td><td>CIP 2020 programs mapped to SOC 2018 occupations</td><td>2020 edition · Release announced May 27, 2020</td></tr></tbody></table></div><p class="bd-muted">Publication and release dates describe when data became available; reference periods describe what the data covers. Where a publisher provides only a month or a last-updated date, that is identified above.</p><p class="bd-muted">CPS 2025 annual estimates are 11-month averages excluding October, when data were not collected during the federal government shutdown. EDD publication month is stated in the source workbook’s Notes sheet.</p>'

LOGO_DATA_URL = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAABu4AAAN3CAYAAADd2qx3AABVeWNhQlgAAFV5anVtYgAAAB5qdW1kYzJwYQARABCAAACqADibcQNjMnBhAAAAVVNqdW1iAAAAR2p1bWRjMm1hABEAEIAAAKoAOJtxA3VybjpjMnBhOjkzNDk5OGFmLTg1NTQtNGIzMi04NGEyLWQ4Yjg1ZWI4MDY1ZgAAAAx8anVtYgAAAClqdW1kYzJhcwARABCAAACqADibcQNjMnBhLmFzc2VydGlvbnMAAAAJ0Wp1bWIAAAA7anVtZEDLDDK7ikidpwsq1vR/Q2kTYzJwYS5pY29uAAAAABhjMnNoTv8QX0GFejs+juPt7WkuKgAAABdiZmRiAGltYWdlL3N2Zyt4bWwAAAAJd2JpZGI8c3ZnIHdpZHRoPSI3MTYiIGhlaWdodD0iNzE2IiB2aWV3Qm94PSIwIDAgNzE2IDcxNiIgZmlsbD0ibm9uZSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj4KPHBhdGggZD0iTTUwOC43NDkgMzE3LjM5OUM1MTYuNzc3IDI4Ny4zMTQgNTA4Ljk5MSAyNTMuODg0IDQ4NS4zODkgMjMwLjI4MkM0NjEuNzg4IDIwNi42ODEgNDI4LjM2IDE5OC44OTUgMzk4LjI3MyAyMDYuOTIzQzM3Ni4yMzEgMTg0LjkyOCAzNDMuMzkgMTc0Ljk1NiAzMTEuMTQ4IDE4My41OTZDMjc4LjkwNiAxOTIuMjM0IDI1NS40NSAyMTcuMjkyIDI0Ny4zNiAyNDcuMzYxQzIxNy4yOTEgMjU1LjQ1MSAxOTIuMjMzIDI3OC45MSAxODMuNTk1IDMxMS4xNDlDMTc0Ljk1NyAzNDMuMzkxIDE4NC45MjcgMzc2LjIzMiAyMDYuOTI0IDM5OC4yNzRDMTk4Ljg5NiA0MjguMzU5IDIwNi42ODMgNDYxLjc4OSAyMzAuMjg0IDQ4NS4zOTFDMjUzLjg4NSA1MDguOTkyIDI4Ny4zMTMgNTE2Ljc3OSAzMTcuNDAxIDUwOC43NUMzMzkuNDQyIDUzMC43NDUgMzcyLjI4NiA1NDAuNzE3IDQwNC41MjUgNTMyLjA3OUM0MzYuNzY3IDUyMy40NDEgNDYwLjIyMyA0OTguMzg0IDQ2OC4zMTMgNDY4LjMxNUM0OTguMzgzIDQ2MC4yMjQgNTIzLjQ0IDQzNi43NjYgNTMyLjA3OCA0MDQuNTI2QzU0MC43MTYgMzcyLjI4NSA1MzAuNzQ3IDMzOS40NDMgNTA4Ljc0OSAzMTcuNDAyVjMxNy4zOTlaTTQ3MC44OTkgMjQ0Ljc3NkM0ODYuODkyIDI2MC43NyA0OTMuNDg4IDI4Mi42MDEgNDkwLjY4NyAzMDMuNDEyTDQxNS41NzcgMjYwLjA0NkM0MTIuNDExIDI1OC4yMTggNDA4LjUwOSAyNTguMjE4IDQwNS4zNDUgMjYwLjA0NkwzMTcuNDAxIDMxMC44MlYyNzcuNTI2QzMxNy40MDEgMjc1LjE5MSAzMTguNjUyIDI3My4wMDUgMzIwLjY3NiAyNzEuODM3TDM4Ny42NDQgMjMzLjE3NEM0MTQuMTc4IDIxOC4zNTMgNDQ4LjM0NiAyMjIuMjIzIDQ3MC45MDEgMjQ0Ljc3Nkg0NzAuODk5Wk0zNTcuODM3IDMxMS4xNDRMMzk4LjI3NSAzMzQuNDkxVjM4MS4xODVMMzU3LjgzNyA0MDQuNTMyTDMxNy4zOTggMzgxLjE4NVYzMzQuNDkxTDM1Ny44MzcgMzExLjE0NFpNMjY0Ljc3NiAyNjkuNjkzQzI2NS4yMDcgMjM5LjMwNSAyODUuNjQ0IDIxMS42NDkgMzE2LjQ1MyAyMDMuMzkzQzMzOC4zIDE5Ny41NCAzNjAuNTA1IDIwMi43NDQgMzc3LjEyNyAyMTUuNTczTDMwMi4wMTQgMjU4LjkzN0MyOTguODQ4IDI2MC43NjQgMjk2Ljg5OCAyNjQuMTQ0IDI5Ni44OTggMjY3Ljc5OFYzNjkuMzQ2TDI2OC4wNjUgMzUyLjY5OUMyNjYuMDQzIDM1MS41MzEgMjY0Ljc3NiAzNDkuMzUzIDI2NC43NzYgMzQ3LjAxN1YyNjkuNjkxVjI2OS42OTNaTTIwMy4zOTEgMzE2LjQ1NEMyMDkuMjQ0IDI5NC42MDggMjI0Ljg1NCAyNzcuOTc4IDI0NC4yNzYgMjY5Ljk5OVYzNTYuNzNDMjQ0LjI3NiAzNjAuMzg0IDI0Ni4yMjYgMzYzLjc2MyAyNDkuMzkyIDM2NS41OTFMMzM3LjMzNyA0MTYuMzY1TDMwOC41MDMgNDMzLjAxM0MzMDYuNDgxIDQzNC4xODEgMzAzLjk2MSA0MzQuMTg4IDMwMS45MzkgNDMzLjAyTDIzNC45NzEgMzk0LjM1N0MyMDguODY4IDM3OC43ODkgMTk1LjEzOCAzNDcuMjYxIDIwMy4zOTEgMzE2LjQ1NFpNMjQ0Ljc3NSA0NzAuOUMyMjguNzgxIDQ1NC45MDYgMjIyLjE4NiA0MzMuMDc1IDIyNC45ODYgNDEyLjI2NEwzMDAuMDk2IDQ1NS42M0MzMDMuMjYzIDQ1Ny40NTcgMzA3LjE2NCA0NTcuNDU3IDMxMC4zMjggNDU1LjYzTDM5OC4yNzMgNDA0Ljg1NlY0MzguMTQ5QzM5OC4yNzMgNDQwLjQ4NSAzOTcuMDIyIDQ0Mi42NzEgMzk0Ljk5NyA0NDMuODM5TDMyOC4wMjkgNDgyLjUwMkMzMDEuNDk1IDQ5Ny4zMjIgMjY3LjMyNyA0OTMuNDUyIDI0NC43NzIgNDcwLjlIMjQ0Ljc3NVpNNDUwLjg5NyA0NDUuOTgyQzQ1MC40NjYgNDc2LjM3MSA0MzAuMDI5IDUwNC4wMjcgMzk5LjIyIDUxMi4yODNDMzc3LjM3MyA1MTguMTM2IDM1NS4xNjggNTEyLjkzMiAzMzguNTQ3IDUwMC4xMDJMNDEzLjY1OSA0NTYuNzM4QzQxNi44MjYgNDU0LjkxMSA0MTguNzc1IDQ1MS41MzIgNDE4Ljc3NSA0NDcuODc3VjM0Ni4zMjlMNDQ3LjYwOSAzNjIuOTc3QzQ0OS42MzEgMzY0LjE0NSA0NTAuODk3IDM2Ni4zMjMgNDUwLjg5NyAzNjguNjU5VjQ0NS45ODVWNDQ1Ljk4MlpNNTEyLjI4MiAzOTkuMjIxQzUwNi40MjkgNDIxLjA2OCA0OTAuODE5IDQzNy42OTcgNDcxLjM5NyA0NDUuNjc2VjM1OC45NDZDNDcxLjM5NyAzNTUuMjkyIDQ2OS40NDggMzUxLjkxMiA0NjYuMjgxIDM1MC4wODVMMzc4LjMzNiAyOTkuMzExTDQwNy4xNyAyODIuNjYzQzQwOS4xOTIgMjgxLjQ5NSA0MTEuNzEyIDI4MS40ODcgNDEzLjczNCAyODIuNjU1TDQ4MC43MDIgMzIxLjMxOEM1MDYuODA1IDMzNi44ODcgNTIwLjUzNiAzNjguNDE1IDUxMi4yODIgMzk5LjIyMVoiIGZpbGw9ImJsYWNrIi8+Cjwvc3ZnPgoAAAG3anVtYgAAAEFqdW1kY2JvcgARABCAAACqADibcRNjMnBhLmFjdGlvbnMudjIAAAAAGGMyc2gizhdxtlbO02AUjBGAwXuSAAABbmNib3KiZ2FjdGlvbnODpGZhY3Rpb25sYzJwYS5jcmVhdGVkZHdoZW7AeB4yMDI2LTEwLTE5VDAyOjE5OjAzLjkzODEwOTM1NFptc29mdHdhcmVBZ2VudKJkbmFtZWdDaGF0R1BUZ3ZlcnNpb25pZ3B0LWltYWdlcWRpZ2l0YWxTb3VyY2VUeXBleEZodHRwOi8vY3YuaXB0Yy5vcmcvbmV3c2NvZGVzL2RpZ2l0YWxzb3VyY2V0eXBlL3RyYWluZWRBbGdvcml0aG1pY01lZGlhomZhY3Rpb25uYzJwYS5jb252ZXJ0ZWRkd2hlbsB4HjIwMjYtMTAtMTlUMDI6MTk6MDMuOTM4MTEyMjE4WqJmYWN0aW9ueBhjMnBhLndhdGVybWFya2VkLnVuYm91bmRkd2hlbsB4HjIwMjYtMTAtMTlUMDI6MTk6MDMuOTM2MDY0OTU1WnJhbGxBY3Rpb25zSW5jbHVkZWT0AAAAw2p1bWIAAABAanVtZGNib3IAEQAQgAAAqgA4m3ETYzJwYS5oYXNoLmRhdGEAAAAAGGMyc2ix3yUSXGZnYqIHRE4aShEOAAAAe2Nib3KlamV4Y2x1c2lvbnOBomVzdGFydBghZmxlbmd0aBlVhWRuYW1lbmp1bWJmIG1hbmlmZXN0Y2FsZ2ZzaGEyNTZkaGFzaFggT6xG/o7Xcro4BX0+4ynRTR7wctNC+D2F9UZa5RpnP1tjcGFkSAAAAAAAAAAAAAACump1bWIAAAAnanVtZGMyY2wAEQAQgAAAqgA4m3EDYzJwYS5jbGFpbS52MgAAAAKLY2JvcqZqaW5zdGFuY2VJRHgseG1wOmlpZDpjNmE0MjVhNC1kNDhlLTQxZjktYTlmMC0zNmMyYzM4ODI3YTJ0Y2xhaW1fZ2VuZXJhdG9yX2luZm+kZG5hbWV4GE9wZW5BSSBNZWRpYSBTZXJ2aWNlIEFQSWRpY29uomN1cmx4JHNlbGYjanVtYmY9YzJwYS5hc3NlcnRpb25zL2MycGEuaWNvbmRoYXNoWCAvi7xij5Sdtot0QKFAA5/EH09V+0kXf5FxeXC9ExQiD3dvcmcuY29udGVudGF1dGguYzJwYV9yc2YwLjc5LjJrc3BlY1ZlcnNpb25lMi4yLjBpc2lnbmF0dXJleE1zZWxmI2p1bWJmPS9jMnBhL3VybjpjMnBhOjkzNDk5OGFmLTg1NTQtNGIzMi04NGEyLWQ4Yjg1ZWI4MDY1Zi9jMnBhLnNpZ25hdHVyZXJjcmVhdGVkX2Fzc2VydGlvbnODomN1cmx4JHNlbGYjanVtYmY9YzJwYS5hc3NlcnRpb25zL2MycGEuaWNvbmRoYXNoWCAvi7xij5Sdtot0QKFAA5/EH09V+0kXf5FxeXC9ExQiD6JjdXJseCpzZWxmI2p1bWJmPWMycGEuYXNzZXJ0aW9ucy9jMnBhLmFjdGlvbnMudjJkaGFzaFggJ6p5E60g40GDQOwTTDE4ozJFt/cpdp1CnkFeeB7bEuaiY3VybHgpc2VsZiNqdW1iZj1jMnBhLmFzc2VydGlvbnMvYzJwYS5oYXNoLmRhdGFkaGFzaFggv6kqeiG5mYrGha+SxVNVre+V9Js23z7stkxNF0HxVDdoZGM6dGl0bGVpaW1hZ2UucG5nY2FsZ2ZzaGEyNTYAAEXOanVtYgAAAChqdW1kYzJjcwARABCAAACqADibcQNjMnBhLnNpZ25hdHVyZQAAAEWeY2JvctKEWQdVogEmGCGCWQNyMIIDbjCCAvOgAwIBAgIUUpQlB4G1aob5Mxd4cNaOre9iGkEwCgYIKoZIzj0EAwMwgacxCzAJBgNVBAYTAlVTMREwDwYDVQQIDAhOZXcgWW9yazERMA8GA1UEBwwITmV3IFlvcmsxEzARBgNVBAoMClRydWZvIEluYy4xFDASBgNVBAsMC0NBIERpdmlzaW9uMRowGAYJKoZIhvcNAQkBFgtjYUB0cnVmby5haTErMCkGA1UEAwwiVHJ1Zm8gQzJQQSBDbGFpbSBTaWduaW5nIENBICgyMDI1KTAeFw0yNjAzMjMwMjUzMDJaFw0yNzAzMjQwMjUzMDJaMEcxCzAJBgNVBAYTAlVTMRkwFwYDVQQKDBBPcGVuQUkgT3BDbywgTExDMR0wGwYDVQQDDBRPcGVuQUkgTWVkaWEgU2VydmljZTBZMBMGByqGSM49AgEGCCqGSM49AwEHA0IABEqqROIF/5a5Tz/FbBnkbraGIed56M5M3SkVcPsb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AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA9lhAMCw2DBQUk7pYJfauu28/dKr9C0FLqE+uLKLW2k4z62Epup2ByFcDZk65VOZCo8wJCzIncE/vQWDGHAlE5LdnxwIbqJIABTXpSURBVHgB7cADoCRZlsbx/3fujcjMp3JLY65t27Zt27Zt27ZtaYyelkqvnjIzIu75drdqeqaHO2vVL7jqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqqv+uxFcddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVV/90Irrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqv9uBFddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddV/N4Krrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqvxvBVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVdd9d+N4Kqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrvrvRnDVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVf9dyO46qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqr/rsRXHXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVf/dCK666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qr/bgRXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVfzeCq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666r8bwVVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXfXfjeCqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq67670Zw1VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVX/XcjuOqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq/67Ubjqqquu+r9JXCFAXHXVVVddddVVV1111VVXXXXVVVddddVVV1111f9sBFddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddV/N4Krrrrqqv8bxBXi2QSYK8RVV1111VVXXXXVVVddddVVV1111VVXXXXVVVf9z0Xlqquuuur/F3GFueqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqv85qFx11VVX/d8jwFwhrjBXmKuuuuqqq6666qqrrrrqqquuuuqqq6666qqrrvqfh8pVV1111f8dAswV4gpz1VVXXXXVVVddddVVV1111VVXXXXVVVddddVV//MRXHXVVVf932FAPC8B4qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq/7nQlx11VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VX/3Qiuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqq/24EV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111X83gquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuq/G8FVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV131343gqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquu+u9GcNVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV/13I7jqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqqv+uxFcddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVV/90Irrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqv9uBFddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddV/N4Krrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqvxvBVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVdd9d+N4Kqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrvrvRnDVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVf9dyO46qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqr/rsRXHXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVf/dCK666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qr/bgRXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVfzeCq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666r8bwVVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXfXfjeCqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq67670Zw1VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVX/XcjuOqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq/67EVx11VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VX/3Qiuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqq/24EV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111X83gquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuq/G8FVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV131343gqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquu+u9GcNVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV/13I7jqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqqv+uxFcddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVV/90Irrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqv9uBFddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddV/N4Krrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqvxvBVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVdd9d+N4Kqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrvrvRnDVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVf9dyO46qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqr/rsRXHXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVf/dCK666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qr/bgRXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVfzeCq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666r8bwVVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXfXfjeCqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq67670Zw1VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVX/XcjuOqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq/67EVx11VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VX/3Qiuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqq/24EV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111X83gquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuq/G8FVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV131343gqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquu+u9GcNVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV/13I7jqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqqv+uxFcddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVV/90Irrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqv9uBFddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddV/N4Krrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqvxvBVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVdd9d+N4Kqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrvrvRnDVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVf9dyO46qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqr/rsRXHXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVf/dCK666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qr/bgRXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVfzeCq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666r8bwVVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXfXfjeCqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq67670Zw1VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVX/XcjuOqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq/67EVx11VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VX/3Qiuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqq/24EV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111X83gquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuq/G4Wrrrrqqquuuuqqq6761xFXXXXVVVddddVVV1111VVXXXXVVVf9R0NcddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVV/90Irrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqv9uBFddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddV/N4Krrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqvxvBVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVdd9d+N4Kqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrvrvRnDVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVf9dyO46qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqr/rsRXHXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVf/dCK666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qr/bgRXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVfzeCq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666r8bwVVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXfXfjeCqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq67670Zw1VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVX/XcjuOqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq/67EVx11VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VX/3Qiuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqq/24EV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111X83gquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuq/G8FVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV131343gqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquu+u9GcNVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV/13I7jqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqqv+uxFcddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVV/90Irrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqv9uBFddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddV/N4Krrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqvxvBVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVdd9d+N4Kqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrvrvRnDVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVf9dyO46qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqr/rsRXHXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVf/dCK666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qr/bgRXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVfzeCq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666r8bwVVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXfXfjeCqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq67670Zw1VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVX/XcjuOqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq/67EVx11VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VX/3Qiuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqq/24EV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111X83gquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuq/G8FVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV131343gqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquu+u9GcNVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV/13I7jqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqqv+uxFcddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVV/90Irrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqv9uBFddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddV/N4Krrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqvxvBVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVdd9d+N4Kqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrvrvRnDVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVf9dyO46qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqr/rsRXHXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVf/dCK666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qr/bgRXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVfzeCq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666r8bwVVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXfXfjeCqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq67670Zw1VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVX/XcjuOqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq/67EVx11VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VX/3ShcddVVV1111VVXXXXVVf9XiKuuuuqqq6666qqrrrrqqquuuup/K8RVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV131343CVVddddVVV1111VVXXfW/nbhCPH/iqquuuuqqq6666qqrrrrqqquu+p+OwlVXXXXVVVddddVVV131f5W46qqrrrrqqquuuuqqq6666qqr/rcguOqqq6666qqrrrrqqqv+rxNXXXXVVVddddVVV1111VVXXXXV/3QUrrrqqquuuuqqq6666qr/iwSYq6666qqrrrrqqquuuuqqq6666n8LClddddVVV1111VVXXXXV/zUCDIirrrrqqquuuuqqq6666qqrrrrqfwvEVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVdd9d+NwlVXXXXVVVddddVVV131f4W46qqrrrrqqquuuuqqq6666qqr/rciuOqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq/67Ia666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qr/bgRXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVfzeCq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666r8bwVVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXfXfjeCqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq67670Zw1VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVX/XcjuOqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq/67EVx11VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VX/3Qiuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqq/24EV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111X83gquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuq/G8FVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV131343gqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquu+u9GcNVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV/13I7jqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqqv+uxFcddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVV/90Irrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqv9uBFddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddV/N4Krrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqvxvBVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVdd9d+N4Kqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrvrvRnDVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVf9dyO46qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqr/rsRXHXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVf/dCK666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qr/bgRXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVfzeCq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666r8bwVVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXfXfjeCqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq67670Zw1VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVX/XcjuOqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq/67EVx11VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VX/3Qiuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqq/24EV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111X83gquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuq/G8FVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV131343gqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquu+u9GcNVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV/13I7jqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqqv+uxFcddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVV/90Irrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqv9uBFddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddV/N4Krrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqvxuFq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuup/KnHVVVf9f4G46qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqr/rsRXHXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVf/dCK666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qr/bgRXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVfzeCq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666r8bwVVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXfXfjeCqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq67670Zw1VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVX/XcjuOqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq/67EVx11VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VX/3Qiuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqq/25Urrrqqquuuur/BAtkALBA5jKL5yDzL7IAQAYAi2eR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rvq/Qlx11f9sAsRVV131/FC46qqrrrrqqquuuuqqq6666qqrrrrqfwpx1VVXXfXvI6666qqrrvrfCnHVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVf9d6Ny1VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV131X0NcYa666qrnRuWqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuq/jgFxhbnqqqvuR3DVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVf9d6Nw1VVXXXXVVVddddVVV131P4O4Qlx11VVXXXXVVVddddVV/1cJEGCuuuqq50Zw1VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVX/XdDXHXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVf/dCK666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qr/bgRXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVfzeCq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666r8bwVVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXfXfjeCqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq67670Zw1VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVX/XcjuOqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq/67EVx11VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VX/3ShcddVVV1111VVXXXXVVf/dxBXiqquuuuqqq6666qqrrrrqqquu+v+KylVXXXXVVVddddVVV131P4W56qqrrrrqqquuuuqqq6666qqr/r8iuOqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq/67Ia666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qr/bhSuuuqqq6666qqrrrrqqv9q4qqrrrrqqquuuuqqq6666qqrrrrqOSGuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqq/24Urrrqqquuuuqqq6666qr/KcRVV1111VVXXXXVVVddddVVV131/xXBVVddddVVV1111VVXXfXfTVx11VVXXXXVVVddddVVV1111VX/3xFcddVVV1111VVXXXXVVf9VxFVXXXXVVVddddVVV1111VVXXXXV80fhqquuuuqqq6666qqrrvrvIq4QV1111VVXXXXVVVddddVVV1111f93BFddddVVV1111VVXXXXV/xTiqquuuuqqq6666qqrrrrqqquu+v+KwlVXXXXVVVddddVVV13130GAueqqq6666qqrrrrqqquuuuqqq666gsJVV1111VVXXXXVVVdd9V9NgAFx1VVXXXXVVVddddVVV1111VVXXXUFhauuuuqqq6666qqrrrrqfwpx1VVXXXXVVVddddVVV1111VVX/X9FcNVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV/13o3DVVVddddVVV1111VVX/XcTV1111VVXXXXVVVddddVVV1111f93BFddddVVV1111VVXXXXV/xTiqquuuuqqq6666qqrrrrqqquu+v8KcdVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV/13I7jqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqqv+uxFcddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVV/90Irrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqv9uBFddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddV/N4Krrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqvxvBVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVdd9d+NwlVXXXXVVVddddVVV1111f9s4goB4qqrrrrqqquuuuqqq6666qqr/m+ictVVV1111VVXXXXVVVdd9T+fAHPVVVddddVVV1111VVXXXXVVf93EVx11VVXXXXVVVddddVVV/3PJJ7NgLhCgHg2AeKqq6666qqrrrrqqquuuuqqq/53Q1x11VVXXXXVVVddddVVV/3PJp6XAXGFueqqq6666qqrrrrqqquuuuqq//0Irrrqqquuuuqqq6666qqr/mcSz2bAXHXVVVddddVVV1111VVXXXXV/11Urrrqqquuuuqqq6666qqr/mcyz0mAuUKAueqqq6666qqrrrrqqquuuuqq/zsoXHXVVVddddVVV1111VVX/c8nnk1cddVVV1111VVXXXXVVVddddX/PYirrrrqqquuuuqqq6666qr/HcQV5qqrrrrqqquuuuqqq6666qqr/u+hctVVV1111VVXXXXVVVdd9b+HAXGFueqqq6666qqrrrrqqquuuuqq/zsQV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111X83gquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuq/G8FVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV131343CVVdd9V9NXHXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXPSfEVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVdd9d+NwlVXXfVfRVwhrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrnhPiqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquu+u9GcNVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV/13I7jqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqqv+uxFcddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVV/90Irrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqv9uBFddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddV/N4Krrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqvxvBVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVdd9d+N4Kqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrvrvRnDVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVf9dyO46qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqr/rsRXHXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVf/dCK666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qr/bgRXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVfzeCq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666r8bwVVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXfXfjeCqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq67670Zw1VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVX/XcjuOqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq/67EVx11VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VX/3Qiuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqq/24EV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111X83gquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuq/G8FVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV131343gqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquu+u9GcNVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV/13I7jqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqqv+uxFcddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVV/90Irrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqv9uBFddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddV/N4Krrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqvxvBVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVdd9d+N4Kqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrvrvRnDVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVf9dyO46qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqr/rsRXHXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVf/dCK666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qr/bgRXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVfzeCq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666r8bwVVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXfXfjcJVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVV/1+Iq/6nQlx11VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VX/3Qiuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqq/24Urrrqqquuuuqqq6666qr/qcQV4qqrrrrqqquuuuqqq6666qqrrvq/DnHVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVf9dyO46qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqr/rsRXHXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVf/dCK666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qr/bgRXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVfzeCq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666r8bwVVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXfXfjeCqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq67670Zw1VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVX/XcjuOqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq/67EVx11VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VX/3Qiuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqq/24EV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111X83gquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuq/G8FVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV131343CVVddddVVV1111VVXXSVeOHHVVVddddVVV1111VVXXXXVVVdd9Z+L4Kqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrvrvRuGqq6666qqrrrrqqqv+fxEg/n3EVVddddVVV1111VVXXXXVVVddddV/LIKrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqvxviqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquu+u9GcNVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV/13I7jqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqqv+uxFcddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVV/90Irrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqv9uBFddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddV/N4Krrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqvxvBVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVdd9d+N4Kqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrvrvRnDVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVf9dyO46qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqr/rsRXHXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVf/dKFx11VVXXXXVVVddddVVV131P5W4Qlx11VVXXXXVVVddddVVV131fx3BVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVdd9d+NwlVXXXXVVVddddVVV1111VVXXXXVVVddddVV/9XEVS+MAHHVVVdd9f8LwVVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXfXfDXHVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVf9dyO46qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqr/rsRXHXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVf/dCK666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qr/bgRXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVfzeCq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666r8bwVVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXfXfjeCqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq67670Zw1VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVX/XcjuOqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq/67EVx11VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VX/3Qiuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqq/24EV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111X83gquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuq/G8FVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV131343gqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquu+u9GcNVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV/13I7jqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqqv+uxFcddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVV/90Irrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqv9uBFddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddV/N4Krrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqvxvBVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVdd9d+N4Kqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrvrvRnDVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVf9dyO46qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqr/rsRXHXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVf/dCK666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qr/bgRXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVfzeCq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666r8bwVVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXfXfjeCqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq67670Zw1VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VVX/XcjuOqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq/67EVx11VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111VX/3Qiuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqq/24EV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV1111X83gquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuq/G8FVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV131343gqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqquu+u9GcNVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVVV/13I7jqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqqv+uxFcddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddVV/90Irrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqqv9uBFddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVddddV/N4Krrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrrrqvxvBVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVdd9d+N4Kqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqrrvrvRnDVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVVf9dyO46qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qqr/rsRXHXVVVddddVVV1111VVXXXXVVVddddVVV1111VVXXXXVVf/dCK666qqrrrrqqquuuuqqq6666qqrrrrqqquuuuqqq6666qr/bvwjV6bLvTfVGHYAAAAASUVORK5CYII='

MEASURE_HELP = {'Projected Employment Change (2025–2035)': '2035 projected employment − 2025 employment. This is the net change across the full national ten-year projection period.', 'Growth share of openings': 'Projected numeric employment change ÷ total projected job openings × 100. Both inputs cover California’s full 2024–2034 period.', 'Exit share of openings': 'Projected openings from labor force exits ÷ total projected job openings × 100. Both inputs cover California’s full 2024–2034 period.', 'Transfer share of openings': 'Projected openings from occupational transfers ÷ total projected job openings × 100. Both inputs cover California’s full 2024–2034 period.', 'Exits + transfers share of openings': '(Projected openings from exits + projected openings from transfers) ÷ total projected job openings × 100. All inputs cover California’s full 2024–2034 period.', 'Mean vs. Median Wage Difference': '(Mean annual wage − median annual wage) ÷ median annual wage × 100. Uses wages for the selected occupation and metropolitan area.', '25th–90th Percentile Wage Spread': '90th-percentile annual wage − 25th-percentile annual wage. Expressed in dollars for the selected occupation and metropolitan area.', 'Median to 90th Percentile Increase': '(90th-percentile annual wage − median annual wage) ÷ median annual wage × 100. Uses the selected occupation and metropolitan area.', 'Largest Program Share': 'Completions in the largest related program ÷ total completions across related programs × 100. Uses the programs and institutions included for the selected occupation and metro.', 'Top 2 Program Share': 'Combined completions in the two largest related programs ÷ total related-program completions × 100. If only one program is available, uses that program.', 'Largest Institution Share': 'Related-program completions at the largest institution ÷ total related-program completions across included institutions × 100. Uses the selected occupation and metro.', 'Top 3 Institution Share': 'Combined related-program completions at the three largest institutions ÷ total related-program completions across included institutions × 100. If fewer than three institutions are available, uses those available.'}

# -----------------------------------------------------------------------------
# Presentation layer. No indicator weights or analytical rules are changed here.
# -----------------------------------------------------------------------------
_raw_st = st
class Presentation:
    """Apply approved presentation fixes to the retained tab rendering code."""
    def __getattr__(self, name):
        return getattr(_raw_st, name)
    def markdown(self, body, **kwargs):
        body = str(body)
        if body.strip() == '### Workforce Aging Exposure':
            return  # The national score is already visible above the tabs.
        body = body.replace('Hiring & Development Focus', 'Suggested Focus')
        if kwargs.get('unsafe_allow_html'):
            body = textwrap.dedent(body)
            if 'Suggested Focus' in body:
                body = body.replace('class="state-section"', 'class="state-section bd-suggested-focus"')
            # Remove deeply indented blank lines that Markdown can interpret as code.
            body = '\n'.join(line.strip() for line in body.splitlines())
        return _raw_st.markdown(body, **kwargs)
    def metric(self, label, value, *args, **kwargs):
        if label == 'Aging Exposure':
            return
        if label in MEASURE_HELP:
            kwargs.setdefault('help', MEASURE_HELP[label])
        return _raw_st.metric(label, value, *args, **kwargs)
    def dataframe(self, data, *args, **kwargs):
        if isinstance(data, pd.DataFrame) and 'Measure' in data.columns and any(str(x) in MEASURE_HELP for x in data['Measure']):
            rows=[]
            for _, row in data.iterrows():
                label=str(row['Measure']); tip=escape(MEASURE_HELP.get(label,''), quote=True)
                rows.append('<tr><td>'+escape(label)+' <span class="bd-help" tabindex="0" role="button" aria-label="'+tip+'" data-tip="'+tip+'">?</span></td><td>'+escape(str(row['Value']))+'</td></tr>')
            return _raw_st.markdown('<table class="bd-table"><thead><tr><th>Measure</th><th>Value</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table>', unsafe_allow_html=True)
        return _raw_st.dataframe(data,*args,**kwargs)
st = Presentation()

# Keep institution counts aligned with positive graduate production and restrict
# software to the source's explicit in-demand flag, as corrected in the mockup.
_original_pipeline = local_talent_pipeline
@st.cache_data(show_spinner=False)
def local_talent_pipeline(soc_code, area_code):
    df = _original_pipeline(soc_code, area_code)
    return df[pd.to_numeric(df['completions_total'],errors='coerce') > 0].copy()
_original_software = software_skills
@st.cache_data(show_spinner=False)
def software_skills(onet_soc):
    df = _original_software(onet_soc)
    return df[df['in_demand'].fillna('').astype(str).str.strip().str.upper().eq('Y')].copy()

APP_CSS = '''<style>
:root{--bd-navy:#101d63;--bd-blue:#076df2;--bd-line:#dce4ef}
.stApp{background:linear-gradient(125deg,#f7fbff,#eaf3ff 60%,#f5f9ff);color:#25314b}
[data-testid="stAppViewContainer"]:before{content:"";position:fixed;pointer-events:none;inset:0;background:linear-gradient(145deg,transparent 40%,#d9e9fb88 40%,#d9e9fb88 52%,transparent 52%),linear-gradient(35deg,transparent 58%,#dce9fa66 58%,#dce9fa66 75%,transparent 75%);z-index:0}
[data-testid="stMainBlockContainer"]{position:relative;padding-top:2rem;max-width:1600px}
[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{background:#fff !important;border-right:1px solid var(--bd-line) !important;min-width:255px !important;max-width:255px !important;width:255px !important}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"]{padding-top:30px !important}
[data-testid="stSidebar"] h3{font-size:14px !important;line-height:1.3 !important;text-transform:none !important;letter-spacing:normal !important}
[data-testid="stSidebar"] p{font-size:14px;line-height:1.65;color:#25314b}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked){background:#f1f5ff !important;border-radius:7px}
.bd-sidebar-tagline{font-size:12px;color:#465b7d;margin:-9px 0 20px}
/* Suppress Streamlit's automatic heading-link anchor on the welcome title. */
.bd-home-header h1 a,.bd-home-header h1 [data-testid="stHeaderActionElements"],.bd-home-header h1 .stMarkdownAnchorLink{display:none !important}
[data-testid="stSidebar"] h3{font-size:14px!important;color:var(--bd-navy);text-transform:none!important;border:0!important}
h1{color:var(--bd-navy)!important;font-size:32px!important;letter-spacing:-.7px}
h2{color:var(--bd-navy)!important;font-size:24px!important;text-transform:none!important}
h3,.state-section-title{color:#293b91!important;text-transform:uppercase;font-size:15px!important;letter-spacing:.045em;border-bottom:2px solid #dce4ef;padding-bottom:8px;margin-top:20px!important;font-weight:750}
h4{color:#25314b!important;font-size:19px!important;text-transform:none!important}
.st-key-analysis_surface,.st-key-betty_surface,.st-key-home_surface,.st-key-sources_surface{background:#fff;border:1px solid var(--bd-line);border-radius:12px;padding:24px;box-shadow:0 5px 20px #101d6305}
.st-key-betty_surface h2{font-size:23px!important}
[data-testid="stMetric"]{background:#f8faff;border:1px solid #e0e7f1;border-radius:8px;padding:12px}
[data-testid="stMetricLabel"]{font-size:12px;color:#536585}
[data-testid="stMetricValue"]{font-size:25px;color:var(--bd-navy);font-weight:750}
[data-testid="stCaptionContainer"]{color:#657491}
[data-testid="stRadio"] div[role="radiogroup"]{gap:10px}
.st-key-section_tabs div[role="radiogroup"]{border-bottom:1px solid #dbe4ef;padding-bottom:8px}
.st-key-section_tabs label{background:#f4f7fc;padding:7px 11px;border-radius:6px}
.bd-logo{height:68px;width:205px;position:relative;overflow:hidden;margin:0 0 12px}
.bd-logo img{position:absolute;width:252px;max-width:none;left:-28px;top:-34px}
.bd-hero{text-align:center;padding:20px 0 14px}.bd-hero h1{font-size:38px!important}.bd-hero p{color:#64718b;font-size:16px;max-width:650px;margin:auto}
.bd-scope{padding:11px 15px;background:#eef5ff;border-left:3px solid #65b6f4;border-radius:5px;color:#506483;font-size:13px;margin:5px 0 18px}
.bd-indicator{background:#fff;border:1px solid #dce4ef;border-radius:10px;padding:17px;margin-bottom:8px}.bd-indicator-label{font-size:13px;color:#536585;font-weight:700}.bd-indicator-value{font-size:25px;color:#101d63;font-weight:800;margin:8px 0}.bd-indicator-subtitle{font-size:12px;color:#6d7d95}
.state-section.bd-suggested-focus{background:#edf8f0!important;border:1px solid #c6e5cd!important;border-left:4px solid #398451!important;padding:19px 21px!important;margin-top:25px}
.bd-suggested-focus .state-section-title{color:#236439!important;border-color:#c6e5cd!important;margin-top:0!important}
.bd-suggested-focus .state-section-subtitle{color:#4d6c56!important}.bd-suggested-focus .focus-list li{color:#294c34!important}
.insight-title{text-transform:none!important;font-weight:700;color:#25314b;font-size:14px}.insight-text{font-size:14px;line-height:1.6;color:#536585}
.bd-table,.bd-source-table table,.bd-methodology table{width:100%;border-collapse:collapse;background:#fff;font-size:14px}
.bd-table td,.bd-table th,.bd-source-table td,.bd-source-table th,.bd-methodology td,.bd-methodology th{padding:11px;border-bottom:1px solid #e1e7ef;text-align:left;vertical-align:top}
.bd-table th,.bd-source-table th,.bd-methodology th{background:#f1f5fa;color:#293b91}
.bd-help{display:inline-block;position:relative;border:1px solid #8794ad;border-radius:50%;width:16px;height:16px;text-align:center;line-height:15px;font-size:11px;cursor:help;color:#435777}
.bd-help:hover:after,.bd-help:focus:after{content:attr(data-tip);position:absolute;left:0;top:23px;background:#fff;color:#24334d;box-shadow:0 5px 22px #101d6326;border:1px solid #ced8e7;border-radius:8px;padding:12px;width:260px;z-index:99;line-height:1.5;font-size:13px;text-align:left}
.bd-methodology{font-size:14px;line-height:1.65}.bd-methodology article{border-top:1px solid #dce4ef;margin-top:22px;padding-top:14px}.bd-methodology h3{text-transform:none;font-size:19px!important}
.panel{background:white;border:1px solid #e1e8f2;border-radius:10px;padding:18px}
.chip{display:inline-block;background:#f0f5ff;color:#304981;border:1px solid #dbe6fa;border-radius:5px;padding:6px 9px;margin:3px;font-size:13px}
.metric-card{background:#f8faff;border:1px solid #dce4ef;border-radius:8px;padding:14px}.metric-label{font-size:12px;color:#536585}.metric-value{font-size:23px;color:#101d63;font-weight:750}.metric-subtitle{color:#657491;font-size:12px}
@media(max-width:800px){.state-source-grid{grid-template-columns:repeat(2,1fr)}.bd-hero h1{font-size:29px!important}.st-key-analysis_surface{padding:16px}}
</style>'''
st.markdown(STATE_OUTLOOK_CSS, unsafe_allow_html=True)
st.markdown(APP_CSS, unsafe_allow_html=True)

OCCUPATIONS={'15-1252.00':'Software Developers','29-1141.00':'Registered Nurses','17-2051.00':'Civil Engineers','13-2011.00':'Accountants and Auditors'}
PAGES=['Home','National Outlook','California Outlook','Local Metropolitan Market','Data Sources']
ABOUT=('Better Decisions is a workforce intelligence application designed to help users understand occupations, employment demand, wages, workforce demographics, education pipelines, skills, and potential exposure to artificial intelligence.')
INDICATOR_HELP={
 'aging':('Workforce Aging Exposure','National age profile compared with the full CPS source reference occupations; aging profiles are stored for the four primary jobs. Score = 60% age 55+ share percentile + 25% age 65+ share percentile + 15% median age percentile. Higher scores indicate greater aging exposure.'),
 'pressure':('Workforce Pressure','Workforce-planning pressure: 30% annual openings + 25% growth + 20% inverse local concentration + 15% aging exposure + 10% inverse talent-pool strength. Higher scores indicate greater pressure. Available components are reweighted.'),
 'talent':('Alternative Talent Pool','Potential related talent-pool strength: 40% occupational similarity + 25% local employment + 15% local concentration + 10% compensation fit + 10% inverse growth. Higher scores indicate a stronger potential match. Available components are reweighted.')}

def navigate(page, method=None):
    st.session_state['bd_page']=page
    st.session_state['bd_method']=method

def start_analysis(widget):
    value=st.session_state.get(widget)
    if value:
        st.session_state['bd_selected']=value
        st.session_state['bd_draft']=value
        st.session_state['bd_page']='National Outlook'
        st.session_state.pop('betty_answer',None)
        for key in list(st.session_state):
            if key.startswith('bd_tabs_'): del st.session_state[key]

def remember_metro():
    st.session_state['bd_saved_metro']=st.session_state.get('bd_metro')

def show_indicator(key, score, category, subtitle):
    label,explanation=INDICATOR_HELP[key]
    with st.container(border=True):
        left,right=st.columns([8,1])
        with left: st.markdown('<div class="bd-indicator-label">'+escape(label)+'</div>',unsafe_allow_html=True)
        with right:
            with st.popover('?',help=explanation):
                st.write(explanation)
                st.button('View methodology',key='method_'+key,on_click=navigate,args=('Data Sources',key))
        score_text=f'{score:.0f}/100' if pd.notna(score) else 'N/A'
        st.markdown('<div class="bd-indicator-value">'+escape(category)+' · '+score_text+'</div><div class="bd-indicator-subtitle">'+escape(subtitle)+'</div>',unsafe_allow_html=True)

with st.sidebar:
    st.markdown('<div class="bd-logo"><img alt="Better Decisions" src="'+LOGO_DATA_URL+'"></div>',unsafe_allow_html=True)
    st.markdown('<div class="bd-sidebar-tagline">Workforce decision support</div>', unsafe_allow_html=True)
    if st.session_state.get('bd_selected') and st.session_state.get('bd_page') != 'Home':
        if 'bd_draft' not in st.session_state:st.session_state['bd_draft']=st.session_state['bd_selected']
        st.selectbox('Occupation',list(OCCUPATIONS),format_func=OCCUPATIONS.get,index=None,key='bd_draft')
        st.button('Run Analysis',type='primary',width="stretch",on_click=start_analysis,args=('bd_draft',))
    allowed=PAGES if st.session_state.get('bd_selected') else ['Home','Data Sources']
    if st.session_state.get('bd_page') not in allowed: st.session_state['bd_page']='Home'
    page=st.radio('Navigation',allowed,key='bd_page',label_visibility='collapsed')
    st.divider()
    st.markdown('### About Better Decisions')
    st.write(ABOUT)
    st.caption('BAN 693 · MSBA Capstone')

if page=='Home':
    # Home-only styling: analysis tabs and data-source pages keep their current CSS.
    st.markdown("""<style>
    /* Only the home page is affected. Keep the background full-bleed. */
    .stApp:has(.bd-home-marker) {
        background: linear-gradient(125deg, #f0f1ff 0%, #e9f2ff 62%, #e2efff 100%) !important;
    }
    .stApp:has(.bd-home-marker) [data-testid="stAppViewContainer"] {
        background: transparent !important;
    }
    .stApp:has(.bd-home-marker) [data-testid="stAppViewContainer"]::before {
        display: none !important;
    }
    /* Scroll the content area, rather than clipping it to the monitor height. */
    .stApp:has(.bd-home-marker) [data-testid="stMain"] {
        overflow-y: auto !important;
        overflow-x: hidden !important;
        min-height: 0 !important;
        overscroll-behavior-y: contain;
    }
    .stApp:has(.bd-home-marker) [data-testid="stMainBlockContainer"] {
        max-width: none !important;
        width: 100% !important;
        box-sizing: border-box;
        overflow: visible !important;
        padding: clamp(22px, 3.2vh, 65px) clamp(18px, 4vw, 84px)
                 clamp(60px, 8vh, 140px) !important;
    }

    /* Center the complete group of home content. A min-height allows it to
       sit vertically in a tall monitor, but it grows when scrolling is needed. */
    .st-key-home_surface {
        box-sizing: border-box;
        background: transparent !important;
        border: 0 !important;
        border-radius: 0 !important;
        box-shadow: none !important;
        min-height: calc(100dvh - 185px);
        padding: 20px 0 0 !important;
        position: relative;
        overflow: visible !important;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .st-key-home_surface > div {
        width: 100%;
        max-width: 1040px;
        min-width: 0;
        margin: 0 auto;
        position: relative;
        z-index: 1;
    }
    .st-key-home_surface::before, .st-key-home_surface::after {
        content: '';
        position: absolute;
        width: clamp(210px, 22vw, 380px);
        height: clamp(210px, 22vw, 380px);
        transform: rotate(45deg);
        border: 4px solid #d6e3fb;
        pointer-events: none;
        z-index: 0;
    }
    .st-key-home_surface::before {left: -240px; top: 20%}
    .st-key-home_surface::after {right: -245px; bottom: -120px}

    .bd-home-header {display:block;text-align:center !important;margin:0 auto 26px !important;max-width:900px;width:100%}
    .bd-home-chip {display:inline-block;background:#f6f8ff;border-radius:5px;padding:5px 11px;font-size:clamp(12px, .75vw, 14px);color:#3b4e83;margin-bottom:20px}
    .bd-home-eyebrow {font-size:clamp(14px, .9vw, 17px);color:#2a3c9b;margin-bottom:3px}
    .bd-home-title {font-size:clamp(34px, 2.2vw, 48px) !important;line-height:1.2 !important;margin:4px 0 19px !important;color:#101d49 !important;font-weight:800;letter-spacing:-.7px}
    .bd-home-lead {color:#3049bb;font-weight:750;font-size:clamp(16px, 1.08vw, 21px);margin:0 auto 14px !important;text-align:center !important}
    .bd-home-description {display:block !important;width:100% !important;font-size:clamp(15px, 1vw, 19px);line-height:1.55;color:#53627f;max-width:770px !important;margin:0 auto !important;text-align:center !important;transform:none !important}

    .bd-home-form-heading {text-align:center;color:#293f9b;font-size:clamp(18px, 1.15vw, 22px);font-weight:800;margin-bottom:4px}
    .bd-home-form-hint {text-align:center;color:#526381;font-size:clamp(12px, .82vw, 15px);margin-bottom:14px}
    .st-key-home_picker {background:#fff;border:1px solid #d3dcf2;border-radius:11px;padding:22px 24px 24px;box-shadow:0 10px 25px #1e317c0a;max-width:470px;width:100%;margin:0 auto 28px;box-sizing:border-box}
    .st-key-home_picker [data-testid="stSelectbox"] label p {font-size:13px;font-weight:750;color:#1d2b4d}
    .st-key-home_picker [data-testid="stButton"] button {background:#2e4195 !important;border:0;border-radius:6px;font-weight:650}

    .bd-home-features {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;max-width:960px;width:100%;margin:0 auto 25px}
    .bd-home-feature {min-height:148px;box-sizing:border-box;border-top:3px solid #879cea;border-radius:7px;background:#ffffffd9;padding:18px 17px}
    .bd-home-feature h3 {border:0 !important;padding:0 !important;margin:0 0 12px !important;color:#293d95 !important;font-size:clamp(13px, .86vw, 17px) !important;line-height:1.22;letter-spacing:.02em}
    .bd-home-feature p {margin:0;color:#4e6081;font-size:clamp(12px, .79vw, 15px);line-height:1.55}
    .bd-home-sources {text-align:center;color:#243e93;font-size:clamp(14px, .88vw, 17px);font-weight:750;margin:0 auto}
    .bd-home-source-chips {display:flex;justify-content:center;gap:9px;flex-wrap:wrap;margin-top:10px}
    .bd-home-source-chips span {font-size:13px;background:white;border:1px solid #cfdcf4;border-radius:6px;padding:8px 17px}

    @media (max-width: 1100px) {
        .stApp:has(.bd-home-marker) [data-testid="stMainBlockContainer"] {padding-inline:25px !important}
        .st-key-home_surface {min-height:auto;padding-top:28px !important}
        .bd-home-features {max-width:850px}
    }
    @media (max-width: 700px) {
        .stApp:has(.bd-home-marker) [data-testid="stMainBlockContainer"] {padding:25px 18px 70px !important}
        .st-key-home_surface {min-height:0;padding:12px 0 !important}
        .st-key-home_surface::before,.st-key-home_surface::after {opacity:.35}
        .bd-home-header {margin-bottom:22px !important}
        .bd-home-title {font-size:32px !important}
        .st-key-home_picker {padding:20px 18px;max-width:470px}
        .bd-home-features {grid-template-columns:1fr;max-width:470px;gap:11px}
        .bd-home-feature {min-height:0;padding:15px 17px}
    }
    </style>""", unsafe_allow_html=True)
    with st.container(key='home_surface'):
        st.markdown("""<div class="bd-home-marker"></div><div class="bd-home-header">
          <div class="bd-home-chip">National · California · Metropolitan</div>
          <div class="bd-home-eyebrow">Welcome to</div>
          <div class="bd-home-title">Better Decisions</div>
          <div class="bd-home-lead">Make informed workforce decisions with public labor-market data.</div>
          <p class="bd-home-description">Explore occupations, understand workforce conditions, and review insights for hiring, compensation, and workforce planning.</p>
          </div>""", unsafe_allow_html=True)
        with st.container(key='home_picker'):
            st.markdown('<div class="bd-home-form-heading">Explore the Workforce</div><div class="bd-home-form-hint">Choose an occupation to begin your analysis.</div>',unsafe_allow_html=True)
            st.selectbox('Select an occupation',list(OCCUPATIONS),index=0,format_func=OCCUPATIONS.get,key='bd_home_occ')
            st.button('Run Analysis',type='primary',width='stretch',on_click=start_analysis,args=('bd_home_occ',))
        st.markdown("""<div class="bd-home-features">
          <div class="bd-home-feature"><h3>NATIONAL OUTLOOK</h3><p>Employment projections, workforce aging, skills, and AI exposure.</p></div>
          <div class="bd-home-feature"><h3>CALIFORNIA OUTLOOK</h3><p>Statewide employment projections and sources of job openings.</p></div>
          <div class="bd-home-feature"><h3>LOCAL METROPOLITAN MARKET</h3><p>Local wages, workforce concentration, graduate pipeline, and related talent pools.</p></div>
        </div><div class="bd-home-sources">Built on public workforce data
          <div class="bd-home-source-chips"><span>BLS</span><span>O*NET</span><span>IPEDS</span><span>EDD</span></div></div>""", unsafe_allow_html=True)
    st.stop()

if page=='Data Sources':
    with st.container(key='sources_surface'):
        st.title('Data Sources')
        st.caption('Dataset coverage, reference periods, and release information')
        target=st.session_state.get('bd_method')
        if target:
            # Put the selected explanation first so it is immediately reachable
            # without JavaScript DOM injection or a second browser navigation.
            selected=re.search(r'<article id="bd-method-'+re.escape(target)+r'">(.*?)</article>',METHODOLOGY_HTML,re.S)
            if selected:
                with st.expander('Selected indicator methodology',expanded=True):
                    st.markdown('<div class="bd-methodology">'+selected.group(1)+'</div>',unsafe_allow_html=True)
        st.markdown(SOURCE_HTML,unsafe_allow_html=True)
        st.markdown(METHODOLOGY_HTML,unsafe_allow_html=True)
    st.stop()

selected_onet=st.session_state['bd_selected'];selected_soc=selected_onet.split('.')[0]
occ_df=get_occupation(selected_onet)
if occ_df.empty:
    st.error('This occupation is missing from the warehouse.');st.stop()
occ=occ_df.iloc[0];title=occ['title'];description=occ['description']
proj_df=projection(selected_soc);proj=proj_df.iloc[0] if not proj_df.empty else None
aging=match_cps_aging(title);aging_score=float(aging['aging_score']) if aging is not None else np.nan
ai_df=ai_exposure(selected_soc);ai=ai_df.iloc[0] if not ai_df.empty else None
ca_df=california_projection(selected_soc);ca=ca_df.iloc[0] if not ca_df.empty else None
age_dist_df=cps_age_distribution(selected_soc);age_dist=age_dist_df.iloc[0] if not age_dist_df.empty else None
nat_wage_df=national_oews(selected_soc);nat_wage=nat_wage_df.iloc[0] if not nat_wage_df.empty else None
# Local context is intentionally loaded only on the local page.
area_code=None;metro_name=None;local=None;talent_df=pd.DataFrame();pressure_score=np.nan;pressure_parts={};strongest_talent_score=np.nan;strongest_talent_name='N/A'
st.title(page)
st.caption(title+' · SOC '+selected_soc)
main_col,betty_col=st.columns([3.2,1.25],gap='large')
rendered_context={};active_tab=None
with main_col:
    if page=='National Outlook':
        show_indicator('aging',aging_score,category_4(aging_score),'National age distribution · CPS '+str(safe_year(aging['year'])) if aging is not None else 'National age profile unavailable')
        tabs={'Employment Projections':'Overview','Skills & Requirements':'Skills & Requirements','Aging & AI Exposure':'AI & Future Outlook'}
    elif page=='California Outlook':
        tabs={'California Employment Projections':'State Outlook'}
    else:
        metros=pd.read_sql_query("SELECT DISTINCT CAST(area_code AS TEXT) AS AREA, area_title AS AREA_TITLE FROM dim_geography WHERE CAST(area_type AS TEXT) = '4'  AND UPPER(TRIM(prim_state)) = 'CA'  AND TRIM(CAST(area_code AS TEXT)) <> '21700'ORDER BY area_title;",conn)
        metro_map=dict(zip(metros['AREA'],metros['AREA_TITLE']))
        if 'bd_metro' not in st.session_state:
            st.session_state['bd_metro']=st.session_state.get('bd_saved_metro')
        if st.session_state.get('bd_metro') not in metro_map:st.session_state['bd_metro']=None
        area_code=st.selectbox('Select a California metro area',list(metro_map),index=None,format_func=metro_map.get,placeholder='Choose a California metro area…',key='bd_metro',on_change=remember_metro)
        tabs={'Labor Market':'Labor Market','Talent Pipeline':'Talent Pipeline','Related Occupations':'Related Occupations'}
        if area_code:
            metro_name=metro_map[area_code];local_df=metro_row(area_code,selected_soc);local=local_df.iloc[0] if not local_df.empty else None
            target_wage=local['A_MEDIAN'] if local is not None and pd.notna(local['A_MEDIAN']) else (nat_wage['A_MEDIAN'] if nat_wage is not None else np.nan)
            talent_df=build_alternative_talent_pool(selected_onet,selected_soc,area_code,target_wage)
            if local is not None and pd.notna(local.get('alternative_talent_pool_score')):
                strongest_talent_score=float(local['alternative_talent_pool_score'])
                strongest_talent_name='Based on source related occupations'
                if not talent_df.empty and talent_df['talent_pool_score'].notna().any():
                    strongest_talent_name=talent_df.loc[talent_df['talent_pool_score'].idxmax(),'related_title']
            elif local is not None and pd.isna(local.get('indicator_reference_year')):
                st.info('Indicator benchmarks need recalculation with the updated loader or repair script.')
            pressure_score,pressure_parts=workforce_pressure_score(proj,local,aging_score,strongest_talent_score)
            c1,c2=st.columns(2)
            with c1:show_indicator('pressure',pressure_score,category_4(pressure_score),'Local market inputs with national demand and aging measures')
            with c2:show_indicator('talent',strongest_talent_score,talent_category(strongest_talent_score),strongest_talent_name)
        else:
            st.info('Choose a metro to explore employment, compensation, the education pipeline, and alternative talent pools.')
    if page!='Local Metropolitan Market' or area_code:
        with st.container(key='analysis_surface'):
            if len(tabs)>1:
                chosen=st.radio('Analysis section',list(tabs),horizontal=True,label_visibility='collapsed',key='bd_tabs_'+page)
            else:chosen=next(iter(tabs))
            active_tab=tabs[chosen]
            if page=='National Outlook':
                scope='United States · '+('2025–2035 employment projections' if active_tab=='Overview' else ('O*NET 31.0 occupational requirements · BLS typical entry education' if active_tab=='Skills & Requirements' else 'CPS '+str(safe_year(aging['year']))+' age distribution · BLS relative AI exposure' if aging is not None else 'National workforce aging and AI exposure'))
            elif page=='California Outlook':scope='California statewide · Full 2024–2034 ten-year projection period · EDD'
            else:scope=metro_name+' · '+('IPEDS 2024–2025 completions · Programs mapped through CIP–SOC' if active_tab=='Talent Pipeline' else 'OEWS May '+str(safe_year(local['year']))+' · National O*NET relationships and BLS growth inputs' if active_tab=='Related Occupations' and local is not None else 'OEWS May '+str(safe_year(local['year'])) if local is not None else 'Local data unavailable')
            st.markdown('<div class="bd-scope">'+escape(scope)+'</div>',unsafe_allow_html=True)
            rendered_context=TAB_RENDERERS[active_tab]()

# Ask Betty uses only values prepared by the CURRENT displayed analysis tab.
# No separate warehouse records are supplied to the OpenAI API.
# Responses are keyed by current selection so they cannot carry across views.
with betty_col:
    with st.container(key='betty_surface'):
        st.subheader('Ask Betty')
        st.caption(title+' · '+(metro_name or ('California statewide' if page=='California Outlook' else 'United States' if page=='National Outlook' else 'Metro not selected')))
        st.caption('Ask about the current page and selected analysis section only.')
        context={
            'occupation': title,
            'page': page,
            'tab': active_tab,
            'geography': metro_name or ('California' if page=='California Outlook' else 'United States' if page=='National Outlook' else 'Metro not selected'),
        }
        # The tab renderer already prepared these values for the displayed page.
        # Do not append proj/local/ca/aging/AI/talent warehouse rows here.
        display_values={}
        for key,value in (rendered_context or {}).items():
            if key.startswith('_'):
                continue
            if isinstance(value,pd.DataFrame):
                display_values[key]=value.head(50).to_dict('records')
            elif isinstance(value,(str,int,float,np.integer,np.floating,bool)) and len(str(value))<12000:
                display_values[key]=value
            elif isinstance(value,list) and len(str(value))<12000:
                display_values[key]=value
        context['Current displayed tab values (tables limited to 50 rows)']=display_values
        context_text=json.dumps(context,default=lambda x: str(safe_year(x)) if isinstance(x,(bytes,bytearray,memoryview)) else str(x),ensure_ascii=False)
        suggested=st.selectbox('Suggested prompt',['Summarize this view','Explain the calculated measures','What workforce-planning factors stand out?'])
        question=st.text_area('Question',placeholder='Ask about this occupation or current view…',height=110)
        context_key=(selected_onet,page,area_code,active_tab)
        if st.button('Ask Betty',type='primary',width="stretch"):
            try:
                with st.spinner('Betty is reviewing the displayed data…'):
                    answer=ask_betty(question.strip() or suggested,context_text)
                st.session_state['betty_answer']=(context_key,answer)
            except Exception as exc:
                # Show the actual API error instead of hiding it behind a generic message.
                # Do not display or log your OPENAI_API_KEY.
                error_type = type(exc).__name__
                error_message = str(exc).replace(get_openai_key(), '[REDACTED]') if get_openai_key() else str(exc)
                st.error(f'Ask Betty failed ({error_type}): {error_message}')
                if error_type == 'AuthenticationError':
                    st.info('Check OPENAI_API_KEY in .streamlit/secrets.toml, then restart Streamlit.')
                elif error_type == 'RateLimitError':
                    st.info('This may mean the API has exhausted its quota or hit a rate limit. Check platform.openai.com/usage and API billing.')
                elif error_type == 'NotFoundError':
                    st.info('Check that BETTY_MODEL names a model available to your API project.')
                elif error_type in ('APIConnectionError', 'APITimeoutError'):
                    st.info('OpenAI could not be reached. Check internet/proxy settings and retry.')
        saved=st.session_state.get('betty_answer')
        if isinstance(saved,tuple) and saved[0]==context_key:st.write(saved[1])
        if not get_openai_key():st.caption('Ask Betty requires an OpenAI API key. The workforce analysis works without it.')

st.caption('Sources: O*NET · BLS OEWS · BLS Employment Projections · BLS CPS Table 11b · BLS AI Exposure · EDD · IPEDS / CIP–SOC. Better Decisions indicators and calculated measures are identified separately.')
