# Better Decisions

Better Decisions is a workforce decision-support app for employers and HR teams. It brings public data about occupations, wages, employment projections, education programs, and related jobs into one place. A user selects an occupation and reviews the results through national, California statewide, and California metropolitan views. The app also explains calculated measures and three custom indicators—Workforce Pressure, Workforce Aging Exposure, and Alternative Talent Pool—to help users identify questions worth exploring before making hiring or workforce-development decisions.

The capstone version supports Software Developers, Registered Nurses, Accountants and Auditors, and Civil Engineers. It uses data from O*NET, the U.S. Bureau of Labor Statistics, California's Employment Development Department, and IPEDS. **Ask Betty** is an optional AI question-answering feature that explains relevant app data in plain language. The calculations and rule-based findings work independently of Ask Betty.

## Clone the repository

Install [Git](https://git-scm.com/downloads) and [Python](https://www.python.org/downloads/) if they are not already installed. From a terminal, run:

```bash
git clone https://github.com/Darkraishadow/betterproject.git
cd betterproject
```

## Set up the application

Run these commands from the cloned repository's root folder. The setup below follows the project's supplied run instructions.

### Windows Command Prompt

```bat
py -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Prepare the source data

Run the data-loading scripts in this order:

```text
python update_onet_simple.py
python update_ipeds_reference_web.py
python update_ipeds_completions.py
python update_bls_projections.py
python update_bls_oews_simple.py
python update_bls_cps.py
python update_bls_ai_exposure.py
python update_california_projections.py
```

These scripts prepare the data used by the warehouse. Run each command in the same terminal where the virtual environment is active. 

### Create and load the warehouse

If the `data` folder is missing, create it first. In **Windows Command Prompt**, run:

```bat

python -c "import sqlite3; from pathlib import Path; sql = Path('workforcedw_schema.sql').read_text(encoding='utf-8-sig'); db = sqlite3.connect('data/workforcedw.db'); db.executescript(sql); db.close(); print('Warehouse schema applied successfully.')"
python load_workforcedw.py
```

On **macOS or Linux**, run:

```bash
python -c "import sqlite3; from pathlib import Path; sql = Path('workforcedw_schema.sql').read_text(encoding='utf-8-sig'); db = sqlite3.connect('data/workforcedw.db'); db.executescript(sql); db.close(); print('Warehouse schema applied successfully.')"
python load_workforcedw.py
```

If the SQLite command-line tool is installed, this command can replace the `python -c` schema command above:

```bash
sqlite3 data/workforcedw.db < workforcedw_schema.sql
python load_workforcedw.py
```

Run the schema creation step for a **new** warehouse database. The schema file creates tables; `load_workforcedw.py` fills them.

### Start the app

```bash
python -m streamlit run betterproject.py
```

Streamlit will display the local address for opening the app in a browser.

## Optional: enable Ask Betty

Ask Betty requires an OpenAI API key. Create a file named `.streamlit/secrets.toml` in the repository folder and add:

```toml
OPENAI_API_KEY = "your-api-key-here"
```

You can create an API key at [OpenAI's API key page](https://platform.openai.com/api-keys). Keep the key private and **do not commit `secrets.toml` to GitHub**. API usage may be billed separately from a ChatGPT subscription. The rest of the app's calculations and findings do not require this key.

## How to interpret the results

The indicators describe occupational and labor-market conditions, not individual candidates or employees. A higher Workforce Aging Exposure score does not predict retirement. Alternative Talent Pool identifies related occupations to explore, not workers confirmed to be available or qualified. A higher Workforce Pressure score highlights factors to review; it does not prove a labor shortage. National, California, and metro data also represent different geographic scopes and should be read with their source labels and periods.
