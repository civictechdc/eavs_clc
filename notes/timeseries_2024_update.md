# Timeseries 2024 Update: Findings

**Branch:** `eavs-timeseries-2024`
**Original findings:** 2026-09-22 (Claude Code supported session). **Updated:** 2026-10-14, after the column-name change described in section 2, and 2026-12-23, after the FIPS, missing-code and coverage changes.

---

## What changed

### 1. `eavs/assets/manifest.jsonl`
Added the v2.0 entry for the 2024 timeseries release (the v1.0 entry for 2004-2022 is untouched):

    {"year": "timeseries", "version": "2.0", "format": "excel", "url": "https://www.eac.gov/sites/default/files/2026-09/EAVS_Time_Series_2004_2024.xlsx", "sha256sum": "3fec2bbcb03fd32148d7213e04a6bdfc3ff38b0b83236824d4a5c7945451b169"}

### 2. Column names: EAC names throughout
Names are the EAC's, per User Guide v2.1; project rename layer removed.
`eavs/assets/column_mappings/timeseries.yaml` is now a plain list of the 81 required columns (`raw_name`) and their dtypes. Nothing is renamed, so the cleaned file and the state-rate file use the names in the data file and the User Guide.

Columns that `aggregate.py` creates use EAC-based names where an item code would otherwise appear in the name: `turnout_rate_regist_actv` and `uses_regist_tot_fallback`. The other rate columns (`turnout_rate`, `registration_rate`, and so on) have no item code in their names.

Columns summed to state level, with the 2024 instrument item code for reference only:

| Item code | EAC name |
|---|---|
| F1a | `turnout_tot` |
| A1a | `regist_tot` |
| A1b | `regist_actv` |
| A3a | `reg_tot` |
| A3f | `reg_rej` |
| A12a | `remov_tot` |
| C1a | `mail_trans_tot` |
| C1b | `mail_ret` |
| C9a | `mail_rej_tot` |
| E1a | `prov_tot` |
| E1b | `prov_countfull` |
| E1c | `prov_countpart` |
| E1d | `prov_rej` |
| E1e | `prov_oth` |

### 3. `eavs/clean_timeseries.py`
- Version hardcode `"1.0"` changed to `"2.0"`.
- File selection guard: raises `RuntimeError` if more than one non-Appended-Labels spreadsheet exists in the version folder.
- Load-time check: every column listed in the yaml must exist in the file. One `RuntimeError` lists all missing columns (replaces the earlier critical-column check and the non-critical warning).
- No rename step. `Year` is an Arrow `int64`.
- `FIPSCode` keeps the full code: 5 digits for counties and Wisconsin municipalities, 10 for towns and city election boards. Lost leading zeros are restored (3 or 4 digits become 5, 9 become 10). `county_fips` is the 5-digit county, and is empty where the code does not identify one (Wisconsin, for example). See `eavs/fips.py`.
- `State_Full` spellings are made consistent ("AMERICAN SAOMOA", and two names for the U.S. Virgin Islands). A state with more than one spelling stops the run.
- Missing-data codes (-66, -77, -88, -99) become empty. `timeseries_missingness.parquet`, `timeseries_sentinels.parquet` and `timeseries_negative_anomalies.parquet` record what was removed.
- Bare `except: pass` blocks converted to `logger.warning(...)`.
- `load_column_mapping` raises `RuntimeError` if the YAML exists but has no entry for the requested version.
- Numeric dtypes are not enforced at read time (avoids Arrow truncation on fractional historical data); only string dtypes are enforced.
- `load_all_mappings()` fallback removed.
- The result is checked against `timeseries_process_schema.yaml`. A failure stops the run.

### 4. `eavs/aggregate.py` (new file in this PR)
- Aggregates the cleaned timeseries to state-year level for `YEARS = [2020, 2022, 2024]`: sums the EAC columns in `SUM_COLS`, sets negative missing codes to missing before summing, merges CVAP by state (with a row-count assert), and computes registration, turnout, registration-rejection, purge, mail-rejection and provisional-rejection rates.
- `provisional_rejection_rate` denominator is E1b+E1c+E1d+E1e per EAC Appendix D, with `fillna(0)` for each component.
- Except for `registration_rate` and `turnout_rate_cvap`, which divide state totals by CVAP, each rate uses only jurisdictions that reported both numbers, and is empty when they cover less than 80% of the state (see section D).
- Writes `data/processed/state_rates.parquet`.
---

## What was verified

### End-to-end run
- `clean_timeseries`: 64,130 rows x 590 columns (57,669 before; +6,461 = 2024 data).
- `aggregate`: 167 state-year rows (56 jurisdictions x 3 years).

### Column-name change (2026-10-14)
Outputs from the previous committed code were saved outside the repo before the change. After the change, with the old names mapped back, `pandas.testing.assert_frame_equal` passed for `timeseries.parquet` (64,130 x 590) and `state_rates.parquet` (167 x 26). No old project names remain in either file.

### Years in the cleaned file
11 survey years, 2004-2024. Rows per year: 2004 6,457; 2006 3,122; 2008 4,624; 2010 4,691; 2012 6,475; 2014 6,464; 2016 6,465; 2018 6,457; 2020 6,457; 2022 6,457; 2024 6,461.

### From the 2026-09-22 run (not re-checked on 2026-10-14)
- All critical columns 100% non-null in 2024 except `prov_oth` (E1e), 44% non-null at jurisdiction level.
- `reg_rej` <= `reg_tot`: zero violations across all 167 state-year rows.
- 2024 national `turnout_tot` total: 158,211,652.
- Turnout plausibility: PA 2024 77.1%, TX 2024 61.7%, CA 2024 62.8%.
- ME: `prov_rej` is null for all three years (ME does not report it). SD 2022 is nullified. SD 2020 shows 84.5% and is not nullified.

---

## Known limits and open questions

### A. CVAP vintage
`State.csv` is the Census Bureau's CVAP special tabulation from the 2020-2024 ACS 5-year estimates (the folder includes Census's CVAP_2020-2024_ACS_documentation_v1.pdf; SHA-256 in the README). Earlier notes said 2018-2022, which the folder contents do not support. Limit: one 5-year estimate, centred on 2022, is applied by state to the 2020, 2022 and 2024 elections, so `registration_rate` is approximate and exceeds 1.0 in 30 state-years. Do not publish registration rates for any of the three years without addressing this.

### B. Provisional denominator fill assumption
`prov_oth` (E1e) is null for about 56% of 2024 jurisdictions and is treated as 0. If jurisdictions omit E1e instead of reporting 0, the denominator is understated and rates overstated. Cross-check high-rate states (AR 79%, DE 93%) against state-reported figures.

### C. Negative `reg_rej` at jurisdiction level
Resolved. The negative values were missing-data codes, and the cleaned file no longer has any.

### D. Coverage rule instead of `_NULLIFY`
The hand-written `_NULLIFY` list is gone. Rates below 80% coverage are empty, and each rate has a `_coverage_share` column. High provisional rejection rates (DE and MI 2024, 93%) are still worth checking against state figures.

### E. Schema validation
Runs on every build, using the EAC column names.

### F. Sub-channel column definitions
2024 stems such as `regtot_stagncy` and `regtot_nvra` follow the User Guide definitions and may not match 2022 categories (state agency versus disability agency; NVRA versus mandatory/discretionary). They are not used in `aggregate.py`. Check the guide before any sub-channel analysis. `regist_tot` and `regist_actv` are null for North Dakota (no registration system; expected).

### G. Unit of observation: jurisdiction, not county
The file this pipeline reads (`EAVS_Time_Series_2004_2024.xlsx`) is jurisdiction level. In 2008, for example, 4,624 rows share 2,990 distinct `FIPSCode` values. The User Guide describes a separate county-level version in which township data are summed to counties by FIPS code and jurisdictions that cross county lines are split equally. A file named `EAVS_Time_Series_County_Collapse_2004_2024.xlsx` is in `data/raw/timeseries/` but has not been opened or used here. The 2026-09-21 decision to rely on a county rollup is **not verified** for the file this pipeline reads. Which level the dashboard needs is undecided.

### H. Row counts not reconciled with published reports
2008 has 4,624 rows in this file versus 4,527 jurisdictions in the published EAVS report. 2006 has only 3,122 rows. Not yet investigated.

### I. Reason columns
`aggregate.py` sums every removal reason (`remov_*`). `export_tableau.py` writes the reasons for rejected mail and provisional ballots.
