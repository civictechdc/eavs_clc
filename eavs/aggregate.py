from collections.abc import Sequence
import re

from loguru import logger
import numpy as np
import pandas as pd

from eavs.config import CLEANED_DATA_DIR, EXTERNAL_DATA_DIR, PROCESSED_DATA_DIR

# CVAP: U.S. Census Bureau, "Citizen Voting Age Population by Race and Ethnicity",
# special tabulation from the 2020-2024 ACS 5-year estimates (State file; only the
# 'Total' row is used). Source and documentation:
# https://www.census.gov/programs-surveys/decennial-census/about/voting-rights/cvap/2020-2024-CVAP.html
# Not fetched by download.py: unzip into data/external/CVAP_2020-2024_ACS_csv_files/.

CVAP_PATH = EXTERNAL_DATA_DIR / "CVAP_2020-2024_ACS_csv_files" / "State.csv"
TIMESERIES_PATH = CLEANED_DATA_DIR / "timeseries.parquet"
OUTPUT_PATH = PROCESSED_DATA_DIR / "state_rates.parquet"

YEARS = [2020, 2022, 2024]
MIN_COVERAGE_SHARE = 0.80
_GROUP_COLS = ["State_Full", "State_Abbr", "Year"]

# Columns summed to state level (raw reporting sums; rates below use matched jurisdictions).
# Column names are EAC stem names (User Guide v2.1); EAVS item codes in comments.
SUM_COLS = [
    "turnout_tot",  # F1a  — total ballots cast & counted, all modes
    "regist_tot",  # A1a  — total registered (active + inactive)
    "regist_actv",  # A1b  — EAC-preferred registration denominator
    "reg_tot",  # A3a  — registration transaction denominator (includes updates)
    "reg_valid",  # A3b  — new valid registrations (for the new-applicants rejection rate)
    "reg_updt",  # A3e  — 2024 registration updates (not asked before 2024)
    "reg_rej",  # A3f  — registration rejection numerator
    "remov_tot",  # A12a — purge numerator (all years)
    "remov_moved",  # A12b — removed: moved out of jurisdiction
    "remov_death",  # A12c — removed: death
    "remov_convic",  # A12d — removed: disqualifying felony conviction
    "remov_novote",  # A12e — removed: failure to respond / vote
    "remov_incomp",  # A12f — removed: declared mentally incompetent
    "remov_voterreq",  # A12g — removed: voter request
    "remov_duplicate",  # A12h — removed: duplicate registration (new in 2024)
    "remov_oth1",  # A12i — removed: other reason 1
    "remov_oth2",  # A12j — removed: other reason 2
    "remov_oth3",  # A12k — removed: other reason 3
    "mail_trans_tot",  # C1a
    "mail_ret",  # C1b  — mail rejection denominator
    "mail_rej_tot",  # C9a  — mail rejection numerator
    "prov_tot",  # E1a  — total provisional cast
    "prov_rej",  # E1d  — use E1d not E3 sum (stable across years)
    "prov_countfull",  # E1b  — fully counted provisionals
    "prov_countpart",  # E1c  — partially counted provisionals
    "prov_oth",  # E1e  — other disposition (neither counted nor rejected)
]


def _title_fix(s: str) -> str:
    return re.sub(r"\b(Of|And)\b", lambda m: m.group().lower(), s.title())


def _safe_rate(numer: pd.Series, denom: pd.Series) -> pd.Series:
    mask = numer.notna() & denom.notna() & (denom > 0)
    return pd.Series(
        np.where(mask, numer / denom.where(denom > 0, 1), np.nan),
        index=numer.index,
    )


def load_timeseries() -> pd.DataFrame:
    if not TIMESERIES_PATH.exists():
        logger.error(f"Timeseries parquet not found: {TIMESERIES_PATH}")
        return pd.DataFrame()
    logger.info(f"Loading timeseries: {TIMESERIES_PATH}")
    return pd.read_parquet(TIMESERIES_PATH)


def load_cvap() -> pd.DataFrame:
    if not CVAP_PATH.exists():
        logger.error(f"CVAP file not found: {CVAP_PATH}")
        return pd.DataFrame()
    logger.info(f"Loading CVAP: {CVAP_PATH}")
    cvap = pd.read_csv(CVAP_PATH, encoding="latin1")
    cvap = cvap[cvap["lntitle"] == "Total"][["geoname", "cvap_est"]].copy()
    return cvap.rename(columns={"geoname": "state_join"})


def compute_provisional_denominator(ts: pd.DataFrame) -> pd.Series:
    """EAC Appendix D provisional denominator (E1b+E1c+E1d+E1e) with incomplete-disposition guard.

    Nulls jurisdictions where prov_rej > 0, all non-rejected parts (E1b/E1c/E1e) are NA,
    and prov_tot is NA or exceeds prov_rej (preventing bogus 100% rates such as San Bernardino
    CA 2022 while preserving NJ 2020 / OR 2022–2024 where non-rejected ballots are in E1e).
    """
    parts = ["prov_countfull", "prov_countpart", "prov_rej", "prov_oth"]
    denom = ts[parts].fillna(0.0).sum(axis=1).where(ts[parts].notna().any(axis=1))
    other_all_na = ts[["prov_countfull", "prov_countpart", "prov_oth"]].isna().all(axis=1)
    prov_rej = ts["prov_rej"]
    tot_exceeds_or_na = ts["prov_tot"].isna() | (ts["prov_tot"] > prov_rej)
    incomplete = prov_rej.notna() & (prov_rej > 0) & other_all_na & tot_exceeds_or_na
    return denom.mask(incomplete, np.nan)


def _matched_state_rate(
    ts: pd.DataFrame,
    numer: pd.Series,
    denom: pd.Series,
    rate_name: str,
    min_coverage_share: float,
    *,
    coverage_weight: pd.Series | None = None,
) -> pd.DataFrame:
    """Compute a state rate strictly over jurisdictions reporting both numer and denom."""
    both_ok = denom.notna() & numer.notna()
    weight = denom if coverage_weight is None else coverage_weight
    tmp = ts[_GROUP_COLS].assign(
        _tot_w=weight,
        _mat_w=weight.where(both_ok),
        _mat_d=denom.where(both_ok),
        _mat_n=numer.where(both_ok),
        _n_ok=both_ok.astype(np.int64),
    )
    agg = tmp.groupby(_GROUP_COLS, as_index=False).agg(
        tot_w=("_tot_w", lambda s: s.sum(min_count=1)),
        mat_w=("_mat_w", lambda s: s.sum(min_count=1)),
        mat_d=("_mat_d", lambda s: s.sum(min_count=1)),
        mat_n=("_mat_n", lambda s: s.sum(min_count=1)),
        n_ok=("_n_ok", "sum"),
    )
    cov = _safe_rate(agg["mat_w"].fillna(0.0), agg["tot_w"])
    rate = _safe_rate(agg["mat_n"], agg["mat_d"])
    suppressed = cov.isna() | (cov < min_coverage_share)
    if (rate.notna() & suppressed).any():
        logger.warning(
            f"Suppressed {int((rate.notna() & suppressed).sum())} row(s) for "
            f"'{rate_name}' (coverage < {min_coverage_share:.0%})"
        )
    return pd.DataFrame(
        {
            "State_Full": agg["State_Full"],
            "State_Abbr": agg["State_Abbr"],
            "Year": agg["Year"],
            rate_name: rate.where(~suppressed, np.nan),
            f"{rate_name}_coverage_share": cov,
            f"{rate_name}_reporting_jurisdictions": agg["n_ok"],
        }
    )


def aggregate_state_rates(
    ts: pd.DataFrame | None = None,
    cvap: pd.DataFrame | None = None,
    *,
    years: Sequence[int] = YEARS,
    min_coverage_share: float = MIN_COVERAGE_SHARE,
) -> pd.DataFrame:
    if ts is None:
        ts = load_timeseries()
    else:
        ts = ts.copy()
    if ts.empty:
        return pd.DataFrame()

    cvap = load_cvap() if cvap is None else cvap.copy()
    if cvap.empty:
        return pd.DataFrame()

    year_list = list(years)
    ts = ts[ts["Year"].isin(year_list)].copy()
    if ts.empty:
        return pd.DataFrame()

    state_df = ts.groupby(_GROUP_COLS)[SUM_COLS].sum(min_count=1).reset_index()

    state_df["state_join"] = state_df["State_Full"].apply(_title_fix)
    merged = state_df.merge(cvap, on="state_join", how="left").drop(columns="state_join")
    assert len(merged) == len(state_df), (
        f"CVAP merge changed row count: {len(state_df)} -> {len(merged)}"
    )

    merged["registration_rate"] = _safe_rate(merged["regist_tot"], merged["cvap_est"])
    merged["turnout_rate_cvap"] = _safe_rate(merged["turnout_tot"], merged["cvap_est"])

    # (rate_name, numer, denom, coverage_weight)
    rate_specs: list[tuple[str, pd.Series, pd.Series, pd.Series | None]] = [
        ("turnout_rate", ts["turnout_tot"], ts["regist_tot"], None),
        ("reg_rejection_rate", ts["reg_rej"], ts["reg_tot"], None),
        ("purge_rate", ts["remov_tot"], ts["regist_tot"], None),
        ("mail_rejection_rate", ts["mail_rej_tot"], ts["mail_ret"], None),
        # Rejected share of new applications. reg_tot also counts updates and duplicates.
        (
            "reg_rejection_rate_new_applicants",
            ts["reg_rej"],
            ts["reg_rej"] + ts["reg_valid"],
            ts["reg_tot"],
        ),
    ]

    # EAC Appendix D denominator (E1b+E1c+E1d+E1e) with incomplete-disposition guard.
    prov_denom = compute_provisional_denominator(ts)
    prov_weight = np.maximum(ts["prov_tot"].fillna(0.0), prov_denom.fillna(0.0)).where(
        ts["prov_tot"].notna() | prov_denom.notna()
    )
    rate_specs.append(("provisional_rejection_rate", ts["prov_rej"], prov_denom, prov_weight))

    for name, numer, denom, cov_weight in rate_specs:
        rate_df = _matched_state_rate(
            ts,
            numer,
            denom,
            name,
            min_coverage_share,
            coverage_weight=cov_weight,
        )
        merged = merged.merge(rate_df, on=_GROUP_COLS, how="left")

    actv_df = _matched_state_rate(
        ts,
        ts["turnout_tot"],
        ts["regist_actv"],
        "turnout_rate_regist_actv",
        min_coverage_share,
        coverage_weight=ts["regist_tot"],
    )
    merged = merged.merge(actv_df, on=_GROUP_COLS, how="left")
    fallback = merged["regist_actv"].isna() | (merged["regist_actv"] == merged["regist_tot"])
    merged["uses_regist_tot_fallback"] = fallback
    for suffix in ("", "_coverage_share", "_reporting_jurisdictions"):
        actv_col = f"turnout_rate_regist_actv{suffix}"
        merged[actv_col] = merged[actv_col].where(~fallback, merged[f"turnout_rate{suffix}"])

    logger.info(
        f"Aggregated {len(merged)} state-year rows "
        f"({merged['State_Abbr'].nunique()} states, years={year_list})"
    )
    return merged


def main():
    logger.info("Starting state-level aggregation")
    df = aggregate_state_rates()
    if df.empty:
        logger.warning("Aggregation produced no output — skipping write.")
        return

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUTPUT_PATH, index=False, compression="zstd", compression_level=3)
    logger.info(f"Saved: {OUTPUT_PATH}")

    over_one = df[df["registration_rate"] > 1.0][["State_Abbr", "Year", "registration_rate"]]
    if not over_one.empty:
        logger.warning(f"States with registration_rate > 1.0:\n{over_one.to_string(index=False)}")
    else:
        logger.info("No states with registration_rate > 1.0")


if __name__ == "__main__":
    main()
