from collections.abc import Sequence
from pathlib import Path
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
SENTINELS_PATH = CLEANED_DATA_DIR / "timeseries_sentinels.parquet"
OUTPUT_PATH = PROCESSED_DATA_DIR / "state_rates.parquet"

YEARS = [2020, 2022, 2024]
MIN_COVERAGE_SHARE = 0.80
_GROUP_COLS = ["State_Full", "State_Abbr", "Year"]
_A3_NON_REJ_PARTS = (
    "reg_valid",
    "reg_prereg",
    "reg_dup",
    "reg_updt",
    "reg_injurischng",
    "reg_outjurischng",
    "reg_oth1",
    "reg_oth2",
    "reg_oth3",
)

# Columns summed to state level (raw reporting sums; rates below use matched jurisdictions).
# Column names are EAC stem names (User Guide v2.1); EAVS item codes in comments.
SUM_COLS = [
    "turnout_tot",  # F1a  — total ballots cast & counted, all modes
    "regist_tot",  # A1a  — total registered (active + inactive)
    "regist_actv",  # A1b  — EAC-preferred registration denominator
    "reg_tot",  # A3a  — registration transaction denominator (includes updates)
    "reg_valid",  # A3b  — new valid registrations (for time-consistent Issue #30 rate)
    "reg_updt",  # A3e  — 2024 registration updates (Issue #30; -66 before 2024)
    "reg_rej",  # A3f  — registration rejection numerator
    "remov_tot",  # A12a — purge numerator (all years)
    "remov_moved",  # A12b — removed: moved out of jurisdiction
    "remov_death",  # A12c — removed: death
    "remov_convic",  # A12d — removed: disqualifying felony conviction
    "remov_novote",  # A12e — removed: failure to respond / vote
    "remov_incomp",  # A12f — removed: declared mentally incompetent
    "remov_voterreq",  # A12g — removed: voter request
    "remov_duplicate",  # A12h — removed: duplicate registration (new in 2024; -66 earlier)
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


def load_sentinel_ledger(path: Path = SENTINELS_PATH) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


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
    clean = pd.DataFrame(
        {c: pd.to_numeric(ts[c], errors="coerce").where(lambda s: s >= 0) for c in parts},
        index=ts.index,
    )
    denom = clean.fillna(0.0).sum(axis=1).where(clean.notna().any(axis=1))
    other_all_na = clean[["prov_countfull", "prov_countpart", "prov_oth"]].isna().all(axis=1)
    prov_rej = clean["prov_rej"]
    if "prov_tot" in ts.columns:
        prov_tot = pd.to_numeric(ts["prov_tot"], errors="coerce").where(lambda s: s >= 0)
        tot_exceeds_or_na = prov_tot.isna() | (prov_tot > prov_rej)
    else:
        tot_exceeds_or_na = pd.Series(True, index=ts.index)
    incomplete = prov_rej.notna() & (prov_rej > 0) & other_all_na & tot_exceeds_or_na
    return denom.mask(incomplete, np.nan)


def sentinel_series_for_column(
    ts: pd.DataFrame,
    col: str,
    raw_series: pd.Series | None = None,
    sentinels: pd.DataFrame | None = None,
) -> pd.Series:
    """Return jurisdiction-level EAC sentinel codes (-66/-77/-88/-99) aligned to `ts`."""
    codes = pd.Series(np.nan, index=ts.index, dtype="float64")
    if raw_series is not None:
        raw_num = pd.to_numeric(raw_series, errors="coerce")
        is_sent = raw_num.isin([-66, -77, -88, -99, -99999])
        if is_sent.any():
            codes = codes.mask(is_sent, raw_num.replace(-99999, -99))
    if sentinels is not None and not sentinels.empty and "variable" in sentinels.columns:
        sub = sentinels[sentinels["variable"] == col]
        join_cols = [
            c
            for c in ("Year", "State_Abbr", "FIPSCode", "Jurisdiction_Name")
            if c in ts.columns and c in sub.columns
        ]
        if not sub.empty and join_cols:
            right = sub[[*join_cols, "sentinel_code"]].drop_duplicates(subset=join_cols)
            left = ts[join_cols].copy()
            for c in join_cols:
                if c == "Year":
                    left[c] = pd.to_numeric(left[c], errors="coerce").astype("Int64")
                    right[c] = pd.to_numeric(right[c], errors="coerce").astype("Int64")
                else:
                    left[c] = left[c].astype("string")
                    right[c] = right[c].astype("string")
            matched = left.merge(right, on=join_cols, how="left")["sentinel_code"]
            matched.index = ts.index
            codes = codes.fillna(pd.to_numeric(matched, errors="coerce"))
    return codes


def reconcile_not_applicable_reg_rej(
    ts: pd.DataFrame,
    reg_rej_clean: pd.Series,
    reg_rej_sentinels: pd.Series,
) -> pd.Series:
    """Reconcile -88 ('Does not apply') reg_rej to 0 only when verified zero in mixed states.

    Requires BOTH:
    1. Exact Section A3 accounting reconciliation: reg_tot == sum(non-rejected A3 sub-items).
    2. At least one jurisdiction in the same state-year reported a valid numeric reg_rej
       (so statewide -88 non-tracking states like OR/MT/ME/SC/WI remain NA rather than 0.0%).
    """
    if "reg_tot" not in ts.columns:
        return reg_rej_clean
    parts_present = [c for c in _A3_NON_REJ_PARTS if c in ts.columns]
    if not parts_present:
        return reg_rej_clean

    reg_tot = pd.to_numeric(ts["reg_tot"], errors="coerce").where(lambda s: s >= 0)
    parts_df = pd.DataFrame(
        {c: pd.to_numeric(ts[c], errors="coerce").where(lambda s: s >= 0) for c in parts_present},
        index=ts.index,
    )
    has_valid_in_sy = (
        (reg_rej_clean.notna() & (reg_rej_clean >= 0))
        .groupby([ts["State_Abbr"], ts["Year"]])
        .transform("any")
    )
    reconciles = (
        reg_rej_clean.isna()
        & (reg_rej_sentinels == -88)
        & has_valid_in_sy
        & reg_tot.notna()
        & parts_df.notna().any(axis=1)
        & np.isclose(reg_tot, parts_df.fillna(0.0).sum(axis=1))
    )
    if reconciles.any():
        logger.info(f"Reconciled {int(reconciles.sum())} zero-verified -88 reg_rej row(s) to 0.")
    return reg_rej_clean.mask(reconciles, 0.0)


def _matched_state_rate(
    ts: pd.DataFrame,
    numer: pd.Series,
    denom: pd.Series,
    rate_name: str,
    min_coverage_share: float,
    *,
    coverage_weight: pd.Series | None = None,
    numer_sentinel: pd.Series | None = None,
) -> pd.DataFrame:
    """Compute a state rate strictly over jurisdictions reporting both numer and denom."""
    denom_ok = denom.notna() & (denom >= 0)
    both_ok = denom_ok & numer.notna() & (numer >= 0)
    weight = denom if coverage_weight is None else coverage_weight
    weight_ok = weight.notna() & (weight >= 0)
    missing_numer = weight_ok & ~both_ok

    is_99 = (
        missing_numer & (numer_sentinel == -99)
        if numer_sentinel is not None
        else pd.Series(False, index=ts.index)
    )
    is_88 = (
        missing_numer & (numer_sentinel == -88)
        if numer_sentinel is not None
        else pd.Series(False, index=ts.index)
    )

    tmp = ts[_GROUP_COLS].assign(
        _tot_w=weight.where(weight_ok),
        _mat_w=weight.where(both_ok & weight_ok),
        _mat_d=denom.where(both_ok),
        _mat_n=numer.where(both_ok),
        _n_ok=both_ok.astype(np.int64),
        _w_99=weight.where(is_99),
        _w_88=weight.where(is_88),
    )
    agg = tmp.groupby(_GROUP_COLS, as_index=False).agg(
        tot_w=("_tot_w", lambda s: s.sum(min_count=1)),
        mat_w=("_mat_w", lambda s: s.sum(min_count=1)),
        mat_d=("_mat_d", lambda s: s.sum(min_count=1)),
        mat_n=("_mat_n", lambda s: s.sum(min_count=1)),
        n_ok=("_n_ok", "sum"),
        w_99=("_w_99", lambda s: s.sum(min_count=1)),
        w_88=("_w_88", lambda s: s.sum(min_count=1)),
    )
    cov = _safe_rate(agg["mat_w"].fillna(0.0), agg["tot_w"])
    rate = _safe_rate(agg["mat_n"], agg["mat_d"])
    suppressed = cov.isna() | (cov < min_coverage_share)
    if (rate.notna() & suppressed).any():
        logger.warning(
            f"Suppressed {int((rate.notna() & suppressed).sum())} row(s) for "
            f"'{rate_name}' (coverage < {min_coverage_share:.0%})"
        )
    out = pd.DataFrame(
        {
            "State_Full": agg["State_Full"],
            "State_Abbr": agg["State_Abbr"],
            "Year": agg["Year"],
            rate_name: rate.where(~suppressed, np.nan),
            f"{rate_name}_coverage_share": cov,
            f"{rate_name}_reporting_jurisdictions": agg["n_ok"],
        }
    )
    if numer_sentinel is not None:
        out[f"{rate_name}_not_available_share"] = _safe_rate(agg["w_99"].fillna(0.0), agg["tot_w"])
        out[f"{rate_name}_not_applicable_share"] = _safe_rate(agg["w_88"].fillna(0.0), agg["tot_w"])
    return out


def aggregate_state_rates(
    ts: pd.DataFrame | None = None,
    cvap: pd.DataFrame | None = None,
    *,
    sentinels: pd.DataFrame | None = None,
    years: Sequence[int] = YEARS,
    min_coverage_share: float = MIN_COVERAGE_SHARE,
) -> pd.DataFrame:
    if ts is None:
        ts = load_timeseries()
        if sentinels is None:
            sentinels = load_sentinel_ledger()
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

    # Preserve any raw sentinel codes on uncleaned inputs before defensive masking.
    raw_cols = {
        c: ts[c].copy()
        for c in ("turnout_tot", "reg_rej", "remov_tot", "mail_rej_tot", "prov_rej")
        if c in ts.columns
    }
    present = [c for c in SUM_COLS if c in ts.columns]
    for col in present:
        ts[col] = pd.to_numeric(ts[col], errors="coerce")
        ts[col] = ts[col].where(ts[col] >= 0)

    state_df = ts.groupby(_GROUP_COLS)[present].sum(min_count=1).reset_index()

    state_df["state_join"] = state_df["State_Full"].apply(_title_fix)
    merged = state_df.merge(cvap, on="state_join", how="left").drop(columns="state_join")
    assert len(merged) == len(state_df), (
        f"CVAP merge changed row count: {len(state_df)} -> {len(merged)}"
    )

    merged["registration_rate"] = _safe_rate(merged["regist_tot"], merged["cvap_est"])
    merged["turnout_rate_cvap"] = _safe_rate(merged["turnout_tot"], merged["cvap_est"])

    sent_by_col = {
        c: sentinel_series_for_column(ts, c, raw_cols.get(c), sentinels)
        for c in ("turnout_tot", "reg_rej", "remov_tot", "mail_rej_tot", "prov_rej")
        if c in ts.columns
    }
    reg_rej_eff = (
        reconcile_not_applicable_reg_rej(ts, ts["reg_rej"], sent_by_col["reg_rej"])
        if "reg_rej" in ts.columns
        else None
    )

    # (rate_name, numer, denom, coverage_weight, numer_sentinel)
    rate_specs: list[tuple[str, pd.Series, pd.Series, pd.Series | None, pd.Series | None]] = []
    if {"turnout_tot", "regist_tot"}.issubset(ts.columns):
        rate_specs.append(
            ("turnout_rate", ts["turnout_tot"], ts["regist_tot"], None, sent_by_col["turnout_tot"])
        )
    if reg_rej_eff is not None and "reg_tot" in ts.columns:
        rate_specs.append(
            ("reg_rejection_rate", reg_rej_eff, ts["reg_tot"], None, sent_by_col["reg_rej"])
        )
    if {"remov_tot", "regist_tot"}.issubset(ts.columns):
        rate_specs.append(
            ("purge_rate", ts["remov_tot"], ts["regist_tot"], None, sent_by_col["remov_tot"])
        )
    if {"mail_rej_tot", "mail_ret"}.issubset(ts.columns):
        rate_specs.append(
            (
                "mail_rejection_rate",
                ts["mail_rej_tot"],
                ts["mail_ret"],
                None,
                sent_by_col["mail_rej_tot"],
            )
        )

    # Issue #30: time-consistent 2020–2024 rate = reg_rej / (reg_rej + reg_valid),
    # weighted by reg_tot for non-circular coverage.
    if reg_rej_eff is not None and {"reg_valid", "reg_tot"}.issubset(ts.columns):
        new_app_denom = (reg_rej_eff + ts["reg_valid"]).where(
            reg_rej_eff.notna() & ts["reg_valid"].notna()
        )
        rate_specs.append(
            (
                "reg_rejection_rate_new_applicants",
                reg_rej_eff,
                new_app_denom,
                ts["reg_tot"],
                sent_by_col["reg_rej"],
            )
        )

    # Issue #30 (2024-only): reg_tot - reg_updt (A3e is -66 in 2020–2022), weighted by reg_tot.
    if reg_rej_eff is not None and {"reg_tot", "reg_updt"}.issubset(ts.columns):
        excl_denom = (ts["reg_tot"] - ts["reg_updt"]).where(ts["reg_tot"] > ts["reg_updt"])
        rate_specs.append(
            (
                "reg_rejection_rate_excl_updates",
                reg_rej_eff,
                excl_denom,
                ts["reg_tot"],
                sent_by_col["reg_rej"],
            )
        )

    # EAC Appendix D denominator (E1b+E1c+E1d+E1e) with incomplete-disposition guard.
    prov_parts = {"prov_countfull", "prov_countpart", "prov_rej", "prov_oth"}
    if prov_parts.issubset(ts.columns):
        prov_denom = compute_provisional_denominator(ts)
        if "prov_tot" in ts.columns:
            prov_weight = np.maximum(ts["prov_tot"].fillna(0.0), prov_denom.fillna(0.0)).where(
                ts["prov_tot"].notna() | prov_denom.notna()
            )
        else:
            prov_weight = prov_denom
        rate_specs.append(
            (
                "provisional_rejection_rate",
                ts["prov_rej"],
                prov_denom,
                prov_weight,
                sent_by_col["prov_rej"],
            )
        )

    for name, numer, denom, cov_weight, n_sent in rate_specs:
        rate_df = _matched_state_rate(
            ts,
            numer,
            denom,
            name,
            min_coverage_share,
            coverage_weight=cov_weight,
            numer_sentinel=n_sent,
        )
        merged = merged.merge(rate_df, on=_GROUP_COLS, how="left")

    if {"turnout_tot", "regist_tot", "regist_actv"}.issubset(merged.columns):
        actv_df = _matched_state_rate(
            ts,
            ts["turnout_tot"],
            ts["regist_actv"],
            "turnout_rate_regist_actv",
            min_coverage_share,
            coverage_weight=ts["regist_tot"],
            numer_sentinel=sent_by_col["turnout_tot"],
        )
        merged = merged.merge(actv_df, on=_GROUP_COLS, how="left")
        _fallback = merged["regist_actv"].isna() | (merged["regist_actv"] == merged["regist_tot"])
        merged["uses_regist_tot_fallback"] = _fallback
        for suffix in (
            "",
            "_coverage_share",
            "_reporting_jurisdictions",
            "_not_available_share",
            "_not_applicable_share",
        ):
            actv_col = f"turnout_rate_regist_actv{suffix}"
            tot_col = f"turnout_rate{suffix}"
            if actv_col in merged.columns and tot_col in merged.columns:
                merged[actv_col] = merged[actv_col].where(~_fallback, merged[tot_col])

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
