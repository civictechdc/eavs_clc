"""Reproducible Tableau exporter reading directly from cleaned timeseries.parquet.

Writes three validated ZSTD Parquet + CSV tables (never editable .xlsx):
- tableau_totals: headline jurisdiction-year totals by Metric.
- tableau_breakdowns: reason/channel breakdowns (no 'Total' rows mixed in).
- tableau_rates: pairwise-matched Numerator/Denominator pairs for
  SUM([Numerator]) / SUM([Denominator]), with State_Coverage_Share and
  Meets_Coverage_Threshold so partial-coverage states never distort rollups.

Connect Tableau Desktop/Server to the `.parquet` outputs (not `.csv`) to
preserve leading-zero Arrow string FIPSCode / county_fips values.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from loguru import logger
import numpy as np
import pandas as pd
import pyarrow as pa

from eavs.aggregate import (
    MIN_COVERAGE_SHARE,
    compute_provisional_denominator,
    load_sentinel_ledger,
    reconcile_not_applicable_reg_rej,
    sentinel_series_for_column,
)
from eavs.config import CLEANED_DATA_DIR, PROCESSED_DATA_DIR

DEFAULT_TIMESERIES_PATH = CLEANED_DATA_DIR / "timeseries.parquet"
DEFAULT_OUT_DIR = PROCESSED_DATA_DIR / "tableau"
DEFAULT_YEARS: tuple[int, ...] = (2020, 2022, 2024)

ID_COLS: tuple[str, ...] = (
    "FIPSCode",
    "county_fips",
    "Jurisdiction_Name",
    "State_Full",
    "State_Abbr",
    "Year",
)

TOTAL_SPECS: tuple[tuple[str, str], ...] = (
    ("Applicants", "reg_tot"),
    ("Registrations Rejected", "reg_rej"),
    ("Mail Rejected", "mail_rej_tot"),
    ("Provisional Rejected", "prov_rej"),
    ("Purged", "remov_tot"),
)

_REG_CHANNELS: tuple[tuple[str, str | tuple[str, ...]], ...] = (
    ("Mail", "mail"),
    ("In Person", "inpers"),
    ("Online", "online"),
    ("Automatic Registration", "automatic"),
    ("DMV", "dmv"),
    ("NVRA", "nvra"),
    ("Disabilities", "stagncy"),
    ("Armed Forces", "recruit"),
    ("Non-NVRA", "nonnvra"),
    ("Registered Drives", "drives"),
    ("Polling Places", "polls"),
    ("Other", ("oth1", "oth2", "oth3")),
)


def _channel_source(prefix: str, suf: str | tuple[str, ...]) -> str | tuple[str, ...]:
    if isinstance(suf, str):
        return f"{prefix}_{suf}"
    return tuple(f"{prefix}_{s}" for s in suf)


BREAKDOWN_SPECS: tuple[tuple[str, str, str | tuple[str, ...]], ...] = (
    *[("Applicants", label, _channel_source("regtot", suf)) for label, suf in _REG_CHANNELS],
    *[
        ("Registrations Rejected", label, _channel_source("regrej", suf))
        for label, suf in _REG_CHANNELS
    ],
    ("Mail Rejected", "Late / Missed Deadline", "mail_rej_late"),
    ("Mail Rejected", "No Voter Signature", "mail_rej_novotersign"),
    ("Mail Rejected", "No Witness Signature", "mail_rej_nowitnsign"),
    ("Mail Rejected", "Non-Matching Signature", "mail_rej_nomatchsign"),
    ("Mail Rejected", "Unofficial Envelope", "mail_rej_unofenvel"),
    ("Mail Rejected", "Ballot Missing from Envelope", "mail_rej_missballot"),
    ("Mail Rejected", "No Secrecy Envelope", "mail_rej_nosecrenvel"),
    ("Mail Rejected", "Multiple Ballots in Envelope", "mail_rej_multballot"),
    ("Mail Rejected", "Envelope Not Sealed", "mail_rej_unsealenvel"),
    ("Mail Rejected", "Missing/Illegible Postmark", "mail_rej_postmark"),
    ("Mail Rejected", "No Address on Envelope", "mail_rej_noaddress"),
    ("Mail Rejected", "Voter Deceased", "mail_rej_death"),
    ("Mail Rejected", "Already Voted", "mail_rej_othcounted"),
    ("Mail Rejected", "Missing Documentation", "mail_rej_noreqdoc"),
    ("Mail Rejected", "Voter Ineligible", "mail_rej_ineligible"),
    ("Mail Rejected", "No Ballot Application", "mail_rej_noapp"),
    ("Mail Rejected", "No Election Official Signature", "mail_rej_noeosign"),
    (
        "Mail Rejected",
        "Other",
        ("mail_rej_oth1", "mail_rej_oth2", "mail_rej_oth3", "mail_rej_oth4"),
    ),
    ("Provisional Rejected", "Not Registered", "prov_rej_notreginstate"),
    ("Provisional Rejected", "Wrong Jurisdiction", "prov_rej_wrongjuris"),
    ("Provisional Rejected", "Wrong Precinct", "prov_rej_wrongprecinct"),
    ("Provisional Rejected", "Insuffic ID", "prov_rej_id"),
    ("Provisional Rejected", "Incomplete Ballot/Env", "prov_rej_incomplete"),
    ("Provisional Rejected", "Ballot Missing", "prov_rej_missballot"),
    ("Provisional Rejected", "No Signature", "prov_rej_nosign"),
    ("Provisional Rejected", "No Match Signature", "prov_rej_nomatchsign"),
    ("Provisional Rejected", "Already Voted", "prov_rej_alreadyvoted"),
    (
        "Provisional Rejected",
        "Other",
        ("prov_rej_oth1", "prov_rej_oth2", "prov_rej_oth3", "prov_rej_oth4"),
    ),
    ("Purged", "Moved", "remov_moved"),
    ("Purged", "Deceased", "remov_death"),
    ("Purged", "Felony", "remov_convic"),
    ("Purged", "No Response", "remov_novote"),
    ("Purged", "Mentally Incompetent", "remov_incomp"),
    ("Purged", "Voter Request", "remov_voterreq"),
    ("Purged", "Duplicate", "remov_duplicate"),
    ("Purged", "Other", ("remov_oth1", "remov_oth2", "remov_oth3")),
)

_REQUIRED_RATE_COLS = (
    "regist_tot",
    "reg_tot",
    "reg_rej",
    "mail_ret",
    "mail_rej_tot",
    "prov_rej",
    "remov_tot",
)


def _clean_nonneg(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(pd.NA, index=df.index, dtype="Float64")
    s = pd.to_numeric(df[col], errors="coerce").astype("Float64")
    return s.where(s >= 0)


def _extract_value(df: pd.DataFrame, source: str | tuple[str, ...]) -> pd.Series:
    if isinstance(source, str):
        return _clean_nonneg(df, source)
    parts = pd.DataFrame({c: _clean_nonneg(df, c) for c in source}, index=df.index)
    return parts.sum(axis=1, min_count=1).astype("Float64")


def _pairwise_rate_frame(
    ids: pd.DataFrame,
    metric: str,
    denom: pd.Series,
    numer: pd.Series,
    coverage_weight: pd.Series,
    min_coverage_share: float,
) -> pd.DataFrame:
    """Emit pairwise-matched Numerator/Denominator plus state-year coverage flags."""
    both = numer.notna() & denom.notna() & (numer >= 0) & (denom > 0)
    matched_den = denom.where(both).astype("Float64")
    matched_num = numer.where(both).astype("Float64")

    w_ok = coverage_weight.notna() & (coverage_weight >= 0)
    tmp = pd.DataFrame(
        {
            "State_Abbr": ids["State_Abbr"],
            "Year": ids["Year"],
            "_tot_w": coverage_weight.where(w_ok).astype("float64"),
            "_mat_w": coverage_weight.where(both & w_ok).astype("float64"),
        },
        index=ids.index,
    )
    tot_w = tmp.groupby(["State_Abbr", "Year"])["_tot_w"].transform(lambda s: s.sum(min_count=1))
    mat_w = tmp.groupby(["State_Abbr", "Year"])["_mat_w"].transform(lambda s: s.sum(min_count=1))
    cov = pd.Series(
        np.where(
            tot_w.notna() & (tot_w > 0), mat_w.fillna(0.0) / tot_w.where(tot_w > 0, 1.0), np.nan
        ),
        index=ids.index,
        dtype="Float64",
    )
    meets = (cov.notna() & (cov >= min_coverage_share)).astype("boolean")
    return ids.assign(
        Metric=metric,
        Denominator=matched_den,
        Numerator=matched_num,
        State_Coverage_Share=cov,
        Meets_Coverage_Threshold=meets,
    )


def _validate_tables(tables: dict[str, pd.DataFrame], n_rows: int, n_rate_metrics: int) -> None:
    expected = {
        "totals": n_rows * len(TOTAL_SPECS),
        "breakdowns": n_rows * len(BREAKDOWN_SPECS),
        "rates": n_rows * n_rate_metrics,
    }
    for name, df in tables.items():
        if len(df) != expected[name]:
            raise ValueError(f"{name} row count {len(df)} != expected {expected[name]}")
        if df["Year"].isna().any():
            raise ValueError(f"Null Year row detected in '{name}'")
        for id_col in ("State_Abbr", "State_Full", "Jurisdiction_Name"):
            if df[id_col].isna().any():
                raise ValueError(f"Null {id_col} row detected in '{name}'")
        if (df["FIPSCode"] == "0<NA>").fillna(False).any():
            raise ValueError(f"Literal '0<NA>' FIPSCode detected in '{name}'")
        for num_col in ("Value", "Numerator", "Denominator"):
            if num_col in df.columns and (df[num_col] < 0).fillna(False).any():
                raise ValueError(f"Negative value detected in {name}.{num_col}")
    if "Total" in set(tables["breakdowns"]["Category"].dropna()):
        raise ValueError("'Total' rows must not appear in breakdowns['Category']")
    rates = tables["rates"]
    if not (rates["Numerator"].isna() == rates["Denominator"].isna()).all():
        raise ValueError("Unmatched Numerator/Denominator row detected in 'rates'")


def build_tableau_tables(
    ts: pd.DataFrame,
    *,
    sentinels: pd.DataFrame | None = None,
    years: Sequence[int] = DEFAULT_YEARS,
    min_coverage_share: float = MIN_COVERAGE_SHARE,
) -> dict[str, pd.DataFrame]:
    """Build validated totals, breakdowns, and pairwise-matched rates DataFrames."""
    sub = ts[ts["Year"].isin(list(years))].copy().reset_index(drop=True)
    if sub.empty:
        raise ValueError(f"No timeseries rows found for years={list(years)}")

    missing_required = [c for c in _REQUIRED_RATE_COLS if c not in sub.columns]
    if missing_required:
        raise KeyError(f"Missing required rate column(s): {missing_required}")

    breakdown_cols = {
        c for _, _, src in BREAKDOWN_SPECS for c in ((src,) if isinstance(src, str) else src)
    }
    missing_breakdowns = sorted(breakdown_cols - set(sub.columns))
    if missing_breakdowns:
        logger.warning(
            f"Exporting with {len(missing_breakdowns)} absent breakdown column(s): "
            f"{missing_breakdowns[:10]}"
        )

    ids = pd.DataFrame(index=sub.index)
    for col in ID_COLS:
        if col in sub.columns:
            ids[col] = sub[col]
        elif col == "county_fips":
            ids[col] = pd.Series(pd.NA, index=sub.index, dtype=pd.ArrowDtype(pa.string()))
        else:
            raise KeyError(f"Missing required ID column: {col}")
    for col in ("FIPSCode", "county_fips", "Jurisdiction_Name", "State_Full", "State_Abbr"):
        ids[col] = ids[col].astype(pd.ArrowDtype(pa.string()))
    ids["Year"] = pd.to_numeric(ids["Year"], errors="raise").astype(pd.ArrowDtype(pa.int64()))

    totals = pd.concat(
        [ids.assign(Metric=m, Value=_clean_nonneg(sub, col)) for m, col in TOTAL_SPECS],
        ignore_index=True,
    )
    breakdowns = pd.concat(
        [
            ids.assign(Metric=m, Category=cat, Value=_extract_value(sub, src))
            for m, cat, src in BREAKDOWN_SPECS
        ],
        ignore_index=True,
    )

    regist_tot, remov_tot = _clean_nonneg(sub, "regist_tot"), _clean_nonneg(sub, "remov_tot")
    reg_tot, reg_rej_clean = _clean_nonneg(sub, "reg_tot"), _clean_nonneg(sub, "reg_rej")
    reg_rej_sent = sentinel_series_for_column(sub, "reg_rej", sub["reg_rej"], sentinels)
    reg_rej = reconcile_not_applicable_reg_rej(sub, reg_rej_clean, reg_rej_sent).astype("Float64")

    # Shared EAC Appendix D provisional denominator with incomplete-disposition guard.
    prov_parts = {"prov_countfull", "prov_countpart", "prov_rej", "prov_oth"}
    if prov_parts.issubset(sub.columns):
        prov_denom = compute_provisional_denominator(sub).astype("Float64")
        prov_tot = _clean_nonneg(sub, "prov_tot")
        prov_weight = pd.Series(
            np.maximum(prov_tot.fillna(0.0), prov_denom.fillna(0.0)),
            index=sub.index,
            dtype="Float64",
        ).where(prov_tot.notna() | prov_denom.notna())
    else:
        prov_denom = _clean_nonneg(sub, "prov_tot")
        prov_weight = prov_denom

    # (metric, denom, numer, coverage_weight)
    rate_specs: list[tuple[str, pd.Series, pd.Series, pd.Series]] = [
        ("Applicants", reg_tot, reg_rej, reg_tot),
        (
            "Mail Rejected",
            _clean_nonneg(sub, "mail_ret"),
            _clean_nonneg(sub, "mail_rej_tot"),
            _clean_nonneg(sub, "mail_ret"),
        ),
        ("Provisional Rejected", prov_denom, _clean_nonneg(sub, "prov_rej"), prov_weight),
        ("Purged", (regist_tot + remov_tot).astype("Float64"), remov_tot, regist_tot),
        ("Purged (EAC)", regist_tot, remov_tot, regist_tot),
    ]
    if "reg_valid" in sub.columns:
        reg_valid = _clean_nonneg(sub, "reg_valid")
        new_app_denom = (
            (reg_rej + reg_valid).where(reg_rej.notna() & reg_valid.notna()).astype("Float64")
        )
        rate_specs.append(("Applicants (New + Rejected)", new_app_denom, reg_rej, reg_tot))
    if "reg_updt" in sub.columns:
        excl = (reg_tot - _clean_nonneg(sub, "reg_updt")).astype("Float64")
        rate_specs.append(("Applicants (Excl Updates)", excl.where(excl > 0), reg_rej, reg_tot))

    rates = pd.concat(
        [
            _pairwise_rate_frame(ids, m, den, num, w, min_coverage_share)
            for m, den, num, w in rate_specs
        ],
        ignore_index=True,
    )
    for df in (totals, breakdowns, rates):
        df["Metric"] = df["Metric"].astype(pd.ArrowDtype(pa.string()))
    breakdowns["Category"] = breakdowns["Category"].astype(pd.ArrowDtype(pa.string()))

    tables = {"totals": totals, "breakdowns": breakdowns, "rates": rates}
    _validate_tables(tables, len(sub), len(rate_specs))
    return tables


def export_tableau(
    timeseries_path: Path = DEFAULT_TIMESERIES_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    sentinels_path: Path | None = None,
    years: Sequence[int] = DEFAULT_YEARS,
    min_coverage_share: float = MIN_COVERAGE_SHARE,
) -> dict[str, Path]:
    """Export validated Tableau tables as ZSTD Parquet + CSV."""
    ts_path = Path(timeseries_path)
    if not ts_path.exists():
        raise FileNotFoundError(f"Cleaned timeseries parquet not found: {ts_path}")

    s_path = (
        Path(sentinels_path)
        if sentinels_path is not None
        else ts_path.with_name(f"{ts_path.stem}_sentinels.parquet")
    )
    sentinels = load_sentinel_ledger(s_path)
    tables = build_tableau_tables(
        pd.read_parquet(ts_path),
        sentinels=sentinels,
        years=years,
        min_coverage_share=min_coverage_share,
    )
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    written: dict[str, Path] = {}
    for name, df in tables.items():
        pq_path = target_dir / f"tableau_{name}.parquet"
        csv_path = target_dir / f"tableau_{name}.csv"
        df.to_parquet(
            pq_path,
            index=False,
            engine="pyarrow",
            compression="zstd",
            compression_level=3,
            write_statistics=True,
        )
        df.to_csv(csv_path, index=False)
        written[f"{name}_parquet"] = pq_path
        written[f"{name}_csv"] = csv_path
        logger.info(f"Wrote {pq_path} and {csv_path} ({len(df):,} rows)")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Build reproducible Tableau export tables.")
    parser.add_argument("--input", type=Path, default=DEFAULT_TIMESERIES_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--years", type=int, nargs="+", default=list(DEFAULT_YEARS))
    args = parser.parse_args()
    export_tableau(timeseries_path=args.input, out_dir=args.out_dir, years=args.years)


if __name__ == "__main__":
    main()
