"""EAC missing-value sentinel cleaning and missingness accounting (User Guide v2.1)."""

from __future__ import annotations

from collections.abc import Sequence
import re

import numpy as np
import pandas as pd
import pyarrow as pa

KNOWN_NEGATIVE_SENTINELS: frozenset[int] = frozenset({-66, -77, -88, -99, -99999})
TEXT_TO_SENTINEL_CODE: dict[str, int] = {
    "DATA NOT AVAILABLE": -99,
    "DNA (DATA NOT AVAILABLE)": -99,
    "DNA - DATA NOT AVAILABLE": -99,
    "NOT AVAILABLE": -99,
    "DOES NOT APPLY": -88,
    "N/A (NOT APPLICABLE)": -88,
    "NOT APPLICABLE": -88,
    "VALID SKIP": -77,
    "ITEM NOT COVERED IN EAVS YEAR": -66,
}
_FIRST_TOKEN = (
    r"(?:"
    r"-999999|-99999|-99|-888888|-88888|-88|-777777|-77|-66"
    r"|DOES NOT APPLY|DATA NOT AVAILABLE|VALID SKIP|ITEM NOT COVERED IN EAVS YEAR"
    r"|DNA\s*[\(\-]\s*DATA NOT AVAILABLE\s*\)?"
    r"|N/A\s*\(\s*NOT APPLICABLE\s*\)"
    r"|NOT APPLICABLE|NOT AVAILABLE|N/A|NA"
    r")"
)
_CONT_TOKEN = rf"(?:{_FIRST_TOKEN}|-8)"
# Matches cells made exclusively of EAC sentinel tokens (including ward-merged concatenations).
PURE_STRING_SENTINEL_RE = re.compile(
    rf"^{_FIRST_TOKEN}(?:[\s\.,;:\-/]+{_CONT_TOKEN})*[\s\.,;:\-]*$", re.IGNORECASE
)
ID_COLUMNS: frozenset[str] = frozenset(
    {"FIPSCode", "county_fips", "Jurisdiction_Name", "State_Full", "State_Abbr", "Year"}
)
CORE_RATE_COLUMNS: tuple[str, ...] = (
    "turnout_tot",
    "regist_tot",
    "regist_actv",
    "reg_tot",
    "reg_valid",
    "reg_updt",
    "reg_rej",
    "remov_tot",
    "mail_trans_tot",
    "mail_ret",
    "mail_rej_tot",
    "prov_tot",
    "prov_countfull",
    "prov_countpart",
    "prov_rej",
    "prov_oth",
)
_MISS_COLS = [
    "Year",
    "State_Abbr",
    "variable",
    "total_jurisdictions",
    "reported",
    "not_available",
    "not_applicable",
    "valid_skip",
    "not_asked",
    "negative_anomaly",
    "blank",
]
_ANOM_COLS = ["Year", "State_Abbr", "FIPSCode", "Jurisdiction_Name", "column", "raw_value"]
_LEDGER_COLS = ["Year", "State_Abbr", "FIPSCode", "Jurisdiction_Name", "variable", "sentinel_code"]


def _coerce_numeric_with_text_sentinels(series: pd.Series) -> pd.Series:
    """Convert numeric or mixed numeric/text-sentinel series to float64 with EAC codes intact."""
    if pd.api.types.is_numeric_dtype(series.dtype):
        return pd.to_numeric(series, errors="coerce")
    upper = series.astype("string").str.strip().str.upper()
    mapped = upper.replace({k: str(v) for k, v in TEXT_TO_SENTINEL_CODE.items()})
    return pd.to_numeric(mapped, errors="coerce")


def extract_sentinel_ledger(
    df: pd.DataFrame,
    columns: Sequence[str] = CORE_RATE_COLUMNS,
) -> pd.DataFrame:
    """Record sparse jurisdiction-level EAC sentinel codes (-66/-77/-88/-99) before nulling."""
    frames: list[pd.DataFrame] = []
    for col in columns:
        if col not in df.columns or col in ID_COLUMNS:
            continue
        arr = _coerce_numeric_with_text_sentinels(df[col]).to_numpy(
            dtype=np.float64, na_value=np.nan
        )
        mask = (~np.isnan(arr)) & np.isin(arr, list(KNOWN_NEGATIVE_SENTINELS))
        if not mask.any():
            continue
        idx = np.flatnonzero(mask)
        codes = np.where(arr[idx] == -99999, -99, arr[idx]).astype(np.int64)
        frames.append(
            pd.DataFrame(
                {
                    "Year": df["Year"].iloc[idx].to_numpy() if "Year" in df else None,
                    "State_Abbr": df["State_Abbr"].iloc[idx].to_numpy()
                    if "State_Abbr" in df
                    else None,
                    "FIPSCode": df["FIPSCode"].iloc[idx].to_numpy() if "FIPSCode" in df else None,
                    "Jurisdiction_Name": (
                        df["Jurisdiction_Name"].iloc[idx].to_numpy()
                        if "Jurisdiction_Name" in df
                        else None
                    ),
                    "variable": col,
                    "sentinel_code": codes,
                }
            )
        )
    if not frames:
        return pd.DataFrame(columns=_LEDGER_COLS)
    out = pd.concat(frames, ignore_index=True)
    for col in ("State_Abbr", "FIPSCode", "Jurisdiction_Name", "variable"):
        out[col] = out[col].astype(pd.ArrowDtype(pa.string()))
    for col in ("Year", "sentinel_code"):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(pd.ArrowDtype(pa.int64()))
    return out


def clean_sentinels_and_summarize(
    df: pd.DataFrame,
    *,
    summary_cols: Sequence[str] | None = None,
    numeric_hint_cols: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Null EAC numeric/string sentinels; return (cleaned_df, missingness_df, anomalies_df)."""
    cleaned = df.copy()
    hint_set = set(numeric_hint_cols or ())
    numeric_cols = [
        c
        for c in cleaned.columns
        if c not in ID_COLUMNS
        and not pd.api.types.is_bool_dtype(cleaned[c].dtype)
        and (pd.api.types.is_numeric_dtype(cleaned[c].dtype) or c in hint_set)
    ]
    numeric_set = set(numeric_cols)
    string_cols = [
        c
        for c in cleaned.columns
        if c not in ID_COLUMNS
        and c not in numeric_set
        and (pd.api.types.is_string_dtype(cleaned[c].dtype) or cleaned[c].dtype == "object")
    ]
    summary_set = (
        {c for c in summary_cols if c in numeric_set} if summary_cols is not None else numeric_set
    )

    has_groups = {"Year", "State_Abbr"}.issubset(cleaned.columns)
    if has_groups:
        gidx = pd.MultiIndex.from_arrays(
            [cleaned["Year"].to_numpy(), cleaned["State_Abbr"].astype(str).to_numpy()]
        )
        uniq, gcodes = np.unique(gidx.to_numpy(), return_inverse=True)
        n_groups = len(uniq)
        g_years = [g[0] for g in uniq]
        g_states = [g[1] for g in uniq]
        g_totals = np.bincount(gcodes, minlength=n_groups)
    else:
        gcodes, n_groups, g_years, g_states, g_totals = (
            None,
            0,
            [],
            [],
            np.array([], dtype=np.int64),
        )

    summary_frames: list[pd.DataFrame] = []
    anomalies: list[dict[str, object]] = []

    for col in numeric_cols:
        was_numeric = pd.api.types.is_numeric_dtype(cleaned[col].dtype)
        num_series = _coerce_numeric_with_text_sentinels(cleaned[col])
        arr = num_series.to_numpy(dtype=np.float64, na_value=np.nan)
        is_na = np.isnan(arr)
        is_neg = (~is_na) & (arr < 0)

        if col in summary_set and has_groups and n_groups > 0:
            is_66 = (~is_na) & (arr == -66)
            is_77 = (~is_na) & (arr == -77)
            is_88 = (~is_na) & (arr == -88)
            is_99 = (~is_na) & ((arr == -99) | (arr == -99999))
            summary_frames.append(
                pd.DataFrame(
                    {
                        "Year": g_years,
                        "State_Abbr": g_states,
                        "variable": col,
                        "total_jurisdictions": g_totals,
                        "reported": np.bincount(gcodes[(~is_na) & (arr >= 0)], minlength=n_groups),
                        "not_available": np.bincount(gcodes[is_99], minlength=n_groups),
                        "not_applicable": np.bincount(gcodes[is_88], minlength=n_groups),
                        "valid_skip": np.bincount(gcodes[is_77], minlength=n_groups),
                        "not_asked": np.bincount(gcodes[is_66], minlength=n_groups),
                        "negative_anomaly": np.bincount(
                            gcodes[is_neg & ~(is_66 | is_77 | is_88 | is_99)], minlength=n_groups
                        ),
                        "blank": np.bincount(gcodes[is_na], minlength=n_groups),
                    }
                )
            )

        if is_neg.any():
            for idx in np.flatnonzero(is_neg & ~np.isin(arr, list(KNOWN_NEGATIVE_SENTINELS))):
                anomalies.append(
                    {
                        "Year": cleaned["Year"].iloc[idx] if "Year" in cleaned else None,
                        "State_Abbr": cleaned["State_Abbr"].iloc[idx]
                        if "State_Abbr" in cleaned
                        else None,
                        "FIPSCode": cleaned["FIPSCode"].iloc[idx]
                        if "FIPSCode" in cleaned
                        else None,
                        "Jurisdiction_Name": (
                            cleaned["Jurisdiction_Name"].iloc[idx]
                            if "Jurisdiction_Name" in cleaned
                            else None
                        ),
                        "column": col,
                        "raw_value": float(arr[idx]),
                    }
                )
        if was_numeric:
            if is_neg.any():
                cleaned[col] = cleaned[col].mask(pd.Series(is_neg, index=cleaned.index))
        else:
            valid = num_series.mask(pd.Series(is_neg, index=cleaned.index))
            non_na = valid.dropna()
            is_int = non_na.empty or np.all(np.isclose(non_na, np.round(non_na)))
            cleaned[col] = valid.astype(
                pd.ArrowDtype(pa.int64()) if is_int else pd.ArrowDtype(pa.float64())
            )

    for col in string_cols:
        s = cleaned[col].astype(pd.ArrowDtype(pa.string()))
        # Use Python matching on unique non-null values to avoid Arrow regex quirks and stay fast.
        non_null = s.dropna()
        if not non_null.empty:
            bad_vals = [
                v
                for v in non_null.unique().tolist()
                if PURE_STRING_SENTINEL_RE.match(str(v).strip())
            ]
            if bad_vals:
                s = s.mask(s.isin(bad_vals).fillna(False))
        cleaned[col] = s

    missingness_df = (
        pd.concat(summary_frames, ignore_index=True)
        if summary_frames
        else pd.DataFrame(columns=_MISS_COLS)
    )
    if not missingness_df.empty:
        for col in ("State_Abbr", "variable"):
            missingness_df[col] = missingness_df[col].astype(pd.ArrowDtype(pa.string()))
        for col in [c for c in _MISS_COLS if c not in ("State_Abbr", "variable")]:
            missingness_df[col] = missingness_df[col].astype(pd.ArrowDtype(pa.int64()))

    anomalies_df = pd.DataFrame(anomalies) if anomalies else pd.DataFrame(columns=_ANOM_COLS)
    return cleaned, missingness_df, anomalies_df
