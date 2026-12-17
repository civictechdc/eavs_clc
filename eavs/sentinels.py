"""EAC missing-value sentinel cleaning (User Guide v2.1)."""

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
_ANOM_COLS = ["Year", "State_Abbr", "FIPSCode", "Jurisdiction_Name", "column", "raw_value"]


def _coerce_numeric_with_text_sentinels(series: pd.Series) -> pd.Series:
    """Convert numeric or mixed numeric/text-sentinel series to float64 with EAC codes intact."""
    if pd.api.types.is_numeric_dtype(series.dtype):
        return pd.to_numeric(series, errors="coerce")
    upper = series.astype("string").str.strip().str.upper()
    mapped = upper.replace({k: str(v) for k, v in TEXT_TO_SENTINEL_CODE.items()})
    return pd.to_numeric(mapped, errors="coerce")


def clean_sentinels(
    df: pd.DataFrame,
    *,
    numeric_hint_cols: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Null EAC numeric/string sentinels; return (cleaned_df, anomalies_df)."""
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
    anomalies: list[dict[str, object]] = []

    for col in numeric_cols:
        was_numeric = pd.api.types.is_numeric_dtype(cleaned[col].dtype)
        num_series = _coerce_numeric_with_text_sentinels(cleaned[col])
        arr = num_series.to_numpy(dtype=np.float64, na_value=np.nan)
        is_na = np.isnan(arr)
        is_neg = (~is_na) & (arr < 0)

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

    anomalies_df = pd.DataFrame(anomalies) if anomalies else pd.DataFrame(columns=_ANOM_COLS)
    return cleaned, anomalies_df
