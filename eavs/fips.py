"""FIPS normalization and State_Full consistency helpers for EAVS datasets."""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

import pandas as pd
import pyarrow as pa

STATE_FULL_FIXES: dict[str, str] = {
    "AMERICAN SAOMOA": "AMERICAN SAMOA",
    "VIRGIN ISLANDS": "U.S. VIRGIN ISLANDS",
}
_NULL_TOKENS = frozenset({"", "nan", "none", "<na>", "na", "null"})

# Independent municipal election boards encoded by EAC as SS + 5-digit Census PLACE + 000
# rather than SSCCC county FIPS (2024 EAVS Report, Ch. 5, p. 240 fn. 10).
# Kansas City Election Board (2938000000) reports the Jackson County portion of Kansas City.
PLACE_TO_COUNTY_FIPS: dict[str, str] = {
    "1706613000": "17113",  # Bloomington City, IL -> McLean County
    "1714000000": "17031",  # Chicago City, IL -> Cook County
    "1718563000": "17183",  # Danville City, IL -> Vermilion County (avoids Wabash 17185 collision)
    "1722255000": "17163",  # East St. Louis City, IL -> St. Clair County
    "1728326000": "17095",  # Galesburg City, IL -> Knox County
    "1765000000": "17201",  # Rockford City, IL -> Winnebago County
    "2938000000": "29095",  # Kansas City Election Board, MO -> Jackson County
}
# Synthetic EAC county prefix for 5 Maine unorganized territories (2309999901..2309999905).
_SYNTHETIC_COUNTY_PREFIXES = frozenset({"23099"})
_CT_CROSSWALK_PATH = Path(__file__).parent / "assets" / "ct_town_planning_region_fips.csv"


@lru_cache(maxsize=1)
def load_ct_planning_region_map() -> dict[str, str]:
    """Load official Census mapping from CT 10-digit legacy town FIPS to 5-digit Planning Region."""
    with _CT_CROSSWALK_PATH.open("r", encoding="utf-8", newline="") as f:
        return {row["legacy_cousub_fips"]: row["planning_region_fips"] for row in csv.DictReader(f)}


def normalize_fips_series(series: pd.Series) -> pd.Series:
    """Keep valid 2-, 5-, and 10-digit EAVS FIPS codes as nullable Arrow strings."""
    out: list[str | None] = []
    for raw in series.tolist():
        if raw is None or pd.isna(raw):
            out.append(None)
            continue
        text = str(raw).strip()
        if text.lower() in _NULL_TOKENS:
            out.append(None)
            continue
        if text.endswith(".0") and text[:-2].isdigit():
            text = text[:-2]
        if text.isdigit():
            if len(text) == 9:
                text = text.zfill(10)
            elif len(text) in (3, 4):
                text = text.zfill(5)
        out.append(text)
    return pd.Series(out, index=series.index, dtype=pd.ArrowDtype(pa.string()))


def derive_county_fips(
    fips_series: pd.Series,
    state_abbr: pd.Series | None = None,
) -> pd.Series:
    """Derive 5-digit county-equivalent FIPS (SSCCC) for county/ERS joins.

    Maps EAC PLACE-coded municipal boards to their counties, maps Connecticut's
    169 legacy town FIPS codes to 2022+ Census Planning Regions (09110–09190) for
    compatibility with USDA ERS 2023 RUCC / 2024 UIC, and returns NA for all WI
    MCDs, 5-digit codes lacking state context, synthetic placeholders, and
    statewide pools.
    """
    norm = normalize_fips_series(fips_series)
    states = state_abbr.tolist() if state_abbr is not None else [None] * len(norm)
    ct_map = load_ct_planning_region_map()
    out: list[str | None] = []
    for code, st in zip(norm.tolist(), states, strict=True):
        if code is None or pd.isna(code) or not code.isdigit():
            out.append(None)
        elif len(code) == 10:
            if code in PLACE_TO_COUNTY_FIPS:
                out.append(PLACE_TO_COUNTY_FIPS[code])
            elif code in ct_map:
                out.append(ct_map[code])
            elif code[2:5] == "000" or code[:5] in _SYNTHETIC_COUNTY_PREFIXES:
                out.append(None)
            else:
                out.append(code[:5])
        elif len(code) == 5:
            st_up = str(st).strip().upper() if st is not None and not pd.isna(st) else None
            # 5-digit EAVS codes are ambiguous without state_abbr because WI uses 5-digit MCDs.
            out.append(None if st_up is None or st_up == "WI" or code[2:5] == "000" else code)
        else:
            out.append(None)
    return pd.Series(out, index=fips_series.index, dtype=pd.ArrowDtype(pa.string()))


def normalize_state_full(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize State_Full spellings and assert one name per State_Abbr."""
    if "State_Full" not in df.columns:
        return df
    df["State_Full"] = df["State_Full"].replace(STATE_FULL_FIXES).astype(pd.ArrowDtype(pa.string()))
    if "State_Abbr" in df.columns:
        bad = df.groupby("State_Abbr", dropna=True)["State_Full"].nunique()
        bad = bad[bad > 1]
        if not bad.empty:
            raise RuntimeError(f"Inconsistent State_Full for State_Abbr: {bad.to_dict()}")
    return df
