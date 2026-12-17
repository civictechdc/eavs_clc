"""Regression tests for PR #33: FIPS preservation, county_fips, Arrow dtypes, ERS join."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from usda_ers.clean import merge_ERS_to_EAVS

from eavs.clean_timeseries import clean_timeseries, load_column_mapping
from eavs.fips import derive_county_fips, normalize_fips_series


def _write_raw_csv(path: Path, rows: list[dict[str, object]]) -> Path:
    cols = [c["raw_name"] for c in load_column_mapping("timeseries", "2.0")]
    pd.DataFrame([{**{c: 0 for c in cols}, **r} for r in rows])[cols].to_csv(path, index=False)
    return path


def test_preserves_jurisdiction_fips_derives_county_fips_and_avoids_zero_na(tmp_path: Path) -> None:
    raw = _write_raw_csv(
        tmp_path / "raw.csv",
        [
            {
                "FIPSCode": "2300300800",
                "Jurisdiction_Name": "ALLAGASH",
                "State_Full": "MAINE",
                "State_Abbr": "ME",
                "Year": 2024,
            },
            {
                "FIPSCode": "2300301220",
                "Jurisdiction_Name": "AMITY",
                "State_Full": "MAINE",
                "State_Abbr": "ME",
                "Year": 2024,
            },
            {
                "FIPSCode": "100100000",
                "Jurisdiction_Name": "AUTAUGA",
                "State_Full": "ALABAMA",
                "State_Abbr": "AL",
                "Year": 2024,
            },
            {
                "FIPSCode": "00100",
                "Jurisdiction_Name": "ABBOTSFORD",
                "State_Full": "WISCONSIN",
                "State_Abbr": "WI",
                "Year": 2024,
            },
            {
                "FIPSCode": "23",
                "Jurisdiction_Name": "UOCAVA-ME",
                "State_Full": "MAINE",
                "State_Abbr": "ME",
                "Year": 2024,
            },
            {
                "FIPSCode": None,
                "Jurisdiction_Name": "PUERTO RICO",
                "State_Full": "PUERTO RICO",
                "State_Abbr": "PR",
                "Year": 2020,
            },
        ],
    )
    df = clean_timeseries(raw_path=raw, out_path=tmp_path / "out.parquet")
    by_name = df.set_index("Jurisdiction_Name")

    assert by_name.loc["ALLAGASH", "FIPSCode"] == "2300300800"
    assert by_name.loc["AMITY", "FIPSCode"] == "2300301220"
    assert by_name.loc["ALLAGASH", "county_fips"] == "23003"
    assert by_name.loc["AMITY", "county_fips"] == "23003"
    assert by_name.loc["AUTAUGA", "FIPSCode"] == "0100100000"
    assert by_name.loc["AUTAUGA", "county_fips"] == "01001"
    assert by_name.loc["ABBOTSFORD", "FIPSCode"] == "00100"
    assert pd.isna(by_name.loc["ABBOTSFORD", "county_fips"])
    assert by_name.loc["UOCAVA-ME", "FIPSCode"] == "23"
    assert pd.isna(by_name.loc["UOCAVA-ME", "county_fips"])
    assert pd.isna(by_name.loc["PUERTO RICO", "FIPSCode"])
    assert (df["FIPSCode"] == "0<NA>").fillna(False).sum() == 0


def test_normalizes_state_full_and_arrow_year_boolean_masks(tmp_path: Path) -> None:
    raw = _write_raw_csv(
        tmp_path / "raw.csv",
        [
            {
                "FIPSCode": "6000000000",
                "Jurisdiction_Name": "AS",
                "State_Full": "AMERICAN SAOMOA",
                "State_Abbr": "AS",
                "Year": 2020,
            },
            {
                "FIPSCode": "6000000000",
                "Jurisdiction_Name": "AS",
                "State_Full": "AMERICAN SAMOA",
                "State_Abbr": "AS",
                "Year": 2024,
            },
            {
                "FIPSCode": "7800000000",
                "Jurisdiction_Name": "VI",
                "State_Full": "VIRGIN ISLANDS",
                "State_Abbr": "VI",
                "Year": 2022,
            },
            {
                "FIPSCode": "7800000000",
                "Jurisdiction_Name": "VI",
                "State_Full": "U.S. VIRGIN ISLANDS",
                "State_Abbr": "VI",
                "Year": 2024,
            },
        ],
    )
    df = clean_timeseries(raw_path=raw, out_path=tmp_path / "out.parquet")
    assert (df.groupby("State_Abbr")["State_Full"].nunique() == 1).all()
    assert df["county_fips"].isna().all()
    assert int(((df["Year"] == 2024) & (df["State_Abbr"] == "AS")).sum()) == 1


def test_merge_ers_to_eavs_handles_counties_and_new_england_towns() -> None:
    eavs_df = pd.DataFrame(
        {
            "FIPSCode": ["0100100000", "2300300800", "2300301220", "00100"],
            "Jurisdiction_Name": ["AUTAUGA", "ALLAGASH", "AMITY", "ABBOTSFORD"],
            "State_Abbr": ["AL", "ME", "ME", "WI"],
            "Year": [2024, 2024, 2024, 2024],
        }
    )
    ers_df = pd.DataFrame(
        {
            "ers_fips_code": ["1001", "23003"],
            "jurisdiction_name": ["AUTAUGA", "AROOSTOOK"],
            "state_abbr": ["AL", "ME"],
            "rural_urban_continuum_code_2023": [2, 7],
        }
    )
    merged = merge_ERS_to_EAVS(ers_df, eavs_df).set_index("Jurisdiction_Name")
    assert merged.loc["AUTAUGA", "rural_urban_continuum_code_2023"] == 2
    assert merged.loc["ALLAGASH", "rural_urban_continuum_code_2023"] == 7
    assert merged.loc["AMITY", "rural_urban_continuum_code_2023"] == 7
    assert pd.isna(merged.loc["ABBOTSFORD", "rural_urban_continuum_code_2023"])


@pytest.mark.parametrize(
    ("raw_val", "expected"),
    [
        ("0100100000", "0100100000"),
        ("100100000.0", "0100100000"),
        ("100", "00100"),
        ("23", "23"),
        ("<NA>", None),
        (None, None),
    ],
)
def test_normalize_fips_series_edge_cases(raw_val: object, expected: str | None) -> None:
    out = normalize_fips_series(pd.Series([raw_val]))
    assert pd.isna(out.iloc[0]) if expected is None else out.iloc[0] == expected


def test_place_coded_municipal_boards_and_ct_planning_regions() -> None:
    eavs_df = pd.DataFrame(
        {
            "FIPSCode": [
                "1718563000",  # Danville City, IL (Vermilion 17183, NOT Wabash 17185)
                "1718500000",  # Wabash County, IL (17185)
                "1714000000",  # Chicago City, IL (Cook 17031)
                "2938000000",  # Kansas City Election Board, MO (Jackson 29095)
                "0900108070",  # Bridgeport, CT (Greater Bridgeport Planning Region 09120)
                "0900337070",  # Hartford, CT (Capitol Planning Region 09110)
                "2309999901",  # Synthetic Maine unorganized territory placeholder
            ],
            "Jurisdiction_Name": [
                "DANVILLE CITY",
                "WABASH COUNTY",
                "CHICAGO CITY",
                "KANSAS CITY CITY",
                "BRIDGEPORT TOWN",
                "HARTFORD TOWN",
                "ALBANY TWP",
            ],
            "State_Abbr": ["IL", "IL", "IL", "MO", "CT", "CT", "ME"],
            "Year": [2024] * 7,
        }
    )
    ers_df = pd.DataFrame(
        {
            "ers_fips_code": [17183.0, 17185.0, 17031.0, 29095.0, 9120.0, 9110.0],
            "jurisdiction_name": [
                "VERMILION",
                "WABASH",
                "COOK",
                "JACKSON",
                "BRIDGEPORT PR",
                "CAPITOL PR",
            ],
            "state_abbr": ["IL", "IL", "IL", "MO", "CT", "CT"],
            "rural_urban_continuum_code_2023": [4, 7, 1, 1, 1, 1],
        }
    )
    merged = merge_ERS_to_EAVS(ers_df, eavs_df).set_index("Jurisdiction_Name")
    assert merged.loc["DANVILLE CITY", "county_fips"] == "17183"
    assert merged.loc["DANVILLE CITY", "rural_urban_continuum_code_2023"] == 4
    assert merged.loc["WABASH COUNTY", "county_fips"] == "17185"
    assert merged.loc["WABASH COUNTY", "rural_urban_continuum_code_2023"] == 7
    assert merged.loc["CHICAGO CITY", "county_fips"] == "17031"
    assert merged.loc["CHICAGO CITY", "rural_urban_continuum_code_2023"] == 1
    assert merged.loc["KANSAS CITY CITY", "county_fips"] == "29095"
    assert merged.loc["BRIDGEPORT TOWN", "county_fips"] == "09120"
    assert merged.loc["BRIDGEPORT TOWN", "rural_urban_continuum_code_2023"] == 1
    assert merged.loc["HARTFORD TOWN", "county_fips"] == "09110"
    assert merged.loc["HARTFORD TOWN", "rural_urban_continuum_code_2023"] == 1
    assert pd.isna(merged.loc["ALBANY TWP", "county_fips"])


def test_derive_county_fips_requires_state_for_five_digit_codes() -> None:
    # Without state_abbr, a 5-digit code could be a WI MCD colliding with Clarke County, AL (01025).
    assert pd.isna(derive_county_fips(pd.Series(["01025"])).iloc[0])
    assert pd.isna(derive_county_fips(pd.Series(["01025"]), pd.Series(["WI"])).iloc[0])
    assert derive_county_fips(pd.Series(["01025"]), pd.Series(["AL"])).iloc[0] == "01025"
