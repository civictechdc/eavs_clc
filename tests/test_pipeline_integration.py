"""End-to-end test: raw .xlsx -> clean -> aggregate -> join USDA county codes."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from usda_ers.clean import merge_ERS_to_EAVS

from eavs.aggregate import aggregate_state_rates
from eavs.clean_timeseries import clean_timeseries, load_column_mapping


def _place(fips: str | None, name: str, state: str, abbr: str, year: int, **counts: int) -> dict:
    return {
        "FIPSCode": fips,
        "Jurisdiction_Name": name,
        "State_Full": state,
        "State_Abbr": abbr,
        "Year": year,
        **counts,
    }


def _write_xlsx(path: Path) -> Path:
    rows = [
        _place("0100100000", "AUTAUGA", "ALABAMA", "AL", 2022, reg_tot=10_000, reg_rej=100)
        | {"reg_valid": 4_900, "reg_updt": -66, "remov_duplicate": -66},
        _place("0100100000", "AUTAUGA", "ALABAMA", "AL", 2024, reg_tot=25_000, reg_rej=70)
        | {"reg_valid": 14_930, "reg_updt": 10_000},
        # Chicago's own code maps to Cook County, Bridgeport's to its planning region.
        _place("1714000000", "CHICAGO CITY", "ILLINOIS", "IL", 2024),
        _place("0900108070", "BRIDGEPORT TOWN", "CONNECTICUT", "CT", 2024),
        # Wisconsin's 5-digit codes are municipalities, so they match no county.
        _place("00100", "ABBOTSFORD", "WISCONSIN", "WI", 2024),
        # Salt Lake didn't report rejections, so Utah's rate is left blank.
        _place("4904100000", "SEVIER", "UTAH", "UT", 2024, reg_tot=6_500, reg_rej=39),
        _place("4903500000", "SALT LAKE", "UTAH", "UT", 2024, reg_tot=310_000, reg_rej=-99),
        _place(None, "AMERICAN SAMOA", "AMERICAN SAOMOA", "AS", 2024),
        _place("1100100000", "WASHINGTON", "DISTRICT OF COLUMBIA", "DC", 2024, turnout_tot=325_000),
    ]
    cols = [c["raw_name"] for c in load_column_mapping("timeseries", "2.0")]
    df = pd.DataFrame(rows).reindex(columns=cols)
    counts = df.columns.difference(["FIPSCode"])
    df[counts] = df[counts].fillna(0)
    df.to_excel(path, index=False)
    return path


def test_raw_workbook_to_state_rates_and_usda_join(tmp_path: Path) -> None:
    raw = _write_xlsx(tmp_path / "raw.xlsx")
    clean_timeseries(raw_path=raw, out_path=tmp_path / "timeseries.parquet")
    cleaned = pd.read_parquet(tmp_path / "timeseries.parquet")
    assert len(cleaned) == 9
    assert cleaned.query("State_Abbr == 'AS'")["State_Full"].iloc[0] == "AMERICAN SAMOA"

    cvap = pd.DataFrame({"state_join": ["District of Columbia"], "cvap_est": [530_000]})
    rates = aggregate_state_rates(ts=cleaned, cvap=cvap).set_index(["State_Abbr", "Year"])
    assert rates.loc[("AL", 2024), "reg_rejection_rate"] == pytest.approx(70 / 25_000)
    new_applicants = rates["reg_rejection_rate_new_applicants"]
    assert new_applicants[("AL", 2022)] == pytest.approx(100 / 5_000)
    assert new_applicants[("AL", 2024)] == pytest.approx(70 / 15_000)
    assert pd.isna(rates.loc[("UT", 2024), "reg_rejection_rate"])
    assert rates.loc[("DC", 2024), "turnout_rate_cvap"] == pytest.approx(325_000 / 530_000)

    ers = pd.DataFrame(
        {"ers_fips_code": ["01001", "17031", "09120", "00100"], "rural_urban_code": [2, 1, 3, 9]}
    )
    enriched = merge_ERS_to_EAVS(ers, cleaned).query("Year == 2024")
    codes = enriched.set_index("Jurisdiction_Name")["rural_urban_code"]
    assert codes[["AUTAUGA", "CHICAGO CITY", "BRIDGEPORT TOWN"]].tolist() == [2, 1, 3]
    assert pd.isna(codes["ABBOTSFORD"])
