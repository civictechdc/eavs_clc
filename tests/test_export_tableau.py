"""Regression tests for PR #36: reproducible Tableau exporter."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from eavs.export_tableau import build_tableau_tables, export_tableau


def _make_ts() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "FIPSCode": "0100100000",
                "county_fips": "01001",
                "Jurisdiction_Name": "AUTAUGA COUNTY",
                "State_Full": "ALABAMA",
                "State_Abbr": "AL",
                "Year": 2024,
                "regist_tot": 40_000,
                "reg_tot": 25_747,
                "reg_valid": 15_000,
                "reg_updt": 10_000,
                "reg_rej": 70,
                "regtot_automatic": 5_000,
                "regtot_polls": 300,
                "mail_ret": 2_000,
                "mail_rej_tot": 25,
                "mail_rej_nosecrenvel": 4,
                "mail_rej_postmark": 2,
                "mail_rej_ineligible": 1,
                "mail_rej_oth1": 2,
                "mail_rej_oth2": 1,
                "mail_rej_oth3": None,
                "prov_tot": 100,
                "prov_countfull": 80,
                "prov_countpart": 5,
                "prov_rej": 15,
                "prov_oth": 0,
                "prov_rej_oth1": 6,
                "remov_tot": 3_000,
                "remov_moved": 1_200,
                "remov_oth1": 250,
            },
            {
                "FIPSCode": "0900104720",
                "county_fips": "09190",
                "Jurisdiction_Name": "BETHEL TOWN",
                "State_Full": "CONNECTICUT",
                "State_Abbr": "CT",
                "Year": 2022,
                "regist_tot": 14_000,
                "reg_tot": 2_000,
                "reg_valid": 900,
                "reg_updt": None,
                "reg_rej": 100,
                "regtot_automatic": None,
                "regtot_polls": None,
                "mail_ret": 1_000,
                "mail_rej_tot": 10,
                "mail_rej_nosecrenvel": None,
                "mail_rej_postmark": None,
                "mail_rej_ineligible": None,
                "mail_rej_oth1": None,
                "mail_rej_oth2": None,
                "mail_rej_oth3": None,
                "prov_tot": 20,
                "prov_countfull": 10,
                "prov_countpart": 0,
                "prov_rej": 5,
                "prov_oth": 0,
                "prov_rej_oth1": None,
                "remov_tot": 500,
                "remov_moved": 200,
                "remov_oth1": None,
            },
        ]
    )


def test_separates_totals_breakdowns_and_weighted_rates() -> None:
    tables = build_tableau_tables(_make_ts(), years=[2022, 2024])
    breakdowns, rates = tables["breakdowns"], tables["rates"]

    # Breakdown table never mixes 'Total' rows with sub-reasons.
    assert "Total" not in set(breakdowns["Category"].dropna())

    # Mail Rejected 'Other' sums oth1+oth2+oth3 (min_count=1 -> NA when all NA).
    al_other = breakdowns.query(
        "FIPSCode=='0100100000' and Metric=='Mail Rejected' and Category=='Other'"
    )["Value"].iloc[0]
    ct_other = breakdowns.query(
        "FIPSCode=='0900104720' and Metric=='Mail Rejected' and Category=='Other'"
    )["Value"].iloc[0]
    assert al_other == pytest.approx(3.0)
    assert pd.isna(ct_other)

    # Both EAC (removed/registered) and CLC (removed/(registered+removed)) purge denominators exist.
    al_eac = rates.query("FIPSCode=='0100100000' and Metric=='Purged (EAC)'").iloc[0]
    al_clc = rates.query("FIPSCode=='0100100000' and Metric=='Purged'").iloc[0]
    assert al_eac["Denominator"] == pytest.approx(40_000)
    assert al_clc["Denominator"] == pytest.approx(43_000)


def test_export_tableau_preserves_leading_zero_fips(tmp_path: Path) -> None:
    ts_path = tmp_path / "timeseries.parquet"
    _make_ts().to_parquet(ts_path, index=False)

    paths = export_tableau(timeseries_path=ts_path, out_dir=tmp_path / "out", years=[2022, 2024])
    rates_pq = pd.read_parquet(paths["rates_parquet"])
    rates_csv = pd.read_csv(paths["rates_csv"], dtype={"FIPSCode": str, "county_fips": str})
    assert set(rates_pq["FIPSCode"]) == {"0100100000", "0900104720"}
    assert set(rates_csv["FIPSCode"]) == {"0100100000", "0900104720"}
    assert rates_pq["Year"].isna().sum() == 0


def test_pairwise_matched_rates_prevent_utah_rollup_purge_inversion_and_pooled_leakage() -> None:
    ts = pd.DataFrame(
        [
            # UT 2024: Sevier reports reg_rej only, Washington reports reg_updt only,
            # Salt Lake reports neither -> zero cross-county division, no purge inversion.
            {
                "FIPSCode": "4904100000",
                "county_fips": "49041",
                "Jurisdiction_Name": "SEVIER",
                "State_Full": "UTAH",
                "State_Abbr": "UT",
                "Year": 2024,
                "regist_tot": 14_000,
                "reg_tot": 6_500,
                "reg_valid": 6_000,
                "reg_updt": None,
                "reg_rej": 39,
                "mail_ret": 9_000,
                "mail_rej_tot": 90,
                "prov_tot": 100,
                "prov_countfull": 80,
                "prov_countpart": 0,
                "prov_rej": 20,
                "prov_oth": 0,
                "remov_tot": 500,
            },
            {
                "FIPSCode": "4905300000",
                "county_fips": "49053",
                "Jurisdiction_Name": "WASHINGTON",
                "State_Full": "UTAH",
                "State_Abbr": "UT",
                "Year": 2024,
                "regist_tot": 120_000,
                "reg_tot": 60_000,
                "reg_valid": 15_000,
                "reg_updt": 45_000,
                "reg_rej": None,
                "mail_ret": 90_000,
                "mail_rej_tot": 900,
                "prov_tot": 500,
                "prov_countfull": None,
                "prov_countpart": None,
                "prov_rej": 50,
                "prov_oth": None,
                "remov_tot": None,
            },
            {
                "FIPSCode": "4903500000",
                "county_fips": "49035",
                "Jurisdiction_Name": "SALT LAKE",
                "State_Full": "UTAH",
                "State_Abbr": "UT",
                "Year": 2024,
                "regist_tot": 700_000,
                "reg_tot": 310_000,
                "reg_valid": 100_000,
                "reg_updt": None,
                "reg_rej": None,
                "mail_ret": 480_000,
                "mail_rej_tot": 4_800,
                "prov_tot": 1_000,
                "prov_countfull": 900,
                "prov_countpart": 0,
                "prov_rej": 100,
                "prov_oth": 0,
                "remov_tot": None,
            },
            # PA 2022: reg_updt is NA (-66); must not leak 2022 numerators into pooled excl_updates.
            {
                "FIPSCode": "4200300000",
                "county_fips": "42003",
                "Jurisdiction_Name": "ALLEGHENY",
                "State_Full": "PENNSYLVANIA",
                "State_Abbr": "PA",
                "Year": 2022,
                "regist_tot": 900_000,
                "reg_tot": 1_000,
                "reg_valid": 400,
                "reg_updt": None,
                "reg_rej": 100,
                "mail_ret": 10_000,
                "mail_rej_tot": 100,
                "prov_tot": 200,
                "prov_countfull": 150,
                "prov_countpart": 0,
                "prov_rej": 50,
                "prov_oth": 0,
                "remov_tot": 10_000,
            },
            # PA 2024: reg_tot=1000, reg_updt=500, reg_rej=50 -> 50/500 = 10%
            {
                "FIPSCode": "4200300000",
                "county_fips": "42003",
                "Jurisdiction_Name": "ALLEGHENY",
                "State_Full": "PENNSYLVANIA",
                "State_Abbr": "PA",
                "Year": 2024,
                "regist_tot": 900_000,
                "reg_tot": 1_000,
                "reg_valid": 450,
                "reg_updt": 500,
                "reg_rej": 50,
                "mail_ret": 10_000,
                "mail_rej_tot": 100,
                "prov_tot": 200,
                "prov_countfull": 160,
                "prov_countpart": 0,
                "prov_rej": 40,
                "prov_oth": 0,
                "remov_tot": 10_000,
            },
        ]
    )
    rates = build_tableau_tables(ts, years=[2022, 2024])["rates"]

    # Hard invariant: Numerator and Denominator are always pairwise-masked together.
    assert (rates["Numerator"].isna() == rates["Denominator"].isna()).all()

    # UT 2024 Applicants: matched sum = 39 / 6500 (not 39 / 376500), flagged below 80% coverage.
    ut_app = rates.query("State_Abbr=='UT' and Metric=='Applicants'")
    assert ut_app["Numerator"].sum() / ut_app["Denominator"].sum() == pytest.approx(39 / 6_500)
    assert not ut_app["Meets_Coverage_Threshold"].any()

    # UT 2024 Applicants (Excl Updates): zero counties reported both -> no cross-county division.
    ut_excl = rates.query("State_Abbr=='UT' and Metric=='Applicants (Excl Updates)'")
    assert ut_excl["Numerator"].isna().all() and ut_excl["Denominator"].isna().all()

    # UT 2024 Purge: Purged (EAC) = 500/14000 > Purged (CLC) = 500/14500 (never inverted).
    ut_eac = rates.query("State_Abbr=='UT' and Metric=='Purged (EAC)'")
    ut_clc = rates.query("State_Abbr=='UT' and Metric=='Purged'")
    eac_r = ut_eac["Numerator"].sum() / ut_eac["Denominator"].sum()
    clc_r = ut_clc["Numerator"].sum() / ut_clc["Denominator"].sum()
    assert eac_r == pytest.approx(500 / 14_000)
    assert clc_r == pytest.approx(500 / 14_500)
    assert eac_r > clc_r

    # Pooled 2022+2024 PA Applicants (Excl Updates) equals exact 2024 50/500 = 10%.
    pa_excl = rates.query("State_Abbr=='PA' and Metric=='Applicants (Excl Updates)'")
    assert pa_excl["Numerator"].sum() / pa_excl["Denominator"].sum() == pytest.approx(50 / 500)

    # Time-consistent Applicants (New + Rejected) works across 2022 and 2024.
    pa22_new = rates.query(
        "State_Abbr=='PA' and Year==2022 and Metric=='Applicants (New + Rejected)'"
    )
    assert pa22_new["Numerator"].sum() / pa22_new["Denominator"].sum() == pytest.approx(100 / 500)

    # Provisional Rejected uses EAC Appendix D + incomplete guard (Washington UT excluded).
    ut_prov = rates.query("State_Abbr=='UT' and Metric=='Provisional Rejected'")
    assert ut_prov["Numerator"].sum() / ut_prov["Denominator"].sum() == pytest.approx(120 / 1_100)


def test_breakdowns_include_2022_and_2024_categories() -> None:
    breakdowns = build_tableau_tables(_make_ts(), years=[2022, 2024])["breakdowns"]
    al24 = breakdowns.query("FIPSCode=='0100100000' and Year==2024")
    lookup = {(r.Metric, r.Category): r.Value for r in al24.itertuples()}
    assert lookup[("Applicants", "Automatic Registration")] == pytest.approx(5_000)
    assert lookup[("Applicants", "Polling Places")] == pytest.approx(300)
    assert lookup[("Mail Rejected", "No Secrecy Envelope")] == pytest.approx(4)
    assert lookup[("Mail Rejected", "Missing/Illegible Postmark")] == pytest.approx(2)
    assert lookup[("Mail Rejected", "Voter Ineligible")] == pytest.approx(1)
    assert lookup[("Provisional Rejected", "Other")] == pytest.approx(6)
    assert lookup[("Purged", "Other")] == pytest.approx(250)
