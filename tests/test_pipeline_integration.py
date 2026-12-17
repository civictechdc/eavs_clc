"""Multi-year end-to-end test: raw .xlsx -> clean -> aggregate -> tableau -> usda_ers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from usda_ers.clean import merge_ERS_to_EAVS

from eavs.aggregate import aggregate_state_rates
from eavs.clean_timeseries import clean_timeseries, load_column_mapping
from eavs.export_tableau import export_tableau


def _write_mini_xlsx(path: Path) -> Path:
    cols = [c["raw_name"] for c in load_column_mapping("timeseries", "2.0")] + [
        "mail_rej_oth1_str",
        "reg_com",
    ]
    base: dict[str, object] = {c: 0 for c in cols} | {"mail_rej_oth1_str": None, "reg_com": None}
    rows = [
        # 2024 AL: 9-digit numeric Excel FIPS (leading zero stripped), normal reporting + AVR.
        base
        | {
            "FIPSCode": 100100000,
            "Jurisdiction_Name": "AUTAUGA",
            "State_Full": "ALABAMA",
            "State_Abbr": "AL",
            "Year": 2024,
            "turnout_tot": 28_000,
            "regist_tot": 40_000,
            "regist_actv": 38_000,
            "reg_tot": 25_000,
            "reg_valid": 14_930,
            "reg_updt": 10_000,
            "reg_rej": 70,
            "regtot_automatic": 5_000,
            "mail_ret": 2_000,
            "mail_rej_tot": 20,
            "prov_tot": 100,
            "prov_countfull": 85,
            "prov_rej": 15,
            "remov_tot": 3_000,
            "remov_moved": 1_500,
            "remov_oth1": 200,
        },
        # 2022 AL: reg_updt & remov_duplicate are -66 (Item Not Covered); tests multi-year pooling.
        base
        | {
            "FIPSCode": 100100000,
            "Jurisdiction_Name": "AUTAUGA",
            "State_Full": "ALABAMA",
            "State_Abbr": "AL",
            "Year": 2022,
            "turnout_tot": 20_000,
            "regist_tot": 39_000,
            "regist_actv": 37_000,
            "reg_tot": 10_000,
            "reg_valid": 4_900,
            "reg_updt": -66,
            "reg_rej": 100,
            "mail_ret": 1_000,
            "mail_rej_tot": 10,
            "prov_tot": 50,
            "prov_countfull": 40,
            "prov_rej": 10,
            "remov_tot": 2_000,
            "remov_duplicate": -66,
        },
        # 2024 IL: Danville City PLACE FIPS -> Vermilion 17183 (NOT Wabash 17185); Chicago -> 17031.
        base
        | {
            "FIPSCode": "1718563000",
            "Jurisdiction_Name": "DANVILLE CITY",
            "State_Full": "ILLINOIS",
            "State_Abbr": "IL",
            "Year": 2024,
            "turnout_tot": 10_000,
            "regist_tot": 15_000,
            "regist_actv": 14_000,
            "reg_tot": 2_000,
            "reg_valid": 1_000,
            "reg_updt": 950,
            "reg_rej": 50,
        },
        base
        | {
            "FIPSCode": "1714000000",
            "Jurisdiction_Name": "CHICAGO CITY",
            "State_Full": "ILLINOIS",
            "State_Abbr": "IL",
            "Year": 2024,
            "turnout_tot": 800_000,
            "regist_tot": 1_200_000,
            "regist_actv": 1_100_000,
            "reg_tot": 200_000,
            "reg_valid": 100_000,
            "reg_updt": 98_000,
            "reg_rej": 2_000,
        },
        # 2024 CT: legacy 10-digit town FIPS maps to 2022+ Planning Region 09120 for ERS join.
        base
        | {
            "FIPSCode": "0900108070",
            "Jurisdiction_Name": "BRIDGEPORT TOWN",
            "State_Full": "CONNECTICUT",
            "State_Abbr": "CT",
            "Year": 2024,
            "turnout_tot": 35_000,
            "regist_tot": 60_000,
            "regist_actv": 55_000,
            "reg_tot": 10_000,
            "reg_valid": 5_000,
            "reg_updt": 5_000,
            "reg_rej": -99,
            "prov_oth": -77,
        },
        # 2024 WI: 5-digit MCD -> county_fips NA (must NOT join ERS).
        base
        | {
            "FIPSCode": "00100",
            "Jurisdiction_Name": "ABBOTSFORD",
            "State_Full": "WISCONSIN",
            "State_Abbr": "WI",
            "Year": 2024,
            "turnout_tot": 800,
            "regist_tot": 1_000,
            "regist_actv": 950,
            "reg_tot": 200,
            "reg_rej": -99,
            "mail_rej_oth1_str": "DNA (DATA NOT AVAILABLE)",
            "reg_com": "-88. -88",
        },
        # 2024 UT: Sevier reports reg_rej=39, Salt Lake is -99 -> suppressed in state_rates
        # AND pairwise-matched (39/6500, Meets_Coverage_Threshold=False) in Tableau!
        base
        | {
            "FIPSCode": "4904100000",
            "Jurisdiction_Name": "SEVIER",
            "State_Full": "UTAH",
            "State_Abbr": "UT",
            "Year": 2024,
            "turnout_tot": 10_000,
            "regist_tot": 14_000,
            "regist_actv": 13_000,
            "reg_tot": 6_500,
            "reg_valid": 6_000,
            "reg_updt": -99,
            "reg_rej": 39,
            "remov_tot": 500,
        },
        base
        | {
            "FIPSCode": "4903500000",
            "Jurisdiction_Name": "SALT LAKE",
            "State_Full": "UTAH",
            "State_Abbr": "UT",
            "Year": 2024,
            "turnout_tot": 500_000,
            "regist_tot": 700_000,
            "regist_actv": 650_000,
            "reg_tot": 310_000,
            "reg_valid": 100_000,
            "reg_updt": -99,
            "reg_rej": -99,
            "remov_tot": -99,
        },
        # 2024 AR: mixed -88 reconciled to 0 via exact Section A3 identity.
        base
        | {
            "FIPSCode": "0500100000",
            "Jurisdiction_Name": "ARKANSAS COUNTY",
            "State_Full": "ARKANSAS",
            "State_Abbr": "AR",
            "Year": 2024,
            "reg_tot": 1_000,
            "reg_valid": 490,
            "reg_updt": 500,
            "reg_rej": 10,
        },
        base
        | {
            "FIPSCode": "0500300000",
            "Jurisdiction_Name": "ASHLEY COUNTY",
            "State_Full": "ARKANSAS",
            "State_Abbr": "AR",
            "Year": 2024,
            "reg_tot": 4_000,
            "reg_valid": 2_000,
            "reg_updt": 2_000,
            "reg_rej": -88,
        },
        # 2022 CA: San Bernardino incomplete prov_denom guard + non-sentinel negative anomaly.
        base
        | {
            "FIPSCode": "0600100000",
            "Jurisdiction_Name": "ALAMEDA",
            "State_Full": "CALIFORNIA",
            "State_Abbr": "CA",
            "Year": 2022,
            "prov_tot": 9_000,
            "prov_countfull": 8_000,
            "prov_countpart": 100,
            "prov_rej": 900,
            "prov_oth": 0,
            "mail_rej_tot": -63584,
        },
        base
        | {
            "FIPSCode": "0607100000",
            "Jurisdiction_Name": "SAN BERNARDINO",
            "State_Full": "CALIFORNIA",
            "State_Abbr": "CA",
            "Year": 2022,
            "prov_tot": 1_000,
            "prov_countfull": -99,
            "prov_countpart": -99,
            "prov_rej": 100,
            "prov_oth": -99,
        },
        # 2024 ND (no voter registration -> CVAP turnout) + DC (_title_fix) + AS typo + null FIPS.
        base
        | {
            "FIPSCode": "3801700000",
            "Jurisdiction_Name": "CASS",
            "State_Full": "NORTH DAKOTA",
            "State_Abbr": "ND",
            "Year": 2024,
            "turnout_tot": 371_974,
            "regist_tot": -88,
            "regist_actv": -88,
            "reg_tot": -88,
            "reg_rej": -88,
        },
        base
        | {
            "FIPSCode": "1100100000",
            "Jurisdiction_Name": "DISTRICT OF COLUMBIA",
            "State_Full": "DISTRICT OF COLUMBIA",
            "State_Abbr": "DC",
            "Year": 2024,
            "turnout_tot": 325_000,
            "regist_tot": 450_000,
            "regist_actv": 420_000,
        },
        base
        | {
            "FIPSCode": None,
            "Jurisdiction_Name": "AMERICAN SAMOA",
            "State_Full": "AMERICAN SAOMOA",
            "State_Abbr": "AS",
            "Year": 2024,
            "turnout_tot": 10_000,
        },
    ]
    pd.DataFrame(rows)[cols].to_excel(path, index=False)
    return path


def test_full_pipeline_clean_aggregate_tableau_and_ers(tmp_path: Path) -> None:
    ts_path = tmp_path / "timeseries.parquet"
    cleaned = clean_timeseries(raw_path=_write_mini_xlsx(tmp_path / "raw.xlsx"), out_path=ts_path)
    assert len(cleaned) == 15
    assert (cleaned["FIPSCode"] == "0<NA>").fillna(False).sum() == 0
    assert (cleaned["reg_rej"] < 0).fillna(False).sum() == 0
    assert cleaned.query("State_Abbr=='AS'")["State_Full"].iloc[0] == "AMERICAN SAMOA"

    # Sidecar logs written and accurate.
    miss = pd.read_parquet(tmp_path / "timeseries_missingness.parquet")
    sentinels = pd.read_parquet(tmp_path / "timeseries_sentinels.parquet")
    anomalies = pd.read_parquet(tmp_path / "timeseries_negative_anomalies.parquet")
    assert {"reg_updt", "remov_duplicate", "regtot_automatic"}.issubset(set(miss["variable"]))
    assert len(anomalies) == 1 and anomalies["raw_value"].iloc[0] == -63584.0
    assert (
        int(sentinels.query("State_Abbr=='AR' and variable=='reg_rej'")["sentinel_code"].iloc[0])
        == -88
    )

    cvap = pd.DataFrame(
        {
            "state_join": [
                "Alabama",
                "Illinois",
                "Connecticut",
                "Wisconsin",
                "Utah",
                "Arkansas",
                "California",
                "North Dakota",
                "District of Columbia",
            ],
            "cvap_est": [
                3_800_000,
                9_300_000,
                2_600_000,
                4_400_000,
                2_200_000,
                2_200_000,
                26_000_000,
                589_500,
                530_000,
            ],
        }
    )
    rates = aggregate_state_rates(
        ts=cleaned, cvap=cvap, sentinels=sentinels, years=[2022, 2024]
    ).set_index(["State_Abbr", "Year"])

    # UT 2024 suppressed (-99); AR 2024 reconciled (-88); CA 2022 San Bernardino guarded.
    assert pd.isna(rates.loc[("UT", 2024), "reg_rejection_rate"])
    assert rates.loc[("UT", 2024), "reg_rejection_rate_not_available_share"] > 0.90
    assert rates.loc[("AR", 2024), "reg_rejection_rate"] == pytest.approx(10 / 5_000)
    assert rates.loc[("CA", 2022), "provisional_rejection_rate"] == pytest.approx(900 / 9_000)
    # Time-consistent Issue #30 rate works in 2022 & 2024; excl_updates is 2024-only.
    assert rates.loc[("AL", 2022), "reg_rejection_rate_new_applicants"] == pytest.approx(
        100 / 5_000
    )
    assert pd.isna(rates.loc[("AL", 2022), "reg_rejection_rate_excl_updates"])
    assert rates.loc[("AL", 2024), "reg_rejection_rate_excl_updates"] == pytest.approx(70 / 15_000)
    # ND gets CVAP turnout; DC matches CVAP via _title_fix.
    assert rates.loc[("ND", 2024), "turnout_rate_cvap"] == pytest.approx(371_974 / 589_500)
    assert rates.loc[("DC", 2024), "turnout_rate_cvap"] == pytest.approx(325_000 / 530_000)

    # Tableau export: pairwise-matched rates, no UT dilution, no 2022 leak, AVR present.
    out = export_tableau(timeseries_path=ts_path, out_dir=tmp_path / "tableau", years=[2022, 2024])
    tb_rates = pd.read_parquet(out["rates_parquet"])
    tb_break = pd.read_parquet(out["breakdowns_parquet"])
    assert (tb_rates["Numerator"].isna() == tb_rates["Denominator"].isna()).all()

    ut_app = tb_rates.query("State_Abbr=='UT' and Year==2024 and Metric=='Applicants'")
    assert ut_app["Numerator"].sum() / ut_app["Denominator"].sum() == pytest.approx(39 / 6_500)
    assert not ut_app["Meets_Coverage_Threshold"].any()

    ut_eac = tb_rates.query("State_Abbr=='UT' and Year==2024 and Metric=='Purged (EAC)'")
    ut_clc = tb_rates.query("State_Abbr=='UT' and Year==2024 and Metric=='Purged'")
    assert (ut_eac["Numerator"].sum() / ut_eac["Denominator"].sum()) > (
        ut_clc["Numerator"].sum() / ut_clc["Denominator"].sum()
    )

    al_excl_all = tb_rates.query("State_Abbr=='AL' and Metric=='Applicants (Excl Updates)'")
    assert al_excl_all["Numerator"].sum() / al_excl_all["Denominator"].sum() == pytest.approx(
        70 / 15_000
    )

    al_avr = tb_break.query(
        "State_Abbr=='AL' and Year==2024 and Metric=='Applicants' "
        "and Category=='Automatic Registration'"
    )["Value"].iloc[0]
    assert al_avr == pytest.approx(5_000)

    # ERS join: AL 9-digit FIPS, IL Danville->Vermilion & Chicago->Cook, CT->PR 09120, WI->NA.
    ers = pd.DataFrame(
        {
            "ers_fips_code": [1001.0, 17183.0, 17185.0, 17031.0, 9120.0],
            "jurisdiction_name": ["AUTAUGA", "VERMILION", "WABASH", "COOK", "BRIDGEPORT PR"],
            "state_abbr": ["AL", "IL", "IL", "IL", "CT"],
            "rural_urban_continuum_code_2023": [2, 4, 7, 1, 1],
        }
    )
    enr = merge_ERS_to_EAVS(ers, cleaned).query("Year == 2024").set_index("Jurisdiction_Name")
    assert enr.loc["AUTAUGA", "rural_urban_continuum_code_2023"] == 2
    assert enr.loc["DANVILLE CITY", "rural_urban_continuum_code_2023"] == 4
    assert enr.loc["CHICAGO CITY", "rural_urban_continuum_code_2023"] == 1
    assert enr.loc["BRIDGEPORT TOWN", "rural_urban_continuum_code_2023"] == 1
    assert pd.isna(enr.loc["ABBOTSFORD", "rural_urban_continuum_code_2023"])
