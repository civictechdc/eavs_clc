"""Regression tests for PR #35: coverage-guarded rates, Issue #30, and removal reasons."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eavs.aggregate import SUM_COLS, aggregate_state_rates

_CVAP = pd.DataFrame(
    {
        "state_join": [
            "Utah",
            "Pennsylvania",
            "Idaho",
            "California",
            "New Jersey",
            "Arkansas",
            "Oregon",
            "North Dakota",
            "South Dakota",
        ],
        "cvap_est": [
            2_200_000,
            9_900_000,
            1_400_000,
            26_000_000,
            6_500_000,
            2_200_000,
            3_200_000,
            589_500,
            680_000,
        ],
    }
)


def _row(state_full: str, state_abbr: str, year: int, **overrides: object) -> dict[str, object]:
    base: dict[str, object] = {c: 0 for c in SUM_COLS}
    base.update({"State_Full": state_full, "State_Abbr": state_abbr, "Year": year})
    base.update(overrides)
    return base


def test_partial_coverage_suppresses_utah_and_idaho_rates() -> None:
    ts = pd.DataFrame(
        [
            _row(
                "UTAH",
                "UT",
                2024,
                regist_tot=14_046,
                reg_tot=6_564,
                reg_rej=39,
                mail_ret=9_000,
                mail_rej_tot=90,
            ),
            _row(
                "UTAH",
                "UT",
                2024,
                regist_tot=709_030,
                reg_tot=313_899,
                reg_rej=np.nan,
                mail_ret=480_000,
                mail_rej_tot=4_800,
            ),
            _row("IDAHO", "ID", 2022, mail_ret=400, mail_rej_tot=1),
            _row("IDAHO", "ID", 2022, mail_ret=99_600, mail_rej_tot=np.nan),
        ]
    )
    out = aggregate_state_rates(ts=ts, cvap=_CVAP, years=[2022, 2024])
    ut = out.query("State_Abbr == 'UT' and Year == 2024").iloc[0]
    id_row = out.query("State_Abbr == 'ID' and Year == 2022").iloc[0]

    assert pd.isna(ut["reg_rejection_rate"])
    assert ut["reg_rejection_rate_coverage_share"] == pytest.approx(6_564 / (6_564 + 313_899))
    assert int(ut["reg_rejection_rate_reporting_jurisdictions"]) == 1
    assert ut["mail_rejection_rate"] == pytest.approx(4_890 / 489_000)

    assert pd.isna(id_row["mail_rejection_rate"])
    assert id_row["mail_rejection_rate_coverage_share"] == pytest.approx(400 / 100_000)


def test_matched_rate_issue30_excl_updates_and_removal_reasons() -> None:
    ts = pd.DataFrame(
        [
            _row(
                "PENNSYLVANIA",
                "PA",
                2024,
                reg_tot=900,
                reg_updt=450,
                reg_rej=90,
                remov_tot=90,
                remov_moved=40,
                remov_death=20,
                remov_convic=5,
                remov_novote=15,
                remov_incomp=1,
                remov_voterreq=4,
                remov_duplicate=5,
            ),
            _row(
                "PENNSYLVANIA",
                "PA",
                2024,
                reg_tot=100,
                reg_updt=50,
                reg_rej=np.nan,
                remov_tot=10,
                remov_moved=5,
                remov_death=3,
                remov_novote=2,
            ),
        ]
    )
    pa = aggregate_state_rates(ts=ts, cvap=_CVAP, years=[2024]).iloc[0]

    # Matched rate is 90/900 = 10%, not naive 90/1000 = 9%.
    assert pa["reg_rejection_rate"] == pytest.approx(0.10)
    assert pa["reg_rejection_rate_coverage_share"] == pytest.approx(0.90)
    # Issue #30 update-adjusted rate: 90 / (900 - 450) = 20%.
    assert pa["reg_rejection_rate_excl_updates"] == pytest.approx(0.20)
    assert pa["remov_moved"] == pytest.approx(45)
    assert pa["remov_death"] == pytest.approx(23)
    assert pa["remov_duplicate"] == pytest.approx(5)


def test_noncircular_coverage_new_applicants_and_removal_other() -> None:
    ts = pd.DataFrame(
        [
            # 2022: reg_updt is NA (-66), so excl_updates is NA but new_applicants still works.
            _row(
                "PENNSYLVANIA",
                "PA",
                2022,
                reg_tot=1000,
                reg_valid=400,
                reg_updt=np.nan,
                reg_rej=100,
            ),
            # 2024: only 1 small county has reg_updt; coverage must NOT be circular 100%.
            _row(
                "UTAH",
                "UT",
                2024,
                reg_tot=100,
                reg_valid=40,
                reg_updt=50,
                reg_rej=10,
                remov_oth1=7,
                remov_oth2=3,
            ),
            _row(
                "UTAH",
                "UT",
                2024,
                reg_tot=900,
                reg_valid=400,
                reg_updt=np.nan,
                reg_rej=90,
                remov_oth3=5,
            ),
        ]
    )
    out = aggregate_state_rates(ts=ts, cvap=_CVAP, years=[2022, 2024])
    pa22 = out.query("State_Abbr == 'PA' and Year == 2022").iloc[0]
    ut24 = out.query("State_Abbr == 'UT' and Year == 2024").iloc[0]

    assert pd.isna(pa22["reg_rejection_rate_excl_updates"])
    assert pa22["reg_rejection_rate_new_applicants"] == pytest.approx(100 / 500)

    # True reg_tot coverage for UT excl_updates is 100/1000 = 10%, so it MUST be suppressed.
    assert ut24["reg_rejection_rate_excl_updates_coverage_share"] == pytest.approx(0.10)
    assert pd.isna(ut24["reg_rejection_rate_excl_updates"])
    # Time-consistent new_applicants has 100% reg_tot coverage: (10+90) / (10+40+90+400) = 100/540.
    assert ut24["reg_rejection_rate_new_applicants"] == pytest.approx(100 / 540)
    assert ut24["remov_oth1"] + ut24["remov_oth2"] + ut24["remov_oth3"] == pytest.approx(15)


def test_provisional_denom_guards_incomplete_dispositions_and_preserves_nj_style() -> None:
    ts = pd.DataFrame(
        [
            # Good county in CA
            _row(
                "CALIFORNIA",
                "CA",
                2022,
                prov_tot=9_000,
                prov_countfull=8_000,
                prov_countpart=100,
                prov_rej=900,
                prov_oth=0,
            ),
            # San Bernardino pattern: prov_countfull/part/oth all NA while prov_tot > prov_rej.
            _row(
                "CALIFORNIA",
                "CA",
                2022,
                prov_tot=1_000,
                prov_countfull=np.nan,
                prov_countpart=np.nan,
                prov_rej=100,
                prov_oth=np.nan,
            ),
            # NJ 2020 / OR 2024 pattern: prov_countfull NA but non-rejected ballots are in prov_oth.
            _row(
                "NEW JERSEY",
                "NJ",
                2020,
                prov_tot=1_000,
                prov_countfull=np.nan,
                prov_countpart=np.nan,
                prov_rej=100,
                prov_oth=900,
            ),
            # SD 2022 with 100% matched coverage must NOT be arbitrarily nullified.
            _row(
                "SOUTH DAKOTA",
                "SD",
                2022,
                prov_tot=100,
                prov_countfull=30,
                prov_countpart=5,
                prov_rej=65,
                prov_oth=0,
            ),
        ]
    )
    out = aggregate_state_rates(ts=ts, cvap=_CVAP, years=[2020, 2022])
    ca22 = out.query("State_Abbr == 'CA' and Year == 2022").iloc[0]
    nj20 = out.query("State_Abbr == 'NJ' and Year == 2020").iloc[0]
    sd22 = out.query("State_Abbr == 'SD' and Year == 2022").iloc[0]

    # Incomplete San Bernardino row is excluded, giving 900/9000 = 10% at 90% coverage.
    assert ca22["provisional_rejection_rate"] == pytest.approx(0.10)
    assert ca22["provisional_rejection_rate_coverage_share"] == pytest.approx(0.90)
    assert nj20["provisional_rejection_rate"] == pytest.approx(0.10)
    assert sd22["provisional_rejection_rate"] == pytest.approx(0.65)


def test_sentinel_shares_ar_reconciliation_oregon_not_applicable_and_nd_cvap_turnout() -> None:
    ts = pd.DataFrame(
        [
            # AR 2024 mixed state: County 1 reports 10; County 2 has -88 reconciling A3 == 0.
            {
                **_row(
                    "ARKANSAS", "AR", 2024, reg_tot=1_000, reg_valid=490, reg_updt=500, reg_rej=10
                ),
                "FIPSCode": "0500100000",
                "Jurisdiction_Name": "C1",
            },
            {
                **_row(
                    "ARKANSAS",
                    "AR",
                    2024,
                    reg_tot=4_000,
                    reg_valid=2_000,
                    reg_updt=2_000,
                    reg_rej=-88,
                ),
                "FIPSCode": "0500300000",
                "Jurisdiction_Name": "C2",
            },
            # OR 2024 statewide -88: must stay NA (not 0.0%) with not_applicable_share == 1.0.
            {
                **_row(
                    "OREGON",
                    "OR",
                    2024,
                    reg_tot=5_000,
                    reg_valid=3_000,
                    reg_updt=2_000,
                    reg_rej=-88,
                ),
                "FIPSCode": "4105100000",
                "Jurisdiction_Name": "MULTNOMAH",
            },
            # UT 2024 -99 non-reporting state: suppressed with not_available_share == 0.90.
            {
                **_row("UTAH", "UT", 2024, reg_tot=100, reg_valid=90, reg_rej=10),
                "FIPSCode": "4904100000",
                "Jurisdiction_Name": "SEVIER",
            },
            {
                **_row("UTAH", "UT", 2024, reg_tot=900, reg_valid=900, reg_rej=-99),
                "FIPSCode": "4903500000",
                "Jurisdiction_Name": "SALT LAKE",
            },
            # ND 2024: no voter registration (-88), valid turnout_tot -> CVAP turnout populated.
            {
                **_row(
                    "NORTH DAKOTA", "ND", 2024, turnout_tot=371_974, regist_tot=-88, regist_actv=-88
                ),
                "FIPSCode": "3801700000",
                "Jurisdiction_Name": "CASS",
            },
        ]
    )
    out = aggregate_state_rates(ts=ts, cvap=_CVAP, years=[2024])
    ar = out.query("State_Abbr == 'AR'").iloc[0]
    or_row = out.query("State_Abbr == 'OR'").iloc[0]
    ut = out.query("State_Abbr == 'UT'").iloc[0]
    nd = out.query("State_Abbr == 'ND'").iloc[0]

    assert ar["reg_rejection_rate"] == pytest.approx(10 / 5_000)
    assert ar["reg_rejection_rate_coverage_share"] == pytest.approx(1.0)

    assert pd.isna(or_row["reg_rejection_rate"])
    assert or_row["reg_rejection_rate_not_applicable_share"] == pytest.approx(1.0)
    assert or_row["reg_rejection_rate_not_available_share"] == pytest.approx(0.0)

    assert pd.isna(ut["reg_rejection_rate"])
    assert ut["reg_rejection_rate_not_available_share"] == pytest.approx(0.90)
    assert ut["reg_rejection_rate_not_applicable_share"] == pytest.approx(0.0)

    assert pd.isna(nd["turnout_rate"])
    assert nd["turnout_rate_cvap"] == pytest.approx(371_974 / 589_500)


def test_cleaned_timeseries_with_sentinel_ledger_and_actv_fallback_metadata() -> None:
    # Cleaned timeseries has NaN (not -88/-99), with codes provided via sentinel ledger.
    ts = pd.DataFrame(
        [
            {
                **_row(
                    "ARKANSAS",
                    "AR",
                    2024,
                    turnout_tot=500,
                    regist_tot=1_000,
                    regist_actv=np.nan,
                    reg_tot=1_000,
                    reg_valid=490,
                    reg_updt=500,
                    reg_rej=10,
                ),
                "FIPSCode": "0500100000",
                "Jurisdiction_Name": "C1",
            },
            {
                **_row(
                    "ARKANSAS",
                    "AR",
                    2024,
                    turnout_tot=2_000,
                    regist_tot=4_000,
                    regist_actv=np.nan,
                    reg_tot=4_000,
                    reg_valid=2_000,
                    reg_updt=2_000,
                    reg_rej=np.nan,
                ),
                "FIPSCode": "0500300000",
                "Jurisdiction_Name": "C2",
            },
        ]
    )
    ledger = pd.DataFrame(
        [
            {
                "Year": 2024,
                "State_Abbr": "AR",
                "FIPSCode": "0500300000",
                "Jurisdiction_Name": "C2",
                "variable": "reg_rej",
                "sentinel_code": -88,
            }
        ]
    )
    ar = aggregate_state_rates(ts=ts, cvap=_CVAP, sentinels=ledger, years=[2024]).iloc[0]
    assert ar["reg_rejection_rate"] == pytest.approx(10 / 5_000)
    assert ar["uses_regist_tot_fallback"]
    assert ar["turnout_rate_regist_actv"] == pytest.approx(2_500 / 5_000)
    assert ar["turnout_rate_regist_actv_coverage_share"] == pytest.approx(1.0)
    assert int(ar["turnout_rate_regist_actv_reporting_jurisdictions"]) == 2
