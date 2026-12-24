"""Regression tests: coverage-guarded rates, Issue #30, and removal reasons."""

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


def test_matched_rate_and_removal_reasons() -> None:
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
    assert pa["remov_moved"] == pytest.approx(45)
    assert pa["remov_death"] == pytest.approx(23)
    assert pa["remov_duplicate"] == pytest.approx(5)


def test_new_applicants_rate_and_removal_other() -> None:
    ts = pd.DataFrame(
        [
            _row("PENNSYLVANIA", "PA", 2022, reg_tot=1000, reg_valid=400, reg_rej=100),
            _row("UTAH", "UT", 2024, reg_tot=100, reg_valid=40, reg_rej=10, remov_oth1=7),
            _row("UTAH", "UT", 2024, reg_tot=900, reg_valid=400, reg_rej=90, remov_oth3=5),
            # Idaho: the county that reports holds 10% of reg_tot, so the rate is left blank.
            _row("IDAHO", "ID", 2024, reg_tot=100, reg_valid=40, reg_rej=10),
            _row("IDAHO", "ID", 2024, reg_tot=900, reg_valid=np.nan, reg_rej=90),
        ]
    )
    out = aggregate_state_rates(ts=ts, cvap=_CVAP, years=[2022, 2024]).set_index("State_Abbr")

    assert out.loc["PA", "reg_rejection_rate_new_applicants"] == pytest.approx(100 / 500)
    assert out.loc["UT", "reg_rejection_rate_new_applicants"] == pytest.approx(100 / 540)
    assert out.loc["UT", ["remov_oth1", "remov_oth2", "remov_oth3"]].sum() == pytest.approx(12)
    assert out.loc["ID", "reg_rejection_rate_new_applicants_coverage_share"] == pytest.approx(0.10)
    assert pd.isna(out.loc["ID", "reg_rejection_rate_new_applicants"])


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


def test_north_dakota_turnout_uses_cvap_and_active_registration_falls_back() -> None:
    ts = pd.DataFrame(
        [
            # North Dakota has no voter registration.
            _row(
                "NORTH DAKOTA",
                "ND",
                2024,
                turnout_tot=371_974,
                regist_tot=np.nan,
                regist_actv=np.nan,
            ),
            _row("ARKANSAS", "AR", 2024, turnout_tot=500, regist_tot=1_000, regist_actv=np.nan),
            _row("ARKANSAS", "AR", 2024, turnout_tot=2_000, regist_tot=4_000, regist_actv=np.nan),
        ]
    )
    out = aggregate_state_rates(ts=ts, cvap=_CVAP, years=[2024]).set_index("State_Abbr")
    nd, ar = out.loc["ND"], out.loc["AR"]

    assert pd.isna(nd["turnout_rate"])
    assert nd["turnout_rate_cvap"] == pytest.approx(371_974 / 589_500)

    assert ar["uses_regist_tot_fallback"]
    assert ar["turnout_rate_regist_actv"] == pytest.approx(2_500 / 5_000)
    assert ar["turnout_rate_regist_actv_coverage_share"] == pytest.approx(1.0)
    assert int(ar["turnout_rate_regist_actv_reporting_jurisdictions"]) == 2
