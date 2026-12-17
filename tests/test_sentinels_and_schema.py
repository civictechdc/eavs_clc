"""Regression tests: missing-data codes, schema check, ZSTD Parquet."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pandera as pa
from pandera.io import from_yaml
import pyarrow.parquet as pq
import pytest

from eavs.clean_timeseries import clean_timeseries, load_column_mapping


def _write_raw_csv(path: Path, rows: list[dict[str, object]]) -> Path:
    cols = [c["raw_name"] for c in load_column_mapping("timeseries", "2.0")] + [
        "mail_rej_oth1_str",
        "reg_com",
    ]
    base = {c: 0 for c in cols} | {"mail_rej_oth1_str": None, "reg_com": None}
    pd.DataFrame([{**base, **r} for r in rows])[cols].to_csv(path, index=False)
    return path


def test_strips_sentinels_quarantines_anomalies_and_writes_zstd(
    tmp_path: Path,
) -> None:
    raw = _write_raw_csv(
        tmp_path / "raw.csv",
        [
            {
                "FIPSCode": "0605300000",
                "Jurisdiction_Name": "MONTEREY",
                "State_Full": "CALIFORNIA",
                "State_Abbr": "CA",
                "Year": 2004,
                "reg_rej": -99,
                "remov_convic": -88,
                "remov_novote": -77,
                "prov_oth": -66,
                "mail_rej_tot": -63584,
                "mail_rej_oth1_str": "-88",
                "reg_com": "ITEM NOT COVERED IN EAVS YEAR",
            },
            {
                "FIPSCode": "0600100000",
                "Jurisdiction_Name": "ALAMEDA",
                "State_Full": "CALIFORNIA",
                "State_Abbr": "CA",
                "Year": 2024,
                "reg_rej": 1200,
                "mail_rej_tot": 3500,
                "mail_rej_oth1_str": "SUPERSEDING BALLOT ACCEPTED",
                "reg_com": "Reported from EMS",
            },
        ],
    )
    out = tmp_path / "timeseries.parquet"
    df = clean_timeseries(raw_path=raw, out_path=out)

    assert df["Year"].tolist() == [2004, 2024]
    assert int(df["reg_rej"].sum()) == 1200
    assert int(df["mail_rej_tot"].sum()) == 3500
    assert pd.isna(df.loc[0, "mail_rej_oth1_str"]) and pd.isna(df.loc[0, "reg_com"])
    assert df.loc[1, "reg_com"] == "Reported from EMS"

    anom = pd.read_parquet(tmp_path / "timeseries_negative_anomalies.parquet")
    assert len(anom) == 1 and anom.loc[0, "raw_value"] == -63584.0

    rg = pq.ParquetFile(out).metadata.row_group(0)
    assert {rg.column(i).compression for i in range(rg.num_columns)} == {"ZSTD"}
    assert all(rg.column(i).is_stats_set for i in range(rg.num_columns))


def test_pandera_schema_rejects_negative_sentinels_and_zero_na_fips(tmp_path: Path) -> None:
    raw = _write_raw_csv(
        tmp_path / "raw.csv",
        [
            {
                "FIPSCode": "0100100000",
                "Jurisdiction_Name": "AUTAUGA",
                "State_Full": "ALABAMA",
                "State_Abbr": "AL",
                "Year": 2024,
                "reg_rej": 70,
            }
        ],
    )
    df = clean_timeseries(raw_path=raw, out_path=tmp_path / "out.parquet")
    schema = from_yaml(
        Path(__file__).resolve().parents[1] / "eavs" / "assets" / "timeseries_process_schema.yaml"
    )
    schema.validate(df)

    for col, bad_val in [("reg_rej", -99), ("FIPSCode", "0<NA>"), ("Year", 2023)]:
        bad = df.copy()
        bad.loc[0, col] = bad_val
        with pytest.raises(pa.errors.SchemaError):
            schema.validate(bad)


def test_cleans_text_and_combined_sentinels_but_keeps_real_comments(tmp_path: Path) -> None:
    raw = _write_raw_csv(
        tmp_path / "raw.csv",
        [
            {
                "FIPSCode": "0500100000",
                "Jurisdiction_Name": "ARKANSAS COUNTY",
                "State_Full": "ARKANSAS",
                "State_Abbr": "AR",
                "Year": 2024,
                "reg_rej": 5,
                "mail_rej_oth1_str": "DNA (DATA NOT AVAILABLE)",
                "reg_com": "-88. -88",
            },
            {
                "FIPSCode": "4903500000",
                "Jurisdiction_Name": "SALT LAKE COUNTY",
                "State_Full": "UTAH",
                "State_Abbr": "UT",
                "Year": 2024,
                "reg_rej": "Data not available",
                "remov_tot": "Does not apply",
                "mail_rej_oth1_str": "Does not apply; Valid skip",
                "reg_com": "SAME DAY REGISTRATION IS NOT AVAILABLE IN GEORGIA",
            },
        ],
    )
    df = clean_timeseries(raw_path=raw, out_path=tmp_path / "out.parquet")
    ar, ut = (df[df["State_Abbr"] == st].iloc[0] for st in ("AR", "UT"))

    assert ar["reg_rej"] == 5
    assert pd.isna(ar["mail_rej_oth1_str"]) and pd.isna(ar["reg_com"])
    assert pd.isna(ut["reg_rej"]) and pd.isna(ut["remov_tot"])
    assert pd.isna(ut["mail_rej_oth1_str"])
    assert ut["reg_com"] == "SAME DAY REGISTRATION IS NOT AVAILABLE IN GEORGIA"
