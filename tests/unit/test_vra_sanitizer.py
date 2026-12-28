"""Offline unit tests for Polars ANAC VRA sanitization (M1-01) on M0-09 fixtures.

Verifies:
1. Categorical exclusions: ``Tipo Linha == 'N'``, origin & destination in Brazil
   via OurAirports, ``Código DI == '0'``, and ``Situação Voo == 'REALIZADO'``.
2. Numeric bounds (inclusive): ``dep_delay_min`` in ``[-120, +2880]``,
   ``arr_delay_min`` in ``[-120, +2880]``, and ``dur_act_min`` in ``[10, 720]``,
   while preserving target boundary delays (15, 16, 45, 46, 60, 61 min).
3. Uniform BRT -> UTC (+3 h) conversion via the single ``brt_to_utc`` function.
4. Deterministic deduplication key and 4-tier tie-break rule (including row-order
   invariance across reversed/shuffled inputs).
5. Per-rule row-count funnel accounting and separate scheduled population table
   (including ``CANCELADO`` flights, excluding post-cutoff outcome columns).
6. Two runs on identical M0-09 inputs produce identical DataFrame content hashes
   and byte-identical Parquet and funnel JSON artifacts.
7. CLI ``sanitize-vra`` text, JSON, and missing-file error behavior.
"""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from flight_ml.infrastructure.data.cli import main as cli_main
from flight_ml.infrastructure.data.manifest import (
    OURAIRPORTS_REL_PATH,
    MissingSourceFilesError,
    compute_sha256,
    vra_relative_path,
)
from flight_ml.infrastructure.data.synthetic import (
    VRA_COLUMNS,
    SyntheticDatasetSummary,
)
from flight_ml.infrastructure.data.vra_sanitizer import (
    CLEAN_OUTPUT_COLUMNS,
    DEDUP_KEY_COLUMNS,
    SCHEDULED_OUTPUT_COLUMNS,
    VRA_CLEAN_FILENAME,
    VRA_FUNNEL_FILENAME,
    VRA_SCHEDULED_FILENAME,
    brt_to_utc,
    compute_dataframe_content_hash,
    sanitize_vra_dataset,
    sanitize_vra_files,
)


@pytest.mark.unit
def test_brt_to_utc_adds_uniform_three_hours_and_preserves_nulls() -> None:
    df = pl.DataFrame(
        {
            "ts_brt": [
                datetime(2024, 6, 15, 10, 0),  # noqa: DTZ001
                datetime(2024, 12, 31, 23, 30),  # noqa: DTZ001 - year rollover
                datetime(2026, 10, 31, 22, 15),  # noqa: DTZ001 - month rollover
                datetime(2026, 11, 1, 1, 0),  # noqa: DTZ001 - out-of-window row
                None,
            ]
        },
        schema={"ts_brt": pl.Datetime("us")},
    )

    out = df.select(brt_to_utc(pl.col("ts_brt")).alias("ts_utc"))
    assert out.schema["ts_utc"] == pl.Datetime("us", "UTC")
    assert out["ts_utc"].to_list() == [
        datetime(2024, 6, 15, 13, 0, tzinfo=UTC),
        datetime(2025, 1, 1, 2, 30, tzinfo=UTC),
        datetime(2026, 11, 1, 1, 15, tzinfo=UTC),
        datetime(2026, 11, 1, 4, 0, tzinfo=UTC),
        None,
    ]


@pytest.mark.unit
def test_sanitize_categorical_and_numeric_rules_on_m0_09_fixtures(
    synthetic_raw_dataset: SyntheticDatasetSummary,
) -> None:
    result = sanitize_vra_dataset(synthetic_raw_dataset.output_dir, write_outputs=False)
    clean_df = result.clean_df
    sched_df = result.scheduled_df

    assert tuple(clean_df.columns) == CLEAN_OUTPUT_COLUMNS
    assert tuple(sched_df.columns) == SCHEDULED_OUTPUT_COLUMNS

    # All timestamp columns in both tables are UTC Datetime("us", "UTC").
    for col in ("dep_sched_utc", "arr_sched_utc", "dep_act_utc", "arr_act_utc"):
        assert clean_df.schema[col] == pl.Datetime("us", "UTC")
    for col in ("dep_sched_utc", "arr_sched_utc"):
        assert sched_df.schema[col] == pl.Datetime("us", "UTC")

    clean_fnums = set(clean_df["flight_number"].to_list())
    sched_fnums = set(sched_df["flight_number"].to_list())

    # 1. Tipo Linha == 'N' excludes 'I' (8301, 8503) and 'C' (8302) from both tables.
    for excluded_line in ("8301", "8302", "8503"):
        assert excluded_line not in clean_fnums
        assert excluded_line not in sched_fnums

    # 2. Origin & dest in Brazil excludes non-BR (8303, 8304) and unknown ZZZZ (8305).
    for excluded_geo in ("8303", "8304", "8305"):
        assert excluded_geo not in clean_fnums
        assert excluded_geo not in sched_fnums

    # 3. Código DI == '0' excludes DI='2' (8306) from both tables.
    assert "8306" not in clean_fnums
    assert "8306" not in sched_fnums

    # 4. Situação Voo: 'NÃO INFORMADO' (8307) excluded from both;
    #    CANCELADO (8501, 8520, 8701) excluded from clean, kept in scheduled.
    assert "8307" not in clean_fnums
    assert "8307" not in sched_fnums
    for cancelled_fnum in ("8501", "8520", "8701"):
        assert cancelled_fnum not in clean_fnums
        assert cancelled_fnum in sched_fnums

    # 5. Numeric sanitization range bounds (isolated per rule in M0-09 fixtures):
    #    - arr_delay_min in [-120, +2880]: 8201 (-120), 8203 (+2880) kept; 8202, 8204 dropped.
    #    - dep_delay_min in [-120, +2880]: 8205 (-120), 8207 (+2880) kept; 8206, 8208 dropped.
    #    - dur_act_min in [10, 720]:       8209 (10), 8211 (720) kept; 8210 (9), 8212 (721) dropped.
    for valid_edge in ("8201", "8203", "8205", "8207", "8209", "8211"):
        assert valid_edge in clean_fnums
    for invalid_edge in ("8202", "8204", "8206", "8208", "8210", "8212"):
        assert invalid_edge not in clean_fnums
        # Scheduled population intentionally does NOT drop flights by post-cutoff outcomes.
        assert invalid_edge in sched_fnums

    # Global range invariants across every row of clean_df.
    assert clean_df["dep_delay_min"].min() == -120
    assert clean_df["dep_delay_min"].max() == 2880
    assert clean_df["arr_delay_min"].min() == -120
    assert clean_df["arr_delay_min"].max() == 2880
    assert clean_df["dur_act_min"].min() == 10
    assert clean_df["dur_act_min"].max() == 720
    assert set(clean_df["line_type"].unique().to_list()) == {"N"}
    assert set(clean_df["di_code"].unique().to_list()) == {"0"}

    # Target boundary delays 15, 16, 45, 46, 60, 61 are preserved in clean_df.
    target_delays = set(
        clean_df.filter(pl.col("flight_number").is_in([f"810{i}" for i in range(1, 7)]))[
            "arr_delay_min"
        ].to_list()
    )
    assert target_delays == {15, 16, 45, 46, 60, 61}

    # Verify BRT -> UTC (+3h) conversion on specific fixture rows:
    # 8510: 31/12/2024 23:30 BRT -> 2025-01-01 02:30 UTC
    row_8510 = clean_df.filter(pl.col("flight_number") == "8510")
    assert row_8510.height == 1
    assert row_8510["dep_sched_utc"][0] == datetime(2025, 1, 1, 2, 30, tzinfo=UTC)

    # 9901 domestic leg (SBMO -> SBJP): 01/11/2026 01:00 BRT -> 2026-11-01 04:00 UTC
    # (international leg 9901 SBJP -> SABE with line_type='I' was excluded).
    row_9901 = clean_df.filter(pl.col("flight_number") == "9901")
    assert row_9901.height == 1
    assert row_9901["origin_icao"][0] == "SBMO"
    assert row_9901["dest_icao"][0] == "SBJP"
    assert row_9901["dep_sched_utc"][0] == datetime(2026, 11, 1, 4, 0, tzinfo=UTC)


@pytest.mark.unit
def test_deduplication_key_and_tie_break_on_m0_09_fixtures(
    synthetic_raw_dataset: SyntheticDatasetSummary,
) -> None:
    result = sanitize_vra_dataset(synthetic_raw_dataset.output_dir, write_outputs=False)
    clean_df = result.clean_df
    sched_df = result.scheduled_df

    # Zero duplicate flight keys in either output table.
    assert clean_df.unique(subset=list(DEDUP_KEY_COLUMNS)).height == clean_df.height
    assert sched_df.unique(subset=list(DEDUP_KEY_COLUMNS)).height == sched_df.height
    assert clean_df["flight_key"].n_unique() == clean_df.height
    assert sched_df["flight_key"].n_unique() == sched_df.height

    # Exact duplicate (8401) deduplicated to 1 row.
    assert clean_df.filter(pl.col("flight_number") == "8401").height == 1
    assert sched_df.filter(pl.col("flight_number") == "8401").height == 1

    # Conflicting same-key REALIZADO duplicate (8402):
    # tie-break tier 3 prefers higher completeness (codeshare='SXA/8499', dep_delay=5, arr_delay=8).
    row_8402 = clean_df.filter(pl.col("flight_number") == "8402")
    assert row_8402.height == 1
    assert row_8402["codeshare"][0] == "SXA/8499"
    assert row_8402["dep_delay_min"][0] == 5
    assert row_8402["arr_delay_min"][0] == 8

    # REALIZADO / CANCELADO key collision (8502): REALIZADO wins in scheduled and survives in clean.
    row_8502_clean = clean_df.filter(pl.col("flight_number") == "8502")
    row_8502_sched = sched_df.filter(pl.col("flight_number") == "8502")
    assert row_8502_clean.height == 1
    assert row_8502_sched.height == 1
    assert row_8502_sched["flight_status"][0] == "REALIZADO"
    assert row_8502_sched["is_cancelled"][0] is False


@pytest.mark.unit
def test_funnel_accounting_and_scheduled_table_separation(
    synthetic_raw_dataset: SyntheticDatasetSummary,
) -> None:
    result = sanitize_vra_dataset(synthetic_raw_dataset.output_dir, write_outputs=False)
    funnel = result.funnel

    expected_clean_rules = (
        "raw_input",
        "line_type_n",
        "br_airports",
        "di_code_0",
        "status_realizado",
        "valid_timestamps",
        "dep_delay_range",
        "arr_delay_range",
        "dur_act_range",
        "deduplicated",
    )
    assert tuple(step.rule for step in funnel.clean_funnel) == expected_clean_rules

    expected_sched_rules = (
        "raw_input",
        "line_type_n",
        "br_airports",
        "di_code_0",
        "status_scheduled",
        "valid_scheduled_timestamps",
        "deduplicated",
    )
    assert tuple(step.rule for step in funnel.scheduled_funnel) == expected_sched_rules

    # Check strict sequential accounting invariants on both funnels.
    for steps, final_count in (
        (funnel.clean_funnel, funnel.clean_row_count),
        (funnel.scheduled_funnel, funnel.scheduled_row_count),
    ):
        assert steps[0].rows_before == synthetic_raw_dataset.total_vra_rows
        assert steps[0].rows_excluded == 0
        for idx, step in enumerate(steps):
            assert step.rows_before - step.rows_excluded == step.rows_after
            assert step.rows_excluded >= 0
            if idx > 0:
                assert step.rows_before == steps[idx - 1].rows_after
        assert steps[-1].rows_after == final_count

    clean_map = {step.rule: step for step in funnel.clean_funnel}
    # Every M0-09 targeted exclusion rule must report exact positive exclusions.
    assert clean_map["line_type_n"].rows_excluded == 4  # 8301, 8302, 8503, 9901(I)
    assert clean_map["br_airports"].rows_excluded == 3  # 8303, 8304, 8305
    assert clean_map["di_code_0"].rows_excluded == 1  # 8306
    assert clean_map["status_realizado"].rows_excluded == 5  # 8307 + 4 domestic CANCELADO
    assert clean_map["dep_delay_range"].rows_excluded == 2  # 8206, 8208
    assert clean_map["arr_delay_range"].rows_excluded == 2  # 8202, 8204
    assert clean_map["dur_act_range"].rows_excluded == 2  # 8210, 8212
    assert clean_map["deduplicated"].rows_excluded == 2  # 8401 exact dup, 8402 same-key dup

    sched_map = {step.rule: step for step in funnel.scheduled_funnel}
    assert sched_map["status_scheduled"].rows_excluded == 1  # 8307 ('NÃO INFORMADO')
    assert sched_map["deduplicated"].rows_excluded == 3  # 8401, 8402, 8502 collision

    # Scheduled table keeps exact cancelled count (3 non-colliding domestic cancellations)
    # and omits post-cutoff actual delay/timestamp columns.
    assert funnel.scheduled_cancelled_count == 3
    assert funnel.scheduled_realized_count + funnel.scheduled_cancelled_count == (
        funnel.scheduled_row_count
    )
    for forbidden_outcome_col in (
        "dep_act_utc",
        "arr_act_utc",
        "dep_delay_min",
        "arr_delay_min",
        "dur_act_min",
    ):
        assert forbidden_outcome_col not in result.scheduled_df.columns

    # Human-readable text and JSON serialization include all key metadata.
    rendered = funnel.format_text()
    assert "ANAC VRA Sanitization Funnel" in rendered
    assert "dep_delay_range" in rendered
    assert "Scheduled Population" in rendered
    payload = funnel.to_dict()
    assert payload["dedup_key"] == list(DEDUP_KEY_COLUMNS)
    assert payload["clean_row_count"] == result.clean_df.height


@pytest.mark.unit
def test_two_runs_produce_identical_content_hashes_and_parquet_bytes(
    synthetic_raw_dataset: SyntheticDatasetSummary,
    tmp_path: Path,
) -> None:
    out_run1 = tmp_path / "run_1"
    out_run2 = tmp_path / "run_2"

    res1 = sanitize_vra_dataset(
        synthetic_raw_dataset.output_dir,
        output_dir=out_run1,
        write_outputs=True,
    )
    res2 = sanitize_vra_dataset(
        synthetic_raw_dataset.output_dir,
        output_dir=out_run2,
        write_outputs=True,
    )

    # Identical DataFrame content hashes.
    assert res1.funnel.clean_content_hash == res2.funnel.clean_content_hash
    assert res1.funnel.scheduled_content_hash == res2.funnel.scheduled_content_hash
    assert res1.funnel.clean_content_hash == compute_dataframe_content_hash(res1.clean_df)
    assert res1.funnel.scheduled_content_hash == compute_dataframe_content_hash(res1.scheduled_df)

    # Byte-identical persisted Parquet and JSON artifacts.
    for filename in (VRA_CLEAN_FILENAME, VRA_SCHEDULED_FILENAME, VRA_FUNNEL_FILENAME):
        path1 = out_run1 / filename
        path2 = out_run2 / filename
        assert path1.is_file()
        assert path2.is_file()
        assert compute_sha256(path1) == compute_sha256(path2), f"Hash mismatch for {filename}"

    # Re-reading written Parquet reproduces exact DataFrame content hashes.
    reloaded_clean = pl.read_parquet(out_run1 / VRA_CLEAN_FILENAME)
    reloaded_sched = pl.read_parquet(out_run1 / VRA_SCHEDULED_FILENAME)
    assert compute_dataframe_content_hash(reloaded_clean) == res1.funnel.clean_content_hash
    assert compute_dataframe_content_hash(reloaded_sched) == res1.funnel.scheduled_content_hash


@pytest.mark.unit
def test_deduplication_is_invariant_to_input_row_order_and_handles_missing_timestamps(
    synthetic_raw_dataset: SyntheticDatasetSummary,
    tmp_path: Path,
) -> None:
    airports_csv = synthetic_raw_dataset.output_dir / OURAIRPORTS_REL_PATH

    def _row(
        *,
        fnum: str,
        dep_sched: str = "12/03/2025 10:00",
        dep_act: str = "12/03/2025 10:10",
        arr_sched: str = "12/03/2025 11:00",
        arr_act: str = "12/03/2025 11:10",
        status: str = "REALIZADO",
        codeshare: str = "",
        equipment: str = "S320",
    ) -> dict[str, str]:
        return {
            "Sigla ICAO Empresa Aérea": "SXA",
            "Empresa Aérea": "SYNTHETIC AIRLINES A",
            "Número Voo": fnum,
            "Código DI": "0",
            "Código Tipo Linha": "N",
            "Modelo Equipamento": equipment,
            "Número de Assentos": "180",
            "Sigla ICAO Aeroporto Origem": "SBGR",
            "Descrição Aeroporto Origem": "SYNTHETIC ORIG",
            "Partida Prevista": dep_sched,
            "Partida Real": dep_act,
            "Sigla ICAO Aeroporto Destino": "SBRJ",
            "Descrição Aeroporto Destino": "SYNTHETIC DEST",
            "Chegada Prevista": arr_sched,
            "Chegada Real": arr_act,
            "Situação Voo": status,
            "Justificativa": "",
            "Referência": "12/03/2025 00:00:00",
            "Situação Partida": "",
            "Situação Chegada": "",
            "Codeshare": codeshare,
        }

    rows = [
        # Tier 1: REALIZADO vs CANCELADO collision.
        _row(fnum="0001", dep_act="", arr_act="", status="CANCELADO"),
        _row(fnum="0001", status="REALIZADO"),
        # Tier 2: in-range REALIZADO vs out-of-range REALIZADO (dur_act=5 min).
        _row(fnum="0002", dep_act="12/03/2025 10:00", arr_act="12/03/2025 10:05", codeshare="CS1"),
        _row(fnum="0002", dep_act="12/03/2025 10:00", arr_act="12/03/2025 11:00", codeshare=""),
        # Tier 3: completeness (codeshare populated wins).
        _row(fnum="0003", dep_act="12/03/2025 10:20", arr_act="12/03/2025 11:20", codeshare=""),
        _row(fnum="0003", dep_act="12/03/2025 10:05", arr_act="12/03/2025 11:05", codeshare="CS3"),
        # Tier 4: equal completeness, lexical tie-break on dep_act_utc (earlier wins).
        _row(fnum="0004", dep_act="12/03/2025 10:15", arr_act="12/03/2025 11:15", codeshare="CS4"),
        _row(fnum="0004", dep_act="12/03/2025 10:05", arr_act="12/03/2025 11:05", codeshare="CS4"),
        # Missing actual timestamp on REALIZADO (dropped in clean, kept in scheduled).
        _row(fnum="0005", dep_act="", arr_act="", status="REALIZADO"),
        # Missing scheduled timestamp (dropped by valid_timestamps & valid_scheduled_timestamps).
        _row(fnum="0006", dep_sched="", status="REALIZADO"),
    ]

    csv_forward = tmp_path / "forward.csv"
    csv_reverse = tmp_path / "reverse.csv"
    for path, ordered_rows in ((csv_forward, rows), (csv_reverse, list(reversed(rows)))):
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(VRA_COLUMNS), delimiter=";")
            writer.writeheader()
            writer.writerows(ordered_rows)

    res_fwd = sanitize_vra_files([csv_forward], airports_csv)
    res_rev = sanitize_vra_files([csv_reverse], airports_csv)

    # Exact content-hash invariance under full row reversal.
    assert res_fwd.funnel.clean_content_hash == res_rev.funnel.clean_content_hash
    assert res_fwd.funnel.scheduled_content_hash == res_rev.funnel.scheduled_content_hash

    # Verify each tie-break tier winner.
    clean_by_fnum = {row["flight_number"]: row for row in res_fwd.clean_df.iter_rows(named=True)}
    sched_by_fnum = {
        row["flight_number"]: row for row in res_fwd.scheduled_df.iter_rows(named=True)
    }

    assert set(clean_by_fnum.keys()) == {"0001", "0002", "0003", "0004"}
    assert set(sched_by_fnum.keys()) == {"0001", "0002", "0003", "0004", "0005"}
    # Leading zeros preserved on flight_number.
    assert sched_by_fnum["0001"]["flight_status"] == "REALIZADO"
    assert sched_by_fnum["0002"]["codeshare"] is None  # Tier 2: in-range row beat out-of-range CS1
    assert clean_by_fnum["0003"]["codeshare"] == "CS3"  # Tier 3: more complete row won
    assert clean_by_fnum["0004"]["dep_delay_min"] == 5  # Tier 4: earlier dep_act_utc won

    # Verify missing-timestamp funnel counts.
    clean_steps = {s.rule: s for s in res_fwd.funnel.clean_funnel}
    sched_steps = {s.rule: s for s in res_fwd.funnel.scheduled_funnel}
    assert clean_steps["valid_timestamps"].rows_excluded == 2  # 0005 & 0006
    assert sched_steps["valid_scheduled_timestamps"].rows_excluded == 1  # 0006


@pytest.mark.unit
def test_sanitize_vra_cli_text_json_and_missing_error(
    synthetic_raw_dataset: SyntheticDatasetSummary,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_dir = tmp_path / "cli_interim"
    exit_code = cli_main(
        [
            "--repo-root",
            str(synthetic_raw_dataset.output_dir),
            "sanitize-vra",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert "ANAC VRA Sanitization Funnel" in stdout
    assert (out_dir / VRA_CLEAN_FILENAME).is_file()
    assert (out_dir / VRA_SCHEDULED_FILENAME).is_file()
    assert (out_dir / VRA_FUNNEL_FILENAME).is_file()

    # JSON output mode.
    exit_code_json = cli_main(
        [
            "--repo-root",
            str(synthetic_raw_dataset.output_dir),
            "sanitize-vra",
            "--output-dir",
            str(out_dir),
            "--json",
        ]
    )
    assert exit_code_json == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["input_file_count"] == 46
    assert parsed["clean_row_count"] > 0
    assert parsed["scheduled_cancelled_count"] == 3

    # Missing raw file triggers non-zero exit code and MissingSourceFilesError.
    (synthetic_raw_dataset.output_dir / vra_relative_path(2026, 10)).unlink()
    with pytest.raises(MissingSourceFilesError):
        sanitize_vra_dataset(synthetic_raw_dataset.output_dir, write_outputs=False)

    err_code = cli_main(
        [
            "--repo-root",
            str(synthetic_raw_dataset.output_dir),
            "sanitize-vra",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert err_code != 0
    assert "VRA_2026_10.csv" in capsys.readouterr().err
