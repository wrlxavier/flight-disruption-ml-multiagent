"""Offline unit tests for the M0-09 seeded synthetic data fixture generator.

Verifies:
1. Exact upstream CSV schemas for VRA, METAR, OurAirports, and Brazilian holidays.
2. Presence of every audited real-world defect (``'VV '`` trailing space, ceilings
   present only in layers 2-4, out-of-window row in an in-window monthly VRA file,
   cancellations, exact & same-key duplicates, ``REALIZADO``/``CANCELADO`` collision,
   and values just inside and just outside every sanitization range).
3. Clean target boundary delays of 15, 16, 60, and 61 minutes (plus 45/46).
4. Byte-identical generation for the same seed (and distinct output for a new seed).
5. Zero-copy provenance guarantees (no row copied from any real source file).
6. End-to-end compatibility with ``run_raw_data_audit``, ``build_manifest``, CLI,
   and the shared ``synthetic_raw_dataset`` pytest fixture.
"""

from __future__ import annotations

import csv
import hashlib
from collections import Counter
from datetime import datetime
from pathlib import Path

import pytest

from flight_ml.infrastructure.data.audit import CANCELLED_NULL_CHECK_COLUMNS, run_raw_data_audit
from flight_ml.infrastructure.data.cli import main as cli_main
from flight_ml.infrastructure.data.manifest import (
    EXPECTED_VRA_MONTHS,
    OURAIRPORTS_REL_PATH,
    build_manifest,
    load_brazilian_icao_codes,
    verify_manifest,
    vra_relative_path,
)
from flight_ml.infrastructure.data.synthetic import (
    DEFAULT_SYNTHETIC_SEED,
    HOLIDAY_COLUMNS,
    IEM_METAR_COLUMNS,
    OURAIRPORTS_COLUMNS,
    SYNTHETIC_AIRLINE_CODES,
    SYNTHETIC_HOLIDAYS_REL_PATH,
    SYNTHETIC_METAR_REMARK,
    VRA_COLUMNS,
    SyntheticDatasetSummary,
    generate_synthetic_dataset,
)

_CEILING_CODES = frozenset({"BKN", "OVC", "VV"})


def _parse_vra_dt(raw: str) -> datetime:
    return datetime.strptime(raw.strip(), "%d/%m/%Y %H:%M")  # noqa: DTZ007


def _read_csv_rows(path: Path, *, delimiter: str) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    return fieldnames, rows


def _snapshot_tree_bytes(root: Path) -> dict[str, tuple[bytes, str]]:
    snapshot: dict[str, tuple[bytes, str]] = {}
    for file_path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = file_path.relative_to(root).as_posix()
        raw = file_path.read_bytes()
        snapshot[rel] = (raw, hashlib.sha256(raw).hexdigest())
    return snapshot


@pytest.mark.unit
def test_synthetic_fixtures_match_exact_source_schemas(
    synthetic_raw_dataset: SyntheticDatasetSummary,
) -> None:
    root = synthetic_raw_dataset.output_dir

    # OurAirports: 19 comma-delimited columns.
    airports_cols, airport_rows = _read_csv_rows(root / OURAIRPORTS_REL_PATH, delimiter=",")
    assert tuple(airports_cols) == OURAIRPORTS_COLUMNS
    assert len(airports_cols) == 19
    assert len(airport_rows) == synthetic_raw_dataset.total_airports

    # ANAC VRA: all 46 monthly files with 21 semicolon-delimited columns.
    assert len(synthetic_raw_dataset.vra_files) == len(EXPECTED_VRA_MONTHS) == 46
    for rel_path in synthetic_raw_dataset.vra_files:
        vra_cols, vra_rows = _read_csv_rows(root / rel_path, delimiter=";")
        assert tuple(vra_cols) == VRA_COLUMNS
        assert len(vra_cols) == 21
        assert len(vra_rows) >= 3

    # Verify UTF-8 BOM is present on VRA_2026_10.csv to test BOM handling.
    oct_2026_bytes = (root / vra_relative_path(2026, 10)).read_bytes()
    assert oct_2026_bytes.startswith(b"\xef\xbb\xbf")

    # NOAA/IEM ASOS-METAR: 30 comma-delimited columns.
    assert len(synthetic_raw_dataset.metar_files) >= 6
    for rel_path in synthetic_raw_dataset.metar_files:
        metar_cols, metar_rows = _read_csv_rows(root / rel_path, delimiter=",")
        assert tuple(metar_cols) == IEM_METAR_COLUMNS
        assert len(metar_cols) == 30
        assert len(metar_rows) >= 4

    # Holidays: 3 comma-delimited columns matching (date, name, country) schema.
    holiday_cols, holiday_rows = _read_csv_rows(
        root / SYNTHETIC_HOLIDAYS_REL_PATH,
        delimiter=",",
    )
    assert tuple(holiday_cols) == HOLIDAY_COLUMNS
    assert len(holiday_rows) == synthetic_raw_dataset.total_holidays
    assert {row["country"] for row in holiday_rows} == {"BR"}
    # Holiday dates span all 4 dataset years and overlap scheduled flights.
    holiday_years = {row["date"][:4] for row in holiday_rows}
    assert holiday_years == {"2023", "2024", "2025", "2026"}


@pytest.mark.unit
def test_synthetic_metar_carries_vv_trailing_space_and_upper_only_ceilings(
    synthetic_raw_dataset: SyntheticDatasetSummary,
) -> None:
    root = synthetic_raw_dataset.output_dir
    br_codes = load_brazilian_icao_codes(root / OURAIRPORTS_REL_PATH)

    vv_trailing_space_rows = 0
    vv_missing_skyl_rows = 0
    upper_only_layers: set[int] = set()

    for rel_path in synthetic_raw_dataset.metar_files:
        station = Path(rel_path).stem.upper()
        if station not in br_codes:
            continue
        _, rows = _read_csv_rows(root / rel_path, delimiter=",")
        for row in rows:
            if row["skyc1"] == "VV ":
                vv_trailing_space_rows += 1
                if row["skyl1"] == "M":
                    vv_missing_skyl_rows += 1

            layer1_is_ceiling = row["skyc1"].strip() in _CEILING_CODES
            if not layer1_is_ceiling:
                for layer_idx in (2, 3, 4):
                    if row[f"skyc{layer_idx}"].strip() in _CEILING_CODES:
                        upper_only_layers.add(layer_idx)
                        break

    assert vv_trailing_space_rows >= 3
    assert vv_missing_skyl_rows >= 1
    assert upper_only_layers == {2, 3, 4}

    # Confirm non-BR LPPT.csv exists (BR exclusion) and BR airport SBAC has no METAR.
    assert "data/raw/iem_asos_metar/LPPT.csv" in synthetic_raw_dataset.metar_files
    assert "SBAC" in br_codes
    assert "data/raw/iem_asos_metar/SBAC.csv" not in synthetic_raw_dataset.metar_files


@pytest.mark.unit
def test_synthetic_vra_carries_out_of_window_cancellations_duplicates_and_sanitization_edges(
    synthetic_raw_dataset: SyntheticDatasetSummary,
) -> None:
    root = synthetic_raw_dataset.output_dir
    br_codes = load_brazilian_icao_codes(root / OURAIRPORTS_REL_PATH)

    all_rows: list[tuple[str, dict[str, str]]] = []
    for rel_path in synthetic_raw_dataset.vra_files:
        _, rows = _read_csv_rows(root / rel_path, delimiter=";")
        for row in rows:
            all_rows.append((rel_path, row))

    # 1. Out-of-window domestic BR DI=='0' row inside VRA_2026_10.csv.
    oct_rel = vra_relative_path(2026, 10)
    oct_out_of_window = [
        row
        for rel, row in all_rows
        if rel == oct_rel
        and _parse_vra_dt(row["Partida Prevista"]).month == 11
        and row["Código Tipo Linha"] == "N"
        and row["Código DI"] == "0"
        and row["Sigla ICAO Aeroporto Origem"] in br_codes
        and row["Sigla ICAO Aeroporto Destino"] in br_codes
    ]
    assert len(oct_out_of_window) == 1
    assert oct_out_of_window[0]["Partida Prevista"] == "01/11/2026 01:00"
    assert oct_out_of_window[0]["Referência"] == "31/10/2026 00:00:00"

    # 2. Cancellations with 100% nullness across all 5 audited fields.
    cancelled_rows = [row for _, row in all_rows if row["Situação Voo"] == "CANCELADO"]
    assert len(cancelled_rows) >= 4
    for row in cancelled_rows:
        for _, col_name in CANCELLED_NULL_CHECK_COLUMNS:
            assert row[col_name] == ""

    # 3. Duplicates: exact duplicate row, conflicting same-key duplicate, and REALIZADO/CANCELADO.
    mar_2025_rows = [row for rel, row in all_rows if rel == vra_relative_path(2025, 3)]
    full_row_counts = Counter(tuple(row[col] for col in VRA_COLUMNS) for row in mar_2025_rows)
    assert any(count >= 2 for count in full_row_counts.values())

    key_groups: dict[tuple[str, str, str, str, str], list[dict[str, str]]] = {}
    for _, row in all_rows:
        key = (
            row["Sigla ICAO Empresa Aérea"],
            row["Número Voo"],
            row["Sigla ICAO Aeroporto Origem"],
            row["Sigla ICAO Aeroporto Destino"],
            row["Partida Prevista"],
        )
        key_groups.setdefault(key, []).append(row)

    has_conflicting_realized_dup = any(
        len(group) >= 2
        and all(r["Situação Voo"] == "REALIZADO" for r in group)
        and len({r["Partida Real"] for r in group}) >= 2
        for group in key_groups.values()
    )
    has_realized_cancelled_collision = any(
        {"REALIZADO", "CANCELADO"}.issubset({r["Situação Voo"] for r in group})
        for group in key_groups.values()
    )
    assert has_conflicting_realized_dup
    assert has_realized_cancelled_collision

    # 4. Categorical sanitization exclusions.
    line_types = {row["Código Tipo Linha"] for _, row in all_rows}
    di_codes = {row["Código DI"] for _, row in all_rows}
    statuses = {row["Situação Voo"] for _, row in all_rows}
    assert {"N", "I", "C"}.issubset(line_types)
    assert {"0", "2"}.issubset(di_codes)
    assert {"REALIZADO", "CANCELADO", "NÃO INFORMADO"}.issubset(statuses)
    assert any(
        row["Código Tipo Linha"] == "N"
        and (
            row["Sigla ICAO Aeroporto Origem"] not in br_codes
            or row["Sigla ICAO Aeroporto Destino"] not in br_codes
        )
        for _, row in all_rows
    )

    # 5. Values just inside and just outside EVERY numeric sanitization range (isolated per rule).
    in_scope_realized_metrics: list[tuple[int, int, int]] = []
    for _, row in all_rows:
        if (
            row["Código Tipo Linha"] != "N"
            or row["Código DI"] != "0"
            or row["Situação Voo"] != "REALIZADO"
            or row["Sigla ICAO Aeroporto Origem"] not in br_codes
            or row["Sigla ICAO Aeroporto Destino"] not in br_codes
        ):
            continue
        dep_sched = _parse_vra_dt(row["Partida Prevista"])
        dep_act = _parse_vra_dt(row["Partida Real"])
        arr_sched = _parse_vra_dt(row["Chegada Prevista"])
        arr_act = _parse_vra_dt(row["Chegada Real"])
        dep_delay = int((dep_act - dep_sched).total_seconds() // 60)
        arr_delay = int((arr_act - arr_sched).total_seconds() // 60)
        dur_act = int((arr_act - dep_act).total_seconds() // 60)
        in_scope_realized_metrics.append((dep_delay, arr_delay, dur_act))

    # Isolated arr_delay_min outside [-120, +2880] (dep_delay & dur_act valid).
    assert any(
        -120 <= dep <= 2880 and 10 <= dur <= 720 and arr == -121
        for dep, arr, dur in in_scope_realized_metrics
    )
    assert any(
        -120 <= dep <= 2880 and 10 <= dur <= 720 and arr == 2881
        for dep, arr, dur in in_scope_realized_metrics
    )
    # Just inside arr_delay_min bounds.
    assert any(
        -120 <= dep <= 2880 and 10 <= dur <= 720 and arr == -120
        for dep, arr, dur in in_scope_realized_metrics
    )
    assert any(
        -120 <= dep <= 2880 and 10 <= dur <= 720 and arr == 2880
        for dep, arr, dur in in_scope_realized_metrics
    )

    # Isolated dep_delay_min outside [-120, +2880] (arr_delay & dur_act valid).
    assert any(
        -120 <= arr <= 2880 and 10 <= dur <= 720 and dep == -121
        for dep, arr, dur in in_scope_realized_metrics
    )
    assert any(
        -120 <= arr <= 2880 and 10 <= dur <= 720 and dep == 2881
        for dep, arr, dur in in_scope_realized_metrics
    )
    # Just inside dep_delay_min bounds.
    assert any(
        -120 <= arr <= 2880 and 10 <= dur <= 720 and dep == -120
        for dep, arr, dur in in_scope_realized_metrics
    )
    assert any(
        -120 <= arr <= 2880 and 10 <= dur <= 720 and dep == 2880
        for dep, arr, dur in in_scope_realized_metrics
    )

    # Isolated dur_act_min outside [10, 720] (dep_delay & arr_delay valid).
    assert any(
        -120 <= dep <= 2880 and -120 <= arr <= 2880 and dur == 9
        for dep, arr, dur in in_scope_realized_metrics
    )
    assert any(
        -120 <= dep <= 2880 and -120 <= arr <= 2880 and dur == 721
        for dep, arr, dur in in_scope_realized_metrics
    )
    # Just inside dur_act_min bounds.
    assert any(
        -120 <= dep <= 2880 and -120 <= arr <= 2880 and dur == 10
        for dep, arr, dur in in_scope_realized_metrics
    )
    assert any(
        -120 <= dep <= 2880 and -120 <= arr <= 2880 and dur == 720
        for dep, arr, dur in in_scope_realized_metrics
    )


@pytest.mark.unit
def test_synthetic_vra_includes_boundary_delays_15_16_60_61(
    synthetic_raw_dataset: SyntheticDatasetSummary,
) -> None:
    root = synthetic_raw_dataset.output_dir
    br_codes = load_brazilian_icao_codes(root / OURAIRPORTS_REL_PATH)

    clean_arr_delays: set[int] = set()
    for rel_path in synthetic_raw_dataset.vra_files:
        _, rows = _read_csv_rows(root / rel_path, delimiter=";")
        for row in rows:
            if (
                row["Código Tipo Linha"] != "N"
                or row["Código DI"] != "0"
                or row["Situação Voo"] != "REALIZADO"
                or row["Sigla ICAO Aeroporto Origem"] not in br_codes
                or row["Sigla ICAO Aeroporto Destino"] not in br_codes
            ):
                continue
            dep_sched = _parse_vra_dt(row["Partida Prevista"])
            dep_act = _parse_vra_dt(row["Partida Real"])
            arr_sched = _parse_vra_dt(row["Chegada Prevista"])
            arr_act = _parse_vra_dt(row["Chegada Real"])
            dep_delay = int((dep_act - dep_sched).total_seconds() // 60)
            arr_delay = int((arr_act - arr_sched).total_seconds() // 60)
            dur_act = int((arr_act - dep_act).total_seconds() // 60)
            if -120 <= dep_delay <= 2880 and -120 <= arr_delay <= 2880 and 10 <= dur_act <= 720:
                clean_arr_delays.add(arr_delay)

    assert {15, 16, 45, 46, 60, 61}.issubset(clean_arr_delays)


@pytest.mark.unit
def test_synthetic_generation_is_byte_identical_for_same_seed(tmp_path: Path) -> None:
    dir_a = tmp_path / "seed_same_a"
    dir_b = tmp_path / "seed_same_b"
    dir_c = tmp_path / "seed_different"

    summary_a = generate_synthetic_dataset(dir_a, seed=123456)
    summary_b = generate_synthetic_dataset(dir_b, seed=123456)
    generate_synthetic_dataset(dir_c, seed=654321)

    snap_a = _snapshot_tree_bytes(dir_a)
    snap_b = _snapshot_tree_bytes(dir_b)
    snap_c = _snapshot_tree_bytes(dir_c)

    assert summary_a.vra_files == summary_b.vra_files
    assert summary_a.metar_files == summary_b.metar_files
    assert set(snap_a.keys()) == set(snap_b.keys())
    for rel_path in snap_a:
        assert snap_a[rel_path] == snap_b[rel_path], f"Byte mismatch for {rel_path}"

    # Different seed must produce different bytes in seeded files (not a static blob).
    assert set(snap_a.keys()) == set(snap_c.keys())
    changed_files = [rel for rel in snap_a if snap_a[rel][1] != snap_c[rel][1]]
    assert len(changed_files) > 0


@pytest.mark.unit
def test_synthetic_fixtures_contain_zero_copied_real_rows(
    synthetic_raw_dataset: SyntheticDatasetSummary,
) -> None:
    root = synthetic_raw_dataset.output_dir

    # Every airport uses synthetic ID >= 900001 and "Synthetic " name.
    _, airport_rows = _read_csv_rows(root / OURAIRPORTS_REL_PATH, delimiter=",")
    for row in airport_rows:
        assert int(row["id"]) >= 900001
        assert row["name"].startswith("Synthetic ")
        assert row["home_link"] == ""
        assert row["wikipedia_link"] == ""

    # Every VRA row uses strictly synthetic airline codes and descriptions.
    for rel_path in synthetic_raw_dataset.vra_files:
        _, vra_rows = _read_csv_rows(root / rel_path, delimiter=";")
        for row in vra_rows:
            assert row["Sigla ICAO Empresa Aérea"] in SYNTHETIC_AIRLINE_CODES
            assert row["Empresa Aérea"].startswith("SYNTHETIC AIRLINES ")
            assert row["Descrição Aeroporto Origem"].startswith("SYNTHETIC ")
            assert row["Descrição Aeroporto Destino"].startswith("SYNTHETIC ")

    # Every METAR row carries the RMK SYNTH marker in its raw metar text.
    for rel_path in synthetic_raw_dataset.metar_files:
        _, metar_rows = _read_csv_rows(root / rel_path, delimiter=",")
        for row in metar_rows:
            assert SYNTHETIC_METAR_REMARK in row["metar"]

    # Every holiday entry is clearly synthetic.
    _, holiday_rows = _read_csv_rows(root / SYNTHETIC_HOLIDAYS_REL_PATH, delimiter=",")
    for row in holiday_rows:
        assert row["name"].startswith("Synthetic ")


@pytest.mark.unit
def test_synthetic_dataset_integrates_with_audit_manifest_and_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli_out_dir = tmp_path / "cli_synth"
    exit_code = cli_main(
        [
            "synthetic",
            "--output",
            str(cli_out_dir),
            "--seed",
            str(DEFAULT_SYNTHETIC_SEED),
        ]
    )
    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert "Generated synthetic dataset" in stdout
    assert f"seed={DEFAULT_SYNTHETIC_SEED}" in stdout

    # M0-08 empirical audit succeeds directly over the generated synthetic tree.
    audit_report = run_raw_data_audit(cli_out_dir)
    assert audit_report.metar.skyc1_vv_trailing_space_count >= 3
    assert audit_report.metar.ceiling_only_above_layer1_count >= 4
    assert set(audit_report.metar.ceiling_only_above_layer1_by_first_layer.keys()) == {2, 3, 4}
    assert audit_report.metar.excluded_non_br_files == ("data/raw/iem_asos_metar/LPPT.csv",)
    assert len(audit_report.vra_oct_2026_window.in_scope_out_of_window_records) == 1
    assert audit_report.cancellations_2023_2025.all_five_fields_100pct_null is True
    assert len(audit_report.cancellations_2023_2025.realized_cancelled_collisions) == 1
    assert audit_report.cancellations_2026.all_five_fields_100pct_null is True

    # M0-07 manifest build & verification succeed over the generated synthetic tree.
    manifest = build_manifest(cli_out_dir)
    verification = verify_manifest(manifest, cli_out_dir)
    assert verification.ok is True
    assert verification.checked_count == 46 + 1 + 6  # 46 VRA + airports.csv + 6 BR METAR
