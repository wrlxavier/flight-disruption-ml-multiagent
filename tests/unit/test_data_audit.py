"""Offline unit tests for the empirical raw-data audit over synthetic data/raw/ trees."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from flight_ml.infrastructure.data.audit import run_raw_data_audit
from flight_ml.infrastructure.data.cli import main as cli_main
from flight_ml.infrastructure.data.manifest import (
    EXPECTED_VRA_MONTHS,
    OURAIRPORTS_REL_PATH,
    MissingSourceFilesError,
    iem_relative_path,
    vra_relative_path,
)

SYNTH_AIRPORTS_CSV = (
    "id,ident,type,name,latitude_deg,longitude_deg,elevation_ft,continent,iso_country,"
    "iso_region,municipality,scheduled_service,icao_code,iata_code,gps_code,local_code,"
    "home_link,wikipedia_link,keywords\n"
    "1,SBGR,large_airport,Guarulhos,-23.43,-46.47,2459,SA,BR,BR-SP,Sao Paulo,yes,SBGR,GRU,SBGR,,,\n"
    "2,SBSP,large_airport,Congonhas,-23.62,-46.65,2631,SA,BR,BR-SP,Sao Paulo,yes,SBSP,CGH,SBSP,,,\n"
    "3,SBMO,medium_airport,Maceio,-9.51,-35.79,387,SA,BR,BR-AL,Maceio,yes,SBMO,MCZ,SBMO,,,\n"
    "4,SBJP,medium_airport,Joao Pessoa,-7.15,-34.95,215,SA,BR,BR-PB,JP,yes,SBJP,JPA,SBJP,,,\n"
    "5,SABE,large_airport,Aeroparque,-34.56,-58.42,18,SA,AR,AR-C,BA,yes,SABE,AEP,SABE,,,\n"
    "6,LPPT,large_airport,Lisbon,38.78,-9.13,374,EU,PT,PT-11,Lisbon,yes,LPPT,LIS,LPPT,,,\n"
)

SYNTH_VRA_HEADER = (
    "Sigla ICAO Empresa Aérea;Empresa Aérea;Número Voo;Código DI;Código Tipo Linha;"
    "Modelo Equipamento;Número de Assentos;Sigla ICAO Aeroporto Origem;"
    "Descrição Aeroporto Origem;Partida Prevista;Partida Real;Sigla ICAO Aeroporto Destino;"
    "Descrição Aeroporto Destino;Chegada Prevista;Chegada Real;Situação Voo;"
    "Justificativa;Referência;Situação Partida;Situação Chegada;Codeshare\n"
)

SYNTH_IEM_HEADER = "station,valid,skyc1,skyc2,skyc3,skyc4,skyl1,skyl2,skyl3,skyl4\n"


def _vra_row(
    *,
    airline: str = "GLO",
    flight_num: str = "1000",
    di: str = "0",
    line_type: str = "N",
    orig: str = "SBGR",
    dest: str = "SBSP",
    dep_sched: str = "15/06/2024 10:00",
    dep_act: str = "15/06/2024 10:05",
    arr_sched: str = "15/06/2024 11:00",
    arr_act: str = "15/06/2024 11:05",
    status: str = "REALIZADO",
    justificativa: str = "",
    reference: str = "15/06/2024 00:00:00",
    sit_partida: str = "Pontual",
    sit_chegada: str = "Pontual",
) -> str:
    return (
        f"{airline};SYNTH AIR;{flight_num};{di};{line_type};B738;186;"
        f"{orig};ORIG;{dep_sched};{dep_act};{dest};DEST;{arr_sched};{arr_act};"
        f"{status};{justificativa};{reference};{sit_partida};{sit_chegada};\n"
    )


def _populate_synthetic_raw_tree(
    repo_root: Path,
    *,
    extra_vra_rows: dict[tuple[int, int], list[str]] | None = None,
) -> None:
    """Create a minimal synthetic ``data/raw/`` tree covering all 46 VRA months and METAR."""
    airports_path = repo_root / OURAIRPORTS_REL_PATH
    airports_path.parent.mkdir(parents=True, exist_ok=True)
    airports_path.write_text(SYNTH_AIRPORTS_CSV, encoding="utf-8")

    extra = extra_vra_rows or {}
    for year, month in EXPECTED_VRA_MONTHS:
        vra_path = repo_root / vra_relative_path(year, month)
        vra_path.parent.mkdir(parents=True, exist_ok=True)
        day_str = f"10/{month:02d}/{year}"
        rows = [
            _vra_row(
                flight_num=f"{year % 100}{month:02d}",
                dep_sched=f"{day_str} 08:00",
                dep_act=f"{day_str} 08:00",
                arr_sched=f"{day_str} 09:00",
                arr_act=f"{day_str} 09:00",
                reference=f"{day_str} 00:00:00",
            )
        ]
        rows.extend(extra.get((year, month), []))
        # Include UTF-8 BOM on one file to verify BOM handling.
        encoding = "utf-8-sig" if (year, month) == (2026, 10) else "utf-8"
        vra_path.write_text(SYNTH_VRA_HEADER + "".join(rows), encoding=encoding)

    metar_dir = repo_root / "data" / "raw" / "iem_asos_metar"
    metar_dir.mkdir(parents=True, exist_ok=True)

    # SBGR (Brazilian): exercises 'VV ', layer 1 ceiling, upper-only ceilings (L2, L3, L4),
    # and ceiling code with missing skyl height.
    (metar_dir / "SBGR.csv").write_text(
        SYNTH_IEM_HEADER
        + "SBGR,2024-06-01 00:00,VV ,M,M,M,100.00,M,M,M\n"
        + "SBGR,2024-06-01 01:00,VV ,M,M,M,200.00,M,M,M\n"
        + "SBGR,2024-06-01 02:00,BKN,OVC,M,M,1500.00,2500.00,M,M\n"
        + "SBGR,2024-06-01 03:00,FEW,BKN,M,M,800.00,2000.00,M,M\n"
        + "SBGR,2024-06-01 04:00,FEW,SCT,OVC,M,800.00,1500.00,3000.00,M\n"
        + "SBGR,2024-06-01 05:00,FEW,SCT,SCT,BKN,800.00,1500.00,2500.00,4000.00\n"
        + "SBGR,2024-06-01 06:00,FEW,OVC,M,M,800.00,M,M,M\n"
        + "SBGR,2024-06-01 07:00,CLR,M,M,M,M,M,M,M\n",
        encoding="utf-8",
    )
    # Non-Brazilian station present locally: must be excluded from Brazilian METAR counts.
    (metar_dir / "LPPT.csv").write_text(
        SYNTH_IEM_HEADER + "LPPT,2024-06-01 00:00,VV ,BKN,M,M,100.00,500.00,M,M\n",
        encoding="utf-8",
    )


@pytest.mark.unit
def test_run_raw_data_audit_reports_metar_window_and_cancellations(tmp_path: Path) -> None:
    extra_rows: dict[tuple[int, int], list[str]] = {
        (2024, 12): [
            # Valid domestic BR DI='0' cancelled flight (100% null 5 fields).
            _vra_row(
                airline="AZU",
                flight_num="4001",
                dep_sched="14/12/2024 06:00",
                dep_act="",
                arr_sched="14/12/2024 07:00",
                arr_act="",
                status="CANCELADO",
                justificativa="",
                sit_partida="",
                sit_chegada="",
            ),
            # REALIZADO/CANCELADO key collision in same file.
            _vra_row(
                airline="AZU",
                flight_num="9030",
                dep_sched="14/12/2024 06:55",
                dep_act="",
                arr_sched="14/12/2024 08:15",
                arr_act="",
                status="CANCELADO",
                justificativa="",
                sit_partida="",
                sit_chegada="",
            ),
            _vra_row(
                airline="AZU",
                flight_num="9030",
                dep_sched="14/12/2024 06:55",
                dep_act="14/12/2024 07:10",
                arr_sched="14/12/2024 08:15",
                arr_act="14/12/2024 08:30",
                status="REALIZADO",
            ),
            # International cancelled flight (counted in all_cancelled_raw, excluded from dom BR).
            _vra_row(
                airline="GLO",
                flight_num="7700",
                line_type="I",
                orig="SBGR",
                dest="SABE",
                dep_sched="15/12/2024 12:00",
                dep_act="",
                arr_sched="15/12/2024 15:00",
                arr_act="",
                status="CANCELADO",
                justificativa="",
                sit_partida="",
                sit_chegada="",
            ),
        ],
        (2026, 10): [
            # International out-of-window row (raw out-of-window only).
            _vra_row(
                airline="GLO",
                flight_num="7756",
                line_type="I",
                orig="SBJP",
                dest="SABE",
                dep_sched="01/11/2026 02:50",
                dep_act="01/11/2026 02:45",
                arr_sched="01/11/2026 08:20",
                arr_act="01/11/2026 08:10",
                reference="31/10/2026 00:00:00",
            ),
            # In-scope domestic BR DI='0' out-of-window row (line 4 in this synthetic file).
            _vra_row(
                airline="GLO",
                flight_num="7756",
                line_type="N",
                di="0",
                orig="SBMO",
                dest="SBJP",
                dep_sched="01/11/2026 01:00",
                dep_act="01/11/2026 00:57",
                arr_sched="01/11/2026 01:55",
                arr_act="01/11/2026 01:47",
                reference="31/10/2026 00:00:00",
            ),
            # 2026 cancelled flight.
            _vra_row(
                airline="TAM",
                flight_num="3001",
                dep_sched="20/10/2026 14:00",
                dep_act="",
                arr_sched="20/10/2026 15:00",
                arr_act="",
                status="CANCELADO",
                justificativa="",
                sit_partida="",
                sit_chegada="",
            ),
        ],
    }
    _populate_synthetic_raw_tree(tmp_path, extra_vra_rows=extra_rows)

    report = run_raw_data_audit(tmp_path)

    # METAR checks (LPPT excluded).
    assert report.metar.files_scanned == (iem_relative_path("SBGR"),)
    assert report.metar.excluded_non_br_files == ("data/raw/iem_asos_metar/LPPT.csv",)
    assert report.metar.total_rows == 8
    assert report.metar.skyc1_vv_trailing_space_count == 2
    assert report.metar.skyc1_vv_stripped_count == 2
    assert report.metar.skyc1_vv_raw_variants == {"VV ": 2}
    assert report.metar.skyc_population == {1: 8, 2: 5, 3: 2, 4: 1}
    assert report.metar.skyl_population == {1: 7, 2: 4, 3: 2, 4: 1}
    # Ceilings: 3 at L1 (2 VV + 1 BKN); 4 only above L1 (L2=2 incl. missing-skyl OVC, L3=1, L4=1).
    assert report.metar.ceiling_any_layer_count == 7
    assert report.metar.ceiling_layer1_count == 3
    assert report.metar.ceiling_only_above_layer1_count == 4
    assert report.metar.ceiling_only_above_layer1_by_first_layer == {2: 2, 3: 1, 4: 1}
    assert report.metar.ceiling_with_valid_skyl_only_above_layer1_count == 3

    # VRA_2026_10.csv out-of-window checks.
    oct_w = report.vra_oct_2026_window
    assert oct_w.file_scanned == vra_relative_path(2026, 10)
    assert len(oct_w.all_out_of_window_records) == 2
    assert len(oct_w.in_scope_out_of_window_records) == 1
    hit = oct_w.in_scope_out_of_window_records[0]
    assert hit.airline_icao == "GLO"
    assert hit.flight_number == "7756"
    assert hit.origin_icao == "SBMO"
    assert hit.dest_icao == "SBJP"
    assert hit.dep_sched_iso == "2026-11-01 01:00:00"
    assert hit.line_number == 4

    # Cancellations 2023-2025 (36 files) vs 2026 (10 files) vs all 46 files.
    c_23_25 = report.cancellations_2023_2025
    assert len(c_23_25.files_scanned) == 36
    assert c_23_25.all_cancelled_raw_count == 3
    assert c_23_25.domestic_br_di0_cancelled_raw_count == 2
    assert len(c_23_25.realized_cancelled_collisions) == 1
    assert c_23_25.realized_cancelled_collisions[0].flight_number == "9030"
    assert c_23_25.domestic_br_di0_cancelled_dedup_count == 1
    assert c_23_25.all_five_fields_100pct_null is True

    c_26 = report.cancellations_2026
    assert len(c_26.files_scanned) == 10
    assert c_26.all_cancelled_raw_count == 1
    assert c_26.domestic_br_di0_cancelled_raw_count == 1
    assert c_26.domestic_br_di0_cancelled_dedup_count == 1
    assert c_26.all_five_fields_100pct_null is True

    c_46 = report.cancellations_all_46
    assert len(c_46.files_scanned) == 46
    assert c_46.all_cancelled_raw_count == 4
    assert c_46.domestic_br_di0_cancelled_raw_count == 3
    assert c_46.domestic_br_di0_cancelled_dedup_count == 2
    assert c_46.all_five_fields_100pct_null is True

    # Formatted text states file scopes and key findings clearly.
    rendered = report.format_text()
    assert "36 VRA CSVs" in rendered
    assert "10 VRA CSVs" in rendered
    assert "46 VRA CSVs" in rendered
    assert "GLO 7756" in rendered
    assert "2026-11-01 01:00:00" in rendered


@pytest.mark.unit
def test_run_raw_data_audit_detects_non_null_cancelled_field(tmp_path: Path) -> None:
    _populate_synthetic_raw_tree(
        tmp_path,
        extra_vra_rows={
            (2025, 1): [
                _vra_row(
                    flight_num="5555",
                    dep_sched="12/01/2025 09:00",
                    dep_act="",
                    arr_sched="12/01/2025 10:00",
                    arr_act="",
                    status="CANCELADO",
                    justificativa="METEOROLOGIA",
                    sit_partida="",
                    sit_chegada="",
                )
            ]
        },
    )

    report = run_raw_data_audit(tmp_path)
    assert report.cancellations_2023_2025.all_five_fields_100pct_null is False
    assert report.cancellations_2023_2025.non_null_counts_domestic_br_di0["justificativa"] == 1
    assert report.cancellations_all_46.all_five_fields_100pct_null is False


@pytest.mark.unit
def test_run_raw_data_audit_raises_on_missing_raw_files(tmp_path: Path) -> None:
    _populate_synthetic_raw_tree(tmp_path)
    missing_rel = vra_relative_path(2026, 10)
    (tmp_path / missing_rel).unlink()

    with pytest.raises(MissingSourceFilesError) as exc_info:
        run_raw_data_audit(tmp_path)
    assert missing_rel in exc_info.value.missing_paths


@pytest.mark.unit
def test_cli_audit_text_json_and_missing_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _populate_synthetic_raw_tree(tmp_path)

    assert cli_main(["--repo-root", str(tmp_path), "audit"]) == 0
    text_out = capsys.readouterr().out
    assert "Empirical Raw-Data Audit" in text_out

    assert cli_main(["--repo-root", str(tmp_path), "audit", "--json"]) == 0
    json_out = capsys.readouterr().out
    parsed = json.loads(json_out)
    assert parsed["metar"]["skyc1_vv_trailing_space_count"] == 2
    assert parsed["cancellations_all_46"]["file_count"] == 46

    (tmp_path / OURAIRPORTS_REL_PATH).unlink()
    exit_code = cli_main(["--repo-root", str(tmp_path), "audit"])
    err_out = capsys.readouterr().err
    assert exit_code != 0
    assert OURAIRPORTS_REL_PATH in err_out
