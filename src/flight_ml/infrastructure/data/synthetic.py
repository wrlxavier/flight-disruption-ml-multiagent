"""Seeded synthetic fixture generator carrying audited real-world data defects.

Produces compact, 100% synthetic ANAC VRA, NOAA/IEM ASOS-METAR, OurAirports, and
Brazilian holiday fixtures using the exact upstream CSV schemas so CI and offline
test suites can exercise the full ingestion, sanitization, audit, split, feature,
and serving pipelines without any real ANAC or IEM record in Git.

No row is ever copied from a real source file:
- Airlines use fictional ICAO codes (``SXA``, ``SXB``, ``SXC``).
- Airports use synthetic IDs (``>= 900001``) and ``Synthetic ...`` names while
  preserving Brazilian hub ICAOs (for metropolitan and ``iso_country == "BR"``
  rules) alongside non-Brazilian ICAOs.
- METAR bulletins are synthetically generated from a seeded PRNG and tagged with
  ``RMK SYNTH`` in the raw ``metar`` field.
- Holiday entries use synthetic labels matching the ``(date, name, country)``
  schema of the pinned ``holidays`` calendar.
"""

from __future__ import annotations

import csv
import random
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from flight_ml.infrastructure.data.manifest import (
    EXPECTED_VRA_MONTHS,
    OURAIRPORTS_REL_PATH,
    iem_relative_path,
    vra_relative_path,
)

DEFAULT_SYNTHETIC_SEED = 20261226
SYNTHETIC_HOLIDAYS_REL_PATH = "data/raw/holidays/br_holidays.csv"
SYNTHETIC_METAR_REMARK = "RMK SYNTH"

VRA_COLUMNS: tuple[str, ...] = (
    "Sigla ICAO Empresa Aérea",
    "Empresa Aérea",
    "Número Voo",
    "Código DI",
    "Código Tipo Linha",
    "Modelo Equipamento",
    "Número de Assentos",
    "Sigla ICAO Aeroporto Origem",
    "Descrição Aeroporto Origem",
    "Partida Prevista",
    "Partida Real",
    "Sigla ICAO Aeroporto Destino",
    "Descrição Aeroporto Destino",
    "Chegada Prevista",
    "Chegada Real",
    "Situação Voo",
    "Justificativa",
    "Referência",
    "Situação Partida",
    "Situação Chegada",
    "Codeshare",
)

IEM_METAR_COLUMNS: tuple[str, ...] = (
    "station",
    "valid",
    "tmpf",
    "dwpf",
    "relh",
    "drct",
    "sknt",
    "p01i",
    "alti",
    "mslp",
    "vsby",
    "gust",
    "skyc1",
    "skyc2",
    "skyc3",
    "skyc4",
    "skyl1",
    "skyl2",
    "skyl3",
    "skyl4",
    "wxcodes",
    "ice_accretion_1hr",
    "ice_accretion_3hr",
    "ice_accretion_6hr",
    "peak_wind_gust",
    "peak_wind_drct",
    "peak_wind_time",
    "feel",
    "metar",
    "snowdepth",
)

OURAIRPORTS_COLUMNS: tuple[str, ...] = (
    "id",
    "ident",
    "type",
    "name",
    "latitude_deg",
    "longitude_deg",
    "elevation_ft",
    "continent",
    "iso_country",
    "iso_region",
    "municipality",
    "scheduled_service",
    "icao_code",
    "iata_code",
    "gps_code",
    "local_code",
    "home_link",
    "wikipedia_link",
    "keywords",
)

HOLIDAY_COLUMNS: tuple[str, ...] = ("date", "name", "country")

SYNTHETIC_AIRLINES: tuple[tuple[str, str], ...] = (
    ("SXA", "SYNTHETIC AIRLINES A"),
    ("SXB", "SYNTHETIC AIRLINES B"),
    ("SXC", "SYNTHETIC AIRLINES C"),
)
SYNTHETIC_AIRLINE_CODES: frozenset[str] = frozenset(code for code, _ in SYNTHETIC_AIRLINES)

_SYNTHETIC_AIRCRAFT: tuple[tuple[str, int], ...] = (
    ("S320", 180),
    ("S738", 186),
    ("S195", 136),
)


@dataclass(frozen=True)
class _SyntheticAirport:
    airport_id: int
    ident: str
    airport_type: str
    name: str
    latitude_deg: float
    longitude_deg: float
    elevation_ft: int
    continent: str
    iso_country: str
    iso_region: str
    municipality: str
    iata_code: str
    has_metar: bool


_SYNTHETIC_AIRPORTS: tuple[_SyntheticAirport, ...] = (
    _SyntheticAirport(
        airport_id=900001,
        ident="SBGR",
        airport_type="large_airport",
        name="Synthetic Guarulhos Hub",
        latitude_deg=-23.43,
        longitude_deg=-46.47,
        elevation_ft=2460,
        continent="SA",
        iso_country="BR",
        iso_region="BR-SP",
        municipality="Sao Paulo",
        iata_code="GRU",
        has_metar=True,
    ),
    _SyntheticAirport(
        airport_id=900002,
        ident="SBSP",
        airport_type="large_airport",
        name="Synthetic Congonhas Hub",
        latitude_deg=-23.63,
        longitude_deg=-46.66,
        elevation_ft=2630,
        continent="SA",
        iso_country="BR",
        iso_region="BR-SP",
        municipality="Sao Paulo",
        iata_code="CGH",
        has_metar=True,
    ),
    _SyntheticAirport(
        airport_id=900003,
        ident="SBKP",
        airport_type="large_airport",
        name="Synthetic Viracopos Hub",
        latitude_deg=-23.01,
        longitude_deg=-47.13,
        elevation_ft=2170,
        continent="SA",
        iso_country="BR",
        iso_region="BR-SP",
        municipality="Campinas",
        iata_code="VCP",
        has_metar=True,
    ),
    _SyntheticAirport(
        airport_id=900004,
        ident="SBRJ",
        airport_type="medium_airport",
        name="Synthetic Santos Dumont Hub",
        latitude_deg=-22.91,
        longitude_deg=-43.16,
        elevation_ft=10,
        continent="SA",
        iso_country="BR",
        iso_region="BR-RJ",
        municipality="Rio de Janeiro",
        iata_code="SDU",
        has_metar=True,
    ),
    _SyntheticAirport(
        airport_id=900005,
        ident="SBGL",
        airport_type="large_airport",
        name="Synthetic Galeao Hub",
        latitude_deg=-22.81,
        longitude_deg=-43.25,
        elevation_ft=30,
        continent="SA",
        iso_country="BR",
        iso_region="BR-RJ",
        municipality="Rio de Janeiro",
        iata_code="GIG",
        has_metar=True,
    ),
    _SyntheticAirport(
        airport_id=900006,
        ident="SBCF",
        airport_type="large_airport",
        name="Synthetic Confins Hub",
        latitude_deg=-19.62,
        longitude_deg=-43.97,
        elevation_ft=2715,
        continent="SA",
        iso_country="BR",
        iso_region="BR-MG",
        municipality="Belo Horizonte",
        iata_code="CNF",
        has_metar=True,
    ),
    _SyntheticAirport(
        airport_id=900007,
        ident="SBMO",
        airport_type="medium_airport",
        name="Synthetic Maceio Airport",
        latitude_deg=-9.51,
        longitude_deg=-35.79,
        elevation_ft=390,
        continent="SA",
        iso_country="BR",
        iso_region="BR-AL",
        municipality="Maceio",
        iata_code="MCZ",
        has_metar=False,
    ),
    _SyntheticAirport(
        airport_id=900008,
        ident="SBJP",
        airport_type="medium_airport",
        name="Synthetic Joao Pessoa Airport",
        latitude_deg=-7.15,
        longitude_deg=-34.95,
        elevation_ft=215,
        continent="SA",
        iso_country="BR",
        iso_region="BR-PB",
        municipality="Joao Pessoa",
        iata_code="JPA",
        has_metar=False,
    ),
    # Brazilian regional airport intentionally without an IEM METAR file (tests metar_missing).
    _SyntheticAirport(
        airport_id=900009,
        ident="SBAC",
        airport_type="medium_airport",
        name="Synthetic Aracati Regional",
        latitude_deg=-4.57,
        longitude_deg=-37.80,
        elevation_ft=130,
        continent="SA",
        iso_country="BR",
        iso_region="BR-CE",
        municipality="Aracati",
        iata_code="ARX",
        has_metar=False,
    ),
    # Non-Brazilian airports to exercise domestic BR filtering in VRA and METAR.
    _SyntheticAirport(
        airport_id=900010,
        ident="SABE",
        airport_type="large_airport",
        name="Synthetic Aeroparque International",
        latitude_deg=-34.56,
        longitude_deg=-58.42,
        elevation_ft=20,
        continent="SA",
        iso_country="AR",
        iso_region="AR-C",
        municipality="Buenos Aires",
        iata_code="AEP",
        has_metar=False,
    ),
    _SyntheticAirport(
        airport_id=900011,
        ident="LPPT",
        airport_type="large_airport",
        name="Synthetic Lisbon International",
        latitude_deg=38.78,
        longitude_deg=-9.13,
        elevation_ft=375,
        continent="EU",
        iso_country="PT",
        iso_region="PT-11",
        municipality="Lisbon",
        iata_code="LIS",
        has_metar=True,
    ),
)

_AIRPORT_BY_IDENT: dict[str, _SyntheticAirport] = {
    airport.ident: airport for airport in _SYNTHETIC_AIRPORTS
}
_BR_DOMESTIC_ROUTES: tuple[tuple[str, str, int], ...] = (
    ("SBGR", "SBRJ", 60),
    ("SBSP", "SBRJ", 60),
    ("SBKP", "SBCF", 75),
    ("SBGR", "SBCF", 75),
    ("SBRJ", "SBGR", 65),
    ("SBGL", "SBSP", 65),
    ("SBCF", "SBGR", 80),
    ("SBGR", "SBAC", 180),
)


@dataclass(frozen=True)
class SyntheticDatasetSummary:
    """Summary of all files and row counts generated by ``generate_synthetic_dataset``."""

    output_dir: Path
    seed: int
    airports_file: str
    holidays_file: str
    vra_files: tuple[str, ...]
    metar_files: tuple[str, ...]
    total_airports: int
    total_holidays: int
    total_vra_rows: int
    total_metar_rows: int


def _format_vra_dt(dt: datetime) -> str:
    return dt.strftime("%d/%m/%Y %H:%M")


def _format_vra_ref(dt: datetime) -> str:
    return dt.strftime("%d/%m/%Y 00:00:00")


def _delay_situation_label(delay_min: int) -> str:
    if delay_min < 0:
        return "Antecipado"
    if delay_min == 0:
        return "Pontual"
    if delay_min < 30:
        return "Atraso < 30"
    if delay_min < 60:
        return "Atraso 30-60"
    if delay_min < 120:
        return "Atraso 60-120"
    if delay_min < 240:
        return "Atraso 120-240"
    return "Atraso > 240"


def _airport_description(icao: str) -> str:
    airport = _AIRPORT_BY_IDENT.get(icao)
    if airport is None:
        return f"SYNTHETIC UNKNOWN AIRPORT - {icao}"
    return (
        f"{airport.name.upper()} - {airport.municipality.upper()} - "
        f"{airport.iso_region} - {airport.iso_country}"
    )


def _airline_name(airline_icao: str) -> str:
    for code, name in SYNTHETIC_AIRLINES:
        if code == airline_icao:
            return name
    return f"SYNTHETIC AIRLINE {airline_icao}"


def _build_vra_row(
    *,
    airline: str,
    flight_num: str,
    di_code: str = "0",
    line_type: str = "N",
    equipment: str = "S320",
    seats: int = 180,
    orig: str = "SBGR",
    dest: str = "SBRJ",
    dep_sched: datetime,
    dur_sched_min: int = 60,
    dep_delay_min: int | None = 0,
    arr_delay_min: int | None = 0,
    status: str = "REALIZADO",
    justificativa: str = "",
    reference_dt: datetime | None = None,
    codeshare: str = "",
) -> dict[str, str]:
    arr_sched = dep_sched + timedelta(minutes=dur_sched_min)
    ref_dt = reference_dt if reference_dt is not None else dep_sched

    if status == "REALIZADO":
        if dep_delay_min is None or arr_delay_min is None:
            raise ValueError("REALIZADO flights require dep_delay_min and arr_delay_min.")
        dep_act = dep_sched + timedelta(minutes=dep_delay_min)
        arr_act = arr_sched + timedelta(minutes=arr_delay_min)
        dep_act_str = _format_vra_dt(dep_act)
        arr_act_str = _format_vra_dt(arr_act)
        sit_partida = _delay_situation_label(dep_delay_min)
        sit_chegada = _delay_situation_label(arr_delay_min)
    else:
        # Matches audited real-world defect: CANCELADO rows carry 100% null on the 5 fields.
        dep_act_str = ""
        arr_act_str = ""
        justificativa = ""
        sit_partida = ""
        sit_chegada = ""

    return {
        "Sigla ICAO Empresa Aérea": airline,
        "Empresa Aérea": _airline_name(airline),
        "Número Voo": flight_num,
        "Código DI": di_code,
        "Código Tipo Linha": line_type,
        "Modelo Equipamento": equipment,
        "Número de Assentos": str(seats),
        "Sigla ICAO Aeroporto Origem": orig,
        "Descrição Aeroporto Origem": _airport_description(orig),
        "Partida Prevista": _format_vra_dt(dep_sched),
        "Partida Real": dep_act_str,
        "Sigla ICAO Aeroporto Destino": dest,
        "Descrição Aeroporto Destino": _airport_description(dest),
        "Chegada Prevista": _format_vra_dt(arr_sched),
        "Chegada Real": arr_act_str,
        "Situação Voo": status,
        "Justificativa": justificativa,
        "Referência": _format_vra_ref(ref_dt),
        "Situação Partida": sit_partida,
        "Situação Chegada": sit_chegada,
        "Codeshare": codeshare,
    }


def _targeted_vra_rows_by_month() -> dict[tuple[int, int], list[dict[str, str]]]:
    """Build deterministic defect, boundary-delay, and split-edge rows per VRA month."""
    rows: dict[tuple[int, int], list[dict[str, str]]] = {}

    def _add(year: int, month: int, row: dict[str, str]) -> None:
        rows.setdefault((year, month), []).append(row)

    # ------------------------------------------------------------------
    # 1. Target boundary delays (clean in-scope rows: 15, 16, 45, 46, 60, 61 min)
    # ------------------------------------------------------------------
    for idx, delay_min in enumerate((15, 16, 45, 46, 60, 61), start=1):
        _add(
            2025,
            2,
            _build_vra_row(
                airline="SXA",
                flight_num=f"81{idx:02d}",
                orig="SBGR",
                dest="SBRJ",
                dep_sched=datetime(2025, 2, 10, 8 + idx, 0),  # noqa: DTZ001
                dur_sched_min=60,
                dep_delay_min=delay_min,
                arr_delay_min=delay_min,
            ),
        )

    # ------------------------------------------------------------------
    # 2. Isolated sanitization-range boundaries (just inside & just outside)
    #    Rules: arr_delay_min in [-120, +2880], dep_delay_min in [-120, +2880],
    #           dur_act_min in [10, 720].
    # ------------------------------------------------------------------
    sanitization_cases: tuple[tuple[str, int, int, int], ...] = (
        # (flight_num, dur_sched_min, dep_delay_min, arr_delay_min)
        # arr_delay_min bounds (dep_delay_min & dur_act_min strictly valid)
        ("8201", 180, -100, -120),  # arr_delay == -120 (valid), dur_act == 160
        ("8202", 180, -100, -121),  # arr_delay == -121 (OUT),   dur_act == 159
        ("8203", 60, 2870, 2880),  # arr_delay == +2880 (valid), dur_act == 70
        ("8204", 60, 2870, 2881),  # arr_delay == +2881 (OUT),   dur_act == 71
        # dep_delay_min bounds (arr_delay_min & dur_act_min strictly valid)
        ("8205", 60, -120, -100),  # dep_delay == -120 (valid),  dur_act == 80
        ("8206", 60, -121, -100),  # dep_delay == -121 (OUT),    dur_act == 81
        ("8207", 90, 2880, 2860),  # dep_delay == +2880 (valid), dur_act == 70
        ("8208", 90, 2881, 2861),  # dep_delay == +2881 (OUT),   dur_act == 70
        # dur_act_min bounds (dep_delay_min & arr_delay_min strictly valid)
        ("8209", 60, 0, -50),  # dur_act == 10 (valid)
        ("8210", 60, 0, -51),  # dur_act == 9  (OUT)
        ("8211", 60, 0, 660),  # dur_act == 720 (valid)
        ("8212", 60, 0, 661),  # dur_act == 721 (OUT)
    )
    for offset, (fnum, dur_sched, dep_d, arr_d) in enumerate(sanitization_cases):
        _add(
            2024,
            6,
            _build_vra_row(
                airline="SXB",
                flight_num=fnum,
                orig="SBSP",
                dest="SBCF",
                dep_sched=datetime(2024, 6, 15, 7 + offset, 0),  # noqa: DTZ001
                dur_sched_min=dur_sched,
                dep_delay_min=dep_d,
                arr_delay_min=arr_d,
            ),
        )

    # ------------------------------------------------------------------
    # 3. Categorical sanitization exclusions (line type, BR country, DI, status)
    # ------------------------------------------------------------------
    # Non-domestic line types ('I' international, 'C' cargo).
    _add(
        2024,
        6,
        _build_vra_row(
            airline="SXC",
            flight_num="8301",
            line_type="I",
            orig="SBGR",
            dest="SABE",
            dep_sched=datetime(2024, 6, 16, 10, 0),  # noqa: DTZ001
            dur_sched_min=180,
            dep_delay_min=5,
            arr_delay_min=5,
        ),
    )
    _add(
        2024,
        6,
        _build_vra_row(
            airline="SXC",
            flight_num="8302",
            line_type="C",
            orig="SBKP",
            dest="SBGR",
            dep_sched=datetime(2024, 6, 16, 11, 0),  # noqa: DTZ001
            dur_sched_min=45,
            dep_delay_min=0,
            arr_delay_min=0,
        ),
    )
    # Non-BR origin, non-BR destination, and unknown ICAO even with line_type == 'N'.
    _add(
        2024,
        6,
        _build_vra_row(
            airline="SXC",
            flight_num="8303",
            line_type="N",
            orig="SBGR",
            dest="SABE",
            dep_sched=datetime(2024, 6, 16, 12, 0),  # noqa: DTZ001
            dur_sched_min=170,
            dep_delay_min=10,
            arr_delay_min=10,
        ),
    )
    _add(
        2024,
        6,
        _build_vra_row(
            airline="SXC",
            flight_num="8304",
            line_type="N",
            orig="SABE",
            dest="SBGR",
            dep_sched=datetime(2024, 6, 16, 13, 0),  # noqa: DTZ001
            dur_sched_min=170,
            dep_delay_min=10,
            arr_delay_min=10,
        ),
    )
    _add(
        2024,
        6,
        _build_vra_row(
            airline="SXC",
            flight_num="8305",
            line_type="N",
            orig="SBGR",
            dest="ZZZZ",
            dep_sched=datetime(2024, 6, 16, 14, 0),  # noqa: DTZ001
            dur_sched_min=90,
            dep_delay_min=5,
            arr_delay_min=5,
        ),
    )
    # Non-zero DI code ('2') on domestic BR REALIZADO flight.
    _add(
        2024,
        6,
        _build_vra_row(
            airline="SXC",
            flight_num="8306",
            di_code="2",
            line_type="N",
            orig="SBGR",
            dest="SBRJ",
            dep_sched=datetime(2024, 6, 16, 15, 0),  # noqa: DTZ001
            dur_sched_min=60,
            dep_delay_min=0,
            arr_delay_min=0,
        ),
    )
    # Non-REALIZADO, non-CANCELADO status ('NÃO INFORMADO').
    _add(
        2024,
        6,
        _build_vra_row(
            airline="SXC",
            flight_num="8307",
            orig="SBGR",
            dest="SBCF",
            dep_sched=datetime(2024, 6, 16, 16, 0),  # noqa: DTZ001
            dur_sched_min=75,
            status="NÃO INFORMADO",
        ),
    )

    # ------------------------------------------------------------------
    # 4. Duplicates: exact duplicate, same-key conflicting duplicate, and
    #    REALIZADO/CANCELADO key collision.
    # ------------------------------------------------------------------
    exact_dup = _build_vra_row(
        airline="SXA",
        flight_num="8401",
        orig="SBGR",
        dest="SBCF",
        dep_sched=datetime(2025, 3, 12, 10, 0),  # noqa: DTZ001
        dur_sched_min=75,
        dep_delay_min=10,
        arr_delay_min=12,
    )
    _add(2025, 3, exact_dup)
    _add(2025, 3, dict(exact_dup))

    # Same flight key (airline, flight_num, orig, dest, dep_sched), different actuals.
    _add(
        2025,
        3,
        _build_vra_row(
            airline="SXB",
            flight_num="8402",
            orig="SBSP",
            dest="SBRJ",
            dep_sched=datetime(2025, 3, 12, 11, 30),  # noqa: DTZ001
            dur_sched_min=60,
            dep_delay_min=5,
            arr_delay_min=8,
            codeshare="SXA/8499",
        ),
    )
    _add(
        2025,
        3,
        _build_vra_row(
            airline="SXB",
            flight_num="8402",
            orig="SBSP",
            dest="SBRJ",
            dep_sched=datetime(2025, 3, 12, 11, 30),  # noqa: DTZ001
            dur_sched_min=60,
            dep_delay_min=15,
            arr_delay_min=20,
            codeshare="",
        ),
    )

    # ------------------------------------------------------------------
    # 5. Cancellations (2023-2025 and 2026) + REALIZADO/CANCELADO collision
    #    + 2024/2025 purge-boundary rows.
    # ------------------------------------------------------------------
    _add(
        2024,
        12,
        _build_vra_row(
            airline="SXA",
            flight_num="8501",
            orig="SBKP",
            dest="SBCF",
            dep_sched=datetime(2024, 12, 14, 6, 0),  # noqa: DTZ001
            dur_sched_min=75,
            status="CANCELADO",
        ),
    )
    # Same-key CANCELADO + REALIZADO collision (mirrors audited M0-08 finding).
    _add(
        2024,
        12,
        _build_vra_row(
            airline="SXC",
            flight_num="8502",
            orig="SBKP",
            dest="SBCF",
            dep_sched=datetime(2024, 12, 14, 6, 55),  # noqa: DTZ001
            dur_sched_min=80,
            status="CANCELADO",
        ),
    )
    _add(
        2024,
        12,
        _build_vra_row(
            airline="SXC",
            flight_num="8502",
            orig="SBKP",
            dest="SBCF",
            dep_sched=datetime(2024, 12, 14, 6, 55),  # noqa: DTZ001
            dur_sched_min=80,
            dep_delay_min=12,
            arr_delay_min=18,
            status="REALIZADO",
        ),
    )
    # International cancellation (excluded from domestic BR DI=='0').
    _add(
        2024,
        12,
        _build_vra_row(
            airline="SXB",
            flight_num="8503",
            line_type="I",
            orig="SBGR",
            dest="SABE",
            dep_sched=datetime(2024, 12, 15, 12, 0),  # noqa: DTZ001
            dur_sched_min=180,
            status="CANCELADO",
        ),
    )
    # Dec 2024 48h purge-window flight arriving in 2025 + out-of-month Jan 2025 row.
    _add(
        2024,
        12,
        _build_vra_row(
            airline="SXA",
            flight_num="8510",
            orig="SBGR",
            dest="SBCF",
            dep_sched=datetime(2024, 12, 31, 23, 30),  # noqa: DTZ001
            dur_sched_min=90,
            dep_delay_min=15,
            arr_delay_min=20,
            reference_dt=datetime(2024, 12, 31, 0, 0),  # noqa: DTZ001
        ),
    )
    _add(
        2024,
        12,
        _build_vra_row(
            airline="SXA",
            flight_num="8511",
            orig="SBGR",
            dest="SBRJ",
            dep_sched=datetime(2025, 1, 1, 0, 30),  # noqa: DTZ001
            dur_sched_min=60,
            dep_delay_min=0,
            arr_delay_min=0,
            reference_dt=datetime(2024, 12, 31, 0, 0),  # noqa: DTZ001
        ),
    )

    # 2025 cancellation for rolling-origin cancellation-rate checks.
    _add(
        2025,
        6,
        _build_vra_row(
            airline="SXB",
            flight_num="8520",
            orig="SBSP",
            dest="SBRJ",
            dep_sched=datetime(2025, 6, 15, 14, 0),  # noqa: DTZ001
            dur_sched_min=60,
            status="CANCELADO",
        ),
    )

    # ------------------------------------------------------------------
    # 6. 2026 holdout cluster (metropolitan backups, evening overnight, fog
    #    alignment, 2026 cancellation, and Oct-2026 out-of-window row).
    # ------------------------------------------------------------------
    for fnum, orig, dest, hour, minute, delay_min in (
        ("8601", "SBSP", "SBRJ", 10, 0, 75),
        ("8602", "SBSP", "SBRJ", 11, 0, 10),  # Exact +1h same-airport backup
        ("8603", "SBGR", "SBGL", 13, 0, 5),  # +3h metropolitan backup
        ("8604", "SBKP", "SBRJ", 16, 0, 0),  # Exact +6h metropolitan backup
        ("8605", "SBGR", "SBCF", 19, 30, 85),  # Evening >= 18h BRT with no same-day backup
    ):
        _add(
            2026,
            6,
            _build_vra_row(
                airline="SXA",
                flight_num=fnum,
                orig=orig,
                dest=dest,
                dep_sched=datetime(2026, 6, 24, hour, minute),  # noqa: DTZ001
                dur_sched_min=60,
                dep_delay_min=delay_min,
                arr_delay_min=delay_min,
            ),
        )

    # 2026 cancellation.
    _add(
        2026,
        10,
        _build_vra_row(
            airline="SXC",
            flight_num="8701",
            orig="SBGR",
            dest="SBRJ",
            dep_sched=datetime(2026, 10, 20, 14, 0),  # noqa: DTZ001
            dur_sched_min=60,
            status="CANCELADO",
        ),
    )
    # Out-of-window rows inside VRA_2026_10.csv (Referência = 31/10/2026,
    # Partida Prevista = 01/11/2026), mirroring the audited Oct/2026 boundary defect.
    _add(
        2026,
        10,
        _build_vra_row(
            airline="SXA",
            flight_num="9901",
            line_type="I",
            orig="SBJP",
            dest="SABE",
            dep_sched=datetime(2026, 11, 1, 3, 0),  # noqa: DTZ001
            dur_sched_min=330,
            dep_delay_min=-5,
            arr_delay_min=-10,
            reference_dt=datetime(2026, 10, 31, 0, 0),  # noqa: DTZ001
        ),
    )
    _add(
        2026,
        10,
        _build_vra_row(
            airline="SXA",
            flight_num="9901",
            di_code="0",
            line_type="N",
            orig="SBMO",
            dest="SBJP",
            dep_sched=datetime(2026, 11, 1, 1, 0),  # noqa: DTZ001
            dur_sched_min=55,
            dep_delay_min=-3,
            arr_delay_min=-8,
            reference_dt=datetime(2026, 10, 31, 0, 0),  # noqa: DTZ001
        ),
    )

    return rows


def _seeded_monthly_vra_rows(
    rng: random.Random,
    year: int,
    month: int,
) -> list[dict[str, str]]:
    """Generate 3 compact seeded clean domestic flights for one calendar month."""
    generated: list[dict[str, str]] = []
    # Include day 15 (overlaps synthetic midyear holiday in June) and non-holiday days.
    days = (5, 15, 22)
    for slot, day in enumerate(days):
        airline_icao, _ = rng.choice(SYNTHETIC_AIRLINES)
        orig, dest, dur_sched = rng.choice(_BR_DOMESTIC_ROUTES)
        equipment, seats = rng.choice(_SYNTHETIC_AIRCRAFT)
        hour = rng.randint(6, 20)
        minute = rng.choice((0, 15, 30, 45))
        dep_delay = rng.choice((-10, -5, 0, 5, 12, 25, 70))
        arr_delay = dep_delay + rng.choice((-5, 0, 5))
        flight_num = f"{8800 + ((year - 2023) * 40) + (month * 3) + slot:04d}"
        generated.append(
            _build_vra_row(
                airline=airline_icao,
                flight_num=flight_num,
                equipment=equipment,
                seats=seats,
                orig=orig,
                dest=dest,
                dep_sched=datetime(year, month, day, hour, minute),  # noqa: DTZ001
                dur_sched_min=dur_sched,
                dep_delay_min=dep_delay,
                arr_delay_min=arr_delay,
            )
        )
    return generated


def _build_metar_row(
    *,
    station: str,
    valid_utc: datetime,
    tmpf: float,
    dwpf: float,
    relh: float,
    drct: float,
    sknt: float,
    alti: float,
    vsby: float,
    skyc1: str = "CLR",
    skyc2: str = "M",
    skyc3: str = "M",
    skyc4: str = "M",
    skyl1: str = "M",
    skyl2: str = "M",
    skyl3: str = "M",
    skyl4: str = "M",
    wxcodes: str = "M",
    gust: str = "M",
    p01i: str = "0.00",
) -> dict[str, str]:
    valid_str = valid_utc.strftime("%Y-%m-%d %H:%M")
    day_hour_min = valid_utc.strftime("%d%H%MZ")
    cloud_token = skyc1.strip() if skyc1 != "M" else "NSC"
    wx_part = f" {wxcodes}" if wxcodes != "M" else ""
    raw_metar = (
        f"{station} {day_hour_min} {int(drct):03d}{int(sknt):02d}KT"
        f"{wx_part} {cloud_token} {SYNTHETIC_METAR_REMARK}"
    )
    return {
        "station": station,
        "valid": valid_str,
        "tmpf": f"{tmpf:.2f}",
        "dwpf": f"{dwpf:.2f}",
        "relh": f"{relh:.2f}",
        "drct": f"{drct:.2f}",
        "sknt": f"{sknt:.2f}",
        "p01i": p01i,
        "alti": f"{alti:.2f}",
        "mslp": "M",
        "vsby": f"{vsby:.2f}",
        "gust": gust,
        "skyc1": skyc1,
        "skyc2": skyc2,
        "skyc3": skyc3,
        "skyc4": skyc4,
        "skyl1": skyl1,
        "skyl2": skyl2,
        "skyl3": skyl3,
        "skyl4": skyl4,
        "wxcodes": wxcodes,
        "ice_accretion_1hr": "M",
        "ice_accretion_3hr": "M",
        "ice_accretion_6hr": "M",
        "peak_wind_gust": "M",
        "peak_wind_drct": "M",
        "peak_wind_time": "M",
        "feel": f"{tmpf:.2f}",
        "metar": raw_metar,
        "snowdepth": "M",
    }


def _generate_metar_rows_for_station(
    rng: random.Random,
    station: str,
) -> list[dict[str, str]]:
    """Build deterministic defect rows + seeded baseline observations for one station."""
    rows: list[dict[str, str]] = []

    if station == "SBGR":
        # 1. Trailing-space 'VV ' dense fog rows (including one missing skyl1 == 'M').
        rows.extend(
            [
                _build_metar_row(
                    station=station,
                    valid_utc=datetime(2024, 6, 15, 9, 0),  # noqa: DTZ001
                    tmpf=57.2,
                    dwpf=57.2,
                    relh=100.0,
                    drct=110.0,
                    sknt=4.0,
                    alti=30.12,
                    vsby=0.12,
                    skyc1="VV ",
                    skyl1="100.00",
                    wxcodes="FG",
                ),
                _build_metar_row(
                    station=station,
                    valid_utc=datetime(2025, 2, 10, 9, 0),  # noqa: DTZ001
                    tmpf=62.6,
                    dwpf=62.6,
                    relh=100.0,
                    drct=130.0,
                    sknt=5.0,
                    alti=30.08,
                    vsby=0.25,
                    skyc1="VV ",
                    skyl1="200.00",
                    wxcodes="BR",
                ),
                _build_metar_row(
                    station=station,
                    valid_utc=datetime(2025, 2, 10, 10, 0),  # noqa: DTZ001
                    tmpf=63.0,
                    dwpf=62.5,
                    relh=98.0,
                    drct=120.0,
                    sknt=3.0,
                    alti=30.09,
                    vsby=0.19,
                    skyc1="VV ",
                    skyl1="M",
                    wxcodes="FG",
                ),
                # 2. Ceilings present ONLY above layer 1 (layers 2, 3, and 4).
                _build_metar_row(
                    station=station,
                    valid_utc=datetime(2025, 2, 10, 11, 0),  # noqa: DTZ001
                    tmpf=66.2,
                    dwpf=60.8,
                    relh=83.0,
                    drct=140.0,
                    sknt=7.0,
                    alti=30.05,
                    vsby=4.35,
                    skyc1="FEW",
                    skyc2="BKN",
                    skyl1="800.00",
                    skyl2="2000.00",
                ),
                _build_metar_row(
                    station=station,
                    valid_utc=datetime(2025, 2, 10, 12, 0),  # noqa: DTZ001
                    tmpf=68.0,
                    dwpf=60.0,
                    relh=76.0,
                    drct=150.0,
                    sknt=8.0,
                    alti=30.03,
                    vsby=6.21,
                    skyc1="FEW",
                    skyc2="SCT",
                    skyc3="OVC",
                    skyl1="800.00",
                    skyl2="1500.00",
                    skyl3="3000.00",
                ),
                _build_metar_row(
                    station=station,
                    valid_utc=datetime(2025, 2, 10, 13, 0),  # noqa: DTZ001
                    tmpf=69.8,
                    dwpf=59.0,
                    relh=68.0,
                    drct=160.0,
                    sknt=9.0,
                    alti=30.01,
                    vsby=6.21,
                    skyc1="FEW",
                    skyc2="SCT",
                    skyc3="SCT",
                    skyc4="BKN",
                    skyl1="800.00",
                    skyl2="1500.00",
                    skyl3="2500.00",
                    skyl4="4200.00",
                ),
                # 3. Layer-1 ceiling and clear sky.
                _build_metar_row(
                    station=station,
                    valid_utc=datetime(2025, 3, 12, 10, 30),  # noqa: DTZ001
                    tmpf=71.6,
                    dwpf=64.4,
                    relh=78.0,
                    drct=180.0,
                    sknt=6.0,
                    alti=30.02,
                    vsby=5.00,
                    skyc1="BKN",
                    skyc2="OVC",
                    skyl1="1200.00",
                    skyl2="2400.00",
                ),
                _build_metar_row(
                    station=station,
                    valid_utc=datetime(2026, 6, 24, 10, 0),  # noqa: DTZ001
                    tmpf=59.0,
                    dwpf=53.6,
                    relh=82.0,
                    drct=100.0,
                    sknt=5.0,
                    alti=30.18,
                    vsby=6.21,
                    skyc1="CLR",
                ),
            ]
        )
    elif station == "SBSP":
        rows.extend(
            [
                _build_metar_row(
                    station=station,
                    valid_utc=datetime(2026, 6, 24, 10, 0),  # noqa: DTZ001
                    tmpf=55.4,
                    dwpf=55.4,
                    relh=100.0,
                    drct=130.0,
                    sknt=4.0,
                    alti=30.20,
                    vsby=0.06,
                    skyc1="VV ",
                    skyl1="100.00",
                    wxcodes="FG",
                ),
                _build_metar_row(
                    station=station,
                    valid_utc=datetime(2024, 6, 15, 8, 0),  # noqa: DTZ001
                    tmpf=60.8,
                    dwpf=57.2,
                    relh=88.0,
                    drct=140.0,
                    sknt=6.0,
                    alti=30.14,
                    vsby=3.11,
                    skyc1="SCT",
                    skyc2="OVC",
                    skyl1="900.00",
                    skyl2="1800.00",
                    wxcodes="BR",
                ),
            ]
        )
    elif station == "LPPT":
        # Non-Brazilian station carrying 'VV ' to test BR-only exclusion.
        rows.append(
            _build_metar_row(
                station=station,
                valid_utc=datetime(2025, 2, 10, 9, 0),  # noqa: DTZ001
                tmpf=54.0,
                dwpf=54.0,
                relh=100.0,
                drct=270.0,
                sknt=6.0,
                alti=30.10,
                vsby=0.20,
                skyc1="VV ",
                skyl1="100.00",
                wxcodes="FG",
            )
        )

    # Seeded baseline observations across 2023-2026 for every station.
    for year in (2023, 2024, 2025, 2026):
        tmpf = round(rng.uniform(58.0, 86.0), 2)
        dwpf = round(tmpf - rng.uniform(2.0, 14.0), 2)
        relh = round(rng.uniform(45.0, 95.0), 2)
        drct = float(rng.randrange(10, 360, 10))
        sknt = float(rng.randint(2, 18))
        alti = round(rng.uniform(29.85, 30.25), 2)
        vsby = rng.choice((1.86, 3.11, 5.00, 6.21))
        skyc1 = rng.choice(("CLR", "FEW", "SCT", "BKN"))
        skyl1 = "M" if skyc1 == "CLR" else f"{rng.choice((1200, 2000, 3500))}.00"
        rows.append(
            _build_metar_row(
                station=station,
                valid_utc=datetime(year, 6, 15, 11, 0),  # noqa: DTZ001
                tmpf=tmpf,
                dwpf=dwpf,
                relh=relh,
                drct=drct,
                sknt=sknt,
                alti=alti,
                vsby=vsby,
                skyc1=skyc1,
                skyl1=skyl1,
            )
        )

    rows.sort(key=lambda r: r["valid"])
    return rows


def _generate_holiday_rows(years: Sequence[int]) -> list[dict[str, str]]:
    """Build deterministic synthetic Brazilian holiday rows matching the calendar schema."""
    templates: tuple[tuple[int, int, str], ...] = (
        (1, 1, "Synthetic New Year Holiday"),
        (5, 1, "Synthetic Labor Holiday"),
        (6, 15, "Synthetic Midyear Holiday"),
        (9, 7, "Synthetic National Day Holiday"),
        (12, 25, "Synthetic Year-End Holiday"),
    )
    rows: list[dict[str, str]] = []
    for year in sorted(set(years)):
        for month, day, name in templates:
            rows.append(
                {
                    "date": f"{year:04d}-{month:02d}-{day:02d}",
                    "name": name,
                    "country": "BR",
                }
            )
    return rows


def _write_csv(
    path: Path,
    columns: Sequence[str],
    rows: Sequence[dict[str, str]],
    *,
    delimiter: str,
    encoding: str = "utf-8",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding=encoding, newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(columns),
            delimiter=delimiter,
            lineterminator="\n",
            extrasaction="raise",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def generate_synthetic_dataset(
    output_dir: Path,
    *,
    seed: int = DEFAULT_SYNTHETIC_SEED,
    months: Sequence[tuple[int, int]] = EXPECTED_VRA_MONTHS,
) -> SyntheticDatasetSummary:
    """Generate a deterministic, byte-reproducible synthetic ``data/raw/`` fixture tree.

    Args:
        output_dir: Root directory where ``data/raw/{ourairports,vra,iem_asos_metar,holidays}``
            will be created.
        seed: Seed for the internal ``random.Random`` instance; identical seeds produce
            byte-identical files.
        months: Sequence of ``(year, month)`` tuples to emit VRA CSVs for (defaults to all
            46 months Jan/2023-Oct/2026 so ``run_raw_data_audit`` and manifest tooling work
            out of the box).

    Returns:
        ``SyntheticDatasetSummary`` detailing all written relative paths and row counts.
    """
    rng = random.Random(seed)
    root = output_dir.resolve()

    # 1. OurAirports synthetic airports.csv (19 upstream columns).
    airport_rows: list[dict[str, str]] = [
        {
            "id": str(airport.airport_id),
            "ident": airport.ident,
            "type": airport.airport_type,
            "name": airport.name,
            "latitude_deg": f"{airport.latitude_deg:.2f}",
            "longitude_deg": f"{airport.longitude_deg:.2f}",
            "elevation_ft": str(airport.elevation_ft),
            "continent": airport.continent,
            "iso_country": airport.iso_country,
            "iso_region": airport.iso_region,
            "municipality": airport.municipality,
            "scheduled_service": "yes",
            "icao_code": airport.ident,
            "iata_code": airport.iata_code,
            "gps_code": airport.ident,
            "local_code": "",
            "home_link": "",
            "wikipedia_link": "",
            "keywords": "",
        }
        for airport in _SYNTHETIC_AIRPORTS
    ]
    _write_csv(
        root / OURAIRPORTS_REL_PATH,
        OURAIRPORTS_COLUMNS,
        airport_rows,
        delimiter=",",
    )

    # 2. ANAC VRA monthly CSVs (21 semicolon-delimited columns).
    targeted_by_month = _targeted_vra_rows_by_month()
    vra_rel_paths: list[str] = []
    total_vra_rows = 0
    for year, month in months:
        month_rows = _seeded_monthly_vra_rows(rng, year, month)
        month_rows.extend(targeted_by_month.get((year, month), []))
        rel_path = vra_relative_path(year, month)
        # Include UTF-8 BOM on VRA_2026_10.csv to exercise BOM handling deterministically.
        encoding = "utf-8-sig" if (year, month) == (2026, 10) else "utf-8"
        _write_csv(
            root / rel_path,
            VRA_COLUMNS,
            month_rows,
            delimiter=";",
            encoding=encoding,
        )
        vra_rel_paths.append(rel_path)
        total_vra_rows += len(month_rows)

    # 3. NOAA/IEM ASOS-METAR station CSVs (30 comma-delimited columns).
    metar_rel_paths: list[str] = []
    total_metar_rows = 0
    for airport in _SYNTHETIC_AIRPORTS:
        if not airport.has_metar:
            continue
        metar_rows = _generate_metar_rows_for_station(rng, airport.ident)
        rel_path = iem_relative_path(airport.ident)
        _write_csv(
            root / rel_path,
            IEM_METAR_COLUMNS,
            metar_rows,
            delimiter=",",
        )
        metar_rel_paths.append(rel_path)
        total_metar_rows += len(metar_rows)

    # 4. Brazilian synthetic holiday calendar CSV.
    years = sorted({year for year, _ in months}) or [2023, 2024, 2025, 2026]
    holiday_rows = _generate_holiday_rows(years)
    _write_csv(
        root / SYNTHETIC_HOLIDAYS_REL_PATH,
        HOLIDAY_COLUMNS,
        holiday_rows,
        delimiter=",",
    )

    return SyntheticDatasetSummary(
        output_dir=root,
        seed=seed,
        airports_file=OURAIRPORTS_REL_PATH,
        holidays_file=SYNTHETIC_HOLIDAYS_REL_PATH,
        vra_files=tuple(vra_rel_paths),
        metar_files=tuple(sorted(metar_rel_paths)),
        total_airports=len(airport_rows),
        total_holidays=len(holiday_rows),
        total_vra_rows=total_vra_rows,
        total_metar_rows=total_metar_rows,
    )
