"""Manifest generation, serialization, and SHA-256 verification for raw data sources.

Tracks every consumed raw source file (46 monthly ANAC VRA CSVs, Brazilian-only
IEM ASOS-METAR station CSVs, and OurAirports ``airports.csv``) together with the
pinned ``holidays`` library metadata so downstream metrics remain traceable to
exact source bytes without versioning licensed datasets in Git.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

MANIFEST_SCHEMA_VERSION = 1
DEFAULT_MANIFEST_REL_PATH = "data/manifest.json"

SOURCE_ANAC_VRA = "anac_vra"
SOURCE_IEM_ASOS_METAR = "iem_asos_metar"
SOURCE_OURAIRPORTS = "ourairports"

VRA_BASE_URL = "https://siros.anac.gov.br/siros/registros/diversos/vra"
OURAIRPORTS_REL_PATH = "data/raw/ourairports/airports.csv"
OURAIRPORTS_SOURCE_URL = "https://davidmegginson.github.io/ourairports-data/airports.csv"

IEM_ASOS_BASE_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
IEM_DEFAULT_START_DATE: tuple[int, int, int] = (2023, 1, 1)
IEM_DEFAULT_END_DATE: tuple[int, int, int] = (2026, 12, 23)

HOLIDAYS_PACKAGE_NAME = "holidays"
HOLIDAYS_COUNTRY_CODE = "BR"
HOLIDAYS_LICENSE = "MIT"
HOLIDAYS_PROJECT_URL = "https://github.com/vacanza/holidays"

_HASH_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming buffer

# Expected 46 monthly ANAC VRA files: Jan/2023 through Oct/2026.
EXPECTED_VRA_MONTHS: tuple[tuple[int, int], ...] = tuple(
    (year, month) for year in range(2023, 2027) for month in range(1, 11 if year == 2026 else 13)
)


class DataManifestError(RuntimeError):
    """Base error for source-data manifest operations."""


class MissingSourceFilesError(DataManifestError):
    """Raised when one or more required raw source files are missing."""

    def __init__(self, missing_paths: list[str]) -> None:
        self.missing_paths = tuple(sorted(missing_paths))
        joined = "\n".join(f"  - {path}" for path in self.missing_paths)
        super().__init__(
            f"Missing {len(self.missing_paths)} required raw source file(s):\n{joined}"
        )


class ManifestHashDriftError(DataManifestError):
    """Raised when an existing file's SHA-256 differs from the recorded manifest."""

    def __init__(self, drifted: list[tuple[str, str, str]]) -> None:
        self.drifted = tuple(drifted)
        lines = [
            f"  - {path}: expected {expected}, got {actual}"
            for path, expected, actual in self.drifted
        ]
        joined = "\n".join(lines)
        super().__init__(
            f"Detected SHA-256 drift for {len(self.drifted)} file(s) against existing manifest "
            f"(pass --allow-hash-change to update intentionally):\n{joined}"
        )


def vra_relative_path(year: int, month: int) -> str:
    """Return the canonical repo-relative POSIX path for a monthly VRA CSV."""
    return f"data/raw/vra/{year}/VRA_{year}_{month:02d}.csv"


def vra_source_url(year: int, month: int) -> str:
    """Return the canonical ANAC SIROS download URL for a monthly VRA CSV."""
    return f"{VRA_BASE_URL}/{year}/VRA_{year}_{month:02d}.csv"


def iem_relative_path(station: str) -> str:
    """Return the canonical repo-relative POSIX path for a METAR station CSV."""
    return f"data/raw/iem_asos_metar/{station.upper()}.csv"


def iem_source_url(
    station: str,
    *,
    start_date: tuple[int, int, int] = IEM_DEFAULT_START_DATE,
    end_date: tuple[int, int, int] = IEM_DEFAULT_END_DATE,
) -> str:
    """Return the canonical IEM ASOS-METAR CSV download URL for one station."""
    query = urlencode(
        [
            ("station", station.upper()),
            ("data", "all"),
            ("year1", str(start_date[0])),
            ("month1", str(start_date[1])),
            ("day1", str(start_date[2])),
            ("year2", str(end_date[0])),
            ("month2", str(end_date[1])),
            ("day2", str(end_date[2])),
            ("tz", "Etc/UTC"),
            ("format", "onlycomma"),
            ("latlon", "no"),
            ("elev", "no"),
            ("missing", "M"),
            ("trace", "T"),
            ("direct", "no"),
        ]
    )
    return f"{IEM_ASOS_BASE_URL}?{query}"


def compute_sha256(path: Path) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of a file via streaming reads."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            hasher.update(chunk)
    return hasher.hexdigest()


def _file_mtime_utc_iso(path: Path) -> str:
    mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
    return mtime.replace(microsecond=0).isoformat()


def load_brazilian_icao_codes(airports_csv: Path) -> frozenset[str]:
    """Return all Brazilian aerodrome identifier codes from OurAirports ``airports.csv``.

    Collects stripped non-empty ``ident``, ``icao_code``, and ``gps_code`` values
    for every row where ``iso_country == "BR"``.
    """
    codes: set[str] = set()
    with airports_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if (row.get("iso_country") or "").strip().upper() != "BR":
                continue
            for column in ("ident", "icao_code", "gps_code"):
                value = (row.get(column) or "").strip().upper()
                if value:
                    codes.add(value)
    return frozenset(codes)


def _load_iem_upstream_metadata(metar_dir: Path) -> dict[str, dict[str, Any]]:
    """Read optional upstream ``iem_asos_metar/manifest.json`` if present locally."""
    upstream_path = metar_dir / "manifest.json"
    if not upstream_path.is_file():
        return {}
    raw = json.loads(upstream_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {}
    result: dict[str, dict[str, Any]] = {}
    for station, meta in raw.items():
        if isinstance(station, str) and isinstance(meta, dict):
            result[station.upper()] = meta
    return result


def get_installed_holiday_calendar_source() -> HolidayCalendarSource:
    """Inspect the installed ``holidays`` package version for manifest lineage."""
    version = importlib.metadata.version(HOLIDAYS_PACKAGE_NAME)
    return HolidayCalendarSource(
        source_type="python_package",
        package=HOLIDAYS_PACKAGE_NAME,
        version=version,
        country=HOLIDAYS_COUNTRY_CODE,
        license=HOLIDAYS_LICENSE,
        url=HOLIDAYS_PROJECT_URL,
    )


@dataclass(frozen=True)
class HolidayCalendarSource:
    """Lineage record for the pinned Brazilian holiday calendar source."""

    source_type: str
    package: str
    version: str
    country: str
    license: str
    url: str

    def to_dict(self) -> dict[str, str]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "country": self.country,
            "license": self.license,
            "package": self.package,
            "source_type": self.source_type,
            "url": self.url,
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HolidayCalendarSource:
        """Deserialize from a parsed JSON dictionary."""
        return cls(
            source_type=str(data["source_type"]),
            package=str(data["package"]),
            version=str(data["version"]),
            country=str(data["country"]),
            license=str(data["license"]),
            url=str(data["url"]),
        )


@dataclass(frozen=True)
class ManifestFileEntry:
    """Hash and provenance record for a single consumed raw source file."""

    relative_path: str
    source: str
    source_url: str
    retrieved_at: str
    size_bytes: int
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "relative_path": self.relative_path,
            "retrieved_at": self.retrieved_at,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "source": self.source,
            "source_url": self.source_url,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ManifestFileEntry:
        """Deserialize from a parsed JSON dictionary."""
        return cls(
            relative_path=str(data["relative_path"]),
            source=str(data["source"]),
            source_url=str(data["source_url"]),
            retrieved_at=str(data["retrieved_at"]),
            size_bytes=int(data["size_bytes"]),
            sha256=str(data["sha256"]),
        )


@dataclass(frozen=True)
class DataManifest:
    """Top-level hash manifest for all consumed raw datasets."""

    schema_version: int
    holiday_calendar: HolidayCalendarSource
    files: tuple[ManifestFileEntry, ...]

    def by_path(self) -> dict[str, ManifestFileEntry]:
        """Index manifest entries by repo-relative POSIX path."""
        return {entry.relative_path: entry for entry in self.files}

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a deterministic JSON-compatible dictionary."""
        sorted_entries = sorted(self.files, key=lambda e: e.relative_path)
        return {
            "files": [entry.to_dict() for entry in sorted_entries],
            "holiday_calendar": self.holiday_calendar.to_dict(),
            "schema_version": self.schema_version,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DataManifest:
        """Deserialize from a parsed JSON dictionary."""
        raw_files = data.get("files")
        if not isinstance(raw_files, list):
            raise DataManifestError("Manifest 'files' field must be a list.")
        raw_holidays = data.get("holiday_calendar")
        if not isinstance(raw_holidays, dict):
            raise DataManifestError("Manifest 'holiday_calendar' field must be an object.")
        entries = tuple(ManifestFileEntry.from_dict(item) for item in raw_files)
        return cls(
            schema_version=int(data["schema_version"]),
            holiday_calendar=HolidayCalendarSource.from_dict(raw_holidays),
            files=entries,
        )


@dataclass(frozen=True)
class VerificationFailure:
    """Single missing-file, byte-size, or SHA-256 verification failure."""

    relative_path: str
    reason: str
    expected_sha256: str
    actual_sha256: str | None = None
    expected_size: int | None = None
    actual_size: int | None = None

    def format_line(self) -> str:
        """Render a clear single-line diagnostic naming the failing file."""
        if self.reason == "missing":
            return f"MISSING {self.relative_path} (expected sha256={self.expected_sha256})"
        return (
            f"MISMATCH {self.relative_path} ({self.reason}): "
            f"expected size={self.expected_size} sha256={self.expected_sha256}, "
            f"actual size={self.actual_size} sha256={self.actual_sha256}"
        )


@dataclass(frozen=True)
class VerificationResult:
    """Summary of verifying every file listed in a ``DataManifest``."""

    checked_count: int
    failures: tuple[VerificationFailure, ...]

    @property
    def ok(self) -> bool:
        """Return True when every manifest entry exists and matches size and SHA-256."""
        return len(self.failures) == 0


def read_manifest(path: Path) -> DataManifest:
    """Read and parse a ``data/manifest.json`` file."""
    if not path.is_file():
        raise DataManifestError(f"Manifest file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise DataManifestError(f"Manifest root must be a JSON object: {path}")
    return DataManifest.from_dict(payload)


def write_manifest(manifest: DataManifest, path: Path) -> None:
    """Write ``data/manifest.json`` atomically with deterministic formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n"
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(serialized, encoding="utf-8")
    os.replace(tmp_path, path)


def build_manifest(
    repo_root: Path,
    *,
    existing_manifest: DataManifest | None = None,
    allow_hash_change: bool = False,
    require_brazilian_metar: bool = True,
) -> DataManifest:
    """Generate a ``DataManifest`` from the expected consumed raw inputs under ``repo_root``.

    Consumed raw inputs:
    1. ``data/raw/ourairports/airports.csv`` (only consumed OurAirports table)
    2. All 46 monthly ANAC VRA CSVs (Jan/2023-Oct/2026)
    3. All Brazilian-station CSVs under ``data/raw/iem_asos_metar/*.csv`` whose
       station stem appears in OurAirports with ``iso_country == "BR"``
       (non-Brazilian CSVs and helper files are intentionally excluded).

    Preserves ``retrieved_at`` from ``existing_manifest`` whenever a file's
    SHA-256 is unchanged so re-running is idempotent. Refuses silent hash drift
    unless ``allow_hash_change=True``.
    """
    existing_by_path = existing_manifest.by_path() if existing_manifest is not None else {}

    missing: list[str] = []
    airports_path = repo_root / OURAIRPORTS_REL_PATH
    if not airports_path.is_file():
        missing.append(OURAIRPORTS_REL_PATH)

    vra_targets: list[tuple[str, str]] = []
    for year, month in EXPECTED_VRA_MONTHS:
        rel_path = vra_relative_path(year, month)
        if not (repo_root / rel_path).is_file():
            missing.append(rel_path)
        else:
            vra_targets.append((rel_path, vra_source_url(year, month)))

    if missing:
        raise MissingSourceFilesError(missing)

    br_codes = load_brazilian_icao_codes(airports_path)
    metar_dir = repo_root / "data" / "raw" / "iem_asos_metar"
    upstream_iem = _load_iem_upstream_metadata(metar_dir)

    metar_files: list[tuple[str, str, Path]] = []
    if metar_dir.is_dir():
        for csv_path in sorted(metar_dir.glob("*.csv")):
            station = csv_path.stem.upper()
            if station not in br_codes:
                continue
            metar_files.append((iem_relative_path(station), station, csv_path))

    if require_brazilian_metar and not metar_files:
        raise MissingSourceFilesError(["data/raw/iem_asos_metar/<BR_STATION>.csv"])

    candidates: list[tuple[str, str, str, Path, str | None]] = [
        (OURAIRPORTS_REL_PATH, SOURCE_OURAIRPORTS, OURAIRPORTS_SOURCE_URL, airports_path, None),
        *[
            (rel_path, SOURCE_ANAC_VRA, url, repo_root / rel_path, None)
            for rel_path, url in vra_targets
        ],
        *[
            (rel_path, SOURCE_IEM_ASOS_METAR, iem_source_url(station), csv_path, station)
            for rel_path, station, csv_path in metar_files
        ],
    ]

    entries: list[ManifestFileEntry] = []
    drifted: list[tuple[str, str, str]] = []

    for rel_path, source, default_url, abs_path, station_code in candidates:
        size_bytes = abs_path.stat().st_size
        sha256 = compute_sha256(abs_path)
        previous = existing_by_path.get(rel_path)

        if previous is not None and previous.sha256 != sha256 and not allow_hash_change:
            drifted.append((rel_path, previous.sha256, sha256))
            continue

        if previous is not None and previous.sha256 == sha256:
            retrieved_at = previous.retrieved_at
            source_url = previous.source_url
        else:
            source_url = default_url
            retrieved_at = _file_mtime_utc_iso(abs_path)
            if station_code is not None and station_code in upstream_iem:
                upstream_meta = upstream_iem[station_code]
                if upstream_meta.get("sha256") == sha256:
                    upstream_ts = upstream_meta.get("downloaded_at_utc")
                    if isinstance(upstream_ts, str) and upstream_ts.strip():
                        retrieved_at = upstream_ts.strip()
                    upstream_url = upstream_meta.get("url")
                    if isinstance(upstream_url, str) and upstream_url.strip():
                        source_url = upstream_url.strip()

        entries.append(
            ManifestFileEntry(
                relative_path=rel_path,
                source=source,
                source_url=source_url,
                retrieved_at=retrieved_at,
                size_bytes=size_bytes,
                sha256=sha256,
            )
        )

    if drifted:
        raise ManifestHashDriftError(drifted)

    entries.sort(key=lambda entry: entry.relative_path)
    return DataManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        holiday_calendar=get_installed_holiday_calendar_source(),
        files=tuple(entries),
    )


def verify_manifest(manifest: DataManifest, repo_root: Path) -> VerificationResult:
    """Verify every file listed in ``manifest`` exists and matches size and SHA-256."""
    failures: list[VerificationFailure] = []
    for entry in manifest.files:
        abs_path = repo_root / entry.relative_path
        if not abs_path.is_file():
            failures.append(
                VerificationFailure(
                    relative_path=entry.relative_path,
                    reason="missing",
                    expected_sha256=entry.sha256,
                    expected_size=entry.size_bytes,
                )
            )
            continue

        actual_size = abs_path.stat().st_size
        actual_sha256 = compute_sha256(abs_path)
        size_matches = actual_size == entry.size_bytes
        hash_matches = actual_sha256 == entry.sha256

        if not size_matches or not hash_matches:
            if not size_matches and not hash_matches:
                reason = "size_and_hash_mismatch"
            elif not hash_matches:
                reason = "hash_mismatch"
            else:
                reason = "size_mismatch"
            failures.append(
                VerificationFailure(
                    relative_path=entry.relative_path,
                    reason=reason,
                    expected_sha256=entry.sha256,
                    actual_sha256=actual_sha256,
                    expected_size=entry.size_bytes,
                    actual_size=actual_size,
                )
            )

    return VerificationResult(
        checked_count=len(manifest.files),
        failures=tuple(failures),
    )
