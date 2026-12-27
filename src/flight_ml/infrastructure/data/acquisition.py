"""Idempotent source-data acquisition with pre-downloaded file support and hash protection.

Downloads missing raw source files (OurAirports ``airports.csv``, 46 monthly
ANAC VRA CSVs, and Brazilian-only NOAA/IEM ASOS-METAR station CSVs) without ever
overwriting existing local files or silently replacing a file whose hash changed
relative to ``data/manifest.json``.
"""

from __future__ import annotations

import csv
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from flight_ml.infrastructure.data.manifest import (
    DEFAULT_MANIFEST_REL_PATH,
    EXPECTED_VRA_MONTHS,
    OURAIRPORTS_REL_PATH,
    OURAIRPORTS_SOURCE_URL,
    SOURCE_ANAC_VRA,
    SOURCE_IEM_ASOS_METAR,
    SOURCE_OURAIRPORTS,
    DataManifest,
    DataManifestError,
    compute_sha256,
    iem_relative_path,
    iem_source_url,
    load_brazilian_icao_codes,
    read_manifest,
    vra_relative_path,
    vra_source_url,
)

_DOWNLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MiB
_RETRYABLE_HTTP_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
_USER_AGENT = "flight-disruption-ml-multiagent/0.1 (+https://github.com/wrlxavier/flight-disruption-ml-multiagent)"


class DownloadError(DataManifestError):
    """Raised when downloading a remote source file fails."""


class HashConflictError(DataManifestError):
    """Raised when an existing or downloaded file's hash conflicts with ``data/manifest.json``."""

    def __init__(self, relative_path: str, expected_sha256: str, actual_sha256: str) -> None:
        self.relative_path = relative_path
        self.expected_sha256 = expected_sha256
        self.actual_sha256 = actual_sha256
        super().__init__(
            f"Refusing to overwrite or accept hash-changed file '{relative_path}': "
            f"expected sha256={expected_sha256}, actual sha256={actual_sha256}"
        )


class HttpFetcher(Protocol):
    """Injectable HTTP downloader interface for offline-testable acquisition."""

    def download(self, url: str, dest: Path) -> None:
        """Stream ``url`` to ``dest``, raising ``DownloadError`` on failure."""


@dataclass(frozen=True)
class UrllibHttpFetcher:
    """Standard-library HTTP fetcher with bounded retries and exponential backoff."""

    timeout_seconds: float = 60.0
    max_retries: int = 3
    backoff_seconds: float = 1.5

    def download(self, url: str, dest: Path) -> None:
        """Download ``url`` into ``dest`` using streaming reads."""
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            request = Request(url, headers={"User-Agent": _USER_AGENT})
            try:
                with urlopen(request, timeout=self.timeout_seconds) as response:
                    status = getattr(response, "status", 200)
                    if status != 200:
                        raise DownloadError(f"HTTP {status} for {url}")
                    with dest.open("wb") as handle:
                        while chunk := response.read(_DOWNLOAD_CHUNK_BYTES):
                            handle.write(chunk)
                return
            except HTTPError as exc:
                last_error = exc
                if exc.code not in _RETRYABLE_HTTP_CODES or attempt == self.max_retries:
                    raise DownloadError(f"HTTP {exc.code} downloading {url}: {exc.reason}") from exc
            except (URLError, TimeoutError, OSError) as exc:
                last_error = exc
                if attempt == self.max_retries:
                    raise DownloadError(f"Failed downloading {url}: {exc}") from exc
            time.sleep(self.backoff_seconds * (2 ** (attempt - 1)))

        raise DownloadError(f"Failed downloading {url}: {last_error}")


@dataclass(frozen=True)
class AcquisitionTarget:
    """Single source file to check or acquire."""

    relative_path: str
    source: str
    source_url: str
    expected_sha256: str | None = None
    station_code: str | None = None


@dataclass(frozen=True)
class AcquisitionReport:
    """Summary of an idempotent ``acquire_raw_data`` execution."""

    downloaded: tuple[str, ...]
    skipped_verified: tuple[str, ...]
    skipped_existing: tuple[str, ...]
    unavailable_stations: tuple[str, ...]
    failed: tuple[tuple[str, str], ...]

    @property
    def ok(self) -> bool:
        """Return True when zero downloads failed."""
        return len(self.failed) == 0


def is_iem_csv_with_records(path: Path) -> bool:
    """Return True if an IEM ASOS CSV contains a valid header and at least one observation row.

    IEM returns a header-only CSV (zero observation rows, known as ``sem_registros``)
    for Brazilian aerodromes without archived METAR bulletins.
    """
    header_found = False
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if not header_found:
                header_found = line.lower().startswith("station,")
                if not header_found:
                    return False
                continue
            return True
    return False


def discover_brazilian_vra_stations(
    vra_dir: Path,
    br_icao_codes: frozenset[str],
) -> list[str]:
    """Extract sorted unique Brazilian ICAO airport codes appearing in local VRA CSVs."""
    discovered: set[str] = set()
    if not vra_dir.is_dir():
        return []

    for csv_path in sorted(vra_dir.glob("*/*.csv")):
        with csv_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
            reader = csv.reader(handle, delimiter=";")
            header = next(reader, None)
            if not header:
                continue
            try:
                orig_idx = header.index("Sigla ICAO Aeroporto Origem")
                dest_idx = header.index("Sigla ICAO Aeroporto Destino")
            except ValueError:
                continue
            max_idx = max(orig_idx, dest_idx)
            for row in reader:
                if len(row) <= max_idx:
                    continue
                orig = row[orig_idx].strip().upper()
                dest = row[dest_idx].strip().upper()
                if orig in br_icao_codes:
                    discovered.add(orig)
                if dest in br_icao_codes:
                    discovered.add(dest)

    return sorted(discovered)


def _acquire_single_target(
    repo_root: Path,
    target: AcquisitionTarget,
    fetcher: HttpFetcher,
    *,
    downloaded: list[str],
    skipped_verified: list[str],
    skipped_existing: list[str],
    unavailable_stations: list[str],
    failed: list[tuple[str, str]],
) -> None:
    abs_path = repo_root / target.relative_path

    if abs_path.is_file():
        if target.expected_sha256 is not None:
            actual_sha256 = compute_sha256(abs_path)
            if actual_sha256 != target.expected_sha256:
                raise HashConflictError(
                    relative_path=target.relative_path,
                    expected_sha256=target.expected_sha256,
                    actual_sha256=actual_sha256,
                )
            skipped_verified.append(target.relative_path)
        else:
            skipped_existing.append(target.relative_path)
        return

    abs_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = abs_path.with_name(f"{abs_path.name}.part")
    try:
        fetcher.download(target.source_url, part_path)
    except DownloadError as exc:
        part_path.unlink(missing_ok=True)
        failed.append((target.relative_path, str(exc)))
        return

    if not part_path.is_file() or part_path.stat().st_size == 0:
        part_path.unlink(missing_ok=True)
        failed.append((target.relative_path, "Downloaded file is empty."))
        return

    if target.source == SOURCE_IEM_ASOS_METAR and not is_iem_csv_with_records(part_path):
        part_path.unlink(missing_ok=True)
        if target.station_code is not None:
            unavailable_stations.append(target.station_code)
        return

    if target.expected_sha256 is not None:
        actual_sha256 = compute_sha256(part_path)
        if actual_sha256 != target.expected_sha256:
            part_path.unlink(missing_ok=True)
            raise HashConflictError(
                relative_path=target.relative_path,
                expected_sha256=target.expected_sha256,
                actual_sha256=actual_sha256,
            )

    os.replace(part_path, abs_path)
    downloaded.append(target.relative_path)


def acquire_raw_data(
    repo_root: Path,
    *,
    manifest_path: Path | None = None,
    discover_stations: bool = False,
    fetcher: HttpFetcher | None = None,
) -> AcquisitionReport:
    """Populate missing raw source files idempotently without overwriting existing files.

    Behavior:
    - Existing local files are never overwritten.
    - If ``data/manifest.json`` exists and records a SHA-256 for an existing file,
      its digest is verified; any mismatch raises ``HashConflictError`` rather
      than silently overwriting or ignoring drift.
    - When ``data/manifest.json`` is present (and ``discover_stations=False``),
      the Brazilian METAR station set is taken directly from the manifest
      (verified against OurAirports ``iso_country == "BR"``). Otherwise stations
      are discovered from the Brazilian airports appearing in the 46 VRA CSVs.
    """
    active_fetcher: HttpFetcher = fetcher if fetcher is not None else UrllibHttpFetcher()
    resolved_manifest_path = (
        manifest_path if manifest_path is not None else repo_root / DEFAULT_MANIFEST_REL_PATH
    )
    existing_manifest: DataManifest | None = (
        read_manifest(resolved_manifest_path) if resolved_manifest_path.is_file() else None
    )
    manifest_by_path = existing_manifest.by_path() if existing_manifest is not None else {}

    downloaded: list[str] = []
    skipped_verified: list[str] = []
    skipped_existing: list[str] = []
    unavailable_stations: list[str] = []
    failed: list[tuple[str, str]] = []

    # 1. OurAirports airports.csv (required to classify Brazilian stations)
    airports_entry = manifest_by_path.get(OURAIRPORTS_REL_PATH)
    airports_target = AcquisitionTarget(
        relative_path=OURAIRPORTS_REL_PATH,
        source=SOURCE_OURAIRPORTS,
        source_url=(
            airports_entry.source_url if airports_entry is not None else OURAIRPORTS_SOURCE_URL
        ),
        expected_sha256=airports_entry.sha256 if airports_entry is not None else None,
    )
    _acquire_single_target(
        repo_root,
        airports_target,
        active_fetcher,
        downloaded=downloaded,
        skipped_verified=skipped_verified,
        skipped_existing=skipped_existing,
        unavailable_stations=unavailable_stations,
        failed=failed,
    )

    # 2. 46 monthly ANAC VRA CSVs (Jan/2023-Oct/2026)
    for year, month in EXPECTED_VRA_MONTHS:
        rel_path = vra_relative_path(year, month)
        vra_entry = manifest_by_path.get(rel_path)
        source_url = vra_entry.source_url if vra_entry is not None else vra_source_url(year, month)
        vra_target = AcquisitionTarget(
            relative_path=rel_path,
            source=SOURCE_ANAC_VRA,
            source_url=source_url,
            expected_sha256=vra_entry.sha256 if vra_entry is not None else None,
        )
        _acquire_single_target(
            repo_root,
            vra_target,
            active_fetcher,
            downloaded=downloaded,
            skipped_verified=skipped_verified,
            skipped_existing=skipped_existing,
            unavailable_stations=unavailable_stations,
            failed=failed,
        )

    # 3. Brazilian-only IEM ASOS-METAR stations
    airports_abs_path = repo_root / OURAIRPORTS_REL_PATH
    if airports_abs_path.is_file():
        br_codes = load_brazilian_icao_codes(airports_abs_path)
        metar_targets: list[AcquisitionTarget] = []

        if existing_manifest is not None and not discover_stations:
            for entry in existing_manifest.files:
                if entry.source != SOURCE_IEM_ASOS_METAR:
                    continue
                station = Path(entry.relative_path).stem.upper()
                if station not in br_codes:
                    continue
                metar_targets.append(
                    AcquisitionTarget(
                        relative_path=entry.relative_path,
                        source=SOURCE_IEM_ASOS_METAR,
                        source_url=entry.source_url,
                        expected_sha256=entry.sha256,
                        station_code=station,
                    )
                )
        else:
            stations = discover_brazilian_vra_stations(
                repo_root / "data" / "raw" / "vra",
                br_codes,
            )
            for station in stations:
                rel_path = iem_relative_path(station)
                iem_entry = manifest_by_path.get(rel_path)
                metar_targets.append(
                    AcquisitionTarget(
                        relative_path=rel_path,
                        source=SOURCE_IEM_ASOS_METAR,
                        source_url=(
                            iem_entry.source_url
                            if iem_entry is not None
                            else iem_source_url(station)
                        ),
                        expected_sha256=iem_entry.sha256 if iem_entry is not None else None,
                        station_code=station,
                    )
                )

        for target in metar_targets:
            _acquire_single_target(
                repo_root,
                target,
                active_fetcher,
                downloaded=downloaded,
                skipped_verified=skipped_verified,
                skipped_existing=skipped_existing,
                unavailable_stations=unavailable_stations,
                failed=failed,
            )

    return AcquisitionReport(
        downloaded=tuple(downloaded),
        skipped_verified=tuple(skipped_verified),
        skipped_existing=tuple(skipped_existing),
        unavailable_stations=tuple(sorted(unavailable_stations)),
        failed=tuple(failed),
    )
