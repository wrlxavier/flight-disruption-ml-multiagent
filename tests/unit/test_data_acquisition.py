"""Offline unit tests for source-data acquisition, manifest generation, and verification."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from flight_ml.infrastructure.data.acquisition import (
    DownloadError,
    HashConflictError,
    acquire_raw_data,
    is_iem_csv_with_records,
)
from flight_ml.infrastructure.data.cli import main as cli_main
from flight_ml.infrastructure.data.manifest import (
    DEFAULT_MANIFEST_REL_PATH,
    EXPECTED_VRA_MONTHS,
    OURAIRPORTS_REL_PATH,
    OURAIRPORTS_SOURCE_URL,
    ManifestHashDriftError,
    MissingSourceFilesError,
    build_manifest,
    compute_sha256,
    iem_relative_path,
    iem_source_url,
    read_manifest,
    verify_manifest,
    vra_relative_path,
    vra_source_url,
    write_manifest,
)

SAMPLE_AIRPORTS_CSV = (
    "id,ident,type,name,latitude_deg,longitude_deg,elevation_ft,continent,iso_country,"
    "iso_region,municipality,scheduled_service,icao_code,iata_code,gps_code,local_code,"
    "home_link,wikipedia_link,keywords\n"
    "1,SBGR,large_airport,Guarulhos,-23.43,-46.47,2459,SA,BR,BR-SP,Sao Paulo,yes,SBGR,GRU,SBGR,,,\n"
    "2,SBSP,large_airport,Congonhas,-23.62,-46.65,2631,SA,BR,BR-SP,Sao Paulo,yes,SBSP,CGH,SBSP,,,\n"
    "3,SBAC,small_airport,Aracati,-4.56,-37.80,128,SA,BR,BR-CE,Aracati,yes,SBAC,ARX,SBAC,,,\n"
    "4,LPPT,large_airport,Lisbon,38.78,-9.13,374,EU,PT,PT-11,Lisbon,yes,LPPT,LIS,LPPT,,,\n"
)

SAMPLE_VRA_HEADER = (
    "Sigla ICAO Empresa Aérea;Empresa Aérea;Número Voo;Código DI;Código Tipo Linha;"
    "Sigla ICAO Aeroporto Origem;Sigla ICAO Aeroporto Destino;Situação Voo\n"
)
SAMPLE_VRA_ROW = "GLO;GOL;1000;0;N;SBGR;SBSP;REALIZADO\n"
SAMPLE_VRA_WITH_UNAVAILABLE = (
    "GLO;GOL;1000;0;N;SBGR;SBSP;REALIZADO\n"
    "AZU;AZUL;2000;0;N;SBGR;SBAC;REALIZADO\n"
    "TAP;TAP;3000;0;I;SBGR;LPPT;REALIZADO\n"
)

SAMPLE_IEM_HEADER = "station,valid,tmpf,vsby,skyc1,skyl1\n"
SAMPLE_IEM_SBGR = SAMPLE_IEM_HEADER + "SBGR,2023-01-01 00:00,69.80,6.21,BKN,1500.00\n"
SAMPLE_IEM_SBSP = SAMPLE_IEM_HEADER + "SBSP,2023-01-01 00:00,68.00,6.21,FEW,2000.00\n"
SAMPLE_IEM_LPPT = SAMPLE_IEM_HEADER + "LPPT,2023-01-01 00:00,55.00,6.21,CLR,M\n"


@dataclass
class FakeHttpFetcher:
    """In-memory URL-to-bytes fetcher for offline acquisition unit tests."""

    responses: dict[str, bytes]
    failing_urls: set[str] = field(default_factory=set)
    calls: list[str] = field(default_factory=list)

    def download(self, url: str, dest: Path) -> None:
        self.calls.append(url)
        if url in self.failing_urls:
            raise DownloadError(f"Simulated download failure for {url}")
        if url not in self.responses:
            raise DownloadError(f"Unexpected URL in fake fetcher: {url}")
        dest.write_bytes(self.responses[url])


def _populate_minimal_raw_tree(repo_root: Path) -> None:
    """Populate a complete minimal raw tree with all 46 VRA CSVs, airports.csv, and METAR."""
    airports_path = repo_root / OURAIRPORTS_REL_PATH
    airports_path.parent.mkdir(parents=True, exist_ok=True)
    airports_path.write_text(SAMPLE_AIRPORTS_CSV, encoding="utf-8")

    # Unconsumed companion table that must be ignored by build_manifest.
    (airports_path.parent / "runways.csv").write_text(
        "id,airport_ident\n1,SBGR\n",
        encoding="utf-8",
    )

    for year, month in EXPECTED_VRA_MONTHS:
        vra_path = repo_root / vra_relative_path(year, month)
        vra_path.parent.mkdir(parents=True, exist_ok=True)
        vra_path.write_text(
            SAMPLE_VRA_HEADER + f"GLO;GOL;{year}{month:02d};0;N;SBGR;SBSP;REALIZADO\n",
            encoding="utf-8",
        )

    metar_dir = repo_root / "data" / "raw" / "iem_asos_metar"
    metar_dir.mkdir(parents=True, exist_ok=True)
    sbgr_path = metar_dir / "SBGR.csv"
    sbgr_path.write_text(SAMPLE_IEM_SBGR, encoding="utf-8")
    # Non-Brazilian station that must be excluded from data/manifest.json.
    (metar_dir / "LPPT.csv").write_text(SAMPLE_IEM_LPPT, encoding="utf-8")
    # Upstream helper manifest with matching SHA-256 for SBGR.
    (metar_dir / "manifest.json").write_text(
        json.dumps(
            {
                "SBGR": {
                    "downloaded_at_utc": "2026-12-22T19:34:53+00:00",
                    "sha256": compute_sha256(sbgr_path),
                    "status": "ok",
                    "url": iem_source_url("SBGR"),
                }
            }
        ),
        encoding="utf-8",
    )


def _build_complete_fake_responses() -> dict[str, bytes]:
    responses: dict[str, bytes] = {
        OURAIRPORTS_SOURCE_URL: SAMPLE_AIRPORTS_CSV.encode("utf-8"),
        iem_source_url("SBGR"): SAMPLE_IEM_SBGR.encode("utf-8"),
        iem_source_url("SBSP"): SAMPLE_IEM_SBSP.encode("utf-8"),
        iem_source_url("SBAC"): SAMPLE_IEM_HEADER.encode("utf-8"),  # sem_registros
    }
    for year, month in EXPECTED_VRA_MONTHS:
        body = SAMPLE_VRA_HEADER + (
            SAMPLE_VRA_WITH_UNAVAILABLE if (year, month) == (2023, 1) else SAMPLE_VRA_ROW
        )
        responses[vra_source_url(year, month)] = body.encode("utf-8")
    return responses


@pytest.mark.unit
def test_build_and_verify_manifest_filters_to_consumed_brazilian_sources(tmp_path: Path) -> None:
    _populate_minimal_raw_tree(tmp_path)

    manifest = build_manifest(tmp_path)
    paths = [entry.relative_path for entry in manifest.files]

    # 1 airports.csv + 46 VRA CSVs + 1 Brazilian METAR (SBGR) = 48 consumed files.
    assert len(manifest.files) == 48
    assert OURAIRPORTS_REL_PATH in paths
    assert iem_relative_path("SBGR") in paths
    assert iem_relative_path("LPPT") not in paths
    assert "data/raw/ourairports/runways.csv" not in paths
    assert "data/raw/iem_asos_metar/manifest.json" not in paths

    # Upstream downloaded_at_utc is preserved for matching SBGR SHA-256.
    sbgr_entry = manifest.by_path()[iem_relative_path("SBGR")]
    assert sbgr_entry.retrieved_at == "2026-12-22T19:34:53+00:00"

    manifest_path = tmp_path / DEFAULT_MANIFEST_REL_PATH
    write_manifest(manifest, manifest_path)
    reloaded = read_manifest(manifest_path)
    assert reloaded == manifest

    result = verify_manifest(reloaded, tmp_path)
    assert result.ok
    assert result.checked_count == 48
    assert result.failures == ()


@pytest.mark.unit
def test_build_manifest_is_idempotent_and_refuses_silent_hash_drift(tmp_path: Path) -> None:
    _populate_minimal_raw_tree(tmp_path)
    manifest_path = tmp_path / DEFAULT_MANIFEST_REL_PATH

    first = build_manifest(tmp_path)
    write_manifest(first, manifest_path)
    first_bytes = manifest_path.read_bytes()

    second = build_manifest(tmp_path, existing_manifest=read_manifest(manifest_path))
    write_manifest(second, manifest_path)
    assert manifest_path.read_bytes() == first_bytes

    # Mutate one VRA file -> build_manifest must refuse silent hash drift.
    mutated_rel = vra_relative_path(2023, 1)
    (tmp_path / mutated_rel).write_text(SAMPLE_VRA_HEADER + "CHANGED\n", encoding="utf-8")

    with pytest.raises(ManifestHashDriftError) as exc_info:
        build_manifest(tmp_path, existing_manifest=first)
    assert mutated_rel in str(exc_info.value)

    # Explicit opt-in updates the entry cleanly.
    updated = build_manifest(tmp_path, existing_manifest=first, allow_hash_change=True)
    assert updated.by_path()[mutated_rel].sha256 != first.by_path()[mutated_rel].sha256


@pytest.mark.unit
def test_build_manifest_raises_on_missing_required_files(tmp_path: Path) -> None:
    _populate_minimal_raw_tree(tmp_path)
    missing_rel = vra_relative_path(2026, 10)
    (tmp_path / missing_rel).unlink()

    with pytest.raises(MissingSourceFilesError) as exc_info:
        build_manifest(tmp_path)
    assert missing_rel in exc_info.value.missing_paths
    assert missing_rel in str(exc_info.value)


@pytest.mark.unit
def test_verify_manifest_names_missing_and_mismatched_files(tmp_path: Path) -> None:
    _populate_minimal_raw_tree(tmp_path)
    manifest = build_manifest(tmp_path)

    missing_rel = vra_relative_path(2024, 6)
    corrupted_rel = iem_relative_path("SBGR")
    (tmp_path / missing_rel).unlink()
    (tmp_path / corrupted_rel).write_text(SAMPLE_IEM_SBGR + "EXTRA_ROW\n", encoding="utf-8")

    result = verify_manifest(manifest, tmp_path)
    assert not result.ok
    failing_by_path = {failure.relative_path: failure for failure in result.failures}
    assert set(failing_by_path) == {missing_rel, corrupted_rel}
    assert failing_by_path[missing_rel].reason == "missing"
    assert missing_rel in failing_by_path[missing_rel].format_line()
    assert "mismatch" in failing_by_path[corrupted_rel].reason
    assert corrupted_rel in failing_by_path[corrupted_rel].format_line()


@pytest.mark.unit
def test_acquire_raw_data_downloads_missing_skips_existing_and_is_idempotent(
    tmp_path: Path,
) -> None:
    # Pre-place one local VRA file with custom bytes that must NOT be overwritten.
    preplaced_rel = vra_relative_path(2023, 2)
    preplaced_path = tmp_path / preplaced_rel
    preplaced_path.parent.mkdir(parents=True, exist_ok=True)
    preplaced_bytes = (SAMPLE_VRA_HEADER + "PREPLACED;LOCAL;999;0;N;SBGR;SBSP;REALIZADO\n").encode(
        "utf-8"
    )
    preplaced_path.write_bytes(preplaced_bytes)

    fetcher = FakeHttpFetcher(responses=_build_complete_fake_responses())
    first_report = acquire_raw_data(tmp_path, fetcher=fetcher)

    assert first_report.ok
    assert preplaced_rel in first_report.skipped_existing
    assert preplaced_path.read_bytes() == preplaced_bytes
    assert OURAIRPORTS_REL_PATH in first_report.downloaded
    assert iem_relative_path("SBGR") in first_report.downloaded
    assert iem_relative_path("SBSP") in first_report.downloaded
    # SBAC returned header-only (sem_registros): recorded as unavailable, no empty CSV created.
    assert first_report.unavailable_stations == ("SBAC",)
    assert not (tmp_path / iem_relative_path("SBAC")).exists()
    # Non-Brazilian LPPT appearing in VRA international row must never be queried.
    assert iem_source_url("LPPT") not in fetcher.calls

    # Build manifest, then re-run acquisition: must be 100% idempotent with 0 downloads.
    manifest_path = tmp_path / DEFAULT_MANIFEST_REL_PATH
    write_manifest(build_manifest(tmp_path), manifest_path)

    second_fetcher = FakeHttpFetcher(responses=_build_complete_fake_responses())
    second_report = acquire_raw_data(tmp_path, manifest_path=manifest_path, fetcher=second_fetcher)
    assert second_report.ok
    assert second_report.downloaded == ()
    assert second_fetcher.calls == []
    assert len(second_report.skipped_verified) == 49  # 1 airports + 46 VRA + 2 BR METAR


@pytest.mark.unit
def test_acquire_raw_data_never_silently_overwrites_hash_changed_file(tmp_path: Path) -> None:
    _populate_minimal_raw_tree(tmp_path)
    manifest_path = tmp_path / DEFAULT_MANIFEST_REL_PATH
    write_manifest(build_manifest(tmp_path), manifest_path)

    tampered_rel = vra_relative_path(2025, 3)
    tampered_path = tmp_path / tampered_rel
    tampered_bytes = b"tampered-local-bytes\n"
    tampered_path.write_bytes(tampered_bytes)

    fetcher = FakeHttpFetcher(responses=_build_complete_fake_responses())
    with pytest.raises(HashConflictError) as exc_info:
        acquire_raw_data(tmp_path, manifest_path=manifest_path, fetcher=fetcher)

    assert exc_info.value.relative_path == tampered_rel
    assert tampered_rel in str(exc_info.value)
    # Local file must remain untouched (never silently overwritten) and no download triggered.
    assert tampered_path.read_bytes() == tampered_bytes
    assert fetcher.calls == []


@pytest.mark.unit
def test_acquire_raw_data_rejects_downloaded_hash_mismatch_without_corrupt_file(
    tmp_path: Path,
) -> None:
    _populate_minimal_raw_tree(tmp_path)
    manifest_path = tmp_path / DEFAULT_MANIFEST_REL_PATH
    write_manifest(build_manifest(tmp_path), manifest_path)

    missing_rel = vra_relative_path(2025, 11)
    missing_path = tmp_path / missing_rel
    missing_path.unlink()

    responses = _build_complete_fake_responses()
    responses[vra_source_url(2025, 11)] = b"unexpected-remote-revision\n"
    fetcher = FakeHttpFetcher(responses=responses)

    with pytest.raises(HashConflictError) as exc_info:
        acquire_raw_data(tmp_path, manifest_path=manifest_path, fetcher=fetcher)

    assert exc_info.value.relative_path == missing_rel
    assert not missing_path.exists()
    assert not missing_path.with_name(f"{missing_path.name}.part").exists()


@pytest.mark.unit
def test_is_iem_csv_with_records_distinguishes_header_only_from_valid_data(tmp_path: Path) -> None:
    header_only = tmp_path / "SBAC.csv"
    header_only.write_text(SAMPLE_IEM_HEADER, encoding="utf-8")
    assert not is_iem_csv_with_records(header_only)

    with_data = tmp_path / "SBGR.csv"
    with_data.write_text(SAMPLE_IEM_SBGR, encoding="utf-8")
    assert is_iem_csv_with_records(with_data)


@pytest.mark.unit
def test_cli_manifest_verify_and_acquire_exit_codes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _populate_minimal_raw_tree(tmp_path)

    assert cli_main(["--repo-root", str(tmp_path), "manifest"]) == 0
    assert cli_main(["--repo-root", str(tmp_path), "verify"]) == 0
    assert cli_main(["--repo-root", str(tmp_path), "acquire"]) == 0

    # Delete a file -> verify exits non-zero and names the missing file.
    missing_rel = vra_relative_path(2023, 7)
    (tmp_path / missing_rel).unlink()
    capsys.readouterr()

    exit_code = cli_main(["--repo-root", str(tmp_path), "verify"])
    captured = capsys.readouterr()
    assert exit_code != 0
    assert missing_rel in captured.err

    # Corrupt another file -> verify exits non-zero and names both files.
    corrupted_rel = iem_relative_path("SBGR")
    (tmp_path / corrupted_rel).write_text("corrupted\n", encoding="utf-8")
    exit_code = cli_main(["--repo-root", str(tmp_path), "verify"])
    captured = capsys.readouterr()
    assert exit_code != 0
    assert missing_rel in captured.err
    assert corrupted_rel in captured.err
