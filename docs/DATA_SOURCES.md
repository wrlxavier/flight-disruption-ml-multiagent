# Data Sources, Acquisition, and Traceability

Every downstream training metric, calibration curve, holdout score, and replay scenario in `flight-disruption-ml-multiagent` is traced to exact raw source bytes via [`data/manifest.json`](../data/manifest.json) without committing licensed or third-party datasets to Git. Attribution and licensing terms for each upstream dataset live in [`NOTICE.md`](../NOTICE.md).

---

## 1. Consumed Data Sources & Official URLs

| Source | Consumed Scope | Official URL / Template | Format & Encoding | Consumed Files (Current Manifest) |
| --- | --- | --- | --- | --- |
| **ANAC VRA (Voo Regular Ativo)** | 46 monthly flight tables covering **Jan/2023–Oct/2026** | `https://siros.anac.gov.br/siros/registros/diversos/vra/{YYYY}/VRA_{YYYY}_{MM}.csv` (portal: `https://www.gov.br/anac/pt-br/assuntos/dados-e-estatisticas/historico-de-voos`) | Semicolon (`;`) delimited CSV, UTF-8 (with optional BOM); timestamps in BRT | 46 files (`1,179,591,033` bytes / `1,124.95 MiB`) |
| **NOAA / IEM ASOS-METAR** | Hourly/special aviation weather bulletins for **Brazilian stations only** (`iso_country == "BR"` in OurAirports) | `https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station={ICAO}&data=all&year1=2023&month1=1&day1=1&year2=2026&month2=12&day2=23&tz=Etc%2FUTC&format=onlycomma&latlon=no&elev=no&missing=M&trace=T&direct=no` | Comma-delimited CSV, UTF-8; observation timestamps (`valid`) in UTC; missing values encoded as `M` | 101 Brazilian `SB*` stations (`471,545,205` bytes / `449.70 MiB`) |
| **OurAirports** | Aerodrome metadata (`airports.csv` only — used for Brazilian country filtering `iso_country == "BR"`, ICAO mapping, coordinates, elevation, region, and municipality) | `https://davidmegginson.github.io/ourairports-data/airports.csv` (homepage: `https://ourairports.com/data/`) | Comma-delimited CSV, UTF-8 | 1 file (`12,791,881` bytes / `12.20 MiB`) |
| **Brazilian Holiday Calendar** | Brazilian federal statutory holidays (Laws No. 662/1949, 6,802/1980, 10,607/2002, and 14,759/2023) | Pinned Python library [`holidays`](https://github.com/vacanza/holidays) (MIT License) | Python package (`holidays==0.111` locked in `uv.lock`, queried via `holidays.country_holidays("BR", years=...)`) | Pinned library version recorded in `data/manifest.json` (`holiday_calendar`) |

**Total consumed raw files:** `148` files (`1,663,928,119` bytes / `1,586.85 MiB`), all verified by byte size and SHA-256 in [`data/manifest.json`](../data/manifest.json).

### Excluded Local Files
- **OurAirports companion tables** (`countries.csv`, `regions.csv`, `runways.csv`, `navaids.csv`, `airport-frequencies.csv`, `airport-comments.csv`): not consumed by the pipeline and excluded from `data/manifest.json`.
- **Non-Brazilian IEM ASOS-METAR CSVs** (e.g., `LPPT.csv`, `SAEZ.csv`, `SCEL.csv`): excluded from acquisition, `data/manifest.json`, and downstream ingestion because the modeling scope is restricted to Brazilian domestic flights (`Tipo Linha == 'N'`, origin and destination in Brazil).
- **Upstream helper files** (such as a local `data/raw/iem_asos_metar/manifest.json` created by ad-hoc download scripts): read optionally only to preserve original `downloaded_at_utc` timestamps when SHA-256 digests match, never included as a consumed dataset entry or tracked by Git.

---

## 2. Expected Folder Layout

All directories under `data/raw/`, `data/interim/`, and `data/processed/` are git-ignored except for their `.gitkeep` placeholders. Only `data/manifest.json` is committed under `data/`.

```text
data/
├── manifest.json                         # Committed SHA-256 hash manifest (148 consumed files + holidays version)
├── raw/
│   ├── vra/
│   │   ├── .gitkeep
│   │   ├── 2023/VRA_2023_01.csv ... VRA_2023_12.csv   (12 files)
│   │   ├── 2024/VRA_2024_01.csv ... VRA_2024_12.csv   (12 files)
│   │   ├── 2025/VRA_2025_01.csv ... VRA_2025_12.csv   (12 files)
│   │   └── 2026/VRA_2026_01.csv ... VRA_2026_10.csv   (10 files)
│   ├── iem_asos_metar/
│   │   ├── .gitkeep
│   │   └── <BR_ICAO>.csv                              (101 Brazilian SB* station CSVs)
│   └── ourairports/
│       ├── .gitkeep
│       └── airports.csv                               (1 file)
├── interim/
│   └── .gitkeep                          # Sanitized Parquet tables (local only, git-ignored)
└── processed/
    └── .gitkeep                          # Feature matrices and splits (local only, git-ignored)
```

---

## 3. Acquisition, Manual Placement, and Verification Workflow

### Standard Reproducible Acquisition (`make data` + `make verify-data`)
On a clean clone with [`data/manifest.json`](../data/manifest.json) already committed:

```bash
# Download any missing consumed raw files (skips existing files; never overwrites)
make data

# Verify every consumed file exists and matches exact byte size and SHA-256
make verify-data
```

### Pre-Downloaded Local Files (Manual Placement)
If you already have raw files downloaded locally (for example, from an offline archive or manual ANAC portal download):

1. Place the files into the exact folder layout in Section 2:
   - `data/raw/ourairports/airports.csv`
   - `data/raw/vra/{2023..2026}/VRA_YYYY_MM.csv` (all 46 months, Jan/2023–Oct/2026)
   - `data/raw/iem_asos_metar/<ICAO>.csv` for Brazilian stations
2. Run `make data`:
   - Existing files are **skipped without overwriting**.
   - If an existing file matches a path in `data/manifest.json`, its SHA-256 is verified; if the hash differs, `make data` **aborts with a non-zero exit code** naming the file and expected vs. actual digest rather than silently overwriting it.
3. Run `make manifest` to generate or update `data/manifest.json` from the consumed raw inputs on disk:
   - Re-running `make manifest` when hashes are unchanged is byte-for-byte idempotent (existing `retrieved_at` timestamps are preserved).
   - If an existing tracked file's SHA-256 changed on disk, `make manifest` refuses to update silently; intentional updates require running `uv run python -m flight_ml.infrastructure.data.cli manifest --allow-hash-change`.
4. Run `make verify-data`:
   - Exits `0` only when 100% of files listed in `data/manifest.json` exist on disk and match both `size_bytes` and `sha256`.
   - Exits non-zero on any missing file, size mismatch, or SHA-256 mismatch and prints the exact failing relative path(s).

### Re-Discovering Brazilian IEM Stations
When bootstrapping without `data/manifest.json` (or when passing `--discover-stations` to `flight_ml.infrastructure.data.cli acquire`), the downloader intersects Brazilian aerodrome codes from `ourairports/airports.csv` (`iso_country == "BR"`) with origin/destination ICAOs present in the 46 VRA CSVs, then queries IEM ASOS-METAR for each missing station.

---

## 4. Known Availability Failures & Operational Caveats

1. **IEM ASOS-METAR stations without archived bulletins (`sem_registros`):**
   - Out of `245` Brazilian aerodrome ICAO codes appearing in domestic operations and queried against the IEM ASOS archive, **`101` stations (all `SB*`)** returned active METAR CSVs (`status == "ok"`), while **`144` Brazilian stations** returned header-only CSVs with zero observation rows (`sem_registros`).
   - Breakdown of the `144` unavailable Brazilian stations by ICAO prefix:
     - `SB`: `32` regional airports (`SBAC`, `SBAE`, `SBAQ`, `SBBP`, `SBBT`, `SBBZ`, `SBCD`, `SBCM`, `SBCN`, `SBDB`, `SBDO`, `SBEK`, `SBGP`, `SBGU`, `SBGV`, `SBIC`, `SBJA`, `SBJD`, `SBJF`, `SBJI`, `SBLJ`, `SBMD`, `SBMI`, `SBPO`, `SBRD`, `SBSI`, `SBSO`, `SBTB`, `SBTG`, `SBVC`, `SBVG`, `SBZM`)
     - `SD`: `21` stations · `SI`: `9` stations · `SJ`: `3` stations · `SN`: `40` stations · `SS`: `19` stations · `SW`: `20` stations
   - `make data` detects header-only IEM responses (`is_iem_csv_with_records == False`), discards the temporary `.part` file instead of saving an empty CSV, and reports those codes under `unavailable_stations`.
   - Downstream feature engineering explicitly tracks weather unavailability via the `metar_missing` indicator and guardrail warnings rather than imputing silent defaults.
2. **Sparse-bulletin stations:**
   - Some active Brazilian stations have very sparse archives (for example, `SBAA.csv` contains 1 valid METAR observation row across 2023–2026, `402` bytes). They are retained faithfully in `data/manifest.json`; point-in-time `tolerance="2h"` joins handle gaps cleanly via `metar_missing`.
3. **ANAC VRA publication lag and upstream changes:**
   - ANAC publishes VRA monthly files with an approximate **27-day publication lag** and may occasionally revise historical monthly CSVs in place.
   - If upstream ANAC SIROS or OurAirports serves updated bytes whose SHA-256 differs from the committed `data/manifest.json`, `make data` and `make verify-data` fail loudly rather than silently mixing source revisions.
   - Transient HTTP errors (`408`, `429`, `500`, `502`, `503`, `504`) and timeouts are retried with exponential backoff (`3` attempts); persistent failures are reported with the failing relative path and exit non-zero so the affected file can be re-fetched or placed manually.
4. **Git Compliance Invariant:**
   - An automated architecture test (`tests/architecture/test_data_tracking.py`) fails if any file under `data/raw/`, `data/interim/`, or `data/processed/` (except `.gitkeep`) is ever tracked by Git.

---

## 5. Empirical Raw-Data Audit

*(Reserved for `[M0-08]`: raw-level empirical audit results from `make audit` — `skyc1 == 'VV '` count, `skyc2..4`/`skyl2..4` upper-layer ceilings, `VRA_2026_10.csv` out-of-window record `GLO 7756`, and 2023–2025 cancelled flight nullness verification — will be recorded here directly from `data/raw/`.)*
