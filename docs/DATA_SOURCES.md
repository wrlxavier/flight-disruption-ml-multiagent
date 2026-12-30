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

All empirical raw-data findings cited in [`docs/SCOPE.md`](SCOPE.md) are reproduced directly from `data/raw/` (requiring no pre-built `data/interim/` Parquet files) via:

```bash
make audit
# Machine-readable JSON output:
uv run python -m flight_ml.infrastructure.data.cli audit --json
```

All figures below were measured directly against the manifest-verified raw files (`data/manifest.json`) using Brazilian aerodrome classification from `data/raw/ourairports/airports.csv` (`9,815` Brazilian `ident`/`icao_code`/`gps_code` codes with `iso_country == "BR"`).

### 5.1 METAR Vertical Visibility (`skyc1 == 'VV '`) & Cloud Layers (`skyc1..4` / `skyl1..4`)
- **Files computed over:** `101` Brazilian IEM ASOS-METAR CSVs under `data/raw/iem_asos_metar/<BR_ICAO>.csv` (`2,803,937` total observation rows). `23` non-Brazilian CSVs present locally in `data/raw/iem_asos_metar/` are excluded via OurAirports `iso_country == "BR"`, matching `data/manifest.json`.
- **Vertical visibility (`VV `) trailing whitespace:**
  - `skyc1 == 'VV '` (exact literal match with trailing space): **`12,843`** rows (**exact match** to the v1 reference `12,843` in `iem_metar_br.parquet`).
  - `skyc1.strip() == 'VV'`: **`12,843`** rows (`100%` of vertical-visibility records carry a trailing space; `0` rows have `'VV'` without trailing space; `0` rows have `VV` in `skyc2..4`).
  - **Sanitization requirement:** `.str.strip_chars()` MUST be applied to `skyc1..4` before computing `ceiling_ft` so dense-fog vertical visibility observations are never dropped.
- **Cloud-layer population (`skyc1..4` / `skyl1..4`, non-empty and `!= 'M'`):**

| Layer | `skyc` Populated Rows | `skyl` Populated Rows |
| --- | ---: | ---: |
| Layer 1 (`skyc1` / `skyl1`) | `1,979,629` | `1,917,749` |
| Layer 2 (`skyc2` / `skyl2`) | `965,088` | `963,463` |
| Layer 3 (`skyc3` / `skyl3`) | `282,079` | `280,361` |
| Layer 4 (`skyc4` / `skyl4`) | `30,334` | `29,504` |

- **Operational ceilings (`BKN`, `OVC`, or `VV` after stripping whitespace):**
  - Any layer (`1..4`): **`964,195`** rows (`964,188` with a valid non-`M` `skyl` height; `5` rows at layer 1 and `2` rows at layers 2–4 carry a ceiling code with missing `skyl == 'M'`).
  - Layer 1 ceiling present: **`487,458`** rows (`487,453` with valid `skyl1`).
  - Ceiling exists **only above layer 1** (layer 1 is not `BKN`/`OVC`/`VV`, while at least one of layers `2..4` is): **`476,737`** rows (**`49.44%`** of all ceiling observations and **`17.00%`** of all METAR rows; `476,735` with valid non-`M` `skyl`).
  - Breakdown of upper-only ceilings by lowest ceiling layer: **layer 2 = `369,564`**, **layer 3 = `96,279`**, **layer 4 = `10,894`**.
  - **Sanitization requirement:** retaining only `skyc1`/`skyl1` misses nearly half (`49.44%`) of all operational ceilings; ingestion MUST retain `skyc1..4` and `skyl1..4` and compute `ceiling_ft` as the lowest valid `BKN`/`OVC`/`VV` layer.

### 5.2 Out-of-Window Record in `VRA_2026_10.csv`
- **Files computed over:** `1` file — `data/raw/vra/2026/VRA_2026_10.csv` (`87,130` data rows).
- **Finding:** `18` raw rows in `VRA_2026_10.csv` have `Partida Prevista` in November 2026 (`01/11/2026` or `02/11/2026`) because ANAC groups multi-leg flights by `Referência = 31/10/2026 00:00:00`. Restricting to in-scope domestic Brazilian `DI == '0'` flights (`Código Tipo Linha == 'N'`, origin and destination in Brazil via OurAirports, `Código DI == '0'`), **exactly `1` out-of-window record** exists:
  - **CSV line `53,064`:** `GLO 7756`, `SBMO -> SBJP`, `Partida Prevista = 01/11/2026 01:00` (`2026-11-01 01:00:00` BRT), `Código DI = 0`, `Código Tipo Linha = N`, `Situação Voo = REALIZADO`, `Referência = 31/10/2026 00:00:00`.
  - *(For context, its paired international leg `GLO 7756`, `SBJP -> SABE`, `Código Tipo Linha = I`, `Partida Prevista = 01/11/2026 02:50`, appears immediately above on line `53,063`.)*
- **Causal split requirement:** temporal splits and the 2026 holdout boundary MUST filter strictly by the parsed `dep_sched` timestamp, never by monthly CSV filename.

### 5.3 Cancelled Flights & 5-Field Nullness Audit (2023–2025 vs. Jan–Oct/2026 vs. All 46 CSVs)
[`docs/SCOPE.md`](SCOPE.md) cites `46` raw VRA CSVs (Jan/2023–Oct/2026) alongside the `2023–2025` cancelled-flight reference count (`60,697`). The table below explicitly separates the three file sets so no count is ambiguous:

| Period / Scope | Files Computed Over | All Raw `CANCELADO` | Domestic BR `DI == '0'` `CANCELADO` (Raw) | Same-Key `CANCELADO` Dups | `REALIZADO`/`CANCELADO` Collisions | Domestic BR `DI == '0'` `CANCELADO` (Dedup) | 5 Checked Fields 100% Null? |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| **2023–2025** | `36` CSVs (`VRA_2023_01.csv` .. `VRA_2025_12.csv`) | `119,564` | `60,700` | `0` | `3` | **`60,697`** *(v1 ref: `60,697`)* | **YES (`0` non-null)** |
| **Jan–Oct/2026** | `10` CSVs (`VRA_2026_01.csv` .. `VRA_2026_10.csv`) | `26,591` | `11,793` | `0` | `0` | **`11,793`** | **YES (`0` non-null)** |
| **Jan/2023–Oct/2026 (All)** | `46` CSVs (`VRA_2023_01.csv` .. `VRA_2026_10.csv`) | `146,155` | `72,493` | `0` | `3` | **`72,490`** | **YES (`0` non-null)** |

- **Nullness verification across all 5 checked fields:** `Justificativa` (`justificativa`), `Situação Partida` (`sit_partida`), `Situação Chegada` (`sit_chegada`), `Partida Real` (`dep_act`), and `Chegada Real` (`arr_act`) have **`0` non-null values (100% null)** on all `CANCELADO` rows across the `36` CSVs (2023–2025), the `10` CSVs (Jan–Oct/2026), and all `46` CSVs combined — both before and after domestic BR `DI == '0'` filtering.
- **Reconciliation of `60,700` raw vs. `60,697` v1 reference (exact 3-row difference):**
  - Across the `36` raw VRA CSVs for 2023–2025, `60,700` raw rows satisfy `Situação Voo == 'CANCELADO'`, `Código Tipo Linha == 'N'`, origin/destination in Brazil, and `Código DI == '0'`.
  - Exactly **`3`** of those `CANCELADO` rows share the identical flight key `(airline, flight_number, orig, dest, dep_sched)` with a `REALIZADO` row in the same monthly file:
    1. `AZU 9030` (`SBKP -> SBCF`, `14/12/2024 06:55`): `CANCELADO` at `VRA_2024_12.csv:16237` vs. `REALIZADO` at `VRA_2024_12.csv:17078`.
    2. `AZU 9103` (`SBCF -> SBMO`, `19/07/2025 03:15`): `CANCELADO` at `VRA_2025_07.csv:18836` vs. `REALIZADO` at `VRA_2025_07.csv:19591`.
    3. `AZU 9103` (`SBCF -> SBMO`, `26/07/2025 03:05`): `CANCELADO` at `VRA_2025_07.csv:24608` vs. `REALIZADO` at `VRA_2025_07.csv:25366`.
  - Removing those `3` flights that actually operated (`REALIZADO` takes precedence over `CANCELADO` under deterministic flight-key deduplication) reproduces the v1 reference count of **`60,697`** exactly. Zero `REALIZADO`/`CANCELADO` collisions occur in the `10` Jan–Oct/2026 CSVs.

---

## 6. Synthetic CI Fixtures (`M0-09`)

To let CI and offline test suites exercise the full ingestion, sanitization, empirical audit, temporal split, feature, and serving pipelines without committing any real ANAC, IEM, or OurAirports record to Git, [`src/flight_ml/infrastructure/data/synthetic.py`](../src/flight_ml/infrastructure/data/synthetic.py) provides a pure-stdlib, seeded fixture generator:

```bash
uv run python -m flight_ml.infrastructure.data.cli synthetic --output /tmp/synth-fixtures --seed 20261226
```

### Properties & Embedded Defects
- **Exact upstream schemas:** emits semicolon-delimited 21-column ANAC VRA monthly CSVs (`data/raw/vra/{YYYY}/VRA_{YYYY}_{MM}.csv`, including UTF-8 BOM on `VRA_2026_10.csv`), 30-column comma-delimited IEM ASOS-METAR CSVs (`data/raw/iem_asos_metar/<STATION>.csv`), 19-column OurAirports `airports.csv`, and 3-column synthetic Brazilian holiday fixtures (`data/raw/holidays/br_holidays.csv`).
- **Byte-identical reproducibility:** identical seeds produce byte-for-byte identical trees across runs; fixtures are generated on demand under temporary test directories (via the `synthetic_raw_dataset` pytest fixture) and are never tracked in Git under `data/raw/`.
- **Zero-copy provenance:** every record is constructed programmatically from fictional airlines (`SXA`, `SXB`, `SXC`), synthetic airport IDs (`>= 900001`) and names, `RMK SYNTH` METAR remarks, and synthetic holiday labels.
- **Carried defects & boundaries:** trailing-space `skyc1 == 'VV '` (including missing `skyl1 == 'M'`), operational ceilings present only in layers `2`, `3`, and `4`, non-Brazilian station exclusion (`LPPT.csv`), missing-METAR Brazilian airport (`SBAC`), out-of-window rows inside `VRA_2026_10.csv` (`Partida Prevista = 01/11/2026 01:00`) and `VRA_2024_12.csv`, 100%-null `CANCELADO` flights, exact and same-key duplicates, a `REALIZADO`/`CANCELADO` key collision, isolated values just inside and just outside every sanitization range (`arr_delay_min`/`dep_delay_min` at `-121`/`-120`/`+2880`/`+2881`, `dur_act_min` at `9`/`10`/`720`/`721`, plus non-`N`, non-BR, non-`0` DI, and non-`REALIZADO` rows), and clean target boundary delays of **`15`**, **`16`**, **`45`**, **`46`**, **`60`**, and **`61`** minutes.

---

## 7. VRA Sanitization, Deduplication Rule & Row-Count Funnel (`M1-01`)

ANAC VRA monthly CSVs are sanitized deterministically with Polars via [`src/flight_ml/infrastructure/data/vra_sanitizer.py`](../src/flight_ml/infrastructure/data/vra_sanitizer.py):

```bash
make sanitize-vra
# Machine-readable funnel JSON:
uv run python -m flight_ml.infrastructure.data.cli sanitize-vra --json
```

All outputs are written atomically to git-ignored `data/interim/`:
- `data/interim/vra_clean.parquet` — clean operated population for ML modeling, targets, and causal network features.
- `data/interim/vra_scheduled.parquet` — full domestic regular scheduled population (including `CANCELADO` flights, intentionally omitting `dep_act_utc`, `arr_act_utc`, `dep_delay_min`, `arr_delay_min`, and `dur_act_min`) for blind 2026 replay, backup flight search, and historical cancellation rates without hindsight bias.
- `data/interim/vra_sanitization_funnel.json` — per-rule row-count funnel and SHA-256 DataFrame content hashes.

### 7.1 Uniform BRT $\to$ UTC Conversion
Brazil abolished daylight saving time in 2019 (Decree No. 9,772/2019), so all 2023–2026 ANAC VRA timestamps observe UTC−03:00 uniformly. Every VRA timestamp (`dep_sched_utc`, `arr_sched_utc`, `dep_act_utc`, `arr_act_utc`) is converted from tz-naive BRT to `Datetime("us", "UTC")` through a single function: `brt_to_utc()` (`+3 h` offset followed by `"UTC"` timezone tagging).

### 7.2 Deterministic Deduplication Key & Tie-Break Rule
- **Deduplication key:** `(airline_icao, flight_number, origin_icao, dest_icao, dep_sched_utc)` (materialized as `flight_key = "<airline>_<flight_number>_<orig>_<dest>_<YYYYMMDDTHHMMZ>"`).
- **Tie-break rule (content-only, invariant to input file or row order):**
  1. **Flight status:** `REALIZADO` (`rank 0`) beats `CANCELADO` (`rank 1`), resolving the `3` audited `REALIZADO`/`CANCELADO` collisions in 2023–2025 consistently across both tables.
  2. **Numeric range validity:** rows whose `dep_delay_min` (`[-120, +2880]`), `arr_delay_min` (`[-120, +2880]`), and `dur_act_min` (`[10, 720]`) are all valid (`rank 0`) beat out-of-range or null-actual rows (`rank 1`).
  3. **Metadata completeness:** higher non-null count across `(dep_act_utc, arr_act_utc, codeshare, equipment_model, seat_count, justification, reference_date)`.
  4. **Lexical tie-breaker (ascending, `nulls_last=True`):** `(reference_date, arr_sched_utc, dep_act_utc, arr_act_utc, equipment_model, seat_count, codeshare, airline_name)`.
- Both output tables are deterministically sorted by `(dep_sched_utc, airline_icao, flight_number, origin_icao, dest_icao)` before hashing and writing.

### 7.3 Aggregate Row-Count Funnel (46 Raw VRA CSVs, Jan/2023–Oct/2026)

#### Clean Operated Population (`vra_clean.parquet`)

| Sequential Rule | Condition | Rows Before | Rows Excluded | % Excluded | Rows After | % of Raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `raw_input` | All raw rows across 46 VRA CSVs | `3,824,874` | `0` | `0.00%` | `3,824,874` | `100.00%` |
| `line_type_n` | `Tipo Linha == 'N'` | `3,824,874` | `748,176` | `19.56%` | `3,076,698` | `80.44%` |
| `br_airports` | `origin_icao` & `dest_icao` in BR (OurAirports) | `3,076,698` | `50` | `0.00%` | `3,076,648` | `80.44%` |
| `di_code_0` | `Código DI == '0'` | `3,076,648` | `86,055` | `2.80%` | `2,990,593` | `78.19%` |
| `status_realizado` | `Situação Voo == 'REALIZADO'` | `2,990,593` | `72,493` | `2.42%` | `2,918,100` | `76.29%` |
| `valid_timestamps` | Non-null keys and scheduled/actual timestamps | `2,918,100` | `0` | `0.00%` | `2,918,100` | `76.29%` |
| `dep_delay_range` | `dep_delay_min` in `[-120, +2880]` | `2,918,100` | `948` | `0.03%` | `2,917,152` | `76.27%` |
| `arr_delay_range` | `arr_delay_min` in `[-120, +2880]` | `2,917,152` | `9` | `0.00%` | `2,917,143` | `76.27%` |
| `dur_act_range` | `dur_act_min` in `[10, 720]` | `2,917,143` | `27` | `0.00%` | `2,917,116` | `76.27%` |
| `deduplicated` | Deterministic flight-key deduplication | `2,917,116` | `10` | `0.00%` | **`2,917,106`** | `76.27%` |

#### Scheduled Population Including Cancellations (`vra_scheduled.parquet`)

| Sequential Rule | Condition | Rows Before | Rows Excluded | % Excluded | Rows After | % of Raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `raw_input` | All raw rows across 46 VRA CSVs | `3,824,874` | `0` | `0.00%` | `3,824,874` | `100.00%` |
| `line_type_n` | `Tipo Linha == 'N'` | `3,824,874` | `748,176` | `19.56%` | `3,076,698` | `80.44%` |
| `br_airports` | `origin_icao` & `dest_icao` in BR (OurAirports) | `3,076,698` | `50` | `0.00%` | `3,076,648` | `80.44%` |
| `di_code_0` | `Código DI == '0'` | `3,076,648` | `86,055` | `2.80%` | `2,990,593` | `78.19%` |
| `status_scheduled` | `Situação Voo in {'REALIZADO', 'CANCELADO'}` | `2,990,593` | `0` | `0.00%` | `2,990,593` | `78.19%` |
| `valid_scheduled_timestamps` | Non-null keys and scheduled timestamps | `2,990,593` | `0` | `0.00%` | `2,990,593` | `78.19%` |
| `deduplicated` | Deterministic dedup (`REALIZADO` beats `CANCELADO`) | `2,990,593` | `22` | `0.00%` | **`2,990,571`** | `78.19%` |

- **Scheduled population composition:** `2,918,081` `REALIZADO` + `72,490` `CANCELADO` (`60,697` in 2023–2025 + `11,793` in 2026 — exact match to Section 5.3).
- **Period breakdown of `vra_clean.parquet` strictly by `dep_sched` BRT** (reconciling M1 exit criteria):
  - `2023–2024`: `1,501,561` (`1,497,642` on `2023-01-01` through `2024-12-29` BRT after the 48-hour purge)
  - `2025`: **`769,429`** *(exact match to M1 reference `769,429`)*
  - `Jan–Oct/2026`: **`646,115`** *(exact match to M1 reference `646,115`)*
  - `Nov/2026+`: `1` (audited out-of-window row inside `VRA_2026_10.csv`, intentionally retained by sanitization and excluded strictly by timestamp in M1-04 temporal splits).

---

## 8. METAR, Aerodromes, and Holidays Ingestion (`M1-02`)

Brazilian METAR bulletins, OurAirports aerodromes, and statutory holidays are ingested deterministically with Polars via [`src/flight_ml/infrastructure/data/auxiliary_ingestion.py`](../src/flight_ml/infrastructure/data/auxiliary_ingestion.py):

```bash
make ingest-auxiliary
# Machine-readable JSON report (including per-airport scheduled-flight coverage):
uv run python -m flight_ml.infrastructure.data.cli ingest-auxiliary --json
```

All outputs are written atomically to git-ignored `data/interim/`:
- `data/interim/metar_br.parquet` — cleaned Brazilian ASOS-METAR observations sorted by `(aerodrome_icao, valid_utc)`.
- `data/interim/aerodromes_br.parquet` — Brazilian OurAirports aerodromes (`iso_country == 'BR'`) enriched with `canonical_icao`, `has_metar_station`, `metar_station_id`, and `metar_observation_count`.
- `data/interim/holidays_br.parquet` — Brazilian federal statutory holidays (`39` unique dates across `2023–2026` from `holidays==0.111`).
- `data/interim/metar_coverage_report.json` — station-to-ICAO mappings, documented units, per-airport and aggregate scheduled-flight coverage, and SHA-256 DataFrame content hashes.

### 8.1 Cloud Layers, `ceiling_ft`, Visibility Units, and `has_fog_mist`
- **Mandatory whitespace stripping before ceiling computation:** `.str.strip_chars()` (and `.str.to_uppercase()`) is applied to every `skyc1..4` column **before** missing-token normalization (`""`, `"M"` $\to$ `null`) and before computing `ceiling_ft`, preserving all **`12,843`** audited `'VV '` vertical-visibility observations.
- **Four-layer retention and lowest operational ceiling:** all four cloud-cover and cloud-base columns (`skyc1..4`, `skyl1..4`) are retained; `ceiling_ft` is computed via `pl.min_horizontal` across layers `1..4` where `skyc{i} in {'BKN', 'OVC', 'VV'}` and `skyl{i} >= 0`, yielding **`964,188`** non-null ceilings (exact 1-to-1 match with Section 5.1) and picking the lowest ceiling even on the `3` raw records where layer 2 reports a lower altitude than layer 1.
- **Documented meteorological units:**

| Column(s) | Unit / Type | Derivation & Handling |
| --- | --- | --- |
| `ceiling_ft`, `skyl1..4` | feet AGL (`ft`) | Lowest valid `BKN` / `OVC` / `VV` layer across `skyc1..4`; `"M"` $\to$ `null` |
| `visibility_sm` | statute miles (`SM`) | Native IEM ASOS `vsby`; `"M"` or `< 0` $\to$ `null` |
| `visibility_m` | meters (`m`) | Exact conversion `visibility_sm * 1609.344` |
| `has_fog_mist` | boolean (`bool`) | `True` when `wxcodes` matches WMO/ICAO fog (`FG`, incl. `BCFG`, `VCFG`, `MIFG`, `PRFG`, `FZFG`, intensity prefixes) or mist (`BR`); `False` otherwise (`97,504` rows `True`) |
| `temp_c`, `dewpoint_c` | degrees Celsius (`°C`) | Converted from IEM `tmpf` / `dwpf` (`°F`) via `(F - 32) * 5 / 9` |
| `relh_pct` | percent (`%`) | From IEM `relh` |
| `wind_dir_deg` | degrees true (`°`) | From IEM `drct` |
| `wind_speed_kt`, `wind_gust_kt` | knots (`kt`) | From IEM `sknt`, `gust` |
| `precip_1h_in` | inches (`in`) | From IEM `p01i`; trace `'T'` normalized to `0.0` |
| `altimeter_inhg` | inches of mercury (`inHg`) | From IEM `alti` |
| `elevation_ft` (`aerodromes_br`) | feet MSL (`ft`) | From OurAirports `elevation_ft` |

### 8.2 Station-to-ICAO Mapping & Scheduled-Flight Coverage (`vra_scheduled.parquet`)
- **Code resolution priority:** both METAR station codes and VRA airport codes are resolved against Brazilian OurAirports records (`8,154` rows) in deterministic priority order **`icao_code -> gps_code -> ident`** (with `canonical_icao = coalesce(icao_code, gps_code, ident)`). This maps all `101` Brazilian METAR stations (including `SBCO`, `SBMT`, `SBUY` which carry `gps_code`/`ident` without `icao_code`) and all `185` scheduled VRA airports (including the `6` airports whose VRA code appears in `icao_code`/`gps_code` rather than `ident`: `SBVC`, `SJZA`, `SNBA`, `SNRJ`, `SNSV`, `SSGG`), while excluding all `23` non-Brazilian METAR CSVs.
- **Aggregate coverage across `2,990,571` scheduled flights (Jan/2023–Oct/2026, incl. `CANCELADO`):**
  - **Airports:** `92` of `185` scheduled Brazilian airports have a mapped METAR station; `93` regional airports do not (`9` active METAR stations — `SBAA`, `SBBH`, `SBBI`, `SBBU`, `SBMN`, `SBMT`, `SBNT`, `SBOI`, `SBYS` — have `0` scheduled regular domestic flights).
  - **Station-level coverage:** origin **`97.69%`** (`2,921,360` flights), destination **`97.68%`** (`2,921,273`), both **`95.49%`** (`2,855,566`).
  - **Causal $T-2\text{ h}$ (`tolerance="2h"`, `cutoff_utc = dep_sched_utc - 2h`) coverage:** origin **`96.94%`** (`2,899,133`), destination **`96.57%`** (`2,888,112`), both **`93.66%`** (`2,801,077`).
  - **Major hubs (`SBSP`, `SBGR`, `SBBR`, `SBKP`, `SBCF`, `SBRF`, `SBRJ`, `SBGL`, `SBSV`, `SBCT`, `SBFZ`, `SBBE`, `SBFL`, `SBGO`):** `99.93%–100.00%` $T-2\text{ h}$ observation coverage (`SBPA`: `99.57%` dep / `99.05%` arr due to the May–Oct/2024 flood closure period). Largest unmapped regional airports by movements: `SBVC` (`0.22%` of movements), `SBSI` (`0.21%`), `SBZM` (`0.16%`), `SBGV` (`0.10%`), `SBJA` (`0.09%`).

---

## 9. Temporal Splits, Purge Policy & Holdout Firewall (`M1-04`)

Temporal splits, dual-condition causal purges, 12-fold 2025 rolling-origin windows, and the 2026 Holdout Firewall are defined in [`src/flight_ml/domain/splits.py`](../src/flight_ml/domain/splits.py), [`src/flight_ml/application/holdout_firewall.py`](../src/flight_ml/application/holdout_firewall.py), [`src/flight_ml/infrastructure/data/splits.py`](../src/flight_ml/infrastructure/data/splits.py), and [`src/flight_ml/infrastructure/data/holdout_entrypoints.py`](../src/flight_ml/infrastructure/data/holdout_entrypoints.py):

```bash
make report-splits
# Machine-readable JSON output (projects only dep_sched_utc and arr_act_utc):
uv run python -m flight_ml.infrastructure.data.cli report-splits --json
```

### 9.1 Strict `dep_sched_utc` Partitioning & Dual-Condition Purge Rule
- **BRT (`UTC-03:00`) calendar boundaries:** all split windows are evaluated strictly on `dep_sched_utc` against BRT midnight instants (`03:00:00 UTC`), never by monthly CSV filename or `reference_date` (`46` of `46` raw VRA monthly CSVs contain cross-month flights, including `1` flight in `VRA_2025_12.csv` departing in January 2026 and `1` flight in `VRA_2026_10.csv` departing on `2026-11-01 01:00 BRT`).
- **Dual-condition training purge (`48 h` departure buffer + `T-2 h` arrival-completion cutoff):** because sanitized operated flights allow `dep_delay_min <= +2,880` min (`48 h`) and `dur_act_min <= 720` min (`12 h`), `arr_act_utc - dep_sched_utc` can legally span `60 h`. Before any evaluation boundary $B$, training eligibility requires **both**:
  1. `dep_sched_utc < B - 48 h` (scheduled-departure purge), and
  2. `arr_act_utc <= B - 2 h` (the earliest $T-2\text{ h}$ prediction cutoff of any flight in $[B, \dots)$, which strictly implies `arr_act_utc < B`).
  Evaluation windows (`VALIDATION` folds and `HOLDOUT`) are assigned strictly by `dep_sched_utc` alone so evaluation membership is never conditioned on post-cutoff outcomes.
- **Holdout Firewall:** `load_development_splits` physically filters `dep_sched_utc` to `[2023-01-01 00:00 BRT, 2026-01-01 00:00 BRT)` up front. Reading row-level 2026 holdout data requires calling [`load_holdout_for_final_evaluation`](../src/flight_ml/infrastructure/data/holdout_entrypoints.py) (with `confirm_final_evaluation=True`) or [`load_holdout_for_replay`](../src/flight_ml/infrastructure/data/holdout_entrypoints.py) (which strips all post-cutoff outcome, status, cancellation, and target columns); `load_holdout_split` walks active Python frames via `sys._getframe()` and raises `HoldoutFirewallError` on unauthorized callers or if any training, fitting, calibration, tuning, rolling-origin, or ablation frame appears anywhere on the call stack.

### 9.2 Aggregated Split Row Counts vs. `SCOPE.md` References

| Partition / Window | BRT Window (`[start, end)`) | Clean Rows (`vra_clean`) | `SCOPE.md` Reference | Delta | Scheduled Rows (`vra_scheduled`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `out_of_scope_pre_2023` | `< 2023-01-01 00:00` | `0` | `0` | `0` | `0` |
| `initial_train` | `[2023-01-01 00:00, 2024-12-30 00:00)` + arrival check | **`1,497,642`** | `~1,500,000` | `-2,358` (`-0.16%`) | `1,545,370` |
| `purged_2024_2025` | `[2024-12-30 00:00, 2025-01-01 00:00)` (`48 h` purge) | `3,919` (`3,919` dep + `0` arr tail) | — | — | `3,977` |
| `validation` (`2025`, 12 folds) | `[2025-01-01 00:00, 2026-01-01 00:00)` | **`769,429`** | `769,429` | **`0` (exact)** | `783,304` |
| `holdout` (`Jan–Oct/2026`) | `[2026-01-01 00:00, 2026-11-01 00:00)` | **`646,115`** | `646,115` | **`0` (exact)** | `657,919` |
| `out_of_scope_post_holdout` | `>= 2026-11-01 00:00` (`GLO 7756`) | `1` | `1` | `0` | `1` |
| **Total** | | **`2,917,106`** | | | **`2,990,571`** |

- **Initial training arrival-leakage check:** `max(arr_act_utc) = 2024-12-30T15:35:00+00:00` (`2024-12-30 12:35:00 BRT`), with **`0` rows** exceeding the `2024-12-31 22:00 BRT` cutoff, **`0` rows** arriving `>= 2025-01-01 00:00 BRT`, and `0` rows arriving `>= 2025-01-01 00:00 UTC` (`55` of the `3,919` purged flights on `2024-12-30..31` BRT arrived in `2025`).

### 9.3 2025 Rolling-Origin Expanding Folds & 2025/2026 Boundary Purge

| Fold / Boundary | Validation / Protected Boundary (`BRT`) | Train Rows | Purged Rows (`dep_48h` / `arr_tail`) | Validation Rows | `max(arr_act_utc)` in Train | Post-Cutoff Leaks |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| **Fold 01 (`2025-01`)** | `[2025-01-01, 2025-02-01)` | `1,497,642` | `3,919` (`3,919` / `0`) | `67,480` | `2024-12-30T15:35:00+00:00` | `0` |
| **Fold 02 (`2025-02`)** | `[2025-02-01, 2025-03-01)` | `1,564,590` | `4,451` (`4,451` / `0`) | `58,973` | `2025-01-30T08:09:00+00:00` | `0` |
| **Fold 03 (`2025-03`)** | `[2025-03-01, 2025-04-01)` | `1,623,558` | `4,456` (`4,456` / `0`) | `62,760` | `2025-02-27T06:54:00+00:00` | `0` |
| **Fold 04 (`2025-04`)** | `[2025-04-01, 2025-05-01)` | `1,686,616` | `4,158` (`4,158` / `0`) | `62,208` | `2025-03-30T06:20:00+00:00` | `0` |
| **Fold 05 (`2025-05`)** | `[2025-05-01, 2025-06-01)` | `1,748,578` | `4,404` (`4,404` / `0`) | `64,591` | `2025-04-29T06:28:00+00:00` | `0` |
| **Fold 06 (`2025-06`)** | `[2025-06-01, 2025-07-01)` | `1,813,564` | `4,009` (`4,009` / `0`) | `63,000` | `2025-05-30T06:57:00+00:00` | `0` |
| **Fold 07 (`2025-07`)** | `[2025-07-01, 2025-08-01)` | `1,876,233` | `4,340` (`4,340` / `0`) | `66,591` | `2025-06-29T07:03:00+00:00` | `0` |
| **Fold 08 (`2025-08`)** | `[2025-08-01, 2025-09-01)` | `1,942,795` | `4,369` (`4,369` / `0`) | `65,296` | `2025-07-30T07:07:00+00:00` | `0` |
| **Fold 09 (`2025-09`)** | `[2025-09-01, 2025-10-01)` | `2,008,611` | `3,849` (`3,849` / `0`) | `63,938` | `2025-08-30T06:48:00+00:00` | `0` |
| **Fold 10 (`2025-10`)** | `[2025-10-01, 2025-11-01)` | `2,072,129` | `4,269` (`4,269` / `0`) | `66,131` | `2025-09-29T06:25:00+00:00` | `0` |
| **Fold 11 (`2025-11`)** | `[2025-11-01, 2025-12-01)` | `2,138,224` | `4,305` (`4,305` / `0`) | `62,134` | `2025-10-30T07:54:00+00:00` | `0` |
| **Fold 12 (`2025-12`)** | `[2025-12-01, 2026-01-01)` | `2,200,623` | `4,040` (`4,040` / `0`) | `66,327` | `2025-11-29T06:38:00+00:00` | `0` |
| **`2025/2026` Pre-Holdout Fit (`2023–2025`)** | `2026-01-01 00:00` | `2,266,835` | `4,155` (`4,155` / `0`) | — | `2025-12-30T08:25:00+00:00` | `0` |
| **`2025/2026` Calibration Fit (`2025` only)** | `2026-01-01 00:00` | `765,274` | `4,155` (`4,155` / `0`) | — | `2025-12-30T08:25:00+00:00` | `0` |

- **Sum of 12 out-of-fold 2025 validation windows:** `769,429` (`100%` of the 2025 clean population, pairwise disjoint).
- **`2025/2026` boundary purge impact:** purging `2025-12-30..31` BRT (`4,155` flights) before fitting any holdout-deployed artifact (such as the `M1-10`/`M1-12` post-hoc calibrator on 2025 OOF predictions) prevents **`64` flights arriving `>= 2026-01-01 00:00 BRT`** (`122` arriving after the earliest 2026 $T-2\text{ h}$ cutoff `2025-12-31 22:00 BRT`) from leaking into 2026 holdout evaluation.

---

## 10. Step 1 Schedule, Calendar & Causal Historical-Rate Features and 27-Day Lag Sensitivity (`M1-05`)

Pre-cutoff schedule, route, airline, airport, Brazilian calendar/holiday, and point-in-time historical delay/cancellation features are implemented in [`src/flight_ml/domain/historical_rates.py`](../src/flight_ml/domain/historical_rates.py) and [`src/flight_ml/infrastructure/features/`](../src/flight_ml/infrastructure/features/), with the 2025 27-day publication-lag study executed via [`src/flight_ml/infrastructure/evaluation/cli.py`](../src/flight_ml/infrastructure/evaluation/cli.py):

```bash
make lag-sensitivity
# Machine-readable JSON report (reads 2023-2025 only; 0 holdout rows accessed):
uv run python -m flight_ml.infrastructure.evaluation.cli lag-sensitivity --json
```

### 10.1 Frozen 38-Column Step 1 Feature Catalog & `ContextSnapshot` Designation

`STEP1_FEATURE_COLUMNS` locks **`38` causal columns** (`4` categorical + `34` numeric), enforced by `validate_step1_feature_matrix()` with zero post-cutoff columns, zero `NaN`/`±inf` floats (`null` / Python `None` used for invalid `seat_count <= 0`, `dur_sched_min <= 0`, or unmapped aerodrome coordinates), and `[0.0, 1.0]` bounds on all 10 probability rate features:

- **Categoricals (`4`):** `airline_icao`, `origin_icao` (canonicalized via `icao_code -> gps_code -> ident`), `dest_icao` (canonicalized), `equipment_model` (`"UNKNOWN"` fallback).
- **Schedule & Equipment Numerics (`6`):** `dur_sched_min`, `dep_hour_brt` (**integer** `Int8` in `0..23`), `dep_tod_sin`, `dep_tod_cos` (sub-hour minute-of-day precision), `seat_count` (`<= 0 -> null`), `is_codeshare`.
- **Route & Airport Geography/Hub Numerics (`6`):** `route_distance_km` (WGS-84 Haversine, `R = 6,371.0088 km`), `sched_block_min_per_100km`, `origin_elevation_ft`, `dest_elevation_ft`, `origin_is_metro_hub`, `dest_is_metro_hub` (`SBSP`, `SBGR`, `SBKP`, `SBRJ`, `SBGL`).
- **Calendar & Statutory Holiday Numerics in BRT (`9`):** `dep_dow_brt` (`1=Mon .. 7=Sun`), `is_weekend_brt`, `dep_doy_sin`, `dep_doy_cos` (exact leap-year divisor `366.0` in leap years vs. `365.0` in non-leap years), `is_holiday_brt`, `is_holiday_eve_brt` (cross-year aware, e.g., `2025-12-31` sees `2026-01-01`), `is_day_after_holiday_brt`, `is_bridge_day_brt` (non-holiday Friday after Thursday holiday or Monday before Tuesday holiday), `days_to_nearest_holiday_brt` (capped at `30`, safely `30` if holiday table is empty).
- **Stationary Counts & Causal Historical Rates (`13`):**
  - Stationary 30-day volume counts (replacing expanding cumulative counts to avoid calendar-time proxy drift): `route_clean_count_30d`, `airline_clean_count_30d`.
  - Operated delay rates & signed mean (`vra_clean`, `m_route = 20.0`, `m_airline = 50.0`, `m_airline_7d = 20.0`): `route_sev60_rate_expanding`, `route_sev60_rate_30d`, `route_del15_rate_30d`, `route_mean_arr_delay_30d` (unclamped signed `Float64` minutes), `airline_sev60_rate_expanding`, `airline_sev60_rate_30d`, `airline_sev60_rate_7d`.
  - Scheduled cancellation rates (`vra_scheduled`, `m_route = 20.0`, `m_airline = 50.0`): `route_cancel_rate_expanding`, `route_cancel_rate_30d`, `airline_cancel_rate_expanding`, `airline_cancel_rate_30d`.
- **`ContextSnapshot.historical_cancellation_rate` designation:** **`route_cancel_rate_30d`** (`SNAPSHOT_HISTORICAL_CANCELLATION_RATE_COLUMN`) is designated as the canonical route historical cancellation rate exposed by `ContextSnapshot`, `POST /v1/predict/tactical` (`M2-04`), and MCP tool `predict_tactical_disruption` (`M3-05`).

### 10.2 Availability Assumption, Completion Semantics, 48-Hour Cancellation Buffer & Cold-Start Priors

1. **Availability assumption (`0 d` live feed vs. `27 d` ANAC VRA publication lag):**
   - ANAC publishes VRA monthly files with an approximate **27-day label lag** (`ANAC_VRA_PUBLICATION_LAG_DAYS = 27`). Using same-day completed history (`history_lag = 0 d`) therefore assumes a **live operational flight-status feed** in production (see [`docs/ARCHITECTURE.md`](ARCHITECTURE.md)).
2. **Completion timestamps & mandatory 48-hour cancellation resolution buffer:**
   - **Operated delay stream (`vra_clean.parquet`):** flight $j$ completes at its actual landing timestamp **`arr_act_utc`** (never `dep_sched_utc` or `arr_sched_utc`, preventing airborne delayed flights from leaking positive outcomes before landing), and is observable for target flight $i$ iff `arr_act_utc <= (dep_sched_utc_i - 2h) - history_lag`.
   - **Scheduled cancellation stream (`vra_scheduled.parquet`):** because ANAC VRA `CANCELADO` records have 100% null actual timestamps (Section 5.3) and delayed flights can remain unresolved for up to `+2,880 min` (`48 h`), indexing `vra_scheduled` at `arr_sched_utc <= cutoff_utc` when `history_lag = 0 d` would leak late gate cancellations and unresolved crisis flights. The cancellation stream therefore enforces:
     $$\max(\text{dep\_sched\_utc}_j,\; \text{arr\_sched\_utc}_j) \le (\text{dep\_sched\_utc}_i - 2\text{ h}) - \max(\Delta_{\text{lag}},\; 48\text{ h})$$
     applying `cutoff_utc - 48h` at `history_lag = 0 d` and `cutoff_utc - 27d` at `history_lag = 27 d`.
3. **Two-stage serving index & frozen cold-start prior hierarchy:**
   - `build_historical_rate_index()` collapses simultaneous timestamp ties via `group_by([*group_cols, completed_utc])` and precomputes prefix-sum tables cached in memory; `query_historical_rates()` evaluates expanding $C(t)$ and exact rolling $(t - W, t]$ differences $C(t) - C(t - W)$ via backward `join_asof` with an exact self-exclusion guard across global, route, and airline accumulators.
   - **Frozen global prior hierarchy:** expanding features shrink toward causal expanding global rate $\mu_{\text{global, exp}}(t)$ when $N_{\text{global, exp}}(t) > 0$, else **`0.0`**; rolling features (`30d`, `7d`) shrink toward same-window causal global rate $\mu_{\text{global}, W}(t)$ when $N_{\text{global}, W}(t) > 0$, falling back to $\mu_{\text{global, exp}}(t)$ when $N_{\text{global, exp}}(t) > 0$, and strictly to the causal neutral constant **`0.0`** when $N_{\text{global, exp}}(t) == 0$ (never using an offline or future prevalence).

### 10.3 Measured 2025 Performance Impact of the 27-Day ANAC VRA Lag (`769,429` Clean 2025 Flights)

Evaluated strictly over `2023–2025` development data (`2,270,990` clean rows, `2,332,651` scheduled rows, **`0` 2026 holdout rows accessed**) across all `12` expanding 2025 rolling-origin folds (`769,429` validation flights, `21,447` `y_sev60` positives = `2.7874%` prevalence). Step 1 uses fixed untuned CPU LightGBM (`num_boost_round=200`, `learning_rate=0.05`, `num_leaves=31`, `min_data_in_leaf=50`, `seed=20261226`, zero `valid_sets` early stopping, fold-scoped categorical vocabularies with `np.nan` for unseen categories). Regime C reuses `PurgeWindowSpec(eval_start_utc=val_start_utc - 27d, departure_purge_horizon=48h)` to avoid right-censoring delayed flights at the training boundary.

#### Pooled 2025 Out-of-Fold Metrics (`y_sev60: arr_delay_min > 60`)

| Regime | History Lag | Train Fold Lag | ROC-AUC | PR-AUC (`Lift`) | P@5% (Pooled) | P@5% (Daily BRT) | Brier | BSS (Causal Prior) | BSS (2025 Mean) | ECE-10 (`uniform`) | ECE-10 (`quantile`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `step0_route_30d_lag0d` | `0 d` | `0 d` | `0.6052` | `0.0452` (`1.62x`) | `5.94%` | `5.31%` | `0.02704` | `+0.0026` | `+0.0022` | `0.00156` | `0.00671` |
| `step0_route_30d_lag27d` | `27 d` | `27 d` | `0.5688` | `0.0362` (`1.30x`) | `4.40%` | `4.64%` | `0.02720` | `-0.0035` | `-0.0040` | `0.00227` | `0.00942` |
| `step0_route_expanding_lag0d` | `0 d` | `0 d` | `0.5808` | `0.0378` (`1.35x`) | `5.08%` | `4.98%` | `0.02712` | `-0.0003` | `-0.0007` | `0.00170` | `0.00237` |
| `step0_route_expanding_lag27d` | `27 d` | `27 d` | `0.5735` | `0.0367` (`1.32x`) | `4.99%` | `4.98%` | `0.02715` | `-0.0014` | `-0.0018` | `0.00180` | `0.00326` |
| `step0_route_airline_30d_lag0d` | `0 d` | `0 d` | `0.6243` | `0.0491` (`1.76x`) | `5.92%` | `5.88%` | `0.02692` | `+0.0069` | `+0.0065` | `0.00062` | `0.00255` |
| `step0_route_airline_30d_lag27d` | `27 d` | `27 d` | `0.5858` | `0.0392` (`1.41x`) | `4.77%` | `4.96%` | `0.02706` | `+0.0018` | `+0.0014` | `0.00155` | `0.00538` |
| **`step1_regime_a_live_0d`** | **`0 d`** | **`2 d` (`48h`)** | **`0.6777`** | **`0.0636` (`2.28x`)** | **`8.22%`** | **`6.61%`** | **`0.02671`** | **`+0.0146`** | **`+0.0141`** | **`0.00085`** | **`0.00184`** |
| **`step1_regime_b_hist_lag27d`** | **`27 d`** | **`2 d` (`48h`)** | **`0.6539`** | **`0.0497` (`1.78x`)** | **`6.32%`** | **`6.20%`** | **`0.02695`** | **`+0.0057`** | **`+0.0052`** | **`0.00142`** | **`0.00307`** |
| **`step1_regime_c_full_vra_lag27d`** | **`27 d`** | **`27 d` (`+48h`)** | **`0.6504`** | **`0.0462` (`1.66x`)** | **`5.94%`** | **`5.82%`** | **`0.02727`** | **`-0.0061`** | **`-0.0066`** | **`0.00289`** | **`0.00420`** |

#### Degradation Deltas (`27-Day Lag` minus `0-Day Live-Feed Baseline`)

| Comparison | $\Delta\text{ROC-AUC}$ | $\Delta\text{PR-AUC}$ | $\Delta\text{P@5\% (Pooled)}$ | $\Delta\text{P@5\% (Daily BRT)}$ | $\Delta\text{Brier}$ | $\Delta\text{BSS (Causal Prior)}$ | $\Delta\text{BSS (2025 Mean)}$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `step0_route_30d` (`27d - 0d`) | `-0.0363` | `-0.0090` (`-19.9%`) | `-1.54 pp` | `-0.67 pp` | `+0.00017` | `-0.0061` | `-0.0061` |
| `step0_route_expanding` (`27d - 0d`) | `-0.0073` | `-0.0010` (`-2.8%`) | `-0.09 pp` | `-0.00 pp` | `+0.00003` | `-0.0011` | `-0.0011` |
| `step0_route_airline_30d` (`27d - 0d`) | `-0.0386` | `-0.0099` (`-20.2%`) | `-1.15 pp` | `-0.91 pp` | `+0.00014` | `-0.0051` | `-0.0051` |
| **`step1_regime_b_vs_regime_a` (feature lag only)** | **`-0.0238`** | **`-0.0139` (`-21.8%`)** | **`-1.89 pp`** | **`-0.41 pp`** | **`+0.00024`** | **`-0.0089`** | **`-0.0089`** |
| **`step1_regime_c_vs_regime_a` (full VRA lag)** | **`-0.0273`** | **`-0.0173` (`-27.2%`)** | **`-2.28 pp`** | **`-0.79 pp`** | **`+0.00056`** | **`-0.0207`** | **`-0.0207`** |

- **Empirical interpretation:** Short-horizon `30d`/`7d` rolling route and airline rates carry strong recent-regime signal under a live operational feed (`Step 1 Regime A`: `ROC-AUC = 0.6777`, `Precision@5% = 8.22%`, `BSS = +0.0146`). Honoring the 27-day ANAC VRA publication lag blinds those rolling windows to the most recent four weeks of carrier and seasonal regime shifts (`Step 1 Regime C`: `ROC-AUC = 0.6504`, `Precision@5% = 5.94%`, `BSS = -0.0061`), reproducing the static-schedule degradation and negative Brier Skill Score documented in [`docs/SCOPE.md`](SCOPE.md) (`ROC-AUC = 0.6387`, `Precision@5% = 5.92%`, `BSS = -0.0082`).

---

## 11. Step 2 Network-Cascade & Step 3 METAR Weather Features (`M1-06`)

Real-time $T-2\text{ h}$ operational network-cascade features (Step 2) and backward as-of METAR weather features (Step 3) are implemented in [`src/flight_ml/infrastructure/features/network_cascade.py`](../src/flight_ml/infrastructure/features/network_cascade.py) and [`src/flight_ml/infrastructure/features/weather_metar.py`](../src/flight_ml/infrastructure/features/weather_metar.py), governed by the domain tolerance/window invariants in [`src/flight_ml/domain/cutoff.py`](../src/flight_ml/domain/cutoff.py). Together with the `38` frozen Step 1 columns (`M1-05`), they form a `77`-feature candidate superset (`38` Step 1 + `20` Step 2 + `19` Step 3) to be cataloged and reconciled against the `55`-feature v1 reference set in `M1-07` and evaluated/selected strictly on `2025` rolling-origin validation in `M1-09`.

### 11.1 Step 2: Network-Cascade Feature Catalog (`20` Columns — Strictly Actual Timestamps)

All `20` network features aggregate exclusively over flights whose **actual** departure (`dep_act_utc <= cutoff_utc`) or **actual** arrival (`arr_act_utc <= cutoff_utc`) occurred within half-open rolling windows `(cutoff_utc - W, cutoff_utc]` (`cutoff_utc = dep_sched_utc - 2h`), never using `dep_sched_utc` or `arr_sched_utc` as proxies:

- **Channel A — Origin actual departures (`dep_act_utc`, `5` columns):** `orig_dep_count_2h`, `orig_dep_mean_delay_2h`, `orig_dep_del15_rate_2h`, `orig_dep_sev60_rate_2h`, `orig_dep_mean_delay_4h`.
- **Channel B — Origin inbound actual arrivals (`arr_act_utc` at `dest == origin`, `4` columns):** `orig_arr_count_2h`, `orig_arr_mean_delay_2h`, `orig_arr_sev60_rate_2h`, `orig_arr_mean_delay_4h`.
- **Channel C — Same-airline inbound actual arrivals at origin (`arr_act_utc` at `(airline, dest == origin)`, `3` columns):** `airline_orig_arr_count_3h`, `airline_orig_arr_mean_delay_3h`, `airline_orig_arr_sev60_rate_3h`.
- **Channel D — Destination actual arrivals & departures (`4` columns):** `dest_arr_count_2h`, `dest_arr_mean_delay_2h`, `dest_arr_sev60_rate_2h`, `dest_dep_mean_delay_2h`.
- **Channel E — Airline-wide & national system-wide cascade (`4` columns):** `airline_dep_mean_delay_2h`, `airline_arr_sev60_rate_3h`, `system_dep_mean_delay_2h`, `system_arr_sev60_rate_2h`.

**Causality & numerical guarantees:**
- **Structural stream isolation:** departure prefix tables project only `dep_act_utc` and `dep_delay_min` (never `arr_act_utc`/`arr_delay_min`), so airborne flights (`dep_act_utc <= cutoff_utc < arr_act_utc`) contribute only realized departure delay and zero arrival outcome.
- **Exact `flight_key` self-exclusion:** sanitized operated flights allow `dep_delay_min == -120` (`dep_act_utc == cutoff_utc`; `1` real flight in `2023–2025` dev data and flight `8205` in M0-09 fixtures). Both departure and arrival streams subtract matched self-events across exact group keys and rolling intervals `(cutoff_utc - W, cutoff_utc]`.
- **Empty-window & tie-handling semantics:** simultaneous 1-minute VRA ties are collapsed prior to cumulative prefix sums; counts are non-null `Int64 >= 0`; raw rates (`[0.0, 1.0]`) and unclamped signed mean delays (minutes) emit Polars `null` whenever post-exclusion `count == 0`.
- **Real-time feed assumption:** requires a live operational flight-status feed that retrospective ANAC VRA CSVs do not provide (see [`docs/ARCHITECTURE.md`](ARCHITECTURE.md#operational-data-availability-assumption-live-status-feed-vs-anac-vra-publication-lag)).

### 11.2 Step 3: METAR Weather Feature Catalog (`19` Columns — Backward As-Of `tolerance="2h"`)

Backward as-of lookup at `cutoff_utc = dep_sched_utc - 2h` over the closed interval `[cutoff_utc - 2h, cutoff_utc]` (`allow_exact_matches=True`) on canonicalized `aerodrome_icao` for both origin and destination:

- **Origin (`9` columns):** `origin_metar_missing`, `origin_visibility_sm`, `origin_ceiling_ft`, `origin_has_fog_mist`, `origin_has_thunderstorm`, `origin_has_precip`, `origin_wind_speed_kt`, `origin_temp_c`, `origin_dewpoint_spread_c`.
- **Destination (`9` columns):** `dest_metar_missing`, `dest_visibility_sm`, `dest_ceiling_ft`, `dest_has_fog_mist`, `dest_has_thunderstorm`, `dest_has_precip`, `dest_wind_speed_kt`, `dest_temp_c`, `dest_dewpoint_spread_c`.
- **Composite flag (`1` column):** `metar_missing` (`SNAPSHOT_METAR_MISSING_COLUMN`), defined as `origin_metar_missing | dest_metar_missing` (`1` whenever either origin or destination lacks an observation within `[cutoff_utc - 2h, cutoff_utc]`).

**Empirical design notes (from `2023–2025` dev METAR, `2,111,586` rows, `0` holdout rows):**
- `precip_1h_in` is `100%` constant `0.0` across Brazilian ASOS stations and is excluded; precipitation and convective activity are extracted via boundary-safe WMO/ICAO `wxcodes` regexes (`THUNDERSTORM_WX_REGEX` matching `TS`/`VCTS`/`±TSRA`/`±TSGR*`, and `PRECIP_WX_REGEX` matching `RA`/`DZ`/`SH`/`GR`/`GS` incl. `VCSH`), pre-derived as non-null `Int8` (`0`/`1`) prior to joining so clear-sky bulletins (`wxcodes is null`) yield `0` while missing endpoints (`*_metar_missing == 1`) yield `null` across all 8 weather columns (never zero-imputed).
- `*_dewpoint_spread_c = temp_c - dewpoint_c` is validated for finiteness only (no `NaN`/`±inf`), permitting minor negative ASOS sensor/rounding noise on unseen data.
- Both query functions expose an optional `include_observation_timestamps=True` hook (`_origin_metar_valid_utc`, `_dest_metar_valid_utc`, `_max_network_dep_act_utc`, `_max_network_arr_act_utc`) for attaching `TimestampedObservation` objects to `ContextSnapshot` in `M1-07`/`M2-02`; both validators explicitly reject these helper columns if passed as model features.

### 11.3 Read-Only `2023–2025` Development Verification Diagnostics (`0` Holdout Rows Accessed)

Verified over all **`2,270,990`** clean `2023–2025` flights (`dep_sched_utc < 2026-01-01 00:00 BRT`, `2,111,586` dev METAR observations, **`0` 2026 holdout rows accessed**):

- **METAR `tolerance="2h"` missingness & coverage (`2023–2025` clean):**
  - `origin_metar_missing == 1`: `67,557` (`2.97%` missing / `97.03%` covered)
  - `dest_metar_missing == 1`: `75,828` (`3.34%` missing / `96.66%` covered)
  - Composite `metar_missing == 1`: `141,155` (`6.22%` missing / `93.78%` both endpoints covered), reconciling cleanly with the `2023–2026` scheduled-flight coverage audit in Section 8.2 (`96.94%` / `96.57%` / `93.66%`).
  - Matched weather prevalence: `origin_has_fog_mist = 3.39%`, `origin_has_thunderstorm = 2.24%`, `origin_has_precip = 8.91%`; `dest_has_fog_mist = 3.28%`, `dest_has_thunderstorm = 2.31%`, `dest_has_precip = 9.03%`.
- **Network-cascade empty-window (`null`) rates (`2023–2025` clean):** `0.00%` on all 4 count columns and `system_*_2h`, `0.62%` on `airline_dep_mean_delay_2h`, `1.06%` on `airline_arr_sev60_rate_3h`, `11.50%–12.59%` on `4h` origin windows, `17.90%–21.28%` on `2h` airport windows, and `25.80%` on `airline_orig_arr_*_3h`.
- **Integrity, 1-row parity & serving latency (`201` sampled dev flights incl. `dep_delay_min == -120`):**
  - `0` non-finite values (`NaN`/`±inf`), `0` causal timestamp violations, and **`max_diff = 0.000e+00`** between vectorized batch `join_asof` and the $O(\log N)$ `search_sorted` 1-row serving path across all `39` M1-06 features.
  - 1-row serving latency (with full schema & causal validation enabled): METAR **`0.91 ms` P50 / `1.07 ms` P95**, Network Cascade **`2.47 ms` P50 / `2.85 ms` P95**, combined **`3.39 ms` P50 / `3.80 ms` P95** (well inside the `< 25 ms` P95 Layer 1 serving SLO).

---

## 12. Versioned Feature Registry, Point-in-Time Engine & Anti-Leakage Suite (`M1-07`)

The immutable causal feature catalog, single point-in-time entry function, matrix materializer, and anti-leakage test suite are implemented across:
- [`src/flight_ml/domain/feature_registry.py`](../src/flight_ml/domain/feature_registry.py) — pure-Python stdlib (zero disk I/O) `FEATURE_REGISTRY_V1` (`version="v1.0.0"`, `schema_hash=0d245b732d42b889...`), exposing reusable `columns_for_step()`, `categorical_columns()`, `numeric_columns()`, and `treeshap_label()` helpers for `M1-08`, `M1-09`, `M1-11`, and `M2-01`.
- [`config/feature_registry_v1.json`](../config/feature_registry_v1.json) — committed machine-readable registry snapshot verified against `FEATURE_REGISTRY_V1` with zero drift in CI.
- [`src/flight_ml/infrastructure/features/point_in_time.py`](../src/flight_ml/infrastructure/features/point_in_time.py) — `PointInTimeFeatureIndex`, the single canonical entrypoint `build_point_in_time_features()` (shared by offline training/validation and online serving), `build_context_snapshot()` (wiring `TimestampedObservation`s end-to-end into `ContextSnapshot`), and `validate_feature_matrix()`.
- [`src/flight_ml/infrastructure/features/materializer.py`](../src/flight_ml/infrastructure/features/materializer.py) & [`src/flight_ml/infrastructure/features/cli.py`](../src/flight_ml/infrastructure/features/cli.py) — dedicated lightweight CLI (`make features`, zero `lightgbm`/`numpy` imports).

```bash
make features
# Verify committed config/feature_registry_v1.json has zero drift:
uv run python -m flight_ml.infrastructure.features.cli verify-registry
```

### 12.1 Reconciliation of Registry `v1.0.0` (`77` Features) with the `55`-Feature Reference Set

`docs/SCOPE.md` Section 3 records an aggregate **`55`-feature** v1 reference benchmark for Step 3 without enumerating per-family v1 subtotals or freezing v1 column names. In v2.2 (`v1.0.0`), the `77`-feature catalog (`+22` net candidate features vs. the aggregate `55`-feature v1 count) is documented transparently below without fabricating undocumented v1 subtotals; evidence-based feature pruning happens strictly on `2025` rolling-origin validation in `M1-09` (minting a new registry version such as `v1.1.0` if features are pruned):

| Registry Group (`v1.0.0`) | Ablation Step | `v2.2` Count | Source(s) | Availability Regime | Structural Rationale vs. Aggregate `55`-Feature v1 Reference |
| --- | --- | ---: | --- | --- | --- |
| `step1_schedule_equipment` | Step 1 | `10` | ANAC VRA schedule | `published_schedule` | `4` canonicalized categoricals + block duration, BRT hour, sub-hour `sin`/`cos`, seat capacity (`<= 0 -> null`), codeshare |
| `step1_route_airport` | Step 1 | `6` | OurAirports BR | `static_reference` / `published_schedule` | WGS-84 distance, block padding per 100 km, origin/dest elevations, SP/RJ metro hub flags |
| `step1_calendar_holiday` | Step 1 | `9` | VRA schedule + `holidays` BR | `published_schedule` / `static_reference` | BRT weekday/weekend, leap-year `doy` `sin`/`cos`, holiday / eve / day-after / bridge day / nearest holiday distance |
| `step1_historical_delay` | Step 1 | `9` | `vra_clean` history | `completed_operated_history` (`arr_act_utc <= cutoff_utc - history_lag`) | Empirical-Bayes route/airline rates + signed mean + stationary 30d counts replacing monotonically drifting expanding counts |
| `step1_historical_cancellation` | Step 1 | `4` | `vra_scheduled` history | `resolved_scheduled_history_48h` (`max(dep_sched, arr_sched) <= cutoff_utc - max(history_lag, 48h)`) | Dual expanding & 30d cancellation rates protected by the mandatory 48-hour resolution buffer (`route_cancel_rate_30d` feeds `ContextSnapshot`) |
| `step2_network_cascade` | Step 2 | `20` | Live actual movements (`dep_act_utc`, `arr_act_utc`) | `actual_departure_t_minus_2h` / `actual_arrival_t_minus_2h` | Five propagation channels (`orig_dep` 2h/4h, `orig_arr` 2h/4h, `airline_orig_arr` 3h, `dest_arr`/`dest_dep` 2h, `airline`/`system` 2h/3h) strictly on actual timestamps |
| `step3_weather_metar` | Step 3 | `19` | IEM ASOS-METAR (origin + dest) | `metar_asof_t_minus_2h` (`valid_utc in [cutoff_utc - 2h, cutoff_utc]`) | Symmetric origin (`9`) & destination (`9`) weather with audited `'VV '` + 4-layer ceilings and WMO `TS`/precip regexes, plus composite `metar_missing` (`1`) |
| **Total (`v1.0.0`)** | **Steps 1–3** | **`77`** | | | **`+22` net candidate superset over `55`-feature v1 aggregate (`SCOPE.md` lists aggregate count only)** |

### 12.2 Holdout-Free `make features` Artifacts & `2023–2025` Dev Verification (`0` Holdout Rows)

`make features` filters empirical temporal inputs (`vra_clean`, `vra_scheduled`, `metar_br`) strictly below `HOLDOUT_START_UTC` (`2026-01-01 00:00 BRT`, **`0` 2026 holdout rows accessed**), while intentionally preserving static/deterministic reference tables (`aerodromes_br.parquet`, `holidays_br.parquet`) in full so all `1,876` flights on `2025-12-31` BRT observe the statutory `2026-01-01` holiday (`is_holiday_eve_brt == 1`, `days_to_nearest_holiday_brt == 1`). Feature matrices contain strictly `flight_key` + the `77` registered features (zero target, outcome, or `_`-prefixed columns); targets (`y_sev60`, `y_sev45`, `y_del15` from `flight_ml.domain.targets`) and split metadata are persisted in a separate Parquet file:

| Artifact (`data/processed/`, git-ignored) | Rows | Columns | Purpose | Content SHA-256 (prefix) |
| --- | ---: | ---: | --- | --- |
| `features_train_2023_2024.parquet` | `1,497,642` | `78` (`flight_key` + `77` features) | Dual-purged initial training matrix (`0` arrival leaks `>= 2025-01-01 BRT`) | `77528205c639c9d9...` |
| `features_bridge_2024_purge.parquet` | `3,919` | `78` (`flight_key` + `77` features) | `2024-12-30..31` BRT bridge excluded from Fold 1, retained for Folds 2–12 | `24544d9f79a95655...` |
| `features_val_2025.parquet` | `769,429` | `78` (`flight_key` + `77` features) | Full 2025 validation matrix across 12 expanding rolling-origin folds | `13ab35c4ba08936c...` |
| `targets_dev_2023_2025.parquet` | `2,270,990` | `9` (keys, timestamps, `y_sev60`/`y_sev45`/`y_del15`, split) | Strictly separate labels & split metadata table | `9847acee6e911270...` |
| `feature_matrix_manifest.json` | — | — | Lineage digest (`data/manifest.json`), registry hash, `holdout_rows_accessed: 0` | — |

- **End-to-end 1-row serving latency & parity (`201` sampled `2023–2025` dev flights incl. real `dep_delay_min == -120` flight, `0` holdout rows):**
  - Pre-indexed `PointInTimeFeatureIndex` startup build (`2.27M` flights + `2.11M` METAR): `8.02 s`.
  - Per-component 1-row fast path: `schedule_calendar` **`0.37 ms` P50 / `0.45 ms` P95**, `historical_rates` **`1.62 ms` P50 / `1.89 ms` P95**, `network_cascade` **`2.45 ms` P50 / `2.84 ms` P95**, `weather_metar` **`0.92 ms` P50 / `1.08 ms` P95**.
  - Unified **`build_point_in_time_features()`** (all `77` features + scalar fast-path validation): **`8.73 ms` P50 / `9.35 ms` P95** (1-row `DataFrame`) and **`8.90 ms` P50 / `9.61 ms` P95** (`ScheduledFlight`).
  - End-to-end **`build_context_snapshot()`** (`ScheduledFlight -> ContextSnapshot` with `TimestampedObservation` causal verification): **`9.38 ms` P50 / `10.16 ms` P95** (`max_abs_diff = 2.274e-13 <= 1e-12` vs. offline batch).



