# Notices, Data Attribution, and Simulation Disclosures

This repository's original source code and documentation are licensed under the MIT License (see [`LICENSE`](LICENSE)). Third-party datasets, meteorological archives, regulatory texts, and external reference tables consumed by this project remain subject to their respective upstream terms and are **not** relicensed under the MIT License.

---

## 1. Third-Party Data Sources, Attribution, and Licensing Terms

No raw, interim, or processed third-party dataset files (nor LLM recordings derived from real flight or weather data) are redistributed in this Git repository. All locally acquired datasets are traced by source URL, retrieval date, byte size, and SHA-256 digest in `data/manifest.json`.

| Source | Publisher / Maintainer | Licensing & Usage Terms | Repository Handling |
| --- | --- | --- | --- |
| **ANAC VRA (Voo Regular Ativo)** | Agência Nacional de Aviação Civil (ANAC), Brazil (`https://www.gov.br/anac/` · `https://dados.gov.br/`) | Brazilian public open data published under Brazil's Open Data Policy (Decree No. 8,777/2016) and ANAC portal terms of use; attribution to ANAC is required. | Acquired locally (`data/raw/vra/`); git-ignored and verified via `data/manifest.json`. |
| **ANAC Resolutions (Res. No. 400/2016, as amended by Res. No. 813/2026 and Res. No. 819/2026)** | Agência Nacional de Aviação Civil (ANAC), Brazil (`https://www.anac.gov.br/assuntos/legislacao`) | Official Brazilian federal normative acts; exempt from copyright under Brazilian Law No. 9,610/1998, Art. 8, IV. Provided strictly for software simulation, **not legal advice**. | Encoded as deterministic Python rules reflecting the compiled text in force on 2026-12-26. |
| **NOAA / IEM ASOS-METAR** | National Oceanic and Atmospheric Administration (NOAA / NWS), archived by the Iowa Environmental Mesonet (IEM), Iowa State University (`https://mesonet.agron.iastate.edu/request/download.phtml`) | NOAA/NWS weather observations are U.S. government public domain works; IEM distributes the archive free of charge with attribution requested to the Iowa Environmental Mesonet and no warranty of completeness or accuracy. | Acquired locally (`data/raw/iem_asos_metar/`); git-ignored and verified via `data/manifest.json`. |
| **OurAirports (`airports.csv`)** | OurAirports (`https://ourairports.com/data/`) | Public Domain (CC0 / dedicated to the public domain by OurAirports, provided as-is without warranty). Attribution included for provenance. | Acquired locally (`data/raw/ourairports/`); git-ignored and verified via `data/manifest.json`. |
| **Brazilian Holiday Calendar** | Brazilian federal public holidays (Laws No. 662/1949, 6,802/1980, 10,607/2002, and 14,759/2023), consumed via a pinned calendar package (`holidays`, MIT License, `https://github.com/vacanza/holidays`) or a locally tracked holiday table (`data/raw/holidays/`) | Official statutory holiday dates are public facts; if the `holidays` Python library is used, its MIT License notice applies and its exact version is locked in `uv.lock` and documented in `docs/DATA_SOURCES.md`. | Pinned library version or local raw table verified via `data/manifest.json`. |

### Regulatory Disclaimer (ANAC Resolutions)
The ANAC Resolution 400/2016 (as amended by Resolution 813/2026 and Resolution 819/2026) calculator in this project is an engineering implementation of deterministic passenger-assistance rules as of the reference date (**December 26, 2026**). It does not constitute legal advice and does not substitute for the official compiled regulatory text published by ANAC or airline contracts of carriage. Special provisions for passengers with disabilities or reduced mobility (and temporary ANAC emergency rules during widespread-impact events) are handled or explicitly declared as limitations in the rules engine and documentation.

---

## 2. Explicit Boundary: Real Data vs. Simulated B2B Layer

To maintain complete honesty in technical evaluations, documentation, and live walkthroughs, the project enforces a strict boundary between empirical records and simulated corporate travel context:

* **Real (Empirical) Layer:**
  * Historical domestic commercial flight schedules and operations from ANAC VRA (Jan/2023–Oct/2026).
  * Historical aviation weather bulletins from NOAA/IEM ASOS-METAR.
  * Brazilian aerodrome metadata from OurAirports and the Brazilian federal holiday calendar.
  * Current regulatory rules under ANAC Resolution No. 400/2016 as amended by Resolution No. 813/2026.
  * Candidate same-day backup flights extracted directly from that day's real VRA schedule.
* **Simulated B2B Layer (Explicitly Labeled in Code and UI):**
  * **Corporate travel policies** (rebooking caps by role, approval tiers, Spend Control category limits).
  * **Traveler profiles** (fictional executive names, generic/AI-generated avatars, fictional B2B company affiliations).
  * **Agenda criticality profiles** (routine trips, tight connections, non-postponable executive commitments).
  * **Fare classes** (Light / Flex) used for contingency workflow simulation.
  * **Spend Control pre-authorizations** (simulated limit checks; no real corporate card, bank, or issuer API is ever called).

### Non-Claims
* **No audited savings in BRL (R$):** This project does **not** claim audited financial savings, ROI, or monetary cost reductions in BRL (R$) or any other currency.
* **No live operational airline feed:** Historical replay relies on ANAC VRA records (~27-day publication lag) and does not connect to live airline operational feeds, GDS booking engines, or card-issuer systems.
* **No real passenger PII:** Every traveler identity shown in fixtures, tests, and the UI is fictional.

---

## 3. Canonical Historical Replay Statement (Reused by the UI)

All replay views, demos, and documentation must reuse the following disclosure:

> **Historical Replay Disclaimer:** This replay applies current regulatory rules (ANAC Resolution No. 400/2016 as amended by Resolution No. 813/2026) and simulated corporate travel policies to historical 2026 flights as a "what if this system were operating today" simulation.
