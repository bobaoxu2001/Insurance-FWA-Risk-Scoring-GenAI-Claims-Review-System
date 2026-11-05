# Experiment 2 — External Temporal Validation Scope

Status:

Experiment 0 Gate A: PASS
Experiment 1 Gate B1: PARTIAL

PotentialFraud provenance:
UNRESOLVED

LEIE role:
PROXY

Primary external outcome:
New OIG exclusion of a pre-specified program-integrity type with `EXCLDATE` in calendar year *t*+1, among year-*t* Part B billing NPIs not already excluded on or before 31 December *t*

Official provider-data source:
CMS Medicare Physician & Other Practitioners — by Provider (annual NPI-level Public Use File, 2013–2024; confirmatory schema 2017+)

Provider linkage key:
`Rndrng_NPI` = LEIE `NPI` (10-digit; `0000000000` treated as missing)

Number of feasible temporal cohorts:
4 reportable 12-month confirmatory cohorts (2021, 2022, 2023, 2024) plus 2018 as the training origin; 2019 and 2020 exist but are underpowered for standalone 12-month reporting

Primary cohort design:
Calendar-year behavioral order: features from PUF year *t* → prediction at 31 Dec *t* → new qualifying exclusion in year *t*+1

Narrow-label positives by cohort:
2018→2019: 31 (train origin); 2019→2020: 19 (UNDERPOWERED); 2020→2021: 14 (UNDERPOWERED); 2021→2022: 21; 2022→2023: 31; 2023→2024: 27; 2024→2025: 22

Primary metric:
AUPRC (AUROC required companion; AUPRC/π lift required for prevalence-normalized reading)

Gate C:
GATE_C — EXTERNAL TEMPORAL VALIDITY (numerical rule in §19)

Current paper framing:
What Do Public Provider-Risk Benchmarks Actually Measure? A Reliability Audit of Label Provenance, Aggregate Provider Signals, and Temporal External Validity

Experiment 2 execution status:
NOT STARTED

This document freezes Experiment 2A (external-data feasibility and temporal protocol). It does **not** amend `docs/RELIABILITY_AUDIT_RESEARCH_PROTOCOL.md`. It instantiates that protocol’s year-forward PUF × LEIE confirmatory task after Experiment 1.

No Experiment 2 predictive model was trained. No Experiment 2 AUROC or AUPRC was computed.

---

## 1. Why Experiment 2 is necessary

Experiments 0 and 1 speak only about the Kaggle `PotentialFraud` flag under the official 80/20 seed-42 split.

That flag’s construction remains unpublished. Strong benchmark discrimination — from volume *and* from safe non-volume aggregates — therefore cannot be interpreted as independently evidenced future misconduct. Master-protocol RQ3 asks how much ranking performance survives when the outcome is an independently sourced, future-occurring proxy event.

Experiment 2 is the first study in this program that can address **external temporal validity**. It is not a fraud-detection bake-off and it is not a methods paper.

---

## 2. Experiment 1 narrative correction

Do **not** frame Experiment 1 as “the benchmark is just volume.” That reading is no longer supported.

Frozen Experiment 1 facts:

| Quantity | Value |
|---|---:|
| F0 Volume AUROC | 0.9245 (recovery 97.30%) |
| F1 Safe Non-Volume AUROC | 0.9437 (recovery 99.33%) |
| F2 Leak-Free AUROC | 0.9483 |
| F3 Current Benchmark AUROC | 0.9501 |
| F3 − F1 | 0.0064 |
| F3 − F2 | 0.0019 |
| F2 − F0 incremental safe signal | 0.0238, paired 95% CI [0.0122, 0.0373] |
| Within-volume F3 AUROC | 0.8369 (drop 0.1133) |
| Gate B1 | PARTIAL |
| H1A / H1B / H1C / H1D | PASS / FAIL / FAIL / PASS |
| PotentialFraud construction | UNRESOLVED |

Correct current interpretation:

1. Provider-scale variables alone strongly predict the benchmark target.
2. Safe non-volume aggregate rate/intensity/mix variables also predict the benchmark extremely well.
3. Removing questionable/leaky extras barely changes performance (F3 − F2 = 0.0019).
4. Restricting evaluation away from the highest-reimbursement providers reduces discrimination materially, but substantial benchmark discrimination remains.
5. The construction of `PotentialFraud` remains unpublished.

The unresolved scientific question is therefore external validity: do these very strong benchmark relationships persist when the outcome is an independently sourced, future-occurring real-world **proxy** event?

---

## 3. Official external-data provenance

Kaggle is **not** the Experiment 2 source. The confirmatory provider table is an official CMS Public Use File.

### 3.1 Primary provider file

| Field | Official value |
|---|---|
| Dataset title | Medicare Physician & Other Practitioners — by Provider |
| Responsible organization | Centers for Medicare & Medicaid Services (CMS), HHS (bureau code 009:38) |
| Catalog landing page | https://data.cms.gov/provider-summary-by-type-of-service/medicare-physician-other-practitioners/medicare-physician-other-practitioners-by-provider |
| Data dictionary | https://data.cms.gov/resources/medicare-physician-other-practitioners-by-provider-data-dictionary |
| Methodology | https://data.cms.gov/resources/medicare-physician-other-practitioners-methodology |
| Catalog `data.json` identifier | https://data.cms.gov/data-api/v1/dataset/8889d81e-2ee7-448f-8713-f071038289b5/data-viewer |
| Catalog temporal coverage | 2013-01-01 / 2024-12-31 |
| Update frequency | Annual (`R/P1Y`); catalog `modified` 2026-05-21 |
| Unit of observation | One row per rendering National Provider Identifier (NPI) per calendar year |
| Provider identifier | `Rndrng_NPI` |
| Content | Use, payments, submitted charges, and beneficiary demographic and health characteristics organized by NPI |
| Claims basis | Original Medicare Part B fee-for-service administrative claims (CMS Chronic Conditions Data Warehouse) |
| Small-cell rule | CMS redacts data elements representing fewer than 11 beneficiaries |
| License / public-use | U.S. government work: https://www.usa.gov/government-works |
| Access level | Public |
| Download mechanism | Annual CSV on data.cms.gov (also JSON API). Not Kaggle. |

Verified annual CSVs (catalog `downloadURL`, accessed 2026-08-16):

| Year | Official CSV (current catalog vintage) | Stream SHA-256 (this study) | Rows = unique NPI |
|---|---|---|---:|
| 2018 | `.../2025-11/57ea60f2-.../MUP_PHY_R25_P07_V20_D18_Prov.csv` | `04a10009a91cc0e26f75d6dfcdac77b0119f26566e3002ade3f48b67370a518f` | 1,121,462 |
| 2019 | `.../2025-11/ac110c46-.../MUP_PHY_R25_P07_V20_D19_Prov.csv` | `bd789342af70524356be846953a5c1943a041e423760c4c481f6dd64178f79b4` | 1,155,870 |
| 2020 | `.../2025-11/056e8c6b-.../MUP_PHY_R25_P07_V20_D20_Prov.csv` | `6de6d53eaa8fd681a3513bbf691b410bcfcd040354dcd814f98317b87d71593a` | 1,161,542 |
| 2021 | `.../2025-11/fc6ea9aa-.../MUP_PHY_R25_P07_V20_D21_Prov.csv` | `6b0a6281038371cc8bbf1a310c12d403dba4e24db6da17a5750be5af4eaa8bc5` | 1,198,754 |
| 2022 | `.../2025-11/adcd20c5-.../MUP_PHY_R25_P07_V20_D22_Prov.csv` | `5c34a49258ea9c09933592667c802c24669e22b077b761a20b65dfa47bc62914` | 1,230,293 |
| 2023 | `.../2025-04/22edfd1e-.../MUP_PHY_R25_P05_V20_D23_Prov.csv` | `33dac951769eab332ad366f347c090a233de4404de2b3016a2a5e59b684de8cb` | 1,259,343 |
| 2024 | `.../2026-05/7323ba02-.../MUP_PHY_R26_P05_V10_D24_Prov.csv` | `e9e779645b5dd8fdd39e8533df525899b488a66863bb51ea8644ec59861feefc` | 1,296,739 |

The local repo file `data/raw/cms_partb/medicare_physician_by_provider_2023.csv` is **byte-identical** to the official 2023 CSV (same 495,304,913 bytes and SHA-256). It is an official CMS file, not a Kaggle derivative.

### 3.2 Revision / vintage behavior (lookahead risk, disclosed)

Historical year files currently offered on data.cms.gov are **R25/R26 reissues** (folder dates 2025-11 for 2013–2022; 2025-04 for 2023; 2026-05 for 2024). CMS republishes prior years under a common methodology. This study therefore reconstructs a **harmonized historical panel**, not the originally released vintage of each year.

An analyst standing on 31 December of year *t* would not yet have the public year-*t* PUF (typical release lag is on the order of 16–18 months after year end). Experiment 2’s primary protocol is **behavioral temporal order** (utilization that occurred in year *t*), not operational public-data availability order. Publication lag is a frozen limitation, not a license to use year *t*+1 utilization.

### 3.3 Schema stability

| Vintage | Fields | Chronic-condition percentages |
|---|---:|---|
| 2016 R25 reissue | 56 | **Absent** |
| 2017–2024 R25/R26 | 81 | Present; header identical to local 2023 |

Confirmatory features use the 81-column 2017+ schema. 2016 may be used only as an optional *t*−1 lookback source for 2017 and is **not** a confirmatory feature year.

### 3.4 Rejected as the Experiment 2 source

| Candidate | Why rejected |
|---|---|
| Kaggle Healthcare Provider Fraud tables | Remapped IDs; unpublished `PotentialFraud`; cannot year-forward |
| Medicare Physician PUF **by Provider and Service** | HCPCS-line grain; not the provider-year analog of Experiment 1 |
| CMS Program Statistics physician tables | Aggregates, not NPI-level |
| CMS Nursing Home Provider Information | Facility CCN grain; constructed quality/enforcement label; circular if used as FWA |
| Existing repo `medicare_partb_pipeline.py` object | Same-year 2023 billing ⋈ **current** LEIE membership; no type filter; no `EXCLDATE` window; labeled `excluded_for_fraud` — **invalid** confirmatory object (negative example only) |

### 3.5 Source provenance table (Experiment 2)

| Source | Organization | Real / synthetic | Unit | Time | Role here |
|---|---|---|---|---|---|
| Medicare Physician & Other Practitioners — by Provider | CMS | Real public utilization (suppressed small cells) | NPI-year | Calendar years 2013–2024 | Observation-window features |
| LEIE `UPDATED.csv` (current exclusions in effect) | HHS-OIG | Real federal administrative list | Individual or entity; NPI when present | Snapshot ~2026-05-19 locally; `EXCLDATE` 1977–2026 | Proxy outcome timing and type |
| LEIE Database Record Layout PDF | HHS-OIG | Official field dictionary | — | Current layout | Field semantics |
| SSA §1128 / 42 U.S.C. §1320a-7; §1128A / §1320a-7a | Congress / SSA / OIG authorities page | Statute | — | In force | Exclusion-reason taxonomy |
| Kaggle `PotentialFraud` table | Kaggle user rohitrox | Synthetic-schema derivative + unpublished flag | Provider | 2008–2009 window | **Not used** in Experiment 2 |

---

## 4. LEIE semantics

Official sources used (accessed 2026-08-16; snapshots under `research/experiment_2/snapshots/` and `research/experiment_2/raw/docs/`):

- https://oig.hhs.gov/exclusions/
- https://oig.hhs.gov/exclusions/leie-database-supplement-downloads/
- https://oig.hhs.gov/exclusions/leie-quick-tips-instructions/
- https://oig.hhs.gov/exclusions/background-information-exclusion-authorities/
- https://oig.hhs.gov/exclusions/about-reinstatements/
- Record layout: https://oig.hhs.gov/documents/root/10419/Current%20LEIE%20Database%20Record%20Layout.pdf
- Download: https://oig.hhs.gov/exclusions/downloadables/UPDATED.csv
- 42 U.S.C. §1320a-7 and §1320a-7a

### 4.1 What an exclusion means

OIG may exclude individuals and entities from **Federally funded health care programs** under SSA §1128 (42 U.S.C. §1320a-7) and, for some quality findings, §1156. Anyone who hires an excluded individual or entity may be subject to civil monetary penalties. Exclusion is an **administrative bar on program participation and payment**, not a research label for “this provider committed fraud.”

Mandatory exclusions (OIG *must* exclude) cover specified convictions. Permissive exclusions (OIG *may* exclude) cover a wide residual, including license actions, loan default, and derivative control of a sanctioned person.

### 4.2 What the downloadable file contains

OIG (LEIE Database & Supplement Downloads, accessed 2026-08-16):

- The CSV is “the entire dataset of **all exclusions in effect**.”
- It is replaced monthly with the most current complete database (by the 10th).
- **Individuals and entities who have been reinstated are removed.**
- Monthly supplement files (new exclusions; reinstatements) are archived for only the **previous 12 months**. Older monthly files are not available from OIG.
- Files named for month *M* contain actions taken during the **prior** month.
- SSNs are not in the downloadable file (Privacy Act).

**Implication:** a single current snapshot is a **survivorship sample** of still-excluded records. Time-limited exclusions that later ended (especially many `1128b4` license actions) drop off. Mandatory program-related and health-care-fraud convictions have statutory minima of 5 years, so survivorship bias is smaller for the frozen primary code set on horizons 2019–2025 than it would be for license-only labels.

### 4.3 Fields actually available

Official record layout (and the local snapshot columns):

`LASTNAME`, `FIRSTNAME`, `MIDNAME`, `BUSNAME`, `GENERAL`, `SPECIALTY`, `UPIN`, `NPI`, `DOB`, `ADDRESS`, `CITY`, `STATE`, `ZIP`, `EXCLTYPE`, `EXCLDATE`, `REINDATE`, `WAIVERDATE`, `WVRSTATE`.

- `EXCLDATE` is 8 characters (YYYYMMDD). This is the exclusion **effective date** on the list, not the date of underlying conduct.
- `REINDATE` is on the layout. In the current-in-effect file used here, **every `REINDATE` is `00000000`**, which is consistent with reinstated people being removed rather than retained with a filled reinstatement date.
- `NPI` is 10 characters. `0000000000` means not on file.
- Individuals are identified by name fields; entities by `BUSNAME`. In this snapshot: 79,853 individual / 3,401 entity / 2 neither / 0 both.

### 4.4 NPI completeness (this snapshot)

| Quantity | Value |
|---|---:|
| Total records | 83,256 |
| Records with real NPI | 8,608 (10.3%) |
| Records without NPI | 74,648 (89.7%) |
| Unique NPIs | 8,429 |
| NPIs with >1 LEIE row | 175 (max 3) |

Missing NPI cannot produce a positive under NPI linkage. Those records remain **invisible** to the PUF join. This is a frozen construct-validity limit, not something to “fix” with name matching.

### 4.5 Individual vs entity

Both appear. The Part B by-Provider PUF is dominated by individuals (`Rndrng_Prvdr_Ent_Cd` = I 1,196,535 / O 62,808 in 2023). Entity exclusions without NPI cannot match.

### 4.6 Historical code / documentation change

OIG’s public authorities table is the SSA §1128 schedule. LEIE `EXCLTYPE` strings in this snapshot are the compact codes `1128a1` … `1128b16`, `1128Aa`, `1156`, `1160`, `BRCH SA`, `BRCH CIA`. We did **not** find an official statement that these compact codes were renamed. We **did** find that the **project-local** `data/documents/oig_exclusion_codes.txt` misstates two official meanings (see §5). Experiment 2 uses statute + OIG authorities, not that local file.

### 4.7 Lag between conduct and exclusion

Official materials do not publish a numeric investigation-to-exclusion lag. Convictions, CMP proceedings, and license actions necessarily follow the underlying conduct, often by years. `EXCLDATE` is therefore a **lagged administrative event**, not an incident date. Experiment 2 predicts the administrative event, not the latent conduct date.

### 4.8 Historical file availability

No public full-history “all exclusions that ever existed” file. Only the current-in-effect list plus 12 months of supplements. Wayback or third-party mirrors are **not** adopted as primary sources.

### 4.9 Local snapshot used for feasibility

`data/raw/oig/oig_leie_updated.csv` (copied unedited to `research/experiment_2/raw/oig/oig_leie_updated.csv`)

- SHA-256: `9aee29ee97e21ae1f6f0b1c4349ef48bbd651ddb2409d3128b068c171f72acb6`
- Bytes: 15,468,470
- Filesystem mtime: 2026-05-19
- `EXCLDATE` range: 1977–2026 (2026 partial, consistent with a spring 2026 snapshot)
- Calendar year 2025 is complete in this snapshot; 2026 is not

Do not silently replace this file with a newer `UPDATED.csv`.

---

## 5. Exclusion-reason taxonomy

Classification uses OIG’s authorities page and 42 U.S.C. §1320a-7 / §1320a-7a. Local project text is **not** authority.

**A** = reasonably related to fraud / program-integrity misconduct  
**B** = ambiguous / mixed  
**C** = clearly unrelated to the proposed provider-risk task  
**D** = unknown

| `EXCLTYPE` (normalized) | Official meaning | Class | Documentary basis | In primary? |
|---|---|---|---|---|
| `1128a1` | Conviction of program-related crimes. Mandatory. Min. 5 years. | **A** | SSA §1128(a)(1); 42 U.S.C. §1320a-7(a)(1); OIG authorities | **Yes** |
| `1128a3` | Felony conviction relating to health care fraud. Mandatory. Min. 5 years. | **A** | §1128(a)(3); §1320a-7(a)(3) | **Yes** |
| `1128b1` | Misdemeanor conviction relating to fraud (LEIE does not split (b)(1)(A) health-care vs (b)(1)(B) non-health-care program). Permissive. Baseline 3 years. | **A** (with documented (b)(1)(B) ambiguity) | §1128(b)(1); §1320a-7(b)(1) | **Yes** |
| `1128b7` | Fraud, kickbacks, and other prohibited activities. Permissive. | **A** | §1128(b)(7); OIG authorities | **Yes** |
| `1128aa` | Civil monetary penalty / exclusion under SSA §1128A (false claims and related CMP). | **A** | SSA §1128A; 42 U.S.C. §1320a-7a (Secretary may exclude in the CMP proceeding) | **Yes** |
| `1128b2` | Conviction relating to obstruction of an investigation or audit. | **A** | §1128(b)(2); §1320a-7(b)(2). **Not** “theft/embezzlement” (that local wording is wrong). | No (sparse; sensitivity S-OBS only) |
| `1128b6` | Excessive charges, unnecessary services, or failure to meet recognized standards / HMO failure to furnish. | **B** | §1128(b)(6) — program integrity mixed with quality | Sensitivity S-PLUS-UNNEC |
| `1128b16` | False statement or misrepresentation of material fact. | **B** | §1128(b)(16) | No |
| `1128b5` | Exclusion or suspension under another federal or state health-care program. | **B** | §1128(b)(5) — derivative | No |
| `1128b8` | **Entities controlled by a sanctioned individual** (official). | **B** | §1128(b)(8); §1320a-7(b)(8). Local file’s “non-program fraud conviction” is **incorrect**. | No |
| `1128b11` | Failure to disclose required information (grouped with (b)(9)–(11)). | **B** | §1128(b)(9)–(11) | No |
| `1128b12` | Failure to grant immediate access. | **B** | §1128(b)(12) | No |
| `1128b15` | Individuals controlling a sanctioned entity. | **B** | §1128(b)(15) | No |
| `1128a4` | Felony conviction relating to controlled substances. | **B** | §1128(a)(4) — mandatory, but not a billing-fraud conviction | Sensitivity S-MAND |
| `1128b3` | Misdemeanor controlled-substance conviction. | **B** | §1128(b)(3) | No |
| `1128a2` | Conviction relating to patient abuse or neglect. | **C** | §1128(a)(2) — quality/safety, not claims integrity | S-MAND only |
| `1128b4` | License revocation, suspension, or surrender. Period = state action. | **C** | §1128(b)(4); ~40% of this LEIE snapshot (33,136 / 83,256) | S-PLUS-LIC only |
| `1128b14` | Default on health-education loan or scholarship. | **C** | §1128(b)(14) | No |
| `1156` | QIO quality-of-care finding. | **C** | SSA §1156; 42 U.S.C. §1320c-5 | No |
| `BRCH SA` | Breach of settlement agreement (OIG listing practice). | **B** | OIG listing; not a §1128 conviction class | No |
| `BRCH CIA` | Breach of corporate integrity agreement. | **B** | OIG listing | No |
| `1160` | Not identified on the OIG authorities table used here. | **D** | 8 records in snapshot | No |

Do **not** treat all exclusions as fraud. Do **not** rename exclusion “fraud.”

---

## 6. Primary target

### 6.1 Formal definition (fields that actually exist)

Let *i* be an NPI present on the year-*t* by-Provider PUF.

Let `EXCLDATE` and `EXCLTYPE` be taken from the frozen LEIE snapshot after normalizing `EXCLTYPE` (strip whitespace, case-fold; `1128Aa` → `1128aa`).

A **qualifying exclusion record** is a LEIE row with:

- a real NPI (10 digits, not `0000000000`);
- normalized `EXCLTYPE` ∈ **PRIMARY** = {`1128a1`, `1128a3`, `1128b1`, `1128b7`, `1128aa`};
- parseable `EXCLDATE`.

\[
Y(i,t,h{=}12) = 1
\]

if and only if *i* has at least one qualifying exclusion record with

\[
\mathrm{EXCLDATE} \in (31\ \mathrm{Dec}\ t,\ 31\ \mathrm{Dec}\ t{+}1]
\]

**and** *i* has **no** LEIE `EXCLDATE` ≤ 31 Dec *t* (any type).

Otherwise \(Y=0\).

Wording that may be used:

> We predict whether a billing NPI present in year-*t* public Part B utilization receives a **new OIG exclusion of a pre-specified program-integrity type** with `EXCLDATE` in calendar year *t*+1.

Wording that may **not** be used: “we detect fraud”; “LEIE ground-truth fraud”; “FWA label.”

`1128Aa` is retained in PRIMARY for continuity with the master protocol. In this snapshot it contributes almost no linked events (one `1128Aa` NPI in 2020). That does not authorize dropping it after seeing model results.

### 6.2 Sensitivity targets (frozen; cannot replace primary after results)

| ID | Definition |
|---|---|
| **S-MAND** | `1128a1`–`1128a4` (Bauder-style mandatory-only) |
| **S-PLUS-LIC** | PRIMARY ∪ `1128b4` |
| **S-PLUS-UNNEC** | PRIMARY ∪ `1128b6` |
| **S-OBS** | PRIMARY ∪ `1128b2` |
| **S-ANY** | any `EXCLTYPE` |
| **S-24M** | same PRIMARY codes; horizon calendar years *t*+1 and *t*+2 |

S-24M is **not** allowed to become the primary target because 12-month counts were smaller.

---

## 7. Linkage protocol

**Primary key:** exact string match of zero-padded 10-digit NPI.

| Side | Field |
|---|---|
| PUF | `Rndrng_NPI` |
| LEIE | `NPI` after excluding missing / `0000000000` |

Fuzzy name / specialty / address matching is **not** the primary linkage and will **not** be implemented in Experiment 2. If a later amendment required it, Experiment 2 would be reclassified **higher-risk** and stopped under this protocol.

### 7.1 PUF key quality (streamed official files)

Every year 2018–2024: **one row per NPI**, zero duplicate keys, zero blank NPIs.

### 7.2 LEIE key quality (frozen snapshot)

- Missing-key rate: **89.66%** of LEIE *records* have no usable NPI.
- Duplicate-key rate among NPI-bearing records: 175 / 8,429 unique NPIs have 2–3 rows.

### 7.3 Match of still-excluded NPIs into each PUF year

| PUF year | PUF unique NPI | LEIE unique NPI in PUF | 1–1 | 1–many (LEIE rows / NPI) | Previously excluded (any `EXCLDATE` ≤ 31 Dec *t*) still in PUF |
|---:|---:|---:|---:|---:|---:|
| 2018 | 1,121,462 | 1,154 | 1,135 | 19 | 13 |
| 2019 | 1,155,870 | — | — | — | 8 |
| 2020 | 1,161,542 | 710 | 701 | 9 | 9 |
| 2021 | 1,198,754 | — | — | — | 6 |
| 2022 | 1,230,293 | 359 | 354 | 5 | 9 |
| 2023 | 1,259,343 | 207 | 205 | 2 | 9 |
| 2024 | 1,296,739 | 103 | 103 | 0 | 15 |

The declining stock of already-excluded NPIs inside later PUFs is expected (excluded providers should not keep billing). Many-to-one (several LEIE rows, one NPI) is collapsed by **any qualifying event** in the horizon. One PUF NPI never maps to multiple PUF rows.

### 7.4 Why most primary exclusions do not match the PUF

Among 2024 PRIMARY records, 1,145 / 1,583 have no NPI. Of 438 unique PRIMARY NPIs, only 27 appear in the 2023 PUF. Unmatched NPIs are concentrated in counselor, nurse/aide, mental-health, home-health, pharmacist, and personal-care specialties — occupations that often do not appear as Medicare Part B **rendering** physicians.

Experiment 2’s population is therefore:

> Medicare Part B rendering NPIs in the by-Provider PUF,

not “all people who will ever appear on the LEIE.”

That restriction is frozen. Expanding to Part D Prescribers or DME PUFs is a **predeclared optional sensitivity**, not a post-hoc rescue.

---

## 8. Observation window

**Primary:** features constructed only from the year-*t* by-Provider file.

**Index / as-of date:** 31 December of year *t* (behavioral).

**Optional sensitivity lookback:** years *t* and *t*−1 if both 2017+ files exist. Not primary.

**Washout:** 0 days (primary). Sensitivity: drop positives with `EXCLDATE` in 1 Jan–31 Mar of *t*+1 (90-day washout).

Every candidate feature must be answerable: “Could these values have been computed from year-*t* utilization alone?” If not, exclude.

---

## 9. Prediction horizon

**Primary *h*:** 12 months = calendar year *t*+1 (`EXCLDATE` from 1 Jan *t*+1 through 31 Dec *t*+1).

**Sensitivity:** 24 months = *t*+1 and *t*+2. The 2024 24-month window includes partial 2026 and is **not** a confirmatory 24-month cohort.

**Previously excluded-provider rule:** drop NPI if any LEIE `EXCLDATE` ≤ 31 Dec *t*, any type.

**Censoring / end of data:**

- Snapshot completeness: through approximately April/May 2026.
- 2025 is treated as complete.
- 2026 is partial → cannot be a 12-month confirmatory horizon.
- No 2025 PUF exists in the catalog as of access, so there is no 2025→2026 cohort.

---

## 10. Cohort construction

### 10.1 Eligibility

NPI *i* is eligible for cohort *t* if:

1. *i* appears on the year-*t* by-Provider PUF;
2. *i* is not previously excluded (`EXCLDATE` ≤ 31 Dec *t*).

Negatives = eligible and \(Y=0\).

### 10.2 All measured 12-month PRIMARY counts

Deterministic NPI join only. No model.

| Cohort | Feature year *t* | Horizon | Eligible N | PRIMARY positives | Negatives | Prevalence | Standalone status |
|---|---:|---|---:|---:|---:|---:|---|
| C2018 | 2018 | 2019 | 1,121,449 | **31** | 1,121,418 | 0.00276% | Reportable; **training origin** |
| C2019 | 2019 | 2020 | 1,155,862 | **19** | 1,155,843 | 0.00164% | **UNDERPOWERED** (<20) |
| C2020 | 2020 | 2021 | 1,161,533 | **14** | 1,161,519 | 0.00121% | **UNDERPOWERED**; COVID-era utilization |
| C2021 | 2021 | 2022 | 1,198,748 | **21** | 1,198,727 | 0.00175% | Reportable evaluation |
| C2022 | 2022 | 2023 | 1,230,284 | **31** | 1,230,253 | 0.00252% | Reportable evaluation |
| C2023 | 2023 | 2024 | 1,259,334 | **27** | 1,259,307 | 0.00214% | Reportable evaluation |
| C2024 | 2024 | 2025 | 1,296,724 | **22** | 1,296,702 | 0.00170% | Reportable **final test** |

### 10.3 Frozen confirmatory design

**Four** standalone-reportable 12-month evaluation cohorts: **C2021, C2022, C2023, C2024**.

**Training origin:** C2018. C2019 may be added to training only. C2020 is excluded from **primary** training (COVID utilization + 14 positives) and is a predeclared robustness add-in only.

This is not manufacturing: every calendar year 2018–2024 that officially exists was counted; years below the predeclared 20-positive floor are not confirmatory tests.

Pooled PRIMARY positives on the four evaluation years: **21+31+27+22 = 101**.

### 10.4 Sensitivity 24-month PRIMARY (not primary)

| *t* | Horizon years | PRIMARY positives | Notes |
|---:|---|---:|---|
| 2018 | 2019–2020 | 67 | Non-overlapping with next 24-month block |
| 2020 | 2021–2022 | 63 | |
| 2022 | 2023–2024 | 83 | |
| 2023 | 2024–2025 | 57 | |
| 2024 | 2025–2026 | 35 | 2026 partial — not confirmatory |

Non-overlapping 24-month blocks 2018/2020/2022 pool to 213 PRIMARY positives. This remains sensitivity.

---

## 11. Positive-count feasibility

### 11.1 Broader 12-month filters (same eligibility)

| *t* | PRIMARY | S-MAND | S-PLUS-LIC | S-ANY |
|---:|---:|---:|---:|---:|
| 2018 | 31 | 38 | 36 | 48 |
| 2019 | 19 | 25 | 31 | 40 |
| 2020 | 14 | 16 | 18 | 25 |
| 2021 | 21 | 21 | 40 | 44 |
| 2022 | 31 | 37 | 43 | 53 |
| 2023 | 27 | 29 | 45 | 57 |
| 2024 | 22 | 29 | 47 | 54 |

Broader filters raise counts but do not replace PRIMARY.

### 11.2 Predeclared minimums (will not be lowered)

| Use | Minimum PRIMARY positives |
|---|---:|
| Model fitting (training pool) | **50** |
| Standalone cohort reporting / temporal test | **20** |
| Pooled confirmatory ranking claim | **100** |
| Bootstrap CIs | same as the evaluation set being resampled |
| Subgroup (specialty / entity) | **20** in the cell |
| Calibration (Brier/ECE) | **200**; otherwise **omit** |

Training pool C2018+C2019+C2021+C2022+C2023 = 31+19+21+31+27 = **129** ≥ 50.  
Final test C2024 = **22** ≥ 20.  
Pooled OOT evaluation C2021–C2024 = **101** ≥ 100.  
ECE: **omit** (101 < 200).

Feasibility verdict: **proceed with conditions** (rare events; wide CIs expected on C2024; NPI incompleteness; current-list survivorship; publication lag).

---

## 12. External feature dictionary

All features are row-local functions of the year-*t* PUF. No full-table rank, no full-graph statistic, no other year’s utilization, no LEIE field, no future dollar amount.

Division by zero → NaN → **training-year median** only.

### 12.1 Frozen EXTERNAL_F0 (provider scale)

| Feature | Source field(s) | Formula | Category | As-of *t*? | Experiment 1 analog |
|---|---|---|---|---|---|
| `Tot_HCPCS_Cds` | same | as published | size | Yes (year-*t* file) | `diagnosis/procedure` *counts* are not the analog; this is scale of code set |
| `Tot_Benes` | same | as published | panel size | Yes | `unique_beneficiaries` |
| `Tot_Srvcs` | same | as published | service volume | Yes | `total_claims` |
| `Tot_Sbmtd_Chrg` | same | as published | dollar volume | Yes | submitted-charge analog (not in Kaggle F0) |
| `Tot_Mdcr_Alowd_Amt` | same | as published | dollar volume | Yes | allowed analog |
| `Tot_Mdcr_Pymt_Amt` | same | as published | dollar volume | Yes | **`total_reimbursed`** |
| `Tot_Mdcr_Stdzd_Amt` | same | as published | dollar volume | Yes | standardized payment (no Kaggle twin) |

`Tot_Mdcr_Pymt_Amt` is the predeclared single-column scale ranker (M1).

2023 missingness on these seven fields: **0%**.

Drug/Med split totals are also scale. They are **not** in frozen F0 (avoid an unregistered 21-column volume dump). Drug intensity enters F1 only as a share.

### 12.2 Frozen EXTERNAL_F1 (safe non-volume)

| Feature | Source field(s) | Formula | Category | As-of *t*? | Experiment 1 analog |
|---|---|---|---|---|---|
| `pymt_per_bene` | `Tot_Mdcr_Pymt_Amt`, `Tot_Benes` | payment / beneficiaries | intensity | Yes | `reimbursement_per_beneficiary` |
| `svcs_per_bene` | `Tot_Srvcs`, `Tot_Benes` | services / beneficiaries | rate | Yes | `claim_frequency_per_beneficiary` |
| `hcpcs_per_bene` | `Tot_HCPCS_Cds`, `Tot_Benes` | HCPCS / beneficiaries | mix/intensity | Yes | code diversity (imperfect) |
| `alwd_to_sbmtd` | `Tot_Mdcr_Alowd_Amt`, `Tot_Sbmtd_Chrg` | allowed / submitted | intensity | Yes | no direct twin |
| `pymt_per_srvc` | `Tot_Mdcr_Pymt_Amt`, `Tot_Srvcs` | payment / services | intensity | Yes | `avg_reimbursed_per_claim` |
| `drug_pymt_share` | `Drug_Mdcr_Pymt_Amt`, `Tot_Mdcr_Pymt_Amt` | drug payment / total payment | mix | Yes | `inpatient_reimbursement_share` (different mix) |
| `dual_share` | `Bene_Dual_Cnt`, `Bene_Ndual_Cnt` | dual / (dual+nondual) | panel mix | Yes | no twin; 32.8% missing in 2023 |
| `Bene_Avg_Age` | same | as published | panel mix | Yes | no twin |
| `Bene_Avg_Risk_Scre` | same | as published | panel mix | Yes | no twin; 0% missing |
| `avg_cc_pct` | all `Bene_CC_*_Pct` columns on the 81-field schema | row-wise mean of non-missing CC percentages | panel mix | Yes (2017+) | `avg_chronic_conditions` |
| `entity_individual` | `Rndrng_Prvdr_Ent_Cd` | 1 if `I`, else 0 | type | Yes | none |

Do **not** one-hot 104 `Rndrng_Prvdr_Type` values (high-cardinality; not in Experiment 1).

2023 missingness notes: `Drug_Mdcr_Pymt_Amt` 11.6% (suppression); selected CC percentages 4.5–18.6%; `Bene_Dual_Cnt`/`Bene_Ndual_Cnt` 32.8%. Suppression indicators `Drug_Sprsn_Ind` / `Med_Sprsn_Ind` are **not** features.

### 12.3 Explicitly forbidden

- Full-table percentiles or z-scores
- Graph / sharing / PageRank / clustering
- Any LEIE column as a feature
- Any year ≠ *t* utilization in the primary window
- IDs, names, addresses, ZIP as features
- `EXCLDATE`, `EXCLTYPE` as features

---

## 13. F0 / F1 / F2 external mapping

| Set | Contents | *n* |
|---|---|---:|
| **EXTERNAL_F0_VOLUME** | 7 Tot_* scale fields in §12.1 | 7 |
| **EXTERNAL_F1_SAFE_NON_VOLUME** | 11 rate/mix fields in §12.2 | 11 |
| **EXTERNAL_F2_LEAK_FREE_ALL** | F0 ∪ F1 | 18 |

There is no EXTERNAL_F3. Experiment 1’s leaky graph/percentile columns have **no legitimate reconstruction** from a single NPI-year PUF row. Forcing them would invent lookahead.

Correspondence is conceptual, not column-identical. That is frozen.

---

## 14. Frozen model set

Pre-registered **before** any Experiment 2 predictive metric. No family will be added or dropped to serve a narrative.

| ID | Name | Specification |
|---|---|---|
| **M0** | Trivial | Constant score = training prevalence (AUPRC reference = π; AUROC = 0.5) |
| **M1** | Single provider-scale ranker | Raw `Tot_Mdcr_Pymt_Amt`; higher = higher risk; **not fit** |
| **M2** | Volume-family | Model class = M6 on EXTERNAL_F0 only |
| **M3** | Safe non-volume | M6 on EXTERNAL_F1 only |
| **M4** | Leak-free combined, transparent | M6 on EXTERNAL_F2 |
| **M5** | Same RF class as Experiments 0/1 | `RandomForestClassifier(n_estimators=200, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1)` on EXTERNAL_F2 |
| **M6** | Regularized logistic | `LogisticRegression(penalty="l2", class_weight="balanced", max_iter=1000, solver="lbfgs")`; C selected on the **validation cohort’s AUPRC** from {0.01, 0.1, 1, 10}; features standardized with **training** mean/std only |

Not allowed: gradient boosting, deep learning, LLMs, extra model families, test-driven C search, threshold tuning on the final test.

M5/M6 use the same feature set (F2) so RF vs logistic is a transparency contrast, not a feature hunt.

---

## 15. Temporal train / validation / test design

**Primary estimate is temporal.** A random provider split is forbidden as the headline number. A random split of pooled NPI-years may appear only as a **diagnostic** of H4-style inflation and must be labeled as such.

### Frozen rolling-origin

| Stage | Observation years used to **fit** | Year scored | Role |
|---|---|---|---|
| Origin | 2018 (+ optional 2019 in training only) | — | Training reservoir |
| Forward 1 | 2018 (+2019 if used) | 2021 | Rolling check |
| Validation | 2018, 2019, 2021 | 2022 | Validation (M6 C; no test peek) |
| Replicate | 2018, 2019, 2021, 2022 | 2023 | Rolling check |
| **Final test** | 2018, 2019, 2021, 2022, 2023 | **2024** | **Headline temporal test** |

C2020 is **out** of the primary training path. Robustness: repeat the final-test fit after adding 2020 to training.

Pooled out-of-time PRIMARY events on 2021–2024: **101**.

Imputation medians, scaler, and M6’s C are fit only on the training years of that stage. Test/forward years are never used to choose C.

---

## 16. Metrics

Prevalence on confirmatory cohorts is about 0.0017%–0.0028%. Raw AUPRC cannot be compared to Kaggle (π = 9.35%).

| Role | Metric |
|---|---|
| **Primary** | **AUPRC** (`average_precision_score`) on the scored year |
| Required companion | AUROC |
| Required normalized | Lift \(L = \mathrm{AUPRC} / \pi\) on the **same** scored set |
| Operating points | Recall and precision at review rates {0.1%, 0.5%, 1%, 2%, 5%} of scored NPIs |
| Calibration | **Omit** on LEIE (positives < 200) |
| Forbidden | Comparing raw AUPRC on LEIE to raw AUPRC on Kaggle without lift |

M0’s AUPRC is π. Lift of 1 is chance-level precision.

---

## 17. Statistical uncertainty

- Resampling unit: **NPI** (one per year). Never claim rows.
- 1,000 percentile bootstrap resamples of the **scored** year, seed 42, stratified on *Y* when both classes permit.
- Paired bootstrap for Δ(AUPRC) and Δ(AUROC) between M1/M2/M3/M4/M5 on the same NPIs.
- If a scored year has <20 positives, do not publish a standalone CI as confirmatory.
- Multiple comparisons: Gate C and the three family contrasts in §18 are the family. Subgroups are descriptive.

---

## 18. External-validity hypotheses

**Frozen Experiment 2 question:**

> Do provider-level aggregate utilization and intensity patterns that nearly saturate the standard PotentialFraud benchmark retain comparable discrimination when evaluated against independently sourced future OIG exclusions of pre-specified program-integrity types, under strict year-forward validation?

“Comparable” is defined only by the thresholds below — not by informal reading of a single AUROC.

PotentialFraud and LEIE are **different labels**. Identical AUROC is **not** required.

### 18.1 Retention vs the benchmark (different-label, not a paired test)

Let \(A_E\) be **final-test AUROC** of M5 (RF on EXTERNAL_F2).  
Let \(L_E\) be **final-test AUPRC lift** of the same model.  
Benchmark reference (not a paired sample): Experiment 1 F2 AUROC = 0.9483.

| Label | Rule (final test C2024, unless INCONCLUSIVE) |
|---|---|
| **Strong external retention** | \(A_E \ge 0.80\) **and** the 95% CI lower bound of \(L_E > 5\) |
| **Partial retention** | \(0.65 \le A_E < 0.80\), or \(A_E \ge 0.80\) but lift CI lower bound \(\le 5\); **and** point \(L_E > 2\) |
| **Weak external validity** | \(A_E < 0.65\) **or** the 95% CI **upper** bound of \(L_E \le 2\) |

Justification: 0.80 AUROC is conventional “good” discrimination on a new task and is far below the 0.95 benchmark, so the bar does not demand cloned AUROC. Lift CI > 5 means precision is not a near-prevalence artifact. Lift upper bound ≤ 2 is near-random ranking on the metric that respects base rate. 0.65 is a conventional “poor-to-fair” cutoff, not a value chosen to make collapse easy.

Pooled 2021–2024 OOT scores are a **required companion** using the same thresholds; they do not replace C2024 as the headline test.

### 18.2 Family contrasts on the external task (ranking may change)

On the final test (and reported on each rolling year):

| ID | Contrast | Supported if |
|---|---|---|
| **H2-VOL** | Volume still dominates | AUROC(M2)/AUROC(M4) ≥ 0.95 **or** AUROC(M4)−AUROC(M2) ≤ 0.030 |
| **H2-SAFE** | Safe non-volume is weak | AUROC(M4)−AUROC(M3) ≥ 0.050 |
| **H2-INC** | Safe features add increment | AUROC(M4)−AUROC(M2) ≥ 0.020 **and** paired AUPRC or AUROC CI excludes 0 |

A reversal (M3 ≫ M2) is scientifically interesting and is **Scenario D**, not a protocol failure.

---

## 19. Gate C

# GATE_C — EXTERNAL TEMPORAL VALIDITY

Scored after Experiment 2 **execution** (not in this phase). Uses C2024 M5 AUROC \(A_E\) and AUPRC lift \(L_E\) unless the inconclusive clause triggers.

| Decision | Numerical condition | Neutral meaning |
|---|---|---|
| **INCONCLUSIVE** | C2024 positives < 20, **or** pooled OOT PRIMARY positives < 50, **or** the 95% CI for \(A_E\) includes both <0.65 and ≥0.80 | Not enough information |
| **PASS FOR RELIABILITY-AUDIT NARRATIVE** | Weak external validity (§18.1) on C2024 **and** not contradicted by pooled OOT (pooled also weak, or pooled INCONCLUSIVE) | Strong benchmark discrimination does not translate to this future-exclusion proxy |
| **PARTIAL** | Partial retention on C2024, or C2024 weak but pooled OOT partial/strong, or C2024 strong but pooled OOT weak | Mixed / limited external validity |
| **FAIL / EXTERNAL VALIDITY STRONG** | Strong external retention on C2024 **and** pooled OOT is strong or partial (not weak) | Simple provider aggregates retain substantial ranking value on the future-exclusion proxy |

“PASS” here means **the reliability-audit concern is supported**. It is **not** defined as “whatever number most damages the benchmark.” Strong external AUROC is a **Gate C fail** for that audit narrative.

If C2024 is INCONCLUSIVE but pooled OOT 2021–2024 is decisive, report pooled as the Gate C basis and say so explicitly.

---

## 20. Negative-result policy

All five scenarios remain allowed.

| Scenario | If we observe | Frozen interpretation |
|---|---|---|
| **A** | Weak external validity | Excellent PotentialFraud discrimination does not translate to the future-exclusion proxy. |
| **B** | Partial retention | Limited external validity; do not claim collapse or vindication. |
| **C** | Strong retention on multiple cohorts | Weakens the benchmark-validity critique; provider aggregates may carry real prospective signal **for this proxy**. Still not “fraud detection.” |
| **D** | Volume weak, safe non-volume strong | Further downgrade any remaining volume-centered headline. |
| **E** | Infeasible / underpowered / failed linkage | Do not manufacture an external-validation claim. Paper stays a benchmark/provenance audit. |

---

## 21. Paper-framing consequences

Decided **now**, not after seeing AUROC.

| Gate C | Allowed eventual framing |
|---|---|
| PASS FOR RELIABILITY-AUDIT NARRATIVE | “High benchmark discrimination does not establish temporal external validity on an independently sourced future-exclusion proxy.” |
| PARTIAL | “Benchmark-saturating aggregates transfer only partially to future exclusion ranking; claims must stay qualified.” |
| FAIL / EXTERNAL VALIDITY STRONG | “Simple provider aggregates predict both the constructed benchmark flag and future OIG exclusions of specified types.” Still not a fraud-detector paper. |
| INCONCLUSIVE | Paper remains a **benchmark / provenance audit only**. Drop “temporal external validity” from the title. |

The sensational title “Public Benchmarks Mislead Insurance Fraud Research” remains **forbidden** unless later evidence and Gates A+D independently support a much stronger claim. They do not, today.

---

## 22. Feasibility kill conditions

Do **not** start Experiment 2 modeling if any hold. Thresholds are explicit.

| ID | Kill if | Status now |
|---|---|---|
| K1 | Pooled PRIMARY positives on reportable evaluation years < 50 | **Not killed** (101) |
| K2 | Fewer than two reportable 12-month cohorts | **Not killed** (four) |
| K3 | Primary linkage is not a direct unique identifier | **Not killed** (NPI) |
| K4 | Fuzzy/entity-resolution matching would be required as primary | **Not killed** |
| K5 | `EXCLDATE` missing or unusable | **Not killed** |
| K6 | Year-*t* features cannot be built from a single official annual file | **Not killed** (2017+ schema stable) |
| K7 | Target types cannot be documented | **Not killed** |
| K8 | Eligible N changes by >50% year-to-year without a documented file-size reason | **Not killed** (smooth 1.12M→1.30M) |
| K9 | Official files unavailable or license forbids research use | **Not killed** (public U.S. government works) |

Conditions that remain **live limitations** (not kills): NPI missingness 89.7% on LEIE records; occupational selection into the Part B PUF; current-list survivorship; PUF publication lag; R25/R26 reissue vintage; C2024 has only 22 positives; ECE impossible.

---

## 23. Data / source manifests

Machine-readable:

- `research/experiment_2/manifests/source_manifest.json`
- `research/experiment_2/manifests/feasibility_manifest.json`

Supporting snapshots (not raw PUF CSVs except the already-local 2023 file):

- `research/experiment_2/raw/oig/oig_leie_updated.csv` (unedited copy)
- `research/experiment_2/raw/docs/` (OIG record layout, Special Advisory Bulletin, monthly “Updated LEIE Information”)
- `research/experiment_2/snapshots/` (OIG HTML, CMS `data.json`, 42 U.S.C. §1320a-7 text)
- `research/experiment_2/derived/npi_sets/` (unique-NPI extracts + stream hashes)
- `research/experiment_2/derived/schemas/` (first-line headers)

Raw official PUFs for 2018–2022 and 2024 were **streamed** for NPI extraction and hashed; they were not retained as 400–500 MB copies. Execution of Experiment 2 must re-download those CSVs to `research/experiment_2/raw/puf/` using the frozen URLs and **abort** if SHA-256 differs.

Acquisition rules (frozen):

1. Authoritative CMS / OIG URLs only.
2. Never edit a raw file.
3. Record URL, access date, original filename, SHA-256.
4. Do not replace the frozen LEIE snapshot with a newer monthly `UPDATED.csv`.
5. Archives, if used later, keep the original compressed bytes plus an extraction log.

---

## 24. Exact Experiment 2 execution plan

Do this only after this scope is accepted. Still **no modeling in 2A**.

1. Re-download official by-Provider CSVs for 2018, 2019, 2021, 2022, 2023, 2024 (and 2020 only if the COVID robustness path is run) into `research/experiment_2/raw/puf/`. Verify SHA-256 against this document.
2. Leave the frozen LEIE snapshot untouched.
3. Build one eligible NPI-year table per cohort: F0/F1/F2 features from year *t* only; `Y` from the frozen target; drop previously excluded NPIs.
4. Unit tests: no LEIE field in `X`; no year ≠ *t* utilization; F2 = F0 ∪ F1; NPI uniqueness; positive counts match this scope (±0, deterministic).
5. Run the rolling-origin ladder M0–M6. No extra models. No test-driven features.
6. Write `docs/EXPERIMENT_2_RESULT.md` and score Gate C with the frozen rule.
7. Do not start paper prose beyond that result file.

### This phase integrity

- No Experiment 2 RF, logistic, or boosting model was trained.
- No Experiment 2 AUROC or AUPRC was calculated.
- No random split was adopted as the main design.
- LEIE is named a **proxy**.
- Exclusion is not renamed fraud.
- Features are defined to precede outcomes.
- Linkage, positive counts, cohorts, features, metrics, and Gate C are frozen.
- Negative results are explicitly allowed.

**Experiment 2A status: FROZEN.**  
**Experiment 2 modeling status: NOT STARTED.**

---

*End of Experiment 2 frozen scope.*
