# Experiment 2 Historical-Label Integrity Audit

**Previous Experiment 2 status:** FROZEN
**Current status:** AMENDED — previous current-LEIE retrospective construction REVOKED
**Current LEIE historical completeness:** INCOMPLETE for 2019–2024 event history (survivor-only)
**Reinstated records retained in current LEIE?:** NO
**Official supplement archive horizon:** Live OIG site currently hosts January 2025–July 2026 monthly excl/rein files; older months are 404. Stated policy is “previous 12 months.”
**Historical cohort survivorship bias?:** YES if labels are built from current LEIE `EXCLDATE` filters
**2019 cohort:** VALID WITH LIMITATION (Wayback official-domain monthly files; PUF-linked primary 34)
**2020 cohort:** VALID WITH LIMITATION / UNDERPOWERED (23 PUF-linked primary)
**2021 cohort:** VALID WITH LIMITATION / UNDERPOWERED standalone (14)
**2022 cohort:** VALID WITH LIMITATION (24)
**2023 cohort:** VALID WITH LIMITATION (31)
**2024 cohort:** VALID WITH LIMITATION (29)
**2025 event cohort:** VALID WITH LIMITATION (official 2025 monthly files + one Wayback month for January 2025; PUF-linked primary **23**)
**Clean positive count:** 2024→2025 primary PUF-linked **23** (supersedes previous 22). Multi-year reconstructed PUF-linked primary: 34 / 23 / 14 / 24 / 31 / 29 / 23
**Gate C0:** C0_PASS_MULTIYEAR
**Experiment 2 execution allowed?:** NOT IN THIS PHASE. After Amendment 01 is adopted: YES WITH CONDITIONS. No M0–M6 model was trained.

Audit date: 2026-08-16  
No predictive model was trained. No Experiment 2 AUROC or AUPRC was computed.

---

## 1. Why this audit exists

The frozen Experiment 2 scope proposed year-forward CMS PUF → LEIE evaluation for 2018–2024 by reading a **current** LEIE snapshot and keeping rows whose `EXCLDATE` fell in year *t*+1.

HHS-OIG’s own downloadable-file documentation says that snapshot is **not** an event history. This audit tests whether that construction can support a defensible paper. It is authorized to conclude that the historical design is invalid.

---

## 2. Phase 1 — Current LEIE semantics (official)

Sources (accessed 2026-08-16; HTML snapshots already stored under `research/experiment_2/snapshots/`):

| Question | Official answer | Source |
|---|---|---|
| Does the downloadable LEIE contain only exclusions currently in effect? | Yes. “The LEIE Database CSV file contains **the entire dataset of all exclusions in effect**.” | [LEIE Database & Supplement Downloads](https://oig.hhs.gov/exclusions/leie-database-supplement-downloads/) |
| Are reinstated individuals/entities removed? | Yes. “Individuals and entities who have been reinstated **are removed** from this file.” | Same page |
| Is `EXCLDATE` available only for surviving current exclusions? | Yes. The record layout still has `EXCLDATE` / `REINDATE`, but reinstated people are deleted, so their `EXCLDATE` is not retained on the current file. In the local May 2026 snapshot every `REINDATE` is `00000000`. | Record layout PDF; local snapshot SHA-256 `9aee29ee97e21ae1f6f0b1c4349ef48bbd651ddb2409d3128b068c171f72acb6` |
| How often is the full file replaced? | Monthly. “Every month, this file is replaced with the most current version of the complete database.” Updates by the 10th. | Downloads page; Quick Tips |
| What historical supplement files are official today? | Live site (this audit): **2025-01 through 2026-07** `excl.csv` and `rein.csv`. Direct probes of `2024/24MMexcl.csv` and `2023/2312excl.csv` returned **HTTP 404**. | Live URLs under `https://oig.hhs.gov/exclusions/downloadables/{year}/` |
| How far back does the official supplement archive go? | OIG: “OIG only archives monthly supplement files for the **previous 12 months**. Older information is not available on the website or via phone call to Exclusions staff.” In practice on 2026-08-16 the page still listed all of 2025 plus 2026 YTD (longer than 12 months), but **not 2024 or earlier**. | Downloads page, “Supplements Archive” |

Reinstatement is not automatic; the person must apply and receive written notice (About Reinstatements; 42 C.F.R. 1001.3001–3005). Mandatory program-related / health-care-fraud exclusions have 5-year minima, so they survive longer on the current list than license or loan-default exclusions — but they do not all survive.

---

## 3. Phase 2 — How the previous positive counts were built

The counts 31 / 19 / 14 / 21 / 31 / 27 / 22 in `docs/EXPERIMENT_2_SCOPE.md` were **not** built from historical monthly action files.

| Item | What was actually used |
|---|---|
| LEIE source file | `data/raw/oig/oig_leie_updated.csv` (copied to `research/experiment_2/raw/oig/oig_leie_updated.csv`) |
| SHA-256 | `9aee29ee97e21ae1f6f0b1c4349ef48bbd651ddb2409d3128b068c171f72acb6` |
| Source-file date | Filesystem mtime **2026-05-19**; a **current-in-effect** snapshot |
| Current vs historical | **Current** |
| Construction | Filter `EXCLDATE` into calendar year *t*+1, require 10-digit NPI, PRIMARY codes, drop NPIs with any `EXCLDATE` ≤ 31 Dec *t*, inner-join year-*t* PUF `Rndrng_NPI` |
| Could reinstated exclusions be absent? | **Yes — by official design** |
| Completeness of “new exclusion during *t*+1” | **No** |
| Survivor-biased? | **Yes** |

The frozen protocol already *disclosed* current-list survivorship as a “live limitation,” then treated the resulting integers as confirmatory cohort sizes. That was an error. Disclosure does not convert a survivor-filtered stock into an event history.

---

## 4. Phase 3 — The bias, precisely

### Intended target

\[
Y(i,t,12)=1
\]

if NPI *i* experiences a **new** qualifying exclusion with `EXCLDATE` in calendar year *t*+1 and was not already excluded on 31 Dec *t*.

### What current-LEIE `EXCLDATE` filtering actually measures

\[
Y^{\mathrm{surv}}(i,t,12)=1
\]

if *i* has a qualifying exclusion **beginning** in *t*+1 **and that record is still present on the May 2026 current LEIE**.

That is a different estimand.

### Does \(Y^{\mathrm{surv}}\) systematically over-represent long / severe actions?

This audit **measured** the gap; it does not need to guess the sign.

Using reconstructed monthly-event files (Phase 6–7):

| Event year | Historical event rows | Still on current LEIE | Retention | Missing from current |
|---:|---:|---:|---:|---:|
| 2019 | 2,490 | 2,091 | **84.0%** | 399 |
| 2020 | 2,251 | 2,054 | 91.2% | 197 |
| 2021 | 1,600 | 1,509 | 94.3% | 91 |
| 2022 | 2,534 | 2,485 | 98.1% | 49 |
| 2023 | 2,294 | 2,239 | 97.6% | 55 |
| 2024 | 3,195 | 2,889 | 90.4% | 306 |
| 2025 | 2,583 | 2,471 | 95.7% | 112 |

2019 retention **by official authority** (historical events still on current LEIE):

| Code | *n* historical | Retained now | Reading |
|---|---:|---:|---|
| `1128b14` loan default | 30 | 63.3% | shortest / most often resolved |
| `1128b1` misdemeanor fraud | 34 | 70.6% | 3-year baseline |
| `1128b4` license | 479 | 79.1% | coterminous with state action |
| `1128a2` abuse/neglect | 229 | 84.7% | mandatory 5-year |
| `1128a1` program-related crimes | 1,171 | 85.7% | mandatory 5-year; **still loses 14%** |
| `1128a4` CS felony | 182 | 87.4% | mandatory 5-year |
| `1128a3` felony HC fraud | 311 | 87.1% | mandatory 5-year |
| `1128b7` kickbacks | 22 | 95.5% | longest tail in this cut |

So the survivor-biased target **does** over-represent longer and more severe authorities relative to the intended event target. The effect is **not** confined to license codes. Even `1128a1` is incomplete on a 7-year lag.

Of 291 reconstructed 2024 events missing from current LEIE, **33 (11.3%)** are directly found in official 2025–2026 **reinstatement** supplements (filled `REINDATE`). The rest are consistent with reinstatements outside the live 13-month rein window, profile deletions, or capture-timing residuals.

---

## 5. Phase 4–5 — Historical source search

### Tier 1 — Official historical full LEIE snapshots

**Not available** from OIG. The full `UPDATED.csv` is replaced in place each month. No dated full-file archive is offered.

Internet Archive **does** have captures of `https://oig.hhs.gov/exclusions/downloadables/UPDATED.csv` (66 distinct days, 2016-03-26 through 2026-04-07). Those are **current-as-of-capture stocks**, not event logs. They were **not** used as primary labels.

### Tier 2 — Official historical monthly supplements

**Live official, downloaded and hashed 2026-08-16:**

- 2025-01 … 2025-12 `excl.csv` and `rein.csv` (24 files) — HTTP 200 from `oig.hhs.gov`
- 2026-01 `excl.csv` and `rein.csv`

**Not on the live official site:** every 2024 and 2023 monthly URL probed → 404.

Schema of official monthly excl/rein files matches the LEIE record layout (`LASTNAME`…`WVRSTATE`). Monthly **reinstatement** files have **non-zero `REINDATE`** (the reinstatement date). Monthly **exclusion** files carry the new `EXCLDATE`.

File-name month ≠ `EXCLDATE` month. Example: `2501excl.csv` is almost entirely `EXCLDATE=2025-02-20`; `2512excl.csv` is mostly `2026-01-20`. OIG names files by publication cycle; events must be assigned by `EXCLDATE`.

Consequently, **January 2025 `EXCLDATE`s are almost entirely in `2412excl.csv`**, which OIG has already deleted. Official 2025-01–12 files cover February–December 2025 well and January 2025 almost not at all.

### Tier 3 — Internet Archive captures of official OIG monthly files

Wayback CDX (saved under `research/experiment_2/snapshots/wayback/`) lists official-domain `oig.hhs.gov/exclusions/downloadables/{year}/{yy}{mm}EXCL.csv` (and REIN) for:

| Year | Official-domain excl months in CDX | Official-domain rein months |
|---:|---:|---:|
| 2018 | 12/12 | 12/12 |
| 2019 | 12/12 | 12/12 |
| 2020 | 12/12 | 12/12 |
| 2021 | 12/12 (CDX retried after a 504) | 11–12/12 |
| 2022 | 12/12 | 12/12 |
| 2023 | 12/12 | 12/12 |
| 2024 | 12/12 | 12/12 |
| 2025 | 12/12 (also live) | 12/12 |

**Verification, not metadata trust:** 84 monthly **exclusion** captures (2018-01 through 2024-12) were downloaded with Wayback `id_` raw mode, checked for LEIE headers (`LASTNAME`, `EXCLTYPE`), and hashed. **84 / 84 OK.** Store: `research/experiment_2/raw/oig_wayback_excl/`. Download log: `research/experiment_2/derived/label_audit/wayback_excl_download_meta.json`.

`202412excl.csv` (capture `20260204221514` of `https://oig.hhs.gov/exclusions/downloadables/2024/2412EXCL.csv`) contains **270 rows with `EXCLDATE` in January 2025**, filling the official-archive January hole.

### Tier 4

Not used for labels. OpenSanctions and similar mirrors are current-list derivatives.

---

## 6. Phase 6 — Reconstruction test

Calendar-year *Y* events = unique person/NPI/`EXCLDATE`/`EXCLTYPE` keys with `EXCLDATE` year = *Y* in the union of verified monthly exclusion files (Wayback 2018–2024 + official 2025–2026-01).

| Year | Months with events | Historical events | With NPI | PRIMARY unique NPI | Completeness |
|---:|---:|---:|---:|---:|---|
| 2019 | 12/12 | 2,490 | 506 | 302 | COMPLETE (Tier 3) |
| 2020 | 12/12 | 2,251 | 530 | 293 | COMPLETE (Tier 3) |
| 2021 | 12/12 | 1,600 | 372 | 231 | COMPLETE (Tier 3) |
| 2022 | 12/12 | 2,534 | 629 | 328 | COMPLETE (Tier 3) |
| 2023 | 12/12 | 2,294 | 648 | 351 | COMPLETE (Tier 3) |
| 2024 | 12/12 | 3,195 | 888 | 435 | COMPLETE (Tier 3), residual mismatch vs current LEIE |
| 2025 | 12/12 | 2,583 | 719 | 357 | COMPLETE (Tier 2 official + 1 Tier 3 month) |

No months were imputed. 2021 CDX originally 504’d; a retry recovered the official originals before download.

Official 2025 **reinstatement** supplements (Tier 2) record 690 reinstatement rows with real `REINDATE`s spanning original exclusions from the 1980s through 2025. They document that removal from the current list is not theoretical.

---

## 7. Phase 7 — Historical-event vs current-LEIE method

See the table in §4. Additional PUF-linked PRIMARY comparison (exact NPI join to year-*t* PUF; prior-exclusion drop from current LEIE, which remains slightly leaky for washout):

| Feature → horizon | Old current-LEIE count (frozen scope) | Historical-event PUF-linked PRIMARY | Difference |
|---|---:|---:|---:|
| 2018 → 2019 | 31 | **34** | +3 |
| 2019 → 2020 | 19 | **23** | +4 |
| 2020 → 2021 | 14 | **14** | 0 |
| 2021 → 2022 | 21 | **24** | +3 |
| 2022 → 2023 | 31 | **31** | 0 |
| 2023 → 2024 | 27 | **29** | +2 |
| 2024 → 2025 | 22 | **23** | +1 |

The old integers were **survivor-biased undercounts**, more so for 2019–2020 than for 2023–2025. They are **not** the confirmatory labels.

2024 residuals in both directions (hist-not-current 306; current-not-hist 242) mean the 2024 Wayback captures are not a perfect census — another reason those years are **VALID WITH LIMITATION**, not gold-standard official archives.

---

## 8. Phase 8 — NPDB

NPDB **does** collect federal health-care-program exclusions (OIG is a reporter; NPDB Guidebook, Chapter E).

The **Public Use Data File** cannot repair NPI-level LEIE history:

- Federal law 42 U.S.C. § 11137(b) requires the public file to be in a form that does **not** permit identification of a practitioner or entity.
- The HRSA Data Use Agreement forbids using the file alone or with other data to identify or link to an individual or entity.

**NPDB PUBLIC DATA CANNOT REPAIR NPI-LEVEL HISTORICAL LEIE LABELS**

No NPDB public file was linked. No re-identification was attempted.

---

## 9. Phase 9 — Cohort classification

| Cohort | Label source after this audit | Class |
|---|---|---|
| 2018→2019 | Tier 3 monthly excl, 12/12 months | **VALID WITH LIMITATION** (archive provenance) |
| 2019→2020 | Tier 3 monthly excl, 12/12 | **VALID WITH LIMITATION** |
| 2020→2021 | Tier 3 monthly excl, 12/12 | **VALID WITH LIMITATION**; standalone **UNDERPOWERED** (14) |
| 2021→2022 | Tier 3 monthly excl, 12/12 | **VALID WITH LIMITATION** |
| 2022→2023 | Tier 3 monthly excl, 12/12 | **VALID WITH LIMITATION** |
| 2023→2024 | Tier 3 monthly excl, 12/12 | **VALID WITH LIMITATION** |
| 2024→2025 | Official 2025 monthly excl + Wayback `2412excl` for January | **VALID WITH LIMITATION** (strongest year) |
| Any 2018–2024 label built only from current LEIE `EXCLDATE` | Current snapshot | **SURVIVOR-BIASED** — **removed** |
| 2025→2026 | No 2025 PUF | **INVALID** (no feature year) |

Limitation that applies to every reconstructed year: the **previously-excluded washout** still uses the current LEIE (plus 2025 official rein files where they help). A person excluded at 31 Dec *t* and reinstated before May 2026 may be missing from that washout if their reinstatement month is outside the live rein archive.

---

## 10. Phase 10 — 2024 → 2025 special case

Official HHS-OIG **does** currently provide all 12 monthly 2025 exclusion and reinstatement supplements. Those files **do not** by themselves contain January 2025 `EXCLDATE`s (they sit in `2412excl.csv`).

After adding the verified Wayback capture of official `2412EXCL.csv`:

| Quantity | Count |
|---|---:|
| 2025 `EXCLDATE` events (all types) | 2,583 |
| Calendar months present | 1–12 |
| Events with valid NPI | 719 (718 unique) |
| PRIMARY reason-filter events | 1,153 (357 unique NPI) |
| PRIMARY NPIs not already excluded on current-LEIE as of 31 Dec 2024 | 347 |
| Of those, present on 2024 PUF | **23** |
| S-ANY PUF-linked | 57 |
| S-PLUS-LIC PUF-linked | 49 |
| S-MAND PUF-linked | 30 |

**This 23 supersedes the frozen-scope 22.** The +1 is the net of recovered January/non-surviving events minus washout differences. No model was fit on these 23.

---

## 11. Phase 11 — 2025 → 2026

CMS `data.json` (catalog modified 2026-05-21; temporal coverage **2013-01-01 / 2024-12-31**) has **no** Medicare Physician & Other Practitioners — by Provider file for calendar 2025.

**A 2025 provider-level CMS Physician PUF does not currently exist for this study.** No 2025→2026 cohort is created.

---

## 12. Phase 12 — Power reassessment (VALID / VALID WITH LIMITATION only)

Using reconstructed monthly-event PRIMARY labels and year-*t* PUF NPI sets:

| Cohort | Eligible N (approx., prior drop from current LEIE) | PRIMARY positives | Prevalence | Standalone ≥20? |
|---|---:|---:|---:|---|
| 2018→2019 | ~1,121,449 | 34 | 0.0030% | Yes |
| 2019→2020 | ~1,155,862 | 23 | 0.0020% | Yes |
| 2020→2021 | ~1,161,533 | 14 | 0.0012% | **No** |
| 2021→2022 | ~1,198,748 | 24 | 0.0020% | Yes |
| 2022→2023 | ~1,230,284 | 31 | 0.0025% | Yes |
| 2023→2024 | ~1,259,334 | 29 | 0.0023% | Yes |
| 2024→2025 | ~1,296,724 | 23 | 0.0018% | Yes |

Reportable evaluation years 2021–2024: 24+31+29+23 = **107** ≥ 100.  
Training origin 2018+2019: 34+23 = **57** ≥ 50.  
Number of temporal evaluation cohorts with valid labels: **6** reportable + 1 underpowered.

The **modeling design remains statistically defensible** after switching off survivor-biased labels. Frozen minimums were **not** lowered.

---

## 13. Phase 13 — Gate C0

**C0_PASS_MULTIYEAR**

A defensible multi-year event dataset can be reconstructed from (i) live official 2025 monthly supplements and (ii) verified Internet Archive captures of official HHS-OIG monthly exclusion CSVs for 2018–2024. The intended target is recoverable. The previous current-LEIE construction is not.

This is not C0_FAIL_SURVIVORSHIP: the problem was real, but it is repairable with action files.  
This is not C0_PASS_NARROW: six year-forward cohorts remain, not one.  
This is not C0_ALTERNATIVE_PROXY_REQUIRED: LEIE remains the proxy, with a corrected construction.

---

## 14. Phase 14 — Amendment

The previous `FROZEN` status applied to a **survivor-biased label construction**. That status is revoked for the construction, not for the scientific question.

Created:

- `docs/EXPERIMENT_2_PROTOCOL_AMENDMENT_01.md`
- `docs/EXPERIMENT_2_PROTOCOL_AMENDMENT_01.yaml`

Original files **preserved**:

- `docs/EXPERIMENT_2_SCOPE.md`
- `docs/EXPERIMENT_2_PROTOCOL.yaml`

The change is made **before** any Experiment 2 predictive result.

---

## 15. Phase 15 — Research consequences

The empirical source audit supports a **methods finding**, not a slogan:

> Public LEIE downloadables are a current-status list. Filtering `EXCLDATE` on a later snapshot drops 4–16% of a year’s exclusion events (more for older years and for shorter authorities) and therefore cannot be treated as a complete year-forward outcome.

That strengthens the paper’s reliability-audit frame (outcome-dataset versioning) **if** the reconstruction and the comparison table are reported. It does **not** replace Experiment 2’s external-validity question, and it does not license a “benchmarks mislead” title.

---

## 16. Final checks

- No Experiment 2 model was trained.
- No Experiment 2 AUROC/AUPRC was calculated.
- LEIE remains a **proxy**.
- Exclusion is not renamed fraud.
- Previous current-LEIE counts are labeled survivor-biased and are not confirmatory positives.
- 2025 PUF was not invented.

**Gate C0: C0_PASS_MULTIYEAR**  
**Next step:** adopt Amendment 01, then — and only then — run the pre-registered M0–M6 ladder on the reconstructed event labels.
