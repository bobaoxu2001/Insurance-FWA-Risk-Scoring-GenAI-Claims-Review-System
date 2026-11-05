#!/usr/bin/env python3
"""Experiment 2 final pre-run freeze verification.

Recomputes reconstructed monthly-event labels, source grades, washout
classes, and hashes. Does NOT train any predictive model.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
E2 = ROOT / "research" / "experiment_2"
WAYBACK_EXCL = E2 / "raw" / "oig_wayback_excl"
OFFICIAL_SUPP = E2 / "raw" / "oig_supplements"
CURRENT_LEIE = E2 / "raw" / "oig" / "oig_leie_updated.csv"
NPI_DIR = E2 / "derived" / "npi_sets"
OUT_DIR = E2 / "derived" / "freeze"
LABEL_DIR = OUT_DIR / "labels"
MANIFEST_DIR = E2 / "manifests"

PRIMARY_CODES = ("1128a1", "1128a3", "1128b1", "1128b7", "1128aa")
S_MAND = ("1128a1", "1128a2", "1128a3", "1128a4")
S_PLUS_LIC = PRIMARY_CODES + ("1128b4",)
S_PLUS_UNNEC = PRIMARY_CODES + ("1128b6",)
S_OBS = PRIMARY_CODES + ("1128b2",)

EXPECTED_AMENDMENT_COUNTS = {
    2018: 34,
    2019: 23,
    2020: 14,
    2021: 24,
    2022: 31,
    2023: 29,
    2024: 23,
}

PUF_META = {
    2018: ("puf_2018_npis.txt", 1_121_462),
    2019: ("puf_2019_npis.txt", 1_155_870),
    2020: ("puf_2020_npis.txt", 1_161_542),
    2021: ("puf_2021_npis.txt", 1_198_754),
    2022: ("puf_2022_npis.txt", 1_230_293),
    2023: ("puf_2023official_npis.txt", 1_259_343),
    2024: ("puf_2024_npis.txt", 1_296_739),
}

REQUIRED_HEADER = [
    "LASTNAME",
    "FIRSTNAME",
    "MIDNAME",
    "BUSNAME",
    "GENERAL",
    "SPECIALTY",
    "UPIN",
    "NPI",
    "DOB",
    "ADDRESS",
    "CITY",
    "STATE",
    "ZIP",
    "EXCLTYPE",
    "EXCLDATE",
    "REINDATE",
    "WAIVERDATE",
    "WVRSTATE",
]


def sha256_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    n = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
            n += len(chunk)
    return h.hexdigest(), n


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(obj) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256_text(payload)


def normalize_excltype(raw) -> str:
    if raw is None:
        return ""
    s = str(raw).strip()
    if not s:
        return ""
    return s.casefold()


def parse_yyyymmdd(raw) -> int | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s in {"0", "00000000"}:
        return None
    if not re.fullmatch(r"\d{8}", s):
        return None
    y, m, d = int(s[:4]), int(s[4:6]), int(s[6:8])
    if y < 1970 or y > 2027 or m < 1 or m > 12 or d < 1 or d > 31:
        return None
    return y * 10000 + m * 100 + d


def normalize_npi(raw) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s in {"0", "0000000000"}:
        return None
    if re.fullmatch(r"\d+", s):
        s = s.zfill(10)
    if re.fullmatch(r"\d{10}", s) and s != "0000000000":
        return s
    return None


def load_leie_csv(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"no header: {path}")
        fields = [c.strip().strip('"') for c in reader.fieldnames]
        if fields != REQUIRED_HEADER:
            raise ValueError(f"unexpected header in {path}: {fields}")
        reader.fieldnames = fields
        for rec in reader:
            rows.append(rec)
    return rows


def event_key(npi: str | None, last: str, first: str, bus: str, excldate: int, excltype: str) -> tuple:
    identity = npi if npi else f"NONPI|{last}|{first}|{bus}"
    return (identity, excldate, excltype)


def ingest_excl_file(path: Path, source_id: str, grade: str, file_year: int | None, file_month: int | None):
    rows = load_leie_csv(path)
    events = []
    raw_types = Counter()
    months = Counter()
    n_valid_npi = 0
    for rec in rows:
        excltype_raw = rec.get("EXCLTYPE", "")
        excltype = normalize_excltype(excltype_raw)
        raw_types[str(excltype_raw).strip()] += 1
        excldate = parse_yyyymmdd(rec.get("EXCLDATE"))
        npi = normalize_npi(rec.get("NPI"))
        if npi:
            n_valid_npi += 1
        if excldate is None:
            continue
        months[excldate // 100] += 1
        events.append(
            {
                "npi": npi,
                "excldate": excldate,
                "excltype": excltype,
                "excltype_raw": str(excltype_raw).strip(),
                "lastname": (rec.get("LASTNAME") or "").strip(),
                "firstname": (rec.get("FIRSTNAME") or "").strip(),
                "busname": (rec.get("BUSNAME") or "").strip(),
                "source_id": source_id,
                "grade": grade,
                "file": path.name,
                "file_year": file_year,
                "file_month": file_month,
            }
        )
    return {
        "path": str(path.relative_to(ROOT)),
        "n_rows": len(rows),
        "n_events_with_date": len(events),
        "n_valid_npi": n_valid_npi,
        "events": events,
        "raw_types": raw_types,
        "excldate_months": months,
    }


def ingest_rein_file(path: Path, source_id: str, grade: str):
    rows = load_leie_csv(path)
    recs = []
    for rec in rows:
        npi = normalize_npi(rec.get("NPI"))
        excldate = parse_yyyymmdd(rec.get("EXCLDATE"))
        reindate = parse_yyyymmdd(rec.get("REINDATE"))
        excltype = normalize_excltype(rec.get("EXCLTYPE"))
        recs.append(
            {
                "npi": npi,
                "excldate": excldate,
                "reindate": reindate,
                "excltype": excltype,
                "source_id": source_id,
                "grade": grade,
                "file": path.name,
            }
        )
    return recs


def load_puf_npis(year: int) -> set[str]:
    fname, expected = PUF_META[year]
    path = NPI_DIR / fname
    npis = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                npis.append(s)
    if len(npis) != expected:
        raise ValueError(f"PUF {year} NPI count {len(npis)} != expected {expected}")
    uniq = set(npis)
    if len(uniq) != len(npis):
        raise ValueError(f"PUF {year} has duplicate NPIs")
    return uniq


def cutoff_yyyymmdd(year: int) -> int:
    return year * 10000 + 1231


def year_of(yyyymmdd: int) -> int:
    return yyyymmdd // 10000


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LABEL_DIR.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "no_model_trained": True,
        "no_auroc_or_auprc_computed": True,
        "predictive_results_observed": False,
    }

    # ------------------------------------------------------------------
    # Source files
    # ------------------------------------------------------------------
    wayback_files = sorted(WAYBACK_EXCL.glob("*excl.csv"))
    official_excl = sorted(OFFICIAL_SUPP.glob("*excl.csv"))
    official_rein = sorted(OFFICIAL_SUPP.glob("*rein.csv"))
    if len(wayback_files) != 84:
        raise SystemExit(f"expected 84 wayback excl files, found {len(wayback_files)}")
    if len(official_excl) != 13:
        raise SystemExit(f"expected 13 official excl files, found {len(official_excl)}")
    if len(official_rein) != 13:
        raise SystemExit(f"expected 13 official rein files, found {len(official_rein)}")

    source_files = []
    all_events = []
    raw_type_counter = Counter()
    monthly_coverage = defaultdict(lambda: {"grade": None, "files": [], "n_rows": 0, "n_excldate_in_named_month": 0})

    for path in wayback_files:
        m = re.fullmatch(r"(20\d{2})(\d{2})excl\.csv", path.name)
        if not m:
            raise SystemExit(f"unexpected wayback name {path.name}")
        fy, fm = int(m.group(1)), int(m.group(2))
        digest, nbytes = sha256_file(path)
        ingested = ingest_excl_file(path, f"wayback_{path.name}", "B", fy, fm)
        named_month = fy * 100 + fm
        n_named = ingested["excldate_months"].get(named_month, 0)
        source_files.append(
            {
                "file": path.name,
                "relpath": str(path.relative_to(ROOT)),
                "kind": "monthly_exclusion",
                "grade": "B",
                "origin": "internet_archive_capture_of_official_oig_url",
                "file_year": fy,
                "file_month": fm,
                "sha256": digest,
                "bytes": nbytes,
                "n_rows": ingested["n_rows"],
                "n_events_with_date": ingested["n_events_with_date"],
                "n_valid_npi": ingested["n_valid_npi"],
                "excldate_months": {str(k): v for k, v in sorted(ingested["excldate_months"].items())},
            }
        )
        all_events.extend(ingested["events"])
        raw_type_counter.update(ingested["raw_types"])
        key = f"{fy:04d}-{fm:02d}"
        monthly_coverage[key]["grade"] = "B"
        monthly_coverage[key]["files"].append(path.name)
        monthly_coverage[key]["n_rows"] += ingested["n_rows"]

    for path in official_excl:
        m = re.fullmatch(r"(\d{2})(\d{2})excl\.csv", path.name)
        if not m:
            raise SystemExit(f"unexpected official excl name {path.name}")
        fy, fm = 2000 + int(m.group(1)), int(m.group(2))
        digest, nbytes = sha256_file(path)
        ingested = ingest_excl_file(path, f"official_{path.name}", "A", fy, fm)
        source_files.append(
            {
                "file": path.name,
                "relpath": str(path.relative_to(ROOT)),
                "kind": "monthly_exclusion",
                "grade": "A",
                "origin": "live_official_oig",
                "file_year": fy,
                "file_month": fm,
                "sha256": digest,
                "bytes": nbytes,
                "n_rows": ingested["n_rows"],
                "n_events_with_date": ingested["n_events_with_date"],
                "n_valid_npi": ingested["n_valid_npi"],
                "excldate_months": {str(k): v for k, v in sorted(ingested["excldate_months"].items())},
            }
        )
        all_events.extend(ingested["events"])
        raw_type_counter.update(ingested["raw_types"])
        key = f"{fy:04d}-{fm:02d}"
        # Official 2025-2026 files are grade A; do not silently overwrite a B month
        if monthly_coverage[key]["grade"] is None:
            monthly_coverage[key]["grade"] = "A"
        monthly_coverage[key]["files"].append(path.name)
        monthly_coverage[key]["n_rows"] += ingested["n_rows"]

    rein_records = []
    for path in official_rein:
        digest, nbytes = sha256_file(path)
        recs = ingest_rein_file(path, f"official_{path.name}", "A")
        source_files.append(
            {
                "file": path.name,
                "relpath": str(path.relative_to(ROOT)),
                "kind": "monthly_reinstatement",
                "grade": "A",
                "origin": "live_official_oig",
                "sha256": digest,
                "bytes": nbytes,
                "n_rows": len(recs),
                "n_with_npi": sum(1 for r in recs if r["npi"]),
                "n_with_reindate": sum(1 for r in recs if r["reindate"]),
            }
        )
        rein_records.extend(recs)

    leie_digest, leie_bytes = sha256_file(CURRENT_LEIE)
    current_rows = load_leie_csv(CURRENT_LEIE)
    current_by_npi: dict[str, list[dict]] = defaultdict(list)
    current_types = Counter()
    for rec in current_rows:
        excltype = normalize_excltype(rec.get("EXCLTYPE"))
        current_types[str(rec.get("EXCLTYPE", "")).strip()] += 1
        npi = normalize_npi(rec.get("NPI"))
        excldate = parse_yyyymmdd(rec.get("EXCLDATE"))
        reindate = parse_yyyymmdd(rec.get("REINDATE"))
        if npi and excldate:
            current_by_npi[npi].append(
                {"excldate": excldate, "excltype": excltype, "reindate": reindate}
            )
    source_files.append(
        {
            "file": CURRENT_LEIE.name,
            "relpath": str(CURRENT_LEIE.relative_to(ROOT)),
            "kind": "current_leie_snapshot",
            "grade": "A",
            "origin": "live_official_oig_current_in_effect",
            "role": "washout_and_comparison_only_not_event_census",
            "sha256": leie_digest,
            "bytes": leie_bytes,
            "n_rows": len(current_rows),
            "n_unique_npi": len(current_by_npi),
            "expected_sha256": "9aee29ee97e21ae1f6f0b1c4349ef48bbd651ddb2409d3128b068c171f72acb6",
            "sha256_match": leie_digest
            == "9aee29ee97e21ae1f6f0b1c4349ef48bbd651ddb2409d3128b068c171f72acb6",
        }
    )

    # Deduplicate events by identity/date/type; keep best grade (A > B)
    grade_rank = {"A": 0, "B": 1, "C": 2, "D": 3}
    best = {}
    for ev in all_events:
        key = event_key(
            ev["npi"],
            ev["lastname"],
            ev["firstname"],
            ev["busname"],
            ev["excldate"],
            ev["excltype"],
        )
        prev = best.get(key)
        if prev is None or grade_rank[ev["grade"]] < grade_rank[prev["grade"]]:
            best[key] = ev
    unique_events = list(best.values())

    # Event census by calendar year of EXCLDATE
    events_by_year: dict[int, list[dict]] = defaultdict(list)
    npi_events: dict[str, list[dict]] = defaultdict(list)
    for ev in unique_events:
        events_by_year[year_of(ev["excldate"])].append(ev)
        if ev["npi"]:
            npi_events[ev["npi"]].append(ev)

    year_census = []
    for y in range(2017, 2027):
        evs = events_by_year.get(y, [])
        months = sorted({e["excldate"] // 100 % 100 for e in evs})
        with_npi = [e for e in evs if e["npi"]]
        primary = [e for e in evs if e["excltype"] in PRIMARY_CODES]
        primary_npi = {e["npi"] for e in primary if e["npi"]}
        grades = sorted({e["grade"] for e in evs})
        year_census.append(
            {
                "calendar_year": y,
                "n_unique_events": len(evs),
                "n_with_npi": len(with_npi),
                "n_unique_npi": len({e["npi"] for e in with_npi}),
                "n_primary_events": len(primary),
                "n_primary_unique_npi": len(primary_npi),
                "months_with_events": months,
                "n_months_with_events": len(months),
                "source_grades_present": grades,
                "complete_12_months": months == list(range(1, 13)),
            }
        )

    # Historical vs current retention (measurement, not a model)
    def event_match_key(ev):
        if ev["npi"]:
            return ("npi", ev["npi"], ev["excldate"], ev["excltype"])
        return (
            "name",
            ev["lastname"],
            ev["firstname"],
            ev["busname"],
            ev["excldate"],
            ev["excltype"],
        )

    current_keys = set()
    for npi, recs in current_by_npi.items():
        for rec in recs:
            current_keys.add(("npi", npi, rec["excldate"], rec["excltype"]))

    retention_rows = []
    for y in range(2019, 2026):
        evs = events_by_year.get(y, [])
        hist_keys = {event_match_key(e) for e in evs}
        hist_npi_keys = {k for k in hist_keys if k[0] == "npi"}
        still = hist_keys & current_keys
        missing = hist_keys - current_keys
        extra = {k for k in current_keys if k[2] and year_of(k[2]) == y} - hist_keys
        retention_rows.append(
            {
                "event_year": y,
                "hist_events": len(hist_keys),
                "hist_npi_events": len(hist_npi_keys),
                "still_on_current_leie": len(still),
                "missing_from_current": len(missing),
                "current_not_in_hist": len(extra),
                "retention_ratio": round(len(still) / len(hist_keys), 4) if hist_keys else None,
            }
        )

    # Official rein: NPI -> list
    rein_by_npi: dict[str, list[dict]] = defaultdict(list)
    for rec in rein_records:
        if rec["npi"] and rec["excldate"]:
            rein_by_npi[rec["npi"]].append(rec)

    # ------------------------------------------------------------------
    # PUF NPI sets
    # ------------------------------------------------------------------
    puf_sets = {}
    puf_hashes = {}
    for year, (fname, expected) in PUF_META.items():
        path = NPI_DIR / fname
        digest, nbytes = sha256_file(path)
        puf_sets[year] = load_puf_npis(year)
        puf_hashes[year] = {
            "file": fname,
            "relpath": str(path.relative_to(ROOT)),
            "sha256": digest,
            "bytes": nbytes,
            "n_npi": expected,
        }

    # Observed prior-exclusion indexes
    current_min_excl = {
        npi: min(r["excldate"] for r in recs) for npi, recs in current_by_npi.items()
    }
    monthly_excl_dates = {
        npi: sorted({e["excldate"] for e in evs}) for npi, evs in npi_events.items()
    }
    rein_min_excl = {}
    for npi, recs in rein_by_npi.items():
        dates = [r["excldate"] for r in recs if r["excldate"]]
        if dates:
            rein_min_excl[npi] = min(dates)

    def observed_prior(npi: str, t: int) -> dict:
        cut = cutoff_yyyymmdd(t)
        monthly_prior = [d for d in monthly_excl_dates.get(npi, []) if d <= cut]
        current_prior = current_min_excl.get(npi)
        current_is_prior = current_prior is not None and current_prior <= cut
        rein_prior = rein_min_excl.get(npi)
        rein_is_prior = rein_prior is not None and rein_prior <= cut
        # class C if official rein shows original excl <= t AND reindate <= t
        reinstated_before_cut = False
        if npi in rein_by_npi:
            for r in rein_by_npi[npi]:
                if r["excldate"] and r["excldate"] <= cut and r["reindate"] and r["reindate"] <= cut:
                    reinstated_before_cut = True
        still_on_current = current_is_prior
        observed_any = bool(monthly_prior) or current_is_prior or rein_is_prior
        if still_on_current:
            klass = "B"
        elif reinstated_before_cut or (monthly_prior and not still_on_current):
            # monthly prior + absent from current LEIE is consistent with later reinstatement
            # or with a non-surviving record; not a proven C unless rein file confirms
            klass = "C" if reinstated_before_cut else "C_inferred"
        elif observed_any:
            klass = "B"
        else:
            klass = "AD"  # A or D; not proven A
        return {
            "observed_any": observed_any,
            "monthly_prior": bool(monthly_prior),
            "current_prior": current_is_prior,
            "rein_prior": rein_is_prior,
            "reinstated_before_cut": reinstated_before_cut,
            "class": klass,
        }

    # Horizon primary NPIs by outcome year
    def primary_npis_in_year(y: int) -> set[str]:
        return {e["npi"] for e in events_by_year.get(y, []) if e["npi"] and e["excltype"] in PRIMARY_CODES}

    def any_npis_in_year(y: int) -> set[str]:
        return {e["npi"] for e in events_by_year.get(y, []) if e["npi"]}

    def code_npis_in_year(y: int, codes: tuple[str, ...]) -> set[str]:
        return {e["npi"] for e in events_by_year.get(y, []) if e["npi"] and e["excltype"] in codes}

    horizon_primary = {y: primary_npis_in_year(y) for y in range(2018, 2027)}
    horizon_any = {y: any_npis_in_year(y) for y in range(2018, 2027)}

    # Washout option implementations
    def ineligible(npi: str, t: int, option: str) -> bool:
        info = observed_prior(npi, t)
        if option == "current_only":
            return info["current_prior"]
        if option == "current_plus_official_rein":
            return info["current_prior"] or info["rein_prior"]
        if option == "option2_observed_permanent":
            return info["observed_any"]
        if option == "option3_first_observed_primary":
            # ineligible if any observed prior exclusion (same as option 2 for eligibility);
            # outcome restricted to first observed PRIMARY event later
            return info["observed_any"]
        raise KeyError(option)

    options = [
        "current_only",
        "current_plus_official_rein",
        "option2_observed_permanent",
    ]

    cohort_results = []
    option_counts = {opt: {} for opt in options}
    positive_tables = {}

    for t in range(2018, 2025):
        horizon = t + 1
        puf = puf_sets[t]
        primary_h = horizon_primary[horizon]
        linked_primary = primary_h & puf

        counts_by_option = {}
        dropped_by_option = {}
        pos_by_option = {}
        class_counts = Counter()
        class_among_linked_pos = Counter()

        # Classify every PUF NPI that has any observed exclusion signal; others are AD
        # Full classification of 1.2M AD is implicit.
        observed_in_puf = 0
        for npi in puf:
            # cheap path: only inspect NPIs that appear in any exclusion source
            if (
                npi in monthly_excl_dates
                or npi in current_min_excl
                or npi in rein_min_excl
            ):
                info = observed_prior(npi, t)
                if info["observed_any"]:
                    observed_in_puf += 1
                    class_counts[info["class"]] += 1

        for npi in linked_primary:
            info = observed_prior(npi, t)
            class_among_linked_pos[info["class"]] += 1

        for opt in options:
            dropped = {npi for npi in puf if ineligible(npi, t, opt)}
            eligible = puf - dropped
            positives = linked_primary - dropped
            # option 3 extra: first observed PRIMARY in reconstructed history equals this horizon
            if opt == "option3_first_observed_primary":
                first_ok = set()
                for npi in positives:
                    dates = [
                        e["excldate"]
                        for e in npi_events.get(npi, [])
                        if e["excltype"] in PRIMARY_CODES
                    ]
                    if dates and year_of(min(dates)) == horizon:
                        first_ok.add(npi)
                positives = first_ok
            n_eligible = len(eligible)
            n_pos = len(positives)
            n_neg = n_eligible - n_pos
            counts_by_option[opt] = {
                "n_puf": len(puf),
                "n_dropped": len(dropped),
                "n_eligible": n_eligible,
                "n_positive": n_pos,
                "n_negative": n_neg,
                "prevalence": (n_pos / n_eligible) if n_eligible else None,
            }
            dropped_by_option[opt] = len(dropped)
            pos_by_option[opt] = sorted(positives)
            option_counts[opt][t] = n_pos

        # Binding rule is option 2; also store amendment-comparable current+rein
        binding_pos = pos_by_option["option2_observed_permanent"]
        amendment_pos = pos_by_option["current_plus_official_rein"]
        current_pos = pos_by_option["current_only"]

        # Sensitivity code sets under binding washout
        dropped_bind = {npi for npi in puf if ineligible(npi, t, "option2_observed_permanent")}
        eligible_bind = puf - dropped_bind
        sens = {}
        for name, codes in [
            ("PRIMARY", PRIMARY_CODES),
            ("S_MAND", S_MAND),
            ("S_PLUS_LIC", S_PLUS_LIC),
            ("S_PLUS_UNNEC", S_PLUS_UNNEC),
            ("S_OBS", S_OBS),
            ("S_ANY", None),
        ]:
            if codes is None:
                cand = horizon_any[horizon]
            else:
                cand = code_npis_in_year(horizon, codes)
            sens[name] = len((cand & puf) - dropped_bind)

        # Months / source files contributing to this horizon
        horizon_events = events_by_year.get(horizon, [])
        files_used = sorted({e["file"] for e in horizon_events})
        grades_used = sorted({e["grade"] for e in horizon_events})
        months_avail = sorted({e["excldate"] // 100 % 100 for e in horizon_events})
        npi_valid_events = sum(1 for e in horizon_events if e["npi"])

        lookback_years = t - 2017  # 2018 archive start: t=2018 -> 1 year inclusive

        row = {
            "cohort_id": f"C{t}",
            "feature_year": t,
            "outcome_year": horizon,
            "n_puf": len(puf),
            "months_available": months_avail,
            "n_months_available": len(months_avail),
            "source_grades": grades_used,
            "monthly_source_files": files_used,
            "n_horizon_events": len(horizon_events),
            "n_horizon_events_with_npi": npi_valid_events,
            "n_horizon_primary_unique_npi": len(horizon_primary[horizon]),
            "n_puf_linked_primary_before_washout": len(linked_primary),
            "n_puf_with_observed_prior_exclusion": observed_in_puf,
            "class_counts_among_puf_with_observed_prior": dict(class_counts),
            "class_counts_among_linked_primary": dict(class_among_linked_pos),
            "lookback_years_inclusive_from_2018": lookback_years,
            "counts_by_option": counts_by_option,
            "sensitivity_under_option2": sens,
            "amendment01_expected_primary": EXPECTED_AMENDMENT_COUNTS[t],
            "option2_matches_amendment01": counts_by_option["option2_observed_permanent"]["n_positive"]
            == EXPECTED_AMENDMENT_COUNTS[t],
            "current_plus_rein_matches_amendment01": counts_by_option["current_plus_official_rein"]["n_positive"]
            == EXPECTED_AMENDMENT_COUNTS[t],
        }
        cohort_results.append(row)
        positive_tables[t] = {
            "option2": binding_pos,
            "current_plus_rein": amendment_pos,
            "current_only": current_pos,
        }

    # Write binding label tables
    label_table_hashes = {}
    for t, tables in positive_tables.items():
        path = LABEL_DIR / f"C{t}_primary_positives_option2.txt"
        text = "\n".join(tables["option2"]) + ("\n" if tables["option2"] else "")
        path.write_text(text, encoding="utf-8")
        digest, nbytes = sha256_file(path)
        label_table_hashes[f"C{t}"] = {
            "path": str(path.relative_to(ROOT)),
            "n_positive": len(tables["option2"]),
            "sha256": digest,
            "bytes": nbytes,
        }
        # also store amendment-comparable list for audit
        path2 = LABEL_DIR / f"C{t}_primary_positives_current_plus_rein.txt"
        text2 = "\n".join(tables["current_plus_rein"]) + ("\n" if tables["current_plus_rein"] else "")
        path2.write_text(text2, encoding="utf-8")

    # Raw EXCLTYPE freeze evidence
    primary_raw_forms = {
        k: v
        for k, v in raw_type_counter.items()
        if normalize_excltype(k) in PRIMARY_CODES
    }

    # CDX REIN availability (not downloaded)
    cdx_rein_months = {}
    cdx_dir = E2 / "snapshots" / "wayback"
    for y in range(2018, 2025):
        p = cdx_dir / f"cdx_downloadables_{y}.json"
        months = set()
        if p.exists():
            try:
                payload = json.loads(p.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                payload = []
            rows = payload if isinstance(payload, list) else payload.get("rows") or payload.get("cdx") or []
            for item in rows:
                url = ""
                if isinstance(item, dict):
                    url = item.get("original") or item.get("url") or ""
                elif isinstance(item, list) and len(item) >= 3:
                    url = str(item[2])
                u = url.lower()
                if "rein" in u and "oig.hhs.gov" in u:
                    mm = re.search(r"(\d{2})(\d{2})rein", u)
                    if mm:
                        months.add(mm.group(2))
        cdx_rein_months[y] = sorted(months)

    # Feature dictionary
    f0 = [
        "Tot_HCPCS_Cds",
        "Tot_Benes",
        "Tot_Srvcs",
        "Tot_Sbmtd_Chrg",
        "Tot_Mdcr_Alowd_Amt",
        "Tot_Mdcr_Pymt_Amt",
        "Tot_Mdcr_Stdzd_Amt",
    ]
    f1 = [
        "pymt_per_bene",
        "svcs_per_bene",
        "hcpcs_per_bene",
        "alwd_to_sbmtd",
        "pymt_per_srvc",
        "drug_pymt_share",
        "dual_share",
        "Bene_Avg_Age",
        "Bene_Avg_Risk_Scre",
        "avg_cc_pct",
        "entity_individual",
    ]
    f2 = f0 + f1
    feature_dictionary = {
        "EXTERNAL_F0_VOLUME": {
            "n": 7,
            "fields": [
                {"name": n, "source": n, "formula": "as_published", "category": "scale"}
                for n in f0
            ],
        },
        "EXTERNAL_F1_SAFE_NON_VOLUME": {
            "n": 11,
            "fields": [
                {
                    "name": "pymt_per_bene",
                    "source": ["Tot_Mdcr_Pymt_Amt", "Tot_Benes"],
                    "formula": "Tot_Mdcr_Pymt_Amt / Tot_Benes",
                },
                {
                    "name": "svcs_per_bene",
                    "source": ["Tot_Srvcs", "Tot_Benes"],
                    "formula": "Tot_Srvcs / Tot_Benes",
                },
                {
                    "name": "hcpcs_per_bene",
                    "source": ["Tot_HCPCS_Cds", "Tot_Benes"],
                    "formula": "Tot_HCPCS_Cds / Tot_Benes",
                },
                {
                    "name": "alwd_to_sbmtd",
                    "source": ["Tot_Mdcr_Alowd_Amt", "Tot_Sbmtd_Chrg"],
                    "formula": "Tot_Mdcr_Alowd_Amt / Tot_Sbmtd_Chrg",
                },
                {
                    "name": "pymt_per_srvc",
                    "source": ["Tot_Mdcr_Pymt_Amt", "Tot_Srvcs"],
                    "formula": "Tot_Mdcr_Pymt_Amt / Tot_Srvcs",
                },
                {
                    "name": "drug_pymt_share",
                    "source": ["Drug_Mdcr_Pymt_Amt", "Tot_Mdcr_Pymt_Amt"],
                    "formula": "Drug_Mdcr_Pymt_Amt / Tot_Mdcr_Pymt_Amt",
                },
                {
                    "name": "dual_share",
                    "source": ["Bene_Dual_Cnt", "Bene_Ndual_Cnt"],
                    "formula": "Bene_Dual_Cnt / (Bene_Dual_Cnt + Bene_Ndual_Cnt)",
                },
                {"name": "Bene_Avg_Age", "source": "Bene_Avg_Age", "formula": "as_published"},
                {
                    "name": "Bene_Avg_Risk_Scre",
                    "source": "Bene_Avg_Risk_Scre",
                    "formula": "as_published",
                },
                {
                    "name": "avg_cc_pct",
                    "source": "all Bene_CC_*_Pct on 81-field 2017+ schema",
                    "formula": "row_mean_of_nonmissing_Bene_CC_star_Pct",
                },
                {
                    "name": "entity_individual",
                    "source": "Rndrng_Prvdr_Ent_Cd",
                    "formula": "1 if I else 0",
                },
            ],
        },
        "EXTERNAL_F2_LEAK_FREE_ALL": {"n": 18, "fields": f2},
        "rules": {
            "divide_by_zero": "NaN_then_train_year_median",
            "do_not_use_plus_one_denominator": True,
            "cms_suppression": "keep_as_missing",
            "imputer": "train_year_median_only",
            "scaler": "train_year_mean_std_only",
            "no_one_hot_provider_type": True,
            "no_graph_or_full_table_features": True,
            "schema_2017_plus_81_fields": True,
            "schema_2016_not_confirmatory": True,
            "confirmatory_feature_years": [2018, 2019, 2020, 2021, 2022, 2023, 2024],
        },
    }
    feature_hash = sha256_json(feature_dictionary)

    report.update(
        {
            "primary_codes_normalized": list(PRIMARY_CODES),
            "raw_primary_excltype_forms": primary_raw_forms,
            "raw_excltype_top": raw_type_counter.most_common(40),
            "n_wayback_excl_files": len(wayback_files),
            "n_official_excl_files": len(official_excl),
            "n_official_rein_files": len(official_rein),
            "n_unique_events": len(unique_events),
            "year_census": year_census,
            "retention_vs_current_leie": retention_rows,
            "cdx_rein_months_listed_not_downloaded": cdx_rein_months,
            "n_official_rein_rows": len(rein_records),
            "n_official_rein_with_npi": sum(1 for r in rein_records if r["npi"]),
            "current_leie_sha256_ok": leie_digest
            == "9aee29ee97e21ae1f6f0b1c4349ef48bbd651ddb2409d3128b068c171f72acb6",
            "puf_hashes": puf_hashes,
            "cohorts": cohort_results,
            "label_table_hashes": label_table_hashes,
            "feature_dictionary_sha256": feature_hash,
            "monthly_coverage": {
                k: {
                    "grade": v["grade"],
                    "files": v["files"],
                    "n_rows": v["n_rows"],
                }
                for k, v in sorted(monthly_coverage.items())
            },
        }
    )

    # Compact stdout summary
    print("=== PRE-RUN FREEZE VERIFICATION (NO MODELS) ===")
    print(f"unique events: {len(unique_events)}")
    print(f"current LEIE sha256 match: {report['current_leie_sha256_ok']}")
    print(f"raw primary EXCLTYPE forms: {primary_raw_forms}")
    print("year census:")
    for row in year_census:
        if 2018 <= row["calendar_year"] <= 2025:
            print(
                f"  {row['calendar_year']}: events={row['n_unique_events']} "
                f"npi={row['n_unique_npi']} primary_npi={row['n_primary_unique_npi']} "
                f"months={row['n_months_with_events']} grades={row['source_grades_present']}"
            )
    print("retention:")
    for row in retention_rows:
        print(row)
    print("cohort positives by option:")
    print(
        f"{'t':>6} {'horiz':>6} {'amend':>6} {'cur':>6} {'cur+rein':>8} {'opt2':>6} "
        f"{'drop2':>6} {'elig2':>10} {'matchA':>6}"
    )
    for row in cohort_results:
        c2 = row["counts_by_option"]["option2_observed_permanent"]
        cc = row["counts_by_option"]["current_only"]
        cr = row["counts_by_option"]["current_plus_official_rein"]
        print(
            f"{row['feature_year']:6d} {row['outcome_year']:6d} "
            f"{row['amendment01_expected_primary']:6d} {cc['n_positive']:6d} "
            f"{cr['n_positive']:8d} {c2['n_positive']:6d} {c2['n_dropped']:6d} "
            f"{c2['n_eligible']:10d} {str(row['current_plus_rein_matches_amendment01']):>6}"
        )
        print(
            f"         linked_before_washout={row['n_puf_linked_primary_before_washout']} "
            f"observed_prior_in_puf={row['n_puf_with_observed_prior_exclusion']} "
            f"class_obs={row['class_counts_among_puf_with_observed_prior']} "
            f"class_pos={row['class_counts_among_linked_primary']}"
        )
        print(f"         sens={row['sensitivity_under_option2']}")
    print("label table hashes:")
    for k, v in label_table_hashes.items():
        print(f"  {k}: n={v['n_positive']} sha256={v['sha256']}")
    print(f"feature dictionary sha256: {feature_hash}")
    print(f"CDX REIN months listed (not downloaded): {cdx_rein_months}")

    out_json = OUT_DIR / "pre_run_freeze_verification.json"
    # source_files is large; keep hashes separately
    report["source_file_count"] = len(source_files)
    report["source_files"] = [
        {k: v for k, v in s.items() if k != "excldate_months"} for s in source_files
    ]
    out_json.write_text(json.dumps(report, indent=2, sort_keys=False), encoding="utf-8")
    print(f"wrote {out_json}")


if __name__ == "__main__":
    main()
