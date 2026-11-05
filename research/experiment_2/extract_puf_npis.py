"""Extract unique Rndrng_NPI values from an official CMS by-Provider CSV.

Feasibility-only. Does not build features, labels, or models.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from pathlib import Path
import subprocess

OUT = Path("research/experiment_2/derived/npi_sets")

YEARS = {
    "2018": "https://data.cms.gov/sites/default/files/2025-11/57ea60f2-ef4b-46f2-8778-c7a50fab1737/MUP_PHY_R25_P07_V20_D18_Prov.csv",
    "2019": "https://data.cms.gov/sites/default/files/2025-11/ac110c46-3429-4f3c-9348-56f0a5312cb8/MUP_PHY_R25_P07_V20_D19_Prov.csv",
    "2020": "https://data.cms.gov/sites/default/files/2025-11/056e8c6b-7e39-4945-b9a4-52d0a1cbbb9a/MUP_PHY_R25_P07_V20_D20_Prov.csv",
    "2021": "https://data.cms.gov/sites/default/files/2025-11/fc6ea9aa-12f0-4c2f-9909-6c8e06c961cf/MUP_PHY_R25_P07_V20_D21_Prov.csv",
    "2022": "https://data.cms.gov/sites/default/files/2025-11/adcd20c5-4534-43cd-8dfa-881ebe7bacfd/MUP_PHY_R25_P07_V20_D22_Prov.csv",
    "2023official": "https://data.cms.gov/sites/default/files/2025-04/22edfd1e-d17a-4478-ad6b-92cac2a5a3c4/MUP_PHY_R25_P05_V20_D23_Prov.csv",
    "2024": "https://data.cms.gov/sites/default/files/2026-05/7323ba02-52e7-4a86-b2ce-ad210c25d9aa/MUP_PHY_R26_P05_V10_D24_Prov.csv",
}


def extract(year: str, url: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / f"puf_{year}_npis.txt"
    meta_path = OUT / f"puf_{year}_extract_meta.json"
    print(f"[{year}] start", flush=True)
    t0 = time.time()
    hasher = hashlib.sha256()
    n_rows = 0
    n_blank = 0
    npi_set: set[str] = set()
    bytes_read = 0
    status = None
    headers: dict[str, str] = {}

    class HashingIter:
        def __init__(self, raw):
            self.raw = raw

        def __iter__(self):
            nonlocal bytes_read
            while True:
                line = self.raw.readline()
                if not line:
                    break
                hasher.update(line)
                bytes_read += len(line)
                yield line.decode("utf-8", "replace")

    proc = subprocess.Popen(
        ["curl", "-sL", "-A", "Mozilla/5.0 research-feasibility", "--fail", url],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None
    try:
        reader = csv.reader(HashingIter(proc.stdout))
        header = next(reader)
        idx = header.index("Rndrng_NPI")
        for row in reader:
            n_rows += 1
            if not row:
                n_blank += 1
                continue
            npi = row[idx].strip()
            if npi:
                npi_set.add(npi)
            else:
                n_blank += 1
            if n_rows % 250000 == 0:
                print(
                    f"[{year}] rows={n_rows:,} unique={len(npi_set):,} "
                    f"bytes={bytes_read:,}",
                    flush=True,
                )
    finally:
        proc.stdout.close()
        err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"curl failed rc={rc} err={err[:500]}")

    dest.write_text("\n".join(sorted(npi_set)) + "\n")
    meta = {
        "year": year,
        "url": url,
        "accessed": "2026-08-16",
        "http_status": status,
        "response_headers": {
            k: headers.get(k)
            for k in ["last-modified", "content-type", "content-length", "etag"]
        },
        "bytes_read": bytes_read,
        "sha256_stream": hasher.hexdigest(),
        "n_rows": n_rows,
        "n_unique_npi": len(npi_set),
        "n_blank": n_blank,
        "duplicate_npi_rows": n_rows - n_blank - len(npi_set),
        "elapsed_sec": round(time.time() - t0, 1),
        "npi_list_path": str(dest),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"[{year}] DONE rows={n_rows:,} unique={len(npi_set):,} "
        f"bytes={bytes_read:,} sha256={hasher.hexdigest()} "
        f"sec={meta['elapsed_sec']}",
        flush=True,
    )


if __name__ == "__main__":
    year = sys.argv[1]
    extract(year, YEARS[year])
