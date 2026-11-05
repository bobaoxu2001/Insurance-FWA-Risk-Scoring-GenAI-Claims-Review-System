#!/usr/bin/env python3
"""Download official PUF CSVs if needed, verify SHA-256, extract F0/F1 columns.

Does not train models or compute AUROC/AUPRC.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

_EXP = Path(__file__).resolve().parent
if str(_EXP) not in sys.path:
    sys.path.insert(0, str(_EXP))

from features import SOURCE_COLS, add_derived_features, save_year_features  # noqa: E402
from hashutil import REPO_ROOT, sha256_file  # noqa: E402

PUF_DIR = _EXP / "raw" / "puf"

PUF_SPEC = {
    2018: {
        "url": "https://data.cms.gov/sites/default/files/2025-11/57ea60f2-ef4b-46f2-8778-c7a50fab1737/MUP_PHY_R25_P07_V20_D18_Prov.csv",
        "sha256": "04a10009a91cc0e26f75d6dfcdac77b0119f26566e3002ade3f48b67370a518f",
        "filename": "MUP_PHY_R25_P07_V20_D18_Prov.csv",
    },
    2019: {
        "url": "https://data.cms.gov/sites/default/files/2025-11/ac110c46-3429-4f3c-9348-56f0a5312cb8/MUP_PHY_R25_P07_V20_D19_Prov.csv",
        "sha256": "bd789342af70524356be846953a5c1943a041e423760c4c481f6dd64178f79b4",
        "filename": "MUP_PHY_R25_P07_V20_D19_Prov.csv",
    },
    2020: {
        "url": "https://data.cms.gov/sites/default/files/2025-11/056e8c6b-7e39-4945-b9a4-52d0a1cbbb9a/MUP_PHY_R25_P07_V20_D20_Prov.csv",
        "sha256": "6de6d53eaa8fd681a3513bbf691b410bcfcd040354dcd814f98317b87d71593a",
        "filename": "MUP_PHY_R25_P07_V20_D20_Prov.csv",
    },
    2021: {
        "url": "https://data.cms.gov/sites/default/files/2025-11/fc6ea9aa-12f0-4c2f-9909-6c8e06c961cf/MUP_PHY_R25_P07_V20_D21_Prov.csv",
        "sha256": "6b0a6281038371cc8bbf1a310c12d403dba4e24db6da17a5750be5af4eaa8bc5",
        "filename": "MUP_PHY_R25_P07_V20_D21_Prov.csv",
    },
    2022: {
        "url": "https://data.cms.gov/sites/default/files/2025-11/adcd20c5-4534-43cd-8dfa-881ebe7bacfd/MUP_PHY_R25_P07_V20_D22_Prov.csv",
        "sha256": "5c34a49258ea9c09933592667c802c24669e22b077b761a20b65dfa47bc62914",
        "filename": "MUP_PHY_R25_P07_V20_D22_Prov.csv",
    },
    2023: {
        "url": "https://data.cms.gov/sites/default/files/2025-04/22edfd1e-d17a-4478-ad6b-92cac2a5a3c4/MUP_PHY_R25_P05_V20_D23_Prov.csv",
        "sha256": "33dac951769eab332ad366f347c090a233de4404de2b3016a2a5e59b684de8cb",
        "filename": "MUP_PHY_R25_P05_V20_D23_Prov.csv",
        "local_source": REPO_ROOT
        / "data"
        / "raw"
        / "cms_partb"
        / "medicare_physician_by_provider_2023.csv",
    },
    2024: {
        "url": "https://data.cms.gov/sites/default/files/2026-05/7323ba02-52e7-4a86-b2ce-ad210c25d9aa/MUP_PHY_R26_P05_V10_D24_Prov.csv",
        "sha256": "e9e779645b5dd8fdd39e8533df525899b488a66863bb51ea8644ec59861feefc",
        "filename": "MUP_PHY_R26_P05_V10_D24_Prov.csv",
    },
}


def ensure_raw(year: int) -> Path:
    spec = PUF_SPEC[year]
    PUF_DIR.mkdir(parents=True, exist_ok=True)
    dest = PUF_DIR / spec["filename"]
    if year == 2023 and spec.get("local_source"):
        src = Path(spec["local_source"])
        if not dest.exists():
            if dest.is_symlink() or dest.exists():
                dest.unlink()
            dest.symlink_to(src.resolve())
        info = sha256_file(dest)
        if info["sha256"] != spec["sha256"]:
            raise RuntimeError(f"2023 PUF hash mismatch: {info['sha256']}")
        return dest
    if dest.exists():
        info = sha256_file(dest)
        if info["sha256"] != spec["sha256"]:
            raise RuntimeError(
                f"existing PUF {year} hash {info['sha256']} != {spec['sha256']}"
            )
        print(f"[{year}] raw present sha256 ok ({info['bytes']} bytes)", flush=True)
        return dest
    print(f"[{year}] downloading {spec['url']}", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    if tmp.exists():
        tmp.unlink()
    cmd = [
        "curl",
        "-L",
        "--fail",
        "-A",
        "Mozilla/5.0 experiment-2-research",
        "-o",
        str(tmp),
        spec["url"],
    ]
    subprocess.check_call(cmd)
    info = sha256_file(tmp)
    if info["sha256"] != spec["sha256"]:
        tmp.unlink()
        raise RuntimeError(
            f"downloaded PUF {year} hash {info['sha256']} != {spec['sha256']}"
        )
    tmp.rename(dest)
    print(f"[{year}] downloaded sha256 ok ({info['bytes']} bytes)", flush=True)
    return dest


def extract_year(year: int) -> Path:
    raw = ensure_raw(year)
    print(f"[{year}] extracting columns", flush=True)
    chunks = []
    usecols = list(SOURCE_COLS)
    for chunk in pd.read_csv(
        raw,
        usecols=usecols,
        dtype={"Rndrng_NPI": str, "Rndrng_Prvdr_Ent_Cd": str},
        chunksize=200_000,
        low_memory=False,
    ):
        chunks.append(chunk)
        if len(chunks) % 2 == 0:
            print(f"[{year}] rows so far {sum(len(c) for c in chunks):,}", flush=True)
    df = pd.concat(chunks, ignore_index=True)
    df["Rndrng_NPI"] = df["Rndrng_NPI"].astype(str).str.strip().str.zfill(10)
    if df["Rndrng_NPI"].duplicated().any():
        raise RuntimeError(f"duplicate Rndrng_NPI in PUF {year}")
    df = add_derived_features(df)
    meta = {
        "year": year,
        "raw_path": str(raw),
        "raw_sha256": PUF_SPEC[year]["sha256"],
        "n_rows": int(len(df)),
        "extracted_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "no_model_trained": True,
    }
    path = save_year_features(year, df, meta)
    meta_path = path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[{year}] wrote {path} n={len(df):,}", flush=True)
    return path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("years", nargs="+", type=int)
    args = p.parse_args()
    for y in args.years:
        extract_year(y)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
