"""Download the Gironde DVF files (if missing) and keep the Bordeaux rows

Run from the project root:
    python src/preprocessing.py

data.gouv.fr updates these files, so compare the SHA-256 with
results/source_snapshot.md to make sure you have the same snapshot
"""

import gzip
import shutil
from pathlib import Path

import pandas as pd
import requests

from config import BORDEAUX_INSEE_CODE, DVF_URL, TEST_YEAR, TRAIN_YEAR, bordeaux_data, raw_data


def download(url: str, destination: Path) -> None:
    """Download a .csv.gz and unzip it to destination"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    compressed = destination.with_name(destination.name + ".gz")
    with requests.get(url, stream=True, timeout=(10, 120)) as response:
        response.raise_for_status()
        with open(compressed, "wb") as file:
            for chunk in response.iter_content(chunk_size=1 << 20):
                file.write(chunk)
    with gzip.open(compressed, "rb") as source, open(destination, "wb") as target:
        shutil.copyfileobj(source, target)
    compressed.unlink()


def keep_bordeaux(year: int) -> None:
    if not raw_data(year).exists():
        print(f"Downloading DVF {year}")
        download(DVF_URL.format(year=year), raw_data(year))

    rows = pd.read_csv(raw_data(year), dtype={"code_commune": str}, low_memory=False)
    bordeaux = rows[rows["code_commune"] == BORDEAUX_INSEE_CODE]
    if bordeaux.empty:
        raise ValueError(f"No Bordeaux row in {raw_data(year)}")

    bordeaux_data(year).parent.mkdir(parents=True, exist_ok=True)
    bordeaux.to_csv(bordeaux_data(year), index=False)
    print(f"{year}: {len(rows):,} Gironde rows -> {len(bordeaux):,} Bordeaux rows")


def main() -> None:
    for year in (TRAIN_YEAR, TEST_YEAR):
        keep_bordeaux(year)


if __name__ == "__main__":
    main()
