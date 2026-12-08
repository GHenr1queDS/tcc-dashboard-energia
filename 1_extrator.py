from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from tcc_energia.config import DATASETS
from tcc_energia.pipeline import ONSClient


def catalogar(start_year: int, end_year: int) -> None:
    client = ONSClient()
    print(f"Catálogo ONS — recursos CSV de {start_year} a {end_year}\n")
    for logical_name, dataset_id in DATASETS.items():
        metadata, resources = client.csv_resources(dataset_id, range(start_year, end_year + 1))
        print(f"[{logical_name}] {metadata.get('title')} ({dataset_id})")
        print(f"  Metadados atualizados em: {metadata.get('metadata_modified', 'N/D')}")
        for resource in resources:
            print(f"  {resource['detected_year']}: {resource.get('name')} — {resource.get('url')}")
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Audita o catálogo das fontes do ONS sem baixar os CSVs."
    )
    parser.add_argument("--start-year", type=int, default=datetime.now().year - 2)
    parser.add_argument("--end-year", type=int, default=datetime.now().year)
    args = parser.parse_args()
    catalogar(args.start_year, args.end_year)
