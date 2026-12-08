from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from tcc_energia.config import DATASETS
from tcc_energia.pipeline import ONSClient


def auditar() -> int:
    client = ONSClient()
    failures = 0
    print("Auditoria das APIs que alimentam o dashboard\n")
    for logical_name, dataset_id in DATASETS.items():
        try:
            metadata = client.dataset_metadata(dataset_id)
            csv_count = sum(
                str(resource.get("format", "")).upper() == "CSV"
                for resource in metadata.get("resources", [])
            )
            print(
                f"OK  {logical_name:<18} {dataset_id:<20} CSVs: {csv_count:<3} atualização: {metadata.get('metadata_modified', 'N/D')}"
            )
        except Exception as error:
            failures += 1
            print(f"ERRO {logical_name:<18} {dataset_id:<20} {error}")
    return failures


if __name__ == "__main__":
    raise SystemExit(1 if auditar() else 0)
