"""Import documents into a target vector database.

Usage
-----
  python scripts/import_data.py --db qdrant --size 10000
  python scripts/import_data.py --db milvus  --size 100000
  python scripts/import_data.py --db redis   --size 10000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from vectordb_benchmark.config import load_databases_config, load_experiment_config
from vectordb_benchmark.data.loader import load_embeddings
from vectordb_benchmark.db import get_adapter
from vectordb_benchmark.benchmark.import_runner import ImportRunner
from vectordb_benchmark.logging import get_logger

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Import data into a vector database")
    parser.add_argument("--db", required=True, choices=["milvus", "qdrant", "redis", "mock"])
    parser.add_argument("--size", type=int, default=None, help="Max number of records to import")
    parser.add_argument("--config", default="config/experiment.yaml")
    parser.add_argument("--databases-config", default="config/databases.yaml")
    parser.add_argument(
        "--records",
        default=None,
        help="Path to embeddings parquet file; overrides the path from experiment.yaml "
             "(e.g. data/embeddings/documents_50k.parquet)",
    )
    parser.add_argument(
        "--volume-path",
        default=None,
        help="Path to the Docker volume directory to measure disk usage after import (W5)",
    )
    args = parser.parse_args()

    exp_cfg = load_experiment_config(args.config)
    db_cfg = load_databases_config(args.databases_config)

    records_path = args.records if args.records else exp_cfg.paths.records
    records = load_embeddings(records_path, limit=args.size)
    logger.info("Loaded %d records from %s", len(records), records_path)

    adapter = get_adapter(args.db, db_cfg)
    runner = ImportRunner(
        adapter=adapter,
        batch_size=exp_cfg.batch_size,
        results_dir=exp_cfg.paths.results_raw,
    )

    logger.info("Starting import → %s (size=%s)", args.db, args.size)
    with adapter:
        metrics = runner.run(
            records,
            dataset_size=args.size or len(records),
            data_volume_path=args.volume_path,
        )

    logger.info("Import complete: %s", metrics)


if __name__ == "__main__":
    main()
