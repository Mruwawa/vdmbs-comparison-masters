"""Drop all data from a target vector database.

Usage
-----
  python scripts/reset_database.py --db qdrant
  python scripts/reset_database.py --db milvus --yes
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from vectordb_benchmark.config import load_databases_config
from vectordb_benchmark.db import get_adapter
from vectordb_benchmark.logging import get_logger

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reset (drop) all data in a vector database")
    parser.add_argument("--db", required=True, choices=["milvus", "qdrant", "redis", "mock"])
    parser.add_argument("--databases-config", default="config/databases.yaml")
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip the confirmation prompt",
    )
    args = parser.parse_args()

    if not args.yes:
        answer = input(
            f"This will permanently delete all data in '{args.db}'. "
            "Type 'yes' to confirm: "
        ).strip()
        if answer.lower() != "yes":
            print("Aborted.")
            sys.exit(0)

    db_cfg = load_databases_config(args.databases_config)
    adapter = get_adapter(args.db, db_cfg)

    with adapter:
        adapter.reset()

    logger.info("Reset complete for '%s'.", args.db)


if __name__ == "__main__":
    main()
