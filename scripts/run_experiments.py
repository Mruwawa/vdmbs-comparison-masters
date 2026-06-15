"""run_experiments.py — Full experiment orchestrator.

Runs all benchmarks for each dataset size in sequence:

  W2  Import data
  GT  Generate ground truth (geometry + semantic)
  W1  Search latency benchmarks (all k × concurrency × filter combinations)
  J1  Geometric recall quality eval (filter=false)
  J3  Filter-impact quality eval (filter=true results)
  J2  Semantic precision: search with queries_j2 + quality eval
  J4  LLM retrieval judge                          (N=10k only)
  J5  RAG end-to-end eval                          (N=10k only)

Common commands
---------------
  python scripts/run_experiments.py
  python scripts/run_experiments.py --sizes 10000 50000
  python scripts/run_experiments.py --skip-import
  python scripts/run_experiments.py --dry-run
  python scripts/run_experiments.py --dbs milvus qdrant
  python scripts/run_experiments.py --skip-llm
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

_ENV_FILE = Path(__file__).parent.parent / ".env"
if _ENV_FILE.exists():
    for _line in _ENV_FILE.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip())

PROJECT_ROOT = Path(__file__).parent.parent
SCRIPTS      = PROJECT_ROOT / "scripts"

ALL_DBS          = ["milvus", "qdrant", "redis"]
K_VALUES         = [5, 10, 20]
CONCURRENCIES    = [1, 10, 50]
FILTERS          = ["false", "true"]

RECORDS_FILES = {
    10_000:  "data/embeddings/documents_10k.parquet",
    50_000:  "data/embeddings/documents_50k.parquet",
    100_000: "data/embeddings/documents_100k.parquet",
}

VOLUME_PATHS = {
    "milvus": "volumes/milvus",
    "qdrant": "volumes/qdrant",
    "redis":  "volumes/redis",
}

QUERIES_MAIN  = "data/queries/queries.jsonl"
QUERIES_J2    = "data/queries/queries_j2.jsonl"
QUERIES_J4    = "data/queries/queries_j4_good.jsonl"
CHUNKS_10K    = "data/processed/chunks_10k.jsonl"

LLM_ONLY_SIZES = {10_000}



def _gt_dir(n: int, variant: str = "") -> str:
    """Return ground-truth directory for a given size and query variant."""
    label = f"{n // 1000}k"
    return f"data/ground_truth/{label}{'_' + variant if variant else ''}"


def _sentinel(name: str) -> Path:
    """Return path for a sentinel file that marks a step as done."""
    path = PROJECT_ROOT / "results" / "raw" / f".done_{name}"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _mark_done(name: str, dry_run: bool) -> None:
    if not dry_run:
        _sentinel(name).write_text("done\n", encoding="utf-8")


def _is_done(skip_if: str | None) -> bool:
    if skip_if is None:
        return False
    return (PROJECT_ROOT / skip_if).exists()


def step(
    label: str,
    cmd: list[str],
    skip_if: str | None = None,
    dry_run: bool = False,
    abort_on_error: bool = True,
) -> bool:
    """Run *cmd* (relative to project root) with skip and dry-run support."""
    if _is_done(skip_if):
        print(f"  [SKIP]  {label}")
        return True

    print(f"\n  [RUN]   {label}")
    if dry_run:
        print(f"          {' '.join(str(x) for x in cmd)}")
        return True

    result = subprocess.run(
        [sys.executable, *cmd],
        cwd=PROJECT_ROOT,
        env={**os.environ},
    )

    if result.returncode != 0:
        print(f"  [FAIL]  {label}  (exit {result.returncode})")
        if abort_on_error:
            sys.exit(result.returncode)
        return False

    print(f"  [OK]    {label}")
    return True



def do_import(n: int, db: str, dry_run: bool) -> None:
    sentinel = f".done_import_{db}_{n}"
    if _is_done(f"results/raw/{sentinel}"):
        print(f"  [SKIP]  W2 import {db} N={n:,}")
        return

    records = RECORDS_FILES[n]
    cmd = [
        str(SCRIPTS / "import_data.py"),
        "--db", db,
        "--size", str(n),
        "--records", records,
    ]
    vol = VOLUME_PATHS.get(db)
    if vol and (PROJECT_ROOT / vol).exists():
        cmd += ["--volume-path", vol]

    ok = step(f"W2  import {db:6s}  N={n:,}", cmd, dry_run=dry_run)
    if ok:
        _mark_done(f"import_{db}_{n}", dry_run)


def do_generate_gt(n: int, queries: str, variant: str, dry_run: bool) -> None:
    out_dir = _gt_dir(n, variant)
    geo_file = f"{out_dir}/geometry.jsonl"
    label = f"GT  {'(' + variant + ')':8s}  N={n:,}  ->  {out_dir}"
    step(
        label,
        [
            str(SCRIPTS / "generate_ground_truth.py"),
            "--embeddings", RECORDS_FILES[n],
            "--queries",    queries,
            "--gt-dir",     out_dir,
        ],
        skip_if=geo_file,
        dry_run=dry_run,
    )


def do_search(
    n: int, db: str, k: int, c: int, filt: str,
    queries: str | None, tag: str,
    dry_run: bool,
) -> None:
    filter_tag = "filter_true" if filt == "true" else "filter_false"
    suffix     = f"_{tag}" if tag else ""
    out_file   = f"results/raw/search_{db}_n{n}_k{k}_c{c}_{filter_tag}{suffix}.jsonl"
    label      = (
        f"W1  {db:6s}  N={n:,}  k={k:2d}  c={c:2d}  filter={filt}"
        + (f"  [{tag}]" if tag else "")
    )
    cmd = [
        str(SCRIPTS / "run_search_benchmark.py"),
        "--db", db, "--size", str(n),
        "--top-k", str(k), "--concurrency", str(c), "--filter", filt,
    ]
    if queries:
        cmd += ["--queries", queries]
    if tag:
        cmd += ["--run-tag", tag]

    step(label, cmd, skip_if=out_file, dry_run=dry_run)


def do_quality_eval(
    n: int, gt_variant: str, pattern: str, output: str, dry_run: bool
) -> None:
    gd = _gt_dir(n, gt_variant)
    step(
        f"Quality eval  ->  {output}",
        [
            str(SCRIPTS / "run_quality_eval.py"),
            "--ground-truth-geometry", f"{gd}/geometry.jsonl",
            "--ground-truth-semantic", f"{gd}/semantic.jsonl",
            "--run-id-pattern", pattern,
            "--output", output,
        ],
        skip_if=output,
        dry_run=dry_run,
    )



def run_for_size(n: int, dbs: list[str], args: argparse.Namespace) -> None:
    label = f"{n // 1000}k"
    print(f"\n{'#' * 64}")
    print(f"#  N = {n:,}  ({label})")
    print(f"{'#' * 64}")

    dry  = args.dry_run

    if not args.skip_import:
        for db in dbs:
            do_import(n, db, dry)

    do_generate_gt(n, QUERIES_MAIN, "",   dry)
    do_generate_gt(n, QUERIES_J2,   "j2", dry)

    print(f"\n  --- W1: search benchmark ({len(dbs)} DBs × {len(K_VALUES)} k"
          f" × {len(CONCURRENCIES)} c × {len(FILTERS)} filters) ---")
    for db in dbs:
        for k in K_VALUES:
            for c in CONCURRENCIES:
                for filt in FILTERS:
                    do_search(n, db, k, c, filt, None, "", dry)

    do_quality_eval(
        n, "",
        pattern=f"search_*_n{n}_*_filter_false.jsonl",
        output=f"results/aggregated/quality_j1_{label}.csv",
        dry_run=dry,
    )

    do_quality_eval(
        n, "",
        pattern=f"search_*_n{n}_*_filter_true.jsonl",
        output=f"results/aggregated/quality_j3_filter_true_{label}.csv",
        dry_run=dry,
    )

    print(f"\n  --- J2: semantic precision ({len(dbs)} DBs × {len(K_VALUES)} k) ---")
    for db in dbs:
        for k in K_VALUES:
            do_search(n, db, k, 1, "false", QUERIES_J2, "j2", dry)

    do_quality_eval(
        n, "j2",
        pattern=f"search_*_n{n}_*_j2.jsonl",
        output=f"results/aggregated/quality_j2_{label}.csv",
        dry_run=dry,
    )

    if n not in LLM_ONLY_SIZES:
        return

    if args.skip_llm:
        print("\n  [SKIP]  J4 + J5 (--skip-llm)")
        return

    if not os.environ.get("OPENAI_API_KEY"):
        print("\n  [WARN]  OPENAI_API_KEY not set — skipping J4 and J5")
        return

    print(f"\n  --- J4: LLM retrieval judge ({len(dbs)} DBs) ---")
    for db in dbs:
        do_search(n, db, 10, 1, "false", QUERIES_J4, "j4", dry)

    step(
        "J4  LLM retrieval judge  (all DBs, repetitions=5)",
        [
            str(SCRIPTS / "run_retrieval_judge.py"),
            "--chunks", CHUNKS_10K,
            "--run-id-pattern", f"search_*_n{n}_*_j4.jsonl",
        ],
        skip_if="results/aggregated/llm_judge_retrieval.jsonl",
        dry_run=dry,
    )

    print(f"\n  --- J5: RAG end-to-end eval ({len(dbs)} DBs) ---")
    for db in dbs:
        sentinel = f".done_j5_{db}_{n}"
        if _is_done(f"results/raw/{sentinel}"):
            print(f"  [SKIP]  J5 RAG eval {db}  N={n:,}")
            continue
        ok = step(
            f"J5  RAG eval {db:6s}  N={n:,}",
            [
                str(SCRIPTS / "run_rag_eval.py"),
                "--db",      db,
                "--size",    str(n),
                "--top-k",   "10",
                "--queries", QUERIES_J4,
            ],
            dry_run=dry,
            abort_on_error=False,
        )
        if ok:
            _mark_done(f"j5_{db}_{n}", dry)



def main() -> None:
    parser = argparse.ArgumentParser(
        description="Full experiment orchestrator — runs all benchmarks in order.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--sizes", nargs="+", type=int,
        default=[10_000, 50_000, 100_000],
        metavar="N",
        help="Dataset sizes to process (default: 10000 50000 100000)",
    )
    parser.add_argument(
        "--dbs", nargs="+", default=ALL_DBS,
        choices=ALL_DBS,
        help="Databases to include (default: all three)",
    )
    parser.add_argument(
        "--skip-import", action="store_true",
        help="Skip W2 import steps — assumes data is already loaded",
    )
    parser.add_argument(
        "--skip-llm", action="store_true",
        help="Skip J4 (LLM retrieval judge) and J5 (RAG eval)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print commands without executing them",
    )
    args = parser.parse_args()

    for n in args.sizes:
        if n not in RECORDS_FILES:
            parser.error(
                f"No records file configured for N={n}. "
                f"Supported: {sorted(RECORDS_FILES)}"
            )

    print("=" * 64)
    print("Experiment orchestrator")
    print(f"  sizes        : {args.sizes}")
    print(f"  databases    : {args.dbs}")
    print(f"  skip_import  : {args.skip_import}")
    print(f"  skip_llm     : {args.skip_llm}")
    print(f"  dry_run      : {args.dry_run}")
    print(f"  openai key   : {'SET' if os.environ.get('OPENAI_API_KEY') else 'NOT SET'}")
    print("=" * 64)

    for n in args.sizes:
        run_for_size(n, args.dbs, args)

    print(f"\n{'=' * 64}")
    print("All experiments complete.")


if __name__ == "__main__":
    main()
