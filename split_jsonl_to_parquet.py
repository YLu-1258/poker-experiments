#!/usr/bin/env python3
"""
split_jsonl_to_parquet.py

Read a JSON Lines (.jsonl) file, put the first N lines into train.parquet,
and the remaining lines into test.parquet.

Uses pandas for simplicity. For very large files, increase --chunksize to limit memory usage.

Requirements:
  - pandas
  - pyarrow  (for Parquet writing)

Example:
  python split_jsonl_to_parquet.py data.jsonl --n 10000 --outdir ./out
  python split_jsonl_to_parquet.py data.jsonl.gz --n 50000 --train-name train.snappy.parquet --test-name test.snappy.parquet

Notes:
  - Compression defaults to "snappy". You can change with --compression (e.g., "gzip", "brotli", or "none").
  - Input compression is auto-inferred by pandas from the file extension (e.g., .gz).
"""

import argparse
import os
import sys
from typing import List, Optional

import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Split a JSONL into train/test Parquet by the first N lines.")
    p.add_argument("jsonl_path", help="Path to input JSONL (optionally compressed, e.g., .gz).")
    p.add_argument("--n", type=int, default=398, help="Number of lines to put in train.parquet (first N).")
    p.add_argument("--outdir", default=".", help="Directory to write output Parquet files (default: current dir).")
    p.add_argument("--train-name", default="train.parquet", help='Output filename for train (default: "train.parquet").')
    p.add_argument("--test-name", default="test.parquet", help='Output filename for test (default: "test.parquet").')
    p.add_argument(
        "--compression",
        default="snappy",
        choices=["snappy", "gzip", "brotli", "zstd", "lz4", "none"],
        help='Parquet compression codec (default: "snappy"). Use "none" for no compression.'
    )
    p.add_argument(
        "--chunksize",
        type=int,
        default=50000,
        help="Number of rows per chunk when streaming the JSONL (default: 50000)."
    )
    return p.parse_args()


def ensure_pyarrow():
    # pandas to_parquet requires an engine; prefer pyarrow
    try:
        import pyarrow  # noqa: F401
    except Exception:
        sys.stderr.write(
            "ERROR: pyarrow is required for Parquet writing.\n"
            "Install with: pip install pyarrow\n"
        )
        sys.exit(1)


def concat_and_write(dfs: List[pd.DataFrame], out_path: str, compression: str) -> None:
    if not dfs:
        # Write an empty parquet with no rows if needed
        # Create an empty DataFrame to maintain a valid file
        empty_df = pd.DataFrame()
        _write_parquet(empty_df, out_path, compression)
        return

    df = pd.concat(dfs, ignore_index=True)
    _write_parquet(df, out_path, compression)


def _write_parquet(df: pd.DataFrame, out_path: str, compression: str) -> None:
    engine = "pyarrow"
    parquet_compression = None if compression == "none" else compression
    df.to_parquet(out_path, index=False, engine=engine, compression=parquet_compression)


def main() -> None:
    args = parse_args()
    ensure_pyarrow()

    if args.n < 0:
        sys.stderr.write("--n must be nonnegative.\n")
        sys.exit(2)

    os.makedirs(args.outdir, exist_ok=True)
    train_path = os.path.join(args.outdir, args.train_name)
    test_path = os.path.join(args.outdir, args.test_name)

    train_chunks: List[pd.DataFrame] = []
    test_chunks: List[pd.DataFrame] = []

    remaining_train = args.n

    # Pandas will infer compression for input (.gz, etc.) automatically.
    # lines=True is essential for JSONL.
    try:
        reader = pd.read_json(
            args.jsonl_path,
            lines=True,
            chunksize=args.chunksize,
            compression="infer",
        )
    except ValueError as e:
        # If file is small, user might not want chunks; fallback to single read without chunksize
        if "chunksize" in str(e).lower():
            reader = [pd.read_json(args.jsonl_path, lines=True, compression="infer")]
        else:
            raise

    total_rows = 0
    for chunk in reader:
        if chunk is None or len(chunk) == 0:
            continue

        total_rows += len(chunk)

        if remaining_train <= 0:
            # All rows go to test
            test_chunks.append(chunk)
            continue

        if remaining_train >= len(chunk):
            # Entire chunk goes to train
            train_chunks.append(chunk)
            remaining_train -= len(chunk)
        else:
            # Split the chunk into train head and test tail
            train_part = chunk.iloc[:remaining_train]
            test_part = chunk.iloc[remaining_train:remaining_train+500]
            train_chunks.append(train_part)
            test_chunks.append(test_part)
            remaining_train = 0

    # Write outputs
    concat_and_write(train_chunks, train_path, args.compression)
    concat_and_write(test_chunks, test_path, args.compression)

    # Simple summary to stdout
    train_count = sum(len(c) for c in train_chunks) if train_chunks else 0
    test_count = sum(len(c) for c in test_chunks) if test_chunks else 0
    print(f"Wrote {train_count} rows to: {train_path}")
    print(f"Wrote {test_count} rows to: {test_path}")


if __name__ == "__main__":
    main()
