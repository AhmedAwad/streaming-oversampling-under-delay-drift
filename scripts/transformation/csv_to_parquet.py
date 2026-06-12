"""
Convert all CSV files in a directory tree to Parquet format.

Optimised for ECHO results files with integer-only columns:
    t_arrival, t_release, true_class, pred_class, [extras...]

All columns are read as integers and downcast to the smallest int type
that fits, which improves both compression and downstream load speed.

Usage:
    1. Set ROOT_DIR below to the directory you want to scan.
    2. Optionally adjust the other config flags.
    3. Run: python csv_to_parquet.py
"""

from pathlib import Path
import sys
import time

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


# ─── CONFIG ──────────────────────────────────────────────────────────────────

# Root directory to scan (recursively) for CSV files.
ROOT_DIR = "E:/Work/BUiD/VFC-SMOTE/results_real_reevaluation_new_dataset"
ROOT_DIR = "F:/Work/BUiD/VFC-SMOTE/results_real_v3_replay_new_datasets_CSMOTE_INSECT"
ROOT_DIR = "F:/Work/BUiD/VFC-SMOTE/results_real_delta_zero"
ROOT_DIR = "F:/Work/BUiD/VFC-SMOTE/results_synth_rho_zero"
# Compression codec: "zstd" (best size), "snappy" (fastest read), "gzip".
COMPRESSION = "zstd"

# ZSTD level 1–22. 3 is the sweet spot; higher = smaller but slower writes.
COMPRESSION_LEVEL = 3

# If True, delete the original CSV after a successful conversion.
DELETE_CSV_AFTER = False

# If True, skip files whose .parquet already exists.
SKIP_EXISTING = True

# Row group size — 100k is a good default for analytical queries.
ROW_GROUP_SIZE = 100_000

# Downcast integer columns to the smallest type that fits the data.
# For class labels in {0,1} this means int8 instead of int64 (8x smaller
# in memory; Parquet compresses both well, but downcasting still helps).
DOWNCAST_INTS = True

# Cardinality threshold: int columns with more unique values than this
# get DELTA_BINARY_PACKED encoding (great for monotonic timestamps and
# counters). Lower-cardinality columns keep the default dictionary +
# RLE encoding (great for class labels). 1000 is a safe split.
DELTA_ENCODE_THRESHOLD = 1000

# ─────────────────────────────────────────────────────────────────────────────


def downcast_integer_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast integer columns to the smallest signed/unsigned int that fits."""
    for col in df.columns:
        if pd.api.types.is_integer_dtype(df[col]):
            col_min = df[col].min()
            if col_min >= 0:
                df[col] = pd.to_numeric(df[col], downcast="unsigned")
            else:
                df[col] = pd.to_numeric(df[col], downcast="signed")
    return df


def convert_one(csv_path: Path) -> tuple[bool, str]:
    """Convert a single CSV to Parquet. Returns (success, message)."""
    parquet_path = csv_path.with_suffix(".parquet")

    if SKIP_EXISTING and parquet_path.exists():
        return True, f"SKIP   (exists)  {parquet_path.name}"

    try:
        df = pd.read_csv(csv_path)

        if DOWNCAST_INTS:
            df = downcast_integer_columns(df)

        # Decide encoding per column. High-cardinality integer columns
        # (typically monotonic counters like t_arrival, t_release) get
        # DELTA_BINARY_PACKED, which is ~10x better than dictionary
        # encoding for sorted/near-sorted data. Low-cardinality columns
        # (class labels, flags) get the default dictionary + RLE.
        column_encoding = {}
        use_dictionary = []
        for col in df.columns:
            if (pd.api.types.is_integer_dtype(df[col])
                    and df[col].nunique() > DELTA_ENCODE_THRESHOLD):
                column_encoding[col] = "DELTA_BINARY_PACKED"
            else:
                use_dictionary.append(col)

        table = pa.Table.from_pandas(df, preserve_index=False)

        # data_page_version="2.0" enables modern encodings including
        # DELTA_BINARY_PACKED. Without it, the writer falls back to
        # dictionary encoding which compresses high-cardinality
        # monotonic integer columns very poorly (~10x worse).
        pq.write_table(
            table,
            parquet_path,
            compression=COMPRESSION,
            compression_level=COMPRESSION_LEVEL,
            use_dictionary=use_dictionary if use_dictionary else False,
            column_encoding=column_encoding if column_encoding else None,
            row_group_size=ROW_GROUP_SIZE,
            version="2.6",
            data_page_version="2.0",
        )

        csv_size = csv_path.stat().st_size
        pq_size = parquet_path.stat().st_size
        ratio = csv_size / pq_size if pq_size else float("inf")

        if DELETE_CSV_AFTER:
            csv_path.unlink()

        return True, (
            f"OK     {csv_path.name}  "
            f"{csv_size / 1024:>8.1f} KB → {pq_size / 1024:>8.1f} KB  "
            f"({ratio:5.1f}x)"
        )

    except Exception as e:  # noqa: BLE001
        return False, f"FAIL   {csv_path.name}: {type(e).__name__}: {e}"


def main() -> int:
    root = Path(ROOT_DIR).expanduser().resolve()

    if not root.exists():
        print(f"Error: {root} does not exist.", file=sys.stderr)
        return 1
    if not root.is_dir():
        print(f"Error: {root} is not a directory.", file=sys.stderr)
        return 1

    csv_files = sorted(root.rglob("*.csv"))
    if not csv_files:
        print(f"No CSV files found under {root}")
        return 0

    print(f"Scanning: {root}")
    print(f"Found {len(csv_files)} CSV file(s). Compression: {COMPRESSION}"
          f" (level {COMPRESSION_LEVEL})")
    print("-" * 78)

    t0 = time.time()
    n_ok = n_fail = 0
    total_csv = total_pq = 0

    for csv_path in csv_files:
        success, msg = convert_one(csv_path)
        print(msg)
        if success:
            n_ok += 1
            pq_path = csv_path.with_suffix(".parquet")
            if pq_path.exists():
                total_pq += pq_path.stat().st_size
            if csv_path.exists():
                total_csv += csv_path.stat().st_size
        else:
            n_fail += 1

    elapsed = time.time() - t0
    print("-" * 78)
    print(f"Done in {elapsed:.1f}s.  {n_ok} ok, {n_fail} failed.")
    if total_csv and total_pq:
        print(f"Total: {total_csv / 1e6:.1f} MB CSV → {total_pq / 1e6:.1f} MB"
              f" Parquet  ({total_csv / total_pq:.1f}x reduction)")

    return 0 if n_fail == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
