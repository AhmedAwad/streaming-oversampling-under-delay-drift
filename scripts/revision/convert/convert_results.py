"""
convert_results.py -- transformation step between the runners and the analysis scripts.

Converts the result CSVs written by the MOA runners (RunnerRealDelay, RunnerRealReeval, RunnerSyntheticDelay,
RunnerSyntheticReeval) to Parquet, one file per run, and verifies every file.

    python convert_results.py <folder> [--delete-verified]

<folder> is a runner output folder: an absolute path, or a name under the data root (environment variable
REVISION_ROOT, or revision_results/ in the repository root).

What it does
  - converts every result CSV (delay: <...>.csv, re-evaluation: <...>__refined.csv) to <same name>.parquet
    (zstd level 3, integer downcast, delta encoding for the monotone time columns), in parallel;
  - leaves *costStats*.csv, *replayStats*.csv and checkpoint.log untouched: the analysis reads them as they are,
    and a run counts as complete only if its costStats file exists;
  - verifies that the row count of each Parquet file equals the data rows of its CSV; a mismatching Parquet file
    is removed and reported as FAIL;
  - skips files already converted and verified (safe to run again);
  - with --delete-verified, removes each result CSV after its Parquet file has been re-opened and re-verified.
Log: convert_<folder name>_result.log next to the folder. Exit code 0 = everything converted (and deleted, if asked).
"""
from pathlib import Path
import sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import os

BASE = Path(os.environ.get("REVISION_ROOT") or Path(__file__).resolve().parents[3] / "revision_results")
COMPRESSION = "zstd"
LEVEL = 3
ROW_GROUP = 100_000
DELTA_THRESHOLD = 1000
WORKERS = 6


def csv_data_rows(path: Path) -> int:
    # count lines minus header, streaming (files are ~100k rows)
    n = 0
    with open(path, "r", newline="") as fh:
        for _ in fh:
            n += 1
    return max(n - 1, 0)


def downcast(df):
    for c in df.columns:
        if pd.api.types.is_integer_dtype(df[c]):
            if df[c].min() >= 0:
                df[c] = pd.to_numeric(df[c], downcast="unsigned")
            else:
                df[c] = pd.to_numeric(df[c], downcast="signed")
    return df


def convert_one(csv_path_str: str):
    csv_path = Path(csv_path_str)
    pqp = csv_path.with_suffix(".parquet")
    try:
        want = csv_data_rows(csv_path)
        if pqp.exists():
            try:
                if pq.ParquetFile(pqp).metadata.num_rows == want:
                    return (True, "SKIP", csv_path.name, csv_path.stat().st_size, pqp.stat().st_size)
            except Exception:
                pass  # unreadable existing parquet -> re-convert
        df = pd.read_csv(csv_path)
        df = downcast(df)
        col_enc, use_dict = {}, []
        for c in df.columns:
            if pd.api.types.is_integer_dtype(df[c]) and df[c].nunique() > DELTA_THRESHOLD:
                col_enc[c] = "DELTA_BINARY_PACKED"
            else:
                use_dict.append(c)
        table = pa.Table.from_pandas(df, preserve_index=False)
        pq.write_table(
            table, pqp,
            compression=COMPRESSION, compression_level=LEVEL,
            use_dictionary=use_dict if use_dict else False,
            column_encoding=col_enc if col_enc else None,
            row_group_size=ROW_GROUP, version="2.6", data_page_version="2.0",
        )
        got = pq.ParquetFile(pqp).metadata.num_rows
        if got != want:
            pqp.unlink(missing_ok=True)
            return (False, f"ROWMISMATCH want={want} got={got}", csv_path.name, 0, 0)
        return (True, "OK", csv_path.name, csv_path.stat().st_size, pqp.stat().st_size)
    except Exception as e:
        return (False, f"{type(e).__name__}: {e}", csv_path.name, 0, 0)


def convert_folder(root: Path, log: Path) -> int:
    t0 = time.time()
    all_csv = sorted(root.rglob("*.csv"))
    results = [p for p in all_csv if ("costStats" not in p.name and "replayStats" not in p.name)]
    skipped_cost = len(all_csv) - len(results)
    lines = [f"convert_results start  {root.name}   {time.strftime('%Y-%m-%d %H:%M:%S')}",
             f"result CSVs={len(results)}  metadata skipped={skipped_cost}"]
    n_ok = n_skip = n_fail = 0
    tot_csv = tot_pq = 0
    fails = []
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(convert_one, str(p)): p for p in results}
        for fut in as_completed(futs):
            ok, status, name, csz, psz = fut.result()
            if ok and status == "SKIP":
                n_skip += 1; tot_csv += csz; tot_pq += psz
            elif ok:
                n_ok += 1; tot_csv += csz; tot_pq += psz
            else:
                n_fail += 1; fails.append(f"  FAIL {name}: {status}")
    elapsed = time.time() - t0
    lines.append(f"converted={n_ok}  skipped(existing)={n_skip}  FAILED={n_fail}  in {elapsed:.1f}s")
    if tot_csv and tot_pq:
        lines.append(f"CSV total   : {tot_csv/1e9:.2f} GB")
        lines.append(f"parquet total: {tot_pq/1e9:.2f} GB")
        lines.append(f"reduction   : {tot_csv/tot_pq:.1f}x")
    if fails:
        lines.append("FAILURES:"); lines.extend(fails)
    out = "\n".join(lines)
    print(out)
    log.write_text(out + "\n")
    return 0 if n_fail == 0 else 2


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    arg = Path(sys.argv[1])
    root = arg if arg.is_absolute() else BASE / arg
    if not root.is_dir():
        sys.exit(f"not a folder: {root}")
    log = root.parent / f"convert_{root.name}_result.log"
    rc = convert_folder(root, log)
    if rc != 0 or "--delete-verified" not in sys.argv[2:]:
        sys.exit(rc)
    deleted = kept = 0
    for p in sorted(root.rglob("*.csv")):
        if "costStats" in p.name or "replayStats" in p.name:
            continue
        q = p.with_suffix(".parquet")
        try:
            ok = q.exists() and pq.ParquetFile(q).metadata.num_rows == csv_data_rows(p)
        except Exception:
            ok = False
        if ok:
            p.unlink(); deleted += 1
        else:
            kept += 1
    line = f"result CSVs deleted after verification={deleted}  kept (not verified)={kept}"
    print(line)
    with open(log, "a") as fh:
        fh.write(line + "\n")
    sys.exit(0 if kept == 0 else 3)
