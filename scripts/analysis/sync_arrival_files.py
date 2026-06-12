"""
Sync Arrival Files to Refined Folder
=====================================
For each *__refined.csv in Folder B, derives the corresponding arrival filename
(by stripping __refined) and copies it from Folder A if it is missing in Folder B.

Usage:
    python sync_arrival_files.py --source <folder_A> --target <folder_B> [--dry-run]

Options:
    --source   Folder A: contains original arrival files
    --target   Folder B: contains refined files, destination for missing arrival files
    --dry-run  Print what would be copied without actually copying anything
"""

import os
import shutil
import argparse


def sync_arrival_files(source_folder, target_folder, dry_run=False):
    """
    Scan target_folder for *__refined.csv files.
    For each, derive the arrival filename and copy from source_folder if missing.
    """
    if not os.path.isdir(source_folder):
        print(f"[ERROR] Source folder not found: {source_folder}")
        return
    if not os.path.isdir(target_folder):
        print(f"[ERROR] Target folder not found: {target_folder}")
        return

    refined_files = [
        f for f in sorted(os.listdir(target_folder))
        if f.endswith("__refined.csv")
    ]

    if not refined_files:
        print(f"[WARN] No *__refined.csv files found in target folder: {target_folder}")
        return

    print(f"Found {len(refined_files)} refined file(s) in target folder.")
    print(f"{'[DRY RUN] ' if dry_run else ''}Checking for missing arrival files...\n")

    copied   = 0
    skipped  = 0
    missing  = 0

    for refined_fname in refined_files:
        # Derive arrival filename by stripping __refined before .csv
        arrival_fname = refined_fname.replace("__refined.csv", ".csv")

        target_arrival_path = os.path.join(target_folder, arrival_fname)
        source_arrival_path = os.path.join(source_folder, arrival_fname)

        if os.path.exists(target_arrival_path):
            print(f"  [OK]     {arrival_fname} already exists in target — skipping")
            skipped += 1
            continue

        if not os.path.exists(source_arrival_path):
            print(f"  [MISS]   {arrival_fname} NOT found in source folder either — cannot copy")
            missing += 1
            continue

        if dry_run:
            print(f"  [WOULD COPY] {arrival_fname}")
        else:
            shutil.copy2(source_arrival_path, target_arrival_path)
            print(f"  [COPIED] {arrival_fname}")
        copied += 1

    print(f"\nSummary:")
    print(f"  Already present : {skipped}")
    print(f"  {'Would copy' if dry_run else 'Copied'}      : {copied}")
    print(f"  Not found in source: {missing}")
    if missing > 0:
        print(f"\n  [WARN] {missing} arrival file(s) could not be found in source folder.")
        print(f"         Check that Folder A contains all expected arrival files.")


def main():
    parser = argparse.ArgumentParser(description="Copy missing arrival files into refined folder")
    parser.add_argument("--source", required=True, help="Folder A: contains original arrival files")
    parser.add_argument("--target", required=True, help="Folder B: contains refined files")
    parser.add_argument("--dry-run", action="store_true", help="Preview without copying")
    args = parser.parse_args()

    sync_arrival_files(args.source, args.target, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
