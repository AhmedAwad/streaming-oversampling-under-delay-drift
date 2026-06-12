"""
csv_to_arff.py
==============
Convert the three real-data CSVs to MOA-ready ARFF files, applying the
dataset-specific binarisation rules agreed for this study.

Datasets handled:
    1. Forest Covertype (USP DS version)
       - CSV: no header, 55 columns (54 features + class), comma-separated.
       - Class column: last (values 1..7).
       - Binarisation: class 4 (Cottonwood/Willow, rarest) → positive (1),
         all others → negative (0). Expected imbalance ≈ 7/93.

    2. INSECTS-Abrupt (imbalanced) (USP DS version)
       - CSV: no header, 34 columns (33 features + class), comma-separated.
       - Class column: last (integer labels, range discovered from data).
       - Binarisation: majority class (most frequent in the file) → negative (0),
         all others → positive (1). This preserves the ~28/72 imbalance
         reported in the USP DS table.

    3. Credit Card Fraud (Dal Pozzolo / ULB / Kaggle)
       - CSV: header row, 31 columns (Time, V1..V28, Amount, Class).
       - Class column: "Class" (quoted "0"/"1").
       - No binarisation — already binary. Class re-emitted as 0/1.

Output:
    ARFF file with the same base name and ".arff" extension, written to the
    same directory as the input CSV.

Usage:
    python csv_to_arff.py <dataset> <input.csv> [--out <output.arff>]
    where <dataset> is one of: covertype | insects | creditcard

Example:
    python csv_to_arff.py covertype  ./data/covtype.csv
    python csv_to_arff.py insects    ./data/INSECTS-abrupt_imbalanced_norm.csv
    python csv_to_arff.py creditcard ./data/creditcard.csv

Notes:
    - The script is single-pass for Covertype and Credit Card Fraud, but two-pass
      for Insects (first pass discovers the majority class; second pass writes).
    - All feature attributes are emitted as NUMERIC; ARFF nominal attributes are
      not used for feature columns because Covertype's one-hot indicators are
      already 0/1 numeric, and the SMOTE-family methods in MOA operate in
      numeric feature space.
    - The class attribute is declared nominal {0,1} to match MOA's binary
      classification expectation.
"""

import argparse
import csv
import os
import sys
from collections import Counter


# ── Dataset-specific configuration ───────────────────────────────────────────

COVERTYPE_N_FEATURES   = 54
INSECTS_N_FEATURES     = 33

COVERTYPE_POSITIVE_CLASS = "4"  # Cottonwood/Willow → minority


# ── ARFF helpers ─────────────────────────────────────────────────────────────

def write_arff_header(out, relation_name, n_features):
    """Write a standard ARFF header for n_features numeric attributes + binary class."""
    out.write(f"@RELATION {relation_name}\n\n")
    for i in range(1, n_features + 1):
        out.write(f"@ATTRIBUTE attr{i} NUMERIC\n")
    out.write("@ATTRIBUTE class {0,1}\n\n")
    out.write("@DATA\n")


# ── Covertype: class 4 → 1, others → 0 ───────────────────────────────────────

def convert_covertype(in_path, out_path):
    print(f"[Covertype] Reading: {in_path}")

    pos_count = 0
    neg_count = 0
    bad_rows  = 0
    total     = 0

    with open(in_path, "r", newline="") as f_in, \
         open(out_path, "w", newline="") as f_out:

        write_arff_header(f_out, "covertype_binary_class4_vs_rest",
                          COVERTYPE_N_FEATURES)

        reader = csv.reader(f_in)
        for row in reader:
            total += 1
            if len(row) != COVERTYPE_N_FEATURES + 1:
                bad_rows += 1
                continue

            features  = row[:COVERTYPE_N_FEATURES]
            raw_class = row[COVERTYPE_N_FEATURES].strip()

            binary_class = "1" if raw_class == COVERTYPE_POSITIVE_CLASS else "0"
            if binary_class == "1":
                pos_count += 1
            else:
                neg_count += 1

            f_out.write(",".join(features) + "," + binary_class + "\n")

    _report("Covertype", total, pos_count, neg_count, bad_rows, out_path)


# ── Insects: majority class → 0, rest → 1 (two-pass) ─────────────────────────

def convert_insects(in_path, out_path):
    print(f"[Insects] Pass 1: discovering class distribution in {in_path}")

    label_counts = Counter()
    bad_rows = 0
    total    = 0

    with open(in_path, "r", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            total += 1
            if len(row) != INSECTS_N_FEATURES + 1:
                bad_rows += 1
                continue
            label_counts[row[INSECTS_N_FEATURES].strip()] += 1

    if not label_counts:
        sys.exit("[Insects] No valid rows found — aborting.")

    majority_class, majority_n = label_counts.most_common(1)[0]
    print(f"[Insects] Observed labels: "
          f"{dict(sorted(label_counts.items()))}")
    print(f"[Insects] Majority class: {majority_class} "
          f"({majority_n}/{total - bad_rows} = "
          f"{majority_n / max(1, total - bad_rows):.4f})")
    print(f"[Insects] Binarisation: {majority_class} → 0  |  rest → 1")

    print(f"[Insects] Pass 2: writing {out_path}")
    pos_count = 0
    neg_count = 0

    with open(in_path, "r", newline="") as f_in, \
         open(out_path, "w", newline="") as f_out:

        write_arff_header(
            f_out,
            f"insects_abrupt_imbalanced_binary_majority{majority_class}_vs_rest",
            INSECTS_N_FEATURES,
        )

        reader = csv.reader(f_in)
        for row in reader:
            if len(row) != INSECTS_N_FEATURES + 1:
                continue

            features  = row[:INSECTS_N_FEATURES]
            raw_class = row[INSECTS_N_FEATURES].strip()

            binary_class = "0" if raw_class == majority_class else "1"
            if binary_class == "1":
                pos_count += 1
            else:
                neg_count += 1

            f_out.write(",".join(features) + "," + binary_class + "\n")

    _report("Insects", total, pos_count, neg_count, bad_rows, out_path)


# ── Credit Card Fraud: already binary, just strip quotes ─────────────────────

def convert_creditcard(in_path, out_path):
    """
    Credit Card Fraud has a header row. Column count is 31:
    Time, V1..V28, Amount, Class. The Class column is the last and is
    quoted ("0"/"1"). We emit Time + V1..V28 + Amount as features (30 numeric)
    and Class as the binary label.
    """
    expected_cols = 31
    n_features    = 30

    print(f"[CreditCard] Reading: {in_path}")

    pos_count = 0
    neg_count = 0
    bad_rows  = 0
    total     = 0

    with open(in_path, "r", newline="") as f_in, \
         open(out_path, "w", newline="") as f_out:

        write_arff_header(f_out, "creditcard_fraud_binary", n_features)

        reader = csv.reader(f_in)
        header = next(reader, None)
        if header is None:
            sys.exit("[CreditCard] File is empty.")

        if len(header) != expected_cols:
            sys.exit(f"[CreditCard] Expected {expected_cols} columns in header, "
                     f"got {len(header)}.")

        if header[-1].strip().strip('"') != "Class":
            print(f"[CreditCard] WARN: last header column is '{header[-1]}', "
                  f"expected 'Class'. Proceeding anyway.")

        for row in reader:
            total += 1
            if len(row) != expected_cols:
                bad_rows += 1
                continue

            features  = row[:n_features]
            raw_class = row[n_features].strip().strip('"')

            if raw_class not in ("0", "1"):
                bad_rows += 1
                continue

            if raw_class == "1":
                pos_count += 1
            else:
                neg_count += 1

            f_out.write(",".join(features) + "," + raw_class + "\n")

    _report("CreditCard", total, pos_count, neg_count, bad_rows, out_path)


# ── Reporting ────────────────────────────────────────────────────────────────

def _report(name, total, pos, neg, bad, out_path):
    kept = pos + neg
    if kept == 0:
        sys.exit(f"[{name}] No rows written — aborting.")
    pos_pct = 100.0 * pos / kept
    neg_pct = 100.0 * neg / kept
    print()
    print(f"[{name}] Done.")
    print(f"  Rows read   : {total}")
    print(f"  Rows kept   : {kept}")
    print(f"  Rows skipped: {bad}")
    print(f"  Positive (1): {pos} ({pos_pct:.3f}%)")
    print(f"  Negative (0): {neg} ({neg_pct:.3f}%)")
    print(f"  Output      : {out_path}")
    print()


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="CSV → ARFF for Covertype, Insects-Abrupt-imbalanced, "
                    "and Credit Card Fraud, with dataset-specific binarisation.",
    )
    parser.add_argument("dataset",
                        choices=["covertype", "insects", "creditcard"],
                        help="Which dataset is being converted.")
    parser.add_argument("input_csv",
                        help="Path to the source CSV file.")
    parser.add_argument("--out",
                        default=None,
                        help="Output ARFF path (defaults to <input_csv>.arff).")
    args = parser.parse_args()

    if not os.path.isfile(args.input_csv):
        sys.exit(f"Input file not found: {args.input_csv}")

    out_path = args.out
    if out_path is None:
        base, _ = os.path.splitext(args.input_csv)
        out_path = base + ".arff"

    if args.dataset == "covertype":
        convert_covertype(args.input_csv, out_path)
    elif args.dataset == "insects":
        convert_insects(args.input_csv, out_path)
    elif args.dataset == "creditcard":
        convert_creditcard(args.input_csv, out_path)


if __name__ == "__main__":
    main()
