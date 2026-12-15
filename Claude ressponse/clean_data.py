#!/usr/bin/env python3
"""Clean MLNN_assignment_data_2026A.xlsx and write cleaned_data.csv.

Usage:
    python clean_data.py [INPUT_XLSX] [OUTPUT_CSV]

Defaults: INPUT_XLSX = MLNN_assignment_data_2026A.xlsx (next to this script,
or in the current directory), OUTPUT_CSV = cleaned_data.csv.

Requires: pandas, openpyxl
"""
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

DEFAULT_INPUT = "MLNN_assignment_data_2026A.xlsx"
DEFAULT_OUTPUT = "cleaned_data.csv"
SHEET = "Data"  # the only sheet in the workbook

# Original (messy) header -> clean column name, in workbook order.
COLUMNS = [
    "pregnancies", "glucose", "blood_pressure", "skin_thickness",
    "insulin", "bmi", "diabetes_pedigree", "age", "outcome",
]
PREDICTORS = COLUMNS[:-1]

# Text that means "no value".
MISSING_MARKERS = {"?", "n/a", "na", "null", "none", "missing", "nan", ""}
# Numeric placeholder meaning "no value" (seen in Blood Pressure).
SENTINELS = {-999}
# Spelled-out numbers.
WORD_NUMBERS = {"zero": 0}
# Unit suffixes that appear glued to numbers.
UNIT_RE = re.compile(r"\s*(mg/dl|mmhg|kg/m2|mu u/ml)$", re.IGNORECASE)

# A zero is physiologically impossible for these columns -> treat as missing.
# (Pregnancies = 0 is a legitimate value, so it is NOT in this list.)
ZERO_MEANS_MISSING = ["glucose", "blood_pressure", "skin_thickness",
                      "insulin", "bmi"]
# Values outside (low, high] are impossible -> blank. Only Age needs it here.
VALID_RANGE = {"age": (0, 120)}

OUTCOME_MAP = {
    "0": 0, "false": 0, "negative": 0, "neg": 0, "no": 0,
    "1": 1, "true": 1, "positive": 1, "pos": 1, "yes": 1,
}

INT_COLUMNS = ["pregnancies", "glucose", "blood_pressure", "skin_thickness",
               "insulin", "age"]


def find_input(arg):
    if arg:
        return Path(arg)
    for base in (Path.cwd(), Path(__file__).resolve().parent):
        p = base / DEFAULT_INPUT
        if p.exists():
            return p
    sys.exit(f"Cannot find {DEFAULT_INPUT}. Pass the path as the first argument.")


def read_raw(path):
    """Return list of (excel_row, tuple_of_raw_cells) below the header row."""
    wb = load_workbook(path, data_only=True)
    ws = wb[SHEET] if SHEET in wb.sheetnames else wb.worksheets[0]
    header_row = None
    # Find the header row by its "Outcome" cell instead of hard-coding row 2.
    for r in range(1, 21):
        vals = [c.value for c in ws[r]]
        if any(isinstance(v, str) and "outcome" in v.lower() for v in vals):
            header_row = r
            break
    if header_row is None:
        sys.exit("Could not find a header row containing 'Outcome'.")
    records = []
    for r in range(header_row + 1, ws.max_row + 1):
        cells = tuple(c.value for c in ws[r][:len(COLUMNS)])
        if all(v is None or str(v).strip() == "" for v in cells):
            continue  # skip fully blank rows
        records.append((r, cells))
    return ws.title, header_row, records


def parse_number(value):
    """Return (float_or_None, kind). kind describes what was fixed."""
    if value is None:
        return None, "missing_marker"
    if isinstance(value, (int, float)):
        if value in SENTINELS:
            return None, "sentinel"
        return float(value), "ok"
    s = str(value).strip()
    if s.lower() in MISSING_MARKERS:
        return None, "missing_marker"
    if s.lower() in WORD_NUMBERS:
        return float(WORD_NUMBERS[s.lower()]), "text_number"
    s = s.strip('"').strip("'").strip()
    s = UNIT_RE.sub("", s)
    if re.fullmatch(r"-?\d+,\d+", s):   # decimal comma
        s = s.replace(",", ".")
    try:
        num = float(s)
    except ValueError:
        return None, "unparseable"
    if num in SENTINELS:
        return None, "sentinel"
    return num, "text_number"


def clean_outcome(value):
    key = str(value).strip().lower()
    if isinstance(value, float) and value.is_integer():
        key = str(int(value))
    return OUTCOME_MAP.get(key)


def main():
    in_path = find_input(sys.argv[1] if len(sys.argv) > 1 else None)
    out_path = Path(sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUTPUT)

    sheet, header_row, records = read_raw(in_path)
    n_raw = len(records)

    # 1. Exact duplicates: compare the raw cell values; keep the first copy.
    seen, kept, dropped = {}, [], []
    for excel_row, cells in records:
        key = tuple(repr(c) for c in cells)
        if key in seen:
            dropped.append((excel_row, seen[key]))
        else:
            seen[key] = excel_row
            kept.append((excel_row, cells))

    # 2. Clean each kept row.
    fixes = defaultdict(Counter)       # column -> Counter(kind)
    out_rows = []
    outcome_before = Counter()
    bad_outcome_rows = []
    for excel_row, cells in kept:
        row = {"excel_row": excel_row}
        for name, raw in zip(PREDICTORS, cells[:-1]):
            num, kind = parse_number(raw)
            if num is not None and name in ZERO_MEANS_MISSING and num == 0:
                num, kind = None, "zero_as_missing"
            if num is not None and name in VALID_RANGE:
                lo, hi = VALID_RANGE[name]
                if not (lo < num <= hi):
                    num, kind = None, "out_of_range"
            fixes[name][kind] += 1
            row[name] = num
        raw_out = cells[-1]
        outcome_before[repr(raw_out)] += 1
        label = clean_outcome(raw_out)
        if label is None:
            bad_outcome_rows.append(excel_row)
            continue                    # a row with no usable label can't train
        row["outcome"] = label
        out_rows.append(row)

    df = pd.DataFrame(out_rows, columns=["excel_row"] + COLUMNS)
    for c in INT_COLUMNS:
        df[c] = df[c].round().astype("Int64")   # nullable int -> blanks in CSV
    df["outcome"] = df["outcome"].astype(int)
    df.to_csv(out_path, index=False)            # NaN/<NA> are written blank

    # 3. Summary.
    print("=" * 60)
    print("CLEANING SUMMARY")
    print("=" * 60)
    print(f"Input file          : {in_path}")
    print(f"Sheet / header row  : {sheet!r} / row {header_row}")
    print(f"Records read        : {n_raw}  (Excel rows "
          f"{records[0][0]}-{records[-1][0]})")
    print(f"Exact duplicates    : {len(dropped)} removed (first copy kept)")
    for dup_row, first_row in dropped:
        print(f"    row {dup_row} duplicates row {first_row}")
    if bad_outcome_rows:
        print(f"Rows dropped (unrecognised outcome label): {bad_outcome_rows}")
    print(f"Records written     : {len(df)} -> {out_path}")
    print()
    print("Outcome labels before cleaning (after de-duplication):")
    for k, v in sorted(outcome_before.items(), key=lambda kv: -kv[1]):
        print(f"    {k:<12} {v}")
    vc = df["outcome"].value_counts().sort_index()
    print(f"Outcome after cleaning: 0 = {vc.get(0, 0)}, 1 = {vc.get(1, 0)}")
    print()
    kinds = ["text_number", "missing_marker", "sentinel",
             "zero_as_missing", "out_of_range", "unparseable"]
    print("Per-column fixes (counts of cells):")
    print(f"    {'column':<18}" + "".join(f"{k:>17}" for k in kinds))
    for name in PREDICTORS:
        print(f"    {name:<18}" + "".join(f"{fixes[name][k]:>17}" for k in kinds))
    print()
    print("Blank (missing) predictor cells in the output:")
    for name in PREDICTORS:
        print(f"    {name:<18}{int(df[name].isna().sum()):>5}")
    print(f"Rows with at least one blank predictor: "
          f"{int(df[PREDICTORS].isna().any(axis=1).sum())} of {len(df)}")


if __name__ == "__main__":
    main()
