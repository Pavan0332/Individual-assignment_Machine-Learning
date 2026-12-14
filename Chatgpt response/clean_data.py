#!/usr/bin/env python3
"""
Clean the diabetes dataset in MLNN_assignment_data_2026A.xlsx.

Workbook layout:
  - Worksheet: Data
  - Header row: Excel row 2
  - First data row: Excel row 3

"""

import argparse
import re
from pathlib import Path

import pandas as pd


SHEET_NAME = "Data"
HEADER_EXCEL_ROW = 2
FIRST_DATA_EXCEL_ROW = HEADER_EXCEL_ROW + 1
OUTCOME_COLUMN = "Outcome / Target"

# Column names are stripped before these rules are applied.
NUMERIC_COLUMNS = [
    "Pregnancies",
    "glucose_level (mg/dL)",
    "Blood Pressure",
    "SKIN_THICKNESS",
    "Insulin (mu U/ml)",
    "BMI",
    "Diabetes_Pedigree_Func",
    "Age",
]

# Missing markers are matched case-insensitively after trimming whitespace.
MISSING_MARKERS = {
    "", "?", "missing", "n/a", "na", "null", "none", "nan",
}

# In this dataset, zero is a valid pregnancy count, but is treated as an
# unavailable measurement for the listed physiological predictors.
ZERO_MEANS_MISSING = {
    "glucose_level (mg/dL)",
    "Blood Pressure",
    "SKIN_THICKNESS",
    "Insulin (mu U/ml)",
    "BMI",
}

OUTCOME_LABELS = {
    "0": 0,
    "0.0": 0,
    "false": 0,
    "negative": 0,
    "neg": 0,
    "no": 0,
    "1": 1,
    "1.0": 1,
    "true": 1,
    "positive": 1,
    "pos": 1,
    "yes": 1,
}


def normalized_text(value):
    """Return a trimmed, lowercase representation for matching text tokens."""
    if pd.isna(value):
        return ""
    return str(value).strip().strip('"').strip("'").strip().lower()


def parse_numeric(value):
    """
    Convert recoverable numeric values to numbers.

    Handles numeric Excel cells, quoted numeric text, decimal commas,
    recognized units, and the word 'zero'. Unknown/missing text becomes NA.
    """
    if pd.isna(value):
        return pd.NA

    text = str(value).strip().strip('"').strip("'").strip()
    if text.lower() in MISSING_MARKERS:
        return pd.NA

    if text.lower() == "zero":
        return 0.0

    # Remove only known units observed/anticipated in this dataset.
    text = re.sub(
        r"\s*(mg\s*/\s*dl|mmhg|kg\s*/\s*m2)\s*$",
        "",
        text,
        flags=re.IGNORECASE,
    )

    # Decimal commas are used in some values (e.g. 43,1 and 0,351).
    text = text.replace(",", ".")

    # Do not guess at arbitrary text; only accept a complete numeric value.
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", text):
        return pd.NA

    return float(text)


def parse_outcome(value):
    """Normalize the workbook's positive/negative outcome spellings to 1/0."""
    if pd.isna(value):
        return pd.NA
    return OUTCOME_LABELS.get(normalized_text(value), pd.NA)


def main():
    parser = argparse.ArgumentParser(description="Clean the diabetes Excel workbook.")
    parser.add_argument(
        "input",
        nargs="?",
        default="MLNN_assignment_data_2026A.xlsx",
        help="Input Excel workbook (default: MLNN_assignment_data_2026A.xlsx)",
    )
    parser.add_argument(
        "output",
        nargs="?",
        default="cleaned_data.csv",
        help="Output CSV file (default: cleaned_data.csv)",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.is_file():
        raise FileNotFoundError(f"Input workbook not found: {input_path}")

    # Header row 2 means pandas header=1. Read as objects to preserve source
    # representations for exact duplicate detection and numeric conversion.
    data = pd.read_excel(
        input_path,
        sheet_name=SHEET_NAME,
        header=HEADER_EXCEL_ROW - 1,
        dtype=object,
    )
    data.columns = [str(column).strip() for column in data.columns]

    required = set(NUMERIC_COLUMNS + [OUTCOME_COLUMN])
    missing_columns = required.difference(data.columns)
    if missing_columns:
        raise ValueError(
            "Workbook is missing expected columns: "
            + ", ".join(sorted(missing_columns))
        )

    original_rows = len(data)

    # Preserve the physical Excel row number before dropping or transforming
    # any records. The first data record is on Excel row 3.
    data.insert(
        0,
        "excel_row",
        range(FIRST_DATA_EXCEL_ROW, FIRST_DATA_EXCEL_ROW + original_rows),
    )

    # Remove exact duplicate source records, comparing all original data
    # columns and excluding the tracking column. Keep the first occurrence.
    source_columns = [column for column in data.columns if column != "excel_row"]
    duplicate_mask = data.duplicated(subset=source_columns, keep="first")
    rows_removed = int(duplicate_mask.sum())
    data = data.loc[~duplicate_mask].copy()

    # Convert predictors. Missing predictor values remain pandas NA and are
    # written as blank cells in the CSV; no imputation is performed here.
    for column in NUMERIC_COLUMNS:
        converted = data[column].map(parse_numeric)

        if column == "Blood Pressure":
            converted = converted.mask(converted.eq(-999).fillna(False))

        if column in ZERO_MEANS_MISSING:
            converted = converted.mask(converted.eq(0).fillna(False))

        if column == "Age":
            # Ages below 0 or above 120 are invalid, not recoverable values.
            invalid_age = converted.lt(0).fillna(False) | converted.gt(120).fillna(False)
            converted = converted.mask(invalid_age)

        data[column] = converted

    data[OUTCOME_COLUMN] = data[OUTCOME_COLUMN].map(parse_outcome).astype("Int64")

    # pandas writes NA/NaN as empty fields with na_rep="". This preserves
    # missing predictors for imputation/handling during model training.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=False, na_rep="")

    outcome_counts = data[OUTCOME_COLUMN].value_counts(dropna=False)
    missing_counts = data.isna().sum()

    print("\nCLEANING SUMMARY")
    print("================")
    print(f"Input file:                 {input_path}")
    print(f"Output file:                {output_path}")
    print(f"Original data rows:         {original_rows}")
    print(f"Rows removed (exact dups):  {rows_removed}")
    print(f"Final data rows:            {len(data)}")

    print("\nFINAL OUTCOME COUNTS")
    print("--------------------")
    print(f"0 (negative):               {int(outcome_counts.get(0, 0))}")
    print(f"1 (positive):               {int(outcome_counts.get(1, 0))}")
    print(f"Missing/unmapped outcome:   {int(data[OUTCOME_COLUMN].isna().sum())}")

    print("\nREMAINING MISSING VALUES BY COLUMN")
    print("----------------------------------")
    for column, count in missing_counts.items():
        print(f"{column}: {int(count)}")

    print("\nMissing predictor values were left blank; no imputation was performed.")
    print("The 'excel_row' column tracks each retained record's original Excel row.")


if __name__ == "__main__":
    main()
