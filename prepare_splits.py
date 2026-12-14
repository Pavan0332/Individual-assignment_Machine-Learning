"""Generate shared train/test assignments keyed by original Excel row number."""

import argparse
import csv
from pathlib import Path

from openpyxl import load_workbook
from sklearn.model_selection import train_test_split


LABELS = {
    "0": 0,
    "false": 0,
    "neg": 0,
    "negative": 0,
    "no": 0,
    "1": 1,
    "true": 1,
    "pos": 1,
    "positive": 1,
    "yes": 1,
}
SEED = 42
SCENARIOS = {"80_20": 0.2, "70_30": 0.3}


def read_row_labels(workbook_path):
    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    try:
        rows = workbook["Data"].values
        next(rows)
        header = next(rows)
        expected = ("Pregnancies", "Outcome / Target")
        if len(header) != 9 or (header[0].strip(), header[-1].strip()) != expected:
            raise ValueError("Expected nine columns with headers on Excel row 2.")

        seen = set()
        row_labels = {}
        for row_number, row in enumerate(rows, start=3):
            if all(value is None for value in row) or row in seen:
                continue
            seen.add(row)
            target = str(row[-1]).strip().casefold()
            if target not in LABELS:
                raise ValueError(f"Unexpected outcome {row[-1]!r} on row {row_number}.")
            row_labels[row_number] = LABELS[target]
    finally:
        workbook.close()

    return row_labels


def write_splits(row_labels, output_path):
    partitions = {}
    row_numbers = list(row_labels)
    for scenario, fraction in SCENARIOS.items():
        _, test_rows = train_test_split(
            row_numbers,
            test_size=fraction,
            random_state=SEED,
            stratify=list(row_labels.values()),
        )
        partitions[scenario] = set(test_rows)
        print(f"{scenario}: {len(row_numbers) - len(test_rows)} train, {len(test_rows)} test")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["excel_row", *SCENARIOS])
        for row_number in row_numbers:
            roles = [
                "test" if row_number in partitions[scenario] else "train"
                for scenario in SCENARIOS
            ]
            writer.writerow([row_number, *roles])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("MLNN_assignment_data_2026A.xlsx"))
    parser.add_argument("--output", type=Path, default=Path("outputs/shared_splits.csv"))
    args = parser.parse_args()
    write_splits(read_row_labels(args.data), args.output)


if __name__ == "__main__":
    main()
