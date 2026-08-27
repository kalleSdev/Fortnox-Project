"""Turn the raw run logs from the original experiments into normalised CSV files.

The first experiments wrote results in a few slightly different shapes: some logs
kept the model's explanation, some did not, and the SNI code was written back
exactly as the model returned it ("43320", "41.20", "70.220"). This script reads
those logs, normalises the code column, checks each code against the official SNI
list, and writes one CSV per run into runs/.

It only needs to be run once. The output files are committed, so the analysis in
evaluate.py can be reproduced without the raw logs.
"""

import argparse
import csv
import json
import os

FIELDS = [
    "row_id",
    "registry_code",
    "model_code_raw",
    "model_code",
    "is_valid_sni",
    "explanation",
]


def digits(text):
    return "".join(c for c in text if c.isdigit())


def load_sni_codes(path):
    """Return the set of five digit SNI codes from the official list."""
    codes = set()
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if not row:
                continue
            key = digits(row[0])
            if len(key) == 5:
                codes.add(key)
    return codes


def read_log(path):
    """Read a raw run log. Blank lines and malformed rows are skipped."""
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row or len(row) < 3:
                continue
            try:
                row_id = int(row[0])
            except ValueError:
                continue
            explanation = row[4] if len(row) > 4 else (row[3] if len(row) > 3 else "")
            if explanation.strip() == "?":
                explanation = ""
            rows.append(
                {
                    "row_id": row_id,
                    "registry_code": row[1].strip(),
                    "model_code_raw": row[2].strip(),
                    "explanation": explanation.strip(),
                }
            )
    return rows


def write_run(rows, valid_codes, out_path):
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            code = digits(row["model_code_raw"])
            writer.writerow(
                {
                    "row_id": row["row_id"],
                    "registry_code": row["registry_code"],
                    "model_code_raw": row["model_code_raw"],
                    "model_code": code,
                    "is_valid_sni": int(code in valid_codes),
                    "explanation": row["explanation"],
                }
            )
    return len(rows)


# Each raw log, and the run file it becomes.
SOURCES = [
    ("BEFORECHATNUKE/1-600zeroshot.txt", "zero_shot_600.csv"),
    ("BEFORECHATNUKE/115-few-shot.txt", "few_shot_115.csv"),
    ("100few-shot.csv", "few_shot_100_repeat.csv"),
    ("results.csv", "zero_shot_500_adjudicated.csv"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default=".", help="folder holding the raw run logs")
    parser.add_argument("--out", default="runs", help="folder to write run files to")
    parser.add_argument("--codes", default="data/sni_codes.csv")
    args = parser.parse_args()

    valid_codes = load_sni_codes(args.codes)
    os.makedirs(args.out, exist_ok=True)

    summary = {}
    for src, dest in SOURCES:
        src_path = os.path.join(args.raw, src)
        if not os.path.exists(src_path):
            print(f"skipped {src}, not found")
            continue
        rows = read_log(src_path)
        n = write_run(rows, valid_codes, os.path.join(args.out, dest))
        summary[dest] = n
        print(f"{src} -> {dest} ({n} rows)")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
