"""Turn my hand written review notes into a CSV.

When the model disagreed with the registry code I looked the case up in the SNI
2025 documentation and marked it as correct, acceptable or incorrect. The notes
were kept as a plain text file with one line per case and the reasoning in
Swedish. This script parses that file into runs/adjudication_sample.csv.

The notes hold written reasoning for 40 of the 196 disagreements. The remaining
cases were reviewed and counted but the per case reasoning was not written down,
so only the totals are available for them. Those totals live in
results/adjudication_totals.json and are reported separately in the README.
"""

import argparse
import csv
import os
import re

# Lines look like:  17,K_66,63.11 <marker> <reasoning in Swedish>
ENTRY = re.compile(r"^\s*(\d+)\s*,\s*([A-Z]_\d+)\s*,\s*([\d.]+)\s*(.*)$")

TIERS = {
    "✅": "correct",     # green check
    "\U0001f7e1": "acceptable",  # yellow circle
    "❌": "incorrect",   # red cross
}


def parse(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            match = ENTRY.match(line)
            if not match:
                continue
            row_id, registry_code, model_code, rest = match.groups()
            tier = ""
            for marker, name in TIERS.items():
                if marker in rest:
                    tier = name
                    rest = rest.replace(marker, " ")
            reasoning = rest.strip().strip('"').strip()
            rows.append(
                {
                    "row_id": int(row_id),
                    "registry_code": registry_code,
                    "model_code": "".join(c for c in model_code if c.isdigit()),
                    "verdict": tier,
                    "reasoning_sv": reasoning,
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notes", default="../DefinedMismatches.txt")
    parser.add_argument("--out", default="runs/adjudication_sample.csv")
    args = parser.parse_args()

    rows = parse(args.notes)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["row_id", "registry_code", "model_code", "verdict", "reasoning_sv"]
        )
        writer.writeheader()
        writer.writerows(rows)

    counts = {}
    for row in rows:
        counts[row["verdict"]] = counts.get(row["verdict"], 0) + 1
    print(f"wrote {len(rows)} cases to {args.out}")
    for verdict, count in sorted(counts.items()):
        print(f"  {verdict or '(unmarked)'}: {count}")


if __name__ == "__main__":
    main()
