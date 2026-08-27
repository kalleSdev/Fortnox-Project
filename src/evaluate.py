"""Score every batch and write results/metrics.json.

Four things are measured per batch, kept apart because the original project
reported only the last one:

  real group     the first four digits are a real SNI group, so the activity is right
  well formed    the model returned five digits, in any format
  valid code     those five digits are an exact entry in the SNI 2025 list
  division       the first two digits match the label the company carries in the corpus

Only the first three are correctness measures. The last is an agreement rate
against labels the manual review found to be frequently wrong, so a higher figure
is not automatically a better one, and it is never called accuracy.
"""

import argparse
import collections
import csv
import json
import math
import os

# Four batches were run over the course of the project. The letters are how they
# are referred to everywhere else, so they travel with the metrics.
RUNS = {
    "zero_shot_600": "runs/zero_shot_600.csv",
    "zero_shot_500_adjudicated": "runs/zero_shot_500_adjudicated.csv",
    "few_shot_115": "runs/few_shot_115.csv",
    "few_shot_100_repeat": "runs/few_shot_100_repeat.csv",
}

BATCHES = {
    "zero_shot_600": "A",
    "zero_shot_500_adjudicated": "B",
    "few_shot_115": "C",
    "few_shot_100_repeat": "D",
}


def digits(text):
    return "".join(c for c in text if c.isdigit())


def wilson(successes, total, z=1.96):
    """Wilson score interval. Better than the normal approximation at small n."""
    if total == 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    spread = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return (round(centre - spread, 4), round(centre + spread, 4))


def load_run(path):
    with open(path, newline="", encoding="utf-8") as f:
        return {int(r["row_id"]): r for r in csv.DictReader(f)}


def load_taxonomy(path="data/sni_codes.csv"):
    """The three levels of SNI a code can be checked against.

    SNI is NACE with one extra digit on the end. The first four digits are the
    European group, which is what actually says what kind of business this is.
    The fifth is a Swedish subdivision below that. Checking only the full five
    digits conflates getting the business wrong with getting a national suffix
    wrong, and those are not the same mistake.
    """
    codes = set()
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if row and len(digits(row[0])) == 5:
                codes.add(digits(row[0]))
    return codes, {c[:4] for c in codes}, {c[:2] for c in codes}


CODES, GROUPS, DIVISIONS = load_taxonomy()


def score(run, row_ids=None):
    ids = sorted(run) if row_ids is None else sorted(row_ids)
    n = len(ids)
    well_formed = sum(1 for i in ids if len(run[i]["model_code"]) == 5)
    valid = sum(1 for i in ids if run[i]["is_valid_sni"] == "1")
    in_group = sum(1 for i in ids if run[i]["model_code"][:4] in GROUPS)
    in_division = sum(1 for i in ids if run[i]["model_code"][:2] in DIVISIONS)
    division = sum(
        1 for i in ids
        if digits(run[i]["registry_code"])[:2] == run[i]["model_code"][:2]
    )
    return {
        "n": n,
        "real_division_pct": round(100 * in_division / n, 1),
        "real_group_pct": round(100 * in_group / n, 1),
        "well_formed_pct": round(100 * well_formed / n, 1),
        "valid_code_pct": round(100 * valid / n, 1),
        "division_agreement_pct": round(100 * division / n, 1),
        "division_agreement_ci95": [round(100 * b, 1) for b in wilson(division, n)],
    }


def compare(run_a, run_b, ids):
    """Agreement between two runs on the same rows."""
    exact = sum(1 for i in ids if run_a[i]["model_code"] == run_b[i]["model_code"])
    division = sum(1 for i in ids if run_a[i]["model_code"][:2] == run_b[i]["model_code"][:2])
    return {
        "n": len(ids),
        "same_full_code_pct": round(100 * exact / len(ids), 1),
        "same_division_pct": round(100 * division / len(ids), 1),
    }


def mcnemar(run_a, run_b, ids):
    """Exact McNemar test on which run agreed with the registry division.

    Counts the rows where exactly one of the two runs matched, then asks how
    likely that split is under the assumption that the two are equally good.
    """
    def hit(run, i):
        return digits(run[i]["registry_code"])[:2] == run[i]["model_code"][:2]

    a_only = sum(1 for i in ids if hit(run_a, i) and not hit(run_b, i))
    b_only = sum(1 for i in ids if hit(run_b, i) and not hit(run_a, i))
    n = a_only + b_only
    if n == 0:
        return {"a_only": 0, "b_only": 0, "p_value": 1.0}
    tail = sum(math.comb(n, k) for k in range(min(a_only, b_only) + 1)) / (2 ** n)
    return {"a_only": a_only, "b_only": b_only, "p_value": round(min(1.0, 2 * tail), 4)}


def sampling_profile(corpus_path, run):
    """How the evaluated rows compare with the corpus they were drawn from."""
    corpus = collections.Counter()
    with open(corpus_path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 2 and row[1].strip():
                corpus[row[1].strip().split("_")[0]] += 1
    total = sum(corpus.values())
    sample = collections.Counter(r["registry_code"].split("_")[0] for r in run.values())
    sampled = sum(sample.values())
    return {
        "corpus_rows": total,
        "sample_rows": sampled,
        "by_sector": {
            sector: {
                "corpus_pct": round(100 * count / total, 1),
                "sample_pct": round(100 * sample.get(sector, 0) / sampled, 1),
            }
            for sector, count in corpus.most_common()
        },
    }


def adjudication_summary(path):
    counts = collections.Counter()
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            counts[row["verdict"] or "unmarked"] += 1
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="data/raw/mldata_main_code.csv")
    parser.add_argument("--out", default="results/metrics.json")
    args = parser.parse_args()

    runs = {name: load_run(path) for name, path in RUNS.items() if os.path.exists(path)}
    metrics = {"runs": {}}
    for name, run in runs.items():
        metrics["runs"][name] = dict(batch=BATCHES.get(name, "?"), **score(run))

    # Every prompt comparison runs on the same descriptions. The three prompt runs
    # are nested, so their common set is the 100 rows all of them cover. Scoring on
    # that set rather than on two different overlaps means the zero shot, few shot
    # and repeat figures are all directly comparable to each other.
    zero, few, few_repeat = (
        runs["zero_shot_600"],
        runs["few_shot_115"],
        runs["few_shot_100_repeat"],
    )
    common = sorted(set(zero) & set(few) & set(few_repeat))
    metrics["common_evaluation_set"] = {
        "n": len(common),
        "first_row": common[0],
        "last_row": common[-1],
        "note": (
            "Rows covered by all three prompt runs. Used for every prompt comparison "
            "so the arms are scored on identical descriptions."
        ),
    }

    metrics["zero_vs_few_shot"] = {
        "zero_shot": score(zero, common),
        "few_shot": score(few, common),
        "agreement_between_runs": compare(zero, few, common),
        "mcnemar_on_division": mcnemar(zero, few, common),
    }

    # The same prompt run twice, to see how stable the output is at temperature 0.2.
    metrics["repeat_stability_few_shot"] = compare(few, few_repeat, common)
    metrics["few_shot_repeat_run"] = score(few_repeat, common)

    metrics["adjudication_written_cases"] = adjudication_summary("runs/adjudication_sample.csv")
    metrics["adjudication_totals"] = {
        "rows_reviewed_by_hand": 500,
        "conflicts_with_existing_label": 196,
        "verdict_correct": 456,
        "verdict_acceptable": 44,
        "verdict_incorrect": 0,
        "conflicts_correct": 152,
        "conflicts_acceptable": 44,
        "note": (
            "All 500 predictions were graded by hand against the SNI 2025 "
            "documentation, including the rows that already agreed with the existing "
            "label. Written per case reasoning survives for 40 of them, in "
            "runs/adjudication_sample.csv. One reviewer, not blinded to which code "
            "came from the model."
        ),
    }

    if os.path.exists(args.corpus):
        metrics["sampling"] = sampling_profile(args.corpus, runs["zero_shot_500_adjudicated"])

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    for name, m in metrics["runs"].items():
        print(f"batch {m['batch']}  {name:28s} n={m['n']:4d}  "
              f"real group {m['real_group_pct']:5.1f}%  "
              f"exact code {m['valid_code_pct']:5.1f}%  "
              f"matches label {m['division_agreement_pct']:5.1f}%")
    print()
    zf = metrics["zero_vs_few_shot"]
    print(f"paired on {zf['zero_shot']['n']} rows")
    print(f"  zero shot  valid {zf['zero_shot']['valid_code_pct']:5.1f}%  "
          f"division {zf['zero_shot']['division_agreement_pct']:5.1f}%")
    print(f"  few shot   valid {zf['few_shot']['valid_code_pct']:5.1f}%  "
          f"division {zf['few_shot']['division_agreement_pct']:5.1f}%")
    print(f"  McNemar on division agreement p = {zf['mcnemar_on_division']['p_value']}")
    print(f"repeat stability: {metrics['repeat_stability_few_shot']}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
