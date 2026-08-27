"""A supervised baseline trained on the full registry corpus.

The point of this script is to give the language model results something to be
compared against. The corpus has about 171k business descriptions that already
carry a registry code, so a plain TF-IDF and linear classifier can be trained on
it for almost nothing. If a bag of words model trained in a few minutes matches
GPT-4o on agreement with the registry, then agreement with the registry is not on
its own a good measure of how well a code was chosen.

The 500 rows that were sent to GPT-4o are held out of training so the two systems
can be compared on exactly the same descriptions.
"""

import argparse
import csv
import json
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline, make_union
from sklearn.svm import LinearSVC


def load_corpus(path):
    """Read the registry corpus. Column order is description, then code."""
    descriptions, labels = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 2 or not row[0].strip() or not row[1].strip():
                continue
            descriptions.append(row[0].strip())
            labels.append(row[1].strip())
    return descriptions, labels


def build_model(kind):
    # Word n-grams catch the obvious trade terms. Character n-grams help with
    # Swedish compounds, where "byggnadssnickeriarbeten" is a single token that a
    # word level model would only ever see as one rare word.
    features = make_union(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True),
    )
    if kind == "logreg":
        classifier = LogisticRegression(max_iter=1000, C=4.0, n_jobs=-1)
    else:
        classifier = LinearSVC(C=0.5)
    return make_pipeline(features, classifier)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="data/raw/mldata_main_code.csv")
    parser.add_argument("--holdout", type=int, default=500,
                        help="leading rows to hold out, these are the rows sent to GPT-4o")
    parser.add_argument("--model", choices=["linearsvc", "logreg"], default="linearsvc")
    parser.add_argument("--out", default="results/baseline.json")
    args = parser.parse_args()

    descriptions, labels = load_corpus(args.corpus)
    print(f"corpus: {len(descriptions)} rows, {len(set(labels))} distinct codes")

    # The leading rows are the ones GPT-4o was run on, so they never go into training.
    eval_x, eval_y = descriptions[: args.holdout], labels[: args.holdout]
    rest_x, rest_y = descriptions[args.holdout:], labels[args.holdout:]

    train_x, test_x, train_y, test_y = train_test_split(
        rest_x, rest_y, test_size=0.1, random_state=0
    )
    print(f"train: {len(train_x)}  random test: {len(test_x)}  gpt comparison set: {len(eval_x)}")

    model = build_model(args.model)
    model.fit(train_x, train_y)

    random_acc = accuracy_score(test_y, model.predict(test_x))
    eval_pred = model.predict(eval_x)
    eval_acc = accuracy_score(eval_y, eval_pred)

    print(f"agreement with registry, random held out split: {100 * random_acc:.1f}%")
    print(f"agreement with registry, same 500 rows as GPT-4o: {100 * eval_acc:.1f}%")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model": args.model,
                "corpus_rows": len(descriptions),
                "distinct_codes": len(set(labels)),
                "train_rows": len(train_x),
                "random_test_rows": len(test_x),
                "random_test_agreement": round(float(random_acc), 4),
                "gpt_comparison_rows": len(eval_x),
                "gpt_comparison_agreement": round(float(eval_acc), 4),
            },
            f,
            indent=2,
        )

    # Keep the per row predictions so the two systems can be compared case by case.
    with open("results/baseline_predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["row_id", "registry_code", "baseline_code"])
        for i, (true_code, pred) in enumerate(zip(eval_y, eval_pred), start=1):
            writer.writerow([i, true_code, pred])
    print(f"wrote {args.out} and results/baseline_predictions.csv")


if __name__ == "__main__":
    main()
