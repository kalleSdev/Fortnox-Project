"""Classify Swedish business descriptions into SNI 2025 codes with GPT-4o.

This is a rewrite of the script I used for the first experiments. Three things
changed after looking at the results of those runs.

The model is asked for JSON and the code it returns is checked against the
official SNI list before it is written down. In the first zero shot run only 58%
of the codes on the paired subset were real SNI codes, the rest were either
formatted differently or did not exist, and nothing in the original script
noticed.

There are three prompting strategies rather than one. Zero shot and few shot are
what I ran originally. Retrieval is new. It shortlists candidate codes with
TF-IDF over the official code descriptions and asks the model to pick from that
shortlist, which is the obvious fix for a model returning codes that do not
exist.

Latency and token counts are recorded per row so cost and throughput can be
reported instead of estimated.

Sampling is stratified by sector and seeded. The first run took the leading rows
of the file, which over represented wholesale and retail and under represented
professional services, the largest sector in the corpus.

Usage:
    python src/classify.py --strategy few_shot --limit 200 --out runs/my_run.csv
"""

import argparse
import collections
import csv
import json
import os
import random
import time

from dotenv import load_dotenv
from openai import OpenAI

# USD per token, listed per million for readability. Used both to report what a
# run cost and to stop it before it goes past the budget it was given.
PRICING = {
    "gpt-4o": {"input": 2.50 / 1_000_000, "output": 10.00 / 1_000_000},
    "gpt-4o-mini": {"input": 0.15 / 1_000_000, "output": 0.60 / 1_000_000},
}

# What to assume a row costs before any row has actually been measured. Set well
# above a realistic row so the first budget check errs towards stopping early.
FIRST_ROW_COST_GUESS = 0.02


def row_cost(model, input_tokens, output_tokens):
    price = PRICING.get(model)
    if price is None:
        # An unknown model is priced pessimistically rather than as free, so the
        # budget guard still bites.
        price = {"input": 20.00 / 1_000_000, "output": 80.00 / 1_000_000}
    return input_tokens * price["input"] + output_tokens * price["output"]


SYSTEM_PROMPT = (
    "Du klassificerar svenska företagsbeskrivningar enligt SNI 2025. "
    "Svara alltid med enbart ett JSON-objekt med fältet sni, fem siffror utan "
    "punkter eller mellanslag, och fältet motivering, en mening på svenska."
)

# Five examples spanning construction, finance, engineering, wholesale and rail.
# These are the sectors the zero shot run handled least consistently.
FEW_SHOT = [
    (
        "snickeri målning samt monteringsarbeten",
        "43320",
        "Byggnadssnickeri och montering.",
    ),
    (
        "filialen ska erbjuda tjänster inom rådgivning angående företags förvärv "
        "kapitalanskaffning i såväl aktie och räntemarknaden samt skuldrestruktion",
        "66190",
        "Stödtjänster till finansiella tjänster.",
    ),
    (
        "filialen ska bedriva va teknisk rådgivning samt tillhörande utredningar "
        "och bygghandlingar samt projektledning och besiktningar",
        "71122",
        "Teknisk konsultverksamhet inom bygg och anläggning.",
    ),
    (
        "filialen ska bedriva försäljning av elektroniska komponenter "
        "företrädesvis halvledare minneskort displayprodukter i första hand till "
        "industriella kunder",
        "46520",
        "Partihandel med elektronikkomponenter.",
    ),
    (
        "filialen ska utföra spårbundet arbete för sj och banverket i samtliga "
        "nordiska länder mätningar och därmed förenlig verksamhet",
        "42120",
        "Anläggning av järnvägar.",
    ),
]


def digits(text):
    return "".join(c for c in str(text) if c.isdigit())


def load_sni_codes(path):
    """Return {code: description} for every five digit code in the official list."""
    codes = {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) < 2:
                continue
            key = digits(row[0])
            if len(key) == 5:
                codes[key] = row[1].strip()
    return codes


def load_corpus(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for i, row in enumerate(csv.reader(f), start=1):
            if len(row) >= 2 and row[0].strip() and row[1].strip():
                rows.append(
                    {
                        "row_id": i,
                        "description": row[0].strip(),
                        "registry_code": row[1].strip(),
                    }
                )
    return rows


def stratified_sample(rows, limit, seed):
    """Draw a sample that keeps each sector's share of the corpus.

    The first experiments used the leading rows of the file, which is not a
    random sample. This spreads the draw across sectors in proportion to how
    common each one is, so the result says something about the corpus as a whole.
    """
    if limit >= len(rows):
        return rows
    rng = random.Random(seed)
    by_sector = collections.defaultdict(list)
    for row in rows:
        by_sector[row["registry_code"].split("_")[0]].append(row)

    sample = []
    leftover = []
    for _, sector_rows in sorted(by_sector.items()):
        take = round(limit * len(sector_rows) / len(rows))
        rng.shuffle(sector_rows)
        sample.extend(sector_rows[:take])
        leftover.extend(sector_rows[take:])

    # Rounding each sector separately can land under or over the target. Top up
    # from what is left, or trim, so the caller gets the number it asked for.
    if len(sample) < limit:
        rng.shuffle(leftover)
        sample.extend(leftover[: limit - len(sample)])
    rng.shuffle(sample)
    return sample[:limit]


class CandidateIndex:
    """TF-IDF index over the official code descriptions, used by the retrieval strategy."""

    def __init__(self, codes):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.codes = list(codes.items())
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True
        )
        self.matrix = self.vectorizer.fit_transform([text for _, text in self.codes])

    def top_k(self, description, k=15):
        query = self.vectorizer.transform([description])
        scores = (self.matrix @ query.T).toarray().ravel()
        return [self.codes[i] for i in scores.argsort()[::-1][:k]]


def build_messages(description, strategy, index):
    if strategy == "zero_shot":
        user = (
            "Beskrivning: " + description + "\n"
            "Vilken SNI 2025-kod passar bäst? Svara med JSON."
        )
    elif strategy == "few_shot":
        examples = "\n\n".join(
            "Beskrivning: " + d + "\n" + json.dumps({"sni": c, "motivering": m}, ensure_ascii=False)
            for d, c, m in FEW_SHOT
        )
        user = (
            "Här är exempel på korrekt klassificering:\n\n" + examples + "\n\n"
            "Beskrivning: " + description + "\n"
            "Svara med JSON i samma format."
        )
    else:
        candidates = "\n".join(code + " " + text for code, text in index.top_k(description))
        user = (
            "Kandidatkoder ur SNI 2025:\n" + candidates + "\n\n"
            "Beskrivning: " + description + "\n"
            "Välj den kod ur listan ovan som passar bäst. Svara med JSON."
        )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def parse_answer(text):
    """Pull the code and the reasoning out of the model's reply."""
    try:
        payload = json.loads(text)
        return digits(payload.get("sni", "")), str(payload.get("motivering", "")).strip()
    except (json.JSONDecodeError, AttributeError):
        # Record a malformed reply rather than dropping the row.
        return digits(text)[:5], text.strip()[:200]


def classify_row(client, model, temperature, description, strategy, index, valid_codes):
    """One description, with a single retry if the first code is not a real SNI code."""
    messages = build_messages(description, strategy, index)
    attempts = 0
    code = ""
    reason = ""
    input_tokens = 0
    output_tokens = 0
    started = time.perf_counter()

    while attempts < 2:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content
        input_tokens += response.usage.prompt_tokens
        output_tokens += response.usage.completion_tokens
        code, reason = parse_answer(raw)
        attempts += 1
        if code in valid_codes:
            break
        # Say what was wrong and give the model one more go.
        messages = messages + [
            {"role": "assistant", "content": raw},
            {
                "role": "user",
                "content": code + " finns inte i SNI 2025. Svara igen med en giltig femsiffrig kod.",
            },
        ]

    return {
        "model_code": code,
        "explanation": reason,
        "is_valid_sni": int(code in valid_codes),
        "attempts": attempts,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": row_cost(model, input_tokens, output_tokens),
        "latency_s": round(time.perf_counter() - started, 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="data/raw/mldata_main_code.csv")
    parser.add_argument("--codes", default="data/sni_codes.csv")
    parser.add_argument(
        "--strategy", choices=["zero_shot", "few_shot", "retrieval"], default="few_shot"
    )
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--max-cost", type=float, default=1.00,
        help="stop the run before spending more than this many USD",
    )
    args = parser.parse_args()

    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is not set. Put it in a .env file.")
    client = OpenAI(api_key=api_key)

    valid_codes = load_sni_codes(args.codes)
    corpus = load_corpus(args.corpus)
    sample = stratified_sample(corpus, args.limit, args.seed)
    index = CandidateIndex(valid_codes) if args.strategy == "retrieval" else None

    # Rows already in the output file are skipped, so an interrupted run can be
    # restarted without paying for the same rows twice.
    done = set()
    if os.path.exists(args.out):
        with open(args.out, newline="", encoding="utf-8") as f:
            done = {int(r["row_id"]) for r in csv.DictReader(f)}
        print("resuming, " + str(len(done)) + " rows already done")

    fields = [
        "row_id",
        "registry_code",
        "model_code_raw",
        "model_code",
        "is_valid_sni",
        "explanation",
        "attempts",
        "input_tokens",
        "output_tokens",
        "cost_usd",
        "latency_s",
    ]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    new_file = not os.path.exists(args.out)

    # Cost already on disk from an earlier, interrupted run counts against the
    # budget too, otherwise resuming would quietly restart the meter at zero.
    spent = 0.0
    if not new_file:
        with open(args.out, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                spent += float(r.get("cost_usd") or 0)
        print("already spent on this file: $" + format(spent, ".4f"))

    worst_row = FIRST_ROW_COST_GUESS
    stopped_early = False

    with open(args.out, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if new_file:
            writer.writeheader()

        for n, row in enumerate(sample, start=1):
            if row["row_id"] in done:
                continue

            # Checked before the call, against the most expensive row seen so
            # far, so the budget cannot be passed rather than merely detected
            # once it already has been.
            if spent + worst_row > args.max_cost:
                print(
                    "stopping before row " + str(row["row_id"])
                    + ": $" + format(spent, ".4f") + " spent, next row could cost up to $"
                    + format(worst_row, ".4f") + ", budget is $" + format(args.max_cost, ".2f")
                )
                stopped_early = True
                break

            try:
                result = classify_row(
                    client,
                    args.model,
                    args.temperature,
                    row["description"],
                    args.strategy,
                    index,
                    valid_codes,
                )
            except Exception as error:
                print("row " + str(row["row_id"]) + " failed: " + str(error))
                continue

            spent += result["cost_usd"]
            worst_row = max(worst_row, result["cost_usd"])

            writer.writerow(
                {
                    "row_id": row["row_id"],
                    "registry_code": row["registry_code"],
                    "model_code_raw": result["model_code"],
                    "model_code": result["model_code"],
                    "is_valid_sni": result["is_valid_sni"],
                    "explanation": result["explanation"],
                    "attempts": result["attempts"],
                    "input_tokens": result["input_tokens"],
                    "output_tokens": result["output_tokens"],
                    "cost_usd": round(result["cost_usd"], 6),
                    "latency_s": result["latency_s"],
                }
            )
            f.flush()
            flag = "" if result["is_valid_sni"] else "  invalid code"
            print(
                "[" + str(n) + "/" + str(len(sample)) + "] row " + str(row["row_id"])
                + " " + row["registry_code"] + " -> " + result["model_code"]
                + flag + "   $" + format(spent, ".4f")
            )

    print(
        ("stopped on budget, wrote " if stopped_early else "done, wrote ")
        + args.out + "   total $" + format(spent, ".4f")
    )


if __name__ == "__main__":
    main()
