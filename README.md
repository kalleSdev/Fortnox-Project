# SNI Industry Code Classification

LLM pipeline that predicts Swedish SNI 2025 industry codes from free text business
descriptions, with a two stage evaluation designed around unreliable reference labels.

Built during an internship at Fortnox on a corpus of 170,944 registered companies. 2026.

## Results

500 predictions graded by hand against the official SNI 2025 documentation:

| Grade | Count |
|---|---|
| Correct | 456 |
| Acceptable, description spans several activities | 44 |
| Wrong | **0** |

Every prediction landed in a real SNI division and a real SNI group, the four digit
level that identifies the activity. Few shot prompting produced an exact, valid five
digit code 93.0% of the time.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/prompting_strategy-dark.png">
  <img src="figures/prompting_strategy.png" alt="Zero shot against few shot over the same 100 descriptions. Valid SNI group 98% to 100%, five digit format 68% to 100%, exact code 57% to 93%, agreement with the existing label 61% under both." width="100%">
</picture>

Five worked examples raised exact code validity from 57.0% to 93.0% and left the
classification itself unchanged: 61.0% agreement with the existing label under both
prompts (exact McNemar, p = 1.0). The examples taught the model the notation, not the
taxonomy.

## Why agreement with the corpus is not the score

The corpus labels were assigned by hand, one record at a time, at a volume where
clerical error is unavoidable, and a share of them do not match the description they
sit on. Scoring against them is circular, so the evaluation runs in two stages:
automated scoring against the existing label, then manual grading against the official
documentation.

Two checks need no reference label at all and reach the same conclusion:

- **Taxonomy validity.** 100% of predictions land in a real SNI group, checked against
  the official 812 code list.
- **Baseline ceiling.** TF-IDF and a linear model trained on 153,399 corpus labels only
  reaches 68.2% at reproducing them. On a task where the description usually names the
  trade outright, that ceiling says the labels are not consistent enough to learn.

## Pipeline

1. **Ingest.** Load the corpus, select the evaluation sets.
2. **Inference.** Call the OpenAI Chat Completions API per description, `gpt-4o` at
   temperature 0.2, zero shot and few shot with five worked examples.
3. **Persist.** Parse each response into a code and a one line justification, append to
   CSV, checkpoint the row index so an interrupted run resumes.
4. **Stage one.** Score against the existing label at division level.
5. **Stage two.** Grade every prediction by hand against the SNI 2025 documentation.

## Batches

| Batch | Prompt | Rows | Matches label |
|---|---|---|---|
| A | zero shot | 100 | 61.0% |
| B | zero shot | 500 | 60.8% |
| C | few shot | 100 | 61.0% |
| D | few shot, rerun | 100 | 59.0% |

B is the set graded by hand. A, C and D are nested and share rows 1 to 100, so every
prompt strategy is scored on identical descriptions.

Rerunning the same prompt returns the identical five digit code 79% of the time and the
identical division 94%, so the classification is stable and the trailing Swedish
subdivision digit is not.

## Layout

```
src/classify.py     prompt strategies, schema validation, checkpointing, cost cap
src/baseline.py     TF-IDF and linear model trained on the corpus
src/evaluate.py     scoring, Wilson intervals, McNemar, writes metrics.json
src/figures.py      charts, rendered for light and dark
api/app.py          FastAPI service around the classifier
runs/               the four batches and the manual grading
results/            metrics.json, baseline.json
docs/methodology.md full method, sampling and statistics
```

## Running it

```bash
pip install -r requirements.txt
```

Scoring and figures work from the committed run files:

```bash
python src/evaluate.py && python src/figures.py
```

Classifying new descriptions needs an OpenAI key in `.env` and a corpus in `data/raw/`,
described in [`data/README.md`](data/README.md):

```bash
python src/classify.py --strategy few_shot --limit 500 --max-cost 1.50 --out runs/new.csv
```

The runner records tokens, latency and cost per row, and `--max-cost` is checked before
each call so a run stops short of its budget.

The service:

```bash
uvicorn api.app:app --reload
```

```json
{
  "sni_code": "43320",
  "division": "43",
  "label": "Byggnadssnickeriarbeten",
  "is_valid_sni": true,
  "reasoning": "Byggnadssnickeri och montering.",
  "latency_s": 1.24
}
```

## License

MIT, see [LICENSE](LICENSE).
