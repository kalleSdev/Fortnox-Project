# Methodology

This is the long version of what was measured and how. The README has the
results; this file has the parts that qualify them.

## The corpus

`mldata_main_code.csv` holds 170,944 Swedish business descriptions, each with the
SNI code the business is registered under. The descriptions are the free text
statement of purpose a company files when it registers. They range from three
words ("byggnadsverksamhet") to several hundred words of banking legislation
quoted verbatim.

This is the same corpus an earlier machine learning model was trained on. The codes
in it were assigned by people working through the records one at a time, at a
volume where clerical error is unavoidable, and a share of them do not match the
description they sit next to. That is the reason the evaluation here runs in two
stages instead of one.

The registered codes in this corpus sit at division level, written as
`sector_division`, for example `F_43` for specialised construction. There are 54
distinct codes across 16 sectors. The official SNI 2025 list in
`data/sni_codes.csv` goes three levels deeper, down to 812 five digit codes.

That gap matters for reading the numbers. The model was asked for a five digit
code. The registry only records two digits. So the two can only be compared at
division level, and any comparison of the last three digits has nothing to
compare against.

## Three levels, three different questions

SNI is NACE with one extra digit. `43320` breaks down as division `43`,
specialised construction, group `4332`, joinery installation, and the final `0` as
a Swedish subdivision that has no European equivalent.

Scoring only the full five digits treats two very different mistakes as one. A
model that answers `46490` for a wholesaler of household goods has understood the
business correctly and picked a code that SNI 2025 happens to split into `46491`,
`46492` and `46499`. A model that answers `85591` for the same wholesaler has not
understood anything. Both count as one error if you only check the exact code.

So every run is scored at all three levels. Across the 500 reviewed rows the model
produced a real SNI division 100% of the time and a real SNI group 100% of the
time, while exact five digit codes came in at 74.8%. That spread is the whole
story of where its errors live: the classification is sound and the notation is
not.

Of the 126 codes in that run that are not exact SNI 2025 entries, 77 are purely a
notation difference, `41.20` written where `41200` was meant, or a four digit
group code. The other 46 carry a wrong final digit on a correct group. None sit
outside the taxonomy.

## Why the numbers are called agreement and not accuracy

Accuracy assumes the label is right. The manual review in this project found that
it often is not, so calling the registry a ground truth would be assuming the
thing the project set out to test.

Everything reported against the registry is therefore called agreement. It is the
share of descriptions where the model and the registry landed on the same
division. A disagreement means the two differ, not that the model is wrong.

## Runs and the two evaluation sets

Four batches were run over the course of the project, at whatever size was
practical at the time. They are not four designed experiments, and reporting them
as if they were made the sizes look arbitrary. They feed two evaluation sets
instead.

| Batch | Rows | Prompt | File |
|---|---|---|---|
| Zero shot, main | 500 | No examples, plain instruction | `runs/zero_shot_500_adjudicated.csv` |
| Zero shot, earlier log | 600 | Same prompt, different corpus indexing | `runs/zero_shot_600.csv` |
| Few shot | 115 | Five worked examples in the prompt | `runs/few_shot_115.csv` |
| Few shot, repeat | 100 | Identical prompt, run a second time | `runs/few_shot_100_repeat.csv` |

All four used GPT-4o at temperature 0.2.

**Review set, 500 rows.** The main zero shot batch. Every prediction in it was
graded by hand, and it is what the supervised baseline is compared against.

**Comparison set, 100 rows.** The three prompt batches are strictly nested: the
100 row repeat sits inside the 115 row few shot batch, which sits inside the 600
row zero shot log. Their common set is rows 1 to 100, and every prompt comparison
is scored on it. Using one shared set rather than two different overlaps, 115 for
prompts and 100 for stability, means the zero shot, few shot and repeat figures
are all directly comparable to each other. The 15 few shot rows outside the common
set are still in the run file, they just do not enter a comparison that the other
arms cannot cover.

### A row numbering problem I had to resolve

The two zero shot files do not index the corpus the same way. The 600 row log and
both few shot runs carry an extra row at position 5 that is not in the corpus file
as it stands now, so from row 5 onwards their numbering is one ahead of
`zero_shot_500_adjudicated.csv`. Comparing the registry codes row by row confirms
it: the 600 row log and the few shot runs agree on the registry code for every
single overlapping row, 115 out of 115, while the 500 row file disagrees with the
600 row log on 442 of 500.

The corpus file was evidently edited between those runs. Rather than guess at a
correction, I only compare runs that share a numbering. Zero shot against few shot
uses the 600 row log, which is paired with the few shot runs. Anything involving
the manual review or the supervised baseline uses the 500 row file, which is
paired with the corpus as it exists now.

## Manual review

Every one of the 500 predictions was looked up in the SNI 2025 documentation and
marked correct, acceptable, or incorrect. Acceptable means the code is defensible
but the description covers more than one activity and another code would also fit.
The 304 rows that already agreed with the existing label were graded as well,
rather than being assumed correct because they matched.

The result was 456 correct, 44 acceptable, and none incorrect. 196 of the 500
conflicted with the existing label, and those resolved as 152 correct and 44
acceptable.

Three things limit how much weight that can carry.

I was the only reviewer, so there is no second opinion and no way to measure
whether another person would have judged the same cases the same way.

I was not blinded. I knew which code came from the model and which came from the
registry while deciding which was better, and a disagreement rate of 39% resolved
entirely in the model's favour is exactly the pattern that a bias would produce.
I do not think that fully explains the result, because the supervised baseline
below gives independent evidence that the labels are noisy, but it cannot be ruled
out from this data alone.

All 500 were graded, but the written reasoning survives for only 40 cases, in
`runs/adjudication_sample.csv`. The rest were graded and tallied at the time
without the per case notes being kept, so only the totals are available for them.
The grades and the surviving notes are reported separately in
`results/metrics.json` rather than merged.

## Sampling

The evaluated rows were taken from the start of the corpus file, not drawn at
random. That turned out to matter.

| Sector | Share of corpus | Share of sample |
|---|---|---|
| M, professional and technical | 23.2% | 17.0% |
| L, property | 13.1% | 11.4% |
| G, wholesale and retail | 12.2% | 23.0% |
| F, construction | 11.0% | 12.2% |
| I, hotels and restaurants | 5.8% | 1.8% |
| Q, health and care | 3.9% | 1.0% |

Wholesale and retail is nearly double its true share, and the largest sector in
the corpus is under represented. The leading rows are also unusual in kind: many
of them are foreign branch registrations, which are longer and more legalistic
than a typical entry.

The supervised baseline puts a number on how much this skews things. It agrees
with the registry on 68.2% of a random split of the corpus but only 52.4% of these
500 rows, so the evaluated rows are meaningfully harder than average.

`src/classify.py` now draws a seeded sample stratified by sector, so a rerun would
not repeat this. The results in this repository are from the original sequential
sample and are reported as such.

## The supervised baseline

`src/baseline.py` trains TF-IDF features, word unigrams and bigrams together with
character n-grams of length three to five, into a linear SVM. Character n-grams
are there because Swedish compounds a lot of its trade vocabulary into single
words, and a word level model only ever sees "byggnadssnickeriarbeten" as one rare
token.

The 500 rows sent to GPT-4o are held out of training, so the two systems are
compared on exactly the same descriptions. The rest is split 90/10 for a general
figure.

The baseline exists to give the language model results a reference point, and it
turned out to say something on its own. A model with 153,399 labelled examples
tops out at 68.2% at reproducing the registry's own labels. If the labels were
consistent, a bag of words model should do considerably better than that on a task
this lexical. That ceiling is evidence of noise in the labels, arrived at without
any human judgement about individual cases, which is why it matters as support for
the manual review.

## Statistics

Agreement rates carry a 95% Wilson score interval. Wilson rather than the normal
approximation because some of the runs have around 100 rows, where the normal
approximation is unreliable near the tails.

Zero shot against few shot is tested with an exact McNemar test on the paired
rows. McNemar is the right test here because the two runs saw the same
descriptions, so the pairing carries information that a two sample test would
discard.

## What I would do differently

Sample at random and stratify by sector from the start, and fix the sample before
running anything.

Have a second person review a portion of the disagreements blind, so there is an
agreement rate between reviewers rather than one person's opinion.

Validate the output against the code list during the run rather than after it, and
validate it at every level of the taxonomy rather than only the full code. In the
paired zero shot run 41.7% of the codes were not exact SNI 2025 entries while
98.3% were still in a real SNI group, and those two numbers describe completely
different situations. The original script could not tell them apart because it
only ever compared the first two digits.

Report the granularity honestly from the beginning. The registry records two
digits, so a five digit answer is largely unverifiable against it, and any claim
about the last three digits needs a different source of truth.
