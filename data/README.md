# Data

## What is in this repository

`sni_codes.csv` is the official SNI 2025 code list, 812 five digit codes with
their Swedish names, plus the division and sector levels above them. SNI is
Sweden's implementation of NACE and the list is published by Statistics Sweden.

The run outputs in `../runs/` hold the row number, the registered code, the code
the model returned, whether that code exists in SNI 2025, and the model's one line
reasoning in Swedish. They do not contain the business descriptions themselves.

## What is not in this repository

`data/raw/mldata_main_code.csv`, the corpus of 170,944 business descriptions with
their registered codes, is not committed. It came out of an internal dataset
during an internship and is not mine to redistribute, so it is gitignored.

Two scripts need it and will not run without it:

- `src/baseline.py`, which trains on it
- `src/classify.py`, which samples descriptions from it to classify

Everything else, including all of `src/evaluate.py` except the sampling profile
and all of `src/figures.py`, runs from the committed run files alone. The
headline numbers can be reproduced without the corpus.

## Supplying your own corpus

Any CSV with two columns and no header will work. First column is the free text
business description, second is the registered code:

```
"snickeri målning samt monteringsarbeten",F_43
"konsultverksamhet inriktad på företagsledningsfrågor",M_70
```

Save it as `data/raw/mldata_main_code.csv` or pass `--corpus` to point at it.
Swedish registration data of this shape is available from Bolagsverket.

## Encoding

Every file here is UTF-8. The Swedish characters å, ä and ö appear throughout the
descriptions and the code names, and reading any of these files as cp1252 or
latin-1 will corrupt them.
