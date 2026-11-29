# Reproduction

Everything here runs from any location: every script resolves the project root from `__file__`,
and no absolute path is hard-coded.

## 0. Shortest path (30 seconds)

```bash
python verify.py
```

It recomputes the six reported scores from the prediction files and compares them with the
paper. Exit code 0 means all six match:

```
unit         recomputed   in paper     diff
en-nn Mod        0.5387     0.5387  +0.0000  OK
en-nn Head       0.5399     0.5399  -0.0000  OK
en-pv            0.6883     0.6883  -0.0000  OK
de-nn Mod        0.4243     0.4243  +0.0000  OK
de-nn Head       0.7288     0.7288  -0.0000  OK
de-pv            0.6667     0.6667  -0.0000  OK

six-unit mean 0.5978
all consistent
```

## 1. Requirements

Python 3.9 or newer; dependencies in `requirements.txt`.

```bash
pip install -r requirements.txt
```

`numpy` and `requests` are the core; `python-docx`, `pillow` and `PyMuPDF` are used only to
build documents and inspect the PDF. There is no GPU and no model training.

## 2. The three chains

```bash
python scripts/diag/unified.py          # the six unit scores (single source of truth)
python scripts/diag/compare_plans.py    # five configurations on the same sentences
python scripts/make_fusion_submission.py --plan dev   # writes submission files to submissions/dev/
```

The second one prints the rule baseline 0.3289, prompt-only 0.5238, prompt plus fusion
0.5675, anchoring only 0.5734, and anchoring plus fusion 0.5978. The four numbers are the
five configurations in the paper's main table, not successive versions of the system.

## 3. Re-running the model (optional)

```bash
python scripts/run_llm.py --input data/en-nn-train-dev.tsv \
    --prompt prompts/v6_base_en_nn_dec.txt --out results/en-nn-dev-rerun.csv
```

This needs an API key: set `DEEPSEEK_API_KEY`, or create `scripts/config_local.py` containing
`API_KEY = "..."` (git-ignored). Serial calls run at roughly one sentence per minute; the
German noun-compound split (647 sentences, two samples each) took 5.5 hours.

BERT contextual-shift features are already in `results/bert_*.csv`. Recomputing them requires
`transformers` and the model weights, which are not shipped here.

## 4. Evaluation period

The pipeline is three steps: score every test sentence with `run_llm.py`, recompute the BERT
shift on the test file, then run `make_fusion_submission.py --plan test`. Coefficients and
fusion weights stay frozen at their development values; the script derives test paths from file
names and exits if a file is missing rather than falling back to development results.
`--plan dryrun` runs the same chain on answer-free copies and produces byte-identical output.
