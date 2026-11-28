# Word-Level Anchoring for In-Context Compositionality Rating

Code, predictions and paper source for a system submitted to **SemEval-2027 Task 5
(ComPartMent)**. The task asks for a 0–5 compositionality rating of a multiword expression as
used in a given sentence, separately for the modifier and the head of a noun compound.

The system prompts a large language model once per sentence and then applies one
post-processing step: each prediction is shrunk toward the mean prediction of its target
expression, with a coefficient fixed per scoring unit on a target-level development split.
No model is trained, no human rating is read at test time, and the step adds no inference cost.

## Results

Development split, primary metric Spearman's ρ per scoring unit.

| Unit | prompt only | + anchoring | α | 95% CI of Δ |
|---|---|---|---|---|
| en-nn Mod | 0.4895 | **0.5387** | 0.70 | excludes zero |
| en-nn Head | 0.4173 | **0.5399** | 0.75 | excludes zero |
| en-pv | 0.6691 | 0.6883 | 0.20 | spans zero |
| de-nn Mod | 0.3300 | **0.4243** | 0.85 | excludes zero |
| de-nn Head | 0.5942 | **0.7288** | 0.75 | excludes zero |
| de-pv | 0.6426 | 0.6667 | 0.30 | spans zero |
| **mean** | 0.5238 | **0.5978** | | |

The four noun-compound units improve with intervals that exclude zero. The two particle-verb
units do not, and the paper reports them as a boundary condition rather than a gain. Section 5
of the paper measures why: a leave-one-out target mean, which uses no model at all, reaches
0.70–0.87 ρ on the noun units but 0.47–0.67 on the particle verbs.

## Check the reported numbers in 30 seconds

```bash
python verify.py
```

It re-derives the six scores from the prediction files in `results/` and compares them with the
values printed in the paper. Exit code 0 means all six match:

```
unit         recomputed   in paper     diff
en-nn Mod        0.5387     0.5387  +0.0000  OK
...
mean             0.5978     0.5978  +0.0000  OK
```

## Layout

| Path | Contents |
|---|---|
| `data/` | target-level splits of the official training file (see `data/README.md`) |
| `results/` | per-sentence predictions, BERT contextual-shift features, rule baselines |
| `results/diag/` | every intermediate number behind the tables, as JSON |
| `scripts/diag/` | diagnostics: ceilings, bootstrap intervals, feasibility checks, error analysis |
| `scripts/sem/` | feature construction and the fusion pipeline |
| `scripts/paper/` | table generation and number checking |
| `prompts/` | the prompts used in the reported runs |
| `paper/` | LaTeX source, tables and compiled PDF (ACL style, 5 pages of body) |

## Reproduction

```bash
pip install -r requirements.txt

python verify.py                          # six numbers, no network
python scripts/diag/unified.py            # the single source of truth for the six units
python scripts/diag/compare_plans.py      # five configurations on the same sentences
python scripts/paper/make_tables.py       # regenerate every table in the paper
```

Re-running the model requires an API key: set `DEEPSEEK_API_KEY`, or put it in
`scripts/config_local.py` (that file is git-ignored). The evaluation-period pipeline is
described in `REPRODUCE.md`.

## Data

The official task data is distributed by the task organisers and is not redistributed here.
`data/*-train-dev.tsv` are our own target-level splits of the official **training** file: no
test data is included, and no target appears in both the train and the development part.

## What is not included

Word vectors and semantic intermediates (4.5 GB), the literature PDF library (3.6 GB), and the
local LaTeX binary. None of them is needed to check the reported numbers.

## Citation

```bibtex
@inproceedings{kuang2027anchoring,
  title     = {Word-Level Anchoring for In-Context Compositionality Rating},
  author    = {Kuang, Chengpeng},
  booktitle = {Proceedings of the 21st International Workshop on Semantic Evaluation (SemEval-2027)},
  year      = {2027}
}
```

## Contact

Chengpeng Kuang, School of Foreign Languages, Huazhong University of Science and Technology —
3180608958@qq.com
