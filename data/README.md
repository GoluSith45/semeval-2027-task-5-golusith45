# Task data

The `.tsv` files used by this project are distributed by the SemEval-2027 Task 5
organisers and are **not** redistributed here. Download them from the shared-task website
and place them in this folder with these names:

```
data/en-nn-train-dev.tsv
data/de-nn-train-dev.tsv
data/en-pv-train-dev.tsv
data/de-pv-train-dev.tsv
```

`verify.py` and `scripts/diag/unified.py` expect exactly these four files. Anything else in
`data/` is optional: the word vectors, the etymology cache and the semantic intermediates
are needed only if you recompute features from scratch.

If you only want to check the reported numbers, the four files above are enough.
