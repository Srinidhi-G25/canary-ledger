# Getting the dataset

This project uses the **Polish Companies Bankruptcy Data Set** (UCI Machine Learning
Repository, dataset id 365, originally published by Zięba, Tomczak & Tomczak, 2016).

It contains financial ratios for ~10,000+ Polish companies, split into 5 files —
one per forecasting horizon (1 to 5 years before potential bankruptcy):

```
1year.arff   -> predicting bankruptcy 5 years ahead
2year.arff   -> predicting bankruptcy 4 years ahead
3year.arff   -> predicting bankruptcy 3 years ahead
4year.arff   -> predicting bankruptcy 2 years ahead
5year.arff   -> predicting bankruptcy 1 year ahead
```

(Yes, the naming is a little confusing — "1year.arff" contains data collected
1 year into a 5-year observation window, i.e. it's the *hardest* / furthest-out
forecast. "5year.arff" is the easiest / nearest-term forecast. Double-check this
against the official data description page when you download it — don't take
my word for it, dataset docs occasionally get re-explained differently across
mirrors.)

## How to download

1. Go to the UCI page: search **"Polish companies bankruptcy data set UCI"** —
   the dataset page lets you download a zip with all 5 `.arff` files.
   (I can't fetch this automatically from inside this sandboxed environment —
   its network access is restricted to package registries like PyPI/GitHub,
   not general websites. You'll need to download it yourself, once, from your
   own machine or Colab.)
2. Alternatively, if you have a normal internet connection, try:
   ```bash
   pip install ucimlrepo
   python -c "from ucimlrepo import fetch_ucirepo; d = fetch_ucirepo(id=365); print(d.data.features.shape)"
   ```
   This pulls it directly via UCI's official Python client.
3. Place the 5 `.arff` files directly in this `data/` folder.

## A note on the attribute meanings

Each file has 64 numeric attributes (`Attr1`...`Attr64`) plus a binary `class`
column (1 = went bankrupt within the forecast horizon, 0 = did not).

The dataset ships with a documented mapping of `Attr1..Attr64` to actual
financial ratio names (e.g. "net profit / total assets"). I have NOT hard-coded
that mapping in `src/altman_zscore.py` — I'm reasonably confident about several
of them from memory, but exact index-to-ratio mappings are exactly the kind of
specific factual detail that's easy to misremember with false confidence, and
getting even one index wrong would quietly corrupt your baseline. **Open the
official attribute description (it comes with the dataset download / is on the
UCI page) and fill in the `ATTR_MAP` dict in `src/altman_zscore.py` yourself.**
It's a 10-minute task and it means your baseline is something you verified,
not something you copy-pasted — which matters if a panel asks you about it.
