# A standardized benchmark for patient-level prediction from single-cell RNA-seq

Given the single-cell RNA-seq profile of a patient's sample, how well can a clinical label (treatment response, disease
severity, outcome, stage, diagnosis) be predicted, and which way of turning a bag of cells into a patient-level prediction
works best? This repository holds the benchmark: public cohorts converted to one format, one evaluation protocol with saved
folds, and every method run through it by the same code: simple baselines, bag-of-cells (multiple-instance) networks,
foundation-model embeddings, published sample-representation methods, and two rows written by the benchmark's maintainers.

**Results page:** https://jacobgil.github.io/scrna-patient-representation/

Everything numeric in this README is generated from files in the repository. The current counts (cohorts, methods, result
rows) are in [`benchmark/export_info.json`](benchmark/export_info.json).

## Leaderboard (top 15)

Ranked as on the page, view "All cohorts": methods are ordered by the share of other methods they beat, cohort by cohort
(shown as average rank). AUROC is computed inside each test fold and averaged; for a method that was not run on every cohort
the mean is adjusted for the cohorts it is missing. Exact definitions: [`benchmark/README.md`](benchmark/README.md). The full
table is [`benchmark/leaderboard.csv`](benchmark/leaderboard.csv). The table below is written by
`tools/export_benchmark.py`; do not edit it by hand.

<!-- leaderboard:start -->
| Rank | Method | Family | Cohorts | Mean AUROC | Average rank |
|---|---|---|---|---|---|
| 1 | Meniscus + FISSURE + cell & bag networks (`meniscus_fissure_v4`) | Published sample representations | 31 / 35 | 0.737 | 25.0 |
| 2 | FISSURE multiscale blocks + bag networks (`fissure_v4`) | Published sample representations | 32 / 35 | 0.734 | 27.4 |
| 3 | FISSURE multiscale blocks, late fusion (`fissure+f`) | Published sample representations | 32 / 35 | 0.735 | 30.2 |
| 4 | Blocks + bag networks (from the maintainers) (`ours_v4`) | From the maintainers | 35 / 35 | 0.720 | 30.8 |
| 5 | Meniscus + FISSURE blocks, late fusion (`meniscus_fissure+f`) | Published sample representations | 31 / 35 | 0.730 | 31.3 |
| 6 | Multi-resolution blocks (from the maintainers) (`ours_v3`) | From the maintainers | 35 / 35 | 0.719 | 31.3 |
| 7 | All simple blocks, late fusion (`simple_all+f`) | Simple baselines | 35 / 35 | 0.710 | 38.8 |
| 8 | Geneformer V2-104M, <cls> embedding, per-cell MLP, averaged (`geneformer_v2cls~cellmlp`) | Foundation models | 35 / 35 | 0.714 | 40.3 |
| 9 | All simple blocks, one model (`simple_all`) | Simple baselines | 34 / 35 | 0.704 | 41.4 |
| 10 | Geneformer V2-104M, per-cell MLP, averaged (`geneformer_v2~cellmlp`) | Foundation models | 35 / 35 | 0.708 | 43.3 |
| 11 | Multi-resolution blocks (dense only), TabPFN (`ours_v1+tabpfn`) | From the maintainers | 35 / 35 | 0.711 | 44.0 |
| 12 | Max-pooling network (`mil_max@uce33`) | Foundation models | 27 / 35 | 0.707 | 44.3 |
| 13 | Pseudobulk, random forest (`pseudobulk+rf`) | Simple baselines | 35 / 35 | 0.703 | 45.2 |
| 14 | Attention MIL (`mil_abmil`) | Bag-of-cells networks | 35 / 35 | 0.705 | 45.9 |
| 15 | UCE 33-layer, per-cell MLP, averaged (`uce33~cellmlp`) | Foundation models | 27 / 35 | 0.706 | 46.1 |

111 methods with results on at least 18 of 35 cohorts are ranked; 127 methods are on the page. Snapshot of 2026-12-31 01:11.
<!-- leaderboard:end -->

Read this table with the limitations below in mind: cohorts are small, differences between neighbouring rows are mostly
within noise, several cohorts carry a technical confound or a caveat, and two of the rows come from the maintainers of the
benchmark.

## What is in the repository

| Path | What |
|---|---|
| [`benchmark/`](benchmark/) | The shareable snapshot: raw results (`results.csv`), metrics, leaderboard, cohort and method tables, the folds, the out-of-fold predictions of every method, and small patient-level feature tables. Described column by column in [`benchmark/README.md`](benchmark/README.md) |
| `verify.py` | Recomputes every AUROC from the shipped predictions |
| `examples/new_classifier.py` | A new classifier on the shipped features, through the same folds |
| `spr/` | Protocol (`spr/protocol.py`), preprocessing, representations and models |
| `bench.py` | Runs methods on a cohort; its header lists the method-name grammar |
| `prep/` | One converter per cohort and the download helpers |
| `fm/` | Foundation-model embedding scripts |
| `site/` | The results page and the script that builds its data |
| `docs/` | Cohort reference (`COHORTS.md`), limitations, leakage audit, foundation-model audit, notes on every re-implemented method |
| `REPRODUCE.md`, `AGENTS.md` | Reproduction notes; step-by-step instructions for coding agents |

No expression data and no model weights are redistributed. Cohorts are rebuilt from their public deposits.

## Replicating the benchmark, at three levels

Python 3.13 and `pip install -r requirements.txt` (numpy, pandas, scipy, scikit-learn, h5py) are enough for levels (a) and
(b) and for the CPU-only rows of level (c). Networks and foundation models need `requirements-optional.txt`.

### (a) Verify the published numbers from the shipped predictions — about a minute, no download

```
python3 verify.py
```

Recomputes the AUROC of every cohort x method x repeat from `benchmark/oof/` and `benchmark/splits/`, compares it with
`benchmark/results.csv` and `benchmark/metrics.csv`, and checks that no patient is in two folds. It ends with `OK` and the
largest absolute difference (about 1e-16).

### (b) Try a new classifier or a new combination on the shipped features — seconds, no download

```
python3 examples/new_classifier.py                      # default cohort
python3 examples/new_classifier.py tnbc_yan_2026        # any cohort id of benchmark/cohorts.csv
```

The example loads `benchmark/features/<cohort>/standard.npz` (pseudobulk, mean of principal components, cell-type
composition, per-cell-type means, quality metrics) and the saved folds, fits a scikit-learn model inside each training fold
and prints its AUROC next to the benchmark's rows for that cohort. `blocks.npz` in the same folder holds the multi-resolution
blocks of the maintainers' rows. With `benchmark/oof/` you can also build ensembles of existing methods or compute any other
metric without fitting anything.

### (c) Rerun a cohort from its public deposit

The steps, shown for `meso_chin_2025` (GEO GSE253173; its converter needs nothing that was fetched by hand):

```
pip install -r requirements.txt
prep/geo_all.sh GSE253173                                # download into raw/GSE253173/
python3 -P prep/gunzip_to.py raw/GSE253173/GSE253173_single_cell_DREAM.h5ad.gz raw/GSE253173/extracted/single_cell_DREAM.h5ad
python3 -P prep/meso_chin_2025.py                        # convert -> data/meso_chin_2025/
mkdir -p runs/splits && cp benchmark/splits/meso_chin_2025.npz runs/splits/    # evaluate on the published folds
python3 prep_cache.py meso_chin_2025                     # variable genes, 30 PCs, cell types -> runs/prep/
python3 build_blocks.py meso_chin_2025                   # patient-level blocks -> runs/blocks/ (needs raw/genesets/h.all.symbols.gmt, see below)
mv results/v2.csv results/v2_published.csv               # bench.py skips methods already in results/v2.csv
python3 bench.py meso_chin_2025 pseudobulk pca_mean composition ours_v3
```

`bench.py` prints one line per method with its AUROC and writes `results/v2.csv` and `results/oof/<cohort>/<method>.npy`.
Compare with the published rows:

```
python3 -c "import pandas as pd; a = pd.read_csv('results/v2.csv').groupby(['cohort', 'method']).auc.mean(); b = pd.read_csv('benchmark/results.csv').groupby(['cohort', 'method']).auc.mean(); print(pd.concat([a.rename('rerun'), b.rename('published')], axis=1, join='inner').assign(diff=lambda d: d.rerun - d.published).round(4))"
```

For other cohorts the download and conversion commands are in the docstring of `prep/<cohort>.py` (or
`prep/configs/<cohort>.json` with `prep/h5ad_cohort.py`), and the source of every cohort is in `docs/COHORTS.md`.

Status of this level, stated plainly:

- The commands above are the ones the benchmark was produced with, but the chain has **not been re-executed from a fresh
  checkout**. `bench.py` takes the published folds if the converted samples match them and stops otherwise. Small numerical
  differences from library versions are possible; they have not been measured.
- `build_blocks.py` reads the MSigDB Hallmark gene sets from `raw/genesets/h.all.symbols.gmt`. That file was fetched by
  hand and is not redistributed here; the MSigDB release used was not recorded.
- Several cohorts need a file that was saved by hand (for example the GEO sample text `gsm_fields.txt`); the converter's
  docstring says which. `REPRODUCE.md`, section "Known gaps", lists what is not yet scripted, including the download of
  foundation-model weights.
- Time per cohort in the run logs of the machine that produced the results (a few CPU cores per job): `build_blocks.py`
  10 s to 12 min (median about 1 min); `bench.py` from 2 s to about 3 min for each of `pseudobulk`, `pca_mean` and
  `composition`, 30 s to 15 min for `ours_v3`, and half a minute to about 40 min for one bag-of-cells network.

## Adding a method

A method is a function `fit_predict(train_rows, test_rows, repeat, fold) -> scores for the test rows`, evaluated by
`spr.protocol.evaluate(cohort, name, fit_predict, y, groups, repeats)`, which runs it over the saved folds and records the
AUROC and the out-of-fold scores. The rules:

- It is scored on the saved folds, like every other row.
- Anything fitted with labels (the classifier, its tuning, feature selection, network training) is fitted on the training
  rows of each fold only.
- No logic that depends on the name of a cohort.

Two ways to add one:

1. **A new label-free representation.** Save it as `runs/blocks/<cohort>.extra_<anything>.npz` with one array per block
   named `<method>.<block>` (samples x features, rows in the order of the cohort's samples). `python3 bench.py <cohort>
   <method>` then scores it with the standard classifier, and `<method>+f`, `+rf`, `+gb` work as for every representation.
   No change to `bench.py` is needed.
2. **A new model.** Add a branch for its name inside the `for m in want:` loop of `bench.py` that builds a `fit_predict`
   and calls `PR.evaluate(...)`, or computes out-of-fold scores (repeats x samples) itself and calls `PR.record(...)`.

To have the method appear on the page with a name and a description, add it to `NAMED` in `site/build_data.py`. Then re-run
`python3 metrics.py`, `python3 site/build_data.py` and `python3 -I tools/export_benchmark.py`. `AGENTS.md` has the same
contract as a checklist.

## Adding a cohort

1. Write `prep/<cohort>.py` that reads the public deposit from `raw/` and saves the cohort format of `spr/data.py`
   (`counts.npz`, `genes.txt`, `cells.csv`, `samples.csv`, `meta.json`) under `data/<cohort>/`. Fix the label rule before any
   method is scored and record it, with the citation and source, in `meta.json`. Existing converters keep at most 2,000 cells
   per sample, drop samples under 50 cells and assert integer counts.
2. `python3 prep_cache.py <cohort>`, `python3 build_blocks.py <cohort>`, then `python3 bench.py <cohort> <methods>`. The
   folds are created and saved on the first run and reused by every later one.
3. Check for confounding before reading the scores: the `qc` method (quality metrics only) and a table of the label against
   every batch-like field the deposit has. Cohorts on the page have at least 20 patients.
4. Add the cohort's display text to `C` and `TAX` in `site/build_data.py`, regenerate the cohort reference with
   `python3 tools_repro.py cohorts`, and re-run the export.

## Limitations

The full list is [`docs/limitations.md`](docs/limitations.md). In short: this is work in progress and coverage differs by
method; cohorts are small (most have 20 to 80 patients); there is no hidden test set, everything is cross-validation on
public data; published methods and foundation models are our re-implementations or our own inference code and have not been
checked against the authors' outputs; label-free preprocessing is fitted on all cells of a cohort, test patients included;
several cohorts carry a documented technical confound or caveat (`benchmark/cohorts.csv`, columns `technical_confound` and
`caveat`). See also [`docs/leakage_audit.md`](docs/leakage_audit.md), [`docs/fm_preprocessing_audit.md`](docs/fm_preprocessing_audit.md)
and [`docs/COHORTS.md`](docs/COHORTS.md).

## Data and attribution

All cohorts are public data from their original authors; citation, accession and label rule of each are in
`benchmark/cohorts.csv` and `docs/COHORTS.md`. If you use a cohort, cite its authors.

The rows whose id ends in `+tabpfn` are **Built with PriorLabs-TabPFN** (TabPFN v2 classifier weights, Prior Labs License).

## Licence

The code is released under the MIT licence (see `LICENSE`). The cohorts remain the data of their original authors, under the terms of each source; the files in `benchmark/` are derived from them.
