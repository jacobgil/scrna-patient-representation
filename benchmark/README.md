# benchmark/ — results, folds, predictions and features

Everything in this folder is written by one script, `python3 -I tools/export_benchmark.py`, from the working files of the
benchmark (`results/v2.csv`, `results/oof/`, `runs/splits/`, `runs/blocks/`, `data/<cohort>/samples.csv` and `meta.json`).
Do not edit these files by hand: re-run the script. `export_info.json` records when the snapshot was taken and its counts.

Only cohorts shown on the benchmark page are exported (dictionary `C` of `site/build_data.py`). A cohort x method pair is
exported only if its out-of-fold score file reproduces its rows of the results file, so `python3 verify.py` (repository root)
can recompute every number here.

Terms used below: a **sample** is the unit that is scored (one row of every table); a **patient** may own several samples and
all of them always fall in the same fold; **class 1 / class 0** are defined per cohort in `cohorts.csv` (`task`: "class 1 vs
class 0").

## results.csv — the raw results

One row per cohort x method x repeat.

| column | meaning |
|---|---|
| `cohort` | cohort id (row of `cohorts.csv`) |
| `method` | method id (row of `methods.csv`; the name grammar is in the header of `bench.py`) |
| `repeat` | index of the repeat, from 0. Repeat `r` uses column `r<r>` of the cohort's fold table. Methods were run for 5, 10 or 20 repeats; a method with fewer repeats uses the first ones |
| `auc` | AUROC of that repeat: the out-of-fold scores of all folds pooled into one vector of length samples, then scored against the labels |

## metrics.csv — one row per cohort x method

Computed from `oof/` and `splits/` with the functions of `metrics.py`. Columns without a suffix pool the folds of a repeat
before scoring and then average over repeats; columns ending in `_fold` are computed inside each test fold and averaged over
folds and repeats (folds with one class only are left out). **The page and `leaderboard.csv` use `auroc_fold`.**

| column | meaning |
|---|---|
| `cohort`, `method` | ids |
| `repeats` | number of repeats run |
| `auroc`, `auroc_fold` | area under the ROC curve. `auroc` equals the mean of `auc` in `results.csv` |
| `bacc`, `bacc_fold` | balanced accuracy when as many samples as there are positives are called positive (highest scores; ties at the cut split evenly) |
| `ap`, `ap_fold` | average precision (chance level = `prevalence`) |
| `sens80`, `sens80_fold` | sensitivity at the cut with specificity of at least 0.80 |
| `prevalence` | share of class 1 among the samples |

## leaderboard.csv — the page's ranking, view "All cohorts"

The same rule as function `ranking()` of `site/index.html`, applied to `auroc_fold` rounded to 4 decimals, over the methods
shown on the page (`on_page` in `methods.csv`). A method is listed if it was run on at least half of the cohorts
(`ceil(0.5 x cohorts)`, at least 3). Rows are ordered by `beats`.

| column | meaning |
|---|---|
| `rank` | position in this file |
| `method`, `name`, `family` | id, display name, family name |
| `from_maintainers` | True for the two rows written by the benchmark's maintainers |
| `cohorts`, `cohorts_total` | cohorts the method was run on, cohorts in the export |
| `mean_auroc` | mean of `auroc_fold` over the cohorts the method was run on |
| `mean_auroc_adjusted` | as `mean_auroc` for a method run on every cohort; otherwise the missing cohorts are filled in: (mean over cohorts of the median method) + (the method's mean difference to that median on the cohorts it has). The median is the upper median of the methods run on every cohort |
| `mean_auroc_pooled` | mean of the pooled `auroc` over the cohorts the method was run on |
| `beats` | on each cohort, the share of the other listed methods with a strictly lower `auroc_fold`; averaged over the method's cohorts |
| `average_rank` | `1 + (1 - beats) x (listed methods - 1)` |

Methods differ in coverage, so `mean_auroc` of two rows may rest on different cohorts; `beats`, `average_rank` and
`mean_auroc_adjusted` are the comparable columns.

## cohorts.csv — one row per cohort

| column | meaning |
|---|---|
| `cohort` | id; also the folder name under `data/`, `splits/`, `oof/`, `features/` |
| `name`, `disease`, `tissue` | display text of the page |
| `task` | what is predicted, written "class 1 vs class 0" |
| `task_group` | `response`, `severity`, `outcome`, `diagnosis` or `stage` |
| `timing` | sampling time for treatment cohorts: `pre`, `post`, `mixed`; `na` otherwise |
| `area`, `therapy`, `sample_type` | coarse grouping used by the page's overview figure |
| `patients`, `patients_class1`, `patients_class0` | patients, and their split by the label of each patient's first sample |
| `samples`, `samples_class1`, `samples_class0` | scored samples and their labels |
| `cells` | cells after conversion (converters keep at most 2,000 cells per sample) |
| `folds`, `repeats_saved` | folds per repeat (fewer than 5 when the smaller class has fewer than 5 patients) and repeats in the fold table |
| `citation`, `doi`, `source` | from the cohort's `meta.json` as written by its converter; `doi` is the first DOI found in `citation`, empty if none |
| `matrix` | what the deposited matrix holds when it is not raw counts (e.g. `log2p1_tpm`); empty = not declared |
| `label_rule` | how the label was derived (`meta.json`, field `label`) |
| `technical_confound` | True when batch, chemistry or sample handling is aligned with the label in the released metadata |
| `caveat` | the caveat text shown on the page; empty if none |

## methods.csv — one row per method

| column | meaning |
|---|---|
| `method` | id |
| `name`, `family`, `family_name`, `input_space`, `description` | display text of the page. Families: `blocks` (from the maintainers), `simple`, `mil` (bag-of-cells networks), `fm` (foundation models), `samplerep` (published sample representations) |
| `on_page` | True if the method is shown on the page (it has display text and results on at least 2 cohorts). False rows are ablations, development variants and rows with one cohort; they have `family` = `unlisted` and no display text, and their ids follow the grammar in the header of `bench.py` |
| `from_maintainers` | True for `ours_v3` and `ours_v4` |
| `cohorts` | cohorts with results |
| `mean_auroc_fold`, `mean_auroc_pooled` | plain means over those cohorts (not comparable between methods with different coverage) |

Rows whose id ends in `+tabpfn` are built with PriorLabs-TabPFN.

## splits/ — the folds

`splits/<cohort>.csv`, one row per sample, in the row order used by every other file:

| column | meaning |
|---|---|
| `sample` | sample id from the cohort's deposit, as kept by the converter |
| `patient` | patient id |
| `group` | patient as an integer (order of first appearance); the grouping variable of the folds |
| `label` | 1 or 0 |
| `r0` ... `r19` | for each repeat, the index of the fold in which the sample is a **test** sample; it is a training sample in the other folds of that repeat |

`splits/<cohort>.npz` is the binary original (`runs/splits/<cohort>.npz` of the working tree) with arrays `F` (repeats x
samples, int8, same content as `r0`...), `y` (labels) and `groups`. Folds are stratified group k-fold over patients,
seed = repeat (`spr/protocol.py`, `get_splits`).

## oof/ — out-of-fold scores of every method

`oof/<cohort>/<method>.npy`: float32 array, repeats x samples, columns in the row order of `splits/<cohort>.csv`. Entry
`[r, i]` is the score sample `i` received in repeat `r` from the model that did not train on it. Higher = more class 1.
Scores are decision values for most methods, not probabilities, and are not guaranteed to be on one scale across folds; use
ranks, or per-fold metrics, when combining methods. Method ids contain `+`, `~` and `@`; the file name is the id.

## clinical/ — clinical fields per sample

`clinical/<cohort>.csv`, rows in the order of `splits/<cohort>.csv`: `sample`, `patient` and the clinical fields known at
sampling that the public deposit releases (method `clinical`). 27 of the 35 cohorts have at least one field, 18 have both age
and sex, one has routine blood tests (`covid_slowikowski_2026`) and one has tumour stage before treatment (`nsclc_liu_2025`).
Tables are shipped for 23 cohorts; the four listed in `tools/features_not_redistributed.txt` are held back, their scores are in
`oof/`. Which field comes from which file is in `prep/configs/clinical.json`. Ages, BMI and lab values released as bands are
given as the middle of the band, an open band as its bound, in the units of the source. Empty = not recorded. Technical fields
(batch, site, tissue, time point) and anything derived from the outcome are left out.

## features/ — patient-level tables, no cells needed

Feature tables are shipped for 31 of the 35 cohorts. The cohorts listed in `tools/features_not_redistributed.txt` are held back until the licence of their source is confirmed; their splits, labels and out-of-fold scores are here, and the tables can be rebuilt with `prep/` and `build_blocks.py`.

Label-free representations taken from the block file of each cohort (`build_blocks.py`), float32, compressed. Rows are
samples in the order of `splits/<cohort>.csv`; every file also holds `sample`, `patient`, `y` and `groups` so the alignment
can be checked.

`features/<cohort>/standard.npz`

| array | shape | meaning |
|---|---|---|
| `pseudobulk` | samples x up to 2,000 | mean log-normalised expression of the cohort's variable genes over all cells of the sample (method `pseudobulk`). Gene names are not stored in the block file, and the gene set differs between cohorts |
| `pca_mean` | samples x 30 | mean of the 30 principal components over the cells (method `pca_mean`) |
| `composition` | samples x cell types | centred log-ratio of cell-type proportions; the authors' cell types where released, otherwise 12 k-means clusters (method `composition`) |
| `ct_pca_concat` | samples x (populated cell types x 30) | mean of the principal components within each populated cell type, concatenated (method `ct_pca_concat`) |
| `qc` | samples x 4 | log cell count, mean log library size, mean log genes detected, mitochondrial share (method `qc`) |

`features/<cohort>/blocks.npz` — the dense blocks of the maintainers' rows (`ours_v1.*` of the block file; `ours_v1` and the
dense members of `ours_v3` / `ours_v4`). Cells are clustered at k = 4, 8, 16, 32 (k-means on the principal components):

| array | meaning |
|---|---|
| `global` | mean of the principal components (same as `pca_mean`) |
| `comp<k>` | centred log-ratio of the cluster proportions |
| `state<k>` | per populated cluster, the shift of the sample's cells in principal-component space, shrunk towards zero for small clusters |
| `path<k>` (k up to 16) | the same shift for Hallmark pathway scores |

What is **not** here: the sparse tables that `ours_v3` selects features from (all genes, cell type x gene, 64 cell states),
foundation-model embeddings, and anything per cell. Those need the full rerun described in the top-level README.

Caveat that applies to every table here: the label-free steps (variable genes, scaling, principal components, clustering)
were fitted on all cells of the cohort, test patients included, as for the benchmark rows themselves (`docs/limitations.md`).
Labels were never used.

## Loading without the repository code

```python
import numpy as np, pandas as pd
S = pd.read_csv('benchmark/splits/covid_combat_2022.csv', dtype={'sample': str, 'patient': str})
P = np.load('benchmark/oof/covid_combat_2022/pseudobulk.npy')          # repeats x samples
T = np.load('benchmark/features/covid_combat_2022/standard.npz')       # T['pca_mean'], T['sample'], ...
test_rows_of_fold_0_in_repeat_3 = S.index[S.r3 == 0]
```
