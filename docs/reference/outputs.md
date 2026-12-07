# Outputs and their columns

For anyone who processes the result files further: what a command-line run writes, and the columns of each table. The service answers in JSON instead; its fields are
in [service/README.md](../../service/README.md#endpoints) and [service/openapi.json](../../service/openapi.json).
How to read a result: [../usage.md](../usage.md#reading-the-output).

On this page:
[The files a run writes](#the-files-a-run-writes) ·
[The Top-N table](#the-top-n-table) ·
[The raw table](#the-raw-table) ·
[The ensemble tables](#the-ensemble-tables) ·
[The document record](#the-document-record) ·
[Example tables in this repository](#example-tables-in-this-repository)

## The files a run writes

Tables go under `[OUTPUT] FOLDER_RESULTS` (default `./result`; under Docker Compose, `./data/output` on the host), into
`tables/` and `paradata/`. `{stamp}` is the start time, `YYYYMMDD-HHMM`; `{model}`
is the local model folder name, such as `model_v44`; `{n}` is the number of pages scored.

| File                                                      | Written by                         | Columns or content                                                                                                                                              |
|-----------------------------------------------------------|------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `tables/{stamp}_{model}_TOP-{N}.csv`                      | a directory run, or `-f`           | `FILE, PAGE, CLASS-1…N, SCORE-1…N`. At `-tn 1` a `CATEGORY` column repeats `CLASS-1`; `CLASS-1` and `SCORE-1` are kept, because the record needs the confidence |
| `tables/{stamp}_{model}_RAW.csv`                          | a directory run with `--raw`       | `FILE, PAGE` and the eleven category columns, in the canonical order                                                                                            |
| `tables/{YYYYMMDD}_{model}_TOP-{N}.csv`, `…_RAW.csv`      | a directory run with `--chunk`     | the same, one file per day, appended chunk by chunk and sorted at the end                                                                                       |
| `tables/{stamp}_BEST_5_models_TOP-1.csv`                  | `--best`                           | `FILE, PAGE, CLASS-1-v1.4 … CLASS-1-v5.4`: each model's top-1 vote                                                                                              |
| `tables/{stamp}_BEST_5_models_AVG_TOP-{N}.csv`            | `--best` (not `--no-average-best`) | `FILE, PAGE, V1.4 … V5.4, CLASS-1, SCORE-1, …`: the votes, then the probability-averaged Top-N                                                                  |
| `tables/{stamp}_v14_TOP-{N}.csv` … `_v54_…`               | `--best --save-intermediates`      | each model's own Top-N table                                                                                                                                    |
| `model/gpu_profile.json`                                  | `--best --parallel`                | the measured memory profile used to group the models ([how it works](../how-it-works.md#the-memory-aware---best-engine))                                        |
| `paradata/YYMMDD-HHmmss-<8 hex>_page-classification.json` | every run                          | the run's paradata ([paradata.md](paradata.md))                                                                                                                 |
| `<doc_id>.document.json`                                  | with `--document-json-out(-dir)`   | the ATRIUM document record ([below](#the-document-record))                                                                                                      |

Top-N and `RAW` tables are sorted by `FILE` and `PAGE`, in ascending order.

## The Top-N table

- **FILE**: the name of the file (the document), the page image's name without its page number.
- **PAGE**: the number of the page.
- **CLASS-N**: the label of the category, guess N.
- **SCORE-N**: the score of the category, guess N.

All scores are normalised: the model's probabilities renormalised over its best max(N, 2) categories and rounded to
three decimals, so with `-tn 1` the score is the best category's share of the best two, as the service's `topn=1`
gives. An image that cannot be read gets no row: it is recorded as skipped in the run's paradata, and every other
page keeps its own result (#61). How `FILE` and `PAGE` are split from the file name:
[../usage.md](../usage.md#name-the-page-images).

## The raw table

- **FILE**: the name of the file.
- **PAGE**: the number of the page.
- **\<CATEGORY_LABEL\>**: one column for each of the eleven categories, with its probability.

The reason to use `--raw` is convenience in reviewing the results: the most ambiguous pages have several small
probabilities where the clear ones have zeros.

## The ensemble tables

**Wide per-model votes**, `{stamp}_BEST_5_models_TOP-1.csv`:

- **FILE**: the name of the file (document).
- **PAGE**: the number of the page.
- **CLASS-1-vM.4**: the top-1 class predicted by model `vM.4` (`M` = 1…5), one column per model.

**Averaged result**, `{stamp}_BEST_5_models_AVG_TOP-{N}.csv`, laid out like the example
[BEST_5_models_AVG_TOP-3.csv](../../result/tables/20261128-1204_BEST_5_models_AVG_TOP-3.csv):

- **FILE**: the name of the file (document).
- **PAGE**: the number of the page.
- **VM.4**: the top-1 vote of model `vM.4` (`M` = 1…5), in the canonical model order.
- **CLASS-K**: the `K`-th class (`K` = 1…`N`) of the probability-averaged ensemble.
- **SCORE-K**: the averaged probability of `CLASS-K`, from 0 to 1; empty when it is zero, and the paired `CLASS-K` is
  then blank too, so a class never appears with a blank score.

The vote columns are always top-1; the averaged part keeps `-tn` classes per page. How the scores are averaged:
[../how-it-works.md](../how-it-works.md#one-model-or-five).

## The document record

With `--document-json-out` (one file) or `--document-json-out-dir` (one `<doc_id>.document.json` per document), the
run writes or updates an ATRIUM document record. page-classification writes only its own parts:

- the whole `page_categories` block, which maps each page's label to its top-1 category;
- each page's `pages[].category` and `pages[].category_confidence`, the label and its `SCORE-1`, on the page row
  with that physical page (`pages[].page_index`, record schema 2.0). In the pipeline the record builder
  (ocr-postprocess) writes the page rows and their labels first; a standalone run's rows carry `page_index` only.

Every other block passes through unchanged. The record names no run and no table: what a run wrote is in its
paradata ([paradata.md](paradata.md)). The record's schema and its freeze: [paradata.md](paradata.md#the-document-record-schema);
the contract: the hub's [document contract](https://ufal.github.io/atrium-project/ecosystem/document-contract/).
`atrium_rocrate.py`, vendored from the hub, exports finished records as RO-Crate 1.2 (`ro-crate-metadata.json`,
Process Run Crate 0.5) as a separate step with its own command line (`--document`, `--run`, `--paradata`,
`--out-dir`, `--selftest`); see the hub's [RO-Crate export](https://ufal.github.io/atrium-project/contracts/rocrate/).

## Example tables in this repository

What the stored tables are is in [result/README.md](../../result/README.md): the ensemble on the sample pages
([small_data_samples](../../small_data_samples), no annotation), a demonstration of the format. The votes
[BEST_5_models_TOP-1.csv](../../result/tables/20261128-1204_BEST_5_models_TOP-1.csv) and the averaged result
[BEST_5_models_AVG_TOP-3.csv](../../result/tables/20261128-1204_BEST_5_models_AVG_TOP-3.csv), with each member's own
table, such as [v44_TOP-3.csv](../../result/tables/20261128-1204_v44_TOP-3.csv). The evaluation tables (the `vX.4`
folds, the 5,449-page set, the 2025-07 `vX.2` files) are there too; what they measure is on the `research` branch.
